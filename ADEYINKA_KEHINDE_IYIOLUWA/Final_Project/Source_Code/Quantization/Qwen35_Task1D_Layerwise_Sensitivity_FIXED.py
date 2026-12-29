"""Task 1D: Qwen3.5-0.8B INT4/INT8 layer sensitivity, Colab GPU.

Reproduces Task 1C symmetric, signed, per-output-channel fake-quantization.
Screening/selection uses WikiText-2 *validation*, NOT the test split.
Measures paired PPL changes on individually INT4-perturbed transformer blocks,
selects mixed-precision candidates, and probes representative projections.
Checkpoints to Drive; automatically downloads partial/final ZIP.
Not native integer inference, ASIC PPA, or a validated novel method.
"""

import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from collections import defaultdict
from pathlib import Path

VERSION = "task1d_layerwise_val_screen_v1"
MODEL_ID = "Qwen/Qwen3.5-0.8B"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_SPLIT = "validation"  # CRITICAL: choose precision on validation, not held-out test
MAX_EVAL_TOKENS = 6144        # pilot for rankings, NOT the full validation dataset
MAX_CONTEXT = 2048
STRIDE = 512
LOSS_CHUNK = 16
SEED = 2026
CHECKPOINT_EVERY_WINDOWS = 3
MIXED_CANDIDATE_K = (4, 8, 12)
PROBE_ARCH_CATEGORIES = ("gated_attention", "gated_deltanet")
PROJECTIONS_PER_CHOSEN_BLOCK = 3
ROOT_BASE = Path("/content/drive/MyDrive/Qwen35_Task1D_Layerwise_Sensitivity")
FALLBACK_ROOT = Path("/content/Qwen35_Task1D_Layerwise_Sensitivity")
OUTPUT_ZIP = Path("/content/Qwen35_Task1D_Layerwise_Results.zip")


def atomic_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name + ".writing")
    q.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(q, p)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None


def zip_outputs(root, target):
    root = Path(root)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".writing")
    include_ext = {".json", ".csv", ".txt", ".png", ".npz", ".hex", ".py"}
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for p in sorted(root.glob("*")):
            if p.is_file() and p.suffix.lower() in include_ext:
                z.write(p, p.name)
    os.replace(tmp, target)


def classify(name):
    name = name.lower()
    if ".linear_attn." in name or ".linear_attention." in name:
        return "gated_deltanet"
    if ".self_attn." in name or ".full_attention." in name:
        return "gated_attention"
    if ".mlp." in name or ".ffn." in name:
        return "feed_forward"
    return None


def block_id_from_name(name):
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def quantize_symmetric(w_cpu, weight_parameter, bits):
    """Use exactly the Task 1C recipe: BF16/FP16 source -> FP32 -> row scales -> rounding."""
    import torch
    qmax = 2 ** (bits - 1) - 1  # 7 for signed INT4, 127 for signed INT8
    with torch.no_grad():
        W = w_cpu.to(device=weight_parameter.device, dtype=torch.float32)
        scale = (W.abs().amax(dim=1, keepdim=True) / qmax).clamp_min(1e-12)
        q = torch.round(W / scale).clamp(-qmax, qmax)
        weight_parameter.copy_((q * scale).to(dtype=weight_parameter.dtype))
        del W, scale, q


def intrinsic_tests():
    """Offline arithmetic checks; don't mistake these for GPU/model results."""
    import numpy as np
    a = np.array([-7, -6, -1, 0, 1, 6, 7], dtype=np.int16)
    nibs = a & 15
    decoded = np.where(nibs >= 8, nibs - 16, nibs)
    assert np.array_equal(a, decoded), "INT4 sign extension failed"
    lo = a[:-1:2]
    hi = a[1::2]
    packed = (lo & 15) | ((hi & 15) << 4)
    low = np.where((packed & 15) >= 8, (packed & 15) - 16, packed & 15)
    top = (packed >> 4) & 15
    high = np.where(top >= 8, top - 16, top)
    assert np.array_equal(lo, low) and np.array_equal(hi, high)
    # Regression: test EXACT uint8 packed-vector decoding, including negative values.
    packed_uint8 = np.asarray(packed, dtype=np.uint8)
    low16 = (packed_uint8 & 15).astype(np.int16)
    high16 = ((packed_uint8 >> 4) & 15).astype(np.int16)
    low_signed = np.where(low16 >= 8, low16 - 16, low16)
    high_signed = np.where(high16 >= 8, high16 - 16, high16)
    assert np.array_equal(lo, low_signed) and np.array_equal(hi, high_signed), 'INT4 uint8 round-trip regression'


def print_status(message):
    print(message, flush=True)


def main():
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU. In Colab: Runtime > Change runtime type > T4 GPU.")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    intrinsic_tests()

    global ROOT_BASE
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
    except ImportError:
        print_status("Not running in Colab: using local filesystem for checkpoints.")
    except Exception as e:
        print_status("Drive mount failed: " + repr(e))
    if not Path("/content/drive/MyDrive").exists():
        ROOT_BASE = FALLBACK_ROOT
    ROOT_BASE.mkdir(parents=True, exist_ok=True)
    print_status("=" * 70)
    print_status("TASK 1D — LAYER-WISE MIXED-PRECISION SENSITIVITY")
    print_status("=" * 70)
    print_status("GPU: " + torch.cuda.get_device_name(0))
    print_status("Dataset: WikiText-2 VALIDATION split (selection only)")
    print_status("Validation screening budget: " + str(MAX_EVAL_TOKENS) + " tokens")
    print_status("We will use results to design integer hardware later; this is fake quantization.")

    # Pin versions that successfully generated the user's Task 1C evidence.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.24.1", "datasets==5.2.0", "accelerate>=1.0",
                    "safetensors", "matplotlib", "numpy", "tqdm"], check=True)
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    from datasets import load_dataset
    import transformers
    import datasets
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    kwargs = {"device_map": "auto", "low_cpu_mem_usage": True, "output_loading_info": True}
    print_status("Loading official Qwen3.5-0.8B (text-only CausalLM class) ...")
    try:
        model, loading = Qwen3_5ForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, **kwargs)
    except TypeError:
        model, loading = Qwen3_5ForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, **kwargs)
    if loading.get("error_msgs"):
        raise RuntimeError("Model loading errors: " + str(loading["error_msgs"][:5]))
    critical_missing = [k for k in loading.get("missing_keys", [])
                        if any(s in k.lower() for s in ("embed_tokens", "layers.", "lm_head", "norm.weight"))]
    if critical_missing:
        raise RuntimeError("Critical model weights missing: " + repr(critical_missing[:10]))
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    try:
        model.config.text_config.use_cache = False
    except AttributeError:
        pass
    if model.get_input_embeddings() is None:
        raise RuntimeError("No text embedding layer found")
    input_device = model.get_input_embeddings().weight.device
    if input_device.type == "meta":
        raise RuntimeError("Uninitialized model embedding weights")

    ds = load_dataset(DATASET_ID, DATASET_CONFIG, split=DATASET_SPLIT)
    val_text = "\n\n".join(t if t is not None else "" for t in ds["text"])
    token_ids_all = tok(val_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].contiguous()
    n_validation_all = int(token_ids_all.numel())
    ids = token_ids_all[:min(n_validation_all, MAX_EVAL_TOKENS)].clone()
    T = int(ids.numel())
    if T < 2049 or STRIDE >= MAX_CONTEXT:
        raise RuntimeError("Validation corpus too short for this evaluation protocol")
    del ds, token_ids_all, val_text
    token_hash = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    revision = getattr(model.config, "_commit_hash", None)
    conf = {
        "version": VERSION,
        "model": MODEL_ID,
        "model_commit_if_available": revision,
        "split": DATASET_SPLIT,
        "dataset": f"{DATASET_ID}/{DATASET_CONFIG}",
        "validation_total_tokens": n_validation_all,
        "screening_token_count": T,
        "token_sha256": token_hash,
        "context": MAX_CONTEXT,
        "stride": STRIDE,
        "loss_chunk": LOSS_CHUNK,
        "seed": SEED,
        "dtype": str(dtype),
        "quantization": "signed symmetric per-output-channel; FP32 scales; qmax=7 or 127; fake-quant dequantize back into model dtype",
        "scenarios": "INT8 baseline + one INT4 transformer block at a time; candidate sets + representative individual projections",
        "candidate_k": list(MIXED_CANDIDATE_K),
        "selection_split_warning": "Uses validation split for ranking; confirm final policies on held-out complete test split",
    }
    signature = hashlib.sha256(json.dumps(conf, sort_keys=True).encode("utf-8")).hexdigest()
    conf["signature"] = signature
    conf["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__, "datasets": datasets.__version__}
    conf["gpu"] = torch.cuda.get_device_name(0)
    ROOT = ROOT_BASE / signature[:14]
    ROOT.mkdir(parents=True, exist_ok=True)
    # The folder is signature-specific; stale results from different configs remain separate.
    atomic_json(ROOT / "run_config.json", conf)
    print_status(f"Checkpoint folder: {ROOT}")
    print_status(f"Validation tokens: {T:,} of {n_validation_all:,} available")
    try:
        shutil.copy2(Path(__file__), ROOT / "Task1D_source.py")
    except Exception:
        pass
    if (ROOT / "ERROR.txt").exists():
        (ROOT / "ERROR.txt").unlink()

    # Enumerate exactly the selected nn.Linear layers, preserving Task 1C scope.
    modules = {}
    original = {}
    blocks = defaultdict(list)
    block_kinds = {}
    group_counts = defaultdict(int)
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or module.weight is None or module.weight.ndim != 2:
            continue
        if any(s in name.lower() for s in ("lm_head", "visual", "vision", "image")):
            continue
        g = classify(name)
        b = block_id_from_name(name)
        if g is None or b is None or not module.weight.is_floating_point():
            continue
        modules[name] = module
        blocks[b].append(name)
        original[name] = module.weight.detach().cpu().clone()
        group_counts[g] += 1
        if g != "feed_forward":
            if b in block_kinds and block_kinds[b] != g:
                raise RuntimeError(f"Block {b} contains both Gated DeltaNet and full-attention layers")
            block_kinds[b] = g
    block_list = sorted(blocks)
    expected_blocks = getattr(model.config, "num_hidden_layers", None)
    if expected_blocks is None:
        expected_blocks = getattr(getattr(model.config, "text_config", None), "num_hidden_layers", None)
    if expected_blocks is not None and len(block_list) != int(expected_blocks):
        raise RuntimeError(f"Expected {expected_blocks} transformer blocks, found {len(block_list)}")
    if len(block_list) != 24 or any(b not in block_kinds for b in block_list):
        raise RuntimeError(f"Unexpected architecture: blocks={block_list}, kinds={block_kinds}")
    if sum(group_counts.values()) != 186 or set(group_counts) != {"feed_forward", "gated_attention", "gated_deltanet"}:
        raise RuntimeError(f"Task1C manifest mismatch: {dict(group_counts)}; expected 186 selected Linear modules")

    rows = {}
    total_weights = 0
    total_fp_bytes = 0
    all_int8_bytes = 0
    for name, module in modules.items():
        numel = int(module.weight.numel())
        nrows = int(module.weight.shape[0])
        b = block_id_from_name(name)
        rows[name] = {"block": b, "group": classify(name), "elements": numel, "output_rows": nrows,
                      "shape": list(module.weight.shape)}
        total_weights += numel
        total_fp_bytes += numel * module.weight.element_size()
        all_int8_bytes += numel + nrows * 4
    if total_weights != 497614848:
        raise RuntimeError(f"Selected weight count mismatch vs Task1C: {total_weights}")
    block_bytes_saved = {b: sum(rows[name]["elements"] for name in blocks[b]) / 2.0 for b in block_list}
    module_bytes_saved = {name: rows[name]["elements"] / 2.0 for name in modules}
    manifest = {
        "eligible_linear_module_count": len(modules),
        "selected_linear_weights": total_weights,
        "full_precision_selected_weight_bytes": total_fp_bytes,
        "all_int8_selected_weight_bytes_with_fp32_scales": all_int8_bytes,
        "all_int8_reduction_vs_fp_pct": 100 * (1 - all_int8_bytes / total_fp_bytes),
        "block_count": len(block_list),
        "block_kind": {str(b): block_kinds[b] for b in block_list},
        "block_module_count": {str(b): len(blocks[b]) for b in block_list},
        "block_int4_incremental_bytes_saved": {str(b): block_bytes_saved[b] for b in block_list},
        "group_linear_count": dict(group_counts),
        "module_details": rows,
        "note": "Counts and storage account only for selected linear weights and fp32 per-row scales. INT4 sizes assume ideal 2-per-byte packing, not actual GPU memory or memory-system overhead.",
    }
    atomic_json(ROOT / "module_manifest.json", manifest)
    print_status("Block types: " + repr(dict(block_kinds)))
    print_status(f"Selected linear modules: {len(modules)}; weights: {total_weights:,}")
    print_status("Constructing the all-INT8 dequantized reference state ...")
    for index, (name, module) in enumerate(modules.items(), 1):
        quantize_symmetric(original[name], module.weight, 8)
        if index % 40 == 0:
            print_status(f"INT8 initialization: {index}/{len(modules)}")

    overrides = set()  # names currently changed to INT4 from all-INT8 baseline
    def set_int4(target):
        nonlocal overrides
        target = set(target)
        unknown = target - set(modules)
        if unknown:
            raise RuntimeError("Unknown module in candidate: " + str(sorted(unknown)[:3]))
        for name in sorted(overrides - target):
            quantize_symmetric(original[name], modules[name].weight, 8)
        for name in sorted(target - overrides):
            quantize_symmetric(original[name], modules[name].weight, 4)
        overrides = target

    def scenario(tag, selected):
        """Fully checkpointed, fair paired PPL on identical validation tokens."""
        selected = sorted(set(selected))
        selected_hash = hashlib.sha256(json.dumps(selected).encode()).hexdigest()
        result_file = ROOT / (tag + "_result.json")
        progress_file = ROOT / (tag + "_progress.json")
        cached = read_json(result_file)
        if (cached and cached.get("signature") == signature
            and cached.get("selected_hash") == selected_hash and cached.get("status") == "COMPLETE"):
            print_status(f"SKIP verified {tag}: PPL={cached['ppl']:.6f}")
            return cached
        set_int4(selected)
        checkpoint = read_json(progress_file)
        if checkpoint and checkpoint.get("signature") == signature and checkpoint.get("selected_hash") == selected_hash:
            nll = float(checkpoint["nll_total"])
            count = int(checkpoint["scored_total"])
            prev_end = int(checkpoint["prev_end"])
            next_start = int(checkpoint["next_start"])
            windows = checkpoint["windows"]
            if not (0 <= count <= T - 1 and len(windows) <= math.ceil(T / STRIDE)):
                raise RuntimeError(f"Corrupt checkpoint in {tag}")
            print_status(f"RESUME {tag}: already scored {count:,} tokens")
        else:
            nll = 0.0
            count = 0
            prev_end = 1
            next_start = 0
            windows = []
        t0 = time.time()
        with torch.inference_mode():
            for start in range(next_start, T - 1, STRIDE):
                end = min(start + MAX_CONTEXT, T)
                x = ids[start:end].unsqueeze(0).to(input_device)
                out = model(input_ids=x, use_cache=False, return_dict=True)
                logits = out.logits[0, :-1]
                y = x[0, 1:].to(logits.device)
                first_new = max(0, prev_end - start - 1)
                block_nll = 0.0
                block_count = 0
                for left in range(first_new, int(y.numel()), LOSS_CHUNK):
                    right = min(left + LOSS_CHUNK, int(y.numel()))
                    part = F.cross_entropy(logits[left:right].float(), y[left:right], reduction="sum")
                    block_nll += float(part.item())
                    block_count += right - left
                nll += block_nll
                count += block_count
                prev_end = end
                windows.append({"window": len(windows) + 1, "start": start, "end": end,
                                "scored": block_count, "nll": block_nll})
                del out, logits, y, x
                if len(windows) % CHECKPOINT_EVERY_WINDOWS == 0 or end == T:
                    atomic_json(progress_file, {
                        "signature": signature, "selected_hash": selected_hash,
                        "status": "COMPLETE" if end == T else "IN_PROGRESS",
                        "nll_total": nll, "scored_total": count,
                        "prev_end": prev_end, "next_start": start + STRIDE,
                        "windows": windows,
                    })
                    print_status(f"{tag}: {count:,}/{T - 1:,} predictions scored")
                if end == T:
                    break
        if count != T - 1:
            raise RuntimeError(f"Incomplete coverage for {tag}: {count} vs {T-1}")
        saved_bytes = sum(module_bytes_saved[name] for name in selected)
        estimated_bytes = int(round(all_int8_bytes - saved_bytes))
        result = {
            "tag": tag, "status": "COMPLETE", "signature": signature,
            "selected_hash": selected_hash, "int4_module_names": selected,
            "int4_module_count": len(selected),
            "selected_weight_bytes": estimated_bytes,
            "additional_bytes_saved_vs_all_int8": saved_bytes,
            "selected_weight_reduction_vs_fp_pct": 100 * (1 - estimated_bytes / total_fp_bytes),
            "ppl": math.exp(nll / count),
            "mean_ce_nats": nll / count, "nll_total": nll,
            "scored_tokens": count, "window_count": len(windows),
            "windows": windows,
            "duration_this_invocation_sec": round(time.time() - t0, 2),
        }
        atomic_json(result_file, result)
        zip_outputs(ROOT, OUTPUT_ZIP)
        print_status(f"DONE {tag}: PPL={result['ppl']:.6f}, stored in Drive")
        return result

    # I: same-split all-INT8 baseline; never compare against Task1C PPL
    baseline = scenario("all_int8_validation_screen", [])
    results = {}
    for i, b in enumerate(block_list, 1):
        tag = f"block_{b:02d}_int4_only"
        print_status(f"\nBLOCK SENSITIVITY {i}/{len(block_list)} — transformer block {b}")
        outcome = scenario(tag, blocks[b])
        saved_mb = block_bytes_saved[b] / 1e6
        delta_ce = outcome["mean_ce_nats"] - baseline["mean_ce_nats"]
        results[b] = {
            "block": b, "kind": block_kinds[b],
            "linear_module_count": len(blocks[b]),
            "weights": sum(rows[n]["elements"] for n in blocks[b]),
            "saved_MB_vs_int8": saved_mb,
            "ppl": outcome["ppl"],
            "delta_ppl_vs_int8": outcome["ppl"] - baseline["ppl"],
            "relative_ppl_pct_vs_int8": 100 * (outcome["ppl"] / baseline["ppl"] - 1),
            "delta_cross_entropy_nats": delta_ce,
            "ce_increase_per_saved_MB": delta_ce / max(saved_mb, 1e-12),
        }
        atomic_json(ROOT / "block_screen_partial.json", {
            "status": "IN_PROGRESS", "completed_blocks": len(results), "total_blocks": len(block_list),
            "baseline_ppl": baseline["ppl"], "block_results": list(results.values()),
        })
    if len(results) != 24:
        raise RuntimeError("Not all transformer blocks were scored")

    def score_for_rank(r):
        # Negative deltas are possible and are retained, not clipped.
        return (r["ce_increase_per_saved_MB"], r["block"])

    ranked = sorted(results.values(), key=score_for_rank)
    with (ROOT / "block_sensitivity.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ranked[0].keys()) + ["rank_by_ce_per_MB"])
        writer.writeheader()
        for rank, record in enumerate(ranked, 1):
            writer.writerow({**record, "rank_by_ce_per_MB": rank})

    # II: test whether single-block scores combine; no assumption of additivity.
    candidate_results = []
    for k in MIXED_CANDIDATE_K:
        chosen_blocks = sorted(r["block"] for r in ranked[:k])
        target = [name for b in chosen_blocks for name in blocks[b]]
        tag = f"candidate_top_{k:02d}_blocks"
        outcome = scenario(tag, target)
        candidate_results.append({
            "candidate": tag, "chosen_blocks": ",".join(map(str, chosen_blocks)),
            "k_blocks": k, "ppl": outcome["ppl"],
            "ppl_relative_increase_vs_int8_pct": 100 * (outcome["ppl"] / baseline["ppl"] - 1),
            "delta_ce_vs_int8": outcome["mean_ce_nats"] - baseline["mean_ce_nats"],
            "selected_weight_storage_MB": outcome["selected_weight_bytes"] / 1e6,
            "selected_weight_reduction_vs_fp_pct": outcome["selected_weight_reduction_vs_fp_pct"],
        })
        atomic_json(ROOT / "mixed_candidates_partial.json", {"candidates": candidate_results})
    with (ROOT / "mixed_candidates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(candidate_results[0].keys()))
        writer.writeheader()
        writer.writerows(candidate_results)

    # III: test individual projections in representative lowest-cost blocks of BOTH architecture types.
    # Ranking is learned only on WikiText-2 validation. These are exploratory checks.
    probe_blocks = []
    for kind in PROBE_ARCH_CATEGORIES:
        eligible = [r for r in ranked if r["kind"] == kind]
        if not eligible:
            raise RuntimeError(f"No blocks of kind {kind} available")
        probe_blocks.append(eligible[0]["block"])
    # Also probe one other high-rank block if it is distinct from the chosen two.
    for row in ranked:
        if row["block"] not in probe_blocks:
            probe_blocks.append(row["block"])
            break
    projection_rows = []
    for b in probe_blocks:
        candidates = sorted(blocks[b], key=lambda name: (-rows[name]["elements"], name))
        for name in candidates[:PROJECTIONS_PER_CHOSEN_BLOCK]:
            safe_tag = f"projection_block{b:02d}_{len(projection_rows):02d}"
            outcome = scenario(safe_tag, [name])
            projection_rows.append({
                "module_name": name, "block": b, "group": rows[name]["group"],
                "weights": rows[name]["elements"],
                "saved_MB": module_bytes_saved[name] / 1e6,
                "ppl": outcome["ppl"],
                "delta_cross_entropy_nats_vs_int8": outcome["mean_ce_nats"] - baseline["mean_ce_nats"],
                "ppl_relative_change_pct_vs_int8": 100 * (outcome["ppl"] / baseline["ppl"] - 1),
            })
            atomic_json(ROOT / "projection_partial.json", {"results": projection_rows})
    if projection_rows:
        with (ROOT / "projection_sensitivity.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(projection_rows[0].keys()))
            writer.writeheader()
            writer.writerows(projection_rows)

    # IV: representative weight export for later RTL numerical checks.
    # All prior 24 block, 3 candidate and 9 projection results load from signature-matched Drive checkpoints.
    # Export channel scales computed from the FULL original output rows, not cropped subvectors.
    sample_module = projection_rows[0]["module_name"] if projection_rows else blocks[ranked[0]["block"]][0]
    sample = original[sample_module].float()
    rows_n = min(16, int(sample.shape[0]))
    cols_n = min(64, int(sample.shape[1]))
    w = sample[:rows_n]
    maxabs = w.abs().amax(dim=1, keepdim=True)
    scale4 = (maxabs / 7).clamp_min(1e-12)
    scale8 = (maxabs / 127).clamp_min(1e-12)
    q4 = torch.round(w / scale4).clamp(-7, 7).to(torch.int8)[:, :cols_n].cpu().numpy()
    q8 = torch.round(w / scale8).clamp(-127, 127).to(torch.int8)[:, :cols_n].cpu().numpy()
    q4_flat = q4.reshape(-1).astype(np.int16)
    if q4_flat.size % 2:
        q4_flat = np.pad(q4_flat, (0, 1))
    packed4 = (((q4_flat[1::2] & 15) << 4) | (q4_flat[0::2] & 15)).astype(np.uint8)
    # FIX: uint8 subtraction wraps (e.g. 15-16 becomes 255). Widen BEFORE sign-extension.
    nib_low = (packed4 & 0x0F).astype(np.int16)
    nib_high = ((packed4 >> 4) & 0x0F).astype(np.int16)
    sign_low = np.where(nib_low >= 8, nib_low - 16, nib_low)
    sign_high = np.where(nib_high >= 8, nib_high - 16, nib_high)
    unpacked = np.column_stack((sign_low, sign_high)).reshape(-1)[:q4.size].reshape(q4.shape)
    if not np.array_equal(unpacked, q4):
        raise RuntimeError("Hardware export INT4 sign/packing round trip FAILED")
    np.savez_compressed(ROOT / "rtl_numerical_vectors.npz", int4=q4, int8=q8,
                        scale4=scale4[:rows_n].cpu().numpy().reshape(-1),
                        scale8=scale8[:rows_n].cpu().numpy().reshape(-1),
                        packed_int4_low_nibble_first=packed4)
    (ROOT / "int4_packed_low_nibble_first.hex").write_text(
        "\n".join(f"{int(x):02x}" for x in packed4) + "\n", encoding="ascii")
    atomic_json(ROOT / "rtl_vector_metadata.json", {
        "source_module": sample_module, "shape": [rows_n, cols_n],
        "int4": "signed symmetric q in [-7, 7]; two's-complement 4-bit; packed byte = (q1&15)<<4 | (q0&15)",
        "scales": "fp32 per full output row, before cropping to first 64 columns",
        "status": "reference quantization TEST VECTORS only; NOT RTL simulation or native integer inference",
    })

    # V: figures using line and scatter views (no bar plots).
    by_block = [results[b] for b in block_list]
    fig, ax = plt.subplots(figsize=(11, 5))
    for kind, marker in (("gated_deltanet", "o"), ("gated_attention", "s")):
        group = [r for r in by_block if r["kind"] == kind]
        ax.plot([r["block"] for r in group],
                [r["delta_cross_entropy_nats"] for r in group],
                marker=marker, linestyle="None", label=kind)
    ax.plot([r["block"] for r in by_block],
            [r["delta_cross_entropy_nats"] for r in by_block],
            linewidth=1, alpha=0.45)
    ax.axhline(0, linewidth=1)
    ax.set_xlabel("Transformer block index")
    ax.set_ylabel("Cross-entropy change vs all INT8 (nats/token)")
    ax.set_title("Task 1D: one-block-at-a-time INT4 accuracy sensitivity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "block_sensitivity_curve.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter([all_int8_bytes / 1e6], [baseline["ppl"]], s=85, label="All INT8 reference")
    for r in candidate_results:
        ax.scatter([r["selected_weight_storage_MB"]], [r["ppl"]], s=70,
                   label=f"{r['k_blocks']} INT4 blocks")
        ax.annotate(f"{r['k_blocks']} blocks", (r["selected_weight_storage_MB"], r["ppl"]),
                    xytext=(5, 6), textcoords="offset points")
    ax.set_xlabel("Selected linear-weight storage (MB, ideal packed estimate)")
    ax.set_ylabel("Validation screening perplexity")
    ax.set_title("Task 1D: mixed-precision accuracy-storage candidates")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "mixed_precision_tradeoff.png", dpi=170)
    plt.close(fig)

    report = {
        "status": "TASK_1D_VALIDATION_SCREEN_COMPLETE",
        "signature": signature,
        "model": MODEL_ID,
        "split": DATASET_SPLIT,
        "screening_tokens": T,
        "baseline_int8_ppl": baseline["ppl"],
        "baseline_int8_ce_nats": baseline["mean_ce_nats"],
        "block_sensitivity_ranked": ranked,
        "mixed_candidates": candidate_results,
        "projection_probes": projection_rows,
        "scope": "24 transformer block ablations and selected module-level probes; per-output-channel INT4/INT8 fake-quantization",
        "caveats": [
            "Validation SUBSET screening only. Do not report these numbers as full WikiText-2 test PPL.",
            "Task 1C results used WikiText-2 TEST subset and cannot be numerically compared to this different validation subset.",
            "Individual block rankings are NOT additive; combined candidates are directly evaluated.",
            "No search-wide held-out guarantee; choose policy on validation, freeze, then check on the entire TEST split.",
            "Storage assumes ideal INT4 nibble packing and FP32 per-channel scales. Not measured runtime VRAM or energy.",
            "Fake quantization reconstructs weights in BF16/FP16; native INT8/INT4 kernels and activation quantization not evaluated.",
            "No RTL synthesis, Yosys PPA, or physical hardware power evidence in Task 1D.",
            "Class rubric specifies DC and Qwen3-0.8B; Yosys and Qwen3.5-0.8B substitutions still need lecturer approval.",
        ],
    }
    atomic_json(ROOT / "results.json", report)
    (ROOT / "README_RESULTS.txt").write_text(
        "TASK 1D — Qwen3.5-0.8B layer-wise precision screening\n"
        "Selection dataset: WikiText-2 raw VALIDATION, first 6144 tokens (not full validation).\n"
        "24 one-block INT4 perturbations from all-INT8 baseline; automatically selected combined policies; representative single projections.\n"
        "Signed symmetric per-output-channel rounding, FP32 scales, dequantized weights for FLOATING POINT model inference.\n"
        "Saved .csv and .json results, plots, and INT4/INT8 signed-weight numerical samples for later RTL testing.\n"
        "ONLY after selection, freeze policies and validate against complete held-out WikiText-2 TEST data.\n"
        "Auto-resume uses signature-specific Google Drive checkpoint folders.\n",
        encoding="utf-8"
    )
    zip_outputs(ROOT, OUTPUT_ZIP)
    print_status("\n" + "=" * 70)
    print_status("TASK 1D COMPLETE")
    print_status(f"All-INT8 PPL (validation screen): {baseline['ppl']:.6f}")
    for r in ranked[:8]:
        print_status(f"Low-cost block {r['block']:02d} ({r['kind']}): deltaCE={r['delta_cross_entropy_nats']:+.6g}, saved={r['saved_MB_vs_int8']:.2f} MB")
    for r in candidate_results:
        print_status(f"{r['candidate']}: PPL={r['ppl']:.6f}, theoretical storage={r['selected_weight_storage_MB']:.1f} MB")
    print_status("Result ZIP: " + str(OUTPUT_ZIP))
    print_status("Persistent checkpoints: " + str(ROOT))
    return ROOT


if __name__ == "__main__":
    try:
        final_root = main()
    except BaseException as e:
        exc = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        # Preserve whatever the current call produced (signature-specific subfolder).
        search_base = ROOT_BASE if ROOT_BASE.exists() else FALLBACK_ROOT
        candidate_dirs = sorted((p for p in search_base.glob("*") if p.is_dir()),
                                key=lambda p: p.stat().st_mtime, reverse=True) if search_base.exists() else []
        dest = candidate_dirs[0] if candidate_dirs else FALLBACK_ROOT
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "ERROR.txt").write_text(exc, encoding="utf-8")
        zip_outputs(dest, OUTPUT_ZIP)
        print_status("\nTASK 1D STOPPED. Diagnostic and partial results saved in ZIP:")
        print_status(exc[-2800:])
        try:
            from google.colab import files
            files.download(str(OUTPUT_ZIP))
        except Exception as dl_e:
            print_status("ZIP saved locally but browser download failed: " + repr(dl_e))
        raise
    else:
        try:
            from google.colab import files
            files.download(str(OUTPUT_ZIP))
            print_status("Browser ZIP download triggered.")
        except ImportError:
            print_status("Local environment: ZIP is available at " + str(OUTPUT_ZIP))
        except Exception as dl_e:
            print_status("Automatic download not triggered: " + repr(dl_e))
            print_status("ZIP is available in Google Drive checkpoint folder and at " + str(OUTPUT_ZIP))
