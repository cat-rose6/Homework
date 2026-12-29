"""Task 1E: frozen Qwen3.5-0.8B policies, full WikiText-2 TEST comparison.

Reproduces the signed per-output-channel INT4/INT8 fake-quantization from
Tasks 1C/1D, comparing full-precision, all-INT8, and two frozen hybrid policies.
Policies are fixed using only Task 1D validation-screen results; NO policy
selection is performed on the test set. Checkpoints and auto-download included.
This is not native integer inference or a measured Yosys power/area result.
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

VERSION = "task1e_frozen_full_wikitext2_test_v1"
MODEL_ID = "Qwen/Qwen3.5-0.8B"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_SPLIT = "test"  # Frozen policies only; no selection on TEST
MAX_EVAL_TOKENS = 1000000000  # >= the full test size: evaluate every token
MAX_CONTEXT = 2048
STRIDE = 512
LOSS_CHUNK = 16
SEED = 2026
CHECKPOINT_EVERY_WINDOWS = 3
MIXED_CANDIDATE_K = (4, 8, 12)
PROBE_ARCH_CATEGORIES = ("gated_attention", "gated_deltanet")
PROJECTIONS_PER_CHOSEN_BLOCK = 3
ROOT_BASE = Path("/content/drive/MyDrive/Qwen35_Task1E_Frozen_Full_Test")
FALLBACK_ROOT = Path("/content/Qwen35_Task1E_Frozen_Full_Test")
OUTPUT_ZIP = Path("/content/Qwen35_Task1E_Frozen_Full_Test_Results.zip")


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
    print_status("TASK 1E — FROZEN POLICIES ON COMPLETE WIKITEXT-2 TEST")
    print_status("=" * 70)
    print_status("GPU: " + torch.cuda.get_device_name(0))
    print_status("Dataset: WikiText-2 TEST split (frozen policies; no tuning)")
    print_status("Evaluation budget: FULL WikiText-2 TEST; no token cap")
    print_status("FAKE quantization: integer-representable weights, dequantized float compute")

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
        "test_total_tokens": n_validation_all,
        "test_token_count": T,
        "token_sha256": token_hash,
        "context": MAX_CONTEXT,
        "stride": STRIDE,
        "loss_chunk": LOSS_CHUNK,
        "seed": SEED,
        "dtype": str(dtype),
        "quantization": "signed symmetric per-output-channel; FP32 scales; qmax=7 or 127; fake-quant dequantize back into model dtype",
        "scenarios": "frozen FP16/BF16, all INT8, 4 INT4 blocks, 8 INT4 blocks",
        "frozen_candidate_blocks": {"mixed04": [3, 8, 9, 13], "mixed08": [3, 8, 9, 12, 13, 16, 17, 18]},
        "selection_split_warning": "Frozen policies from Task 1D validation; TEST used before in Task 1B/1C; NOT untouched",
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
    print_status(f"TEST tokens: {T:,} of {n_validation_all:,} available")
    try:
        shutil.copy2(Path(__file__), ROOT / "Task1E_source.py")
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

    # Policies are FROZEN from previously uploaded Task 1D results.
    # Exact INT4 module sets must reproduce their candidate SHA256 hashes.
    frozen_policies = {
        "mixed04": [3, 8, 9, 13],
        "mixed08": [3, 8, 9, 12, 13, 16, 17, 18],
    }
    frozen_hashes = {
        "mixed04": "5ccbef3527ef6e262f2f62f0839041942edb9a316dadee7542cb5c5dc37c6915",
        "mixed08": "2c580b7c4b2b550827cfe56dd0dc441eee466ed7fbe3dc5e426fc5ed66989789",
    }
    frozen_modules = {}
    for tag, b_ids in frozen_policies.items():
        group = sorted({n for b in b_ids for n in blocks[b]})
        actual_hash = hashlib.sha256(json.dumps(group).encode()).hexdigest()
        if actual_hash != frozen_hashes[tag]:
            raise RuntimeError(f"Frozen {tag} module manifest changed! "
                               f"Expected {frozen_hashes[tag]}, got {actual_hash}")
        frozen_modules[tag] = group
    print_status("Task 1D frozen candidates verified by exact module-list SHA256")

    current_bits = {name: 16 for name in modules}  # original checkpoint is FP16 or BF16

    def set_precision(base_bits, int4_names):
        selected = set(int4_names)
        if base_bits not in (8, 16):
            raise ValueError("Bad base precision")
        if selected and base_bits != 8:
            raise ValueError("INT4 layer overrides require all-INT8 base")
        if not selected <= modules.keys():
            raise ValueError("Frozen candidate references an unknown module")
        changed = 0
        with torch.no_grad():
            for name, module in modules.items():
                desired_bits = 4 if name in selected else base_bits
                if current_bits[name] == desired_bits:
                    continue
                if desired_bits == 16:
                    module.weight.copy_(original[name].to(device=module.weight.device,
                                                           dtype=module.weight.dtype))
                else:
                    quantize_symmetric(original[name], module.weight, desired_bits)
                current_bits[name] = desired_bits
                changed += 1
        print_status(f"Precision policy: base={base_bits}, INT4 modules={len(selected)}, "
                     f"modules rewritten={changed}")

    def scenario(tag, base_bits, int4_names):
        selected = sorted(set(int4_names))
        selected_hash = hashlib.sha256(json.dumps(selected).encode()).hexdigest()
        policy_hash = hashlib.sha256(json.dumps({
            "tag": tag, "base_bits": base_bits, "modules": selected
        }, sort_keys=True).encode()).hexdigest()
        result_file = ROOT / (tag + "_result.json")
        progress_file = ROOT / (tag + "_progress.json")
        cached = read_json(result_file)
        if (cached and cached.get("signature") == signature
            and cached.get("policy_hash") == policy_hash
            and cached.get("status") == "COMPLETE"
            and cached.get("scored_tokens") == T - 1
            and math.isclose(math.exp(cached["nll_total"] / cached["scored_tokens"]),
                             cached["ppl"], rel_tol=1e-10)):
            print_status(f"SKIP completed {tag}: PPL={cached['ppl']:.6f}")
            return cached
        set_precision(base_bits, selected)
        checkpoint = read_json(progress_file)
        if (checkpoint and checkpoint.get("signature") == signature
            and checkpoint.get("policy_hash") == policy_hash):
            nll = float(checkpoint["nll_total"])
            count = int(checkpoint["scored_total"])
            prev_end = int(checkpoint["prev_end"])
            next_start = int(checkpoint["next_start"])
            windows = checkpoint["windows"]
            if not (0 <= count <= T - 1 and len(windows) <= math.ceil(T / STRIDE)
                    and 0 <= next_start <= T and next_start % STRIDE == 0
                    and len(windows) == len({w['window'] for w in windows})):
                raise RuntimeError(f"Malformed checkpoint in {tag}")
            print_status(f"RESUME {tag}: {count:,} predictions already scored")
        else:
            nll, count, prev_end, next_start, windows = 0.0, 0, 1, 0, []
        t0 = time.time()
        model.eval()
        with torch.inference_mode():
            for start in range(next_start, T - 1, STRIDE):
                end = min(start + MAX_CONTEXT, T)
                x = ids[start:end].unsqueeze(0).to(input_device)
                out = model(input_ids=x, use_cache=False, return_dict=True)
                logits = out.logits[0, :-1]
                y = x[0, 1:].to(logits.device)
                first_new = max(0, prev_end - start - 1)
                block_nll, block_count = 0.0, 0
                for left in range(first_new, int(y.numel()), LOSS_CHUNK):
                    right = min(left + LOSS_CHUNK, int(y.numel()))
                    block_nll += float(F.cross_entropy(
                        logits[left:right].float(), y[left:right],
                        reduction="sum").item())
                    block_count += right - left
                nll += block_nll
                count += block_count
                prev_end = end
                windows.append({"window": len(windows) + 1, "start": start,
                                "end": end, "scored": block_count, "nll": block_nll})
                del out, logits, y, x
                if len(windows) % CHECKPOINT_EVERY_WINDOWS == 0 or end == T:
                    atomic_json(progress_file, {
                        "signature": signature, "policy_hash": policy_hash,
                        "status": "COMPLETE" if end == T else "IN_PROGRESS",
                        "nll_total": nll, "scored_total": count,
                        "prev_end": prev_end, "next_start": start + STRIDE,
                        "windows": windows,
                    })
                    print_status(f"{tag}: {count:,}/{T-1:,} predictions, "
                                 f"PPL so far={math.exp(nll/count):.5f}")
                if end == T:
                    break
        if count != T - 1:
            raise RuntimeError(f"Incomplete coverage for {tag}: {count} vs {T - 1}")
        if not math.isclose(sum(w['nll'] for w in windows), nll, rel_tol=1e-9, abs_tol=0.005):
            raise RuntimeError("Window loss totals inconsistent")
        if sum(w['scored'] for w in windows) != count:
            raise RuntimeError("Window count totals inconsistent")
        saved_bytes = sum(module_bytes_saved[name] for name in selected)
        est_bytes = (total_fp_bytes if base_bits == 16
                     else int(round(all_int8_bytes - saved_bytes)))
        result = {
            "tag": tag, "status": "COMPLETE", "signature": signature,
            "policy_hash": policy_hash, "base_bits": base_bits,
            "int4_blocks": frozen_policies.get(tag, []),
            "int4_module_names": selected,
            "int4_module_count": len(selected),
            "selected_weight_bytes": est_bytes,
            "selected_weight_reduction_vs_fp_pct": 100 * (1 - est_bytes / total_fp_bytes),
            "ppl": math.exp(nll / count),
            "mean_ce_nats": nll / count,
            "nll_total": nll,
            "scored_tokens": count,
            "window_count": len(windows),
            "windows": windows,
            "duration_this_invocation_sec": round(time.time() - t0, 2),
        }
        atomic_json(result_file, result)
        zip_outputs(ROOT, OUTPUT_ZIP)
        print_status(f"DONE {tag}: PPL={result['ppl']:.6f}, "
                     f"estimated selected-weight storage={est_bytes/1e6:.2f} MB")
        return result

    # Frozen TEST phase. No extra candidates or ranking are created from TEST losses.
    outcomes = {}
    for tag, base_bits, selection in [
        ("original_fp", 16, []),
        ("all_int8", 8, []),
        ("mixed04", 8, frozen_modules["mixed04"]),
        ("mixed08", 8, frozen_modules["mixed08"]),
    ]:
        print_status("\n" + "=" * 68)
        print_status(f"RUN TEST POLICY {tag} (no hyperparameter tuning)")
        outcomes[tag] = scenario(tag, base_bits, selection)
    expected = T - 1
    assert all(v["scored_tokens"] == expected for v in outcomes.values())
    for key in ["all_int8", "mixed04", "mixed08"]:
        outcomes[key]["relative_ppl_vs_fp_pct"] = (
            100 * (outcomes[key]["ppl"] / outcomes["original_fp"]["ppl"] - 1))

    report = {
        "status": "TASK_1E_FROZEN_FULL_TEST_COMPLETE",
        "model": MODEL_ID,
        "dataset": f"{DATASET_ID}/{DATASET_CONFIG}/{DATASET_SPLIT}",
        "signature": signature, "token_sha256": token_hash,
        "total_tokens": T, "scored_predictions": expected,
        "context": MAX_CONTEXT, "stride": STRIDE,
        "frozen_policies": frozen_policies,
        "frozen_module_hashes_from_task1d": frozen_hashes,
        "results": outcomes,
        "caveats": [
            "Candidates preselected on Task 1D WikiText-2 validation subset, not optimized on this test run.",
            "The test set was already accessed during Task 1B/1C exploratory work; this is not a completely untouched research benchmark.",
            "Weights are symmetrically quantized per output channel, then dequantized for floating-point inference (fake quantization).",
            "Estimated weight storage excludes model components outside selected linear layers and physical accelerator memory overhead.",
            "No native INT4/INT8 GPU kernels, RTL latency, Yosys hardware power or measured energy efficiency yet.",
            "Assignment officially names Qwen3-0.8B and DC. Qwen3.5-0.8B and Yosys substitutions require lecturer approval.",
        ],
    }
    atomic_json(ROOT / "results.json", report)
    with (ROOT / "policy_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["policy", "ppl", "ce_nats_per_token", "ppl_increase_vs_fp_pct",
                      "selected_weight_storage_MB", "selected_weight_reduction_vs_fp_pct", "scored_tokens"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for k, v in outcomes.items():
            writer.writerow({"policy": k, "ppl": v["ppl"],
                             "ce_nats_per_token": v["mean_ce_nats"],
                             "ppl_increase_vs_fp_pct": 100 * (v["ppl"] / outcomes["original_fp"]["ppl"] - 1),
                             "selected_weight_storage_MB": v["selected_weight_bytes"] / 1e6,
                             "selected_weight_reduction_vs_fp_pct": v["selected_weight_reduction_vs_fp_pct"],
                             "scored_tokens": v["scored_tokens"]})
    fig, ax = plt.subplots(figsize=(8, 5))
    for k, v in outcomes.items():
        x = v["selected_weight_bytes"] / 1e6
        y = v["ppl"]
        ax.scatter([x], [y], s=85)
        ax.annotate(k, (x, y), xytext=(6, 6), textcoords="offset points")
    ax.set_xlabel("Estimated selected-linear-weight storage (MB)")
    ax.set_ylabel("Perplexity (lower better)")
    ax.set_title("Task 1E: frozen INT4/INT8 policies on full WikiText-2 test")
    fig.tight_layout()
    fig.savefig(ROOT / "accuracy_storage_tradeoff.png", dpi=160)
    plt.close(fig)
    (ROOT / "README_RESULTS.txt").write_text(
        "TASK 1E: Frozen-policy comparison on FULL WikiText-2 TEST\n"
        "Four policies: original, all INT8, 4 INT4 blocks, 8 INT4 blocks.\n"
        "Exact INT4 module sets were frozen from the uploaded Task 1D validation screen.\n"
        "Predictions on the same tokens, sliding-window protocol, and model checkpoint.\n"
        "Per-output-channel fake quantization; no native integer inference or hardware measurements.\n"
        "Test data were explored earlier in Task 1B/1C, so this is not a strictly untouched test set.\n"
        "Checkpoints saved in Google Drive. Please preserve raw JSON with the results ZIP.\n",
        encoding="utf-8"
    )
    zip_outputs(ROOT, OUTPUT_ZIP)
    print_status("\nTASK 1E COMPLETE — ALL FROZEN POLICIES TESTED")
    for k, v in outcomes.items():
        print_status(f"{k}: PPL={v['ppl']:.6f}, storage={v['selected_weight_bytes']/1e6:.1f} MB")
    print_status(f"Final result ZIP: {OUTPUT_ZIP}")
    print_status(f"Google Drive checkpoints: {ROOT}")
    return ROOT


if __name__ == "__main__":
    try:
        final_root = main()
    except BaseException as e:
        exc = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        search_base = ROOT_BASE if ROOT_BASE.exists() else FALLBACK_ROOT
        candidate_dirs = sorted((p for p in search_base.glob("*") if p.is_dir()),
                                key=lambda p: p.stat().st_mtime, reverse=True) if search_base.exists() else []
        dest = candidate_dirs[0] if candidate_dirs else FALLBACK_ROOT
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "ERROR.txt").write_text(exc, encoding="utf-8")
        zip_outputs(dest, OUTPUT_ZIP)
        print_status("TASK 1E STOPPED: diagnostic and partial results saved in ZIP")
        print_status(exc[-2800:])
        try:
            from google.colab import files
            files.download(str(OUTPUT_ZIP))
        except Exception as dl_e:
            print_status("Results saved but browser download failed: " + repr(dl_e))
        raise
    else:
        try:
            from google.colab import files
            files.download(str(OUTPUT_ZIP))
            print_status("Browser result ZIP download triggered.")
        except ImportError:
            print_status("Local result ZIP: " + str(OUTPUT_ZIP))
        except Exception as dl_e:
            print_status("Automatic download not triggered: " + repr(dl_e))
            print_status("ZIP still saved at " + str(OUTPUT_ZIP))
