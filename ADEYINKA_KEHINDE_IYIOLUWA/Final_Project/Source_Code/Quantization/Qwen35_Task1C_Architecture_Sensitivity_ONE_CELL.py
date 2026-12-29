"""Task 1C: architecture-group INT4/INT8 sensitivity screening.

Colab GPU required. Run via Colab launcher or copy the whole file into one cell.
Saves resumable per-window/per-scenario results to Google Drive and downloads ZIP.
No physical INT4/INT8 kernel, hardware PPA, or original novelty claims.
"""

import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path

MODEL_ID = "Qwen/Qwen3.5-0.8B"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_SPLIT = "test"
MAX_CONTEXT = 2048
STRIDE = 512
MAX_EVAL_TOKENS = 16384  # SCREENING, not full test. Confirm candidates later on all 297,193 tokens.
SEED = 2026
CHECKPOINT_EVERY = 5
LOSS_CHUNK = 16
VERSION = "task1c_group_int4_int8_screen_v1"
ROOT = Path("/content/drive/MyDrive/Qwen35_Task1C_Architecture_Sensitivity")
OUTPUT_ZIP = Path("/content/Qwen35_Task1C_Architecture_Sensitivity_Results.zip")
GROUPS = ("feed_forward", "gated_attention", "gated_deltanet")

# Fair paired designs: exact same tokens and PPL procedure for each condition.
SCENARIOS = {
    "reference_fp": {},
    "int8_all": {g: 8 for g in GROUPS},
    "int4_all": {g: 4 for g in GROUPS},
    "int4_ffn_only": {"feed_forward": 4},
    "int4_attention_only": {"gated_attention": 4},
    "int4_deltanet_only": {"gated_deltanet": 4},
    "mixed_int4_ffn_int8_rest": {"feed_forward": 4, "gated_attention": 8, "gated_deltanet": 8},
    "mixed_int4_attention_int8_rest": {"feed_forward": 8, "gated_attention": 4, "gated_deltanet": 8},
    "mixed_int4_deltanet_int8_rest": {"feed_forward": 8, "gated_attention": 8, "gated_deltanet": 4},
}


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def classify(name):
    name = name.lower()
    if ".linear_attn." in name or ".linear_attention." in name:
        return "gated_deltanet"
    if ".self_attn." in name or ".full_attention." in name:
        return "gated_attention"
    if ".mlp." in name or ".ffn." in name:
        return "feed_forward"
    return None


def zip_results(root, target):
    if not root.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(root.glob("*")):
            if p.is_file() and p.suffix in (".json", ".csv", ".txt", ".png"):
                z.write(p, p.name)


def main():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU not found. In Google Colab choose Runtime > Change runtime type > T4 GPU.")

    random.seed(SEED)
    torch.manual_seed(SEED)
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
    except ImportError:
        print("Not in Colab: using local /content output directory")
    except Exception as e:
        print("Google Drive unavailable; temporary output only:", repr(e))

    global ROOT
    if not Path("/content/drive/MyDrive").exists():
        ROOT = Path("/content/Qwen35_Task1C_Architecture_Sensitivity")
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / "ERROR.txt").exists():
        (ROOT / "ERROR.txt").unlink()

    print("\nTASK 1C — ARCHITECTURE-GROUP INT4/INT8 SENSITIVITY SCREEN")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Screening token budget:", MAX_EVAL_TOKENS)
    print("Checkpoints:", ROOT)
    print("Installing model and dataset dependencies...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                    "transformers>=5.2.0", "accelerate", "datasets", "safetensors",
                    "matplotlib", "tqdm"], check=True)

    from datasets import load_dataset
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    from torch import nn
    from torch.nn import functional as F
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import transformers
    import datasets

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    print("Loading official Qwen3.5 text-only causal LM...")
    kwargs = dict(device_map="auto", low_cpu_mem_usage=True, output_loading_info=True)
    try:
        model, loading = Qwen3_5ForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, **kwargs)
    except TypeError:
        model, loading = Qwen3_5ForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, **kwargs)
    errors = loading.get("error_msgs", [])
    if errors:
        raise RuntimeError("Model loading errors: " + repr(errors[:8]))
    missing = loading.get("missing_keys", [])
    critical_missing = [k for k in missing if any(t in k.lower() for t in ("embed_tokens", "layers.", "lm_head", "norm.weight"))]
    if critical_missing:
        raise RuntimeError("Missing critical weights: " + repr(critical_missing[:8]))
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    try:
        model.config.text_config.use_cache = False
    except Exception:
        pass
    emb = model.get_input_embeddings()
    if emb is None or emb.weight.device.type == "meta":
        raise RuntimeError("Text embeddings not loaded")
    input_device = emb.weight.device

    print("Loading WikiText-2 raw test tokens...")
    ds = load_dataset(DATASET_ID, DATASET_CONFIG, split=DATASET_SPLIT)
    text = "\n\n".join(x if x is not None else "" for x in ds["text"])
    ids_all = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].contiguous()
    available = int(ids_all.numel())
    ids = ids_all[:min(available, MAX_EVAL_TOKENS)]
    T = len(ids)
    if T < 2 or STRIDE >= MAX_CONTEXT:
        raise RuntimeError("Invalid token count or stride")
    del ids_all, ds, text

    # Stable signature permits exact resumability; each scenario has its own checkpoint.
    config = {
        "run_version": VERSION,
        "checkpoint": MODEL_ID,
        "dataset": f"{DATASET_ID}/{DATASET_CONFIG}/{DATASET_SPLIT}",
        "token_count_screened": T,
        "available_test_tokens": available,
        "max_context": MAX_CONTEXT,
        "stride": STRIDE,
        "add_special_tokens": False,
        "reference_dtype": str(dtype),
        "weight_quantization": "symmetric signed per-output-channel, qmax=2^(bits-1)-1, qmin=-qmax",
        "execution": "fake quantization only: integer weight codes dequantized to floating point before forward pass",
        "scenarios": SCENARIOS,
        "seed": SEED,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config["signature"] = signature
    atomic_json(ROOT / "run_config.json", config)

    print("Saving original linear weights to CPU once for exact restoration...")
    modules = []
    orig = {}
    per_group_count = {g: 0 for g in GROUPS}
    per_group_layers = {g: 0 for g in GROUPS}
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if any(s in name.lower() for s in ("lm_head", "visual", "vision", "image")):
            continue
        g = classify(name)
        if g is None or module.weight is None or module.weight.ndim != 2:
            continue
        if not module.weight.is_floating_point():
            continue
        per_group_count[g] += module.weight.numel()
        per_group_layers[g] += 1
        modules.append((name, g, module))
        orig[name] = module.weight.detach().cpu().clone()

    if not modules or any(per_group_layers[g] == 0 for g in GROUPS):
        raise RuntimeError(f"Incorrect or missing group classification: {per_group_layers}")
    print("Model linear layers by group:", per_group_layers)
    print("Weight values by group:", per_group_count)
    atomic_json(ROOT / "group_manifest.json", {
        "group_layer_counts": per_group_layers,
        "group_weight_counts": per_group_count,
        "weight_bytes_original": sum(m.weight.numel() * m.weight.element_size() for _, _, m in modules),
        "note": "Group-only ablations quantize that group; all other eligible groups remain floating point. Mixed scenarios retain INT8 in other groups."
    })

    def apply_scenario(bits_by_group):
        bits_count = {g: {"4": 0, "8": 0, "fp": 0} for g in GROUPS}
        estimated_bits = 0
        mae_accum = {g: [0.0, 0] for g in GROUPS}
        with torch.no_grad():
            for name, g, module in modules:
                w_src = orig[name]
                bits = bits_by_group.get(g, 0)
                if bits == 0:
                    module.weight.copy_(w_src.to(device=module.weight.device, dtype=module.weight.dtype))
                    bits_count[g]["fp"] += w_src.numel()
                    estimated_bits += w_src.numel() * module.weight.element_size() * 8
                    continue
                if bits not in (4, 8):
                    raise RuntimeError("Unsupported bits: " + str(bits))
                qmax = 2 ** (bits - 1) - 1
                W = w_src.to(device=module.weight.device, dtype=torch.float32)
                scale = (W.abs().amax(dim=1, keepdim=True) / qmax).clamp_min(1e-12)
                q = torch.round(W / scale).clamp(-qmax, qmax).to(torch.int8)
                recon = q.float() * scale
                mae = float((W - recon).abs().mean().item())
                mae_accum[g][0] += mae * w_src.numel()
                mae_accum[g][1] += w_src.numel()
                module.weight.copy_(recon.to(dtype=module.weight.dtype))
                bits_count[g][str(bits)] += w_src.numel()
                # packed W4 calculation is theoretical, with fp32 per-row scales.
                estimated_bits += w_src.numel() * bits + scale.numel() * 32
                del W, scale, q, recon
        return {
            "counts_by_group_precision": bits_count,
            "estimated_selected_weight_storage_bytes": math.ceil(estimated_bits / 8),
            "mean_quant_weight_mae_by_group": {
                g: (v[0] / v[1] if v[1] else None) for g, v in mae_accum.items()
            },
        }

    def evaluate(tag, schema):
        progress_path = ROOT / f"{tag}_progress.json"
        result_path = ROOT / f"{tag}_result.json"
        if result_path.exists():
            try:
                cache = json.loads(result_path.read_text())
                if cache.get("signature") == signature and cache.get("status") == "COMPLETE":
                    print(f"\n{tag}: verified completed checkpoint. Reusing saved result.")
                    return cache
            except Exception:
                pass
        nll_total = 0.0
        scored_total = 0
        prev_end = 1
        next_start = 0
        windows = []
        if progress_path.exists():
            try:
                ck = json.loads(progress_path.read_text())
                if ck.get("signature") == signature and ck.get("status") in ("IN_PROGRESS", "COMPLETE"):
                    nll_total = ck["nll_total"]
                    scored_total = ck["scored_total"]
                    prev_end = ck["prev_end"]
                    next_start = ck["next_start"]
                    windows = ck["windows"]
                    print(tag, "resuming", len(windows), "windows")
            except Exception as e:
                print("Ignoring bad partial progress:", repr(e))
        with torch.inference_mode():
            for start in range(next_start, T - 1, STRIDE):
                end = min(start + MAX_CONTEXT, T)
                x = ids[start:end].unsqueeze(0).to(input_device)
                out = model(input_ids=x, use_cache=False, return_dict=True)
                logits = out.logits[0, :-1]
                targets = x[0, 1:].to(logits.device)
                first_new = max(0, prev_end - start - 1)
                part_sum = 0.0
                part_count = 0
                for left in range(first_new, int(targets.numel()), LOSS_CHUNK):
                    right = min(left + LOSS_CHUNK, targets.numel())
                    loss = F.cross_entropy(logits[left:right].float(), targets[left:right], reduction="sum")
                    part_sum += float(loss.item())
                    part_count += right - left
                    del loss
                nll_total += part_sum
                scored_total += part_count
                prev_end = end
                windows.append({"window": len(windows) + 1, "start": start, "end": end, "scored": part_count, "nll": part_sum})
                del out, logits, targets, x
                if len(windows) % CHECKPOINT_EVERY == 0 or end == T:
                    atomic_json(progress_path, {
                        "signature": signature, "status": "COMPLETE" if end == T else "IN_PROGRESS",
                        "nll_total": nll_total, "scored_total": scored_total,
                        "prev_end": prev_end, "next_start": start + STRIDE,
                        "windows": windows,
                    })
                    print(f"{tag}: windows={len(windows)}, scored={scored_total:,}/{T - 1:,}", flush=True)
                if end == T:
                    break
        if scored_total != T - 1:
            raise RuntimeError(f"Coverage failed {tag}: {scored_total} vs {T-1}")
        result = {
            "status": "COMPLETE", "signature": signature, "scenario": tag,
            "group_bits": schema, "ppl": math.exp(nll_total / scored_total),
            "mean_cross_entropy_nats": nll_total / scored_total,
            "nll_total": nll_total, "scored_tokens": scored_total,
            "windows_count": len(windows), "window_records": windows,
            "screening_only": True,
        }
        atomic_json(result_path, result)
        return result

    results = {}
    for ix, (tag, scheme) in enumerate(SCENARIOS.items(), 1):
        print("\n" + "=" * 70)
        print("SCENARIO", ix, "OF", len(SCENARIOS), ":", tag)
        print("=" * 70)
        stats = apply_scenario(scheme)  # reconstruct from original each time
        r = evaluate(tag, scheme)
        results[tag] = {"ppl": r["ppl"], "mean_nll": r["mean_cross_entropy_nats"],
                        "scored_tokens": r["scored_tokens"], "window_count": r["windows_count"],
                        "precision": scheme, "storage": stats}
        atomic_json(ROOT / "partial_summary.json", {
            "status": "IN_PROGRESS", "signature": signature, "completed_scenarios": len(results),
            "total_scenarios": len(SCENARIOS), "results": results,
        })
        zip_results(ROOT, OUTPUT_ZIP)  # partial readable ZIP even if interrupted later

    ref = results["reference_fp"]["ppl"]
    int8 = results["int8_all"]["ppl"]
    comparison_rows = []
    for tag in SCENARIOS:
        d = results[tag]
        comparison_rows.append({
            "scenario": tag,
            "ppl": d["ppl"],
            "delta_ppl_vs_fp": d["ppl"] - ref,
            "relative_ppl_vs_fp_pct": 100 * (d["ppl"] / ref - 1),
            "delta_ppl_vs_all_int8": d["ppl"] - int8,
            "estimated_selected_linear_weight_bytes": d["storage"]["estimated_selected_weight_storage_bytes"],
            "screening_token_count": T,
        })
    with (ROOT / "scenario_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=comparison_rows[0].keys())
        writer.writeheader()
        writer.writerows(comparison_rows)

    # Paired per-window deltas are exploratory; overlapping contexts are not independent samples.
    all_windows = {}
    for tag in SCENARIOS:
        r = json.loads((ROOT / f"{tag}_result.json").read_text())
        all_windows[tag] = r["window_records"]
    with (ROOT / "paired_window_deltas_vs_fp.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["window", "start_token", "end_token", "scored_tokens"] + list(SCENARIOS))
        for i in range(len(all_windows["reference_fp"])):
            base = all_windows["reference_fp"][i]
            row = [i + 1, base["start"], base["end"], base["scored"]]
            for tag in SCENARIOS:
                other = all_windows[tag][i]
                if (base["start"], base["end"], base["scored"]) != (other["start"], other["end"], other["scored"]):
                    raise RuntimeError("Paired-window alignment mismatch")
                row.append((other["nll"] - base["nll"]) / base["scored"])
            writer.writerow(row)

    labels = [r["scenario"] for r in comparison_rows]
    ppls = [r["ppl"] for r in comparison_rows]
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.barh(labels, ppls)
    ax.set_xlabel("Perplexity (lower is better)")
    ax.set_title(f"Task 1C: INT4/INT8 architecture-group screening ({T:,} tokens)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(ROOT / "screening_ppl_comparison.png", dpi=170)
    plt.close(fig)

    atomic_json(ROOT / "results.json", {
        "status": "TASK_1C_SCREEN_COMPLETE",
        "signature": signature,
        "model": MODEL_ID,
        "dataset": f"{DATASET_ID}/{DATASET_CONFIG}/{DATASET_SPLIT}",
        "screening_tokens": T,
        "full_wikitext2_available_tokens": available,
        "reference_ppl": ref,
        "all_int8_ppl": int8,
        "comparison": comparison_rows,
        "limitations": [
            "Screening uses only the first 16,384 WikiText-2 test tokens; do not generalize as full-test results.",
            "All quantization is simulated via dequantization back to reference floating-point weights. No native INT4/INT8 compute kernels.",
            "Each module group has a different number of weights. The PPL impact must be interpreted alongside parameter/bit counts.",
            "Overlapping sliding windows are paired but not statistically independent; naive independent-window confidence intervals are inappropriate.",
            "Candidate mixed precision is not automatically an optimal policy; confirm shortlisted policies on complete test split and additional splits.",
            "No RTL, Yosys synthesis, or physical hardware power results in Task 1C.",
        ],
    })
    (ROOT / "README_RESULTS.txt").write_text(
        "TASK 1C — Qwen3.5-0.8B architecture-group precision sensitivity SCREEN.\n"
        "Compares original, all INT8, all INT4, group-only INT4, and group INT4 with INT8 elsewhere.\n"
        "Identical first 16,384 tokens from WikiText-2 raw test split; 2048 context and 512 stride; each target scored once.\n"
        "Results are FAKE quantization, not actual native integer GEMV or RTL hardware performance.\n"
        "NEXT: Use this screening to select hypotheses; confirm them on complete test split.\n"
        "Yosys substitution and Qwen3.5-0.8B substitution require lecturer approval.\n",
        encoding="utf-8"
    )
    zip_results(ROOT, OUTPUT_ZIP)
    print("\nSUCCESS: Task 1C screening complete.")
    for row in comparison_rows:
        print(f"{row['scenario']:34s} PPL={row['ppl']:.6f}  delta_vs_FP={row['delta_ppl_vs_fp']:+.6f}")
    print("Results ZIP:", OUTPUT_ZIP)
    print("Persistent folder:", ROOT)


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        ROOT.mkdir(parents=True, exist_ok=True)
        diagnostic = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        (ROOT / "ERROR.txt").write_text(diagnostic, encoding="utf-8")
        zip_results(ROOT, OUTPUT_ZIP)
        print("\nTASK 1C STOPPED — diagnostic saved to ERROR.txt")
        print(diagnostic[-3000:])
        if OUTPUT_ZIP.exists():
            try:
                from google.colab import files
                files.download(str(OUTPUT_ZIP))
            except Exception:
                pass
        raise
    else:
        try:
            from google.colab import files
            files.download(str(OUTPUT_ZIP))
            print("Browser results download requested.")
        except ImportError:
            print("Not in Colab: ZIP saved locally.")
        except Exception as e:
            print("Automatic download did not start:", repr(e))
            print("Get ZIP manually from", OUTPUT_ZIP)
