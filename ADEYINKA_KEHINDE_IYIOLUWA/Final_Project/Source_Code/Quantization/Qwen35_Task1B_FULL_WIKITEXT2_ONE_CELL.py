# ============================================================================
# QWEN3.5-0.8B — TASK 1B: FULL WIKITEXT-2 TEST-SET EVALUATION
# Original BF16/FP16 vs symmetric per-output-channel INT8 weight-only PTQ
# Google Colab GPU | resumable Drive checkpoints | automatic results ZIP
#
# IMPORTANT METHODOLOGY:
# - Text-only model class: Qwen3_5ForCausalLM (official Transformers docs)
# - Full Salesforce/wikitext / wikitext-2-raw-v1 TEST split
# - No token cap (all tokenized test-set tokens)
# - 2048-token context windows, 512-token stride, each target scored once
# - W8A16 fake-quantization: INT8 weights dequantized back to BF16/FP16
# - This is NOT integer-native inference or RTL/Yosys synthesis.
# ============================================================================

import os, sys, json, math, time, random, hashlib, subprocess, traceback, zipfile, csv, gc
from pathlib import Path

MODEL_ID = "Qwen/Qwen3.5-0.8B"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_SPLIT = "test"
MAX_EVAL_TOKENS = None       # None = use the complete tokenized test split
MAX_CONTEXT = 2048           # fixed evaluation context length
STRIDE = 512                 # overlapping sliding-window stride
CE_CHUNK_TOKENS = 16         # limit temporary FP32 logits used by cross entropy
CHECKPOINT_EVERY_WINDOWS = 10
SEED = 2026
RUN_VERSION = "task1b_full_wikitext2_sliding_v1"
USE_GOOGLE_DRIVE_CHECKPOINTS = True

OUTZIP = Path("/content/Qwen35_Task1B_Full_WikiText2_Results.zip")
OUTDIR = None


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def classify_layer(name):
    n = name.lower()
    if any(k in n for k in ("linear_attn", "linear_attention", "deltanet", "delta_net")):
        return "gated_deltanet"
    if any(k in n for k in ("self_attn", "full_attention", "attention")):
        return "gated_attention"
    if any(k in n for k in ("mlp", "feed_forward", ".ffn", "ffn.")):
        return "feed_forward"
    return "other_text_linear"


def main():
    global OUTDIR
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is not enabled. In Colab choose Runtime > Change runtime type > GPU, "
            "save, then rerun. This full evaluation is configured for a GPU."
        )

    torch.manual_seed(SEED)
    random.seed(SEED)
    try:
        import numpy as np
    except ImportError:
        raise RuntimeError("NumPy is unavailable. Restart the Colab runtime and rerun.")

    # Persist checkpoints on Drive so a disconnected Colab session can resume.
    if USE_GOOGLE_DRIVE_CHECKPOINTS:
        try:
            from google.colab import drive
            drive.mount("/content/drive", force_remount=False)
            OUTDIR = Path("/content/drive/MyDrive/Qwen35_Task1B_Full_WikiText2")
            print("Checkpoint/result directory: Google Drive")
        except Exception as e:
            OUTDIR = Path("/content/Qwen35_Task1B_Full_WikiText2")
            print("Google Drive mount unavailable; using temporary Colab storage:", repr(e))
    else:
        OUTDIR = Path("/content/Qwen35_Task1B_Full_WikiText2")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    stale_error = OUTDIR / "ERROR.txt"
    if stale_error.exists():
        stale_error.unlink()
    print("=" * 78)
    print("QWEN3.5-0.8B — TASK 1B: FULL WIKITEXT-2 EVALUATION")
    print("=" * 78)
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU memory (GiB):", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))

    print("\nInstalling current Transformers + evaluation dependencies...")
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q", "--upgrade",
        "transformers>=5.2.0", "accelerate", "datasets", "safetensors", "matplotlib", "tqdm"
    ], check=True)

    import transformers
    import datasets
    import matplotlib.pyplot as plt
    from tqdm.auto import tqdm
    from datasets import load_dataset
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    from torch import nn
    from torch.nn import functional as F

    print("PyTorch:", torch.__version__)
    print("Transformers:", transformers.__version__)
    print("Datasets:", datasets.__version__)
    print("Model checkpoint:", MODEL_ID)

    # Use BF16 where supported; otherwise FP16. This is the unquantized reference precision.
    weight_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print("Reference model dtype:", str(weight_dtype))

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)

    print("Loading the official TEXT-ONLY Qwen3.5 causal-LM class...")
    load_kwargs = dict(
        device_map="auto",
        low_cpu_mem_usage=True,
        output_loading_info=True,
    )
    try:
        model, loading_info = Qwen3_5ForCausalLM.from_pretrained(
            MODEL_ID, dtype=weight_dtype, **load_kwargs
        )
    except TypeError:
        # Compatibility fallback for a Transformers build exposing torch_dtype only.
        model, loading_info = Qwen3_5ForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=weight_dtype, **load_kwargs
        )

    errors = loading_info.get("error_msgs", [])
    missing = loading_info.get("missing_keys", [])
    unexpected = loading_info.get("unexpected_keys", [])
    if errors:
        raise RuntimeError("Model checkpoint loader reported errors: " + repr(errors[:8]))

    # A missing transformer/embedding/output parameter would invalidate evaluation.
    critical_missing = [k for k in missing if any(s in k.lower() for s in (
        "embed_tokens", "layers.", "lm_head", "norm.weight", "final_layernorm"
    ))]
    if critical_missing:
        raise RuntimeError(
            "Critical text-model weights are missing; refusing to report PPL. "
            + repr(critical_missing[:20])
        )
    print("Missing keys:", len(missing), "| Unexpected keys (e.g. unused vision weights):", len(unexpected))
    if missing:
        print("Missing-key examples:", missing[:8])
    if unexpected:
        print("Unexpected-key examples:", unexpected[:8])

    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    try:
        model.config.text_config.use_cache = False
    except Exception:
        pass

    embedding = model.get_input_embeddings()
    if embedding is None or embedding.weight.device.type == "meta":
        raise RuntimeError("Text embedding weights are unavailable or still on the meta device.")
    input_device = embedding.weight.device
    print("Input embedding device:", input_device)
    print("Model parameter count:", f"{sum(p.numel() for p in model.parameters()):,}")
    print("Model config class:", type(model.config).__name__)

    # Record the actual architecture layer type list if exposed by this Transformers version.
    layer_types = getattr(model.config, "layer_types", None)
    if layer_types is None:
        layer_types = getattr(getattr(model.config, "text_config", None), "layer_types", None)

    print("\nLoading complete WikiText-2 raw test split...")
    dataset = load_dataset(DATASET_ID, DATASET_CONFIG, split=DATASET_SPLIT)
    raw_text = "\n\n".join(x if x is not None else "" for x in dataset["text"])
    encoded = tokenizer(raw_text, add_special_tokens=False, return_tensors="pt")
    all_ids = encoded["input_ids"][0].contiguous()
    available_tokens = int(all_ids.numel())
    if MAX_EVAL_TOKENS is not None:
        all_ids = all_ids[:min(MAX_EVAL_TOKENS, available_tokens)]
    total_tokens = int(all_ids.numel())
    if total_tokens < 2:
        raise RuntimeError("WikiText-2 tokenization produced fewer than two tokens.")
    if STRIDE >= MAX_CONTEXT:
        raise RuntimeError("STRIDE must be smaller than MAX_CONTEXT for overlapping evaluation.")
    print("Dataset rows:", len(dataset))
    print("Available token count:", f"{available_tokens:,}")
    print("Tokens selected for evaluation:", f"{total_tokens:,}")
    print("Context:", MAX_CONTEXT, "| stride:", STRIDE)

    config_for_hash = {
        "run_version": RUN_VERSION,
        "model_id": MODEL_ID,
        "dataset": f"{DATASET_ID}/{DATASET_CONFIG}/{DATASET_SPLIT}",
        "dataset_fingerprint": getattr(dataset, "_fingerprint", None),
        "token_count": total_tokens,
        "max_context": MAX_CONTEXT,
        "stride": STRIDE,
        "tokenizer": MODEL_ID,
        "tokenizer_add_special_tokens": False,
        "quantization": "symmetric signed INT8 per-output-channel W8A16 fake quantization",
        "dtype": str(weight_dtype),
    }
    signature = hashlib.sha256(
        json.dumps(config_for_hash, sort_keys=True).encode("utf-8")
    ).hexdigest()
    atomic_json(OUTDIR / "run_config.json", config_for_hash | {"signature": signature})
    atomic_json(OUTDIR / "dataset_manifest.json", {
        "dataset": DATASET_ID,
        "config": DATASET_CONFIG,
        "split": DATASET_SPLIT,
        "rows": len(dataset),
        "available_token_count": available_tokens,
        "evaluated_token_count": total_tokens,
        "tokenizer_model": MODEL_ID,
        "add_special_tokens": False,
        "dataset_fingerprint": getattr(dataset, "_fingerprint", None),
    })

    # Validate that the overlapping-window mask scores every target token exactly once.
    def coverage_self_test():
        checks = []
        for n_test in (2, 3, 2048, 2049, 2560, 10001):
            prev = 1
            count = 0
            for st in range(0, n_test - 1, STRIDE):
                en = min(st + MAX_CONTEXT, n_test)
                target_len = max(0, en - st - 1)
                first_new = max(0, prev - st - 1)
                first_new = min(first_new, target_len)
                count += target_len - first_new
                prev = en
                if en == n_test:
                    break
            ok = count == n_test - 1
            checks.append({"token_count": n_test, "scored": count, "expected": n_test - 1, "pass": ok})
            if not ok:
                raise RuntimeError("Sliding-window coverage self-test failed: " + repr(checks[-1]))
        atomic_json(OUTDIR / "sliding_window_coverage_self_test.json", {"status": "PASS", "checks": checks})
        print("Sliding-window token-coverage self-test: PASS")

    coverage_self_test()

    @torch.inference_mode()
    def evaluate_ppl(tag):
        result_path = OUTDIR / f"{tag}_ppl.json"
        progress_path = OUTDIR / f"{tag}_progress.json"
        if result_path.exists():
            try:
                cached = json.loads(result_path.read_text(encoding="utf-8"))
                if cached.get("signature") == signature and cached.get("status") == "COMPLETE":
                    print(f"\n{tag}: reusing completed result from Drive checkpoint.")
                    return cached
            except Exception:
                pass

        nll_total = 0.0
        scored_total = 0
        windows_done = 0
        prev_end = 1  # target token 1 is the first next-token prediction
        next_start = 0
        window_records = []

        if progress_path.exists():
            try:
                saved = json.loads(progress_path.read_text(encoding="utf-8"))
                if saved.get("signature") == signature and saved.get("status") in ("IN_PROGRESS", "COMPLETE"):
                    nll_total = float(saved["nll_total"])
                    scored_total = int(saved["scored_tokens"])
                    windows_done = int(saved["windows_done"])
                    prev_end = int(saved["prev_end"])
                    next_start = int(saved["next_start"])
                    window_records = saved.get("window_records", [])
                    print(f"Resuming {tag}: {windows_done} windows already completed.")
            except Exception as e:
                print("Ignoring unreadable checkpoint:", repr(e))

        model.eval()
        pbar = tqdm(range(next_start, total_tokens - 1, STRIDE),
                    desc=f"{tag} sliding-window PPL", initial=0)
        last_end = prev_end
        for start in pbar:
            end = min(start + MAX_CONTEXT, total_tokens)
            if end <= start + 1:
                break

            input_chunk = all_ids[start:end].unsqueeze(0).to(input_device)
            outputs = model(input_ids=input_chunk, use_cache=False, return_dict=True)
            logits = outputs.logits[0, :-1, :]
            targets = input_chunk[0, 1:].to(logits.device)

            # The target vector index j corresponds to absolute token start + 1 + j.
            # Score only target positions not scored by an earlier overlapping window.
            first_new_target = max(0, prev_end - start - 1)
            window_nll = 0.0
            window_scored = 0
            for left in range(first_new_target, int(targets.numel()), CE_CHUNK_TOKENS):
                right = min(left + CE_CHUNK_TOKENS, int(targets.numel()))
                logits_piece = logits[left:right].float()
                targets_piece = targets[left:right]
                loss_sum = F.cross_entropy(logits_piece, targets_piece, reduction="sum")
                window_nll += float(loss_sum.item())
                window_scored += (right - left)
                del logits_piece, targets_piece, loss_sum

            nll_total += window_nll
            scored_total += window_scored
            windows_done += 1
            prev_end = end
            last_end = end
            window_records.append({
                "window_index": windows_done,
                "input_start_token": start,
                "input_end_token_exclusive": end,
                "scored_tokens": window_scored,
                "negative_log_likelihood_nats": window_nll,
            })

            del outputs, logits, targets, input_chunk
            if windows_done % CHECKPOINT_EVERY_WINDOWS == 0 or end == total_tokens:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                atomic_json(progress_path, {
                    "status": "IN_PROGRESS" if end < total_tokens else "COMPLETE",
                    "signature": signature,
                    "nll_total": nll_total,
                    "scored_tokens": scored_total,
                    "windows_done": windows_done,
                    "prev_end": prev_end,
                    "next_start": start + STRIDE,
                    "window_records": window_records,
                })
                pbar.set_postfix(windows=windows_done, scored=f"{scored_total:,}")

            if end == total_tokens:
                break

        expected_scored = total_tokens - 1
        if scored_total != expected_scored:
            raise RuntimeError(
                f"Token-coverage check failed for {tag}: scored {scored_total:,}, "
                f"expected {expected_scored:,}. Do not use this PPL result."
            )
        mean_nll = nll_total / scored_total
        ppl = math.exp(mean_nll)
        result = {
            "status": "COMPLETE",
            "signature": signature,
            "tag": tag,
            "model_id": MODEL_ID,
            "dataset": f"{DATASET_ID}/{DATASET_CONFIG}/{DATASET_SPLIT}",
            "evaluated_tokens_including_first_context_token": total_tokens,
            "scored_next_token_predictions": scored_total,
            "expected_scored_predictions": expected_scored,
            "coverage_check_pass": scored_total == expected_scored,
            "max_context_tokens": MAX_CONTEXT,
            "stride_tokens": STRIDE,
            "window_count": windows_done,
            "negative_log_likelihood_sum_nats": nll_total,
            "mean_cross_entropy_nats": mean_nll,
            "perplexity": ppl,
            "window_records": window_records,
            "evaluation_protocol": (
                "Full raw WikiText-2 test split; concatenated with double newlines; "
                "no special tokens added; causal next-token NLL; overlapping fixed-length "
                "windows; each target token scored exactly once; context capped at 2048 tokens."
            ),
        }
        atomic_json(result_path, result)
        print(f"\n{tag} PPL = {ppl:.8f} | scored tokens = {scored_total:,} | windows = {windows_done}")
        return result

    print("\n" + "=" * 70)
    print("EVALUATION A — ORIGINAL BF16/FP16 TEXT MODEL")
    print("=" * 70)
    baseline = evaluate_ppl("baseline_full_wikitext2")

    print("\n" + "=" * 70)
    print("QUANTIZATION — SYMMETRIC PER-OUTPUT-CHANNEL INT8 WEIGHT PTQ")
    print("=" * 70)
    stats = []
    samples = {}
    quantized_elements = 0
    original_bytes = 0
    estimated_quantized_bytes = 0
    excluded = {"lm_head", "embed_tokens", "embedding"}

    with torch.no_grad():
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            lowered = name.lower()
            if any(k in lowered for k in ("lm_head", "embed_tokens", "visual", "vision", "image")):
                continue
            weight = module.weight
            if weight is None or weight.ndim != 2 or not weight.is_floating_point():
                continue

            W = weight.detach().float()
            max_abs_per_output = W.abs().amax(dim=1, keepdim=True)
            scales = (max_abs_per_output / 127.0).clamp_min(1e-12)
            q_int8 = torch.round(W / scales).clamp(-127, 127).to(torch.int8)
            W_dequant = q_int8.float() * scales

            abs_error = (W - W_dequant).abs()
            mae = float(abs_error.mean().item())
            rmse = float(torch.sqrt(torch.mean((W - W_dequant) ** 2)).item())
            max_error = float(abs_error.max().item())
            max_abs = float(W.abs().max().item())

            module.weight.copy_(W_dequant.to(dtype=weight.dtype))
            count = int(weight.numel())
            quantized_elements += count
            original_bytes += count * weight.element_size()
            scale_bytes = int(scales.numel()) * 4  # float32 per-output-channel scales
            estimated_quantized_bytes += count + scale_bytes

            group = classify_layer(name)
            stats.append({
                "layer": name,
                "group": group,
                "shape": list(weight.shape),
                "weight_count": count,
                "scale_granularity": "per_output_channel",
                "quantized_dtype": "int8",
                "scale_dtype": "float32",
                "mean_absolute_error": mae,
                "root_mean_square_error": rmse,
                "maximum_absolute_error": max_error,
                "maximum_absolute_weight": max_abs,
                "scale_count": int(scales.numel()),
            })

            if group not in samples and count <= 4_000_000:
                samples[group] = {
                    "weights_int8": q_int8.detach().cpu().numpy(),
                    "scales_float32": scales.squeeze(1).detach().cpu().numpy(),
                    "layer_name": np.asarray(name),
                    "shape": np.asarray(list(weight.shape), dtype=np.int64),
                }

            del W, max_abs_per_output, scales, q_int8, W_dequant, abs_error

    if not stats:
        raise RuntimeError("No eligible nn.Linear layers were found for quantization.")

    atomic_json(OUTDIR / "quantized_linear_layers.json", stats)
    with (OUTDIR / "quantized_linear_layers.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
        writer.writeheader()
        writer.writerows(stats)

    if samples:
        sample_arrays = {}
        for group, values in samples.items():
            for key, value in values.items():
                sample_arrays[f"{group}__{key}"] = value
        np.savez_compressed(OUTDIR / "representative_int8_weights_for_RTL.npz", **sample_arrays)

    # Aggregate quantization-error statistics by architectural group.
    group_summary = {}
    for group in sorted(set(x["group"] for x in stats)):
        rows = [x for x in stats if x["group"] == group]
        group_summary[group] = {
            "linear_layer_count": len(rows),
            "quantized_weight_elements": sum(x["weight_count"] for x in rows),
            "mean_layer_mae": sum(x["mean_absolute_error"] for x in rows) / len(rows),
            "mean_layer_rmse": sum(x["root_mean_square_error"] for x in rows) / len(rows),
            "maximum_observed_absolute_error": max(x["maximum_absolute_error"] for x in rows),
        }

    quant_summary = {
        "method": "Symmetric signed INT8 per-output-channel weight-only PTQ (W8A16 fake quantization)",
        "quantized_linear_layer_count": len(stats),
        "quantized_weight_elements": quantized_elements,
        "original_quantized_linear_weight_bytes": original_bytes,
        "estimated_int8_weight_plus_fp32_scale_bytes": estimated_quantized_bytes,
        "estimated_storage_reduction_percent_for_quantized_linear_weights_only": (
            (1 - estimated_quantized_bytes / original_bytes) * 100 if original_bytes else None
        ),
        "excluded_modules": ["lm_head", "token embeddings", "vision modules if present"],
        "representative_weight_groups_saved": sorted(samples.keys()),
        "group_summary": group_summary,
        "caveat": "Weights are quantized to INT8 codes then dequantized back to model dtype for PPL evaluation. Activations and matrix multiplications are not executed with integer arithmetic.",
    }
    atomic_json(OUTDIR / "quantization_summary.json", quant_summary)
    print("Quantized layers:", len(stats))
    print("Quantized weight elements:", f"{quantized_elements:,}")
    print("Representative RTL sample groups:", sorted(samples.keys()))

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

    print("\n" + "=" * 70)
    print("EVALUATION B — INT8 WEIGHT-ONLY FAKE-QUANTIZED MODEL")
    print("=" * 70)
    quantized = evaluate_ppl("int8_w8a16_full_wikitext2")

    absolute_delta = quantized["perplexity"] - baseline["perplexity"]
    relative_delta = (quantized["perplexity"] / baseline["perplexity"] - 1.0) * 100.0
    final_summary = {
        "status": "FULL_WIKITEXT2_TEST_SET_COMPLETE",
        "model_id": MODEL_ID,
        "model_class": "Qwen3_5ForCausalLM (text-only language model)",
        "model_architecture_layer_types": list(layer_types) if layer_types is not None else None,
        "dataset": f"{DATASET_ID}/{DATASET_CONFIG}/{DATASET_SPLIT}",
        "dataset_rows": len(dataset),
        "available_token_count": available_tokens,
        "evaluated_token_count": total_tokens,
        "full_test_split_used": total_tokens == available_tokens,
        "max_context_tokens": MAX_CONTEXT,
        "stride_tokens": STRIDE,
        "baseline": {
            "ppl": baseline["perplexity"],
            "mean_cross_entropy_nats": baseline["mean_cross_entropy_nats"],
            "scored_tokens": baseline["scored_next_token_predictions"],
            "windows": baseline["window_count"],
        },
        "int8_w8a16_fake_quant": {
            "ppl": quantized["perplexity"],
            "mean_cross_entropy_nats": quantized["mean_cross_entropy_nats"],
            "scored_tokens": quantized["scored_next_token_predictions"],
            "windows": quantized["window_count"],
        },
        "absolute_ppl_difference": absolute_delta,
        "relative_ppl_difference_percent": relative_delta,
        "quantization": quant_summary,
        "methodology": (
            "Full WikiText-2 raw test split, tokenizer add_special_tokens=False, "
            "2048-token context and 512-token stride. Each next-token target is scored exactly once. "
            "INT8 symmetric per-output-channel weight codes are dequantized to BF16/FP16 before "
            "forward execution; this measures quantization-induced weight perturbation, not an "
            "integer-native INT8 inference kernel."
        ),
        "limitations": [
            "No INT8 activation quantization or integer MAC execution in this Task 1 evaluation.",
            "No RTL or Yosys synthesis is performed in Task 1B.",
            "The evaluation context is capped at 2048 tokens, although the model supports a longer native context.",
            "Yosys is the planned synthesis tool, but the assignment names Design Compiler; lecturer approval for substitution is still required.",
            "The selected Qwen3.5-0.8B checkpoint differs from the Qwen3-0.8B wording in the supplied project guideline; model substitution approval is required."
        ],
        "reproducibility": {
            "seed": SEED,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "datasets_version": datasets.__version__,
            "cuda_device": torch.cuda.get_device_name(0),
            "reference_dtype": str(weight_dtype),
            "run_signature": signature,
        },
    }
    atomic_json(OUTDIR / "results.json", final_summary)

    # Save paired per-window cross-entropy records for deeper analysis.
    base_windows = baseline.get("window_records", [])
    int8_windows = quantized.get("window_records", [])
    paired = []
    for a, b in zip(base_windows, int8_windows):
        a_mean = a["negative_log_likelihood_nats"] / max(1, a["scored_tokens"])
        b_mean = b["negative_log_likelihood_nats"] / max(1, b["scored_tokens"])
        paired.append({
            "window_index": a["window_index"],
            "input_start_token": a["input_start_token"],
            "input_end_token_exclusive": a["input_end_token_exclusive"],
            "scored_tokens": a["scored_tokens"],
            "baseline_mean_nll_nats": a_mean,
            "int8_mean_nll_nats": b_mean,
            "delta_nll_nats": b_mean - a_mean,
        })
    if paired:
        with (OUTDIR / "paired_window_comparison.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(paired[0].keys()))
            writer.writeheader()
            writer.writerows(paired)

    # Graph 1: full-test-set PPL comparison.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(["Original BF16/FP16", "INT8 W8A16 fake-quant"],
           [baseline["perplexity"], quantized["perplexity"]])
    ax.set_ylabel("WikiText-2 test perplexity (lower is better)")
    ax.set_title("Qwen3.5-0.8B: Full WikiText-2 Test-Set PPL")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTDIR / "full_test_ppl_comparison.png", dpi=200)
    plt.close(fig)

    # Graph 2: per-window delta cross-entropy.
    if paired:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot([x["window_index"] for x in paired],
                [x["delta_nll_nats"] for x in paired], linewidth=1.0)
        ax.axhline(0.0, linewidth=1.0)
        ax.set_xlabel("Sliding-window index")
        ax.set_ylabel("INT8 − baseline mean NLL (nats/token)")
        ax.set_title("Per-window quantization impact")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUTDIR / "per_window_quantization_impact.png", dpi=200)
        plt.close(fig)

    # Graph 3: mean layer-wise quantization error by module group.
    if group_summary:
        labels = list(group_summary.keys())
        values = [group_summary[k]["mean_layer_rmse"] for k in labels]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(labels, values)
        ax.set_ylabel("Mean layer RMSE")
        ax.set_title("INT8 weight quantization error by module group")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUTDIR / "layer_group_quantization_error.png", dpi=200)
        plt.close(fig)

    # Human-readable protocol note.
    (OUTDIR / "README_RESULTS.txt").write_text(
        "QWEN3.5-0.8B TASK 1B — FULL WIKITEXT-2 EVALUATION\n"
        "==================================================\n\n"
        "This package compares the original text-only Qwen3.5-0.8B model with a symmetric\n"
        "per-output-channel INT8 weight-only fake-quantized version.\n\n"
        "PPL protocol: Salesforce/wikitext, wikitext-2-raw-v1, test split; all tokenized\n"
        "test tokens; no special tokens added; 2048-token maximum context; 512-token stride;\n"
        "each next-token target scored exactly once.\n\n"
        "IMPORTANT: W8A16 fake quantization means INT8 weight codes are dequantized back to\n"
        "the reference floating-point dtype before the model forward pass. This does not\n"
        "measure integer-native INT8 execution, RTL performance, or power.\n\n"
        "The assignment guideline specifies Design Compiler. This project currently plans\n"
        "to use Yosys, pending lecturer approval. The guideline also names Qwen3-0.8B;\n"
        "approval for using Qwen3.5-0.8B should be confirmed.\n",
        encoding="utf-8"
    )

    print("\n" + "=" * 78)
    print("TASK 1B COMPLETED — FULL WIKITEXT-2 TEST SET")
    print("=" * 78)
    print("Baseline PPL:", f"{baseline['perplexity']:.8f}")
    print("INT8 W8A16 fake-quant PPL:", f"{quantized['perplexity']:.8f}")
    print("Absolute PPL change:", f"{absolute_delta:+.8f}")
    print("Relative PPL change (%):", f"{relative_delta:+.6f}")
    print("Scored tokens:", f"{baseline['scored_next_token_predictions']:,}")
    print("Coverage check:", baseline["coverage_check_pass"] and quantized["coverage_check_pass"])
    print("Results directory:", OUTDIR)


try:
    main()
except Exception as exc:
    diagnostic = traceback.format_exc()
    print("\nTASK 1B ERROR — diagnostic saved to ERROR.txt\n", diagnostic)
    if OUTDIR is None:
        OUTDIR = Path("/content/Qwen35_Task1B_Full_WikiText2")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "ERROR.txt").write_text(diagnostic, encoding="utf-8")
finally:
    if OUTDIR is None:
        OUTDIR = Path("/content/Qwen35_Task1B_Full_WikiText2")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(OUTZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in OUTDIR.rglob("*"):
                if p.is_file() and p.resolve() != OUTZIP.resolve():
                    zf.write(p, p.relative_to(OUTDIR))
        print("\nResults ZIP created:", OUTZIP, "| bytes:", OUTZIP.stat().st_size)
        try:
            from google.colab import files
            files.download(str(OUTZIP))
        except Exception:
            print("Automatic Colab download unavailable; ZIP is at", OUTZIP)
    except Exception as zip_error:
        print("Could not create result ZIP:", repr(zip_error))
