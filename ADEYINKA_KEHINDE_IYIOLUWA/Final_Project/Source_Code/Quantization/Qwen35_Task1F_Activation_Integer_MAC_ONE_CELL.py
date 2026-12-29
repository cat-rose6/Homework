"""Task 1F: Qwen3.5-0.8B activation PTQ and integer-MAC compatibility.

Four/five policies on the SAME, disjoint WikiText-2 validation slice:
  original_fp, all_int8_weight_only, mixed04_weight_only,
  all_int8_w8a8_fake, mixed04_w4a8_fake.

Activation PTQ: a fixed per-linear-module symmetric INT8 scale calibrated
from the WikiText-2 TRAIN split, not from evaluation. All 186 selected
linear-layer inputs are simulated as INT8, then dequantized for a floating
kernel. This is FAKE activation quantization, NOT int8 GPU execution.

Signed INT4/INT8 packed reference vectors: separately demonstrate signed
int32 MAC arithmetic and scale reconstruction on REAL calibration activations.
No hardware PPA, speedup, or energy claims are made here.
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

VERSION = "task1f_static_w8a8_w4a8_v2"
MODEL_ID = "Qwen/Qwen3.5-0.8B"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
CALIB_SPLIT = "train"
EVAL_SPLIT = "validation"
CALIB_TOKEN_BUDGET = 1024
CALIB_SEQUENCE_LENGTH = 256
# 0..6143 was used by Task 1D to select mixed04. Do not select policies here.
EVAL_OFFSET = 8192
EVAL_TOKEN_BUDGET = 8192
MAX_CONTEXT = 1024
STRIDE = 512
LOSS_CHUNK = 16
SEED = 2026
CHECKPOINT_EVERY_WINDOWS = 4
INT4_BLOCKS = (3, 8, 9, 13)
ROOT_BASE = Path("/content/drive/MyDrive/Qwen35_Task1F_Activation_Integer_MAC")
FALLBACK_ROOT = Path("/content/Qwen35_Task1F_Activation_Integer_MAC")
OUTPUT_ZIP = Path("/content/Qwen35_Task1F_Activation_Integer_MAC_Results.zip")


def atomic_json(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".writing")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None


def pack_results(root, target):
    root, target = Path(root), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".writing")
    suffixes = {".json", ".csv", ".txt", ".png", ".npz", ".hex", ".py"}
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for p in sorted(root.glob("*")):
            if p.is_file() and p.suffix.lower() in suffixes:
                z.write(p, p.name)
    os.replace(temp, target)


def sha_bytes(buf):
    return hashlib.sha256(buf).hexdigest()


def classify(name):
    lower = name.lower()
    if ".linear_attn." in lower or ".linear_attention." in lower:
        return "gated_deltanet"
    if ".self_attn." in lower or ".full_attention." in lower:
        return "gated_attention"
    if ".mlp." in lower or ".ffn." in lower:
        return "feed_forward"
    return None


def block_id(name):
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def signed_sym_weight(W, bits):
    """Return signed integers and FP32 per-output-row scale, exactly as Task 1E."""
    import torch
    qmax = (1 << (bits - 1)) - 1
    source = W.float()
    scale = (source.abs().amax(dim=1, keepdim=True) / qmax).clamp_min(1e-12)
    q = torch.round(source / scale).clamp(-qmax, qmax).to(torch.int8)
    return q, scale


def pack_int4_np(values):
    import numpy as np
    v = np.asarray(values, dtype=np.int16).reshape(-1)
    if np.any(v < -7) or np.any(v > 7):
        raise ValueError("INT4 values must be in [-7,7]")
    if len(v) % 2:
        v = np.concatenate([v, np.zeros(1, dtype=np.int16)])
    return ((v[0::2] & 15) | ((v[1::2] & 15) << 4)).astype(np.uint8)


def unpack_int4_np(packed, original_length):
    import numpy as np
    arr = np.asarray(packed, dtype=np.uint8)
    lo = (arr & 15).astype(np.int16)
    hi = ((arr >> 4) & 15).astype(np.int16)
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = np.where(hi >= 8, hi - 16, hi)
    out = np.empty(2 * len(arr), dtype=np.int16)
    out[0::2], out[1::2] = lo, hi
    return out[:original_length]


def arithmetic_self_tests():
    import numpy as np
    import torch
    v = np.array([-7, -6, -1, 0, 1, 6, 7], dtype=np.int16)
    assert np.array_equal(v, unpack_int4_np(pack_int4_np(v), v.size))
    rng = np.random.default_rng(2026)
    for K in (1, 7, 64, 259):
        a = rng.integers(-127, 128, K, dtype=np.int16)
        w = rng.integers(-7, 8, (3, K), dtype=np.int16)
        for row in w:
            assert np.array_equal(row, unpack_int4_np(pack_int4_np(row), K))
        acc_numpy = w.astype(np.int64) @ a.astype(np.int64)
        acc_torch = torch.matmul(torch.as_tensor(w.astype(np.int32)), torch.as_tensor(a.astype(np.int32)))
        assert np.array_equal(acc_numpy, acc_torch.numpy().astype(np.int64))
        assert np.max(np.abs(acc_numpy)) < 2**31
    return True


def gpu_print(msg):
    print(msg, flush=True)


def main():
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.nn import functional as F

    arithmetic_self_tests()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable. In Colab: Runtime > Change runtime type > T4 GPU")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    gpu_print("=" * 72)
    gpu_print("TASK 1F — ACTIVATION PTQ & SIGNED INTEGER MAC COMPATIBILITY")
    gpu_print("=" * 72)
    gpu_print("GPU: " + torch.cuda.get_device_name(0))

    global ROOT_BASE
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
    except ImportError:
        gpu_print("Not in Colab: using local filesystem for checkpoints")
    except Exception as e:
        gpu_print("Google Drive mount failed: " + repr(e))
    if not Path("/content/drive/MyDrive").exists():
        ROOT_BASE = FALLBACK_ROOT
    ROOT_BASE.mkdir(parents=True, exist_ok=True)

    # Match the user's successful Task 1E environment. A fresh Colab kernel is recommended.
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
    gpu_print("Loading official Qwen3.5-0.8B (text-only class)...")
    try:
        model, loading = Qwen3_5ForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, **kwargs)
    except TypeError:
        model, loading = Qwen3_5ForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, **kwargs)
    if loading.get("error_msgs"):
        raise RuntimeError("Model loading errors: " + repr(loading["error_msgs"][:5]))
    missing = [k for k in loading.get("missing_keys", [])
               if any(s in k.lower() for s in ("embed_tokens", "layers.", "lm_head", "norm.weight"))]
    if missing:
        raise RuntimeError("Critical weights missing: " + repr(missing[:10]))
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    try:
        model.config.text_config.use_cache = False
    except AttributeError:
        pass
    if model.get_input_embeddings() is None:
        raise RuntimeError("Model embedding layer unavailable")
    input_device = model.get_input_embeddings().weight.device
    if input_device.type == "meta":
        raise RuntimeError("Model parameters uninitialized")

    def load_tokens(split):
        ds = load_dataset(DATASET_ID, DATASET_CONFIG, split=split)
        text = "\n\n".join(s if s is not None else "" for s in ds["text"])
        output = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].contiguous()
        return output

    gpu_print("Loading WikiText-2 TRAIN (calibration) and VALIDATION (evaluation)...")
    train_ids = load_tokens(CALIB_SPLIT)
    val_ids = load_tokens(EVAL_SPLIT)
    if len(train_ids) < CALIB_TOKEN_BUDGET or len(val_ids) < EVAL_OFFSET + EVAL_TOKEN_BUDGET:
        raise RuntimeError("WikiText-2 token counts too short for frozen Task 1F protocol")
    calib_ids = train_ids[:CALIB_TOKEN_BUDGET].clone()
    ids = val_ids[EVAL_OFFSET:EVAL_OFFSET + EVAL_TOKEN_BUDGET].clone()
    T = len(ids)
    del train_ids, val_ids
    assert T == EVAL_TOKEN_BUDGET and STRIDE < MAX_CONTEXT
    token_hash = sha_bytes(ids.numpy().tobytes())
    calib_hash = sha_bytes(calib_ids.numpy().tobytes())

    modules, originals, groups = {}, {}, defaultdict(list)
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or module.weight is None or module.weight.ndim != 2:
            continue
        if any(s in name.lower() for s in ("lm_head", "visual", "vision", "image")):
            continue
        kind, block = classify(name), block_id(name)
        if kind is None or block is None or not module.weight.is_floating_point():
            continue
        modules[name] = module
        groups[kind].append(name)
        originals[name] = module.weight.detach().cpu().clone()
    total_weights = sum(m.weight.numel() for m in modules.values())
    if len(modules) != 186 or total_weights != 497614848:
        raise RuntimeError(f"Task1E manifest mismatch: {len(modules)} modules; {total_weights} weights")
    mixed_names = sorted(n for n in modules if block_id(n) in INT4_BLOCKS)
    mix_hash = sha_bytes(json.dumps(mixed_names).encode())
    expected_mix_hash = "5ccbef3527ef6e262f2f62f0839041942edb9a316dadee7542cb5c5dc37c6915"
    if mix_hash != expected_mix_hash:
        raise RuntimeError("Task1D mixed04 module selection SHA256 differs from frozen policy")
    gpu_print(f"Checked module manifest: 186 linear modules; {total_weights:,} weights")
    gpu_print("Frozen INT4 blocks: " + repr(INT4_BLOCKS))

    # Calibration uses only original-model activations from TRAIN, with fixed
    # max-abs per module for a simple, hardware-reproducible symmetric scale.
    calib_max = {n: 0.0 for n in modules}
    calib_seen = {n: 0 for n in modules}
    snapshots = {}
    sample_names = {}
    for kind in ("gated_attention", "gated_deltanet", "feed_forward"):
        choices = sorted(groups[kind])
        if not choices:
            raise RuntimeError("Missing expected architecture group: " + kind)
        first = next((n for n in choices if block_id(n) in INT4_BLOCKS), choices[0])
        sample_names[kind] = first

    def calibration_hook(name):
        def hook(module, args):
            x = args[0].detach()
            if not torch.is_floating_point(x):
                raise RuntimeError("Non-floating activation encountered: " + name)
            observed = x.float()
            if not torch.isfinite(observed).all():
                raise RuntimeError("Nonfinite calibration activation: " + name)
            calib_max[name] = max(calib_max[name], float(observed.abs().amax().item()))
            calib_seen[name] += 1
            if name in sample_names.values() and name not in snapshots:
                rows = observed.reshape(-1, observed.shape[-1])[:2].detach().cpu().numpy().astype(np.float32)
                snapshots[name] = rows.copy()
            return None
        return hook

    gpu_print("Calibrating static activation scales on independent TRAIN tokens...")
    handles = [m.register_forward_pre_hook(calibration_hook(n)) for n, m in modules.items()]
    try:
        with torch.inference_mode():
            for i in range(0, CALIB_TOKEN_BUDGET, CALIB_SEQUENCE_LENGTH):
                x = calib_ids[i:i + CALIB_SEQUENCE_LENGTH].unsqueeze(0).to(input_device)
                out = model(input_ids=x, use_cache=False, return_dict=True)
                del out, x
                gpu_print(f"Calibration: {min(i + CALIB_SEQUENCE_LENGTH, CALIB_TOKEN_BUDGET)}/{CALIB_TOKEN_BUDGET} TRAIN tokens")
    finally:
        for h in handles:
            h.remove()
    if any(v == 0 for v in calib_seen.values()):
        zero = [n for n, cnt in calib_seen.items() if not cnt]
        raise RuntimeError("Missing activation calibration for modules: " + repr(zero[:8]))
    scales = {n: max(calib_max[n] / 127.0, 1e-12) for n in modules}
    scale_hash = sha_bytes(json.dumps(scales, sort_keys=True).encode())
    calibration = {"split": "train", "tokens": CALIB_TOKEN_BUDGET,
                   "token_sha256": calib_hash, "module_count": len(modules),
                   "scales_sha256": scale_hash, "scales": scales,
                   "observed_forward_calls": calib_seen}

    config = {"version": VERSION, "model": MODEL_ID, "dataset": f"{DATASET_ID}/{DATASET_CONFIG}",
              "calibration_split": CALIB_SPLIT, "calibration_tokens": CALIB_TOKEN_BUDGET,
              "calibration_sha256": calib_hash,
              "evaluation_split": EVAL_SPLIT, "evaluation_offset": EVAL_OFFSET,
              "evaluation_tokens": T, "evaluation_sha256": token_hash,
              "max_context": MAX_CONTEXT, "stride": STRIDE, "loss_chunk": LOSS_CHUNK,
              "seed": SEED, "model_precision": str(dtype), "selected_modules": len(modules),
              "selected_weights": total_weights, "activation_scale_hash": scale_hash,
              "mixed04_blocks": list(INT4_BLOCKS), "mixed04_module_sha256": mix_hash,
              "weight_quantization": "signed symmetric W4/W8 per-output-row, qmax=7/127, fake quant to model dtype",
              "activation_quantization": "signed symmetric A8 static per-linear-module maxabs TRAIN scale, fake quant to model dtype",
              "integer_mac": "sampled signed integer 32-bit dot products; reconstructed with row and activation scales",
              "warning": "FAKE quantization: PPL still uses float/BF16 GEMM, not native INT8 kernels, not RTL performance",
              "experimental_limit": "This validation slice has not been guaranteed entirely unseen in earlier exploratory work"}
    signature = sha_bytes(json.dumps(config, sort_keys=True).encode())
    config["signature"] = signature
    config["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                          "datasets": datasets.__version__}
    config["gpu"] = torch.cuda.get_device_name(0)
    ROOT = ROOT_BASE / signature[:14]
    ROOT.mkdir(parents=True, exist_ok=True)
    atomic_json(ROOT / "run_config.json", config)
    atomic_json(ROOT / "activation_calibration.json", calibration)
    if (ROOT / "ERROR.txt").exists():
        (ROOT / "ERROR.txt").unlink()
    try:
        shutil.copy2(Path(__file__), ROOT / "Task1F_source.py")
    except Exception:
        pass
    gpu_print("Checkpoint folder: " + str(ROOT))

    # Export vectors from REAL calibration activations, not artificial random only.
    # Python int32 and NumPy int64 must agree, and INT4 pack/unpack must round-trip.
    export_index = []
    for kind, name in sample_names.items():
        module = modules[name]
        a = snapshots[name][:2].astype(np.float32)
        scale = np.float32(scales[name])
        aq = np.clip(np.rint(a / scale), -127, 127).astype(np.int8)
        for weight_bits in (8, 4):
            W = originals[name][:8].float()
            Wq_t, sw_t = signed_sym_weight(W, weight_bits)
            Wq = Wq_t.numpy().astype(np.int16)
            sw = sw_t.numpy().reshape(-1).astype(np.float32)
            # Store accumulators in signed int64 for verification; check that
            # all numbers are safely representable in signed int32.
            acc = aq.astype(np.int64) @ Wq.astype(np.int64).T
            if np.max(np.abs(acc)) > 2**31 - 1:
                raise RuntimeError("Int32 overflow in real-activation MAC sample")
            mac_deq = acc.astype(np.float64) * scale.astype(np.float64) * sw.astype(np.float64)[None, :]
            float_reconstruction = (aq.astype(np.float64) * float(scale)) @ (
                Wq.astype(np.float64) * sw[:, None].astype(np.float64)).T
            max_delta = float(np.max(np.abs(mac_deq - float_reconstruction)))
            if not np.allclose(mac_deq, float_reconstruction, rtol=2e-6, atol=1e-5):
                raise RuntimeError(f"Integer MAC reference mismatch in {kind}: {max_delta}")
            prefix = ROOT / ("rtl_vectors_" + kind + "_W" + str(weight_bits) + "A8")
            args = {"activation_int8": aq, "weight_int": Wq.astype(np.int8),
                    "activation_scale_fp32": np.asarray([scale], dtype=np.float32),
                    "weight_scales_fp32": sw, "accumulator_int32": acc.astype(np.int32),
                    "dequantized_output_fp64": mac_deq.astype(np.float64)}
            if weight_bits == 4:
                packed = pack_int4_np(Wq)
                decoded = unpack_int4_np(packed, Wq.size).reshape(Wq.shape)
                if not np.array_equal(decoded, Wq):
                    raise RuntimeError("Hardware INT4 signed packing round trip failed")
                args["packed_weight_int4_nibbles"] = packed
                weight_hex = [f"{int(q):02x}" for q in packed]
            else:
                weight_hex = [f"{int(q) & 255:02x}" for q in Wq.reshape(-1)]
            np.savez_compressed(str(prefix) + ".npz", **args)
            (ROOT / (prefix.name + "_weight.hex")).write_text("\n".join(weight_hex) + "\n", encoding="ascii")
            (ROOT / (prefix.name + "_activation.hex")).write_text(
                "\n".join(f"{int(q) & 255:02x}" for q in aq.reshape(-1)) + "\n", encoding="ascii")
            (ROOT / (prefix.name + "_accumulator.hex")).write_text(
                "\n".join(f"{int(q) & 0xFFFFFFFF:08x}" for q in acc.reshape(-1)) + "\n", encoding="ascii")
            export_index.append({"group": kind, "module": name, "weight_bits": weight_bits,
                                 "A_shape": list(aq.shape), "W_shape": list(Wq.shape),
                                 "K": int(aq.shape[1]), "max_accumulator_abs": int(np.max(np.abs(acc))),
                                 "max_integer_vs_float_reconstruction_abs_error": max_delta,
                                 "vector_file": prefix.name + ".npz",
                                 "hex_weight": prefix.name + "_weight.hex",
                                 "hex_activation": prefix.name + "_activation.hex",
                                 "hex_accumulator": prefix.name + "_accumulator.hex"})
    atomic_json(ROOT / "integer_mac_vector_manifest.json", {
        "status": "PASS", "vectors": export_index,
        "hex_format": "Each line one byte (2 hex digits); INT4 packed low nibble first. Accumulator one 32-bit two's-complement word (8 hex digits) per line. Flatten arrays row-major.",
        "note": "Golden vectors use integer dot product exactly, then dequantize; full model PPL uses fake activation quantization and float matmul."})
    gpu_print("Integer-MAC reference vectors: 6 vectors (3 groups x W4/W8), signed checks PASS")

    # Maintain identical per-output-row W8/W4 quantization recipe as Task 1E.
    current_bits = {n: 16 for n in modules}

    def set_weights(tag):
        desired = ("fp" if tag == "original_fp" else "mixed" if tag.startswith("mixed04") else "int8")
        with torch.no_grad():
            count = 0
            for name, module in modules.items():
                bits = 16 if desired == "fp" else 4 if desired == "mixed" and name in mixed_names else 8
                if current_bits[name] == bits:
                    continue
                if bits == 16:
                    module.weight.copy_(originals[name].to(device=module.weight.device, dtype=module.weight.dtype))
                else:
                    W = originals[name].to(module.weight.device)
                    q, s = signed_sym_weight(W, bits)
                    module.weight.copy_((q.float() * s).to(dtype=module.weight.dtype))
                current_bits[name] = bits
                count += 1
        gpu_print(f"Weight policy for {tag}: changed {count} modules")

    active_activation = False
    activation_probe = False
    clip_stats = defaultdict(lambda: {"seen_elements": 0, "clipped_elements": 0,
                                      "absolute_error_sum": 0.0, "max_abs_input": 0.0})
    scale_tensors = {}  # per module/device cache

    def activation_hook(name):
        def hook(module, args):
            if not active_activation:
                return None
            x = args[0]
            # Linear supports any leading dimensions; quantization is elementwise.
            if not torch.is_floating_point(x):
                raise RuntimeError("Nonfloat linear input: " + name)
            key = (name, str(x.device))
            if key not in scale_tensors:
                scale_tensors[key] = torch.tensor(scales[name], device=x.device, dtype=torch.float32)
            scale = scale_tensors[key]
            xf = x.float()
            qf = (xf / scale).round().clamp(-127.0, 127.0)
            xd = (qf * scale).to(dtype=x.dtype)
            if activation_probe:
                stat = clip_stats[name]
                stat["seen_elements"] += x.numel()
                stat["clipped_elements"] += int((xf.abs() > (127.0 * scale)).sum().item())
                stat["absolute_error_sum"] += float((xf - xd.float()).abs().sum().item())
                stat["max_abs_input"] = max(stat["max_abs_input"], float(xf.abs().amax().item()))
            return (xd,) + args[1:]
        return hook

    hooks = [module.register_forward_pre_hook(activation_hook(name))
             for name, module in modules.items()]

    scenarios = [
        ("original_fp", False),
        ("all_int8_weight_only", False),
        ("mixed04_weight_only", False),
        ("all_int8_w8a8_fake", True),
        ("mixed04_w4a8_fake", True),
    ]
    results = {}
    try:
        for tag, use_activations in scenarios:
            policy_hash = sha_bytes(json.dumps({"tag": tag, "act": use_activations,
                                               "scale_hash": scale_hash,
                                               "mixed_hash": mix_hash}, sort_keys=True).encode())
            completed_path = ROOT / f"{tag}_result.json"
            progress_path = ROOT / f"{tag}_progress.json"
            cached = read_json(completed_path)
            if (cached and cached.get("status") == "COMPLETE" and cached.get("signature") == signature
                    and cached.get("policy_hash") == policy_hash
                    and cached.get("scored_predictions") == T - 1
                    and math.isclose(math.exp(cached["nll_total"] / (T - 1)), cached["ppl"], rel_tol=1e-10)):
                gpu_print(f"SKIP completed {tag}: PPL={cached['ppl']:.6f}")
                results[tag] = cached
                continue
            set_weights(tag)
            active_activation = use_activations
            checkpoint = read_json(progress_path)
            if (checkpoint and checkpoint.get("signature") == signature
                    and checkpoint.get("policy_hash") == policy_hash):
                nll = float(checkpoint["nll_total"])
                count = int(checkpoint["scored_total"])
                prev_end = int(checkpoint["prev_end"])
                next_start = int(checkpoint["next_start"])
                windows = checkpoint["windows"]
                if not (0 <= count <= T - 1 and 0 <= next_start <= T
                        and next_start % STRIDE == 0 and prev_end <= T
                        and len({w["window"] for w in windows}) == len(windows)):
                    raise RuntimeError("Invalid checkpoint for " + tag)
                gpu_print(f"RESUME {tag}: {count}/{T-1} predictions already scored")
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
                    labels = x[0, 1:].to(logits.device)
                    first_new = max(0, prev_end - start - 1)
                    block_nll, block_count = 0.0, 0
                    for left in range(first_new, int(labels.numel()), LOSS_CHUNK):
                        right = min(left + LOSS_CHUNK, int(labels.numel()))
                        block_nll += float(F.cross_entropy(logits[left:right].float(), labels[left:right],
                                                          reduction="sum").item())
                        block_count += right - left
                    nll += block_nll
                    count += block_count
                    prev_end = end
                    windows.append({"window": len(windows) + 1, "start": start, "end": end,
                                    "scored": block_count, "nll": block_nll})
                    del x, out, logits, labels
                    if len(windows) % CHECKPOINT_EVERY_WINDOWS == 0 or end == T:
                        atomic_json(progress_path, {"status": "PROGRESS", "signature": signature,
                            "policy_hash": policy_hash, "nll_total": nll, "scored_total": count,
                            "prev_end": prev_end, "next_start": start + STRIDE, "windows": windows})
                        gpu_print(f"{tag}: {count:,}/{T-1:,} predictions; partial PPL={math.exp(nll/count):.5f}")
                    if end == T:
                        break
            if count != T - 1:
                raise RuntimeError(f"Incomplete coverage for {tag}: {count} vs {T-1}")
            if sum(w["scored"] for w in windows) != count:
                raise RuntimeError("Saved scored token count mismatch")
            if not math.isclose(sum(w["nll"] for w in windows), nll, rel_tol=1e-9, abs_tol=0.005):
                raise RuntimeError("Saved loss sum mismatch")
            v = {"tag": tag, "status": "COMPLETE", "signature": signature,
                 "policy_hash": policy_hash, "activation_int8_fake": use_activations,
                 "nll_total": nll, "scored_predictions": count,
                 "ppl": math.exp(nll / count), "mean_ce_nats": nll / count,
                 "windows": windows, "window_count": len(windows),
                 "duration_this_invocation_sec": round(time.time() - t0, 2)}
            atomic_json(completed_path, v)
            results[tag] = v
            gpu_print(f"DONE {tag}: PPL={v['ppl']:.6f}")
            pack_results(ROOT, OUTPUT_ZIP)

        # Separate diagnostic PROBE on first 128 eval tokens. Does not alter
        # any reported evaluation PPL or policy rankings.
        set_weights("mixed04_w4a8_fake")
        active_activation = True
        activation_probe = True
        probe_x = ids[:128].unsqueeze(0).to(input_device)
        with torch.inference_mode():
            _ = model(input_ids=probe_x, use_cache=False, return_dict=True)
        del _, probe_x
        activation_probe = False
        active_activation = False
        diag_rows = []
        for name in sorted(clip_stats):
            s = clip_stats[name]
            diag_rows.append({"module": name, "category": classify(name),
                              "block": block_id(name), "scale": scales[name],
                              "elements_probed": s["seen_elements"],
                              "clipped_fraction": s["clipped_elements"] / max(s["seen_elements"], 1),
                              "mean_activation_abs_error": s["absolute_error_sum"] / max(s["seen_elements"], 1),
                              "max_abs_evaluation_input": s["max_abs_input"]})
        with (ROOT / "activation_error_diagnostics.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=diag_rows[0].keys())
            writer.writeheader()
            writer.writerows(diag_rows)
    finally:
        for h in hooks:
            h.remove()

    required = {tag for tag, _ in scenarios}
    if set(results) != required:
        raise RuntimeError("Some scenarios are missing: " + repr(required - set(results)))
    base_ppl = results["original_fp"]["ppl"]
    summary_rows = []
    for tag, _ in scenarios:
        r = results[tag]
        row = {"scenario": tag, "ppl": r["ppl"], "cross_entropy_nats": r["mean_ce_nats"],
               "relative_ppl_vs_fp_pct": 100 * (r["ppl"] / base_ppl - 1),
               "scored_predictions": r["scored_predictions"]}
        summary_rows.append(row)
    with (ROOT / "policy_comparison.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    output = {"status": "TASK_1F_COMPLETE", "config": config,
              "results": {tag: {k: v for k, v in result.items() if k != "windows"}
                          for tag, result in results.items()},
              "activation_probe_count": len(diag_rows),
              "integer_mac_vector_manifest": export_index,
              "limitations": [
                  "Evaluation is on a WikiText-2 VALIDATION slice, not a fresh independent test benchmark.",
                  "Activation scales are static max-abs estimates from 1024 TRAIN tokens. A larger calibration study is needed for general claims.",
                  "Fake quantization dequantizes A and W into floating point for PPL; it does not execute native integer MAC kernels.",
                  "Only sampled real linear MACs are checked for exact signed integer arithmetic; entire hybrid DeltaNet model is NOT implemented as RTL.",
                  "INT4 and INT8 buffers/weight bytes are estimates, not actual GPU memory or synthesizable FPGA inference throughput.",
                  "No PPA/energy improvement is established; Yosys will be used later subject to lecturer approval.",
                  "Assignment names Qwen3-0.8B, while working model is Qwen3.5-0.8B: lecturer approval required.",
              ]}
    atomic_json(ROOT / "results.json", output)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([r["scenario"] for r in summary_rows], [r["ppl"] for r in summary_rows])
    ax.set_ylabel("Perplexity (lower is better)")
    ax.set_title("Task 1F: weight & static activation quantization screening")
    ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(ROOT / "task1f_ppl_comparison.png", dpi=170)
    plt.close(fig)
    (ROOT / "README_RESULTS.txt").write_text(
        "TASK 1F — Qwen3.5-0.8B (course Option 2)\n"
        "Calibration: TRAIN 1024 tokens; EVAL: VALIDATION offset 8192, length 8192.\n"
        "Weights: symmetric per-output-channel W8/W4; activation static per-module A8.\n"
        "Five policies: FP, W8 only, W4/8 only, W8A8 fake, W4/8+A8 fake.\n"
        "Integer-MAC reference checked on three real-activation module samples.\n"
        "Weight/activation quantization is fake during inference: no native integer model execution.\n"
        "Do not compare absolute PPL against Task 1E because dataset/context differ.\n"
        "Do not infer Yosys area, timing, power, TOPS/W, or true INT8 speedup.\n", encoding="utf-8")
    pack_results(ROOT, OUTPUT_ZIP)
    gpu_print("=" * 72)
    gpu_print("TASK 1F COMPLETE — SIMULATED PPL + INTEGER MAC REFERENCES")
    for r in summary_rows:
        gpu_print(f"{r['scenario']}: PPL={r['ppl']:.6f}; relative vs FP={r['relative_ppl_vs_fp_pct']:+.3f}%")
    gpu_print("Checkpoints: " + str(ROOT))
    gpu_print("Results ZIP: " + str(OUTPUT_ZIP))
    return ROOT


if __name__ == "__main__":
    try:
        final_root = main()
    except BaseException as e:
        detail = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        base = ROOT_BASE if ROOT_BASE.exists() else FALLBACK_ROOT
        folders = (sorted((p for p in base.glob("*") if p.is_dir()),
                          key=lambda p: p.stat().st_mtime, reverse=True)
                   if base.exists() else [])
        target = folders[0] if folders else FALLBACK_ROOT
        target.mkdir(parents=True, exist_ok=True)
        (target / "ERROR.txt").write_text(detail, encoding="utf-8")
        pack_results(target, OUTPUT_ZIP)
        gpu_print("TASK 1F ERROR — diagnostic and any checkpoint results saved in ZIP")
        gpu_print(detail[-3500:])
        try:
            from google.colab import files
            files.download(str(OUTPUT_ZIP))
        except Exception as e2:
            gpu_print("Automatic ZIP download failed: " + repr(e2))
        raise
    else:
        try:
            from google.colab import files
            files.download(str(OUTPUT_ZIP))
            gpu_print("ZIP download triggered")
        except ImportError:
            gpu_print("Results saved: " + str(OUTPUT_ZIP))
        except Exception as e:
            gpu_print("Automatic ZIP download failed: " + repr(e))
            gpu_print("ZIP still saved: " + str(OUTPUT_ZIP))
