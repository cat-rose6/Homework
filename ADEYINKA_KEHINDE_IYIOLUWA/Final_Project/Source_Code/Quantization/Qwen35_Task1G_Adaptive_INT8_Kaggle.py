"""Task 1G: controlled W8A8 activation quantization comparison.
Derived from Task 1F; fake quantization of selected Linear inputs/weights only.
All fixed candidate policies evaluated on original and disjoint validation slices.
No native integer inference, hardware timing, or PPA claims.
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

VERSION = "task1g_adaptive_a8_kaggle_v1"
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
ROOT_BASE = Path("/kaggle/working/Qwen35_Task1G_Adaptive_INT8")
FALLBACK_ROOT = ROOT_BASE
OUTPUT_ZIP = Path("/kaggle/working/Qwen35_Task1G_Adaptive_INT8_Kaggle_Results.zip")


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
        raise RuntimeError("CUDA GPU unavailable. In Kaggle: Settings > Accelerator > GPU; Internet On")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    gpu_print("=" * 72)
    gpu_print("TASK 1G — ADAPTIVE INT8 ACTIVATION PTQ")
    gpu_print("=" * 72)
    gpu_print("GPU: " + torch.cuda.get_device_name(0))

    ROOT_BASE.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", "/kaggle/temp/task1g_hf_cache")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Install the original experimental dependency versions in this fresh process.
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

    # Native BF16 requires Ampere or newer. T4 may report emulated BF16 support.
    capability = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if capability[0] >= 8 and torch.cuda.is_bf16_supported() else torch.float16
    gpu_print(f"CUDA devices: {torch.cuda.device_count()}; capability: {capability}; dtype: {dtype}")
    if dtype != torch.bfloat16:
        gpu_print("WARNING: FP16 fallback; compare only against this run's baseline, not historical BF16 PPL.")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    kwargs = {"device_map": {"": 0}, "low_cpu_mem_usage": True, "output_loading_info": True}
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
    if len(train_ids) < CALIB_TOKEN_BUDGET or len(val_ids) < EVAL_OFFSET + 2 * EVAL_TOKEN_BUDGET:
        raise RuntimeError("WikiText-2 token counts too short for frozen Task 1F protocol")
    calib_ids = train_ids[:CALIB_TOKEN_BUDGET].clone()
    ids = val_ids[EVAL_OFFSET:EVAL_OFFSET + EVAL_TOKEN_BUDGET].clone()
    T = len(ids)
    second_ids = val_ids[EVAL_OFFSET+T:EVAL_OFFSET+2*T].clone()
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
    channel_max = {}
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
            peak = observed.reshape(-1, observed.shape[-1]).abs().amax(dim=0).cpu()
            channel_max[name] = torch.maximum(channel_max[name], peak) if name in channel_max else peak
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


    import datetime
    run_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    ROOT = ROOT_BASE / run_id
    ROOT.mkdir(parents=True, exist_ok=False)
    global ACTIVE_ROOT
    ACTIVE_ROOT = ROOT
    shutil.copy2(Path(__file__), ROOT / "Task1G_source.py")
    slices = {"task1f_replay": ids, "disjoint_validation": second_ids}
    policies = [
        ("bf16_or_fp16_reference", "fp", "none"),
        ("w8_only", "w8", "none"),
        ("w8a8_static_original", "w8", "static"),
        ("w8a8_dynamic_token", "w8", "dynamic"),
        ("w8a8_dynamic_pow2", "w8", "pow2"),
        ("w8a8_smooth_dynamic", "smooth", "dynamic"),
        ("mixed04_weight_only", "mixed", "none"),
        ("mixed04_static_a8", "mixed", "static"),
        ("mixed04_dynamic_a8", "mixed", "dynamic"),
    ]
    config = {"version": VERSION, "model": MODEL_ID,
              "model_commit": getattr(model.config, "_commit_hash", None),
              "dataset": DATASET_ID + "/" + DATASET_CONFIG,
              "dtype": str(dtype), "gpu": torch.cuda.get_device_name(0),
              "cuda_capability": list(capability), "cuda_visible_device_count": torch.cuda.device_count(),
              "device_policy": "single GPU (0); no data parallelism",
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "datasets": datasets.__version__},
              "module_count": len(modules), "selected_weights": total_weights,
              "calibration_tokens": CALIB_TOKEN_BUDGET, "calibration_sha256": calib_hash,
              "calibration_split": CALIB_SPLIT, "calibration_sequence_length": CALIB_SEQUENCE_LENGTH,
              "slices": {name: {"offset": EVAL_OFFSET+i*T, "tokens": T, "sha256": sha_bytes(t.numpy().tobytes())} for i,(name,t) in enumerate(slices.items())},
              "evaluation_split": EVAL_SPLIT, "max_context": MAX_CONTEXT, "stride": STRIDE,
              "mixed04_blocks": list(INT4_BLOCKS), "mixed04_module_sha256": mix_hash,
              "smooth_alpha": 0.5, "smooth_scale_clamp": [0.01,100.0],
              "policies": policies, "target_ppl_penalty_pct": 5.0,
              "scope": "fake quantization only; no native integer inference or RTL integration; both validation slices exploratory, not untouched test data"}
    atomic_json(ROOT / "run_config.json", config)
    atomic_json(ROOT / "activation_calibration.json", calibration)
    np.savez_compressed(ROOT / "calibration_channel_max.npz", **{n:t.numpy() for n,t in channel_max.items()})

    # SmoothQuant-style equivalent transform: x' = x / s, W' = W * s.
    # Independent Linear-input transforms (no norm folding); hardware cost not assessed.
    smooth = {}
    for name in modules:
        amax = channel_max[name].float().clamp_min(1e-6)
        wmax = originals[name].float().abs().amax(dim=0).clamp_min(1e-6)
        smooth[name] = (amax.sqrt() / wmax.sqrt()).clamp(0.01,100.0)
        assert torch.isfinite(smooth[name]).all() and (smooth[name]>0).all()
    np.savez_compressed(ROOT / "smoothing_scales.npz", **{n:t.numpy() for n,t in smooth.items()})
    smooth_gpu = {n: s.to(modules[n].weight.device) for n,s in smooth.items()}

    def set_weights(kind):
        with torch.no_grad():
            for name,m in modules.items():
                W = originals[name].to(m.weight.device)
                if kind == "fp":
                    m.weight.copy_(W)
                else:
                    if kind == "smooth":
                        W = W.float() * smooth_gpu[name][None,:]
                    bits = 4 if kind == "mixed" and name in mixed_names else 8
                    q,s = signed_sym_weight(W,bits)
                    m.weight.copy_((q.float()*s).to(m.weight.dtype))

    def quantize(x,mode,static_scale=None):
        xf = x.float()
        if mode == "static":
            s = torch.as_tensor(static_scale,device=x.device,dtype=torch.float32)
        else:
            s = (xf.abs().amax(dim=-1,keepdim=True)/127.0).clamp_min(1e-12)
            if mode == "pow2":
                s = torch.exp2(torch.ceil(torch.log2(s)))
        q = torch.round(xf/s).clamp(-127,127)
        return q,s

    # Local arithmetic and quantization invariants, also executed on actual GPU.
    x = torch.tensor([[0.,0.,0.],[-100.,1.,100.],[.001,-.002,.003]],device=input_device)
    for mode in ("static","dynamic","pow2"):
        q,s=quantize(x,mode,1.0)
        assert torch.isfinite(q*s).all() and (q.abs()<=127).all()
        if mode != "static":
            assert (x.abs() <= 127*s+1e-6).all()
            assert ((x-q*s).abs() <= s/2+1e-6).all()
    q,s=quantize(x,"dynamic")
    assert s.shape == (3,1)
    # No dependence on future token rows.
    q2,s2=quantize(x[:2],"dynamic")
    assert torch.equal(q[:2],q2) and torch.equal(s[:2],s2)
    # Verify exact sampled integer dot products with a per-token scalar scale.
    mac_checks=[]
    for name,a_np in snapshots.items():
        a=torch.from_numpy(a_np).float()
        for mode in ("dynamic","pow2"):
            qa,sa=quantize(a,mode)
            for bits in (4,8):
                qw,sw=signed_sym_weight(originals[name][:8],bits)
                ai=qa.numpy().astype(np.int64); wi=qw.numpy().astype(np.int64)
                acc=ai@wi.T
                assert np.max(np.abs(acc))<=2**31-1
                actual=acc*sa.numpy().astype(np.float64)*sw.numpy().astype(np.float64).T
                expected=(ai*sa.numpy().astype(np.float64))@(wi*sw.numpy().astype(np.float64)).T
                assert np.allclose(actual,expected,rtol=2e-6,atol=1e-5)
                mac_checks.append({"module":name,"mode":mode,"bits":bits,"max_abs_acc":int(np.max(np.abs(acc)))})
    atomic_json(ROOT / "arithmetic_checks.json", {"status":"PASS","checks":mac_checks})
    mode="none"; weight_kind="fp"; probe=False; stats={}
    def make_hook(name):
        def hook(m,args):
            if mode=="none": return None
            x=args[0]
            xf=x.float()
            if weight_kind=="smooth": xf=xf/smooth_gpu[name]
            q,s=quantize(xf,mode,scales[name])
            out=(q*s).to(x.dtype)
            if probe:
                delta=(xf-out.float())
                count=xf.numel()
                stats[name]={"module":name,"block":block_id(name),"category":classify(name),
                             "elements":count,"clipped_fraction":float((xf.abs()>127*s).float().mean().item()),
                             "relative_rmse":float((delta.square().mean()/(xf.square().mean().clamp_min(1e-30))).sqrt().item()),
                             "max_abs_input":float(xf.abs().max().item())}
            return (out,)+args[1:]
        return hook
    hooks=[m.register_forward_pre_hook(make_hook(n)) for n,m in modules.items()]
    results=[]
    def save_summary():
        refs={r['slice']:r['ppl'] for r in results if r['policy']=='bf16_or_fp16_reference'}
        for r in results:
            r['relative_ppl_pct']=100*(r['ppl']/refs[r['slice']]-1)
        if results:
            with (ROOT/'policy_comparison.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
        atomic_json(ROOT/'results.json', {'status':'COMPLETE' if len(results)==len(slices)*len(policies) else 'PARTIAL','config':config,'results':results})
        pack_results(ROOT,OUTPUT_ZIP)
    try:
        for tag,weight_kind,mode in policies:
            set_weights(weight_kind)
            for slice_name, tokens in slices.items():
                nll=0.; count=0; prev_end=1; windows=[]
                t0=time.time()
                with torch.inference_mode():
                    for start in range(0,len(tokens)-1,STRIDE):
                        end=min(start+MAX_CONTEXT,len(tokens))
                        x=tokens[start:end].unsqueeze(0).to(input_device)
                        out=model(input_ids=x,use_cache=False,return_dict=True)
                        logits=out.logits[0,:-1]; labels=x[0,1:].to(logits.device)
                        first=max(0,prev_end-start-1); loss=0.; c=0
                        for left in range(first,labels.numel(),LOSS_CHUNK):
                            right=min(left+LOSS_CHUNK,labels.numel())
                            loss+=float(F.cross_entropy(logits[left:right].float(),labels[left:right],reduction='sum').item()); c+=right-left
                        assert math.isfinite(loss)
                        nll+=loss; count+=c; prev_end=end
                        windows.append({'start':start,'end':end,'scored':c,'nll':loss})
                        del x,out,logits,labels
                        if len(windows)%4==0 or end==len(tokens):
                            atomic_json(ROOT/f'{tag}_{slice_name}_windows.json',{'windows':windows,'nll':nll,'scored':count})
                            gpu_print(f'{tag} | {slice_name}: {count}/{len(tokens)-1} | PPL {math.exp(nll/count):.4f}')
                        if end==len(tokens): break
                assert count==len(tokens)-1 and sum(w['scored'] for w in windows)==count
                results.append({'policy':tag,'slice':slice_name,'ppl':math.exp(nll/count),'nll':nll,'scored_predictions':count,'seconds':round(time.time()-t0,2)})
                save_summary()
            if mode!='none':
                # Separate diagnostic from calibration TRAIN (not used to choose policies).
                stats={}; probe=True
                with torch.inference_mode():
                    o=model(input_ids=calib_ids[:128].unsqueeze(0).to(input_device),use_cache=False,return_dict=True)
                    del o
                probe=False
                if stats:
                    with (ROOT/f'{tag}_train_diagnostics.csv').open('w',newline='',encoding='utf-8') as f:
                        w=csv.DictWriter(f,fieldnames=list(next(iter(stats.values()))));w.writeheader();w.writerows(stats.values())
    finally:
        for h in hooks:h.remove()
    save_summary()
    fig,ax=plt.subplots(figsize=(11,6))
    x=np.arange(len(policies)); width=.38
    for i,sl in enumerate(slices):
        ax.bar(x+(i-.5)*width,[next(r['ppl'] for r in results if r['slice']==sl and r['policy']==p[0]) for p in policies],width,label=sl)
    ax.set_xticks(x,[p[0] for p in policies],rotation=35,ha='right');ax.set_ylabel('Perplexity (lower is better)');ax.legend();fig.tight_layout();fig.savefig(ROOT/'ppl_comparison.png',dpi=180);plt.close(fig)
    # Acceptance against fresh matched reference on BOTH slices; not a claim of test generalization.
    target=[]
    for tag,_,mode0 in policies:
        if mode0=='none':continue
        rr=[r for r in results if r['policy']==tag]
        target.append({'policy':tag,'passes_5pct_both_slices':all(r['relative_ppl_pct']<=5 for r in rr),'relative_ppl_pct_by_slice':{r['slice']:r['relative_ppl_pct'] for r in rr}})
    atomic_json(ROOT/'target_assessment.json',target)
    pack_results(ROOT,OUTPUT_ZIP)
    gpu_print('COMPLETE: '+str(OUTPUT_ZIP))
    return ROOT

ACTIVE_ROOT=None
if __name__=='__main__':
    try:
        main()
    except BaseException:
        target=ACTIVE_ROOT or FALLBACK_ROOT/'startup_error'
        target.mkdir(parents=True,exist_ok=True)
        (target/'ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8')
        pack_results(target,OUTPUT_ZIP)
        raise
    finally:
        if OUTPUT_ZIP.exists():
            gpu_print("ZIP saved in Kaggle Output: " + str(OUTPUT_ZIP))
