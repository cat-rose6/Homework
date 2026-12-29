"""Task 1H: frozen-policy cross-benchmark validation. Existing quantizers, not a novelty claim.
Full WikiText-2 test (previously used in Task 1E), fixed 512-example LAMBADA English test subset.
Fake quantization of selected Linear inputs and weights; no native integer inference or hardware performance claims.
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

VERSION = "task_ghab_combined_kaggle_v1"
MODEL_ID = "Qwen/Qwen3.5-0.8B"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
CALIB_SPLIT = "train"
EVAL_SPLIT = "test"
CALIB_TOKEN_BUDGET = 1024
CALIB_SEQUENCE_LENGTH = 256
# 0..6143 was used by Task 1D to select mixed04. Do not select policies here.
EVAL_OFFSET = 8192
EVAL_TOKEN_BUDGET = 8192
MAX_CONTEXT = 1024
STRIDE = 512
LOSS_CHUNK = 16
SEED = 2026
CHECKPOINT_EVERY_WINDOWS = 16
INT4_BLOCKS = (3, 8, 9, 13)
ROOT_BASE = Path("/kaggle/working/Qwen35_TaskGHAB_Combined")
FALLBACK_ROOT = ROOT_BASE
OUTPUT_ZIP = Path("/kaggle/working/Qwen35_TaskGHAB_Combined_Kaggle_Results.zip")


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


# Task 1G evidence + Task 4A preliminary literature audit + Task 4B pilot.
G_EVIDENCE = json.loads('{"archive_sha256": "7adef6b0097a7373f2e70d39818916cee0a1947960a51a9fe9e8fae9a25d5e35", "source_archive": "Qwen35_Task1G_Adaptive_INT8_Kaggle_Results.zip", "original_results": {"status": "COMPLETE", "config": {"version": "task1g_adaptive_a8_kaggle_v1", "model": "Qwen/Qwen3.5-0.8B", "model_commit": null, "dataset": "Salesforce/wikitext/wikitext-2-raw-v1", "dtype": "torch.float16", "gpu": "Tesla T4", "cuda_capability": [7, 5], "cuda_visible_device_count": 2, "device_policy": "single GPU (0); no data parallelism", "versions": {"torch": "2.11.0+cu130", "transformers": "5.24.1", "datasets": "5.2.0"}, "module_count": 186, "selected_weights": 497614848, "calibration_tokens": 1024, "calibration_sha256": "2143a0b76fbee3831081d88e2835c2bb421e9c3e50199a59159d9c643b1f8f72", "calibration_split": "train", "calibration_sequence_length": 256, "slices": {"task1f_replay": {"offset": 8192, "tokens": 8192, "sha256": "e0e62b5f209c3afcdfec9f1e7b2419a43cf67a276ec05e6d76a4d00b28f5f8bd"}, "disjoint_validation": {"offset": 16384, "tokens": 8192, "sha256": "e5da1d9a12ad2f73e27f476ca804db69cfe62c3c56bcc9bf36bcb6bfd31c2914"}}, "evaluation_split": "validation", "max_context": 1024, "stride": 512, "mixed04_blocks": [3, 8, 9, 13], "mixed04_module_sha256": "5ccbef3527ef6e262f2f62f0839041942edb9a316dadee7542cb5c5dc37c6915", "smooth_alpha": 0.5, "smooth_scale_clamp": [0.01, 100.0], "policies": [["bf16_or_fp16_reference", "fp", "none"], ["w8_only", "w8", "none"], ["w8a8_static_original", "w8", "static"], ["w8a8_dynamic_token", "w8", "dynamic"], ["w8a8_dynamic_pow2", "w8", "pow2"], ["w8a8_smooth_dynamic", "smooth", "dynamic"], ["mixed04_weight_only", "mixed", "none"], ["mixed04_static_a8", "mixed", "static"], ["mixed04_dynamic_a8", "mixed", "dynamic"]], "target_ppl_penalty_pct": 5.0, "scope": "fake quantization only; no native integer inference or RTL integration; both validation slices exploratory, not untouched test data"}, "results": [{"policy": "bf16_or_fp16_reference", "slice": "task1f_replay", "ppl": 12.010703777860261, "nll": 20361.173332214355, "scored_predictions": 8191, "seconds": 3.35, "relative_ppl_pct": 0.0}, {"policy": "bf16_or_fp16_reference", "slice": "disjoint_validation", "ppl": 18.084666524577127, "nll": 23713.472712516785, "scored_predictions": 8191, "seconds": 3.35, "relative_ppl_pct": 0.0}, {"policy": "w8_only", "slice": "task1f_replay", "ppl": 12.033034188335106, "nll": 20376.387975215912, "scored_predictions": 8191, "seconds": 3.38, "relative_ppl_pct": 0.18592091594171745}, {"policy": "w8_only", "slice": "disjoint_validation", "ppl": 18.196167391329645, "nll": 23763.819211006165, "scored_predictions": 8191, "seconds": 3.4, "relative_ppl_pct": 0.6165491998483263}, {"policy": "w8a8_static_original", "slice": "task1f_replay", "ppl": 17.97502555677626, "nll": 23663.66241836548, "scored_predictions": 8191, "seconds": 4.21, "relative_ppl_pct": 49.65838712890609}, {"policy": "w8a8_static_original", "slice": "disjoint_validation", "ppl": 27.381291947292684, "nll": 27111.06329727173, "scored_predictions": 8191, "seconds": 4.24, "relative_ppl_pct": 51.40612026260705}, {"policy": "w8a8_dynamic_token", "slice": "task1f_replay", "ppl": 12.127556992124738, "nll": 20440.47914171219, "scored_predictions": 8191, "seconds": 4.4, "relative_ppl_pct": 0.9729089687473325}, {"policy": "w8a8_dynamic_token", "slice": "disjoint_validation", "ppl": 18.359926415736926, "nll": 23837.205560684204, "scored_predictions": 8191, "seconds": 4.4, "relative_ppl_pct": 1.522062299493987}, {"policy": "w8a8_dynamic_pow2", "slice": "task1f_replay", "ppl": 12.307056371845093, "nll": 20560.825295448303, "scored_predictions": 8191, "seconds": 4.41, "relative_ppl_pct": 2.4674040711178735}, {"policy": "w8a8_dynamic_pow2", "slice": "disjoint_validation", "ppl": 18.703401750150547, "nll": 23989.026087760925, "scored_predictions": 8191, "seconds": 4.42, "relative_ppl_pct": 3.421325047562007}, {"policy": "w8a8_smooth_dynamic", "slice": "task1f_replay", "ppl": 12.149356177724417, "nll": 20455.18918132782, "scored_predictions": 8191, "seconds": 4.63, "relative_ppl_pct": 1.1544069558999448}, {"policy": "w8a8_smooth_dynamic", "slice": "disjoint_validation", "ppl": 18.218153856065918, "nll": 23773.71043777466, "scored_predictions": 8191, "seconds": 4.65, "relative_ppl_pct": 0.7381243735259391}, {"policy": "mixed04_weight_only", "slice": "task1f_replay", "ppl": 11.798385321835491, "nll": 20215.082352638245, "scored_predictions": 8191, "seconds": 3.57, "relative_ppl_pct": -1.7677436722412843}, {"policy": "mixed04_weight_only", "slice": "disjoint_validation", "ppl": 17.551256112639244, "nll": 23468.243140220642, "scored_predictions": 8191, "seconds": 3.59, "relative_ppl_pct": -2.949517544119362}, {"policy": "mixed04_static_a8", "slice": "task1f_replay", "ppl": 18.13039876344292, "nll": 23734.15984725952, "scored_predictions": 8191, "seconds": 4.37, "relative_ppl_pct": 50.95200996350688}, {"policy": "mixed04_static_a8", "slice": "disjoint_validation", "ppl": 27.436777403200853, "nll": 27127.644746780396, "scored_predictions": 8191, "seconds": 4.39, "relative_ppl_pct": 51.71292965736567}, {"policy": "mixed04_dynamic_a8", "slice": "task1f_replay", "ppl": 11.944240762333706, "nll": 20315.721341609955, "scored_predictions": 8191, "seconds": 4.61, "relative_ppl_pct": -0.5533648714996064}, {"policy": "mixed04_dynamic_a8", "slice": "disjoint_validation", "ppl": 17.745918803062487, "nll": 23558.590215682983, "scored_predictions": 8191, "seconds": 4.64, "relative_ppl_pct": -1.8731211938814551}]}, "arithmetic_checks": {"status": "PASS", "checks": [{"module": "model.layers.3.self_attn.k_proj", "mode": "dynamic", "bits": 4, "max_abs_acc": 1393}, {"module": "model.layers.3.self_attn.k_proj", "mode": "dynamic", "bits": 8, "max_abs_acc": 26856}, {"module": "model.layers.3.self_attn.k_proj", "mode": "pow2", "bits": 4, "max_abs_acc": 757}, {"module": "model.layers.3.self_attn.k_proj", "mode": "pow2", "bits": 8, "max_abs_acc": 14618}, {"module": "model.layers.13.linear_attn.in_proj_a", "mode": "dynamic", "bits": 4, "max_abs_acc": 3417}, {"module": "model.layers.13.linear_attn.in_proj_a", "mode": "dynamic", "bits": 8, "max_abs_acc": 65067}, {"module": "model.layers.13.linear_attn.in_proj_a", "mode": "pow2", "bits": 4, "max_abs_acc": 2641}, {"module": "model.layers.13.linear_attn.in_proj_a", "mode": "pow2", "bits": 8, "max_abs_acc": 50295}, {"module": "model.layers.13.mlp.down_proj", "mode": "dynamic", "bits": 4, "max_abs_acc": 865}, {"module": "model.layers.13.mlp.down_proj", "mode": "dynamic", "bits": 8, "max_abs_acc": 12834}, {"module": "model.layers.13.mlp.down_proj", "mode": "pow2", "bits": 4, "max_abs_acc": 778}, {"module": "model.layers.13.mlp.down_proj", "mode": "pow2", "bits": 8, "max_abs_acc": 11378}]}, "policy_csv": [{"policy": "bf16_or_fp16_reference", "slice": "task1f_replay", "ppl": "12.010703777860261", "nll": "20361.173332214355", "scored_predictions": "8191", "seconds": "3.35", "relative_ppl_pct": "0.0"}, {"policy": "bf16_or_fp16_reference", "slice": "disjoint_validation", "ppl": "18.084666524577127", "nll": "23713.472712516785", "scored_predictions": "8191", "seconds": "3.35", "relative_ppl_pct": "0.0"}, {"policy": "w8_only", "slice": "task1f_replay", "ppl": "12.033034188335106", "nll": "20376.387975215912", "scored_predictions": "8191", "seconds": "3.38", "relative_ppl_pct": "0.18592091594171745"}, {"policy": "w8_only", "slice": "disjoint_validation", "ppl": "18.196167391329645", "nll": "23763.819211006165", "scored_predictions": "8191", "seconds": "3.4", "relative_ppl_pct": "0.6165491998483263"}, {"policy": "w8a8_static_original", "slice": "task1f_replay", "ppl": "17.97502555677626", "nll": "23663.66241836548", "scored_predictions": "8191", "seconds": "4.21", "relative_ppl_pct": "49.65838712890609"}, {"policy": "w8a8_static_original", "slice": "disjoint_validation", "ppl": "27.381291947292684", "nll": "27111.06329727173", "scored_predictions": "8191", "seconds": "4.24", "relative_ppl_pct": "51.40612026260705"}, {"policy": "w8a8_dynamic_token", "slice": "task1f_replay", "ppl": "12.127556992124738", "nll": "20440.47914171219", "scored_predictions": "8191", "seconds": "4.4", "relative_ppl_pct": "0.9729089687473325"}, {"policy": "w8a8_dynamic_token", "slice": "disjoint_validation", "ppl": "18.359926415736926", "nll": "23837.205560684204", "scored_predictions": "8191", "seconds": "4.4", "relative_ppl_pct": "1.522062299493987"}, {"policy": "w8a8_dynamic_pow2", "slice": "task1f_replay", "ppl": "12.307056371845093", "nll": "20560.825295448303", "scored_predictions": "8191", "seconds": "4.41", "relative_ppl_pct": "2.4674040711178735"}, {"policy": "w8a8_dynamic_pow2", "slice": "disjoint_validation", "ppl": "18.703401750150547", "nll": "23989.026087760925", "scored_predictions": "8191", "seconds": "4.42", "relative_ppl_pct": "3.421325047562007"}, {"policy": "w8a8_smooth_dynamic", "slice": "task1f_replay", "ppl": "12.149356177724417", "nll": "20455.18918132782", "scored_predictions": "8191", "seconds": "4.63", "relative_ppl_pct": "1.1544069558999448"}, {"policy": "w8a8_smooth_dynamic", "slice": "disjoint_validation", "ppl": "18.218153856065918", "nll": "23773.71043777466", "scored_predictions": "8191", "seconds": "4.65", "relative_ppl_pct": "0.7381243735259391"}, {"policy": "mixed04_weight_only", "slice": "task1f_replay", "ppl": "11.798385321835491", "nll": "20215.082352638245", "scored_predictions": "8191", "seconds": "3.57", "relative_ppl_pct": "-1.7677436722412843"}, {"policy": "mixed04_weight_only", "slice": "disjoint_validation", "ppl": "17.551256112639244", "nll": "23468.243140220642", "scored_predictions": "8191", "seconds": "3.59", "relative_ppl_pct": "-2.949517544119362"}, {"policy": "mixed04_static_a8", "slice": "task1f_replay", "ppl": "18.13039876344292", "nll": "23734.15984725952", "scored_predictions": "8191", "seconds": "4.37", "relative_ppl_pct": "50.95200996350688"}, {"policy": "mixed04_static_a8", "slice": "disjoint_validation", "ppl": "27.436777403200853", "nll": "27127.644746780396", "scored_predictions": "8191", "seconds": "4.39", "relative_ppl_pct": "51.71292965736567"}, {"policy": "mixed04_dynamic_a8", "slice": "task1f_replay", "ppl": "11.944240762333706", "nll": "20315.721341609955", "scored_predictions": "8191", "seconds": "4.61", "relative_ppl_pct": "-0.5533648714996064"}, {"policy": "mixed04_dynamic_a8", "slice": "disjoint_validation", "ppl": "17.745918803062487", "nll": "23558.590215682983", "scored_predictions": "8191", "seconds": "4.64", "relative_ppl_pct": "-1.8731211938814551"}], "scope": "Historical evidence from Task 1G; not a new GPU rerun. Model revision missing in original run."}')
PRIOR_ART = [['SmoothQuant', '2023', 'https://proceedings.mlr.press/v202/xiao23c.html', 'W8A8, activation smoothing', 'High; existing baseline', 'Compare matched per-token scale and weight policy; read full methods'], ['OPAL', '2024 preprint', 'https://arxiv.org/abs/2409.05902', 'Outlier-preserved microscaling accelerator', 'High; related hardware-aware activation quantization', 'Check scaling granularity, metadata and quantizer hardware'], ['ShiftAddLLM', '2024', 'https://papers.nips.cc/paper_files/paper/2024/file/2c30a37c75f062e0bf79297c73db8c6c-Paper-Conference.pdf', 'Power-of-two weight scaling and shift-add arithmetic', 'High; shift-add not novel', 'Check activation versus weight scaling and arithmetic cost'], ['MX+', '2025', 'https://doi.org/10.1145/3725843.3756118', 'Two-level microscaling and hardware evaluation', 'High; structured scale formats', 'Compare scale formats, encoding and implementation'], ['M2XFP', '2026', 'https://doi.org/10.1145/3779212.3790185', 'Metadata-augmented microscaling with online encoding', 'High; refined scales and metadata', 'Check exact scale grid and implementation cost'], ['PoT-PTQ', '2026', 'https://doi.org/10.3233/FAIA251188', 'Power-of-two post-training quantization', 'Related; weight-focused', 'Check exact activation method and scaling arithmetic']]

def write_g_and_a(root):
    atomic_json(root/'task1g_historical_evidence.json', G_EVIDENCE)
    with (root/'task4a_prior_art.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['paper','year','url','reported_scope','overlap','required_full_text_check']);w.writerows(PRIOR_ART)
    atomic_json(root/'task4a_status.json', {'status':'PRELIMINARY_ONLY','novelty_established':False,'scope':'Source abstracts and bibliographic metadata; full-text overlap and citation-chain audit still required. No claim that a refined scale grid or error bound is new.'})


def grid_scales(a):
    import numpy as np
    # a is a positive per-row target scale. Binary grid uses frexp, avoiding log-boundary ambiguity.
    m,e=np.frexp(a)
    base=np.ldexp(np.ones_like(a),e-1)
    r=a/base
    p2=base*np.where(r<=1,1.,2.)
    half=base*np.where(r<=1,1.,np.where(r<=1.5,1.5,2.))
    quarter=base*np.ceil(r*4)/4
    # Prespecified error-bound selector: choose the least fine grid with s/a <= 1.25.
    select=np.where(p2<=1.25*a,p2,np.where(half<=1.25*a,half,quarter))
    return {'dynamic':a,'pow2':p2,'dyadic_1bit':half,'dyadic_2bit':quarter,'bound_selector':select}


def evaluate_pilot(samples, root):
    import numpy as np
    # All checks are in float64 reference arithmetic. Actual fixed-point behavior requires RTL verification.
    a=np.exp2(np.linspace(-40,40,100001)); scales=grid_scales(a)
    caps={'dynamic':1.,'pow2':2.,'dyadic_1bit':1.5,'dyadic_2bit':1.25,'bound_selector':1.25}
    for key,s in scales.items():
        assert np.all(s>=a) and np.all(s<=caps[key]*a*(1+1e-12)),key
    assert np.all(scales['bound_selector']<=scales['pow2'])
    rows=[]
    for name,chunks in sorted(samples.items()):
        x=np.concatenate(chunks,axis=0).astype(np.float64)
        peak=np.max(np.abs(x),axis=-1,keepdims=True)
        # Zero rows are harmless; floor matches Task 1H dynamic scale convention.
        a=np.maximum(peak/127.,1e-12); scales=grid_scales(a)
        total=float(np.sum(x*x))
        for key,s in scales.items():
            q=np.clip(np.rint(x/s),-127,127)
            delta=x-q*s; err=float(np.sum(delta*delta))
            clipped=int(np.sum(np.abs(x)>127*s+1e-12))
            assert clipped==0 and np.all(np.abs(delta)<=s/2+1e-12), (name,key)
            assert np.all(s>=a) and np.all(s<=caps[key]*a*(1+1e-12))
            rows.append({'module':name,'category':classify(name),'block':block_id(name),'method':key,'tokens':len(x),'elements':x.size,'sum_squared_error':err,'sum_squared_signal':total,'relative_rmse':math.sqrt(err/max(total,1e-30)),'max_scale_ratio':float(np.max(s/a)),'clipped_elements':clipped,'pow2_compatible_rows':int(np.sum(s==scales['pow2']))})
    assert len(samples)==186 and len(rows)==930
    with (root/'task4b_train_scale_pilot.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for key in caps:
        for cat in ['all','gated_deltanet','gated_attention','feed_forward']:
            rr=[r for r in rows if r['method']==key and (cat=='all' or r['category']==cat)]
            if not rr:continue
            summary.append({'method':key,'category':cat,'modules':len(rr),'token_rows':sum(r['tokens'] for r in rr),'elements':sum(r['elements'] for r in rr),'relative_rmse':math.sqrt(sum(r['sum_squared_error'] for r in rr)/max(sum(r['sum_squared_signal'] for r in rr),1e-30)),'max_scale_ratio':max(r['max_scale_ratio'] for r in rr),'clipped_elements':sum(r['clipped_elements'] for r in rr),'pow2_compatible_row_fraction':sum(r['pow2_compatible_rows'] for r in rr)/sum(r['tokens'] for r in rr)})
    atomic_json(root/'task4b_summary.json',{'status':'PILOT_COMPLETE','grid_bound_tests':100001,'caps':caps,'results':summary,'scope':'Frozen TRAIN calibration samples, floating-point reference quantization only; no new model PPL, native integer implementation, novelty, or hardware savings established. Scale bounds are relative to floored maxabs scale, not a guarantee of actual error ordering or PPL.'})
    (root/'task4b_math.txt').write_text('Candidate design (not a novelty claim): let a=max(max|x|/127, 1e-12). Choose an upward rounded scale s on a positive binary grid. For the power-of-two grid s/a < 2; grid {1,1.5}*2^e gives s/a < 1.5; grid {1,1.25,1.5,1.75}*2^e gives s/a < 1.25. The selector chooses the coarsest grid satisfying s <= 1.25*a, so no clipping and |x_i - q_i*s| <= s/2 <= 0.625*a in exact real arithmetic. This is a standard rounding-bound argument, not a new theorem. The bound is not a guarantee of relative realized error, layer/model quality, or hardware cost. Non-power-of-two scales can be represented by shifts/adds for multiplication, but scale selection, reciprocal/division, finite precision, metadata, buffering, and the weight/output scale must be accounted for. A fixed-point implementation and competitive baseline evaluation are still required. No held-out test data is used for policy selection in this pilot.',encoding='utf-8')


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
    gpu_print("TASK G-H-A-B — HISTORICAL AUDIT, FROZEN VALIDATION, SCALE PILOT")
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
    from huggingface_hub import HfApi
    api = HfApi()
    model_revision = api.model_info(MODEL_ID).sha
    wiki_revision = api.dataset_info(DATASET_ID).sha
    lambada_id = "EleutherAI/lambada_openai"
    lambada_revision = api.dataset_info(lambada_id).sha
    for rev in (model_revision, wiki_revision, lambada_revision):
        if not rev or not re.fullmatch(r"[0-9a-f]{40}", rev):
            raise RuntimeError("Could not pin exact Hugging Face revision: " + repr(rev))
    gpu_print(f"Pinned revisions: model={model_revision}; wiki={wiki_revision}; lambada={lambada_revision}")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=model_revision, use_fast=True)
    kwargs = {"device_map": {"": 0}, "low_cpu_mem_usage": True, "output_loading_info": True}
    gpu_print("Loading official Qwen3.5-0.8B (text-only class)...")
    try:
        model, loading = Qwen3_5ForCausalLM.from_pretrained(MODEL_ID, revision=model_revision, dtype=dtype, **kwargs)
    except TypeError:
        model, loading = Qwen3_5ForCausalLM.from_pretrained(MODEL_ID, revision=model_revision, torch_dtype=dtype, **kwargs)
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
        ds = load_dataset(DATASET_ID, DATASET_CONFIG, split=split, revision=wiki_revision)
        text = "\n\n".join(s if s is not None else "" for s in ds["text"])
        output = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].contiguous()
        return output

    gpu_print("Loading WikiText-2 TRAIN and full TEST...")
    train_ids = load_tokens(CALIB_SPLIT)
    ids = load_tokens(EVAL_SPLIT)
    calib_ids = train_ids[:CALIB_TOKEN_BUDGET].clone()
    del train_ids
    T = len(ids)
    assert len(calib_ids) == CALIB_TOKEN_BUDGET and T > 100000 and STRIDE < MAX_CONTEXT
    token_hash = sha_bytes(ids.numpy().tobytes())
    calib_hash = sha_bytes(calib_ids.numpy().tobytes())
    historical_calibration_match = calib_hash == "2143a0b76fbee3831081d88e2835c2bb421e9c3e50199a59159d9c643b1f8f72"
    gpu_print(f"Full test tokens: {T}; Task 1G calibration-token hash match: {historical_calibration_match}")
    # Fixed independent benchmark sample; no policy tuning or sample replacement.
    ds = load_dataset(lambada_id, "en", split="test", revision=lambada_revision)
    selected = random.Random(SEED).sample(range(len(ds)), 512)
    lambada = []
    excluded = []
    for i in selected:
        text = ds[i]["text"].rstrip()
        # Last whitespace-delimited word, scored jointly across all its subword tokens.
        match = re.search(r"\s+\S+$", text)
        if not match:
            excluded.append({"index":i,"reason":"no last-word boundary"}); continue
        prefix = text[:match.start()]
        full = tok(text, add_special_tokens=False)["input_ids"]
        pre = tok(prefix, add_special_tokens=False)["input_ids"]
        if not pre or full[:len(pre)] != pre or len(full) <= len(pre) or len(full) > MAX_CONTEXT:
            excluded.append({"index":i,"reason":"token-boundary/context mismatch"}); continue
        lambada.append((i, full, len(pre)))
    if len(lambada) < 480:
        raise RuntimeError(f"Excess LAMBADA exclusions: {len(excluded)}")
    lambada_hash = sha_bytes(json.dumps(lambada,separators=(",",":")).encode())
    gpu_print(f"LAMBADA fixed sample: {len(lambada)}/512 eligible, {len(excluded)} exclusions")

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

    pilot_samples = defaultdict(list)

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
            pilot_samples[name].append(observed.reshape(-1, observed.shape[-1])[:16].cpu().numpy().copy())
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
    shutil.copy2(Path(__file__), ROOT / "Task1H_source.py")
    write_g_and_a(ROOT)
    evaluate_pilot(pilot_samples, ROOT)
    del pilot_samples
    pack_results(ROOT, OUTPUT_ZIP)
    gpu_print("Task 4B TRAIN-only scale pilot complete; Task 1H policies unchanged.")
    slices = {"full_wikitext2_test": ids}
    atomic_json(ROOT / "lambada_manifest.json", {"selected_indices":selected,"excluded":excluded,"eligible_indices":[a[0] for a in lambada],"tokenized_sha256":lambada_hash})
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
              "model_commit": model_revision, "wikitext_revision": wiki_revision, "lambada_revision": lambada_revision,
              "historical_calibration_match":historical_calibration_match, "lambada_sample_size":len(lambada), "lambada_tokenized_sha256":lambada_hash,
              "dataset": DATASET_ID + "/" + DATASET_CONFIG,
              "dtype": str(dtype), "gpu": torch.cuda.get_device_name(0),
              "cuda_capability": list(capability), "cuda_visible_device_count": torch.cuda.device_count(),
              "device_policy": "single GPU (0); no data parallelism",
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "datasets": datasets.__version__},
              "module_count": len(modules), "selected_weights": total_weights,
              "calibration_tokens": CALIB_TOKEN_BUDGET, "calibration_sha256": calib_hash,
              "calibration_split": CALIB_SPLIT, "calibration_sequence_length": CALIB_SEQUENCE_LENGTH,
              "slices": {name: {"offset": 0, "tokens": T, "sha256": sha_bytes(t.numpy().tobytes())} for i,(name,t) in enumerate(slices.items())},
              "evaluation_split": EVAL_SPLIT, "max_context": MAX_CONTEXT, "stride": STRIDE,
              "mixed04_blocks": list(INT4_BLOCKS), "mixed04_module_sha256": mix_hash,
              "smooth_alpha": 0.5, "smooth_scale_clamp": [0.01,100.0],
              "policies": policies, "target_ppl_penalty_pct": 5.0,
              "scope": "fake quantization only; no native integer inference or RTL integration; WikiText-2 test previously used in Task 1E; fixed LAMBADA sample not used for calibration or Task 1G selection; no claim of official full LAMBADA score"}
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
    lambada_results=[]
    def save_summary():
        refs={r['slice']:r['ppl'] for r in results if r['policy']=='bf16_or_fp16_reference'}
        for r in results:
            r['relative_ppl_pct']=100*(r['ppl']/refs[r['slice']]-1)
        if results:
            with (ROOT/'policy_comparison.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
        atomic_json(ROOT/'results.json', {'status':'COMPLETE' if len(results)==len(slices)*len(policies) and len(lambada_results)==len(policies) else 'PARTIAL','config':config,'results':results})
        atomic_json(ROOT/'lambada_results.json',lambada_results)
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
                        if len(windows)%CHECKPOINT_EVERY_WINDOWS==0 or end==len(tokens):
                            atomic_json(ROOT/f'{tag}_{slice_name}_windows.json',{'windows':windows,'nll':nll,'scored':count})
                            gpu_print(f'{tag} | {slice_name}: {count}/{len(tokens)-1} | PPL {math.exp(nll/count):.4f}')
                        if end==len(tokens): break
                assert count==len(tokens)-1 and sum(w['scored'] for w in windows)==count
                results.append({'policy':tag,'slice':slice_name,'ppl':math.exp(nll/count),'nll':nll,'scored_predictions':count,'seconds':round(time.time()-t0,2)})
                save_summary()
            # Last-word exact match (all target subword greedy predictions correct under teacher forcing)
            # and target-token NLL, with the same frozen examples for each policy.
            rows=[]; total_nll=0.; total_tokens=0; correct=0
            with torch.inference_mode():
                for idx,full,k in lambada:
                    x=torch.tensor(full,dtype=torch.long,device=input_device).unsqueeze(0)
                    out=model(input_ids=x,use_cache=False,return_dict=True)
                    logits=out.logits[0,k-1:-1].float()
                    labels=x[0,k:]
                    assert logits.shape[0]==labels.numel() and labels.numel()>0
                    nll=float(F.cross_entropy(logits,labels,reduction='sum').item())
                    hit=bool((logits.argmax(dim=-1)==labels).all().item())
                    assert math.isfinite(nll)
                    rows.append({'index':idx,'target_tokens':labels.numel(),'nll':nll,'exact_match':hit})
                    total_nll+=nll; total_tokens+=labels.numel(); correct+=int(hit)
                    del x,out,logits,labels
                    if len(rows)%64==0 or len(rows)==len(lambada):
                        atomic_json(ROOT/f'{tag}_lambada_examples.json',rows)
                        gpu_print(f'{tag} | LAMBADA: {len(rows)}/{len(lambada)} | exact {correct/len(rows):.3%}')
            assert len(rows)==len(lambada)
            lambada_results.append({'policy':tag,'examples':len(rows),'correct':correct,'accuracy':correct/len(rows),'target_tokens':total_tokens,'nll':total_nll,'target_token_ppl':math.exp(total_nll/total_tokens)})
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
        ax.bar(x+(i-(len(slices)-1)/2)*width,[next(r['ppl'] for r in results if r['slice']==sl and r['policy']==p[0]) for p in policies],width,label=sl)
    ax.set_xticks(x,[p[0] for p in policies],rotation=35,ha='right');ax.set_ylabel('Perplexity (lower is better)');ax.legend();fig.tight_layout();fig.savefig(ROOT/'ppl_comparison.png',dpi=180);plt.close(fig)
    # Acceptance against fresh matched reference on full WikiText-2 test; additional fixed LAMBADA subset.
    target=[]
    for tag,_,mode0 in policies:
        if mode0=='none':continue
        rr=[r for r in results if r['policy']==tag]
        target.append({'policy':tag,'passes_5pct_both_slices':all(r['relative_ppl_pct']<=5 for r in rr),'relative_ppl_pct_by_slice':{r['slice']:r['relative_ppl_pct'] for r in rr}})
    # Frozen screening criteria; no test-based candidate tuning.
    baseline=lambada_results[0]['accuracy']
    for r in target:
        lr=next(x for x in lambada_results if x['policy']==r['policy'])
        r['lambada_accuracy_delta_pp']=100*(lr['accuracy']-baseline)
        r['passes_lambada_minus_2pp']=r['lambada_accuracy_delta_pp']>=-2
        r['passes_both_metrics']=r['passes_5pct_both_slices'] and r['passes_lambada_minus_2pp']
        r['passes_wikitext_5pct']=r.pop('passes_5pct_both_slices')
    atomic_json(ROOT/'target_assessment.json',target)
    with (ROOT/'lambada_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(lambada_results[0])); w.writeheader(); w.writerows(lambada_results)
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
        write_g_and_a(target)
        (target/'ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8')
        pack_results(target,OUTPUT_ZIP)
        raise
    finally:
        if OUTPUT_ZIP.exists():
            gpu_print("ZIP saved in Kaggle Output: " + str(OUTPUT_ZIP))
