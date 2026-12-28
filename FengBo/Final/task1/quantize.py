"""
Task 1 - 脚本 1：最简 INT8 PTQ 量化脚本 (quantize.py)
================================================================
直接将 downloads/Qwen3.5-0.8B 的所有语言模型线性层权重做
对称 Per-Channel INT8 后训练量化 (PTQ)，保存为 task1/qwen3.5_0.8b_int8.pt。

核心量化公式：
    scale  = max(|W|, 按行) / 127
    w_int8 = clamp(round(W / scale), -127, 127)

运行方式：
    python task1/quantize.py
"""

import time
from pathlib import Path
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

FINAL_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = FINAL_DIR / "downloads" / "Qwen3.5-0.8B"
OUT_PATH  = Path(__file__).resolve().parent / "qwen3.5_0.8b_int8.pt"


def main():
    t0 = time.time()
    print(f"[1/2] 加载原始模型: {MODEL_DIR}")
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16)
    model.eval()

    print("[2/2] 执行对称 INT8 PTQ 权重量化 ...")
    quantized_layers = {}
    quant_names = set()

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name:
            wf = mod.weight.detach().float()
            # Per-Channel 对称 INT8 量化：每个输出通道（每一行）计算 1 个 scale
            scale = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            w_int8 = torch.round(wf / scale).clamp(-127, 127).to(torch.int8)

            quantized_layers[name] = {
                "weight_int8": w_int8,                       # 真正的 torch.int8 (1 Byte/参数)
                "weight_scale": scale.squeeze(-1).float(),   # 每行 1 个 float32 缩放因子
                "bias": mod.bias.detach().to(torch.bfloat16) if mod.bias is not None else None,
            }
            quant_names.add(name)

    # 保存非量化层（Embedding、RMSNorm、Conv1d 等）；lm_head 与 embed_tokens 共享权重不重复存
    other_state = {}
    for k, v in model.state_dict().items():
        if k.rsplit(".", 1)[0] in quant_names or k == "lm_head.weight":
            continue
        other_state[k] = v.detach().to(torch.bfloat16)

    torch.save({
        "base_model_dir": str(MODEL_DIR),
        "quantized_layers": quantized_layers,
        "other_state_dict": other_state,
    }, OUT_PATH)

    orig_mb = sum(f.stat().st_size for f in MODEL_DIR.glob("*.safetensors")) / (1024 ** 2)
    quant_mb = OUT_PATH.stat().st_size / (1024 ** 2)
    print(f"\n量化完成！耗时 {time.time() - t0:.1f}s")
    print(f"  量化层数 : {len(quantized_layers)} 个 Linear 层 (INT8)")
    print(f"  原始文件 : {orig_mb:.1f} MB  ->  量化文件 : {quant_mb:.1f} MB (压缩 {orig_mb / quant_mb:.2f}x)")
    print(f"  保存路径 : {OUT_PATH}")


if __name__ == "__main__":
    main()
