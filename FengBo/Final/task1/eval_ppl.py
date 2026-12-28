"""
Task 1 - 脚本 2：通用官方 WikiText-2 PPL 评测脚本 (eval_ppl.py)
================================================================
采用 Hugging Face 官方标准 Perplexity 评测方法（定长窗口 + labels=chunk），
原始 Qwen3.5-0.8B 和量化后的 qwen3.5_0.8b_int8.pt 共用同一套评测代码。

运行方式：
    python task1/eval_ppl.py --model downloads/Qwen3.5-0.8B        # 只测原版模型
    python task1/eval_ppl.py --model task1/qwen3.5_0.8b_int8.pt    # 只测量化模型
    python task1/eval_ppl.py                                       # 依次测原版 + 量化版
"""

import os
import sys
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import pyarrow.parquet as pq
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

FINAL_DIR = Path(__file__).resolve().parent.parent
BASE_DIR  = FINAL_DIR / "downloads" / "Qwen3.5-0.8B"
QUANT_PT  = Path(__file__).resolve().parent / "qwen3.5_0.8b_int8.pt"
TEST_PQ   = FINAL_DIR / "downloads" / "wikitext-2" / "test.parquet"

SEQ_LEN    = 512   # 每次评测窗口长度
MAX_CHUNKS = 16    # CPU 快速评测默认 16 段 (8192 tokens)；设为 None 可跑完整官方测试集


# ---------------------------------------------------------------------------
# W8A8 推理线性层：加载 INT8 权重，推理时把输入激活也动态量化为 INT8
# ---------------------------------------------------------------------------
class W8A8Linear(nn.Module):
    def __init__(self, weight_int8: torch.Tensor, weight_scale: torch.Tensor, bias=None):
        super().__init__()
        self.register_buffer("weight_int8", weight_int8)
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("bias", bias.float()) if bias is not None else setattr(self, "bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. 激活 Per-Token 对称 INT8 量化
        xf = x.float()
        a_scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        x_int8 = torch.round(xf / a_scale).clamp(-127, 127)
        # 2. 模拟 INT8 x INT8 乘加并反量化
        out = F.linear(x_int8 * a_scale, self.weight_int8.float() * self.weight_scale.view(-1, 1), self.bias)
        return out.to(x.dtype)


# ---------------------------------------------------------------------------
# 通用模型加载：自动区分原始模型目录 vs. 量化 .pt 文件
# ---------------------------------------------------------------------------
def load_model(model_path: Path):
    if model_path.is_file() and model_path.suffix == ".pt":
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        tokenizer = AutoTokenizer.from_pretrained(str(BASE_DIR))
        config = AutoConfig.from_pretrained(str(BASE_DIR))
        text_cfg = getattr(config, "text_config", config)
        model = AutoModelForCausalLM.from_config(text_cfg, dtype=torch.float32)

        model.load_state_dict({k: v.float() for k, v in ckpt["other_state_dict"].items()}, strict=False)
        model.tie_weights()

        q_layers = ckpt["quantized_layers"]
        for parent_name, parent_mod in list(model.named_modules()):
            for child_name, _ in list(parent_mod.named_children()):
                full_name = f"{parent_name}.{child_name}" if parent_name else child_name
                if full_name in q_layers:
                    info = q_layers[full_name]
                    setattr(parent_mod, child_name, W8A8Linear(
                        info["weight_int8"], info["weight_scale"], info.get("bias")
                    ))
        size_mb = model_path.stat().st_size / (1024 ** 2)
        return model.eval(), tokenizer, "W8A8 PTQ (INT8)", size_mb
    else:
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        model = AutoModelForCausalLM.from_pretrained(str(model_path), dtype=torch.float32)
        size_mb = sum(f.stat().st_size for f in model_path.glob("*.safetensors")) / (1024 ** 2)
        return model.eval(), tokenizer, "Original FP32/BF16", size_mb


# ---------------------------------------------------------------------------
# 官方标准 WikiText-2 PPL 评测（Hugging Face 官方 model(chunk, labels=chunk)）
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_ppl(model, token_ids: torch.Tensor):
    total_chunks = token_ids.numel() // SEQ_LEN
    num_chunks = total_chunks if MAX_CHUNKS is None else min(MAX_CHUNKS, total_chunks)
    nll_sum, tok_count = 0.0, 0
    t0 = time.time()

    for i in range(num_chunks):
        chunk = token_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN].unsqueeze(0)
        loss = model(chunk, labels=chunk, use_cache=False).loss
        n_pred = SEQ_LEN - 1
        nll_sum += loss.item() * n_pred
        tok_count += n_pred
        if (i + 1) % max(1, num_chunks // 4) == 0 or (i + 1) == num_chunks:
            print(f"  进度 {i+1:3d}/{num_chunks} | tokens={tok_count:6d} | 当前 PPL={math.exp(nll_sum/tok_count):.4f} | {time.time()-t0:.1f}s")

    return math.exp(nll_sum / tok_count), tok_count, time.time() - t0


def run_one(model_path: Path):
    print(f"\n加载模型: {model_path}")
    model, tokenizer, tag, size_mb = load_model(model_path)

    test_texts = pq.read_table(TEST_PQ).column("text").to_pylist()
    test_ids = tokenizer("\n\n".join([t for t in test_texts if t and t.strip()]), return_tensors="pt")["input_ids"][0]

    print(f"开始 WikiText-2 PPL 评测 [{tag}] (磁盘大小: {size_mb:.1f} MB) ...")
    ppl, n_tok, sec = evaluate_ppl(model, test_ids)
    print(f"==> [{tag}] WikiText-2 PPL = {ppl:.4f} (tokens={n_tok}, 耗时={sec:.1f}s)")

    res_file = Path(__file__).resolve().parent / "ppl_results.json"
    records = json.loads(res_file.read_text(encoding="utf-8")) if res_file.exists() else {}
    records[model_path.name] = {
        "model": str(model_path), "type": tag, "file_size_mb": round(size_mb, 1),
        "wikitext2_ppl": round(ppl, 4), "eval_tokens": n_tok, "seq_len": SEQ_LEN, "time_sec": round(sec, 1),
    }
    res_file.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    torch.set_num_threads(max(1, os.cpu_count() or 8))
    if len(sys.argv) == 3 and sys.argv[1] == "--model":
        run_one(Path(sys.argv[2]))
    else:
        run_one(BASE_DIR)
        run_one(QUANT_PT)


if __name__ == "__main__":
    main()
