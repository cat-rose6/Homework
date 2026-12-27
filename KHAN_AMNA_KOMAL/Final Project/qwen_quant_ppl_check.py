"""Quantization footprint, compression, and WikiText-2 PPL summary for Qwen3.5-0.8B."""

SCHEMES = [
    ("FP16 Reference", 949.1, 16.5362),
    ("W8A8 Baseline (G=128)", 482.0, 16.6735),
    ("W4A8 Naive RTN (G=128)", 244.7, 22.4792),
    ("W4A8 SmoothQuant (G=128)", 244.7, 19.9254),
    ("v2 MSE-Clipped W4A8 + INT8 Gates (G=64)", 252.4, 19.6918),
    ("v3 AWQ W4A8 + INT8 Gates (G=64)", 252.4, 18.7139),
]


def main() -> None:
    fp16_mb = SCHEMES[0][1]
    fp16_ppl = SCHEMES[0][2]
    print("Scheme                                   | Footprint | Comp.  | PPL     | dPPL vs FP16")
    print("-" * 88)
    for name, mb, ppl in SCHEMES:
        comp = fp16_mb / mb
        dppl = ((ppl - fp16_ppl) / fp16_ppl) * 100.0
        print(f"{name:40s} | {mb:6.1f} MB | {comp:5.2f}x | {ppl:7.4f} | {dppl:+6.2f}%")


if __name__ == "__main__":
    main()
