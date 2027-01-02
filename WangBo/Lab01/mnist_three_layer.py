#!/usr/bin/env python3
"""MNIST 三层线性层网络：训练、评估、W3 梯度数值验证与结果落盘。

默认实验（与报告主结果一致）：
    784 -> Linear -> ReLU -> 256 -> Linear -> ReLU -> 128 -> Linear -> 10
    10 epochs, Adam(lr=1e-3), batch_size=128, seed=42

严格全仿射对照（三个线性层之间没有激活函数）：
    python mnist_three_layer.py --run-name strict_linear --activation none --skip-gradcheck

依赖：torch, torchvision, numpy, matplotlib（仅画图脚本需要）。
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

HERE = Path(__file__).resolve().parent
NUM_CLASSES = 10
INPUT_DIM = 28 * 28


class ThreeLayerNet(nn.Module):
    """784 -> 256 -> 128 -> 10，恰好三个可训练的 nn.Linear 层。

    activation="relu"  : 前两个 Linear 之后各接一个 ReLU（报告主模型）。
    activation="none"  : 三层纯仿射变换，最后仍由 softmax 交叉熵训练（对照）。
    """

    def __init__(self, hidden_dims: tuple[int, int] = (256, 128), activation: str = "relu"):
        super().__init__()
        if activation not in {"relu", "none"}:
            raise ValueError(f"unsupported activation: {activation}")
        self.hidden_dims = tuple(int(v) for v in hidden_dims)
        self.activation = activation
        self.fc1 = nn.Linear(INPUT_DIM, self.hidden_dims[0])
        self.fc2 = nn.Linear(self.hidden_dims[0], self.hidden_dims[1])
        self.fc3 = nn.Linear(self.hidden_dims[1], NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)  # [B, 1, 28, 28] -> [B, 784]
        z1 = self.fc1(x)
        a1 = F.relu(z1) if self.activation == "relu" else z1
        z2 = self.fc2(a1)
        a2 = F.relu(z2) if self.activation == "relu" else z2
        return self.fc3(a2)  # raw logits; CrossEntropyLoss applies log-softmax internally


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_datasets(data_dir: Path) -> tuple[datasets.MNIST, datasets.MNIST]:
    # ToTensor: PIL uint8 [0,255] -> float32 [0,1], shape [1,28,28]. No other preprocessing.
    tf = transforms.ToTensor()
    train_set = datasets.MNIST(str(data_dir), train=True, download=True, transform=tf)
    test_set = datasets.MNIST(str(data_dir), train=False, download=True, transform=tf)
    return train_set, test_set


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    collect_predictions: bool = False,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    all_true: list[torch.Tensor] = []
    all_pred: list[torch.Tensor] = []
    all_conf: list[torch.Tensor] = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += F.cross_entropy(logits, y, reduction="sum").item()
        pred = logits.argmax(dim=1)
        total_correct += (pred == y).sum().item()
        total += y.numel()
        if collect_predictions:
            all_true.append(y.cpu())
            all_pred.append(pred.cpu())
            all_conf.append(logits.softmax(dim=1).max(dim=1).values.cpu())
    result: dict[str, Any] = {
        "loss": total_loss / total,
        "accuracy": total_correct / total,
        "correct": int(total_correct),
        "total": int(total),
    }
    if collect_predictions:
        result["y_true"] = torch.cat(all_true).tolist()
        result["y_pred"] = torch.cat(all_pred).tolist()
        result["confidence"] = torch.cat(all_conf).tolist()
    return result


def summarize_test(pred: dict[str, Any], loss: float) -> dict[str, Any]:
    """由 10,000 个测试预测计算总体、逐类和混淆矩阵指标。"""
    y_true = np.asarray(pred["y_true"], dtype=np.int64)
    y_pred = np.asarray(pred["y_pred"], dtype=np.int64)
    confidence = np.asarray(pred["confidence"], dtype=np.float64)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    correct_mask = y_true == y_pred
    per_class = []
    for c in range(NUM_CLASSES):
        tp = int(cm[c, c])
        support = int(cm[c, :].sum())
        predicted_as_c = int(cm[:, c].sum())
        precision = tp / predicted_as_c if predicted_as_c else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class.append(
            {
                "class": c,
                "support": support,
                "correct": tp,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    pairs = [
        {"true": int(t), "pred": int(p), "count": int(cm[t, p])}
        for t in range(NUM_CLASSES)
        for p in range(NUM_CLASSES)
        if t != p and cm[t, p] > 0
    ]
    pairs.sort(key=lambda d: (-d["count"], d["true"], d["pred"]))
    total = len(y_true)
    correct = int(correct_mask.sum())
    wrong = ~correct_mask
    return {
        "accuracy": correct / total,
        "accuracy_percent": 100.0 * correct / total,
        "loss": float(loss),
        "correct": correct,
        "errors": int(total - correct),
        "total": int(total),
        "macro_precision": float(np.mean([d["precision"] for d in per_class])),
        "macro_recall": float(np.mean([d["recall"] for d in per_class])),
        "balanced_accuracy": float(np.mean([d["recall"] for d in per_class])),
        "macro_f1": float(np.mean([d["f1"] for d in per_class])),
        "mean_confidence_correct": float(confidence[correct_mask].mean()) if correct else None,
        "mean_confidence_wrong": float(confidence[wrong].mean()) if wrong.any() else None,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "top_confusions": pairs[:10],
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


@torch.no_grad()
def manual_forward_and_grads(
    model: ThreeLayerNet, x: torch.Tensor, y: torch.Tensor
) -> dict[str, Any]:
    """完全按链式法则显式实现前向与反向，不调用任何 autograd backward。"""
    dtype = x.dtype
    B = x.shape[0]
    X = x.flatten(1)
    W1, b1 = model.fc1.weight, model.fc1.bias
    W2, b2 = model.fc2.weight, model.fc2.bias
    W3, b3 = model.fc3.weight, model.fc3.bias
    one_hot = F.one_hot(y, NUM_CLASSES).to(dtype)

    Z1 = X @ W1.t() + b1
    A1 = F.relu(Z1) if model.activation == "relu" else Z1
    Z2 = A1 @ W2.t() + b2
    A2 = F.relu(Z2) if model.activation == "relu" else Z2
    Z3 = A2 @ W3.t() + b3  # [B, 10] logits

    log_P = F.log_softmax(Z3, dim=1)
    P = log_P.exp()
    loss = -(log_P.gather(1, y[:, None]).squeeze(1)).mean()

    delta3 = (P - one_hot) / B                      # dL/dZ3, [B, 10]
    gW3 = delta3.t() @ A2                           # [10, 128]
    gb3 = delta3.sum(dim=0)                         # [10]
    delta2 = (delta3 @ W3)                          # dL/dA2, [B, 128]
    if model.activation == "relu":
        delta2 = delta2 * (Z2 > 0).to(dtype)
    gW2 = delta2.t() @ A1                           # [128, 256]
    gb2 = delta2.sum(dim=0)                         # [128]
    delta1 = (delta2 @ W2)                          # dL/dA1, [B, 256]
    if model.activation == "relu":
        delta1 = delta1 * (Z1 > 0).to(dtype)
    gW1 = delta1.t() @ X                            # [256, 784]
    gb1 = delta1.sum(dim=0)                         # [256]
    return {
        "loss": loss.detach(),
        "P": P.detach(),
        "A2": A2.detach(),
        "delta3": delta3.detach(),
        "grads": {
            "fc1.weight": gW1.detach(),
            "fc1.bias": gb1.detach(),
            "fc2.weight": gW2.detach(),
            "fc2.bias": gb2.detach(),
            "fc3.weight": gW3.detach(),
            "fc3.bias": gb3.detach(),
        },
    }


def gradient_check(
    model: ThreeLayerNet,
    test_set: datasets.MNIST,
    device: torch.device,
    seed: int,
    batch_size: int = 128,
    n_finite_difference: int = 16,
) -> dict[str, Any]:
    """(1) 显式公式 vs autograd（float32，全部参数）；
    (2) W3 显式公式 float64 vs 中心有限差分（随机抽取的若干分量）。
    probe batch 只用于数值校验，不参与训练或模型选择。
    """
    gen = torch.Generator().manual_seed(seed + 1)
    perm = torch.randperm(len(test_set), generator=gen)[:batch_size].tolist()
    x = torch.stack([test_set[i][0] for i in perm]).to(device)
    y = torch.tensor([int(test_set[i][1]) for i in perm], dtype=torch.long, device=device)

    probe = copy.deepcopy(model).to(device)
    probe.train()  # ReLU 子梯度约定 z<=0 取 0，与手工掩码一致
    probe.zero_grad(set_to_none=True)
    logits = probe(x)
    auto_loss = F.cross_entropy(logits, y)
    auto_loss.backward()
    manual = manual_forward_and_grads(probe, x, y)

    rows = []
    for name, param in probe.named_parameters():
        ga = param.grad.detach()
        gm = manual["grads"][name].to(dtype=ga.dtype)
        diff = gm - ga
        row = {
            "parameter": name,
            "shape": "x".join(str(v) for v in param.shape),
            "numel": int(param.numel()),
            "max_abs_error": float(diff.abs().max().item()),
            "relative_l2_error": float((diff.norm() / ga.norm().clamp_min(1e-30)).item()),
            "cosine_similarity": float(
                F.cosine_similarity(gm.flatten().double(), ga.flatten().double(), dim=0).item()
            ),
            "autograd_allclose_atol1e-6_rtol1e-5": bool(
                torch.allclose(gm, ga, atol=1e-6, rtol=1e-5)
            ),
            "manual_grad_norm": float(gm.norm().item()),
            "autograd_grad_norm": float(ga.norm().item()),
        }
        rows.append(row)

    g_m = manual["grads"]["fc3.weight"].detach().cpu().double()
    g_a = probe.fc3.weight.grad.detach().cpu().double()
    w3 = {
        "manual": g_m.flatten().tolist(),
        "autograd": g_a.flatten().tolist(),
        "shape": [NUM_CLASSES, probe.fc3.in_features],
        "manual_loss": float(manual["loss"].item()),
        "autograd_loss": float(auto_loss.item()),
        "summary": next(r for r in rows if r["parameter"] == "fc3.weight"),
    }

    # ---------- float64 central finite differences on selected W3 entries ----------
    model64 = copy.deepcopy(model).to(device=device, dtype=torch.float64)
    x64, y64 = x.double(), y
    manual64 = manual_forward_and_grads(model64, x64, y64)
    analytic_flat = manual64["grads"]["fc3.weight"].detach().cpu().flatten()
    W = model64.fc3.weight
    flat_W = W.view(-1)
    gen_idx = torch.Generator().manual_seed(seed + 2)
    # 只在显式梯度非零的分量中随机抽取，避免中心差分恰好落在恒为 0 的入口上。
    nonzero = analytic_flat.nonzero(as_tuple=True)[0]
    selected = nonzero[
        torch.randperm(nonzero.numel(), generator=gen_idx)[:n_finite_difference]
    ].tolist()
    eps = 1e-5
    fd_rows = []
    with torch.no_grad():
        for idx in selected:
            original = flat_W[idx].item()
            flat_W[idx] = original + eps
            loss_plus = F.cross_entropy(model64(x64), y64).item()
            flat_W[idx] = original - eps
            loss_minus = F.cross_entropy(model64(x64), y64).item()
            flat_W[idx] = original
            numeric = (loss_plus - loss_minus) / (2.0 * eps)
            analytic = analytic_flat[idx].item()
            fd_rows.append(
                {
                    "weight_flat_index": int(idx),
                    "out_class_j": int(idx // W.shape[1]),
                    "in_feature_k": int(idx % W.shape[1]),
                    "analytic_float64": analytic,
                    "central_difference": numeric,
                    "abs_error": abs(analytic - numeric),
                }
            )
    fd_errors = [r["abs_error"] for r in fd_rows]

    # float64 explicit formula should also agree with float64 autograd.
    probe64 = copy.deepcopy(model64)
    probe64.zero_grad(set_to_none=True)
    F.cross_entropy(probe64(x64), y64).backward()
    f64_diff = manual64["grads"]["fc3.weight"] - probe64.fc3.weight.grad
    f64_max = float(f64_diff.abs().max().item())

    return {
        "description": "Explicit chain-rule gradients checked on a fixed probe batch; probe is not used for training.",
        "probe_batch_size": batch_size,
        "probe_indices_seed": seed + 1,
        "probe_first_indices": [int(v) for v in perm[:8]],
        "float32_all_parameters": rows,
        "float32_w3": w3,
        "float64_finite_difference": {
            "epsilon": eps,
            "n_entries_checked": n_finite_difference,
            "n_nonzero_w3_entries": int(nonzero.numel()),
            "max_abs_error": float(max(fd_errors)),
            "mean_abs_error": float(np.mean(fd_errors)),
            "entries": fd_rows,
            "float64_manual_vs_autograd_w3_max_abs_error": f64_max,
        },
    }


def train_and_save(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    wall_start = time.perf_counter()
    seed_everything(args.seed)
    train_set, test_set = build_datasets(args.data_dir)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    train_eval_loader = DataLoader(train_set, batch_size=1024, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=1024, shuffle=False, num_workers=0)

    model = ThreeLayerNet(tuple(args.hidden), args.activation).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history: list[dict[str, Any]] = []
    steps_per_epoch = len(train_loader)
    print(
        f"Run '{args.run_name}' | activation={args.activation} | hidden={args.hidden} | "
        f"torch={torch.__version__} | device={device} | threads={torch.get_num_threads()}",
        flush=True,
    )
    print(
        f"Train={len(train_set)} | Test={len(test_set)} | batch={args.batch_size} | "
        f"steps/epoch={steps_per_epoch} | epochs={args.epochs} | lr={args.lr} | seed={args.seed}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)  # mean over the mini-batch
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * y.numel()
            seen += y.numel()
        train_time = time.perf_counter() - epoch_start
        train_eval = evaluate(model, train_eval_loader, device)
        test_eval = evaluate(model, test_loader, device)
        row = {
            "epoch": epoch,
            "train_loss_optimization": running_loss / seen,
            "train_loss": train_eval["loss"],
            "train_accuracy": train_eval["accuracy"],
            "test_loss": test_eval["loss"],
            "test_accuracy": test_eval["accuracy"],
            "train_seconds": train_time,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train_loss={row['train_loss']:.4f} "
            f"train_acc={100 * row['train_accuracy']:.2f}% | test_loss={row['test_loss']:.4f} "
            f"test_acc={100 * row['test_accuracy']:.2f}% | {train_time:.2f}s",
            flush=True,
        )

    # Final fixed model (last epoch); test predictions are collected once for detailed metrics.
    final_test = evaluate(model, test_loader, device, collect_predictions=True)
    metrics = summarize_test(final_test, final_test["loss"])
    training_seconds = sum(r["train_seconds"] for r in history)
    finished_at = datetime.now().astimezone().isoformat(timespec="seconds")
    n_params = sum(p.numel() for p in model.parameters())
    config = {
        "run_name": args.run_name,
        "input_dim": INPUT_DIM,
        "hidden_dims": [int(v) for v in args.hidden],
        "num_classes": NUM_CLASSES,
        "activation": args.activation,
        "layers": "Linear-ReLU-Linear-ReLU-Linear" if args.activation == "relu" else "Linear-Linear-Linear",
        "loss": "CrossEntropyLoss(reduction='mean') on raw logits",
        "optimizer": "Adam",
        "lr": args.lr,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weight_decay": 0.0,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "samples_per_epoch": len(train_set),
        "steps_per_epoch": steps_per_epoch,
        "total_optimizer_steps": steps_per_epoch * args.epochs,
        "input_preprocessing": "torchvision transforms.ToTensor(): uint8 -> float32 in [0,1], then flatten to 784",
        "data_augmentation": "none",
    }
    runtime = {
        "started_at": started_at,
        "finished_at": finished_at,
        "wall_seconds_total": time.perf_counter() - wall_start,
        "training_loop_seconds_sum": training_seconds,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": __import__("os").cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    payload: dict[str, Any] = {
        "config": config,
        "runtime": runtime,
        "parameters": {
            "fc1.weight": list(model.fc1.weight.shape),
            "fc1.bias": list(model.fc1.bias.shape),
            "fc2.weight": list(model.fc2.weight.shape),
            "fc2.bias": list(model.fc2.bias.shape),
            "fc3.weight": list(model.fc3.weight.shape),
            "fc3.bias": list(model.fc3.bias.shape),
            "total_trainable": int(n_params),
        },
        "history": history,
        "test": metrics,
        "training_summary": {
            "final_train_loss": history[-1]["train_loss"],
            "final_train_accuracy": history[-1]["train_accuracy"],
            "final_test_accuracy": history[-1]["test_accuracy"],
            "generalization_gap_accuracy": history[-1]["train_accuracy"] - history[-1]["test_accuracy"],
            "training_loop_seconds_sum": training_seconds,
            "mean_epoch_seconds": training_seconds / len(history),
        },
    }
    if not args.skip_gradcheck:
        print("Running explicit-gradient checks against autograd and finite differences...", flush=True)
        gc = gradient_check(model, test_set, device, args.seed)
        payload["gradient_check"] = gc
        s = gc["float32_w3"]["summary"]
        fd = gc["float64_finite_difference"]
        print(
            f"W3 gradient check (float32, {s['numel']} entries): max_abs_error={s['max_abs_error']:.3e}, "
            f"relative_l2={s['relative_l2_error']:.3e}, cosine={s['cosine_similarity']:.10f}, "
            f"allclose={s['autograd_allclose_atol1e-6_rtol1e-5']}",
            flush=True,
        )
        print(
            f"W3 finite difference (float64, {fd['n_entries_checked']} entries): "
            f"max_abs_error={fd['max_abs_error']:.3e}, mean_abs_error={fd['mean_abs_error']:.3e}",
            flush=True,
        )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.results_dir / f"{args.run_name}_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    history_rows = [
        {
            "epoch": r["epoch"],
            "train_loss": f"{r['train_loss']:.6f}",
            "train_accuracy": f"{r['train_accuracy']:.6f}",
            "test_loss": f"{r['test_loss']:.6f}",
            "test_accuracy": f"{r['test_accuracy']:.6f}",
            "train_seconds": f"{r['train_seconds']:.3f}",
        }
        for r in history
    ]
    write_csv(
        args.results_dir / f"{args.run_name}_history.csv",
        history_rows,
        ["epoch", "train_loss", "train_accuracy", "test_loss", "test_accuracy", "train_seconds"],
    )
    per_class_rows = [
        {
            "class": d["class"],
            "support": d["support"],
            "correct": d["correct"],
            "precision": f"{d['precision']:.6f}",
            "recall": f"{d['recall']:.6f}",
            "f1": f"{d['f1']:.6f}",
        }
        for d in metrics["per_class"]
    ]
    write_csv(
        args.results_dir / f"{args.run_name}_per_class.csv",
        per_class_rows,
        ["class", "support", "correct", "precision", "recall", "f1"],
    )
    cm_rows = [
        {"true\\pred": t, **{str(p): metrics["confusion_matrix"][t][p] for p in range(NUM_CLASSES)}}
        for t in range(NUM_CLASSES)
    ]
    write_csv(
        args.results_dir / f"{args.run_name}_confusion_matrix.csv",
        cm_rows,
        ["true\\pred"] + [str(p) for p in range(NUM_CLASSES)],
    )
    if "gradient_check" in payload:
        gc = payload["gradient_check"]
        gc_rows = [
            {
                "parameter": r["parameter"],
                "shape": r["shape"],
                "numel": r["numel"],
                "max_abs_error": f"{r['max_abs_error']:.6e}",
                "relative_l2_error": f"{r['relative_l2_error']:.6e}",
                "cosine_similarity": f"{r['cosine_similarity']:.12f}",
                "allclose": r["autograd_allclose_atol1e-6_rtol1e-5"],
            }
            for r in gc["float32_all_parameters"]
        ]
        write_csv(
            args.results_dir / f"{args.run_name}_gradient_check.csv",
            gc_rows,
            ["parameter", "shape", "numel", "max_abs_error", "relative_l2_error", "cosine_similarity", "allclose"],
        )
        fd_rows = [
            {
                "out_class_j": r["out_class_j"],
                "in_feature_k": r["in_feature_k"],
                "analytic_float64": f"{r['analytic_float64']:.15e}",
                "central_difference": f"{r['central_difference']:.15e}",
                "abs_error": f"{r['abs_error']:.6e}",
            }
            for r in gc["float64_finite_difference"]["entries"]
        ]
        write_csv(
            args.results_dir / f"{args.run_name}_finite_difference.csv",
            fd_rows,
            ["out_class_j", "in_feature_k", "analytic_float64", "central_difference", "abs_error"],
        )

    model_path = args.models_dir / f"{args.run_name}.pt"
    checkpoint = {
        "format_version": 1,
        "model_config": {
            "hidden_dims": [int(v) for v in args.hidden],
            "activation": args.activation,
            "input_dim": INPUT_DIM,
            "num_classes": NUM_CLASSES,
        },
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "seed": args.seed,
        "epochs": args.epochs,
        "test_accuracy": metrics["accuracy"],
    }
    torch.save(checkpoint, model_path)
    print(
        f"FINAL | test accuracy = {metrics['accuracy_percent']:.2f}% "
        f"({metrics['correct']}/{metrics['total']}) | test loss = {metrics['loss']:.4f} | "
        f"macro F1 = {100 * metrics['macro_f1']:.2f}%",
        flush=True,
    )
    print(f"Saved {metrics_path} and {model_path}", flush=True)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", default="main", help="name prefix for metrics CSV/JSON and checkpoint")
    parser.add_argument("--activation", choices=["relu", "none"], default="relu")
    parser.add_argument("--hidden", type=int, nargs=2, default=[256, 128], metavar=("H1", "H2"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--models-dir", type=Path, default=HERE / "models")
    parser.add_argument("--skip-gradcheck", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    selected_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        train_and_save(arguments, selected_device)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise
