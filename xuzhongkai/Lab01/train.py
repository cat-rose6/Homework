"""Lab 01: three fully connected layers on MNIST."""
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def load_data():
    path = ROOT / "data" / "mnist.npz"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("MNIST checksum mismatch. Remove data/mnist.npz and retry.")
    with np.load(path) as data:
        def split(name):
            x = torch.from_numpy(data["x_" + name]).flatten(1).float() / 255
            y = torch.from_numpy(data["y_" + name]).long()
            return x, y
        return split("train"), split("test")


def check_gradient():
    """课件双输出网络中 W3 的手算梯度与自动求导对照。"""
    torch.set_default_dtype(torch.float64)
    x = torch.tensor([[0.2, 0.7]])
    target = torch.tensor([[1., 0.]])
    w3 = torch.tensor(0.4, requires_grad=True)
    w7, w8 = 0.6, -0.3
    h1 = torch.sigmoid(x[:, 0] * 0.3 + x[:, 1] * w3 + 0.1)
    h2 = torch.sigmoid(x[:, 0] * 0.5 - x[:, 1] * 0.2 + 0.2)
    output = torch.stack([h1*w7 + h2*0.2 + 0.1, h1*w8 + h2*0.7 - 0.1], dim=1)
    residual = output - target
    loss = residual.square().mean()
    loss.backward()
    with torch.no_grad():
        delta = (2 / 2) * (w7*residual[:, 0] + w8*residual[:, 1])
        manual = (delta * h1 * (1-h1) * x[:, 1]).mean()
        print(f"Manual: {manual.item():.12f}, autograd: {w3.grad.item():.12f}")
        torch.testing.assert_close(manual, w3.grad, rtol=0, atol=1e-12)
        print("PASS")
    torch.set_default_dtype(torch.float32)


def main():
    check_gradient()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    (x, y), (xt, yt) = load_data()
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128),
                          nn.ReLU(), nn.Linear(128, 10))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    print("Epoch   Train loss   Train accuracy")
    model.train()
    for epoch in range(1, 11):
        total, hits = 0., 0
        for idx in torch.randperm(len(y)).split(128):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[idx])
            loss = loss_fn(logits, y[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
            hits += (logits.argmax(1) == y[idx]).sum().item()
        print(f"{epoch:5d}   {total / len(y):10.6f}   {hits / len(y):.2%}")
    model.eval()
    with torch.no_grad():
        scores = model(xt)
        pred = scores.argmax(1)
        cm = torch.bincount(10 * yt + pred, minlength=100).reshape(10, 10)
        hits = cm.trace().item()
        print(f"Test: {hits}/{len(yt)} = {hits/len(yt):.2%}, loss={loss_fn(scores,yt):.6f}")
        print("Confusion matrix (rows: true, columns: predicted)")
        print(cm)


if __name__ == "__main__":
    main() 
