from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

from .data.datasets import make_loader
from .data.transforms import to_float


@torch.no_grad()
def predict(model, ds, device, batch_size: int = 256):
    model.eval()
    probs, ys = [], []
    for x, y, _ in make_loader(ds, batch_size, shuffle=False):
        probs.append(model(to_float(x.to(device))).softmax(1).cpu())
        ys.append(y)
    return torch.cat(probs), torch.cat(ys)


def expected_calibration_error(probs: torch.Tensor, y: torch.Tensor, bins: int = 15) -> float:
    conf, pred = probs.max(1)
    acc = (pred == y).float()
    edges = torch.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.float().mean().item() * abs(acc[m].mean().item() - conf[m].mean().item())
    return ece


def evaluate(model, ds, device, classes: Sequence[str]) -> Dict:
    probs, y = predict(model, ds, device)
    pred = probs.argmax(1)
    yn, pn = y.numpy(), pred.numpy()
    cm = confusion_matrix(yn, pn, labels=list(range(len(classes))))
    per_class = {c: float(cm[i, i] / max(cm[i].sum(), 1)) for i, c in enumerate(classes)}
    return {
        "acc": float((pred == y).float().mean()),
        "macro_f1": float(f1_score(yn, pn, average="macro", labels=list(range(len(classes))), zero_division=0)),
        "ece": expected_calibration_error(probs, y),
        "per_class_acc": per_class,
        "confusion": cm.tolist(),
    }


def fmt(m: Dict) -> str:
    return f"acc={m['acc']*100:5.1f}%  macroF1={m['macro_f1']*100:5.1f}  ECE={m['ece']:.3f}"


def mean_std(xs):
    a = np.asarray(xs, dtype=float)
    return float(a.mean()), float(a.std())
