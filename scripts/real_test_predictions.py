"""Predict every REAL test photo with a trained checkpoint and save a CSV plus a photo gallery.

  python scripts/real_test_predictions.py --config configs/real_gameofships.yaml \
      --run runs/real_gos_s0 --stage active_hybrid_r4 --out runs/real_gos_s0/real_test

Writes <out>/predictions.csv (file, true class, predicted class, confidence, correct)
and <out>/gallery.png (random real test photos with true and predicted labels).
"""
import argparse
import csv
import os

import matplotlib
import numpy as np
import torch
import yaml
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import _path  # noqa: F401,E402
from gradcam import load_stage  # noqa: E402
from sim2real.data.datasets import ImageFolderDataset, make_loader  # noqa: E402
from sim2real.data.transforms import to_float  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", default="active_hybrid_r4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gallery", type=int, default=24)
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    classes = d["classes"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test = ImageFolderDataset(d["target_test"], d["img_size"], classes)
    pool = ImageFolderDataset(d["target_train"], d["img_size"], classes)
    net = load_stage(cfg, a.run, a.stage, classes, pool, dev)

    probs, idxs = [], []
    with torch.no_grad():
        for x, _, i in make_loader(test, 128, False):
            probs.append(net(to_float(x.to(dev))).softmax(1).cpu())
            idxs.append(i)
    P = torch.cat(probs)
    order = torch.cat(idxs)
    files = [p for p, _ in test.samples] if hasattr(test, "samples") else None
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for k, i in enumerate(order.tolist()):
        conf, pred = P[k].max(0)
        true = int(test.targets[i])
        path = files[i] if files else str(i)
        rows.append({"file": os.path.basename(path), "true_class": classes[true], "predicted_class": classes[int(pred)],
                     "confidence": round(float(conf), 4), "correct": int(int(pred) == true), "_path": path})
    with open(os.path.join(a.out, "predictions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "true_class", "predicted_class", "confidence", "correct"])
        w.writeheader()
        w.writerows([{k: v for k, v in r.items() if k != "_path"} for r in rows])
    acc = np.mean([r["correct"] for r in rows]) * 100
    print(f"{len(rows)} real test photos, accuracy {acc:.1f}%")

    if files:
        rng = np.random.default_rng(5)
        pick = rng.choice(len(rows), a.gallery, replace=False)
        cols = 6
        fig, axes = plt.subplots(int(np.ceil(a.gallery / cols)), cols, figsize=(12, 2.35 * np.ceil(a.gallery / cols)))
        for ax, j in zip(axes.ravel(), pick):
            r = rows[j]
            ax.imshow(Image.open(r["_path"]).convert("RGB").resize((160, 120)))
            ok = r["correct"] == 1
            ax.set_title(f"true: {r['true_class']}\npred: {r['predicted_class']} ({r['confidence']*100:.0f}%)",
                         fontsize=8.5, color="#1a7f37" if ok else "#c62828")
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "gallery.png"), dpi=110)
        print("saved gallery")
