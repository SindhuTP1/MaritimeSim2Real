"""Classify real images with a trained stage checkpoint (teacher weights if present).

  python scripts/predict.py --config configs/default.yaml
      --checkpoint runs/<exp>/checkpoints/active_hybrid_r3.pt --images path/to/folder --out predictions.csv
"""
import argparse
import csv

import torch
import yaml

import _path  # noqa: F401
from sim2real.data.datasets import ImageFolderDataset, make_loader
from sim2real.data.transforms import to_float
from sim2real.models import Sim2RealNet

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--images", required=True, help="flat folder of images or <class>/ subfolders")
    ap.add_argument("--out", default="predictions.csv")
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    classes, m = cfg["data"]["classes"], cfg["model"]
    model = Sim2RealNet(len(classes), m.get("backbone", "small_resnet"), False,
                        m.get("bottleneck_dim", 256), m.get("dropout", 0.2))
    sd = torch.load(a.checkpoint, map_location="cpu")
    model.load_state_dict(sd["teacher"] if sd.get("teacher") is not None else sd["model"])
    model.eval()
    ds = ImageFolderDataset(a.images, img_size=cfg["data"].get("img_size", 64), classes=classes, cache=False)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "prediction", "confidence"] + classes)
        with torch.no_grad():
            for x, _, idx in make_loader(ds, 128, False):
                p = model(to_float(x)).softmax(1)
                for i, pi in zip(idx.tolist(), p):
                    w.writerow([ds.samples[i][0], classes[int(pi.argmax())], f"{pi.max():.4f}"]
                               + [f"{v:.4f}" for v in pi.tolist()])
    print(f"wrote {len(ds)} predictions -> {a.out}")
