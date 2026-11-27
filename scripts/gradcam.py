"""Grad-CAM comparison figure across training stages on real test images.

  python scripts/gradcam.py --config configs/real_gameofships.yaml --run runs/real_gameofships
      --stages source_only dr_fda_align uda_full active_hybrid_r4

Writes <run>/gradcam_grid.png and <run>/gradcam_stats.json (central-energy ratio per stage).
Checkpoints without a teacher are evaluated after AdaBN on the target pool, exactly like
the pipeline's evaluation protocol.
"""
import argparse
import copy
import json
import os

import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import _path  # noqa: F401,E402
from sim2real.adaptation import adabn  # noqa: E402
from sim2real.data.datasets import ImageFolderDataset, make_loader  # noqa: E402
from sim2real.data.transforms import to_float  # noqa: E402
from sim2real.explain import GradCAM, center_mass_ratio  # noqa: E402
from sim2real.models import Sim2RealNet  # noqa: E402

PRETTY = {"source_only": "Synthetic only", "dr_fda": "DR + FDA", "dr_fda_align": "+ CDAN/CORAL",
          "uda_full": "+ Self-training\n(0 labels)"}


def pretty(st):
    if st.startswith("active_"):
        return f"+ Active learning\n({st.split('_')[1]}, round {st[-1]})"
    return PRETTY.get(st, st)


def load_stage(cfg, run, st, classes, pool, device):
    m = cfg["model"]
    net = Sim2RealNet(len(classes), m.get("backbone", "small_resnet"), False,
                      m.get("bottleneck_dim", 256), m.get("dropout", 0.2)).to(device)
    sd = torch.load(os.path.join(run, "checkpoints", f"{st}.pt"), map_location=device)
    if sd.get("teacher") is not None:
        net.load_state_dict(sd["teacher"])
    else:
        net.load_state_dict(sd["model"])
        adabn(net, make_loader(pool, 128, True), device)
    return net.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--stages", nargs="+", default=["source_only", "dr_fda_align", "uda_full", "active_hybrid_r4"])
    ap.add_argument("--per-class", type=int, default=1, help="example images per class in the grid")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    classes, size = d["classes"], d.get("img_size", 64)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test = ImageFolderDataset(d["target_test"], size, classes)
    pool = ImageFolderDataset(d["target_train"], size, classes)

    rng = np.random.default_rng(a.seed)
    picks = []
    for c in range(len(classes)):
        idx = np.where(test.targets.numpy() == c)[0]
        picks += rng.choice(idx, a.per_class, replace=False).tolist()
    x_show = to_float(torch.stack([test[i][0] for i in picks])).to(dev)
    y_show = test.targets[picks].to(dev)

    cams, preds, stats = {}, {}, {}
    for st in a.stages:
        net = load_stage(cfg, a.run, st, classes, pool, dev)
        gc = GradCAM(net)
        cam, p = gc(x_show)
        cams[st], preds[st] = cam.cpu(), p.argmax(1).cpu()
        # dataset-level statistics on the whole real test set
        ratios, correct = [], []
        for x, y, _ in make_loader(test, 64, False):
            c_all, p_all = gc(to_float(x.to(dev)))
            ratios.append(center_mass_ratio(c_all).cpu())
            correct.append((p_all.argmax(1).cpu() == y))
        gc.remove()
        r = torch.cat(ratios)
        ok = torch.cat(correct)
        stats[st] = {"acc": float(ok.float().mean()), "central_energy": float(r.mean()),
                     "central_energy_correct": float(r[ok].mean()) if ok.any() else None,
                     "central_energy_wrong": float(r[~ok].mean()) if (~ok).any() else None}
        print(f"{st:<22} acc={stats[st]['acc']*100:5.1f}%  central-energy={stats[st]['central_energy']:.3f}")
        del net

    n, k = len(picks), len(a.stages)
    fig, axes = plt.subplots(n, k + 1, figsize=(2.1 * (k + 1), 2.1 * n))
    imgs = x_show.cpu().permute(0, 2, 3, 1).numpy()
    for i in range(n):
        axes[i, 0].imshow(imgs[i])
        axes[i, 0].set_ylabel(classes[int(y_show[i])], fontsize=9)
        for j, st in enumerate(a.stages):
            ax = axes[i, j + 1]
            ax.imshow(imgs[i])
            ax.imshow(cams[st][i].numpy(), cmap="jet", alpha=0.45)
            pr = int(preds[st][i])
            ok = pr == int(y_show[i])
            ax.set_xlabel(classes[pr], fontsize=8, color="green" if ok else "red")
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_title("Real image", fontsize=9)
    for j, st in enumerate(a.stages):
        axes[0, j + 1].set_title(pretty(st), fontsize=8)
    fig.tight_layout()
    out = os.path.join(a.run, "gradcam_grid.png")
    fig.savefig(out, dpi=200)
    with open(os.path.join(a.run, "gradcam_stats.json"), "w") as f:
        json.dump({"uniform_baseline": 0.36, "stages": stats}, f, indent=2)
    print(f"saved {out}")
