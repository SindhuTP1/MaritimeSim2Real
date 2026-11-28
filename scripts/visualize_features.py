"""t-SNE of bottleneck features: synthetic (o) vs real (x), coloured by class, per checkpoint.

  python scripts/visualize_features.py --config configs/default.yaml
      --run runs/demo_sim2realproxy --stages source_only uda_full
"""
import argparse
import copy
import os

import matplotlib
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

import _path  # noqa: F401,E402
from sim2real.active import embed  # noqa: E402
from sim2real.adaptation import adabn  # noqa: E402
from sim2real.data.datasets import ImageFolderDataset, IndexedSubset, make_loader  # noqa: E402
from sim2real.models import Sim2RealNet  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--stages", nargs="+", default=["source_only", "uda_full"])
    ap.add_argument("--n", type=int, default=400, help="points per domain")
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    d, m = cfg["data"], cfg["model"]
    classes = d["classes"]
    size = d.get("img_size", 64)
    src = ImageFolderDataset(d["source_test"], size, classes)
    tgt = ImageFolderDataset(d["target_test"], size, classes)
    g = torch.Generator().manual_seed(0)
    src_s = IndexedSubset(src, torch.randperm(len(src), generator=g)[:a.n].tolist())
    tgt_s = IndexedSubset(tgt, torch.randperm(len(tgt), generator=g)[:a.n].tolist())
    fig, axes = plt.subplots(1, len(a.stages), figsize=(5.5 * len(a.stages), 5), squeeze=False)
    cmap = plt.get_cmap("tab10")
    cpu = torch.device("cpu")
    for ax, st in zip(axes[0], a.stages):
        net = Sim2RealNet(len(classes), m.get("backbone", "small_resnet"), False,
                          m.get("bottleneck_dim", 256), m.get("dropout", 0.2))
        sd = torch.load(os.path.join(a.run, "checkpoints", f"{st}.pt"), map_location="cpu")
        net.load_state_dict(sd["teacher"] if sd.get("teacher") is not None else sd["model"])
        tgt_net = copy.deepcopy(net)
        adabn(tgt_net, make_loader(tgt, 128, True), cpu)  # same protocol as evaluation
        _, fs, _ = embed(net, src_s, cpu)
        _, ft, _ = embed(tgt_net, tgt_s, cpu)
        z = TSNE(2, init="pca", random_state=0, perplexity=30).fit_transform(torch.cat([fs, ft]).numpy())
        ys = src.targets[src_s.indices].numpy()
        yt = tgt.targets[tgt_s.indices].numpy()
        ns = len(fs)
        for c, name in enumerate(classes):
            ax.scatter(*z[:ns][ys == c].T, s=8, marker="o", color=cmap(c), alpha=0.5, label=name)
            ax.scatter(*z[ns:][yt == c].T, s=14, marker="x", color=cmap(c), alpha=0.8)
        ax.set_title({"source_only": "Synthetic only", "dr_fda_align": "+ CDAN + CORAL", "uda_full": "+ Self-training"}.get(st, st) + "  (o synthetic, x real)", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0][0].legend(fontsize=7, loc="best")
    fig.tight_layout()
    out = os.path.join(a.run, "tsne.png")
    fig.savefig(out, dpi=130)
    print(f"saved {out}")
