"""Analysis figures and numbers for the paper, computed from finished seed runs.

  python scripts/paper_analysis.py --config configs/real_gameofships.yaml \
      --runs runs/real_gos_s0 runs/real_gos_s1 runs/real_gos_s2 --out paper

Writes paper/figures/fig_confusion.png, fig_dynamics.png, fig_queries.png, fig_reliability.png
and paper/analysis.json (per-class accuracy, synthetic accuracy, stage times, query statistics).
"""
import argparse
import json
import os

import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import _path  # noqa: F401,E402
from gradcam import load_stage  # noqa: E402
from sim2real.data.datasets import ImageFolderDataset, make_loader  # noqa: E402
from sim2real.data.transforms import to_float  # noqa: E402

STAGES = [("source_only", "Synthetic only"), ("source_only+adabn", "+ AdaBN"), ("dr_fda+adabn", "+ DR + FDA"),
          ("dr_fda_align+adabn", "+ CDAN + CORAL"), ("uda_full", "+ Self-training"),
          ("active_hybrid_100lbl", "+ 100 hybrid labels"), ("target_fewshot_100lbl", "Real labels only (100)"),
          ("source_finetune_100lbl", "Fine-tuning (100)"), ("target_oracle", "Oracle (4689)")]
SHORT = ["Cargo", "Carrier", "Cruise", "Military", "Tanker"]


def confusion_fig(R, out):
    keys = [("source_only", "Synthetic only"), ("uda_full", "UDA, 0 labels"),
            ("active_hybrid_100lbl", "Ours, 100 labels"), ("target_oracle", "Oracle, 4689 labels")]
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.6))
    axes = axes.ravel()
    for ax, (k, t) in zip(axes, keys):
        cm = np.sum([np.array(r[k]["confusion"]) for r in R], 0).astype(float)
        cm = cm / cm.sum(1, keepdims=True) * 100
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > 55 else "black")
        ax.set_title(t, fontsize=10)
        ax.set_xticks(range(5))
        ax.set_xticklabels(SHORT, rotation=45, fontsize=8)
        ax.set_yticks(range(5))
        ax.set_yticklabels(SHORT, fontsize=8)
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("True class", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_confusion.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def dynamics_fig(infos, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    cols = ["#1f5fa8", "#d9822b", "#2e8b57"]
    for s, (ti, c) in enumerate(zip(infos, cols)):
        h = ti["uda_full"]["history"]
        st = [x["step"] for x in h]
        axes[0].plot(st, [x["mask"] * 100 for x in h], color=c, label=f"seed {s}")
        axes[0].plot(st, [x["pl_acc"] * 100 for x in h], color=c, ls="--")
        h2 = ti["dr_fda_align"]["history"]
        axes[1].plot([x["step"] for x in h2], [x["d_acc"] * 100 for x in h2], color=c, label=f"seed {s}")
    axes[0].set_title("S3: pseudo-labels", fontsize=9)
    axes[0].set_xlabel("step", fontsize=8)
    axes[0].set_ylabel("%", fontsize=8)
    axes[0].plot([], [], color="gray", label="accepted (mask rate)")
    axes[0].plot([], [], color="gray", ls="--", label="pseudo-label accuracy")
    axes[0].legend(fontsize=6.5, loc="lower right")
    axes[1].set_title("S2: domain discriminator accuracy", fontsize=9)
    axes[1].set_xlabel("step", fontsize=8)
    axes[1].axhline(50, color="gray", ls=":", lw=0.8)
    axes[1].legend(fontsize=6.5)
    for ax in axes:
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_dynamics.png"), dpi=200)
    plt.close(fig)


def queries(runs, pool_counts):
    res = {}
    for strat in ("hybrid", "random"):
        per_round = []
        for r in range(1, 5):
            hs = []
            for run in runs:
                with open(os.path.join(run, "checkpoints", f"active_{strat}_r{r}.pt.labels.json")) as f:
                    labels = json.load(f)
                hs.append(np.bincount(list(labels.values()), minlength=5))
            per_round.append(np.mean(hs, 0).tolist())
        res[strat] = per_round
    res["pool_fraction"] = (np.array(pool_counts) / sum(pool_counts)).tolist()
    return res


def queries_fig(q, out):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    x = np.arange(5)
    w = 0.27
    tot = lambda v: np.array(v) / np.sum(v) * 100  # noqa: E731
    ax.bar(x - w, tot(q["pool_fraction"]), w, label="Pool (true share)", color="#bbbbbb")
    ax.bar(x, tot(q["random"][-1]), w, label="Random, 100 labels", color="#d9822b")
    ax.bar(x + w, tot(q["hybrid"][-1]), w, label="Hybrid, 100 labels", color="#1f5fa8")
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT, fontsize=7)
    ax.set_ylabel("share of labels (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_queries.png"), dpi=200)
    plt.close(fig)


@torch.no_grad()
def predict(net, ds, dev):
    P, Y = [], []
    for x, y, _ in make_loader(ds, 128, False):
        P.append(net(to_float(x.to(dev))).softmax(1).cpu())
        Y.append(y)
    return torch.cat(P), torch.cat(Y)


def reliability_fig(cfg, run, out, dev):
    d = cfg["data"]
    test = ImageFolderDataset(d["target_test"], d["img_size"], d["classes"])
    pool = ImageFolderDataset(d["target_train"], d["img_size"], d["classes"])
    items = [("source_only", "Synthetic only (+AdaBN)"), ("uda_full", "UDA, 0 labels"),
             ("active_hybrid_r4", "Ours, 100 labels"), ("target_oracle", "Oracle")]
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.plot([0, 1], [0, 1], ":", color="gray", lw=1)
    stats = {}
    edges = np.linspace(0, 1, 11)
    for (st, lab), c in zip(items, ["#b03030", "#1f5fa8", "#2e8b57", "black"]):
        p, y = predict(load_stage(cfg, run, st, d["classes"], pool, dev), test, dev)
        conf, pred = p.max(1)
        conf, corr = conf.numpy(), (pred == y).numpy()
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 10:
                xs.append(conf[m].mean())
                ys.append(corr[m].mean())
        ax.plot(xs, ys, marker="o", ms=3, color=c, label=lab)
        stats[st] = {"mean_conf": float(conf.mean()), "acc": float(corr.mean())}
    ax.set_xlabel("confidence", fontsize=8)
    ax.set_ylabel("accuracy", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_reliability.png"), dpi=200)
    plt.close(fig)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="paper")
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    figs = os.path.join(a.out, "figures")
    os.makedirs(figs, exist_ok=True)
    full = [json.load(open(os.path.join(r, "results.json"))) for r in a.runs]
    R = [f["results"] for f in full]
    infos = [r["_train_info"] for r in R]

    confusion_fig(R, figs)
    dynamics_fig(infos, figs)
    pool_counts = [len(os.listdir(os.path.join(cfg["data"]["target_train"], c))) for c in cfg["data"]["classes"]]
    q = queries(a.runs, pool_counts)
    queries_fig(q, figs)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rel = reliability_fig(cfg, a.runs[0], figs, dev)

    per_class = {k: np.mean([r[k]["per_class_acc"] if isinstance(r[k]["per_class_acc"], list)
                             else list(r[k]["per_class_acc"].values()) for r in R], 0).round(4).tolist()
                 for k, _ in STAGES}
    sim_acc = {k: float(np.mean([r[k]["source_acc"] for r in R])) for k, _ in STAGES if "source_acc" in R[0][k]}
    times = {k: float(np.mean([i[k]["seconds"] for i in infos])) for k in infos[0]}
    final_dyn = {k: float(np.mean([i["uda_full"]["history"][-1][k] for i in infos])) for k in ("mask", "pl_acc")}
    align_d = float(np.mean([i["dr_fda_align"]["history"][-1]["d_acc"] for i in infos]))
    with open(os.path.join(a.out, "analysis.json"), "w") as f:
        json.dump({"per_class": per_class, "sim_acc": sim_acc, "times": times, "queries": q,
                   "reliability": rel, "selftrain_final": final_dyn, "align_final_d_acc": align_d,
                   "wall_clock_min": float(np.mean([r["_wall_clock_s"] for r in R]) / 60)}, f, indent=2)
    print(json.dumps({"per_class": per_class, "sim_acc": sim_acc, "times": times, "queries": q, "rel": rel,
                      "dyn": final_dyn, "d": align_d}, indent=1))
