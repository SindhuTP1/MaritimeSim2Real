"""Static figures for the paper: synthetic-vs-real samples and the pipeline overview.

  python scripts/paper_figures.py --out paper/figures
"""
import argparse
import os

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import _path  # noqa: F401,E402
from sim2real.data.synthetic import CLASSES, render_scene  # noqa: E402


def samples(out, real_root="data/real/test", seed=11):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(3, len(CLASSES), figsize=(7.0, 4.4))
    for j, c in enumerate(CLASSES):
        axes[0, j].imshow(render_scene(c, rng, 128, "sim", taxonomy="v1"))
        axes[1, j].imshow(render_scene(c, rng, 128, "sim", taxonomy="gos"))
        files = sorted(os.listdir(os.path.join(real_root, c)))
        f = files[int(rng.integers(len(files)))]
        axes[2, j].imshow(Image.open(os.path.join(real_root, c, f)).convert("RGB").resize((128, 128)))
        axes[0, j].set_title(c, fontsize=9)
    for i, lab in enumerate(["Synthetic\n(original)", "Synthetic\n(aligned)", "Real\n(Game of Ships)"]):
        axes[i, 0].set_ylabel(lab, fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_samples.png"), dpi=220)
    plt.close(fig)


def pipeline(out):
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec="#333333", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=0.8, color="#333333"))

    box(1, 25, 15, 10, "Procedural\nrenderer\n(labelled)", "#dbe8f6")
    box(1, 3, 15, 10, "Real images\n(unlabelled pool)", "#fde5cc")
    box(21, 25, 15, 10, "S1: Domain\nrandomisation\n+ Fourier DA", "#e8f1dc")
    box(40, 14, 15, 10, "S2: CDAN +\nCORAL feature\nalignment", "#e8f1dc")
    box(59, 14, 15, 10, "S3: Mean-teacher\nself-training\n(pseudo-labels)", "#e8f1dc")
    box(78, 25, 20, 10, "S4: Active learning\nuncertainty x diversity\n(k labels / round)", "#f6e0e0")
    box(78, 3, 20, 10, "Human annotator\n(or CSV round-trip)", "#f3f3f3")
    arrow(16, 30, 21, 30)
    arrow(36, 30, 41, 24)
    arrow(55, 19, 59, 19)
    arrow(74, 21, 78, 28)
    arrow(16, 8, 40, 15)
    arrow(16, 8, 59, 15)
    arrow(16, 11, 22, 25)
    arrow(88, 25, 88, 13)
    arrow(78, 8, 68, 14)
    ax.text(8.5, 19, "amplitude\nspectra", fontsize=6.5, color="#555555", ha="center", va="center")
    ax.text(38, 5, "unlabelled real images (S1-S4)", fontsize=6.5, color="#555555", ha="center")
    ax.text(89, 18, "queries", fontsize=6.5, color="#555555")
    ax.text(72, 6.5, "labels", fontsize=6.5, color="#555555", ha="center")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_pipeline.png"), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    samples(a.out)
    pipeline(a.out)
    print(f"saved -> {a.out}")
