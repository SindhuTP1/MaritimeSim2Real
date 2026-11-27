"""Aggregate several seed runs: mean ± std table, paired comparisons and a label-efficiency plot.

  python scripts/aggregate_seeds.py --runs runs/real_gameofships runs/real_gameofships_s1 runs/real_gameofships_s2
      --out runs/real_gameofships_multiseed
"""
import argparse
import csv
import json
import os

import numpy as np
from scipy import stats

import _path  # noqa: F401

COMPARISONS = [  # (better?, baseline, description)
    ("uda_full", "source_only", "full UDA (0 labels) vs synthetic only"),
    ("uda_full", "target_fewshot_{N}lbl", "full UDA (0 labels) vs real-only training with N labels"),
    ("active_hybrid_{N}lbl", "target_fewshot_{N}lbl", "ours (N labels) vs real-only (N labels)"),
    ("active_hybrid_{N}lbl", "source_finetune_{N}lbl", "ours (N labels) vs fine-tuning (N labels)"),
    ("active_hybrid_{N}lbl", "active_random_{N}lbl", "hybrid vs random active learning (N labels)"),
]


def load(run):
    with open(os.path.join(run, "results.json")) as f:
        return json.load(f)["results"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = [load(r) for r in a.runs]
    keys = [k for k in R[0] if not k.startswith("_") and all(k in r for r in R)]
    n_seeds = len(R)

    def vals(k, metric="acc"):
        return np.array([r[k][metric] * 100 for r in R])

    # ---------------- table
    rows = []
    for k in keys:
        acc, f1 = vals(k), vals(k, "macro_f1")
        ece = np.array([r[k]["ece"] for r in R])
        rows.append(dict(method=k, labels=R[0][k]["n_target_labels"], acc_mean=acc.mean(), acc_std=acc.std(ddof=1),
                         f1_mean=f1.mean(), f1_std=f1.std(ddof=1), ece_mean=ece.mean(), ece_std=ece.std(ddof=1),
                         per_seed=acc.round(1).tolist(), note=R[0][k].get("note", "")))
    with open(os.path.join(a.out, "multiseed_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    md = [f"# Multi-seed results ({n_seeds} seeds: {', '.join(os.path.basename(r) for r in a.runs)})", "",
          "Mean ± sample std over seeds, real test set.", "",
          "| method | labels | accuracy % | macro-F1 % | ECE | per-seed acc |", "|---|---:|---:|---:|---:|---|"]
    for r in rows:
        md.append(f"| {r['method']} | {r['labels']} | {r['acc_mean']:.1f} ± {r['acc_std']:.1f} | "
                  f"{r['f1_mean']:.1f} ± {r['f1_std']:.1f} | {r['ece_mean']:.3f} ± {r['ece_std']:.3f} | {r['per_seed']} |")

    # ---------------- paired comparisons
    n_final = max(R[0][k]["n_target_labels"] for k in keys if k.startswith("active_hybrid"))
    budgets = sorted({R[0][k]["n_target_labels"] for k in keys if k.startswith("active_hybrid")})
    md += ["", "## Paired comparisons (same seed)", "",
           "| comparison | mean diff (pp) | wins | paired t-test p |", "|---|---:|---:|---:|"]
    comps = []
    for better, base, desc in COMPARISONS:
        Ns = budgets if "{N}" in better and "active_random" in base else [n_final]
        for N in Ns:
            kb, ka = better.format(N=N), base.format(N=N)
            if kb not in keys or ka not in keys:
                continue
            d = vals(kb) - vals(ka)
            p = float(stats.ttest_rel(vals(kb), vals(ka)).pvalue) if n_seeds > 1 and d.std() > 0 else float("nan")
            comps.append(dict(better=kb, baseline=ka, desc=desc.replace("N", str(N)), diff=float(d.mean()),
                              wins=int((d > 0).sum()), p=p))
            md.append(f"| {desc.replace('N', str(N))} | {d.mean():+.1f} | {(d > 0).sum()}/{n_seeds} | {p:.3f} |")
    md += ["", f"Note: with {n_seeds} seeds a paired t-test has low power; treat p-values as indicative."]
    with open(os.path.join(a.out, "multiseed_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(a.out, "multiseed.json"), "w") as f:
        json.dump({"runs": a.runs, "rows": rows, "comparisons": comps}, f, indent=2)
    print("\n".join(md))

    # ---------------- plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    zero = vals("uda_full")
    for strat, col, mk in (("hybrid", "#1f5fa8", "o"), ("random", "#d9822b", "s")):
        xs, m, s = [0], [zero.mean()], [zero.std(ddof=1)]
        for N in budgets:
            k = f"active_{strat}_{N}lbl"
            if k in keys:
                xs.append(N)
                m.append(vals(k).mean())
                s.append(vals(k).std(ddof=1))
        m, s = np.array(m), np.array(s)
        ax.plot(xs, m, marker=mk, color=col, label=f"Ours: UDA + {strat} active learning")
        ax.fill_between(xs, m - s, m + s, color=col, alpha=0.15)
    for k, col, lab in ((f"target_fewshot_{n_final}lbl", "#7a7a7a", "Real labels only"),
                        (f"source_finetune_{n_final}lbl", "#2e8b57", "Synthetic pre-train + fine-tune")):
        if k in keys:
            ax.errorbar([n_final], [vals(k).mean()], yerr=[vals(k).std(ddof=1)], fmt="x", ms=8, capsize=4,
                        color=col, label=f"{lab} ({n_final} labels)")
    if "source_only" in keys:
        ax.axhline(vals("source_only").mean(), ls=":", color="#b03030", label="Synthetic only (0 labels)")
    if "target_oracle" in keys:
        ax.axhline(vals("target_oracle").mean(), ls="--", color="black",
                   label=f"Oracle ({R[0]['target_oracle']['n_target_labels']} labels)")
    ax.set_xlabel("Manually labelled real images")
    ax.set_ylabel("Real test accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "label_efficiency.png"), dpi=200)
    plt.close(fig)

    abl = ["source_only", "source_only+adabn", "dr_fda+adabn", "dr_fda_align+adabn", "uda_full"]
    names = ["Synthetic only", "+ AdaBN", "+ DR + FDA", "+ CDAN + CORAL", "+ Self-training"]
    abl_n = [(n, k) for n, k in zip(names, abl) if k in keys]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    m = [vals(k).mean() for _, k in abl_n]
    s = [vals(k).std(ddof=1) for _, k in abl_n]
    ax.bar(range(len(m)), m, yerr=s, capsize=4, color="#1f5fa8")
    for i, v in enumerate(m):
        ax.text(i, v + 2.5, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(m)))
    ax.set_xticklabels([n for n, _ in abl_n], fontsize=8)
    ax.set_ylabel("Real test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "ablation.png"), dpi=200)
    plt.close(fig)
    print(f"saved -> {a.out}")
