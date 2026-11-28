"""Collect results of scripts/extra_experiments.py into paper/results_extra.json.

  python scripts/collect_extra.py --out paper/results_extra.json
"""
import argparse
import json
import os

import numpy as np


def res(run):
    p = os.path.join("runs", run, "results.json")
    return json.load(open(p))["results"] if os.path.exists(p) else None


def ms(vals):
    v = np.array(vals) * 100
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/results_extra.json")
    a = ap.parse_args()
    out = {"components": {}, "threshold": {}, "strategies": {}}

    full = res("real_gos_s0")
    out["components"]["full"] = {k: full[k]["acc"] * 100 for k in ("dr_fda+adabn", "dr_fda_align+adabn", "uda_full")}
    for name in ("no_fda", "no_dr", "no_align", "no_distalign"):
        r = res(f"extra_{name}")
        if r:
            out["components"][name] = {k: r[k]["acc"] * 100 for k in ("dr_fda+adabn", "dr_fda_align+adabn", "uda_full")
                                       if k in r}

    def tau_entry(r):
        h = r["_train_info"]["uda_full"]["history"][-1] if "_train_info" in r and "uda_full" in r["_train_info"] else {}
        return {"acc": r["uda_full"]["acc"] * 100, "f1": r["uda_full"]["macro_f1"] * 100, "ece": r["uda_full"]["ece"],
                "mask": h.get("mask"), "pl_acc": h.get("pl_acc")}
    out["threshold"]["0.9"] = tau_entry(full)
    for tau in ("0.7", "0.8", "0.95"):
        r = res(f"extra_tau{tau}")
        if r and "uda_full" in r:
            out["threshold"][tau] = tau_entry(r)

    for strat in ("hybrid", "random", "entropy", "kcenter"):
        runs = [res(f"real_gos_s{s}") for s in range(3)] if strat in ("hybrid", "random") else \
               [res(f"extra_al_{strat}_s{s}") for s in range(3)]
        runs = [r for r in runs if r]
        if not runs:
            continue
        out["strategies"][strat] = {str(n): ms([r[f"active_{strat}_{n}lbl"]["acc"] for r in runs
                                               if f"active_{strat}_{n}lbl" in r]) for n in (25, 50, 75, 100)}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=1))
