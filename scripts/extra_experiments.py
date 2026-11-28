"""Extra experiments for the paper, reusing checkpoints of finished seed runs so only the changed stages retrain.

  python scripts/extra_experiments.py --config configs/real_gameofships.yaml --group all

Groups
  strategies   active-learning query strategies (entropy, kcenter) on seeds 0-2, starting from uda_full
  threshold    pseudo-label confidence threshold tau in {0.7, 0.8, 0.95} (seed 0), starting from dr_fda_align
  components   leave-one-out ablation (seed 0): no FDA, no DR, no CDAN/CORAL, no distribution alignment
Results: runs/extra_<name>/results.json
"""
import argparse
import copy
import os
import shutil

import yaml

import _path  # noqa: F401
from sim2real.pipeline import Pipeline

NO_ACTIVE = {"active": {"enabled": False}, "baselines": {"target_fewshot": False, "source_finetune": False,
                                                       "target_oracle": False}}


def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            merge(a[k], v)
        else:
            a[k] = v
    return a


def run(base, name, seed, reuse, override):
    cfg = merge(copy.deepcopy(base), copy.deepcopy(override))
    cfg["experiment"], cfg["seed"] = name, seed
    out = os.path.join(cfg.get("output_dir", "runs"), name, "checkpoints")
    os.makedirs(out, exist_ok=True)
    src = os.path.join(cfg.get("output_dir", "runs"), f"{base['experiment']}_s{seed}", "checkpoints")
    for ck in reuse:  # stages that are identical to the main run are reloaded, not retrained
        if not os.path.exists(os.path.join(out, ck + ".pt")):
            shutil.copy(os.path.join(src, ck + ".pt"), out)
    if os.path.exists(os.path.join(cfg.get("output_dir", "runs"), name, "results.json")) and \
            os.path.exists(os.path.join(out, "done")):
        print(f"skip {name} (done)")
        return
    Pipeline(cfg).run()
    open(os.path.join(out, "done"), "w").close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/real_gameofships.yaml")
    ap.add_argument("--group", default="all", choices=["all", "strategies", "threshold", "components"])
    a = ap.parse_args()
    with open(a.config) as f:
        base = yaml.safe_load(f)
    upto_uda = ["source_only", "dr_fda", "dr_fda_align", "uda_full"]
    upto_align = ["source_only", "dr_fda", "dr_fda_align"]

    if a.group in ("all", "components"):
        no_fda = {k: {"fda_beta": 0.0} for k in ("appearance", "align", "self_train")}
        no_dr = {k: {"dr_strength": 0.0} for k in ("appearance", "align", "self_train")}
        run(base, "extra_no_fda", 0, ["source_only"], merge({"stages": no_fda}, copy.deepcopy(NO_ACTIVE)))
        run(base, "extra_no_dr", 0, ["source_only"], merge({"stages": no_dr}, copy.deepcopy(NO_ACTIVE)))
        run(base, "extra_no_align", 0, ["source_only", "dr_fda"],
            merge({"experiments": {"align": False}, "stages": {"self_train": {"dann_w": 0.0}}}, copy.deepcopy(NO_ACTIVE)))
        run(base, "extra_no_distalign", 0, upto_align,
            merge({"stages": {"self_train": {"dist_align": False}}}, copy.deepcopy(NO_ACTIVE)))
    if a.group in ("all", "threshold"):
        for tau in (0.7, 0.8, 0.95):
            run(base, f"extra_tau{tau}", 0, upto_align, merge({"stages": {"self_train": {"threshold": tau}}}, NO_ACTIVE))
    if a.group in ("all", "strategies"):
        for strat in ("entropy", "kcenter"):
            for seed in (0, 1, 2):
                run(base, f"extra_al_{strat}_s{seed}", seed, upto_uda,
                    {"active": {"strategy": strat, "compare_random": False},
                     "baselines": {"target_fewshot": False, "source_finetune": False, "target_oracle": False}})
