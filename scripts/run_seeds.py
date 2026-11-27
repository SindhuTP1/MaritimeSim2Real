"""Repeat an experiment with several random seeds (one run directory per seed).

  python scripts/run_seeds.py --config configs/real_gameofships.yaml --seeds 1 2
  -> runs/real_gameofships_s1, runs/real_gameofships_s2

Seed 0 of an existing run (e.g. runs/real_gameofships) can be reused; then aggregate with
  python scripts/aggregate_seeds.py --runs runs/real_gameofships runs/real_gameofships_s1 runs/real_gameofships_s2
"""
import argparse
import copy

import yaml

import _path  # noqa: F401
from sim2real.pipeline import Pipeline

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    with open(a.config) as f:
        base = yaml.safe_load(f)
    for s in a.seeds:
        cfg = copy.deepcopy(base)
        cfg["seed"] = s
        cfg["experiment"] = f"{base['experiment']}_s{s}"
        print(f"\n######## seed {s} -> {cfg['output_dir']}/{cfg['experiment']} ########", flush=True)
        Pipeline(cfg).run()
