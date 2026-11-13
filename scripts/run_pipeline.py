"""Run the full sim-to-real pipeline.

  python scripts/run_pipeline.py --config configs/default.yaml
  python scripts/run_pipeline.py --config configs/default.yaml --set seed=1 experiment=demo_s1 active.strategy=entropy
"""
import argparse

import yaml

import _path  # noqa: F401
from sim2real.pipeline import Pipeline


def apply_override(cfg, item):
    key, val = item.split("=", 1)
    node = cfg
    *parents, leaf = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = yaml.safe_load(val)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. stages.source.steps=500")
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    for item in a.set:
        apply_override(cfg, item)
    Pipeline(cfg).run()
