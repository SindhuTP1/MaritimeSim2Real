"""Render the synthetic source domain and the real-proxy target domain.

  python scripts/generate_data.py                      # default sizes -> data/synthetic
  python scripts/generate_data.py --preset quick       # tiny set     -> data/quick
"""
import argparse
import os

import _path  # noqa: F401
from sim2real.data.synthetic import CLASSES, generate_split

PRESETS = {
    "default": dict(out="data/synthetic", sim_train=500, sim_test=100, real_train=300, real_test=150),
    "quick": dict(out="data/quick", sim_train=40, sim_test=10, real_train=30, real_test=15),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="default", choices=list(PRESETS))
    ap.add_argument("--out")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--taxonomy", default="gos", choices=["gos", "v1"],
                    help="gos: Game-of-Ships label semantics (carrier = car carrier); v1: original")
    ap.add_argument("--no-real-proxy", action="store_true", help="only render the synthetic source domain")
    for k in ("sim_train", "sim_test", "real_train", "real_test"):
        ap.add_argument(f"--{k.replace('_', '-')}", type=int, help="images per class")
    a = ap.parse_args()
    p = PRESETS[a.preset]
    out = a.out or p["out"]
    n = {k: getattr(a, k) or p[k] for k in ("sim_train", "sim_test", "real_train", "real_test")}
    # distinct seeds per split -> no duplicated scenes between train and test
    generate_split(os.path.join(out, "sim", "train"), n["sim_train"], "sim", a.seed + 1, a.size, CLASSES, taxonomy=a.taxonomy)
    generate_split(os.path.join(out, "sim", "test"), n["sim_test"], "sim", a.seed + 2, a.size, CLASSES, taxonomy=a.taxonomy)
    if not a.no_real_proxy:
        generate_split(os.path.join(out, "real_proxy", "train"), n["real_train"], "real", a.seed + 3, a.size, CLASSES, taxonomy=a.taxonomy)
        generate_split(os.path.join(out, "real_proxy", "test"), n["real_test"], "real", a.seed + 4, a.size, CLASSES, taxonomy=a.taxonomy)
    print(f"done -> {out}")
