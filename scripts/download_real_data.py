"""One command to set up all data for the real-photo experiments.

1. gets the real ship photos (Kaggle API, a zip downloaded in the browser, or an already extracted folder)
2. splits them into data/real (full) and data/real_lite (small, class-balanced, for CPU runs)
3. renders the synthetic source domain data/synthetic_gos if it is missing

  python scripts/download_real_data.py                          # Kaggle API (~/.kaggle/kaggle.json)
  python scripts/download_real_data.py --zip archive.zip        # zip downloaded from kaggle.com
  python scripts/download_real_data.py --root D:/datasets/gos   # folder that already has train.csv + images/
"""
import argparse
import os

import _path  # noqa: F401
from sim2real.data import real
from sim2real.data.synthetic import CLASSES, generate_split

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="Kaggle zip downloaded in the browser")
    ap.add_argument("--root", help="already extracted folder with train.csv and images/")
    ap.add_argument("--raw", default="data/raw/gameofships", help="where to download / extract")
    ap.add_argument("--lite-pool", type=int, default=200, help="pool photos per class in data/real_lite")
    ap.add_argument("--lite-test", type=int, default=80, help="test photos per class in data/real_lite")
    a = ap.parse_args()

    print("[1/3] real ship photos", flush=True)
    if a.root:
        root = real.find_root(a.root) or a.root
    elif a.zip:
        root = real.extract_zip(a.zip, a.raw)
    elif real.counts("data/real").get("test"):
        root = None
        print("data/real already prepared")
    else:
        root = real.download(a.raw)

    print("[2/3] splitting into data/real and data/real_lite", flush=True)
    if root:
        real.prepare(root, "data/real")
    lite = real.make_lite("data/real", "data/real_lite", a.lite_pool, a.lite_test)
    print("data/real_lite:", {c: v for c, v in lite.items()})

    print("[3/3] synthetic source domain", flush=True)
    if os.path.isdir("data/synthetic_gos/sim/train"):
        print("data/synthetic_gos already rendered")
    else:
        generate_split("data/synthetic_gos/sim/train", 500, "sim", 1, 128, CLASSES, taxonomy="gos")
        generate_split("data/synthetic_gos/sim/test", 100, "sim", 2, 128, CLASSES, taxonomy="gos")
    print("DATA READY", flush=True)
