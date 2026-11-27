"""Convert the "Game of Deep Learning: Ship datasets" (Kaggle) into this project's layout.

Input (from the Kaggle download):
    <root>/train.csv          columns: image, category  (1 Cargo, 2 Military, 3 Carrier, 4 Cruise, 5 Tankers)
    <root>/images/*.jpg

Output:
    data/real/pool/<class>/*.jpg   target training pool (labels hidden from training;
                                   read only by the oracle annotator and the baselines)
    data/real/test/<class>/*.jpg   held-out labelled real test set

  python scripts/prepare_gameofships.py --root D:\\datasets\\gameofships --out data/real --test-frac 0.25
"""
import argparse
import csv
import os
import shutil

import numpy as np

CATEGORY = {1: "cargo", 2: "military", 3: "carrier", 4: "cruise", 5: "tanker"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder containing train.csv and images/")
    ap.add_argument("--out", default="data/real")
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    csv_path = os.path.join(a.root, "train.csv")
    img_dir = os.path.join(a.root, "images")
    if not os.path.isfile(csv_path) or not os.path.isdir(img_dir):
        raise SystemExit(f"expected {csv_path} and {img_dir} - check --root")

    by_class = {c: [] for c in CATEGORY.values()}
    missing = 0
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            src = os.path.join(img_dir, row["image"].strip())
            if not os.path.isfile(src):
                missing += 1
                continue
            by_class[CATEGORY[int(row["category"])]].append(src)

    rng = np.random.default_rng(a.seed)
    for cls, files in by_class.items():
        files = sorted(files)
        rng.shuffle(files)
        n_test = int(round(len(files) * a.test_frac))
        for split, part in (("test", files[:n_test]), ("pool", files[n_test:])):
            d = os.path.join(a.out, split, cls)
            os.makedirs(d, exist_ok=True)
            for src in part:
                shutil.copy2(src, os.path.join(d, os.path.basename(src)))
        print(f"{cls:<9} pool={len(files) - n_test:5d}  test={n_test:5d}")
    if missing:
        print(f"warning: {missing} images listed in train.csv were not found")
    print(f"done -> {a.out}")
