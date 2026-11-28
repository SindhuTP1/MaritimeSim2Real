"""Real target data: the Kaggle "Game of Deep Learning: Ship datasets" (6,252 labelled ship photos).

    data/real/pool/<class>/*.jpg       unlabelled target pool (labels hidden from training; read only by
                                       the simulated annotator and the label-efficiency baselines)
    data/real/test/<class>/*.jpg       held-out labelled real test set
    data/real_lite/{pool,test}/...     small class-balanced subset for quick CPU runs
"""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import zipfile
from typing import Dict, Optional

import numpy as np

KAGGLE_DATASET = "arpitjain007/game-of-deep-learning-ship-datasets"
CATEGORY = {1: "cargo", 2: "military", 3: "carrier", 4: "cruise", 5: "tanker"}
CLASSES = ["cargo", "carrier", "cruise", "military", "tanker"]
IMG_EXT = (".jpg", ".jpeg", ".png")


def find_root(path: str) -> Optional[str]:
    """Folder below ``path`` that contains train.csv and images/."""
    for d, dirs, files in os.walk(path):
        if "train.csv" in files and "images" in dirs:
            return d
    return None


def download(raw_dir: str) -> str:
    """Download with the Kaggle CLI (needs ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY)."""
    os.makedirs(raw_dir, exist_ok=True)
    root = find_root(raw_dir)
    if root:
        print(f"already downloaded: {root}")
        return root
    cmd = [sys.executable, "-m", "kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", raw_dir, "--unzip"]
    try:
        subprocess.run(cmd, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        raise SystemExit("Kaggle download failed. Install it with `pip install kaggle`, put your API token in "
                         "~/.kaggle/kaggle.json (kaggle.com > Settings > API > Create New Token), or download the "
                         f"zip in the browser and pass it with --zip. ({e})")
    root = find_root(raw_dir)
    if not root:
        raise SystemExit(f"download finished but no train.csv + images/ found under {raw_dir}")
    return root


def extract_zip(zip_path: str, raw_dir: str) -> str:
    os.makedirs(raw_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.namelist():  # refuse paths that would escape raw_dir
            target = os.path.realpath(os.path.join(raw_dir, m))
            if not target.startswith(os.path.realpath(raw_dir)):
                raise SystemExit(f"unsafe path in zip: {m}")
        z.extractall(raw_dir)
    root = find_root(raw_dir)
    if not root:
        raise SystemExit(f"{zip_path} does not contain train.csv and images/")
    return root


def prepare(root: str, out: str = "data/real", test_frac: float = 0.25, seed: int = 0) -> Dict[str, Dict[str, int]]:
    """Stratified split of the labelled Kaggle photos into pool/ and test/."""
    by_class = {c: [] for c in CLASSES}
    with open(os.path.join(root, "train.csv"), newline="") as f:
        for row in csv.DictReader(f):
            src = os.path.join(root, "images", row["image"].strip())
            if os.path.isfile(src):
                by_class[CATEGORY[int(row["category"])]].append(src)
    rng = np.random.default_rng(seed)
    counts = {}
    for cls, files in by_class.items():
        files = sorted(files)
        rng.shuffle(files)
        n_test = int(round(len(files) * test_frac))
        counts[cls] = {"pool": len(files) - n_test, "test": n_test}
        for split, part in (("test", files[:n_test]), ("pool", files[n_test:])):
            d = os.path.join(out, split, cls)
            os.makedirs(d, exist_ok=True)
            for src in part:
                dst = os.path.join(d, os.path.basename(src))
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
        print(f"{cls:<9} pool={counts[cls]['pool']:5d}  test={counts[cls]['test']:5d}")
    return counts


def make_lite(src: str = "data/real", out: str = "data/real_lite", pool_per_class: int = 200,
              test_per_class: int = 80, seed: int = 0) -> Dict[str, Dict[str, int]]:
    """Class-balanced random subset of a prepared set, for quick CPU experiments."""
    rng = np.random.default_rng(seed)
    counts = {}
    for cls in CLASSES:
        counts[cls] = {}
        for split, n in (("pool", pool_per_class), ("test", test_per_class)):
            sdir = os.path.join(src, split, cls)
            files = sorted(f for f in os.listdir(sdir) if f.lower().endswith(IMG_EXT))
            pick = rng.choice(files, min(n, len(files)), replace=False)
            d = os.path.join(out, split, cls)
            os.makedirs(d, exist_ok=True)
            for f in pick:
                if not os.path.exists(os.path.join(d, f)):
                    shutil.copy2(os.path.join(sdir, f), os.path.join(d, f))
            counts[cls][split] = len(pick)
    return counts


def counts(root: str) -> Dict[str, Dict[str, int]]:
    """Images per split and class of a prepared folder (empty dict if missing)."""
    out = {}
    for split in ("pool", "test"):
        for cls in CLASSES:
            d = os.path.join(root, split, cls)
            if os.path.isdir(d):
                out.setdefault(split, {})[cls] = sum(f.lower().endswith(IMG_EXT) for f in os.listdir(d))
    return out
