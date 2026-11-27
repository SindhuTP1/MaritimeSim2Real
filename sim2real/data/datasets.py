"""Image-folder datasets (no torchvision dependency).

Layouts supported:
  root/<class>/*.jpg   -> labelled
  root/*.jpg           -> unlabelled (label = -1)

Items are returned as ``(uint8 tensor CxHxW, label, index)``; conversion to float
and all augmentation happen batch-wise on the training device (see transforms.py).
"""
from __future__ import annotations

import os
from typing import Iterator, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def _is_img(f: str) -> bool:
    return f.lower().endswith(IMG_EXTS)


class ImageFolderDataset(Dataset):
    def __init__(self, root: str, img_size: int = 64, classes: Optional[Sequence[str]] = None,
                 cache: bool = True, max_per_class: Optional[int] = None, seed: int = 0):
        if not os.path.isdir(root):
            raise FileNotFoundError(f"dataset root not found: {root}")
        self.root, self.img_size = root, img_size
        subdirs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        self.classes: List[str] = list(classes) if classes is not None else subdirs
        cls_idx = {c: i for i, c in enumerate(self.classes)}
        rng = np.random.default_rng(seed)
        self.samples: List[tuple] = []
        if subdirs:
            for d in subdirs:
                if d not in cls_idx:
                    continue
                files = sorted(f for f in os.listdir(os.path.join(root, d)) if _is_img(f))
                if max_per_class is not None and len(files) > max_per_class:
                    files = list(rng.choice(files, max_per_class, replace=False))
                self.samples += [(os.path.join(root, d, f), cls_idx[d]) for f in files]
        else:
            self.samples = [(os.path.join(root, f), -1) for f in sorted(os.listdir(root)) if _is_img(f)]
        if not self.samples:
            raise RuntimeError(f"no images found under {root}")
        self.targets = torch.tensor([s[1] for s in self.samples], dtype=torch.long)
        self._cache = None
        if cache:
            self._cache = torch.stack([self._load(i) for i in range(len(self.samples))])

    @property
    def labelled(self) -> bool:
        return bool((self.targets >= 0).all())

    def _load(self, i: int) -> torch.Tensor:
        img = Image.open(self.samples[i][0]).convert("RGB").resize((self.img_size, self.img_size), Image.BILINEAR)
        return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        x = self._cache[i] if self._cache is not None else self._load(i)
        return x, self.targets[i], i


class IndexedSubset(Dataset):
    """Subset that keeps the *parent* index (needed for active learning)."""

    def __init__(self, base: ImageFolderDataset, indices: Sequence[int], labels: Optional[dict] = None):
        self.base, self.indices = base, list(indices)
        self.labels = labels  # optional override {parent_idx: label} (human annotations)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x, y, idx = self.base[self.indices[i]]
        if self.labels is not None:
            y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y, idx


def make_loader(ds: Dataset, batch_size: int, shuffle: bool, drop_last: bool = False, workers: int = 0) -> DataLoader:
    return DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=shuffle,
                      drop_last=drop_last and len(ds) >= batch_size, num_workers=workers)


def forever(loader: DataLoader) -> Iterator:
    while True:
        for batch in loader:
            yield batch


def stratified_split(targets: torch.Tensor, frac: float, seed: int):
    """Return (idx_a, idx_b) with ``frac`` of each class in idx_b."""
    rng = np.random.default_rng(seed)
    a, b = [], []
    for c in targets.unique().tolist():
        idx = np.where(targets.numpy() == c)[0]
        rng.shuffle(idx)
        k = int(round(len(idx) * frac))
        b += idx[:k].tolist()
        a += idx[k:].tolist()
    return sorted(a), sorted(b)
