"""Label-efficient target annotation via active learning.

Strategies
  random    - uniform baseline
  entropy   - max predictive entropy
  margin    - smallest top-1/top-2 margin
  kcenter   - core-set / k-center greedy on features (Sener & Savarese, 2018)
  hybrid    - uncertainty pre-filter followed by k-center diversity selection
              (BADGE/CLUE-flavoured trade-off between informativeness and coverage)

Annotators
  OracleAnnotator - reads ground-truth labels already present on disk (simulation of a human).
  CSVAnnotator    - writes the queried image paths to a CSV for a human; on re-run, reads the
                    filled-in labels back. Use this with genuinely unlabelled real imagery.
"""
from __future__ import annotations

import csv
import os
from typing import Dict, List, Sequence

import numpy as np
import torch

from .adaptation import entropy
from .data.datasets import IndexedSubset, make_loader
from .data.transforms import to_float


@torch.no_grad()
def embed(model, ds, device, batch_size=256):
    model.eval()
    P, Fs, I = [], [], []
    for x, _, idx in make_loader(ds, batch_size, shuffle=False):
        logits, f = model(to_float(x.to(device)), return_feats=True)
        P.append(logits.softmax(1).cpu())
        Fs.append(torch.nn.functional.normalize(f, dim=1).cpu())
        I.append(idx)
    return torch.cat(P), torch.cat(Fs), torch.cat(I)


def kcenter_greedy(feats: torch.Tensor, anchors: torch.Tensor, k: int) -> List[int]:
    """Pick k rows of ``feats`` that greedily maximise the min distance to anchors ∪ picked."""
    if anchors.numel() > 0:
        dmin = torch.cdist(feats, anchors).min(1).values
    else:
        dmin = torch.full((feats.size(0),), float("inf"))
    picked: List[int] = []
    for _ in range(min(k, feats.size(0))):
        i = int(torch.argmax(dmin)) if torch.isfinite(dmin).any() else int(torch.randint(0, feats.size(0), (1,)))
        picked.append(i)
        dmin = torch.minimum(dmin, torch.cdist(feats, feats[i:i + 1]).squeeze(1))
        dmin[i] = -1
    return picked


def select(strategy: str, model, base_ds, pool_idx: Sequence[int], labelled_idx: Sequence[int],
           budget: int, device, seed: int = 0, candidate_mult: int = 10) -> List[int]:
    """Return ``budget`` parent indices from ``pool_idx`` to send for annotation."""
    pool_idx = list(pool_idx)
    budget = min(budget, len(pool_idx))
    if strategy == "random":
        rng = np.random.default_rng(seed)
        return sorted(rng.choice(pool_idx, budget, replace=False).tolist())

    probs, feats, idx = embed(model, IndexedSubset(base_ds, pool_idx), device)
    if strategy == "entropy":
        order = torch.argsort(entropy(probs.log()), descending=True)[:budget]
    elif strategy == "margin":
        top2 = probs.topk(2, dim=1).values
        order = torch.argsort(top2[:, 0] - top2[:, 1])[:budget]
    elif strategy in ("kcenter", "hybrid"):
        anchors = (embed(model, IndexedSubset(base_ds, labelled_idx), device)[1]
                   if len(labelled_idx) else torch.empty(0, feats.size(1)))
        if strategy == "hybrid":
            n_cand = min(len(pool_idx), budget * candidate_mult)
            cand = torch.argsort(entropy(probs.log()), descending=True)[:n_cand]
        else:
            cand = torch.arange(len(pool_idx))
        order = cand[kcenter_greedy(feats[cand], anchors, budget)]
    else:
        raise ValueError(f"unknown strategy {strategy}")
    return sorted(idx[order].tolist())


# ---------------------------------------------------------------- annotators
class OracleAnnotator:
    def __init__(self, base_ds):
        self.ds = base_ds

    def annotate(self, idx: Sequence[int], round_id: int) -> Dict[int, int]:
        out = {int(i): int(self.ds.targets[i]) for i in idx}
        if any(v < 0 for v in out.values()):
            raise RuntimeError("oracle annotator needs a labelled target pool; use annotation: csv")
        return out


class CSVAnnotator:
    def __init__(self, base_ds, out_dir: str, classes: Sequence[str]):
        self.ds, self.dir, self.classes = base_ds, out_dir, list(classes)
        os.makedirs(out_dir, exist_ok=True)

    def annotate(self, idx: Sequence[int], round_id: int) -> Dict[int, int]:
        path = os.path.join(self.dir, f"queries_round{round_id}.csv")
        if os.path.exists(path):
            # The file written on the previous run is authoritative (the re-run may select
            # slightly different samples), so return exactly the rows a human labelled.
            labels, missing = {}, 0
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    lab = row["label"].strip()
                    if not lab:
                        missing += 1
                    elif lab not in self.classes:
                        raise SystemExit(f"{path}: unknown label '{lab}' (allowed: {self.classes})")
                    else:
                        labels[int(row["index"])] = self.classes.index(lab)
            if missing:
                raise SystemExit(f"{missing} queries in {path} still unlabelled - fill the 'label' column and re-run.")
            return labels
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index", "path", "label"])
            for i in idx:
                w.writerow([int(i), self.ds.samples[i][0], ""])
        raise SystemExit(f"Wrote {len(idx)} annotation queries to {path}. Allowed labels: {self.classes}. "
                         f"Fill the 'label' column and re-run the pipeline.")
