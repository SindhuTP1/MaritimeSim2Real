"""End-to-end sim-to-real pipeline with a progressive ablation and label-efficiency baselines.

Stage chain (each stage starts from the previous one's weights):

  S0 source        synthetic-only supervised training              -> "source_only", "+adabn"
  S1 appearance    from scratch with domain randomisation + FDA     -> "dr_fda"
  S2 align         + DANN/CDAN + CORAL feature alignment            -> "dr_fda_align"
  S3 self_train    + mean-teacher pseudo-labelling on real images   -> "uda_full"   (0 real labels)
  S4 active[r]     + actively-queried real labels, round r          -> "active_<strategy>_<N>lbl"

Baselines using the same number of real labels N:
  target_fewshot   train only on the N labelled real images
  source_finetune  fine-tune the source-only model on N randomly chosen real images
  target_oracle    fully supervised on all real training labels (upper bound, optional)
"""
from __future__ import annotations

import copy
import json
import os
import random
import time
from typing import Dict

import numpy as np
import torch

from . import active as AL
from .adaptation import adabn
from .data.datasets import ImageFolderDataset, IndexedSubset, make_loader
from .evaluate import evaluate, fmt
from .models import Sim2RealNet
from .trainer import Trainer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


class Pipeline:
    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.out = os.path.join(cfg.get("output_dir", "runs"), cfg["experiment"])
        os.makedirs(os.path.join(self.out, "checkpoints"), exist_ok=True)
        self._logf = open(os.path.join(self.out, "log.txt"), "a", encoding="utf-8")
        self.device = pick_device(cfg.get("device", "auto"))
        if cfg.get("num_threads"):  # default: PyTorch's own choice (physical cores); never oversubscribe
            torch.set_num_threads(int(cfg["num_threads"]))
        set_seed(cfg.get("seed", 0))
        self.results: Dict[str, Dict] = {}
        self.label_curve = []

    # ------------------------------------------------------------- utilities
    def log(self, msg: str):
        print(msg, flush=True)
        self._logf.write(msg + "\n")
        self._logf.flush()

    def new_model(self):
        m = self.cfg["model"]
        return Sim2RealNet(len(self.classes), m.get("backbone", "small_resnet"), m.get("pretrained", False),
                           m.get("bottleneck_dim", 256), m.get("dropout", 0.2))

    def new_trainer(self):
        return Trainer(self.new_model(), len(self.classes), self.device, self.log)

    def stage(self, name):
        st = copy.deepcopy(self.cfg["stages"].get(name, {}))
        st.setdefault("batch_size", self.cfg.get("batch_size", 32))
        return st

    def ckpt(self, name):
        return os.path.join(self.out, "checkpoints", f"{name}.pt")

    def run_stage(self, tr: Trainer, key: str, stage_name: str, **kw):
        """Train a stage, or reload it if a checkpoint exists and resume is on."""
        path = self.ckpt(key)
        if self.cfg.get("resume", True) and os.path.exists(path):
            tr.load_state_dict(torch.load(path, map_location=self.device))
            self.log(f"[{key}] loaded checkpoint {path}")
            return
        self.log(f"[{key}] training ({stage_name})")
        info = tr.fit(self.stage(stage_name), name=key, **kw)
        torch.save(tr.state_dict(), path)
        self.results.setdefault("_train_info", {})[key] = {"seconds": info["seconds"], "history": info["history"]}

    def record(self, key: str, model, n_labels: int = 0, adapt_bn: bool = False, note: str = ""):
        src_model = model  # source accuracy is measured with the model's own (non-target) BN stats
        if adapt_bn:
            model = copy.deepcopy(model)
            adabn(model, make_loader(self.tgt_pool, 128, True), self.device)
        m = evaluate(model, self.tgt_test, self.device, self.classes)
        m["n_target_labels"] = n_labels
        m["note"] = note
        if self.src_test is not None and self.cfg.get("eval_source", True):
            m["source_acc"] = evaluate(src_model, self.src_test, self.device, self.classes)["acc"]
        self.results[key] = m
        src = f"  (sim acc {m['source_acc']*100:.1f}%)" if "source_acc" in m else ""
        self.log(f"==> {key:<34s} labels={n_labels:<4d} {fmt(m)}{src}")
        self.save()
        return m

    def save(self):
        with open(os.path.join(self.out, "results.json"), "w") as f:
            json.dump({"config": self.cfg, "results": self.results, "label_curve": self.label_curve}, f, indent=2)

    # ------------------------------------------------------------------ data
    def load_data(self):
        d = self.cfg["data"]
        kw = dict(img_size=d.get("img_size", 64), cache=d.get("cache", True))
        self.src_train = ImageFolderDataset(d["source_train"], classes=d.get("classes"),
                                            max_per_class=d.get("max_per_class"), **kw)
        self.classes = self.src_train.classes
        self.src_test = ImageFolderDataset(d["source_test"], classes=self.classes, **kw) if d.get("source_test") else None
        self.tgt_pool = ImageFolderDataset(d["target_train"], classes=self.classes, **kw)
        self.tgt_test = ImageFolderDataset(d["target_test"], classes=self.classes, **kw)
        if not self.tgt_test.labelled:
            raise ValueError("target_test must be labelled (root/<class>/*) to measure transfer")
        self.log(f"classes={self.classes}  source={len(self.src_train)}  target_pool={len(self.tgt_pool)} "
                 f"(labels {'available to oracle' if self.tgt_pool.labelled else 'unknown'})  "
                 f"target_test={len(self.tgt_test)}  device={self.device}")

    # ------------------------------------------------------------------- run
    def run(self):
        t0 = time.time()
        self.load_data()
        cfg = self.cfg
        exps = cfg.get("experiments", {})

        # S0: source only
        src_tr = self.new_trainer()
        self.run_stage(src_tr, "source_only", "source", src_ds=self.src_train)
        self.record("source_only", src_tr.model, note="synthetic only")
        self.record("source_only+adabn", src_tr.model, adapt_bn=True, note="+ target BN statistics")

        # S1-S3: unsupervised adaptation chain
        tr = self.new_trainer()
        self.run_stage(tr, "dr_fda", "appearance", src_ds=self.src_train, tgt_ds=self.tgt_pool)
        self.record("dr_fda+adabn", tr.model, adapt_bn=True, note="domain randomisation + Fourier DA")

        if exps.get("align", True):
            self.run_stage(tr, "dr_fda_align", "align", src_ds=self.src_train, tgt_ds=self.tgt_pool)
            self.record("dr_fda_align+adabn", tr.model, adapt_bn=True, note="+ adversarial/CORAL alignment")

        if exps.get("self_train", True):
            if not os.path.exists(self.ckpt("uda_full")):
                adabn(tr.model, make_loader(self.tgt_pool, 128, True), self.device)  # better initial pseudo-labels
            self.run_stage(tr, "uda_full", "self_train", src_ds=self.src_train, tgt_ds=self.tgt_pool)
            self.record("uda_full", tr.target_model(), note="+ mean-teacher self-training (0 real labels)")
        self.uda_key = [k for k in self.results if not k.startswith("_")][-1]  # best unsupervised model so far
        uda_state = tr.state_dict()

        # S4: active learning rounds
        acfg = cfg.get("active", {})
        n_final = 0
        if acfg.get("enabled", True):
            strategies = [acfg.get("strategy", "hybrid")]
            if acfg.get("compare_random", True) and "random" not in strategies:
                strategies.append("random")
            for strat in strategies:
                n_final = self.run_active(strat, uda_state, acfg)

        # label-efficiency baselines at the same label budget
        b = cfg.get("baselines", {})
        if n_final > 0 and self.tgt_pool.labelled:
            rand_idx = AL.select("random", None, self.tgt_pool, range(len(self.tgt_pool)), [], n_final,
                                 self.device, seed=cfg.get("seed", 0) + 7)
            lab = IndexedSubset(self.tgt_pool, rand_idx)
            if b.get("target_fewshot", True):
                t = self.new_trainer()
                self.run_stage(t, f"target_fewshot_{n_final}", "fewshot", src_ds=lab)
                self.record(f"target_fewshot_{n_final}lbl", t.model, n_final, note="real labels only, no synthetic")
            if b.get("source_finetune", True):
                t = self.new_trainer()
                t.load_state_dict(torch.load(self.ckpt("source_only"), map_location=self.device))
                self.run_stage(t, f"source_finetune_{n_final}", "finetune", src_ds=lab)
                self.record(f"source_finetune_{n_final}lbl", t.model, n_final, note="fine-tune source model")
        if b.get("target_oracle", False) and self.tgt_pool.labelled:
            t = self.new_trainer()
            self.run_stage(t, "target_oracle", "oracle", src_ds=self.tgt_pool)
            self.record("target_oracle", t.model, len(self.tgt_pool), note="upper bound: all real labels")

        self.results["_wall_clock_s"] = time.time() - t0
        self.save()
        self.write_summary()
        self.log(f"done in {(time.time()-t0)/60:.1f} min -> {self.out}")
        return self.results

    def run_active(self, strat: str, uda_state: Dict, acfg: Dict) -> int:
        tr = self.new_trainer()
        tr.load_state_dict(uda_state)
        annot = (AL.OracleAnnotator(self.tgt_pool) if acfg.get("annotation", "oracle") == "oracle"
                 else AL.CSVAnnotator(self.tgt_pool, os.path.join(self.out, "annotations"), self.classes))
        labels: Dict[int, int] = {}
        base = self.results[self.uda_key]
        self.label_curve.append({"strategy": strat, "n_labels": 0, "acc": base["acc"], "macro_f1": base["macro_f1"]})
        for r in range(1, acfg.get("rounds", 3) + 1):
            key = f"active_{strat}_r{r}"
            pool = [i for i in range(len(self.tgt_pool)) if i not in labels]
            if self.cfg.get("resume", True) and os.path.exists(self.ckpt(key)) and os.path.exists(self.ckpt(key) + ".labels.json"):
                with open(self.ckpt(key) + ".labels.json") as f:
                    labels = {int(k): v for k, v in json.load(f).items()}
            else:
                query = AL.select(strat, tr.target_model(), self.tgt_pool, pool, list(labels),
                                  acfg.get("budget_per_round", 10), self.device,
                                  seed=self.cfg.get("seed", 0) * 100 + r)
                labels.update(annot.annotate(query, r))
                with open(self.ckpt(key) + ".labels.json", "w") as f:
                    json.dump(labels, f)
            hist = np.bincount(list(labels.values()), minlength=len(self.classes)).tolist()
            self.log(f"[{key}] {len(labels)} real labels, per-class {hist}")
            lab_ds = IndexedSubset(self.tgt_pool, sorted(labels), labels)
            self.run_stage(tr, key, "active", src_ds=self.src_train, tgt_ds=self.tgt_pool, lab_ds=lab_ds)
            m = self.record(f"active_{strat}_{len(labels)}lbl", tr.target_model(), len(labels),
                            note=f"{strat} queries, round {r}")
            self.label_curve.append({"strategy": strat, "n_labels": len(labels), "acc": m["acc"], "macro_f1": m["macro_f1"]})
        return len(labels)

    # --------------------------------------------------------------- reports
    def write_summary(self):
        rows = [(k, v) for k, v in self.results.items() if not k.startswith("_")]
        lines = [f"# Results: {self.cfg['experiment']}", "",
                 "Target-domain (real) test set. `labels` = number of manually labelled real images used.", "",
                 "| method | labels | acc % | macro-F1 % | ECE | sim acc % | notes |",
                 "|---|---:|---:|---:|---:|---:|---|"]
        for k, v in rows:
            sa = f"{v['source_acc']*100:.1f}" if "source_acc" in v else "-"
            lines.append(f"| {k} | {v['n_target_labels']} | {v['acc']*100:.1f} | {v['macro_f1']*100:.1f} | "
                         f"{v['ece']:.3f} | {sa} | {v.get('note','')} |")
        with open(os.path.join(self.out, "summary.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        self.log("\n".join(lines))
        try:
            self.plot()
        except Exception as e:  # plotting is optional
            self.log(f"(plot skipped: {e})")

    def plot(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        rows = [(k, v) for k, v in self.results.items() if not k.startswith("_") and not k.startswith("active_")]
        ax = axes[0]
        ax.barh([k for k, _ in rows][::-1], [v["acc"] * 100 for _, v in rows][::-1], color="#3b6ea5")
        ax.set_xlabel("target accuracy (%)")
        ax.set_title("Sim-to-real transfer")
        ax.set_xlim(0, 100)
        ax = axes[1]
        for strat in sorted({p["strategy"] for p in self.label_curve}):
            pts = [p for p in self.label_curve if p["strategy"] == strat]
            ax.plot([p["n_labels"] for p in pts], [p["acc"] * 100 for p in pts], marker="o", label=f"UDA + {strat} AL")
        for k, v in self.results.items():
            if k.startswith(("target_fewshot", "source_finetune")):
                ax.scatter([v["n_target_labels"]], [v["acc"] * 100], marker="x", s=60, label=k)
        if "target_oracle" in self.results:
            ax.axhline(self.results["target_oracle"]["acc"] * 100, ls="--", c="gray", label="target oracle")
        ax.set_xlabel("# manually labelled real images")
        ax.set_ylabel("target accuracy (%)")
        ax.set_title("Label efficiency")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(self.out, "results.png"), dpi=130)
        plt.close(fig)
