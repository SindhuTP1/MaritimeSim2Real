"""Unified training loop. One call to ``Trainer.fit(stage_cfg, ...)`` runs a stage whose
loss is a weighted sum of the enabled terms:

    L = w_src  * CE(source, smoothed)                 supervised synthetic data
      + w_lab  * CE(labelled target)                  (few) actively-queried real labels
      + w_dann * BCE(D(GRL(f)))                       adversarial alignment (DANN / CDAN)
      + w_coral* CORAL(f_s, f_t) + w_mmd * MMD(f_s, f_t)
      + w_ent  * H(p_t)                               entropy minimisation
      + w_st   * CE(student(strong(x_t)), teacher(weak(x_t)) > tau)   mean-teacher self-training

Source images are optionally re-styled with FDA (target amplitude spectrum) and
domain-randomised before augmentation.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Dict, Optional

import torch
import torch.nn.functional as F

from . import adaptation as A
from .data import transforms as T
from .data.datasets import forever, make_loader
from .models import DomainDiscriminator

STAGE_DEFAULTS = dict(
    steps=1000, lr=1e-3, weight_decay=5e-4, backbone_lr_mult=1.0, batch_size=32, label_smoothing=0.1,
    src_w=1.0, lab_w=1.0, dr_strength=0.0, fda_beta=0.0, fda_prob=0.5,
    dann_w=0.0, cdan=False, coral_w=0.0, mmd_w=0.0, ent_w=0.0,
    self_train_w=0.0, threshold=0.9, ema_decay=0.99, dist_align=True, warmup_frac=0.05,
)


class Trainer:
    def __init__(self, model, num_classes: int, device, log: Callable[[str], None] = print):
        self.model = model.to(device)
        self.nc, self.device, self.log = num_classes, device, log
        self.disc: Optional[DomainDiscriminator] = None
        self.teacher: Optional[A.EMATeacher] = None

    # model used for inference on the target domain
    def target_model(self):
        return self.teacher.model if self.teacher is not None else self.model

    def fit(self, stage: Dict, src_ds, tgt_ds=None, lab_ds=None, name: str = "stage") -> Dict:
        c = {**STAGE_DEFAULTS, **(stage or {})}
        dev = self.device
        uses_target = tgt_ds is not None and (c["fda_beta"] > 0 or c["dann_w"] > 0 or c["coral_w"] > 0
                                               or c["mmd_w"] > 0 or c["ent_w"] > 0 or c["self_train_w"] > 0)
        bs = c["batch_size"]
        src_it = forever(make_loader(src_ds, bs, True, drop_last=True))
        tgt_it = forever(make_loader(tgt_ds, bs, True, drop_last=True)) if uses_target else None
        use_lab = lab_ds is not None and len(lab_ds) > 0 and c["lab_w"] > 0
        lab_it = forever(make_loader(lab_ds, min(bs, len(lab_ds)), True)) if use_lab else None

        params = self.model.param_groups(c["lr"], c["backbone_lr_mult"])
        if c["dann_w"] > 0 and uses_target:
            if self.disc is None or self.disc.conditional != bool(c["cdan"]):
                self.disc = DomainDiscriminator(self.model.feat_dim, num_classes=self.nc if c["cdan"] else 0).to(dev)
            params.append({"params": self.disc.parameters(), "lr": c["lr"]})
        opt = torch.optim.AdamW(params, weight_decay=c["weight_decay"])
        base_lrs = [g["lr"] for g in opt.param_groups]
        steps, warm = int(c["steps"]), max(1, int(c["steps"] * c["warmup_frac"]))

        if c["self_train_w"] > 0 and uses_target:
            if self.teacher is None:
                self.teacher = A.EMATeacher(self.model, c["ema_decay"])
            self.teacher.decay = c["ema_decay"]
        dist_align = A.DistributionAlignment(self.nc) if c["dist_align"] else None

        self.model.train()
        hist, agg, t0 = [], {}, time.time()
        for step in range(steps):
            progress = step / max(steps - 1, 1)
            lr_scale = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(steps - warm, 1)))
            for g, lr in zip(opt.param_groups, base_lrs):
                g["lr"] = lr * lr_scale

            xs, ys, _ = next(src_it)
            xs, ys = T.to_float(xs.to(dev)), ys.to(dev)
            xt = yt = None
            if tgt_it is not None:
                xt, yt, _ = next(tgt_it)
                xt, yt = T.to_float(xt.to(dev)), yt.to(dev)

            # ---- source appearance: FDA style transfer + domain randomisation
            if c["fda_beta"] > 0 and xt is not None and torch.rand(1).item() < c["fda_prob"]:
                xs = A.fda_transfer(xs, xt, beta=float(torch.empty(1).uniform_(0.0, c["fda_beta"])))
            if c["dr_strength"] > 0:
                xs = T.domain_randomize(xs, c["dr_strength"])
            xs = T.weak(xs)

            parts, n_s = [xs], xs.size(0)
            n_l = 0
            if lab_it is not None:
                xl, yl, _ = next(lab_it)
                xl, yl = T.weak(T.to_float(xl.to(dev))), yl.to(dev)
                parts.append(xl)
                n_l = xl.size(0)
            if xt is not None:
                xt_in = T.strong(xt) if c["self_train_w"] > 0 else T.weak(xt)
                parts.append(xt_in)

            logits, feats = self.model(torch.cat(parts), return_feats=True)
            ls, fs = logits[:n_s], feats[:n_s]
            loss = c["src_w"] * F.cross_entropy(ls, ys, label_smoothing=c["label_smoothing"])
            logs = {"src": loss.item()}
            if n_l:
                l_lab = F.cross_entropy(logits[n_s:n_s + n_l], yl)
                loss = loss + c["lab_w"] * l_lab
                logs["lab"] = l_lab.item()
            if xt is not None:
                lt, ft = logits[n_s + n_l:], feats[n_s + n_l:]
                if c["dann_w"] > 0:
                    lam = A.dann_lambda(progress)
                    f_all = torch.cat([fs, ft])
                    p_all = torch.cat([ls, lt]).softmax(1) if c["cdan"] else None
                    d_out = self.disc(f_all, lam, p_all)
                    d_lab = torch.cat([torch.ones(fs.size(0)), torch.zeros(ft.size(0))]).to(dev)
                    l_d = F.binary_cross_entropy_with_logits(d_out, d_lab)
                    loss = loss + c["dann_w"] * l_d
                    logs["dann"] = l_d.item()
                    logs["d_acc"] = ((d_out > 0).float() == d_lab).float().mean().item()
                if c["coral_w"] > 0:
                    l_c = A.coral_loss(fs, ft)
                    loss = loss + c["coral_w"] * l_c
                    logs["coral"] = l_c.item()
                if c["mmd_w"] > 0:
                    l_m = A.mmd_loss(fs, ft)
                    loss = loss + c["mmd_w"] * l_m
                    logs["mmd"] = l_m.item()
                if c["ent_w"] > 0:
                    l_e = A.entropy(lt).mean()
                    loss = loss + c["ent_w"] * l_e
                    logs["ent"] = l_e.item()
                if self.teacher is not None and c["self_train_w"] > 0:
                    pt = self.teacher.predict(T.weak(xt))
                    if dist_align is not None:
                        pt = dist_align(pt)
                    l_st, mask_rate, pl, mask = A.pseudo_label_loss(lt, pt, c["threshold"])
                    loss = loss + c["self_train_w"] * l_st
                    logs["st"] = l_st.item()
                    logs["mask"] = mask_rate
                    # diagnostic only: pseudo-label precision (target labels are NEVER used in the loss)
                    if (yt >= 0).all() and mask.sum() > 0:
                        logs["pl_acc"] = ((pl == yt).float() * mask).sum().item() / mask.sum().item()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if self.teacher is not None and c["self_train_w"] > 0:
                self.teacher.update(self.model)

            for k, v in logs.items():
                agg.setdefault(k, []).append(v)
            if (step + 1) % max(1, steps // 10) == 0 or step == steps - 1:
                msg = " ".join(f"{k}={sum(v)/len(v):.3f}" for k, v in agg.items())
                self.log(f"  [{name}] {step+1:5d}/{steps}  {msg}  ({time.time()-t0:.0f}s)")
                hist.append({"step": step + 1, **{k: sum(v) / len(v) for k, v in agg.items()}})
                agg = {}
        self.model.eval()
        return {"history": hist, "seconds": time.time() - t0}

    def state_dict(self):
        return {"model": self.model.state_dict(),
                "teacher": self.teacher.model.state_dict() if self.teacher else None,
                "disc": self.disc.state_dict() if self.disc else None,
                "disc_conditional": self.disc.conditional if self.disc else None}

    def load_state_dict(self, sd):
        self.model.load_state_dict(sd["model"])
        if sd.get("teacher") is not None:
            self.teacher = A.EMATeacher(self.model)
            self.teacher.model.load_state_dict(sd["teacher"])
        if sd.get("disc") is not None:
            self.disc = DomainDiscriminator(self.model.feat_dim,
                                            num_classes=self.nc if sd["disc_conditional"] else 0).to(self.device)
            self.disc.load_state_dict(sd["disc"])
