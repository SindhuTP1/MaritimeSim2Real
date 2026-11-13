"""Domain-adaptation building blocks.

* Fourier Domain Adaptation (Yang & Soatto, CVPR 2020) - training-free style transfer
  that swaps the low-frequency amplitude spectrum of synthetic images with that of
  real (unlabelled) images.
* Deep CORAL (Sun & Saenko, 2016) and multi-kernel MMD (Long et al., 2015) feature alignment.
* DANN adversarial alignment (in models.py) with the standard lambda schedule.
* AdaBN (Li et al., 2016) - re-estimate BatchNorm statistics on target data.
* Mean-teacher / FixMatch self-training with confidence-thresholded pseudo-labels
  and distribution alignment (Sohn et al. 2020; Berthelot et al. 2020).
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data.transforms import to_float


# -------------------------------------------------------------- Fourier DA
def fda_transfer(src: torch.Tensor, trg: torch.Tensor, beta: float) -> torch.Tensor:
    """Replace the centre (low-frequency) amplitude of ``src`` by that of ``trg``.
    Both in [0,1], (B,C,H,W); ``trg`` is resampled to match the batch size."""
    if beta <= 0:
        return src
    if trg.size(0) != src.size(0):
        trg = trg[torch.randint(0, trg.size(0), (src.size(0),), device=trg.device)]
    fs = torch.fft.fftshift(torch.fft.fft2(src, dim=(-2, -1)), dim=(-2, -1))
    ft = torch.fft.fftshift(torch.fft.fft2(trg, dim=(-2, -1)), dim=(-2, -1))
    amp_s, pha_s, amp_t = fs.abs(), fs.angle(), ft.abs()
    h, w = src.shape[-2:]
    b = max(1, int(math.floor(min(h, w) * beta)))
    ch, cw = h // 2, w // 2
    amp_s = amp_s.clone()
    amp_s[..., ch - b:ch + b + 1, cw - b:cw + b + 1] = amp_t[..., ch - b:ch + b + 1, cw - b:cw + b + 1]
    out = torch.fft.ifft2(torch.fft.ifftshift(torch.polar(amp_s, pha_s), dim=(-2, -1)), dim=(-2, -1)).real
    return out.clamp(0, 1)


# ----------------------------------------------------- statistical alignment
def coral_loss(fs: torch.Tensor, ft: torch.Tensor) -> torch.Tensor:
    d = fs.size(1)

    def cov(f):
        f = f - f.mean(0, keepdim=True)
        return f.t() @ f / max(f.size(0) - 1, 1)

    return ((cov(fs) - cov(ft)) ** 2).sum() / (4 * d * d)


def mmd_loss(fs: torch.Tensor, ft: torch.Tensor, kernels: int = 5, mul: float = 2.0) -> torch.Tensor:
    n = fs.size(0)
    x = torch.cat([fs, ft])
    d2 = torch.cdist(x, x).pow(2)
    bw = d2.detach().sum() / (x.size(0) ** 2 - x.size(0))
    bw = bw / (mul ** (kernels // 2))
    k = sum(torch.exp(-d2 / (bw * mul ** i)) for i in range(kernels))
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


def entropy(logits: torch.Tensor) -> torch.Tensor:
    p = logits.softmax(1)
    return -(p * p.clamp_min(1e-8).log()).sum(1)


def dann_lambda(progress: float, gamma: float = 10.0) -> float:
    return 2.0 / (1.0 + math.exp(-gamma * progress)) - 1.0


# ------------------------------------------------------------------- AdaBN
@torch.no_grad()
def adabn(model: nn.Module, loader, device, max_batches: int = 200) -> None:
    """Recompute BatchNorm running statistics on target images (cumulative average)."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    was_training = model.training
    model.train()
    for i, (x, *_rest) in enumerate(loader):
        if i >= max_batches:
            break
        model(to_float(x.to(device)))
    for m, mom in zip(bns, saved):
        m.momentum = mom
    model.train(was_training)


# ------------------------------------------------------------ mean teacher
class EMATeacher:
    """EMA copy of the student. BatchNorm statistics of the teacher are estimated
    on *target* batches only (forward in train mode, no grad), so pseudo-labels are
    produced with target-specific normalisation."""

    def __init__(self, student: nn.Module, decay: float = 0.999):
        self.model = copy.deepcopy(student)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, student: nn.Module):
        for pt, ps in zip(self.model.parameters(), student.parameters()):
            pt.mul_(self.decay).add_(ps.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, update_bn: bool = True) -> torch.Tensor:
        self.model.train(update_bn)
        # disable dropout while keeping BN in batch-stat mode
        for m in self.model.modules():
            if isinstance(m, nn.Dropout):
                m.eval()
        out = self.model(x).softmax(1)
        self.model.eval()
        return out


class DistributionAlignment:
    """Rescale pseudo-label distributions so their running mean matches a prior
    (uniform, or class frequencies estimated from the few labelled target samples)."""

    def __init__(self, num_classes: int, momentum: float = 0.99):
        self.prior = torch.full((num_classes,), 1.0 / num_classes)
        self.running = torch.full((num_classes,), 1.0 / num_classes)
        self.m = momentum

    def __call__(self, probs: torch.Tensor) -> torch.Tensor:
        self.running = self.running.to(probs.device)
        self.prior = self.prior.to(probs.device)
        self.running = self.m * self.running + (1 - self.m) * probs.mean(0).detach()
        p = probs * (self.prior / self.running.clamp_min(1e-6))
        return p / p.sum(1, keepdim=True)


def pseudo_label_loss(student_logits: torch.Tensor, teacher_probs: torch.Tensor, threshold: float):
    conf, pl = teacher_probs.max(1)
    mask = (conf >= threshold).float()
    loss = (F.cross_entropy(student_logits, pl, reduction="none") * mask).mean()
    return loss, mask.mean().item(), pl, mask
