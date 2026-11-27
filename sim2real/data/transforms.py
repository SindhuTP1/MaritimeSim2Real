"""Batched, device-side augmentations operating on float tensors in [0, 1], (B,C,H,W).

* ``weak``              - flip + translation (used for teacher / pseudo-label views)
* ``strong``            - RandAugment-style photometric + cutout (student view, FixMatch)
* ``domain_randomize``  - aggressive appearance randomisation of *synthetic* images
                          (colour casts, fog/haze, blur, noise, contrast, JPEG-like blocking)
                          so the network cannot rely on simulator-specific cues.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def to_float(x: torch.Tensor) -> torch.Tensor:
    return x.float().div_(255.0) if x.dtype == torch.uint8 else x


def _rand(b, lo, hi, device):
    return torch.empty(b, 1, 1, 1, device=device).uniform_(lo, hi)


def _mask(b, p, device):
    return (torch.rand(b, 1, 1, 1, device=device) < p).float()


def hflip(x: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    m = _mask(x.size(0), p, x.device)
    return m * x.flip(-1) + (1 - m) * x


def translate(x: torch.Tensor, frac: float = 0.125) -> torch.Tensor:
    b, _, h, w = x.shape
    pad = int(round(h * frac))
    if pad == 0:
        return x
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    # per-sample random crop via affine grid (fully vectorised)
    tx = (torch.randint(0, 2 * pad + 1, (b,), device=x.device).float() - pad) / (w + 2 * pad) * 2
    ty = (torch.randint(0, 2 * pad + 1, (b,), device=x.device).float() - pad) / (h + 2 * pad) * 2
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0] = w / (w + 2 * pad)
    theta[:, 1, 1] = h / (h + 2 * pad)
    theta[:, 0, 2], theta[:, 1, 2] = tx, ty
    grid = F.affine_grid(theta, (b, x.size(1), h, w), align_corners=False)
    return F.grid_sample(xp, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand_as(x)


def color_jitter(x, b=0.4, c=0.4, s=0.4):
    n = x.size(0)
    x = x * _rand(n, 1 - b, 1 + b, x.device)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * _rand(n, 1 - c, 1 + c, x.device) + m
    g = gray(x)
    x = (x - g) * _rand(n, 1 - s, 1 + s, x.device) + g
    return x.clamp(0, 1)


def gaussian_blur(x, sigma_max=1.5, p=0.5):
    sigma = float(torch.empty(1).uniform_(0.1, sigma_max))
    k = max(3, int(2 * math.ceil(2 * sigma) + 1))
    r = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    g = torch.exp(-(r ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    c = x.size(1)
    xb = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
    xb = F.conv2d(F.pad(xb, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)
    m = _mask(x.size(0), p, x.device)
    return m * xb + (1 - m) * x


def noise(x, std_max=0.05, p=0.5):
    m = _mask(x.size(0), p, x.device)
    return (x + m * torch.randn_like(x) * _rand(x.size(0), 0, std_max, x.device)).clamp(0, 1)


def cutout(x, frac=0.4, p=0.7):
    b, _, h, w = x.shape
    s = int(h * frac)
    cy = torch.randint(0, h, (b,), device=x.device)[:, None, None]
    cx = torch.randint(0, w, (b,), device=x.device)[:, None, None]
    yy = torch.arange(h, device=x.device)[None, :, None]
    xx = torch.arange(w, device=x.device)[None, None, :]
    box = ((yy - cy).abs() <= s // 2) & ((xx - cx).abs() <= s // 2)
    box = box & (torch.rand(b, 1, 1, device=x.device) < p)
    return x.masked_fill(box[:, None], 0.5)


def posterize(x, p=0.3):
    bits = int(torch.randint(3, 6, (1,)))
    q = 2 ** bits - 1
    m = _mask(x.size(0), p, x.device)
    return m * torch.round(x * q) / q + (1 - m) * x


def weak(x: torch.Tensor) -> torch.Tensor:
    return translate(hflip(x), 0.1)


def strong(x: torch.Tensor) -> torch.Tensor:
    x = weak(x)
    x = color_jitter(x, 0.4, 0.4, 0.5)
    m = _mask(x.size(0), 0.2, x.device)
    x = m * gray(x) + (1 - m) * x
    x = gaussian_blur(x, 1.5, 0.5)
    x = posterize(x, 0.3)
    x = noise(x, 0.05, 0.5)
    return cutout(x, 0.35, 0.7)


def domain_randomize(x: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """Appearance randomisation for synthetic renders (Tobin et al. 2017 style, image-space)."""
    if strength <= 0:
        return x
    b, d = x.size(0), x.device
    s = strength
    x = x * torch.empty(b, 3, 1, 1, device=d).uniform_(1 - 0.25 * s, 1 + 0.25 * s)          # colour cast
    x = color_jitter(x.clamp(0, 1), 0.3 * s, 0.5 * s, 0.6 * s)
    fog_c = torch.rand(b, 3, 1, 1, device=d) * 0.4 + 0.5                                     # fog / haze
    fog = _rand(b, 0, 0.5 * s, d) * _mask(b, 0.6, d)
    x = x * (1 - fog) + fog_c * fog
    x = x.clamp(1e-4, 1) ** _rand(b, 1 - 0.3 * s, 1 + 0.3 * s, d)                          # gamma
    x = gaussian_blur(x, 0.5 + 1.5 * s, 0.7)
    if torch.rand(1).item() < 0.4:                                                           # low-res sensor
        h = x.size(-1)
        f = float(torch.empty(1).uniform_(0.35, 0.8))
        x = F.interpolate(F.interpolate(x, scale_factor=f, mode="bilinear", align_corners=False),
                          size=(h, h), mode="bilinear", align_corners=False)
    return noise(x, 0.06 * s, 0.7)
