"""Grad-CAM (Selvaraju et al., ICCV 2017) for Sim2RealNet.

Highlights the image regions that drive the predicted class score, using the last
convolutional stage of the backbone. Used to check whether the model looks at the vessel
or at domain-specific context (sky, sea texture, borders) before and after adaptation.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def last_conv_stage(model) -> nn.Module:
    bb = model.backbone
    if hasattr(bb, "layer4"):  # torchvision ResNets
        return bb.layer4
    if hasattr(bb, "layers"):  # SmallResNet
        return bb.layers[-1]
    if hasattr(bb, "features"):  # torchvision MobileNetV3
        return bb.features[-1]
    raise ValueError("unsupported backbone for Grad-CAM")


class GradCAM:
    def __init__(self, model):
        self.model = model.eval()
        self._act = None
        self._handle = last_conv_stage(model).register_forward_hook(self._hook)

    def _hook(self, _m, _inp, out):
        self._act = out
        if out.requires_grad:
            out.retain_grad()

    def remove(self):
        self._handle.remove()

    def __call__(self, x: torch.Tensor, target: torch.Tensor | None = None):
        """x: float (B,3,H,W) in [0,1]. Returns (cams (B,H,W) in [0,1], probs (B,C))."""
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            cls = logits.argmax(1) if target is None else target
            logits.gather(1, cls[:, None]).sum().backward()
        act, grad = self._act.detach(), self._act.grad.detach()
        w = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        lo = cam.flatten(1).min(1).values[:, None, None]
        hi = cam.flatten(1).max(1).values[:, None, None]
        cam = (cam - lo) / (hi - lo).clamp_min(1e-8)
        return cam, logits.detach().softmax(1)


def center_mass_ratio(cam: torch.Tensor, frac: float = 0.6) -> torch.Tensor:
    """Fraction of CAM energy inside the central ``frac`` x ``frac`` window (vessels are usually
    centred in Game-of-Ships crops). A crude, label-free proxy for 'attention on the object'."""
    h, w = cam.shape[-2:]
    mh, mw = int(h * (1 - frac) / 2), int(w * (1 - frac) / 2)
    inner = cam[:, mh:h - mh, mw:w - mw].flatten(1).sum(1)
    return inner / cam.flatten(1).sum(1).clamp_min(1e-8)
