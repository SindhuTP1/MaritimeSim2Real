"""Networks: backbone + bottleneck + classifier, and an adversarial domain discriminator."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ------------------------------------------------------------------ backbones
class _Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
                   if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sc(x))


class SmallResNet(nn.Module):
    """ResNet-10-ish for 64-128 px inputs; trains from scratch on CPU in minutes."""

    def __init__(self, widths=(32, 64, 128, 256)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU())
        layers, cin = [], widths[0]
        for i, w in enumerate(widths):
            layers += [_Block(cin, w, 1 if i == 0 else 2), _Block(w, w, 1)]
            cin = w
        self.layers = nn.Sequential(*layers)
        self.out_dim = widths[-1]

    def forward(self, x):
        return F.adaptive_avg_pool2d(self.layers(self.stem(x)), 1).flatten(1)


def build_backbone(name: str, pretrained: bool):
    if name == "small_resnet":
        return SmallResNet()
    if name in ("resnet18", "resnet34", "resnet50"):
        import torchvision  # optional dependency
        weights = "DEFAULT" if pretrained else None
        net = getattr(torchvision.models, name)(weights=weights)
        dim = net.fc.in_features
        net.fc = nn.Identity()
        net.out_dim = dim
        return net
    if name in ("mobilenet_v3_small", "mobilenet_v3_large"):  # light backbones: practical on a CPU
        import torchvision
        net = getattr(torchvision.models, name)(weights="DEFAULT" if pretrained else None)
        net.out_dim = net.classifier[0].in_features
        net.classifier = nn.Identity()
        return net
    raise ValueError(f"unknown backbone {name}")


# --------------------------------------------------------------------- models
class Sim2RealNet(nn.Module):
    def __init__(self, num_classes: int, backbone: str = "small_resnet", pretrained: bool = False,
                 bottleneck_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.backbone = build_backbone(backbone, pretrained)
        self.bottleneck = nn.Sequential(nn.Linear(self.backbone.out_dim, bottleneck_dim),
                                        nn.BatchNorm1d(bottleneck_dim), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(bottleneck_dim, num_classes)
        self.feat_dim = bottleneck_dim

    def forward(self, x, return_feats: bool = False):
        f = self.bottleneck(self.backbone((x - self.mean) / self.std))
        logits = self.head(f)
        return (logits, f) if return_feats else logits

    def param_groups(self, lr: float, backbone_lr_mult: float):
        return [{"params": self.backbone.parameters(), "lr": lr * backbone_lr_mult},
                {"params": list(self.bottleneck.parameters()) + list(self.head.parameters()), "lr": lr}]


class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lambd * g, None


def grad_reverse(x, lambd: float = 1.0):
    return _GradReverse.apply(x, lambd)


class DomainDiscriminator(nn.Module):
    """DANN discriminator (Ganin & Lempitsky, 2015) with a gradient-reversal layer.
    If ``num_classes`` > 0 it becomes conditional (CDAN-style multilinear map)."""

    def __init__(self, in_dim: int, hidden: int = 512, num_classes: int = 0):
        super().__init__()
        self.conditional = num_classes > 0
        d = in_dim * num_classes if self.conditional else in_dim
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, 1))

    def forward(self, f, lambd: float, probs=None):
        if self.conditional:
            f = torch.bmm(probs.detach().unsqueeze(2), f.unsqueeze(1)).flatten(1)
        return self.net(grad_reverse(f, lambd)).squeeze(1)
