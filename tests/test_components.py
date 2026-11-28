import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim2real import adaptation as A  # noqa: E402
from sim2real.active import kcenter_greedy  # noqa: E402
from sim2real.data import transforms as T  # noqa: E402
from sim2real.data.synthetic import CLASSES, render_scene  # noqa: E402
from sim2real.models import DomainDiscriminator, Sim2RealNet, grad_reverse  # noqa: E402


def test_render_all_classes_both_styles():
    rng = np.random.default_rng(0)
    for style in ("sim", "real"):
        for c in CLASSES:
            img = render_scene(c, rng, 64, style)
            assert img.size == (64, 64) and img.mode == "RGB"


def test_augmentations_shape_and_range():
    x = torch.rand(6, 3, 32, 32)
    for fn in (T.weak, T.strong, lambda z: T.domain_randomize(z, 1.0)):
        y = fn(x)
        assert y.shape == x.shape
        assert y.min() >= 0 and y.max() <= 1


def test_fda_identity_when_same_image_and_beta_zero():
    x = torch.rand(4, 3, 32, 32)
    assert torch.allclose(A.fda_transfer(x, x, 0.05), x, atol=1e-4)
    assert torch.equal(A.fda_transfer(x, torch.rand(4, 3, 32, 32), 0.0), x)


def test_fda_moves_low_frequency_stats_towards_target():
    src = torch.rand(8, 3, 32, 32) * 0.3
    trg = torch.rand(8, 3, 32, 32) * 0.3 + 0.6
    out = A.fda_transfer(src, trg, 0.05)
    assert abs(out.mean() - trg.mean()) < abs(src.mean() - trg.mean())


def test_alignment_losses():
    a = torch.randn(64, 16)
    assert A.coral_loss(a, a).item() < 1e-6
    assert A.mmd_loss(a, a + 3).item() > A.mmd_loss(a, a + 0.01).item()


def test_grad_reverse():
    x = torch.ones(3, requires_grad=True)
    grad_reverse(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.5))


def test_model_and_cdan_discriminator():
    net = Sim2RealNet(5, "small_resnet", bottleneck_dim=32)
    logits, f = net(torch.rand(4, 3, 32, 32), return_feats=True)
    assert logits.shape == (4, 5) and f.shape == (4, 32)
    d = DomainDiscriminator(32, hidden=16, num_classes=5)
    assert d(f, 1.0, logits.softmax(1)).shape == (4,)


def test_kcenter_picks_far_points():
    feats = torch.tensor([[0.0, 0.0], [0.1, 0.0], [10.0, 0.0], [0.0, 10.0]])
    picked = kcenter_greedy(feats, feats[:1], 2)
    assert set(picked) == {2, 3}


def test_pseudo_label_mask():
    probs = torch.tensor([[0.95, 0.05], [0.6, 0.4]])
    loss, rate, pl, mask = A.pseudo_label_loss(torch.zeros(2, 2), probs, 0.9)
    assert rate == 0.5 and pl.tolist() == [0, 0]


def test_render_both_taxonomies():
    from sim2real.data.synthetic import TAXONOMIES
    rng = np.random.default_rng(1)
    for tax in TAXONOMIES:
        for c in CLASSES:
            assert render_scene(c, rng, 48, "sim", taxonomy=tax).size == (48, 48)


def test_gradcam_shapes_and_range():
    from sim2real.explain import GradCAM, center_mass_ratio
    net = Sim2RealNet(5, "small_resnet", bottleneck_dim=16)
    gc = GradCAM(net)
    cam, probs = gc(torch.rand(3, 3, 32, 32))
    gc.remove()
    assert cam.shape == (3, 32, 32) and probs.shape == (3, 5)
    assert cam.min() >= 0 and cam.max() <= 1 + 1e-6
    r = center_mass_ratio(torch.ones(2, 10, 10))
    assert torch.allclose(r, torch.full((2,), 0.36), atol=1e-6)


def test_mobilenet_backbone_and_gradcam():
    from sim2real.explain import GradCAM
    net = Sim2RealNet(5, "mobilenet_v3_small", pretrained=False, bottleneck_dim=16)
    logits, f = net.train()(torch.rand(4, 3, 64, 64), return_feats=True)
    assert logits.shape == (4, 5) and f.shape == (4, 16)
    gc = GradCAM(net)
    cam, _ = gc(torch.rand(2, 3, 64, 64))
    gc.remove()
    assert cam.shape == (2, 64, 64)


def test_real_data_prepare_and_lite(tmp_path):
    import csv as _csv
    from PIL import Image
    from sim2real.data import real
    root = tmp_path / "gos"
    (root / "images").mkdir(parents=True)
    with open(root / "train.csv", "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["image", "category"])
        for i in range(40):
            name = f"{i}.jpg"
            Image.new("RGB", (8, 8)).save(root / "images" / name)
            w.writerow([name, i % 5 + 1])
    assert real.find_root(str(tmp_path)) == str(root)
    c = real.prepare(str(root), str(tmp_path / "real"))
    assert sum(v["pool"] + v["test"] for v in c.values()) == 40
    lite = real.make_lite(str(tmp_path / "real"), str(tmp_path / "lite"), 3, 1)
    assert all(v == {"pool": 3, "test": 1} for v in lite.values())
    assert real.counts(str(tmp_path / "lite"))["test"]["cargo"] == 1
