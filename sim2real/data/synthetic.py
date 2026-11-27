"""Procedural maritime scene renderer.

Two rendering styles are provided:

* ``sim``  - the *source* domain: clean, flat-shaded, game-engine-like scenes
  (gradient sky, sinusoidal waves, untextured hulls).
* ``real`` - a *real-proxy* target domain used to exercise the pipeline when no
  real imagery is available: overcast palettes, cloud/sea textures, coastline
  clutter, haze, reflections, hull weathering, camera tilt, blur, sensor noise,
  colour casts and JPEG compression.

The ``real`` style is NOT a substitute for real naval imagery; it only creates a
measurable domain gap so every adaptation method can be tested end-to-end.
Point the config at a real dataset (see README) for actual experiments.

Classes follow the "Game of Ships" taxonomy so the synthetic source can be
paired directly with that public real-world dataset.
"""
from __future__ import annotations

import io
import os
from typing import Callable, Dict

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CLASSES = ("cargo", "carrier", "cruise", "military", "tanker")


# --------------------------------------------------------------------------- utils
def _c(rgb, a: float = 1.0):
    """float RGB [0,1] -> RGBA int tuple for PIL."""
    r, g, b = (int(np.clip(v, 0, 1) * 255) for v in rgb)
    return (r, g, b, int(a * 255))


def _lerp(a, b, t):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return a + (b - a) * t


def _jit(rng, rgb, amt=0.06):
    return np.clip(np.asarray(rgb, np.float32) + rng.uniform(-amt, amt, 3), 0, 1)


def smooth_noise(rng, h: int, w: int, octaves: int = 4, base=(3, 3)) -> np.ndarray:
    """Fractal value noise in [0,1], shape (h, w). ``base`` = (rows, cols) of the
    coarsest grid; anisotropic bases give stretched textures (e.g. sea swell)."""
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        ry, rx = max(2, base[0] * 2 ** o), max(2, base[1] * 2 ** o)
        small = (rng.random((ry, rx)) * 255).astype(np.uint8)
        layer = np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC), np.float32) / 255.0
        out += amp * layer
        total += amp
        amp *= 0.5
    return out / total


class _Pen:
    """Maps ship-local coordinates (x along hull in [0,1] stern->bow, y height in
    hull-length units above the waterline) to image pixels."""

    def __init__(self, draw: ImageDraw.ImageDraw, x0: float, wl: float, L: float, right: bool, ys: float):
        self.d, self.x0, self.wl, self.L, self.right, self.ys = draw, x0, wl, L, right, ys

    def pt(self, x, y):
        return (self.x0 + (x if self.right else 1.0 - x) * self.L, self.wl - y * self.L * self.ys)

    def poly(self, pts, col):
        self.d.polygon([self.pt(*p) for p in pts], fill=col)

    def rect(self, x1, y1, x2, y2, col):
        self.poly([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], col)

    def line(self, pts, col, w=1.0):
        self.d.line([self.pt(*p) for p in pts], fill=col, width=max(1, int(round(w))))


# ------------------------------------------------------------------- ship classes
WHITE = (0.93, 0.93, 0.92)
DARK = (0.12, 0.13, 0.15)


def _superstructure(p, rng, x, deck, w, h, funnel=True):
    p.rect(x, deck, x + w, deck + h, _c(_jit(rng, WHITE, 0.05)))
    p.rect(x + 0.004, deck + h * 0.72, x + w - 0.004, deck + h * 0.84, _c(DARK))
    if funnel:
        fc = _jit(rng, [(0.7, 0.15, 0.1), (0.15, 0.2, 0.5), (0.85, 0.7, 0.1), DARK][rng.integers(4)])
        p.rect(x + w * 0.3, deck + h, x + w * 0.62, deck + h + 0.035, _c(fc))


def _cargo(p, rng, lw):
    hull = _jit(rng, [(0.1, 0.15, 0.35), DARK, (0.55, 0.12, 0.1), (0.1, 0.3, 0.2)][rng.integers(4)])
    fb = rng.uniform(0.05, 0.07)
    p.poly([(0, 0), (0.95, 0), (1.0, fb * 1.25), (0, fb)], _c(hull))
    sx, sw = rng.uniform(0.03, 0.08), rng.uniform(0.07, 0.1)
    _superstructure(p, rng, sx, fb, sw, rng.uniform(0.12, 0.17))
    box_cols = [(0.75, 0.2, 0.15), (0.2, 0.35, 0.65), (0.85, 0.55, 0.15), (0.2, 0.55, 0.3),
                (0.6, 0.6, 0.62), (0.45, 0.25, 0.15), (0.9, 0.85, 0.75)]
    x, bw, bh = sx + sw + 0.02, rng.uniform(0.035, 0.05), 0.024
    max_tiers = rng.integers(2, 6)
    while x + bw < 0.92:
        for k in range(rng.integers(1, max_tiers + 1)):
            col = _jit(rng, box_cols[rng.integers(len(box_cols))], 0.05)
            p.rect(x, fb + k * bh, x + bw - 0.004, fb + (k + 1) * bh - 0.003, _c(col))
        x += bw


def _tanker(p, rng, lw):
    hull = _jit(rng, [DARK, (0.45, 0.1, 0.1), (0.12, 0.18, 0.3)][rng.integers(3)])
    fb = rng.uniform(0.045, 0.065)
    p.poly([(0, 0), (0.96, 0), (1.0, fb), (0, fb)], _c(hull))
    p.poly([(0, 0), (0.96, 0), (0.97, fb * 0.3), (0, fb * 0.3)], _c(_jit(rng, (0.6, 0.12, 0.1))))
    deck_c = _c(_jit(rng, [(0.55, 0.2, 0.15), (0.35, 0.45, 0.35), (0.5, 0.5, 0.5)][rng.integers(3)]))
    p.rect(0.0, fb, 0.98, fb + 0.006, deck_c)
    p.rect(0.18, fb + 0.006, 0.92, fb + 0.013, _c(_jit(rng, (0.75, 0.75, 0.7))))  # pipe rack
    for xm in np.linspace(0.3, 0.85, rng.integers(2, 5)):  # manifolds / cranes
        p.line([(xm, fb), (xm, fb + 0.04), (xm + 0.04, fb + 0.03)], _c(_jit(rng, (0.8, 0.7, 0.3))), lw)
    sx = rng.uniform(0.02, 0.06)
    _superstructure(p, rng, sx, fb, rng.uniform(0.08, 0.11), rng.uniform(0.11, 0.15))
    p.line([(0.94, fb), (0.94, fb + 0.06)], _c(DARK), lw)


def _military(p, rng, lw):
    g = rng.uniform(0.42, 0.62)
    grey = _jit(rng, (g, g + 0.02, g + 0.05), 0.03)
    dk = _c(grey * 0.75)
    deck = lambda x: 0.055 + 0.04 * max(0.0, (x - 0.6) / 0.4)  # noqa: E731  sheer towards the bow
    p.poly([(0.0, 0), (0.92, 0), (1.0, deck(1.0)), (0.6, deck(0.6)), (0.0, deck(0.0))], _c(grey))
    a, b = rng.uniform(0.28, 0.36), rng.uniform(0.56, 0.64)
    h1 = rng.uniform(0.06, 0.08)
    p.poly([(a, deck(a)), (b, deck(b)), (b - 0.03, deck(b) + h1), (a + 0.03, deck(a) + h1)], _c(grey))
    c, d = a + 0.06, b - 0.08
    top = deck(a) + h1
    p.poly([(c, top), (d, top), (d - 0.02, top + 0.05), (c + 0.02, top + 0.05)], _c(grey * 0.95))
    m = (c + d) / 2
    p.line([(m, top + 0.05), (m, top + 0.13)], dk, lw)
    p.line([(m - 0.03, top + 0.1), (m + 0.03, top + 0.1)], dk, lw)
    p.rect(0.1, deck(0.1), 0.27, deck(0.1) + rng.uniform(0.035, 0.05), _c(grey * 0.97))  # hangar
    t = rng.uniform(0.76, 0.82)
    p.rect(t, deck(t), t + 0.04, deck(t) + 0.022, _c(grey * 0.9))  # gun turret
    p.line([(t + 0.04, deck(t) + 0.014), (t + 0.11, deck(t) + 0.02)], dk, lw)
    if rng.random() < 0.6:  # VLS / missile boxes
        p.rect(0.66, deck(0.66), 0.72, deck(0.66) + 0.012, dk)


def _aircraft_carrier(p, rng, lw):
    g = rng.uniform(0.4, 0.6)
    grey = _jit(rng, (g, g + 0.02, g + 0.04), 0.03)
    fb = rng.uniform(0.06, 0.08)
    p.poly([(0.04, 0), (0.94, 0), (1.0, fb), (-0.01, fb)], _c(grey))
    p.rect(-0.02, fb, 1.01, fb + 0.016, _c(grey * 0.7))  # flight deck overhang
    dtop = fb + 0.016
    ix = rng.uniform(0.58, 0.68)
    p.rect(ix, dtop, ix + 0.1, dtop + 0.08, _c(grey * 1.05))
    p.rect(ix + 0.02, dtop + 0.08, ix + 0.08, dtop + 0.12, _c(grey))
    p.line([(ix + 0.05, dtop + 0.12), (ix + 0.05, dtop + 0.19)], _c(grey * 0.6), lw)
    for _ in range(rng.integers(2, 8)):  # parked aircraft
        x = rng.uniform(0.05, 0.9)
        if not (ix - 0.04 < x < ix + 0.12):
            p.rect(x, dtop, x + 0.025, dtop + 0.01, _c(grey * 0.55))


def _cruise(p, rng, lw):
    hull = _jit(rng, WHITE, 0.04)
    fb = rng.uniform(0.045, 0.06)
    p.poly([(0, 0), (0.95, 0), (1.0, fb + 0.02), (0, fb)], _c(hull))
    band = _jit(rng, [(0.1, 0.15, 0.4), DARK, (0.6, 0.1, 0.1)][rng.integers(3)])
    p.rect(0.0, 0.0, 0.95, fb * 0.35, _c(band))
    n, dh, y = rng.integers(3, 6), rng.uniform(0.022, 0.03), fb
    for k in range(n):
        x1, x2 = 0.03 + 0.025 * k, 0.9 - 0.05 * k
        p.poly([(x1, y), (x2, y), (x2 - 0.02, y + dh), (x1, y + dh)], _c(_jit(rng, WHITE, 0.03)))
        p.rect(x1 + 0.01, y + dh * 0.35, x2 - 0.03, y + dh * 0.65, _c(_jit(rng, (0.2, 0.3, 0.45), 0.05)))
        y += dh
    fx = rng.uniform(0.2, 0.35)
    fc = _jit(rng, [(0.75, 0.15, 0.1), (0.15, 0.25, 0.6), (0.9, 0.75, 0.15)][rng.integers(3)])
    p.poly([(fx, y), (fx + 0.06, y), (fx + 0.05, y + 0.05), (fx + 0.005, y + 0.05)], _c(fc))


def _car_carrier(p, rng, lw):
    """Pure car & truck carrier (PCTC / ro-ro): tall slab-sided box hull, no deck cargo,
    bridge at the forward end of the top deck - the 'Carrier' class of Game of Ships."""
    H = rng.uniform(0.17, 0.26)
    fb = H * rng.uniform(0.25, 0.45)
    lower = _jit(rng, [(0.1, 0.2, 0.45), (0.6, 0.1, 0.1), DARK, (0.1, 0.4, 0.25)][rng.integers(4)])
    upper = _jit(rng, [WHITE, (0.8, 0.8, 0.78), (0.85, 0.8, 0.65), (0.2, 0.35, 0.6), (0.3, 0.55, 0.4)][rng.integers(5)], 0.04)
    body = [(0.0, 0.0), (0.93, 0.0), (0.985, H * 0.35), (0.99, H), (0.015, H)]
    p.poly(body, _c(upper))
    p.poly([(0.0, 0.0), (0.93, 0.0), (0.97, fb), (0.005, fb)], _c(lower))
    for k in range(rng.integers(0, 4)):  # faint deck lines on the slab side
        y = fb + (H - fb) * (k + 1) / 5
        p.line([(0.03, y), (0.97, y)], _c(upper * 0.9), lw)
    if rng.random() < 0.6:  # company logo / livery block
        x = rng.uniform(0.2, 0.5)
        p.rect(x, fb + (H - fb) * 0.35, x + rng.uniform(0.15, 0.35), fb + (H - fb) * 0.6,
               _c(_jit(rng, [(0.7, 0.1, 0.15), (0.1, 0.2, 0.5), DARK][rng.integers(3)])))
    bx = rng.uniform(0.8, 0.88)
    p.rect(bx, H, bx + 0.1, H + 0.03, _c(_jit(rng, WHITE, 0.03)))  # bridge forward
    p.rect(bx + 0.005, H + 0.017, bx + 0.095, H + 0.025, _c(DARK))
    fx = rng.uniform(0.06, 0.15)
    p.rect(fx, H, fx + 0.04, H + 0.035, _c(_jit(rng, [(0.7, 0.15, 0.1), DARK, (0.15, 0.25, 0.55)][rng.integers(3)])))
    p.rect(0.0, fb * 0.3, 0.02, H * 0.7, _c(upper * 0.6))  # stern ramp


def _naval(p, rng, lw):
    """'Military' in Game of Ships covers surface combatants AND aircraft carriers."""
    (_military if rng.random() < 0.65 else _aircraft_carrier)(p, rng, lw)


# Class -> drawing function. "gos" matches the Game of Ships label semantics (default);
# "v1" is the original taxonomy (carrier = aircraft carrier), kept for the ablation.
TAXONOMIES: Dict[str, Dict[str, Callable]] = {
    "gos": {"cargo": _cargo, "carrier": _car_carrier, "cruise": _cruise, "military": _naval, "tanker": _tanker},
    "v1": {"cargo": _cargo, "carrier": _aircraft_carrier, "cruise": _cruise, "military": _military, "tanker": _tanker},
}
SHIP_DRAWERS = TAXONOMIES["gos"]


# ----------------------------------------------------------------------- scenes
def _background(rng, S: int, style: str):
    horizon = int(S * rng.uniform(0.3, 0.55))
    y = np.arange(S, dtype=np.float32)[:, None, None]
    if style == "sim":
        sky_top = _jit(rng, (0.3, 0.55, 0.92), 0.08)
        sky_bot = _jit(rng, (0.75, 0.87, 1.0), 0.06)
        sea_top = _jit(rng, (0.1, 0.38, 0.65), 0.08)
        sea_bot = _jit(rng, (0.02, 0.18, 0.4), 0.06)
    else:  # overcast / dusk / hazy palettes
        k = rng.integers(3)
        base_sky = [(0.62, 0.65, 0.68), (0.78, 0.68, 0.6), (0.55, 0.62, 0.72)][k]
        sky_top = _jit(rng, np.asarray(base_sky) * 0.85, 0.06)
        sky_bot = _jit(rng, np.asarray(base_sky) * 1.1, 0.06)
        sea_top = _jit(rng, [(0.35, 0.4, 0.42), (0.4, 0.38, 0.38), (0.25, 0.33, 0.38)][k], 0.05)
        sea_bot = _jit(rng, np.asarray(sea_top) * 0.6, 0.04)
    t_sky = np.clip(y / max(horizon, 1), 0, 1)
    t_sea = np.clip((y - horizon) / max(S - horizon, 1), 0, 1)
    img = np.where(y < horizon, _lerp(sky_top, sky_bot, t_sky), _lerp(sea_top, sea_bot, t_sea)).astype(np.float32)
    img = np.broadcast_to(img, (S, S, 3)).copy()
    sea = (np.arange(S) >= horizon)[:, None]
    xx = np.arange(S, dtype=np.float32)[None, :]
    yy = np.arange(S, dtype=np.float32)[:, None]

    if style == "sim":
        depth = np.clip((yy - horizon) / max(S - horizon, 1), 0.05, 1)
        waves = np.sin(xx * rng.uniform(0.05, 0.15) / depth + yy * rng.uniform(0.6, 1.2) + rng.uniform(0, 6.28))
        img += (sea * waves * 0.04 * depth)[..., None]
    else:
        clouds = smooth_noise(rng, S, S, 5, base=(2, 3))
        cov = rng.uniform(0.2, 0.7)
        cmask = np.clip((clouds - (1 - cov)) * 3, 0, 1) * (~sea)
        cloud_col = _jit(rng, (0.85, 0.85, 0.85), 0.08)
        img = img * (1 - cmask[..., None] * 0.7) + cloud_col * (cmask[..., None] * 0.7)
        swell = smooth_noise(rng, S, S, 5, base=(8, 2)) - 0.5
        img += (sea * swell * rng.uniform(0.1, 0.25))[..., None]
        if rng.random() < 0.5:  # distant coastline
            prof = smooth_noise(rng, 1, S, 4, base=(1, 3))[0]
            hgt = (prof * S * rng.uniform(0.02, 0.08)).astype(int)
            land = (yy < horizon) & (yy >= horizon - hgt[None, :])
            land_c = _jit(rng, (0.3, 0.35, 0.3), 0.06)
            img[land] = img[land] * 0.3 + land_c * 0.7
    return np.clip(img, 0, 1), horizon


def render_scene(cls: str, rng: np.random.Generator, size: int = 128, style: str = "sim",
                 taxonomy: str = "gos") -> Image.Image:
    """Render one maritime scene containing a single vessel of class ``cls``."""
    assert style in ("sim", "real"), style
    S = size * 2  # supersample for anti-aliasing
    bg, horizon = _background(rng, S, style)

    L = S * rng.uniform(0.5, 0.92)
    right = bool(rng.random() < 0.5)
    wl = horizon + (S - horizon) * rng.uniform(0.15, 0.55)
    x0 = rng.uniform(0.02 * S, max(0.03 * S, S - L - 0.02 * S))

    # wake / foam at the waterline
    foam = Image.new("L", (S, S), 0)
    fd = ImageDraw.Draw(foam)
    fd.ellipse([x0 - 0.05 * L, wl - 0.012 * L, x0 + 1.02 * L, wl + 0.03 * L], fill=150 if style == "real" else 200)
    foam = np.asarray(foam.filter(ImageFilter.GaussianBlur(2 if style == "sim" else 4)), np.float32)[..., None] / 255
    bg = bg * (1 - foam * 0.5) + 0.95 * foam * 0.5

    layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    pen = _Pen(ImageDraw.Draw(layer), x0, wl, L, right, ys=rng.uniform(1.3, 1.8))
    TAXONOMIES[taxonomy][cls](pen, rng, lw=max(1.0, S / 128))
    ship = np.asarray(layer, np.float32) / 255
    rgb, a = ship[..., :3], ship[..., 3:4]

    if style == "real":
        tex = smooth_noise(rng, S, S, 4, base=(6, 6))
        rgb = rgb * (0.7 + 0.6 * tex[..., None])  # weathering / lighting variation
        streak = smooth_noise(rng, S, S, 3, base=(2, 24))
        rgb = rgb * (1 - 0.25 * (streak[..., None] > 0.6)) + np.array([0.4, 0.2, 0.1]) * 0.25 * (streak[..., None] > 0.6)
        dist = 1 - (wl - horizon) / (S - horizon)
        haze = rng.uniform(0.0, 0.45) * dist
        haze_c = bg[max(horizon - 2, 0)]
        rgb = rgb * (1 - haze) + haze_c * haze
        # reflection
        w = int(wl)
        n = min(w, S - w, int(0.25 * L))
        if n > 1:
            src = np.arange(w - 1, w - 1 - n, -1)
            fade = np.linspace(0.3, 0.0, n, dtype=np.float32)[:, None, None]
            ref_a = a[src] * fade
            bg[w:w + n] = bg[w:w + n] * (1 - ref_a) + rgb[src] * 0.6 * ref_a

    img = bg * (1 - a) + np.clip(rgb, 0, 1) * a

    if style == "real" and rng.random() < 0.4:  # distractor: small boats / buoys
        for _ in range(rng.integers(1, 4)):
            bx, by = rng.uniform(0, S), rng.uniform(horizon + 3, S - 3)
            bw = rng.uniform(3, 10) * (by - horizon) / (S - horizon) + 2
            y0, y1 = int(by - bw * 0.3), int(by)
            img[max(y0, 0):y1, int(max(bx, 0)):int(min(bx + bw, S))] = _jit(rng, DARK, 0.1)

    out = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    if style == "real":
        out = _camera(out, rng, S, size)
    else:
        out = out.resize((size, size), Image.LANCZOS)
    return out


def _camera(img: Image.Image, rng, S: int, size: int) -> Image.Image:
    """Approximate a real electro-optical sensor."""
    ang = rng.uniform(-4, 4)
    img = img.rotate(ang, resample=Image.BICUBIC)
    m = int(S * 0.06)
    img = img.crop((m, m, S - m, S - m)).resize((S, S), Image.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 2.2)))
    if rng.random() < 0.4:  # low-resolution sensor
        f = rng.uniform(0.35, 0.7)
        img = img.resize((int(size * f), int(size * f)), Image.BILINEAR)
    img = img.resize((size, size), Image.BILINEAR)
    a = np.asarray(img, np.float32) / 255
    a = a * rng.uniform(0.85, 1.15, 3)                                       # colour cast
    a = (a - a.mean()) * rng.uniform(0.6, 1.0) + a.mean()                   # contrast loss
    a = np.clip(a, 0, 1) ** rng.uniform(0.8, 1.25)                          # gamma
    yy, xx = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    a *= (1 - rng.uniform(0.0, 0.35) * (xx ** 2 + yy ** 2) / 2)[..., None]  # vignetting
    a += rng.normal(0, rng.uniform(0.01, 0.05), a.shape)                     # sensor noise
    img = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(rng.integers(25, 80)))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def generate_split(out_dir: str, n_per_class: int, style: str, seed: int, size: int = 128,
                   classes=CLASSES, verbose: bool = True, taxonomy: str = "gos") -> None:
    """Write ``out_dir/<class>/<idx>.png`` for every class."""
    rng = np.random.default_rng(seed)
    for cls in classes:
        d = os.path.join(out_dir, cls)
        os.makedirs(d, exist_ok=True)
        for i in range(n_per_class):
            render_scene(cls, rng, size, style, taxonomy).save(os.path.join(d, f"{cls}_{i:05d}.png"))
        if verbose:
            print(f"  [{style}] {out_dir}/{cls}: {n_per_class} images")
