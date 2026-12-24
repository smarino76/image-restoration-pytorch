"""Synthetic damage generation (pure NumPy, no PyTorch needed).

Images are float32 arrays in [0, 1] with shape (H, W, 3).
Masks are float32 arrays in {0, 1} with shape (H, W):
    1 = damaged pixel (the network must reconstruct it)
    0 = healthy pixel (kept as-is by the final composition)

Keeping this module free of torch lets us unit-test the damage logic
anywhere, and reuse it from notebooks without a GPU.
"""
from __future__ import annotations

import numpy as np


def _clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def _draw_line(mask: np.ndarray, p0, p1, width: int) -> None:
    """Rasterize a thick line into mask (in place)."""
    h, w = mask.shape
    length = int(max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1]))) + 1
    ys = np.linspace(p0[0], p1[0], length)
    xs = np.linspace(p0[1], p1[1], length)
    r = max(0, width // 2)
    for y, x in zip(ys, xs):
        y0, y1 = max(0, int(y) - r), min(h, int(y) + r + 1)
        x0, x1 = max(0, int(x) - r), min(w, int(x) + r + 1)
        mask[y0:y1, x0:x1] = 1.0


def add_scratches(img, mask, rng, n=None):
    """Thin bright/dark lines, like scratches on an old photograph."""
    h, w = mask.shape
    n = n if n is not None else int(rng.integers(1, 6))
    for _ in range(n):
        p0 = (rng.integers(0, h), rng.integers(0, w))
        angle = rng.uniform(0, 2 * np.pi)
        length = rng.uniform(0.2, 0.9) * max(h, w)
        p1 = (p0[0] + length * np.sin(angle), p0[1] + length * np.cos(angle))
        line = np.zeros_like(mask)
        _draw_line(line, p0, p1, int(rng.integers(1, 4)))
        colour = rng.choice([0.0, 1.0])  # dark or bright scratch
        img[line > 0] = colour
        mask[line > 0] = 1.0
    return img, mask


def add_blobs(img, mask, rng, n=None):
    """Irregular stains: union of overlapping ellipses, tinted colour."""
    h, w = mask.shape
    n = n if n is not None else int(rng.integers(1, 4))
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(n):
        blob = np.zeros_like(mask)
        cy, cx = rng.integers(0, h), rng.integers(0, w)
        for _ in range(int(rng.integers(3, 8))):
            oy, ox = rng.normal(0, h * 0.03), rng.normal(0, w * 0.03)
            ry, rx = rng.uniform(0.03, 0.13) * h, rng.uniform(0.03, 0.13) * w
            blob[((yy - cy - oy) / ry) ** 2 + ((xx - cx - ox) / rx) ** 2 <= 1] = 1.0
        tint = rng.uniform(0.1, 0.9, size=3).astype(np.float32)
        alpha = rng.uniform(0.6, 1.0)
        img[blob > 0] = (1 - alpha) * img[blob > 0] + alpha * tint
        mask[blob > 0] = 1.0
    return img, mask


def add_rectangles(img, mask, rng, n=None):
    """Erased patches: rectangles filled with a flat colour (missing piece)."""
    h, w = mask.shape
    n = n if n is not None else int(rng.integers(1, 4))
    for _ in range(n):
        rh, rw = int(rng.uniform(0.08, 0.35) * h), int(rng.uniform(0.08, 0.35) * w)
        y0, x0 = int(rng.integers(0, max(1, h - rh))), int(rng.integers(0, max(1, w - rw)))
        fill = rng.choice([0.0, 1.0, 0.5])
        img[y0:y0 + rh, x0:x0 + rw] = fill
        mask[y0:y0 + rh, x0:x0 + rw] = 1.0
    return img, mask


def add_local_discoloration(img, mask, rng):
    """A soft region whose colours shift (faded / yellowed area)."""
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = rng.integers(0, h), rng.integers(0, w)
    ry, rx = rng.uniform(0.15, 0.35) * h, rng.uniform(0.15, 0.35) * w
    region = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
    gain = rng.uniform(0.5, 1.4, size=3).astype(np.float32)
    img[region] = _clip01(img[region] * gain + rng.uniform(-0.1, 0.15))
    mask[region] = 1.0
    return img, mask


def add_light_noise(img, mask, rng, sigma=0.03):
    """Mild global noise. Not masked: the network should learn robustness,
    but composition keeps healthy pixels, so noise outside the mask stays.
    That is intentional and documented as a limitation."""
    return _clip01(img + rng.normal(0, sigma, img.shape).astype(np.float32)), mask


DAMAGE_OPS = {
    "scratches": add_scratches,
    "blobs": add_blobs,
    "rectangles": add_rectangles,
    "discoloration": add_local_discoloration,
}


def make_damage_with_info(clean: np.ndarray, rng: np.random.Generator,
                          ops: tuple[str, ...] = ("scratches", "blobs", "rectangles"),
                          noise: bool = True,
                          max_mask_fraction: float = 0.45):
    """Apply damage and also return which ops were actually applied.

    Returns ``(damaged, mask, info)`` where ``info`` is a small dict with
    ``damage_ops`` (list of op names, in application order) and ``noise``
    (bool). ``make_damage`` below is the original two-value API and is
    kept unchanged for existing callers.
    """
    if not ops:
        raise ValueError("ops must contain at least one damage operation")
    unknown = [op for op in ops if op not in DAMAGE_OPS]
    if unknown:
        raise ValueError(f"unknown damage ops: {unknown}; "
                         f"valid ops are {sorted(DAMAGE_OPS)}")
    clean = _clip01(clean)
    chosen: list[str] = []
    img, mask = clean.copy(), np.zeros(clean.shape[:2], dtype=np.float32)
    for _ in range(10):
        img = clean.copy()
        mask = np.zeros(clean.shape[:2], dtype=np.float32)
        chosen = [op for op in ops if rng.random() < 0.75] or [ops[0]]
        for op in chosen:
            img, mask = DAMAGE_OPS[op](img, mask, rng)
        if mask.mean() <= max_mask_fraction:
            break
    if noise:
        img, mask = add_light_noise(img, mask, rng)
    info = {"damage_ops": list(chosen), "noise": bool(noise)}
    return _clip01(img), mask.astype(np.float32), info


def make_damage(clean: np.ndarray, rng: np.random.Generator,
                ops: tuple[str, ...] = ("scratches", "blobs", "rectangles"),
                noise: bool = True, max_mask_fraction: float = 0.45):
    """Apply a random subset of damage ops. Returns (damaged, mask).

    Retries with fewer ops if the mask would cover too much of the image:
    reconstructing >45% of a photo from context alone is a different,
    much harder problem than the one this experiment targets.
    """
    damaged, mask, _ = make_damage_with_info(
        clean, rng, ops=ops, noise=noise,
        max_mask_fraction=max_mask_fraction)
    return damaged, mask


def synthetic_clean_image(size: int, rng: np.random.Generator) -> np.ndarray:
    """A simple synthetic 'photo': gradient sky, shapes, texture.

    Only for demos/smoke tests when the user has no dataset yet.
    Real training should use a folder of clean photographs.
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    top = rng.uniform(0.2, 0.9, size=3)
    bottom = rng.uniform(0.1, 0.8, size=3)
    img = (top[None, None, :] * (1 - yy[:, :, None])
           + bottom[None, None, :] * yy[:, :, None]).astype(np.float32)
    for _ in range(int(rng.integers(3, 9))):  # circles / rectangles
        colour = rng.uniform(0.05, 0.95, size=3).astype(np.float32)
        if rng.random() < 0.5:
            cy, cx, r = rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.05, 0.25)
            region = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        else:
            y0, x0 = rng.uniform(0, 0.8, size=2)
            region = (yy >= y0) & (yy < y0 + rng.uniform(0.1, 0.35)) & \
                     (xx >= x0) & (xx < x0 + rng.uniform(0.1, 0.35))
        img[region] = colour
    img += rng.normal(0, 0.02, img.shape).astype(np.float32)  # texture
    return _clip01(img)
