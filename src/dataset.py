"""Dataset of (damaged, mask, clean) triples.

Two modes:
  - folder mode: clean photos from a directory; damage is synthesised
    on the fly, so every epoch sees different scratches/stains on the
    same photos (free data augmentation, exact masks).
  - synthetic mode: generated shapes/gradients, for smoke tests and
    for trying the pipeline before collecting real photos.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

try:  # torch is only needed for RestorationDataset, not for listing/loading
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover - exercised on torch-less machines
    torch = None

    class Dataset:  # minimal stand-in so this module still imports
        pass

from .damage import make_damage, synthetic_clean_image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*")
                  if p.suffix.lower() in IMG_EXTS)


def load_clean(path: Path, size: int) -> np.ndarray:
    """Load, centre-crop to square, resize to size x size, float [0,1]."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2,
                    (w + side) // 2, (h + side) // 2))
    img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


class RestorationDataset(Dataset):
    def __init__(self, folder: str | None = None, size: int = 128,
                 length: int | None = None, seed: int = 0):
        if torch is None:
            raise ImportError(
                "RestorationDataset needs PyTorch; list_images/load_clean "
                "work without it (see make_dataset.py)")
        self.size = size
        self.seed = seed
        self.paths = list_images(folder) if folder else []
        if folder and not self.paths:
            raise FileNotFoundError(f"No images found under {folder}")
        self.length = length or (len(self.paths) if self.paths else 256)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Seed per (epoch-less) index + random draw: damage differs
        # between visits because DataLoader workers reseed numpy RNG
        # via torch; we additionally mix in a random offset.
        rng = np.random.default_rng(
            self.seed * 1_000_003 + idx * 7919 + int(np.random.randint(1 << 30)))
        if self.paths:
            clean = load_clean(self.paths[idx % len(self.paths)], self.size)
            if rng.random() < 0.5:
                clean = clean[:, ::-1].copy()  # horizontal flip
        else:
            clean = synthetic_clean_image(self.size, rng)
        damaged, mask = make_damage(clean, rng)
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        return {
            "damaged": to_t(damaged.transpose(2, 0, 1)),   # (3,H,W)
            "mask": to_t(mask[None]),                      # (1,H,W)
            "clean": to_t(clean.transpose(2, 0, 1)),       # (3,H,W)
        }
