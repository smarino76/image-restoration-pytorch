"""Generate synthetic demo images (clean / damaged / mask) with NumPy only.

    python demo_synthetic.py --out examples --n 4

Useful to see exactly what damage the network is trained on, before
collecting real photos. No PyTorch required.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from src.damage import make_damage, synthetic_clean_image


def save(arr: np.ndarray, path: Path) -> None:
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="examples")
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for i in range(args.n):
        clean = synthetic_clean_image(args.size, rng)
        damaged, mask = make_damage(clean, rng)
        save(clean, out / f"demo{i}_clean.png")
        save(damaged, out / f"demo{i}_damaged.png")
        save(mask, out / f"demo{i}_mask.png")
        print(f"demo{i}: mask covers {mask.mean():.1%}")
    print(f"saved {args.n * 3} images in {out}/")


if __name__ == "__main__":
    main()
