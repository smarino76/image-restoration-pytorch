"""Restore one damaged image.

Examples
--------
python infer.py --checkpoint runs/exp1/best.pt --input photo.jpg --mask mask.png
python infer.py --checkpoint runs/exp1/best.pt --input photo.jpg --estimate-mask

The mask says WHICH pixels are damaged (white = damaged). Best results
come from a hand-made mask (paint over scratches/stains in any editor).
--estimate-mask is a crude heuristic for bright/dark scratches only;
it will miss stains and erased patches that match surrounding colours.
Without --mask or --estimate-mask the script refuses to guess.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch

from src.model import UNet, compose
from src.utils import get_device, tensor_to_pil


def load_image(path: str, size: int) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    a = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(a.transpose(2, 0, 1))[None]      # (1,3,H,W)


def load_mask(path: str, size: int) -> torch.Tensor:
    img = Image.open(path).convert("L").resize((size, size), Image.NEAREST)
    a = (np.asarray(img, dtype=np.float32) > 127).astype(np.float32)
    return torch.from_numpy(a)[None, None]                   # (1,1,H,W)


def estimate_mask(path: str, size: int, threshold: float = 0.35) -> torch.Tensor:
    """Heuristic: pixels far from a heavily blurred version of the image
    are probably scratches/marks. Crude by design; see module docstring."""
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    blurred = img.filter(ImageFilter.GaussianBlur(radius=max(2, size // 32)))
    diff = np.abs(np.asarray(img, np.float32) - np.asarray(blurred, np.float32))
    mask = (diff.max(axis=2) / 255.0 > threshold).astype(np.float32)
    mask_img = Image.fromarray((mask * 255).astype(np.uint8))
    mask_img = mask_img.filter(ImageFilter.MaxFilter(3))     # dilate a bit
    a = (np.asarray(mask_img, np.float32) > 127).astype(np.float32)
    print(f"estimated mask covers {a.mean():.1%} of the image "
          f"(threshold={threshold}); inspect it before trusting the result")
    return torch.from_numpy(a)[None, None]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--mask", default=None, help="Mask image, white = damaged")
    p.add_argument("--estimate-mask", action="store_true")
    p.add_argument("--threshold", type=float, default=0.35)
    p.add_argument("--output", default="restored.png")
    p.add_argument("--save-mask", default=None, help="Also save the mask used")
    p.add_argument("--size", type=int, default=256,
                   help="Working size (square). Match training size for best results.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = p.parse_args()

    if not args.mask and not args.estimate_mask:
        p.error("provide --mask or --estimate-mask: the network needs to "
                "know which pixels are damaged")
    device = get_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    base = ckpt.get("args", {}).get("base", 32)
    model = UNet(base=base).to(device)
    model.load_state_dict(ckpt["model"]); model.eval()

    damaged = load_image(args.input, args.size).to(device)
    mask = (load_mask(args.mask, args.size) if args.mask
            else estimate_mask(args.input, args.size, args.threshold)).to(device)
    with torch.no_grad():
        restored = compose(damaged, model(torch.cat([damaged, mask], 1)), mask)
    tensor_to_pil(restored[0]).save(args.output)
    print(f"saved {args.output}")
    if args.save_mask:
        tensor_to_pil(mask[0]).save(args.save_mask)
        print(f"saved mask {args.save_mask}")


if __name__ == "__main__":
    main()
