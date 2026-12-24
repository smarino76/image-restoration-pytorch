"""Small helpers: device, saving example grids with PIL (no torchvision)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """(3,H,W) or (1,H,W) float [0,1] -> PIL image."""
    a = t.detach().cpu().clamp(0, 1).numpy()
    if a.shape[0] == 1:
        return Image.fromarray((a[0] * 255).astype(np.uint8), mode="L")
    return Image.fromarray((a.transpose(1, 2, 0) * 255).astype(np.uint8))


def save_example_grid(path, damaged, mask, restored, clean, max_rows=4):
    """Rows of [damaged | mask | restored | clean] for visual checks."""
    rows = []
    for i in range(min(max_rows, damaged.shape[0])):
        imgs = [tensor_to_pil(damaged[i]), tensor_to_pil(mask[i]).convert("RGB"),
                tensor_to_pil(restored[i]), tensor_to_pil(clean[i])]
        row = Image.new("RGB", (sum(im.width for im in imgs), imgs[0].height))
        x = 0
        for im in imgs:
            row.paste(im, (x, 0)); x += im.width
        rows.append(row)
    grid = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        grid.paste(r, (0, y)); y += r.height
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    grid.save(path)
