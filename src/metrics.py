"""PSNR / MAE, computed on tensors in [0, 1]."""
from __future__ import annotations

import math

import torch


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred - target) ** 2).item()
    if mse <= 1e-12:
        return float("inf")
    return -10.0 * math.log10(mse)


def mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    return torch.mean(torch.abs(pred - target)).item()


def masked_psnr(pred, target, mask) -> float:
    """PSNR only inside the damaged region: the honest number for
    inpainting, since healthy pixels are copied by composition and
    would otherwise inflate the score."""
    diff2 = ((pred - target) ** 2) * mask
    mse = (diff2.sum() / (mask.sum() * pred.shape[1] + 1e-6)).item()
    if mse <= 1e-12:
        return float("inf")
    return -10.0 * math.log10(mse)
