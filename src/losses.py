"""Losses: L1 + MSE + (1 - SSIM), implemented with plain torch.

L1  : robust colour accuracy, less blur than pure MSE.
MSE : penalises big errors hard (helps PSNR).
SSIM: structural similarity, closer to what the eye notices
      (edges/texture) than per-pixel error.

SSIM here is a compact single-scale version with an 11x11 Gaussian
window, enough for an experimental project and dependency-free.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _gaussian_window(size: int = 11, sigma: float = 1.5,
                     device=None, dtype=None) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).view(1, 1, size, size)


def ssim(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean SSIM over batch/channels. x, y in [0, 1], shape (B,C,H,W)."""
    c = x.shape[1]
    window = _gaussian_window(device=x.device, dtype=x.dtype).repeat(c, 1, 1, 1)
    pad = 5
    mu_x = F.conv2d(x, window, padding=pad, groups=c)
    mu_y = F.conv2d(y, window, padding=pad, groups=c)
    mu_x2, mu_y2, mu_xy = mu_x ** 2, mu_y ** 2, mu_x * mu_y
    var_x = F.conv2d(x * x, window, padding=pad, groups=c) - mu_x2
    var_y = F.conv2d(y * y, window, padding=pad, groups=c) - mu_y2
    cov = F.conv2d(x * y, window, padding=pad, groups=c) - mu_xy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_xy + c1) * (2 * cov + c2)
                / ((mu_x2 + mu_y2 + c1) * (var_x + var_y + c2)))
    return ssim_map.mean()


def restoration_loss(pred: torch.Tensor, target: torch.Tensor,
                     mask: torch.Tensor | None = None,
                     w_l1: float = 1.0, w_mse: float = 0.5,
                     w_ssim: float = 0.5, w_hole: float = 2.0):
    """Loss on the composed image, with extra weight inside the hole.

    The hole term focuses capacity where reconstruction actually
    happens; without it, a small mask contributes a tiny fraction of
    the gradient and the net learns mostly to copy the input.
    Returns (total, dict of components for logging).
    """
    l1 = F.l1_loss(pred, target)
    mse = F.mse_loss(pred, target)
    s = 1.0 - ssim(pred, target)
    total = w_l1 * l1 + w_mse * mse + w_ssim * s
    parts = {"l1": l1.item(), "mse": mse.item(), "ssim_loss": s.item()}
    if mask is not None and w_hole > 0:
        hole = (torch.abs(pred - target) * mask).sum() / (mask.sum() * 3 + 1e-6)
        total = total + w_hole * hole
        parts["hole_l1"] = hole.item()
    return total, parts
