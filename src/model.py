"""Small U-Net for image inpainting / restoration.

Input : 4 channels = damaged RGB (3) + damage mask (1, 1 = damaged)
Output: 3 channels = reconstructed RGB in [0, 1] (sigmoid)

The mask channel matters: without it the network must guess which
pixels are damage and which are real content (a white wall vs. an
erased patch look identical). With it, the job is well defined:
"reconstruct exactly these pixels from the surrounding context".

Skip connections carry fine spatial detail (edges, texture) from the
encoder straight to the decoder, so the reconstruction can align with
the healthy surroundings instead of being a blurry blob. This is the
same reason U-Net works well for segmentation and restoration.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(4, out_ch),   # works with small batch sizes
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(4, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """base=32 -> channels 32/64/128/256. ~2M params, trains on a
    free Colab GPU and even (slowly) on CPU at 128x128."""

    def __init__(self, in_ch: int = 4, out_ch: int = 3, base: int = 32):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.bottleneck = ConvBlock(base * 4, base * 8)
        self.dec3 = ConvBlock(base * 8 + base * 4, base * 4)
        self.dec2 = ConvBlock(base * 4 + base * 2, base * 2)
        self.dec1 = ConvBlock(base * 2 + base, base)
        self.head = nn.Conv2d(base, out_ch, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.enc1(x)                    # H   x W
        e2 = self.enc2(self.pool(e1))        # H/2
        e3 = self.enc3(self.pool(e2))        # H/4
        b = self.bottleneck(self.pool(e3))   # H/8, global context
        d3 = self.dec3(torch.cat([F.interpolate(b, size=e3.shape[-2:],
                                                mode="bilinear",
                                                align_corners=False), e3], 1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:],
                                                mode="bilinear",
                                                align_corners=False), e2], 1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:],
                                                mode="bilinear",
                                                align_corners=False), e1], 1))
        return torch.sigmoid(self.head(d1))


def compose(damaged: torch.Tensor, reconstructed: torch.Tensor,
            mask: torch.Tensor) -> torch.Tensor:
    """Final image = healthy pixels from the input, damaged pixels from
    the network. mask: (B, 1, H, W) with 1 = damaged.

    Why not use the network output directly? A small experimental net
    slightly shifts colours/texture everywhere; composition guarantees
    the undamaged part of the photo is bit-identical to the original.
    The trade-off: a visible seam is possible at the mask border, which
    the L1+SSIM loss (computed on the composed image) teaches the net
    to minimise.
    """
    return damaged * (1.0 - mask) + reconstructed * mask
