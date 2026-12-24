"""Experimental image restoration (scratches, stains, erased patches).

Damage generation is pure NumPy and importable without PyTorch;
UNet/compose are only available when torch is installed.
"""
from .damage import make_damage, synthetic_clean_image

try:
    from .model import UNet, compose
except ImportError:  # torch not installed: damage/demo/tests still work
    UNet = compose = None

__all__ = ["make_damage", "synthetic_clean_image", "UNet", "compose"]
