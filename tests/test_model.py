"""Torch tests; skipped automatically if torch is not installed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
except ImportError:
    torch = None


def test_forward_shape_and_range():
    if torch is None:
        print("SKIP test_forward_shape_and_range (torch not installed)")
        return
    from src.model import UNet
    model = UNet(base=16).eval()
    x = torch.rand(2, 4, 64, 64)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 3, 64, 64)
    assert y.min() >= 0 and y.max() <= 1


def test_compose_keeps_healthy_pixels():
    if torch is None:
        print("SKIP test_compose_keeps_healthy_pixels (torch not installed)")
        return
    from src.model import compose
    damaged = torch.rand(1, 3, 16, 16)
    recon = torch.rand(1, 3, 16, 16)
    mask = torch.zeros(1, 1, 16, 16); mask[:, :, :8] = 1
    out = compose(damaged, recon, mask)
    assert torch.equal(out[:, :, 8:], damaged[:, :, 8:])
    assert torch.equal(out[:, :, :8], recon[:, :, :8])


def test_loss_and_metrics():
    if torch is None:
        print("SKIP test_loss_and_metrics (torch not installed)")
        return
    from src.losses import restoration_loss, ssim
    from src.metrics import masked_psnr, psnr
    x = torch.rand(2, 3, 32, 32)
    assert abs(ssim(x, x).item() - 1.0) < 1e-4
    assert psnr(x, x) == float("inf")
    mask = torch.ones(2, 1, 32, 32)
    loss, parts = restoration_loss(x, x, mask)
    assert loss.item() < 1e-5 and "hole_l1" in parts
    assert masked_psnr(x, x, mask) == float("inf")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS {name}")
    print("all model tests passed (or skipped without torch)")
