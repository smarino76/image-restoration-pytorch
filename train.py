"""Train the restoration U-Net.

Examples
--------
# Smoke test, no dataset needed (synthetic shapes):
python train.py --epochs 2 --size 64 --batch-size 8

# Real photos (folder of clean images), Colab GPU:
python train.py --data data/clean --epochs 50 --size 128 --batch-size 16

Checkpoints and example grids go to --out (default: runs/exp1).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from src.dataset import RestorationDataset
from src.losses import restoration_loss
from src.metrics import mae, masked_psnr, psnr
from src.model import UNet, compose
from src.utils import get_device, save_example_grid


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=None,
                   help="Folder of clean images. Omit for synthetic demo data.")
    p.add_argument("--out", default="runs/exp1")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--size", type=int, default=128, help="Square image size")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--base", type=int, default=32, help="U-Net base channels")
    p.add_argument("--length", type=int, default=None,
                   help="Samples per epoch (synthetic mode / oversampling)")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default=None, help="Checkpoint to resume from")
    return p.parse_args()


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    totals = {"psnr": 0.0, "hole_psnr": 0.0, "mae": 0.0, "n": 0}
    for batch in loader:
        damaged = batch["damaged"].to(device)
        mask = batch["mask"].to(device)
        clean = batch["clean"].to(device)
        restored = compose(damaged, model(torch.cat([damaged, mask], 1)), mask)
        totals["psnr"] += psnr(restored, clean) * len(clean)
        totals["hole_psnr"] += masked_psnr(restored, clean, mask) * len(clean)
        totals["mae"] += mae(restored, clean) * len(clean)
        totals["n"] += len(clean)
    n = max(totals.pop("n"), 1)
    return {k: v / n for k, v in totals.items()}


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = get_device(args.device)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print(f"device={device} data={args.data or 'SYNTHETIC'} size={args.size}")

    dataset = RestorationDataset(args.data, size=args.size,
                                 length=args.length, seed=args.seed)
    n_val = max(8, len(dataset) // 10)
    train_ds, val_ds = random_split(
        dataset, [len(dataset) - n_val, n_val],
        generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=2)

    model = UNet(base=args.base).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    start_epoch, best = 0, -1e9
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"]); opt.load_state_dict(ckpt["opt"])
        start_epoch, best = ckpt["epoch"] + 1, ckpt.get("best", best)
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    history = []
    for epoch in range(start_epoch, args.epochs):
        model.train(); t0 = time.time(); running = 0.0
        for batch in train_loader:
            damaged = batch["damaged"].to(device)
            mask = batch["mask"].to(device)
            clean = batch["clean"].to(device)
            restored = compose(damaged, model(torch.cat([damaged, mask], 1)), mask)
            loss, _ = restoration_loss(restored, clean, mask)
            opt.zero_grad(); loss.backward(); opt.step()
            running += loss.item() * len(clean)
        sched.step()
        metrics = validate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": running / len(train_ds),
               **metrics, "seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(f"epoch {epoch:3d} loss={row['train_loss']:.4f} "
              f"PSNR={metrics['psnr']:.2f} holePSNR={metrics['hole_psnr']:.2f} "
              f"MAE={metrics['mae']:.4f} ({row['seconds']}s)")

        is_best = metrics["hole_psnr"] > best
        if is_best:
            best = metrics["hole_psnr"]
        ckpt = {"model": model.state_dict(), "opt": opt.state_dict(),
                "epoch": epoch, "best": best, "args": vars(args)}
        torch.save(ckpt, out / "last.pt")
        if is_best or not (out / "best.pt").exists():
            torch.save(ckpt, out / "best.pt")
        # Visual check: damaged | mask | restored | clean
        batch = next(iter(val_loader))
        with torch.no_grad():
            d = batch["damaged"].to(device); m = batch["mask"].to(device)
            r = compose(d, model(torch.cat([d, m], 1)), m)
        save_example_grid(out / f"examples_epoch{epoch + 1:03d}.png",
                          d.cpu(), m.cpu(), r.cpu(), batch["clean"])
        (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"done. best hole PSNR={best:.2f}  checkpoints in {out}/")


if __name__ == "__main__":
    main()
