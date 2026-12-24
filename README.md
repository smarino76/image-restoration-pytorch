# Image Restoration with PyTorch (experimental)

A small, readable experiment in photo restoration: a U-Net that removes
**scratches**, **stains** and **erased/missing patches** from images.
It is deliberately *not* a professional inpainting system — it is a
clear, hackable baseline to learn from and iterate on, built to be
understood end to end in one sitting.

## How it works

```mermaid
flowchart LR
    A[Damaged RGB] --> C[Concat 4 channels]
    B[Damage mask<br/>1 = damaged] --> C
    C --> D[U-Net encoder<br/>32→64→128→256]
    D --> E[Bottleneck<br/>global context]
    E --> F[U-Net decoder<br/>+ skip connections]
    F --> G[Reconstructed RGB]
    A --> H[Compose]
    B --> H
    G --> H
    H --> I[Restored image]
```

Two design choices worth understanding:

1. **The mask is an input channel.** Without it, the network must guess
   which pixels are damage (a white wall and an erased patch look the
   same). With it, the task is well defined: reconstruct exactly these
   pixels from the surrounding context.
2. **Composition keeps healthy pixels.** The final image takes undamaged
   pixels bit-identically from the input and only the masked region from
   the network. A small experimental net slightly shifts colours
   everywhere; composition guarantees it cannot damage what was fine.
   The trade-off is a possible seam at the mask border, which the loss
   (computed on the composed image) teaches the net to minimise.

Skip connections carry fine spatial detail (edges, texture) from encoder
to decoder, so the reconstruction aligns with its surroundings instead of
becoming a blurry blob.

## Synthetic damage

Training pairs are generated on the fly from clean images, so masks are
exact and every epoch sees new damage (`src/damage.py`, pure NumPy):

| Damage | Simulates |
|---|---|
| Scratches (thin bright/dark lines) | Scratched prints / film |
| Blobs (tinted irregular stains) | Water, mould, ink stains |
| Rectangles (flat erased patches) | Missing/torn pieces |
| Local discoloration | Faded or yellowed regions |
| Light global noise | Grain / scanning noise (robustness) |

Mask coverage is capped at 45% of the image: reconstructing most of a
photo from context alone is a different, much harder problem.

## Quick start

```bash
pip install -r requirements.txt   # on Colab, torch is preinstalled

# 1. See the synthetic damage (no torch needed)
python demo_synthetic.py --out examples --n 4

# 2. Smoke-train on synthetic shapes (no dataset needed)
python train.py --epochs 3 --size 64 --batch-size 8 --out runs/smoke

# 3. Train on your own clean photos
python train.py --data data/clean --epochs 50 --size 128 --batch-size 16

# 4. Restore a damaged photo (mask: white = damaged)
python infer.py --checkpoint runs/exp1/best.pt --input photo.jpg --mask mask.png
# …or let it guess a scratch mask (crude heuristic, see Limitations)
python infer.py --checkpoint runs/exp1/best.pt --input photo.jpg --estimate-mask --save-mask mask_used.png
```

A guided notebook version is in [`notebooks/demo.ipynb`](notebooks/demo.ipynb).

### Build a dataset on disk (with damage maps)

`make_dataset.py` damages clean images ahead of time and writes exact
damage masks, split by source image so variants of one photo never leak
across train/val/test. No PyTorch required:

```bash
# From your clean photos: 4 damaged variants each, discoloration on
python make_dataset.py --input data/clean --out data/restoration \
  --variants-per-image 4 --size 128 --seed 42 \
  --damage scratches,blobs,rectangles,discoloration

# No photos yet: synthetic demo dataset
python make_dataset.py --out data/demo --synthetic-images 20
```

Output structure:

```text
data/restoration/
  train/clean/  train/damaged/  train/mask/
  val/clean/    val/damaged/    val/mask/
  test/clean/   test/damaged/   test/mask/
  metadata.csv  metadata.jsonl
```

Each metadata row records the split, source file, variant, per-variant
seed, relative clean/damaged/mask paths, mask coverage and the damage
ops actually applied. Masks are PNGs: white (255) = damaged, black (0) =
healthy — the same maps a future mask-prediction (segmentation) head
would train on. Split ratios are configurable with
`--train-ratio/--val-ratio/--test-ratio`; use `--overwrite` to regenerate
into a non-empty folder.

Training logs loss, PSNR, **hole PSNR** (PSNR inside the damaged region
only — the honest number, since healthy pixels are copied) and MAE, saves
`best.pt` / `last.pt` checkpoints, a `history.json`, and before/after
example grids (`damaged | mask | restored | clean`) every epoch.

**Loss** = L1 + 0.5·MSE + 0.5·(1 − SSIM) + extra L1 weight inside the
hole, so small masks still produce a meaningful gradient. SSIM is
implemented in plain PyTorch (`src/losses.py`), no extra dependencies.

## Verified smoke test

The project was smoke-tested in GitHub Codespaces (CPU, synthetic data,
3 epochs, 64×64, batch size 8). Both test files passed, and validation
improved every epoch:

| Epoch | Val PSNR | Hole PSNR | MAE |
|---:|---:|---:|---:|
| 0 | 17.63 | 16.30 | 0.0897 |
| 1 | 18.07 | 16.66 | 0.0852 |
| 2 | 18.24 | 17.01 | 0.0842 |

This only proves the pipeline learns on synthetic damage; it is not a
claim about real-photo restoration quality. Longer GPU training on real
photos is the next step.

## Project structure

```
src/damage.py    synthetic damage + masks (pure NumPy, unit-tested)
src/dataset.py   folder-of-clean-photos or synthetic dataset
src/model.py     U-Net (4ch in → 3ch out) + composition
src/losses.py    L1 + MSE + SSIM
src/metrics.py   PSNR / hole PSNR / MAE
src/utils.py     device + example-grid saving (PIL, no torchvision)
train.py         training CLI (argparse, checkpoints, validation)
infer.py         restore one image, mask given or estimated
demo_synthetic.py  generate demo clean/damaged/mask triples
make_dataset.py    build train/val/test dataset + masks + metadata (no torch)
tests/           smoke tests (damage logic runs without torch)
notebooks/       demo notebook for Colab/local
```

## Tests

```bash
python tests/test_damage.py   # NumPy only
python tests/test_make_dataset.py  # dataset builder, no torch
python tests/test_model.py    # forward shape, composition, loss/metrics
# or: python -m pytest tests/
```

## Limitations (honest list)

- Trained on **synthetic** damage; real scratches/stains differ in
  texture and colour, so expect a domain gap on real photos.
- Square centre-crop resizing; large photos are downscaled to the
  working size (128–256 px), losing fine detail.
- No mask prediction model: `--estimate-mask` only catches bright/dark
  marks far from a blurred version of the image. Stains matching the
  surroundings will be missed. A hand-painted mask works best.
- Global noise outside the mask is *kept* by composition (by design).
- Large erased regions (>45%) and semantic content (faces, text) will
  reconstruct as plausible texture, not as the original.
- No adversarial/perceptual loss, so reconstructions lean smooth.

## Roadmap

- [ ] Train on a real photo dataset and publish before/after results
- [ ] Mask-prediction head (damage detection) instead of the heuristic
- [ ] Perceptual (VGG) or adversarial loss for sharper texture
- [ ] Tiled inference at native resolution
- [ ] Partial/gated convolutions for irregular masks
- [ ] Benchmark table: hole PSNR/SSIM vs. mask coverage

## Author

Santiago Marino — AI Engineer with a senior IT systems background.
Experimental project; feedback and issues welcome.
