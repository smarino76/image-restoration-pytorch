"""Build an on-disk restoration dataset with exact damage masks.

Takes a folder of clean (healthy) images, damages each one several times
with the synthetic ops from ``src/damage.py`` and writes triples
``clean / damaged / mask`` split into train/val/test::

    dataset/
      train/clean/    train/damaged/    train/mask/
      val/clean/      val/damaged/      val/mask/
      test/clean/     test/damaged/     test/mask/
      metadata.csv
      metadata.jsonl

The split is by *source image*, never by variant: all damaged variants of
one photo land in the same split, so validation/test never see a photo
that training already saw (no leakage).

Examples
--------
# Real clean photos, 4 damaged variants each, discoloration included:
python make_dataset.py --input data/clean --out data/restoration \
    --variants-per-image 4 --size 128 --seed 42 \
    --damage scratches,blobs,rectangles,discoloration

# No photos yet: synthetic demo dataset (shapes/gradients):
python make_dataset.py --out data/demo --synthetic-images 20

No PyTorch required: damage generation is pure NumPy (see src/damage.py)
and image loading reuses src/dataset.py helpers.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.damage import DAMAGE_OPS, make_damage_with_info, synthetic_clean_image  # noqa: E402
from src.dataset import list_images, load_clean  # noqa: E402

SPLITS = ("train", "val", "test")
DEFAULT_DAMAGE = ("scratches", "blobs", "rectangles")


def parse_damage(value: str) -> tuple[str, ...]:
    ops = tuple(op.strip() for op in value.split(",") if op.strip())
    if not ops:
        raise argparse.ArgumentTypeError("--damage must name at least one op")
    unknown = [op for op in ops if op not in DAMAGE_OPS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown damage ops {unknown}; valid: {sorted(DAMAGE_OPS)}")
    # Deduplicate, preserving the order the user asked for.
    return tuple(dict.fromkeys(ops))


def split_sources(n_sources: int, ratios: tuple[float, float, float],
                  rng: np.random.Generator) -> dict[str, list[int]]:
    """Assign source indices to splits, shuffled, honouring ratios.

    Every split with ratio > 0 gets at least one source when there are
    enough sources to go around; with very few sources the largest-ratio
    splits win. Deterministic for a given rng.
    """
    order = list(rng.permutation(n_sources))
    raw = [ratio * n_sources for ratio in ratios]
    counts = [int(np.floor(value)) for value in raw]
    # Largest-remainder apportionment for the leftover sources.
    leftover = n_sources - sum(counts)
    by_remainder = sorted(range(3), key=lambda i: raw[i] - counts[i],
                          reverse=True)
    for i in by_remainder[:leftover]:
        counts[i] += 1
    # Guarantee >=1 source per positive-ratio split when possible by
    # stealing from the currently largest split.
    if n_sources >= sum(1 for ratio in ratios if ratio > 0):
        for i, ratio in enumerate(ratios):
            if ratio > 0 and counts[i] == 0:
                donor = max(range(3), key=lambda j: counts[j])
                counts[donor] -= 1
                counts[i] += 1
    result, start = {}, 0
    for split, count in zip(SPLITS, counts):
        result[split] = sorted(order[start:start + count])
        start += count
    return result


def _safe_stem(path: Path, index: int) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", path.stem).strip("_") or "image"
    return f"{index:04d}_{stem}"


def _save(arr: np.ndarray, path: Path) -> None:
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(path)


def build_dataset(*, input_dir: str | None, out_dir: str | Path,
                  variants_per_image: int = 4, size: int = 128,
                  seed: int = 42,
                  ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
                  damage: tuple[str, ...] = DEFAULT_DAMAGE,
                  noise: bool = True, synthetic_images: int = 20,
                  max_mask_fraction: float = 0.45,
                  overwrite: bool = False) -> list[dict]:
    """Generate the dataset and return its metadata rows."""
    if variants_per_image < 1:
        raise ValueError("--variants-per-image must be >= 1")
    if size < 16:
        raise ValueError("--size must be >= 16")
    if any(ratio < 0 for ratio in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("train/val/test ratios must be >= 0 and sum to 1")
    unknown = [op for op in damage if op not in DAMAGE_OPS]
    if unknown:
        raise ValueError(f"unknown damage ops {unknown}")

    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(
            f"{out} already exists and is not empty; "
            "pass --overwrite to regenerate it")
    if overwrite and out.exists():
        for split in SPLITS:
            shutil.rmtree(out / split, ignore_errors=True)
        for name in ("metadata.csv", "metadata.jsonl"):
            (out / name).unlink(missing_ok=True)
    for split in SPLITS:
        for kind in ("clean", "damaged", "mask"):
            (out / split / kind).mkdir(parents=True, exist_ok=True)

    paths = list_images(input_dir) if input_dir else []
    synthetic = not paths
    if synthetic and synthetic_images < 1:
        raise ValueError("--synthetic-images must be >= 1 when no clean "
                         "images are available")
    n_sources = synthetic_images if synthetic else len(paths)

    rng = np.random.default_rng(seed)
    assignments = split_sources(n_sources, ratios, rng)
    split_of = {idx: split for split, idxs in assignments.items()
                for idx in idxs}

    rows: list[dict] = []
    for source_index in range(n_sources):
        split = split_of[source_index]
        if synthetic:
            source_file = f"synthetic_{source_index:04d}"
            stem = source_file
        else:
            source_file = str(paths[source_index])
            stem = _safe_stem(paths[source_index], source_index)

        for variant in range(variants_per_image):
            # One independent, reproducible seed per (source, variant).
            variant_seed = int(np.random.SeedSequence(
                [seed, source_index, variant]).generate_state(1)[0])
            variant_rng = np.random.default_rng(variant_seed)
            if synthetic:
                # Same clean scene for every variant of this source.
                clean_rng = np.random.default_rng(
                    np.random.SeedSequence([seed, source_index, 999_999]))
                clean = synthetic_clean_image(size, clean_rng)
            else:
                clean = load_clean(paths[source_index], size)
            damaged, mask, info = make_damage_with_info(
                clean, variant_rng, ops=damage, noise=noise,
                max_mask_fraction=max_mask_fraction)

            filename = f"{stem}_v{variant:02d}.png"
            rel = {kind: f"{split}/{kind}/{filename}"
                   for kind in ("clean", "damaged", "mask")}
            _save(clean, out / rel["clean"])
            _save(damaged, out / rel["damaged"])
            _save(mask, out / rel["mask"])
            rows.append({
                "split": split,
                "source_file": source_file,
                "source_index": source_index,
                "variant": variant,
                "seed": variant_seed,
                "size": size,
                "clean_path": rel["clean"],
                "damaged_path": rel["damaged"],
                "mask_path": rel["mask"],
                "mask_coverage": round(float(mask.mean()), 6),
                "damage_ops": ";".join(info["damage_ops"]),
                "noise": info["noise"],
                "synthetic": synthetic,
            })

    rows.sort(key=lambda row: (SPLITS.index(row["split"]),
                               row["source_index"], row["variant"]))
    fieldnames = list(rows[0].keys()) if rows else []
    with (out / "metadata.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with (out / "metadata.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", "--clean-dir", "--data", dest="input",
                   default=None,
                   help="Folder of clean images (searched recursively). "
                        "Omit, or point at an empty folder, for the "
                        "synthetic demo mode.")
    p.add_argument("--out", default="data/restoration",
                   help="Output dataset folder (default: data/restoration)")
    p.add_argument("--variants-per-image", type=int, default=4,
                   help="Damaged variants generated per clean image")
    p.add_argument("--size", type=int, default=128,
                   help="Square image size (centre-crop + resize)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--test-ratio", type=float, default=0.1)
    p.add_argument("--damage", type=parse_damage,
                   default=DEFAULT_DAMAGE,
                   help="Comma-separated ops: " + ",".join(sorted(DAMAGE_OPS)))
    p.add_argument("--include-discoloration", action="store_true",
                   help="Also enable local discoloration damage")
    p.add_argument("--noise", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Light global noise on damaged images (default on)")
    p.add_argument("--max-mask-fraction", type=float, default=0.45,
                   help="Cap on damaged fraction of each image")
    p.add_argument("--synthetic-images", type=int, default=20,
                   help="Clean synthetic scenes when no input images exist")
    p.add_argument("--overwrite", action="store_true",
                   help="Regenerate into a non-empty output folder")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    damage = args.damage
    if args.include_discoloration and "discoloration" not in damage:
        damage = damage + ("discoloration",)
    try:
        rows = build_dataset(
            input_dir=args.input, out_dir=args.out,
            variants_per_image=args.variants_per_image, size=args.size,
            seed=args.seed,
            ratios=(args.train_ratio, args.val_ratio, args.test_ratio),
            damage=damage, noise=args.noise,
            synthetic_images=args.synthetic_images,
            max_mask_fraction=args.max_mask_fraction,
            overwrite=args.overwrite)
    except (FileExistsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    counts = {split: sum(1 for row in rows if row["split"] == split)
              for split in SPLITS}
    mode = "synthetic demo" if rows and rows[0]["synthetic"] else "clean photos"
    print(f"dataset written to {args.out}/ ({mode})")
    print(f"samples: {len(rows)} total | " +
          " ".join(f"{split}={counts[split]}" for split in SPLITS))
    if rows:
        coverage = [row["mask_coverage"] for row in rows]
        print(f"mask coverage: min={min(coverage):.1%} "
              f"mean={sum(coverage) / len(coverage):.1%} "
              f"max={max(coverage):.1%}")
    print("metadata: metadata.csv + metadata.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
