"""Smoke tests for make_dataset.py. No PyTorch needed.

Run with `python tests/test_make_dataset.py` or `python -m pytest tests/`.
"""
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_dataset import build_dataset, main, parse_damage  # noqa: E402


def _read_metadata(out: Path):
    with (out / "metadata.csv").open(newline="", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    jsonl_rows = [json.loads(line) for line in
                  (out / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(csv_rows) == len(jsonl_rows)
    return jsonl_rows


def test_synthetic_demo_structure_and_metadata():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "dataset"
        rows = build_dataset(input_dir=None, out_dir=out,
                             variants_per_image=2, size=32, seed=7,
                             synthetic_images=10,
                             damage=("scratches", "discoloration"))
        assert len(rows) == 20
        for split in ("train", "val", "test"):
            for kind in ("clean", "damaged", "mask"):
                assert (out / split / kind).is_dir()
        assert {row["split"] for row in rows} == {"train", "val", "test"}
        for row in rows:
            assert row["synthetic"] is True
            assert 0 < row["mask_coverage"] <= 0.45
            assert row["damage_ops"]
            for key in ("clean_path", "damaged_path", "mask_path"):
                path = out / row[key]
                assert path.is_file()
                with Image.open(path) as img:
                    assert img.size == (32, 32)
            mask = np.asarray(Image.open(out / row["mask_path"]))
            assert set(np.unique(mask)) <= {0, 255}
        assert _read_metadata(out) == rows


def test_split_is_by_source_no_leakage():
    with tempfile.TemporaryDirectory() as tmp:
        clean_dir = Path(tmp) / "clean"
        clean_dir.mkdir()
        rng = np.random.default_rng(0)
        for i in range(10):
            arr = (rng.random((40, 56, 3)) * 255).astype(np.uint8)
            Image.fromarray(arr).save(clean_dir / f"photo {i}.png")
        out = Path(tmp) / "dataset"
        rows = build_dataset(input_dir=str(clean_dir), out_dir=out,
                             variants_per_image=3, size=32, seed=42)
        assert len(rows) == 30
        split_by_source = {}
        for row in rows:
            assert row["synthetic"] is False
            previous = split_by_source.setdefault(row["source_index"],
                                                  row["split"])
            assert previous == row["split"], "variant leaked across splits"
        assert set(split_by_source.values()) == {"train", "val", "test"}


def test_deterministic_and_overwrite_guard():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "dataset"
        first = build_dataset(input_dir=None, out_dir=out,
                              variants_per_image=1, size=32, seed=3,
                              synthetic_images=5)
        try:
            build_dataset(input_dir=None, out_dir=out,
                          variants_per_image=1, size=32, seed=3,
                          synthetic_images=5)
        except FileExistsError:
            pass
        else:
            raise AssertionError("expected FileExistsError without overwrite")
        second = build_dataset(input_dir=None, out_dir=out,
                               variants_per_image=1, size=32, seed=3,
                               synthetic_images=5, overwrite=True)
        assert first == second


def test_cli_and_damage_parsing():
    assert parse_damage("scratches, discoloration") == (
        "scratches", "discoloration")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "demo"
        code = main(["--out", str(out), "--synthetic-images", "6",
                     "--variants-per-image", "1", "--size", "32",
                     "--include-discoloration", "--no-noise"])
        assert code == 0
        rows = _read_metadata(out)
        assert len(rows) == 6
        assert all(row["noise"] is False for row in rows)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS {name}")
    print("all make_dataset tests passed")
