"""Pure-NumPy tests: run anywhere with `python -m pytest tests/` or
plain `python tests/test_damage.py`."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.damage import make_damage, synthetic_clean_image  # noqa: E402


def test_shapes_and_ranges():
    rng = np.random.default_rng(0)
    clean = synthetic_clean_image(64, rng)
    damaged, mask = make_damage(clean, rng)
    assert clean.shape == damaged.shape == (64, 64, 3)
    assert mask.shape == (64, 64)
    assert damaged.min() >= 0 and damaged.max() <= 1
    assert set(np.unique(mask)) <= {0.0, 1.0}


def test_mask_not_empty_not_full():
    rng = np.random.default_rng(1)
    for _ in range(20):
        clean = synthetic_clean_image(96, rng)
        _, mask = make_damage(clean, rng)
        assert 0.001 < mask.mean() <= 0.45


def test_healthy_pixels_unchanged_without_noise():
    rng = np.random.default_rng(2)
    clean = synthetic_clean_image(64, rng)
    damaged, mask = make_damage(clean, rng, noise=False)
    healthy = mask == 0
    assert np.allclose(damaged[healthy], clean[healthy])


def test_deterministic_with_seed():
    a_clean = synthetic_clean_image(64, np.random.default_rng(3))
    b_clean = synthetic_clean_image(64, np.random.default_rng(3))
    a_dmg, a_mask = make_damage(a_clean, np.random.default_rng(4))
    b_dmg, b_mask = make_damage(b_clean, np.random.default_rng(4))
    assert np.array_equal(a_mask, b_mask)
    assert np.allclose(a_dmg, b_dmg)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS {name}")
    print("all damage tests passed")
