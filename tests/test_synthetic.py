import numpy as np
import pytest

from edgebench.synthetic import NOISE_LEVELS, add_noise, label_edges, make_synthetic


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_make_synthetic_is_deterministic_and_valid(index):
    img_a, ref_a = make_synthetic(index, seed=5)
    img_b, ref_b = make_synthetic(index, seed=5)
    assert np.array_equal(img_a, img_b) and np.array_equal(ref_a, ref_b)
    assert img_a.dtype == np.float32 and ref_a.dtype == bool
    assert img_a.min() >= 0 and img_a.max() <= 1
    assert ref_a.any()

    other, _ = make_synthetic(index, seed=6)
    assert not np.array_equal(img_a, other)


def test_label_edges_are_one_pixel_wide():
    labels = np.zeros((10, 10), np.int32)
    labels[:, 5:] = 1
    edges = label_edges(labels)
    assert np.array_equal(np.flatnonzero(edges.any(axis=0)), [4])
    assert edges.sum() == 10
    assert not label_edges(np.ones((5, 5), np.int32)).any()


@pytest.mark.parametrize("kind", list(NOISE_LEVELS))
def test_noise_keeps_range_and_is_reproducible(kind):
    image, _ = make_synthetic(0)
    level = NOISE_LEVELS[kind][-1]
    a = add_noise(image, kind, level, np.random.default_rng(3))
    b = add_noise(image, kind, level, np.random.default_rng(3))
    assert a.dtype == np.float32 and a.shape == image.shape
    assert a.min() >= 0 and a.max() <= 1
    assert np.array_equal(a, b)
    assert not np.array_equal(a, image)


def test_salt_pepper_corrupts_requested_fraction():
    image = np.full((200, 200), 0.5, np.float32)
    noisy = add_noise(image, "salt_pepper", 0.05, np.random.default_rng(0))
    assert set(np.unique(noisy)) <= {0.0, 0.5, 1.0}
    assert (noisy != 0.5).mean() == pytest.approx(0.05, abs=0.01)


def test_salt_pepper_on_rgb_corrupts_whole_pixels():
    image = np.full((50, 50, 3), 0.5, np.float32)
    noisy = add_noise(image, "salt_pepper", 0.1, np.random.default_rng(0))
    changed = (noisy != 0.5).any(axis=2)
    assert changed.any()
    assert ((noisy != 0.5).all(axis=2) == changed).all()


def test_unknown_noise_raises():
    with pytest.raises(ValueError):
        add_noise(np.zeros((4, 4), np.float32), "poisson", 0.1, np.random.default_rng(0))
