import numpy as np
import pytest

from edgebench.methods import (
    METHODS,
    gradient,
    log_strength,
    non_max_suppression,
    zero_crossing_strength,
)

CLASSICAL = [name for name, m in METHODS.items() if m.classical]


def step_image(size: int = 64) -> np.ndarray:
    image = np.full((size, size), 0.2, np.float32)
    image[:, size // 2 :] = 0.8
    return image


@pytest.mark.parametrize("name", CLASSICAL)
@pytest.mark.parametrize("channels", [None, 3])
def test_output_is_float32_map_in_unit_range(name, channels):
    rng = np.random.default_rng(0)
    shape = (48, 40) if channels is None else (48, 40, channels)
    out = METHODS[name](rng.random(shape).astype(np.float32))
    assert out.dtype == np.float32
    assert out.shape == (48, 40)
    assert out.min() >= 0 and out.max() <= 1


@pytest.mark.parametrize("name", CLASSICAL)
def test_constant_image_has_no_edges(name):
    assert not METHODS[name](np.full((32, 32), 0.5, np.float32)).any()


@pytest.mark.parametrize("name", CLASSICAL)
def test_vertical_step_gives_thin_response_at_step(name):
    # LoG leaves a tiny spurious crossing in the far tail of the response; ignore it.
    inner = METHODS[name](step_image())[8:-8] > 0.05
    cols = np.flatnonzero(inner.any(axis=0))
    assert cols.min() >= 30 and cols.max() <= 33
    assert (inner.sum(axis=1) <= 2).all()
    assert inner.any(axis=1).all()


@pytest.mark.parametrize("name", ["prewitt", "sobel", "scharr"])
def test_unsmoothed_gradient_gives_single_column(name):
    out = METHODS[name](step_image(), sigma=0.0)
    assert ((out[8:-8] > 0).sum(axis=1) == 1).all()


def test_roberts_gradient_points_along_intensity_increase():
    ramp = np.tile(np.arange(8, dtype=np.float32), (8, 1))
    inner = (slice(2, -2), slice(2, -2))

    gx, gy = gradient(ramp, "roberts")
    assert gx[inner].min() > 0
    assert abs(gy[inner]).max() < 1e-6

    gx, gy = gradient(ramp.T.copy(), "roberts")
    assert gy[inner].min() > 0
    assert abs(gx[inner]).max() < 1e-6


@pytest.mark.parametrize(
    ("theta", "ridge"),
    [
        (0.0, [(4, 3), (4, 4), (4, 5)]),
        (np.pi / 2, [(3, 4), (4, 4), (5, 4)]),
        (np.pi / 4, [(3, 3), (4, 4), (5, 5)]),
        (3 * np.pi / 4, [(3, 5), (4, 4), (5, 3)]),
    ],
)
def test_non_max_suppression_follows_normal_direction(theta, ridge):
    magnitude = np.zeros((9, 9), np.float32)
    for (r, c), v in zip(ridge, [1.0, 2.0, 1.0], strict=True):
        magnitude[r, c] = v
    out = non_max_suppression(magnitude, np.full(magnitude.shape, theta))
    assert np.count_nonzero(out) == 1 and out[4, 4] == 2.0


def test_zero_crossing_marks_pixel_with_smaller_response():
    response = np.array([[2.0, 1.0, -3.0, -4.0]] * 3, np.float32)
    out = zero_crossing_strength(response)
    assert (out[:, 1] == 1.0).all()
    assert np.count_nonzero(out) == 3


def test_log_requires_positive_sigma():
    with pytest.raises(ValueError):
        log_strength(step_image(), 0.0)
    with pytest.raises(ValueError):
        log_strength(step_image(), -1.0)
