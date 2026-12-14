"""Synthetic test images with exactly known edges, and noise models.

Each image is a piecewise-constant label map rendered to intensities. Reference edges are
pixels whose 4-neighbour has a different label. Some images add a smooth illumination ramp or a
fine texture inside regions, which make detection harder but do not create reference edges.
"""

import numpy as np
from skimage import draw

SIZE = 256


def _labels_shapes(rng: np.random.Generator) -> np.ndarray:
    labels = np.zeros((SIZE, SIZE), np.int32)
    for k in range(1, rng.integers(4, 8)):
        cy, cx = rng.integers(30, SIZE - 30, size=2)
        match rng.integers(3):
            case 0:
                rr, cc = draw.disk((cy, cx), rng.integers(15, 50), shape=labels.shape)
            case 1:
                h, w = rng.integers(20, 90, size=2)
                rr, cc = draw.rectangle(
                    (cy - h // 2, cx - w // 2), extent=(h, w), shape=labels.shape
                )
            case _:
                pts = np.array([cy, cx]) + rng.integers(-55, 55, size=(3, 2))
                rr, cc = draw.polygon(pts[:, 0], pts[:, 1], shape=labels.shape)
        labels[rr, cc] = k
    return labels


def _labels_fields(rng: np.random.Generator) -> np.ndarray:
    """Straight random cuts through the image, resembling a parcel map."""
    yy, xx = np.mgrid[:SIZE, :SIZE]
    labels = np.zeros((SIZE, SIZE), np.int32)
    for i in range(rng.integers(3, 6)):
        angle = rng.uniform(0, np.pi)
        offset = rng.uniform(-SIZE / 3, SIZE / 3)
        side = (np.cos(angle) * (xx - SIZE / 2) + np.sin(angle) * (yy - SIZE / 2)) > offset
        labels += side.astype(np.int32) << i
    return labels


def make_synthetic(index: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (grayscale image in [0, 1], boolean reference edge map) for image `index`."""
    rng = np.random.default_rng([seed, index])
    labels = _labels_shapes(rng) if index % 2 == 0 else _labels_fields(rng)

    ids = np.unique(labels)
    levels = rng.permutation(np.linspace(0.15, 0.85, len(ids)))
    # Neighbouring regions must differ in intensity, otherwise their boundary is not visible.
    image = levels[np.searchsorted(ids, labels)]

    variant = index % 4
    if variant in (2, 3):
        yy, xx = np.mgrid[:SIZE, :SIZE] / SIZE
        a, b = rng.uniform(-0.15, 0.15, size=2)
        image = image + a * (xx - 0.5) + b * (yy - 0.5)
    if variant == 3:
        yy, xx = np.mgrid[:SIZE, :SIZE]
        image = image + 0.03 * np.sin(2 * np.pi * (xx + yy) / rng.uniform(4, 8))

    return np.clip(image, 0, 1).astype(np.float32), label_edges(labels)


def label_edges(labels: np.ndarray) -> np.ndarray:
    """One-pixel-wide boundaries of a label map.

    A pixel is marked when its right or lower neighbour has a different label, so each boundary
    is drawn on one side only (find_boundaries would mark both sides, giving 2-pixel lines).
    """
    edges = np.zeros(labels.shape, bool)
    edges[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    edges[:-1, :] |= labels[:-1, :] != labels[1:, :]
    return edges


NOISE_LEVELS: dict[str, list[float]] = {
    "gaussian": [0.02, 0.05, 0.1],  # standard deviation
    "salt_pepper": [0.01, 0.05, 0.1],  # fraction of corrupted pixels
    "speckle": [0.05, 0.1, 0.2],  # variance of the multiplicative noise
}


def add_noise(image: np.ndarray, kind: str, level: float, rng: np.random.Generator) -> np.ndarray:
    match kind:
        case "gaussian":
            noisy = image + rng.normal(0, level, image.shape)
        case "salt_pepper":
            noisy = image.copy()
            mask = rng.random(image.shape[:2]) < level
            values = rng.integers(0, 2, size=int(mask.sum())).astype(np.float32)
            noisy[mask] = values[:, None] if image.ndim == 3 else values
        case "speckle":
            noisy = image * (1 + rng.normal(0, np.sqrt(level), image.shape))
        case _:
            raise ValueError(f"unknown noise type: {kind}")
    return np.clip(noisy, 0, 1).astype(np.float32)
