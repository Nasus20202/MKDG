"""Edge detectors.

Every detector maps an image to an *edge strength map* in [0, 1]. Thresholding that map at `t`
gives the binary edge map of the detector for threshold `t`, so all methods can be evaluated
with the same threshold sweep. Maps are already thin (non-maximum suppression or zero crossings).
"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from skimage.filters import apply_hysteresis_threshold

THRESHOLDS = np.linspace(0.01, 0.99, 99)

KERNELS = {
    "prewitt": np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32),
    "sobel": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32),
    "scharr": np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], np.float32),
}


def to_gray(image: np.ndarray) -> np.ndarray:
    """Float32 grayscale in [0, 1] from an RGB or grayscale float image."""
    if image.ndim == 2:
        return image.astype(np.float32)
    return (image[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.float32)


def smooth(gray: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return gray
    return ndimage.gaussian_filter(gray, sigma, mode="reflect")


def normalize(x: np.ndarray) -> np.ndarray:
    peak = float(x.max())
    return (x / peak).astype(np.float32) if peak > 0 else np.zeros_like(x, np.float32)


def gradient(gray: np.ndarray, operator: str) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal and vertical derivative estimates (gx, gy) for a gradient operator."""
    if operator == "roberts":
        # Roberts cross differences along the two diagonals, rotated back to x/y axes.
        padded = np.pad(gray, ((0, 1), (0, 1)), mode="edge")
        d1 = padded[:-1, :-1] - padded[1:, 1:]
        d2 = padded[:-1, 1:] - padded[1:, :-1]
        return (d2 - d1) / 2, -(d1 + d2) / 2
    kx = KERNELS[operator]
    gx = cv2.filter2D(gray, cv2.CV_32F, kx, borderType=cv2.BORDER_REFLECT)
    gy = cv2.filter2D(gray, cv2.CV_32F, kx.T, borderType=cv2.BORDER_REFLECT)
    return gx, gy


def non_max_suppression(magnitude: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Keep pixels that are local maxima of `magnitude` along the normal direction `theta`.

    `theta` is measured from the column axis towards the row axis (rows grow downwards),
    i.e. theta = arctan2(gy, gx) with gy the derivative along rows.
    """
    angle = np.rad2deg(theta) % 180
    sector = ((angle + 22.5) // 45).astype(int) % 4
    offsets = [(0, 1), (1, 1), (1, 0), (1, -1)]  # (d_row, d_col) for 0, 45, 90, 135 degrees

    padded = np.pad(magnitude, 1, mode="constant")
    h, w = magnitude.shape
    keep = np.zeros_like(magnitude, dtype=bool)
    for s, (dr, dc) in enumerate(offsets):
        fwd = padded[1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w]
        bwd = padded[1 - dr : 1 - dr + h, 1 - dc : 1 - dc + w]
        keep |= (sector == s) & (magnitude >= fwd) & (magnitude > bwd)
    return np.where(keep, magnitude, 0).astype(np.float32)


def thin_edge_map(prob: np.ndarray) -> np.ndarray:
    """NMS for a soft edge map (network output), as done before BSDS evaluation of CNNs.

    The edge normal is estimated from second derivatives of the smoothed map, following
    the `edgeOrient` routine of Dollár's Structured Edge toolbox.
    """
    e = ndimage.gaussian_filter(prob, 2.0)
    oy, ox = np.gradient(e)
    _, oxx = np.gradient(ox)
    oyy, oxy = np.gradient(oy)
    theta = np.arctan(oyy * np.sign(-oxy) / (oxx + 1e-5)) % np.pi
    return non_max_suppression(prob, theta)


def gradient_strength(gray: np.ndarray, operator: str, sigma: float) -> np.ndarray:
    gx, gy = gradient(smooth(gray, sigma), operator)
    magnitude = np.hypot(gx, gy)
    return normalize(non_max_suppression(magnitude, np.arctan2(gy, gx)))


def zero_crossing_strength(response: np.ndarray) -> np.ndarray:
    """Zero crossings of a second-derivative response, weighted by the jump across the crossing.

    The crossing is marked on the pixel with the smaller absolute response, which keeps it
    one pixel wide.
    """
    strength = np.zeros_like(response, np.float32)
    for axis in (0, 1):
        a = response.take(range(response.shape[axis] - 1), axis=axis)
        b = response.take(range(1, response.shape[axis]), axis=axis)
        crossing = (a * b) < 0
        jump = np.where(crossing, np.abs(a - b), 0)
        on_a = crossing & (np.abs(a) <= np.abs(b))
        index_a = [slice(None)] * 2
        index_b = [slice(None)] * 2
        index_a[axis] = slice(0, -1)
        index_b[axis] = slice(1, None)
        strength[tuple(index_a)] = np.maximum(strength[tuple(index_a)], np.where(on_a, jump, 0))
        strength[tuple(index_b)] = np.maximum(strength[tuple(index_b)], np.where(~on_a, jump, 0))
    return normalize(strength)


def laplacian_strength(gray: np.ndarray, sigma: float) -> np.ndarray:
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
    response = cv2.filter2D(smooth(gray, sigma), cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT)
    return zero_crossing_strength(response)


def log_strength(gray: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        raise ValueError("LoG needs sigma > 0")
    response = ndimage.gaussian_laplace(gray, sigma, mode="reflect")
    return zero_crossing_strength(response)


def canny_binary(gray: np.ndarray, sigma: float, high: float, low_ratio: float = 0.4) -> np.ndarray:
    """Canny edge map for a single (high) threshold, as it would be used in practice."""
    return apply_hysteresis_threshold(
        gradient_strength(gray, "sobel", sigma), low_ratio * high, high
    )


def canny_strength(gray: np.ndarray, sigma: float, low_ratio: float = 0.4) -> np.ndarray:
    """Canny: Sobel gradient after Gaussian smoothing, NMS and hysteresis thresholding.

    Hysteresis makes the output a binary map per threshold. Since the edge sets shrink as the
    high threshold grows, the strength of a pixel is the highest threshold at which it survives.
    """
    nms = gradient_strength(gray, "sobel", sigma)
    strength = np.zeros_like(nms)
    for t in THRESHOLDS:
        strength[apply_hysteresis_threshold(nms, low_ratio * t, t)] = t
    return strength


@dataclass(frozen=True)
class Method:
    name: str
    label: str
    default_sigma: float
    run: Callable[[np.ndarray, float], np.ndarray]
    classical: bool = True

    def __call__(self, image: np.ndarray, sigma: float | None = None) -> np.ndarray:
        """Edge strength map for an RGB or grayscale float image in [0, 1]."""
        s = self.default_sigma if sigma is None else sigma
        return self.run(to_gray(image) if self.classical else image, s)


def _gradient_method(operator: str, label: str) -> Method:
    return Method(operator, label, 1.0, lambda g, s: gradient_strength(g, operator, s))


METHODS: dict[str, Method] = {
    m.name: m
    for m in [
        _gradient_method("roberts", "Roberts"),
        _gradient_method("prewitt", "Prewitt"),
        _gradient_method("sobel", "Sobel"),
        _gradient_method("scharr", "Scharr"),
        Method("laplacian", "Laplasjan", 0.0, laplacian_strength),
        Method("log", "LoG", 2.0, log_strength),
        Method("canny", "Canny", 1.0, canny_strength),
    ]
}


def register_teed() -> None:
    """Add the TEED network to METHODS (imports torch, so it is opt-in)."""
    from edgebench.teed import teed_strength

    METHODS["teed"] = Method(
        "teed", "TEED", 0.0, lambda img, _s: thin_edge_map(teed_strength(img)), classical=False
    )


def binarize(strength: np.ndarray, threshold: float) -> np.ndarray:
    return strength >= threshold
