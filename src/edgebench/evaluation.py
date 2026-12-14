"""Edge map evaluation with a localisation tolerance.

Follows the BSDS benchmark idea (Arbeláez et al., 2011) with one simplification: instead of the
one-to-one bipartite pixel matching of the original benchmark, a detected pixel counts as
correct when a reference edge lies within `d` pixels, and a reference pixel counts as found when
a detected pixel lies within `d` pixels. This is the usual distance-transform approximation.

Because thresholding a strength map gives nested edge sets, all thresholds are evaluated at
once from per-pixel quantities:
- a detected pixel with strength `s` is correct iff its distance to the reference is <= d,
- a reference pixel is found at threshold `t` iff the maximum strength within distance d is >= t.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage

from edgebench.methods import THRESHOLDS

PRATT_ALPHA = 1 / 9


def tolerance_px(shape: tuple[int, int], fraction: float = 0.0075) -> float:
    """BSDS default tolerance: a fraction of the image diagonal."""
    return fraction * float(np.hypot(*shape))


def _disk(radius: float) -> np.ndarray:
    r = int(np.floor(radius))
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    return x**2 + y**2 <= radius**2


def _count_at_least(values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """For each threshold t, the number of entries in `values` that are >= t."""
    values = np.sort(values)
    return len(values) - np.searchsorted(values, thresholds, side="left")


@dataclass
class ImageCounts:
    """Per-threshold counts for one image (arrays of length len(THRESHOLDS))."""

    matched_detections: np.ndarray
    detections: np.ndarray
    matched_reference: np.ndarray
    reference: np.ndarray
    pratt_sum: np.ndarray
    annotators: int = 1

    def precision_recall_f(self):
        return prf(self.matched_detections, self.detections, self.matched_reference, self.reference)

    def pratt_fom(self) -> np.ndarray:
        """Pratt's FOM: sum of 1 / (1 + alpha * d^2) over detections, over max(N_det, N_ref)."""
        reference_px = self.reference / self.annotators
        denom = np.maximum(self.detections, reference_px).astype(float)
        return np.divide(self.pratt_sum, denom, out=np.zeros_like(denom), where=denom > 0)


def prf(matched_det, det, matched_ref, ref):
    p = np.divide(matched_det, det, out=np.zeros(np.shape(det)), where=np.asarray(det) > 0)
    r = np.divide(matched_ref, ref, out=np.zeros(np.shape(ref)), where=np.asarray(ref) > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return p, r, f


def evaluate_image(
    strength: np.ndarray,
    references: list[np.ndarray],
    tolerance: float,
    thresholds: np.ndarray = THRESHOLDS,
) -> ImageCounts:
    """Counts for one strength map against one or more binary reference edge maps.

    With several annotators (BSDS), precision uses the union of references and recall is
    accumulated over all annotators, as in the BSDS benchmark.
    """
    union = np.logical_or.reduce(references)
    dist_to_ref = (
        ndimage.distance_transform_edt(~union) if union.any() else np.full(union.shape, np.inf)
    )

    detected = strength > 0
    s = strength[detected]
    d = dist_to_ref[detected]
    matched_det = _count_at_least(s[d <= tolerance], thresholds)
    det = _count_at_least(s, thresholds)

    reach = ndimage.maximum_filter(strength, footprint=_disk(tolerance), mode="constant")
    matched_ref = np.zeros(len(thresholds), int)
    ref = 0
    for r in references:
        matched_ref += _count_at_least(reach[r], thresholds)
        ref += int(r.sum())

    # Pratt's figure of merit uses the distance to the (single or merged) reference.
    order = np.argsort(s)
    weights = 1.0 / (1.0 + PRATT_ALPHA * d[order] ** 2)
    cum_from_top = np.concatenate([np.cumsum(weights[::-1])[::-1], [0.0]])
    pratt_sum = cum_from_top[np.searchsorted(s[order], thresholds, side="left")]

    return ImageCounts(
        matched_det, det, matched_ref, np.full(len(thresholds), ref), pratt_sum, len(references)
    )


def match_maps(
    edges: np.ndarray, references: list[np.ndarray], tolerance: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-pixel outcome of a binary edge map, for visualisation.

    Returns (correct detections, false detections, missed reference pixels), using the same
    distance criterion as `evaluate_image` and the union of all references.
    """
    union = np.logical_or.reduce(references)
    if union.any():
        dist_to_ref = ndimage.distance_transform_edt(~union)
    else:
        dist_to_ref = np.full(union.shape, np.inf)
    if edges.any():
        dist_to_det = ndimage.distance_transform_edt(~edges)
    else:
        dist_to_det = np.full(edges.shape, np.inf)
    correct = edges & (dist_to_ref <= tolerance)
    return correct, edges & ~correct, union & (dist_to_det > tolerance)


@dataclass
class DatasetScores:
    ods_f: float
    ods_threshold: float
    ods_precision: float
    ods_recall: float
    ois_f: float
    pr_curve: pd.DataFrame
    per_image_best_f: np.ndarray
    mean_pratt_at_ods: float


def aggregate(counts: list[ImageCounts], thresholds: np.ndarray = THRESHOLDS) -> DatasetScores:
    """ODS (one threshold for the whole dataset) and OIS (best threshold per image)."""
    md = np.sum([c.matched_detections for c in counts], axis=0)
    dt = np.sum([c.detections for c in counts], axis=0)
    mr = np.sum([c.matched_reference for c in counts], axis=0)
    rf = np.sum([c.reference for c in counts], axis=0)
    p, r, f = prf(md, dt, mr, rf)
    best = int(np.argmax(f))

    per_image_f = np.array([c.precision_recall_f()[2] for c in counts])
    best_per_image = per_image_f.argmax(axis=1)
    picked = list(zip(counts, best_per_image, strict=True))
    _, _, ois_f = prf(
        sum(c.matched_detections[i] for c, i in picked),
        sum(c.detections[i] for c, i in picked),
        sum(c.matched_reference[i] for c, i in picked),
        sum(c.reference[i] for c, i in picked),
    )
    pratt = np.array([c.pratt_fom()[best] for c in counts])

    return DatasetScores(
        ods_f=float(f[best]),
        ods_threshold=float(thresholds[best]),
        ods_precision=float(p[best]),
        ods_recall=float(r[best]),
        ois_f=float(ois_f),
        pr_curve=pd.DataFrame({"threshold": thresholds, "precision": p, "recall": r, "f": f}),
        per_image_best_f=per_image_f[np.arange(len(counts)), best_per_image],
        mean_pratt_at_ods=float(pratt.mean()),
    )
