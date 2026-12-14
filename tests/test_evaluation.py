import warnings

import numpy as np
import pytest

from edgebench.evaluation import aggregate, evaluate_image, match_maps, tolerance_px
from edgebench.methods import THRESHOLDS


def vertical_line(col: int, size: int = 40) -> np.ndarray:
    line = np.zeros((size, size), bool)
    line[:, col] = True
    return line


def test_perfect_detection_scores_one_everywhere():
    ref = vertical_line(20)
    counts = evaluate_image(ref.astype(np.float32), [ref], tolerance=1.0)
    p, r, f = counts.precision_recall_f()
    assert np.allclose(p, 1) and np.allclose(r, 1) and np.allclose(f, 1)


def test_empty_detection_gives_zeros_without_warnings():
    ref = vertical_line(20)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        counts = evaluate_image(np.zeros(ref.shape, np.float32), [ref], tolerance=1.0)
        p, r, f = counts.precision_recall_f()
        pratt = counts.pratt_fom()
    for x in (p, r, f, pratt):
        assert np.isfinite(x).all() and (x == 0).all()


def test_shifted_detection_depends_on_tolerance():
    ref = vertical_line(20)
    shifted = vertical_line(21).astype(np.float32)
    _, _, f_loose = evaluate_image(shifted, [ref], tolerance=2.0).precision_recall_f()
    _, _, f_tight = evaluate_image(shifted, [ref], tolerance=0.5).precision_recall_f()
    assert np.allclose(f_loose, 1)
    assert (f_tight == 0).all()


def test_pratt_fom_matches_formula():
    ref = vertical_line(20)
    perfect = evaluate_image(ref.astype(np.float32), [ref], tolerance=2.0).pratt_fom()
    assert np.allclose(perfect, 1)

    shifted = evaluate_image(vertical_line(21).astype(np.float32), [ref], tolerance=2.0)
    assert np.allclose(shifted.pratt_fom(), 1 / (1 + 1 / 9))


def test_pratt_fom_penalises_extra_detections():
    ref = vertical_line(10)
    detection = (ref | vertical_line(30)).astype(np.float32)
    fom = evaluate_image(detection, [ref], tolerance=2.0).pratt_fom()
    far = 1 / (1 + 20**2 / 9)  # second line is 20 px from the reference
    assert fom[0] == pytest.approx((1 + far) / 2)


def test_ois_is_at_least_ods():
    rng = np.random.default_rng(1)
    counts = []
    for _ in range(5):
        ref = rng.random((40, 40)) < 0.05
        strength = rng.random((40, 40)) * (ref | (rng.random((40, 40)) < 0.05))
        counts.append(evaluate_image(strength.astype(np.float32), [ref], tolerance=1.5))
    scores = aggregate(counts)
    assert scores.ois_f >= scores.ods_f - 1e-12
    assert 0 < scores.ods_f <= 1
    assert scores.ods_threshold in THRESHOLDS
    assert len(scores.per_image_best_f) == 5


def test_tolerance_scales_with_diagonal():
    assert tolerance_px((300, 400)) == pytest.approx(0.0075 * 500)


def test_match_maps_agrees_with_counts():
    rng = np.random.default_rng(1)
    ref = np.zeros((40, 40), bool)
    ref[20, 5:35] = True
    edges = rng.random((40, 40)) < 0.05
    edges[21, 5:30] = True
    correct, false, missed = match_maps(edges, [ref], 2.0)
    counts = evaluate_image(edges.astype(np.float32), [ref], 2.0, thresholds=np.array([0.5]))
    assert correct.sum() == counts.matched_detections[0]
    assert (correct | false).sum() == edges.sum()
    assert not (correct & false).any()
    assert ref.sum() - missed.sum() == counts.matched_reference[0]
