"""The four experiments from the specification. Each one writes CSV files to `results/`."""

import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from edgebench import data
from edgebench import methods as M
from edgebench.evaluation import aggregate, evaluate_image, tolerance_px
from edgebench.synthetic import NOISE_LEVELS, add_noise

RESULTS_DIR = data.ROOT / "results"
EVALUATED = ["synthetic", "bsds", "ortho", "sentinel2", "sonar"]
NOISE_DATASETS = ["synthetic", "bsds"]
SIGMAS = [0.0, 1.0, 2.0, 3.0]
SYNTHETIC_TOLERANCE = 2.0


@dataclass(frozen=True)
class Condition:
    method: str
    sigma: float | None = None
    noise: str = "none"
    level: float = 0.0


def _tolerance(dataset: str, shape: tuple[int, int]) -> float:
    return SYNTHETIC_TOLERANCE if dataset == "synthetic" else tolerance_px(shape)


def _noisy(image: np.ndarray, index: int, cond: Condition) -> np.ndarray:
    if cond.noise == "none":
        return image
    kind = list(NOISE_LEVELS).index(cond.noise)
    level = NOISE_LEVELS[cond.noise].index(cond.level)
    # Seed depends on the image and noise setting only, so every method sees the same image.
    rng = np.random.default_rng([data.SEED, index, kind, level])
    return add_noise(image, cond.noise, cond.level, rng)


def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    M.register_teed()


def _evaluate_one(args):
    dataset, index, sample, cond = args
    strength = M.METHODS[cond.method](_noisy(sample.image, index, cond), cond.sigma)
    return evaluate_image(strength, sample.references, _tolerance(dataset, sample.image.shape[:2]))


def run_conditions(
    dataset: str, conditions: list[Condition], pool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every condition on one dataset; returns (summary rows, PR curves)."""
    samples = list(data.DATASETS[dataset][1]())
    rows, curves = [], []
    for cond in tqdm(conditions, desc=dataset, leave=False):
        jobs = [(dataset, i, s, cond) for i, s in enumerate(samples)]
        scores = aggregate(list(pool.map(_evaluate_one, jobs)))
        sigma = M.METHODS[cond.method].default_sigma if cond.sigma is None else cond.sigma
        key = {
            "dataset": dataset,
            "method": cond.method,
            "sigma": sigma,
            "noise": cond.noise,
            "level": cond.level,
        }
        rows.append(
            key
            | {
                "ods_f": scores.ods_f,
                "ods_threshold": scores.ods_threshold,
                "precision": scores.ods_precision,
                "recall": scores.ods_recall,
                "ois_f": scores.ois_f,
                "pratt_fom": scores.mean_pratt_at_ods,
                "n_images": len(samples),
            }
        )
        curves.append(scores.pr_curve.assign(**key))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def _pool() -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=os.cpu_count(), initializer=_init_worker)


def _save(df: pd.DataFrame, name: str) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / name, index=False, float_format="%.4f")


def baseline() -> None:
    """Experiment 1: all methods with default parameters on all datasets."""
    M.register_teed()
    conditions = [Condition(m) for m in M.METHODS]
    with _pool() as pool:
        results = [run_conditions(d, conditions, pool) for d in EVALUATED]
    _save(pd.concat([r[0] for r in results]), "baseline.csv")
    _save(pd.concat([r[1] for r in results]), "baseline_pr.csv")
    _save(trivial_reference(), "trivial.csv")


def trivial_reference() -> pd.DataFrame:
    """Scores of a "detector" that marks every pixel as an edge.

    With a tolerance radius, such a map has recall 1 and precision equal to the fraction of
    pixels lying near a reference edge. It shows how much of a dataset's F-measure can be
    reached without detecting anything.
    """
    rows = []
    for dataset in EVALUATED:
        counts = [
            evaluate_image(
                np.ones(s.image.shape[:2], np.float32),
                s.references,
                _tolerance(dataset, s.image.shape[:2]),
            )
            for s in data.DATASETS[dataset][1]()
        ]
        scores = aggregate(counts)
        rows.append({"dataset": dataset, "f": scores.ods_f, "precision": scores.ods_precision})
    return pd.DataFrame(rows)


def noise() -> None:
    """Experiment 2: robustness to Gaussian, salt-and-pepper and speckle noise."""
    M.register_teed()
    conditions = [Condition(m) for m in M.METHODS] + [
        Condition(m, noise=kind, level=level)
        for kind, levels in NOISE_LEVELS.items()
        for level in levels
        for m in M.METHODS
    ]
    with _pool() as pool:
        summary = pd.concat([run_conditions(d, conditions, pool)[0] for d in NOISE_DATASETS])
    _save(summary, "noise.csv")


def smoothing() -> None:
    """Experiment 3: influence of the Gaussian pre-smoothing sigma on the classical methods.

    Run on clean images of every dataset and on images with medium Gaussian noise.
    LoG is undefined for sigma = 0, so its smallest sigma is 0.5.
    """
    conditions = [
        Condition(name, max(s, 0.5) if name == "log" else s)
        for name, method in M.METHODS.items()
        if method.classical
        for s in SIGMAS
    ]
    noisy = [Condition(c.method, c.sigma, "gaussian", 0.05) for c in conditions]
    with _pool() as pool:
        clean = [run_conditions(d, conditions, pool)[0] for d in EVALUATED]
        with_noise = [run_conditions(d, noisy, pool)[0] for d in NOISE_DATASETS]
    _save(pd.concat(clean + with_noise), "smoothing.csv")


def timing(repeats: int = 3) -> None:
    """Experiment 4: mean time per BSDS image (481x321), single CPU thread for every method.

    Times include producing a binary edge map at one threshold. For Canny this is a single
    hysteresis pass; the strength map used in evaluation needs one pass per threshold and
    would overstate its cost.
    """
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    M.register_teed()
    images = [s.image for s in data.load_bsds()]
    rows = []
    for name, method in tqdm(M.METHODS.items(), desc="timing"):
        if name == "canny":

            def detect(image, s=method.default_sigma):
                return M.canny_binary(M.to_gray(image), s, 0.3)
        else:

            def detect(image, method=method):
                return M.binarize(method(image), 0.3)

        detect(images[0])  # warm-up (model loading, caches)
        per_image = []
        for image in images:
            runs = []
            for _ in range(repeats):
                start = time.perf_counter()
                detect(image)
                runs.append(time.perf_counter() - start)
            per_image.append(min(runs))
        rows.append(
            {
                "method": name,
                "mean_ms": 1000 * np.mean(per_image),
                "std_ms": 1000 * np.std(per_image),
                "n_images": len(images),
            }
        )
    _save(pd.DataFrame(rows), "timing.csv")


EXPERIMENTS = {"baseline": baseline, "noise": noise, "smoothing": smoothing, "timing": timing}
