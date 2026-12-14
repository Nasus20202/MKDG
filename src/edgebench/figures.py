"""Figures and tables for the report, generated from the CSV files in `results/`.

Figures go to `docs/report/figures/`, tables (as CSV read by Typst) to `docs/report/tables/`.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from edgebench import data
from edgebench import methods as M
from edgebench.experiments import EVALUATED, RESULTS_DIR
from edgebench.synthetic import NOISE_LEVELS, add_noise

REPORT_DIR = data.ROOT / "docs" / "report"
FIG_DIR = REPORT_DIR / "figures"
TAB_DIR = REPORT_DIR / "tables"

ADRIATIC_STRONG_SIGMA = 4.0
NOISE_LABELS = {
    "gaussian": "Szum gaussowski",
    "salt_pepper": "Szum sól i pieprz",
    "speckle": "Szum multiplikatywny (speckle)",
}
NOISE_PARAM = {
    "gaussian": "odchylenie std.",
    "salt_pepper": "udział pikseli",
    "speckle": "wariancja",
}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.dpi": 200,
    }
)


COMMA = FuncFormatter(lambda x, _pos: f"{x:g}".replace(".", ","))


def _comma_axes(fig) -> None:
    """Polish decimal comma on all numeric axes."""
    for ax in fig.axes:
        ax.xaxis.set_major_formatter(COMMA)
        ax.yaxis.set_major_formatter(COMMA)


def _labels() -> dict[str, str]:
    M.register_teed()
    return {name: m.label for name, m in M.METHODS.items()}


def _style(method: str) -> dict:
    """Gradient operators share a colour family, so the plots stay readable with 8 lines."""
    styles = {
        "roberts": ("#9ecae1", "-"),
        "prewitt": ("#6baed6", "-"),
        "sobel": ("#3182bd", "-"),
        "scharr": ("#08519c", "-"),
        "laplacian": ("#fd8d3c", "--"),
        "log": ("#d94801", "--"),
        "canny": ("#31a354", "-."),
        "teed": ("#756bb1", ":"),
    }
    color, ls = styles[method]
    return {"color": color, "linestyle": ls, "linewidth": 1.4}


def _dataset_label(key: str) -> str:
    return data.DATASETS[key][0]


def table_baseline() -> None:
    df = pd.read_csv(RESULTS_DIR / "baseline.csv")
    labels = _labels()
    df["method"] = df["method"].map(labels)
    df["dataset"] = df["dataset"].map(_dataset_label)
    cols = [
        "dataset",
        "method",
        "ods_f",
        "ois_f",
        "precision",
        "recall",
        "ods_threshold",
        "pratt_fom",
    ]
    df[cols].to_csv(TAB_DIR / "baseline.csv", index=False, float_format="%.3f")

    wide = df.pivot(index="method", columns="dataset", values="ods_f")
    wide = wide.loc[list(labels.values()), [_dataset_label(d) for d in EVALUATED]]
    trivial = pd.read_csv(RESULTS_DIR / "trivial.csv").set_index("dataset")["f"]
    wide.loc["Wszystkie piksele"] = [trivial[d] for d in EVALUATED]
    wide.reset_index().to_csv(TAB_DIR / "ods_by_dataset.csv", index=False, float_format="%.3f")


def table_timing() -> None:
    df = pd.read_csv(RESULTS_DIR / "timing.csv")
    df["method"] = df["method"].map(_labels())
    df.to_csv(TAB_DIR / "timing.csv", index=False, float_format="%.1f")


def figure_pr_curves() -> None:
    curves = pd.read_csv(RESULTS_DIR / "baseline_pr.csv")
    labels = _labels()
    fig, grid = plt.subplots(2, 3, figsize=(9, 6.2))
    axes = grid.flat
    for ax, dataset in zip(axes, EVALUATED, strict=False):
        sub = curves[curves["dataset"] == dataset]
        for method, label in labels.items():
            c = sub[(sub["method"] == method) & (sub["precision"] + sub["recall"] > 0)]
            ax.plot(c["recall"], c["precision"], label=label, **_style(method))
        ax.set_title(_dataset_label(dataset))
        ax.set_xlabel("Kompletność")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
    for ax in grid[:, 0]:
        ax.set_ylabel("Precyzja")
    handles, legend_labels = grid[0, 0].get_legend_handles_labels()
    grid[1, 2].axis("off")
    grid[1, 2].legend(handles, legend_labels, loc="center", frameon=False)
    _comma_axes(fig)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pr_curves.pdf")
    plt.close(fig)


def figure_noise() -> None:
    df = pd.read_csv(RESULTS_DIR / "noise.csv")
    labels = _labels()
    datasets = list(dict.fromkeys(df["dataset"]))
    fig, axes = plt.subplots(
        len(datasets), len(NOISE_LEVELS), figsize=(11, 3.2 * len(datasets)), sharey="row"
    )
    for row, dataset in enumerate(datasets):
        for col, kind in enumerate(NOISE_LEVELS):
            ax = axes[row, col]
            for method, label in labels.items():
                clean = df[
                    (df["dataset"] == dataset) & (df["method"] == method) & (df["noise"] == "none")
                ]
                noisy = df[
                    (df["dataset"] == dataset) & (df["method"] == method) & (df["noise"] == kind)
                ].sort_values("level")
                x = [0.0, *noisy["level"]]
                y = [*clean["ods_f"], *noisy["ods_f"]]
                ax.plot(x, y, marker="o", markersize=3, label=label, **_style(method))
            ax.set_title(f"{_dataset_label(dataset)}: {NOISE_LABELS[kind].lower()}")
            ax.set_xlabel(f"Poziom szumu ({NOISE_PARAM[kind]})")
            # Clean BSDS results lie in a narrow band, so the full [0, 1] range would hide them.
            ax.set_ylim(*((0, 1) if dataset == "synthetic" else (0.4, 0.8)))
        axes[row, 0].set_ylabel("Miara F (ODS)")
    axes[0, -1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    _comma_axes(fig)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "noise.pdf")
    plt.close(fig)


def figure_smoothing() -> None:
    df = pd.read_csv(RESULTS_DIR / "smoothing.csv")
    labels = {k: v for k, v in _labels().items() if k != "teed"}
    panels = [(d, "none") for d in EVALUATED] + [(d, "gaussian") for d in ("synthetic", "bsds")]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), sharex=True)
    for ax, (dataset, noise) in zip(axes.flat, panels, strict=False):
        sub = df[(df["dataset"] == dataset) & (df["noise"] == noise)]
        for method, label in labels.items():
            c = sub[sub["method"] == method].sort_values("sigma")
            ax.plot(c["sigma"], c["ods_f"], marker="o", markersize=3, label=label, **_style(method))
        suffix = " + szum gauss. 0,05" if noise != "none" else ""
        ax.set_title(_dataset_label(dataset) + suffix)
        ax.set_xlabel("σ filtru Gaussa")
    for ax in axes[:, 0]:
        ax.set_ylabel("Miara F (ODS)")
    axes.flat[-1].axis("off")
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, legend_labels, loc="center", frameon=False)
    _comma_axes(fig)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "smoothing.pdf")
    plt.close(fig)


def _show(ax, image, title=None, cmap="gray"):
    ax.imshow(image, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.4)
    if title:
        ax.set_title(title, fontsize=8)


def _thresholds() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "baseline.csv").set_index(["dataset", "method"])[
        "ods_threshold"
    ]


def figure_examples() -> None:
    """One example per dataset, every method thresholded at its dataset-optimal (ODS) threshold."""
    labels = _labels()
    ods = _thresholds()
    picks = {"synthetic": 3, "bsds": 0, "ortho": 0, "sentinel2": 0, "sonar": 2}
    ncols = len(labels) + 2
    fig, axes = plt.subplots(len(picks), ncols, figsize=(1.45 * ncols, 1.55 * len(picks)))
    for row, (dataset, index) in enumerate(picks.items()):
        sample = list(data.DATASETS[dataset][1]())[index]
        _show(axes[row, 0], sample.image, "Obraz" if row == 0 else None)
        axes[row, 0].set_ylabel(_dataset_label(dataset), fontsize=8)
        _show(
            axes[row, 1], ~np.logical_or.reduce(sample.references), "Wzorzec" if row == 0 else None
        )
        for col, (method, label) in enumerate(labels.items(), start=2):
            edges = M.METHODS[method](sample.image) >= ods[(dataset, method)]
            _show(axes[row, col], ~edges, label if row == 0 else None)
    fig.subplots_adjust(wspace=0.05, hspace=0.08)
    fig.savefig(FIG_DIR / "examples.pdf")
    plt.close(fig)


def figure_noise_examples() -> None:
    """A BSDS image at the strongest noise level of each type, for three representative methods."""
    sample = next(data.load_bsds())
    ods = _thresholds()
    shown = ["sobel", "log", "canny", "teed"]
    labels = _labels()
    fig, axes = plt.subplots(len(NOISE_LEVELS), len(shown) + 1, figsize=(9, 5.2))
    for row, (kind, levels) in enumerate(NOISE_LEVELS.items()):
        noisy = add_noise(sample.image, kind, levels[-1], np.random.default_rng(data.SEED))
        _show(axes[row, 0], noisy, "Obraz" if row == 0 else None)
        axes[row, 0].set_ylabel(
            f"{NOISE_LABELS[kind].removeprefix('Szum ')}\n{levels[-1]}".replace(".", ","),
            fontsize=8,
        )
        for col, method in enumerate(shown, start=1):
            edges = M.METHODS[method](noisy) >= ods[("bsds", method)]
            _show(axes[row, col], ~edges, labels[method] if row == 0 else None)
    fig.subplots_adjust(wspace=0.05, hspace=0.08)
    fig.savefig(FIG_DIR / "noise_examples.pdf")
    plt.close(fig)


def figure_adriatic() -> None:
    """Qualitative results on the Adriatic mosaic tiles (no reference available)."""
    labels = _labels()
    shown = ["sobel", "canny", "teed"]
    samples = list(data.load_adriatic())[:2]
    # No reference here. The NNSSS-optimal thresholds are close to zero (the coarse reference
    # rewards marking almost everything), so the BSDS-optimal thresholds are used instead.
    ods = _thresholds().xs("bsds", level="dataset")
    fig, axes = plt.subplots(len(samples), 2 * len(shown), figsize=(10, 1.8 * len(samples)))
    for row, sample in enumerate(samples):
        _show(axes[row, 0], sample.image, "Obraz" if row == 0 else None)
        col = 1
        for method in shown:
            # Default smoothing, and for classical methods also the strong smoothing (sigma = 4)
            # that the speckle-like texture of these tiles needs.
            sigmas = [None] if method == "teed" else [None, ADRIATIC_STRONG_SIGMA]
            for sigma in sigmas:
                edges = M.METHODS[method](sample.image, sigma) >= ods[method]
                title = (
                    labels[method]
                    if sigma is None or method == "teed"
                    else (f"{labels[method]}, σ = {ADRIATIC_STRONG_SIGMA:g}")
                )
                _show(axes[row, col], ~edges, title if row == 0 else None)
                col += 1
    fig.subplots_adjust(wspace=0.05, hspace=0.08)
    fig.savefig(FIG_DIR / "adriatic.pdf")
    plt.close(fig)


def make_all() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    steps = [
        table_baseline,
        table_timing,
        figure_pr_curves,
        figure_noise,
        figure_smoothing,
        figure_examples,
        figure_noise_examples,
        figure_adriatic,
    ]
    for step in steps:
        print(step.__name__)
        step()
