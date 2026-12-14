"""Results summary page of the app: tables and interactive charts from `results/*.csv`."""

import pandas as pd
from nicegui import ui

from edgebench import methods
from edgebench.data import DATASETS
from edgebench.experiments import EVALUATED, NOISE_DATASETS, RESULTS_DIR
from edgebench.synthetic import NOISE_LEVELS

COLORS = {
    "roberts": "#9ecae1",
    "prewitt": "#6baed6",
    "sobel": "#3182bd",
    "scharr": "#08519c",
    "laplacian": "#fd8d3c",
    "log": "#d94801",
    "canny": "#31a354",
    "teed": "#756bb1",
}
NOISE_LABELS = {"gaussian": "gaussowski", "salt_pepper": "sól i pieprz", "speckle": "speckle"}
NOISE_PARAM = {
    "gaussian": "odchylenie std.",
    "salt_pepper": "udział pikseli",
    "speckle": "wariancja",
}


def header() -> None:
    with ui.header().classes("items-center justify-between"):
        ui.label("Porównanie metod detekcji krawędzi").classes("text-h6")
        with ui.row().classes("gap-4"):
            ui.link("Porównanie", "/").classes("text-white")
            ui.link("Wyniki", "/results").classes("text-white")


def _labels() -> dict[str, str]:
    return {name: m.label for name, m in methods.METHODS.items()}


def _fmt(x: float) -> str:
    return f"{x:.3f}".replace(".", ",")


def _line(name: str, label: str, data: list, **extra) -> dict:
    return {
        "name": label,
        "type": "line",
        "data": data,
        "symbolSize": 5,
        "itemStyle": {"color": COLORS[name]},
        "lineStyle": {"width": 2, "type": "dashed" if name in ("laplacian", "log") else "solid"},
        **extra,
    }


def _axis(name: str, lo: float = 0, hi: float = 1, **extra) -> dict:
    return {
        "type": "value",
        "name": name,
        "nameLocation": "middle",
        "nameGap": 28,
        "min": lo,
        "max": hi,
        **extra,
    }


def legend(include_teed: bool = True) -> None:
    """Shared legend for a grid of small charts (their own legends are hidden)."""
    with ui.row().classes("gap-4 text-caption"):
        for name, label in _labels().items():
            if name == "teed" and not include_teed:
                continue
            with ui.row().classes("items-center gap-1"):
                dash = "dashed" if name in ("laplacian", "log") else "solid"
                ui.element("div").style(f"width: 18px; border-top: 3px {dash} {COLORS[name]}")
                ui.label(label)


def _chart(options: dict, height: str = "320px") -> None:
    base = {
        "tooltip": {"trigger": "axis", "valueFormatter": "(v) => v?.toFixed(3)"},
        "legend": {"type": "scroll", "top": 0},
        "grid": {"left": 55, "right": 20, "top": 40, "bottom": 45},
        "animation": False,
    }
    ui.echart(base | options).classes("w-full").style(f"height: {height}")


def ods_bar_chart(baseline: pd.DataFrame, trivial: pd.DataFrame) -> None:
    wide = baseline.pivot(index="method", columns="dataset", values="ods_f")
    triv = trivial.set_index("dataset")["f"]
    series = [
        {
            "name": label,
            "type": "bar",
            "data": [round(wide.loc[name, d], 3) for d in EVALUATED],
            "itemStyle": {"color": COLORS[name]},
        }
        for name, label in _labels().items()
    ]
    series.append(
        {
            "name": "Detektor trywialny",
            "type": "scatter",
            "symbol": "rect",
            "symbolSize": [60, 3],
            "itemStyle": {"color": "#222"},
            "data": [round(triv[d], 3) for d in EVALUATED],
            "z": 10,
        }
    )
    _chart(
        {
            "xAxis": {"type": "category", "data": [DATASETS[d][0] for d in EVALUATED]},
            "yAxis": _axis("Miara F (ODS)"),
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "series": series,
        },
        height="380px",
    )


def pr_chart(curves: pd.DataFrame, dataset: str) -> None:
    sub = curves[(curves["dataset"] == dataset) & (curves["precision"] + curves["recall"] > 0)]
    series = [
        _line(
            name,
            label,
            sub[sub["method"] == name][["recall", "precision"]].round(3).values.tolist(),
            showSymbol=False,
        )
        for name, label in _labels().items()
    ]
    _chart(
        {
            "xAxis": _axis("Kompletność"),
            "yAxis": _axis("Precyzja"),
            "series": series,
        }
    )


def noise_chart(noise: pd.DataFrame, dataset: str, kind: str) -> None:
    sub = noise[noise["dataset"] == dataset]
    levels = [0.0, *NOISE_LEVELS[kind]]
    series = []
    for name, label in _labels().items():
        m = sub[sub["method"] == name]
        clean = m[m["noise"] == "none"]["ods_f"].item()
        noisy = m[m["noise"] == kind].sort_values("level")["ods_f"].tolist()
        series.append(_line(name, label, [round(v, 3) for v in [clean, *noisy]]))
    _chart(
        {
            "xAxis": {
                "type": "category",
                "data": [str(v).replace(".", ",") for v in levels],
                "name": f"Poziom szumu ({NOISE_PARAM[kind]})",
                "nameLocation": "middle",
                "nameGap": 28,
            },
            "yAxis": _axis("Miara F (ODS)", *((0, 1) if dataset == "synthetic" else (0.4, 0.8))),
            "legend": {"show": False},
            "grid": {"left": 55, "right": 15, "top": 15, "bottom": 45},
            "series": series,
        },
        height="260px",
    )


def smoothing_chart(smoothing: pd.DataFrame, dataset: str, noise: str) -> None:
    sub = smoothing[(smoothing["dataset"] == dataset) & (smoothing["noise"] == noise)]
    series = [
        _line(
            name,
            label,
            sub[sub["method"] == name]
            .sort_values("sigma")[["sigma", "ods_f"]]
            .round(3)
            .values.tolist(),
        )
        for name, label in _labels().items()
        if name != "teed"
    ]
    _chart(
        {
            "xAxis": _axis("σ filtru Gaussa", 0, 3, interval=1),
            "yAxis": _axis("Miara F (ODS)", None, None, scale=True),
            "legend": {"show": False},
            "grid": {"left": 55, "right": 15, "top": 15, "bottom": 45},
            "series": series,
        },
        height="260px",
    )


def timing_chart(timing: pd.DataFrame) -> None:
    labels = _labels()
    rows = timing.sort_values("mean_ms")
    _chart(
        {
            "xAxis": {
                "type": "log",
                "name": "Czas [ms], skala logarytmiczna",
                "nameLocation": "middle",
                "nameGap": 28,
            },
            "yAxis": {"type": "category", "data": [labels[m] for m in rows["method"]]},
            "grid": {"left": 80, "right": 60, "top": 10, "bottom": 45},
            "legend": {"show": False},
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"},
                "valueFormatter": "(v) => v.toFixed(1) + ' ms'",
            },
            "series": [
                {
                    "type": "bar",
                    "data": [
                        {"value": round(r.mean_ms, 1), "itemStyle": {"color": COLORS[r.method]}}
                        for r in rows.itertuples()
                    ],
                    "label": {
                        "show": True,
                        "position": "right",
                        "formatter": "{c} ms",
                        "color": "inherit",
                        "textBorderWidth": 0,
                    },
                }
            ],
        },
        height="300px",
    )


def ods_table(baseline: pd.DataFrame, trivial: pd.DataFrame) -> None:
    wide = baseline.pivot(index="method", columns="dataset", values="ods_f")
    best = wide.max()
    columns = [{"name": "method", "label": "Metoda", "field": "method", "align": "left"}] + [
        {"name": d, "label": DATASETS[d][0], "field": d} for d in EVALUATED
    ]
    rows = []
    for name, label in _labels().items():
        row = {"method": label}
        for d in EVALUATED:
            v = wide.loc[name, d]
            row[d] = ("▲ " if round(v, 3) == round(best[d], 3) else "") + _fmt(v)
        rows.append(row)
    triv = trivial.set_index("dataset")["f"]
    rows.append({"method": "Detektor trywialny", **{d: _fmt(triv[d]) for d in EVALUATED}})
    ui.table(columns=columns, rows=rows, row_key="method").props("dense flat bordered").classes(
        "w-full"
    )


def detail_table(baseline: pd.DataFrame) -> None:
    labels = _labels()
    keys = [
        ("ods_f", "ODS"),
        ("ois_f", "OIS"),
        ("precision", "P"),
        ("recall", "R"),
        ("ods_threshold", "Próg"),
        ("pratt_fom", "FOM"),
    ]
    columns = [
        {"name": "dataset", "label": "Zbiór", "field": "dataset", "align": "left"},
        {"name": "method", "label": "Metoda", "field": "method", "align": "left"},
    ] + [{"name": k, "label": label, "field": k, "sortable": True} for k, label in keys]
    rows = [
        {
            "id": f"{r.dataset}-{r.method}",
            "dataset": DATASETS[r.dataset][0],
            "method": labels[r.method],
            **{k: _fmt(float(getattr(r, k))) for k, _ in keys},
        }
        for r in baseline.itertuples()
    ]
    ui.table(columns=columns, rows=rows, row_key="id", pagination=8).props(
        "dense flat bordered"
    ).classes("w-full")


def _card(title: str, note: str | None = None):
    card = ui.card().classes("w-full")
    with card:
        ui.label(title).classes("text-subtitle1 font-medium")
        if note:
            ui.label(note).classes("text-caption text-grey-7")
    return card


@ui.page("/results")
def page() -> None:
    header()
    names = ("baseline", "baseline_pr", "trivial", "noise", "smoothing", "timing")
    files = {n: RESULTS_DIR / f"{n}.csv" for n in names}
    with ui.column().classes("w-full max-w-6xl mx-auto p-4 gap-5"):
        if not all(p.exists() for p in files.values()):
            ui.label("Brak wyników. Uruchom: uv run edgebench run").classes("text-negative")
            return
        df = {n: pd.read_csv(p) for n, p in files.items()}

        ui.label("Podsumowanie wyników").classes("text-h5")
        ui.label(
            "Wartości z plików results/*.csv, te same co w raporcie. Miara F przy najlepszym "
            "progu dla całego zbioru (ODS), parametry domyślne. Na dużych wykresach "
            "kliknięcie nazwy metody w legendzie ukrywa ją."
        ).classes("text-body2 text-grey-7")

        with _card(
            "Miara F (ODS) dla zbiorów",
            "Czarna kreska: detektor trywialny (wszystkie piksele oznaczone jako krawędź).",
        ):
            ods_bar_chart(df["baseline"], df["trivial"])
            ods_table(df["baseline"], df["trivial"])

        with _card("Krzywe precyzja–kompletność", "Każdy punkt to jeden próg (0,01–0,99)."):
            with ui.tabs() as tabs:
                for d in EVALUATED:
                    ui.tab(d, DATASETS[d][0])
            with ui.tab_panels(tabs, value=EVALUATED[1]).classes("w-full"):
                for d in EVALUATED:
                    with ui.tab_panel(d):
                        pr_chart(df["baseline_pr"], d)

        with _card("Odporność na szum", "Poziom 0 to obraz bez szumu."):
            legend()
            for d in NOISE_DATASETS:
                ui.label(DATASETS[d][0]).classes("text-body1 font-medium mt-2")
                with ui.grid(columns=3).classes("w-full gap-2"):
                    for kind in NOISE_LEVELS:
                        with ui.column().classes("gap-0"):
                            ui.label(f"szum {NOISE_LABELS[kind]}").classes("text-caption")
                            noise_chart(df["noise"], d, kind)

        with _card(
            "Wpływ wygładzania (metody klasyczne)",
            "Dla LoG najmniejsze σ to 0,5. Oś pionowa dopasowana do zakresu danych.",
        ):
            legend(include_teed=False)
            panels = [(d, "none") for d in EVALUATED] + [(d, "gaussian") for d in NOISE_DATASETS]
            with ui.grid(columns=3).classes("w-full gap-2"):
                for d, noise in panels:
                    with ui.column().classes("gap-0"):
                        suffix = " + szum gaussowski 0,05" if noise != "none" else ""
                        ui.label(DATASETS[d][0] + suffix).classes("text-caption")
                        smoothing_chart(df["smoothing"], d, noise)

        with _card("Czas przetworzenia obrazu z BSDS500 (1 wątek CPU)"):
            timing_chart(df["timing"])

        with _card("Pełne wyniki porównania podstawowego"):
            detail_table(df["baseline"])
