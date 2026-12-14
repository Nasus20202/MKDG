"""Interactive comparison of edge detectors (NiceGUI)."""

import base64
import io
import time

import numpy as np
from nicegui import events, ui
from nicegui import run as runner
from PIL import Image

from edgebench import evaluation, methods, results_page
from edgebench.data import DATASETS, Sample
from edgebench.synthetic import NOISE_LEVELS, add_noise

NOISE_LABELS = {
    "none": "brak",
    "gaussian": "gaussowski",
    "salt_pepper": "sól i pieprz",
    "speckle": "plamkowy (speckle)",
}
MAX_UPLOAD_SIDE = 768
IMAGE_WIDTH = "300px"

samples: dict[str, list[Sample]] = {}
strengths: dict[tuple, tuple[np.ndarray, float]] = {}
noisy_images: dict[tuple, np.ndarray] = {}


def png_url(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def show_image(array: np.ndarray) -> None:
    ui.element("img").props(f'src="{png_url(array)}"').style(
        f"width: {IMAGE_WIDTH}; image-rendering: pixelated; border: 1px solid #ccc"
    )


def edges_to_uint8(mask: np.ndarray) -> np.ndarray:
    return np.where(mask, 0, 255).astype(np.uint8)


MATCH_COLORS = {"correct": (0, 160, 0), "false": (220, 0, 0), "missed": (40, 90, 255)}


def match_to_rgb(correct: np.ndarray, false: np.ndarray, missed: np.ndarray) -> np.ndarray:
    rgb = np.full((*correct.shape, 3), 255, np.uint8)
    rgb[missed] = MATCH_COLORS["missed"]
    rgb[false] = MATCH_COLORS["false"]
    rgb[correct] = MATCH_COLORS["correct"]
    return rgb


def tolerance(dataset: str, shape: tuple[int, int]) -> float:
    return 2.0 if dataset == "synthetic" else evaluation.tolerance_px(shape)


def compute(key: tuple, image: np.ndarray, method: methods.Method, sigma: float | None):
    """Strength map and processing time (ms), cached per (image, noise, method, sigma).

    The strength map of Canny needs one hysteresis pass per threshold, so the reported time
    is that of a single Canny run at one threshold, as in the timing experiment.
    """
    if key not in strengths:
        start = time.perf_counter()
        strength = method(image, sigma)
        elapsed = time.perf_counter() - start
        if method.name == "canny":
            s = method.default_sigma if sigma is None else sigma
            start = time.perf_counter()
            methods.canny_binary(methods.to_gray(image), s, 0.3)
            elapsed = time.perf_counter() - start
        strengths[key] = (strength, elapsed * 1000)
    return strengths[key]


def evaluate(strength: np.ndarray, refs: list[np.ndarray], dataset: str, threshold: float):
    tol = tolerance(dataset, strength.shape)
    counts = evaluation.evaluate_image(strength, refs, tol, thresholds=np.array([threshold]))
    p, r, f = counts.precision_recall_f()
    return float(p[0]), float(r[0]), float(f[0])


def card(title: str):
    with ui.card().tight().classes("p-3 gap-2 items-center"):
        ui.label(title).classes("text-subtitle1 font-medium")
        return ui.column().classes("items-center gap-1")


def load_upload(name: str, data: bytes) -> Sample:
    image = Image.open(io.BytesIO(data))
    image.thumbnail((MAX_UPLOAD_SIDE, MAX_UPLOAD_SIDE))
    mode = "L" if image.mode in ("L", "I;16", "I", "F") else "RGB"
    return Sample(name, np.asarray(image.convert(mode), np.float32) / 255)


@ui.page("/")
async def page() -> None:
    uploaded: dict[str, Sample] = {}
    generation = 0

    def current_sample() -> Sample | None:
        if source.value == "upload":
            return uploaded.get("sample")
        return next(
            (s for s in samples.get(dataset.value, []) if s.name == image_select.value), None
        )

    async def on_dataset(_=None) -> None:
        if dataset.value not in samples:
            loader = DATASETS[dataset.value][1]
            samples[dataset.value] = await runner.io_bound(lambda: list(loader()))
        names = [s.name for s in samples[dataset.value]]
        image_select.set_options(names, value=names[0] if names else None)
        await results.refresh()

    async def on_upload(e: events.UploadEventArguments) -> None:
        uploaded["sample"] = load_upload(e.file.name, await e.file.read())
        await results.refresh()

    def on_noise(_=None) -> None:
        levels = NOISE_LEVELS.get(noise.value, [])
        noise_level.set_options(levels, value=levels[0] if levels else None)
        noise_level.set_visibility(bool(levels))
        results.refresh()

    @ui.refreshable
    async def results() -> None:
        nonlocal generation
        generation += 1
        mine = generation
        sample = current_sample()
        if sample is None or not method_select.value:
            ui.label("Wybierz obraz i co najmniej jedną metodę.").classes("text-grey")
            return

        source_key = (source.value, dataset.value, sample.name)
        image = sample.image
        if noise.value != "none":
            noise_key = (*source_key, noise.value, noise_level.value)
            if noise_key not in noisy_images:
                rng = np.random.default_rng(0)
                noisy_images[noise_key] = add_noise(image, noise.value, noise_level.value, rng)
            image = noisy_images[noise_key]
        threshold = float(threshold_slider.value)
        refs = sample.references if source.value == "dataset" else []

        panels = []
        for name in method_select.value:
            method = methods.METHODS[name]
            if not method.classical:
                sigma = 0.0
            elif use_default.value:
                sigma = None
            else:
                sigma = float(sigma_slider.value)
            if name == "log" and sigma is not None:
                sigma = max(sigma, 0.5)
            key = (*source_key, noise.value, noise_level.value, name, sigma)
            strength, ms = await runner.io_bound(compute, key, image, method, sigma)
            scores = (
                await runner.io_bound(evaluate, strength, refs, dataset.value, threshold)
                if refs
                else None
            )
            panels.append((method, strength, ms, scores))
            if mine != generation:
                return

        with ui.row().classes("gap-4 items-start"):
            with card("Wejście"):
                show_image((np.clip(image, 0, 1) * 255).astype(np.uint8))
                ui.label(f"{sample.name}, {image.shape[1]}×{image.shape[0]} px").classes(
                    "text-caption"
                )
            if refs:
                with card("Krawędzie wzorcowe"):
                    show_image(edges_to_uint8(np.logical_or.reduce(refs)))
                    ui.label(f"liczba adnotacji: {len(refs)}").classes("text-caption")
            for method, strength, ms, scores in panels:
                with card(method.label):
                    edges = methods.binarize(strength, threshold)
                    if show_strength.value:
                        show_image((255 * (1 - strength)).astype(np.uint8))
                    elif show_match.value and refs:
                        tol = tolerance(dataset.value, edges.shape)
                        show_image(match_to_rgb(*evaluation.match_maps(edges, refs, tol)))
                    else:
                        show_image(edges_to_uint8(edges))
                    ui.label(f"czas: {ms:.1f} ms").classes("text-caption")
                    if scores:
                        p, r, f = scores
                        ui.label(f"F = {f:.3f}  P = {p:.3f}  R = {r:.3f}").classes("text-caption")

    results_page.header()

    with ui.row().classes("w-full no-wrap items-start p-2 gap-6"):
        with ui.column().classes("gap-3").style("width: 300px; min-width: 300px"):
            source = ui.toggle(
                {"dataset": "Zbiór danych", "upload": "Własny obraz"},
                value="dataset",
                on_change=lambda: (
                    dataset_box.set_visibility(source.value == "dataset"),
                    upload_box.set_visibility(source.value == "upload"),
                    results.refresh(),
                ),
            )
            with ui.column().classes("w-full") as dataset_box:
                dataset = ui.select(
                    {k: label for k, (label, _) in DATASETS.items()},
                    value="bsds",
                    label="Zbiór danych",
                    on_change=on_dataset,
                ).classes("w-full")
                image_select = ui.select([], label="Obraz", on_change=results.refresh).classes(
                    "w-full"
                )
            with ui.column().classes("w-full") as upload_box:
                ui.upload(
                    label="Obraz (PNG, JPG, TIF)", auto_upload=True, on_upload=on_upload
                ).props('accept=".png,.jpg,.jpeg,.tif,.tiff"').classes("w-full")
            upload_box.set_visibility(False)

            method_select = (
                ui.select(
                    {m.name: m.label for m in methods.METHODS.values()},
                    value=list(methods.METHODS),
                    multiple=True,
                    label="Metody",
                    on_change=results.refresh,
                )
                .props("use-chips")
                .classes("w-full")
            )

            ui.label("Wygładzanie σ")
            sigma_slider = ui.slider(min=0, max=4, step=0.5, value=1, on_change=results.refresh)
            sigma_slider.props("label-always").classes("mt-6")
            use_default = ui.checkbox(
                "domyślne dla metody",
                value=True,
                on_change=lambda: (
                    sigma_slider.set_enabled(not use_default.value),
                    results.refresh(),
                ),
            )
            sigma_slider.set_enabled(False)

            ui.label("Próg")
            threshold_slider = (
                ui.slider(min=0.01, max=0.99, step=0.01, value=0.2, on_change=results.refresh)
                .props("label-always")
                .classes("mt-6")
            )

            noise = ui.select(NOISE_LABELS, value="none", label="Szum", on_change=on_noise).classes(
                "w-full"
            )
            noise_level = ui.select([], label="Poziom szumu", on_change=results.refresh).classes(
                "w-full"
            )
            noise_level.set_visibility(False)

            show_strength = ui.checkbox("Pokaż mapę siły krawędzi", on_change=results.refresh)
            show_match = ui.checkbox("Pokaż ocenę pikseli", on_change=results.refresh)
            with (
                ui.column()
                .classes("gap-0 text-caption pl-9")
                .bind_visibility_from(show_match, "value")
            ):
                for key, text in [
                    ("correct", "trafiona krawędź"),
                    ("false", "fałszywa detekcja"),
                    ("missed", "pominięta krawędź wzorcowa"),
                ]:
                    with ui.row().classes("items-center gap-2"):
                        r, g, b = MATCH_COLORS[key]
                        ui.element("div").style(
                            f"width: 12px; height: 12px; background: rgb({r},{g},{b})"
                        )
                        ui.label(text)

        with ui.column().classes("grow"):
            await results()

    ui.timer(0.1, on_dataset, once=True)


def run() -> None:
    methods.register_teed()
    ui.run(title="Porównanie metod detekcji krawędzi", reload=False, show=False, port=8080)
