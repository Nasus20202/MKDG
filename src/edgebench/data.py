"""Dataset download and loading.

All datasets are fetched from public sources into `data/` by `edgebench download`. The subset of
images used from each source is chosen with a fixed seed, so it is the same on every machine.
"""

import csv
import http.client
import io
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import h5py
import numpy as np
import scipy.io
import tifffile
from PIL import Image
from skimage.morphology import skeletonize
from tqdm import tqdm

from edgebench.synthetic import label_edges, make_synthetic

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
SEED = 2026

BSDS_RAW = "https://raw.githubusercontent.com/BIDS/BSDS500/master/BSDS500/data"
BSDS_TREE = "https://api.github.com/repos/BIDS/BSDS500/git/trees/master?recursive=1"
AI4B = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/DRLL/AI4BOUNDARIES"
NNSSS_RAW = "https://raw.githubusercontent.com/aburguera/NNSSS/master/DATASET"
ADRIATIC_URL = (
    "https://zenodo.org/api/records/4608083/files/"
    + quote("Mosaic SSS2 ARPAV TegnuaCaorle_GeoUTM33WGS84.tif")
    + "/content"
)

N_SYNTHETIC = 20
N_BSDS = 50
N_AI4B = 30
SONAR_CROP_WIDTH = 256
SONAR_CROPS_PER_STRIP = 2
ADRIATIC_TILE = 512
N_ADRIATIC = 6


@dataclass
class Sample:
    """One image with its reference edge maps (empty list when there is no reference)."""

    name: str
    image: np.ndarray  # float32 in [0, 1], HxW or HxWx3
    references: list[np.ndarray] = field(default_factory=list)


def _fetch(url: str, attempts: int = 5) -> bytes:
    for attempt in range(attempts):
        try:
            with urlopen(url, timeout=120) as response:
                return response.read()
        except OSError, http.client.HTTPException:
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _save(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _stretch(x: np.ndarray, low: float = 2, high: float = 98) -> np.ndarray:
    lo, hi = np.percentile(x, [low, high])
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


# --- download --------------------------------------------------------------------------------


def download_bsds() -> None:
    out = DATA_DIR / "bsds"
    tree = json.loads(_fetch(BSDS_TREE))["tree"]
    ids = sorted(
        Path(t["path"]).stem
        for t in tree
        if t["path"].startswith("BSDS500/data/images/test/") and t["path"].endswith(".jpg")
    )
    chosen = sorted(np.random.default_rng(SEED).choice(ids, N_BSDS, replace=False))
    for image_id in tqdm(chosen, desc="BSDS500"):
        if not (out / f"{image_id}.mat").exists():
            _save(out / f"{image_id}.jpg", _fetch(f"{BSDS_RAW}/images/test/{image_id}.jpg"))
            _save(out / f"{image_id}.mat", _fetch(f"{BSDS_RAW}/groundTruth/test/{image_id}.mat"))


def _ai4b_rows(sensor: str) -> dict[str, dict]:
    url = f"{AI4B}/{sensor}/ai4boundaries_ftp_urls_{sensor}_split.csv"
    return {r["file_id"]: r for r in csv.DictReader(io.StringIO(_fetch(url).decode()))}


def _has_boundaries(label_tif: bytes) -> bool:
    return bool((tifffile.imread(io.BytesIO(label_tif))[..., 1] > 0.5).any())


def download_ai4boundaries() -> None:
    """Same tiles for both sensors, random test-split tiles taken from the countries in turn.

    Some orthophoto labels are empty (no parcels mapped); such tiles are skipped.
    The chosen tile ids are written to `tiles.txt`.
    """
    ortho, s2 = _ai4b_rows("orthophoto"), _ai4b_rows("sentinel2")
    ids = sorted(k for k, r in ortho.items() if r["split"] == "test" and k in s2)
    rng = np.random.default_rng(SEED)
    pools = {
        c: list(rng.permutation([k for k in ids if k.startswith(c + "_")]))
        for c in sorted({k.split("_")[0] for k in ids})
    }

    out = DATA_DIR / "ai4boundaries"
    chosen: list[str] = []
    while len(chosen) < N_AI4B:
        for country, pool in pools.items():
            if len(chosen) == N_AI4B or not pool:
                continue
            tile = pool.pop(0)
            path = out / f"{tile}_ortho_label.tif"
            label = (
                path.read_bytes()
                if path.exists()
                else _fetch(ortho[tile]["orthophoto_masks_file_url"])
            )
            if _has_boundaries(label):
                _save(path, label)
                chosen.append(tile)
            print(f"AI4Boundaries: {len(chosen)}/{N_AI4B} ({country})", end="\r")
    print()
    (out / "tiles.txt").write_text("\n".join(sorted(chosen)) + "\n")

    for tile in tqdm(sorted(chosen), desc="AI4Boundaries"):
        files = {
            f"{tile}_ortho.tif": ortho[tile]["orthophoto_images_file_url"],
            f"{tile}_ortho_label.tif": ortho[tile]["orthophoto_masks_file_url"],
            f"{tile}_s2.nc": s2[tile]["sentinel2_images_file_url"],
            f"{tile}_s2_label.tif": s2[tile]["sentinel2_masks_file_url"],
        }
        for name, url in files.items():
            if not (out / name).exists():
                _save(out / name, _fetch(url))


def download_sonar() -> None:
    out = DATA_DIR / "nnsss"
    for i in tqdm(range(10), desc="NNSSS"):
        for kind in ("DATA", "GT"):
            path = out / kind.lower() / f"TRAN{i:02d}.png"
            if not path.exists():
                _save(path, _fetch(f"{NNSSS_RAW}/{kind}/TRAN{i:02d}.png"))


def download_adriatic() -> None:
    path = DATA_DIR / "adriatic" / "sss2_caorle.tif"
    if not path.exists():
        print("Adriatic mosaic (34 MB)...")
        _save(path, _fetch(ADRIATIC_URL))


def download_all() -> None:
    from edgebench.teed import download_weights

    download_weights()
    download_bsds()
    download_ai4boundaries()
    download_sonar()
    download_adriatic()


# --- loading ---------------------------------------------------------------------------------


def load_synthetic() -> Iterator[Sample]:
    for i in range(N_SYNTHETIC):
        image, edges = make_synthetic(i)
        yield Sample(f"synthetic_{i:02d}", image, [edges])


def load_bsds() -> Iterator[Sample]:
    for mat_path in sorted((DATA_DIR / "bsds").glob("*.mat")):
        image = np.asarray(Image.open(mat_path.with_suffix(".jpg")), np.float32) / 255
        gt = scipy.io.loadmat(mat_path)["groundTruth"][0]
        references = [g["Boundaries"][0, 0].astype(bool) for g in gt]
        yield Sample(mat_path.stem, image, references)


def _ai4b_tiles() -> list[str]:
    return (DATA_DIR / "ai4boundaries" / "tiles.txt").read_text().split()


def _boundary_reference(label_path: Path) -> np.ndarray:
    """Field boundaries from AI4Boundaries label band 1, thinned to one pixel.

    Band order: 0 extent, 1 boundary, 2 distance to boundary, 3 field id. The boundary band is
    drawn 2-3 pixels wide; thinning makes it comparable to the one-pixel detector output.
    """
    return skeletonize(tifffile.imread(label_path)[..., 1] > 0.5)


def load_ortho() -> Iterator[Sample]:
    folder = DATA_DIR / "ai4boundaries"
    for tile in _ai4b_tiles():
        image = tifffile.imread(folder / f"{tile}_ortho.tif").astype(np.float32) / 255
        yield Sample(tile, image, [_boundary_reference(folder / f"{tile}_ortho_label.tif")])


def load_sentinel2() -> Iterator[Sample]:
    """True-colour composite: per-pixel median over the six monthly acquisitions in the file.

    The median suppresses clouds and their shadows, which would otherwise produce strong
    edges that are not field boundaries.
    """
    folder = DATA_DIR / "ai4boundaries"
    for tile in _ai4b_tiles():
        with h5py.File(folder / f"{tile}_s2.nc") as f:
            bands = [np.nanmedian(f[b][:], axis=0) for b in ("B4", "B3", "B2")]
        image = _stretch(np.stack(bands, axis=-1))
        yield Sample(tile, image, [_boundary_reference(folder / f"{tile}_s2_label.tif")])


def load_sonar() -> Iterator[Sample]:
    """Crops of the NNSSS transects that contain at least one class boundary.

    Reference edges are the boundaries between the hand-labelled classes (rock, sand, other).
    In each strip, the crops with the most boundary pixels are used.
    """
    folder = DATA_DIR / "nnsss"
    for path in sorted((folder / "data").glob("*.png")):
        strip = np.asarray(Image.open(path), np.float32) / 255
        labels = np.asarray(Image.open(folder / "gt" / path.name))
        edges = label_edges(labels)
        starts = range(0, strip.shape[1] - SONAR_CROP_WIDTH + 1, SONAR_CROP_WIDTH)
        counts = [edges[:, s : s + SONAR_CROP_WIDTH].sum() for s in starts]
        best = sorted(np.argsort(counts)[::-1][:SONAR_CROPS_PER_STRIP])
        for k in best:
            s = starts[k]
            crop = np.s_[:, s : s + SONAR_CROP_WIDTH]
            yield Sample(f"{path.stem}_{s:05d}", strip[crop], [edges[crop]])


def load_adriatic() -> Iterator[Sample]:
    """Tiles of the Adriatic side-scan mosaic for qualitative comparison (no reference).

    The file is a rendered map: the sonar mosaic (yellow palette) on a white background, with a
    legend, coordinate grid and blue annotation frames. Tiles are taken on a half-overlapping
    grid; only tiles that contain sonar data alone are kept, and a fixed-seed sample of them
    is used.
    """
    rgb = tifffile.imread(DATA_DIR / "adriatic" / "sss2_caorle.tif")[..., :3].astype(np.int16)
    not_sonar = (
        (rgb.min(axis=-1) > 225) | (rgb[..., 2] > rgb[..., 0] + 20) | (rgb.max(axis=-1) < 10)
    )
    gray = rgb.mean(axis=-1).astype(np.float32) / 255

    t = ADRIATIC_TILE
    step = t // 2
    clean = [
        (y, x)
        for y in range(0, gray.shape[0] - t + 1, step)
        for x in range(0, gray.shape[1] - t + 1, step)
        if not not_sonar[y : y + t, x : x + t].any()
    ]
    rng = np.random.default_rng(SEED)
    for k in sorted(rng.choice(len(clean), min(N_ADRIATIC, len(clean)), replace=False)):
        y, x = clean[k]
        yield Sample(f"adriatic_{y:04d}_{x:04d}", _stretch(gray[y : y + t, x : x + t], 1, 99))


DATASETS = {
    "synthetic": ("Syntetyczne", load_synthetic),
    "bsds": ("BSDS500", load_bsds),
    "ortho": ("AI4B ortofoto", load_ortho),
    "sentinel2": ("AI4B Sentinel-2", load_sentinel2),
    "sonar": ("Sonar NNSSS", load_sonar),
    "adriatic": ("Sonar Adriatyk", load_adriatic),
}
