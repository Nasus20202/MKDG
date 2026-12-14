# Edge detection comparison

Course project for *Metody klasyfikacji danych geoinformatycznych* (Gdańsk University of Technology, 2026/2027),
topic 14: comparison of edge detection methods on different kinds of images.

Methods: Roberts, Prewitt, Sobel, Scharr, Laplacian, LoG, Canny and the TEED network (pretrained weights, no training).
Datasets: synthetic images, BSDS500, AI4Boundaries (orthophoto and Sentinel-2), NNSSS side-scan sonar and an Adriatic
side-scan sonar mosaic (qualitative only).

## Usage

Requires [uv](https://docs.astral.sh/uv/). Python 3.14 and all dependencies are installed automatically.

```sh
uv run edgebench download   # datasets -> data/, TEED weights -> weights/ (about 300 MB)
uv run edgebench run        # experiments: baseline, noise, smoothing, timing -> results/*.csv
uv run edgebench figures    # figures and tables -> docs/report/figures, docs/report/tables
uv run edgebench app        # interactive comparison at http://localhost:8080
```

A single experiment can be run with e.g. `uv run edgebench run noise`. On a 6-core CPU the full run takes a few minutes.

The notebook `notebooks/walkthrough.ipynb` shows the library API and the main results.

Documents (Typst):

```sh
typst compile --root docs docs/spec/spec.typ
typst compile --root docs docs/report/report.typ
```

## Layout

```
src/edgebench/
  methods.py      edge detectors, all returning a thin edge strength map in [0, 1]
  teed.py         TEED network definition and inference
  synthetic.py    synthetic images with known edges, noise models
  data.py         dataset download and loading
  evaluation.py   precision / recall / F with tolerance, ODS, OIS, Pratt's FOM
  experiments.py  the four experiments
  figures.py      report figures and tables
  app.py          NiceGUI app
tests/            unit tests (uv run pytest)
docs/             specification and report
```

## Data sources and licences

- BSDS500, Arbeláez et al. 2011 (mirror: github.com/BIDS/BSDS500)
- AI4Boundaries, d'Andrimont et al. 2023, CC BY 4.0
- NNSSS, Burguera and Bonin-Font 2020 (github.com/aburguera/NNSSS, no licence stated; data is not redistributed here)
- Adriatic side-scan sonar mosaics, Andreoli et al., Zenodo 10.5281/zenodo.4608083, CC BY 4.0
- TEED network and weights, Soria et al. 2023, MIT licence (`teed.py` contains a port of the original model code)
