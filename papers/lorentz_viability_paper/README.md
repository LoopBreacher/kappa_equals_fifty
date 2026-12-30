# Paper 5 Manuscript (`v1.4.0`)

Source files, canonical bibliography, 300-DPI publication figure pipeline, and automated CSV-to-manuscript verifier for the companion study:

> *Can a Discrete Quasicrystal Preserve Lorentz Invariance? One-Loop Custodial Obstructions, Spacetime Quasicrystals, and the Observational Viability Gate Map*

- **Paper 5 Zenodo Concept DOI:** [`10.5281/zenodo.25800535`](https://doi.org/10.5281/zenodo.25800535)
- **Software Archive Concept DOI:** [`10.5281/zenodo.25449300`](https://doi.org/10.5281/zenodo.25449300)

## Contents
- `main.tex` — LaTeX manuscript (`revtex4-2`, two-column *Physical Review D* style, 15 pages, 5 anchored `figure*`s in `figures/`, 2 consolidated `table*`s)
- `references.bib` — Canonical BibTeX bibliography (`63` cited entries, `0` uncited, all JHEP monthly volumes & DOIs verified)
- `build_paper_figures.py` — Read-only 300-DPI white-background Okabe–Ito figure generator reading `../../outputs/lorentz_viability/*.csv` (zero re-simulation, zero engine imports, zero FFTs)
- `figures/` — Publication-ready figures (`fig1_custodial_1loop_obstructions.png` through `fig5_observational_viability_gate_map.png`)
- `verify_manuscript_numbers.py` — Automated CSV ground-truth, zero-FFT AST, stale-reference, figure-path, JHEP-volume, house-style, and citation cross-check verifier (`56/56` checks across `15` CSVs / `389` rows in Suites `C1–C4`, `B4`, `D1A–B`, `D2A–B`, `D3`, `D4A`, `F1A–C`, `G3A–C`, and `LV1A–C`)

> Note: The compiled `main.pdf` (15 pages) is hosted on Zenodo under Concept DOI [`10.5281/zenodo.25800535`](https://doi.org/10.5281/zenodo.25800535) and excluded from version control via `.gitignore` (`papers/*/main.pdf`, `papers/*/*.aux`, etc.).

## Build & Verify
```bash
python papers/lorentz_viability_paper/build_paper_figures.py
python papers/lorentz_viability_paper/verify_manuscript_numbers.py
cd papers/lorentz_viability_paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
