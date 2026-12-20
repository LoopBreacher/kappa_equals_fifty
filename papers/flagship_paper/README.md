# Flagship Manuscript

Source files, canonical bibliography, 300-DPI publication figure pipeline, and automated number/citation verifier for the debut paper:

> *Relativistic Fields, Quadrupole Strain Optics, and Regular Black-Hole Lasing on a 3D Hybrid-Whitney Icosahedral Quasicrystal*

## Contents
- `main.tex` — LaTeX manuscript (`revtex4-2`, two-column PRD style, 5 figures in `figures/`)
- `references.bib` — Canonical BibTeX bibliography (`37` cited entries, `0` uncited)
- `build_paper_figures.py` — Read-only 300-DPI white-background figure generator reading `../../outputs/whitney/*.csv`
- `figures/` — Publication-ready figures (`fig1_hawking_unification.png` through `fig5_preferred_frame_loops.png`)
- `verify_manuscript_numbers.py` — Automated CSV ground-truth, figure-path, and citation verifier (`34/34` checks)

> Note: The compiled `main.pdf` is hosted on Zenodo and excluded from version control via `.gitignore`.

## Build & Verify
```bash
python papers/flagship_paper/build_paper_figures.py
python papers/flagship_paper/verify_manuscript_numbers.py
cd papers/flagship_paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
