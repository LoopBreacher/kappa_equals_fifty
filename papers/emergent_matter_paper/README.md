# Paper 4 Manuscript (`v1.3.0`)

Source files, canonical bibliography, 300-DPI publication figure pipeline, and automated CSV-to-manuscript verifier for the companion study:

> *Emergent Chemistry Without Binding Potentials: Live Fusion–Fission, Resonant Photofission, and Radiative Multi-Core Self-Assembly on a 3D Hybrid-Whitney Quasicrystal*

## Contents
- `main.tex` — LaTeX manuscript (`revtex4-2`, two-column PRD style, 14 pages, 5 figures in `figures/`, 2 consolidated summary tables)
- `references.bib` — Canonical BibTeX bibliography (`62` cited entries, `0` uncited)
- `build_paper_figures.py` — Read-only 300-DPI white-background Okabe–Ito figure generator reading `../../outputs/emergent_matter/*.csv` (zero re-simulation, zero engine imports, zero FFTs)
- `figures/` — Publication-ready figures (`fig1_brick_mortar_and_emergent_chemistry.png` through `fig5_8core_primordial_and_chemical_sorting.png`)
- `verify_manuscript_numbers.py` — Automated CSV ground-truth, figure-path, and citation verifier (`77/77` checks across Suites `M1–M3`, `C1–C4`, `F1–F4`, `R1–R3`, `P1–P4`, `SA1–SA4`, and `EC1–EC2`)

> Note: The compiled `main.pdf` is hosted on Zenodo under Concept DOI [`10.5281/zenodo.25767072`](https://doi.org/10.5281/zenodo.25767072) and excluded from version control via `.gitignore` (`papers/*/main.pdf`, `papers/*/*.aux`, etc.).

## Build & Verify
```bash
python papers/emergent_matter_paper/build_paper_figures.py
python papers/emergent_matter_paper/verify_manuscript_numbers.py
cd papers/emergent_matter_paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
