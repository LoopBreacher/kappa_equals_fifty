# Paper 2 Manuscript (`v1.1.0`)

Source files, canonical bibliography, 300-DPI publication figure pipeline, and automated CSV-to-manuscript verifier for the companion study:

> *Symmetry-Protected Icosahedral Defect Shells, Semiclassical Electrodynamics of Dodecahedral $\mathrm{C}_{20}$ Cages, and Synthetic Six-Dimensional Phason-Modulated Dynamics on a 3D Hybrid-Whitney Quasicrystal*

## Contents
- `main.tex` — LaTeX manuscript (`revtex4-2`, two-column PRB style, 5 figures in `figures/`)
- `references.bib` — Canonical BibTeX bibliography (`49` cited entries, `0` uncited)
- `build_paper_figures.py` — Read-only 300-DPI white-background figure generator reading `../../outputs/icosahedral_phason/*.csv` (zero re-simulation, zero engine imports, zero FFTs)
- `figures/` — Publication-ready figures (`fig1_icosahedral_shells_c20.png` through `fig5_phason_pumping_fission_light.png`)
- `verify_manuscript_numbers.py` — Automated CSV ground-truth, figure-path, and citation verifier across Suites `I`, `D`, `PD`, and `Ph` (`42/42` checks)

> Note: The compiled `main.pdf` is hosted on Zenodo under Concept DOI [`10.5281/zenodo.25631272`](https://doi.org/10.5281/zenodo.25631272) and excluded from version control via `.gitignore` (`papers/*/main.pdf`, `papers/*/*.aux`, etc.).

## Build & Verify
```bash
python papers/icosahedral_phason_paper/build_paper_figures.py
python papers/icosahedral_phason_paper/verify_manuscript_numbers.py
cd papers/icosahedral_phason_paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
