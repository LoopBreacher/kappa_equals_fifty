# Paper 3 Manuscript (`v1.2.0`)

Source files, canonical bibliography, 300-DPI publication figure pipeline, and automated CSV-to-manuscript verifier for the companion study:

> *Full General-Relativistic Optics, Curved-Space Weitzenböck Spectral Topology, and Semiclassical Gravitational-Wave and Tidal Matter Coupling on a 3D Hybrid-Whitney Quasicrystal*

## Contents
- `main.tex` — LaTeX manuscript (`revtex4-2`, two-column PRD style, 5 figures in `figures/`, 2 consolidated summary tables)
- `references.bib` — Canonical BibTeX bibliography (`58` cited entries, `0` uncited)
- `build_paper_figures.py` — Read-only 300-DPI white-background Okabe–Ito figure generator reading `../../outputs/curved_gr_gw/*.csv` (zero re-simulation, zero engine imports, zero FFTs)
- `figures/` — Publication-ready figures (`fig1_gr_optics_and_clocks.png` through `fig5_weyl_tidal_fission_and_em.png`)
- `verify_manuscript_numbers.py` — Automated CSV ground-truth, figure-path, and citation verifier across Suites `W1–W4`, `GC1A–B`, `B1–B3`, `GW1–GW4`, and `GC2A–B`

> Note: The compiled `main.pdf` is hosted on Zenodo under Concept DOI [`10.5281/zenodo.25661247`](https://doi.org/10.5281/zenodo.25661247) and excluded from version control via `.gitignore` (`papers/*/main.pdf`, `papers/*/*.aux`, etc.).

## Build & Verify
```bash
python papers/curved_gr_gw_paper/build_paper_figures.py
python papers/curved_gr_gw_paper/verify_manuscript_numbers.py
cd papers/curved_gr_gw_paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
