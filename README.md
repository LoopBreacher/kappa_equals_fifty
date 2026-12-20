# `kappa_equals_fifty`


[![Paper DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25449387.svg)](https://doi.org/10.5281/zenodo.25449387)
[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25449300.svg)](https://doi.org/10.5281/zenodo.25449300)


**Zero-FFT, structure-preserving Hybrid-Whitney Discrete Exterior Calculus (DEC) computational physics laboratory on the 3D Ammann–Kramer–Neri (AKN) golden-rhombohedral quasicrystal and 120-cell / Poincaré dodecahedral geometry.**

This repository provides a self-contained, bare-metal Python suite for studying discrete exterior calculus, metric-consistent Hodge duals, coupled semiclassical gravity–matter dynamics, non-Abelian $\mathcal{I}^* \subset SU(2)$ lattice gauge theory, finite-dimensional horizon scrambling, preferred-frame 1-loop renormalization, elastic-metric strain waves, and regular black-hole lasing vs. fermionic Pauli quenching—strictly without FFTs or periodic cubic grids (except in explicit matched cubic controls).

- **Exact discrete topology:** Nilpotent coboundaries ($d_1 d_0 = 0$, $d_2 d_1 = 0$), orphan-free pruned golden rhombohedra, and exact rational Fibonacci $F_{n+1}/F_n$ periodic 3-tori (`0%` boundary faces, $\chi = 0$).
- **Zero-FFT compliance:** Verified by AST scan across every `.py` module in `core/`, `engines/`, `benchmarks/`, and `tests/`.
- **Reproducible outputs:** All flagship diagnostics are exported as strictly rectangular, zero-`NaN`, finite CSV tables alongside dark-theme four-panel figures in `outputs/whitney/`. Earlier diagonal-DEC and automaton baseline studies are preserved cleanly under `benchmarks/baseline_dec/` and `outputs/baseline_dec/`.

---

## AI Collaboration & Transparency

This repository was developed through human-directed AI collaboration. The author conceived the conceptual questions, physical framing, experimental directions, and skeptical audit criteria out of independent scientific curiosity, while the formal mathematical derivations, Discrete Exterior Calculus implementations, numerical benchmark scripts, plotting code, and documentation were authored and iterated with AI assistance (conversational LLM reasoning paired with agentic IDE execution).

Because no claim in computational physics should rest on trust in either human or AI prose, the entire codebase is designed for deterministic, bare-metal verification: every algebraic invariant ($d^2 = 0$, Hermiticity, Gauss conservation, symplectic reversibility, zero-FFT compliance) and every reported CSV table can be independently re-verified via `python tests/audit_repo.py` and the standalone benchmark scripts in `benchmarks/whitney/`.

---

## Verified Results — Hybrid-Whitney 3D AKN Modules

All numbers below are bound verbatim to the audited CSV datasets in [`outputs/whitney/`](outputs/whitney/).

| Module | Engine (`engines/`) | Headline Verified Results | Key Audited CSV |
| :--- | :--- | :--- | :--- |
| **Pillar 1A** — Whitney Hodge Duals | [`whitney_hodge_akn.py`](engines/whitney_hodge_akn.py) | `3.33e-14%` constitutive speed match ($\varepsilon_{\mathrm{eff}} = \mu_{\mathrm{eff}}^{-1} = 1.00000000$), `<= 1.55e-15` per-cell patch exactness (`~5.3e14×` vs. diagonal), `2.508%` EM–KD CW split (`3.39×` tighter), `40+40` reversibility `1.44e-14` | [`pillar1_whitney_summary.csv`](outputs/whitney/pillar1_whitney_summary.csv) |
| **Pillar 1B / 1B-2** — Curved-Lapse Dirac-Sea Hawking | [`whitney_hawking_dirac_sea.py`](engines/whitney_hawking_dirac_sea.py) | Single-component thick bar (`face_components = 1`, `N_tot = 5,733`), $c_{\mathrm{AKN}} = 0.98308$, passband chiral slope **`0.982×`** $(1/2\pi)$ (**$R^2 = 0.9964$**), adiabatic ramp $T_{\mathrm{ch}}/T_c = 0.946$, UV ceiling $T_{\max}(8.0) = 0.3238$ | [`pillar1b2_thick_bar_summary.csv`](outputs/whitney/pillar1b2_thick_bar_summary.csv) |
| **Pillar 2** — Coupled Semiclassical BI Gravity & Kerr Clocks | [`coupled_semiclassical_akn.py`](engines/coupled_semiclassical_akn.py) | Cell-wise Whitney BI cap **`0.99014 < 1.0`** (Newton–PCG res `8.24e-14`), `40+40` Strang–Midpoint rev **`1.23e-13`**, Zitterbewegung redshift **`0.7901`** vs. $\langle u\rangle_\Psi = 0.8153$, Shapiro delay **`+1.162`**, ADM Kerr `r=3M` ZAMO err **`0.30%`** & `r=2.2M` **`1.61×`** vs. Static | [`pillar2_coupled_summary.csv`](outputs/whitney/pillar2_coupled_summary.csv) |
| **Pillar 3** — Periodic Fibonacci AKN $\mathcal{I}^* \subset SU(2)$ Yang–Mills | [`periodic_akn_approximant.py`](engines/periodic_akn_approximant.py) | `0%`-boundary `AKN 3/2` & `5/3` 3-tori ($\chi = 0$): bulk hysteresis area reduced **`2.33×`** (`0.01323` vs. `0.03082` on `Cubic 13^3`), `33.1%` lower latent heat, intrinsic **`6.87×`** cold $\beta = 14$ bulk activity ($oo/pp = 6.6\times$) | [`pillar3_periodic_ym_summary.csv`](outputs/whitney/pillar3_periodic_ym_summary.csv) |
| **Pillar 4** — Hybrid Quantum Horizon Interface | [`hybrid_horizon_interface.py`](engines/hybrid_horizon_interface.py) | Carved shell `(1677, 4530, 4059, 1204)` + 12-qubit icosahedral scrambler: `60+60` rev **`9.88e-15`**, $S_{\max} = 1.9017$ b, $I_3 = -0.1861$ b, **`4.55×`** pre-diffraction South-Pole excess ($t \le 2.5$), Page RMSE **`0.0708`**, Hayden–Preskill $I = 1.7891$ b (`comp = 4.00e-15`), $\beta_{\mathrm{eff}} = 0.1778$ ($R^2 = 0.9947$) | [`pillar4_hybrid_horizon_summary.csv`](outputs/whitney/pillar4_hybrid_horizon_summary.csv) |
| **Pillar 5** — Preferred-Frame 1-Loop QED & Yukawa Audit | [`preferred_frame_loop_akn.py`](engines/preferred_frame_loop_akn.py) | Continuum Collins et al. limit (`+0.004220 / +0.003377`), Bloch periodicity `4.04e-13`, Ward $m_\gamma^2$ decay **`781.5×`** (`AKN 2/1`) / `17,589.9×` (`Cubic 5^3`), non-decoupling isotropic QED shift $\tilde{\kappa}_{\mathrm{tr}} = \mathbf{+9.44\times 10^{-5}}$ (`AKN`) / `+6.62e-05` (`Cubic`) | [`pillar5_loop_summary.csv`](outputs/whitney/pillar5_loop_summary.csv) |
| **Pillar 6** — Elastic-Metric Strain Waves & Live BI Collapse | [`elastic_metric_strain_akn.py`](engines/elastic_metric_strain_akn.py) | Riemannian Whitney patch `<= 7.90e-16` ($|\det g - 1| \le 1.11\times 10^{-16}$), Born–Huang affine isotropy **`A = 1.000000`** (`0.0000%` `(110)` split; braced $A_{\mathrm{rel}} = 0.9815$), live LIGO `+`/`×` **`RMSE = 0.00377`**, `w_GW / Omega = 1.9946`, **`106.5×`** $N_{\mathrm{out}}$ / **`181.4×`** $E_{\mathrm{out}}$ live BI collapse Hawking turn-on ($R^2 = 0.8737$) | [`pillar6_strain_collapse_summary.csv`](outputs/whitney/pillar6_strain_collapse_summary.csv) |
| **Pillar 7** — Regular BH Lasing vs. Pauli Quenching & Local `PG + λφ⁴` | [`regular_bh_laser_akn.py`](engines/regular_bh_laser_akn.py) | Covariant 3+1D PG bosonic runaway (`Lumped 1.761e8×`, `Consistent 10^113.14×`) vs. unitary Hermitian Kähler–Dirac beats (`max_Gamma = 0.0`, `max_occ = 0.1843 <= 1.0`), 3-way Exp P7-3 transverse deflection: **`57.73%`** AKN vs. **`54.72%`** obliquely rotated Cubic vs. **`0.00%`** axis-aligned Cubic (propagating peaks `1.599 / 1.639 / 1.903`; bulk $k_{\max,\mathrm{bulk}} = 3.865$, `1.70×` Cubic `2.273`; waveguide bdy max `5.065`), local `PG + λφ⁴` PDE (`\|sum(T00)-H\| = 1.14e-13`): PG-only mass inflation (`t_infl = 89.96`) vs. coupled **`1.28e7×`** / **`3.38e7×`** quenching & smooth core erosion (`1.750 -> 1.661`) | [`pillar7_regular_bh_summary.csv`](outputs/whitney/pillar7_regular_bh_summary.csv) |

---

## Visual Highlights

### Pillar 7 — 3D Regular BH Lasing vs. Pauli Quenching & Local 3+1D `PG + λφ⁴` Back-Reaction
![Pillar 7 Regular BH Lasing Audit](outputs/whitney/pillar7_regular_bh_lasing_audit.png)

### Pillar 6 — Pure-3D Elastic-Metric Strain Waves, LIGO Optics & Live BI Collapse Hawking Turn-On
![Pillar 6 Elastic Metric Strain and Collapse](outputs/whitney/pillar6_elastic_metric_and_collapse.png)

### Pillar 2 — Live Semiclassical Born–Infeld Gravity, Matter Back-Reaction & ADM Kerr Clocks
![Pillar 2 Coupled Gravity Matter and ADM Kerr](outputs/whitney/pillar2_coupled_gravity_matter.png)

### Pillar 5 — Bloch-Twisted Preferred-Frame 1-Loop QED & Yukawa Renormalization Audit
![Pillar 5 Preferred-Frame 1-Loop Audit](outputs/whitney/pillar5_preferred_frame_loop_audit.png)

---

## Scope & Known Physical Limits

This repository reports bare-metal numerical experiments and deliberately surfaces negative results and limitations alongside positive findings:

- **Non-decoupling 1-loop preferred-frame shift (Pillar 5):** Under a fixed 3D spatial cutoff, discrete Lorentz-violating 1-loop corrections do not decouple in the continuum limit, leaving a positive isotropic QED speed shift $\tilde{\kappa}_{\mathrm{tr}} = +9.44 \times 10^{-5}$ (`AKN 2/1`) and `+6.62e-05` (`Cubic 5^3`) at $m = 0.60$, plus distinct finite-tick root locations between Yukawa and QED sectors.
- **Isostatic Maxwell threshold on unbraced AKN (Pillar 6):** Because the pure 3D AKN graph has exact mean coordination $z = 6.0000$, unbraced central-force elasticity carries floppy modes under non-affine relaxation (`12` on `AKN 2/1`) and requires local face-diagonal bracing ($k_b > 0$) to recover finite non-affine shear rigidity ($A_{\mathrm{rel}} = 0.9175 \to 0.9815$).
- **Semiclassical & finite-volume scope (Pillars 4 & 7):** Pillar 4 uses an Ehrenfest coupling between a classical Hybrid-Whitney 3D bulk shell and a 12-qubit quantum horizon scrambler rather than full quantized bulk gravity. Pillar 7 evaluates free-fermion unitary Dirac-sea occupations and a classical local `PG + λφ⁴` PDE on finite waveguides with absorbing outer sponges.
- **Finite-torus & phason-strain effects (Pillars 3 & 5):** Periodic rational Fibonacci approximants eliminate open-ball boundary wetting (`19.98% -> 0%`), while preserving small rational-approximant rank-2 phason-strain offsets relative to the infinite quasicrystal.

---

## Repository Layout

```text
kappa_equals_fifty/
├── core/                        # 120-cell topology, 6D->3D AKN cut-and-project & cochain builders
├── engines/                     # 8 Hybrid-Whitney flagship engines + baseline DEC/automaton engines
├── benchmarks/
│   ├── whitney/                 # 9 Hybrid-Whitney pillar verification benchmarks (test_pillar*.py)
│   └── baseline_dec/            # 18 archived diagonal-DEC & automaton verification scripts
├── outputs/
│   ├── whitney/                 # 30 strictly rectangular zero-NaN CSVs & 9 diagnostic PNG figures
│   └── baseline_dec/            # 114 archived baseline CSVs & diagnostic PNG figures
├── papers/
│   └── flagship_paper/          # PRD manuscript source, figures, bibliography & number verifier
├── tests/
│   └── audit_repo.py            # One-command syntax, zero-FFT AST, import & CSV integrity audit
├── CITATION.cff
├── requirements.txt
└── README.md
```

---

## Paper & Reproducibility

- **Manuscript source:** [`papers/flagship_paper/main.tex`](papers/flagship_paper/main.tex) (`revtex4-2`, two-column Physical Review D layout) and [`papers/flagship_paper/references.bib`](papers/flagship_paper/references.bib) (`37` cited entries).
- **Publication figures pipeline:** [`papers/flagship_paper/build_paper_figures.py`](papers/flagship_paper/build_paper_figures.py) generates the five 300-DPI white-background figures in `papers/flagship_paper/figures/` strictly from `outputs/whitney/*.csv` (zero re-simulation, zero FFTs).
- **Automated CSV-to-manuscript verifier:** `python papers/flagship_paper/verify_manuscript_numbers.py` (`34/34` numerical checks, figure-path existence, and bibliography cross-check).
- **Compiled preprint PDF:** Hosted on Zenodo under Concept DOI [`10.5281/zenodo.25449387`](https://doi.org/10.5281/zenodo.25449387) (excluded from Git via `.gitignore`; can be rebuilt locally with `pdflatex` + `bibtex`).

---

## Quickstart & Reproducibility

```bash
pip install -r requirements.txt

# One-command syntax, zero-FFT AST, import, and CSV finiteness audit (< 10 s)
python tests/audit_repo.py

# Reproduce any Hybrid-Whitney pillar benchmark from repo root
python benchmarks/whitney/test_pillar1_whitney_hodge.py
python benchmarks/whitney/test_pillar7_regular_bh_lasing.py

# Earlier diagonal-DEC / automaton baseline benchmarks remain runnable
python benchmarks/baseline_dec/verify_phase1_120cell.py
```

---

## Citation

See [`CITATION.cff`](CITATION.cff) for structured software citation metadata (version `1.0.1`, released `2026-12-20`; software Concept DOI [`10.5281/zenodo.25449300`](https://doi.org/10.5281/zenodo.25449300), paper Concept DOI [`10.5281/zenodo.25449387`](https://doi.org/10.5281/zenodo.25449387)).
