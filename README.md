# `kappa_equals_fifty`


[![Paper 1 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25449387.svg)](https://doi.org/10.5281/zenodo.25449387)
[![Paper 2 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25631272.svg)](https://doi.org/10.5281/zenodo.25631272)
[![Paper 3 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25661247.svg)](https://doi.org/10.5281/zenodo.25661247)
[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25449300.svg)](https://doi.org/10.5281/zenodo.25449300)


**Zero-FFT, structure-preserving Hybrid-Whitney Discrete Exterior Calculus (DEC) computational physics laboratory on the 3D Ammann–Kramer–Neri (AKN) golden-rhombohedral quasicrystal and 120-cell / Poincaré dodecahedral geometry.**

This repository provides a self-contained, bare-metal Python suite for studying discrete exterior calculus, metric-consistent Hodge duals, coupled semiclassical gravity–matter dynamics, non-Abelian $\mathcal{I}^* \subset SU(2)$ lattice gauge theory, finite-dimensional horizon scrambling, preferred-frame 1-loop renormalization, elastic-metric strain waves, and regular black-hole lasing vs. fermionic Pauli quenching—strictly without FFTs or periodic cubic grids (except in explicit matched cubic controls).

- **Exact discrete topology:** Nilpotent coboundaries ($d_1 d_0 = 0$, $d_2 d_1 = 0$), orphan-free pruned golden rhombohedra, and exact rational Fibonacci $F_{n+1}/F_n$ periodic 3-tori (`0%` boundary faces, $\chi = 0$).
- **Zero-FFT compliance:** Verified by AST scan across every `.py` module in `core/`, `engines/`, `benchmarks/`, and `tests/`.
- **Reproducible outputs:** All flagship diagnostics are exported as strictly rectangular, zero-`NaN`, finite CSV tables alongside dark-theme four-panel figures in `outputs/whitney/`. Paper 2 icosahedral/phason diagnostics (`16` CSVs, `7` white-background figures) live in `outputs/icosahedral_phason/`. Paper 3 curved-GR, Weitzenböck, and GW/tidal diagnostics (`17` CSVs, `5,101` rows, `5` diagnostic figures) live in `outputs/curved_gr_gw/`. Earlier diagonal-DEC and automaton baseline studies are preserved cleanly under `benchmarks/baseline_dec/` and `outputs/baseline_dec/`.

---

## Publications & Repository Map

| Paper | Status | Code & Audited Outputs | Manuscript Path |
| :--- | :--- | :--- | :--- |
| **Paper 1 (Flagship, `v1.0.1`)** — Hybrid-Whitney DEC on the 3D AKN Quasicrystal (Pillars 1–7) | **Published** (Paper DOI [`10.5281/zenodo.25449387`](https://doi.org/10.5281/zenodo.25449387)) | [`benchmarks/whitney/`](benchmarks/whitney/) & [`outputs/whitney/`](outputs/whitney/) (`30` CSVs, `9` PNGs) — all `v1.0.1` code, CSVs, and `verify_manuscript_numbers.py` (`36/36`) remain completely unmodified | [`papers/flagship_paper/`](papers/flagship_paper/) |
| **Paper 2 (Companion, `v1.1.0`)** — *Symmetry-Protected Icosahedral Defect Shells, Semiclassical Electrodynamics of Dodecahedral $C_{20}$ Cages, and Synthetic Six-Dimensional Phason-Modulated Dynamics on a 3D Hybrid-Whitney Quasicrystal* | **Published** (Paper 2 DOI [`10.5281/zenodo.25631272`](https://doi.org/10.5281/zenodo.25631272)) | [`benchmarks/icosahedral_phason/`](benchmarks/icosahedral_phason/) (Suites `I`, `D`, `PD`, `Ph`) & [`outputs/icosahedral_phason/`](outputs/icosahedral_phason/) (`16` CSVs, `7` PNGs) | [`papers/icosahedral_phason_paper/`](papers/icosahedral_phason_paper/) |
| **Paper 3 (Companion, `v1.2.0`)** — *Full General-Relativistic Optics, Curved-Space Weitzenböck Spectral Topology, and Semiclassical Gravitational-Wave and Tidal Matter Coupling on a 3D Hybrid-Whitney Quasicrystal* | **Published** (Paper 3 DOI [`10.5281/zenodo.25661247`](https://doi.org/10.5281/zenodo.25661247)) | [`benchmarks/curved_gr_gw/`](benchmarks/curved_gr_gw/) (Suites `W1–W4`, `GC1`, `B1–B3`, `GW1–GW4`, `GC2`) & [`outputs/curved_gr_gw/`](outputs/curved_gr_gw/) (`17` CSVs, `5,101` rows, `5` PNGs) | [`papers/curved_gr_gw_paper/`](papers/curved_gr_gw_paper/) (`50/50` verifier checks, `58` verified references, `5` figures) |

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

## Verified Results — Paper 2: Icosahedral Matter, $C_{20}$ Optics & 6D Phason Reactions (`outputs/icosahedral_phason/`)

All numbers below are bound verbatim to the audited CSV datasets in [`outputs/icosahedral_phason/`](outputs/icosahedral_phason/) (shared Peierls $U(1)$ & periodic `AKN 3/2` base: [`akn_peierls_ehrenfest_core.py`](engines/akn_peierls_ehrenfest_core.py)).

| Suite | Engine (`engines/`) | Headline Verified Results | Key Audited CSV |
| :--- | :--- | :--- | :--- |
| **Suite I** (`I1–I4`) — 5-Fold Shells, $C_{20}$ Cage & Mackay Path | [`icosahedral_shells_engine.py`](engines/icosahedral_shells_engine.py) | 0-form $d$-shell protection **`452.8×`** ($V_0=40$, `187.2×` at $V_0=24$), crystal-forbidden `4+3` $G_u$ quartet (`gap = 0.1857`, `6.74×` vs. Cubic `1+3+3` err `2.55e-14`), $C_{20}$ protection **`175.9×`** (`0`-form $H_g$), **`104.3×`** (native $G_u$), **`6.07× / 13.8×`** (`I2B` Full-KD $H_g/G_u$), Mackay `N=9` AKN favors Ico (`+0.5787`) vs. Cubic favors Cubo (`-0.3220`) | [`icosahedral_shells_summary.csv`](outputs/icosahedral_phason/icosahedral_shells_summary.csv) |
| **Suite D** (`D1–D4`) — $C_{20}$ Electrodynamics, $1@C_{20}$ Decoupling & Spinless 4D $G_u$ JT | [`dodecahedral_optics_endohedral_engine.py`](engines/dodecahedral_optics_endohedral_engine.py) | Full-KD dark suppression $D^2(T_{1u}\!\to\!A_g)/D^2(H_g\!\to\!A_g)=$ **`3,630.9×`** (`Q = 61.0`, live B1/Dark beat `11.32×`, freq.-scaled near-field `6.30×`, ground `1.27e-28`), `1@C_20` decoupling `8.38× / 15.26×`, vertex/pentagon escape barrier **`850.1×`**, off-center dipole switch **`84.25×`**, spinless 4D $G_u$ JT cusp (`-0.3256` 0-form, `-0.1046` Full-KD) | [`dodecahedral_optics_endohedral_summary.csv`](outputs/icosahedral_phason/dodecahedral_optics_endohedral_summary.csv) |
| **Suite PD** (`PD1–PD4`) — 6D Phason Parity Dial & Convergence | [`phason_c20_bridge_engine.py`](engines/phason_c20_bridge_engine.py) | Parity-exact $\sin^2\phi$ switch on Full-KD $C_{20}$ (`λ=0.30`): **`12.10×`** (`R² = 0.9932`, Cubic solver null span `7.10e-27`), live dynamic dipole beat $\Delta|p|$ **`9.20×`** (`PD2`, ground `A_g` static `|p_0|=0.6580`, `Δ|p|=0`, `E_rad=4.72e-28`) & **`5.97×`** (`PD3`, `dE_ledger=1.75e-05`), convergence $R_{\mathrm{phys}}=4.8\text{–}6.6$ (`P_1d(24): 188.1× → 186.6×`, aligned `I2B` $R=5.4\text{–}6.0$: **`6.07× → 5.73×`** $H_g$, **`13.82× → 21.83×`** $G_u$, `D²: 3,630.9× → 3,341.1×`) | [`phason_c20_bridge_summary.csv`](outputs/icosahedral_phason/phason_c20_bridge_summary.csv) |
| **Suite Ph** (`Ph1–Ph4`) — 6D Re-Tiling Pumping & Synthetic Phason Dynamics (`AKN 3/2`) | [`phason_reactions_engine.py`](engines/phason_reactions_engine.py) | **`176`** exact tile flips (`hop err 1.11e-15`) & lowest-harmonic Bragg pumping $\Delta x = -L/\varphi^2 =$ **`-2.7528`** (`err 3.55e-15`), local non-quantized charge pump `ΔQ_0 = 0.2031` (Cubic `3.68e-15`), 2D Berry holonomy **`R² = 0.9997`** (`Φ_0 = 0` gives `0.0`, Cubic `4.79e-16`), zero-$E$ phason-fission `d_max = 7.71` vs. `4×` blue `2.78` (`10.94×` recoil, Cubic `1s*=1.43e-32`), **`18.62%`** phason-to-photon transduction (`E_EM = 0.04775` vs. exact Cubic $\mathbf{x}_\perp \equiv 0$ solver null `1.79e-26`, `dE_ledger = 2.40e-05`) | [`phason_reactions_summary.csv`](outputs/icosahedral_phason/phason_reactions_summary.csv) |

---

## Verified Results — Paper 3: Full-GR Optics, Weitzenböck Topology & Semiclassical GW/Tidal Coupling (`outputs/curved_gr_gw/`)

All numbers below are bound verbatim to the audited CSV datasets in [`outputs/curved_gr_gw/`](outputs/curved_gr_gw/) (`17` CSVs, `5,101` rows, `0` `NaN`, `0` `Inf`).

| Suite | Engine (`engines/`) | Headline Verified Results | Key Audited CSV |
| :--- | :--- | :--- | :--- |
| **Suites `W1–W4`** — PPN Optics, $S^3/H^3$ Weitzenböck, Schwarzschild $\psi^4$ & $\beta_2=1$ Topology | [`full_gr_weitzenbock_engine.py`](engines/full_gr_weitzenbock_engine.py) | `W1` constitutive speed/impedance err `6.65e-16`, Shapiro doubling **`2.0075×`** ($R^2 = 0.999705$), `W1C` TT $\|\det g - 1\| \le 2.66\times 10^{-15}$, `W2` $S^3/H^3$ slope **`1.9883`** lumped vs. `2.9085` consistent, `W3` true isotropic Schwarzschild ($\psi^4 I_3$, $M_{\mathrm{src}}=0.8$, $\epsilon^2=0.25$) tidal split **`0.03241`** vs. $\langle\mathrm{Ric}^{(3)}\rangle = 0.03165$ (`2.4%`, drift `3.49e-14`), `W4` $S^2\times I$ $\beta_2=1$ zero mode $\max\|\lambda_0\| = \mathbf{4.38\times 10^{-17}}$ across 5 metrics (`15`-decade gap $\min\lambda_1 = 0.0998$, ball $\min\lambda_0 = 0.1252$, $\|\Phi_{S^2}\| \ge 7.366$) | [`full_gr_summary.csv`](outputs/curved_gr_gw/full_gr_summary.csv) |
| **Suite `GC1`** — Wide-Aperture Lensing & FEEC $M_0$ Resolution | [`weitzenbock_lensing_closure_engine.py`](engines/weitzenbock_lensing_closure_engine.py) | `GC1A` wide-aperture matched-screen PPN lensing ($R_{\mathrm{phys}} = 8.0$: $\theta = \mathbf{2.0069\times}$, $\Delta y_{\mathrm{scr}} = \mathbf{1.9897\times}$, $R^2 = 0.99994 / 0.99999$; $R_{\mathrm{phys}} = 9.5$: `1.9974× / 1.9640×`), `GC1B` FEEC mass-matrix resolution: consistent-$M_0$ linear patch `0.00` AKN / `2.28e-16` Cubic, checkerboard amplification `5.787×`, exact $S^3$ Hodge split ($\Delta\lambda_T = 1.11\times 10^{-15}$, $\Delta\lambda_L = 1.05\times 10^{-15}$), soft-trap ($w_{\mathrm{trap}} = 0.25$) gap relaxes from $R_{\mathrm{phys}} = 6.0$ (`+2.68%` AKN / `+2.42%` Cubic) to $R_{\mathrm{phys}} = 8.0$ (**`2.2090 / 2.2521`**, **`+1.95%`** AKN; `2.0837 / 2.1066`, **`+1.10%`** Cubic) | [`gc1_weitzenbock_lensing_summary.csv`](outputs/curved_gr_gw/gc1_weitzenbock_lensing_summary.csv) |
| **Suites `B1–B3`** — Kinematic Clocks, Fresnel Mirrors & Geon/Birkhoff Analogs | [`curved_optics_clocks_engine.py`](engines/curved_optics_clocks_engine.py) | `B1` 3D waveguide $L_2$ kinematic time dilation (**`RMSE = 0.0265`**, **$R^2 = 0.9634$**; Zitterbewegung `RMSE = 0.0141`; linear $L_1$ falsified `RMSE = 0.3141`), `B2` uniform constitutive err `1.87e-16`, Shapiro **`2.117×`** ($Z_c = 1$) vs. asymmetric Fresnel mirror **`4.271×`** backscatter ($t=4$; `2.206×` at $t=5$), `B3A` scalar-gravity geon-well redshift **`0.8936×`**, `B3B` shell-theorem Birkhoff analog **`0.1154`** at $t=3.5$ (`40+40` Strang rev `1.25e-14`, energy transfer err `1.78e-15`) | [`curved_optics_clocks_summary.csv`](outputs/curved_gr_gw/curved_optics_clocks_summary.csv) |
| **Suites `GW1–GW4`** — Spin-2 Weber Bar, Bond Dissociation & Vacuum Weyl Fission | [`gw_tidal_fission_engine.py`](engines/gw_tidal_fission_engine.py) | Periodic `AKN 3/2` spin-2 TT Weber-bar resonance at $1.00\,\omega_{\mathrm{vib}}$ (**`5,603×`** red / **`4,518×`** blue recoil), exact $\cos^2(2\theta)$ antenna ($R^2 = 0.9974 / 0.9965$, **`1,316×`** $0^\circ/45^\circ$ extinction), bond dissociation threshold $h_{\mathrm{crit}} = 0.1361$ ($d_{\mathrm{phys,max}} = 12.722$, $t_{\mathrm{half}} = 52.43$; Morse dephasing `3.593`; **`243.9× / 339.2×`** spin-2 lockout), `GW3` dimer-seeded transduction ($q^2$ $R^2 = 0.99921$, `6.711×` polar/sym, `30.51×` $h_+/h_\times$, null `4.98e-27`), `GW4` zero-Coulomb vacuum Weyl $4\to 2+2$ spaghettification ($M_{\mathrm{core}}\kappa_{\mathrm{Roche}} = 0.142$, $d_{\mathrm{pair,end}} = 4.988$, intact daughters `2.049 / 2.168`, Pauli orth `3.43e-13`, ledger `3.58e-04`) | [`gw_tidal_fission_summary.csv`](outputs/curved_gr_gw/gw_tidal_fission_summary.csv) |
| **Suite `GC2`** — Cavity-Band Transduction & Live Weyl Tidal Near-Field EM | [`tidal_qed_bridge_engine.py`](engines/tidal_qed_bridge_engine.py) | `GC2B` direct sweep from vibrational induction ($kL = 1.563$, $f_{\mathrm{mag}} = 8.80\%$) into propagating transverse cavity band ($kL = 6.412$, $f_{\mathrm{mag}}$ jumps **`4.880×`** to **`42.92%`** $h_+$ and **`5.447×`** to **`47.91%`** $h_\times$; empty-torus null **`0.0`** identically), `GC2A` live 4-fermion Peierls $U(1)$ near-field EM transient ($q=0$ recovery `5.15e-14`, Larmor $q^2$ $R^2 = 0.99090$, Super/Sub **`27.53×`** full / **`18.76×`** pre-wrap, Super/Zero `48.48×`, `~96%` static-$\rho_0$ Coulomb quadrupole; polar $2A+2B$ vs. sym. $4A$: $E_{\mathrm{mag}}$ `1.168×` full / `1.120×` pre-wrap, $\Delta p_z$ `2.407×`, net $\|\Delta p_z\|$ `5.857×`, Pauli orth `3.71e-13`, Gauss `6.03e-14`, $\|d_2 B\| = 2.08\times 10^{-17}$, ledger `3.94e-04`) | [`tidal_qed_bridge_summary.csv`](outputs/curved_gr_gw/tidal_qed_bridge_summary.csv) |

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
- **Prescribed metrics, strong-strain acceleration & periodic near-field scope (Paper 3):** Suites `W1–W4`, `GC1`, `GW1–GW4`, and `GC2` evolve semiclassical Ehrenfest trajectories on prescribed background metrics (isotropic PPN, $S^3/H^3$, regularized isotropic Schwarzschild $\psi^4 I_3$ with $\epsilon^2 = 0.25$ yielding residual $\langle R_g^{(3)}\rangle = 9.429\times 10^{-3}$, homogeneous $k_{\mathrm{GW}} = 0$ TT bursts, or Ricci-flat Weyl tidal potentials) without dynamical metric back-reaction on $g_{ij}$; `GW1–GW3` use accelerated strains ($h_0 \in [0.04, 0.30]$), and periodic `AKN 3/2` ($L_{\mathrm{box}} = 7.206829$, half-box $3.603$ crossed at $t_{\mathrm{half}} = 52.43 / 16.32 / 15.86\text{–}16.12$) retains a fixed $t=0$ neutralizing charge background $\rho_0$ responsible for the `~96%` longitudinal Coulomb quadrupole in `GC2A`.

---

## Repository Layout

```text
kappa_equals_fifty/
├── core/                        # 120-cell topology, 6D->3D AKN cut-and-project & cochain builders
├── engines/                     # 8 flagship + 5 Paper 2 + 5 Paper 3 engines + baseline engines
├── benchmarks/
│   ├── whitney/                 # Paper 1 (flagship): 9 Hybrid-Whitney pillar benchmarks (test_pillar*.py)
│   ├── icosahedral_phason/      # Paper 2 (v1.1.0): 4 Suites I, D, PD, Ph runners
│   ├── curved_gr_gw/            # Paper 3 (v1.2.0): 5 Suites W, GC1, B, GW, GC2 runners
│   └── baseline_dec/            # 18 archived diagonal-DEC & automaton verification scripts
├── outputs/
│   ├── whitney/                 # Paper 1: 30 strictly rectangular zero-NaN CSVs & 9 PNG figures
│   ├── icosahedral_phason/      # Paper 2: 16 strictly rectangular zero-NaN CSVs & 7 PNG figures
│   ├── curved_gr_gw/            # Paper 3: 17 strictly rectangular zero-NaN CSVs (5,101 rows) & 5 PNG figures
│   └── baseline_dec/            # 114 archived baseline CSVs & diagnostic PNG figures
├── papers/
│   ├── flagship_paper/          # Paper 1 PRD manuscript source, figures, bib & number verifier
│   ├── icosahedral_phason_paper/# Paper 2 PRB manuscript source, figures, bib & number verifier
│   └── curved_gr_gw_paper/      # Paper 3 PRD manuscript source, figures, bib & number verifier
├── tests/
│   └── audit_repo.py            # One-command syntax, zero-FFT AST, import & CSV/PNG audit
├── CITATION.cff
├── requirements.txt
└── README.md
```

---

## Paper & Reproducibility

- **Paper 1 (Flagship, `v1.0.1`) manuscript source:** [`papers/flagship_paper/main.tex`](papers/flagship_paper/main.tex) (`revtex4-2`, two-column Physical Review D layout) and [`papers/flagship_paper/references.bib`](papers/flagship_paper/references.bib) (`37` cited entries).
- **Paper 1 publication figures & verifier:** [`papers/flagship_paper/build_paper_figures.py`](papers/flagship_paper/build_paper_figures.py) generates five 300-DPI white-background figures in `papers/flagship_paper/figures/` strictly from `outputs/whitney/*.csv` (zero re-simulation, zero FFTs); `python papers/flagship_paper/verify_manuscript_numbers.py` (`36/36` numerical checks, figure-path existence, and bibliography cross-check).
- **Paper 1 compiled preprint PDF:** Hosted on Zenodo under Concept DOI [`10.5281/zenodo.25449387`](https://doi.org/10.5281/zenodo.25449387) (excluded from Git via `.gitignore`; can be rebuilt locally with `pdflatex` + `bibtex`).
- **Paper 2 (Companion, `v1.1.0`) manuscript source & verifier:** [`papers/icosahedral_phason_paper/main.tex`](papers/icosahedral_phason_paper/main.tex) (`revtex4-2`, two-column Physical Review B layout), [`papers/icosahedral_phason_paper/references.bib`](papers/icosahedral_phason_paper/references.bib) (`49` cited entries), [`papers/icosahedral_phason_paper/build_paper_figures.py`](papers/icosahedral_phason_paper/build_paper_figures.py) (five 300-DPI figures from `outputs/icosahedral_phason/*.csv`), and `python papers/icosahedral_phason_paper/verify_manuscript_numbers.py` (`42/42` checks). The compiled preprint PDF is hosted on Zenodo under Concept DOI [`10.5281/zenodo.25631272`](https://doi.org/10.5281/zenodo.25631272) (excluded from Git via `.gitignore`; can be rebuilt locally with `pdflatex` + `bibtex`).
- **Paper 3 (Companion, `v1.2.0`) manuscript source & verifier:** [`papers/curved_gr_gw_paper/main.tex`](papers/curved_gr_gw_paper/main.tex) (`revtex4-2`, two-column Physical Review D layout), [`papers/curved_gr_gw_paper/references.bib`](papers/curved_gr_gw_paper/references.bib) (`58` cited entries), [`papers/curved_gr_gw_paper/build_paper_figures.py`](papers/curved_gr_gw_paper/build_paper_figures.py) (five 300-DPI figures from `outputs/curved_gr_gw/*.csv`), and `python papers/curved_gr_gw_paper/verify_manuscript_numbers.py` (`50/50` checks). The compiled preprint PDF is hosted on Zenodo under Concept DOI [`10.5281/zenodo.25661247`](https://doi.org/10.5281/zenodo.25661247) (excluded from Git via `.gitignore`; rebuilds cleanly in `13` pages with `pdflatex` + `bibtex`).

---

## Quickstart & Reproducibility

```bash
pip install -r requirements.txt

# One-command syntax, zero-FFT AST, stale-ref, import, and CSV/PNG audit (< 15 s)
python tests/audit_repo.py

# Paper 1 (Flagship, v1.0.1): reproduce any Hybrid-Whitney pillar benchmark
python benchmarks/whitney/test_pillar1_whitney_hodge.py
python benchmarks/whitney/test_pillar7_regular_bh_lasing.py

# Paper 2 (v1.1.0): reproduce icosahedral matter, C_20 optics & 6D phason suites
python benchmarks/icosahedral_phason/test_icosahedral_shells.py
python benchmarks/icosahedral_phason/test_dodecahedral_optics_endohedral.py
python benchmarks/icosahedral_phason/test_phason_c20_bridge.py
python benchmarks/icosahedral_phason/test_phason_reactions.py

# Paper 3 (v1.2.0): reproduce full-GR optics, Weitzenböck topology & GW/tidal suites
python benchmarks/curved_gr_gw/test_full_gr_weitzenbock.py
python benchmarks/curved_gr_gw/test_weitzenbock_lensing_closure.py
python benchmarks/curved_gr_gw/test_curved_optics_clocks.py
python benchmarks/curved_gr_gw/test_gw_tidal_fission.py
python benchmarks/curved_gr_gw/test_tidal_qed_bridge.py

# Earlier diagonal-DEC / automaton baseline benchmarks remain runnable
python benchmarks/baseline_dec/verify_phase1_120cell.py
```

---

## Citation

See [`CITATION.cff`](CITATION.cff) for structured software citation metadata (version `1.2.0`, released `2026-12-25`; software Concept DOI [`10.5281/zenodo.25449300`](https://doi.org/10.5281/zenodo.25449300), Paper 1 Concept DOI [`10.5281/zenodo.25449387`](https://doi.org/10.5281/zenodo.25449387), Paper 2 Concept DOI [`10.5281/zenodo.25631272`](https://doi.org/10.5281/zenodo.25631272), Paper 3 Concept DOI [`10.5281/zenodo.25661247`](https://doi.org/10.5281/zenodo.25661247)). Releases `v1.0.1` and `v1.1.0` remain archived under the same software Concept DOI.
