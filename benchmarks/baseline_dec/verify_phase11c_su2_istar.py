r"""Phase 11C verification: non-Abelian SU(2) & discrete I* gauge-fermion sector.

Note: The minimum nonzero I* plaquette action 1 - phi/2 = 0.190983 is the
finite-subgroup hardware discretization gap (discrete I* plaquette action gap)
of the 120-element binary icosahedral group I* \subset SU(2), NOT a continuum
Yang-Mills mass gap.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.cochain_akn import AKNCochainComplex
from core.constants import PHI
from engines.dec_su2_istar_gauge import NonAbelianSU2KDEngine


def run_phase11c_verification(
    out_dir: Path,
) -> tuple[
    dict[str, object],
    dict[str, object],
    dict[str, object],
    dict[str, object],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Execute Experiments 11C-1, 11C-2, 11C-3, and 11C-4 headless and export CSVs."""
    print("=" * 78)
    print("PHASE 11C: NON-ABELIAN SU(2) & DISCRETE I* GAUGE-FERMION SECTOR ON AKN")
    print("=" * 78)
    t0 = time.perf_counter()

    cx65 = AKNCochainComplex(R_phys=6.5)
    eng65 = NonAbelianSU2KDEngine(cx65)
    cx9 = AKNCochainComplex(R_phys=9.0)
    eng9 = NonAbelianSU2KDEngine(cx9)
    cx_ring = AKNCochainComplex(
        R_phys=6.0,
        domain_fn=lambda p: (2.0**2 <= p[0] ** 2 + p[1] ** 2 <= 5.2**2) and (abs(p[2]) <= 2.2),
    )
    eng_ring = NonAbelianSU2KDEngine(cx_ring)

    # 1. Exp 11C-1: Exact I* group & SU(2) / I* algebra, Bianchi & 160-tick reversibility
    res_11c1 = eng65.audit_su2_and_istar_algebra(seed=113, m_chk=0.7, dt=0.08, n_steps=80)
    su2_st: dict[str, float] = res_11c1["su2"]  # type: ignore[assignment]
    ist_st: dict[str, float] = res_11c1["istar"]  # type: ignore[assignment]
    gap_exact = 1.0 - 0.5 * PHI

    print(
        f"[1] Exp 11C-1 Group I* & Algebra (R=6.5, spinor_dof={res_11c1['spinor_dof']}): "
        f"|I*|={res_11c1['istar_order']}, closure={float(res_11c1['closure_err']):.2e}, "  # type: ignore[arg-type]
        f"classes={res_11c1['classes_counts']}, gap={float(res_11c1['delta_istar']):.6f}"  # type: ignore[arg-type]
    )
    for label, st in (("SU(2)", su2_st), ("I*", ist_st)):
        print(
            f"    {label:5s} | herm={st['herm_err']:.1e}, anti={st['anti_err']:.1e}, "
            f"d1d0={st['pure_gauge_d1d0']:.1e}, gcov={st['gauge_cov_err']:.1e}, "
            f"cartan={st['cartan_err']:.1e}, bianchi={st['bianchi_err']:.1e}, "
            f"sw_inv={st['wilson_gauge_inv_err']:.1e}"
        )
    print(
        f"    I* Symplectic (80+80t, dt=0.08) | max_dN={float(res_11c1['max_dN']):.2e}, "  # type: ignore[arg-type]
        f"max_dE={float(res_11c1['max_dE']):.2e}, rev_err={float(res_11c1['rev_err']):.2e}"  # type: ignore[arg-type]
    )

    assert res_11c1["istar_order"] == 120
    assert float(res_11c1["closure_err"]) < 1e-14  # type: ignore[arg-type]
    assert abs(float(res_11c1["delta_istar"]) - gap_exact) < 1e-12  # type: ignore[arg-type]
    for st in (su2_st, ist_st):
        assert st["herm_err"] < 1e-14
        assert st["anti_err"] < 1e-14
        assert st["pure_gauge_d1d0"] < 1e-12
        assert st["gauge_cov_err"] < 1e-13
        assert st["cartan_err"] < 1e-13
        assert st["bianchi_err"] < 1e-13
        assert st["wilson_gauge_inv_err"] < 1e-13
    assert float(res_11c1["max_dN"]) < 1e-13  # type: ignore[arg-type]
    assert float(res_11c1["max_dE"]) < 1e-13  # type: ignore[arg-type]
    assert float(res_11c1["rev_err"]) < 1e-13  # type: ignore[arg-type]

    # 2. Exp 11C-4: Quantized I* Wilson plaquette action spectrum vs Haar SU(2)
    res_11c4 = eng65.audit_istar_wilson_action_spectrum(seed=113)
    rows_11c4: list[dict[str, float | int]] = res_11c4["rows"]  # type: ignore[assignment]
    print(
        f"[2] Exp 11C-4 Plaquette Spectrum (N2={cx65.N2}): "
        f"unique_levels={res_11c4['n_unique_levels']}, in_gap={res_11c4['plaquettes_in_gap']} "
        f"(Haar in gap={res_11c4['haar_in_gap']}), min_nz={float(res_11c4['min_nonzero_istar_action']):.6f}"  # type: ignore[arg-type]
    )
    assert res_11c4["n_unique_levels"] == 9
    assert res_11c4["plaquettes_in_gap"] == 0
    assert abs(float(res_11c4["min_nonzero_istar_action"]) - gap_exact) < 1e-12  # type: ignore[arg-type]
    df_11c4 = pd.DataFrame(rows_11c4)

    # 3. Exp 11C-2: Live Wong isospin precession & pure non-Abelian commutator force
    res_11c2 = eng9.audit_wong_precession_and_commutator_force(dt=0.08, n_steps=64)
    print(
        f"[3] Exp 11C-2 Wong & Commutator Force (R=9.0, spinor_dof={2*eng9.N_tot}): "
        f"Wong slope={float(res_11c2['slope_wong']):.4f} (th 0.60, R2={float(res_11c2['R2_phi']):.5f}) | "  # type: ignore[arg-type]
        f"SW=({float(res_11c2['SW_comm']):.2e} vs {float(res_11c2['SW_nonab']):.2f}), "  # type: ignore[arg-type]
        f"R2_BCH={float(res_11c2['R2_bch']):.5f} | "  # type: ignore[arg-type]
        f"dy=(comm:{float(res_11c2['dy_comm_fin']):+.4f}, up:{float(res_11c2['dy_nonab_up_fin']):+.4f}, "  # type: ignore[arg-type]
        f"dn:{float(res_11c2['dy_nonab_dn_fin']):+.4f}, split={float(res_11c2['split_fin']):+.4f})"  # type: ignore[arg-type]
    )
    assert float(res_11c2["R2_phi"]) > 0.99  # type: ignore[arg-type]
    assert abs(float(res_11c2["slope_wong"]) / 0.60 - 1.0) < 0.08  # type: ignore[arg-type]
    assert float(res_11c2["SW_comm"]) < 1e-11  # type: ignore[arg-type]
    assert abs(float(res_11c2["dy_comm_fin"])) < 0.04  # type: ignore[arg-type]
    assert float(res_11c2["SW_nonab"]) > 50.0  # type: ignore[arg-type]
    assert float(res_11c2["R2_bch"]) > 0.95  # type: ignore[arg-type]
    assert float(res_11c2["dy_nonab_up_fin"]) < -0.18  # type: ignore[arg-type]
    assert float(res_11c2["dy_nonab_dn_fin"]) > 0.12  # type: ignore[arg-type]
    assert float(res_11c2["split_fin"]) > 0.35  # type: ignore[arg-type]

    df_11c2 = pd.DataFrame(
        {
            "t": res_11c2["t"],
            "dx_wong": res_11c2["dx_wong"],
            "sz_wong": res_11c2["sz_wong"],
            "sy_wong": res_11c2["sy_wong"],
            "phi_spin_rad": res_11c2["phi_spin_rad"],
            "phi_wong_exact_rad": res_11c2["phi_wong_exact_rad"],
            "x_comm": res_11c2["x_comm"],
            "dy_comm": res_11c2["dy_comm"],
            "x_na_up": res_11c2["x_na_up"],
            "dy_na_up": res_11c2["dy_na_up"],
            "x_na_dn": res_11c2["x_na_dn"],
            "dy_na_dn": res_11c2["dy_na_dn"],
        }
    )

    # 4. Exp 11C-3: Non-Abelian 4pi spin-1/2 Aharonov-Bohm holonomy on solid-torus ring
    res_11c3 = eng_ring.audit_nonabelian_4pi_aharonov_bohm_ring(dt=0.08, n_steps=200)
    print(
        f"[4] Exp 11C-3 4pi Spin-1/2 AB Ring (N=({cx_ring.N0},{cx_ring.N1},{cx_ring.N2},{cx_ring.N3}), "
        f"chi={cx_ring.chi}): max|W-I|={float(res_11c3['max_B_ring_su2']):.2e}, "  # type: ignore[arg-type]
        f"P0(0)/P0(360)={float(res_11c3['P0_contrast']):.2f}x, "  # type: ignore[arg-type]
        f"<sz>(0/360/720)=({float(res_11c3['sz_0']):+.4f}, {float(res_11c3['sz_360']):+.4f}, {float(res_11c3['sz_720']):+.4f}), "  # type: ignore[arg-type]
        f"R2(cos_h)={float(res_11c3['R2_sz_cos_half']):.6f}, per_720={float(res_11c3['per_720']):.2e}"  # type: ignore[arg-type]
    )
    assert float(res_11c3["max_B_ring_su2"]) < 1e-14  # type: ignore[arg-type]
    assert float(res_11c3["P0_contrast"]) > 12.0  # type: ignore[arg-type]
    assert float(res_11c3["sz_0"]) > 0.85  # type: ignore[arg-type]
    assert float(res_11c3["sz_360"]) < -0.85  # type: ignore[arg-type]
    assert float(res_11c3["R2_sz_cos_half"]) > 0.9999  # type: ignore[arg-type]
    assert float(res_11c3["per_720"]) < 1e-13  # type: ignore[arg-type]
    df_11c3 = pd.DataFrame(res_11c3["rows"])  # type: ignore[arg-type]

    summary_row = {
        "N0_65": float(cx65.N0),
        "N1_65": float(cx65.N1),
        "N2_65": float(cx65.N2),
        "N3_65": float(cx65.N3),
        "spinor_dof_65": float(res_11c1["spinor_dof"]),  # type: ignore[arg-type]
        "istar_order": float(res_11c1["istar_order"]),  # type: ignore[arg-type]
        "closure_err": float(res_11c1["closure_err"]),  # type: ignore[arg-type]
        "delta_istar": float(res_11c1["delta_istar"]),  # type: ignore[arg-type]
        "su2_herm_err": su2_st["herm_err"],
        "su2_anti_err": su2_st["anti_err"],
        "su2_pure_d1d0": su2_st["pure_gauge_d1d0"],
        "su2_gauge_cov_err": su2_st["gauge_cov_err"],
        "su2_cartan_err": su2_st["cartan_err"],
        "su2_bianchi_err": su2_st["bianchi_err"],
        "su2_wilson_inv_err": su2_st["wilson_gauge_inv_err"],
        "istar_herm_err": ist_st["herm_err"],
        "istar_anti_err": ist_st["anti_err"],
        "istar_pure_d1d0": ist_st["pure_gauge_d1d0"],
        "istar_gauge_cov_err": ist_st["gauge_cov_err"],
        "istar_cartan_err": ist_st["cartan_err"],
        "istar_bianchi_err": ist_st["bianchi_err"],
        "istar_wilson_inv_err": ist_st["wilson_gauge_inv_err"],
        "max_dN_160t": float(res_11c1["max_dN"]),  # type: ignore[arg-type]
        "max_dE_160t": float(res_11c1["max_dE"]),  # type: ignore[arg-type]
        "rev_err_160t": float(res_11c1["rev_err"]),  # type: ignore[arg-type]
        "spinor_dof_90": float(2 * eng9.N_tot),
        "wong_slope": float(res_11c2["slope_wong"]),  # type: ignore[arg-type]
        "wong_R2_phi": float(res_11c2["R2_phi"]),  # type: ignore[arg-type]
        "SW_comm": float(res_11c2["SW_comm"]),  # type: ignore[arg-type]
        "SW_nonab": float(res_11c2["SW_nonab"]),  # type: ignore[arg-type]
        "R2_bch": float(res_11c2["R2_bch"]),  # type: ignore[arg-type]
        "dy_comm_fin": float(res_11c2["dy_comm_fin"]),  # type: ignore[arg-type]
        "dy_nonab_up_fin": float(res_11c2["dy_nonab_up_fin"]),  # type: ignore[arg-type]
        "dy_nonab_dn_fin": float(res_11c2["dy_nonab_dn_fin"]),  # type: ignore[arg-type]
        "commutator_split_fin": float(res_11c2["split_fin"]),  # type: ignore[arg-type]
        "max_B_ring_su2": float(res_11c3["max_B_ring_su2"]),  # type: ignore[arg-type]
        "P0_contrast_0_vs_360": float(res_11c3["P0_contrast"]),  # type: ignore[arg-type]
        "sz_0deg": float(res_11c3["sz_0"]),  # type: ignore[arg-type]
        "sz_360deg": float(res_11c3["sz_360"]),  # type: ignore[arg-type]
        "sz_720deg": float(res_11c3["sz_720"]),  # type: ignore[arg-type]
        "R2_sz_cos_half": float(res_11c3["R2_sz_cos_half"]),  # type: ignore[arg-type]
        "per_720": float(res_11c3["per_720"]),  # type: ignore[arg-type]
        "istar_unique_levels": float(res_11c4["n_unique_levels"]),  # type: ignore[arg-type]
        "plaquettes_in_gap": float(res_11c4["plaquettes_in_gap"]),  # type: ignore[arg-type]
        "haar_in_gap": float(res_11c4["haar_in_gap"]),  # type: ignore[arg-type]
        "min_nonzero_istar_action": float(res_11c4["min_nonzero_istar_action"]),  # type: ignore[arg-type]
    }
    df_sum = pd.DataFrame([summary_row])

    out_dir.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(out_dir / "phase11c_su2_istar_summary.csv", index=False)
    df_11c2.to_csv(out_dir / "phase11c_wong_and_commutator_trajs.csv", index=False)
    df_11c3.to_csv(out_dir / "phase11c_nonabelian_ab_ring.csv", index=False)
    df_11c4.to_csv(out_dir / "phase11c_istar_conjugacy_spectrum.csv", index=False)
    print(f"    Exported 4 Phase 11C CSVs in {time.perf_counter() - t0:.2f}s")

    return res_11c1, res_11c2, res_11c3, res_11c4, df_11c2, df_11c3, df_11c4


def render_phase11c_figure(
    res_11c1: dict[str, object],
    res_11c2: dict[str, object],
    res_11c3: dict[str, object],
    res_11c4: dict[str, object],
    df_11c2: pd.DataFrame,
    df_11c3: pd.DataFrame,
    df_11c4: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render dark-theme 4-panel Phase 11C SU(2) & I* gauge-fermion diagnostic figure."""
    bg_fig = "#0b1120"
    bg_ax = "#111827"
    fg_col = "#e2e8f0"
    grid_col = "#1e293b"
    cyan = "#22d3ee"
    sky = "#38bdf8"
    amber = "#fbbf24"
    emerald = "#4ade80"
    rose = "#fb7185"

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.0), facecolor=bg_fig)
    for ax in axes.flat:
        ax.set_facecolor(bg_ax)
        ax.tick_params(colors=fg_col, labelsize=9.2)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(color=grid_col, linestyle="-", linewidth=0.65, alpha=0.55)

    fig.suptitle(
        r"Phase 11C: Non-Abelian $SU(2)$ & Discrete Binary Icosahedral $\mathcal{I}^* \subset SU(2)$ Gauge–Fermion Sector",
        color="#f8fafc",
        fontsize=13.0,
        fontweight="bold",
        y=0.968,
    )

    # --- Panel 1 (Top-Left): Live Wong Isospin Precession + Exp 11C-1 Badge ---
    ax1 = axes[0, 0]
    t_w = df_11c2["t"].to_numpy()
    sz_w = df_11c2["sz_wong"].to_numpy()
    sy_w = df_11c2["sy_wong"].to_numpy()
    phi_sp = df_11c2["phi_spin_rad"].to_numpy()
    phi_ex = df_11c2["phi_wong_exact_rad"].to_numpy()

    l_sz, = ax1.plot(t_w, sz_w, color=cyan, linewidth=2.2, label=r"$\langle\sigma_z\rangle(t)$")
    l_sy, = ax1.plot(t_w, sy_w, color=rose, linewidth=2.2, label=r"$\langle\sigma_y\rangle(t)$")
    ax1.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax1.set_xlim(0.0, float(t_w[-1]) * 1.02)
    ax1.set_ylim(-0.55, 1.32)

    ax1_r = ax1.twinx()
    ax1_r.tick_params(colors=amber, labelsize=9.0)
    for sp in ax1_r.spines.values():
        sp.set_color("#334155")
    l_ph, = ax1_r.plot(t_w, phi_sp, color=amber, linestyle="-", marker="o", markevery=4, markersize=4.4, linewidth=2.0, label=r"$\phi_{\mathrm{spin}}(t)$ (Measured)")
    l_pe, = ax1_r.plot(t_w, phi_ex, color="#fde68a", linestyle="--", linewidth=1.6, label=r"Wong Law $\omega_s \Delta x(t)$")
    ax1_r.set_ylim(-0.45, 1.95)
    ax1_r.set_ylabel(r"Precession Angle $\phi$ (rad, Right Axis)", color=amber, fontsize=10)

    ax1.set_title(
        r"Exp 11C-1 & 11C-2A: Non-Abelian Wong Precession ($\omega_s = 0.60$, $R = 9.0$)",
        color=fg_col,
        fontsize=10.6,
        fontweight="bold",
        pad=9,
    )
    ax1.set_xlabel(r"Evolution Time $t$ (Natural Units)", color=fg_col, fontsize=10)
    ax1.set_ylabel(r"Isospin Components $\langle\sigma_a\rangle$ (Left Axis)", color=cyan, fontsize=10)

    leg1 = ax1.legend(
        [l_sz, l_sy, l_ph, l_pe],
        [l_sz.get_label(), l_sy.get_label(), l_ph.get_label(), l_pe.get_label()],
        loc="upper left",
        ncol=2,
        facecolor="#0f172a",
        edgecolor="#334155",
        fontsize=7.6,
        framealpha=0.94,
    )
    for txt in leg1.get_texts():
        txt.set_color(fg_col)

    ist_st: dict[str, float] = res_11c1["istar"]  # type: ignore[assignment]
    ax1.text(
        0.03,
        0.04,
        f"Exp 11C-1 Exact I* / SU(2):\n"
        f"|I*|={res_11c1['istar_order']} (clos={float(res_11c1['closure_err']):.1e})\n"  # type: ignore[arg-type]
        f"gcov={ist_st['gauge_cov_err']:.1e} | Bianchi={ist_st['bianchi_err']:.1e}\n"
        f"rev(160t)={float(res_11c1['rev_err']):.1e} | Wong R2={float(res_11c2['R2_phi']):.4f}",  # type: ignore[arg-type]
        transform=ax1.transAxes,
        ha="left",
        va="bottom",
        color="#f8fafc",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    # --- Panel 2 (Top-Right): Pure Non-Abelian Commutator Deflection ---
    ax2 = axes[0, 1]
    xc = df_11c2["x_comm"].to_numpy()
    dyc = df_11c2["dy_comm"].to_numpy()
    xu = df_11c2["x_na_up"].to_numpy()
    dyu = df_11c2["dy_na_up"].to_numpy()
    xd = df_11c2["x_na_dn"].to_numpy()
    dyd = df_11c2["dy_na_dn"].to_numpy()

    ax2.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax2.plot(xc, dyc, color="#e2e8f0", linestyle="--", linewidth=2.1, label=rf"Commuting Control ($S_W=0$, $\Delta y={dyc[-1]:+.3f}$)")
    ax2.plot(xu, dyu, color=cyan, linewidth=2.4, label=rf"Non-Abelian $|\uparrow_z\rangle$ ($\Delta y={dyu[-1]:+.3f}$)")
    ax2.plot(xd, dyd, color=rose, linewidth=2.4, label=rf"Non-Abelian $|\downarrow_z\rangle$ ($\Delta y={dyd[-1]:+.3f}$)")
    ax2.plot([xc[-1]], [dyc[-1]], marker="o", markersize=5.0, color="#e2e8f0", linestyle="none")
    ax2.plot([xu[-1]], [dyu[-1]], marker="o", markersize=5.4, color=cyan, linestyle="none")
    ax2.plot([xd[-1]], [dyd[-1]], marker="o", markersize=5.4, color=rose, linestyle="none")

    ax2.set_xlim(float(xc[0]) - 0.15, float(max(xc[-1], xu[-1], xd[-1])) + 0.25)
    ax2.set_ylim(-0.38, 0.34)
    ax2.set_title(
        r"Exp 11C-2B: Pure Commutator Force $F_{xy} = -i[A_x, A_y]$ ($\alpha = 0.72$)",
        color=fg_col,
        fontsize=10.6,
        fontweight="bold",
        pad=9,
    )
    ax2.set_xlabel(r"Packet Centroid $x(t)$ (Bonds)", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"Transverse Deflection $\Delta y(t)$ (Bonds)", color=fg_col, fontsize=10)
    leg2 = ax2.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.8, framealpha=0.94)
    for txt in leg2.get_texts():
        txt.set_color(fg_col)

    ax2.text(
        0.03,
        0.04,
        f"Spatially Constant A_mu Curvature:\n"
        f"SW_comm = {float(res_11c2['SW_comm']):.2e} vs SW_NA = {float(res_11c2['SW_nonab']):.2f}\n"  # type: ignore[arg-type]
        f"BCH -Im(W00) R2 = {float(res_11c2['R2_bch']):.5f}\n"  # type: ignore[arg-type]
        f"Isospin Split = {float(res_11c2['split_fin']):+.3f} Bonds",  # type: ignore[arg-type]
        transform=ax2.transAxes,
        ha="left",
        va="bottom",
        color="#f8fafc",
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=rose, alpha=0.92),
    )

    # --- Panel 3 (Bottom-Left): 4pi Spin-1/2 Non-Abelian AB Ring ---
    ax3 = axes[1, 0]
    th_deg = df_11c3["theta_deg"].to_numpy()
    sz_r = df_11c3["sz_far"].to_numpy()
    cos_h = df_11c3["cos_half_theta"].to_numpy()
    p0_r = df_11c3["P0_far"].to_numpy()
    p0_n = p0_r / p0_r[0]

    th_dense = np.linspace(0.0, 720.0, 361)
    ax3.plot(th_dense, np.cos(0.5 * np.deg2rad(th_dense)), color="#a5f3fc", linestyle="--", linewidth=1.6, label=r"Exact Spin-$1/2$ $\cos(\theta/2)$")
    ax3.plot(th_deg, sz_r, color=cyan, linestyle="none", marker="o", markersize=6.0, label=r"Detector $\langle\sigma_z\rangle(\theta)$")
    ax3.plot(th_deg, p0_n, color=amber, linestyle="-", marker="^", markersize=5.2, linewidth=2.0, label=r"Normalized Parity $P_0(\theta)/P_0(0)$")

    ax3.axvline(360.0, color=rose, linestyle=":", linewidth=1.5, alpha=0.90)
    ax3.axvline(720.0, color=emerald, linestyle=":", linewidth=1.5, alpha=0.90)
    ax3.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)

    ax3.set_xlim(-20.0, 745.0)
    ax3.set_ylim(-1.26, 1.38)
    ax3.set_xticks([0, 120, 240, 360, 480, 600, 720])
    ax3.set_title(
        r"Exp 11C-3: Non-Abelian $4\pi$ Aharonov–Bohm ($17$ $\mathcal{I}^*$ Angles, $B_{\mathrm{ext}} = 0$)",
        color=fg_col,
        fontsize=10.6,
        fontweight="bold",
        pad=9,
    )
    ax3.set_xlabel(r"Zero-Field Solenoid Holonomy Angle $\theta$ (deg)", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"Detector Spin $\langle\sigma_z\rangle$ & Normalized $P_0$", color=fg_col, fontsize=10)
    leg3 = ax3.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", fontsize=7.8, framealpha=0.94)
    for txt in leg3.get_texts():
        txt.set_color(fg_col)

    ax3.text(
        0.03,
        0.04,
        f"Double-Cover Spin-1/2 AB:\n"
        f"360 deg (-I2 in I*): <sz> = {float(res_11c3['sz_360']):+.4f}\n"  # type: ignore[arg-type]
        f"P0(0)/P0(360) = {float(res_11c3['P0_contrast']):.2f}x\n"  # type: ignore[arg-type]
        f"R2(cos h) = {float(res_11c3['R2_sz_cos_half']):.6f} | per720 = {float(res_11c3['per_720']):.1e}",  # type: ignore[arg-type]
        transform=ax3.transAxes,
        ha="left",
        va="bottom",
        color="#f8fafc",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=emerald, alpha=0.92),
    )

    # --- Panel 4 (Bottom-Right): Quantized I* Wilson Spectrum vs Continuous Haar SU(2) ---
    ax4 = axes[1, 1]
    act_h = np.asarray(res_11c4["act_haar"], dtype=np.float64)
    gap_e = 1.0 - 0.5 * PHI
    s_grid = np.linspace(0.0, 2.0, 400)
    wigner_pdf = (2.0 / np.pi) * np.sqrt(np.maximum(s_grid * (2.0 - s_grid), 0.0))

    ax4.axvspan(0.0, gap_e, color="#065f46", alpha=0.28, label=rf"$36^\circ$ Gap $[0, 1-\phi/2 = {gap_e:.4f}]$ (0 $\mathcal{{I}}^*$)")
    ax4.hist(
        act_h,
        bins=np.linspace(0.0, 2.0, 41),
        density=True,
        color=sky,
        alpha=0.32,
        edgecolor="#0284c7",
        linewidth=0.7,
        label=r"Continuous $SU(2)$ Haar Plaquettes",
    )
    l_wig, = ax4.plot(s_grid, wigner_pdf, color="#f8fafc", linestyle="--", linewidth=1.8, label=r"Wigner Semicircle PDF $\frac{2}{\pi}\sqrt{s(2-s)}$")

    ax4_r = ax4.twinx()
    ax4_r.tick_params(colors=amber, labelsize=9.0)
    for sp in ax4_r.spines.values():
        sp.set_color("#334155")
    s_lev = df_11c4["wilson_action_exact"].to_numpy()
    p_fr = df_11c4["plaquette_frac"].to_numpy()
    ax4_r.vlines(s_lev, 0.0, p_fr, colors=amber, linewidth=2.6, label=r"9 Exact $\mathcal{I}^*$ Plaquette Levels")
    l_ist, = ax4_r.plot(s_lev, p_fr, color=amber, linestyle="none", marker="D", markersize=6.4, label=r"9 Exact $\mathcal{I}^*$ Conjugate Classes")

    ax4.set_xlim(-0.04, 2.04)
    ax4.set_ylim(0.0, 0.86)
    ax4_r.set_ylim(0.0, 0.34)
    ax4.set_title(
        r"Exp 11C-4: Quantized $\mathcal{I}^* \subset SU(2)$ Wilson Spectrum vs. Continuous Haar",
        color=fg_col,
        fontsize=10.6,
        fontweight="bold",
        pad=9,
    )
    ax4.set_xlabel(r"Plaquette Wilson Action $s = 1 - \frac{1}{2}\mathrm{Re}\,\mathrm{Tr}(W_f)$", color=fg_col, fontsize=10)
    ax4.set_ylabel(r"Haar $SU(2)$ Plaquette PDF (Left Axis)", color=sky, fontsize=10)
    ax4_r.set_ylabel(r"Discrete $\mathcal{I}^*$ Plaquette Fraction (Right Axis)", color=amber, fontsize=10)

    h4, lbl4 = ax4.get_legend_handles_labels()
    leg4 = ax4.legend(
        h4 + [l_ist],
        lbl4 + [l_ist.get_label()],
        loc="upper right",
        facecolor="#0f172a",
        edgecolor="#334155",
        fontsize=7.6,
        framealpha=0.94,
    )
    for txt in leg4.get_texts():
        txt.set_color(fg_col)

    # 1 - phi/2 = 0.190983 is the finite-subgroup hardware discretization gap of
    # I* subset SU(2), NOT a continuum Yang-Mills mass gap.
    ax4.text(
        0.03,
        0.96,
        f"I* Discrete Action Gap:\n"
        f"9 Classes: {res_11c1['classes_counts']}\n"
        f"I* in Gap = {res_11c4['plaquettes_in_gap']} vs Haar = {res_11c4['haar_in_gap']}\n"
        f"Min Nonzero s = {float(res_11c4['min_nonzero_istar_action']):.6f}",  # type: ignore[arg-type]
        transform=ax4.transAxes,
        ha="left",
        va="top",
        color="#f8fafc",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=amber, alpha=0.92),
    )

    fig.subplots_adjust(left=0.062, right=0.935, bottom=0.070, top=0.905, wspace=0.25, hspace=0.31)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def main() -> None:
    """Execute Phase 11C verification suite and export CSVs and diagnostic plot."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    res_11c1, res_11c2, res_11c3, res_11c4, df_11c2, df_11c3, df_11c4 = run_phase11c_verification(out_dir)

    fig_path = out_dir / "phase11c_su2_istar.png"
    render_phase11c_figure(res_11c1, res_11c2, res_11c3, res_11c4, df_11c2, df_11c3, df_11c4, fig_path)

    print("\n[5] All Phase 11C Verification Checks Passed")
    print(f"    Saved diagnostic figure : {fig_path}")


if __name__ == "__main__":
    main()
