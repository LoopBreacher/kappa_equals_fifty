r"""Phase 9 (Option A) verification: AKN DEC cochain complex, Maxwell invariants, and Born-Infeld EM."""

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
from engines.dec_maxwell_born_infeld import DECMaxwellBornInfeldEngine


def run_phase9_verification(
    out_dir: Path,
) -> tuple[
    pd.DataFrame,
    dict[str, float],
    dict[str, float],
    dict[str, np.ndarray],
    pd.DataFrame,
    dict[str, float],
    dict[str, float],
    dict[str, np.ndarray],
]:
    """Execute Experiments 9A, 9B, 9C, and 9D headless and export verified CSVs."""
    print("=" * 78)
    print("PHASE 9 (OPTION A): AKN DEC COCHAIN COMPLEX, MAXWELL & BORN-INFELD EM")
    print("=" * 78)
    t0 = time.perf_counter()

    # 1. Exp 9A: Build and audit R=6.5 reference & R=10.5 main AKN cochain complexes
    cx_ref = AKNCochainComplex(R_phys=6.5)
    cx_main = AKNCochainComplex(R_phys=10.5)
    aud_ref = cx_ref.topological_audit()
    aud_main = cx_main.topological_audit()

    area_exact = float(2.0 / np.sqrt(5.0))
    rows_9a = [aud_ref, aud_main]
    print("[1] Exp 9A AKN Cochain Complex Audit:")
    for aud in rows_9a:
        assert int(aud["chi"]) == 1, f"Euler characteristic chi != 1: {aud['chi']}"
        assert int(aud["nnz_d1d0"]) == 0, f"d1 @ d0 non-zero: {aud['nnz_d1d0']}"
        assert int(aud["nnz_d2d1"]) == 0, f"d2 @ d1 non-zero: {aud['nnz_d2d1']}"
        assert abs(float(aud["face_area_max"]) - area_exact) < 1e-12
        assert abs(float(aud["vol_ratio"]) - PHI) < 1e-10
        print(
            f"    R={aud['R_phys']:4.1f} | N=({aud['N0']}, {aud['N1']}, {aud['N2']}, {aud['N3']}) "
            f"| chi={aud['chi']} | nnz=({aud['nnz_d1d0']}, {aud['nnz_d2d1']}) "
            f"| vol_ratio={aud['vol_ratio']:.6f} | mean_int_fpe={aud['mean_int_faces_per_edge']:.4f}"
        )
    df_9a = pd.DataFrame(rows_9a)

    eng = DECMaxwellBornInfeldEngine(cx_main)

    # 2. Exp 9B-1: Exact discrete Maxwell invariants
    inv_9b1 = eng.audit_exact_maxwell_invariants(dt=0.20, n_drive=4, n_free=30)
    print(
        f"[2] Exp 9B-1 Maxwell Invariants: lam_max={inv_9b1['lam_max']:.4f}, CFL={inv_9b1['cfl_limit']:.4f}, "
        f"gauge={inv_9b1['gauge_err']:.2e}, divB={inv_9b1['max_divB']:.2e}, "
        f"gauss={inv_9b1['max_gauss_err']:.2e}, symp_dH={inv_9b1['max_symplectic_dH']:.2e}, "
        f"rev=({inv_9b1['rev_err_E']:.2e}, {inv_9b1['rev_err_B']:.2e})"
    )
    assert inv_9b1["dt"] < inv_9b1["cfl_limit"]
    assert inv_9b1["gauge_err"] < 1e-13
    assert inv_9b1["max_divB"] < 1e-14
    assert inv_9b1["max_gauss_err"] < 1e-13
    assert inv_9b1["max_symplectic_dH"] < 1e-13
    assert inv_9b1["rev_err_E"] < 1e-13
    assert inv_9b1["rev_err_B"] < 1e-13

    # 3. Exp 9B-2: Hertzian dipole wave speed, sin^2(theta) Poynting pattern, polarization
    dip_9b2, dip_arrays = eng.audit_hertzian_dipole_wave(omega=0.90, dt=0.20, n_steps=65, r_obs=6.0)
    print(
        f"[3] Exp 9B-2 Hertzian Dipole (R=6.0): c_phase_EM={dip_9b2['c_phase_em']:.5f}, "
        f"R2_dip={dip_9b2['r2_dipole']:.5f}, I(5)/I(90)={dip_9b2['pole_to_eq_ratio']:.5f}, "
        f"z_pol={dip_9b2['z_pol_purity']:.4f}, |B.r|/|B|={dip_9b2['b_transversality']:.4f}, "
        f"|E.B*|={dip_9b2['eb_orthogonality']:.4f}, S.r/|S|={dip_9b2['poynting_radial_align']:.4f}"
    )
    assert abs(dip_9b2["c_phase_em"] - 1.0) < 0.03
    assert dip_9b2["r2_dipole"] > 0.90
    assert dip_9b2["pole_to_eq_ratio"] < 0.03
    assert dip_9b2["z_pol_purity"] > 0.98
    assert dip_9b2["b_transversality"] < 0.12
    assert dip_9b2["eb_orthogonality"] < 0.12
    assert dip_9b2["poynting_radial_align"] > 0.98

    df_9b = pd.DataFrame([{**inv_9b1, **dip_9b2}])
    df_dip_prof = pd.DataFrame(
        {
            "theta_deg": np.asarray(dip_arrays["theta_deg"], dtype=np.float64),
            "S_rad_qc_norm": np.asarray(dip_arrays["S_rad_qc_norm"], dtype=np.float64),
            "sin2_theta_exact": np.asarray(dip_arrays["sin2_theta_exact"], dtype=np.float64),
        }
    )

    # 4. Exp 9C: Born-Infeld point charge
    bi_rows, bi_sum = eng.audit_born_infeld_point_charge(
        q_list=(1.0, 6.0, 15.0, 35.0, 80.0, 160.0, 260.0), E_max=1.0
    )
    print(
        f"[4] Exp 9C Born-Infeld Point Charge: lin_R2={bi_sum['r2_coulomb']:.5f} "
        f"(pref_err={bi_sum['coulomb_pref_err_pct']:+.2f}%), "
        f"high-q p_inf={bi_sum['bi_power_exp_inf']:.4f}, p_box={bi_sum['bi_power_exp_box']:.4f}"
    )
    assert bi_sum["r2_coulomb"] > 0.985
    assert abs(bi_sum["coulomb_pref_err_pct"]) < 6.0
    for r_bi in bi_rows:
        assert r_bi["max_E_over_Emax"] < 1.0
        assert r_bi["gauss_res"] < 1e-11
        print(
            f"    q={r_bi['q']:5.1f} | r0={r_bi['r0_bi']:.3f} | maxE={r_bi['max_E_over_Emax']:.5f} "
            f"| U_box={r_bi['U_bi_box']:7.2f} | U_inf={r_bi['U_bi_inf_corr']:7.2f} "
            f"| U_1934={r_bi['U_bi_1934_exact']:7.2f} | U_Max={r_bi['U_maxwell']:7.2f} "
            f"| res={r_bi['gauss_res']:.2e}"
        )
    assert 1.45 <= bi_sum["bi_power_exp_inf"] <= 1.65
    assert 1.45 <= bi_sum["bi_power_exp_box"] <= 1.65
    df_9c = pd.DataFrame(bi_rows)

    # 5. Exp 9D: Coordinate-free Hodge-1 swirl cross-check
    swirl_sum, swirl_prof = eng.audit_hodge1_swirl_crosscheck(r_orb=4.2)
    print(
        f"[5] Exp 9D Hodge-1 Swirl: div_j1={swirl_sum['div_j1_max']:.2e}, div_B2={swirl_sum['div_B2_max']:.2e}, "
        f"face_R2={swirl_sum['face_flux_r2']:.4f} (slope={swirl_sum['face_flux_slope']:.4f}), "
        f"orbit R2_z={swirl_sum['orbit_r2_bz']:.4f}, R2_x={swirl_sum['orbit_r2_bx']:.4f}, "
        f"Bz(90)={swirl_sum['Bz_pole_90deg']:+.5f}, Bz(0)={swirl_sum['Bz_eq_0deg']:+.5f}"
    )
    assert swirl_sum["div_j1_max"] < 1e-14
    assert swirl_sum["div_B2_max"] < 1e-14
    assert swirl_sum["face_flux_r2"] > 0.82
    assert 0.88 <= swirl_sum["face_flux_slope"] <= 1.08
    assert swirl_sum["orbit_r2_bz"] > 0.85
    assert swirl_sum["orbit_r2_bx"] > 0.88
    assert swirl_sum["Bz_pole_90deg"] > 0.0 > swirl_sum["Bz_eq_0deg"]

    df_9cd_sum = pd.DataFrame([{**bi_sum, **swirl_sum}])

    out_dir.mkdir(parents=True, exist_ok=True)
    df_9a.to_csv(out_dir / "phase9_akn_cochain_audit.csv", index=False)
    df_9b.to_csv(out_dir / "phase9_maxwell_invariants_and_dipole.csv", index=False)
    df_dip_prof.to_csv(out_dir / "phase9_dipole_radiation_profile.csv", index=False)
    df_9c.to_csv(out_dir / "phase9_born_infeld_point_charge.csv", index=False)
    df_9cd_sum.to_csv(out_dir / "phase9_bi_and_swirl_summary.csv", index=False)
    print(f"    Exported 5 Phase 9A CSVs in {time.perf_counter() - t0:.2f}s")

    return df_9a, inv_9b1, dip_9b2, dip_arrays, df_9c, bi_sum, swirl_sum, swirl_prof


def render_phase9_figure(
    inv_9b1: dict[str, float],
    dip_9b2: dict[str, float],
    dip_arrays: dict[str, np.ndarray],
    df_9c: pd.DataFrame,
    bi_sum: dict[str, float],
    swirl_sum: dict[str, float],
    swirl_prof: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Render dark-theme 4-panel Phase 9 (Option A) diagnostic figure."""
    bg_fig = "#0b1120"
    bg_ax = "#111827"
    fg_col = "#e2e8f0"
    grid_col = "#1e293b"
    cyan = "#22d3ee"
    sky = "#38bdf8"
    amber = "#fbbf24"
    emerald = "#4ade80"
    teal = "#2dd4bf"
    rose = "#fb7185"

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.0), facecolor=bg_fig)
    for ax in axes.flat:
        ax.set_facecolor(bg_ax)
        ax.tick_params(colors=fg_col, labelsize=9.2)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(color=grid_col, linestyle="-", linewidth=0.65, alpha=0.55)

    fig.suptitle(
        r"Phase 9 (Option A): AKN DEC Cochain Complex, Exact Maxwell Invariants & Born–Infeld EM ($R_{\mathrm{phys}} = 10.5$, Zero FFTs)",
        color="#f8fafc",
        fontsize=13.4,
        fontweight="bold",
        y=0.968,
    )

    # --- Panel 1 (Top-Left): Meridian Slice of Hertzian Dipole E_z Wave ---
    ax1 = axes[0, 0]
    sx = np.asarray(dip_arrays["slice_x"], dtype=np.float64)
    sz = np.asarray(dip_arrays["slice_z"], dtype=np.float64)
    sez = np.asarray(dip_arrays["slice_Ez"], dtype=np.float64)
    r_sl = np.hypot(sx, sz)
    v_lim = float(np.percentile(np.abs(sez[r_sl >= 1.5]), 98))
    tc1 = ax1.tripcolor(
        sx,
        sz,
        np.clip(sez, -v_lim, v_lim),
        shading="gouraud",
        cmap="RdBu_r",
        vmin=-v_lim,
        vmax=v_lim,
    )
    cb1 = fig.colorbar(tc1, ax=ax1, fraction=0.044, pad=0.025)
    cb1.ax.tick_params(colors=fg_col, labelsize=8.4)
    cb1.set_label(r"Electric Component $E_z$", color=fg_col, fontsize=9.2)

    ang_c = np.linspace(0.0, 2.0 * np.pi, 181)
    r_obs = float(dip_9b2["r_obs"])
    ax1.plot(
        r_obs * np.cos(ang_c),
        r_obs * np.sin(ang_c),
        color="#f8fafc",
        linestyle="--",
        linewidth=1.5,
        label=rf"Radiation Shell ($R = {r_obs:.1f}$)",
    )
    ax1.plot([0.0], [0.0], marker="*", markersize=11.0, color=amber, linestyle="none", zorder=5, label=r"$z$-Dipole Source")
    ax1.set_xlim(-9.6, 9.6)
    ax1.set_ylim(-9.6, 9.6)
    ax1.set_aspect("equal")
    ax1.set_title(
        r"Exp 9B: Meridian Slice ($|y| < 0.75$) of DEC Dipole $E_z$ Wave",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax1.set_xlabel(r"$x$ (Bonds)", color=fg_col, fontsize=10)
    ax1.set_ylabel(r"$z$ (Bonds)", color=fg_col, fontsize=10)
    leg1 = ax1.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", fontsize=8.0, framealpha=0.92)
    for txt in leg1.get_texts():
        txt.set_color(fg_col)
    ax1.text(
        0.97,
        0.97,
        f"max|d2 B| = {inv_9b1['max_divB']:.1e}\n"
        f"max|d0^T(*1 E)-rho| = {inv_9b1['max_gauss_err']:.1e}\n"
        f"c_EM = {dip_9b2['c_phase_em']:.3f}, z-pol = {dip_9b2['z_pol_purity']*100:.1f}%",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        color="#f8fafc",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=cyan, alpha=0.90),
    )

    # --- Panel 2 (Top-Right): Transverse Dipole sin^2(theta) Poynting Radiation ---
    ax2 = axes[0, 1]
    th_deg = np.asarray(dip_arrays["theta_deg"], dtype=np.float64)
    th_fine = np.linspace(0.0, 180.0, 181)
    ax2.plot(
        th_fine,
        np.sin(np.radians(th_fine)) ** 2,
        color="#e2e8f0",
        linestyle="--",
        linewidth=2.0,
        label=r"Exact Hertzian $\sin^2\theta$",
    )
    ax2.plot(
        th_deg,
        dip_arrays["S_rad_qc_norm"],
        color=sky,
        linestyle="-",
        marker="o",
        markersize=5.2,
        linewidth=2.0,
        label=r"3D AKN DEC Poynting $S_r(\theta) / S_{\max}$",
    )
    ax2.set_xlim(-4.0, 184.0)
    ax2.set_ylim(-0.05, 1.15)
    ax2.set_title(
        r"Exp 9B-2: Polar Poynting Radiation Pattern ($R_{\mathrm{obs}} = 6.0$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax2.set_xlabel(r"Polar Angle $\theta$ from Dipole Axis (deg)", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"Normalized Radial Poynting Flux $S_r / S_{\max}$", color=fg_col, fontsize=10)
    leg2 = ax2.legend(loc="lower center", facecolor="#0f172a", edgecolor="#334155", fontsize=8.3, framealpha=0.94)
    for txt in leg2.get_texts():
        txt.set_color(fg_col)
    ax2.text(
        0.97,
        0.97,
        f"R2(sin^2 theta) = {dip_9b2['r2_dipole']:.4f}\n"
        f"Pole null I(5)/I(90) = {dip_9b2['pole_to_eq_ratio']:.4f}\n"
        f"|B . r_hat| / |B| = {dip_9b2['b_transversality']:.4f}\n"
        f"S . r_hat / |S| = {dip_9b2['poynting_radial_align']:.4f}",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        color="#f8fafc",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=sky, alpha=0.90),
    )

    # --- Panel 3 (Bottom-Left): Log-Log Born-Infeld Self-Energy q^{3/2} vs Maxwell q^2 ---
    ax3 = axes[1, 0]
    qv = df_9c["q"].to_numpy()
    ax3.loglog(
        qv,
        df_9c["U_maxwell"].to_numpy(),
        color=rose,
        linestyle="--",
        linewidth=2.1,
        label=r"Linear Maxwell ($\propto q^2$)",
    )
    ax3.loglog(
        qv,
        df_9c["U_bi_1934_exact"].to_numpy(),
        color=amber,
        linestyle=":",
        linewidth=2.3,
        label=r"Exact Born–Infeld 1934 ($\propto q^{3/2}$)",
    )
    ax3.loglog(
        qv,
        df_9c["U_bi_box"].to_numpy(),
        color=teal,
        linestyle="-",
        marker="s",
        markersize=5.6,
        linewidth=1.8,
        label=r"Discrete DEC $U_{\mathrm{BI,box}}$",
    )
    ax3.loglog(
        qv,
        df_9c["U_bi_inf_corr"].to_numpy(),
        color=sky,
        linestyle="-",
        marker="o",
        markersize=6.2,
        linewidth=2.0,
        label=r"Tail-Corrected DEC $U_{\mathrm{BI},\infty}$",
    )
    ax3.set_title(
        r"Exp 9C: Born–Infeld Point-Charge Self-Energy ($E_{\max} = 1.0$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax3.set_xlabel(r"Point Charge $q$", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"Electrostatic Field Self-Energy $U(q)$", color=fg_col, fontsize=10)
    leg3 = ax3.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", fontsize=8.0, framealpha=0.94)
    for txt in leg3.get_texts():
        txt.set_color(fg_col)
    max_e_all = float(df_9c["max_E_over_Emax"].max())
    ax3.text(
        0.03,
        0.97,
        f"High-q exponent: {bi_sum['bi_power_exp_inf']:.3f} (BI exact 1.500)\n"
        f"Hard cap: max|E|/E_max = {max_e_all:.5f} < 1.0",
        transform=ax3.transAxes,
        ha="left",
        va="top",
        color="#f8fafc",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=amber, alpha=0.90),
    )

    # --- Panel 4 (Bottom-Right): Coordinate-Free Hodge-1 Swirl Curl vs Exact Dipole ---
    ax4 = axes[1, 1]
    u_deg = np.asarray(swirl_prof["u_deg"], dtype=np.float64)
    ax4.plot(
        u_deg,
        np.asarray(swirl_prof["Bz_exact"], dtype=np.float64) * 1e3,
        color="#bae6fd",
        linestyle="--",
        linewidth=1.9,
        label=r"Exact LT Dipole $B_z$",
    )
    ax4.plot(
        u_deg,
        np.asarray(swirl_prof["Bz_qc"], dtype=np.float64) * 1e3,
        color=cyan,
        linestyle="-",
        linewidth=2.3,
        label=r"Hodge-1 $B_z = (d_1 A_1)_z$",
    )
    ax4.plot(
        u_deg,
        np.asarray(swirl_prof["Bx_exact"], dtype=np.float64) * 1e3,
        color="#bbf7d0",
        linestyle="--",
        linewidth=1.9,
        label=r"Exact LT Dipole $B_x$",
    )
    ax4.plot(
        u_deg,
        np.asarray(swirl_prof["Bx_qc"], dtype=np.float64) * 1e3,
        color=emerald,
        linestyle="-",
        linewidth=2.3,
        label=r"Hodge-1 $B_x = (d_1 A_1)_x$",
    )
    ax4.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.1)
    ax4.set_xlim(0.0, 360.0)
    ax4.set_ylim(-2.5, 2.75)
    ax4.set_title(
        r"Exp 9D: Hodge-1 Swirl Curl $B_2 = d_1 A_1$ Along Polar Orbit ($r = 4.2$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax4.set_xlabel(r"Polar Orbit Angle $u$ (deg, $90^\circ$ = North Pole)", color=fg_col, fontsize=10)
    ax4.set_ylabel(r"Swirl Magnetic Field ($\times 10^{-3}$)", color=fg_col, fontsize=10)
    leg4 = ax4.legend(loc="lower left", ncol=2, facecolor="#0f172a", edgecolor="#334155", fontsize=7.8, framealpha=0.94)
    for txt in leg4.get_texts():
        txt.set_color(fg_col)
    ax4.text(
        0.97,
        0.97,
        f"max|d0^T(*1 j_1)| = {swirl_sum['div_j1_max']:.1e}\n"
        f"max|d2 B_2| = {swirl_sum['div_B2_max']:.1e}\n"
        f"Orbit R2_z = {swirl_sum['orbit_r2_bz']:.4f}, R2_x = {swirl_sum['orbit_r2_bx']:.4f}",
        transform=ax4.transAxes,
        ha="right",
        va="top",
        color="#f8fafc",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=emerald, alpha=0.90),
    )

    fig.subplots_adjust(left=0.065, right=0.955, bottom=0.070, top=0.905, wspace=0.22, hspace=0.31)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def main() -> None:
    """Execute Phase 9A verification suite and export CSVs and diagnostic plot."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    _, inv_9b1, dip_9b2, dip_arrays, df_9c, bi_sum, swirl_sum, swirl_prof = run_phase9_verification(out_dir)

    fig_path = out_dir / "phase9_dec_electromagnetism.png"
    render_phase9_figure(inv_9b1, dip_9b2, dip_arrays, df_9c, bi_sum, swirl_sum, swirl_prof, fig_path)

    print("\n[6] All Phase 9 (Option A) Verification Checks Passed")
    print(f"    Saved diagnostic figure : {fig_path}")


if __name__ == "__main__":
    main()
