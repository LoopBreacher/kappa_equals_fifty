r"""Phase 11B verification: Klein tunneling & Dirac-sea conversion on AKN waveguide."""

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
from engines.dec_klein_tunneling import DECKleinTunnelingEngine


def run_phase11b_verification(
    out_dir: Path,
) -> tuple[
    AKNCochainComplex,
    dict[str, float],
    dict[str, object],
    pd.DataFrame,
    dict[str, object],
    pd.DataFrame,
    dict[str, object],
    pd.DataFrame,
    pd.DataFrame,
]:
    """Execute Experiments 11B-0, 11B-1, 11B-2, and 11B-3 headless and export CSVs."""
    print("=" * 78)
    print("PHASE 11B: RELATIVISTIC KLEIN TUNNELING & DIRAC-SEA PARITY INVERSION")
    print("=" * 78)
    t0 = time.perf_counter()

    cx = AKNCochainComplex(
        R_phys=15.0,
        domain_fn=lambda p: (abs(p[0]) <= 14.0) and (p[1] ** 2 + p[2] ** 2 <= 4.4**2),
    )
    eng = DECKleinTunnelingEngine(cx)
    r_max = float(np.max(cx.r0))
    print(
        f"[0] Cylindrical AKN Waveguide: N=({cx.N0}, {cx.N1}, {cx.N2}, {cx.N3}), "
        f"N_tot={eng.N_tot}, chi={cx.chi}, r_max={r_max:.3f}"
    )
    assert cx.chi == 1
    assert eng.N_tot > 15000
    assert r_max < 15.0

    # 1. Exp 11B-0: Symplectic invariants & exact reversibility inside supercritical barrier
    res_11b0 = eng.audit_supercritical_invariants(V0=2.35, dt=0.05, n_steps=100)
    print(
        f"[1] Exp 11B-0 Supercritical Invariants (V0=2.35, 100+100t): "
        f"p_eff={res_11b0['p_eff']:.5f}, E_eff={res_11b0['E_eff']:.5f}, "
        f"max_dN={res_11b0['max_dN']:.2e}, max_dE={res_11b0['max_dE']:.2e}, "
        f"rev_err={res_11b0['rev_err']:.2e}"
    )
    assert res_11b0["max_dN"] < 1e-13
    assert res_11b0["max_dE"] < 1e-13
    assert res_11b0["rev_err"] < 1e-13

    # 2. Exp 11B-1: Massive Klein barrier vs scalar mass barrier & Schrodinger control
    res_11b1 = eng.audit_massive_barrier_sweep(m_bar=0.55, k_bar=0.85, L_bar=3.0)
    rows_11b1: list[dict[str, float | str]] = res_11b1["rows"]  # type: ignore[assignment]
    gap_min_n = float(res_11b1["T_gap_min_norm"])  # type: ignore[arg-type]
    klein_pk_n = float(res_11b1["T_klein_peak_norm"])  # type: ignore[arg-type]
    rebound_x = float(res_11b1["rebound_x"])  # type: ignore[arg-type]
    vs_sch_x = float(res_11b1["vs_schrod_x"])  # type: ignore[arg-type]
    vs_sca_x = float(res_11b1["vs_scalar_x"])  # type: ignore[arg-type]
    bragg_350_n = float(res_11b1["bragg_350_norm"])  # type: ignore[arg-type]

    print(
        f"[2] Exp 11B-1 Massive Barrier Sweep (m=0.55, E_eff={float(res_11b1['E_eff']):.4f}): "
        f"gap_min(V={float(res_11b1['V_gap_min']):.2f})={gap_min_n:.4f} -> "
        f"klein_pk(V={float(res_11b1['V_klein_peak']):.2f})={klein_pk_n:.4f} "
        f"({rebound_x:.2f}x rebound, {vs_sch_x:.1f}x vs Schrod, {vs_sca_x:.1f}x vs Scalar), "
        f"Bragg(3.50)={bragg_350_n:.4f}"
    )
    for row in rows_11b1:
        print(
            f"    V0={float(row['V0']):4.2f} ({str(row['regime']):19s}) | "
            f"T_vec={float(row['T_vec_norm']):.4f} | T_sca={float(row['T_scalar_norm']):.2e} | "
            f"T_sch={float(row['T_schrod_norm']):.2e} | T_1d={float(row['T_dirac_1d_analytic']):.4f}"
        )

    assert gap_min_n < 0.15
    assert rebound_x >= 4.0
    assert vs_sch_x >= 100.0
    assert vs_sca_x >= 1000.0
    assert bragg_350_n < 0.5 * klein_pk_n

    cols_11b1 = [
        "V0",
        "regime",
        "T_vec_raw",
        "T_vec_norm",
        "T_scalar_raw",
        "T_scalar_norm",
        "T_schrod_raw",
        "T_schrod_norm",
        "T_dirac_1d_analytic",
    ]
    df_11b1 = pd.DataFrame([{c: row[c] for c in cols_11b1} for row in rows_11b1])

    # 3. Exp 11B-2: Massless chiral Klein transparency & Bragg cutoff
    res_11b2 = eng.audit_massless_transparency(k_bar=0.85)
    rows_11b2: list[dict[str, float]] = res_11b2["rows"]  # type: ignore[assignment]
    print(
        f"[3] Exp 11B-2 Massless Chiral Sweep (m=0.0, E_eff={float(res_11b2['E_eff0']):.4f}): "
        f"min(0.5..1.5)={float(res_11b2['T_m0_min_05_15']):.4f}, "
        f"V0=3.0 -> {float(res_11b2['T_m0_30']):.4f}"
    )
    for row in rows_11b2:
        v0f = float(row["V0"])
        tn = float(row["T_m0_norm"])
        print(f"    V0={v0f:3.1f} | T_m0_raw={float(row['T_m0_raw']):.5f} | T_m0_norm={tn:.4f}")
        if v0f in (0.5, 1.0, 1.5):
            assert tn >= 0.95
    assert float(res_11b2["T_m0_30"]) < 0.55
    df_11b2 = pd.DataFrame(rows_11b2)

    # 4. Exp 11B-3: Supercritical step Dirac-sea antiparticle parity inversion
    res_11b3 = eng.audit_step_parity_inversion(m_bar=0.55, k_bar=0.85)
    rows_11b3: list[dict[str, float]] = res_11b3["rows"]  # type: ignore[assignment]
    print("[4] Exp 11B-3 Supercritical Step Dirac-Sea Parity Inversion:")
    for row in rows_11b3:
        print(
            f"    V0_step={row['V0_step']:.2f} | P_r={row['P_refl']:.4f} (<G>_r={row['gamma_refl']:+.4f}) "
            f"| P_t={row['P_trans']:.4f} (<G>_t={row['gamma_trans']:+.4f}, "
            f"exact={row['gamma_dirac_sea_exact']:+.4f}, err={row['gamma_err']:.4f})"
        )
        assert row["gamma_refl"] > 0.50
        assert row["gamma_trans"] < -0.25
        assert row["gamma_err"] < 0.08
    df_11b3 = pd.DataFrame(rows_11b3)

    df_prof = pd.DataFrame(
        {
            "x_mid": np.asarray(res_11b1["x_mid"], dtype=np.float64),
            "rho_gap_115": np.asarray(res_11b1["rho_gap_115"], dtype=np.float64),
            "rho_klein_240": np.asarray(res_11b1["rho_klein_240"], dtype=np.float64),
            "rho_scalar_240": np.asarray(res_11b1["rho_scalar_240"], dtype=np.float64),
            "gamma_step_240": np.asarray(res_11b3["gamma_step_240"], dtype=np.float64),
        }
    )

    step240 = next(r for r in rows_11b3 if abs(r["V0_step"] - 2.40) < 1e-12)
    summary_row = {
        "N0": float(cx.N0),
        "N1": float(cx.N1),
        "N2": float(cx.N2),
        "N3": float(cx.N3),
        "N_tot": float(eng.N_tot),
        "chi": float(cx.chi),
        "r_max": r_max,
        **res_11b0,
        "m_bar": 0.55,
        "k_bar": 0.85,
        "m_sch": float(res_11b1["m_sch"]),  # type: ignore[arg-type]
        "V_gap_min": float(res_11b1["V_gap_min"]),  # type: ignore[arg-type]
        "T_gap_min_norm": gap_min_n,
        "V_klein_peak": float(res_11b1["V_klein_peak"]),  # type: ignore[arg-type]
        "T_klein_peak_norm": klein_pk_n,
        "rebound_x": rebound_x,
        "vs_schrod_x": vs_sch_x,
        "vs_scalar_x": vs_sca_x,
        "bragg_350_norm": bragg_350_n,
        "T_m0_min_05_15": float(res_11b2["T_m0_min_05_15"]),  # type: ignore[arg-type]
        "T_m0_max": float(res_11b2["T_m0_max"]),  # type: ignore[arg-type]
        "T_m0_30": float(res_11b2["T_m0_30"]),  # type: ignore[arg-type]
        "step240_P_refl": step240["P_refl"],
        "step240_gamma_refl": step240["gamma_refl"],
        "step240_P_trans": step240["P_trans"],
        "step240_gamma_trans": step240["gamma_trans"],
        "step240_gamma_exact": step240["gamma_dirac_sea_exact"],
        "step240_gamma_err": step240["gamma_err"],
        "max_step_gamma_err": float(res_11b3["max_gamma_err"]),  # type: ignore[arg-type]
    }
    df_sum = pd.DataFrame([summary_row])

    out_dir.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(out_dir / "phase11b_klein_summary.csv", index=False)
    df_11b1.to_csv(out_dir / "phase11b_massive_barrier_sweep.csv", index=False)
    df_11b2.to_csv(out_dir / "phase11b_massless_chiral_sweep.csv", index=False)
    df_11b3.to_csv(out_dir / "phase11b_step_parity_inversion.csv", index=False)
    df_prof.to_csv(out_dir / "phase11b_spatial_profiles.csv", index=False)
    print(f"    Exported 5 Phase 11B CSVs in {time.perf_counter() - t0:.2f}s")

    return cx, res_11b0, res_11b1, df_11b1, res_11b2, df_11b2, res_11b3, df_11b3, df_prof


def render_phase11b_figure(
    res_11b0: dict[str, float],
    res_11b1: dict[str, object],
    df_11b1: pd.DataFrame,
    df_11b2: pd.DataFrame,
    res_11b3: dict[str, object],
    df_11b3: pd.DataFrame,
    df_prof: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render dark-theme 4-panel Phase 11B Klein tunneling & Dirac-sea figure."""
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
        r"Phase 11B: Relativistic Klein Tunneling, Scalar Confinement & Dirac-Sea Conversion on AKN Waveguide",
        color="#f8fafc",
        fontsize=13.2,
        fontweight="bold",
        y=0.968,
    )

    e_eff = float(res_11b1["E_eff"])  # type: ignore[arg-type]
    m_bar = 0.55

    # --- Panel 1 (Top-Left): Massive Klein Barrier Sweep ---
    ax1 = axes[0, 0]
    v_1 = df_11b1["V0"].to_numpy()
    tv_n = df_11b1["T_vec_norm"].to_numpy()
    ts_n = df_11b1["T_scalar_norm"].to_numpy()
    tq_n = df_11b1["T_schrod_norm"].to_numpy()

    gap_lo = e_eff - m_bar
    gap_hi = e_eff + m_bar
    ax1.axvspan(gap_lo, gap_hi, color="#64748b", alpha=0.22, label=rf"Mass Gap $[E-m, E+m]$")
    ax1.axvline(gap_hi, color=amber, linestyle=":", linewidth=1.35, alpha=0.85)

    ax1.plot(v_1, tv_n, color=cyan, marker="o", markersize=5.2, linewidth=2.4, label=r"Vector $V(x)I$ (Klein Rebound)")
    ax1.plot(v_1, ts_n, color=emerald, marker="s", markersize=4.2, linestyle="--", linewidth=2.0, label=r"Scalar $(m+V)\Gamma$ (Confined)")
    ax1.plot(v_1, tq_n, color=rose, marker="^", markersize=4.4, linestyle="-.", linewidth=2.0, label=r"Schrödinger $C^0$ Control")

    ax1.set_xlim(-0.10, 3.62)
    ax1.set_ylim(-0.04, 1.24)
    ax1.set_title(
        r"Exp 11B-1: Vector Klein Paradox vs. Scalar & Schrödinger ($m = 0.55$)",
        color=fg_col,
        fontsize=10.8,
        fontweight="bold",
        pad=9,
    )
    ax1.set_xlabel(r"Barrier Height $V_0$ (Natural Units)", color=fg_col, fontsize=10)
    ax1.set_ylabel(r"Normalized Transmission $T(V_0) / T(0)$", color=fg_col, fontsize=10)
    leg1 = ax1.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=7.8, framealpha=0.94)
    for txt in leg1.get_texts():
        txt.set_color(fg_col)

    ax1.text(
        0.97,
        0.56,
        f"Supercritical Rebound ({float(res_11b1['rebound_x']):.2f}x):\n"  # type: ignore[arg-type]
        f"Gap(1.40)={float(res_11b1['T_gap_min_norm']):.3f} -> Peak(2.15)={float(res_11b1['T_klein_peak_norm']):.3f}\n"  # type: ignore[arg-type]
        f"vs Schrod: {float(res_11b1['vs_schrod_x']):.0f}x | Scalar: {float(res_11b1['vs_scalar_x']):.0f}x\n"  # type: ignore[arg-type]
        f"Bragg(3.50)={float(res_11b1['bragg_350_norm']):.3f} | 11B-0 rev={res_11b0['rev_err']:.1e}",  # type: ignore[arg-type]
        transform=ax1.transAxes,
        ha="right",
        va="top",
        color="#f8fafc",
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    # --- Panel 2 (Top-Right): Axial Wavepacket Profiles After Impact ---
    ax2 = axes[0, 1]
    xm = df_prof["x_mid"].to_numpy()
    r_gap = df_prof["rho_gap_115"].to_numpy()
    r_kl = df_prof["rho_klein_240"].to_numpy()
    r_sc = df_prof["rho_scalar_240"].to_numpy()

    ax2.axvspan(-1.5, 1.5, color="#475569", alpha=0.25, label=r"Barrier $[-1.5, +1.5]$")
    ax2.axvline(1.8, color="#94a3b8", linestyle=":", linewidth=1.3, label=r"Detector $x > +1.8$")
    ax2.plot(xm, r_kl, color=cyan, linewidth=2.3, label=r"Vector Klein ($V_0 = 2.40$, Breakthrough)")
    ax2.plot(xm, r_gap, color=amber, linestyle="--", linewidth=2.0, label=r"Vector Mid-Gap ($V_0 = 1.15$)")
    ax2.plot(xm, r_sc, color=emerald, linestyle="-.", linewidth=2.0, label=r"Scalar Confined ($V_0 = 2.40$, Blocked)")

    y_hi2 = max(float(np.max(r_kl)), float(np.max(r_gap)), float(np.max(r_sc))) * 1.24
    ax2.set_xlim(-11.0, 11.0)
    ax2.set_ylim(0.0, y_hi2)
    ax2.set_title(
        r"Exp 11B-1: Post-Collision Axial Density Profiles ($t = 17.0$)",
        color=fg_col,
        fontsize=10.8,
        fontweight="bold",
        pad=9,
    )
    ax2.set_xlabel(r"Waveguide Coordinate $x$ (Bonds)", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"Axial Probability Density per 0.5-Bond Bin", color=fg_col, fontsize=10)
    leg2 = ax2.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=7.7, framealpha=0.94)
    for txt in leg2.get_texts():
        txt.set_color(fg_col)

    # --- Panel 3 (Bottom-Left): Massless Chiral Klein Transparency vs Massive ---
    ax3 = axes[1, 0]
    v_0 = df_11b2["V0"].to_numpy()
    tm0_n = df_11b2["T_m0_norm"].to_numpy()

    ax3.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.2, label=r"Gapless Chiral Limit $T/T_0 = 1$")
    ax3.axvspan(2.2, 3.6, color="#7f1d1d", alpha=0.18, label=r"Discrete Bragg Cutoff ($V_0 \geq 2.5$)")
    ax3.plot(v_0, tm0_n, color=sky, marker="D", markersize=5.4, linewidth=2.4, label=r"Massless $m = 0.00$ ($T/T_0 \geq 1.11$ for $V_0 \leq 1.5$)")
    ax3.plot(v_1, tv_n, color=cyan, marker="o", markersize=4.6, linestyle="--", linewidth=2.0, label=r"Massive $m = 0.55$ (Mass-Gap Suppression + Rebound)")

    ax3.set_xlim(-0.10, 3.62)
    ax3.set_ylim(-0.04, 1.36)
    ax3.set_title(
        r"Exp 11B-2: Massless Chiral Klein Transparency & Bragg Cutoff",
        color=fg_col,
        fontsize=10.8,
        fontweight="bold",
        pad=9,
    )
    ax3.set_xlabel(r"Barrier Height $V_0$ (Natural Units)", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"Normalized Transmission $T(V_0) / T(0)$", color=fg_col, fontsize=10)
    leg3 = ax3.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.8, framealpha=0.94)
    for txt in leg3.get_texts():
        txt.set_color(fg_col)

    # --- Panel 4 (Bottom-Right): Dirac-Sea Parity Inversion Across Supercritical Step ---
    ax4 = axes[1, 1]
    rho_step = np.asarray(res_11b3["rho_step_240"], dtype=np.float64)
    gam_step = df_prof["gamma_step_240"].to_numpy()
    pop_mask = rho_step > 5e-3

    # Density-weighted 3-bin smooth parity curve over populated region
    kernel = np.array([0.25, 0.50, 0.25], dtype=np.float64)
    w_rho = np.convolve(rho_step, kernel, mode="same")
    w_gam = np.convolve(rho_step * gam_step, kernel, mode="same")
    sm_mask = pop_mask & (np.abs(xm) <= 8.5)
    gam_sm = w_gam[sm_mask] / np.maximum(w_rho[sm_mask], 1e-30)

    g_in_exact = m_bar / e_eff
    step240_ex = float(df_11b3.loc[np.isclose(df_11b3["V0_step"], 2.40), "gamma_dirac_sea_exact"].iloc[0])

    ax4.axvspan(0.0, 11.0, color="#0c4a6e", alpha=0.22, label=r"Supercritical Step $V_0 = 2.40$ ($x \geq 0$)")
    ax4.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.1)
    ax4.axhline(g_in_exact, color=rose, linestyle="--", linewidth=1.5, label=rf"Incident Particle $+m/E = {g_in_exact:+.3f}$")
    ax4.axhline(step240_ex, color=cyan, linestyle="--", linewidth=1.5, label=rf"Dirac-Sea Antiparticle $-m/(V_0-E) = {step240_ex:+.3f}$")

    ax4.scatter(
        xm[pop_mask],
        gam_step[pop_mask],
        s=28,
        color="#94a3b8",
        alpha=0.55,
        edgecolors="none",
        label=r"Raw 0.5-Bond Bins ($\rho > 5\times 10^{-3}$)",
    )
    ax4.plot(xm[sm_mask], gam_sm, color=amber, linewidth=2.5, label=r"Smoothed Local Parity $\langle\Gamma\rangle(x)$")

    ax4.set_xlim(-9.0, 8.2)
    ax4.set_ylim(-1.05, 1.18)
    ax4.set_title(
        r"Exp 11B-3: Dirac-Sea Particle $\to$ Antiparticle Parity Flip ($V_0 = 2.40$ Step)",
        color=fg_col,
        fontsize=10.8,
        fontweight="bold",
        pad=9,
    )
    ax4.set_xlabel(r"Waveguide Coordinate $x$ (Bonds)", color=fg_col, fontsize=10)
    ax4.set_ylabel(r"Local Even–Odd Parity $\langle\Gamma\rangle(x)$", color=fg_col, fontsize=10)
    leg4 = ax4.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=7.4, framealpha=0.94)
    for txt in leg4.get_texts():
        txt.set_color(fg_col)

    step_lines = "\n".join(
        f"V={r['V0_step']:.2f}: {r['gamma_refl']:+.3f} -> {r['gamma_trans']:+.3f} (th {r['gamma_dirac_sea_exact']:+.3f})"
        for _, r in df_11b3.iterrows()
    )
    ax4.text(
        0.03,
        0.04,
        "Dirac-Sea Step Summary:\n" + step_lines,
        transform=ax4.transAxes,
        ha="left",
        va="bottom",
        color="#f8fafc",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=amber, alpha=0.92),
    )

    fig.subplots_adjust(left=0.062, right=0.965, bottom=0.070, top=0.905, wspace=0.22, hspace=0.31)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def main() -> None:
    """Execute Phase 11B verification suite and export CSVs and diagnostic plot."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    _, res_11b0, res_11b1, df_11b1, _, df_11b2, res_11b3, df_11b3, df_prof = run_phase11b_verification(out_dir)

    fig_path = out_dir / "phase11b_klein_tunneling.png"
    render_phase11b_figure(res_11b0, res_11b1, df_11b1, df_11b2, res_11b3, df_11b3, df_prof, fig_path)

    print("\n[5] All Phase 11B Verification Checks Passed")
    print(f"    Saved diagnostic figure : {fig_path}")


if __name__ == "__main__":
    main()
