r"""Phase 10 verification: minimal U(1) gauge-fermion coupling on the AKN DEC complex."""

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
from engines.dec_u1_gauge_fermion import DECU1GaugeFermionEngine


def run_phase10_verification(
    out_dir: Path,
) -> tuple[
    dict[str, float],
    pd.DataFrame,
    pd.DataFrame,
    dict[str, object],
    pd.DataFrame,
    dict[str, np.ndarray],
    dict[str, float],
    pd.DataFrame,
]:
    """Execute Experiments 10A, 10B, 10C, and 10D headless and export CSVs."""
    print("=" * 78)
    print("PHASE 10: MINIMAL U(1) GAUGE-FERMION COUPLING (d_A) ON AKN DEC COMPLEX")
    print("=" * 78)
    t0 = time.perf_counter()

    cx65 = AKNCochainComplex(R_phys=6.5)
    eng65 = DECU1GaugeFermionEngine(cx65)
    cx105 = AKNCochainComplex(R_phys=10.5)
    eng105 = DECU1GaugeFermionEngine(cx105)
    cx_ring = AKNCochainComplex(
        R_phys=6.0,
        domain_fn=lambda p: (2.0**2 <= p[0] ** 2 + p[1] ** 2 <= 5.2**2) and (abs(p[2]) <= 2.2),
    )
    eng_ring = DECU1GaugeFermionEngine(cx_ring)

    # 1. Exp 10A: Gauge covariance, Cartan curvature & symplectic reversibility in nonzero B
    res_10a = eng65.audit_gauge_covariance_and_curvature(m_chk=0.7, dt=0.08, n_steps=80)
    print(
        f"[1] Exp 10A U(1) Algebra/Curvature (R=6.5): pure_nilp=({res_10a['nilp_10_pure']:.1e}, "
        f"{res_10a['nilp_21_pure']:.1e}), herm={res_10a['herm_err']:.1e}, anti={res_10a['anti_err']:.1e}, "
        f"gcov={res_10a['gauge_cov_err']:.1e}, cartan={res_10a['cartan_err']:.1e}, "
        f"dN={res_10a['max_dN_B']:.1e}, dE={res_10a['max_dE_B']:.1e}, rev={res_10a['rev_err_B']:.1e}"
    )
    assert res_10a["nilp_10_pure"] < 1e-13
    assert res_10a["nilp_21_pure"] < 1e-13
    assert res_10a["herm_err"] < 1e-14
    assert res_10a["anti_err"] < 1e-14
    assert res_10a["gauge_cov_err"] < 1e-13
    assert res_10a["cartan_err"] < 1e-13
    assert res_10a["max_dN_B"] < 1e-13
    assert res_10a["max_dE_B"] < 1e-13
    assert res_10a["rev_err_B"] < 1e-13

    # 2. Exp 10B: Live relativistic Lorentz force & cyclotron arcs (R=10.5)
    rows_10b_raw, traj_10b = eng105.audit_lorentz_deflection(dt=0.08, n_steps=68)
    print("[2] Exp 10B Live Relativistic Lorentz Deflection (R=10.5):")
    by_key = {str(r["key"]): r for r in rows_10b_raw}
    for r in rows_10b_raw:
        assert float(r["flux_err"]) < 1e-14
        if abs(float(r["B0"])) > 1e-9:
            assert 0.70 <= float(r["a_y_ratio"]) <= 1.05, f"Out-of-range a_y_ratio: {r}"
        print(
            f"    {str(r['key']):10s} | B0={float(r['B0']):+.2f}, m={float(r['m']):4.2f} "
            f"| ferr={float(r['flux_err']):.1e} | dx={float(r['dx_fin']):+.3f}, dy={float(r['dy_fin']):+.3f} "
            f"| a_y={float(r['a_y_meas']):+.4f} vs {float(r['a_y_th']):+.4f} (ratio={float(r['a_y_ratio']):.3f})"
        )

    assert abs(float(by_key["B0_m05"]["dy_fin"])) < 0.05
    assert float(by_key["Bp16_m05"]["dy_fin"]) < -0.9
    assert float(by_key["Bm16_m05"]["dy_fin"]) > +0.9
    assert (
        abs(float(by_key["Bp16_m00"]["dy_fin"]))
        > abs(float(by_key["Bp16_m05"]["dy_fin"]))
        > abs(float(by_key["Bp16_m125"]["dy_fin"]))
    )

    cols_10b = [
        "B0",
        "m",
        "flux_err",
        "E_eff",
        "p_eff",
        "vx_0",
        "dx_fin",
        "dy_fin",
        "a_y_meas",
        "a_y_th",
        "a_y_ratio",
    ]
    df_10b_sum = pd.DataFrame([{c: r[c] for c in cols_10b} for r in rows_10b_raw])
    df_10b_traj = pd.DataFrame(traj_10b)

    # 3. Exp 10C: 3D quasicrystal ring Aharonov-Bohm topological parity switch (R=6.0)
    sum_10c, rows_10c, vis_ring = eng_ring.audit_aharonov_bohm_ring(dt=0.08, n_steps=200)
    print(
        f"[3] Exp 10C AB Ring (N=({cx_ring.N0},{cx_ring.N1},{cx_ring.N2},{cx_ring.N3}), "
        f"chi={cx_ring.chi}, Betti={sum_10c['betti_ring']}): "
        f"B_max={float(sum_10c['B_ring_max']):.2e}, V0={float(sum_10c['V0']):.4f}, "
        f"V1={float(sum_10c['V1']):.4f}, contrast={float(sum_10c['P0_contrast_x']):.2f}x, "
        f"R2=(cos2:{float(sum_10c['R2_cos2_P0']):.5f}, sin2:{float(sum_10c['R2_sin2_P1']):.5f}), "
        f"Gam: {float(sum_10c['gamma_far_0']):+.4f} -> {float(sum_10c['gamma_far_05']):+.4f}"
    )
    assert cx_ring.chi == 0
    assert (cx_ring.N0, cx_ring.N1, cx_ring.N2, cx_ring.N3) == (428, 950, 664, 142)
    assert sum_10c["betti_ring"] == (1, 1, 0, 0)
    assert float(sum_10c["B_ring_max"]) < 1e-14
    assert float(sum_10c["V0"]) > 0.80
    assert float(sum_10c["V1"]) > 0.80
    assert float(sum_10c["R2_cos2_P0"]) > 0.995
    assert float(sum_10c["R2_sin2_P1"]) > 0.995
    assert float(sum_10c["per_err_ab"]) < 1e-13
    assert float(sum_10c["gamma_far_0"]) > 0.80
    assert float(sum_10c["gamma_far_05"]) < -0.80
    df_10c = pd.DataFrame(rows_10c)

    # 4. Exp 10D: Byers-Yang flux quantization & topological persistent current
    sum_10d, rows_10d = eng_ring.audit_byers_yang_persistent_current(m_by=0.25)
    print(
        f"[4] Exp 10D Byers-Yang (m=0.25): per={sum_10d['by_per_err']:.2e}, "
        f"R_eff={sum_10d['R_eff_by']:.4f}, R2_BY={sum_10d['R2_byers_yang']:.6f}, "
        f"gap(0.5)={sum_10d['gap_half_flux']:.5f}, "
        f"I_pers(0.25/0.75)=({sum_10d['I_pers_025']:+.5f}, {sum_10d['I_pers_075']:+.5f})"
    )
    assert sum_10d["by_per_err"] < 1e-13
    assert sum_10d["R2_byers_yang"] > 0.99
    assert 3.2 <= sum_10d["R_eff_by"] <= 4.3
    assert sum_10d["I_pers_025"] < -0.005
    assert sum_10d["I_pers_075"] > +0.005
    assert abs(sum_10d["I_pers_025"] + sum_10d["I_pers_075"]) < 1e-4
    df_10d = pd.DataFrame(rows_10d)

    b0, b1, b2, b3 = sum_10c["betti_ring"]  # type: ignore[misc]
    sum_all = {
        **res_10a,
        "ring_N0": cx_ring.N0,
        "ring_N1": cx_ring.N1,
        "ring_N2": cx_ring.N2,
        "ring_N3": cx_ring.N3,
        "ring_chi": int(sum_10c["ring_chi"]),
        "ring_b0": int(b0),
        "ring_b1": int(b1),
        "ring_b2": int(b2),
        "ring_b3": int(b3),
        "B_ring_max": float(sum_10c["B_ring_max"]),
        "V0": float(sum_10c["V0"]),
        "V1": float(sum_10c["V1"]),
        "P0_contrast_x": float(sum_10c["P0_contrast_x"]),
        "R2_cos2_P0": float(sum_10c["R2_cos2_P0"]),
        "R2_sin2_P1": float(sum_10c["R2_sin2_P1"]),
        "per_err_ab": float(sum_10c["per_err_ab"]),
        "gamma_far_0": float(sum_10c["gamma_far_0"]),
        "gamma_far_05": float(sum_10c["gamma_far_05"]),
        **sum_10d,
    }
    df_sum = pd.DataFrame([sum_all])

    out_dir.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(out_dir / "phase10_u1_algebra_and_summary.csv", index=False)
    df_10b_sum.to_csv(out_dir / "phase10_lorentz_deflection_summary.csv", index=False)
    df_10b_traj.to_csv(out_dir / "phase10_lorentz_trajectories.csv", index=False)
    df_10c.to_csv(out_dir / "phase10_aharonov_bohm_ring.csv", index=False)
    df_10d.to_csv(out_dir / "phase10_byers_yang_spectrum.csv", index=False)
    print(f"    Exported 5 Phase 10 CSVs in {time.perf_counter() - t0:.2f}s")

    return res_10a, df_10b_sum, df_10b_traj, sum_10c, df_10c, vis_ring, sum_10d, df_10d


def render_phase10_figure(
    res_10a: dict[str, float],
    df_10b_traj: pd.DataFrame,
    sum_10c: dict[str, object],
    df_10c: pd.DataFrame,
    vis_ring: dict[str, np.ndarray],
    sum_10d: dict[str, float],
    df_10d: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render dark-theme 4-panel Phase 10 U(1) gauge-fermion diagnostic figure."""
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
        r"Phase 10: Minimal $U(1)$ Gauge–Fermion Coupling ($d_A$), Lorentz Force & Topological Aharonov–Bohm Sector",
        color="#f8fafc",
        fontsize=13.5,
        fontweight="bold",
        y=0.968,
    )

    # --- Panel 1 (Top-Left): Live Relativistic Lorentz / Cyclotron Deflection ---
    ax1 = axes[0, 0]
    curves = (
        ("B0_m05", r"$B_0 = 0.00, m = 0.50$", "#e2e8f0", "--", 1.9),
        ("Bp08_m05", r"$B_0 = +0.08, m = 0.50$", sky, "-", 2.1),
        ("Bp16_m05", r"$B_0 = +0.16, m = 0.50$", cyan, "-", 2.4),
        ("Bm16_m05", r"$B_0 = -0.16, m = 0.50$", rose, "-", 2.4),
        ("Bp16_m00", r"$B_0 = +0.16, m = 0.00$", amber, "-.", 2.1),
        ("Bp16_m125", r"$B_0 = +0.16, m = 1.25$", emerald, ":", 2.3),
    )
    for key, lbl, col, ls, lw in curves:
        xk = df_10b_traj[f"x_{key}"].to_numpy()
        yk = df_10b_traj[f"y_{key}"].to_numpy()
        ax1.plot(xk, yk, color=col, linestyle=ls, linewidth=lw, label=lbl)
        ax1.plot([xk[-1]], [yk[-1]], marker="o", markersize=5.2, color=col, linestyle="none")

    ax1.plot([-3.0], [0.0], marker="*", markersize=11.0, color="#f8fafc", linestyle="none", zorder=6)
    ax1.set_xlim(-3.35, 0.95)
    ax1.set_ylim(-1.90, 1.85)
    ax1.set_title(
        r"Exp 10A–10B: Live Relativistic Lorentz & Cyclotron Deflection ($t \leq 5.44$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax1.set_xlabel(r"Centroid $x(t)$ (Bonds)", color=fg_col, fontsize=10)
    ax1.set_ylabel(r"Centroid $y(t)$ (Bonds)", color=fg_col, fontsize=10)
    leg1 = ax1.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.9, framealpha=0.94)
    for txt in leg1.get_texts():
        txt.set_color(fg_col)
    ax1.text(
        0.97,
        0.03,
        f"Exp 10A Exact U(1) Audit:\n"
        f"Gauge Cov = {res_10a['gauge_cov_err']:.1e}\n"
        f"Cartan d1_A d0_A = {res_10a['cartan_err']:.1e}\n"
        f"rev(80t, B!=0) = {res_10a['rev_err_B']:.1e}",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        color="#f8fafc",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=cyan, alpha=0.90),
    )

    # --- Panel 2 (Top-Right): 3D Solid-Torus AB Recombination Map ---
    ax2 = axes[0, 1]
    px = np.asarray(vis_ring["pos0_x"], dtype=np.float64)
    py = np.asarray(vis_ring["pos0_y"], dtype=np.float64)
    pdiff = np.asarray(vis_ring["P0_diff_map"], dtype=np.float64)
    v_lim = float(np.percentile(np.abs(pdiff), 98))
    sc2 = ax2.scatter(
        px,
        py,
        c=np.clip(pdiff, -v_lim, v_lim),
        cmap="RdBu_r",
        vmin=-v_lim,
        vmax=v_lim,
        s=34,
        edgecolors="#0f172a",
        linewidths=0.35,
    )
    cb2 = fig.colorbar(sc2, ax=ax2, fraction=0.044, pad=0.025)
    cb2.ax.tick_params(colors=fg_col, labelsize=8.4)
    cb2.set_label(r"$P_0(\Phi=0) - P_0(\Phi=\Phi_0/2)$", color=fg_col, fontsize=9.2)

    th_r = np.linspace(0.0, 2.0 * np.pi, 181)
    ax2.plot(2.0 * np.cos(th_r), 2.0 * np.sin(th_r), color=amber, linestyle="--", linewidth=1.6, label=r"Zero-$B$ Hole ($r_{\mathrm{in}} = 2.0$)")
    ax2.plot(5.2 * np.cos(th_r), 5.2 * np.sin(th_r), color="#94a3b8", linestyle=":", linewidth=1.3)
    ax2.plot([-3.6], [0.0], marker="*", markersize=12.0, color=amber, markeredgecolor="#0f172a", linestyle="none", zorder=6, label=r"Launch $(-3.6, 0)$")
    ax2.plot([3.6], [0.0], marker="D", markersize=8.5, color=emerald, markeredgecolor="#052e16", linestyle="none", zorder=6, label=r"Detector $(+3.6, 0)$")

    ax2.set_xlim(-5.9, 5.9)
    ax2.set_ylim(-5.9, 5.9)
    ax2.set_aspect("equal")
    ax2.set_title(
        r"Exp 10C: 3D Solid-Torus AKN Ring ($\chi = 0$, Recombination Map)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax2.set_xlabel(r"$x$ (Bonds)", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"$y$ (Bonds)", color=fg_col, fontsize=10)
    leg2 = ax2.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.8, framealpha=0.92)
    for txt in leg2.get_texts():
        txt.set_color(fg_col)
    ax2.text(
        0.97,
        0.97,
        f"Betti = {sum_10c['betti_ring']}\n"
        f"max|d1 A_unit| = {float(sum_10c['B_ring_max']):.1e}",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        color="#f8fafc",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=amber, alpha=0.90),
    )

    # --- Panel 3 (Bottom-Left): Aharonov-Bohm Topological Parity Switch ---
    ax3 = axes[1, 0]
    fr_c = df_10c["flux_frac"].to_numpy()
    p0_c = df_10c["P0_far"].to_numpy()
    p1_c = df_10c["P1_far"].to_numpy()
    pt_c = df_10c["P_tot_far"].to_numpy()

    ax3.plot(
        fr_c,
        df_10c["P0_cos2_fit"].to_numpy(),
        color="#a5f3fc",
        linestyle="--",
        linewidth=1.5,
        label=r"$\cos^2(\pi \Phi_B / \Phi_0)$ Fit",
    )
    ax3.plot(fr_c, p0_c, color=cyan, linestyle="-", marker="o", markersize=5.8, linewidth=2.1, label=r"Even 0-Form $P_0(\Phi_B)$")
    ax3.plot(fr_c, p1_c, color=rose, linestyle="-", marker="^", markersize=6.0, linewidth=2.1, label=r"Odd 1-Form $P_1(\Phi_B)$")
    ax3.plot(fr_c, pt_c, color=amber, linestyle="-.", marker="s", markersize=4.6, linewidth=1.7, label=r"Total $P_0 + P_1$")

    ax3.set_xlim(-0.03, 1.03)
    ax3.set_ylim(-0.01, float(np.max(pt_c)) * 1.48)
    ax3.set_title(
        r"Exp 10C: Aharonov–Bohm Topological Parity Switch ($\Gamma: +0.88 \leftrightarrow -0.88$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax3.set_xlabel(r"Enclosed Aharonov–Bohm Flux $\Phi_B / \Phi_0$", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"Time-Averaged Far Detector Occupancy", color=fg_col, fontsize=10)
    leg3 = ax3.legend(loc="upper left", ncol=2, facecolor="#0f172a", edgecolor="#334155", fontsize=7.8, framealpha=0.94)
    for txt in leg3.get_texts():
        txt.set_color(fg_col)
    ax3.text(
        0.97,
        0.97,
        f"V0 = {float(sum_10c['V0'])*100:.1f}%, V1 = {float(sum_10c['V1'])*100:.1f}%\n"
        f"Contrast = {float(sum_10c['P0_contrast_x']):.1f}x\n"
        f"R2(cos2) = {float(sum_10c['R2_cos2_P0']):.5f}",
        transform=ax3.transAxes,
        ha="right",
        va="top",
        color="#f8fafc",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=cyan, alpha=0.90),
    )

    # --- Panel 4 (Bottom-Right): Byers-Yang Fermion Levels & Persistent Current ---
    ax4 = axes[1, 1]
    fr_d = df_10d["flux_frac"].to_numpy()
    l_e0, = ax4.plot(fr_d, df_10d["E0"].to_numpy(), color=sky, linestyle="-", marker="o", markersize=4.6, linewidth=2.0, label=r"$E_0(\Phi_B)$")
    l_e1, = ax4.plot(fr_d, df_10d["E1"].to_numpy(), color=cyan, linestyle="--", linewidth=1.8, label=r"$E_1(\Phi_B)$")
    l_e2, = ax4.plot(fr_d, df_10d["E2"].to_numpy(), color=amber, linestyle="-.", linewidth=1.8, label=r"$E_2(\Phi_B)$")

    ax4_r = ax4.twinx()
    ax4_r.tick_params(colors=emerald, labelsize=9.0)
    for sp in ax4_r.spines.values():
        sp.set_color("#334155")
    ip_arr = df_10d["I_pers"].to_numpy() * 1e3
    l_ip, = ax4_r.plot(
        fr_d,
        ip_arr,
        color=emerald,
        linestyle="-",
        linewidth=2.3,
        label=r"Persistent Current $I_{\mathrm{pers}} = -\partial E_0 / \partial \Phi_B$",
    )
    ax4_r.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.1)

    ax4.set_xlim(-0.03, 1.03)
    ax4.set_ylim(0.242, float(np.max(df_10d["E2"])) + 0.015)
    ax4_r.set_ylim(-18.5, 18.5)
    ax4.set_title(
        r"Exp 10D: Byers–Yang Quantization & Persistent Current ($m = 0.25$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax4.set_xlabel(r"Enclosed Aharonov–Bohm Flux $\Phi_B / \Phi_0$", color=fg_col, fontsize=10)
    ax4.set_ylabel(r"Fermion Eigenenergy $E_n(\Phi_B)$ (Left Axis)", color=sky, fontsize=10)
    ax4_r.set_ylabel(r"Persistent Current $I_{\mathrm{pers}}$ ($\times 10^{-3}$, Right Axis)", color=emerald, fontsize=10)

    leg4 = ax4.legend(
        [l_e0, l_e1, l_e2, l_ip],
        [l_e0.get_label(), l_e1.get_label(), l_e2.get_label(), l_ip.get_label()],
        loc="upper right",
        facecolor="#0f172a",
        edgecolor="#334155",
        fontsize=7.8,
        framealpha=0.94,
    )
    for txt in leg4.get_texts():
        txt.set_color(fg_col)
    ax4.text(
        0.03,
        0.97,
        f"Periodicity |E(1)-E(0)| = {sum_10d['by_per_err']:.1e}\n"
        f"Parabola R2 = {sum_10d['R2_byers_yang']:.5f} (R_eff = {sum_10d['R_eff_by']:.2f})\n"
        f"I(0.25) = {sum_10d['I_pers_025']:+.4f}, I(0.75) = {sum_10d['I_pers_075']:+.4f}",
        transform=ax4.transAxes,
        ha="left",
        va="top",
        color="#f8fafc",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=emerald, alpha=0.90),
    )

    fig.subplots_adjust(left=0.062, right=0.938, bottom=0.070, top=0.905, wspace=0.26, hspace=0.31)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def main() -> None:
    """Execute Phase 10 verification suite and export CSVs and diagnostic plot."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    res_10a, _, df_10b_traj, sum_10c, df_10c, vis_ring, sum_10d, df_10d = run_phase10_verification(out_dir)

    fig_path = out_dir / "phase10_u1_gauge_fermion.png"
    render_phase10_figure(res_10a, df_10b_traj, sum_10c, df_10c, vis_ring, sum_10d, df_10d, fig_path)

    print("\n[5] All Phase 10 Verification Checks Passed")
    print(f"    Saved diagnostic figure : {fig_path}")


if __name__ == "__main__":
    main()
