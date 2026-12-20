r"""Phase 9 (Option B) verification: discrete Kahler-Dirac fermions on the AKN DEC complex."""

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
from engines.dec_kahler_dirac import DECKahlerDiracEngine


def run_phase9b_verification(
    out_dir: Path,
) -> tuple[
    dict[str, float | int],
    dict[str, float],
    pd.DataFrame,
    dict[str, object],
    dict[str, float],
    pd.DataFrame,
    dict[str, float],
    pd.DataFrame,
    dict[str, float],
    pd.DataFrame,
]:
    """Execute Experiments 9E, 9F, 9G, and 9H headless and export CSVs."""
    print("=" * 78)
    print("PHASE 9 (OPTION B): DISCRETE KAHLER-DIRAC FERMIONS ON AKN DEC COMPLEX")
    print("=" * 78)
    t0 = time.perf_counter()

    cx65 = AKNCochainComplex(R_phys=6.5)
    kd65 = DECKahlerDiracEngine(cx65)
    cx105 = AKNCochainComplex(R_phys=10.5)
    kd105 = DECKahlerDiracEngine(cx105)
    print(f"[0] Built AKN KD operators: R=6.5 N_tot={kd65.N_tot}, R=10.5 N_tot={kd105.N_tot}")

    # 1. Exp 9E: Exact algebra, Betti index & symplectic reversibility (R=6.5)
    res_9e = kd65.audit_algebra_index_and_reversibility(m_chk=0.7, dt=0.08, n_steps=80)
    betti_tup = (int(res_9e["b0"]), int(res_9e["b1"]), int(res_9e["b2"]), int(res_9e["b3"]))
    print(
        f"[1] Exp 9E Algebra/Index (R=6.5): skew={res_9e['skew_err']:.1e}, "
        f"anticomm={res_9e['anticomm_err']:.1e}, h2={res_9e['h2_err']:.1e}, "
        f"betti={betti_tup}, idx={res_9e['index_kd']}, CFL={res_9e['cfl_dt']:.4f}, "
        f"dN={res_9e['max_dN']:.2e}, dE={res_9e['max_dE']:.2e}, rev={res_9e['rev_err']:.2e}"
    )
    assert float(res_9e["skew_err"]) < 1e-14
    assert float(res_9e["anticomm_err"]) < 1e-14
    assert float(res_9e["h2_err"]) < 1e-14
    assert betti_tup == (1, 0, 0, 0), f"Unexpected Betti numbers: {betti_tup}"
    assert int(res_9e["index_kd"]) == 1
    assert float(res_9e["dt_ref"]) < float(res_9e["cfl_dt"])
    assert float(res_9e["max_dN"]) < 1e-13
    assert float(res_9e["max_dE"]) < 1e-13
    assert float(res_9e["rev_err"]) < 1e-13

    # 2. Exp 9F: Relativistic dispersion & 3D isotropy (R=10.5)
    sum_9f, rows_9f, vis_9f = kd105.audit_relativistic_dispersion_and_isotropy(dt=0.08, n_steps=60)
    print(
        f"[2] Exp 9F Relativistic Dispersion & 3D Isotropy (R=10.5): "
        f"vg(m=0)={sum_9f['vg_m0_mean']:.5f}, 3D_CV={sum_9f['isotropy_cv_pct']:.4f}%, "
        f"R2_E2={sum_9f['R2_E2']:.6f}, R2_vg={sum_9f['R2_vg']:.6f}, R2_gamma={sum_9f['R2_gamma']:.6f}"
    )
    for row in rows_9f:
        print(
            f"    m={row['m']:4.2f} | E_ham={row['E_ham']:.5f} (ex={row['E_exact']:.5f}) "
            f"| vg={row['v_g_meas']:.5f} (ex={row['v_g_rel_exact']:.5f}) "
            f"| <Gamma>={row['gamma_parity_meas']:.5f} (ex={row['inv_gamma_exact']:.5f})"
        )
    assert sum_9f["isotropy_cv_pct"] < 0.5
    assert sum_9f["R2_E2"] > 0.9999
    assert sum_9f["R2_vg"] > 0.99
    assert sum_9f["R2_gamma"] > 0.9999
    df_9f = pd.DataFrame(rows_9f)

    # 3. Exp 9G: Live Zitterbewegung (monochromatic on R=6.5 & wavepacket on R=10.5)
    m_9g1, ser_9g1 = kd65.audit_zitterbewegung_mono(m_val=0.85, dt=0.05, n_steps=192)
    m_9g2, ser_9g2 = kd105.audit_zitterbewegung_packet(k_mag=0.80, m_val=0.85, dt=0.08, n_steps=120)
    print(
        f"[3] Exp 9G Zitterbewegung: mono R2={m_9g1['R2_mono']:.6f} (max_err={m_9g1['max_err_mono']:.2e}) | "
        f"pkt omega_Z={m_9g2['omega_z_meas']:.5f} vs 2*E={m_9g2['omega_z_exact']:.5f} "
        f"({m_9g2['omega_z_err_pct']:+.2f}%), peaks=({m_9g2['peak1_pkt']:.4f}, {m_9g2['peak2_pkt']:.4f}, {m_9g2['peak3_pkt']:.4f})"
    )
    assert m_9g1["R2_mono"] > 0.9995
    assert m_9g1["max_err_mono"] < 3e-3
    assert abs(m_9g2["omega_z_meas"] / m_9g2["omega_z_exact"] - 1.0) < 0.03
    assert m_9g2["peak1_pkt"] > m_9g2["peak2_pkt"] > m_9g2["peak3_pkt"]

    df_zmono = pd.DataFrame(ser_9g1)
    df_zpkt = pd.DataFrame(ser_9g2)

    # 4. Exp 9H: Fermion-doubling & 3D Weyl spectral density audit (R=6.5)
    sum_9h, rows_9h = kd65.audit_fermion_doubling_spectrum(l_cubic=16)
    print(
        f"[4] Exp 9H Fermion-Doubling Audit (e_safe={sum_9h['e_safe']:.4f}, V_akn={sum_9h['V_akn']:.1f}): "
        f"high-window AKN/Weyl={sum_9h['akn_over_weyl_hi']:.3f}, "
        f"NaiveCubic/Weyl={sum_9h['naive_over_weyl_hi']:.3f} "
        f"({sum_9h['doubler_suppression_x']:.2f}x doubler suppression)"
    )
    assert 0.85 <= sum_9h["akn_over_weyl_hi"] <= 1.45
    assert sum_9h["naive_over_weyl_hi"] > 6.0
    assert sum_9h["doubler_suppression_x"] > 5.0
    df_9h = pd.DataFrame(rows_9h)

    df_summary = pd.DataFrame([{**res_9e, **sum_9f, **m_9g1, **m_9g2, **sum_9h}])

    out_dir.mkdir(parents=True, exist_ok=True)
    df_summary.to_csv(out_dir / "phase9_kd_algebra_index_summary.csv", index=False)
    df_9f.to_csv(out_dir / "phase9_kd_relativistic_dispersion.csv", index=False)
    df_zmono.to_csv(out_dir / "phase9_kd_zitter_mono.csv", index=False)
    df_zpkt.to_csv(out_dir / "phase9_kd_zitter_pkt.csv", index=False)
    df_9h.to_csv(out_dir / "phase9_kd_doubling_spectrum.csv", index=False)
    print(f"    Exported 5 Phase 9B CSVs in {time.perf_counter() - t0:.2f}s")

    return res_9e, sum_9f, df_9f, vis_9f, m_9g1, df_zmono, m_9g2, df_zpkt, sum_9h, df_9h


def render_phase9b_figure(
    res_9e: dict[str, float | int],
    sum_9f: dict[str, float],
    df_9f: pd.DataFrame,
    vis_9f: dict[str, object],
    m_9g1: dict[str, float],
    df_zmono: pd.DataFrame,
    m_9g2: dict[str, float],
    df_zpkt: pd.DataFrame,
    sum_9h: dict[str, float],
    df_9h: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render dark-theme 4-panel Phase 9 (Option B) Kahler-Dirac figure."""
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
        r"Phase 9 (Option B): Discrete Kähler–Dirac Fermions on the AKN DEC Complex ($C^0 \oplus C^1 \oplus C^2 \oplus C^3$, Zero FFTs)",
        color="#f8fafc",
        fontsize=13.3,
        fontweight="bold",
        y=0.968,
    )

    # --- Panel 1 (Top-Left): Live 53,865-Cochain Packet Slice at t = 4.8 (m=0 vs m=1.25) ---
    ax1 = axes[0, 0]
    sx = np.asarray(vis_9f["slice_x"], dtype=np.float64)
    sy = np.asarray(vis_9f["slice_y"], dtype=np.float64)
    pm0 = np.asarray(vis_9f["prob_m0"], dtype=np.float64)
    pm125 = np.asarray(vis_9f["prob_m125"], dtype=np.float64)

    vmax1 = float(np.max(pm0))
    tc1 = ax1.tripcolor(sx, sy, pm0, shading="gouraud", cmap="magma", vmin=0.0, vmax=vmax1)
    cb1 = fig.colorbar(tc1, ax=ax1, fraction=0.044, pad=0.025)
    cb1.ax.tick_params(colors=fg_col, labelsize=8.4)
    cb1.set_label(r"Massless Vertex Density $|\psi_0|^2$", color=fg_col, fontsize=9.2)

    lvls = np.array([0.30, 0.58, 0.82]) * float(np.max(pm125))
    ax1.tricontour(sx, sy, pm125, levels=lvls, colors=cyan, linewidths=1.7)
    # Dummy line for massive contour legend entry
    ax1.plot([], [], color=cyan, linewidth=1.8, label=r"Massive $m=1.25$ Contours")

    x_i = float(vis_9f["x_init"])
    x_m125 = float(vis_9f["x_final_m125"])
    x_m0 = float(vis_9f["x_final_m0"])
    ax1.plot([x_i], [0.0], marker="x", markersize=8.5, mew=2.0, color="#f8fafc", linestyle="none", zorder=5, label=rf"Initial $x_0 = {x_i:.1f}$")
    ax1.plot([x_m125], [0.0], marker="D", markersize=7.5, color=cyan, markeredgecolor="#082f49", linestyle="none", zorder=6, label=rf"$x_c(m=1.25) = {x_m125:+.2f}$")
    ax1.plot([x_m0], [0.0], marker="*", markersize=11.0, color=amber, linestyle="none", zorder=7, label=rf"$x_c(m=0) = {x_m0:+.2f}$")

    ax1.set_xlim(-8.8, 8.8)
    ax1.set_ylim(-8.8, 8.8)
    ax1.set_aspect("equal")
    ax1.set_title(
        r"Exp 9E–9F: Live $53,865$-Cochain KD Packet ($|z| < 0.75$, $t = 4.8$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax1.set_xlabel(r"$x$ (Bonds)", color=fg_col, fontsize=10)
    ax1.set_ylabel(r"$y$ (Bonds)", color=fg_col, fontsize=10)
    leg1 = ax1.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.8, framealpha=0.92)
    for txt in leg1.get_texts():
        txt.set_color(fg_col)
    ax1.text(
        0.97,
        0.97,
        f"Exp 9E Exact Index & Reversibility:\n"
        f"Betti = ({int(res_9e['b0'])},{int(res_9e['b1'])},{int(res_9e['b2'])},{int(res_9e['b3'])}) -> index = {int(res_9e['index_kd'])}\n"
        f"H^2-(Delta+m^2): {float(res_9e['h2_err']):.1e} | rev: {float(res_9e['rev_err']):.1e}\n"
        f"3D isotropy CV = {sum_9f['isotropy_cv_pct']:.3f}%",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        color="#f8fafc",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=cyan, alpha=0.90),
    )

    # --- Panel 2 (Top-Right): Relativistic Slowing v_g(m) & Even-Odd Parity <Gamma> ---
    ax2 = axes[0, 1]
    m_fine = np.linspace(0.0, 1.85, 160)
    p_base = float(df_9f["p_base"].iloc[0])
    vg_m0 = float(sum_9f["vg_m0_mean"])
    e_fine = np.sqrt(p_base**2 + m_fine**2)
    vg_curve = vg_m0 * p_base / e_fine
    gam_curve = m_fine / e_fine

    l_vg_ex, = ax2.plot(
        m_fine,
        vg_curve,
        color="#bae6fd",
        linestyle="--",
        linewidth=1.8,
        label=r"Exact $v_g = v_0 p / \sqrt{p^2 + m^2}$",
    )
    l_vg_m, = ax2.plot(
        df_9f["m"],
        df_9f["v_g_meas"],
        color=sky,
        linestyle="none",
        marker="o",
        markersize=7.6,
        markeredgecolor="#082f49",
        label=rf"Measured $v_g(m)$ ($R^2 = {sum_9f['R2_vg']:.4f}$)",
    )

    ax2_r = ax2.twinx()
    ax2_r.tick_params(colors=emerald, labelsize=9.0)
    for sp in ax2_r.spines.values():
        sp.set_color("#334155")
    l_gm_ex, = ax2_r.plot(
        m_fine,
        gam_curve,
        color="#bbf7d0",
        linestyle=":",
        linewidth=1.9,
        label=r"Exact $\langle \Gamma \rangle = m / E = 1/\gamma$",
    )
    l_gm_m, = ax2_r.plot(
        df_9f["m"],
        df_9f["gamma_parity_meas"],
        color=emerald,
        linestyle="none",
        marker="^",
        markersize=8.0,
        markeredgecolor="#052e16",
        label=rf"Measured $\langle \Gamma \rangle$ ($R^2 = {sum_9f['R2_gamma']:.4f}$)",
    )

    ax2.set_xlim(-0.06, 1.88)
    ax2.set_ylim(0.28, 0.84)
    ax2_r.set_ylim(-0.08, 1.04)
    ax2.set_title(
        r"Exp 9F: Relativistic Slowing $v_g(m)$ & Chirality/Parity $m/E$",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax2.set_xlabel(r"Dirac Mass Parameter $m$", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"Packet Group Velocity $v_g$ (Left Axis)", color=sky, fontsize=10)
    ax2_r.set_ylabel(r"Even–Odd Parity $\langle \Gamma \rangle = 1/\gamma$ (Right Axis)", color=emerald, fontsize=10)

    leg2 = ax2.legend(
        [l_vg_ex, l_vg_m, l_gm_ex, l_gm_m],
        [l_vg_ex.get_label(), l_vg_m.get_label(), l_gm_ex.get_label(), l_gm_m.get_label()],
        loc="lower center",
        facecolor="#0f172a",
        edgecolor="#334155",
        fontsize=7.9,
        framealpha=0.94,
    )
    for txt in leg2.get_texts():
        txt.set_color(fg_col)
    ax2.text(
        0.52,
        0.96,
        f"E^2 = p^2 + m^2: R2 = {sum_9f['R2_E2']:.6f}",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        color="#f8fafc",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#0f172a", edgecolor=sky, alpha=0.90),
    )

    # --- Panel 3 (Bottom-Left): Live Zitterbewegung (Mono & Localized Packet) ---
    ax3 = axes[1, 0]
    ax3.plot(
        df_zmono["t_mono"],
        df_zmono["P_odd_mono"],
        color=sky,
        linestyle="-",
        linewidth=2.2,
        label=rf"Eigenmode $u_{{0,5}}$ ($R=6.5$, $R^2 = {m_9g1['R2_mono']:.5f}$)",
    )
    ax3.plot(
        df_zmono["t_mono"],
        df_zmono["P_odd_mono_exact"],
        color=amber,
        linestyle="--",
        linewidth=1.8,
        label=r"Exact Compton $\frac{\lambda_5}{2E^2}(1 - \cos 2Et)$",
    )
    ax3.plot(
        df_zpkt["t_pkt"],
        df_zpkt["P_odd_pkt"],
        color=emerald,
        linestyle="-",
        linewidth=2.1,
        label=r"Localized Packet ($R=10.5$, Lock-1979 Damping)",
    )
    ax3.set_xlim(0.0, 9.6)
    ax3.set_ylim(-0.02, 0.72)
    ax3.set_title(
        r"Exp 9G: Live Zig-Zag Mass & Dirac Zitterbewegung ($C^0 \oplus C^2 \leftrightarrow C^1 \oplus C^3$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax3.set_xlabel(r"Evolution Time $t$", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"Odd-Cochain Fraction $P_{\mathrm{odd}}(t)$", color=fg_col, fontsize=10)
    leg3 = ax3.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=7.9, framealpha=0.94)
    for txt in leg3.get_texts():
        txt.set_color(fg_col)
    ax3.text(
        0.03,
        0.97,
        f"Packet Zitterbewegung (m=0.85):\n"
        f"omega_Z = {m_9g2['omega_z_meas']:.4f} vs 2E = {m_9g2['omega_z_exact']:.4f} ({m_9g2['omega_z_err_pct']:+.2f}%)\n"
        f"Peaks: {m_9g2['peak1_pkt']:.3f} -> {m_9g2['peak2_pkt']:.3f} -> {m_9g2['peak3_pkt']:.3f}",
        transform=ax3.transAxes,
        ha="left",
        va="top",
        color="#f8fafc",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=emerald, alpha=0.90),
    )

    # --- Panel 4 (Bottom-Right): Log-Log Fermion-Doubling & 3D Weyl Density Audit ---
    ax4 = axes[1, 1]
    ec = df_9h["E_cut"].to_numpy()
    ax4.loglog(
        ec,
        df_9h["N_over_V_weyl"].to_numpy(),
        color="#e2e8f0",
        linestyle="--",
        linewidth=2.0,
        label=r"Exact 2-Flavor Weyl ($\frac{8}{6\pi^2} E^3$)",
    )
    ax4.loglog(
        ec,
        df_9h["N_over_V_akn_kd"].to_numpy(),
        color=cyan,
        linestyle="-",
        marker="o",
        markersize=5.6,
        linewidth=2.0,
        label=r"AKN Quasicrystal KD (Zero Doublers)",
    )
    ax4.loglog(
        ec,
        df_9h["N_over_V_cubic_kd"].to_numpy(),
        color=emerald,
        linestyle="-.",
        marker="^",
        markersize=5.4,
        linewidth=1.8,
        label=r"Periodic Cubic KD ($8$ states/cell)",
    )
    ax4.loglog(
        ec,
        df_9h["N_over_V_naive_cubic"].to_numpy(),
        color=rose,
        linestyle="-",
        marker="s",
        markersize=5.2,
        linewidth=2.0,
        label=r"Naive Cubic Dirac ($8\times$ Corner Doublers)",
    )
    ax4.set_title(
        r"Exp 9H: Non-Periodic Fermion-Doubling & 3D Weyl Spectral Audit",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax4.set_xlabel(r"Spectral Cutoff $|E_{\mathrm{cut}}|$", color=fg_col, fontsize=10)
    ax4.set_ylabel(r"Integrated State Density $N(|E| \leq E_{\mathrm{cut}}) / V$", color=fg_col, fontsize=10)
    leg4 = ax4.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", fontsize=7.9, framealpha=0.94)
    for txt in leg4.get_texts():
        txt.set_color(fg_col)
    ax4.text(
        0.03,
        0.97,
        f"High-Window Spectral Density (E_safe = {sum_9h['e_safe']:.3f}):\n"
        f"AKN KD / Weyl = {sum_9h['akn_over_weyl_hi']:.3f}\n"
        f"Naive Cubic / Weyl = {sum_9h['naive_over_weyl_hi']:.3f}\n"
        f"Corner Doubler Suppression = {sum_9h['doubler_suppression_x']:.1f}x",
        transform=ax4.transAxes,
        ha="left",
        va="top",
        color="#f8fafc",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=rose, alpha=0.90),
    )

    fig.subplots_adjust(left=0.062, right=0.942, bottom=0.070, top=0.905, wspace=0.25, hspace=0.31)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def main() -> None:
    """Execute Phase 9B verification suite and export CSVs and diagnostic plot."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    res_9e, sum_9f, df_9f, vis_9f, m_9g1, df_zmono, m_9g2, df_zpkt, sum_9h, df_9h = run_phase9b_verification(
        out_dir
    )

    fig_path = out_dir / "phase9_kahler_dirac.png"
    render_phase9b_figure(res_9e, sum_9f, df_9f, vis_9f, m_9g1, df_zmono, m_9g2, df_zpkt, sum_9h, df_9h, fig_path)

    print("\n[5] All Phase 9 (Option B) Verification Checks Passed")
    print(f"    Saved diagnostic figure : {fig_path}")


if __name__ == "__main__":
    main()
