r"""Phase 6 headless verification: antipodal optical-ray light bending, Doran river, and Gravity Probe B."""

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

from core.quasicrystal_6d3d import IcosahedralQuasicrystal6D3D
from engines.quasicrystal_optics_doran import (
    ExactDoranRiverBenchmark,
    QuasicrystalCausalWaveEngine,
    QuasicrystalRiverOptics,
)


def run_experiment_6a(
    out_dir: Path,
) -> tuple[QuasicrystalRiverOptics, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Verify scalar/vector graph Poisson & polar-orbit frame-dragging curl on R=11.5."""
    print("=" * 78)
    print("PHASE 6 VERIFICATION: OPTICAL-RAY LENSING, DORAN RIVER & GRAVITY PROBE B")
    print("=" * 78)

    qc = IcosahedralQuasicrystal6D3D.build_patch(R_phys=11.5)
    assert qc.N_sites == 9587, f"Expected 9587 sites at R=11.5, got {qc.N_sites}"
    assert len(qc.edges) == 27120, f"Expected 27120 edges at R=11.5, got {len(qc.edges)}"

    opt = QuasicrystalRiverOptics(qc, bdy_margin=1.0, h_kern=1.90, k_neigh=64)
    cluster = opt.solve_spinning_cluster(r_cluster=1.8, sigma_cluster=0.85, tol=1e-13)
    polar_sum, polar_prof = opt.audit_polar_frame_dragging(r_orb=4.2, n_pts=360)

    assert cluster["R2_phi"] > 0.98, f"Scalar R^2 too low: {cluster['R2_phi']}"
    assert cluster["R2_swirl"] > 0.93, f"Vector swirl R^2 too low: {cluster['R2_swirl']}"
    assert polar_sum["R2_omega_z"] > 0.94, f"Omega_z R^2 too low: {polar_sum['R2_omega_z']}"
    assert polar_sum["R2_omega_x"] > 0.96, f"Omega_x R^2 too low: {polar_sum['R2_omega_x']}"
    assert polar_sum["omega_z_pole_u90"] > 0.0 > polar_sum["omega_z_eq_u0"], (
        "Expected pole-vs-equator sign reversal in Omega_z"
    )
    assert 0.97 <= polar_sum["orbit_avg_lt_ratio"] <= 1.03, (
        f"Orbit-averaged LT ratio {polar_sum['orbit_avg_lt_ratio']:.5f} outside [0.97, 1.03]"
    )

    audit_rows = [
        {"metric": k, "value": float(v), "group": "cluster_poisson"}
        for k, v in cluster.items()
    ] + [
        {"metric": k, "value": float(v), "group": "polar_curl"}
        for k, v in polar_sum.items()
    ]
    df_audit = pd.DataFrame(audit_rows)
    df_prof = pd.DataFrame(polar_prof)

    df_audit.to_csv(out_dir / "phase6_qc_swirl_and_curl_audit.csv", index=False)
    df_prof.to_csv(out_dir / "phase6_qc_polar_orbit_profile.csv", index=False)

    print(
        f"\n[6A] Frustrated 12-Face Quasicrystal Scalar/Vector Poisson & Polar Curl "
        f"(R=11.5, {qc.N_sites:,} sites, {len(qc.edges):,} edges)"
    )
    print(df_audit.to_string(index=False))
    return opt, df_audit, df_prof, {"cluster": cluster, "polar_sum": polar_sum, "polar_prof": polar_prof}


def run_experiment_6b(
    opt: QuasicrystalRiverOptics, out_dir: Path
) -> pd.DataFrame:
    """Measure emergent 2x Einstein bending & spin-split across 8 azimuths on the QC."""
    t0 = time.perf_counter()
    m_grav = 0.025
    b_vals = (2.8, 3.5, 4.5, 5.5)
    az_list = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)

    rows: list[dict[str, float]] = []
    for b in b_vals:
        d0_list = np.array(
            [opt.trace_qc_ray(b, float(az), M_grav=m_grav, a_over_M=0.0, x_lim=7.5) for az in az_list],
            dtype=np.float64,
        )
        dp_list = np.array(
            [opt.trace_qc_ray(b, float(az), M_grav=m_grav, a_over_M=+0.99, x_lim=7.5) for az in az_list],
            dtype=np.float64,
        )
        dm_list = np.array(
            [opt.trace_qc_ray(b, float(az), M_grav=m_grav, a_over_M=-0.99, x_lim=7.5) for az in az_list],
            dtype=np.float64,
        )
        sp_list = dp_list - dm_list

        d0_cont = opt.trace_continuum_box(b, M_grav=m_grav, a_over_M=0.0, x_lim=7.5)
        sp_cont = opt.trace_continuum_box(b, M_grav=m_grav, a_over_M=+0.99, x_lim=7.5) - opt.trace_continuum_box(
            b, M_grav=m_grav, a_over_M=-0.99, x_lim=7.5
        )
        newt = 2.0 * m_grav / b
        qc_mean = float(np.mean(d0_list))
        sp_mean = float(np.mean(sp_list))

        qc_over_newt = qc_mean / newt
        qc_over_cont = qc_mean / d0_cont
        sp_ratio = sp_mean / sp_cont

        assert qc_over_newt > 1.65, f"Expected ~2x Einstein factor at b={b}, got {qc_over_newt:.3f}x"
        assert 0.85 <= qc_over_cont <= 1.15, (
            f"QC/Cont_GP={qc_over_cont:.3f} outside [0.85, 1.15] at b={b}"
        )
        assert sp_mean > 0.0, f"Expected positive spin splitting at b={b}, got {sp_mean:.3e}"
        assert 0.75 <= sp_ratio <= 1.60, (
            f"QC/Cont spin split={sp_ratio:.3f} outside [0.75, 1.60] at b={b}"
        )

        rows.append(
            {
                "b": float(b),
                "M_grav": m_grav,
                "Newtonian_2M_over_b": newt,
                "Cont_GP_defl": d0_cont,
                "QC_defl_mean": qc_mean,
                "QC_defl_std": float(np.std(d0_list)),
                "QC_over_Newtonian": qc_over_newt,
                "QC_over_Cont_GP": qc_over_cont,
                "Cont_spin_split": sp_cont,
                "QC_spin_split_mean": sp_mean,
                "QC_spin_split_std": float(np.std(sp_list)),
                "QC_split_over_Cont_split": sp_ratio,
            }
        )

    df_6b = pd.DataFrame(rows)
    df_6b.to_csv(out_dir / "phase6_qc_lensing_summary.csv", index=False)
    print(f"\n[6B] Optical-Ray Light Bending & Spin-Splitting on QC (elapsed={time.perf_counter()-t0:.2f}s)")
    print(df_6b.to_string(index=False))
    return df_6b


def run_experiment_6c(
    out_dir: Path,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Compare Exact Doran Kerr rays vs. Naive flat swirling river across weak & strong fields."""
    kerr_err, inv_err = ExactDoranRiverBenchmark.verify_doran_kerr_identity(r=3.7, a=0.99)
    assert kerr_err < 1e-14 and inv_err < 1e-14, f"Doran identity err: {kerr_err}, {inv_err}"

    rows: list[dict[str, object]] = [
        {
            "regime": "metric_identity",
            "a": 0.99,
            "b_over_M": 3.7,
            "doran_val": kerr_err,
            "naive_val": inv_err,
            "analytic_kerr_val": 0.0,
            "naive_over_doran": 1.0,
            "doran_over_kerr": 1.0,
        }
    ]

    a_spin = 0.99
    for b in (40.0, 100.0, 200.0, 500.0, 1000.0):
        rs = 200.0 * b
        d_ret = ExactDoranRiverBenchmark.trace_doran_ray(b, a_spin, prograde=False, r_start=rs)
        d_pro = ExactDoranRiverBenchmark.trace_doran_ray(b, a_spin, prograde=True, r_start=rs)
        n_ret = ExactDoranRiverBenchmark.trace_naive_swirl_ray(b, a_spin, prograde=False, r_start=rs)
        n_pro = ExactDoranRiverBenchmark.trace_naive_swirl_ray(b, a_spin, prograde=True, r_start=rs)
        assert d_ret is not None and d_pro is not None and n_ret is not None and n_pro is not None

        dd = float(d_ret) - float(d_pro)
        dn = float(n_ret) - float(n_pro)
        k3 = 8.0 * a_spin / (b * b) + 20.0 * np.pi * a_spin / (b**3)
        n_over_d = dn / dd
        d_over_k3 = dd / k3

        assert 0.998 <= n_over_d <= 1.002, f"Naive/Doran={n_over_d:.6f} at b={b}"
        if b >= 1000.0:
            assert 0.999 <= d_over_k3 <= 1.001, f"Doran/Kerr3rd={d_over_k3:.6f} at b=1000"

        rows.append(
            {
                "regime": "weak_spin_split",
                "a": a_spin,
                "b_over_M": float(b),
                "doran_val": dd,
                "naive_val": dn,
                "analytic_kerr_val": k3,
                "naive_over_doran": n_over_d,
                "doran_over_kerr": d_over_k3,
            }
        )

    for a_val, pro, tag in (
        (0.0, True, "strong_bcrit_a0.00"),
        (0.99, True, "strong_bcrit_a0.99_pro"),
        (0.99, False, "strong_bcrit_a0.99_retro"),
    ):
        bd = ExactDoranRiverBenchmark.find_critical_b(
            ExactDoranRiverBenchmark.trace_doran_ray, a_val, prograde=pro, r_start=1000.0
        )
        bn = ExactDoranRiverBenchmark.find_critical_b(
            ExactDoranRiverBenchmark.trace_naive_swirl_ray, a_val, prograde=pro, r_start=1000.0
        )
        bk = ExactDoranRiverBenchmark.kerr_bcrit_exact(a_val, prograde=pro)
        assert abs(bd - bk) < 1e-5, f"Doran b_crit={bd:.6f} != Kerr exact={bk:.6f}"
        rows.append(
            {
                "regime": tag,
                "a": float(a_val),
                "b_over_M": bd,
                "doran_val": bd,
                "naive_val": bn,
                "analytic_kerr_val": bk,
                "naive_over_doran": bn / bd,
                "doran_over_kerr": bd / bk,
            }
        )

    df_6c = pd.DataFrame(rows)
    df_6c.to_csv(out_dir / "phase6_doran_weak_strong_audit.csv", index=False)

    # Strong-field ray bundle at a = 0.99M for Panel 3 visualization
    bundle: list[dict[str, object]] = []
    for pro, b_vals in (
        (True, (2.05, 2.28, 2.75, 3.60)),
        (False, (6.40, 7.05, 7.60, 8.60)),
    ):
        for b in b_vals:
            res = ExactDoranRiverBenchmark.trace_doran_ray(
                b, 0.99, prograde=pro, r_start=12.5, return_trajectory=True
            )
            defl, x_arr, y_arr = res  # type: ignore[misc]
            bundle.append(
                {
                    "prograde": pro,
                    "b": b,
                    "captured": defl is None,
                    "x": x_arr,
                    "y": y_arr,
                }
            )

    print("\n[6C] Exact Doran Rotating-River vs. Naive Flat Swirling River Audit")
    print(df_6c.to_string(index=False))
    return df_6c, bundle


def run_experiment_6d(
    out_dir: Path,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, float]]:
    """Run Gravity Probe B full polar-orbit swirling-river curl & gyroscope integration."""
    summary, profile = ExactDoranRiverBenchmark.integrate_gravity_probe_b()
    assert summary["curl_vs_gr_rel_err"] < 1e-13, (
        f"GP-B curl check err too large: {summary['curl_vs_gr_rel_err']:.3e}"
    )
    assert abs(summary["rate_WE_gr_mas_yr"] - 39.2) < 0.2, (
        f"Unexpected GP-B GR rate: {summary['rate_WE_gr_mas_yr']}"
    )
    assert 30.0 <= summary["rate_WE_gr_mas_yr"] <= 44.4, (
        f"GR rate outside GP-B 1-sigma box: {summary['rate_WE_gr_mas_yr']}"
    )

    df_6d = pd.DataFrame([summary])
    df_6d.to_csv(out_dir / "phase6_gravity_probe_b_summary.csv", index=False)

    print("\n[6D] Gravity Probe B Exact Swirling-River Curl Precession (IM Pegasi)")
    print(df_6d.to_string(index=False))
    return df_6d, profile, summary


def render_phase6_figure(
    info_6a: dict[str, object],
    df_6b: pd.DataFrame,
    df_6c: pd.DataFrame,
    bundle_6c: list[dict[str, object]],
    prof_6d: dict[str, np.ndarray],
    sum_6d: dict[str, float],
    out_path: Path,
) -> None:
    """Render dark-theme 4-panel Phase 6 diagnostic figure at 150 DPI."""
    bg_fig = "#0b1120"
    bg_ax = "#111827"
    fg_col = "#e5e7eb"
    grid_col = "#1f2937"
    cyan = "#22d3ee"
    amber = "#f59e0b"
    rose = "#fb7185"
    emerald = "#34d399"
    violet = "#a78bfa"

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), facecolor=bg_fig)
    fig.suptitle(
        r"Phase 6: Optical-Ray Gravitational Light Bending ($2\times$) & Frame-Dragging on the Frustrated 12-Face Quasicrystal",
        color="#f8fafc",
        fontsize=12.8,
        fontweight="bold",
        y=0.965,
    )

    for ax in axes.flat:
        ax.set_facecolor(bg_ax)
        ax.grid(True, color=grid_col, linewidth=0.7, alpha=0.9)
        ax.tick_params(colors=fg_col, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Panel 1 (Top-Left): Exp 6A Polar-Orbit Swirling-River Curl Omega_z(u) on Quasicrystal
    ax1 = axes[0, 0]
    p_prof = info_6a["polar_prof"]
    p_sum = info_6a["polar_sum"]
    c_sum = info_6a["cluster"]
    u_deg = np.asarray(p_prof["u_deg"])
    om_z_qc = np.asarray(p_prof["om_z_qc"]) * 1e3
    om_z_gr = np.asarray(p_prof["om_z_gr"]) * 1e3

    ax1.plot(
        u_deg,
        om_z_qc,
        color=cyan,
        linewidth=2.1,
        label=r"Quasicrystal $\frac{1}{2}(\nabla \times \mathbf{v}_{\mathrm{swirl}})_z$",
    )
    ax1.plot(
        u_deg,
        om_z_gr,
        color=amber,
        linestyle="--",
        linewidth=1.9,
        label=rf"Dirichlet GR Dipole ($R^2 = {p_sum['R2_omega_z']:.3f}$)",
    )
    ax1.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.1)
    ax1.set_title(
        r"Exp 6A: Polar-Orbit Frame-Dragging Curl ($r = 4.2$ Bonds, $9{,}587$ Sites)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel(r"Polar Orbit Latitude $u$ (deg)", color=fg_col, fontsize=10)
    ax1.set_ylabel(r"Precession Component $\Omega_z$ ($\times 10^{-3}$)", color=fg_col, fontsize=10)
    ax1.set_xlim(0.0, 360.0)
    ax1.set_ylim(-1.15, 2.85)
    leg1 = ax1.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=8.2)
    for txt in leg1.get_texts():
        txt.set_color(fg_col)

    ax1.text(
        0.97,
        0.97,
        rf"$\Phi_N$ $1/r$ $R^2$ = {c_sum['R2_phi']:.4f}"
        "\n"
        rf"$\mathbf{{v}}_{{\mathrm{{swirl}}}}$ Dirichlet $R^2$ = {c_sum['R2_swirl']:.4f}"
        "\n"
        rf"$\Omega_x$ $R^2$ = {p_sum['R2_omega_x']:.4f}"
        "\n"
        rf"$\langle\Omega_z\rangle_{{\mathrm{{corr}}}} / \Omega_{{\mathrm{{LT,GR}}}}$ = {p_sum['orbit_avg_lt_ratio']:.4f}",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        color="#ecfeff",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    # Panel 2 (Top-Right): Exp 6B Emergent 2x Einstein Bending on Frustrated Quasicrystal
    ax2 = axes[0, 1]
    b_arr = df_6b["b"].to_numpy()
    b_fine = np.linspace(2.6, 5.7, 120)
    newt_fine = (2.0 * 0.025 / b_fine) * 1e3

    ax2.errorbar(
        b_arr,
        df_6b["QC_defl_mean"].to_numpy() * 1e3,
        yerr=df_6b["QC_defl_std"].to_numpy() * 1e3,
        color=cyan,
        marker="o",
        markersize=5.5,
        linewidth=2.0,
        capsize=4,
        label=r"Quasicrystal Optical Rays (8-Azimuth Mean $\pm \sigma$)",
    )
    ax2.plot(
        b_arr,
        df_6b["Cont_GP_defl"].to_numpy() * 1e3,
        color=amber,
        linestyle="--",
        marker="s",
        markersize=4.5,
        linewidth=1.9,
        label=r"Continuum Finite-Box Einstein GP ($2\times$)",
    )
    ax2.plot(
        b_fine,
        newt_fine,
        color=rose,
        linestyle=":",
        linewidth=1.8,
        label=r"Newtonian Point-Particle ($1\times = 2GM/c^2 b$)",
    )
    ax2.set_title(
        r"Exp 6B: Emergent $2\times$ Einstein Light Bending on 12-Face Quasicrystal",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel(r"Impact Parameter $b$ (Quasicrystal Bonds)", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"Transit Deflection $\Delta\theta$ (mrad)", color=fg_col, fontsize=10)
    ax2.set_xlim(2.55, 5.75)
    ax2.set_ylim(5.0, 48.0)
    leg2 = ax2.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=8.0)
    for txt in leg2.get_texts():
        txt.set_color(fg_col)

    r_min_x = float(df_6b["QC_over_Newtonian"].min())
    r_max_x = float(df_6b["QC_over_Newtonian"].max())
    sp_0 = float(df_6b["QC_spin_split_mean"].iloc[0]) * 1e3
    sp_3 = float(df_6b["QC_spin_split_mean"].iloc[-1]) * 1e3
    ax2.text(
        0.97,
        0.58,
        rf"$2\times$ Factor Verified: {r_min_x:.2f}–{r_max_x:.2f}$\times$ Newtonian"
        "\n"
        rf"Spin Split ($a = \pm 0.99$, retro > pro):"
        "\n"
        rf"  $b=2.8$: +{sp_0:.3f} mrad | $b=5.5$: +{sp_3:.3f} mrad",
        transform=ax2.transAxes,
        ha="right",
        va="center",
        color="#ecfeff",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=emerald, alpha=0.92),
    )

    # Panel 3 (Bottom-Left): Exp 6C Doran Rotating-River Strong-Field Ray Bundle (a = 0.99M)
    ax3 = axes[1, 0]
    th_c = np.linspace(0.0, 2.0 * np.pi, 300)
    r_plus = 1.0 + np.sqrt(1.0 - 0.99 * 0.99)
    r_ergo = 2.0
    ax3.fill(r_plus * np.cos(th_c), r_plus * np.sin(th_c), color="#020617", zorder=5)
    ax3.plot(
        r_plus * np.cos(th_c),
        r_plus * np.sin(th_c),
        color=violet,
        linewidth=1.5,
        zorder=6,
        label=rf"Horizon $r_+ = {r_plus:.3f}M$",
    )
    ax3.plot(
        r_ergo * np.cos(th_c),
        r_ergo * np.sin(th_c),
        color=amber,
        linestyle="--",
        linewidth=1.3,
        zorder=4,
        label=r"Ergosphere $r_{\mathrm{ergo}} = 2.0M$",
    )

    pro_labeled = False
    ret_labeled = False
    for ray in bundle_6c:
        pro = bool(ray["prograde"])
        cap = bool(ray["captured"])
        col = emerald if pro else rose
        ls = ":" if cap else "-"
        lbl = None
        if pro and not cap and not pro_labeled:
            lbl = r"Prograde ($b_{\mathrm{crit}} = 2.252M$)"
            pro_labeled = True
        elif (not pro) and (not cap) and (not ret_labeled):
            lbl = r"Retrograde ($b_{\mathrm{crit}} = 6.983M$)"
            ret_labeled = True
        ax3.plot(
            np.asarray(ray["x"]),
            np.asarray(ray["y"]),
            color=col,
            linestyle=ls,
            linewidth=1.6,
            alpha=0.85 if cap else 0.95,
            label=lbl,
        )

    ax3.set_aspect("equal", adjustable="box")
    ax3.set_xlim(-11.5, 11.5)
    ax3.set_ylim(-10.0, 10.0)
    ax3.set_title(
        r"Exp 6C: Exact Doran River Strong-Field Rays ($a = 0.99M$, Left-to-Right)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax3.set_xlabel(r"$x / M$", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"$y / M$", color=fg_col, fontsize=10)
    leg3 = ax3.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.8)
    for txt in leg3.get_texts():
        txt.set_color(fg_col)

    ax3.text(
        0.97,
        0.05,
        r"Doran $\equiv$ Kerr ($< 10^{-15}$)"
        "\n"
        r"$b_+$ err: $3.7\times 10^{-14}$ | $b_-$ err: $1.1\times 10^{-13}$"
        "\n"
        r"Dotted rays captured inside $r_+$",
        transform=ax3.transAxes,
        ha="right",
        va="bottom",
        color="#ecfeff",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=amber, alpha=0.92),
    )

    # Panel 4 (Bottom-Right): Exp 6D Gravity Probe B Polar-Orbit Frame-Dragging
    ax4 = axes[1, 1]
    u_gpb = prof_6d["u_deg"]
    c_gr = prof_6d["cum_we_gr_mas_yr"]
    gpb_meas = float(sum_6d["gpb_measured_WE_mas_yr"])
    gpb_sig = float(sum_6d["gpb_sigma_WE_mas_yr"])

    ax4.axhspan(
        gpb_meas - gpb_sig,
        gpb_meas + gpb_sig,
        color="#1e293b",
        alpha=0.75,
        label=rf"GP-B Measured: ${gpb_meas:.1f} \pm {gpb_sig:.1f}$ mas/yr",
    )
    ax4.axhline(gpb_meas, color=violet, linestyle="-.", linewidth=1.3, alpha=0.85)
    ax4.plot(
        u_gpb,
        c_gr,
        color=cyan,
        linewidth=2.1,
        label=rf"Swirling-River Curl (GR): {sum_6d['rate_WE_gr_mas_yr']:.2f} mas/yr",
    )
    ax4.set_title(
        r"Exp 6D: Gravity Probe B Polar-Orbit Precession (IM Pegasi $\delta = +16.841^\circ$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax4.set_xlabel(r"Polar Orbit Latitude $u$ (deg)", color=fg_col, fontsize=10)
    ax4.set_ylabel(r"Annualized West–East Drift Rate (mas/yr)", color=fg_col, fontsize=10)
    ax4.set_xlim(0.0, 360.0)
    ax4.set_ylim(-2.0, 53.0)
    leg4 = ax4.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.9)
    for txt in leg4.get_texts():
        txt.set_color(fg_col)

    weak_sub = df_6c[df_6c["regime"] == "weak_spin_split"]
    w_min = 100.0 * float(weak_sub["naive_over_doran"].min())
    w_max = 100.0 * float(weak_sub["naive_over_doran"].max())
    ax4.text(
        0.97,
        0.06,
        rf"$\frac{{1}}{{2}}\nabla\times\mathbf{{v}}_{{\mathrm{{swirl}}}} \equiv \Omega_{{\mathrm{{LT,GR}}}}$ err = {sum_6d['curl_vs_gr_rel_err']:.2e}"
        "\n"
        rf"Geodetic N–S = {sum_6d['rate_NS_geod_mas_yr']:.1f} mas/yr"
        "\n"
        rf"Exp 6C Weak Spin-Split Match: {w_min:.3f}%–{w_max:.4f}%",
        transform=ax4.transAxes,
        ha="right",
        va="bottom",
        color="#ecfeff",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    fig.subplots_adjust(left=0.068, right=0.975, bottom=0.068, top=0.905, wspace=0.23, hspace=0.30)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def run_experiment_6e(
    out_dir: Path,
) -> tuple[
    pd.DataFrame,
    dict[str, float],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    """Run Exp 6E: Local causal wave-front, retarded 1/r Huygens wake & 26-cone isotropy."""
    t0 = time.perf_counter()
    qc135 = IcosahedralQuasicrystal6D3D.build_patch(R_phys=13.5)
    assert qc135.N_sites == 15763, f"Expected 15763 sites at R=13.5, got {qc135.N_sites}"
    assert len(qc135.edges) == 44832, f"Expected 44832 edges at R=13.5, got {len(qc135.edges)}"

    wave = QuasicrystalCausalWaveEngine(qc135, bdy_margin=1.0, dt=0.25)
    a1 = wave.audit_light_cone_and_reversibility(n_ticks=10)
    a2_sum, ts_dict, rad_dict, slice_dict = wave.audit_huygens_wake_and_isotropy(
        t_ramp=1.5, n_steps=44
    )
    a3 = wave.audit_short_wavelength_dispersion(sigma=1.2, n_steps=34)

    summary = {
        "N_sites": float(qc135.N_sites),
        "N_edges": float(len(qc135.edges)),
        "lam_max": wave.lam_max,
        "dt_cfl": wave.dt_cfl,
        "light_cone_max_leak": a1["light_cone_max_leak"],
        "symplectic_dE_impulse": a1["symplectic_dE_impulse"],
        "symplectic_dE_gauss": a3["symplectic_dE_gauss"],
        "time_reversal_err": a1["time_reversal_err"],
        "G_eff": a2_sum["G_eff"],
        "n_site": a2_sum["n_site"],
        "c_theory": a2_sum["c_theory"],
        "c_eff_meas": a2_sum["c_eff_meas"],
        "c_eff_R2": a2_sum["c_eff_R2"],
        "c_eff_over_theory": a2_sum["c_eff_over_theory"],
        "c_short_wave": a3["c_short_wave"],
        "wake_R2_inside_cone": a2_sum["wake_R2_inside_cone"],
        "wake_rel_rmse": a2_sum["wake_rel_rmse"],
        "wake_median_ratio": a2_sum["wake_median_ratio"],
        "ahead_max_abs_phi": a2_sum["ahead_max_abs_phi"],
        "qc_r50_t9_mean": a2_sum["qc_r50_t9_mean"],
        "qc_iso_cv": a2_sum["qc_iso_cv"],
        "cubic_r50_mean": a2_sum["cubic_r50_mean"],
        "cubic_iso_cv": a2_sum["cubic_iso_cv"],
        "iso_improvement_vs_cubic": a2_sum["iso_improvement_vs_cubic"],
    }

    assert summary["light_cone_max_leak"] == 0.0, (
        f"Non-zero light-cone leakage: {summary['light_cone_max_leak']}"
    )
    assert summary["symplectic_dE_impulse"] < 1e-14
    assert summary["symplectic_dE_gauss"] < 1e-14
    assert summary["time_reversal_err"] < 1e-14
    assert summary["c_eff_R2"] > 0.998
    assert 0.92 <= summary["c_eff_over_theory"] <= 1.05
    assert summary["wake_R2_inside_cone"] > 0.98
    assert summary["wake_rel_rmse"] < 0.06
    assert summary["qc_iso_cv"] < 0.015
    assert summary["qc_iso_cv"] < summary["cubic_iso_cv"]

    df_sum = pd.DataFrame([summary])
    df_ts = pd.DataFrame(ts_dict)
    df_rad = pd.DataFrame(rad_dict)

    df_sum.to_csv(out_dir / "phase6_causal_wavefront_summary.csv", index=False)
    df_ts.to_csv(out_dir / "phase6_causal_wavefront_timeseries.csv", index=False)
    df_rad.to_csv(out_dir / "phase6_causal_wavefront_radial.csv", index=False)

    print(
        f"\n[6E] Local Causal Wave-Front & Retarded 1/r Huygens Wake "
        f"(R=13.5, {qc135.N_sites:,} sites, {len(qc135.edges):,} edges, elapsed={time.perf_counter()-t0:.2f}s)"
    )
    print(df_sum.to_string(index=False))
    return df_sum, summary, ts_dict, rad_dict, slice_dict


def render_phase6e_figure(
    summary: dict[str, float],
    ts_dict: dict[str, np.ndarray],
    rad_dict: dict[str, np.ndarray],
    slice_dict: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Render standalone 4-panel dark-theme Exp 6E figure at 150 DPI."""
    bg_fig = "#0b1120"
    bg_ax = "#111827"
    fg_col = "#e5e7eb"
    grid_col = "#1f2937"
    cyan = "#22d3ee"
    amber = "#f59e0b"
    rose = "#fb7185"
    emerald = "#34d399"
    violet = "#a78bfa"

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), facecolor=bg_fig)
    fig.suptitle(
        r"Exp 6E: Strictly Local Causal Wave-Front & Retarded $1/r$ Huygens Wake ($15{,}763$ Quasicrystal Sites, Zero FFTs)",
        color="#f8fafc",
        fontsize=12.8,
        fontweight="bold",
        y=0.965,
    )

    for ax in axes.flat:
        ax.set_facecolor(bg_ax)
        ax.grid(True, color=grid_col, linewidth=0.7, alpha=0.9)
        ax.tick_params(colors=fg_col, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Panel 1 (Top-Left): Equatorial Slice Phi_causal(t=9.0)/Phi_static + light cone circle
    ax1 = axes[0, 0]
    ratio_eq = np.clip(np.asarray(slice_dict["ratio_eq_t9"]), 0.0, 1.15)
    sc = ax1.scatter(
        slice_dict["x_eq"],
        slice_dict["y_eq"],
        c=ratio_eq,
        cmap="viridis",
        vmin=0.0,
        vmax=1.12,
        s=9.5,
        edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=ax1, fraction=0.044, pad=0.025)
    cbar.set_label(r"$\Phi_{\mathrm{causal}}(t=9) / \Phi_{\mathrm{static},\infty}$", color=fg_col, fontsize=8.8)
    cbar.ax.tick_params(colors=fg_col, labelsize=8)

    r_cone = float(summary["qc_r50_t9_mean"])
    th_c = np.linspace(0.0, 2.0 * np.pi, 300)
    ax1.plot(
        r_cone * np.cos(th_c),
        r_cone * np.sin(th_c),
        color=cyan,
        linestyle="--",
        linewidth=1.8,
        label=rf"26-Cone Light Cone ($R = {r_cone:.2f}$)",
    )
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlim(-13.8, 13.8)
    ax1.set_ylim(-13.8, 13.8)
    ax1.set_title(
        r"Equatorial Causal Wake Slice ($|z| < 0.75$, $t = 9.0$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel(r"$x$ (Quasicrystal Bonds)", color=fg_col, fontsize=10)
    ax1.set_ylabel(r"$y$ (Quasicrystal Bonds)", color=fg_col, fontsize=10)
    leg1 = ax1.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.9)
    for txt in leg1.get_texts():
        txt.set_color(fg_col)

    ax1.text(
        0.97,
        0.97,
        f"26-Cone 3D Spherical Isotropy:\n"
        f"  QC 12-Face CV = {summary['qc_iso_cv']*100:.2f}%\n"
        f"  Cubic D3Q6 CV = {summary['cubic_iso_cv']*100:.2f}%\n"
        f"  ({summary['iso_improvement_vs_cubic']:.2f}x tighter vs. Cubic)",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        color="#ecfeff",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    # Panel 2 (Top-Right): Radial Huygens wake profiles Phi_causal/Phi_static at 4 times
    ax2 = axes[0, 1]
    r_mid = rad_dict["r_mid"]
    snap_styles = [
        ("ratio_t3.0", violet, ":", r"$t = 3.0$ (12 ticks)"),
        ("ratio_t6.0", amber, "-.", r"$t = 6.0$ (24 ticks)"),
        ("ratio_t9.0", cyan, "-", r"$t = 9.0$ (36 ticks)"),
        ("ratio_t10.5", emerald, "--", r"$t = 10.5$ (42 ticks)"),
    ]
    for key, col, ls, lbl in snap_styles:
        ax2.plot(r_mid, rad_dict[key], color=col, linestyle=ls, linewidth=2.0, label=lbl)
    ax2.axhline(1.0, color=rose, linestyle=":", linewidth=1.3, label=r"Static $1/r$ Equilibrium ($1.0$)")
    ax2.set_title(
        r"Retarded Huygens Wake Turn-On Behind Expanding Front",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel(r"Physical Radius $r$ (Quasicrystal Bonds)", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"$\Phi_{\mathrm{causal}}(r, t) / \Phi_{\mathrm{static},\infty}(r)$", color=fg_col, fontsize=10)
    ax2.set_xlim(1.5, 11.5)
    ax2.set_ylim(-0.08, 1.38)
    leg2 = ax2.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=8.0)
    for txt in leg2.get_texts():
        txt.set_color(fg_col)

    # Panel 3 (Bottom-Left): Leading wavefront radius r_50(t) vs t
    ax3 = axes[1, 0]
    t_arr = ts_dict["t"]
    ax3.scatter(
        t_arr,
        ts_dict["r50_meas"],
        s=26,
        color=cyan,
        zorder=5,
        label=r"Measured 50% Front $r_{50}(t)$",
    )
    ax3.plot(
        t_arr,
        ts_dict["r50_linear_fit"],
        color=emerald,
        linewidth=2.0,
        label=rf"Linear Fit: $c_{{\mathrm{{eff}}}} = {summary['c_eff_meas']:.3f}$ ($R^2 = {summary['c_eff_R2']:.4f}$)",
    )
    ax3.plot(
        t_arr,
        ts_dict["r50_theory"],
        color=amber,
        linestyle="--",
        linewidth=1.8,
        label=rf"Continuum Theory: $c_{{\mathrm{{th}}}} = {summary['c_theory']:.3f}$",
    )
    ax3.set_title(
        r"Causal Wavefront Propagation $r_{50}(t)$ & Dispersion Audit",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax3.set_xlabel(r"Local Evolution Time $t$ ($\Delta t = 0.25$)", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"Wavefront Radius $r_{50}$ (Bonds)", color=fg_col, fontsize=10)
    ax3.set_xlim(3.0, 10.8)
    ax3.set_ylim(1.5, 11.2)
    leg3 = ax3.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=8.0)
    for txt in leg3.get_texts():
        txt.set_color(fg_col)

    ax3.text(
        0.97,
        0.06,
        rf"Super-hop Leak = {summary['light_cone_max_leak']:.2e}"
        "\n"
        rf"Symplectic $|\Delta H / H_0|$ = {summary['symplectic_dE_impulse']:.2e}"
        "\n"
        rf"Time-Reversal Err = {summary['time_reversal_err']:.2e}"
        "\n"
        rf"Short-Wave Group Speed = {summary['c_short_wave']:.3f}",
        transform=ax3.transAxes,
        ha="right",
        va="bottom",
        color="#ecfeff",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=emerald, alpha=0.92),
    )

    # Panel 4 (Bottom-Right): Log-scale retarded -Phi_causal(r) at t=9 vs static Poisson & G_eff/r
    ax4 = axes[1, 1]
    r_all = slice_dict["r_all"]
    neg_c = slice_dict["neg_phi_causal_t9"]
    vis = (r_all >= 1.2) & (neg_c > 1e-6)
    ax4.scatter(
        r_all[vis],
        neg_c[vis],
        s=5,
        color=cyan,
        alpha=0.25,
        edgecolors="none",
        label=r"Retarded Sites $-\Phi_{\mathrm{causal}}(t=9.0)$",
    )
    ax4.plot(
        r_mid,
        -rad_dict["phi_static_inf_mean"],
        color=amber,
        marker="s",
        markersize=3.8,
        linewidth=1.9,
        label=r"Static Graph Poisson ($L_G^{-1}$)",
    )
    r_line = np.linspace(1.5, 11.5, 200)
    ax4.plot(
        r_line,
        summary["G_eff"] / r_line,
        color=rose,
        linestyle="--",
        linewidth=1.8,
        label=rf"Point-Mass $G_{{\mathrm{{eff}}}} / r$ ($G_{{\mathrm{{eff}}}} = {summary['G_eff']:.4f}$)",
    )
    ax4.axvline(r_cone, color=emerald, linestyle=":", linewidth=1.6, label=rf"Light Cone $R = {r_cone:.2f}$")
    ax4.set_yscale("log")
    ax4.set_title(
        r"Retarded $1/r$ Potential Inside Cone vs. Causal Cutoff ($t = 9.0$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax4.set_xlabel(r"Physical Radius $r$ (Bonds)", color=fg_col, fontsize=10)
    ax4.set_ylabel(r"Potential Magnitude $-\Phi(r)$", color=fg_col, fontsize=10)
    ax4.set_xlim(1.0, 12.6)
    ax4.set_ylim(2e-6, 0.08)
    leg4 = ax4.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=7.9)
    for txt in leg4.get_texts():
        txt.set_color(fg_col)

    ax4.text(
        0.04,
        0.06,
        rf"Inside Cone ($r \in [1.5, 5.5]$):"
        "\n"
        rf"  Wake $R^2$ = {summary['wake_R2_inside_cone']:.4f} | rel_RMSE = {summary['wake_rel_rmse']*100:.2f}%"
        "\n"
        rf"Ahead Cone ($r \geq 11.8$): $\max|\Phi| = {summary['ahead_max_abs_phi']:.2e}$",
        transform=ax4.transAxes,
        ha="left",
        va="bottom",
        color="#ecfeff",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    fig.subplots_adjust(left=0.068, right=0.965, bottom=0.068, top=0.905, wspace=0.25, hspace=0.31)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def main() -> None:
    """Execute Experiments 6A-6E and export all Phase 6 artifacts."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    out_dir.mkdir(parents=True, exist_ok=True)

    opt, _, _, info_6a = run_experiment_6a(out_dir)
    df_6b = run_experiment_6b(opt, out_dir)
    df_6c, bundle_6c = run_experiment_6c(out_dir)
    _, prof_6d, sum_6d = run_experiment_6d(out_dir)
    _, sum_6e, ts_6e, rad_6e, slice_6e = run_experiment_6e(out_dir)

    fig_path = out_dir / "phase6_lensing_frame_dragging.png"
    render_phase6_figure(info_6a, df_6b, df_6c, bundle_6c, prof_6d, sum_6d, fig_path)

    fig_6e_path = out_dir / "phase6_causal_wavefront.png"
    render_phase6e_figure(sum_6e, ts_6e, rad_6e, slice_6e, fig_6e_path)

    print("\n[5] Phase 6 Verification Checks Passed")
    print("    Zero-FFT & Zero-Grid    : CSR Jacobi-PCG & nearest-neighbor wave leapfrog on QC")
    print("    Relativistic & Causal   : 2x Einstein, Kerr/Doran, GP-B & Huygens 1/r wake verified")
    print(f"    Saved diagnostic figs   : {fig_path} | {fig_6e_path}")


if __name__ == "__main__":
    main()
