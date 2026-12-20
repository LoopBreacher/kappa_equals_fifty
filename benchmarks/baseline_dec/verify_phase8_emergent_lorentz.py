r"""Phase 8 headless verification: emergent Special Relativity & LIV on 3D frustrated quasicrystal."""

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
from engines.quasicrystal_emergent_relativity import QuasicrystalEmergentRelativityEngine


def run_phase8_verification(
    out_dir: Path,
) -> tuple[
    dict[str, float],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, object],
    dict[str, object],
]:
    """Execute Sommerfeld static audit and Experiments 8A, 8B, and 8C."""
    print("=" * 78)
    print("PHASE 8 VERIFICATION: EMERGENT SPECIAL RELATIVITY & SUPER-PASSBAND LIV")
    print("=" * 78)
    t0 = time.perf_counter()

    qc = IcosahedralQuasicrystal6D3D(R_phys=16.5)
    assert qc.N_sites == 29075, f"Expected 29075 sites at R=16.5, got {qc.N_sites}"
    assert len(qc.edges) == 83328, f"Expected 83328 edges at R=16.5, got {len(qc.edges)}"

    eng = QuasicrystalEmergentRelativityEngine(qc, bdy_margin=1.1, dr_som=1.2, dt=0.25)
    print(
        f"[0] Calibrated 3D QC (R=16.5): N={eng.n_sites}, E={eng.n_edges}, "
        f"G_eff={eng.G_eff:.6f}, n_site={eng.n_site:.5f}, c_0={eng.c_0:.5f}"
    )

    # 1. Exact 1/r-preserving Sommerfeld static radiation audit
    som = eng.audit_sommerfeld_static(T_run=30.0)
    print(
        f"[1] Sommerfeld static (T=30.0): R2={som['r2_som']:.5f}, "
        f"med_ratio={som['med_ratio_som']:.5f}, bdy_med={som['bdy_med_ratio']:.5f}"
    )
    assert som["r2_som"] > 0.95, f"Sommerfeld R2 too low: {som['r2_som']:.5f}"
    assert 0.96 <= som["med_ratio_som"] <= 1.03, (
        f"Sommerfeld median ratio out of [0.96, 1.03]: {som['med_ratio_som']:.5f}"
    )

    # 2. Experiment 8A: Bell's dynamical Lorentz contraction
    cases_8a = [
        ("beta_0.00_x", 0.00, 0.0, [1.0, 0.0, 0.0], False),
        ("beta_0.30_x", 0.30, 0.0, [1.0, 0.0, 0.0], False),
        ("beta_0.50_x", 0.50, 0.0, [1.0, 0.0, 0.0], False),
        ("beta_0.65_x", 0.65, 0.0, [1.0, 0.0, 0.0], False),
        (
            "beta_0.65_37deg",
            0.65,
            37.0,
            [float(np.cos(np.radians(37.0))), float(np.sin(np.radians(37.0))), 0.0],
            False,
        ),
        ("beta_0.75_x", 0.75, 0.0, [1.0, 0.0, 0.0], True),
    ]

    rows_8a: list[dict[str, float | str]] = []
    aspects_x: dict[float, float] = {}
    aspect_37 = 0.0
    res_beta75: dict[str, object] = {}

    print("[2] Exp 8A Dynamical Heaviside Contraction:")
    for label, beta, tilt_deg, u_dir, need_slice in cases_8a:
        res = eng.run_bell_heaviside(beta=beta, u_dir=u_dir, sigma_src=0.95, r_ref=3.6, return_slice=need_slice)
        if tilt_deg == 0.0:
            aspects_x[beta] = float(res["aspect_meas"])
        else:
            aspect_37 = float(res["aspect_meas"])
        if need_slice:
            res_beta75 = res

        row = {
            "label": label,
            "beta": float(beta),
            "tilt_deg": float(tilt_deg),
            "contr_exact": float(res["contr_exact"]),
            "aspect_meas": float(res["aspect_meas"]),
            "aspect_err_pct": float(res["aspect_err_pct"]),
            "gamma_exact": float(res["gamma_exact"]),
            "gamma_meas": float(res["gamma_meas"]),
            "gamma_err_pct": float(res["gamma_err_pct"]),
            "ellipse_rmse_pct": float(res["ellipse_rmse_pct"]),
            "sommerfeld_r2": float(som["r2_som"]),
        }
        rows_8a.append(row)
        print(
            f"    {label:15s} | aspect={row['aspect_meas']:.4f} "
            f"(exact={row['contr_exact']:.4f}, err={row['aspect_err_pct']:+.2f}%) "
            f"| gamma={row['gamma_meas']:.4f} (err={row['gamma_err_pct']:+.2f}%) "
            f"| RMSE={row['ellipse_rmse_pct']:.2f}%"
        )

    assert aspects_x[0.00] > aspects_x[0.50] > aspects_x[0.65] > aspects_x[0.75], (
        f"Contraction not monotonic: {aspects_x}"
    )
    assert abs(aspects_x[0.00] - 1.0) < 0.015, f"Rest isotropy failed: {aspects_x[0.00]:.4f}"
    exact_65 = float(np.sqrt(1.0 - 0.65 * 0.65))
    exact_75 = float(np.sqrt(1.0 - 0.75 * 0.75))
    assert abs(aspects_x[0.65] / exact_65 - 1.0) < 0.08, f"0.65_x out of +/-8%: {aspects_x[0.65]:.4f}"
    assert abs(aspect_37 / exact_65 - 1.0) < 0.08, f"0.65_37deg out of +/-8%: {aspect_37:.4f}"
    assert abs(aspects_x[0.65] - aspect_37) / exact_65 < 0.04, (
        f"0.65_x vs 0.65_37deg spread exceeded 4%: {aspects_x[0.65]:.4f} vs {aspect_37:.4f}"
    )
    assert abs(aspects_x[0.75] / exact_75 - 1.0) < 0.10, f"0.75_x out of +/-10%: {aspects_x[0.75]:.4f}"

    df_8a = pd.DataFrame(rows_8a)
    df_contour = pd.DataFrame(
        {
            "theta_deg": np.asarray(res_beta75["theta_deg"], dtype=np.float64),
            "r_iso_qc": np.asarray(res_beta75["r_iso_qc"], dtype=np.float64),
            "r_heaviside_exact": np.asarray(res_beta75["r_heaviside_exact"], dtype=np.float64),
            "r_rest_circle": np.asarray(res_beta75["r_rest_circle"], dtype=np.float64),
        }
    )

    # 3. Experiment 8B: Moving 3D light-clock dilation & live Michelson-Morley null
    rows_8b = eng.audit_light_clock_and_mm(
        betas=(0.00, 0.30, 0.50, 0.65),
        heaviside_aspects=aspects_x,
        L_arm=4.8,
    )
    print(
        f"[3] Exp 8B Moving 3D Light-Clock & MM Null "
        f"(c_pulse={rows_8b[0]['c_pulse']:.5f}, t_delay={rows_8b[0]['t_delay']:.5f}):"
    )
    row_65: dict[str, float] | None = None
    for row in rows_8b:
        assert abs(row["u_omega_err_pct"]) < 8.0, (
            f"Light-clock rate error >= 8% at beta={row['beta']}: {row['u_omega_err_pct']:.2f}%"
        )
        if abs(row["beta"] - 0.65) < 1e-9:
            row_65 = row
        print(
            f"    beta={row['beta']:.2f} | T_perp={row['T_perp']:.3f}, T_u={row['T_par_uncontr']:.3f}, "
            f"T_c={row['T_par_contr']:.3f} | u_Omega={row['u_omega_meas']:.4f} "
            f"(ex={row['u_omega_exact']:.4f}, err={row['u_omega_err_pct']:+.2f}%) "
            f"| MM_u={row['mm_shift_uncontr_pct']:+.2f}% -> MM_c={row['mm_shift_contr_pct']:+.2f}%"
        )

    assert row_65 is not None
    red_65 = abs(row_65["mm_shift_uncontr_pct"]) / max(abs(row_65["mm_shift_contr_pct"]), 1e-9)
    assert row_65["mm_shift_uncontr_pct"] > 20.0, f"Uncontracted MM shift <= 20%: {row_65['mm_shift_uncontr_pct']:.2f}%"
    assert abs(row_65["mm_shift_contr_pct"]) < 7.0, f"|Contracted MM shift| >= 7%: {row_65['mm_shift_contr_pct']:.2f}%"
    assert red_65 >= 3.5, f"MM reduction factor < 3.5x at beta=0.65: {red_65:.2f}x"
    df_8b = pd.DataFrame(rows_8b)

    # 4. Experiment 8C: Super-passband Cherenkov/Mach shock cone
    mach_res = eng.run_superpassband_mach(mach=1.30, return_slice=True)
    assert float(mach_res["front_back_ratio"]) < 0.05, (
        f"Super-passband ahead/behind >= 0.05: {mach_res['front_back_ratio']:.5f}"
    )
    assert abs(float(mach_res["theta_mach_meas_deg"]) - float(mach_res["theta_mach_exact_deg"])) < 4.0, (
        f"Mach cone angle deviation >= 4 deg: {mach_res['theta_mach_meas_deg']:.2f} vs {mach_res['theta_mach_exact_deg']:.2f}"
    )
    print(
        f"[4] Exp 8C Super-Passband LIV (M=1.30): ahead/behind={mach_res['front_back_ratio']:.5f}, "
        f"theta_Mach={mach_res['theta_mach_meas_deg']:.2f} deg "
        f"(exact={mach_res['theta_mach_exact_deg']:.2f} deg), c_shock={mach_res['c_shock_eff']:.5f}"
    )

    df_8c = pd.DataFrame(
        [
            {
                "mach": float(mach_res["mach"]),
                "c_0": float(mach_res["c_0"]),
                "v_sup": float(mach_res["v_sup"]),
                "val_ahead": float(mach_res["val_ahead"]),
                "val_behind": float(mach_res["val_behind"]),
                "front_back_ratio": float(mach_res["front_back_ratio"]),
                "theta_mach_meas_deg": float(mach_res["theta_mach_meas_deg"]),
                "theta_mach_exact_deg": float(mach_res["theta_mach_exact_deg"]),
                "c_shock_eff": float(mach_res["c_shock_eff"]),
            }
        ]
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    df_8a.to_csv(out_dir / "phase8_heaviside_contraction_summary.csv", index=False)
    df_contour.to_csv(out_dir / "phase8_heaviside_contour_beta75.csv", index=False)
    df_8b.to_csv(out_dir / "phase8_light_clock_mm_summary.csv", index=False)
    df_8c.to_csv(out_dir / "phase8_mach_liv_summary.csv", index=False)
    print(f"    Exported 4 Phase 8 CSVs in {time.perf_counter() - t0:.2f}s")
    return som, df_8a, df_contour, df_8b, df_8c, res_beta75, mach_res


def render_phase8_figure(
    som: dict[str, float],
    df_8a: pd.DataFrame,
    df_contour: pd.DataFrame,
    df_8b: pd.DataFrame,
    df_8c: pd.DataFrame,
    res_beta75: dict[str, object],
    mach_res: dict[str, object],
    out_path: Path,
) -> None:
    """Render dark-theme 4-panel Phase 8 diagnostic figure."""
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
    pink = "#f472b6"
    orange = "#fb923c"

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.0), facecolor=bg_fig)
    for ax in axes.flat:
        ax.set_facecolor(bg_ax)
        ax.tick_params(colors=fg_col, labelsize=9.2)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(color=grid_col, linestyle="-", linewidth=0.65, alpha=0.55)

    fig.suptitle(
        r"Phase 8: Emergent Special Relativity & Super-Passband LIV on the 3D Frustrated Quasicrystal ($R_{\mathrm{phys}} = 16.5$)",
        color="#f8fafc",
        fontsize=13.6,
        fontweight="bold",
        y=0.968,
    )

    # --- Panel 1 (Top-Left): Beta = 0.75 Equatorial Slice & 360-deg Heaviside Ellipse ---
    ax1 = axes[0, 0]
    sx = np.asarray(res_beta75["slice_x"], dtype=np.float64)
    sy = np.asarray(res_beta75["slice_y"], dtype=np.float64)
    sphi = -np.asarray(res_beta75["slice_phi"], dtype=np.float64)
    m_sub = (np.abs(sx) <= 6.8) & (np.abs(sy) <= 6.8)
    tc1 = ax1.tripcolor(
        sx[m_sub],
        sy[m_sub],
        np.clip(sphi[m_sub], 0.004, 0.055),
        shading="gouraud",
        cmap="inferno",
        vmin=0.005,
        vmax=0.055,
    )
    cb1 = fig.colorbar(tc1, ax=ax1, fraction=0.044, pad=0.025)
    cb1.ax.tick_params(colors=fg_col, labelsize=8.4)
    cb1.set_label(r"Well Depth $-\Phi_{\mathrm{mid}}$", color=fg_col, fontsize=9.2)

    th_rad = np.radians(df_contour["theta_deg"].to_numpy())
    th_closed = np.append(th_rad, th_rad[0])
    r_qc_c = np.append(df_contour["r_iso_qc"].to_numpy(), df_contour["r_iso_qc"].to_numpy()[0])
    r_ex_c = np.append(df_contour["r_heaviside_exact"].to_numpy(), df_contour["r_heaviside_exact"].to_numpy()[0])
    r_rest_c = np.append(df_contour["r_rest_circle"].to_numpy(), df_contour["r_rest_circle"].to_numpy()[0])

    ax1.plot(
        r_rest_c * np.cos(th_closed),
        r_rest_c * np.sin(th_closed),
        color="#f8fafc",
        linestyle=":",
        linewidth=1.5,
        label=r"Rest Sphere ($r = 3.60$)",
    )
    ax1.plot(
        r_ex_c * np.cos(th_closed),
        r_ex_c * np.sin(th_closed),
        color=amber,
        linestyle="--",
        linewidth=2.1,
        label=r"Exact Heaviside ($\sqrt{1-\beta^2} = 0.661$)",
    )
    ax1.plot(
        r_qc_c * np.cos(th_closed),
        r_qc_c * np.sin(th_closed),
        color=cyan,
        linestyle="-",
        marker="o",
        markersize=3.2,
        linewidth=1.9,
        label=rf"3D QC Measured (aspect $= {float(res_beta75['aspect_meas']):.3f}$)",
    )
    ax1.annotate(
        "",
        xy=(1.95, 0.0),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", color="#0b1120", lw=2.3, mutation_scale=13),
        zorder=6,
    )
    ax1.text(
        1.1,
        0.55,
        r"$\mathbf{v} = 0.75\,c_0 \hat{x}$",
        color="#f8fafc",
        fontsize=8.6,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#0f172a", edgecolor="#334155", alpha=0.80),
        zorder=7,
    )
    ax1.set_xlim(-6.1, 6.1)
    ax1.set_ylim(-6.1, 6.1)
    ax1.set_aspect("equal")
    ax1.set_title(
        r"Exp 8A: Moving-Source Field Slice ($\beta = 0.75$, Uncontracted $\rho$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax1.set_xlabel(r"$x - x_c$ (Bonds)", color=fg_col, fontsize=10)
    ax1.set_ylabel(r"$y - y_c$ (Bonds)", color=fg_col, fontsize=10)
    leg1 = ax1.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.9, framealpha=0.92)
    for txt in leg1.get_texts():
        txt.set_color(fg_col)
    ax1.text(
        0.97,
        0.97,
        f"Sommerfeld R2 = {som['r2_som']:.4f}\n"
        f"Gamma_meas = {float(res_beta75['gamma_meas']):.3f} (exact 1.512)\n"
        f"360 deg RMSE = {float(res_beta75['ellipse_rmse_pct']):.2f}%",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        color="#f8fafc",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=cyan, alpha=0.90),
    )

    # --- Panel 2 (Top-Right): Emergent sqrt(1 - beta^2) Curve (8A + 8B) ---
    ax2 = axes[0, 1]
    b_curve = np.linspace(0.0, 0.84, 170)
    ax2.plot(
        b_curve,
        np.sqrt(1.0 - b_curve**2),
        color="#e2e8f0",
        linewidth=2.2,
        label=r"Exact SR Law $\sqrt{1 - \beta^2}$",
    )
    m_x = df_8a["tilt_deg"] == 0.0
    m_37 = df_8a["tilt_deg"] > 0.0
    ax2.plot(
        df_8a.loc[m_x, "beta"],
        df_8a.loc[m_x, "aspect_meas"],
        color=sky,
        linestyle="none",
        marker="o",
        markersize=8.0,
        markeredgecolor="#082f49",
        zorder=4,
        label=r"Exp 8A: $+x$ Field Contraction $R_\parallel / R_\perp$",
    )
    ax2.plot(
        df_8a.loc[m_37, "beta"],
        df_8a.loc[m_37, "aspect_meas"],
        color=pink,
        linestyle="none",
        marker="D",
        markersize=8.8,
        markeredgecolor="#fdf2f8",
        zorder=5,
        label=r"Exp 8A: Off-Axis $37^\circ$ Tilt ($\beta = 0.65$)",
    )
    ax2.plot(
        df_8b["beta"],
        df_8b["u_omega_meas"],
        color=emerald,
        linestyle="none",
        marker="^",
        markersize=8.8,
        markeredgecolor="#052e16",
        zorder=6,
        label=r"Exp 8B: Moving 3D Light-Clock Rate $u_\Omega$",
    )
    ax2.set_xlim(-0.03, 0.85)
    ax2.set_ylim(0.46, 1.07)
    ax2.set_title(
        r"Exp 8A–8B: Emergent Lorentz Factor $\sqrt{1 - \beta^2}$ (Zero Hardcoded $\gamma$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax2.set_xlabel(r"Velocity Fraction $\beta = v / c_0$", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"Contraction Ratio & Clock Rate ($\sqrt{1 - \beta^2}$)", color=fg_col, fontsize=10)
    leg2 = ax2.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", fontsize=8.3, framealpha=0.94)
    for txt in leg2.get_texts():
        txt.set_color(fg_col)

    asp65_x = float(df_8a.loc[df_8a["label"] == "beta_0.65_x", "aspect_meas"].iloc[0])
    asp65_37 = float(df_8a.loc[df_8a["label"] == "beta_0.65_37deg", "aspect_meas"].iloc[0])
    u65 = float(df_8b.loc[np.isclose(df_8b["beta"], 0.65), "u_omega_meas"].iloc[0])
    ax2.text(
        0.97,
        0.97,
        f"At beta = 0.65 (exact = 0.760):\n"
        f"+x contraction = {asp65_x:.3f}, 37 deg = {asp65_37:.3f}\n"
        f"3D clock rate u_Omega = {u65:.3f} (err {float(df_8b.loc[np.isclose(df_8b['beta'], 0.65), 'u_omega_err_pct'].iloc[0]):+.1f}%)",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        color="#f8fafc",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#0f172a", edgecolor=emerald, alpha=0.90),
    )

    # --- Panel 3 (Bottom-Left): Live Michelson-Morley Asymmetry vs. Null ---
    ax3 = axes[1, 0]
    b_mm = np.linspace(0.0, 0.68, 120)
    ax3.plot(
        b_mm,
        (1.0 / np.sqrt(1.0 - b_mm**2) - 1.0) * 100.0,
        color=orange,
        linestyle="--",
        linewidth=1.8,
        label=r"Rigid Continuum Theory $(\gamma - 1) \times 100\%$",
    )
    ax3.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=1.5, label=r"Exact Relativistic Null ($0\%$)")
    ax3.plot(
        df_8b["beta"],
        df_8b["mm_shift_uncontr_pct"],
        color=rose,
        linestyle="-",
        marker="s",
        markersize=7.2,
        linewidth=2.2,
        label=r"Uncontracted Arm ($L_\parallel = L_0$, Measured)",
    )
    ax3.plot(
        df_8b["beta"],
        df_8b["mm_shift_contr_pct"],
        color=teal,
        linestyle="-",
        marker="o",
        markersize=7.6,
        linewidth=2.3,
        label=r"Dynamically Contracted ($L_\parallel = L_0 R_\parallel / R_\perp$)",
    )
    mm_u65 = float(df_8b.loc[np.isclose(df_8b["beta"], 0.65), "mm_shift_uncontr_pct"].iloc[0])
    mm_c65 = float(df_8b.loc[np.isclose(df_8b["beta"], 0.65), "mm_shift_contr_pct"].iloc[0])
    red_65 = abs(mm_u65) / max(abs(mm_c65), 1e-9)
    ax3.annotate(
        f"{red_65:.1f}x Suppression\n({mm_u65:+.1f}% -> {mm_c65:+.1f}%)",
        xy=(0.646, mm_c65 + 0.5),
        xytext=(0.535, 6.5),
        color="#f8fafc",
        fontsize=8.3,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#0f172a", edgecolor=teal, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=teal, lw=1.6),
    )
    ax3.set_xlim(-0.03, 0.71)
    ax3.set_ylim(-9.5, 38.0)
    ax3.set_title(
        r"Exp 8B: Live Michelson–Morley Timing Asymmetry ($L_{\mathrm{arm}} = 4.8$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax3.set_xlabel(r"Apparatus Velocity $\beta = v / c_{\mathrm{pulse}}$", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"Round-Trip Timing Asymmetry $(T_\parallel / T_\perp - 1)\;[\%]$", color=fg_col, fontsize=10)
    leg3 = ax3.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=8.2, framealpha=0.94)
    for txt in leg3.get_texts():
        txt.set_color(fg_col)

    # --- Panel 4 (Bottom-Right): Super-Passband Mach 1.30 Cherenkov Shock Cone ---
    ax4 = axes[1, 1]
    mx = np.asarray(mach_res["slice_x"], dtype=np.float64)
    my = np.asarray(mach_res["slice_y"], dtype=np.float64)
    mphi = np.abs(np.asarray(mach_res["slice_phi"], dtype=np.float64))
    tc4 = ax4.tripcolor(
        mx,
        my,
        np.clip(mphi, 0.0, 0.045),
        shading="gouraud",
        cmap="magma",
        vmin=0.0,
        vmax=0.045,
    )
    cb4 = fig.colorbar(tc4, ax=ax4, fraction=0.044, pad=0.025)
    cb4.ax.tick_params(colors=fg_col, labelsize=8.4)
    cb4.set_label(r"Wake Magnitude $|\Phi|$", color=fg_col, fontsize=9.2)

    x_now = float(mach_res["x_now"])
    dxs = np.asarray(mach_res["dxs"], dtype=np.float64)
    ypk = np.asarray(mach_res["y_peaks"], dtype=np.float64)
    th_meas = float(mach_res["theta_mach_meas_deg"])
    th_exact = float(mach_res["theta_mach_exact_deg"])
    tan_m = float(np.tan(np.radians(th_meas)))
    tan_ex = float(np.tan(np.radians(th_exact)))
    dx_line = np.linspace(0.0, -9.5, 60)

    ax4.plot(
        x_now + dxs,
        ypk,
        color=cyan,
        linestyle="none",
        marker="o",
        markersize=6.2,
        markeredgecolor="#082f49",
        zorder=5,
        label=rf"Measured Mach Ridges ($\theta_M = {th_meas:.1f}^\circ$)",
    )
    ax4.plot(x_now + dxs, -ypk, color=cyan, linestyle="none", marker="o", markersize=6.2, markeredgecolor="#082f49", zorder=5)
    ax4.plot(x_now + dx_line, np.abs(dx_line) * tan_m, color=cyan, linestyle="-", linewidth=1.8)
    ax4.plot(x_now + dx_line, -np.abs(dx_line) * tan_m, color=cyan, linestyle="-", linewidth=1.8)

    ax4.plot(
        x_now + dx_line,
        np.abs(dx_line) * tan_ex,
        color=amber,
        linestyle="--",
        linewidth=1.9,
        label=rf"Exact Continuum Cone ($\arcsin(1/M) = {th_exact:.1f}^\circ$)",
    )
    ax4.plot(x_now + dx_line, -np.abs(dx_line) * tan_ex, color=amber, linestyle="--", linewidth=1.9)
    ax4.plot([x_now], [0.0], marker="*", markersize=11.0, color="#f8fafc", linestyle="none", zorder=6, label=r"Superluminal Source ($v = 1.30\,c_0$)")

    ax4.set_xlim(-11.5, 11.5)
    ax4.set_ylim(-10.5, 10.5)
    ax4.set_aspect("equal")
    ax4.set_title(
        r"Exp 8C: Super-Passband Mach Cone ($M = 1.30$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )
    ax4.set_xlabel(r"$x$ (Bonds)", color=fg_col, fontsize=10)
    ax4.set_ylabel(r"$y$ (Bonds)", color=fg_col, fontsize=10)
    leg4 = ax4.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.9, framealpha=0.92)
    for txt in leg4.get_texts():
        txt.set_color(fg_col)

    fb = float(df_8c["front_back_ratio"].iloc[0])
    c_sh = float(df_8c["c_shock_eff"].iloc[0])
    ax4.text(
        0.97,
        0.97,
        f"Quiet Ahead Cone:\n"
        f"ahead / behind = {fb:.4f} (< 0.05)\n"
        f"theta_Mach = {th_meas:.2f} deg (exact {th_exact:.2f} deg)\n"
        f"c_shock_eff = {c_sh:.4f}",
        transform=ax4.transAxes,
        ha="right",
        va="top",
        color="#f8fafc",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=amber, alpha=0.90),
    )

    fig.subplots_adjust(left=0.062, right=0.955, bottom=0.070, top=0.905, wspace=0.23, hspace=0.31)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def main() -> None:
    """Run full Phase 8 verification suite and export CSVs and diagnostic plot."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    som, df_8a, df_contour, df_8b, df_8c, res_beta75, mach_res = run_phase8_verification(out_dir)

    fig_path = out_dir / "phase8_emergent_lorentz.png"
    render_phase8_figure(som, df_8a, df_contour, df_8b, df_8c, res_beta75, mach_res, fig_path)

    print("\n[5] All Phase 8 Verification Checks Passed")
    print(f"    Saved diagnostic figure : {fig_path}")


if __name__ == "__main__":
    main()
