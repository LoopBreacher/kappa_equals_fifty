"""Generate clean, white-background, 300-DPI Okabe-Ito publication figures for Paper 3.

Reads ONLY the 17 audited CSV datasets in ``outputs/curved_gr_gw/``
(zero re-simulation, zero engine imports, zero FFT imports). Outputs five
4-panel figures into ``papers/curved_gr_gw_paper/figures/``.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
CSV_DIR = REPO_ROOT / "outputs" / "curved_gr_gw"
FIG_DIR = PAPER_DIR / "figures"

# Okabe-Ito colorblind-safe publication palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_SLATE = "#334155"
C_DARK = "#0f172a"
C_MUTED = "#475569"
C_GRID = "#e2e8f0"
C_BOX_BG = "#f8fafc"
C_BOX_ED = "#cbd5e1"

BOX_KW = dict(
    boxstyle="round,pad=0.30",
    facecolor=C_BOX_BG,
    edgecolor=C_BOX_ED,
    alpha=0.95,
    linewidth=0.75,
)


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
            "axes.edgecolor": C_SLATE,
            "axes.linewidth": 0.85,
            "axes.labelcolor": C_DARK,
            "axes.titlecolor": C_DARK,
            "xtick.color": C_DARK,
            "ytick.color": C_DARK,
            "text.color": C_DARK,
            "grid.color": C_GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "font.family": "DejaVu Sans",
            "font.size": 8.9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.1,
        }
    )


def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor("#ffffff")
    ax.set_title(title, fontweight="bold", pad=7.5, loc="left", fontsize=9.3)
    ax.set_xlabel(xlabel, labelpad=4.0)
    ax.set_ylabel(ylabel, labelpad=4.0)
    ax.grid(True, color=C_GRID, linestyle="--", linewidth=0.65, alpha=0.95)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color(C_SLATE)
        sp.set_linewidth(0.85)


def _leg(ax: plt.Axes, **kwargs: object) -> None:
    defaults: dict[str, object] = {
        "facecolor": "#ffffff",
        "edgecolor": C_BOX_ED,
        "framealpha": 0.94,
        "borderpad": 0.35,
        "labelspacing": 0.28,
        "handlelength": 1.7,
    }
    defaults.update(kwargs)
    ax.legend(**defaults)


def _save(fig: plt.Figure, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / name
    fig.savefig(out, dpi=300, facecolor="#ffffff", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"  [FIG] {out.relative_to(REPO_ROOT)} ({out.stat().st_size:,} bytes)")
    return out


def _get_val(df: pd.DataFrame, exp: str, metric: str) -> float:
    sub = df[(df["experiment"] == exp) & (df["metric"] == metric)]
    if len(sub) != 1:
        raise ValueError(f"Expected 1 row for ({exp}, {metric}), found {len(sub)}")
    return float(sub["value"].iloc[0])


# ---------------------------------------------------------------------------
# Figure 1: Full-GR Optics, Self-Gravitation & Kinematic Clocks (W1, GC1A, B1-B3)
# ---------------------------------------------------------------------------
def build_fig1() -> None:
    w1_sum = pd.read_csv(CSV_DIR / "full_gr_summary.csv")
    w1 = pd.read_csv(CSV_DIR / "exp_w1_ppn_shapiro_lensing.csv")
    gc1_sum = pd.read_csv(CSV_DIR / "gc1_weitzenbock_lensing_summary.csv")
    b_sum = pd.read_csv(CSV_DIR / "curved_optics_clocks_summary.csv")
    b1 = pd.read_csv(CSV_DIR / "exp_b1_l1_l2_time_dilation.csv")
    b23 = pd.read_csv(CSV_DIR / "exp_b2_b3_cell_gap_gravity.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.9))
    fig.subplots_adjust(left=0.070, right=0.935, top=0.935, bottom=0.075, wspace=0.30, hspace=0.31)

    # (a) Full-GR Shapiro Doubling & Wide-Aperture Lensing (W1A, GC1A)
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) Full-GR Shapiro Doubling & Wide-Aperture Lensing (W1A, GC1A)",
        r"Domain / regime ($b_{\mathrm{imp}} = 2.1$)",
        r"Ratio ($\gamma_{\mathrm{PPN}} = 1\,/\,\gamma_{\mathrm{PPN}} = 0$)",
    )
    exps = ["GC1A_R6p5_weak", "GC1A_R8p0_weak", "GC1A_R9p5_weak", "GC1A_R8p0_strong_diag"]
    xs = np.array([0.0, 1.0, 2.0, 3.25])
    th_rat = [_get_val(gc1_sum, e, "theta_ratio") for e in exps]
    dy_scr = [_get_val(gc1_sum, e, "dy_screen_ratio") for e in exps]
    dy_fix = [_get_val(gc1_sum, e, "dy_fixed_t_ratio") for e in exps]
    w = 0.24
    ax.axvline(2.62, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax.axhline(2.0, color=C_DARK, linestyle="--", linewidth=1.15, label=r"GR factor $2\times$")
    ax.bar(xs - w, th_rat, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.55, label=r"Deflection $\theta(1)/\theta(0)$")
    ax.bar(xs, dy_scr, width=w, color=C_GREEN, edgecolor=C_DARK, linewidth=0.55, label=r"Matched screen $\Delta y_{\mathrm{scr}}$")
    ax.bar(xs + w, dy_fix, width=w, color=C_AMBER, edgecolor=C_DARK, linewidth=0.55, label=r"Legacy fixed-$t$ $\Delta y$")
    lbl_bg = dict(facecolor="#ffffff", edgecolor="none", pad=0.45, alpha=0.88)
    for i in range(3):
        ax.text(xs[i] - w, th_rat[i] + 0.045, f"{th_rat[i]:.2f}", ha="center", va="bottom", fontsize=6.4, color=C_BLUE, fontweight="bold", bbox=lbl_bg)
        ax.text(xs[i], dy_scr[i] + 0.045, f"{dy_scr[i]:.2f}", ha="center", va="bottom", fontsize=6.4, color=C_GREEN, fontweight="bold", bbox=lbl_bg)
    ax.text(xs[3] - w, th_rat[3] + 0.045, f"{th_rat[3]:.2f}", ha="center", va="bottom", fontsize=6.4, color=C_BLUE, fontweight="bold", bbox=lbl_bg)
    ax.text(xs[3], dy_scr[3] + 0.045, f"{dy_scr[3]:.2f}", ha="center", va="bottom", fontsize=6.4, color=C_GREEN, fontweight="bold", bbox=lbl_bg)
    ax.text(3.25, 2.07, "Strong-field\ndiagnostic", ha="center", va="bottom", fontsize=6.2, color=C_MUTED, style="italic", bbox=lbl_bg)
    ax.set_xticks(xs)
    ax.set_xticklabels([r"$R=6.5$" + "\n" + r"($M=1$)", r"$R=8.0$" + "\n" + r"($M=1$)", r"$R=9.5$" + "\n" + r"($M=1$)", r"$R=8.0$" + "\n" + r"($M=4$)"], fontsize=7.6)
    ax.set_ylim(0.0, 3.68)
    ax.set_xlim(-0.52, 3.80)
    _leg(ax, loc="upper left", bbox_to_anchor=(0.01, 0.89), ncol=1, fontsize=6.5)

    # Inset: W1A Shapiro doubling linearity vs (1 + gamma) in open upper-right sky
    ax_in = ax.inset_axes([0.55, 0.72, 0.42, 0.23])
    w1a = w1[w1["subexp"] == "W1A_shapiro"].sort_values("gamma_ppn")
    xg = 1.0 + w1a["gamma_ppn"].to_numpy()
    yd = w1a["dt_shapiro"].to_numpy()
    sl, ic = np.polyfit(xg, yd, 1)
    xf = np.linspace(0.95, 2.05, 50)
    ax_in.set_facecolor(C_BOX_BG)
    ax_in.plot(xf, sl * xf + ic, color=C_VERM, linewidth=1.2)
    ax_in.scatter(xg, yd, color=C_BLUE, s=22, zorder=4, edgecolor="#ffffff", linewidth=0.4)
    ax_in.set_xlabel(r"$1+\gamma_{\mathrm{PPN}}$", fontsize=6.3, labelpad=1.0)
    ax_in.set_ylabel(r"$\Delta t_{\mathrm{Shap}}$", fontsize=6.3, labelpad=1.0)
    w1_rat = _get_val(w1_sum, "W1A_shapiro_doubling", "ratio_gamma1_over_gamma0")
    w1_r2 = _get_val(w1_sum, "W1A_shapiro_linearity", "R2_vs_1_plus_gamma")
    ax_in.set_title(rf"W1A: {w1_rat:.3f}$\times$, $R^2$={w1_r2:.4f}", fontsize=6.3, fontweight="bold", pad=2.0)
    ax_in.tick_params(labelsize=6.0)
    ax_in.grid(True, linestyle=":", linewidth=0.5, color=C_GRID)
    r2_dy_r8 = _get_val(gc1_sum, "GC1A_R8p0_weak", "r2_dy_screen")
    ax.text(
        0.02, 0.965,
        rf"$R=8.0$ $\Delta y_{{\mathrm{{scr}}}}$ $R^2={r2_dy_r8:.5f}$",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.7, bbox=BOX_KW,
    )

    # (b) Isotropic Constitutive vs. Fresnel Refractive Gravity (B2)
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) Constitutive vs. Fresnel Refractive Gravity (B2)",
        r"Constitutive coupling model",
        r"Smooth Shapiro delay $\Delta t$ (B2A)",
    )
    keys = ["decoupled", "scalar_bw_g0", "impedance_matched_gr_g1", "asymmetric_edge_tax"]
    lbls = ["Decoupled\n($Z=1$)", r"Scalar $\gamma=0$" + "\n($Z=1$)", r"Full GR $\gamma=1$" + "\n($Z=1$)", "Asym. Fresnel\n($Z=u^2$)"]
    b2a = b23[b23["exp"] == "B2A_gauss_kx08"].set_index("model_or_eta")
    b2b = b23[b23["exp"] == "B2B_sharp_step_kx08"].set_index("model_or_eta")
    delays = [float(b2a.loc[k, "t_or_delay"]) for k in keys]
    rscat = [100.0 * float(b2b.loc[k, "obs_tertiary"]) for k in keys]
    x4 = np.arange(4)
    w2 = 0.34
    bars1 = ax.bar(x4 - w2 / 2, delays, width=w2, color=C_BLUE, edgecolor=C_DARK, linewidth=0.55, label=r"B2A delay $\Delta t$ (smooth)")
    ax.set_ylabel(r"Smooth Shapiro delay $\Delta t$ (B2A)", color=C_BLUE)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.set_xticks(x4)
    ax.set_xticklabels(lbls, fontsize=7.5)
    ax.set_ylim(0.0, 2.95)
    ax2 = ax.twinx()
    bars2 = ax2.bar(x4 + w2 / 2, rscat, width=w2, color=C_VERM, edgecolor=C_DARK, linewidth=0.55, label=r"B2B $R_{\mathrm{scat}}(t=4)$ (%)")
    ax2.set_ylabel(r"Sharp-step reflection $R_{\mathrm{scat}}$ (%)", color=C_VERM)
    ax2.tick_params(axis="y", labelcolor=C_VERM)
    ax2.set_ylim(0.0, 2.55)
    ax2.spines["right"].set_color(C_VERM)
    ax2.spines["top"].set_color(C_SLATE)
    for b, v in zip(bars1, delays):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, color=C_BLUE, fontweight="bold")
    for b, v in zip(bars2, rscat):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}%", ha="center", va="bottom", fontsize=6.4, color=C_VERM, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", facecolor="#ffffff", edgecolor=C_BOX_ED, framealpha=0.94, fontsize=7.0)
    sh_rat = _get_val(b_sum, "B2A_shapiro_doubling", "ratio_gr_over_g0")
    mir_rat = _get_val(b_sum, "B2B_fresnel_mirror", "R_scat_asym_over_gr_t4")
    c_err = _get_val(b_sum, "B2_uniform_constit", "max_c_Z_rel_err")
    ax.text(
        0.025, 0.76,
        f"GR / $\\gamma=0$ delay: {sh_rat:.2f}$\\times$\n"
        f"Asym / GR $R_{{\\mathrm{{scat}}}}$: {mir_rat:.2f}$\\times$ ($t=4$)\n"
        f"Uniform $(c,Z)$ err: {c_err:.1e}",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.7, bbox=BOX_KW,
    )

    # (c) Electromagnetic Self-Gravitation: Geon Well & Birkhoff Analog (B3)
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) EM Self-Gravitation: Birkhoff Analog & Geon Well (B3)",
        r"Coordinate time $t$",
        r"Exterior potential $\Phi_{\mathrm{ext}}(r=3.2, t)$",
    )
    b3b0 = b23[(b23["exp"] == "B3B_birkhoff") & (b23["model_or_eta"] == "eta_0.0")].sort_values("t_or_delay")
    b3b1 = b23[(b23["exp"] == "B3B_birkhoff") & (b23["model_or_eta"] == "eta_1.0")].sort_values("t_or_delay")
    phi0 = float(b3b0["obs_primary"].iloc[0])
    ax.axhline(phi0, color=C_MUTED, linestyle=":", linewidth=1.25, label=r"Initial static $\Phi_{\mathrm{ext}}(0)$")
    ax.axvline(2.5, color="#94a3b8", linestyle="--", linewidth=1.0)
    ax.text(2.56, 0.088, r"$t_{\mathrm{conv}} = 2.5$", fontsize=6.7, color=C_MUTED, va="top")
    ax.plot(b3b0["t_or_delay"], b3b0["obs_primary"], color=C_VERM, linewidth=2.0, label=r"$\eta = 0$ (light uncoupled)")
    ax.plot(b3b1["t_or_delay"], b3b1["obs_primary"], color=C_BLUE, linewidth=2.0, label=r"$\eta = 1$ (light gravitates)")
    ax.set_xlim(0.0, 6.0)
    ax.set_ylim(-0.072, 0.098)
    _leg(ax, loc="lower left", fontsize=6.8)
    birk_rat = _get_val(b_sum, "B3B_birkhoff", "dPhi_ext_eta1_over_eta0_t35")
    rev_err = _get_val(b_sum, "B3_reversibility", "strang_40p40_rev_err_eta1")
    xfer_err = _get_val(b_sum, "B3B_birkhoff", "max_energy_transfer_err")
    ax.text(
        0.025, 0.96,
        f"$|\\Delta\\Phi_1 / \\Delta\\Phi_0|$ ($t=3.5$): {birk_rat:.3f}\n"
        f"Strang rev.: {rev_err:.2e}\n"
        f"Energy xfer err: {xfer_err:.2e}",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.5, bbox=BOX_KW,
    )
    b3a = b23[b23["exp"] == "B3A_kugelblitz"].set_index("model_or_eta")
    wz0 = float(b3a.loc["eta_0.0", "obs_secondary"])
    wz1 = float(b3a.loc["eta_1.0", "obs_secondary"])
    kug_rat = _get_val(b_sum, "B3A_kugelblitz", "wZ_eta1_over_eta0")
    ax_in = ax.inset_axes([0.10, 0.38, 0.30, 0.34])
    ax_in.set_facecolor(C_BOX_BG)
    ax_in.bar([0, 1], [wz0, wz1], color=[C_VERM, C_BLUE], width=0.55, edgecolor=C_DARK, linewidth=0.5)
    ax_in.set_xticks([0, 1])
    ax_in.set_xticklabels([r"$\eta=0$", r"$\eta=1$"], fontsize=6.9)
    ax_in.set_ylim(3.2, 4.35)
    ax_in.set_ylabel(r"$\omega_Z$", fontsize=6.6, labelpad=1.5)
    ax_in.set_title(rf"B3A Geon Well ({kug_rat:.3f}$\times$)", fontsize=6.5, fontweight="bold", pad=2.5)
    ax_in.tick_params(axis="y", labelsize=6.2)
    ax_in.grid(True, linestyle=":", axis="y", linewidth=0.5, color=C_GRID)
    ax_in.text(0, wz0 + 0.04, f"{wz0:.2f}", ha="center", va="bottom", fontsize=6.1)
    ax_in.text(1, wz1 + 0.04, f"{wz1:.2f}", ha="center", va="bottom", fontsize=6.1)

    # (d) Live 3D Waveguide Kinematic Time Dilation (B1)
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) Live 3D Waveguide Kinematic Time Dilation (B1)",
        r"Group velocity $\beta = v / c_{\mathrm{AKN}}$",
        r"Normalized clock rate ($\tau / \tau_0$)",
    )
    bf = np.linspace(0.0, 0.82, 120)
    ax.plot(bf, np.sqrt(1.0 - bf**2), color=C_DARK, linewidth=1.8, label=r"$L_2$ Pythagorean $\sqrt{1-\beta^2}$")
    ax.plot(bf, 1.0 - bf, color=C_MUTED, linestyle="--", linewidth=1.45, label=r"$L_1$ Linear $1 - |\beta|$")
    ax.plot(b1["beta"], b1["clk_ratio"], "o-", color=C_BLUE, linewidth=1.9, markersize=5.8, label=r"Live $\omega_{\mathrm{clk}}/\omega_{\mathrm{clk}}(0)$ (cons. $M_0$)")
    ax.plot(b1["beta"], b1["wZ_inv_ratio"], "s--", color=C_GREEN, linewidth=1.55, markersize=5.2, label=r"Live $\omega_Z(0)/\omega_Z(v)$ (ZB)")
    ax.plot(b1["beta_lumped_ref"], b1["clk_ratio_lumped_ref"], "^:", color=C_AMBER, linewidth=1.35, markersize=4.8, label=r"Lumped $D_0$ ref (UV rollover)")
    ax.set_xlim(-0.02, 0.82)
    ax.set_ylim(0.18, 1.06)
    _leg(ax, loc="lower left", fontsize=6.8)
    rmse_l2 = _get_val(b_sum, "B1_time_dilation_L2", "rmse_clk_vs_L2")
    r2_l2 = _get_val(b_sum, "B1_time_dilation_L2", "r2_clk_vs_L2")
    rmse_l1 = _get_val(b_sum, "B1_time_dilation_L1", "rmse_clk_vs_L1")
    rmse_wz = _get_val(b_sum, "B1_zb_dilation_L2", "rmse_wZ_vs_L2")
    ax.text(
        0.97, 0.96,
        f"Clock vs. $L_2$: RMSE={rmse_l2:.4f}, $R^2$={r2_l2:.3f}\n"
        f"ZB vs. $L_2$: RMSE={rmse_wz:.4f}\n"
        f"Clock vs. $L_1$: RMSE={rmse_l1:.3f} (falsified)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.7, bbox=BOX_KW,
    )

    _save(fig, "fig1_gr_optics_and_clocks.png")


# ---------------------------------------------------------------------------
# Figure 2: Curved-Space Weitzenbock FEEC Resolution & Topology (W2-W4, GC1B)
# ---------------------------------------------------------------------------
def build_fig2() -> None:
    gc1_sum = pd.read_csv(CSV_DIR / "gc1_weitzenbock_lensing_summary.csv")
    gc1b = pd.read_csv(CSV_DIR / "exp_gc1b_weitzenbock_m0_convergence.csv")
    w23 = pd.read_csv(CSV_DIR / "exp_w2_w3_weitzenbock_curvature.csv")
    w4 = pd.read_csv(CSV_DIR / "exp_w4_topological_zero_modes.csv")
    w_sum = pd.read_csv(CSV_DIR / "full_gr_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.9))
    fig.subplots_adjust(left=0.070, right=0.965, top=0.935, bottom=0.075, wspace=0.25, hspace=0.31)

    # (a) Flat-Space Divergence Patch Test (GC1B-1)
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) Flat-Space Divergence Patch Test (GC1B-1, $R=7.4$)",
        r"Lattice / $M_0$ mass matrix choice",
        r"Gaussian $E_{\mathrm{div}}$ relative error (%)",
    )
    akn_l = _get_val(gc1_sum, "GC1B1_AKN", "gauss_Ediv_lump_pct")
    akn_c = _get_val(gc1_sum, "GC1B1_AKN", "gauss_Ediv_cons_pct")
    cub_l = _get_val(gc1_sum, "GC1B1_CUB", "gauss_Ediv_lump_pct")
    cub_c = _get_val(gc1_sum, "GC1B1_CUB", "gauss_Ediv_cons_pct")
    cats = ["AKN\nLumped", "AKN\nConsistent", "Cubic\nLumped", "Cubic\nConsistent"]
    vals = [akn_l, akn_c, cub_l, cub_c]
    cols = [C_BLUE, C_VERM, C_SKY, C_GREEN]
    xb = np.arange(4)
    bars = ax.bar(xb, vals, width=0.58, color=cols, edgecolor=C_DARK, linewidth=0.6)
    ax.axhline(0.0, color=C_DARK, linewidth=0.9)
    for b, v in zip(bars, vals):
        va = "bottom" if v >= 0 else "top"
        dy = 2.4 if v >= 0 else -2.6
        ax.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:+.1f}%", ha="center", va=va, fontsize=7.6, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylim(-24.0, 122.0)
    chk_lin = _get_val(gc1_sum, "GC1B1_AKN", "lin_checkerboard_ratio")
    chk_gau = _get_val(gc1_sum, "GC1B1_AKN", "gauss_checkerboard_ratio")
    patch_a = _get_val(gc1_sum, "GC1B1_AKN", "m0_cons_patch_err")
    patch_c = _get_val(gc1_sum, "GC1B1_CUB", "m0_cons_patch_err")
    ax.text(
        0.97, 0.96,
        f"Linear $A=x\\,dx$ interior checkerboard:\n"
        f"AKN cons/lump std: {chk_lin:.2f}$\\times$ (Gauss: {chk_gau:.2f}$\\times$)\n"
        f"$M_0$ patch err: AKN {patch_a:.0e}, Cubic {patch_c:.1e}",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.8, bbox=BOX_KW,
    )

    # (b) Multi-Radius W2 Wavepacket Convergence (GC1B-2)
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) Multi-Radius Weitzenböck Wavepacket Slope (GC1B-2)",
        r"Inverse packet width squared $1 / \sigma^2$",
        r"Rayleigh slope $d(E_1 - E_0) / dK$",
    )
    wp = gc1b[gc1b["subexp"] == "GC1B2_wavepacket"].copy()
    akn_wp = wp[wp["lattice"] == "AKN"].sort_values("K_or_inv_sig2")
    cub_wp = wp[wp["lattice"] == "CUB"].sort_values("K_or_inv_sig2")
    ax.axhline(2.0, color=C_DARK, linestyle="--", linewidth=1.2, label=r"Exact Bochner–Weitzenböck $+2.00$")
    ax.plot(akn_wp["K_or_inv_sig2"], akn_wp["val_cons"], "o-", color=C_VERM, linewidth=1.9, markersize=6.0, label="AKN Consistent")
    ax.plot(akn_wp["K_or_inv_sig2"], akn_wp["val_lump"], "s-", color=C_BLUE, linewidth=1.9, markersize=5.8, label="AKN Lumped")
    ax.plot(cub_wp["K_or_inv_sig2"], cub_wp["val_cons"], "^--", color=C_GREEN, linewidth=1.65, markersize=5.8, label="Cubic Consistent")
    ax.plot(cub_wp["K_or_inv_sig2"], cub_wp["val_lump"], "D--", color=C_AMBER, linewidth=1.55, markersize=5.2, label="Cubic Lumped")
    for _, row in akn_wp.iterrows():
        ax.annotate(
            f"R={row['R_phys']:.1f}",
            (float(row["K_or_inv_sig2"]), float(row["val_cons"])),
            xytext=(0, 7), textcoords="offset points", ha="center", fontsize=6.4, color=C_VERM,
        )
    ax.set_xlim(0.11, 0.49)
    ax.set_ylim(1.72, 3.04)
    _leg(ax, loc="upper left", fontsize=6.9, ncol=2)
    ax.text(
        0.97, 0.06,
        f"AKN lump: {akn_wp['val_lump'].iloc[-1]:.2f}$\\to${akn_wp['val_lump'].iloc[0]:.2f} | cons: {akn_wp['val_cons'].iloc[-1]:.2f}$\\to${akn_wp['val_cons'].iloc[0]:.2f}\n"
        f"CUB lump: {cub_wp['val_lump'].iloc[-1]:.2f}$\\to${cub_wp['val_lump'].iloc[0]:.2f} | cons: {cub_wp['val_cons'].iloc[-1]:.2f}$\\to${cub_wp['val_cons'].iloc[0]:.2f}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4, bbox=BOX_KW,
    )

    # (c) Harmonic-Trapped Eigenmodes & Exact Hodge Split (GC1B-3)
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) Trapped Eigenmodes ($\omega_{\mathrm{trap}}=0.25$) & Hodge Split (GC1B-3)",
        r"Curvature $K$ ($S^3$: $K>0$, $H^3$: $K<0$)",
        r"Shift $\Delta E(K) - \Delta E(0)$",
    )
    tr = gc1b[(gc1b["subexp"] == "GC1B3_trapped") & (np.isclose(gc1b["param"], 0.25)) & (np.isclose(gc1b["R_phys"], 6.0))].copy()
    akn_tr = tr[tr["lattice"] == "AKN"].sort_values("K_or_inv_sig2")
    cub_tr = tr[tr["lattice"] == "CUB"].sort_values("K_or_inv_sig2")
    k_vals = akn_tr["K_or_inv_sig2"].to_numpy()
    a0_l = float(akn_tr.loc[np.isclose(akn_tr["K_or_inv_sig2"], 0.0), "val_lump"].iloc[0])
    a0_c = float(akn_tr.loc[np.isclose(akn_tr["K_or_inv_sig2"], 0.0), "val_cons"].iloc[0])
    c0_l = float(cub_tr.loc[np.isclose(cub_tr["K_or_inv_sig2"], 0.0), "val_lump"].iloc[0])
    c0_c = float(cub_tr.loc[np.isclose(cub_tr["K_or_inv_sig2"], 0.0), "val_cons"].iloc[0])
    ax.plot(k_vals, 2.0 * k_vals, color=C_DARK, linestyle="--", linewidth=1.25, label=r"Exact $+2K$ slope")
    ax.plot(k_vals, akn_tr["val_lump"] - a0_l, "o-", color=C_BLUE, linewidth=1.8, markersize=5.6, label="AKN Lumped")
    ax.plot(k_vals, akn_tr["val_cons"] - a0_c, "s:", color=C_VERM, linewidth=1.8, markersize=5.0, label="AKN Consistent")
    ax.plot(k_vals, cub_tr["val_lump"] - c0_l, "^-", color=C_GREEN, linewidth=1.45, markersize=4.8, label="Cubic Lumped")
    ax.plot(k_vals, cub_tr["val_cons"] - c0_c, "D:", color=C_PURPLE, linewidth=1.45, markersize=4.2, label="Cubic Consistent")
    _leg(ax, loc="upper left", fontsize=6.9)
    akn_gap = _get_val(gc1_sum, "GC1B3_trap_AKN_w25", "cons_vs_lump_pct")
    cub_gap = _get_val(gc1_sum, "GC1B3_trap_CUB_w25", "cons_vs_lump_pct")
    akn_r8_l = _get_val(gc1_sum, "GC1B3_trap_AKN_R8_w25", "slope_lump")
    akn_r8_c = _get_val(gc1_sum, "GC1B3_trap_AKN_R8_w25", "slope_cons")
    akn_r8_g = _get_val(gc1_sum, "GC1B3_trap_AKN_R8_w25", "cons_vs_lump_pct")
    cub_r8_l = _get_val(gc1_sum, "GC1B3_trap_CUB_R8_w25", "slope_lump")
    cub_r8_c = _get_val(gc1_sum, "GC1B3_trap_CUB_R8_w25", "slope_cons")
    cub_r8_g = _get_val(gc1_sum, "GC1B3_trap_CUB_R8_w25", "cons_vs_lump_pct")
    h_coex = _get_val(gc1_sum, "GC1B3_hodge_AKN", "coexact_m0_diff_max")
    h_long = _get_val(gc1_sum, "GC1B3_hodge_AKN", "long_iso_err_lump")
    ax.text(
        0.97, 0.05,
        f"$R=6$: AKN +{akn_gap:.2f}% | CUB +{cub_gap:.2f}%\n"
        f"$R=8$: AKN {akn_r8_l:.2f}/{akn_r8_c:.2f} (+{akn_r8_g:.2f}%)\n"
        f"$R=8$: CUB {cub_r8_l:.2f}/{cub_r8_c:.2f} (+{cub_r8_g:.2f}%)\n"
        f"$S^3$ Hodge: $\\Delta\\lambda_T$={h_coex:.1e}, $\\Delta\\lambda_L$={h_long:.1e}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.1, bbox=BOX_KW,
    )

    # (d) Vacuum Schwarzschild Tidal (W3) & Topological beta_2 = 1 Protection (W4)
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) Topological $\beta_2 = 1$ Protection (W4) & Tidal Inset (W3)",
        r"Metric background (carved $S^2\times I$ shell vs. ball)",
        r"Eigenvalue magnitude $|\lambda|$ (log scale)",
    )
    sh = w4[w4["topology"] == "shell"].reset_index(drop=True)
    bl = w4[w4["topology"] == "ball"].reset_index(drop=True)
    m_lbls = ["Flat", r"$H^3$" + "\n" + r"($K<0$)", r"$S^3$" + "\n" + r"($K>0$)", "Schw.\n$M=1.2$", "TT\nstrain", "Curved\n+TT"]
    # Keep exact 5 metrics in CSV (check order!)
    m_map = {
        "flat": "Flat",
        "H3_neg_K006": r"$H^3$",
        "S3_pos_K006": r"$S^3$",
        "schwarzschild_M12": "Schw.\n$M=1.2$",
        "tt_strain": "TT\nstrain",
        "combined_curved_strain": "Curved\n+TT",
    }
    x5 = np.arange(len(sh))
    sh_l0 = np.maximum(np.abs(sh["lam0"].to_numpy()), 1e-18)
    sh_l1 = sh["lam1"].to_numpy()
    bl_l0 = bl["lam0"].to_numpy()
    for xi, ylo, yhi in zip(x5, sh_l0, sh_l1):
        ax.plot([xi - 0.14, xi - 0.14], [ylo, yhi], color=C_GRID, linewidth=1.3, linestyle=":", zorder=1)
    ax.scatter(x5 - 0.14, sh_l0, s=78, marker="o", color=C_BLUE, edgecolor=C_DARK, linewidth=0.65, zorder=4, label=r"Shell $|\lambda_0|$ (harmonic)")
    ax.scatter(x5, sh_l1, s=76, marker="s", color=C_GREEN, edgecolor=C_DARK, linewidth=0.65, zorder=4, label=r"Shell $\lambda_1$ (gap)")
    ax.scatter(x5 + 0.14, bl_l0, s=82, marker="^", color=C_VERM, edgecolor=C_DARK, linewidth=0.65, zorder=4, label=r"Ball $\lambda_0$ (trivial)")
    ax.axhspan(1e-15, 1e-2, color="#f8fafc", alpha=0.55, zorder=0)
    ax.text(0.03, 1e-9, "15-decade\ntopological\nspectral gap", fontsize=6.8, color=C_MUTED, style="italic", va="center")
    ax.set_yscale("log")
    ax.set_xlim(-0.55, len(sh) - 0.45)
    ax.set_ylim(1e-19, 1e4)
    ax.set_xticks(x5)
    ax.set_xticklabels([m_map.get(str(m), str(m)) for m in sh["metric"]], fontsize=7.3)
    _leg(ax, loc="upper right", fontsize=6.6, ncol=1)
    max_l0 = _get_val(w_sum, "W4_shell_beta2_zero_mode", "max_lam0_across_5_metrics")
    min_l1 = _get_val(w_sum, "W4_shell_beta2_gap", "min_lam1_across_5_metrics")
    min_bl = _get_val(w_sum, "W4_ball_beta2_trivial", "min_lam0_across_5_metrics")
    ax.text(
        0.02, 0.97,
        f"Shell max $|\\lambda_0|$ = {max_l0:.2e}\n"
        f"Shell min $\\lambda_1$ = {min_l1:.3f} | Ball = {min_bl:.3f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.5, bbox=BOX_KW,
    )

    # Inset: W3 vacuum Schwarzschild (R_g = 0) tidal splitting inside the 13-decade empty gap
    w3 = w23[w23["exp"] == "W3_schw_tidal"].sort_values("param")
    ax_in = ax.inset_axes([0.39, 0.23, 0.56, 0.39])
    ax_in.set_facecolor("#ffffff")
    ax_in.plot(w3["param"], w3["cont_avg_ric"], color=C_DARK, linestyle="--", linewidth=1.2, label=r"$\langle\mathrm{Ric}^{(3)}\rangle$")
    ax_in.plot(w3["param"], w3["cont_avg_ric_conn"], color=C_GREEN, linestyle=":", linewidth=1.2, label=r"$\langle\mathrm{Ric}+\mathrm{conn}\rangle$")
    ax_in.plot(w3["param"], w3["dE_lumped"], "o-", color=C_PURPLE, markersize=3.8, linewidth=1.5, label="Discrete")
    ax_in.set_xlabel(r"Mass $M$", fontsize=6.4, labelpad=1.2)
    ax_in.set_ylabel(r"$\Delta E_{\mathrm{tidal}}$", fontsize=6.4, labelpad=1.2)
    de08 = _get_val(w_sum, "W3_schw_tidal_M08", "dE_tidal_M08")
    drf = _get_val(w_sum, "W3_live_kd_midpoint", "max_norm_drift")
    ax_in.set_title(rf"W3 ($\psi^4$): $\Delta E_{{0.8}}={de08:.4f}$, drift {drf:.1e}", fontsize=6.2, fontweight="bold", pad=2.5)
    ax_in.tick_params(labelsize=6.0)
    ax_in.grid(True, linestyle=":", linewidth=0.45, color=C_GRID)
    ax_in.legend(loc="upper left", fontsize=5.9, frameon=True, facecolor="#ffffff", edgecolor=C_BOX_ED)

    _save(fig, "fig2_weitzenbock_and_topology.png")


# ---------------------------------------------------------------------------
# Figure 3: Spin-2 Weber-Bar Resonance, LIGO Antenna & GW Bond Dissociation
# ---------------------------------------------------------------------------
def build_fig3() -> None:
    df = pd.read_csv(CSV_DIR / "exp_gw1_gw2_weber_resonance_and_dissociation.csv")
    sm = pd.read_csv(CSV_DIR / "gw_tidal_fission_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.9))
    fig.subplots_adjust(left=0.070, right=0.935, top=0.935, bottom=0.075, wspace=0.29, hspace=0.31)

    # (a) Microscopic Weber-Bar Resonance (GW1A)
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) Microscopic Weber-Bar Resonance (GW1A, $h_0=0.04$)",
        r"Drive frequency ratio $\omega_{\mathrm{GW}} / \omega_{\mathrm{vib}}$",
        r"Energy (code units, log scale)",
    )
    tp_gw1 = _get_val(sm, "GW1", "Tp_gw1")
    g1a = df[df["subexp"] == "GW1A_spectrum"]
    rows_a = []
    for rid, grp in g1a.groupby("run_id"):
        grp = grp.sort_values("t")
        post = grp[grp["t"] >= tp_gw1]
        rows_a.append(
            {
                "wr": float(grp["w_ratio"].iloc[0]),
                "W_gw": float(grp["W_gw"].iloc[-1]),
                "T_post": float(post["T_kin"].max() if not post.empty else grp["T_kin"].max()),
                "dd_max": float(np.max(grp["d_phys_unw"] - grp["d_phys_unw"].iloc[0])),
            }
        )
    da = pd.DataFrame(rows_a).sort_values("wr")
    ax.axvline(1.0, color="#94a3b8", linestyle=":", linewidth=1.1)
    ax.plot(da["wr"], np.maximum(da["W_gw"], 1e-8), "o-", color=C_BLUE, linewidth=1.9, markersize=5.8, label=r"Absorbed work $W_{\mathrm{GW}}$")
    ax.plot(da["wr"], np.maximum(da["T_post"], 1e-8), "s--", color=C_VERM, linewidth=1.8, markersize=5.4, label=r"Post-pulse recoil $T_{\mathrm{kin,post}}$")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 0.25)
    ax.set_xlim(0.38, 2.08)
    _leg(ax, loc="lower left", fontsize=6.9)
    r_red = _get_val(sm, "GW1A", "tkin_pk_over_045")
    r_blu = _get_val(sm, "GW1A", "tkin_pk_over_200")
    ax.annotate(
        r"Resonant peak ($1.00\,\omega_{\mathrm{vib}}$)" + "\n" + rf"red: {r_red:,.0f}$\times$ | blue: {r_blu:,.0f}$\times$",
        xy=(1.0, float(da.loc[np.isclose(da["wr"], 1.0), "W_gw"].iloc[0])),
        xytext=(1.06, 0.085), fontsize=6.5, fontweight="bold", color=C_DARK,
        arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.8),
        bbox=BOX_KW,
    )
    ax.annotate(
        r"Direct $e^-$ excitation" + "\n" + r"($2.00\,\omega_{\mathrm{vib}}$)",
        xy=(2.0, float(da.loc[np.isclose(da["wr"], 2.0), "W_gw"].iloc[0])),
        xytext=(1.43, 0.0020), fontsize=6.3, color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8),
    )

    # (b) Exact Spin-2 cos^2(2 theta) LIGO Antenna Pattern (GW1B)
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) Spin-2 $\cos^2(2\theta)$ LIGO Antenna Pattern (GW1B)",
        r"Polarization angle $\theta$ (deg)",
        r"Normalized response $X(\theta) / X(0^\circ)$",
    )
    # GW1A_w1.00 is reused as theta=0 deg in GW1B
    g1b = pd.concat([df[df["subexp"] == "GW1B_antenna"], df[df["run_id"] == "GW1A_w1.00"]], ignore_index=True)
    rows_b = []
    for rid, grp in g1b.groupby("run_id"):
        grp = grp.sort_values("t")
        post = grp[grp["t"] >= tp_gw1]
        rows_b.append(
            {
                "th": float(grp["theta_deg"].iloc[0]),
                "W_gw": float(grp["W_gw"].iloc[-1]),
                "T_post": float(post["T_kin"].max() if not post.empty else grp["T_kin"].max()),
            }
        )
    db = pd.DataFrame(rows_b).sort_values("th")
    w0_ref = float(db.loc[np.isclose(db["th"], 0.0), "W_gw"].iloc[0])
    t0_ref = float(db.loc[np.isclose(db["th"], 0.0), "T_post"].iloc[0])
    th_f = np.linspace(0.0, 90.0, 200)
    ax.plot(th_f, np.cos(2.0 * np.deg2rad(th_f)) ** 2, color=C_DARK, linewidth=1.6, linestyle="-", label=r"Exact spin-2 $\cos^2(2\theta)$")
    ax.scatter(db["th"], db["W_gw"] / w0_ref, color=C_BLUE, s=46, zorder=4, edgecolor="#ffffff", linewidth=0.5, label=r"$W_{\mathrm{GW}}(\theta) / W_{\mathrm{GW}}(0^\circ)$")
    ax.scatter(db["th"], db["T_post"] / t0_ref, color=C_VERM, marker="s", s=38, zorder=4, edgecolor="#ffffff", linewidth=0.5, label=r"$T_{\mathrm{kin,post}}(\theta) / T(0^\circ)$")
    ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_xlim(-3, 93)
    ax.set_ylim(-0.06, 1.12)
    _leg(ax, loc="upper center", fontsize=6.9)
    r2w = _get_val(sm, "GW1B", "cos2_2theta_R2_W")
    r2t = _get_val(sm, "GW1B", "cos2_2theta_R2_Tkin")
    ext = _get_val(sm, "GW1B", "extinction_0_over_45")
    ax.text(
        0.50, 0.45,
        f"$R^2(W_{{GW}})={r2w:.4f}$\n"
        f"$R^2(T_{{\\mathrm{{kin}}}})={r2t:.4f}$\n"
        f"$h_+(0^\\circ)/h_\\times(45^\\circ)={ext:,.0f}\\times$",
        transform=ax.transAxes, ha="center", va="center", fontsize=6.8, bbox=BOX_KW,
    )

    # (c) GW Dissociation Threshold & Morse Anharmonic Dephasing (GW2A)
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) Dissociation Threshold & Anharmonic Dephasing (GW2A)",
        r"Resonant strain amplitude $h_0$ ($\omega = 0.90\,\omega_{\mathrm{vib}}$)",
        r"Peak proper separation $d_{\mathrm{phys,max}}$ (unwrapped)",
    )
    g2a = df[df["subexp"] == "GW2A_threshold"]
    rows_c = []
    for rid, grp in g2a.groupby("run_id"):
        grp = grp.sort_values("t")
        rows_c.append(
            {
                "h0": float(grp["h0"].iloc[0]),
                "d_max": float(grp["d_phys_unw"].max()),
                "T_post": float(grp["T_kin"].iloc[-1]),
            }
        )
    dc = pd.DataFrame(rows_c).sort_values("h0")
    hcrit = _get_val(sm, "GW2A", "h_crit")
    ax.axvline(hcrit, color=C_MUTED, linestyle="--", linewidth=1.15, label=rf"$h_{{\mathrm{{crit}}}} = {hcrit:.3f}$")
    ax.axhline(3.6, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax.plot(dc["h0"], dc["d_max"], "o-", color=C_BLUE, linewidth=2.0, markersize=6.2, label=r"$d_{\mathrm{phys,max}}$")
    ax.set_ylabel(r"Peak proper separation $d_{\mathrm{phys,max}}$ (unwrapped)", color=C_BLUE)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.set_xlim(0.02, 0.32)
    ax.set_ylim(1.5, 14.8)
    ax_r = ax.twinx()
    ax_r.plot(dc["h0"], dc["T_post"], "s--", color=C_VERM, linewidth=1.65, markersize=5.4, label=r"$T_{\mathrm{kin,post}}$")
    ax_r.set_ylabel(r"Post-pulse recoil $T_{\mathrm{kin,post}}$", color=C_VERM)
    ax_r.tick_params(axis="y", labelcolor=C_VERM)
    ax_r.spines["right"].set_color(C_VERM)
    ax_r.set_ylim(-0.02, max(dc["T_post"]) * 1.28)
    d22 = float(dc.loc[np.isclose(dc["h0"], 0.22), "d_max"].iloc[0])
    d30 = float(dc.loc[np.isclose(dc["h0"], 0.30), "d_max"].iloc[0])
    ax.annotate(f"Fission\n({d22:.2f})", xy=(0.22, d22), xytext=(0.155, 13.0), fontsize=6.6, fontweight="bold", color=C_BLUE, arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8))
    ax.annotate(f"Morse\ndephasing\n({d30:.2f})", xy=(0.30, d30), xytext=(0.244, 6.2), fontsize=6.4, color=C_DARK, arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.8), bbox=BOX_KW)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", facecolor="#ffffff", edgecolor=C_BOX_ED, framealpha=0.94, fontsize=6.8)

    # (d) 3-Way Spin-2 Lockout Trajectories (GW2B)
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) 3-Way Spin-2 Lockout Trajectories (GW2B)",
        r"Coordinate time $t$",
        r"Proper geodesic separation $d_{\mathrm{phys}}(t)$ (unwrapped)",
    )
    # GW2A_h0.22 is reused as the resonant h+ trajectory in GW2B
    r_res = df[df["run_id"] == "GW2A_h0.22"].sort_values("t")
    r_blu = df[df["run_id"] == "GW2B_Blue_HighFlux"].sort_values("t")
    r_hx = df[df["run_id"] == "GW2B_Cross_Pol"].sort_values("t")
    ax.axhline(3.6, color="#94a3b8", linestyle=":", linewidth=1.0, label=r"Scission threshold ($3.6$)")
    ax.plot(r_res["t"], r_res["d_phys_unw"], color=C_BLUE, linewidth=2.05, label=r"Resonant $h_+$ ($0.90\,\omega_{\mathrm{vib}}, h_0=0.22$): FISSION")
    ax.plot(r_blu["t"], r_blu["d_phys_unw"], color=C_VERM, linewidth=1.75, linestyle="--", label=r"Blue $h_+$ ($2.40\,\omega_{\mathrm{vib}}, h_0=0.33, 16\times$ flux): BOUND")
    ax.plot(r_hx["t"], r_hx["d_phys_unw"], color=C_GREEN, linewidth=1.75, linestyle="-.", label=r"Resonant $h_\times$ ($45^\circ, h_0=0.22$): BOUND")
    ax.set_ylim(1.4, 14.3)
    _leg(ax, loc="upper left", fontsize=6.5)
    t_rb = _get_val(sm, "GW2B", "tkin_res_over_blue")
    t_rx = _get_val(sm, "GW2B", "tkin_res_over_hx")
    ax.text(
        0.03, 0.56,
        f"Resonant $h_+$ max: {r_res['d_phys_unw'].max():.2f}\n"
        f"Blue ($16\\times$ flux) max: {r_blu['d_phys_unw'].max():.2f} ({t_rb:.0f}$\\times$ less $T$)\n"
        f"Cross $h_\\times$ ($45^\\circ$) max: {r_hx['d_phys_unw'].max():.2f} ({t_rx:.0f}$\\times$ less $T$)",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5, bbox=BOX_KW,
    )

    _save(fig, "fig3_gw_weber_and_dissociation.png")


# ---------------------------------------------------------------------------
# Figure 4: Curved-Spacetime Metric-to-EM Transduction & Cavity Transition
# ---------------------------------------------------------------------------
def build_fig4() -> None:
    gw3 = pd.read_csv(CSV_DIR / "exp_gw3_graviton_to_photon_transduction.csv")
    gw_sm = pd.read_csv(CSV_DIR / "gw_tidal_fission_summary.csv")
    gc2b = pd.read_csv(CSV_DIR / "exp_gc2b_gw_em_regime_audit.csv")
    c2_sm = pd.read_csv(CSV_DIR / "tidal_qed_bridge_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.9))
    fig.subplots_adjust(left=0.070, right=0.965, top=0.935, bottom=0.075, wspace=0.25, hspace=0.31)

    # (a) Vibrational-Band Transduction & Parity/Polarization Selectivity (GW3)
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) Vibrational-Band EM Transduction (GW3, $kL=1.56$)",
        r"Coordinate time $t$",
        r"Electromagnetic energy $E_{\mathrm{EM}}(t)$ (log scale)",
    )
    pol = gw3[gw3["run_id"] == "GW3A_Polar_q1.50"].sort_values("t")
    sym = gw3[gw3["run_id"] == "GW3B_Sym_q1.50"].sort_values("t")
    hx = gw3[gw3["run_id"] == "GW3C_Polar_hx_q1.50"].sort_values("t")
    z0 = gw3[gw3["run_id"] == "GW3C_Polar_ZeroGW_q1.50"].sort_values("t")
    ax.plot(pol["t"], np.maximum(pol["E_em"], 1e-30), color=C_BLUE, linewidth=1.95, label=r"Polar $h_+$ ($q=1.50$)")
    ax.plot(sym["t"], np.maximum(sym["E_em"], 1e-30), color=C_VERM, linewidth=1.65, linestyle="--", label=r"Symmetric $h_+$ ($6.71\times$ lower)")
    ax.plot(hx["t"], np.maximum(hx["E_em"], 1e-30), color=C_GREEN, linewidth=1.65, linestyle="-.", label=r"Cross-pol $h_\times$ ($30.5\times$ lower)")
    ax.plot(z0["t"], np.maximum(z0["E_em"], 1e-30), color=C_MUTED, linewidth=1.2, linestyle=":", label=r"Zero-GW floor ($\sim 5\times 10^{-27}$)")
    ax.set_yscale("log")
    ax.set_ylim(1e-28, 3e-2)
    _leg(ax, loc="lower left", fontsize=6.5, bbox_to_anchor=(0.01, 0.14))
    g_err = _get_val(gw_sm, "GW3A", "q15_max_gauss_err")
    db_err = _get_val(gw_sm, "GW3A", "q15_max_div_B")
    led_err = _get_val(gw_sm, "GW3A", "q15_max_dE_ledger")
    ax.text(
        0.02, 0.96,
        f"Gauss: {g_err:.2e} | $|d_2 B|$: {db_err:.1e}\n"
        f"Ledger: {led_err:.2e}",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.4, bbox=BOX_KW,
    )
    # Inset: Larmor q^2 scaling
    ax_in = ax.inset_axes([0.55, 0.22, 0.41, 0.34])
    larm = gw3[gw3["subexp"] == "GW3A_larmor"].groupby("q_charge")["E_em"].max().reset_index()
    q2 = larm["q_charge"].to_numpy() ** 2
    ev = larm["E_em"].to_numpy() * 1e4
    sl, ic = np.polyfit(q2, ev, 1)
    q2f = np.linspace(0.0, 2.35, 50)
    ax_in.set_facecolor(C_BOX_BG)
    ax_in.plot(q2f, sl * q2f + ic, color=C_VERM, linewidth=1.2)
    ax_in.scatter(q2, ev, color=C_BLUE, s=22, zorder=4, edgecolor="#ffffff", linewidth=0.4)
    r2_l = _get_val(gw_sm, "GW3A", "larmor_q2_R2")
    ax_in.set_title(rf"Larmor $q^2$ ($R^2={r2_l:.4f}$)", fontsize=6.4, fontweight="bold", pad=2.2)
    ax_in.set_xlabel(r"$q^2$", fontsize=6.3, labelpad=1.0)
    ax_in.set_ylabel(r"$E_{\mathrm{EM,max}}$ ($\times 10^{-4}$)", fontsize=5.9, labelpad=1.0)
    ax_in.tick_params(labelsize=5.9)
    ax_in.grid(True, linestyle=":", linewidth=0.45, color=C_GRID)

    # (b) Live Magnetic Share Transition Across Frequency Bands (GC2B)
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) Magnetic Share $f_{\mathrm{mag}}(t)$ Across Drive Bands (GC2B)",
        r"Coordinate time $t$",
        r"Magnetic share $f_{\mathrm{mag}} = E_{\mathrm{mag}} / E_{\mathrm{EM}}$",
    )
    b1 = gc2b[gc2b["run_id"] == "GC2B_Band1_Vib_hp"].sort_values("t")
    b2 = gc2b[gc2b["run_id"] == "GC2B_Band2_Elec_hp"].sort_values("t")
    b3p = gc2b[gc2b["run_id"] == "GC2B_Band3_Cavity_hp"].sort_values("t")
    b3x = gc2b[gc2b["run_id"] == "GC2B_Band3_Cavity_hx"].sort_values("t")
    ax.axhline(0.50, color=C_DARK, linestyle="--", linewidth=1.15, label=r"50% equipartition")
    ax.plot(b1["t"], b1["f_mag"], color=C_AMBER, linewidth=1.45, alpha=0.9, label=r"Band 1: $\omega_{\mathrm{vp}}$ ($kL=1.56$)")
    ax.plot(b2["t"], b2["f_mag"], color=C_SKY, linewidth=1.45, alpha=0.9, label=r"Band 2: $\omega_0$ ($kL=2.37$)")
    ax.plot(b3p["t"], b3p["f_mag"], color=C_BLUE, linewidth=1.65, label=r"Band 3 $h_+$: $\omega_{\mathrm{PW}}$ ($kL=6.41$)")
    ax.plot(b3x["t"], b3x["f_mag"], color=C_VERM, linewidth=1.55, linestyle="-.", label=r"Band 3 $h_\times$: $\omega_{\mathrm{PW}}$ ($45^\circ$)")
    ax.set_ylim(-0.03, 1.18)
    _leg(ax, loc="upper right", fontsize=6.4, ncol=2)

    # (c) Log-Scale E_EM(t) Across Bands 1-3 (GC2B)
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) Log-Scale $E_{\mathrm{EM}}(t)$ Across Bands 1–3 (GC2B)",
        r"Coordinate time $t$",
        r"Electromagnetic energy $E_{\mathrm{EM}}(t)$ (log scale)",
    )
    ax.plot(b1["t"], np.maximum(b1["E_em"], 1e-12), color=C_AMBER, linewidth=1.55, label=r"Band 1 $h_+$ ($\omega_{\mathrm{vp}}$)")
    ax.plot(b2["t"], np.maximum(b2["E_em"], 1e-12), color=C_SKY, linewidth=1.55, label=r"Band 2 $h_+$ ($\omega_0$)")
    ax.plot(b3p["t"], np.maximum(b3p["E_em"], 1e-12), color=C_BLUE, linewidth=1.75, label=r"Band 3 $h_+$ ($\omega_{\mathrm{PW}}$)")
    ax.plot(b3x["t"], np.maximum(b3x["E_em"], 1e-12), color=C_VERM, linewidth=1.75, linestyle="--", label=r"Band 3 $h_\times$ ($\omega_{\mathrm{PW}}, 45^\circ$)")
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 2e-2)
    _leg(ax, loc="lower right", fontsize=6.8)
    ax.text(
        0.03, 0.96,
        "Above the electronic gap, direct TT\nmetric shear excites 12 degenerate\ntransverse torus cavity modes",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.6, bbox=BOX_KW,
    )

    # (d) Regime Summary vs. k L_box (GC2B)
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) Magnetic Share Across the $kL_{\mathrm{box}} = 2\pi$ Threshold (GC2B)",
        r"Drive band & polarization ($k L_{\mathrm{box}}$)",
        r"Magnetic share $f_{\mathrm{mag}}$ (%)",
    )
    b1_en = 100.0 * _get_val(c2_sm, "GC2B", "b1_vib_f_mag_energy")
    b1_ac = 100.0 * _get_val(c2_sm, "GC2B", "b1_vib_f_mag_active")
    b1_po = 100.0 * _get_val(c2_sm, "GC2B", "b1_vib_f_mag_post")
    b2_en = 100.0 * _get_val(c2_sm, "GC2B", "b2_elec_f_mag_energy")
    b2_ac = 100.0 * _get_val(c2_sm, "GC2B", "b2_elec_f_mag_active")
    b2_po = 100.0 * _get_val(c2_sm, "GC2B", "b2_elec_f_mag_post")
    b3p_en = 100.0 * _get_val(c2_sm, "GC2B", "b3_hp_f_mag_energy")
    b3p_ac = 100.0 * _get_val(c2_sm, "GC2B", "b3_hp_f_mag_active")
    b3p_po = 100.0 * _get_val(c2_sm, "GC2B", "b3_hp_f_mag_post")
    b3x_en = 100.0 * _get_val(c2_sm, "GC2B", "b3_hx_f_mag_energy")
    b3x_po = 100.0 * _get_val(c2_sm, "GC2B", "b3_hx_f_mag_post")
    b3x_ac = 100.0 * float(b3x["f_mag"][b3x["t"] >= 10.0].mean())

    xg = np.array([0.0, 1.0, 2.25, 3.25])
    wb = 0.24
    ax.axvline(1.62, color=C_DARK, linestyle=":", linewidth=1.25)
    ax.text(1.62, 57.5, r"$k L_{\mathrm{box}} = 2\pi$", ha="center", va="bottom", fontsize=6.6, color=C_DARK, bbox=dict(facecolor="#ffffff", edgecolor="none", pad=1.0))
    ax.axhline(50.0, color=C_MUTED, linestyle="--", linewidth=1.0)
    en_vals = [b1_en, b2_en, b3p_en, b3x_en]
    ac_vals = [b1_ac, b2_ac, b3p_ac, b3x_ac]
    po_vals = [b1_po, b2_po, b3p_po, b3x_po]
    ax.bar(xg - wb, en_vals, width=wb, color=C_BLUE, edgecolor=C_DARK, linewidth=0.5, label="Energy-weighted")
    ax.bar(xg, ac_vals, width=wb, color=C_SKY, edgecolor=C_DARK, linewidth=0.5, label="Active mean")
    ax.bar(xg + wb, po_vals, width=wb, color=C_VERM, edgecolor=C_DARK, linewidth=0.5, label="Post-pulse")
    for i, v in enumerate(en_vals):
        if i == 3:
            ax.text(xg[i] - wb, 46.2, f"{v:.1f}%", ha="center", va="top", fontsize=5.8, color="#ffffff", fontweight="bold")
        else:
            ax.text(xg[i] - wb, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=5.9, color=C_BLUE, fontweight="bold", bbox=dict(facecolor="#ffffff", edgecolor="none", pad=0.35, alpha=0.92))
    ax.set_xticks(xg)
    ax.set_xticklabels(["Band 1 $h_+$\n($kL=1.56$)", "Band 2 $h_+$\n($kL=2.37$)", "Band 3 $h_+$\n($kL=6.41$)", "Band 3 $h_\\times$\n($kL=6.41$)"], fontsize=7.4)
    ax.set_ylim(0.0, 68.0)
    _leg(ax, loc="upper left", fontsize=6.7)
    jump = _get_val(c2_sm, "GC2B", "band3_fmag_jump_over_b1")
    tk_r = _get_val(c2_sm, "GC2B", "band3_Tkin_hp_over_hx")
    em_r = _get_val(c2_sm, "GC2B", "band3_hplus_over_hcross")
    ax.text(
        0.02, 0.72,
        f"B3/B1 $f_{{\\mathrm{{mag}}}}$ jump: {jump:.2f}$\\times$\n"
        f"$T_{{\\mathrm{{kin}}}}(h_+/h_\\times) = {tk_r:.2f}\\times$\n"
        f"$E_{{\\mathrm{{EM}}}}(h_+/h_\\times) = {em_r:.2f}\\times$",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.6, bbox=BOX_KW,
    )

    _save(fig, "fig4_curved_gw_em_transduction.png")


# ---------------------------------------------------------------------------
# Figure 5: Zero-Coulomb Vacuum Weyl 4 -> 2 + 2 Tidal Fission & Live EM Flash
# ---------------------------------------------------------------------------
def build_fig5() -> None:
    gw4 = pd.read_csv(CSV_DIR / "exp_gw4_weyl_tidal_tetrahedral_fission.csv")
    gw_sm = pd.read_csv(CSV_DIR / "gw_tidal_fission_summary.csv")
    gc2a = pd.read_csv(CSV_DIR / "exp_gc2a_tidal_disruption_em.csv")
    c2_sm = pd.read_csv(CSV_DIR / "tidal_qed_bridge_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.9))
    fig.subplots_adjust(left=0.070, right=0.935, top=0.935, bottom=0.075, wspace=0.29, hspace=0.31)

    # (a) Static Vacuum Weyl Roche Barrier (GW4A)
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) Static Vacuum Weyl Roche Barrier (GW4A, $\alpha_C=0$)",
        r"Quadrupole elongation $s$",
        r"$V_{\mathrm{eff}}(s; M_{\mathrm{core}}\kappa) - V_{\mathrm{eff}}(0)$",
    )
    g4a = gw4[gw4["subexp"] == "GW4A_static"]
    pal = [C_DARK, C_SKY, C_GREEN, C_AMBER, C_VERM, C_PURPLE]
    mk_list = sorted(g4a["M_kappa"].unique().tolist())
    for col, mk in zip(pal, mk_list):
        sub = g4a[np.isclose(g4a["M_kappa"], mk)].sort_values("s_or_t")
        ax.plot(sub["s_or_t"], sub["V_eff_rel"], color=col, linewidth=1.75, label=rf"$M_{{\mathrm{{core}}}}\kappa={mk:.2f}$")
    ax.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=0.95)
    ax.set_xlim(0.0, 1.82)
    ax.set_ylim(-0.72, 0.30)
    _leg(ax, loc="lower left", ncol=2, fontsize=6.3)
    mk_4a = _get_val(gw_sm, "GW4A", "M_kappa_Roche")
    mk_22 = _get_val(c2_sm, "calib", "M_kappa_Roche_2A2B")
    qzz0 = _get_val(gw_sm, "startup", "Q_zz_0")
    ax.text(
        0.97, 0.96,
        f"$Q_{{zz}}(0) = -{qzz0:.2e}$\n"
        f"$M_{{\\mathrm{{core}}}}\\kappa_{{\\mathrm{{Roche}}}}$ (4A): {mk_4a:.3f}\n"
        f"$M_{{\\mathrm{{core}}}}\\kappa_{{\\mathrm{{Roche}}}}$ (2A+2B): {mk_22:.3f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.3, bbox=BOX_KW,
    )

    # (b) Live 4-Fermion 4 -> 2 + 2 Tidal Spaghettification (GW4B)
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) Live 4-Fermion $4\to 2+2$ Tidal Spaghettification (GW4B)",
        r"Coordinate time $t$",
        r"Pair / bond separation (code units)",
    )
    sub_r = gw4[gw4["subexp"] == "GW4B_SubRoche"].sort_values("s_or_t")
    near_r = gw4[gw4["subexp"] == "GW4B_NearRoche"].sort_values("s_or_t")
    sup_r = gw4[gw4["subexp"] == "GW4B_SuperRoche"].sort_values("s_or_t")
    ax.plot(sup_r["s_or_t"], sup_r["d_pair_unw"], color=C_BLUE, linewidth=2.05, label=r"Super-Roche ($1.40\,\kappa_R$) $d_{\mathrm{pair}}$")
    ax.plot(near_r["s_or_t"], near_r["d_pair_unw"], color=C_AMBER, linewidth=1.75, linestyle="--", label=r"Near-Roche ($0.95\,\kappa_R$) $d_{\mathrm{pair}}$")
    ax.plot(sub_r["s_or_t"], sub_r["d_pair_unw"], color=C_GREEN, linewidth=1.7, linestyle="-.", label=r"Sub-Roche ($0.55\,\kappa_R$) $d_{\mathrm{pair}}$")
    ax.plot(sup_r["s_or_t"], sup_r["d_01"], color=C_VERM, linewidth=1.35, linestyle=":", label=r"Intact daughter $d_{01}$")
    ax.plot(sup_r["s_or_t"], sup_r["d_23"], color=C_PURPLE, linewidth=1.35, linestyle=":", label=r"Intact daughter $d_{23}$")
    l_half = 0.5 * _get_val(gw_sm, "calib", "L_box")
    ax.axvline(16.32, color=C_SLATE, linestyle=":", linewidth=1.0, alpha=0.8)
    ax.axhline(l_half, color=C_MUTED, linestyle="--", linewidth=0.75, alpha=0.45)
    ax.text(16.12, 5.42, rf"$L_{{\mathrm{{box}}}}/2={l_half:.2f}$" + "\n" + r"($t_{\mathrm{half}}=16.32$)", ha="right", va="top", fontsize=5.8, color=C_SLATE, bbox=dict(facecolor="#ffffff", edgecolor="none", pad=0.35, alpha=0.9))
    ax.set_ylim(1.3, 5.75)
    _leg(ax, loc="upper left", fontsize=6.4)
    # Inset: (x, z) scission trajectories placed cleanly in empty middle-left sky
    ax_in = ax.inset_axes([0.10, 0.38, 0.36, 0.31])
    ax_in.set_facecolor(C_BOX_BG)
    d_cols = [C_BLUE, C_SKY, C_VERM, C_PURPLE]
    for idx in range(4):
        cx = sup_r[f"c{idx}x"].to_numpy()
        cz = sup_r[f"c{idx}z"].to_numpy()
        ax_in.plot(cx, cz, color=d_cols[idx], linewidth=1.4)
        ax_in.scatter([cx[0]], [cz[0]], color=d_cols[idx], s=14, marker="o", zorder=4)
        ax_in.scatter([cx[-1]], [cz[-1]], color=d_cols[idx], s=20, marker="s", edgecolor=C_DARK, linewidth=0.35, zorder=5)
    ax_in.set_title(r"Super-Roche $(x, z)$ scission", fontsize=6.2, fontweight="bold", pad=2.0)
    ax_in.set_xlabel(r"$x$", fontsize=6.0, labelpad=1.0)
    ax_in.set_ylabel(r"$z$", fontsize=6.0, labelpad=1.0)
    ax_in.tick_params(labelsize=5.7)
    ax_in.grid(True, linestyle=":", linewidth=0.45, color=C_GRID)
    d01_end = _get_val(gw_sm, "GW4B", "super_d01_end")
    d23_end = _get_val(gw_sm, "GW4B", "super_d23_end")
    dp_end = _get_val(gw_sm, "GW4B", "super_dp_end")
    ax.text(
        0.50, 0.96,
        rf"$d_{{\mathrm{{pair}}}}\to {dp_end:.2f}$" + "\n" + rf"$d_{{01}},d_{{23}}\to {d01_end:.2f},{d23_end:.2f}$",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.3, bbox=BOX_KW,
    )

    # (c) Live 4-Fermion Peierls U(1) Tidal Near-Field EM Transient (GC2A)
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) Live 4-Fermion Tidal Near-Field EM Transient (GC2A, $q=1.50$)",
        r"Coordinate time $t$",
        r"Electromagnetic energy $E_{\mathrm{EM}}(t)$ (log scale)",
    )
    sp = gc2a[gc2a["run_id"] == "GC2A_Polar_Super_q1.50"].sort_values("t")
    sy = gc2a[gc2a["run_id"] == "GC2A_Sym4A_Super_q1.50"].sort_values("t")
    sb = gc2a[gc2a["run_id"] == "GC2A_Polar_Sub_q1.50"].sort_values("t")
    zt = gc2a[gc2a["run_id"] == "GC2A_Polar_ZeroTidal_q1.50"].sort_values("t")
    ax.plot(sp["t"], np.maximum(sp["E_em"], 1e-6), color=C_BLUE, linewidth=1.95, label=r"Super-Roche polar $2A+2B$")
    ax.plot(sy["t"], np.maximum(sy["E_em"], 1e-6), color=C_VERM, linewidth=1.65, linestyle="--", label=r"Super-Roche sym. $4A$")
    ax.plot(sb["t"], np.maximum(sb["E_em"], 1e-6), color=C_GREEN, linewidth=1.65, linestyle="-.", label=r"Sub-Roche polar $2A+2B$")
    ax.plot(zt["t"], np.maximum(zt["E_em"], 1e-6), color=C_MUTED, linewidth=1.35, linestyle=":", label=r"Zero-tidal $2A+2B$ ($\kappa=0$)")
    ax.set_yscale("log")
    ax.set_ylim(8e-6, 1.4)
    _leg(ax, loc="lower right", fontsize=6.4)
    r_sub = _get_val(c2_sm, "GC2A", "super_over_sub_ratio")
    r_zer = _get_val(c2_sm, "GC2A", "super_over_zeroTidal_ratio")
    r_emg = _get_val(c2_sm, "GC2A", "polar_over_sym_Emag_ratio")
    r_dpn = _get_val(c2_sm, "GC2A", "polar_over_sym_dpz_net_ratio")
    ax.text(
        0.02, 0.96,
        f"Super/Sub: {r_sub:.1f}$\\times$ | Super/Zero: {r_zer:.1f}$\\times$\n"
        f"~96% static-$\\rho_0$ Coulomb quad.\n"
        f"$E_{{\\mathrm{{mag}}}}$: {r_emg:.2f}$\\times$ | net $|\\Delta p_z|$: {r_dpn:.2f}$\\times$",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.3, bbox=BOX_KW,
    )
    # Inset: Larmor q^2 scaling placed cleanly in empty lower-left corner
    ax_in = ax.inset_axes([0.18, 0.09, 0.35, 0.27])
    larm = gc2a[gc2a["subexp"] == "GC2A_larmor"].groupby("q_charge")["E_em"].max().reset_index()
    q2 = larm["q_charge"].to_numpy() ** 2
    ev = larm["E_em"].to_numpy()
    sl, ic = np.polyfit(q2, ev, 1)
    q2f = np.linspace(0.0, 2.35, 50)
    ax_in.set_facecolor("#ffffff")
    ax_in.plot(q2f, sl * q2f + ic, color=C_VERM, linewidth=1.2)
    ax_in.scatter(q2, ev, color=C_BLUE, s=22, zorder=4, edgecolor="#ffffff", linewidth=0.4)
    r2_l = _get_val(c2_sm, "GC2A", "larmor_q2_R2")
    ax_in.text(0.05, 0.92, rf"Larmor $q^2$" + "\n" + rf"$R^2={r2_l:.4f}$", transform=ax_in.transAxes, fontsize=6.0, fontweight="bold", va="top", ha="left")
    ax_in.set_ylim(-0.015, 0.245)
    ax_in.set_xlabel(r"$q^2$", fontsize=6.2, labelpad=1.0)
    ax_in.set_ylabel(r"$E_{\mathrm{EM,max}}$", fontsize=6.0, labelpad=1.0)
    ax_in.tick_params(labelsize=5.8)
    ax_in.grid(True, linestyle=":", linewidth=0.45, color=C_GRID)

    # (d) Closed 4-Fermion Tidal Work = Matter + EM Ledger & Accelerating Axial Dipole
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) Closed Tidal Work Ledger & Axial Dipole (GC2A)",
        r"Coordinate time $t$",
        r"Energy change / work (code units)",
    )
    etot = sp["T_kin"] + sp["V_core"] + sp["V_tidal"] + sp["E_kd"] + sp["E_em"]
    d_etot = etot - float(etot.iloc[0])
    ax.plot(sp["t"], sp["W_tidal"], color=C_DARK, linewidth=2.2, label=r"Tidal work $W_{\mathrm{tidal}}(t)$")
    ax.plot(sp["t"], d_etot, color=C_SKY, linewidth=1.7, linestyle="--", label=r"$\Delta(T_{\mathrm{kin}}+V+E_{\mathrm{KD}}+E_{\mathrm{EM}})$")
    ax.set_ylabel(r"Energy change / tidal work", color=C_DARK)
    ax_r = ax.twinx()
    ax_r.plot(sp["t"], sp["p_z"], color=C_VERM, linewidth=1.75, label=r"$p_z(t)$ polar $2A+2B$")
    ax_r.plot(sy["t"], sy["p_z"], color=C_GREEN, linewidth=1.55, linestyle="-.", label=r"$p_z(t)$ sym. $4A$")
    ax_r.set_ylabel(r"Axial electric dipole $p_z(t)$", color=C_VERM)
    ax_r.tick_params(axis="y", labelcolor=C_VERM)
    ax_r.spines["right"].set_color(C_VERM)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", facecolor="#ffffff", edgecolor=C_BOX_ED, framealpha=0.94, fontsize=6.4)
    l_err = _get_val(c2_sm, "GC2A", "super_q15_max_dE_ledger")
    o_err = _get_val(c2_sm, "GC2A", "super_q15_max_orth_err")
    g_err = _get_val(c2_sm, "GC2A", "super_q15_max_gauss_err")
    b_err = _get_val(c2_sm, "GC2A", "super_q15_max_div_B")
    dpz_p = _get_val(c2_sm, "GC2A", "super_q15_dpz_swing")
    dpz_s = _get_val(c2_sm, "GC2A", "sym_q15_dpz_swing")
    ax.text(
        0.58, 0.41,
        f"max $|\\Delta E_{{\\mathrm{{led}}}}|$ = {l_err:.2e}\n"
        f"Pauli orth: {o_err:.2e}\n"
        f"Gauss: {g_err:.2e} | $|d_2 B|$: {b_err:.2e}\n"
        f"$\\Delta p_z$: {dpz_p:.3f} ($2A+2B$) vs. {dpz_s:.3f} ($4A$)",
        transform=ax.transAxes, ha="center", va="center", fontsize=6.2, bbox=BOX_KW,
    )

    _save(fig, "fig5_weyl_tidal_fission_and_em.png")


def main() -> None:
    _apply_pub_style()
    print(f"Building Paper 3 publication figures from {CSV_DIR.relative_to(REPO_ROOT)} ...")
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    print("Done.")


if __name__ == "__main__":
    main()
