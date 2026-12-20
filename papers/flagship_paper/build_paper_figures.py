"""Generate clean, white-background, jargon-free 300-DPI publication figures for main.tex.

Reads ONLY the audited CSV datasets in ``outputs/whitney/`` (zero re-simulation,
zero engine imports, zero FFT imports). Outputs five 4-panel figures into
``papers/flagship_paper/figures/``.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
CSV_DIR = REPO_ROOT / "outputs" / "whitney"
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

BOX_KW = dict(boxstyle="round,pad=0.35", facecolor=C_BOX_BG, edgecolor=C_BOX_ED, alpha=0.95, linewidth=0.8)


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
            "font.size": 9.2,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 7.6,
        }
    )


def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor("#ffffff")
    ax.set_title(title, fontweight="bold", pad=8, loc="left", fontsize=9.8)
    ax.set_xlabel(xlabel, labelpad=5)
    ax.set_ylabel(ylabel, labelpad=5)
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
        "fontsize": 7.5,
        "borderpad": 0.4,
        "handlelength": 1.8,
    }
    defaults.update(kwargs)
    ax.legend(**defaults)


def _kerr_eq_params(r_kerr: float, a_kerr: float = 0.99) -> tuple[float, float]:
    g_pp = r_kerr ** 2 + a_kerr ** 2 + 2.0 * (a_kerr ** 2) / r_kerr
    v_flow = (2.0 * a_kerr / r_kerr) / math.sqrt(g_pp)
    alpha_adm = math.sqrt(1.0 - 2.0 / r_kerr + v_flow ** 2)
    return alpha_adm, v_flow


def _fermi_dirac(e_vals: np.ndarray, amp: float, temp: float) -> np.ndarray:
    x = np.clip(e_vals / max(temp, 1e-12), -50.0, 50.0)
    return amp / (np.exp(x) + 1.0)


def build_fig1() -> Path:
    """Fig 1: Hybrid-Whitney static unification and curved-lapse Dirac-sea Hawking benchmark."""
    p1 = pd.read_csv(CSV_DIR / "pillar1_whitney_summary.csv").set_index("mode")
    s1b = pd.read_csv(CSV_DIR / "pillar1b2_thick_bar_summary.csv").set_index("mode")
    sw = pd.read_csv(CSV_DIR / "pillar1b2_thick_bar_sweep.csv")
    rmp = pd.read_csv(CSV_DIR / "pillar1b2_thick_bar_ramps.csv")
    pin = pd.read_csv(CSV_DIR / "pillar1b_hawking_sweep.csv")
    pin = pin[(pin["bar_tag"] == "L24") & (pin["kappa_H"] >= 0.25)].copy()

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0), dpi=300)
    fig.subplots_adjust(left=0.068, right=0.975, top=0.945, bottom=0.075, wspace=0.22, hspace=0.31)

    # (a) Static Patch & Waveguide Speed Unification
    ax = axes[0, 0]
    _style_ax(
        ax,
        "(a) Static Patch & Waveguide Speed Unification",
        "Audited Metric (Diagonal vs. Hybrid-Whitney DEC)",
        "Error / Fractional Speed Split (log scale)",
    )
    cats = ["Ball 1-form\ncell patch", "Ball 2-form\ncell patch", "Constitutive\nspeed split", "EM–KD CW\nspeed split"]
    d_vals = np.array(
        [
            float(p1.loc["diag", "ball_cell_1f_max"]),
            float(p1.loc["diag", "ball_cell_2f_max"]),
            float(p1.loc["diag", "constitutive_split_pct"]) / 100.0,
            float(p1.loc["diag", "speed_split_cw_pct"]) / 100.0,
        ]
    )
    w_vals = np.array(
        [
            float(p1.loc["whitney", "ball_cell_1f_max"]),
            float(p1.loc["whitney", "ball_cell_2f_max"]),
            float(p1.loc["whitney", "constitutive_split_pct"]) / 100.0,
            float(p1.loc["whitney", "speed_split_cw_pct"]) / 100.0,
        ]
    )
    x = np.arange(len(cats))
    bw = 0.36
    ax.bar(x - bw / 2, d_vals, width=bw, color=C_AMBER, edgecolor=C_SLATE, linewidth=0.6, label="Diagonal DEC")
    ax.bar(x + bw / 2, w_vals, width=bw, color=C_BLUE, edgecolor=C_SLATE, linewidth=0.6, label="Hybrid-Whitney DEC")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 6e2)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.3)
    ratios = [
        f"{d_vals[0]/w_vals[0]:.1e}×",
        f"{d_vals[1]/w_vals[1]:.1e}×",
        f"{d_vals[2]/w_vals[2]:.1e}×",
        f"{d_vals[3]/w_vals[3]:.2f}×",
    ]
    for xi, dv, rtxt in zip(x, d_vals, ratios):
        ax.text(xi, dv * 2.1, rtxt, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_DARK)
    _leg(ax, loc="lower left", fontsize=7.8)
    ax.text(
        0.975,
        0.05,
        f"Whitney max cell err:\n"
        f"  1f: {w_vals[0]:.2e} | 2f: {w_vals[1]:.2e}\n"
        f"  constit.: {w_vals[2]*100:.2e}%",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        family="monospace",
        bbox=BOX_KW,
    )

    # (b) Dynamical Hawking Law on Single-Component Waveguide (r_perp = 2.40)
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) Dynamical Hawking Law ($r_\perp = 2.40$, 1 component)",
        r"Surface Gravity Parameter $\kappa_H$",
        r"Fitted Temperature $T_H$",
    )
    kg = np.linspace(0.20, 1.25, 200)
    ax.axvspan(0.25, 0.65, color="#e0f2fe", alpha=0.55, zorder=0, label="Passband [0.25, 0.65]")
    ax.plot(kg, kg / (2.0 * math.pi), ls="--", lw=1.6, color=C_SLATE, label=r"Continuum $\kappa_H / (2\pi)$")

    mode_meta = [
        ("diag", C_VERM, "Diagonal DEC"),
        ("whitney_lumped_m0", C_BLUE, "Hybrid-Whitney DEC"),
    ]
    for mode, col, lbl in mode_meta:
        sub = sw[(sw["mode"] == mode) & (sw["kappa_H"] <= 1.20)].sort_values("kappa_H")
        ax.plot(sub["kappa_H"], sub["T_free"], "-o", color=col, lw=2.0, ms=5.3, label=f"{lbl} ($T_{{\\mathrm{{free}}}}$)")
        ax.plot(sub["kappa_H"], sub["T_chiral"], ":s", color=col, lw=1.5, ms=4.3, alpha=0.92, label=f"{lbl} ($T_{{\\mathrm{{chiral}}}}$)")

    ax.set_xlim(0.20, 1.26)
    ax.set_ylim(0.0, 0.285)
    _leg(ax, loc="upper left", fontsize=7.0, ncol=1)
    ax.text(
        0.975,
        0.04,
        f"c_AKN: Diag={s1b.loc['diag','c_AKN']:.4f} | Hybrid={s1b.loc['whitney_lumped_m0','c_AKN']:.4f}\n"
        f"Chiral slope / (1/2π) on [0.25, 0.65]:\n"
        f"  Diag:   {s1b.loc['diag','pb_slope_chiral_ratio']:.4f} ({s1b.loc['diag','pb_slope_chiral_ratio']/s1b.loc['diag','c_AKN']:.4f}c, R²={s1b.loc['diag','pb_R2_chiral']:.4f})\n"
        f"  Hybrid: {s1b.loc['whitney_lumped_m0','pb_slope_chiral_ratio']:.4f} ({s1b.loc['whitney_lumped_m0','pb_slope_chiral_ratio']/s1b.loc['whitney_lumped_m0','c_AKN']:.4f}c, R²={s1b.loc['whitney_lumped_m0','pb_R2_chiral']:.4f})",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.1,
        family="monospace",
        bbox=BOX_KW,
    )

    # (c) Pinched vs Solid Waveguide Connectivity & UV Ceiling
    ax = axes[1, 0]
    _style_ax(
        ax,
        "(c) Connectivity Effect & UV Brillouin Roll-Off",
        r"Surface Gravity $\kappa_H$ (log scale)",
        r"Temperature Ratio $T_{\mathrm{fit}} / (\kappa_H / 2\pi)$",
    )
    ax.axvspan(2.2, 9.5, color="#fef3c7", alpha=0.55, zorder=0, label="UV Brillouin ceiling")
    ax.axhline(1.0, ls="--", lw=1.4, color=C_SLATE, label="Continuum target (1.0)")

    pin_map = [("diag", C_VERM, "Diagonal"), ("whitney", C_BLUE, "Whitney")]
    for pm, col, lbl in pin_map:
        subp = pin[pin["mode"] == pm].sort_values("kappa_H")
        ax.semilogx(
            subp["kappa_H"],
            subp["T_free_ratio"],
            "--^",
            color=col,
            lw=1.35,
            ms=4.3,
            alpha=0.55,
            label=f"{lbl} $r_\\perp=1.65$ (pinched)",
        )
    for mode, col, lbl in mode_meta:
        sub = sw[sw["mode"] == mode].sort_values("kappa_H")
        ax.semilogx(sub["kappa_H"], sub["T_free_ratio"], "-o", color=col, lw=2.0, ms=5.2, label=f"{lbl} $r_\\perp=2.40$ ($T_{{\\mathrm{{free}}}}$)")
        ax.semilogx(sub["kappa_H"], sub["T_chiral_ratio"], ":s", color=col, lw=1.4, ms=3.9, alpha=0.90)

    ax.set_xlim(0.22, 9.5)
    ax.set_ylim(0.0, 7.2)
    ax.set_xticks([0.25, 0.40, 0.65, 1.0, 2.0, 4.5, 8.0])
    ax.set_xticklabels(["0.25", "0.40", "0.65", "1.0", "2.0", "4.5", "8.0"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    _leg(ax, loc="upper right", fontsize=6.9, ncol=1)
    ax.text(
        0.975,
        0.48,
        f"UV ceiling (κ_H = 8.0):\n"
        f"  Diag:   T_max={s1b.loc['diag','uv_Tmax_k8']:.4f} ({s1b.loc['diag','uv_sat_spread_pct']:.2f}% spr.)\n"
        f"  Hybrid: T_max={s1b.loc['whitney_lumped_m0','uv_Tmax_k8']:.4f} ({s1b.loc['whitney_lumped_m0','uv_sat_spread_pct']:.2f}% spr.)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        family="monospace",
        bbox=BOX_KW,
    )

    # (d) Adiabatic Horizon Ramp Convergence (kappa_H = 0.40)
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) Adiabatic Horizon Ramp Convergence ($\kappa_H = 0.40$)",
        r"Adiabatic Horizon Ramp Time $\tau_c$",
        r"Temperature Ratio $T_{\mathrm{fit}} / T_{\mathrm{cont}}$",
    )
    ax.axhline(1.0, ls="--", lw=1.5, color=C_SLATE, label="Continuum target (1.0)")
    for mode, col, lbl in mode_meta:
        rm = rmp[rmp["mode"] == mode].sort_values("tau_c")
        ax.plot(rm["tau_c"], rm["T_free_ratio"], "-o", color=col, lw=2.1, ms=6.0, label=f"{lbl} ($T_{{\\mathrm{{free}}}}/T_c$)")
        ax.plot(rm["tau_c"], rm["T_chiral_ratio"], ":s", color=col, lw=1.6, ms=5.0, label=f"{lbl} ($T_{{\\mathrm{{chiral}}}}/T_c$)")

    ax.set_xlim(-0.8, 12.8)
    ax.set_ylim(0.55, 1.44)
    ax.set_xticks([0.0, 6.0, 12.0])
    _leg(ax, loc="upper right", fontsize=7.3)
    u_diag = float(rmp[rmp["mode"] == "diag"]["probe_unit_err"].max())
    u_hyb = float(rmp[rmp["mode"] == "whitney_lumped_m0"]["probe_unit_err"].max())
    ax.text(
        0.028,
        0.04,
        f"τ_c = 0 → 12:\n"
        f"  Diag chiral:   {s1b.loc['diag','ramp_tau0_Tchiral_ratio']:.3f} → {s1b.loc['diag','ramp_tau12_Tchiral_ratio']:.3f}\n"
        f"  Hybrid chiral: {s1b.loc['whitney_lumped_m0','ramp_tau0_Tchiral_ratio']:.3f} → {s1b.loc['whitney_lumped_m0','ramp_tau12_Tchiral_ratio']:.3f}\n"
        f"  Hybrid free:   {s1b.loc['whitney_lumped_m0','ramp_tau0_Tfree_ratio']:.3f} → {s1b.loc['whitney_lumped_m0','ramp_tau12_Tfree_ratio']:.3f}\n"
        f"  Max RK4 drift (Diag/Hybrid): {u_diag:.2e} / {u_hyb:.2e}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.1,
        family="monospace",
        bbox=BOX_KW,
    )

    out = FIG_DIR / "fig1_hawking_unification.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig2() -> Path:
    """Fig 2: Cell-wise BI gravity, live matter back-reaction, and 3D ADM Kerr clocks."""
    bi_df = pd.read_csv(CSV_DIR / "pillar2_bi_gravity_and_redshift.csv")
    sum_df = pd.read_csv(CSV_DIR / "pillar2_coupled_summary.csv").set_index("metric")
    ak_df = pd.read_csv(CSV_DIR / "pillar2_attraction_and_kerr_clocks.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0), dpi=300)
    fig.subplots_adjust(left=0.068, right=0.975, top=0.945, bottom=0.075, wspace=0.22, hspace=0.31)

    # (a) Cell-Wise Whitney Born-Infeld Saturation & Isotropy
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) Cell-Wise Whitney BI Saturation ($R = 6.5$)",
        r"Central Point Mass $M$ ($\kappa_G = 1.0$, $g_{\max} = 1.0$)",
        r"Peak Cell Field $\max_c \|\nabla\Phi\|_c / g_{\max}$",
    )
    b1 = bi_df[bi_df["section"] == "P2-1_BI_Sweep"].sort_values("param")
    masses = b1["param"].to_numpy()
    g_lin = b1["max_g_lin_or_u_psi"].to_numpy()
    g_edge = b1["max_g_v1_or_shapiro"].to_numpy()
    g_cell = b1["max_g_v2"].to_numpy()
    max_res = float(b1["rel_res"].max())

    ax.axhline(1.0, ls=":", lw=1.4, color=C_SLATE, label=r"3D Euclidean cap $g_{\max} = 1.0$")
    ax.plot(masses, g_lin, "--^", color=C_SKY, lw=1.8, ms=5.0, label=f"Linear Whitney Poisson (peak {g_lin[-1]:.2f})")
    ax.plot(masses, g_edge, "-.s", color=C_AMBER, lw=1.9, ms=5.0, label=f"Edge-Wise BI ({g_edge[-1]:.3f} > 1)")
    ax.plot(masses, g_cell, "-o", color=C_BLUE, lw=2.3, ms=5.8, label=f"Cell-Wise Whitney BI ({g_cell[-1]:.4f} < 1)")

    ax.annotate(
        f"Linear → {g_lin[-1]:.2f} at M = 50",
        xy=(11.0, 1.47),
        xytext=(16.5, 1.41),
        fontsize=7.6,
        color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1),
    )
    ax.set_xlim(-1.0, 52.0)
    ax.set_ylim(0.0, 1.62)
    _leg(ax, loc="lower right", bbox_to_anchor=(0.98, 0.30), fontsize=7.2)
    cv_cell = float(sum_df.loc["shell_cv_core_v2_pct", "value"])
    cv_edge = float(sum_df.loc["shell_cv_core_v2_pct", "reference"])
    ax.text(
        0.975,
        0.04,
        f"Newton–PCG max rel res: {max_res:.2e}\n"
        f"Core shell CV [0.95, 1.45]:\n"
        f"  Cell-Wise: {cv_cell:.4f}% | Edge-Wise: {cv_edge:.4f}%\n"
        f"  Isotropy gain: {cv_edge / cv_cell:.2f}× tighter",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        family="monospace",
        bbox=BOX_KW,
    )

    # (b) Self-Dug Gravitational Well, Redshift & Shapiro Delay
    ax = axes[0, 1]
    _style_ax(
        ax,
        "(b) Self-Dug Well, Redshift & Shapiro Delay",
        r"Back-Reaction Coupling $\kappa_G$ (flat start $\Phi=\Pi=0$)",
        "Relative Clock Rate / Lapse",
    )
    b2 = bi_df[bi_df["section"] == "P2-2B_Redshift"].sort_values("param")
    kgs = b2["param"].to_numpy()
    u_psi = b2["max_g_lin_or_u_psi"].to_numpy()
    om_rat = b2["cv_core_or_om_ratio"].to_numpy()
    u_min = b2["cv_out_or_u_min"].to_numpy()

    ax.plot(kgs, u_psi, "--^", color=C_SKY, lw=2.0, ms=5.6, label=r"Packet-averaged lapse $\langle u(\Phi)\rangle_\Psi$")
    ax.plot(kgs, om_rat, "-o", color=C_BLUE, lw=2.3, ms=5.9, label=r"Zitterbewegung clock $\omega_Z(\kappa_G)/\omega_Z(0)$")
    ax.plot(kgs, u_min, ":D", color=C_VERM, lw=1.8, ms=4.8, label=r"Deepest central lapse $u_{\min}$")

    ax.set_xlim(-0.06, 1.50)
    ax.set_ylim(0.40, 1.18)
    _leg(ax, loc="lower left", fontsize=7.2)
    rev_e = float(sum_df.loc["rev_err_40_40", "value"])
    dn_e = float(sum_df.loc["max_dNorm_40_40", "value"])
    gb_e = float(sum_df.loc["max_gauss_and_divB_drift", "value"])
    sh_dt = float(sum_df.loc["shapiro_delay_x025", "value"])
    sh_dx = float(sum_df.loc["shapiro_delay_x025", "reference"])
    ax.text(
        0.975,
        0.96,
        f"40+40 Strang–Midpoint invariants:\n"
        f"  rev={rev_e:.2e} | |dN|={dn_e:.2e}\n"
        f"  |d₂B|, Gauss ≤ {gb_e:.2e}\n"
        f"κ_G = 1.4 self-dug well:\n"
        f"  ω_Z/ω₀={om_rat[-1]:.4f} vs <u>={u_psi[-1]:.4f}\n"
        f"  Shapiro Δt=+{sh_dt:.3f} (lag {sh_dx:.4f})",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.9,
        family="monospace",
        bbox=BOX_KW,
    )

    # (c) Spontaneous Retarded Two-Packet Attraction
    ax = axes[1, 0]
    _style_ax(
        ax,
        "(c) Retarded Two-Packet Attraction (Flat Start)",
        r"Evolution Time $t$ ($\Phi(0)=\Pi(0)=0$, $x_\pm=\pm 2.2$)",
        r"Centroid Separation $d(t) = \langle x\rangle_R - \langle x\rangle_L$",
    )
    att = ak_df[ak_df["section"] == "P2-3_Attraction"].sort_values("x_or_t")
    ts = att["x_or_t"].to_numpy()
    d_free = att["val_a"].to_numpy()
    d_lin = att["val_b"].to_numpy()
    d_bi = att["val_c"].to_numpy()
    phi_mid = att["val_f"].to_numpy()
    dd6_lin = float(sum_df.loc["delta_d_t6_lin", "value"])
    dd6_bi = float(sum_df.loc["delta_d_t6_bi", "value"])
    max_g_bi = float(sum_df.loc["delta_d_t6_bi", "reference"])
    hits = np.flatnonzero(np.abs(phi_mid) >= 0.01)
    t_arr = float(ts[hits[0]]) if len(hits) else 0.0

    ax.plot(ts, d_free, "--", color=C_SLATE, lw=1.8, label=r"Free control ($\kappa_G = 0$)")
    ax.plot(ts, d_lin, "-.", color=C_AMBER, lw=2.0, label="Retarded linear gravity")
    ax.plot(ts, d_bi, "-", color=C_BLUE, lw=2.3, label=rf"Retarded BI gravity ($g_{{\max}}=0.35$, max={max_g_bi:.3f})")
    ax.axvline(6.0, color="#64748b", ls=":", lw=1.1)

    ax.set_xlim(0.0, 8.05)
    ax.set_ylim(4.12, 5.45)
    _leg(ax, loc="upper left", fontsize=7.2)
    ax.text(
        0.025,
        0.04,
        f"Midpoint |Φ|≥0.01: t={t_arr:.2f}\n"
        f"Δd(6.0): Lin={dd6_lin:+.4f} | BI={dd6_bi:+.4f}\n"
        f"BI cap: {max_g_bi:.4f} < 0.35",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.1,
        family="monospace",
        bbox=BOX_KW,
    )

    ins = ax.inset_axes([0.59, 0.11, 0.37, 0.31], facecolor="#ffffff")
    ins.plot(ts, phi_mid, color=C_BLUE, lw=1.7)
    ins.axvline(t_arr, color=C_VERM, ls=":", lw=1.1)
    ins.set_title(r"Midpoint $\Phi(0,t)$", fontsize=7.4, pad=2)
    ins.set_xlabel(r"$t$", fontsize=7.0, labelpad=1)
    ins.set_xlim(0.0, 6.4)
    ins.tick_params(labelsize=6.6)
    ins.grid(True, color=C_GRID, ls="--", lw=0.5)
    for sp in ins.spines.values():
        sp.set_color(C_SLATE)
        sp.set_linewidth(0.7)

    # (d) Live 3D ADM Shift-Vector Kerr Clocks
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) Live 3D ADM Kerr Clocks vs. Exact GR ($a = 0.99M$)",
        r"Equatorial Observer Velocity $v_{\mathrm{obs}}$",
        r"Proper Clock Rate $d\tau / dt$",
    )
    vg = np.linspace(-0.24, 0.72, 240)
    k3 = ak_df[ak_df["section"] == "P2-4_Kerr_r3.0M"]
    k2 = ak_df[ak_df["section"] == "P2-4_Kerr_r2.2M"]

    for r_k, sub_k, col, lbl_gr in (
        (3.0, k3, C_BLUE, "Exact Kerr GR ($r = 3.0M$)"),
        (2.2, k2, C_GREEN, "Exact Kerr GR ($r = 2.2M$, near-ergo)"),
    ):
        alp_k, vf_k = _kerr_eq_params(r_k, 0.99)
        ax.plot(vg, np.sqrt(np.maximum(alp_k ** 2 - (vg - vf_k) ** 2, 0.0)), "-", color=col, lw=1.9, label=lbl_gr)
        ax.scatter(sub_k["x_or_t"], sub_k["val_a"], color=col, edgecolors="#ffffff", linewidths=0.7, s=56, zorder=5, label=f"Live 3D ADM ($r = {r_k:.1f}M$)")
        ax.axvline(vf_k, color=col, ls="--", lw=0.9, alpha=0.45)
        if abs(r_k - 3.0) < 1e-9:
            noshift_sc = np.sqrt(np.maximum(1.0 - 2.0 / r_k - vg ** 2, 0.0))
            ax.plot(vg, noshift_sc, ":", color=C_VERM, lw=1.8, label="No-Shift Scalar Foil ($r = 3.0M$)")

    ax.set_xlim(-0.24, 0.72)
    ax.set_ylim(-0.02, 0.75)
    _leg(ax, loc="upper right", fontsize=6.7)
    r3_z = k3[k3["label"] == "ZAMO"].iloc[0]
    r3_p = k3[k3["label"] == "Prograde"].iloc[0]
    r3_s = k3[k3["label"] == "Static"].iloc[0]
    r2_z = k2[k2["label"] == "ZAMO"].iloc[0]
    r2_s = k2[k2["label"] == "Static"].iloc[0]
    c0_adm = float(sum_df.loc["flat_c0_speed", "value"])
    ax.text(
        0.025,
        0.04,
        f"Flat c₀ = {c0_adm:.5f}\n"
        f"r = 3.0M: ZAMO {r3_z['val_a']:.4f} ({r3_z['err_pct']:.2f}% err)\n"
        f"  Prograde {r3_p['val_a']:.4f} ({r3_p['err_pct']:.2f}%) | Static {r3_s['val_a']:.4f}\n"
        f"r = 2.2M (near-ergo):\n"
        f"  ZAMO {r2_z['val_a']:.4f} ({r2_z['val_a']/r2_s['val_a']:.2f}× Static {r2_s['val_a']:.4f})",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.8,
        family="monospace",
        bbox=BOX_KW,
    )

    out = FIG_DIR / "fig2_coupled_gravity_kerr.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig3() -> Path:
    """Fig 3: Pure-3D Riemannian strain optics, orbiting quadrupole waves, and BI collapse Hawking."""
    el = pd.read_csv(CSV_DIR / "pillar6_elastic_and_ligo_optics.csv")
    ch = pd.read_csv(CSV_DIR / "pillar6_dynamical_collapse_hawking.csv")
    sm = pd.read_csv(CSV_DIR / "pillar6_strain_collapse_summary.csv").set_index("metric")

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0), dpi=300)
    fig.subplots_adjust(left=0.068, right=0.975, top=0.945, bottom=0.075, wspace=0.22, hspace=0.31)

    # (a) Born-Huang Rank-4 Shear Speeds
    ax = axes[0, 0]
    _style_ax(
        ax,
        "(a) Rank-4 Born–Huang Shear Speeds",
        "Crystal Propagation Direction",
        r"Transverse Acoustic Speed $c_T$ (affine units)",
    )
    ed = el[el["experiment"] == "P6-1B_elastic"]
    dirs = ["(1,0,0)", "(1,1,0)", "(1,1,1)", "(0,1,phi)"]
    xd = np.arange(len(dirs), dtype=np.float64)

    def _spd(lat: str, col: str) -> list[float]:
        lut = {r["param"]: float(r[col]) for _, r in ed[ed["label"] == lat].iterrows()}
        return [lut[d] for d in dirs]

    akn_t1 = _spd("AKN_3/2", "val1")
    cub_t1 = _spd("Cubic_NN+NNN", "val1")
    cub_t2 = _spd("Cubic_NN+NNN", "val2")
    ax.fill_between(xd, cub_t1, cub_t2, color=C_AMBER, alpha=0.20, label="Cubic shear split (18.35% at 110)")
    ax.plot(xd, cub_t2, "--s", color=C_AMBER, lw=2.0, ms=5.3, label="Cubic NN+NNN $c_{T2}$ ($A = 0.667$)")
    ax.plot(xd, cub_t1, ":D", color=C_VERM, lw=2.0, ms=5.0, label="Cubic NN+NNN $c_{T1}$ ($A = 0.667$)")
    ax.plot(xd, akn_t1, "-o", color=C_BLUE, lw=2.4, ms=6.0, label="AKN 2/1 & 3/2 $c_{T1}=c_{T2}$ ($A = 1.000$)")
    ax.set_xticks(xd)
    ax.set_xticklabels(["(1,0,0)", "(1,1,0)", "(1,1,1)", "(0,1,φ)"])
    ax.set_xlim(-0.32, 3.32)
    ax.set_ylim(0.35, 1.13)
    _leg(ax, loc="upper left", fontsize=7.2)
    ax.text(
        0.975,
        0.04,
        f"Riemannian Whitney patch (3 strains):\n"
        f"  |det g − 1| ≤ {sm.loc['max_det_g_err','value']:.2e}\n"
        f"  1f ≤ {sm.loc['max_e1_rel_err','value']:.2e} | 2f ≤ {sm.loc['max_e2_rel_err','value']:.2e}\n"
        f"Unbraced z=6 floppy modes: {int(sm.loc['akn21_floppy_kb0','value'])}\n"
        f"Braced AKN 2/1 (k_b=0.50): A_rel = {sm.loc['akn21_A_rel_kb050','value']:.4f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.9,
        family="monospace",
        bbox=BOX_KW,
    )

    # (b) Live 4-Arm LIGO Quadrupole Optics
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) 4-Arm LIGO Quadrupole Optics ($L = 4.5, h = 0.20$)",
        r"Arm Azimuth $\theta$ (degrees in $xy$ plane)",
        r"Relative Delay $\Delta t(\theta) / T_{0,\mathrm{eff}}$",
    )
    th = np.linspace(-5.0, 145.0, 200)
    rad = np.radians(th)
    gp00, gp11 = math.exp(0.20), math.exp(-0.20)
    gx_d, gx_o = math.cosh(0.20), math.sinh(0.20)
    gr_p = np.sqrt(np.cos(rad) ** 2 * gp00 + np.sin(rad) ** 2 * gp11) - 1.0
    gr_x = np.sqrt(np.cos(rad) ** 2 * gx_d + np.sin(rad) ** 2 * gx_d + 2.0 * np.cos(rad) * np.sin(rad) * gx_o) - 1.0
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.plot(th, gr_p, "--", color=C_BLUE, lw=1.6, label="Exact GR (+), $h=0.20$")
    ax.plot(th, gr_x, "--", color=C_VERM, lw=1.6, label="Exact GR (×), $h=0.20$")

    lg = el[el["experiment"] == "P6-2_ligo"].copy()
    lg["theta"] = lg["param"].astype(float)
    for ml, col, mk, leg in (
        ("static_plus", C_BLUE, "o", "Static (+)"),
        ("static_cross", C_VERM, "s", "Static (×)"),
        ("live_plus", C_PURPLE, "D", "Live (+)"),
        ("live_cross", C_GREEN, "^", "Live (×)"),
    ):
        sub = lg[lg["label"] == ml]
        ax.scatter(sub["theta"], sub["val1"], color=col, marker=mk, s=56, zorder=6, edgecolors="#ffffff", linewidths=0.6, label=leg)

    ax.set_xticks([0, 45, 90, 135])
    ax.set_xticklabels(["0° (x)", "45°", "90° (y)", "135°"])
    ax.set_xlim(-8.0, 148.0)
    ax.set_ylim(-0.185, 0.165)
    _leg(ax, loc="upper right", fontsize=7.0, ncol=2)
    ax.text(
        0.025,
        0.04,
        f"Static / Live RMSE: {sm.loc['ligo_static_rmse','value']:.5f} / {sm.loc['ligo_live_rmse','value']:.5f}\n"
        f"Riem. Maxwell (h₊=0.20, e⁻⁰·¹=0.9048):\n"
        f"  c_x(E_y)={sm.loc['em_hplus_cx_Ey','value']:.4f}, c_x(E_z)={sm.loc['em_hplus_cx_Ez','value']:.4f} ({sm.loc['em_strained_split_pct','value']:.2f}%)\n"
        f"Live D=M₁(g(t))E: Gauss {sm.loc['live_maxwell_gauss_err','value']:.1e}, ∇·B {sm.loc['live_maxwell_divB_err','value']:.1e}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.8,
        family="monospace",
        bbox=BOX_KW,
    )

    # (c) Orbiting-Source Quadrupole Radiation
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) Orbiting Quadrupole Radiation ($r = 4.6$)",
        "Time $t$ (Robin–Sommerfeld boundary)",
        r"Radiated Polar Strain $h_+, h_\times$",
    )
    wv = el[el["experiment"] == "P6-3_wave"].copy()
    wv["t"] = wv["param"].astype(float)
    wv = wv.sort_values("t")
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.plot(wv["t"], wv["val1"], "-", color=C_BLUE, lw=1.9, label=r"$h_+(t)$ (polar $+z$)")
    ax.plot(wv["t"], wv["val2"], "--", color=C_VERM, lw=1.8, label=r"$h_\times(t)$ (90° quadrature)")
    ax.set_xlim(0.0, float(wv["t"].max()))
    ax.set_ylim(-0.072, 0.044)
    _leg(ax, loc="upper left", fontsize=7.5, ncol=2)
    ax.text(
        0.025,
        0.04,
        f"ω_GW / Ω_orb = {sm.loc['omega_gw_over_omega_orb','value']:.4f} (GR: 2.000)\n"
        f"Polar phase  = {sm.loc['polar_quadrature_phase_deg','value']:.2f}° (GR: 90.0°)\n"
        f"1/r slope    = {sm.loc['radial_1_over_r_slope','value']:.3f} (GR: −1.00)\n"
        f"TT pole / eq = {sm.loc['tt_polar_eq_ratio','value']:.4f} (GR: 2.8284)",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.9,
        family="monospace",
        bbox=BOX_KW,
    )

    rd = el[el["experiment"] == "P6-3_radial"].copy()
    rd["r"] = rd["param"].astype(float)
    rd = rd.sort_values("r")
    r_p = rd["r"].to_numpy()
    a_p = rd["val1"].to_numpy()
    c_fit = float(np.exp(np.mean(np.log(a_p) + np.log(r_p))))
    ins = ax.inset_axes([0.57, 0.11, 0.39, 0.31], facecolor="#ffffff")
    ins.loglog(r_p, a_p, "o", color=C_GREEN, ms=4.8, label="Measured")
    r_d = np.linspace(r_p[0] * 0.94, r_p[-1] * 1.06, 50)
    ins.loglog(r_d, c_fit / r_d, "--", color=C_BLUE, lw=1.2, label="∝ 1/r")
    ins.set_title("1/r Decay (r ∈ [3.0, 6.2])", fontsize=7.2, pad=2)
    ins.tick_params(labelsize=6.5, which="both")
    ins.grid(True, color=C_GRID, ls="--", lw=0.5)
    for sp in ins.spines.values():
        sp.set_color(C_SLATE)
        sp.set_linewidth(0.7)

    # (d) Live BI Collapse & Dirac-Sea Hawking Turn-On
    ax = axes[1, 1]
    _style_ax(
        ax,
        "(d) BI Collapse Lapse & Live Hawking Turn-On",
        r"Collapse Time $t$ (flat vacuum at $t=0$)",
        r"Minimum Self-Dug Lapse $u_{\min}(t)$",
    )
    ts4 = ch[ch["record_type"] == "timeseries"].sort_values("x_or_t")
    t_c = ts4["x_or_t"].to_numpy()
    ax.axhline(0.0, color=C_AMBER, ls=":", lw=1.1, label="Horizon $u = 0$")
    ax.plot(t_c, np.ones_like(t_c), "--", color=C_SLATE, lw=1.4, label=r"Flat ($\kappa_G = 0$)")
    ax.plot(t_c, ts4["val1"], "-", color=C_GREEN, lw=2.0, label=r"Sub-crit. ($\kappa_G = 14$)")
    ax.plot(t_c, ts4["val2"], "-", color=C_VERM, lw=2.2, label=r"Super-crit. ($\kappa_G = 42$)")
    ax.set_xlim(0.0, 15.0)
    ax.set_ylim(-1.12, 1.32)
    _leg(ax, loc="upper right", fontsize=7.1, ncol=2)
    ax.text(
        0.025,
        0.04,
        f"BI cap: max g = {sm.loc['supercrit_max_g','value']:.3f} < 0.85\n"
        f"x_H = {sm.loc['supercrit_x_H','value']:.3f}, κ_eff = {sm.loc['supercrit_kappa_eff','value']:.3f}\n"
        f"Turn-on: {sm.loc['hawking_turnon_ratio_N','value']:.1f}× N | {sm.loc['hawking_turnon_ratio_E','value']:.1f}× E\n"
        f"Unitarity drift: {sm.loc['supercrit_unit_err','value']:.2e}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.9,
        family="monospace",
        bbox=BOX_KW,
    )

    spec = ch[ch["record_type"] == "spectrum"].sort_values("x_or_t")
    ew = spec["x_or_t"].to_numpy()
    ins4 = ax.inset_axes([0.48, 0.28, 0.48, 0.36], facecolor="#ffffff")
    ins4.plot(ew, spec["val2"], "o", color=C_GREEN, ms=2.4, alpha=0.85, label="Sub-crit.")
    ins4.plot(ew, spec["val3"], "o", color=C_VERM, ms=2.6, alpha=0.85, label="Super-crit.")
    ins4.plot(ew, spec["val4"], "-", color=C_BLUE, lw=1.4, label=f"FD T={sm.loc['supercrit_T_free','value']:.2f}")
    ins4.set_title("Dirac-Sea Spectrum $n(E)$", fontsize=7.2, pad=2)
    ins4.set_xlabel("$E$", fontsize=6.8, labelpad=1)
    ins4.tick_params(labelsize=6.4)
    ins4.grid(True, color=C_GRID, ls="--", lw=0.5)
    ins4.legend(loc="upper right", fontsize=6.1, facecolor="#ffffff", edgecolor=C_BOX_ED, framealpha=0.92)
    for sp in ins4.spines.values():
        sp.set_color(C_SLATE)
        sp.set_linewidth(0.7)

    out = FIG_DIR / "fig3_strain_optics_collapse.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig4() -> Path:
    """Fig 4: Regular BH lasing, Pauli quenching, Bragg deflection, and local PG + lambda phi^4 PDE."""
    stab = pd.read_csv(CSV_DIR / "pillar7_stability_phase_diagram.csv")
    lase = pd.read_csv(CSV_DIR / "pillar7_lasing_vs_pauli.csv")
    blue = pd.read_csv(CSV_DIR / "pillar7_inner_horizon_blueshift.csv")
    back = pd.read_csv(CSV_DIR / "pillar7_local_backreaction.csv")
    sm = pd.read_csv(CSV_DIR / "pillar7_regular_bh_summary.csv").set_index("metric")

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0), dpi=300)
    fig.subplots_adjust(left=0.068, right=0.928, top=0.945, bottom=0.075, wspace=0.22, hspace=0.31)

    # (a) Regular BH Stability Phase Diagram
    ax = axes[0, 0]
    _style_ax(
        ax,
        "(a) Regular BH Stability Phase Diagram",
        r"Peak River Speed $v_{\max}$",
        r"Max Growth Rate $\Gamma_{\max} = \max\,\mathrm{Re}(\lambda)$",
    )
    sc = stab[stab["profile"] == "sech"].sort_values("param")
    hy = stab[stab["profile"] == "hayward"].sort_values("param")
    vm = sc["param"].to_numpy()
    ax.plot(vm, sc["cons_Gamma_max"], "-o", color=C_VERM, lw=2.1, ms=5.0, label="Boson: Consistent $M_0$ (superluminal)")
    ax.plot(vm, sc["lump_Gamma_max"], "-s", color=C_BLUE, lw=2.1, ms=4.8, label="Boson: Lumped $M_0$ (subluminal)")
    ax.plot(vm, sc["ferm_Gamma_max"], "-^", color=C_GREEN, lw=2.0, ms=4.8, label=r"Fermion: Hybrid-Whitney KD ($\mathrm{Im}\,\omega = 0$)")
    ax.axvline(1.0, color=C_AMBER, ls="--", lw=1.3, label=r"Horizon nucleation ($v_{\max} = 1.0$)")
    ax.set_xlim(0.55, 2.12)
    ax.set_ylim(-0.14, 3.18)
    _leg(ax, loc="upper left", fontsize=7.0)
    ax.text(
        0.975,
        0.16,
        f"Hayward control (ell = 2.2):\n"
        f"  M/M_crit = 0.85: L={hy.iloc[0]['lump_Gamma_max']:.3f}, C={hy.iloc[0]['cons_Gamma_max']:.3f}\n"
        f"  M/M_crit = 1.40: L={hy.iloc[1]['lump_Gamma_max']:.4f}, C={hy.iloc[1]['cons_Gamma_max']:.4f}\n"
        f"  v=1.85 cav_frac: {sc[sc['param']==1.85].iloc[0]['lump_cav_frac']:.4f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.9,
        family="monospace",
        bbox=BOX_KW,
    )

    ins = ax.inset_axes([0.11, 0.34, 0.37, 0.30], facecolor="#ffffff")
    ins.plot(vm, sc["cons_n_unst"], "-o", color=C_VERM, lw=1.4, ms=3.5, label="Cons.")
    ins.plot(vm, sc["lump_n_unst"], "-s", color=C_BLUE, lw=1.4, ms=3.5, label="Lump.")
    ins.axvline(1.0, color=C_AMBER, ls=":", lw=1.0)
    ins.set_title(r"Unstable Modes $N_{\mathrm{unst}}$", fontsize=7.1, pad=2)
    ins.set_xlim(0.55, 2.12)
    ins.set_ylim(-1.0, 40.0)
    ins.tick_params(labelsize=6.4)
    ins.grid(True, color=C_GRID, ls="--", lw=0.5)
    for sp in ins.spines.values():
        sp.set_color(C_SLATE)
        sp.set_linewidth(0.7)

    # (b) Bosonic Runaway vs Fermionic Pauli Quenching
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) Bosonic Lasing vs. Pauli Quenching ($v_{\max}=1.75$)",
        "Time $t$",
        "Energy Ratio / Occupation (log scale)",
    )
    tb = lase["t"].to_numpy()
    eb_l = lase["bos_lump_E_ratio"].to_numpy()
    log_c = lase["bos_cons_log10_E_ratio"].to_numpy()
    eb_c = np.power(10.0, np.minimum(log_c, 20.0))
    # Derive growth rate from late-time exponential regime of CSV curve
    late = tb >= 80.0
    g_l_eff = 0.5 * float(np.polyfit(tb[late], np.log(np.maximum(eb_l[late], 1e-30)), 1)[0])
    eb_ref = 0.08 * np.exp(2.0 * g_l_eff * tb)
    log_c_end = float(sm.loc["p7_2_bos_cons_log10_E160", "value"])

    ax.semilogy(tb, np.maximum(eb_c, 1e-3), color=C_VERM, lw=2.2, label=r"Boson: Consistent $M_0$, $E/E_0$")
    ax.semilogy(tb, np.maximum(eb_l, 1e-3), color=C_BLUE, lw=2.2, label=r"Boson: Lumped $M_0$, $E/E_0$")
    ax.semilogy(tb, np.maximum(eb_ref, 1e-3), "--", color=C_AMBER, lw=1.4, label=rf"$\propto e^{{2\Gamma t}}$ ($\Gamma={g_l_eff:.4f}$)")
    ax.semilogy(tb, np.maximum(lase["ferm_N_ferm"], 1e-3), "-o", color=C_GREEN, lw=1.8, ms=2.4, label=r"Fermion KD pairs $N_{\mathrm{ferm}}(t)$")
    ax.semilogy(tb, np.maximum(lase["ferm_max_occ"], 1e-3), "-s", color=C_PURPLE, lw=1.5, ms=2.0, label=r"Fermion max mode $\mathrm{occ}(t)$")
    ax.axhline(1.0, color=C_SLATE, ls=":", lw=1.2, label=r"Pauli ceiling ($\mathrm{occ} = 1.0$)")
    ax.set_xlim(0.0, 162.0)
    ax.set_ylim(2e-2, 5e11)
    _leg(ax, loc="upper left", bbox_to_anchor=(0.24, 0.78), fontsize=6.9)
    ax.annotate(
        rf"Cons. $M_0$ exits frame:" + "\n" + rf"$E(160)/E_0 = 10^{{{log_c_end:.1f}}}$",
        xy=(16.0, 2.0e11),
        xytext=(36.0, 1.3e10),
        fontsize=7.3,
        color=C_VERM,
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#ffffff", edgecolor=C_VERM, lw=0.8),
    )

    # (c) Inner-Horizon Blueshift & 3-Way Transverse Deflection
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) Blueshift Pileup & Spectral Ceiling $k_{\max}$ ($k_0 = 0.45$)",
        "Time $t$",
        r"Normalized Wavenumber $k_{\mathrm{eff}}(t) / k_0$",
    )
    k0 = 0.45
    t3 = blue["t"].to_numpy()
    kb_a = float(sm.loc["p7_3_akn_k_bragg", "value"]) / k0
    kb_bulk_a = 3.8652 / k0
    kb_c = float(sm.loc["p7_3_cub_k_bragg", "value"]) / k0
    n0_rot = int(sm.loc["p7_3_rot_cub_N0", "value"])
    ax.plot(t3, blue["akn_k_eff"] / k0, "-", color=C_BLUE, lw=2.2, label="3D AKN bar ($N_0 = 952$)")
    ax.plot(t3, blue["rot_cub_k_eff"] / k0, "-.", color=C_GREEN, lw=2.0, label=rf"Rotated 3D Cubic ($N_0 = {n0_rot}$)")
    ax.plot(t3, blue["cub_k_eff"] / k0, "-", color=C_AMBER, lw=2.0, label="Aligned 3D Cubic ($N_0 = 1025$)")
    ax.axhline(kb_a, color=C_BLUE, ls=":", lw=1.35, label=rf"AKN bdy max ($5.065 = {kb_a:.2f}\,k_0$)")
    ax.axhline(kb_bulk_a, color=C_SKY, ls="--", lw=1.35, label=rf"AKN 2/1 bulk $k_{{\max,\mathrm{{bulk}}}}$ ($3.865 = {kb_bulk_a:.2f}\,k_0$)")
    ax.axhline(kb_c, color=C_AMBER, ls=":", lw=1.35, label=rf"Cubic $k_{{\max}}$ ($2.273 = {kb_c:.2f}\,k_0$)")
    ax.set_xlim(0.0, 44.5)
    ax.set_ylim(0.5, 14.8)
    _leg(ax, loc="upper left", fontsize=6.2, ncol=2)

    akn_pk = float(sm.loc["p7_3_akn_k_peak_over_k0", "value"])
    rot_pk = float(sm.loc["p7_3_rot_cub_k_peak_over_k0", "value"])
    cub_pk = float(sm.loc["p7_3_cub_k_peak_over_k0", "value"])
    f_akn = float(sm.loc["p7_3_akn_f_perp_max", "value"]) * 100.0
    f_rot = float(sm.loc["p7_3_rot_cub_f_perp_max", "value"]) * 100.0
    f_cub = float(sm.loc["p7_3_cub_f_perp_max", "value"]) * 100.0
    ax.text(
        0.025,
        0.47,
        f"Propagating peaks (k_peak | f⊥):\n"
        f"  AKN:      {akn_pk*k0:.3f} ({akn_pk:.2f}k₀) | {f_akn:.1f}%\n"
        f"  Rot.Cub.: {rot_pk*k0:.3f} ({rot_pk:.2f}k₀) | {f_rot:.1f}%\n"
        f"  Aln.Cub.: {cub_pk*k0:.3f} ({cub_pk:.2f}k₀) | {f_cub:.1f}%",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=6.2,
        family="monospace",
        bbox=BOX_KW,
    )

    ins3 = ax.inset_axes([0.56, 0.34, 0.40, 0.27], facecolor="#ffffff")
    ins3.plot(t3, blue["akn_f_perp"] * 100.0, "-", color=C_BLUE, lw=1.5, label="AKN")
    ins3.plot(t3, blue["rot_cub_f_perp"] * 100.0, "-.", color=C_GREEN, lw=1.4, label="Rot.")
    ins3.plot(t3, blue["cub_f_perp"] * 100.0, "--", color=C_AMBER, lw=1.3, label="Aln.")
    ins3.set_title(r"Transverse Share $f_\perp(t)$ (%)", fontsize=7.0, pad=2)
    ins3.set_xlim(0.0, 44.0)
    ins3.set_ylim(-3.0, 68.0)
    ins3.tick_params(labelsize=6.4)
    ins3.grid(True, color=C_GRID, ls="--", lw=0.5)
    for sp in ins3.spines.values():
        sp.set_color(C_SLATE)
        sp.set_linewidth(0.7)

    # (d) Local 3+1D Coupled PG + lambda phi^4 Back-Reaction
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) Local $3+1$D $\mathrm{PG} + \lambda\phi^4$ Back-Reaction",
        "Time $t$",
        r"Cavity Energy $E_{\mathrm{cav}}(t)$ (log scale)",
    )
    axr = ax.twinx()
    axr.tick_params(colors=C_DARK, labelsize=8.4)
    for sp in axr.spines.values():
        sp.set_color(C_SLATE)
        sp.set_linewidth(0.85)

    r_lin = back[back["regime"] == "linear_static"].sort_values("t")
    r_pg = back[back["regime"] == "pg_metric_only"].sort_values("t")
    r_l4 = back[back["regime"] == "lam4_only"].sort_values("t")
    r_c05 = back[back["regime"] == "pg_plus_lam4_005"].sort_values("t")
    r_c15 = back[back["regime"] == "pg_plus_lam4_015"].sort_values("t")

    l1, = ax.semilogy(r_lin["t"], np.maximum(r_lin["E_cav"], 1e-3), color=C_VERM, lw=2.0, label=r"$E_{\mathrm{cav}}$: Linear $(0,0)$")
    l2, = ax.semilogy(r_pg["t"], np.maximum(r_pg["E_cav"], 1e-3), color=C_AMBER, lw=2.0, label=r"$E_{\mathrm{cav}}$: PG only $(0.01,0)$")
    ax.semilogy([float(r_pg["t"].iloc[-1])], [float(r_pg["E_cav"].iloc[-1])], "X", color=C_AMBER, ms=6.8, zorder=6)
    l3, = ax.semilogy(r_l4["t"], np.maximum(r_l4["E_cav"], 1e-3), color=C_PURPLE, lw=1.8, label=r"$E_{\mathrm{cav}}$: $\lambda\phi^4$ only $(0,0.05)$")
    l4, = ax.semilogy(r_c05["t"], np.maximum(r_c05["E_cav"], 1e-3), color=C_BLUE, lw=2.0, label=r"$E_{\mathrm{cav}}$: PG+$\lambda\phi^4$ $(0.01,0.05)$")
    l5, = ax.semilogy(r_c15["t"], np.maximum(r_c15["E_cav"], 1e-3), color=C_GREEN, lw=2.0, label=r"$E_{\mathrm{cav}}$: PG+$\lambda\phi^4$ $(0.01,0.15)$")

    l6, = axr.plot(r_pg["t"], r_pg["v_peak"], "--", color=C_AMBER, lw=1.55, label=r"$v_{\mathrm{peak}}$: PG only (infl.)")
    l7, = axr.plot(r_c05["t"], r_c05["v_peak"], "--", color=C_BLUE, lw=1.55, label=r"$v_{\mathrm{peak}}$: PG+$\lambda\phi^4$ $(0.05)$")
    l8 = axr.axhline(1.75, color=C_SLATE, ls=":", lw=1.1, label=r"$v_{\mathrm{peak}}(0) = 1.75$")

    ax.set_xlim(0.0, 202.0)
    ax.set_ylim(1e-2, 1e11)
    axr.set_ylim(1.12, 3.30)
    axr.set_ylabel(r"Peak River Speed $v_{\mathrm{peak}}(t)$", labelpad=5)
    lines = [l1, l2, l3, l4, l5, l6, l7, l8]
    ax.legend(
        lines,
        [ln.get_label() for ln in lines],
        loc="upper left",
        fontsize=6.3,
        facecolor="#ffffff",
        edgecolor=C_BOX_ED,
        framealpha=0.94,
    )
    ax.text(
        0.975,
        0.04,
        f"PG only: t_infl = {sm.loc['p7_4_pg_t_infl','value']:.2f} (v>{sm.loc['p7_4_pg_v_max_peak','value']:.1f})\n"
        f"PG+λφ⁴(0.05): v_pk={sm.loc['p7_4_c005_v_peak_200','value']:.3f} ({sm.loc['p7_4_c005_suppress_ratio','value']:.2e}×)\n"
        f"PG+λφ⁴(0.15): v_pk={sm.loc['p7_4_c015_v_peak_200','value']:.3f} ({sm.loc['p7_4_c015_suppress_ratio','value']:.2e}×)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.6,
        family="monospace",
        bbox=BOX_KW,
    )

    out = FIG_DIR / "fig4_regular_bh_lasing.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig5() -> Path:
    """Fig 5: Zero-FFT Bloch-twisted 1-loop Yukawa and QED preferred-frame renormalization audit."""
    ct = pd.read_csv(CSV_DIR / "pillar5_continuum_and_tick_matching.csv")
    bm = pd.read_csv(CSV_DIR / "pillar5_birefringence_and_mass.csv")
    sm = pd.read_csv(CSV_DIR / "pillar5_loop_summary.csv").set_index("metric")

    ex_yuk = float(sm.loc["exact_collins_yukawa", "value"])
    ex_qed = float(sm.loc["exact_collins_qed", "value"])

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.945, bottom=0.075, wspace=0.23, hspace=0.31)

    # (a) Continuum Collins et al. (2004) Finite-Tick Wall
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) Continuum Finite-Tick Wall ($\Lambda/m = 40$)",
        r"Cutoff Ratio $\eta = \Omega_t / \Lambda$",
        r"1-Loop Shift $\delta c^2 / g^2$ or $\delta c^2 / e^2$",
    )
    et = ct[ct["experiment"] == "P5-1B_continuum_eta"].sort_values("param_value")
    eta_y = float(sm.loc["eta_star_yuk_lam40", "value"])
    eta_q = float(sm.loc["eta_star_qed_lam40", "value"])
    ax.axhline(0.0, color="#64748b", lw=0.9)
    ax.axhline(ex_yuk, color=C_BLUE, ls="--", lw=1.2, alpha=0.8)
    ax.axhline(ex_qed, color=C_VERM, ls="--", lw=1.2, alpha=0.8)
    ax.plot(et["param_value"], et["dc2_yuk"], "-o", color=C_BLUE, lw=2.1, ms=5.0, label=r"Yukawa ($\Omega_t = \eta\Lambda$)")
    ax.plot(et["param_value"], et["dc2_qed"], "-s", color=C_VERM, lw=2.1, ms=4.8, label=r"QED ($\Omega_t = \eta\Lambda$)")
    ax.axvline(eta_y, color=C_BLUE, ls=":", lw=0.9)
    ax.axvline(eta_q, color=C_VERM, ls=":", lw=0.9)
    ax.scatter([eta_y, eta_q], [0.0, 0.0], s=105, marker="*", c=[C_BLUE, C_VERM], zorder=6, edgecolors="#ffffff", linewidths=0.5)
    ax.text(2.01, ex_yuk + 0.00018, r"$+1/(24\pi^2)$", color=C_BLUE, fontsize=7.6, ha="right", va="bottom")
    ax.text(2.01, ex_qed - 0.00018, r"$+1/(30\pi^2)$", color=C_VERM, fontsize=7.6, ha="right", va="top")
    ax.set_xlim(0.45, 2.06)
    ax.set_ylim(-0.0041, 0.0054)
    _leg(ax, loc="upper left", fontsize=7.6)
    ax.text(
        0.975,
        0.045,
        f"Λ/m = 80 (Ω_t = ∞):\n"
        f"  Yuk = {sm.loc['continuum_yuk_lam80','value']:+.6f} (exact {ex_yuk:+.6f})\n"
        f"  QED = {sm.loc['continuum_qed_lam80','value']:+.6f} (exact {ex_qed:+.6f})\n"
        f"Roots: η*_Yuk={eta_y:.4f}, η*_QED={eta_q:.4f}\n"
        f"Residuals: {sm.loc['yuk_residual_at_eta_qed','value']:+.2e} / {sm.loc['qed_residual_at_eta_yuk','value']:+.2e}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.9,
        family="monospace",
        bbox=BOX_KW,
    )

    # (b) 1-Loop QED 6-Geometry Audit & Rank-2 Decomposition
    ax = axes[0, 1]
    _style_ax(
        ax,
        "(b) QED 6-Geometry Audit & Rank-2 Decomposition",
        r"Propagation / Polarization Geometry $(\hat{\mathbf{q}}, \hat{\boldsymbol{\epsilon}})$",
        r"1-Loop Photon Shift $\delta c_\gamma^2 / e^2$",
    )
    g_order = ["q001_E100", "q110_E001", "q110_E1m10", "q111_E1m10", "qico_E1", "qico_E2"]
    ticks = ["001\nE100", "110\nE001", "110\nE1−10", "111\nE1−10", "ico\nE1", "ico\nE2"]

    def _gvals(exp_tag: str, keys: list[str]) -> list[float]:
        sub = bm[bm["experiment"] == exp_tag]
        lut = dict(zip(sub["geometry_or_axis"], sub["dc2"]))
        return [float(lut[k]) for k in keys]

    xg = np.arange(len(g_order), dtype=np.float64)
    ax.axvspan(0.75, 2.25, color="#e2e8f0", alpha=0.55, zorder=0)
    ax.text(1.5, -0.00048, "(1,1,0) split", ha="center", va="bottom", fontsize=7.5, color=C_MUTED)
    ax.plot(xg, _gvals("P5-2_AKN_2/1_3x3x3", g_order), "-o", color=C_BLUE, lw=2.0, ms=5.8, label=r"AKN 2/1 ($3^3$, $m=0.60$)")
    ax.plot(xg, _gvals("P5-2_Cubic_5^3_3x3x3", g_order), "-s", color=C_AMBER, lw=2.0, ms=5.4, label=r"Cubic $5^3$ ($3^3$, $m=0.60$)")
    ax.plot(xg[:3], _gvals("P5-2_AKN_2/1_3x3x3_m120", g_order[:3]), "--D", color=C_PURPLE, lw=1.5, ms=5.0, label=r"AKN 2/1 ($3^3$, $m=1.20$)")
    ax.plot(xg[:3], _gvals("P5-2_Cubic_5^3_3x3x3_m120", g_order[:3]), "--^", color=C_GREEN, lw=1.5, ms=5.4, label=r"Cubic $5^3$ ($3^3$, $m=1.20$)")
    ax.set_xticks(xg)
    ax.set_xticklabels(ticks, fontsize=8.1)
    ax.set_xlim(-0.4, 5.4)
    ax.set_ylim(-0.00295, -0.00035)
    _leg(ax, loc="upper right", fontsize=7.1)
    ax.text(
        0.025,
        0.04,
        f"(1,1,0) |Δδc²/e²| splitting:\n"
        f"  Cubic 5³ (m=1.2): {sm.loc['cub5_biref_110_m120','value']:.2e} (O_h exact)\n"
        f"  AKN 2/1  (m=1.2): {sm.loc['akn21_biref_110_m120','value']:.2e} (phason)\n"
        f"Finite-torus k_b=0 (m=0.6):\n"
        f"  AKN 3/2: {sm.loc['akn32_kb0_biref_110','value']:.2e} | Cub 8³: {sm.loc['cub8_kb0_biref_110','value']:.2e}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.8,
        family="monospace",
        bbox=BOX_KW,
    )

    # (c) Bare-Metal Non-Decoupling Mass Sweep
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) Non-Decoupling Mass Sweep ($3^3$ Supercell)",
        "Fermion Mass $m$ (lattice units)",
        r"1-Loop Shift $\delta c^2 / g^2$ or $\delta c^2 / e^2$",
    )
    msw = bm[bm["experiment"] == "P5-3_mass_sweep"]
    for lat, sec, col, mk, lbl in (
        ("AKN_2/1", "Yukawa", C_BLUE, "o", r"AKN 2/1 Yukawa ($\Gamma$)"),
        ("AKN_2/1", "QED", C_AMBER, "s", "AKN 2/1 QED (q001)"),
        ("Cubic_5^3_Whitney", "Yukawa", C_GREEN, "^", r"Cubic $5^3$ Yukawa ($\Gamma$)"),
        ("Cubic_5^3_Whitney", "QED", C_VERM, "D", r"Cubic $5^3$ QED (q001)"),
    ):
        sub = msw[(msw["lattice"] == lat) & (msw["sector"] == sec)].sort_values("mass")
        ax.plot(sub["mass"], sub["dc2"], f"-{mk}", color=col, lw=2.0, ms=5.3, label=lbl)

    ax.axhline(0.0, color="#64748b", lw=0.9)
    ax.axhline(ex_yuk, color=C_BLUE, ls="--", lw=1.0, alpha=0.6)
    ax.axhline(ex_qed, color=C_VERM, ls="--", lw=1.0, alpha=0.6)
    ax.text(1.23, ex_yuk + 0.00035, r"Cont. $+1/(24\pi^2)$", color=C_BLUE, fontsize=7.2, ha="right", va="bottom")
    ax.text(1.23, ex_qed - 0.00035, r"Cont. $+1/(30\pi^2)$", color=C_VERM, fontsize=7.2, ha="right", va="top")
    ax.set_xlim(0.25, 1.25)
    ax.set_ylim(-0.0178, 0.0074)
    _leg(ax, loc="upper left", fontsize=7.1, ncol=2)
    ax.text(
        0.975,
        0.045,
        f"Ward m_γ² decay (1³ → 3³):\n"
        f"  AKN 2/1:  {sm.loc['akn21_ward_decay_ratio','value']:.1f}×\n"
        f"  Cubic 5³: {sm.loc['cub5_ward_decay_ratio','value']:,.1f}×\n"
        f"SME κ̃_tr > 0 (m=0.60, e²=4πα):\n"
        f"  AKN 2/1:  +{sm.loc['akn21_kappa_tr_m060','value']:.2e}\n"
        f"  Cubic 5³: +{sm.loc['cub5_kappa_tr_m060','value']:.2e}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.9,
        family="monospace",
        bbox=BOX_KW,
    )

    # (d) Bare-Metal Finite-Tick Bandwidth Matching
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) Finite-Tick Bandwidth Matching ($m=0.60, 3^3$)",
        r"Euclidean Temporal Cutoff $\Omega_t = \pi / \Delta t$",
        r"1-Loop Shift $\delta c^2 / g^2$ or $\delta c^2 / e^2$",
    )
    tk = ct[ct["experiment"] == "P5-4_bare_metal_tick"]
    tinf = ct[ct["experiment"] == "P5-4_bare_metal_inf_ref"]
    x_inf = 23.0
    ax.set_xscale("log")
    ax.axhline(0.0, color="#64748b", lw=0.9)
    ax.axvline(18.0, color="#94a3b8", ls=":", lw=1.0)

    for sys_k, col_y, col_q, lbl in (
        ("AKN_2/1", C_BLUE, C_AMBER, "AKN 2/1"),
        ("Cubic_5^3_Whitney", C_GREEN, C_VERM, r"Cubic $5^3$"),
    ):
        sub = tk[tk["system"] == sys_k].sort_values("param_value")
        ref = tinf[tinf["system"] == sys_k].iloc[0]
        ax.plot(sub["param_value"], sub["dc2_yuk"], "-o" if "AKN" in sys_k else "-^", color=col_y, lw=2.0, ms=5.0, label=f"{lbl} Yukawa")
        ax.plot(sub["param_value"], sub["dc2_qed"], "-s" if "AKN" in sys_k else "-D", color=col_q, lw=2.0, ms=4.8, label=f"{lbl} QED")
        ax.scatter([x_inf], [ref["dc2_yuk"]], color=col_y, s=46, marker="o" if "AKN" in sys_k else "^", edgecolors=C_DARK, linewidths=0.6, zorder=6)
        ax.scatter([x_inf], [ref["dc2_qed"]], color=col_q, s=44, marker="s" if "AKN" in sys_k else "D", edgecolors=C_DARK, linewidths=0.6, zorder=6)

    om_star = float(sm.loc["akn21_yuk_omega_star", "value"])
    ax.scatter([om_star], [0.0], color=C_BLUE, s=140, marker="*", edgecolors="#ffffff", linewidths=0.5, zorder=7)
    ax.annotate(
        f"AKN Yukawa root\nΩ_t* = {om_star:.3f}",
        xy=(om_star, 0.0),
        xytext=(om_star * 0.48, 0.00205),
        fontsize=7.6,
        fontweight="bold",
        color=C_BLUE,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#ffffff", edgecolor=C_BLUE, lw=0.8),
    )
    ax.set_xticks([1.5, 2.2, 3.0, 4.0, 5.5, 8.0, 14.0, x_inf])
    ax.set_xticklabels(["1.5", "2.2", "3.0", "4.0", "5.5", "8.0", "14", "∞"])
    ax.set_xlim(1.3, 28.0)
    ax.set_ylim(-0.0205, 0.0044)
    _leg(ax, loc="lower right", fontsize=7.5)
    ax.text(
        0.025,
        0.045,
        f"Discrete tick-rate wall:\n"
        f"  AKN 2/1 Yuk: root at Ω_t* = {om_star:.3f}\n"
        f"  AKN 2/1 QED: < 0 for all Ω_t\n"
        f"  Cubic 5³:    both < 0 for all Ω_t",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.9,
        family="monospace",
        bbox=BOX_KW,
    )

    out = FIG_DIR / "fig5_preferred_frame_loops.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _apply_pub_style()
    paths = [build_fig1(), build_fig2(), build_fig3(), build_fig4(), build_fig5()]
    for p in paths:
        print(f"Wrote {p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
