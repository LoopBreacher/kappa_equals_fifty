"""Generate clean, white-background, 300-DPI Okabe-Ito publication figures for main.tex.

Reads ONLY the 16 audited CSV datasets in ``outputs/icosahedral_phason/``
(zero re-simulation, zero engine imports, zero FFT imports). Outputs five
4-panel figures into ``papers/icosahedral_phason_paper/figures/``.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
CSV_DIR = REPO_ROOT / "outputs" / "icosahedral_phason"
FIG_DIR = PAPER_DIR / "figures"

# Okabe-Ito colorblind-safe publication palette (matches flagship_paper)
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
    boxstyle="round,pad=0.32",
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
            "font.size": 9.0,
            "axes.titlesize": 9.8,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.3,
        }
    )


def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor("#ffffff")
    ax.set_title(title, fontweight="bold", pad=8, loc="left", fontsize=9.6)
    ax.set_xlabel(xlabel, labelpad=4.5)
    ax.set_ylabel(ylabel, labelpad=4.5)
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
        "fontsize": 7.3,
        "borderpad": 0.35,
        "handlelength": 1.7,
    }
    defaults.update(kwargs)
    ax.legend(**defaults)


def _summary_map(fname: str) -> dict[tuple[str, str], float]:
    df = pd.read_csv(CSV_DIR / fname)
    return {
        (str(r["experiment"]), str(r["metric"])): float(r["value"])
        for _, r in df.iterrows()
    }


def _draw_levels(
    ax: plt.Axes,
    xc: float,
    energies: np.ndarray,
    color: str,
    width: float = 0.30,
    lw: float = 2.0,
    tol: float = 0.015,
    label: str | None = None,
) -> None:
    es = np.sort(np.asarray(energies, dtype=np.float64))
    groups: list[list[float]] = []
    for e in es:
        if groups and abs(e - groups[-1][-1]) < tol:
            groups[-1].append(float(e))
        else:
            groups.append([float(e)])
    first = True
    for g in groups:
        k = len(g)
        if k == 1:
            ax.plot(
                [xc - width, xc + width],
                [g[0], g[0]],
                color=color,
                lw=lw,
                solid_capstyle="butt",
                label=(label if first else None),
            )
            first = False
        else:
            gap = 0.025
            sub_w = (2.0 * width - (k - 1) * gap) / k
            x0 = xc - width
            for m, em in enumerate(g):
                xa = x0 + m * (sub_w + gap)
                ax.plot(
                    [xa, xa + sub_w],
                    [em, em],
                    color=color,
                    lw=lw,
                    solid_capstyle="butt",
                    label=(label if first else None),
                )
                first = False


def _fit_sin2(phi_deg: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    x = np.sin(np.radians(phi_deg)) ** 2
    a_mat = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(a_mat, y, rcond=None)
    yhat = a_mat @ coef
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30) if ss_tot > 1e-30 else 0.0
    return float(coef[0]), float(coef[1]), float(r2)


def _sci_tex(val: float, digits: int = 1) -> str:
    v = max(abs(float(val)), 1e-300)
    exp = int(math.floor(math.log10(v)))
    man = v / (10.0 ** exp)
    return rf"{man:.{digits}f}\times 10^{{{exp}}}"


def build_fig1() -> Path:
    """Fig 1: Lattice-scale icosahedral shells, C_20 cage & PD4 finite-size convergence."""
    i1 = pd.read_csv(CSV_DIR / "exp_i1_5fold_d_and_4fold_f_shells.csv")
    i2 = pd.read_csv(CSV_DIR / "exp_i2_dodecahedron_c20_cage.csv")
    pd4 = pd.read_csv(CSV_DIR / "exp_pd4_finite_size_convergence.csv")
    si = _summary_map("icosahedral_shells_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0), dpi=300)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.945, bottom=0.075, wspace=0.23, hspace=0.31)

    # (a) Exp I1A: 1s, 1p, 1d spectrum (V0=24, sig=2.0) + P_1d inset
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) 5-Fold $d$-Shell Protection ($V_0=24,\ \sigma=2.0$)",
        "Hybrid-Whitney Complex",
        r"0-Form Energy $E$",
    )
    sub24 = i1[(i1["subexp"] == "I1A_gauss_0form") & (i1["param1"] == 24.0)]
    for xc, lat, col in [(0.0, "AKN", C_BLUE), (1.0, "CUB", C_VERM)]:
        for lv, tol in [(0, 0.08), (1, 0.08), (2, 0.08)]:
            es = sub24[(sub24["lattice"] == lat) & (sub24["l_ang"] == lv)]["energy"].to_numpy()
            _draw_levels(ax, xc, es, col, width=0.29, lw=2.3, tol=tol)
    ea_d = np.sort(sub24[(sub24["lattice"] == "AKN") & (sub24["l_ang"] == 2)]["energy"].to_numpy())
    ec_d = np.sort(sub24[(sub24["lattice"] == "CUB") & (sub24["l_ang"] == 2)]["energy"].to_numpy())
    ax.text(-0.33, float(np.mean(ea_d)), r"$H_g(5)$", va="center", ha="right", fontsize=7.6, color=C_BLUE, fontweight="bold")
    ax.text(1.33, float(ec_d[0]), r"$E_g(2)$", va="center", ha="left", fontsize=7.5, color=C_VERM, fontweight="bold")
    ax.text(1.33, float(ec_d[-1]), r"$T_{2g}(3)$", va="center", ha="left", fontsize=7.5, color=C_VERM, fontweight="bold")
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels([r"AKN ($I_h$)", r"Matched Cubic ($O_h$)"])
    ax.set_xlim(-0.56, 1.62)
    ax.set_ylim(-21.2, -5.0)

    ins = ax.inset_axes([0.50, 0.49, 0.45, 0.39])
    sw = i1[(i1["subexp"] == "I1A_gauss_0form") & (i1["lattice"] == "AKN") & (i1["l_ang"] == 2)].groupby("param1")["ratio_metric"].first()
    ins.plot(sw.index.to_numpy(), sw.to_numpy(), "o-", color=C_GREEN, lw=1.7, ms=4.3)
    ins.set_yscale("log")
    ins.set_ylim(15.0, 900.0)
    ins.set_xticks([8, 16, 24, 32, 40])
    ins.set_xlabel(r"$V_0$", fontsize=7.1, labelpad=1.5)
    ins.set_ylabel(r"$P_{1d}=\sigma_{\mathrm{CUB}}/\sigma_{\mathrm{AKN}}$", fontsize=6.6, labelpad=1.5)
    ins.tick_params(labelsize=6.6)
    ins.grid(True, color=C_GRID, ls="--", lw=0.5)
    ins.set_title(r"$27.2\times \to 452.8\times$", fontsize=6.9, fontweight="bold", pad=2.5)

    # (b) Exp I1B + I1C: 4+3 f-shell vs 1+3+3 + KD negative-control callout
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) Crystal-Forbidden 4+3 $f$-Shell & I1C Control",
        "Hybrid-Whitney Complex",
        r"0-Form $l=3$ Energy $E$",
    )
    subf = i1[i1["subexp"] == "I1B_fshell_0form"]
    fa = np.sort(subf[subf["lattice"] == "AKN"]["energy"].to_numpy())
    fc = np.sort(subf[subf["lattice"] == "CUB"]["energy"].to_numpy())
    _draw_levels(ax, 0.0, fa, C_BLUE, width=0.29, lw=2.3, tol=0.015)
    _draw_levels(ax, 1.0, fc, C_VERM, width=0.29, lw=2.3, tol=0.010)
    ax.text(-0.33, float(np.mean(fa[:4])), r"$G_u(4)$", va="center", ha="right", fontsize=7.6, color=C_BLUE, fontweight="bold")
    ax.text(-0.33, float(np.mean(fa[4:])), r"$T_{2u}(3)$", va="center", ha="right", fontsize=7.6, color=C_BLUE, fontweight="bold")
    ax.text(1.33, float(fc[0]), r"$A_{2u}(1)$", va="center", ha="left", fontsize=7.4, color=C_VERM, fontweight="bold")
    ax.text(1.33, float(np.mean(fc[1:4])), r"$T_{1u}(3)$", va="center", ha="left", fontsize=7.4, color=C_VERM, fontweight="bold")
    ax.text(1.33, float(np.mean(fc[4:])), r"$T_{2u}(3)$", va="center", ha="left", fontsize=7.4, color=C_VERM, fontweight="bold")
    ax.annotate(
        rf"$\Delta E={si[('I1B','AKN_Gu_T2u_gap')]:.4f}$" + "\n" + rf"($6.74\times$ spread)",
        xy=(0.0, 0.5 * (float(fa[3]) + float(fa[4]))),
        xytext=(0.30, 0.5 * (float(fa[3]) + float(fa[4])) + 0.01),
        fontsize=7.2,
        color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8),
    )
    ax.text(
        0.50,
        0.05,
        rf"Cubic 1+3+3 err: ${si[('I1B','CUB_133_deg_err')]:.2e}$" + "\n"
        + rf"I1C single-core KD $1d$ control: $\sigma_{{\mathrm{{AKN}}}}={si[('I1C','AKN_KD_1d_sigma')]:.3f}$ vs. $\sigma_{{\mathrm{{CUB}}}}={si[('I1C','CUB_KD_1d_sigma')]:.3f}$",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.9,
        bbox=BOX_KW,
    )
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels([r"AKN ($I_h$: $4+3$)", r"Matched Cubic ($O_h$: $1+3+3$)"])
    ax.set_xlim(-0.56, 1.62)
    ymin_f = min(float(fa[0]), float(fc[0])) - 0.16
    ymax_f = max(float(fa[-1]), float(fc[-1])) + 0.09
    ax.set_ylim(ymin_f, ymax_f)

    # (c) Exp I2A/B: 20-core C_20 dodecahedron orbital ladder with N_f=4,9,13 gaps
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) 20-Core $C_{20}$ Cage ($0$-Form & Full-KD $R=5.4$)",
        r"Model & Lattice",
        r"Shifted Orbital Energy $E - E_{A_g}$",
    )
    d2a = i2[i2["subexp"] == "I2A_matched_R3.20"]
    d2b = i2[i2["subexp"] == "I2B_full_KD_R3.00"]
    configs = [
        (0.0, d2a[d2a["lattice"] == "AKN"]["energy"].to_numpy(), C_BLUE, r"0-form AKN"),
        (1.0, d2a[d2a["lattice"] == "CUB"]["energy"].to_numpy(), C_AMBER, r"0-form CUB"),
        (2.2, d2b[d2b["lattice"] == "AKN"]["energy"].to_numpy(), C_GREEN, r"Full-KD AKN"),
        (3.3, d2b[d2b["lattice"] == "CUB"]["energy"].to_numpy(), C_VERM, r"Full-KD CUB"),
    ]
    for xc, es_raw, col, _ in configs:
        es = np.sort(es_raw) - float(np.min(es_raw))
        _draw_levels(ax, xc, es, col, width=0.31, lw=1.9, tol=0.012)
    # Shade magic gaps N_f=4, 9, 13 on Full-KD AKN column
    ak_kd_e = np.sort(d2b[d2b["lattice"] == "AKN"]["energy"].to_numpy())
    ak_kd_e = ak_kd_e - float(ak_kd_e[0])
    for idx_lo, lbl_nf in [(3, "4"), (8, "9"), (12, "13")]:
        lo, hi = float(ak_kd_e[idx_lo]), float(ak_kd_e[idx_lo + 1])
        ax.add_patch(Rectangle((1.84, lo), 0.72, hi - lo, facecolor=C_SKY, edgecolor="none", alpha=0.22, zorder=0))
        ax.text(2.58, 0.5 * (lo + hi), rf"$N_f\!=\!{lbl_nf}$", ha="left", va="center", fontsize=6.3, color=C_BLUE, fontweight="bold")
    ax.axvline(1.60, color=C_MUTED, ls=":", lw=0.9)
    ax.set_xticks([0.0, 1.0, 2.2, 3.3])
    ax.set_xticklabels(["0-form\nAKN", "0-form\nCubic", "Full-KD\nAKN", "Full-KD\nCubic"], fontsize=8.0)
    ax.set_xlim(-0.50, 3.78)
    ax.set_ylim(-0.08, 1.75)
    ax.text(
        0.025,
        0.96,
        rf"0-form $H_g$ shatter: ${si[('I2A_matched','CUB_Hg_shatter_ratio')]:.1f}\times$" + "\n"
        + rf"Native $G_u$ shatter: ${si[('I2A_native','CUB_Gu_shatter_ratio')]:.1f}\times$" + "\n"
        + rf"KD $H_g/G_u$: ${si[('I2B_KD','CUB_over_AKN_Hg_ratio')]:.2f}\times / {si[('I2B_KD','CUB_over_AKN_Gu_ratio')]:.2f}\times$",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=6.9,
        bbox=BOX_KW,
    )

    # (d) Exp PD4: Bulk finite-size convergence (aligned I2B!)
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) Finite-Size Convergence ($R_{\mathrm{phys}} = 4.8\text{–}6.6$)",
        r"Open-Ball Radius $R_{\mathrm{phys}}$",
        r"Cubic / AKN Ratio or Gap/Spread (log)",
    )
    i1a24 = pd4[pd4["subexp"] == "PD4A_I1A_V24"].sort_values("R_phys")
    i1a40 = pd4[pd4["subexp"] == "PD4A_I1A_V40"].sort_values("R_phys")
    i1bf = pd4[pd4["subexp"] == "PD4A_I1B_fshell"].sort_values("R_phys")
    i2a_p = pd4[pd4["subexp"] == "PD4B_I2A_0form"].sort_values("R_phys")
    i2b_p = pd4[pd4["subexp"] == "PD4B_I2B_KD"].sort_values("R_phys")

    ax.plot(i1a40["R_phys"], i1a40["ratio_cub_over_akn"], "s--", color=C_PURPLE, lw=1.7, ms=5.0, label=r"I1A $P_{1d}$ ($V_0=40$)")
    ax.plot(i1a24["R_phys"], i1a24["ratio_cub_over_akn"], "o-", color=C_BLUE, lw=1.9, ms=5.2, label=r"I1A $P_{1d}$ ($V_0=24$)")
    ax.plot(i2a_p["R_phys"], i2a_p["ratio_cub_over_akn"], "^-", color=C_GREEN, lw=1.8, ms=5.3, label=r"I2A 0-form $C_{20}$ $H_g$")
    ax.plot(i2b_p["R_phys"], i2b_p["ratio2_cub_over_akn"], "v:", color=C_AMBER, lw=1.8, ms=5.3, label=r"I2B KD $C_{20}$ $G_u$ (aligned)")
    ax.plot(i2b_p["R_phys"], i2b_p["ratio_cub_over_akn"], "D-", color=C_VERM, lw=1.9, ms=5.2, label=r"I2B KD $C_{20}$ $H_g$ (aligned)")
    ax.plot(i1bf["R_phys"], i1bf["ratio_cub_over_akn"], "P-.", color=C_SLATE, lw=1.4, ms=5.0, label=r"I1B $f$-shell gap/$G_u$")

    y5 = float(i2b_p[np.isclose(i2b_p["R_phys"], 5.0)]["ratio_cub_over_akn"].iloc[0])
    ax.annotate(
        "R=5.0: cage meets\nopen boundary",
        xy=(5.0, y5),
        xytext=(5.18, max(y5 * 0.45, 0.25)),
        fontsize=6.7,
        color=C_MUTED,
        arrowprops=dict(arrowstyle="->", color=C_MUTED, lw=0.8),
    )
    ax.set_yscale("log")
    ax.set_ylim(0.18, 950.0)
    ax.set_xticks([4.8, 5.0, 5.4, 6.0, 6.6])
    _leg(ax, loc="lower right", ncol=2, fontsize=6.6)

    out_path = FIG_DIR / "fig1_icosahedral_shells_c20.png"
    fig.savefig(out_path, dpi=300, facecolor="#ffffff")
    plt.close(fig)
    return out_path


def build_fig2() -> Path:
    """Fig 2: 12-core dual polyhedra, relativistic Mackay path & 5-fold pentagon tomography."""
    df = pd.read_csv(CSV_DIR / "exp_i3_i4_icosahedron_pentagon_mackay.csv")
    si = _summary_map("icosahedral_shells_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0), dpi=300)
    fig.subplots_adjust(left=0.068, right=0.975, top=0.945, bottom=0.075, wspace=0.23, hspace=0.31)

    # (a) Exp I3A-KD: 12-core Icosahedron vs Cuboctahedron
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) Full-KD 12-Core Polyhedra (Ico vs. Cubo)",
        "Cluster & Lattice",
        r"Orbital Energy $E$",
    )
    ico_ak = np.sort(df[(df["subexp"] == "I3A_KD_12_Ico") & (df["lattice"] == "AKN")]["energy"].to_numpy())[:12]
    cub_ak = np.sort(df[(df["subexp"] == "I3A_KD_12_Cubo") & (df["lattice"] == "AKN")]["energy"].to_numpy())[:12]
    ico_cu = np.sort(df[(df["subexp"] == "I3A_KD_12_Ico") & (df["lattice"] == "CUB")]["energy"].to_numpy())[:12]
    cub_cu = np.sort(df[(df["subexp"] == "I3A_KD_12_Cubo") & (df["lattice"] == "CUB")]["energy"].to_numpy())[:12]
    for xc, es, col in [(0.0, ico_ak, C_BLUE), (1.0, cub_ak, C_SKY), (2.2, ico_cu, C_VERM), (3.2, cub_cu, C_AMBER)]:
        _draw_levels(ax, xc, es, col, width=0.31, lw=2.0, tol=0.015)
    ax.axvline(1.60, color=C_MUTED, ls=":", lw=0.9)
    ax.set_xticks([0.0, 1.0, 2.2, 3.2])
    ax.set_xticklabels(["AKN\nIco (30)", "AKN\nCubo (24)", "Cubic\nIco (30)", "Cubic\nCubo (24)"], fontsize=8.0)
    ax.set_xlim(-0.50, 3.70)
    ax.set_ylim(0.71, 1.69)
    ax.text(
        0.025,
        0.97,
        rf"AKN Ico: $\Delta_4={si[('I3A_KD','AKN_Ico_gap4')]:.3f}$, $\Delta_9={si[('I3A_KD','AKN_Ico_gap9')]:.3f}$" + "\n"
        + rf"AKN $H_g$ spread: ${si[('I3A_KD','AKN_Ico_Hg_spread')]:.4f}$",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=6.9,
        bbox=BOX_KW,
    )

    # (b) Exp I4-KD: Mackay Walsh diagram tau in [0, 1] on AKN
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) Full-KD Mackay Walsh Diagram (AKN, $\tau: 0\to 1$)",
        r"Mackay Parameter $\tau$ ($0=$ Ico, $1=$ Cubo)",
        r"Orbital Energy $E_i(\tau)$",
    )
    taus = [0.0, 0.25, 0.5, 0.75, 1.0]
    mat_ak = np.empty((len(taus), 12), dtype=np.float64)
    for it, tv in enumerate(taus):
        if tv == 0.0:
            s = df[(df["subexp"] == "I3A_KD_12_Ico") & (df["lattice"] == "AKN")]
        elif tv == 1.0:
            s = df[(df["subexp"] == "I3A_KD_12_Cubo") & (df["lattice"] == "AKN")]
        else:
            s = df[(df["subexp"] == "I4_KD_Mackay") & (df["lattice"] == "AKN") & (np.isclose(df["tau"], tv))]
        mat_ak[it] = np.sort(s["energy"].to_numpy())[:12]

    for j in range(12):
        if j == 0:
            col, lbl = C_SLATE, r"$A_g$ (1)"
        elif 1 <= j <= 3:
            col, lbl = C_GREEN, r"$T_{1u}$ (3)" if j == 1 else None
        elif 4 <= j <= 8:
            col, lbl = C_BLUE, r"$H_g(5)\to T_{2g}\oplus E_g$" if j == 4 else None
        else:
            col, lbl = C_VERM, r"$T_{2u}$ (3)" if j == 9 else None
        ax.plot(taus, mat_ak[:, j], "o-", color=col, lw=1.7, ms=4.2, label=lbl)
    ax.set_xticks(taus)
    ax.set_xlim(-0.04, 1.04)
    _leg(ax, loc="best", ncol=2, fontsize=6.9)

    # (c) Exp I4-KD: Filling-dependent stabilization dE(Cubo - Ico) vs N_f
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) Relativistic Mackay Preference ($E_{\mathrm{Cubo}}-E_{\mathrm{Ico}}$)",
        r"Shell Filling $N_f$",
        r"$\Delta E_{\mathrm{KD}}(\mathrm{Cubo}-\mathrm{Ico})$",
    )
    nfs = [1, 4, 6, 9, 12]
    de_ak = [si[("I4_KD", f"AKN_dE_Ico2Cubo_N{nf}")] for nf in nfs]
    de_cu = [si[("I4_KD", f"CUB_dE_Ico2Cubo_N{nf}")] for nf in nfs]
    xw = np.arange(len(nfs))
    bw = 0.35
    ax.axhline(0.0, color=C_DARK, lw=0.9)
    ax.bar(xw - bw / 2, de_ak, width=bw, color=C_BLUE, edgecolor=C_SLATE, lw=0.6, label=r"AKN ($I_h$ favors Ico $>0$)")
    ax.bar(xw + bw / 2, de_cu, width=bw, color=C_VERM, edgecolor=C_SLATE, lw=0.6, label=r"Cubic ($O_h$ favors Cubo $<0$)")
    for xi, va, vc in zip(xw, de_ak, de_cu):
        ax.text(xi - bw / 2, va + 0.025, f"{va:+.3f}", ha="center", va="bottom", fontsize=6.5, color=C_BLUE, fontweight="bold")
        off_y = vc - 0.025 if vc < 0 else vc + 0.025
        va_align = "top" if vc < 0 else "bottom"
        ax.text(xi + bw / 2, off_y, f"{vc:+.3f}", ha="center", va=va_align, fontsize=6.3, color=C_VERM, fontweight="bold")
    ax.set_xticks(xw)
    ax.set_xticklabels([f"{nf}" for nf in nfs])
    ax.set_ylim(-0.56, 0.96)
    _leg(ax, loc="upper left", fontsize=7.2)

    # (d) Exp I3B: 5-core pentagon rotation tomography
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) 5-Core Pentagon Rotation Around $\hat{\mathbf{u}}_5$",
        r"Rotation Angle $\alpha$ (deg)",
        r"Ground-State Ripple $E_0(\alpha) - E_0(0^\circ)$",
    )
    pa = df[(df["subexp"] == "I3B_KD_pentagon") & (df["lattice"] == "AKN") & (df["orb_idx"] == 0)].sort_values("rot_deg")
    pc = df[(df["subexp"] == "I3B_KD_pentagon") & (df["lattice"] == "CUB") & (df["orb_idx"] == 0)].sort_values("rot_deg")
    ea_r = pa["energy"].to_numpy() - float(pa["energy"].iloc[0])
    ec_r = pc["energy"].to_numpy() - float(pc["energy"].iloc[0])
    ax.plot(pa["rot_deg"], ea_r * 1e3, "o-", color=C_BLUE, lw=1.9, ms=4.8, label=rf"AKN ($\Delta E_0={si[('I3B_KD_pent','AKN_dE0_rot')]:.4f}$)")
    ax.plot(pc["rot_deg"], ec_r * 1e3, "s--", color=C_VERM, lw=1.7, ms=4.5, label=rf"Cubic ($\Delta E_0={si[('I3B_KD_pent','CUB_dE0_rot')]:.4f}$)")
    ax.set_ylabel(r"Ground-State Ripple $\Delta E_0(\alpha)$ ($\times 10^{-3}$)")
    ax.set_xticks([0, 12, 24, 36, 48, 60, 72])
    ax.set_ylim(-17.5, 29.5)
    ax.text(
        0.50,
        0.03,
        rf"$72^\circ$ closure err: ${si[('I3B_KD_pent','AKN_close72_err')]:.2e}$" + "\n"
        + rf"Mean $e_1'$ split: AKN ${si[('I3B_KD_pent','AKN_e1_split_mean')]:.4f}$, CUB ${si[('I3B_KD_pent','CUB_e1_split_mean')]:.4f}$",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.8,
        bbox=BOX_KW,
    )
    _leg(ax, loc="upper left", fontsize=7.0)

    out_path = FIG_DIR / "fig2_mackay_and_pentagon.png"
    fig.savefig(out_path, dpi=300, facecolor="#ffffff")
    plt.close(fig)
    return out_path


def build_fig3() -> Path:
    """Fig 3: C_20 quantum optics, endohedral 1@C_20 shielding & 4D G_u Jahn-Teller."""
    d1 = pd.read_csv(CSV_DIR / "exp_d1_c20_selection_rules_and_live_optics.csv")
    d23 = pd.read_csv(CSV_DIR / "exp_d2_d3_endohedral_1atC20.csv")
    d4 = pd.read_csv(CSV_DIR / "exp_d4_4d_Gu_jahn_teller.csv")
    sd = _summary_map("dodecahedral_optics_endohedral_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.3), dpi=300)
    fig.subplots_adjust(left=0.068, right=0.975, top=0.945, bottom=0.072, wspace=0.25, hspace=0.40)

    # (a) Exp D1A: Full-KD 6x6 electric-dipole heatmap
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) Full-KD $C_{20}$ Dipole Matrix $\log_{10} D_{IJ}$ (AKN)",
        "Final Shell $J$",
        "Initial Shell $I$",
    )
    ax.grid(False)
    hmap = d1[(d1["subexp"] == "D1A_KD") & (d1["lattice"] == "AKN")]
    mat = np.zeros((6, 6), dtype=np.float64)
    for _, r in hmap.iterrows():
        mat[int(r["idx1"]), int(r["idx2"])] = float(r["D_val_or_t_unused"])
    lmat = np.log10(np.maximum(mat, 1e-6))
    im = ax.imshow(lmat, cmap="viridis", vmin=-5.0, vmax=1.2, origin="lower")
    slabels = [r"$A_g$", r"$T_{1u}$", r"$H_g$", r"$G_u$", r"$G_u'$", r"$S_6^+$"]
    ax.set_xticks(range(6))
    ax.set_xticklabels(slabels, fontsize=8.0)
    ax.set_yticks(range(6))
    ax.set_yticklabels(slabels, fontsize=8.0)
    for i in range(6):
        for j in range(6):
            val = mat[i, j]
            txt = f"{val:.2f}" if val >= 0.05 else (f"{val:.0e}" if val >= 1e-5 else "0")
            col = "#ffffff" if lmat[i, j] < -1.0 else "#0f172a"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.4, color=col, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cb.set_label(r"$\log_{10} D_{IJ}$", fontsize=8.2)
    cb.ax.tick_params(labelsize=7.5)
    ax.text(
        0.50,
        -0.19,
        rf"$D(T_{{1u}}\!\to\!A_g)/D(H_g\!\to\!A_g)={sd[('D1A_KD','AKN_D_T1uAg_over_HgAg')]:,.0f}\times$  |  "
        + rf"$G_u$ cascade: ${sd[('D1A_KD','AKN_D_GuHg_over_GuT1u')]:.0f}\times$  |  $Q_{{H_gA_g}}={sd[('D1A_KD','AKN_Q_HgAg')]:.1f}$",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.8,
        color=C_DARK,
    )

    # (b) Exp D1B: Live Larmor-normalized radiation + D3 switch inset
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) Live Maxwell–KD Near-Field ($E_{\mathrm{rad}}/\Delta\omega^4$)",
        r"Time $t$",
        r"Freq.-Scaled Near-Field $E_{\mathrm{rad}}(t)/\Delta\omega^4$",
    )
    lv = d1[d1["subexp"] == "D1B_live_QED"]
    for cid, lbl, col, ls in [
        ("Bright1_T1u_Ag", r"Bright 1 ($T_{1u}\!\to\!A_g$, $6.30\times$)", C_BLUE, "-"),
        ("Bright2_Hg_T1u", r"Bright 2 ($H_g\!\to\!T_{1u}$, $4.69\times$)", C_GREEN, "--"),
        ("Dark_Hg_Ag", r"Dark ($H_g\!\to\!A_g$, $E2$-floor)", C_VERM, "-."),
        ("Ground_Ag", r"Ground $A_g$ ($1.27\times 10^{-28}$)", C_SLATE, ":"),
    ]:
        s = lv[lv["chan_or_from"] == cid].sort_values("t")
        ax.plot(s["t"], s["E_rad_Larmor"], color=col, ls=ls, lw=1.9, label=lbl)
    ax.set_ylim(-1.0, 29.5)
    _leg(ax, loc="upper left", fontsize=6.9)

    ins = ax.inset_axes([0.14, 0.31, 0.37, 0.35])
    sw = d23[(d23["subexp"] == "D3_escape") & (d23["path_or_tag"] == "PentWindow") & (d23["orb_idx"] == 0)].sort_values("disp_d")
    sw = sw[sw["D_0_Hg"] > 0]
    ins.plot(sw["disp_d"], sw["D_0_Hg"], "o-", color=C_PURPLE, lw=1.6, ms=4.0)
    ins.set_xlabel(r"Guest $d$", fontsize=6.6, labelpad=1.0)
    ins.set_ylabel(r"$D(H_g\!\to\!A_g)$", fontsize=6.5, labelpad=1.0)
    ins.set_title(rf"D3 switch: ${sd[('D3_switch','dipole_switch_gain')]:.1f}\times$", fontsize=6.6, fontweight="bold", pad=2.0)
    ins.tick_params(labelsize=6.3)
    ins.grid(True, color=C_GRID, ls="--", lw=0.5)

    # (c) Exp D2: Endohedral 1@C_20 Faraday shielding + D3 escape barrier inset
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) Endohedral $1@\mathrm{C}_{20}$ Decoupling & Escape Barrier",
        r"Guest Core Radius $r_g$",
        r"Full-KD Orbital Energy $E$",
    )
    d2 = d23[d23["subexp"] == "D2_1atC20_rg"]
    for rg, g in d2.groupby("r_guest"):
        gs = g.sort_values("energy")
        pars = gs["parity_0"].to_numpy()
        evs = gs["energy"].to_numpy()
        wcs = gs["W_core"].to_numpy()
        for e, p, w in zip(evs, pars, wcs):
            col = C_VERM if w > 0.15 else (C_BLUE if p > 0 else C_GREEN)
            mk = "D" if w > 0.15 else ("o" if p > 0 else "^")
            ax.plot(rg, e, mk, color=col, ms=3.8, alpha=0.9)
    # Proxy legend
    ax.plot([], [], "D", color=C_VERM, ms=4.5, label=r"Guest-mixed ($W_{\mathrm{core}}>0.15$)")
    ax.plot([], [], "o", color=C_BLUE, ms=4.5, label=rf"Even $A_g,H_g$ (decoupled ${sd[('D2_1atC20','shielding_ratio_Hg')]:.2f}\times$)")
    ax.plot([], [], "^", color=C_GREEN, ms=4.5, label=rf"Odd $T_{{1u}},G_u$ (decoupled ${sd[('D2_1atC20','shielding_ratio_Gu')]:.2f}\times$)")
    ax.set_ylim(0.66, 1.56)
    _leg(ax, loc="lower left", fontsize=6.7)

    ins3 = ax.inset_axes([0.11, 0.25, 0.38, 0.29])
    ep = d23[(d23["subexp"] == "D3_escape") & (d23["path_or_tag"] == "PentWindow") & (d23["orb_idx"] == 0)].sort_values("disp_d")
    ev_x = d23[(d23["subexp"] == "D3_escape") & (d23["path_or_tag"] == "Vertex") & (d23["orb_idx"] == 0)].sort_values("disp_d")
    e0_ref = float(ep["E_tot_N1"].iloc[0])
    ins3.plot(ep["disp_d"], np.maximum(ep["E_tot_N1"] - e0_ref, 1e-4), "o-", color=C_GREEN, lw=1.4, ms=3.2, label="Pent")
    ins3.plot(ev_x["disp_d"], np.maximum(ev_x["E_tot_N1"] - e0_ref, 1e-4), "s--", color=C_VERM, lw=1.4, ms=3.2, label="Vert")
    ins3.set_yscale("log")
    ins3.set_xlabel(r"$d$", fontsize=6.6, labelpad=1.0)
    ins3.set_ylabel(r"$\Delta E_{N=1}$", fontsize=6.5, labelpad=1.0)
    ins3.set_title(rf"Barrier: ${sd[('D3_escape','barrier_ratio_vert_pent')]:.0f}\times$", fontsize=6.6, fontweight="bold", pad=2.0)
    ins3.tick_params(labelsize=6.1)
    ins3.grid(True, color=C_GRID, ls="--", lw=0.5)
    ins3.legend(loc="upper left", fontsize=5.8, frameon=True)

    # (d) Exp D4: 4D G_u -> e_1u + e_2u Jahn-Teller Walsh curves + N=11 cusp inset
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) Crystal-Forbidden 4D $G_u \to e_{1u}\oplus e_{2u}$ JT Split",
        r"Volume-Preserving $D_{5d}$ Strain $\epsilon$",
        r"Shifted Quartet Energy $E - \bar{E}_{G_u}(\epsilon)$",
    )
    dk = d4[d4["subexp"] == "D4_KD_AKN_Gu_odd"]
    dz = d4[d4["subexp"] == "D4_0form_AKN"]
    eps_k = np.sort(dk["eps_strain"].unique())
    ek_mat = np.array([np.sort(dk[np.isclose(dk["eps_strain"], e)]["energy"].to_numpy())[:4] for e in eps_k])
    ek_rel = ek_mat - np.mean(ek_mat, axis=1, keepdims=True)
    eps_z = np.sort(dz["eps_strain"].unique())
    ez_mat = np.array([np.sort(dz[np.isclose(dz["eps_strain"], e)]["energy"].to_numpy())[:4] for e in eps_z])
    ez_rel = ez_mat - np.mean(ez_mat, axis=1, keepdims=True)
    for j in range(4):
        ax.plot(eps_k, ek_rel[:, j], "o-", color=C_BLUE, lw=1.7, ms=3.5, label=("Full-KD $G_u$" if j == 0 else None))
        ax.plot(eps_z, ez_rel[:, j], "--", color=C_VERM, lw=1.3, alpha=0.85, label=("0-form $G_u$" if j == 0 else None))
    ax.set_ylim(-0.075, 0.175)
    ax.axvline(0.0, color=C_MUTED, ls=":", lw=0.8)
    _leg(ax, loc="upper left", fontsize=7.1)

    ins4 = ax.inset_axes([0.58, 0.63, 0.38, 0.29])
    ins4.set_facecolor("#ffffff")
    ins4.patch.set_alpha(0.97)
    ins4.set_zorder(6)
    jk = dk.groupby("eps_strain")["dE_JT_N11"].first().sort_index()
    jz = dz.groupby("eps_strain")["dE_JT_N11"].first().sort_index()
    ins4.plot(jk.index, jk.to_numpy(), "o-", color=C_BLUE, lw=1.4, ms=3.0, label="KD")
    ins4.plot(jz.index, jz.to_numpy(), "--", color=C_VERM, lw=1.3, label="0-form")
    ins4.set_xticks([-0.08, 0.0, 0.08])
    ins4.set_xlabel(r"$\epsilon$", fontsize=6.4, labelpad=1.0)
    ins4.set_ylabel(r"$\Delta E_{\mathrm{JT}}$", fontsize=6.4, labelpad=1.0)
    ins4.set_title(r"$N_f=11$ JT cusp", fontsize=6.5, fontweight="bold", pad=2.0)
    ins4.tick_params(labelsize=6.5)
    ins4.grid(True, color=C_GRID, ls="--", lw=0.5)
    ins4.legend(loc="lower right", fontsize=5.8, frameon=True)

    out_path = FIG_DIR / "fig3_c20_optics_endohedral_jt.png"
    fig.savefig(out_path, dpi=300, facecolor="#ffffff")
    plt.close(fig)
    return out_path


def build_fig4() -> Path:
    """Fig 4: 6D phason parity dial & live Maxwell-KD optical gate on C_20 (Exp PD1-PD3)."""
    pd1 = pd.read_csv(CSV_DIR / "exp_pd1_phason_parity_dial_and_jt.csv")
    pd23 = pd.read_csv(CSV_DIR / "exp_pd2_pd3_live_phason_optical_gate.csv")
    spd = _summary_map("phason_c20_bridge_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0), dpi=300)
    fig.subplots_adjust(left=0.068, right=0.925, top=0.945, bottom=0.075, wspace=0.29, hspace=0.31)

    # (a) Exp PD1A: sin^2(phi) parity dial
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) 6D Phason $\sin^2\phi$ Parity Switch on $C_{20}$",
        r"Phason Parity Angle $\phi$ (deg)",
        r"Forbidden Dipole Strength $D^2$ (log)",
    )
    kd_ak = pd1[(pd1["subexp"] == "PD1A_KD") & (pd1["lattice"] == "AKN")].sort_values("phi_deg")
    kd_cu = pd1[(pd1["subexp"] == "PD1A_KD") & (pd1["lattice"] == "CUB")].sort_values("phi_deg")
    z_ak = pd1[(pd1["subexp"] == "PD1A_0form") & (pd1["lattice"] == "AKN")].sort_values("phi_deg")

    phi_k = kd_ak["phi_deg"].to_numpy()
    d_hg = kd_ak["D_HgAg"].to_numpy()
    d_gu = kd_ak["D_GuT1u"].to_numpy()
    phi_f = np.linspace(0.0, 180.0, 240)
    ak, bk, r2k = _fit_sin2(phi_k, d_hg)
    ag, bg, r2g = _fit_sin2(phi_k, d_gu)

    ax.plot(phi_k, d_hg, "o", color=C_BLUE, ms=5.3, label=r"KD $H_g\!\to\!A_g$ ($\lambda=0.30$)")
    ax.plot(phi_f, ak + bk * np.sin(np.radians(phi_f)) ** 2, "-", color=C_BLUE, lw=1.5)
    ax.plot(phi_k, d_gu, "s", color=C_VERM, ms=4.8, label=r"KD $G_u\!\to\!T_{1u}$ ($\lambda=0.30$)")
    ax.plot(phi_f, ag + bg * np.sin(np.radians(phi_f)) ** 2, "--", color=C_VERM, lw=1.3)
    ax.plot(z_ak["phi_deg"], z_ak["D_HgAg"], "^-", color=C_GREEN, lw=1.1, ms=4.8, label=r"0-form $H_g\!\to\!A_g$ ($\lambda=0.50$, sat.)")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 16.0)
    ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    _leg(ax, loc="lower right", fontsize=6.9)
    max_cub = float(kd_cu["D_HgAg"].max())
    ax.text(
        0.03,
        0.96,
        rf"KD $H_g$: ${spd[('PD1A_KD','HgAg_ON_over_OFF')]:.1f}\times$ ($R^2={r2k:.4f}$)" + "\n"
        + rf"KD $G_u$: ${spd[('PD1A_KD','GuT1u_ON_over_OFF')]:.1f}\times$ ($R^2={r2g:.4f}$)" + "\n"
        + rf"0-form: ${spd[('PD1A_0form','HgAg_ON_over_OFF')]:.0f}\times$ (non-pert.)" + "\n"
        + rf"Cubic KD null: ${_sci_tex(max_cub, 1)}$",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=6.9,
        bbox=BOX_KW,
    )

    # (b) Exp PD1B: Signed even-phason 4D G_u splitting
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) Zero-Strain Even-Phason ($\phi=0^\circ$) $G_u$ Split",
        r"Signed Even-Phason Amplitude $\lambda_{\mathrm{ph}}$",
        r"4D $G_u$ $2+2$ Gap $\Delta E_{2+2}$",
    )
    jt_k = pd1[pd1["subexp"] == "PD1B_KD_JT"].sort_values("lam_ph")
    jt_z = pd1[pd1["subexp"] == "PD1B_0form_JT"].sort_values("lam_ph")
    ax.plot(jt_k["lam_ph"], jt_k["Gu_22_gap"], "o-", color=C_BLUE, lw=1.8, ms=5.0, label=r"KD $G_u$ $2{+}2$ gap")
    ax.plot(jt_z["lam_ph"], jt_z["Gu_22_gap"], "s--", color=C_PURPLE, lw=1.5, ms=4.5, label=r"0-form $G_u$ $2{+}2$ gap")
    ax.axvline(0.0, color=C_MUTED, ls=":", lw=0.85)
    ax.set_ylim(-0.003, 0.075)

    ax_r = ax.twinx()
    ax_r.plot(jt_k["lam_ph"], jt_k["dJT_N11"] * 1e3, "^:", color=C_VERM, lw=1.6, ms=4.9, label=r"KD $\Delta E_{\mathrm{JT}}$ ($\times 10^{-3}$)")
    ax_r.set_ylim(-14.2, 2.5)
    ax_r.set_ylabel(r"KD $\Delta E_{\mathrm{JT}}(N=11)$ ($\times 10^{-3}$)", color=C_VERM, fontsize=8.8)
    ax_r.tick_params(axis="y", labelcolor=C_VERM, labelsize=8.0)
    ax_r.spines["right"].set_color(C_VERM)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=6.8, facecolor="#ffffff", edgecolor=C_BOX_ED, framealpha=0.94)

    # (c) Exp PD2: Live static phason gate (dynamic dipole beat)
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) PD2: Static Phason Optical Gate ($q=1.0$)",
        r"Time $t$",
        r"Dynamic Dipole Beat $|\mathbf{p}(t)-\mathbf{p}(0)|$",
    )
    for rid, lbl, col, ls in [
        ("PD2_odd90", r"Odd $90^\circ$ ON ($\max=0.360$)", C_BLUE, "-"),
        ("PD2_even0", r"Even $0^\circ$ OFF ($\max=0.039$)", C_GREEN, ":"),
        ("PD2_base", r"Baseline $\lambda=0$ ($\max=0.025$)", C_SLATE, "--"),
        ("PD2_gs90", r"Ground $A_g$ $90^\circ$ ($\Delta|p|=0$)", C_PURPLE, "-"),
    ]:
        s = pd23[pd23["run_id"] == rid].sort_values("t")
        ax.plot(s["t"], s["dp_mag"], color=col, ls=ls, lw=1.9, label=lbl)
    ax.set_ylim(-0.015, 0.44)
    _leg(ax, loc="upper left", fontsize=7.0)
    ax.text(
        0.97,
        0.52,
        rf"$90^\circ / 0^\circ$: ${spd[('PD2','odd90_over_even0_dp')]:.2f}\times$" + "\n"
        + rf"$90^\circ / \lambda{{=}}0$: ${spd[('PD2','odd90_over_base_dp')]:.2f}\times$" + "\n"
        + rf"$A_g$ static $|p_0|={spd[('PD2','gs90_max_p')]:.3f}$" + "\n"
        + rf"$A_g$ $E_{{\mathrm{{rad}}}}={_sci_tex(spd[('PD2','gs90_max_Erad')], 1)}$",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=6.9,
        bbox=BOX_KW,
    )

    # (d) Exp PD3: Dynamic mid-flight triggered gate
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) PD3: Mid-Flight Phason Trigger ($t \in [6, 10]$)",
        r"Time $t$",
        r"Dynamic Dipole Beat $|\mathbf{p}(t)-\mathbf{p}(0)|$",
    )
    trg = pd23[pd23["run_id"] == "PD3_triggered"].sort_values("t")
    hld = pd23[pd23["run_id"] == "PD3_hold"].sort_values("t")
    ax.axvspan(6.0, 10.0, color=C_AMBER, alpha=0.14, zorder=0, label=r"Ramp $[6, 10]$")
    ax.plot(trg["t"], trg["dp_mag"], "-", color=C_VERM, lw=2.0, label=r"Triggered ($0\to 0.30$)")
    ax.plot(hld["t"], hld["dp_mag"], "--", color=C_SLATE, lw=1.6, label=r"Hold ($\lambda\equiv 0$)")
    ax.set_ylim(-0.010, 0.24)
    ax_c2 = ax.twinx()
    ax_c2.plot(trg["t"], trg["lam_t"], ":", color=C_AMBER, lw=1.5)
    ax_c2.set_ylim(-0.02, 0.44)
    ax_c2.set_ylabel(r"Ramp $\lambda(t)$", color=C_AMBER, fontsize=8.8)
    ax_c2.tick_params(axis="y", labelcolor=C_AMBER, labelsize=8.0)
    ax_c2.spines["right"].set_color(C_AMBER)
    _leg(ax, loc="upper left", fontsize=7.0)
    ax.text(
        0.03,
        0.66,
        rf"Late ($t\!\geq\!10$): ${spd[('PD3','trg_over_hld_late_dp')]:.2f}\times$" + "\n"
        + rf"Gauss: ${_sci_tex(spd[('PD3','trg_max_gauss_err')], 2)}$" + "\n"
        + rf"$|d_2B|$: ${_sci_tex(spd[('PD3','trg_max_div_B')], 2)}$" + "\n"
        + rf"$|\Delta E_{{\mathrm{{led}}}}|$: ${_sci_tex(spd[('PD3','trg_max_dE_ledger')], 2)}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.7,
        bbox=BOX_KW,
        zorder=6,
    )

    out_path = FIG_DIR / "fig4_phason_parity_dial_gate.png"
    fig.savefig(out_path, dpi=300, facecolor="#ffffff")
    plt.close(fig)
    return out_path


def build_fig5() -> Path:
    """Fig 5: 6D re-tiling pumping, Berry holonomy, zero-E phason-fission & light emission."""
    ph1 = pd.read_csv(CSV_DIR / "exp_ph1_discrete_retiling_pumping.csv")
    ph2 = pd.read_csv(CSV_DIR / "exp_ph2_adiabatic_pump_and_berry.csv")
    ph34 = pd.read_csv(CSV_DIR / "exp_ph3_ph4_phason_fission_and_transduction.csv")
    sph = _summary_map("phason_reactions_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0), dpi=300)
    fig.subplots_adjust(left=0.068, right=0.925, top=0.945, bottom=0.075, wspace=0.29, hspace=0.31)

    # (a) Exp Ph1A + Ph2A inset
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) Discrete Re-Tiling Flips & Bragg Pumping",
        r"Phason Shift Progress $s$",
        r"Cumulative Tile Flips",
    )
    cas = ph1[ph1["subexp"] == "Ph1A_cascade"].sort_values("s")
    ax.step(cas["s"], cas["cum_flips"], where="post", color=C_BLUE, lw=2.0, label="Cumulative flips (176)")
    ax.set_ylim(-8.0, 232.0)
    ax_p = ax.twinx()
    ax_p.plot(cas["s"], cas["dx_pump"], "o", color=C_VERM, ms=3.8, label=r"$\Delta x_{\mathrm{pump}}(s)$")
    ax_p.plot(cas["s"], cas["exact_dx_target"], "-", color=C_VERM, lw=1.2, alpha=0.8)
    ax_p.set_ylim(-3.15, 0.95)
    ax_p.set_ylabel(r"Bragg Shift $\Delta x_{\mathrm{pump}}$", color=C_VERM, fontsize=8.8)
    ax_p.tick_params(axis="y", labelcolor=C_VERM, labelsize=8.0)
    ax_p.spines["right"].set_color(C_VERM)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_p.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.9, facecolor="#ffffff", edgecolor=C_BOX_ED, framealpha=0.94)

    ins1 = ax.inset_axes([0.56, 0.19, 0.40, 0.175])
    ins1.set_facecolor("#ffffff")
    ins1.patch.set_alpha(0.96)
    ins1.set_zorder(6)
    p2a = ph2[ph2["subexp"] == "Ph2A_AKN"].sort_values("param")
    p2c = ph2[ph2["subexp"] == "Ph2A_Cubic"].sort_values("param")
    ins1.plot(p2a["param"], p2a["dQ_0"], "-", color=C_GREEN, lw=1.6, label="AKN")
    ins1.plot(p2c["param"], p2c["dQ_0"], "--", color=C_SLATE, lw=1.2, label="Cub")
    ins1.set_xlabel(r"$\phi_{\mathrm{ph}}$", fontsize=6.5, labelpad=0.5)
    ins1.set_ylabel(r"$\Delta Q_0$", fontsize=6.5, labelpad=1.0)
    ins1.set_title(r"Ph2A charge pump", fontsize=6.5, fontweight="bold", pad=1.5)
    ins1.tick_params(labelsize=6.1)
    ins1.grid(True, color=C_GRID, ls="--", lw=0.5)
    ins1.legend(loc="upper right", fontsize=5.8, frameon=True)

    # (b) Exp Ph2B: 2D Berry holonomy vs R_w^2
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) 2D Closed Phason-Loop Berry Holonomy",
        r"Loop Area Parameter $R_w^2$",
        r"Berry Phase $|\gamma_{\mathrm{Berry}}|$ (rad)",
    )
    b_ak = ph2[ph2["subexp"] == "Ph2B_AKN_bias"].sort_values("R_w")
    b_tr = ph2[ph2["subexp"] == "Ph2B_AKN_TRS"].sort_values("R_w")
    b_cu = ph2[ph2["subexp"] == "Ph2B_Cubic_bias"].sort_values("R_w")
    rw2 = b_ak["R_w"].to_numpy() ** 2
    gam = np.abs(b_ak["gamma_Berry"].to_numpy())
    slope = float(np.dot(rw2, gam) / np.dot(rw2, rw2))
    rf = np.linspace(0.0, float(rw2.max()) * 1.04, 100)
    ax.plot(rf, slope * rf * 1e4, "-", color=C_SKY, lw=1.5, alpha=0.9, label=rf"Linear fit ($R^2={sph[('Ph2B','akn_Rw2_R2')]:.5f}$)")
    ax.plot(rw2, gam * 1e4, "o", color=C_BLUE, ms=5.8, label=r"AKN ($\Phi_0=0.08$)")
    ax.plot(b_tr["R_w"].to_numpy() ** 2, np.abs(b_tr["gamma_Berry"].to_numpy()) * 1e4, "s", color=C_GREEN, ms=4.8, label=r"AKN TRS ($\Phi_0 = 0, \gamma = 0$)")
    ax.plot(b_cu["R_w"].to_numpy() ** 2, np.abs(b_cu["gamma_Berry"].to_numpy()) * 1e4, "x", color=C_VERM, ms=5.8, mew=1.5, label=r"Cubic null ($\leq 4.8\times 10^{-16}$)")
    ax.set_ylabel(r"Berry Phase $|\gamma_{\mathrm{Berry}}|$ ($\times 10^{-4}$ rad)")
    _leg(ax, loc="upper left", fontsize=7.0)

    # (c) Exp Ph3A/B: Zero-E phason-fission action spectrum + d(t) inset
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) Zero-$E$ Resonant Phason-Fission ($E_{\mathrm{ext}}\equiv 0$)",
        r"Drive Frequency Ratio $\omega_{\mathrm{ph}} / \omega_0$",
        r"Max Unwrapped Separation $d_{\max}$",
    )
    w_ratios = [0.35, 0.55, 0.75, 0.90, 1.00, 1.25, 1.60, 2.00]
    d_peaks = [float(ph34[ph34["run_id"] == f"Ph3A_w{w:.2f}"]["d_unw"].max()) for w in w_ratios]
    w_peaks = [float(ph34[ph34["run_id"] == f"Ph3A_w{w:.2f}"]["W_phason"].iloc[-1]) for w in w_ratios]
    ax.plot(w_ratios, d_peaks, "o-", color=C_BLUE, lw=2.0, ms=5.5, label=r"$d_{\max}$ (1$\times$ power)")
    ax.set_ylim(1.5, 9.5)
    ax_w = ax.twinx()
    ax_w.plot(w_ratios, w_peaks, "s--", color=C_VERM, lw=1.6, ms=4.5, label=r"$W_{\mathrm{phason}}$")
    ax_w.set_ylim(-0.02, 0.62)
    ax_w.set_ylabel(r"Absorbed Phason Work $W_{\mathrm{ph}}$", color=C_VERM, fontsize=8.8)
    ax_w.tick_params(axis="y", labelcolor=C_VERM, labelsize=8.0)
    ax_w.spines["right"].set_color(C_VERM)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_w.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.9, facecolor="#ffffff", edgecolor=C_BOX_ED, framealpha=0.94)

    ins3 = ax.inset_axes([0.41, 0.52, 0.40, 0.39])
    ins3.set_facecolor("#ffffff")
    for rid, lbl, col, ls in [
        ("Ph3A_w0.90", r"$1\times$ res", C_BLUE, "-"),
        ("Ph3B_Blue_2.00_4x", r"$4\times$ blue", C_VERM, "--"),
        ("Ph3B_Cubic_Res", "Cubic", C_SLATE, ":"),
    ]:
        s = ph34[ph34["run_id"] == rid].sort_values("t")
        ins3.plot(s["t"], s["d_unw"], color=col, ls=ls, lw=1.4, label=lbl)
    ins3.set_xlabel(r"$t$", fontsize=6.4, labelpad=1.0)
    ins3.set_ylabel(r"$d(t)$", fontsize=6.4, labelpad=1.0)
    ins3.set_title(rf"Recoil: ${sph[('Ph3B','fvi_recoil_ratio')]:.1f}\times$", fontsize=6.5, fontweight="bold", pad=2.0)
    ins3.tick_params(labelsize=6.0)
    ins3.grid(True, color=C_GRID, ls="--", lw=0.5)
    ins3.legend(loc="upper left", fontsize=5.8, frameon=True)

    # (d) Exp Ph4A/B: Phason-to-photon transduction + q^2 inset
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) Live Phason-to-Photon Transduction ($E_{\mathrm{ext}}\equiv 0$)",
        r"Time $t$",
        r"Energy Change / Work",
    )
    p4 = ph34[ph34["run_id"] == "Ph4A_Res_Fission_BA"].sort_values("t")
    ax.plot(p4["t"], p4["W_phason"], "-", color=C_BLUE, lw=2.0, label=r"$W_{\mathrm{phason}}(t)$")
    ax.plot(p4["t"], p4["E_em_ind"], "-.", color=C_GREEN, lw=1.9, label=rf"$E_{{\mathrm{{EM}}}}(t)$ ({sph[('Ph4A','conversion_pct')]:.1f}%)")
    ax.plot(p4["t"], p4["E_em_ind"] * 3.0, ":", color=C_AMBER, lw=1.5, label=r"$3\times E_{\mathrm{EM}}(t)$")
    ax.plot(p4["t"], np.abs(p4["dE_ledger"]) * 100.0, "--", color=C_SLATE, lw=1.2, label=r"$100\times|\Delta E_{\mathrm{led}}|$")
    ax.text(
        0.97,
        0.66,
        rf"Cubic ($\mathbf{{x}}_\perp\!\equiv\!0$) null:" + "\n"
        + rf"$E_{{\mathrm{{EM}}}} = {_sci_tex(sph[('Ph4D','cubic_E_em_max')], 2)}$",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=6.8,
        bbox=BOX_KW,
    )
    ax.set_ylim(-0.032, 0.310)
    _leg(ax, loc="upper left", fontsize=6.9)

    ins4 = ax.inset_axes([0.09, 0.36, 0.29, 0.28])
    ins4.set_facecolor("#ffffff")
    ins4.patch.set_alpha(0.97)
    ins4.set_zorder(6)
    qs = [0.0, 0.5, 1.0, 1.5]
    ems = [float(ph34[ph34["run_id"] == f"Ph4B_Sub_q{q:.1f}"]["E_em_ind"].max()) for q in qs]
    q2 = np.array(qs) ** 2
    ins4.plot(q2, np.array(ems) * 1e2, "o-", color=C_VERM, lw=1.5, ms=4.0)
    ins4.set_xlabel(r"$q^2$", fontsize=6.5, labelpad=1.0)
    ins4.set_ylabel(r"$E_{\mathrm{EM}}\ (\times 10^{-2})$", fontsize=6.3, labelpad=1.0)
    ins4.set_title(rf"$q^2$ scaling ($R^2={sph[('Ph4B','larmor_q2_R2')]:.4f}$)", fontsize=6.4, fontweight="bold", pad=2.0)
    ins4.tick_params(labelsize=6.0)
    ins4.grid(True, color=C_GRID, ls="--", lw=0.5)

    out_path = FIG_DIR / "fig5_phason_pumping_fission_light.png"
    fig.savefig(out_path, dpi=300, facecolor="#ffffff")
    plt.close(fig)
    return out_path


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _apply_pub_style()
    builders = [build_fig1, build_fig2, build_fig3, build_fig4, build_fig5]
    for fn in builders:
        path = fn()
        print(f"Wrote {path.relative_to(REPO_ROOT)} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
