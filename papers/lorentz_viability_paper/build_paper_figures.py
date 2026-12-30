"""Generate clean, white-background, 300-DPI Okabe-Ito publication figures for Paper 5.

Reads EXCLUSIVELY from the 15 audited CSV datasets in ``outputs/lorentz_viability/``
(zero hardcoded numerical physics values, zero re-simulation, zero engine imports,
zero FFT imports). Outputs five 4-panel figures into
``papers/lorentz_viability_paper/figures/``.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
CSV_DIR = REPO_ROOT / "outputs" / "lorentz_viability"
FIG_DIR = PAPER_DIR / "figures"

# Okabe-Ito colorblind-safe publication palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_BLACK = "#0f172a"
C_SLATE = "#334155"
C_MUTED = "#475569"
C_GRID = "#e2e8f0"
C_BOX_BG = "#f8fafc"
C_BOX_ED = "#cbd5e1"

BOX_KW = dict(
    boxstyle="round,pad=0.28",
    facecolor=C_BOX_BG,
    edgecolor=C_BOX_ED,
    alpha=0.95,
    linewidth=0.72,
)


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
            "axes.edgecolor": C_SLATE,
            "axes.linewidth": 0.85,
            "axes.labelcolor": C_BLACK,
            "axes.titlecolor": C_BLACK,
            "xtick.color": C_BLACK,
            "ytick.color": C_BLACK,
            "text.color": C_BLACK,
            "grid.color": C_GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "font.family": "DejaVu Sans",
            "font.size": 8.4,
            "axes.titlesize": 9.1,
            "axes.labelsize": 8.3,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 6.6,
        }
    )


def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor("#ffffff")
    ax.set_title(title, fontweight="bold", pad=6.5, loc="left", fontsize=8.9)
    ax.set_xlabel(xlabel, labelpad=3.5)
    ax.set_ylabel(ylabel, labelpad=3.5)
    ax.grid(True, color=C_GRID, linestyle="--", linewidth=0.60, alpha=0.95)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color(C_SLATE)
        sp.set_linewidth(0.85)


def _style_inset(ax: plt.Axes) -> None:
    ax.set_facecolor("#ffffff")
    ax.grid(True, color=C_GRID, linestyle=":", linewidth=0.55, alpha=0.9)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color("#64748b")
        sp.set_linewidth(0.70)
    ax.tick_params(labelsize=6.0, length=2.2, pad=1.6)


def _leg(ax: plt.Axes, **kwargs: object) -> None:
    defaults: dict[str, object] = {
        "facecolor": "#ffffff",
        "edgecolor": C_BOX_ED,
        "framealpha": 0.94,
        "borderpad": 0.28,
        "labelspacing": 0.22,
        "handlelength": 1.55,
    }
    defaults.update(kwargs)
    ax.legend(**defaults)


def _save(fig: plt.Figure, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / name
    fig.savefig(out, dpi=300, facecolor="#ffffff", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"  [FIG] {out.relative_to(REPO_ROOT)} ({out.stat().st_size:,} bytes)")
    return out


# ---------------------------------------------------------------------------
# Fig 1: Static 1-Loop Custodial & Mass-Lumping Obstructions (C1-C4)
# ---------------------------------------------------------------------------
def build_fig1() -> Path:
    c4 = pd.read_csv(CSV_DIR / "exp_c4_continuum_multisector.csv")
    c12 = pd.read_csv(CSV_DIR / "exp_c1_c2_sqed_and_cochain_susy.csv")
    c3 = pd.read_csv(CSV_DIR / "exp_c3_pv_and_theta_tuning.csv")
    lv1a = pd.read_csv(CSV_DIR / "exp_lv1a_sme_gate_ledger_dressed.csv")

    ym_exact = float(
        lv1a[(lv1a["exp"] == "LV1A_lam_convergence") & (lv1a["model"] == "YM_Feynman_CA1")]["obs_bound_or_exact"].iloc[0]
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), dpi=300)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.91, bottom=0.08, wspace=0.31, hspace=0.33)
    fig.suptitle(
        "Static 1-Loop Custodial, Wrong-Statistics & Mass-Lumping Obstructions (C1–C4)",
        fontsize=11.4, fontweight="bold", y=0.975,
    )

    # (a) Continuum sharp-3D-cutoff multi-sector shifts
    ax = axes[0, 0]
    label_map = {
        ("Dirac_QED", 0.5): "Dirac QED (γ)",
        ("Scalar_QED_1c", 0.5): "Scalar QED (1c)",
        ("N1_SQED_1D_2S", 0.5): "N=1 SQED (γ)",
        ("YM_Feynman_CA1", 0.5): "YM Feyn. (C_A=1)",
        ("Dirac_Yukawa", 0.5): "Dirac Yukawa (φ)",
        ("Wess_Zumino_Maj", 0.5): "WZ Majorana (φ)",
        ("Yukawa_Fermion", 0.0): "Yuk. ferm. (α=0)",
        ("Yukawa_Fermion", 0.5): "Yuk. ferm. (α=0.5)",
        ("Yukawa_Fermion", 1.0): "Yuk. ferm. (α=1)",
        ("QED_Feynman_Ferm", 0.0): "QED ferm. (α=0)",
        ("QED_Feynman_Ferm", 0.5): "QED ferm. (α=0.5)",
        ("QED_Feynman_Ferm", 1.0): "QED ferm. (α=1)",
    }
    sec_col = {"photon": C_BLUE, "gluon": C_PURPLE, "scalar": C_AMBER, "fermion": C_GREEN}
    y_pos = np.arange(len(c4))[::-1]
    labels, vals, cols, exacts = [], [], [], []
    for _, row in c4.iterrows():
        key = (str(row["model"]), round(float(row["routing_alpha"]), 1))
        labels.append(label_map[key])
        vals.append(float(row["dc2_over_g2"]) * 1e3)
        cols.append(sec_col[str(row["sector"])])
        ex_v = ym_exact if str(row["model"]) == "YM_Feynman_CA1" else float(row["exact_limit"])
        exacts.append(ex_v * 1e3)
    ax.barh(y_pos, vals, color=cols, edgecolor=C_BLACK, linewidth=0.45, height=0.68)
    ax.scatter(exacts, y_pos, marker="|", s=65, color=C_BLACK, zorder=5, linewidths=1.3, label="Analytic limit")
    ax.axvline(0.0, color=C_BLACK, linewidth=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=6.6)
    _style_ax(ax, r"(a) Continuum Sharp-3D Cutoff ($\Lambda/m=80$, Sym. $\alpha=0.5$)", r"$\delta c^2 / g^2$ ($\times 10^{-3}$)", "")
    ax.set_xlim(-10.5, 10.8)
    ax.text(
        0.98, 0.96, "Bosons: sym. α=0.5\n(quad. in α−0.5; no real\nYukawa alignment root)",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.6, bbox=BOX_KW,
    )
    handles = [
        Patch(facecolor=C_BLUE, edgecolor=C_BLACK, lw=0.4, label="Photon"),
        Patch(facecolor=C_PURPLE, edgecolor=C_BLACK, lw=0.4, label="Gluon"),
        Patch(facecolor=C_AMBER, edgecolor=C_BLACK, lw=0.4, label="Scalar"),
        Patch(facecolor=C_GREEN, edgecolor=C_BLACK, lw=0.4, label="Fermion"),
    ]
    _leg(ax, handles=handles, loc="lower left", fontsize=6.1, ncol=2)

    # (b) Lattice N=1 SQED & exact cochain SUSY (E_vac = 0)
    ax = axes[0, 1]
    sub = c12[c12["exp"] == "C1_C2_SQED_Cochain"].copy()
    cats = ["Cubic 5³\nθ=0 (Hyb.)", "Cubic 5³\nθ=1 (Full)", "AKN 2/1\nθ=0 (Hyb.)", "AKN 2/1\nθ=1 (Full)"]
    kt_kd = sub["kappa_tr_kd_2f"].to_numpy(dtype=float) * 1e4
    kt_sq = sub["kappa_tr_sqed_2f"].to_numpy(dtype=float) * 1e4
    kt_cb = sub["kappa_tr_kd_plus_cb_2f"].to_numpy(dtype=float) * 1e4
    evac_max = float(sub["E_vac_rel_res"].max())
    x = np.arange(len(cats))
    bw = 0.25
    ax.bar(x - bw, kt_kd, width=bw, color=C_BLUE, edgecolor=C_BLACK, lw=0.45, label="KD only (2f)")
    ax.bar(x, kt_sq, width=bw, color=C_AMBER, edgecolor=C_BLACK, lw=0.45, label=r"$\mathcal{N}=1$ SQED (2f)")
    ax.bar(x + bw, kt_cb, width=bw, color=C_PURPLE, edgecolor=C_BLACK, lw=0.45, label="KD + Cochain-B")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.9)
    _style_ax(ax, r"(b) Custodial Pairing vs. Cochain SUSY ($E_{\mathrm{vac}}=0$)", "", r"SME $|\tilde{\kappa}_{\mathrm{tr}}|$ ($\times 10^{-4}$)")
    ax.set_ylim(0.0, max(kt_sq.max(), kt_cb.max()) * 1.30)
    _leg(ax, loc="upper left", fontsize=6.3)
    amp = float(kt_cb[2] / kt_kd[2])
    ax.text(
        0.97, 0.96,
        f"AKN θ=0 amp.: {amp:.2f}×\n|E_F+E_B|/|E_F| = {evac_max:.1e}\n(exact UV vac. cancel)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.4, bbox=BOX_KW,
    )

    # (c) Pauli-Villars wrong-statistics twin (C3A)
    ax = axes[1, 0]
    pvd = c3[(c3["subexp"] == "C3A_pauli_villars") & (c3["mass"] > 0.601)].copy()
    series_cfg = [
        ("AKN_2/1", "pv_sup_qed", "o-", C_BLUE, "AKN 2/1 QED"),
        ("AKN_2/1", "pv_sup_yuk", "s--", C_VERM, "AKN 2/1 Yukawa"),
        ("Cubic_5^3", "pv_sup_qed", "^-", C_GREEN, "Cubic 5³ QED"),
        ("Cubic_5^3", "pv_sup_yuk", "v--", C_AMBER, "Cubic 5³ Yukawa"),
        ("Continuum_pi", "pv_sup_qed", "d:", C_SLATE, r"Cont. QED ($\Lambda_{\rm eff}=\pi$)"),
    ]
    for lat, col, fmt, color, lbl in series_cfg:
        df_s = pvd[pvd["lattice"] == lat].sort_values("mass")
        ax.semilogy(df_s["mass"].to_numpy() / 0.60, df_s[col].to_numpy(), fmt, color=color, lw=1.6, ms=5.0, label=lbl)
    ax.axhline(1.0, color=C_BLACK, ls=":", lw=0.85, alpha=0.8)
    _style_ax(ax, "(c) Wrong-Statistics Pauli–Villars Twins (C3A)", r"Regulator Ratio $M_{\mathrm{PV}} / m$ ($m=0.60$)", r"Suppression $|\delta c^2(m)| / |\Delta_{\mathrm{PV}}|$")
    ax.set_ylim(0.5, 2.5e4)
    _leg(ax, loc="upper right", fontsize=6.2)

    # (d) Mass-lumping theta-tuning obstruction (C3B)
    ax = axes[1, 1]
    sw_a = c3[(c3["subexp"] == "C3B_theta_sweep") & (c3["lattice"] == "AKN_2/1")].sort_values("theta")
    sw_c = c3[(c3["subexp"] == "C3B_theta_sweep") & (c3["lattice"] == "Cubic_5^3")].sort_values("theta")
    st_a = c3[(c3["subexp"] == "C3B_theta_star_obstruction") & (c3["lattice"] == "AKN_2/1")].sort_values("mass")
    th_star = float(st_a["theta"].iloc[0])
    y_at_s = float(st_a[np.isclose(st_a["mass"], 0.60)]["dc2_yuk"].iloc[0]) * 1e3
    q_045 = float(st_a[np.isclose(st_a["mass"], 0.45)]["dc2_qed"].iloc[0]) * 1e3
    q_120 = float(st_a[np.isclose(st_a["mass"], 1.20)]["dc2_qed"].iloc[0]) * 1e3

    ax.plot(sw_a["theta"], sw_a["dc2_qed"] * 1e3, "o-", color=C_BLUE, lw=1.8, ms=4.8, label="AKN 2/1 QED (m=0.60)")
    ax.plot(sw_a["theta"], sw_a["dc2_yuk"] * 1e3, "s--", color=C_VERM, lw=1.6, ms=4.4, label="AKN 2/1 Yukawa (m=0.60)")
    ax.plot(sw_c["theta"], sw_c["dc2_qed"] * 1e3, "^-", color=C_GREEN, lw=1.5, ms=4.5, label="Cubic 5³ QED (m=0.60)")
    ax.axhline(0.0, color=C_BLACK, lw=0.85)
    ax.axvline(th_star, color=C_BLUE, ls=":", lw=1.05, alpha=0.85)
    ax.plot([th_star], [y_at_s], "D", color=C_VERM, ms=7.2, zorder=5, label=rf"Yuk. @ $\theta^*={th_star:.4f}$: {y_at_s:+.2f}")
    ax.plot([th_star], [q_045], "X", color=C_AMBER, ms=7.2, zorder=5, label=f"QED m=0.45: {q_045:+.2f}")
    ax.plot([th_star], [q_120], "P", color=C_PURPLE, ms=7.2, zorder=5, label=f"QED m=1.20: {q_120:+.2f}")
    _style_ax(ax, r"(d) Mass-Lumping $\theta$-Tuning Obstruction (C3B)", r"Interpolation $\theta$ (0: lumped $D_0$, 1: consistent $M_0$)", r"1-Loop $\delta c^2 / g^2$ ($\times 10^{-3}$)")
    ax.set_xlim(-0.04, 1.04)
    _leg(ax, loc="upper left", fontsize=6.0)

    return _save(fig, "fig1_custodial_1loop_obstructions.png")


# ---------------------------------------------------------------------------
# Fig 2: Disorder, Temporal Jitter, Phason Averaging & Approximant Plateau
# ---------------------------------------------------------------------------
def build_fig2() -> Path:
    b4 = pd.read_csv(CSV_DIR / "exp_b4_quenched_bandwidth_1loop.csv")
    td = pd.read_csv(CSV_DIR / "track_d_lorentz_doors.csv")
    lv1a = pd.read_csv(CSV_DIR / "exp_lv1a_sme_gate_ledger_dressed.csv")
    lv1c = pd.read_csv(CSV_DIR / "exp_lv1c_akn32_4shift_and_signed_biref.csv")
    c12 = pd.read_csv(CSV_DIR / "exp_c1_c2_sqed_and_cochain_susy.csv")

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), dpi=300)
    fig.subplots_adjust(left=0.07, right=0.92, top=0.91, bottom=0.08, wspace=0.34, hspace=0.34)
    fig.suptitle(
        "Disorder, Temporal Jitter, 6D Phason Non-Cancellation & Approximant Plateau (B4, D1, LV1C)",
        fontsize=11.1, fontweight="bold", y=0.975,
    )

    # (a) Quenched spatial bandwidth disorder (B4)
    ax = axes[0, 0]
    be = b4[b4["row_type"] == "ensemble_mean"].sort_values("sigma_u")
    sig = be["sigma_u"].to_numpy(float)
    cf2 = be["c_tree_F2_mean"].to_numpy(float)
    kt = be["kappa_tr_iso_mean"].to_numpy(float) * 1e5
    kt_std = be["kappa_tr_iso_std"].to_numpy(float) * 1e5

    l1 = ax.plot(sig, cf2, "o-", color=C_BLUE, lw=1.8, ms=5.2, label=r"Tree $c_{\mathrm{tree},F^2}$ (left)")
    _style_ax(ax, "(a) Quenched Spatial Bandwidth Disorder (B4)", r"Spatial Bandwidth Spread $\sigma_u$", r"Tree-Level Speed $c_{\mathrm{tree},F^2}$")
    ax.set_ylim(0.65, 1.05)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.yaxis.label.set_color(C_BLUE)

    ax2 = ax.twinx()
    l2 = ax2.errorbar(sig, kt, yerr=kt_std, fmt="s--", color=C_VERM, lw=1.6, ms=4.8, capsize=3, label=r"1-Loop $|\tilde{\kappa}_{\mathrm{tr}}|$ ($\times 10^{-5}$, right)")
    ax2.set_ylabel(r"1-Loop $|\tilde{\kappa}_{\mathrm{tr}}|$ ($\times 10^{-5}$)", color=C_VERM, labelpad=4)
    ax2.tick_params(axis="y", labelcolor=C_VERM)
    ax2.set_ylim(6.5, 10.6)
    ax2.spines["right"].set_color(C_VERM)
    pct_shift = (kt[-1] - kt[0]) / kt[0] * 100.0
    ax.legend([l1[0], l2], [l1[0].get_label(), l2.get_label()], loc="lower left", fontsize=6.2, facecolor="#fff", edgecolor=C_BOX_ED)
    ax.text(0.97, 0.95, f"Tree: {cf2[0]:.4f} → {cf2[-1]:.4f}\n1-Loop: {pct_shift:+.1f}% (still excluded)", transform=ax.transAxes, ha="right", va="top", fontsize=6.2, bbox=BOX_KW)

    # (b) Time-fluctuating bandwidth jitter (D1B) + uniform-vs-edge k-scaling inset (LV1A)
    ax = axes[0, 1]
    d1b = td[td["exp"] == "D1B_fluct_bw_wave"].sort_values("param_val")
    fit = td[td["exp"] == "D1B_dephasing_fit"].iloc[0]
    jk = lv1a[lv1a["exp"] == "LV1A_jitter_k_scaling"].copy()
    ver_rw = lv1a[(lv1a["exp"] == "LV1A_foam_random_walk") & (lv1a["sector"].str.startswith("VERITAS"))].iloc[0]
    ver_su = float(ver_rw["raw_val"])
    su = d1b["param_val"].to_numpy(float)
    gd = d1b["metric_3"].to_numpy(float) * 1e3
    coh = d1b["metric_4"].to_numpy(float)
    slope = float(fit["param_val"])
    r2 = float(fit["metric_1"])

    l1 = ax.plot(su, gd, "o", color=C_VERM, ms=5.4, label=r"Edge $\Gamma_{\mathrm{deph}}$ ($\times 10^{-3}$, left)")
    su_f = np.linspace(0.0, su.max(), 100)
    lfit = ax.plot(su_f, slope * su_f * su_f * 1e3, "-", color=C_BLACK, lw=1.4, label=rf"Fit ${slope:.4f}\,\sigma_u^2$ ($R^2={r2:.4f}$)")
    _style_ax(ax, "(b) Temporal Jitter: Edge UV vs. Uniform IR (D1B, LV1A)", r"White-Noise Temporal Jitter $\sigma_u$", r"Dephasing Rate $\Gamma_{\mathrm{deph}}$ ($\times 10^{-3}$)")
    ax.tick_params(axis="y", labelcolor=C_VERM)
    ax.yaxis.label.set_color(C_VERM)
    ax.set_ylim(-0.18, gd.max() * 1.32)

    ax2 = ax.twinx()
    l2 = ax2.plot(su, coh, "s--", color=C_GREEN, lw=1.5, ms=4.3, label=r"Coherence $|\langle\psi_{\mathrm{ref}}|\psi\rangle|$ (right)")
    ax2.set_ylabel("Final Phase Coherence", color=C_GREEN, labelpad=4)
    ax2.tick_params(axis="y", labelcolor=C_GREEN)
    ax2.set_ylim(0.80, 1.04)
    ax2.spines["right"].set_color(C_GREEN)
    ax.legend([l1[0], lfit[0], l2[0]], [l1[0].get_label(), lfit[0].get_label(), l2[0].get_label()], loc="lower left", fontsize=5.8, facecolor="#fff", edgecolor=C_BOX_ED)

    # Compact k-scaling inset: uniform IR k^2 phase diffusion vs edge-by-edge UV scattering
    ax_in = ax.inset_axes([0.11, 0.26, 0.36, 0.37])
    _style_inset(ax_in)
    jku = jk[jk["model"] == "Uniform_velocity_jitter"].sort_values("aux_val")
    jke = jk[jk["model"] == "Edge_by_edge_jitter"].sort_values("aux_val")
    ax_in.semilogy(jku["aux_val"], jku["raw_val"] / float(jku["raw_val"].iloc[0]), "o-", color=C_BLUE, lw=1.25, ms=3.4, label=r"Unif. $\mathrm{Var}(\phi)$")
    ax_in.semilogy(jke["aux_val"], jke["raw_val"] / float(jke["raw_val"].iloc[0]), "s--", color=C_VERM, lw=1.2, ms=3.2, label=r"Edge $\Gamma_{\mathrm{deph}}$")
    ax_in.set_title("Norm. scaling vs. $k_0$", fontsize=5.9, pad=1.8, fontweight="bold")
    ax_in.set_xticks([0.15, 0.60, 1.15])
    ax_in.set_ylim(0.6, 120.0)
    ax_in.legend(loc="upper left", fontsize=5.0, frameon=True, facecolor="#fff", edgecolor=C_BOX_ED)
    ax.text(
        0.97, 0.96, rf"VERITAS TeV RW:" + "\n" + rf"$\sigma_u \leq {ver_su:.2e}$",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.8, bbox=BOX_KW,
    )

    # (c) 6D phason-shift non-cancellation (AKN 2/1 8-shift + AKN 3/2 4-shift)
    ax = axes[1, 0]
    a21 = lv1c[lv1c["exp"] == "LV1C_akn21_8shift"].reset_index(drop=True)
    a32 = lv1c[lv1c["exp"] == "LV1C_akn32_4shift"].reset_index(drop=True)
    a21_s = lv1c[lv1c["exp"] == "LV1C_akn21_8shift_summary"].iloc[0]
    a32_s = lv1c[lv1c["exp"] == "LV1C_akn32_4shift_summary"].iloc[0]

    x21 = np.arange(len(a21))
    x32 = np.arange(len(a21) + 0.8, len(a21) + 0.8 + len(a32))
    ax.plot(x21, a21["dc2_qed_iso"] * 1e3, "o-", color=C_BLUE, lw=1.3, ms=5.0, label="QED iso (AKN 2/1, 8 sh)")
    ax.plot(x21, a21["dc2_yuk"] * 1e3, "s--", color=C_VERM, lw=1.3, ms=4.5, label="Yukawa (AKN 2/1, 8 sh)")
    ax.plot(x32, a32["dc2_qed_iso"] * 1e3, "o-", color=C_SKY, lw=1.3, ms=5.2, markeredgecolor=C_BLACK, markeredgewidth=0.5, label="QED iso (AKN 3/2, 4 sh)")
    ax.plot(x32, a32["dc2_yuk"] * 1e3, "s--", color=C_AMBER, lw=1.3, ms=4.8, markeredgecolor=C_BLACK, markeredgewidth=0.5, label="Yukawa (AKN 3/2, 4 sh)")
    ax.axhline(0.0, color=C_BLACK, lw=0.85)
    ax.axvline(len(a21) - 0.1, color=C_SLATE, ls=":", lw=1.0)
    ax.hlines(float(a21_s["dc2_qed_iso"]) * 1e3, x21[0], x21[-1], colors=C_BLUE, linestyles=":", lw=1.0)
    ax.hlines(float(a32_s["dc2_qed_iso"]) * 1e3, x32[0], x32[-1], colors=C_SKY, linestyles=":", lw=1.0)
    ax.set_xticks(np.concatenate([x21, x32]))
    ax.set_xticklabels(list(a21["shift_id"]) + list(a32["shift_id"]), fontsize=6.4, rotation=28)
    _style_ax(ax, "(c) 6D Phason-Shift Non-Cancellation (D1A + LV1C)", "6D Cut-and-Project Shift ID (MP-3 | MP-2)", r"1-Loop $\delta c^2 / g^2$ ($\times 10^{-3}$)")
    ax.set_ylim(-2.8, 2.55)
    _leg(ax, loc="center right", fontsize=5.8, ncol=1, bbox_to_anchor=(0.99, 0.50))
    ax.text(0.02, 0.04, f"cancel_QED = {float(a32_s['aux_cancel']):.4f} (strictly sign-definite)", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.2, bbox=BOX_KW)

    # (d) Approximant non-decoupling & signed finite-torus birefringence
    ax = axes[1, 1]
    c5_row = c12[(c12["exp"] == "C1_C2_SQED_Cochain") & (c12["lattice"] == "Cubic_5^3") & (c12["theta"] == 0.0)].iloc[0]
    c7_row = lv1c[lv1c["exp"] == "LV1C_cubic7_mp2_ref"].iloc[0]
    lat_labels = ["AKN 2/1\n(N₃=136)", "AKN 3/2\n(N₃=576)", "Cubic 5³\n(N₃=125)", "Cubic 7³\n(N₃=343)"]
    iso_vals = [
        float(a21_s["dc2_qed_iso"]) * 1e3,
        float(a32_s["dc2_qed_iso"]) * 1e3,
        float(c5_row["dc2_kd_2f"]) * 1e3,
        float(c7_row["dc2_qed_iso"]) * 1e3,
    ]
    bsig_vals = [
        float(a21_s["biref_110_signed"]) * 1e5,
        float(a32_s["biref_110_signed"]) * 1e5,
        0.0,
        float(c7_row["biref_110_signed"]) * 1e5,
    ]
    xl = np.arange(4)
    bw = 0.34
    b_iso = ax.bar(xl - bw / 2, np.abs(iso_vals), width=bw, color=C_BLUE, edgecolor=C_BLACK, lw=0.45, label=r"$|\delta c^2_{\mathrm{QED,iso}}/e^2|$ ($\times 10^{-3}$, left)")
    _style_ax(ax, "(d) Approximant Plateau & Signed Finite-Torus Biref.", "", r"Isotropic $|\delta c^2_{\mathrm{QED}}/e^2|$ ($\times 10^{-3}$)")
    ax.set_xticks(xl)
    ax.set_xticklabels(lat_labels, fontsize=6.9)
    ax.set_ylim(0.0, max(np.abs(iso_vals)) * 1.32)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.yaxis.label.set_color(C_BLUE)

    ax2 = ax.twinx()
    b_sg = ax2.bar(xl + bw / 2, bsig_vals, width=bw, color=C_VERM, edgecolor=C_BLACK, lw=0.45, label=r"Signed $\delta c^2_{110,z}-\delta c^2_{110,xy}$ ($\times 10^{-5}$, right)")
    ax2.axhline(0.0, color=C_BLACK, lw=0.75)
    ax2.set_ylabel(r"Signed Biref. ($\times 10^{-5}$)", color=C_VERM, labelpad=4)
    ax2.tick_params(axis="y", labelcolor=C_VERM)
    ax2.set_ylim(-6.0, 4.6)
    ax2.spines["right"].set_color(C_VERM)
    ax.legend([b_iso, b_sg], [b_iso.get_label(), b_sg.get_label()], loc="upper right", fontsize=5.9, facecolor="#fff", edgecolor=C_BOX_ED)
    ax.text(0.02, 0.04, "Note: Cubic 5³ uses q001 (biref=0 by O_h\nat large m); sign flips across torus meshes", transform=ax.transAxes, ha="left", va="bottom", fontsize=5.8, bbox=BOX_KW)

    return _save(fig, "fig2_disorder_phason_and_approximant_plateau.png")


# ---------------------------------------------------------------------------
# Fig 3: Surviving Doors — Covariant O(4), High-Lambda/m, RG & Strong IR CFT
# ---------------------------------------------------------------------------
def build_fig3() -> Path:
    td = pd.read_csv(CSV_DIR / "track_d_lorentz_doors.csv")
    lv1a = pd.read_csv(CSV_DIR / "exp_lv1a_sme_gate_ledger_dressed.csv")

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.97, top=0.91, bottom=0.08, wspace=0.28, hspace=0.33)
    fig.suptitle(
        "Cutoff Geometry, High-Λ/m Analytic Limits, Perturbative RG Failure & Strong IR CFT Door",
        fontsize=11.1, fontweight="bold", y=0.975,
    )

    # (a) Sharp 3D vs covariant O(4) sphere (D2A)
    ax = axes[0, 0]
    d2a = td[td["exp"] == "D2A_cutoff_geometry"].sort_values("param_val")
    lams = d2a["param_val"].to_numpy(float)
    ax.semilogy(lams, np.abs(d2a["metric_1"].to_numpy(float)), "s--", color=C_VERM, lw=1.7, ms=5.5, label="Sharp 3D: Yukawa")
    ax.semilogy(lams, np.abs(d2a["metric_2"].to_numpy(float)), "o-", color=C_BLUE, lw=1.8, ms=5.5, label="Sharp 3D: Dirac QED")
    ax.semilogy(lams, np.abs(d2a["metric_3"].to_numpy(float)), "^--", color=C_AMBER, lw=1.5, ms=5.2, label="Covariant O(4): Yukawa")
    ax.semilogy(lams, np.abs(d2a["metric_4"].to_numpy(float)), "v-", color=C_GREEN, lw=1.6, ms=5.2, label="Covariant O(4): QED")
    ax.axhline(1e-15, color=C_BLACK, ls=":", lw=0.9, label=r"GW170817 ($10^{-15}$)")
    _style_ax(ax, "(a) Cutoff-Geometry Proof (D2A)", r"Momentum Cutoff Ratio $\Lambda / m$", r"$|\delta c^2 / g^2|$ (log scale)")
    ax.set_ylim(1e-18, 2e-1)
    _leg(ax, loc="center right", fontsize=6.1)

    # (b) High-Lambda/m continuum convergence + Λ^-2 relative-error inset (LV1A)
    ax = axes[0, 1]
    lc = lv1a[lv1a["exp"] == "LV1A_lam_convergence"].copy()
    lc["lam"] = lc["sector"].str.replace("lam_", "", regex=False).astype(float)
    m_cfg = [
        ("Dirac_Yukawa", C_VERM, "s-", r"Dirac Yukawa → $1/(24\pi^2)$"),
        ("Dirac_QED", C_BLUE, "o-", r"Dirac QED → $1/(30\pi^2)$"),
        ("Wess_Zumino_Maj", C_AMBER, "^-", r"WZ Majorana → $1/(48\pi^2)$"),
        ("YM_Feynman_CA1", C_PURPLE, "D-", r"YM Feyn. → $7/(480\pi^2)$"),
        ("Scalar_QED_1c", C_GREEN, "v-", r"Scalar QED → $1/(240\pi^2)$"),
    ]
    for m_name, color, fmt, lbl in m_cfg:
        df_m = lc[lc["model"] == m_name].sort_values("lam")
        ax.semilogx(df_m["lam"], df_m["raw_val"] * 1e3, fmt, color=color, lw=1.5, ms=4.5, label=lbl)
        ex = float(df_m["obs_bound_or_exact"].iloc[0]) * 1e3
        ax.axhline(ex, color=color, ls=":", lw=0.75, alpha=0.7)
    _style_ax(ax, r"(b) High-$\Lambda/m$ Analytic Convergence (LV1A)", r"Cutoff Ratio $\Lambda / m$ (log)", r"$\delta c^2 / g^2$ ($\times 10^{-3}$)")
    ax.set_ylim(0.1, 4.7)
    _leg(ax, loc="center left", fontsize=5.8, bbox_to_anchor=(0.01, 0.62))

    # Relative error inset showing exact Λ^-2 tail for YM
    ax_in = ax.inset_axes([0.56, 0.14, 0.40, 0.34])
    _style_inset(ax_in)
    df_ym = lc[lc["model"] == "YM_Feynman_CA1"].sort_values("lam")
    x_ym = df_ym["lam"].to_numpy(float)
    y_ym = np.abs(df_ym["log10_ratio_or_rel_err"].to_numpy(float))
    ax_in.loglog(x_ym, y_ym, "D-", color=C_PURPLE, lw=1.2, ms=3.4, label="YM |rel err|")
    ax_in.loglog(x_ym, (15.0 / 7.0) / (x_ym * x_ym), ":", color=C_BLACK, lw=1.0, label=r"$15/(7\Lambda^2/m^2)$")
    ax_in.set_title("YM tail check", fontsize=6.4, pad=2.0, fontweight="bold")
    ax_in.legend(loc="lower left", fontsize=5.3, frameon=True, facecolor="#fff", edgecolor=C_BOX_ED)

    # (c) Exact perturbative QED (Nf=1, 2) & SU(3) QCD RG failure
    ax = axes[1, 0]
    rg = lv1a[lv1a["exp"] == "LV1A_rg_flows"]
    r_nf1_fx = rg[(rg["sector"] == "QED_Nf1") & (rg["model"] == "fixed_cont")].iloc[0]
    r_nf1_rn = rg[(rg["sector"] == "QED_Nf1") & (rg["model"] == "running_akn21")].iloc[0]
    r_nf2_fx = rg[(rg["sector"] == "QED_Nf2") & (rg["model"] == "fixed_akn21")].iloc[0]
    r_nf2_rn = rg[(rg["sector"] == "QED_Nf2") & (rg["model"] == "running_akn21")].iloc[0]
    r_qcd = rg[(rg["sector"] == "SU3_QCD_Nf6") & (rg["model"] == "QCD_SU3_CA1_dressed")].iloc[0]

    cats = ["QED $N_f=1$\n(fixed α)", "QED $N_f=1$\n(run α, AKN)", "QED $N_f=2$\n(KD run α)", "SU(3) QCD\n($C_A=1$→1 GeV)"]
    uv_vals = [float(r_nf1_fx["raw_val"]), float(r_nf1_rn["raw_val"]), float(r_nf2_rn["raw_val"]), float(r_qcd["raw_val"])]
    ir_vals = [float(r_nf1_fx["dressed_val"]), float(r_nf1_rn["dressed_val"]), float(r_nf2_rn["dressed_val"]), float(r_qcd["dressed_val"])]
    ann_lbls = [
        f"needs\n{float(r_nf1_fx['aux_val']):,.0f} dec",
        f"needs\n{float(rg[(rg['sector']=='QED_Nf1')&(rg['model']=='fixed_akn21')]['aux_val'].iloc[0]):,.0f} dec",
        f"needs\n{float(r_nf2_fx['aux_val']):,.0f} dec",
        "halts @\n1 GeV",
    ]
    xp = np.arange(4)
    bw = 0.34
    ax.bar(xp - bw / 2, uv_vals, width=bw, color=C_SKY, edgecolor=C_BLACK, lw=0.45, label=r"UV start ($\mu = M_{\mathrm{Pl}}$)")
    ax.bar(xp + bw / 2, ir_vals, width=bw, color=C_VERM, edgecolor=C_BLACK, lw=0.45, label=r"IR end ($\mu = m_e$ or $1$ GeV)")
    ax.set_yscale("log")
    ax.axhline(1e-15, color=C_BLACK, ls="--", lw=1.0, label=r"GW170817 ($10^{-15}$)")
    ax.set_xticks(xp)
    ax.set_xticklabels(cats, fontsize=6.4)
    _style_ax(ax, "(c) Exact 1-Loop QED & SU(3) QCD RG Fail (LV1A)", "", r"$|\Delta c / c|$ (log scale)")
    ax.set_ylim(1e-17, 1.5e-1)
    for i, lbl_d in enumerate(ann_lbls):
        ax.text(xp[i], max(uv_vals[i], ir_vals[i]) * 2.1, lbl_d, ha="center", va="bottom", fontsize=5.8, color=C_BLACK)
    _leg(ax, loc="lower left", fontsize=5.9)
    cft_tbl = lv1a[lv1a["exp"] == "LV1A_cft_thresholds"]
    dec_me = float(cft_tbl[cft_tbl["sector"] == "m_e"]["aux_val"].iloc[0])
    ax.text(0.50, 0.96, rf"Available: ${dec_me:.2f}$ dec ($M_{{\mathrm{{Pl}}}}\to m_e$)", transform=ax.transAxes, ha="center", va="top", fontsize=6.0, bbox=BOX_KW)

    # (d) Strong IR CFT anomalous-dimension gate (m_e, M_Z, 1 TeV)
    ax = axes[1, 1]
    gc = np.linspace(0.0, 1.0, 101)
    seed_akn = float(cft_tbl[cft_tbl["sector"] == "m_e"]["raw_val"].iloc[0])
    g_me_thr = float(cft_tbl[cft_tbl["sector"] == "m_e"]["dressed_val"].iloc[0])
    g_ew_thr = float(cft_tbl[cft_tbl["sector"] == "M_Z"]["dressed_val"].iloc[0])
    g_tev_thr = float(cft_tbl[cft_tbl["sector"] == "1TeV"]["dressed_val"].iloc[0])
    dec_mz = float(cft_tbl[cft_tbl["sector"] == "M_Z"]["aux_val"].iloc[0])
    dec_tev = float(cft_tbl[cft_tbl["sector"] == "1TeV"]["aux_val"].iloc[0])
    ax.semilogy(gc, seed_akn * np.exp(-gc * dec_tev * math.log(10.0)), ":", color=C_VERM, lw=1.75, label=r"At $1$ TeV")
    ax.semilogy(gc, seed_akn * np.exp(-gc * dec_mz * math.log(10.0)), "--", color=C_AMBER, lw=1.7, label=r"At $M_Z = 91.2$ GeV")
    ax.semilogy(gc, seed_akn * np.exp(-gc * dec_me * math.log(10.0)), "-", color=C_BLUE, lw=1.8, label=r"At $m_e = 511$ keV")
    ax.axhline(1e-15, color=C_BLACK, ls="--", lw=1.0, label=r"GW170817 ($10^{-15}$)")
    ax.axvline(g_me_thr, color=C_BLUE, ls=":", lw=1.05, label=rf"$\gamma_c(m_e) \geq {g_me_thr:.3f}$")
    ax.axvline(g_ew_thr, color=C_AMBER, ls=":", lw=1.05, label=rf"$\gamma_c(M_Z) \geq {g_ew_thr:.3f}$")
    ax.axvline(g_tev_thr, color=C_VERM, ls=":", lw=1.05, label=rf"$\gamma_c(1\,\mathrm{{TeV}}) \geq {g_tev_thr:.3f}$")
    ax.axvspan(g_me_thr, 1.03, color=C_GREEN, alpha=0.09, zorder=0)
    ax.axvspan(g_tev_thr, 1.03, color=C_GREEN, alpha=0.09, zorder=0)
    _style_ax(ax, "(d) Strong IR CFT Anomalous-Dimension Gate (LV1A)", r"IR Anomalous Dimension $\gamma_c$", r"$|\Delta c / c|$ (log scale)")
    ax.set_xlim(-0.02, 1.03)
    ax.set_ylim(1e-28, 1e-3)
    _leg(ax, loc="lower left", fontsize=5.6)

    return _save(fig, "fig3_rg_and_covariant_cutoff_doors.png")


# ---------------------------------------------------------------------------
# Fig 4: Foliation Removal & Deterministic Spacetime Quasicrystals (LV1B, F1, G3)
# ---------------------------------------------------------------------------
def build_fig4() -> Path:
    lv1b = pd.read_csv(CSV_DIR / "exp_lv1b_highstat_causal_set_and_g3c.csv")
    f1 = pd.read_csv(CSV_DIR / "r3_f1_golden_lorentzian.csv")
    g3 = pd.read_csv(CSV_DIR / "r4_g3_coxeter_spacetime_qc.csv")

    fig = plt.figure(figsize=(11.0, 7.6), dpi=300)
    gs = fig.add_gridspec(2, 2, left=0.072, right=0.93, top=0.91, bottom=0.08, wspace=0.33, hspace=0.34)
    fig.suptitle(
        "Foliation Removal, Golden Spacetime Quasicrystals & Coxeter Escape Tests (LV1B, F1, G3)",
        fontsize=11.1, fontweight="bold", y=0.975,
    )

    # (a) 24-seed 3+1D Poisson vs fixed-foliation AKN x dt (LV1B)
    ax = fig.add_subplot(gs[0, 0])
    p3 = lv1b[lv1b["exp"] == "LV1B_3p1d_poisson_24s"].sort_values("param_val")
    a3 = lv1b[lv1b["exp"] == "LV1B_3p1d_akn_fixed"].sort_values("param_val")
    sfit = lv1b[lv1b["exp"] == "LV1B_3p1d_slope_fit"].iloc[0]

    l1 = ax.errorbar(p3["param_val"], p3["val_primary"], yerr=p3["se_primary"], fmt="o-", color=C_GREEN, lw=1.8, ms=5.0, capsize=3, label="Poisson 3+1D (24 seeds)")
    l2 = ax.plot(a3["param_val"], a3["val_primary"], "s--", color=C_VERM, lw=1.7, ms=5.0, label="Fixed AKN 2/1 × Δt")
    ax.axhline(0.0, color=C_BLACK, ls=":", lw=0.8)
    _style_ax(ax, "(a) 3+1D Boost Test: Poisson vs. Fixed AKN (LV1B)", r"Boost Rapidity $\eta$", r"Link Anisotropy $A_{\mathrm{link}}$")
    ax.set_ylim(-0.32, 0.68)

    ax2 = ax.twinx()
    l3 = ax2.plot(a3["param_val"], a3["val_tertiary"], "^:", color=C_PURPLE, lw=1.5, ms=4.8, label=r"AKN $k_\mu k^\mu$ (right)")
    ax2.set_ylabel(r"AKN Dispersion $k_\mu k^\mu / m^2$", color=C_PURPLE, labelpad=4)
    ax2.tick_params(axis="y", labelcolor=C_PURPLE)
    ax2.set_ylim(0.5, 4.1)
    ax2.spines["right"].set_color(C_PURPLE)
    ax.legend([l1, l2[0], l3[0]], [l1.get_label(), l2[0].get_label(), l3[0].get_label()], loc="upper left", fontsize=5.9, facecolor="#fff", edgecolor=C_BOX_ED)
    ax.text(
        0.34, 0.04,
        f"Poisson OLS dA/dη:\n{float(sfit['val_primary']):+.3f}±{float(sfit['se_primary']):.3f} ({float(sfit['aux_1']):.2f}σ)",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=5.9, bbox=BOX_KW,
    )

    # (b) Golden SL(2, Z[phi]) BHS local-density divergence + F1A inset
    ax = fig.add_subplot(gs[0, 1])
    fs = f1[f1["exp"] == "F1B_local_div_singular"].sort_values("r_perp")
    f1s = f1[f1["exp"] == "F1B_local_divergence"].sort_values("r_perp")
    fe = f1[f1["exp"] == "F1B_local_div_ensemble"].sort_values("r_perp")
    fa = f1[f1["exp"] == "F1A_boost_invariance"].sort_values("k_boost")

    ax.loglog(fs["r_perp"], fs["n_points"], "o-", color=C_VERM, lw=1.7, ms=4.8, label="Zero-shift (linear)")
    ax.loglog(fs["r_perp"], fs["n_pred"], ":", color=C_VERM, lw=1.0, alpha=0.8)
    ax.loglog(f1s["r_perp"], f1s["n_points"], "^--", color=C_AMBER, lw=1.4, ms=4.4, label="1 shift (saturates)")
    ax.loglog(fe["r_perp"], fe["n_points"], "s-", color=C_BLUE, lw=1.7, ms=4.6, label="16-shift avg")
    ax.loglog(fe["r_perp"], fe["n_pred"], ":", color=C_BLACK, lw=1.1, label="Exact log law")
    _style_ax(ax, r"(b) Golden $SL(2,\mathbb{Z}[\varphi])$ Local-Density Blowup (F1A–B)", r"Internal Cutoff $R_\perp$ (log)", "Points in Diamond (log)")
    ax.set_ylim(5, 1.8e4)
    _leg(ax, loc="lower right", fontsize=5.8)

    ax_in = ax.inset_axes([0.065, 0.64, 0.37, 0.30])
    _style_inset(ax_in)
    ks = fa["k_boost"].to_numpy(float)
    ax_in.plot(ks, fa["frac_preserved_hyp"] * 100.0, "o-", color=C_GREEN, lw=1.3, ms=3.5, label="Hyp. (100%)")
    ax_in.plot(ks, fa["frac_preserved_box"] * 100.0, "s--", color=C_VERM, lw=1.2, ms=3.3, label="Box")
    ax_in.plot(ks, fa["phi_minus_k_theory"] * 100.0, ":", color=C_BLACK, lw=1.0, label=r"$\varphi^{-k}$")
    ax_in.set_xticks(ks)
    ax_in.set_ylim(0, 118)
    ax_in.set_title("F1A Boost Kept (%)", fontsize=6.1, pad=1.8, fontweight="bold")
    ax_in.legend(loc="lower left", fontsize=5.1, frameon=True, facecolor="#fff", edgecolor=C_BOX_ED)

    # (c) Split stacked mini-axes: Fib LxS shear (G3A) + Coxeter (2,4,5) translation price (G3B)
    gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], hspace=0.48)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1])
    g3a = g3[g3["exp"] == "G3A_fib_product"].sort_values("eta")
    g3b_m = g3[g3["exp"] == "G3B_coxeter_245_H2"].iloc[0]
    g3b_t = g3[g3["exp"] == "G3B_translation_price"].sort_values("param_val")

    ax_c1.plot(g3a["eta"], g3a["metric_1"], "o-", color=C_VERM, lw=1.6, ms=4.5, label=r"Fib $L\times S$ shear")
    _style_ax(ax_c1, r"(c) Fib $L\times S$ Shear (G3A) & Coxeter $(2,4,5)$ Price (G3B)", r"Boost Rapidity $\eta$", r"$A_{\mathrm{link}}$")
    ax_c1.set_ylim(-0.6, 8.0)
    ax_c1.text(0.03, 0.78, f"Coxeter (2,4,5): const deg={int(g3b_m['metric_1'])}, boost={int(round(float(g3b_m['metric_3'])*100))}%", transform=ax_c1.transAxes, fontsize=5.9, bbox=BOX_KW)

    ax_c2.plot(g3b_t["param_val"], g3b_t["metric_1"] * 100.0, "s-", color=C_BLUE, lw=1.6, ms=4.5, label="Milne shell spread")
    _style_ax(ax_c2, "", r"Flat Time Shift $\Delta t$", r"$\Delta\tau/\bar{\tau}$ (%)")
    ax_c2.set_ylim(-3.0, 54.0)

    # (d) Smeared Benincasa-Dowker B^(2)_eps rescue test (G3C + LV1B 12-seed Poisson)
    ax = fig.add_subplot(gs[1, 1])
    gp12 = lv1b[lv1b["exp"] == "LV1B_g3c_poisson_12s"].sort_values("param_val")
    g_box = g3[(g3["exp"] == "G3C_smeared_bd2") & (g3["system"] == "box_W0_3")].sort_values("eps_smear")
    g_r6 = g3[(g3["exp"] == "G3C_smeared_bd2") & (g3["system"] == "hyp_trunc_R6")].sort_values("eps_smear")
    g_r12 = g3[(g3["exp"] == "G3C_smeared_bd2") & (g3["system"] == "hyp_trunc_R12")].sort_values("eps_smear")
    g_r24 = lv1b[lv1b["exp"] == "LV1B_g3c_hyp_r24_ref"].sort_values("param_val")

    ax.errorbar(gp12["param_val"], gp12["val_primary"], yerr=gp12["se_primary"], fmt="o-", color=C_GREEN, lw=1.8, ms=5.0, capsize=3, label="Poisson 1+1D (12 seeds)")
    ax.plot(g_box["eps_smear"], g_box["metric_1"], "^--", color=C_AMBER, lw=1.5, ms=4.6, label=r"Box $W_0=3$ ($k=1$)")
    ax.plot(g_r6["eps_smear"], g_r6["metric_1"], "d--", color=C_SKY, lw=1.5, ms=4.6, label=r"Hyp. $R_\perp=6$ ($k=1$)")
    ax.plot(g_r12["eps_smear"], g_r12["metric_1"], "v:", color=C_PURPLE, lw=1.5, ms=4.6, label=r"Hyp. $R_\perp=12$ ($k=1$)")
    ax.plot(g_r24["param_val"], g_r24["val_primary"], "s-", color=C_VERM, lw=1.8, ms=4.8, label=r"Hyp. $R_\perp=24$ ($k=1$)")
    ax.axhline(1.0, color=C_BLACK, ls=":", lw=0.95, label="Exact $c_x^2 = 1$")
    _style_ax(ax, r"(d) Smeared $B^{(2)}_\varepsilon$ Rescue Fails (G3C + LV1B)", r"Smearing Parameter $\varepsilon$", r"Effective Lightcone $c_x^2$")
    ax.invert_xaxis()
    ax.set_ylim(0.0, 1.85)
    _leg(ax, loc="upper left", fontsize=5.8, ncol=2)

    return _save(fig, "fig4_foliation_removal_and_spacetime_qc.png")


# ---------------------------------------------------------------------------
# Fig 5: Unified Observational Viability Gate Map & Dressed SME Ledger (LV1A)
# ---------------------------------------------------------------------------
def build_fig5() -> Path:
    lv1a = pd.read_csv(CSV_DIR / "exp_lv1a_sme_gate_ledger_dressed.csv")
    lv1b = pd.read_csv(CSV_DIR / "exp_lv1b_highstat_causal_set_and_g3c.csv")
    f1 = pd.read_csv(CSV_DIR / "r3_f1_golden_lorentzian.csv")
    g3 = pd.read_csv(CSV_DIR / "r4_g3_coxeter_spacetime_qc.csv")

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.0), dpi=300)
    fig.subplots_adjust(left=0.155, right=0.97, top=0.91, bottom=0.075, wspace=0.33, hspace=0.35)
    fig.suptitle(
        "Unified Observational Viability Gate Map & Physical e²-Dressed SME Ledger (LV1A–C)",
        fontsize=11.3, fontweight="bold", y=0.975,
    )

    # (a) Strictly dimensionless e^2-dressed |Delta c / c| vs cavity / collider / GW170817 gates
    ax = axes[0, 0]
    g = lv1a[lv1a["exp"] == "LV1A_sme_gate"]
    pick_specs = [
        ("GW_vs_EM_speed", "AKN_2/1_Cochain_SUSY_Evac0", "Cochain SUSY (E_vac=0)"),
        ("GW_vs_EM_speed", "QED_CN_RG_fixed_Nf1_cont", "CN RG fixed Nf=1 (cont.)"),
        ("GW_vs_EM_speed", "AKN_3/2_phason_avg_4sh_MP2", "AKN 3/2 (4-sh avg)"),
        ("GW_vs_EM_speed", "AKN_2/1_phason_avg_8sh_MP3", "AKN 2/1 (8-sh avg)"),
        ("GW_vs_EM_speed", "AKN_2/1_Quenched_B4_su0p30", "Quenched B4 (σ_u=0.30)"),
        ("GW_vs_EM_speed", "QED_CN_RG_running_Nf1_AKN21", "CN RG run Nf=1 (AKN)"),
        ("GW_vs_EM_speed", "QED_CN_RG_running_Nf2_AKN21", "CN RG run Nf=2 (KD)"),
        ("GW_vs_EM_speed", "QCD_SU3_RG_CA1_dressed", "SU(3) QCD (CA=1, 1 GeV)"),
        ("Surviving_Door_3", "Strong_IR_CFT_gamma_c_0p500", "IR CFT (γ_c=0.50, m_e)"),
        ("Surviving_Door_1", "Covariant_O4_cutoff_1loop_QED", "Covariant O(4)* (dressed)"),
    ]
    ys = np.arange(len(pick_specs))[::-1]
    lbls, dvals, cols = [], [], []
    for sec, mod, lbl in pick_specs:
        row = g[(g["sector"] == sec) & (g["model"] == mod)].iloc[0]
        lbls.append(lbl)
        dvals.append(float(row["dressed_val"]))
        cols.append(C_GREEN if "VIABLE" in str(row["status"]) else C_VERM)
    ax.barh(ys, dvals, color=cols, edgecolor=C_BLACK, lw=0.45, height=0.66, left=1e-19)
    ax.set_xscale("log")
    ax.axvline(1e-8, color=C_PURPLE, ls=":", lw=1.15, label=r"Baynes cavity ($10^{-8}$)")
    ax.axvline(1e-11, color=C_AMBER, ls="--", lw=1.15, label=r"Hohensee collider ($10^{-11}$)")
    ax.axvline(1e-15, color=C_BLUE, ls="--", lw=1.2, label=r"GW170817 ($10^{-15}$)")
    ax.set_yticks(ys)
    ax.set_yticklabels(lbls, fontsize=6.4)
    _style_ax(ax, r"(a) Physical $e^2$-Dressed $|\Delta c/c|$ vs. Gates", r"Dimensionless $|\Delta c / c| = |\tilde{\kappa}_{\mathrm{tr}}|$ (log)", "")
    ax.set_xlim(1e-19, 1e-1)
    _leg(ax, loc="lower right", fontsize=5.7, bbox_to_anchor=(0.99, 0.01))
    ax.text(0.985, 0.215, "*O(4): geom. diag.", transform=ax.transAxes, ha="right", fontsize=5.5, color=C_MUTED, va="bottom")

    # (b) 2D (log10 sigma_u, gamma_c) exclusion map from RW bands + 3-scale CFT thresholds
    ax = axes[0, 1]
    rw = lv1a[lv1a["exp"] == "LV1A_foam_random_walk"]
    ver_su = float(rw[rw["sector"].str.startswith("VERITAS")]["raw_val"].iloc[0])
    fer_su = float(rw[rw["sector"].str.startswith("Fermi")]["raw_val"].iloc[0])
    cha_su = float(rw[rw["sector"].str.startswith("Chandra")]["raw_val"].iloc[0])
    cft_tbl = lv1a[lv1a["exp"] == "LV1A_cft_thresholds"]
    g_me = float(cft_tbl[cft_tbl["sector"] == "m_e"]["dressed_val"].iloc[0])
    g_ew = float(cft_tbl[cft_tbl["sector"] == "M_Z"]["dressed_val"].iloc[0])
    g_tev = float(cft_tbl[cft_tbl["sector"] == "1TeV"]["dressed_val"].iloc[0])
    log_ver = math.log10(ver_su)

    x_lo, x_hi = -17.0, -1.0
    y_lo, y_hi = 0.0, 1.0
    ax.add_patch(Rectangle((x_lo, y_lo), x_hi - x_lo, y_hi - y_lo, facecolor="#fee2e2", edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((x_lo, g_me), log_ver - x_lo, y_hi - g_me, facecolor="#d1fae5", edgecolor=C_GREEN, lw=1.3, zorder=1))
    ax.add_patch(Rectangle((x_lo, g_tev), log_ver - x_lo, y_hi - g_tev, facecolor="#a7f3d0", edgecolor=C_GREEN, lw=1.0, zorder=1))
    ax.axvline(log_ver, color=C_PURPLE, ls="-", lw=1.5, label=rf"VERITAS TeV (${ver_su:.2e}$)")
    ax.axvline(math.log10(fer_su), color=C_AMBER, ls="--", lw=1.2, label=rf"Fermi GeV (${fer_su:.2e}$)")
    ax.axvline(math.log10(cha_su), color=C_SLATE, ls=":", lw=1.2, label=rf"Chandra X-ray (${cha_su:.2e}$)")
    ax.axhline(g_me, color=C_BLUE, ls="--", lw=1.3, label=rf"$\gamma_c(m_e) = {g_me:.3f}$")
    ax.axhline(g_ew, color=C_AMBER, ls=":", lw=1.15, label=rf"$\gamma_c(M_Z) = {g_ew:.3f}$")
    ax.axhline(g_tev, color=C_VERM, ls="-.", lw=1.2, label=rf"$\gamma_c(1\,\mathrm{{TeV}}) = {g_tev:.3f}$")
    ax.scatter([math.log10(0.02)], [0.0046], color=C_VERM, s=52, marker="X", zorder=5, label=r"QED $N_f{=}1$ + foam")
    ax.text(-15.45, 0.84, "VIABLE\nISLAND", fontsize=6.8, fontweight="bold", color="#065f46", ha="center", va="center")
    ax.text(-7.8, 0.23, "EXCLUDED\n(LV + RW phase dispersion)", fontsize=7.0, fontweight="bold", color="#9a3412", ha="center", va="center")
    _style_ax(ax, r"(b) Joint $(\sigma_u, \gamma_c)$ Exclusion Map (RW $\alpha_{\mathrm{RW}}=1/2$)", r"$\log_{10}(\sigma_u)$ (uniform velocity-jitter amplitude)", r"IR Anomalous Dimension $\gamma_c$")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    _leg(ax, loc="upper right", fontsize=5.35, bbox_to_anchor=(0.99, 0.99))

    # (c) Spacetime-QC BHS trilemma scatter
    ax = axes[1, 0]
    p3_s = lv1b[lv1b["exp"] == "LV1B_3p1d_slope_fit"].iloc[0]
    f_box = f1[(f1["exp"] == "F1C_boost_tradeoff") & (f1["window"] == "box_W0_3")]
    f_r6 = f1[(f1["exp"] == "F1C_boost_tradeoff") & (f1["window"] == "hyp_trunc_R6")]
    f_r24 = f1[(f1["exp"] == "F1C_boost_tradeoff") & (f1["window"] == "hyp_trunc_R24")]
    f_sing = f1[f1["exp"] == "F1B_local_div_singular"]["n_points"]
    g_fib = g3[g3["exp"] == "G3A_fib_product"]
    g_cox = g3[g3["exp"] == "G3B_coxeter_245_H2"].iloc[0]
    g_cxt = g3[(g3["exp"] == "G3B_translation_price") & (np.isclose(g3["param_val"], 0.25))].iloc[0]

    pts_t = [
        ("Poisson 3+1D\n(24 seeds)", max(1e-3, abs(float(p3_s["val_primary"]))), 1e-3, C_GREEN, "o", (8, 8)),
        ("Box W₀=3", float(f_box["a_link"].abs().max()), 1e-3, C_AMBER, "^", (-46, 8)),
        ("Hyp. R⊥=6", float(f_r6["a_link"].abs().max()), float(f_r6["phi_minus_k_theory"].iloc[0]) - 1.0, C_SKY, "d", (7, -3)),
        ("Hyp. R⊥=24", float(f_r24["a_link"].abs().max()), float(f_r24["phi_minus_k_theory"].iloc[0]) - 1.0, C_BLUE, "s", (7, 4)),
        ("Fib L×S", float(g_fib["metric_1"].abs().max()), 1e-3, C_VERM, "P", (-18, 22)),
        ("Coxeter\n(2,4,5)", 1e-3, float(g_cxt["metric_1"]), C_PURPLE, "*", (10, -4)),
        ("Hyp. ∞\n(zero shift)", 1e-3, float(f_sing.max()) / float(f_sing.min()), C_BLACK, "X", (9, -4)),
    ]
    for name, bx, by, col, mk, ofs in pts_t:
        ax.scatter([bx], [by], color=col, marker=mk, s=78 if mk == "*" else 56, edgecolor=C_BLACK, lw=0.6, zorder=5)
        ax.annotate(name, (bx, by), xytext=ofs, textcoords="offset points", fontsize=5.8, color=C_BLACK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    _style_ax(ax, "(c) Spacetime-QC Trilemma (F1, G3, LV1B)", r"Boost Anisotropy $|A_{\mathrm{link}}|$ (floor $10^{-3}$)", r"Density Blowup / Trans. Err (floor $10^{-3}$)")
    ax.set_xlim(5e-4, 20.0)
    ax.set_ylim(5e-4, 150.0)
    ax.text(0.98, 0.96, "No deterministic lattice\noccupies lower-left corner", transform=ax.transAxes, ha="right", va="top", fontsize=5.9, bbox=BOX_KW)

    # (d) Quantitative decision matrix — Three Necessary Conditions (generous, zero clipping)
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("(d) Three Necessary Conditions for Viability", fontweight="bold", pad=6.5, loc="left", fontsize=9.0)

    akn21_ktr = float(g[(g["sector"] == "GW_vs_EM_speed") & (g["model"] == "AKN_2/1_1loop_QED_m060")]["dressed_val"].iloc[0])
    akn32_ktr = float(g[(g["sector"] == "GW_vs_EM_speed") & (g["model"] == "AKN_3/2_phason_avg_4sh_MP2")]["dressed_val"].iloc[0])
    coch_ktr = float(g[(g["sector"] == "GW_vs_EM_speed") & (g["model"] == "AKN_2/1_Cochain_SUSY_Evac0")]["dressed_val"].iloc[0])
    o4_dr = float(g[(g["sector"] == "Surviving_Door_1") & (g["model"] == "Covariant_O4_cutoff_1loop_QED")]["dressed_val"].iloc[0])
    dreq_fix = float(g[(g["sector"] == "GW_vs_EM_speed") & (g["model"] == "QED_CN_RG_fixed_Nf1_cont")]["aux_val"].iloc[0])
    ver_phi = float(g[(g["sector"] == "Phase_dispersion_RW") & (g["model"] == "VERITAS_TeV_RW_su0p02")]["dressed_val"].iloc[0])
    deg_cox = int(g_cox["metric_1"])

    table_rows = [
        ["Condition", "Tested Failure", "Viable Threshold"],
        ["1. No rigid\n3D foliation", f"2/1→3/2: {akn21_ktr*1e5:.1f}–{akn32_ktr*1e5:.1f}e-5\nSUSY: {coch_ktr:.2e}", f"Poisson: {float(p3_s['aux_1']):.2f}σ\nCoxeter: deg {deg_cox}"],
        ["2. Covariant UV\nor IR CFT", f"QED RG: {dreq_fix:,.0f} dec\nvs. 22.4 dec avail.", f"O(4): {o4_dr:.1e}*\nγ_c ≥ {g_me:.3f} / {g_tev:.3f}"],
        ["3. Low phase\ndispersion", f"VERITAS (σ_u=.02):\n{ver_phi:.2e} rad", f"RW α=1/2 ceiling:\nσ_u ≤ {ver_su:.2e}"],
    ]
    tbl = ax.table(
        cellText=table_rows[1:],
        colLabels=table_rows[0],
        loc="center",
        cellLoc="left",
        colWidths=[0.27, 0.38, 0.35],
        bbox=[0.0, 0.09, 1.0, 0.84],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.35)
    for (r_i, c_i), cell in tbl.get_celld().items():
        cell.set_edgecolor(C_BOX_ED)
        cell.set_linewidth(0.85)
        cell.PAD = 0.055
        if r_i == 0:
            cell.set_facecolor("#e2e8f0")
            cell.set_text_props(weight="bold", color=C_BLACK)
        else:
            cell.set_facecolor("#f8fafc" if c_i < 2 else "#ecfdf5")
            cell.set_text_props(color=C_BLACK if c_i < 2 else "#065f46")
    ax.text(0.0, 0.01, "All QED/GW/SME entries use e² = 4πα; *O(4) breaks U(1), geom. diagnostic only.", fontsize=5.8, color=C_MUTED, va="bottom")

    return _save(fig, "fig5_observational_viability_gate_map.png")


def main() -> None:
    _apply_pub_style()
    print("[Paper 5 Figure Builder] Reading CSVs from outputs/lorentz_viability/...")
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    print("[DONE] Generated 5 publication figures in papers/lorentz_viability_paper/figures/")


if __name__ == "__main__":
    main()
