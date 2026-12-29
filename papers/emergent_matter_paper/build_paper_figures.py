"""Generate clean, white-background, 300-DPI Okabe-Ito publication figures for Paper 4.

Reads ONLY the 26 audited CSV datasets in ``outputs/emergent_matter/``
(zero re-simulation, zero engine imports, zero FFT imports). Outputs five
4-panel figures into ``papers/emergent_matter_paper/figures/``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
CSV_DIR = REPO_ROOT / "outputs" / "emergent_matter"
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
LBL_BG = dict(facecolor="#ffffff", edgecolor="none", pad=0.4, alpha=0.88)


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
            "font.size": 8.7,
            "axes.titlesize": 9.3,
            "axes.labelsize": 8.6,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 6.9,
        }
    )


def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor("#ffffff")
    ax.set_title(title, fontweight="bold", pad=7.0, loc="left", fontsize=9.1)
    ax.set_xlabel(xlabel, labelpad=3.8)
    ax.set_ylabel(ylabel, labelpad=3.8)
    ax.grid(True, color=C_GRID, linestyle="--", linewidth=0.62, alpha=0.95)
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
    ax.tick_params(labelsize=6.2, length=2.4, pad=1.8)


def _leg(ax: plt.Axes, **kwargs: object) -> None:
    defaults: dict[str, object] = {
        "facecolor": "#ffffff",
        "edgecolor": C_BOX_ED,
        "framealpha": 0.94,
        "borderpad": 0.32,
        "labelspacing": 0.25,
        "handlelength": 1.65,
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


def _get_val(df: pd.DataFrame, exp: str, metric: str) -> float:
    sub = df[(df["experiment"] == exp) & (df["metric"] == metric)]
    if len(sub) != 1:
        raise ValueError(f"Expected 1 row for ({exp}, {metric}), found {len(sub)}")
    return float(sub["value"].iloc[0])


# ---------------------------------------------------------------------------
# Figure 1: Brick-and-Mortar Frustration & Emergent Chemistry (M1-M3, C1-C4)
# ---------------------------------------------------------------------------
def build_fig1() -> None:
    msum = pd.read_csv(CSV_DIR / "mortar_detonator_summary.csv")
    m12 = pd.read_csv(CSV_DIR / "exp_m1_m2_brick_mortar_binding.csv")
    m3 = pd.read_csv(CSV_DIR / "exp_m3_tether_snap_radiation.csv")
    csum = pd.read_csv(CSV_DIR / "emergent_chemistry_summary.csv")
    c1 = pd.read_csv(CSV_DIR / "exp_c1_3core_angles_3body.csv")
    c2 = pd.read_csv(CSV_DIR / "exp_c2_4core_isomers_shells.csv")
    c34 = pd.read_csv(CSV_DIR / "exp_c3_c4_polar_and_capture.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.1))
    fig.subplots_adjust(left=0.068, right=0.962, top=0.935, bottom=0.072, wspace=0.25, hspace=0.31)

    # (a) M1-M2: 2-brick covalent binding & exponential tunnel splitting
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) Shell Binding & Tunnel Bridge (M1-M2)",
        r"Core separation $d$",
        r"Binding energy $\Delta E_{\mathrm{bind}}$",
    )
    m2 = m12[m12["section"] == "m2_binding_sweep"].sort_values("index_or_d")
    d_vals = m2["index_or_d"].to_numpy(dtype=float)
    eb1 = m2["dE_bind"].to_numpy(dtype=float)
    eb2 = m2["dE_2ferm"].to_numpy(dtype=float)
    dspl = m2["d_split"].to_numpy(dtype=float)
    ax.axhline(0.0, color=C_MUTED, linestyle=":", linewidth=0.9)
    ax.plot(d_vals, eb1, "o-", color=C_BLUE, lw=1.9, ms=4.8, label=r"$N_f=1$ bonding ($\Delta E_1$)")
    ax.plot(d_vals, eb2, "s--", color=C_VERM, lw=1.7, ms=4.4, label=r"$N_f=2$ filled ($\Delta E_2$)")
    ax.fill_between(d_vals, eb1, 0.0, color=C_SKY, alpha=0.14)
    ax.set_xlim(1.70, 4.30)
    ax.set_ylim(-0.225, 0.035)
    _leg(ax, loc="upper left", bbox_to_anchor=(0.015, 0.98))

    shell_pct = _get_val(msum, "M1", "s_mode_shell_frac_r1.6") * 100.0
    p_spr = _get_val(msum, "M1", "p_triplet_spread_pct")
    br_rat = _get_val(msum, "M2", "bridge_ratio_d2.4")
    xi = _get_val(msum, "M2", "tunnel_xi")
    r2_tun = _get_val(msum, "M2", "tunnel_R2")
    ax.text(
        0.02, 0.05,
        f"M1 shell: {shell_pct:.1f}%  |  taste-3: {p_spr:.2f}% | 1p: 0.25%\n"
        f"M2 bridge (d=2.4): {br_rat:.2f}x",
        transform=ax.transAxes, fontsize=6.2, va="bottom", ha="left", bbox=BOX_KW,
    )

    ins = ax.inset_axes([0.52, 0.14, 0.45, 0.46])
    _style_inset(ins)
    ins.semilogy(d_vals, dspl, "o", color=C_GREEN, ms=3.8)
    mask = d_vals >= 2.3
    coef = np.polyfit(d_vals[mask], np.log(dspl[mask]), 1)
    d_fit = np.linspace(2.25, 4.25, 50)
    ins.semilogy(d_fit, np.exp(coef[0] * d_fit + coef[1]), "-", color=C_DARK if False else C_BLACK, lw=1.15)
    ins.set_title(rf"$\Delta\omega$: $\xi={xi:.3f}$, $R^2={r2_tun:.4f}$", fontsize=6.1, pad=2.5, fontweight="bold")
    ins.set_xlabel(r"$d$", fontsize=6.2, labelpad=1.5)
    ins.set_ylabel(r"$E_{\mathrm{anti}}-E_{\mathrm{bond}}$", fontsize=6.0, labelpad=1.5)
    ins.set_ylim(0.015, 0.55)

    # (b) M3: Tether-snap Maxwell radiation & Larmor q^2 scaling
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) Dipole Tether-Snap Radiation & $q^2$ Scaling (M3)",
        r"Time $t$",
        r"Electromagnetic energy $E_{\mathrm{EM}}(t)$",
    )
    run_specs = [
        ("exc_q0.75", C_VERM, "-", r"Excited $q=0.75$"),
        ("exc_q0.50", C_BLUE, "-", r"Excited $q=0.50$"),
        ("exc_q0.25", C_GREEN, "-", r"Excited $q=0.25$"),
        ("exc_q0.00", C_MUTED, ":", r"Excited $q=0.00$"),
        ("ground_q0.50", C_PURPLE, "--", r"Ground ctrl $q=0.50$"),
    ]
    q2_pts, em_pts = [], []
    for run_lbl, col, ls, leg_lbl in run_specs:
        sub = m3[m3["run_label"] == run_lbl].sort_values("t")
        ax.plot(sub["t"], sub["E_em"], color=col, linestyle=ls, lw=1.65, label=leg_lbl)
        if run_lbl.startswith("exc_"):
            q2_pts.append(float(sub["q"].iloc[0]) ** 2)
            em_pts.append(float(sub["E_em"].iloc[-1]))
    ax.set_xlim(0.0, 12.1)
    ax.set_ylim(-0.001, 0.0235)
    _leg(ax, loc="upper left", bbox_to_anchor=(0.015, 0.985), fontsize=6.6)

    larm_r2 = _get_val(msum, "M3", "larmor_q2_R2")
    g_err = _get_val(msum, "M3", "max_gauss_err_q0.75")
    g_ctrl = _get_val(msum, "M3", "ground_ctrl_E_em")
    ax.text(
        0.55, 0.045,
        f"Gauss max: {g_err:.1e}\nGround ctrl: {g_ctrl:.2e}",
        transform=ax.transAxes, fontsize=6.3, va="bottom", ha="left", bbox=BOX_KW,
    )

    ins = ax.inset_axes([0.11, 0.37, 0.36, 0.36])
    _style_inset(ins)
    q2_arr = np.array(q2_pts)
    em_arr = np.array(em_pts)
    idx = np.argsort(q2_arr)
    q2_arr, em_arr = q2_arr[idx], em_arr[idx]
    slope, icept = np.polyfit(q2_arr, em_arr, 1)
    xg = np.linspace(0.0, 0.60, 40)
    ins.plot(xg, slope * xg + icept, "-", color=C_BLACK, lw=1.1)
    ins.plot(q2_arr, em_arr, "o", color=C_VERM, ms=4.0)
    ins.set_title(rf"Larmor $R^2={larm_r2:.5f}$", fontsize=6.2, pad=2.2, fontweight="bold")
    ins.set_xlabel(r"$q^2$", fontsize=6.2, labelpad=1.2)
    ins.set_ylabel(r"$E_{\mathrm{EM}}(12)$", fontsize=6.0, labelpad=1.2)
    ins.ticklabel_format(axis="y", style="sci", scilimits=(-2, -2))

    # (c) C1-C2: 3-core Jahn-Teller angle bending & 4-core magic gap
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) Jahn-Teller Bending & 4-Core Magic Gap (C1-C2)",
        r"Apex bond angle $\theta$ (deg)",
        r"Cluster binding energy $\Delta E_{\mathrm{bind}}$",
    )
    c1a = c1[c1["section"] == "c1a_angles"].sort_values("theta_deg")
    th = c1a["theta_deg"].to_numpy(dtype=float)
    b1 = c1a["dE_bind_1"].to_numpy(dtype=float)
    b2 = c1a["dE_bind_2"].to_numpy(dtype=float)
    ax.plot(th, b1, "o--", color=C_BLUE, lw=1.65, ms=4.5, label=r"$N_f=1$ (min $60^\circ$, $D_{3h}$)")
    ax.plot(th, b2, "s-", color=C_VERM, lw=1.9, ms=4.8, label=r"$N_f=2$ (min $75^\circ$, JT)")
    i60 = int(np.argmin(np.abs(th - 60.0)))
    i75 = int(np.argmin(np.abs(th - 75.0)))
    jt_gain = _get_val(csum, "C1A", "jt_gain_pct")
    ax.annotate(
        f"JT gain\n+{jt_gain:.1f}%",
        xy=(th[i75], b2[i75]),
        xytext=(th[i75] + 18, b2[i75] - 0.036),
        fontsize=6.5, color=C_VERM, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0),
        bbox=LBL_BG,
    )
    ax.scatter([th[i60]], [b2[i60]], s=55, facecolor="none", edgecolor=C_BLACK, lw=1.2, zorder=5)
    ax.set_xlim(54, 186)
    ax.set_ylim(-0.315, -0.055)
    _leg(ax, loc="upper left", bbox_to_anchor=(0.015, 0.98))

    ins = ax.inset_axes([0.55, 0.11, 0.42, 0.36])
    _style_inset(ins)
    c2_ord = c2.sort_values("gap_Nf4", ascending=False)
    labels_c2 = [s.replace("Dinfh", r"$D_{\infty h}$").replace("Td", r"$T_d$").replace("D2h", r"$D_{2h}$").replace("D4h", r"$D_{4h}$") for s in c2_ord["symmetry"]]
    gaps = c2_ord["gap_Nf4"].to_numpy(dtype=float)
    bar_cols = [C_GREEN, C_BLUE, C_AMBER, C_MUTED]
    ins.bar(range(len(gaps)), gaps, color=bar_cols[: len(gaps)], edgecolor=C_BLACK, lw=0.55, width=0.66)
    ins.set_xticks(range(len(gaps)))
    ins.set_xticklabels(labels_c2, fontsize=6.2)
    for ii, gv in enumerate(gaps):
        ins.text(ii, gv + 0.014, f"{gv:.3f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold")
    gap_rat = _get_val(csum, "C2", "tetra_vs_linear_gap_ratio")
    ins.set_title(rf"C2 $N_f=4$ gap ($T_d$ = {gap_rat:.1f}x lin.)", fontsize=6.0, pad=2.5, fontweight="bold")
    ins.set_ylim(0.0, 0.495)
    ins.set_ylabel("HOMO-LUMO", fontsize=5.8, labelpad=1.5)

    # (d) C3-C4: Reactive capture PES & heteronuclear polar charge transfer
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) Reactive Capture PES & Polar Transfer (C3-C4)",
        r"Approach height $h$",
        r"Reaction potential $V_{\mathrm{react}}(h)$",
    )
    c4 = c34[c34["section"] == "c4_capture_pes"].sort_values("param")
    hh = c4["param"].to_numpy(dtype=float)
    ax.axhline(0.0, color=C_MUTED, linestyle=":", linewidth=0.9)
    ax.plot(hh, c4["V_react_1"], "o-", color=C_BLUE, lw=1.85, ms=4.5, label=r"$N_f=1$ (exothermic)")
    ax.plot(hh, c4["V_react_2"], "s--", color=C_AMBER, lw=1.65, ms=4.2, label=r"$N_f=2$ (Pauli screen)")
    ax.plot(hh, c4["V_react_3"], "^-", color=C_VERM, lw=1.75, ms=4.6, label=r"$N_f=3$ (Pauli wall)")
    v1_eq = _get_val(csum, "C4", "V1_eq_h2.08")
    ax.axvline(2.08, color=C_SLATE, linestyle="--", linewidth=0.8, alpha=0.65)
    ax.text(2.04, -0.155, rf"$D_{{3h}}$: $V_1={v1_eq:.3f}$", fontsize=6.3, color=C_BLUE, ha="right", fontweight="bold", bbox=LBL_BG)
    ax.set_xlim(1.10, 3.70)
    ax.set_ylim(-0.180, 0.095)
    _leg(ax, loc="upper left", bbox_to_anchor=(0.015, 0.985), fontsize=6.3)

    ins = ax.inset_axes([0.55, 0.11, 0.42, 0.36])
    _style_inset(ins)
    c3 = c34[c34["section"] == "c3_polar"].sort_values("param")
    dr = c3["param"].to_numpy(dtype=float)
    ins.plot(dr, c3["dQ0"], "o-", color=C_GREEN, lw=1.45, ms=3.5, label=r"$\Delta Q_0$")
    ins.plot(dr, c3["dipole_px"], "s--", color=C_PURPLE, lw=1.45, ms=3.3, label=r"$p_x$")
    dq_max = _get_val(csum, "C3", "dQ0_max_asym")
    px_max = _get_val(csum, "C3", "dipole_px_max")
    ins.set_title(rf"C3: $\Delta Q_0={dq_max:.3f}$, $p_x={px_max:.3f}$", fontsize=5.9, pad=2.3, fontweight="bold")
    ins.set_xlabel(r"Size mismatch $\Delta r$", fontsize=5.9, labelpad=1.2)
    ins.set_ylim(-0.08, 1.13)
    ins.legend(loc="upper left", fontsize=5.6, frameon=True, facecolor="#ffffff", edgecolor=C_BOX_ED, borderpad=0.22)

    _save(fig, "fig1_brick_mortar_and_emergent_chemistry.png")


# ---------------------------------------------------------------------------
# Figure 2: Live Fusion, Fission & Far-Field Radiative Cooling (F1-F4, R1-R3)
# ---------------------------------------------------------------------------
def build_fig2() -> None:
    fsum = pd.read_csv(CSV_DIR / "fusion_fission_summary.csv")
    f12 = pd.read_csv(CSV_DIR / "exp_f1_f2_dimer_and_3core_fusion.csv")
    f3 = pd.read_csv(CSV_DIR / "exp_f3_photofission_snap.csv")
    f4 = pd.read_csv(CSV_DIR / "exp_f4_tetrahedral_fission.csv")
    rsum = pd.read_csv(CSV_DIR / "farfield_cooling_summary.csv")
    r2 = pd.read_csv(CSV_DIR / "exp_r2_radiative_decay_vs_cavity.csv")
    r3 = pd.read_csv(CSV_DIR / "exp_r3_radiative_fusion_cooling.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.1))
    fig.subplots_adjust(left=0.068, right=0.962, top=0.935, bottom=0.072, wspace=0.25, hspace=0.31)

    # (a) F1-F2: Live 3-core fusion / Pauli bounce / dimer dissociation
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) Live 3-Core Fusion & Pauli Bounce (AKN 3/2, F1-F2)",
        r"Time $t$",
        r"Bisector height $h(t)$ / dimer $d_{12}(t)$",
    )
    f2a = f12[f12["run_id"] == "F2A_fusion_1f"].sort_values("t")
    f2b = f12[f12["run_id"] == "F2B_bounce_2f"].sort_values("t")
    f2c = f12[f12["run_id"] == "F2C_dissoc_3f"].sort_values("t")
    ax.plot(f2a["t"], f2a["h_bisector"], color=C_BLUE, lw=1.8, label=r"$N_f=1$ capture ($h_{\min}=1.31$)")
    ax.plot(f2b["t"], f2b["h_bisector"], color=C_AMBER, lw=1.8, label=r"$N_f=2$ Pauli bounce ($\Delta h=0.85$)")
    ax.plot(f2c["t"], f2c["h_bisector"], color=C_VERM, lw=1.65, label=r"$N_f=3$ core height $h$")
    ax.plot(f2c["t"], f2c["d12"], color=C_VERM, ls="--", lw=1.45, label=r"$N_f=3$ target $d_{12}$ (3.60)")
    ax.set_xlim(0.0, float(max(f2a["t"].max(), f2b["t"].max(), f2c["t"].max())) + 0.5)
    ax.set_ylim(0.30, 5.65)
    _leg(ax, loc="upper left", bbox_to_anchor=(0.01, 0.985), ncol=2, fontsize=5.85)

    ins = ax.inset_axes([0.57, 0.52, 0.40, 0.28])
    _style_inset(ins)
    f1 = f12[f12["run_id"] == "F1_dimer_1f"].sort_values("t")
    t_vib = _get_val(fsum, "F1", "T_vib")
    ins.plot(f1["t"], f1["d12"], color=C_GREEN, lw=1.35)
    ins.set_title(rf"F1 breathing ($T={t_vib:.2f}$)", fontsize=6.0, pad=2.2, fontweight="bold")
    ins.set_xlabel(r"$t$", fontsize=5.8, labelpad=1.0)
    ins.set_ylabel(r"$d_{12}$", fontsize=5.8, labelpad=1.0)

    # (b) F3-F4: Live 1s* photofission snap & 4->2+2 tetrahedral fission
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) Antibonding Snap & $4\to 2+2$ Fission (F3-F4)",
        r"Time $t$",
        r"Unwrapped separation $d_{\mathrm{unw}}(t)$",
    )
    f3a = f3[f3["run_id"] == "F3A_ground_1s"].sort_values("t")
    f3b = f3[f3["run_id"] == "F3B_snap_1s_star"].sort_values("t")
    f4_0 = f4[f4["record_type"] == "live_ac_0.0"].sort_values("t")
    f4_m = f4[f4["record_type"] == "live_ac_0.7"].sort_values("t")
    f4_s = f4[f4["record_type"] == "live_ac_1.3"].sort_values("t")
    ax.plot(f3a["t"], f3a["d_unwrapped"], color=C_MUTED, ls=":", lw=1.5, label=r"F3A $1s$ bound ctrl")
    ax.plot(f3b["t"], f3b["d_unwrapped"], color=C_GREEN, lw=1.8, label=r"F3B $1s^*$ snap ($\alpha_C=0$)")
    ax.plot(f4_0["t"], f4_0["d_pair_unw"], color=C_SKY, lw=1.55, label=r"F4 $\alpha_C=0.0$ (bound)")
    ax.plot(f4_m["t"], f4_m["d_pair_unw"], color=C_AMBER, ls="--", lw=1.6, label=r"F4 $\alpha_C=0.7$ (saddle)")
    ax.plot(f4_s["t"], f4_s["d_pair_unw"], color=C_VERM, lw=1.85, label=r"F4 $\alpha_C=1.3$ ($4\to 2+2$)")
    t_max_b = float(max(f3b["t"].max(), f4_s["t"].max()))
    ax.set_xlim(0.0, t_max_b + 0.5)
    ax.set_ylim(1.30, 5.55)
    _leg(ax, loc="upper left", bbox_to_anchor=(0.01, 0.985), ncol=2, fontsize=5.95)

    orth_f4 = _get_val(fsum, "F4_sup", "max_orth_err")
    acrit = _get_val(fsum, "F4", "alpha_crit_dyn")
    ax.text(
        0.02, 0.045,
        rf"F4 $\alpha_{{\mathrm{{crit}}}}={acrit:.3f}$ | orth: {orth_f4:.1e}",
        transform=ax.transAxes, fontsize=6.2, va="bottom", ha="left", bbox=BOX_KW,
    )

    ins = ax.inset_axes([0.56, 0.13, 0.41, 0.34])
    _style_inset(ins)
    f4_st = f4[f4["record_type"] == "static_barrier"].copy()
    for ac_val, col, ls in [(0.0, C_SKY, "-"), (0.7, C_AMBER, "--"), (1.3, C_VERM, "-")]:
        sub = f4_st[np.isclose(f4_st["alpha_c"], ac_val)].sort_values("s_stretch")
        if not sub.empty:
            ins.plot(sub["s_stretch"], sub["dE_barrier"], color=col, ls=ls, lw=1.3, label=rf"{ac_val:.1f}")
    ins.axhline(0.0, color=C_MUTED, ls=":", lw=0.7)
    ins.set_title(r"F4 static barrier $\Delta E(s)$", fontsize=5.9, pad=2.0, fontweight="bold")
    ins.set_xlabel(r"$s$", fontsize=5.9, labelpad=2.4)
    ins.tick_params(axis="x", labelsize=5.8, pad=1.4)
    ins.legend(loc="best", fontsize=5.2, frameon=True, facecolor="#ffffff", edgecolor=C_BOX_ED, ncol=1, borderpad=0.18)

    # (c) R1-R2: Open-ball radiative decay vs PEC cavity & far-field equipartition
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) Radiative Decay vs. Cavity & Equipartition (R1-R2)",
        r"Time $t$",
        r"Upper-level population $P_{\mathrm{high}}(t)$",
    )
    r2a = r2[r2["run_id"] == "R2A_open_sponge"].sort_values("t")
    r2b = r2[r2["run_id"] == "R2B_pec_cavity_2.4"].sort_values("t")
    r2c = r2[r2["run_id"] == "R2C_ground_ctrl"].sort_values("t")
    ax.plot(r2a["t"], r2a["P_high"], color=C_BLUE, lw=1.85, label=r"R2A open sponge ($r>4.3$)")
    ax.plot(r2b["t"], r2b["P_high"], color=C_VERM, lw=1.7, label=r"R2B PEC cavity ($r_{\mathrm{cav}}=2.4$)")
    ax.plot(r2c["t"], r2c["P_high"], color=C_MUTED, ls="--", lw=1.45, label=r"R2C ground ctrl")
    ax.set_xlim(0.0, float(r2a["t"].max()) + 0.3)
    ax.set_ylim(-0.05, 1.42)
    _leg(ax, loc="upper left", bbox_to_anchor=(0.015, 0.985), fontsize=6.4)

    v_fr = _get_val(rsum, "R1C", "v_front")
    r2_hz = _get_val(rsum, "R1C", "r2_hertz")
    ax.text(
        0.02, 0.25,
        rf"R1C: $v_{{\mathrm{{front}}}}={v_fr:.3f}c$" + "\n" + rf"Hertz $\sin^2\theta$: $R^2={r2_hz:.3f}$",
        transform=ax.transAxes, fontsize=6.2, va="bottom", ha="left", bbox=BOX_KW,
    )

    ins = ax.inset_axes([0.55, 0.60, 0.42, 0.33])
    _style_inset(ins)
    fmag_vals = [
        _get_val(rsum, "R1A", "f_mag_far_mean"),
        _get_val(rsum, "R1B", "f_mag_far_mean"),
        _get_val(rsum, "R1C", "f_mag_far_mean"),
    ]
    ins.bar([0, 1, 2], fmag_vals, color=[C_SKY, C_AMBER, C_GREEN], edgecolor=C_BLACK, lw=0.55, width=0.62)
    ins.axhline(0.5, color=C_BLACK, ls="--", lw=0.95)
    for ii, fv in enumerate(fmag_vals):
        ins.text(ii, fv + 0.02, f"{fv:.3f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold")
    ins.set_xticks([0, 1, 2])
    ins.set_xticklabels(["R1A\n0.21", "R1B\n0.66", "R1C\n1.61"], fontsize=5.7)
    ins.set_ylim(0.0, 0.62)
    ins.set_title(r"R1 far-zone $f_{\mathrm{mag}}$ vs $\Delta\omega$", fontsize=5.9, pad=2.0, fontweight="bold")

    # (d) R3: Live gauge-covariant radiative fusion cooling on AKN 3/2
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) Radiative Fusion Cooling on AKN 3/2 (R3)",
        r"Time $t$",
        r"Energy change $\Delta E_{\mathrm{cluster}},\; E_{\mathrm{sink}}$",
    )
    r3a = r3[r3["run_id"] == "R3A_uncooled"].sort_values("t")
    r3b = r3[r3["run_id"] == "R3B_closed_q3"].sort_values("t")
    r3c = r3[r3["run_id"] == "R3C_cooled_q3_g0.8"].sort_values("t")
    ax.axhline(0.0, color=C_MUTED, ls=":", lw=0.85)
    ax.plot(r3a["t"], r3a["E_cluster"] - r3a["E_cluster"].iloc[0], color=C_MUTED, lw=1.55, label=r"R3A uncooled ($q=0$)")
    ax.plot(r3b["t"], r3b["E_cluster"] - r3b["E_cluster"].iloc[0], color=C_AMBER, ls="--", lw=1.65, label=r"R3B closed ($q=3, \gamma=0$)")
    ax.plot(r3c["t"], r3c["E_cluster"] - r3c["E_cluster"].iloc[0], color=C_BLUE, lw=1.9, label=r"R3C cooled $\Delta E_{\mathrm{cluster}}$")
    ax.plot(r3c["t"], r3c["E_rad_sink"], color=C_GREEN, lw=1.75, label=r"R3C radiated $E_{\mathrm{sink}}$")
    ax.set_xlim(0.0, float(r3c["t"].max()) + 0.4)
    ax.set_ylim(-0.052, 0.088)
    _leg(ax, loc="lower left", bbox_to_anchor=(0.015, 0.025), fontsize=6.15)

    g_r3 = _get_val(rsum, "R3C_cooled", "max_gauss_err")
    de_r3 = _get_val(rsum, "R3C_cooled", "dE_cluster")
    sr_r3 = _get_val(rsum, "R3C_cooled", "sig_tighten_ratio")
    ax.text(
        0.02, 0.96,
        rf"$\Delta E_{{\mathrm{{cl}}}}={de_r3:.4f}$ | Gauss: {g_r3:.1e}" + "\n" + rf"$\sigma_d$ ratio: {sr_r3:.3f} (zero friction)",
        transform=ax.transAxes, fontsize=6.15, va="top", ha="left", bbox=BOX_KW,
    )

    ins = ax.inset_axes([0.54, 0.56, 0.42, 0.36])
    _style_inset(ins)
    ins.plot(r3a["t"], r3a["sigma_d"], color=C_MUTED, lw=1.15, label="q=0")
    ins.plot(r3c["t"], r3c["sigma_d"], color=C_VERM, lw=1.25, label="cooled")
    ins.set_title(r"Triangle asymmetry $\sigma_d(t)$", fontsize=5.9, pad=2.0, fontweight="bold")
    ins.set_xlabel(r"$t$", fontsize=5.8, labelpad=1.0)
    ins.legend(loc="upper right", fontsize=5.4, frameon=True, facecolor="#ffffff", edgecolor=C_BOX_ED, borderpad=0.2)

    _save(fig, "fig2_live_fusion_fission_and_farfield_cooling.png")


# ---------------------------------------------------------------------------
# Figure 3: Autonomous & Undriven Free-Wave Photofission (P1-P4, EC2)
# ---------------------------------------------------------------------------
def build_fig3() -> None:
    psum = pd.read_csv(CSV_DIR / "resonant_photofission_summary.csv")
    p12 = pd.read_csv(CSV_DIR / "exp_p1_p2_action_spectrum_and_fvi.csv")
    p3 = pd.read_csv(CSV_DIR / "exp_p3_rabi_threshold_and_2pi_control.csv")
    p4 = pd.read_csv(CSV_DIR / "exp_p4_backaction_ledger_and_freewave.csv")
    ec2 = pd.read_csv(CSV_DIR / "exp_ec2_undriven_freewave_photofission.csv")
    ecsum = pd.read_csv(CSV_DIR / "paper4_closure_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.1))
    fig.subplots_adjust(left=0.068, right=0.962, top=0.935, bottom=0.072, wspace=0.25, hspace=0.31)

    # (a) P1-P2: Action spectrum, FVI & polarization lockout
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) Photofission Action Spectrum & Controls (P1-P2)",
        r"Carrier frequency $\omega_L / \omega_0$",
        r"Peak separation $d_{\mathrm{unw}}^{\max}$",
    )
    sp = (
        p12[p12["subexp"] == "P1_spectrum"]
        .groupby("w_ratio", as_index=False)["d_unw"]
        .max()
        .sort_values("w_ratio")
    )
    ax.axhline(2.195, color=C_MUTED, ls=":", lw=0.95, label=r"Equilibrium $d_{\mathrm{eq}}$")
    ax.plot(sp["w_ratio"], sp["d_unw"], "o-", color=C_BLUE, lw=2.0, ms=5.5, label=r"P1 ($1\times$ fluence, $\mathbf{e}_\parallel$)")

    def _pt(rid: str) -> tuple[float, float]:
        sub = p12[p12["run_id"] == rid]
        return float(sub["w_ratio"].iloc[0]), float(sub["d_unw"].max())

    x_b19, y_b19 = _pt("P2_Blue_1.90_4x")
    x_b23, y_b23 = _pt("P2_Blue_2.30_6.25x")
    x_perp, y_perp = _pt("P2_Res_1x_perp")
    ax.scatter([x_b19], [y_b19], s=68, marker="s", color=C_VERM, edgecolor=C_BLACK, lw=0.7, zorder=6, label=r"P2 blue $3.81\times$ fluence")
    ax.scatter([x_b23], [y_b23], s=76, marker="D", color=C_AMBER, edgecolor=C_BLACK, lw=0.7, zorder=6, label=r"P2 blue $5.92\times$ fluence")
    ax.scatter([x_perp], [y_perp], s=84, marker="^", color=C_PURPLE, edgecolor=C_BLACK, lw=0.7, zorder=6, label=r"P2 $\mathbf{e}_\perp$ ($1\times$, $0.90\omega_0$)")

    fvi_r = _get_val(psum, "P2", "fvi_recoil_ratio")
    pol_r = _get_val(psum, "P2", "pol_dipole_ratio")
    ax.annotate(
        r"$0.55\,\omega_0$ peak" + "\n" + f"({sp['d_unw'].max():.2f})",
        xy=(0.55, 9.236518), xytext=(0.95, 8.95),
        fontsize=6.4, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95), bbox=LBL_BG,
    )
    ax.text(
        0.52, 0.56,
        f"Freq > intensity: {fvi_r:.1f}x\n"
        f"Pol. lockout: {pol_r:.1f}x",
        transform=ax.transAxes, fontsize=6.4, va="top", ha="left", bbox=BOX_KW,
    )
    ax.set_xlim(0.25, 2.45)
    ax.set_ylim(1.65, 10.65)
    _leg(ax, loc="upper right", bbox_to_anchor=(0.985, 0.985), fontsize=6.0)

    # (b) P3: Pulse-area threshold & heavy-core 2pi coherent Rabi rescue
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) Pulse-Area Threshold & $2\pi$ Rabi Rescue (P3)",
        r"Pulse area $\Theta / \pi$",
        r"Peak separation $d_{\mathrm{unw}}^{\max}$",
    )
    p3a = (
        p3[p3["subexp"] == "P3A_threshold"]
        .groupby("area_mult", as_index=False)["d_unw"]
        .max()
        .sort_values("area_mult")
    )
    th_crit = _get_val(psum, "P3A", "theta_crit_pi")
    ax.axvline(th_crit, color=C_VERM, ls="--", lw=1.2, label=rf"$\Theta_{{\mathrm{{crit}}}}={th_crit:.3f}\pi$")
    ax.plot(p3a["area_mult"], p3a["d_unw"], "o-", color=C_BLUE, lw=2.0, ms=5.5, label=r"P3A ($M=12$, $0.90\omega_0$)")
    ax.set_xlim(0.15, 2.12)
    ax.set_ylim(1.8, 8.6)
    _leg(ax, loc="upper left", bbox_to_anchor=(0.015, 0.985), fontsize=6.5)

    ins = ax.inset_axes([0.46, 0.14, 0.50, 0.45])
    _style_inset(ins)
    h1 = p3[p3["run_id"] == "P3B_Hvy_a1.00pi"].sort_values("t")
    h2 = p3[p3["run_id"] == "P3B_Hvy_a2.00pi"].sort_values("t")
    supp = _get_val(psum, "P3B", "hvy_recoil_suppression")
    ins.plot(h1["t"], h1["d_unw"], color=C_VERM, lw=1.55, label=rf"$1\pi$ ({h1['d_unw'].max():.2f})")
    ins.plot(h2["t"], h2["d_unw"], color=C_GREEN, lw=1.55, label=rf"$2\pi$ ({h2['d_unw'].max():.2f})")
    ins.set_title(rf"P3B $M=25{{,}}000$ ({supp:.1f}x supp.)", fontsize=6.0, pad=2.2, fontweight="bold")
    ins.set_xlabel(r"$t$", fontsize=5.8, labelpad=1.0)
    ins.set_ylabel(r"$d_{\mathrm{unw}}$", fontsize=5.8, labelpad=1.0)
    ins.legend(loc="upper left", fontsize=5.6, frameon=True, facecolor="#ffffff", edgecolor=C_BOX_ED, borderpad=0.2)

    # (c) EC2: 100% Undriven free-wave photofission (E_ext == 0, n = 3.45)
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) Undriven Free-Wave Photofission ($E_{\mathrm{ext}}\equiv 0$, EC2)",
        r"Time $t$",
        r"Unwrapped separation $d_{\mathrm{unw}}(t)$",
    )
    ec2_tr = ec2[ec2["record_type"] == "trace"]
    ec2_specs = [
        ("EC2A_res_par", C_VERM, "-", r"EC2A res. $\mathbf{e}_\parallel$ (5.59)"),
        ("EC2C_res_perp", C_PURPLE, "--", r"EC2C res. $\mathbf{e}_\perp$ (2.49)"),
        ("EC2B_off_2xE", C_BLUE, "-.", r"EC2B $2\times E$ off-res. (2.32)"),
        ("EC2D_silent", C_MUTED, ":", r"EC2D silent ($E_{\mathrm{EM}}=0$)"),
    ]
    for rid, col, ls, lab in ec2_specs:
        sub = ec2_tr[ec2_tr["run_id"] == rid].sort_values("t")
        ax.plot(sub["t"], sub["d_unw"], color=col, ls=ls, lw=1.8, label=lab)
    ax.set_xlim(0.0, float(ec2_tr["t"].max()) + 0.5)
    ax.set_ylim(1.90, 6.20)
    _leg(ax, loc="upper left", bbox_to_anchor=(0.015, 0.985), fontsize=6.4)
    ax.text(
        0.54, 0.42,
        r"$n=3.45,\; q=2.0$" + "\n" + r"No external drive",
        transform=ax.transAxes, fontsize=6.4, va="top", ha="left", bbox=BOX_KW,
    )

    # (d) P4A & EC2A: Closed electromagnetic energy transfer ledgers
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) Closed EM Energy-Transfer Ledgers (EC2A, P4A)",
        r"Time $t$",
        r"Energy change ($\Delta E_{\mathrm{EM}},\; \Delta E_{\mathrm{matter}},\; \Delta E_{\mathrm{led}}$)",
    )
    e2a = ec2_tr[ec2_tr["run_id"] == "EC2A_res_par"].sort_values("t")
    ax.axhline(0.0, color=C_MUTED, ls=":", lw=0.8)
    ax.plot(e2a["t"], e2a["dE_em"], color=C_BLUE, lw=1.85, label=r"EC2A $\Delta E_{\mathrm{EM}}$")
    ax.plot(e2a["t"], e2a["dE_matter"], color=C_VERM, lw=1.85, label=r"EC2A $\Delta E_{\mathrm{matter}}$")
    ax.plot(e2a["t"], e2a["dE_ledger"], color=C_BLACK, ls="--", lw=1.35, label=r"EC2A residual $\Delta E_{\mathrm{led}}$")
    de_led_e = _get_val(ecsum, "EC2A_res_par", "max_dE_ledger")
    pm_e = _get_val(ecsum, "EC2A_res_par", "max_P_minus") * 100.0
    g_e = _get_val(ecsum, "EC2A_res_par", "max_gauss_err")
    ax.text(
        0.02, 0.045,
        f"EC2A |dE_led|={de_led_e:.2e} | P_-={pm_e:.3f}%\nGauss: {g_e:.1e}",
        transform=ax.transAxes, fontsize=6.1, va="bottom", ha="left", bbox=BOX_KW,
    )
    ax.set_xlim(0.0, float(e2a["t"].max()) + 0.5)
    ax.set_ylim(-0.22, 0.24)
    _leg(ax, loc="upper left", bbox_to_anchor=(0.015, 0.985), fontsize=6.15)

    ins = ax.inset_axes([0.55, 0.22, 0.42, 0.36])
    _style_inset(ins)
    p4a = p4[p4["run_id"] == "P4A_Res_BA"].sort_values("t")
    dm_tot = (p4a["T_kin"] + p4a["V_core"] + p4a["E_kd"] + p4a["E_em_ind"]) - float(
        (p4a["T_kin"] + p4a["V_core"] + p4a["E_kd"] + p4a["E_em_ind"]).iloc[0]
    )
    ins.plot(p4a["t"], p4a["W_laser"], color=C_GREEN, lw=1.4, label=r"$W_{\mathrm{las}}$")
    ins.plot(p4a["t"], dm_tot, color=C_PURPLE, ls="--", lw=1.3, label=r"$\Delta E_{\mathrm{tot}}$")
    de_p4 = _get_val(psum, "P4A", "res_BA_max_dE_ledger")
    ins.set_title(rf"P4A $|\Delta E_{{\mathrm{{led}}}}|={de_p4:.2e}$", fontsize=5.8, pad=2.0, fontweight="bold")
    ins.set_xlabel(r"$t$", fontsize=5.8, labelpad=1.0)
    ins.legend(loc="lower right", fontsize=5.4, frameon=True, facecolor="#ffffff", edgecolor=C_BOX_ED, borderpad=0.2)

    _save(fig, "fig3_autonomous_and_freewave_photofission.png")


# ---------------------------------------------------------------------------
# Figure 4: Radiative Self-Assembly, Pauli Phases & Dirac-Sea Audit (SA1-2, EC1)
# ---------------------------------------------------------------------------
def build_fig4() -> None:
    sa1 = pd.read_csv(CSV_DIR / "exp_sa1_radiative_condensation.csv")
    sa2 = pd.read_csv(CSV_DIR / "exp_sa2_pauli_phase_diagram.csv")
    sasum = pd.read_csv(CSV_DIR / "self_assembly_summary.csv")
    ec1 = pd.read_csv(CSV_DIR / "exp_ec1_dirac_sea_and_seaclean_sa.csv")
    ecsum = pd.read_csv(CSV_DIR / "paper4_closure_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.1))
    fig.subplots_adjust(left=0.068, right=0.962, top=0.935, bottom=0.072, wspace=0.25, hspace=0.31)

    # (a) SA1: K=6 radiative condensation vs uncooled bounce
    ax = axes[0, 0]
    _style_ax(
        ax,
        r"(a) Radiative Condensation vs. Virial Bounce ($K=6$, SA1)",
        r"Time $t$",
        r"Core kinetic energy $T_{\mathrm{kin}}(t)$",
    )
    sa_specs = [
        ("SA1A_K6_q0", C_MUTED, ":", r"SA1A uncooled ($q=0$)"),
        ("SA1B_K6_closed", C_AMBER, "--", r"SA1B closed ($q=3, \gamma=0$)"),
        ("SA1C_K6_cool", C_BLUE, "-", r"SA1C cooled ($q=3, \gamma=0.9$)"),
    ]
    for rid, col, ls, lab in sa_specs:
        sub = sa1[sa1["run_id"] == rid].sort_values("t")
        ax.plot(sub["t"], sub["T_kin"], color=col, ls=ls, lw=1.65, label=lab)
    tk_a = _get_val(sasum, "SA1A", "T_kin_late")
    tk_c = _get_val(sasum, "SA1C", "T_kin_late")
    pct_cool = (1.0 - tk_c / tk_a) * 100.0
    esink = _get_val(sasum, "SA1C", "E_rad_sink_end")
    ax.text(
        0.02, 0.045,
        f"Late T_kin: -{pct_cool:.1f}% vs q=0\nE_sink = {esink:.3f} (zero friction)",
        transform=ax.transAxes, fontsize=6.2, va="bottom", ha="left", bbox=BOX_KW,
    )
    ax.set_xlim(0.0, float(sa1["t"].max()) + 0.5)
    ax.set_ylim(0.0, 0.185)
    _leg(ax, loc="upper left", bbox_to_anchor=(0.015, 0.985), fontsize=6.2)

    ins = ax.inset_axes([0.56, 0.58, 0.41, 0.34])
    _style_inset(ins)
    sc = sa1[sa1["run_id"] == "SA1C_K6_cool"].sort_values("t")
    ins.plot(sc["t"], sc["E_rad_sink"], color=C_GREEN, lw=1.35, label=r"$E_{\mathrm{sink}}$")
    ins.plot(sc["t"], sc["E_cluster"] - sc["E_cluster"].iloc[0], color=C_VERM, lw=1.25, label=r"$\Delta E_{\mathrm{cl}}$")
    ins.axhline(0.0, color=C_MUTED, ls=":", lw=0.7)
    ins.set_title("SA1C radiative ledger", fontsize=5.9, pad=2.0, fontweight="bold")
    ins.set_xlabel(r"$t$", fontsize=5.8, labelpad=1.0)
    ins.legend(loc="lower left", fontsize=5.3, frameon=True, facecolor="#ffffff", edgecolor=C_BOX_ED, borderpad=0.18)

    # (b) SA2: Pauli condensation phase diagram + static K=6 morphologies
    ax = axes[0, 1]
    _style_ax(
        ax,
        r"(b) Pauli-Controlled Condensation Phases (SA2)",
        r"System size & fermion filling $(K, N_f)$",
        r"Late-stage mean bonds $\langle N_{\mathrm{bonds}} \rangle$",
    )
    exps_sa2 = ["SA2A_Nf1", "SA2A_Nf2", "SA2A_Nf4", "SA1C", "SA2B_Nf2", "SA2B_Nf3", "SA2B_Nf6"]
    xlabs_sa2 = ["K=4\nNf=1", "K=4\nNf=2", "K=4\nNf=4", "K=6\nNf=1", "K=6\nNf=2", "K=6\nNf=3", "K=6\nNf=6"]
    x_pos = np.array([0.0, 0.9, 1.8, 3.1, 4.0, 4.9, 5.8])
    nb_vals = [_get_val(sasum, e, "N_bonds_late") for e in exps_sa2]
    bcols = [C_BLUE, C_SKY, C_PURPLE, C_GREEN, C_AMBER, C_VERM, C_SLATE]
    ax.axvline(2.45, color="#94a3b8", ls=":", lw=1.0)
    ax.bar(x_pos, nb_vals, width=0.68, color=bcols, edgecolor=C_BLACK, lw=0.55)
    for xp, nv in zip(x_pos, nb_vals):
        ax.text(xp, nv + 0.09, f"{nv:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    k4_drop = (1.0 - nb_vals[2] / nb_vals[0]) * 100.0
    k6_drop = (1.0 - nb_vals[6] / nb_vals[3]) * 100.0
    ax.text(1.35, 3.68, f"K=4 freeze: -{k4_drop:.1f}%", ha="center", va="center", fontsize=6.1, color=C_BLUE, fontweight="bold", bbox=BOX_KW)
    ax.text(4.45, 5.65, f"K=6 freeze: -{k6_drop:.1f}%", ha="center", va="center", fontsize=6.2, color=C_GREEN, fontweight="bold", bbox=BOX_KW)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(xlabs_sa2, fontsize=6.8)
    ax.set_ylim(0.0, 6.80)

    ins = ax.inset_axes([0.07, 0.63, 0.34, 0.29])
    _style_inset(ins)
    st6 = sa2[(sa2["record_type"] == "static_morph") & (sa2["K"] == 6)]
    for morph, col, ls, m_lbl in [
        ("Octahedron (12b)", C_GREEN, "-", "Octahedron"),
        ("2x Triangles (6b)", C_VERM, "--", "2x Tri"),
        ("3x Dimers (3b)", C_AMBER, "-.", "3x Dim"),
        ("Monomers (inf)", C_MUTED, ":", "Monomers"),
    ]:
        sub = st6[st6["morphology"] == morph].sort_values("n_f")
        ins.plot(sub["n_f"], sub["E_tot"] - sub["n_f"] * 1.188615, color=col, ls=ls, lw=1.25, label=m_lbl)
    ins.axhline(0.0, color=C_MUTED, ls=":", lw=0.6)
    ins.set_title(r"K=6 static $\Delta E$ vs $N_f$", fontsize=5.8, pad=2.0, fontweight="bold")
    ins.set_xlabel(r"$N_f$", fontsize=5.6, labelpad=0.8)
    ins.legend(loc="upper left", fontsize=4.9, frameon=True, facecolor="#ffffff", edgecolor=C_BOX_ED, ncol=2, borderpad=0.16)

    # (c) EC1A vs EC1B: Exact 20-pole Zolotarev Dirac-sea leakage audit
    ax = axes[1, 0]
    _style_ax(
        ax,
        r"(c) 20-Pole Zolotarev Dirac-Sea Audit (EC1A vs. EC1B)",
        r"Trajectory",
        r"Max negative-band leakage $\max P_-$ (%)",
    )
    ec_ck = ec1[ec1["record_type"] == "checkpoint"]
    runs_c = [
        ("EC1A_R3C", "R3C\nM1.6"),
        ("EC1A_SA1C", "SA1C\nM1.6"),
        ("EC1A_SA2A_Nf1", "SA2\nNf=1"),
        ("EC1A_SA2A_Nf2", "SA2\nNf=2"),
        ("EC1A_SA2A_Nf4", "SA2\nNf=4"),
        ("EC1B_SA2A_M24_Nf1", "M2.4\nNf=1"),
        ("EC1B_SA2A_M24_Nf2", "M2.4\nNf=2"),
        ("EC1B_SA2A_M24_Nf4", "M2.4\nNf=4"),
    ]
    pm_pcts = [float(ec_ck[ec_ck["run_id"] == r]["P_minus_max"].max()) * 100.0 for r, _ in runs_c]
    xs_c = np.array([0.0, 1.05, 2.10, 3.15, 4.20, 5.65, 6.70, 7.75])
    cols_c = [C_BLUE] * 5 + [C_GREEN] * 3
    ax.axvline(4.925, color="#94a3b8", ls=":", lw=1.0)
    ax.bar(xs_c, pm_pcts, width=0.68, color=cols_c, edgecolor=C_BLACK, lw=0.55)
    for xp, pv in zip(xs_c, pm_pcts):
        ax.text(xp, pv + 0.004, f"{pv:.3f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax.axhline(0.20, color=C_VERM, ls="--", lw=1.0, label="0.20% reference bound")
    ax.text(2.10, 0.215, "Baseline EC1A (M=1.6)", ha="center", fontsize=6.4, color=C_BLUE, fontweight="bold")
    ax.text(6.70, 0.215, "Sea-clean EC1B (M=2.4)", ha="center", fontsize=6.4, color=C_GREEN, fontweight="bold")
    ax.set_xticks(xs_c)
    ax.set_xticklabels([lbl for _, lbl in runs_c], fontsize=7.0)
    ax.set_ylim(0.0, 0.255)
    _leg(ax, loc="upper right", bbox_to_anchor=(0.985, 0.85), fontsize=6.2)

    # (d) EC1B: Sea-clean monotonic SA1 cooling + K=4 positive-band margin inset
    ax = axes[1, 1]
    _style_ax(
        ax,
        r"(d) Sea-Clean Monotonic Cooling & Positive Margin (EC1B)",
        r"Radiative coupling $q_{\mathrm{rad}}$",
        r"Late kinetic energy $T_{\mathrm{kin,late}}$",
    )
    qs = [0.0, 1.0, 1.5, 2.0]
    rids_16 = ["EC1B_SA1_M16_q00", "EC1B_SA1_M16_q10", "EC1B_SA1_M16_q15", "EC1B_SA1_M16_q20"]
    rids_24 = ["EC1B_SA1_M24_q00", "EC1B_SA1_M24_q10", "EC1B_SA1_M24_q15", "EC1B_SA1_M24_q20"]
    tk16 = [_get_val(ecsum, r, "T_kin_late") for r in rids_16]
    tk24 = [_get_val(ecsum, r, "T_kin_late") for r in rids_24]
    ax.plot(qs, tk16, "s--", color=C_BLUE, lw=1.8, ms=5.2, label=r"$M_{\mathrm{bulk}}=1.6$ (-40.6%)")
    ax.plot(qs, tk24, "o-", color=C_GREEN, lw=2.0, ms=5.5, label=r"$M_{\mathrm{bulk}}=2.4$ (-58.8%)")
    for qv, v24 in zip(qs, tk24):
        if np.isclose(qv, 1.0):
            ax.text(qv + 0.055, v24 + 0.0022, f"{v24:.4f}", ha="left", va="bottom", fontsize=6.0, color=C_GREEN, fontweight="bold", bbox=LBL_BG)
        else:
            ax.text(qv, v24 - 0.0040, f"{v24:.4f}", ha="center", va="top", fontsize=6.0, color=C_GREEN, fontweight="bold", bbox=LBL_BG)
    ax.set_xlim(-0.14, 2.16)
    ax.set_ylim(0.015, 0.092)
    _leg(ax, loc="upper right", bbox_to_anchor=(0.985, 0.985), fontsize=6.4)

    ins = ax.inset_axes([0.10, 0.12, 0.40, 0.37])
    _style_inset(ins)
    floors = {
        "EC1B_SA2A_M24_Nf1": (_get_val(ecsum, "EC1_floors_M24", "K4_Tet_Nf1_min"), C_BLUE, "Nf=1"),
        "EC1B_SA2A_M24_Nf2": (_get_val(ecsum, "EC1_floors_M24", "K4_Tet_Nf2_min"), C_AMBER, "Nf=2"),
        "EC1B_SA2A_M24_Nf4": (_get_val(ecsum, "EC1_floors_M24", "K4_Tet_Nf4_min"), C_VERM, "Nf=4"),
    }
    ec_tr = ec1[(ec1["group"] == "EC1B_SA2A") & (ec1["record_type"] == "trace")]
    for rid, (flr, col, lab) in floors.items():
        sub = ec_tr[ec_tr["run_id"] == rid].sort_values("t")
        ins.plot(sub["t"], sub["E_kd"] - flr, color=col, lw=1.25, label=lab)
    ins.axhline(0.0, color=C_BLACK, ls="--", lw=0.8)
    ins.set_title(r"$E_{\mathrm{KD}} - E_{1s,\min}$ ($M=2.4$)", fontsize=5.8, pad=2.0, fontweight="bold")
    ins.set_xlabel(r"$t$", fontsize=5.6, labelpad=0.8)
    ins.legend(loc="upper right", fontsize=5.2, frameon=True, facecolor="#ffffff", edgecolor=C_BOX_ED, borderpad=0.18)

    _save(fig, "fig4_radiative_self_assembly_and_pauli_phases.png")


# ---------------------------------------------------------------------------
# Figure 5: 8-Core Primordial Condensation & Chemical Sorting (SA3-SA4)
# ---------------------------------------------------------------------------
def build_fig5() -> None:
    sa34 = pd.read_csv(CSV_DIR / "exp_sa3_sa4_8core_and_chemical_sorting.csv")
    sasum = pd.read_csv(CSV_DIR / "self_assembly_summary.csv")

    fig = plt.figure(figsize=(12.8, 9.1))
    gs = fig.add_gridspec(2, 2, left=0.068, right=0.962, top=0.935, bottom=0.072, wspace=0.25, hspace=0.31)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])

    tr = sa34[sa34["record_type"] == "trace"]
    fc = sa34[sa34["record_type"] == "final_core"]

    # (a) SA3: 8-core primordial condensation ensemble
    _style_ax(
        ax_a,
        r"(a) 8-Core Primordial Condensation Ensemble (SA3)",
        r"Time $t$",
        r"Active bond count $N_{\mathrm{bonds}}(t)$",
    )
    seeds = ["SA3_Nf2_s31", "SA3_Nf2_s32", "SA3_Nf2_s33"]
    seed_dfs = [tr[tr["run_id"] == s].sort_values("t") for s in seeds]
    t_common = seed_dfs[0]["t"].to_numpy(dtype=float)
    nb_stack = np.vstack([d["N_bonds"].to_numpy(dtype=float) for d in seed_dfs])
    for i, d in enumerate(seed_dfs):
        ax_a.plot(d["t"], d["N_bonds"], color=C_SKY, lw=1.0, alpha=0.65, label="Cooled $N_f=2$ seeds" if i == 0 else None)
    ax_a.plot(t_common, nb_stack.mean(axis=0), color=C_BLUE, lw=2.2, label=r"$N_f=2$ mean ($\langle N_b\rangle=6.24$)")
    nf4 = tr[tr["run_id"] == "SA3_Nf4_s31"].sort_values("t")
    q0 = tr[tr["run_id"] == "SA3_Nf2_q0"].sort_values("t")
    ax_a.plot(nf4["t"], nf4["N_bonds"], color=C_GREEN, ls="--", lw=1.55, label=r"Cooled $N_f=4$ (seed 31)")
    ax_a.plot(q0["t"], q0["N_bonds"], color=C_MUTED, ls=":", lw=1.45, label=r"Uncooled $N_f=2$ ($q=0$)")
    nb_mean = float(np.mean([_get_val(sasum, s, "N_bonds_late") for s in seeds]))
    smax_mean = float(np.mean([_get_val(sasum, s, "S_max_late") for s in seeds]))
    ntri_mean = float(np.mean([_get_val(sasum, s, "N_tri_late") for s in seeds]))
    ax_a.text(
        0.53, 0.045,
        f"3-seed late mean:\nNb={nb_mean:.2f}, Smax={smax_mean:.2f}, Ntri={ntri_mean:.2f}",
        transform=ax_a.transAxes, fontsize=6.1, va="bottom", ha="left", bbox=BOX_KW,
    )
    ax_a.set_xlim(0.0, float(t_common.max()) + 0.5)
    ax_a.set_ylim(-0.3, 10.6)
    _leg(ax_a, loc="upper left", bbox_to_anchor=(0.015, 0.985), fontsize=6.15)

    # (b) SA3: Radiative capture-flash spectroscopy (P_rad vs N_bonds)
    _style_ax(
        ax_b,
        r"(b) Radiative Capture-Flash Spectroscopy (SA3 s31)",
        r"Time $t$",
        r"Radiated power $P_{\mathrm{rad}}(t) \times 10^3$",
    )
    s31 = tr[tr["run_id"] == "SA3_Nf2_s31"].sort_values("t")
    ax_b.fill_between(s31["t"], 0.0, s31["P_rad"] * 1e3, color=C_VERM, alpha=0.22)
    l1 = ax_b.plot(s31["t"], s31["P_rad"] * 1e3, color=C_VERM, lw=1.45, label=r"$P_{\mathrm{rad}}(t)$ (bursts)")
    ax_b2 = ax_b.twinx()
    ax_b2.set_ylabel(r"Bond count $N_{\mathrm{bonds}}(t)$", color=C_BLUE, fontsize=8.4)
    ax_b2.tick_params(axis="y", colors=C_BLUE, labelsize=7.7)
    l2 = ax_b2.plot(s31["t"], s31["N_bonds"], color=C_BLUE, lw=1.7, alpha=0.92, label=r"$N_{\mathrm{bonds}}(t)$")
    ax_b2.set_ylim(-0.4, 10.5)
    ax_b.set_xlim(0.0, float(s31["t"].max()) + 0.5)
    ax_b.set_ylim(0.0, float((s31["P_rad"] * 1e3).max()) * 1.28)
    b_lo = min(_get_val(sasum, f"SA3_flash_s{k}", "burst_ratio") for k in (31, 32, 33))
    b_hi = max(_get_val(sasum, f"SA3_flash_s{k}", "burst_ratio") for k in (31, 32, 33))
    ax_b.text(
        0.02, 0.96,
        f"3-seed burst ratio:\n{b_lo:.2f}x - {b_hi:.2f}x mean",
        transform=ax_b.transAxes, fontsize=6.2, va="top", ha="left", bbox=BOX_KW,
    )
    lines_b = l1 + l2
    ax_b.legend(
        lines_b, [ln.get_label() for ln in lines_b],
        loc="upper right", bbox_to_anchor=(0.985, 0.985), fontsize=6.2,
        facecolor="#ffffff", edgecolor=C_BOX_ED, framealpha=0.94,
    )

    # (c) SA4: Heteronuclear 4A + 4B chemical sorting
    _style_ax(
        ax_c,
        r"(c) Heteronuclear $4A+4B$ Chemical Sorting (SA4)",
        r"Time $t$",
        r"Pair bonds (2-seed mean)",
    )
    s41 = tr[tr["run_id"] == "SA4_4A4B_s41"].sort_values("t")
    s42 = tr[tr["run_id"] == "SA4_4A4B_s42"].sort_values("t")
    t4 = s41["t"].to_numpy(dtype=float)
    nab = 0.5 * (s41["N_AB"].to_numpy(dtype=float) + s42["N_AB"].to_numpy(dtype=float))
    naa = 0.5 * (s41["N_AA"].to_numpy(dtype=float) + s42["N_AA"].to_numpy(dtype=float))
    nbb = 0.5 * (s41["N_BB"].to_numpy(dtype=float) + s42["N_BB"].to_numpy(dtype=float))
    ax_c.plot(t4, nab, color=C_GREEN, lw=2.0, label=r"$N_{AB}$ (heterophilic)")
    ax_c.plot(t4, naa, color=C_BLUE, lw=1.6, ls="--", label=r"$N_{AA}$ (large-large)")
    ax_c.plot(t4, nbb, color=C_VERM, lw=1.6, ls=":", label=r"$N_{BB}$ (small-small)")
    awc = _get_val(sasum, "SA4_mean", "alpha_WC_late_mean")
    qa = _get_val(sasum, "SA4_mean", "Q_A_late_mean")
    qb = _get_val(sasum, "SA4_mean", "Q_B_late_mean")
    ax_c.set_xlim(0.0, float(t4.max()) + 0.5)
    ax_c.set_ylim(-0.2, 6.8)
    _leg(ax_c, loc="upper left", bbox_to_anchor=(0.015, 0.985), fontsize=6.3)

    awc_fin_vals = []
    p_rand_fin = 16.0 / 28.0
    for df_s in (s41, s42):
        sub_l = df_s[df_s["t"] >= 40.0]
        nb_l = sub_l["N_AB"].to_numpy(dtype=float) + sub_l["N_AA"].to_numpy(dtype=float) + sub_l["N_BB"].to_numpy(dtype=float)
        fab_l = np.where(nb_l > 0.0, sub_l["N_AB"].to_numpy(dtype=float) / nb_l, np.nan)
        awc_fin_vals.append(float(np.nanmean(1.0 - fab_l / p_rand_fin)))
    awc_fin = float(np.mean(awc_fin_vals))

    ins = ax_c.inset_axes([0.48, 0.61, 0.49, 0.32])
    _style_inset(ins)
    ins_vals = [qa, qb, awc, awc_fin]
    ins_cols = [C_BLUE, C_VERM, C_GREEN, C_AMBER]
    ins.bar([0, 1, 2, 3], ins_vals, color=ins_cols, edgecolor=C_BLACK, lw=0.55, width=0.62)
    ins.axhline(0.0, color=C_BLACK, lw=0.7)
    for ii, vv in enumerate(ins_vals):
        off = 0.08 if vv >= 0 else -0.10
        va = "bottom" if vv >= 0 else "top"
        ins.text(ii, vv + off, f"{vv:.2f}", ha="center", va=va, fontsize=5.2, fontweight="bold")
    ins.set_xticks([0, 1, 2, 3])
    ins.set_xticklabels([r"$Q_A$", r"$Q_B$", r"$\bar{\alpha}_{\mathrm{WC}}$", r"$\bar{\alpha}_{\mathrm{fin}}$"], fontsize=5.7)
    ins.set_ylim(-0.84, 2.95)
    ins.set_title("2-seed late charge & order", fontsize=5.8, pad=2.0, fontweight="bold")
    ax_c.set_ylim(-0.2, 8.2)

    # (d) Final unwrapped projected bond-network snapshots (SA3 s31 & SA4 s41)
    sub_gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.18)
    norm = Normalize(vmin=0.10, vmax=1.00)
    cmap = plt.cm.viridis

    for j, (rid, stitle) in enumerate([
        ("SA3_Nf2_s31", r"SA3 s31 (8-core)"),
        ("SA4_4A4B_s41", r"SA4 s41 ($4A+4B$)"),
    ]):
        ax_s = fig.add_subplot(sub_gs[0, j])
        pos = ax_s.get_position()
        ax_s.set_position([pos.x0, pos.y0 + 0.008, pos.width, pos.height - 0.045])
        ax_s.set_facecolor("#ffffff")
        df_c = fc[fc["run_id"] == rid].sort_values("core_idx")
        coords = df_c[["unw_x", "unw_y", "unw_z"]].to_numpy(dtype=float)
        coords -= coords.mean(axis=0, keepdims=True)
        # 2D PCA projection for cleanest visual separation
        _, _, vt = np.linalg.svd(coords, full_matrices=False)
        xy = coords @ vt[:2].T
        bstr = str(df_c["bonds_str"].iloc[0])
        if bstr != "none":
            for pair in bstr.split(";"):
                u_i, v_i = map(int, pair.split("-"))
                ax_s.plot(
                    [xy[u_i, 0], xy[v_i, 0]], [xy[u_i, 1], xy[v_i, 1]],
                    color="#64748b", lw=1.4, zorder=1,
                )
        q_arr = df_c["Q_core"].to_numpy(dtype=float)
        sp_arr = df_c["species"].to_numpy(dtype=int)
        for sp_val, mk, sz in [(0, "o", 125), (1, "s", 110)]:
            mask = sp_arr == sp_val
            if np.any(mask):
                ax_s.scatter(
                    xy[mask, 0], xy[mask, 1],
                    c=q_arr[mask], cmap=cmap, norm=norm,
                    marker=mk, s=sz, edgecolor=C_BLACK, lw=0.85, zorder=3,
                )
        for ci in range(len(xy)):
            ax_s.text(
                xy[ci, 0], xy[ci, 1], str(ci),
                ha="center", va="center", fontsize=6.0,
                color="#ffffff" if q_arr[ci] < 0.65 else C_BLACK,
                fontweight="bold", zorder=4,
            )
        ax_s.set_title(stitle, fontweight="bold", fontsize=8.3, pad=3.5)
        ax_s.set_xlabel("PC1", fontsize=7.2, labelpad=2.0)
        if j == 0:
            ax_s.set_ylabel("PC2", fontsize=7.2, labelpad=2.0)
        ax_s.grid(True, color=C_GRID, ls=":", lw=0.55)
        ax_s.set_aspect("equal", adjustable="datalim")
        ax_s.margins(0.20)
        ax_s.tick_params(labelsize=6.5)
        for sp in ax_s.spines.values():
            sp.set_color(C_SLATE)
            sp.set_linewidth(0.8)

    fig.text(
        0.545, 0.448,
        "(d) Unwrapped Final Bond Networks (PCA, \u25cb=A, \u25a1=B)",
        ha="left", va="bottom", fontweight="bold", fontsize=9.1,
    )
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.60, 0.012, 0.31, 0.016])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label(r"Voronoi real-space charge $Q_k$", fontsize=7.2, labelpad=2.0)
    cb.ax.tick_params(labelsize=6.5)

    _save(fig, "fig5_8core_primordial_and_chemical_sorting.png")


def main() -> None:
    _apply_pub_style()
    print("=== Building Paper 4 Consolidated 300-DPI Publication Figures ===")
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    print("=== Done ===")


if __name__ == "__main__":
    main()
