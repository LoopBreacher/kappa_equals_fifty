r"""Phase 11A verification: live coupled Maxwell-Kahler-Dirac QED back-reaction."""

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
from engines.dec_coupled_qed import CoupledMaxwellKDEngine


def run_phase11a_verification(
    out_dir: Path,
) -> tuple[
    dict[str, float],
    dict[str, object],
    pd.DataFrame,
    pd.DataFrame,
    dict[str, object],
    pd.DataFrame,
]:
    """Execute Experiments 11A-1, 11A-2, and 11A-3 headless and export CSVs."""
    print("=" * 78)
    print("PHASE 11A: LIVE COUPLED MAXWELL-KAHLER-DIRAC QED BACK-REACTION")
    print("=" * 78)
    t0 = time.perf_counter()

    cx65 = AKNCochainComplex(R_phys=6.5)
    eng65 = CoupledMaxwellKDEngine(cx65)
    cx85 = AKNCochainComplex(R_phys=8.5)
    eng85 = CoupledMaxwellKDEngine(cx85)

    # 1. Exp 11A-1: Exact QED invariants, variational Noether check & reversibility
    res_11a1 = eng65.audit_invariants_and_reversibility(q_run=2.0, m_run=0.65, dt=0.08, n_fwd=80)
    print(
        f"[1] Exp 11A-1 Invariants (R=6.5, N_tot={int(res_11a1['N_tot'])}): "
        f"noether_fd={res_11a1['noether_fd_err']:.2e}, cg={res_11a1['mean_cg_iters']:.2f}, "
        f"gauss_int={res_11a1['max_gauss_int']:.2e}, gauss_drift={res_11a1['max_gauss_drift_all']:.2e}, "
        f"divB={res_11a1['max_divB']:.2e}, dN={res_11a1['max_dNorm']:.2e}, "
        f"rel_dHtot={res_11a1['rel_dHtot']:.2e}, "
        f"rev=({res_11a1['rev_psi']:.2e}, {res_11a1['rev_A']:.2e}, {res_11a1['rev_E']:.2e})"
    )
    assert res_11a1["noether_fd_err"] < 1e-7
    assert res_11a1["max_gauss_int"] < 1e-11
    assert res_11a1["max_gauss_drift_all"] < 1e-11
    assert res_11a1["max_divB"] < 1e-14
    assert res_11a1["max_dNorm"] < 1e-11
    assert res_11a1["rel_dHtot"] < 5e-4
    assert res_11a1["rev_psi"] < 1e-9
    assert res_11a1["rev_A"] < 1e-11
    assert res_11a1["rev_E"] < 1e-11

    # 2. Exp 11A-2: Live radiation & Larmor q^2 scaling
    res_11a2 = eng85.audit_larmor_radiation(
        q_list=(0.25, 0.50, 1.00, 1.50, 2.00),
        m_rad=0.85,
        dt=0.08,
        n_steps=65,
    )
    rows_larmor: list[dict[str, float]] = res_11a2["rows_larmor"]  # type: ignore[assignment]
    p_peak = float(res_11a2["p_larmor_peak"])  # type: ignore[arg-type]
    p_far = float(res_11a2["p_larmor_far"])  # type: ignore[arg-type]
    q2_hb_peak = float(res_11a2["q2_HB_peak"])  # type: ignore[arg-type]
    q2_ratio = float(res_11a2["q2_dHtot_over_dHf"])  # type: ignore[arg-type]

    print(
        f"[2] Exp 11A-2 Larmor Radiation (R=8.5, N_tot={eng85.N_tot}): "
        f"p_peak={p_peak:.4f}, p_far={p_far:.4f}, "
        f"HB_peak(q=2)={q2_hb_peak:.6f}, dHtot/dHf(q=2)={q2_ratio:.5f}"
    )
    for row in rows_larmor:
        print(
            f"    q={row['q']:.2f} | HB_peak={row['H_B_peak']:.6f} (/q^2={row['H_B_peak_over_q2']:.5f}) "
            f"| HB_far={row['H_B_far']:.6f} (/q^2={row['H_B_far_over_q2']:.5f}) "
            f"| dHf={row['max_dHf']:.5f} | dHtot={row['max_dHtot']:.2e}"
        )

    assert 1.90 <= p_peak <= 2.05
    assert 1.95 <= p_far <= 2.05
    assert q2_hb_peak > 0.004
    assert q2_ratio < 0.005

    larmor_cols = [
        "q",
        "H_B_peak",
        "H_B_peak_over_q2",
        "H_B_far",
        "H_B_far_over_q2",
        "max_dHtot",
    ]
    df_larmor = pd.DataFrame([{c: row[c] for c in larmor_cols} for row in rows_larmor])
    df_exchange = pd.DataFrame(res_11a2["ts_q2"])  # type: ignore[arg-type]

    # 3. Exp 11A-3: Live two-fermion Coulomb back-reaction (zero pair force)
    res_11a3 = eng85.audit_two_fermion_coulomb(q_2b=3.5, m_val=0.80, dt=0.08, n_steps=70)
    stats_11a3: dict[str, dict[str, float]] = res_11a3["stats"]  # type: ignore[assignment]
    shift_rep = float(res_11a3["shift_rep"])  # type: ignore[arg-type]
    shift_att = float(res_11a3["shift_att"])  # type: ignore[arg-type]
    print(f"[3] Exp 11A-3 Two-Fermion Coulomb Back-Reaction (R=8.5, q=3.5, m=0.80):")
    for cfg_name in ("free_00", "repulsive_pp", "attractive_pm"):
        st = stats_11a3[cfg_name]
        print(
            f"    {cfg_name:14s} | sep: {st['sep_0']:.3f} -> {st['sep_T']:.3f} "
            f"| HE: {st['H_E0']:.3f} -> {st['H_ET']:.3f} | HB_T={st['H_BT']:.4f} "
            f"| Hf: {st['H_f0']:.3f} -> {st['H_fT']:.3f} "
            f"| gauss_int={st['max_gauss_int']:.2e} | dHtot={st['max_dHtot']:.2e}"
        )
    print(f"    Coulomb Shifts vs Free: rep={shift_rep:+.4f}, att={shift_att:+.4f}")

    assert stats_11a3["repulsive_pp"]["max_gauss_int"] < 1e-11
    assert stats_11a3["attractive_pm"]["max_gauss_int"] < 1e-11
    assert shift_rep > 0.50
    assert shift_att < -0.45

    df_two = pd.DataFrame(
        {
            "t": res_11a3["t"],
            "sep_free": res_11a3["sep_free"],
            "sep_repulsive_pp": res_11a3["sep_repulsive_pp"],
            "sep_attractive_pm": res_11a3["sep_attractive_pm"],
            "shift_repulsive": res_11a3["shift_repulsive_arr"],
            "shift_attractive": res_11a3["shift_attractive_arr"],
        }
    )

    rep_st = stats_11a3["repulsive_pp"]
    att_st = stats_11a3["attractive_pm"]
    free_st = stats_11a3["free_00"]
    summary_row = {
        **res_11a1,
        "rad_N_tot": float(eng85.N_tot),
        "p_larmor_peak": p_peak,
        "p_larmor_far": p_far,
        "q2_HB_peak": q2_hb_peak,
        "q2_HB_far": float(res_11a2["q2_HB_far"]),  # type: ignore[arg-type]
        "q2_max_dHf": float(res_11a2["q2_dHf"]),  # type: ignore[arg-type]
        "q2_max_dHtot": float(res_11a2["q2_dHtot"]),  # type: ignore[arg-type]
        "q2_dHtot_over_dHf": q2_ratio,
        "two_sep_0": free_st["sep_0"],
        "two_sep_free_T": free_st["sep_T"],
        "two_sep_rep_T": rep_st["sep_T"],
        "two_sep_att_T": att_st["sep_T"],
        "shift_repulsive": shift_rep,
        "shift_attractive": shift_att,
        "rep_HE0": rep_st["H_E0"],
        "rep_HET": rep_st["H_ET"],
        "rep_HBT": rep_st["H_BT"],
        "rep_Hf0": rep_st["H_f0"],
        "rep_HfT": rep_st["H_fT"],
        "rep_gauss_int": rep_st["max_gauss_int"],
        "rep_max_dHtot": rep_st["max_dHtot"],
        "att_HE0": att_st["H_E0"],
        "att_HET": att_st["H_ET"],
        "att_HBT": att_st["H_BT"],
        "att_Hf0": att_st["H_f0"],
        "att_HfT": att_st["H_fT"],
        "att_gauss_int": att_st["max_gauss_int"],
        "att_max_dHtot": att_st["max_dHtot"],
    }
    df_sum = pd.DataFrame([summary_row])

    out_dir.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(out_dir / "phase11a_qed_invariants_summary.csv", index=False)
    df_larmor.to_csv(out_dir / "phase11a_larmor_scaling.csv", index=False)
    df_exchange.to_csv(out_dir / "phase11a_energy_exchange_q2.csv", index=False)
    df_two.to_csv(out_dir / "phase11a_two_fermion_coulomb.csv", index=False)
    print(f"    Exported 4 Phase 11A CSVs in {time.perf_counter() - t0:.2f}s")

    return res_11a1, res_11a2, df_larmor, df_exchange, res_11a3, df_two


def render_phase11a_figure(
    res_11a1: dict[str, float],
    res_11a2: dict[str, object],
    df_larmor: pd.DataFrame,
    df_exchange: pd.DataFrame,
    res_11a3: dict[str, object],
    df_two: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render dark-theme 4-panel Phase 11A coupled Maxwell-Kahler-Dirac QED figure."""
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
        r"Phase 11A: Live Coupled Maxwell–Kähler–Dirac QED Back-Reaction on AKN Quasicrystal",
        color="#f8fafc",
        fontsize=13.5,
        fontweight="bold",
        y=0.968,
    )

    # --- Panel 1 (Top-Left): Live Fermion-EM Energy Exchange (q = 2.0) + Exp 11A-1 Badge ---
    ax1 = axes[0, 0]
    t_ex = df_exchange["t"].to_numpy()
    dh_f = df_exchange["dH_ferm"].to_numpy()
    dh_em = (df_exchange["dH_E"] + df_exchange["dH_B"]).to_numpy()
    hb_ex = df_exchange["H_B"].to_numpy()
    dh_tot = df_exchange["dH_tot"].to_numpy()

    ax1.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax1.plot(t_ex, dh_f, color=rose, linewidth=2.3, label=r"Fermion Shift $\Delta H_{\mathrm{ferm}}(t)$")
    ax1.plot(t_ex, dh_em, color=cyan, linewidth=2.3, label=r"EM Field Shift $\Delta(H_E + H_B)(t)$")
    ax1.plot(t_ex, hb_ex, color=amber, linestyle="-.", linewidth=2.1, label=r"Radiated Magnetic $H_B(t)$")
    ax1.plot(t_ex, dh_tot, color=emerald, linestyle="--", linewidth=1.9, label=r"Total Drift $\Delta H_{\mathrm{tot}}(t) \approx 0$")

    y_hi = max(float(np.max(np.abs(dh_f))), float(np.max(np.abs(dh_em)))) * 1.32
    ax1.set_xlim(0.0, float(t_ex[-1]) * 1.02)
    ax1.set_ylim(-y_hi * 1.38, y_hi * 1.25)
    ax1.set_title(
        r"Exp 11A-1 & 11A-2: Live Fermion–EM Energy Exchange ($q = 2.0$, $J_{\mathrm{ext}} = 0$)",
        color=fg_col,
        fontsize=10.8,
        fontweight="bold",
        pad=9,
    )
    ax1.set_xlabel(r"Evolution Time $t$ (Natural Units)", color=fg_col, fontsize=10)
    ax1.set_ylabel(r"Energy Shift $\Delta H(t)$", color=fg_col, fontsize=10)
    leg1 = ax1.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.9, framealpha=0.94)
    for txt in leg1.get_texts():
        txt.set_color(fg_col)
    ax1.text(
        0.97,
        0.04,
        f"Exp 11A-1 Invariants (R=6.5):\n"
        f"Noether FD err = {res_11a1['noether_fd_err']:.2e}\n"
        f"Gauss int = {res_11a1['max_gauss_int']:.2e}\n"
        f"div(B) = {res_11a1['max_divB']:.1e} | CG={res_11a1['mean_cg_iters']:.1f}\n"
        f"rev(80t) = ({res_11a1['rev_psi']:.1e}, {res_11a1['rev_A']:.1e})",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        color="#f8fafc",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    # --- Panel 2 (Top-Right): Equatorial Radiated |B| Wavefront Slice ---
    ax2 = axes[0, 1]
    snap_q2: dict[str, np.ndarray | float] = res_11a2["snap_q2"]  # type: ignore[assignment]
    fx = np.asarray(snap_q2["fx"], dtype=np.float64)
    fy = np.asarray(snap_q2["fy"], dtype=np.float64)
    b_mag = np.asarray(snap_q2["B_mag"], dtype=np.float64)
    t_snap = float(snap_q2["t_snap"])
    order = np.argsort(b_mag)
    vmax_b = max(float(np.percentile(b_mag, 99.2)), 1e-6)

    sc2 = ax2.scatter(
        fx[order],
        fy[order],
        c=np.clip(b_mag[order], 0.0, vmax_b),
        cmap="inferno",
        vmin=0.0,
        vmax=vmax_b,
        s=15,
        edgecolors="none",
        alpha=0.95,
    )
    cb2 = fig.colorbar(sc2, ax=ax2, fraction=0.044, pad=0.025)
    cb2.ax.tick_params(colors=fg_col, labelsize=8.4)
    cb2.set_label(r"Magnetic Field $|B_2| / A_f$", color=fg_col, fontsize=9.2)

    th = np.linspace(0.0, 2.0 * np.pi, 241)
    ax2.plot(
        t_snap * np.cos(th),
        t_snap * np.sin(th),
        color=cyan,
        linestyle="--",
        linewidth=1.8,
        label=rf"Light Cone $r = c_{{\mathrm{{EM}}}} t = {t_snap:.1f}$",
    )
    ax2.plot([0.0], [0.0], marker="*", markersize=10.5, color="#f8fafc", markeredgecolor="#0f172a", linestyle="none", zorder=6, label="Dipole Source (0, 0)")

    ax2.set_xlim(-8.8, 8.8)
    ax2.set_ylim(-8.8, 8.8)
    ax2.set_aspect("equal")
    ax2.set_title(
        rf"Exp 11A-2: Radiated Magnetic Wave $|B|$ ($|z| < 0.85$, $t = {t_snap:.1f}$, $J_{{\mathrm{{ext}}}}=0$)",
        color=fg_col,
        fontsize=10.8,
        fontweight="bold",
        pad=9,
    )
    ax2.set_xlabel(r"$x$ (Bonds)", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"$y$ (Bonds)", color=fg_col, fontsize=10)
    leg2 = ax2.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.9, framealpha=0.92)
    for txt in leg2.get_texts():
        txt.set_color(fg_col)

    # --- Panel 3 (Bottom-Left): Log-Log Larmor Radiation Scaling vs q^2 ---
    ax3 = axes[1, 0]
    q_arr = df_larmor["q"].to_numpy()
    hb_pk_arr = df_larmor["H_B_peak"].to_numpy()
    hb_fr_arr = df_larmor["H_B_far"].to_numpy()
    p_pk = float(res_11a2["p_larmor_peak"])  # type: ignore[arg-type]
    p_fr = float(res_11a2["p_larmor_far"])  # type: ignore[arg-type]

    q_dense = np.geomspace(0.22, 2.25, 80)
    ref_pk = hb_pk_arr[0] * (q_dense / q_arr[0]) ** 2
    ref_fr = hb_fr_arr[0] * (q_dense / q_arr[0]) ** 2

    ax3.loglog(q_dense, ref_pk, color="#bae6fd", linestyle="--", linewidth=1.4, label=r"Exact $q^2$ Slope (Peak)")
    ax3.loglog(q_dense, ref_fr, color="#fde68a", linestyle=":", linewidth=1.5, label=r"Exact $q^2$ Slope (Far Zone)")
    ax3.loglog(q_arr, hb_pk_arr, color=sky, linestyle="none", marker="o", markersize=7.2, label=rf"Peak $H_B$ (slope $p = {p_pk:.3f}$)")
    ax3.loglog(q_arr, hb_fr_arr, color=amber, linestyle="none", marker="^", markersize=7.2, label=rf"Far $H_B$ ($3.8 \leq r \leq 7.5$, $p = {p_fr:.3f}$)")

    ax3.set_xlim(0.21, 2.35)
    ax3.set_title(
        r"Exp 11A-2: Emergent Larmor Radiation Scaling ($H_B \propto q^2$, $J_{\mathrm{ext}}=0$)",
        color=fg_col,
        fontsize=10.8,
        fontweight="bold",
        pad=9,
    )
    ax3.set_xlabel(r"Coupling Charge $q$", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"Peak Radiated Magnetic Energy $H_B$", color=fg_col, fontsize=10)
    leg3 = ax3.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=8.0, framealpha=0.94)
    for txt in leg3.get_texts():
        txt.set_color(fg_col)
    ax3.text(
        0.97,
        0.05,
        f"Larmor Log-Log Slopes:\n"
        f"p_peak = {p_pk:.4f} (th = 2.00)\n"
        f"p_far  = {p_fr:.4f} (th = 2.00)\n"
        f"dHtot / dHf(q=2) = {float(res_11a2['q2_dHtot_over_dHf']):.4f}",
        transform=ax3.transAxes,
        ha="right",
        va="bottom",
        color="#f8fafc",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=amber, alpha=0.92),
    )

    # --- Panel 4 (Bottom-Right): Live Two-Fermion Coulomb Back-Reaction ---
    ax4 = axes[1, 1]
    t_2b = df_two["t"].to_numpy()
    sep_00 = df_two["sep_free"].to_numpy()
    sep_pp = df_two["sep_repulsive_pp"].to_numpy()
    sep_pm = df_two["sep_attractive_pm"].to_numpy()
    shift_rep = float(res_11a3["shift_rep"])  # type: ignore[arg-type]
    shift_att = float(res_11a3["shift_att"])  # type: ignore[arg-type]
    stats_2b: dict[str, dict[str, float]] = res_11a3["stats"]  # type: ignore[assignment]

    ax4.plot(t_2b, sep_pp, color=rose, linewidth=2.4, label=rf"Repulsive $(+q, +q)$ ($\Delta x = {shift_rep:+.3f}$)")
    ax4.plot(t_2b, sep_00, color="#e2e8f0", linestyle="--", linewidth=2.0, label=r"Free Control $(0, 0)$")
    ax4.plot(t_2b, sep_pm, color=cyan, linewidth=2.4, label=rf"Attractive $(+q, -q)$ ($\Delta x = {shift_att:+.3f}$)")

    ax4.set_xlim(0.0, float(t_2b[-1]) * 1.02)
    y_min_2b = float(np.min(sep_pm)) - 0.50
    y_max_2b = float(np.max(sep_pp)) + 0.50
    ax4.set_ylim(y_min_2b, y_max_2b)
    ax4.set_title(
        r"Exp 11A-3: Live Two-Fermion Coulomb Back-Reaction ($q = 3.5$, Zero Pair Force)",
        color=fg_col,
        fontsize=10.8,
        fontweight="bold",
        pad=9,
    )
    ax4.set_xlabel(r"Evolution Time $t$ (Natural Units)", color=fg_col, fontsize=10)
    ax4.set_ylabel(r"Centroid Separation $\langle x_2(t)\rangle - \langle x_1(t)\rangle$ (Bonds)", color=fg_col, fontsize=10)
    leg4 = ax4.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=8.0, framealpha=0.94)
    for txt in leg4.get_texts():
        txt.set_color(fg_col)
    ax4.text(
        0.97,
        0.04,
        f"Exact Shared (A, E) Audit:\n"
        f"Gauss(++ / +-) = ({stats_2b['repulsive_pp']['max_gauss_int']:.1e}, {stats_2b['attractive_pm']['max_gauss_int']:.1e})\n"
        f"HE(T) rep={stats_2b['repulsive_pp']['H_ET']:.3f}, att={stats_2b['attractive_pm']['H_ET']:.3f}\n"
        f"dHtot <= {max(stats_2b['repulsive_pp']['max_dHtot'], stats_2b['attractive_pm']['max_dHtot']):.2e}",
        transform=ax4.transAxes,
        ha="right",
        va="bottom",
        color="#f8fafc",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=emerald, alpha=0.92),
    )

    fig.subplots_adjust(left=0.062, right=0.950, bottom=0.070, top=0.905, wspace=0.22, hspace=0.31)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def main() -> None:
    """Execute Phase 11A verification suite and export CSVs and diagnostic plot."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    res_11a1, res_11a2, df_larmor, df_exchange, res_11a3, df_two = run_phase11a_verification(out_dir)

    fig_path = out_dir / "phase11a_coupled_qed.png"
    render_phase11a_figure(res_11a1, res_11a2, df_larmor, df_exchange, res_11a3, df_two, fig_path)

    print("\n[4] All Phase 11A Verification Checks Passed")
    print(f"    Saved diagnostic figure : {fig_path}")


if __name__ == "__main__":
    main()
