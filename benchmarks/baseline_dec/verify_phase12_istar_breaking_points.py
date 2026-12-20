r"""Phase 12 verification: I* discrete-subgroup freezing transition, Hodge softening & quantized transport."""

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

from engines.dec_istar_freezeout_ym import AKNYangMillsEngine


def run_phase12_verification(
    out_dir: Path,
) -> tuple[
    AKNYangMillsEngine,
    float,
    dict[str, object],
    pd.DataFrame,
    dict[str, object],
    pd.DataFrame,
    dict[str, object],
    pd.DataFrame,
]:
    """Execute Experiments 12A, 12B, and 12C headless and export all Phase 12 CSVs."""
    print("=" * 78)
    print("PHASE 12: I* SUBSET SU(2) DISCRETE-SUBGROUP FREEZING TRANSITION & QUANTIZED TRANSPORT")
    print("=" * 78)
    t0 = time.perf_counter()

    ym_eng = AKNYangMillsEngine(R_phys=6.5, cubic_L=10)
    staple_err = ym_eng.verify_staple_identity(seed=120, color=3)
    akn_conflicts = ym_eng.ym_akn_hodge.face_color_conflicts
    cub_conflicts = ym_eng.ym_cubic.face_color_conflicts
    print(
        f"[0] Colored Heat-Bath Complexes: AKN(N0={ym_eng.cx.N0}, N1={ym_eng.cx.N1}, "
        f"N2={ym_eng.cx.N2}, 12 colors, conflicts={akn_conflicts}) | "
        f"Cubic 10^3(N1=3000, N2=3000, 6 colors, conflicts={cub_conflicts}) | "
        f"staple_err={staple_err:.2e}"
    )
    assert staple_err < 1e-13
    assert akn_conflicts == 0
    assert cub_conflicts == 0

    # 1. Exp 12A: Yang-Mills beta-sweep, discrete-subgroup freezing transition & aperiodic Hodge-star softening
    res_12a = ym_eng.audit_ym_freezeout_phase_diagram(seed=120, n_therm=45, n_meas=50, n_skip=2)
    rows_12a: list[dict[str, float]] = res_12a["rows"]  # type: ignore[assignment]
    df_12a = pd.DataFrame(rows_12a)

    print(
        f"[1] Exp 12A Discrete-Subgroup Freezing Transition (betas=0.5..14.0): "
        f"max|rd(beta<=5)|={float(res_12a['max_rel_diff_mimicry_pct']):.2f}%, "  # type: ignore[arg-type]
        f"peak_Cv(AKN={float(res_12a['max_Cv_akn_hodge']):.2f} @ b={float(res_12a['beta_peak_akn_hodge']):.1f} vs "  # type: ignore[arg-type]
        f"Unif={float(res_12a['max_Cv_akn_unif']):.2f} @ b={float(res_12a['beta_peak_akn_unif']):.1f} vs "  # type: ignore[arg-type]
        f"Cubic={float(res_12a['max_Cv_cubic']):.2f} @ b={float(res_12a['beta_peak_cubic']):.1f}), "  # type: ignore[arg-type]
        f"Cv_soft={float(res_12a['Cv_softening_ratio']):.2f}x | "  # type: ignore[arg-type]
        f"s14(AKN_H/Cub)={float(res_12a['s_akn_hodge_over_cubic_14']):.2f}x"  # type: ignore[arg-type]
    )
    for row in rows_12a:
        print(
            f"    b={row['beta']:4.1f} | s(SU2={row['s_akn_su2']:.4f}, I*_h={row['s_akn_istar_hot']:.4f}, "
            f"I*_c={row['s_akn_istar_cold']:.4f}, rd={row['rel_diff_akn_pct']:+6.2f}%, "
            f"unif={row['s_akn_istar_unif']:.4f}, cub={row['s_cubic_istar']:.4f}) | "
            f"Cv(AKN_h={row['Cv_akn_istar_hot']:5.2f}, Cub={row['Cv_cubic_istar']:5.2f})"
        )

    assert float(res_12a["max_rel_diff_mimicry_pct"]) < 1.5  # type: ignore[arg-type]
    assert float(res_12a["s14_akn_istar_hot"]) < 0.30 * float(res_12a["s14_akn_su2"])  # type: ignore[arg-type]
    assert float(res_12a["s_akn_hodge_over_cubic_14"]) > 3.5  # type: ignore[arg-type]
    assert float(res_12a["max_Cv_cubic"]) > 1.4 * float(res_12a["max_Cv_akn_hodge"])  # type: ignore[arg-type]

    # 2. Exp 12B: Multi-plaquette Wilson loop confinement mimicry vs subgroup freezing
    res_12b = ym_eng.audit_wilson_loops(betas_w=(2.0, 4.0, 6.0, 8.0, 12.0), n_therm=70, n_meas=60, seed=200)
    rows_12b: list[dict[str, float]] = res_12b["rows"]  # type: ignore[assignment]
    df_12b = pd.DataFrame(rows_12b)

    print(
        f"[2] Exp 12B Wilson Loops (N_W1={res_12b['n_W1']}, N_W2={res_12b['n_W2']}, N_W3={res_12b['n_W3']}):"
    )
    for row in rows_12b:
        b = row["beta"]
        print(
            f"    b={b:4.1f} | W1=({row['W1_su2']:.4f} vs {row['W1_istar']:.4f}) | "
            f"W2=({row['W2_2x1_su2']:.4f} vs {row['W2_2x1_istar']:.4f}) | "
            f"W3=({row['W3_petrie_su2']:.4f} vs {row['W3_petrie_istar']:.4f})"
        )
        if b in (2.0, 4.0):
            assert abs(row["W1_istar"] - row["W1_su2"]) < 0.01
            assert abs(row["W3_petrie_istar"] - row["W3_petrie_su2"]) < 0.015
        if abs(b - 12.0) < 1e-12:
            assert row["W1_istar"] - row["W1_su2"] > 0.03

    # 3. Exp 12C: Strictly quantized I*-only fermion transport staircase & stochastic dithering
    res_12c = ym_eng.audit_quantized_istar_transport(
        R_phys=8.0,
        omegas=(0.20, 0.40, 0.58, 0.68, 1.00, 1.35, 1.48, 1.75),
        m_val=0.50,
        k_val=0.85,
        dt=0.08,
        n_steps=56,
        seed=1200,
    )
    rows_12c: list[dict[str, float]] = res_12c["rows"]  # type: ignore[assignment]
    df_12c = pd.DataFrame(rows_12c)

    print(
        f"[3] Exp 12C Quantized I* Transport (R=8.0, N_tot={res_12c['N_tot_transport']}, "
        f"th1=pi/5={float(res_12c['th_step1']):.4f}, th2=pi/sqrt(5)={float(res_12c['th_step2']):.4f}):"  # type: ignore[arg-type]
    )
    by_om = {round(r["omega_s"], 2): r for r in rows_12c}
    for row in rows_12c:
        print(
            f"    om={row['omega_s']:4.2f} | SU2=({row['rate_su2']:+.4f}, |S|={row['spin_len_su2']:.3f}) | "
            f"Det=({row['rate_istar_det']:+.4f}, |S|={row['spin_len_istar_det']:.3f}, act={row['active_frac_det']*100:5.1f}%) | "
            f"Dith=({row['rate_istar_dith']:+.4f}, |S|={row['spin_len_istar_dith']:.3f})"
        )

    for om_k in (0.20, 0.40, 0.58):
        assert abs(by_om[om_k]["rate_istar_det"]) < 1e-12
        assert by_om[om_k]["active_frac_det"] == 0.0
    step1_rates = [by_om[om_k]["rate_istar_det"] for om_k in (0.68, 1.00, 1.35)]
    for om_k in (0.68, 1.00, 1.35):
        assert 0.15 < by_om[om_k]["active_frac_det"] < 0.18
    assert float(np.std(step1_rates)) < 1e-10
    for om_k in (1.48, 1.75):
        assert by_om[om_k]["active_frac_det"] > 0.99
    assert by_om[1.48]["rate_istar_det"] > 3.0 * by_om[1.35]["rate_istar_det"]
    assert by_om[0.40]["rate_istar_dith"] > 0.25
    assert by_om[0.20]["spin_len_istar_dith"] < by_om[0.20]["spin_len_su2"] - 0.08

    b12_row = next(r for r in rows_12b if abs(r["beta"] - 12.0) < 1e-12)
    b4_row = next(r for r in rows_12b if abs(r["beta"] - 4.0) < 1e-12)
    summary_row = {
        "N0_akn": float(ym_eng.cx.N0),
        "N1_akn": float(ym_eng.cx.N1),
        "N2_akn": float(ym_eng.cx.N2),
        "face_color_conflicts": float(akn_conflicts + cub_conflicts),
        "staple_identity_err": float(staple_err),
        "max_rel_diff_mimicry_pct": float(res_12a["max_rel_diff_mimicry_pct"]),  # type: ignore[arg-type]
        "max_hysteresis_gap": float(res_12a["max_hysteresis_gap"]),  # type: ignore[arg-type]
        "beta_peak_akn_hodge": float(res_12a["beta_peak_akn_hodge"]),  # type: ignore[arg-type]
        "max_Cv_akn_hodge": float(res_12a["max_Cv_akn_hodge"]),  # type: ignore[arg-type]
        "beta_peak_akn_unif": float(res_12a["beta_peak_akn_unif"]),  # type: ignore[arg-type]
        "max_Cv_akn_unif": float(res_12a["max_Cv_akn_unif"]),  # type: ignore[arg-type]
        "beta_peak_cubic": float(res_12a["beta_peak_cubic"]),  # type: ignore[arg-type]
        "max_Cv_cubic": float(res_12a["max_Cv_cubic"]),  # type: ignore[arg-type]
        "Cv_softening_ratio": float(res_12a["Cv_softening_ratio"]),  # type: ignore[arg-type]
        "s14_akn_su2": float(res_12a["s14_akn_su2"]),  # type: ignore[arg-type]
        "s14_akn_istar_hot": float(res_12a["s14_akn_istar_hot"]),  # type: ignore[arg-type]
        "s14_akn_istar_unif": float(res_12a["s14_akn_istar_unif"]),  # type: ignore[arg-type]
        "s14_cubic_istar": float(res_12a["s14_cubic_istar"]),  # type: ignore[arg-type]
        "s_akn_hodge_over_su2_14": float(res_12a["s_akn_hodge_over_su2_14"]),  # type: ignore[arg-type]
        "s_akn_hodge_over_cubic_14": float(res_12a["s_akn_hodge_over_cubic_14"]),  # type: ignore[arg-type]
        "s_akn_unif_over_cubic_14": float(res_12a["s_akn_unif_over_cubic_14"]),  # type: ignore[arg-type]
        "s_akn_hodge_over_unif_14": float(res_12a["s_akn_hodge_over_unif_14"]),  # type: ignore[arg-type]
        "n_W1": float(res_12b["n_W1"]),  # type: ignore[arg-type]
        "n_W2": float(res_12b["n_W2"]),  # type: ignore[arg-type]
        "n_W3": float(res_12b["n_W3"]),  # type: ignore[arg-type]
        "b4_W1_diff": abs(b4_row["W1_istar"] - b4_row["W1_su2"]),
        "b4_W3_diff": abs(b4_row["W3_petrie_istar"] - b4_row["W3_petrie_su2"]),
        "b12_W1_excess": b12_row["W1_istar"] - b12_row["W1_su2"],
        "th_step1": float(res_12c["th_step1"]),  # type: ignore[arg-type]
        "th_step2": float(res_12c["th_step2"]),  # type: ignore[arg-type]
        "step1_plateau_rate": float(step1_rates[0]),
        "step1_plateau_std": float(np.std(step1_rates)),
        "step2_rate_148": by_om[1.48]["rate_istar_det"],
        "dith_rate_040": by_om[0.40]["rate_istar_dith"],
        "dith_spin_len_020": by_om[0.20]["spin_len_istar_dith"],
        "su2_spin_len_020": by_om[0.20]["spin_len_su2"],
    }
    df_sum = pd.DataFrame([summary_row])

    out_dir.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(out_dir / "phase12_istar_breaking_summary.csv", index=False)
    df_12a.to_csv(out_dir / "phase12_ym_beta_sweep.csv", index=False)
    df_12b.to_csv(out_dir / "phase12_wilson_loops.csv", index=False)
    df_12c.to_csv(out_dir / "phase12_quantized_transport.csv", index=False)
    print(f"    Exported 4 Phase 12 CSVs in {time.perf_counter() - t0:.2f}s")

    return ym_eng, staple_err, res_12a, df_12a, res_12b, df_12b, res_12c, df_12c


def render_phase12_figure(
    staple_err: float,
    res_12a: dict[str, object],
    df_12a: pd.DataFrame,
    df_12b: pd.DataFrame,
    res_12c: dict[str, object],
    df_12c: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render dark-theme 4-panel Phase 12 I* discrete-subgroup freezing transition and quantized transport figure."""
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
        r"Phase 12: $\mathcal{I}^* \subset SU(2)$ Discrete-Subgroup Freezing Transition, Hodge Softening & Quantized Transport",
        color="#f8fafc",
        fontsize=12.8,
        fontweight="bold",
        y=0.968,
    )

    b_arr = df_12a["beta"].to_numpy()

    # --- Panel 1 (Top-Left): Mean Plaquette Action <s>(beta) ---
    ax1 = axes[0, 0]
    ax1.axvspan(0.5, 5.0, color="#065f46", alpha=0.22, label=r"Continuum Mimicry ($\beta \leq 5$, $< 0.5\%$)")
    ax1.plot(b_arr, df_12a["s_akn_su2"].to_numpy(), color=sky, linewidth=2.4, label=r"AKN Continuous $SU(2)$ (Hodge)")
    ax1.plot(b_arr, df_12a["s_akn_istar_hot"].to_numpy(), color=cyan, marker="o", markersize=4.6, linewidth=2.1, label=r"AKN Discrete $\mathcal{I}^*$ (Hot Start)")
    ax1.plot(b_arr, df_12a["s_akn_istar_cold"].to_numpy(), color="#a5f3fc", linestyle="--", linewidth=1.6, label=r"AKN Discrete $\mathcal{I}^*$ (Cold Start)")
    ax1.plot(b_arr, df_12a["s_akn_istar_unif"].to_numpy(), color=amber, linestyle="-.", linewidth=1.8, label=r"AKN Discrete $\mathcal{I}^*$ (Uniform Weight)")
    ax1.plot(b_arr, df_12a["s_cubic_istar"].to_numpy(), color=rose, marker="s", markersize=4.2, linestyle=":", linewidth=2.0, label=r"Periodic Cubic $10^3$ $\mathcal{I}^*$")

    ax1.set_xlim(0.2, 14.4)
    ax1.set_ylim(-0.02, 0.96)
    ax1.set_title(
        r"Exp 12A: Yang–Mills Action $\langle s \rangle(\beta)$ — Mimicry Window vs. Subgroup Freezing",
        color=fg_col,
        fontsize=10.6,
        fontweight="bold",
        pad=9,
    )
    ax1.set_xlabel(r"Inverse Coupling $\beta$", color=fg_col, fontsize=10)
    ax1.set_ylabel(r"Weighted Mean Plaquette Action $\langle s \rangle$", color=fg_col, fontsize=10)
    leg1 = ax1.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=7.6, framealpha=0.94)
    for txt in leg1.get_texts():
        txt.set_color(fg_col)

    ax1.text(
        0.97,
        0.34,
        (
            f"Staple ID err = {staple_err:.1e}\n"
            r"Mimicry ($\beta \leq 5$): "
            f"max|rd| = {float(res_12a['max_rel_diff_mimicry_pct']):.2f}%\n"  # type: ignore[arg-type]
            r"Frozen Regime ($\beta=14$):" + "\n"
            f"  AKN_H/Cub = {float(res_12a['s_akn_hodge_over_cubic_14']):.2f}x\n"  # type: ignore[arg-type]
            f"  Unif/Cub  = {float(res_12a['s_akn_unif_over_cubic_14']):.2f}x"  # type: ignore[arg-type]
        ),
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        color="#f8fafc",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    # --- Panel 2 (Top-Right): Specific Heat C_V(beta) — Freezing Peak Hodge Softening ---
    ax2 = axes[0, 1]
    ax2.plot(b_arr, df_12a["Cv_akn_su2"].to_numpy(), color=sky, linewidth=2.0, label=r"AKN Continuous $SU(2)$ Baseline")
    ax2.plot(b_arr, df_12a["Cv_akn_istar_hot"].to_numpy(), color=cyan, marker="o", markersize=4.8, linewidth=2.4, label=rf"AKN Hodge $\mathcal{{I}}^*$ (Peak={float(res_12a['max_Cv_akn_hodge']):.2f})")  # type: ignore[arg-type]
    ax2.plot(b_arr, df_12a["Cv_akn_istar_unif"].to_numpy(), color=amber, linestyle="-.", marker="^", markersize=4.6, linewidth=2.0, label=rf"AKN Uniform $\mathcal{{I}}^*$ (Peak={float(res_12a['max_Cv_akn_unif']):.2f})")  # type: ignore[arg-type]
    ax2.plot(b_arr, df_12a["Cv_cubic_istar"].to_numpy(), color=rose, marker="s", markersize=4.8, linewidth=2.3, label=rf"Periodic Cubic $\mathcal{{I}}^*$ (Peak={float(res_12a['max_Cv_cubic']):.2f})")  # type: ignore[arg-type]

    y_hi2 = max(float(np.max(df_12a["Cv_cubic_istar"])), float(np.max(df_12a["Cv_akn_istar_unif"]))) * 1.18
    ax2.set_xlim(0.2, 14.4)
    ax2.set_ylim(-0.15, y_hi2)
    ax2.set_title(
        r"Exp 12A: Specific Heat $C_V(\beta)$ — Aperiodic Hodge-Star Softening",
        color=fg_col,
        fontsize=10.6,
        fontweight="bold",
        pad=9,
    )
    ax2.set_xlabel(r"Inverse Coupling $\beta$", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"Specific Heat $C_V = \beta^2 N_2\,\mathrm{Var}(\bar{s})$", color=fg_col, fontsize=10)
    leg2 = ax2.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.8, framealpha=0.94)
    for txt in leg2.get_texts():
        txt.set_color(fg_col)

    ax2.text(
        0.03,
        0.58,
        f"Freezing Peak (Hodge Softening):\n"
        f"Hodge Softening Factor = {float(res_12a['Cv_softening_ratio']):.2f}x\n"  # type: ignore[arg-type]
        f"Hysteresis max = {float(res_12a['max_hysteresis_gap']):.4f}",  # type: ignore[arg-type]
        transform=ax2.transAxes,
        ha="left",
        va="top",
        color="#f8fafc",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=rose, alpha=0.92),
    )

    # --- Panel 3 (Bottom-Left): Multi-Plaquette Wilson Loops W1, W2, W3 ---
    ax3 = axes[1, 0]
    bw = df_12b["beta"].to_numpy()
    ax3.plot(bw, df_12b["W1_su2"].to_numpy(), color=cyan, linewidth=2.1, label=r"$W_1$ Continuous $SU(2)$ ($1$-Face)")
    ax3.plot(bw, df_12b["W1_istar"].to_numpy(), color=cyan, linestyle="none", marker="o", markersize=7.0, label=r"$W_1$ Discrete $\mathcal{I}^*$")
    ax3.plot(bw, df_12b["W3_petrie_su2"].to_numpy(), color=amber, linewidth=2.1, label=r"$W_3$ Continuous $SU(2)$ (Petrie $6$-Edge)")
    ax3.plot(bw, df_12b["W3_petrie_istar"].to_numpy(), color=amber, linestyle="none", marker="^", markersize=7.0, label=r"$W_3$ Discrete $\mathcal{I}^*$")
    ax3.plot(bw, df_12b["W2_2x1_su2"].to_numpy(), color=rose, linewidth=2.1, label=r"$W_2$ Continuous $SU(2)$ ($2\times 1$ Rhombus)")
    ax3.plot(bw, df_12b["W2_2x1_istar"].to_numpy(), color=rose, linestyle="none", marker="s", markersize=6.4, label=r"$W_2$ Discrete $\mathcal{I}^*$")

    ax3.axvline(6.0, color="#64748b", linestyle=":", linewidth=1.3)
    ax3.set_xlim(1.5, 12.6)
    ax3.set_ylim(0.08, 1.04)
    ax3.set_title(
        r"Exp 12B: Multi-Plaquette Wilson Loops ($W_1, W_{2\times 1}, W_{\mathrm{Petrie}}$)",
        color=fg_col,
        fontsize=10.6,
        fontweight="bold",
        pad=9,
    )
    ax3.set_xlabel(r"Inverse Coupling $\beta$", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"Mean Wilson Loop Expectation $\langle \frac{1}{2}\mathrm{Re}\,\mathrm{Tr}\,W_L \rangle$", color=fg_col, fontsize=10)
    leg3 = ax3.legend(loc="lower right", ncol=2, facecolor="#0f172a", edgecolor="#334155", fontsize=7.5, framealpha=0.94)
    for txt in leg3.get_texts():
        txt.set_color(fg_col)

    b4 = df_12b.loc[np.isclose(df_12b["beta"], 4.0)].iloc[0]
    b12 = df_12b.loc[np.isclose(df_12b["beta"], 12.0)].iloc[0]
    ax3.text(
        0.03,
        0.96,
        (
            "Confinement vs. Freezing:\n"
            r"$\beta=4.0$: "
            f"|dW1|={abs(b4['W1_istar']-b4['W1_su2']):.4f}, |dW3|={abs(b4['W3_petrie_istar']-b4['W3_petrie_su2']):.4f}\n"
            r"$\beta=12$: "
            f"dW1={b12['W1_istar']-b12['W1_su2']:+.4f}, dW2={b12['W2_2x1_istar']-b12['W2_2x1_su2']:+.4f}"
        ),
        transform=ax3.transAxes,
        ha="left",
        va="top",
        color="#f8fafc",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=amber, alpha=0.92),
    )

    # --- Panel 4 (Bottom-Right): Quantized I* Fermion Transport Staircase ---
    ax4 = axes[1, 1]
    oms = df_12c["omega_s"].to_numpy()
    r_su2 = df_12c["rate_su2"].to_numpy()
    r_det = df_12c["rate_istar_det"].to_numpy()
    r_dith = df_12c["rate_istar_dith"].to_numpy()
    s_su2 = df_12c["spin_len_su2"].to_numpy()
    s_dith = df_12c["spin_len_istar_dith"].to_numpy()

    th1 = float(res_12c["th_step1"])  # type: ignore[arg-type]
    th2 = float(res_12c["th_step2"])  # type: ignore[arg-type]
    ax4.axvline(th1, color="#94a3b8", linestyle="--", linewidth=1.35)
    ax4.axvline(th2, color="#94a3b8", linestyle=":", linewidth=1.45)

    l_r_su2, = ax4.plot(oms, r_su2, color=sky, linestyle="-", marker="o", markersize=5.0, linewidth=2.2, label=r"Continuous $SU(2)$ Rate")
    l_r_det, = ax4.step(oms, r_det, where="mid", color=amber, marker="s", markersize=5.6, linewidth=2.5, label=r"Deterministic $\mathcal{I}^*$ Staircase")
    l_r_dith, = ax4.plot(oms, r_dith, color=emerald, linestyle="-.", marker="^", markersize=5.2, linewidth=2.1, label=r"Stochastic $\mathcal{I}^*$ Dithering Rate")

    ax4_r = ax4.twinx()
    ax4_r.tick_params(colors=rose, labelsize=9.0)
    for sp in ax4_r.spines.values():
        sp.set_color("#334155")
    l_s_su2, = ax4_r.plot(oms, s_su2, color="#cbd5e1", linestyle=":", linewidth=1.6, label=r"$|\mathbf{S}|$ $SU(2)$ (Right Axis)")
    l_s_dith, = ax4_r.plot(oms, s_dith, color=rose, linestyle="--", linewidth=1.9, label=r"$|\mathbf{S}|$ Dithering Depolarization")

    ax4.set_xlim(0.14, 1.82)
    ax4.set_ylim(-0.45, max(float(np.max(r_det)), float(np.max(r_dith))) * 1.48)
    ax4_r.set_ylim(-0.04, 1.45)
    ax4.set_title(
        r"Exp 12C: Quantized $\mathcal{I}^*$-Only Fermion Transport ($\pi/5$ & $\pi/\sqrt{5}$ Thresholds)",
        color=fg_col,
        fontsize=10.5,
        fontweight="bold",
        pad=9,
    )
    ax4.set_xlabel(r"Gauge Coupling Strength $\omega_s$", color=fg_col, fontsize=10)
    ax4.set_ylabel(r"Precession Rate $d\phi / d(\Delta x)$ (rad/Bond, Left Axis)", color=cyan, fontsize=10)
    ax4_r.set_ylabel(r"Final Spin Coherence $|\mathbf{S}|$ (Right Axis)", color=rose, fontsize=10)

    leg4 = ax4.legend(
        [l_r_su2, l_r_det, l_r_dith, l_s_su2, l_s_dith],
        [l_r_su2.get_label(), l_r_det.get_label(), l_r_dith.get_label(), l_s_su2.get_label(), l_s_dith.get_label()],
        loc="upper left",
        ncol=2,
        facecolor="#0f172a",
        edgecolor="#334155",
        fontsize=7.2,
        framealpha=0.94,
    )
    for txt in leg4.get_texts():
        txt.set_color(fg_col)

    ax4.text(
        th1 + 0.025,
        ax4.get_ylim()[1] * 0.28,
        r"Step 1 ($\pi/5$)",
        color="#cbd5e1",
        fontsize=8.0,
        rotation=90,
        va="center",
    )
    ax4.text(
        th2 - 0.055,
        ax4.get_ylim()[1] * 0.56,
        r"Step 2 ($\pi/\sqrt{5}$)",
        color="#cbd5e1",
        fontsize=8.0,
        rotation=90,
        va="center",
    )

    fig.subplots_adjust(left=0.062, right=0.935, bottom=0.070, top=0.905, wspace=0.23, hspace=0.31)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def main() -> None:
    """Execute Phase 12 verification suite and export CSVs and diagnostic plot."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    _, staple_err, res_12a, df_12a, _, df_12b, res_12c, df_12c = run_phase12_verification(out_dir)

    fig_path = out_dir / "phase12_istar_breaking_points.png"
    render_phase12_figure(staple_err, res_12a, df_12a, df_12b, res_12c, df_12c, fig_path)

    print("\n[4] All Phase 12 Verification Checks Passed")
    print(f"    Saved diagnostic figure : {fig_path}")


if __name__ == "__main__":
    main()
