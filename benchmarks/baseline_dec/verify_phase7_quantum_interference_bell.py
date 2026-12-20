r"""Phase 7 headless verification: double-slit wave interference, Bragg coherence, & Bell audit."""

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
from engines.quasicrystal_quantum_sector import (
    BackendAdjacencyBellAuditor,
    QuasicrystalInterferenceEngine,
)


def run_experiment_7a(
    qc: IcosahedralQuasicrystal6D3D, out_dir: Path
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    dict[str, np.ndarray],
]:
    """Run emergent causal wave dispersion, Bragg cutoff & double-slit tests on R=14.5."""
    print("=" * 78)
    print("PHASE 7 VERIFICATION: QUASICRYSTAL INTERFERENCE (7A) & BELL AUDIT (7B-7C)")
    print("=" * 78)

    t0 = time.perf_counter()
    eng = QuasicrystalInterferenceEngine(qc, r_sponge_start=10.5, gamma_sponge=0.06, dt=0.25)

    disp_rows = eng.audit_dispersion_and_coherence(
        omegas=(0.65, 0.80, 0.95, 1.15, 1.45, 1.80), n_steps=56
    )
    disp_map = {round(r["omega"], 6): r for r in disp_rows}
    assert disp_map[0.65]["coherence_3d"] > 0.98
    assert disp_map[0.95]["coherence_3d"] > 0.95
    assert disp_map[1.80]["coherence_3d"] < 0.50

    ds_rows, prof, click_angles, eq_slice = eng.audit_double_slit(
        d_slit=7.0,
        r_arc=7.5,
        x_slits=-2.5,
        omegas=(0.80, 0.95, 1.15),
        n_steps=64,
        n_clicks=3500,
        disp_rows=disp_rows,
        seed=70,
    )
    ds_map = {round(r["omega"], 6): r for r in ds_rows}
    for om in (0.80, 0.95):
        row = ds_map[om]
        assert row["sup_err"] < 1e-13, f"Wave superposition err at om={om}: {row['sup_err']}"
        assert row["R2_young"] > 0.96, f"R^2_young too low at om={om}: {row['R2_young']}"
        assert row["central_boost"] > 1.85, f"Central boost too low at om={om}: {row['central_boost']}"
        assert row["dark_over_sum"] < 0.25, f"Dark fringe not deep at om={om}: {row['dark_over_sum']}"
        assert row["dark_over_min_single"] < 0.85, (
            f"Dark/min_single failed destructive test at om={om}: {row['dark_over_min_single']}"
        )
        assert row["V_central"] > 0.60, f"Central visibility too low at om={om}: {row['V_central']}"
        assert row["classical_add_err"] < 1e-13

    df_disp = pd.DataFrame(disp_rows)
    df_ds = pd.DataFrame(ds_rows)
    df_prof = pd.DataFrame(prof)

    df_disp.to_csv(out_dir / "phase7_qc_dispersion_coherence.csv", index=False)
    df_ds.to_csv(out_dir / "phase7_qc_double_slit_summary.csv", index=False)
    df_prof.to_csv(out_dir / "phase7_qc_double_slit_profile.csv", index=False)

    print(
        f"\n[7A-1] Quasicrystal Dispersion & Bragg Coherence Sweep "
        f"(R=14.5, {qc.N_sites:,} sites, {len(qc.edges):,} edges)"
    )
    print(df_disp.to_string(index=False))
    print(f"\n[7A-2] Young Double-Slit Interference vs. Classical Packet Control (elapsed={time.perf_counter()-t0:.2f}s)")
    print(df_ds.to_string(index=False))
    return df_disp, df_ds, df_prof, click_angles, eq_slice


def run_experiments_7b_7c(
    qc: IcosahedralQuasicrystal6D3D, out_dir: Path
) -> pd.DataFrame:
    """Run spatial-hop (d_UI) vs. shared-state (d_top = 1) Bell/CHSH, no-signaling & pointer-swapping audits."""
    auditor = BackendAdjacencyBellAuditor(qc)
    node_a, node_b, d_ui = auditor.measure_ui_hop_distance(
        pos_a=(-8.0, -8.0, 0.0), pos_b=(8.0, 8.0, 0.0)
    )
    assert d_ui >= 25, f"Expected spacelike UI separation >= 25 hops, got {d_ui}"

    rows_7b = auditor.audit_bell_chsh(d_ui_hops=d_ui, n_trials=100000, seed=77)
    rows_7c = auditor.audit_entanglement_swapping(d_ui_hops=d_ui, n_trials=160000, seed=78)
    all_rows = rows_7b + rows_7c

    by_model = {str(r["model"]): r for r in all_rows}
    assert float(by_model["local_50bit_hv"]["S_chsh"]) <= 2.03

    backend_s: list[float] = []
    for m_name in ("backend_A_first", "backend_B_first", "backend_random_order"):
        r = by_model[m_name]
        s_val = float(r["S_chsh"])
        backend_s.append(s_val)
        assert 2.79 <= s_val <= 2.87, f"{m_name} CHSH={s_val} out of [2.79, 2.87]"
        assert float(r["max_nosig_A"]) < 0.01 and float(r["max_nosig_B"]) < 0.01
    assert (max(backend_s) - min(backend_s)) < 0.03

    assert float(by_model["swapping_unconditioned"]["S_chsh"]) < 0.03
    for st in ("swapping_Phi+", "swapping_Phi-", "swapping_Psi+", "swapping_Psi-"):
        s_k = float(by_model[st]["S_chsh"])
        assert 2.79 <= s_k <= 2.87, f"{st} CHSH={s_k} out of [2.79, 2.87]"

    df_bell = pd.DataFrame(all_rows)
    df_bell.to_csv(out_dir / "phase7_bell_and_swapping_summary.csv", index=False)

    print(
        f"\n[7B-7C] Spatial-Hop vs. Shared-State Audit: hop distance d_UI(node {node_a} -> {node_b}) = "
        f"{d_ui} hops vs. pointer d_top = 1"
    )
    print(df_bell.to_string(index=False))
    return df_bell


def render_phase7_figure(
    df_disp: pd.DataFrame,
    df_ds: pd.DataFrame,
    df_prof: pd.DataFrame,
    click_angles: np.ndarray,
    eq_slice: dict[str, np.ndarray],
    df_bell: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render dark-theme 4-panel Phase 7 diagnostic figure at 150 DPI."""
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
        r"Phase 7: Quasicrystal Double-Slit Interference (7A) & Shared-State ($d_{\mathrm{top}} = 1$) Bell Audit (7B–7C)",
        color="#f8fafc",
        fontsize=13.2,
        fontweight="bold",
        y=0.965,
    )

    for ax in axes.flat:
        ax.set_facecolor(bg_ax)
        ax.grid(True, color=grid_col, linewidth=0.7, alpha=0.9)
        ax.tick_params(colors=fg_col, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Panel 1 (Top-Left): Equatorial slice of causal 2-slit interference fan
    ax1 = axes[0, 0]
    amp_eq = np.sqrt(np.maximum(np.asarray(eq_slice["I_AB_eq"]), 0.0))
    vmax_eq = float(np.percentile(amp_eq, 99.2))
    sc = ax1.scatter(
        eq_slice["x_eq"],
        eq_slice["y_eq"],
        c=amp_eq,
        cmap="magma",
        vmin=0.0,
        vmax=vmax_eq,
        s=7.5,
        edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=ax1, fraction=0.044, pad=0.025)
    cbar.set_label(r"Causal Amplitude $\sqrt{I_{AB}}$ ($\omega = 0.95$)", color=fg_col, fontsize=8.8)
    cbar.ax.tick_params(colors=fg_col, labelsize=8)

    sa = np.asarray(eq_slice["slit_A_xy"])
    sb = np.asarray(eq_slice["slit_B_xy"])
    arc = np.asarray(eq_slice["arc_xy"])
    ax1.scatter(
        [sa[0], sb[0]],
        [sa[1], sb[1]],
        s=115,
        color=cyan,
        marker="*",
        edgecolors="#020617",
        linewidths=0.6,
        zorder=5,
        label=r"Coherent Slits ($d = 7.0$)",
    )
    ax1.plot(
        arc[:, 0],
        arc[:, 1],
        color=emerald,
        linestyle="--",
        linewidth=1.9,
        label=r"Detector Arc ($R = 7.5$, $\pm 70^\circ$)",
    )
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlim(-14.6, 14.6)
    ax1.set_ylim(-14.6, 14.6)
    ax1.set_title(
        r"Exp 7A: Causal Two-Slit Fan on Quasicrystal ($19{,}585$ Sites)",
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

    # Panel 2 (Top-Right): Normalized fringe modulation I_AB/(I_A+I_B) + 3,500 clicks
    ax2 = axes[0, 1]
    th = df_prof["theta_deg"].to_numpy()
    i_sum = df_prof["I_sum"].to_numpy()
    i_ab = df_prof["I_AB"].to_numpy()
    fringe_qc = df_prof["fringe_ratio_AB_over_sum"].to_numpy()
    fringe_yg = df_prof["I_young"].to_numpy() / i_sum
    fringe_cl = df_prof["P_AB"].to_numpy() / (
        df_prof["P_A"].to_numpy() + df_prof["P_B"].to_numpy()
    )

    # Convert discrete click histogram density to the same I/(I_A+I_B) modulation scale
    bin_edges = np.linspace(-70.0, 70.0, 36)
    bin_w = float(bin_edges[1] - bin_edges[0])
    bin_c = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    counts, _ = np.histogram(click_angles, bins=bin_edges)
    total_int_deg = float(np.trapezoid(i_ab, th))
    i_sum_bin = np.interp(bin_c, th, i_sum)
    click_mod = (counts / (float(len(click_angles)) * bin_w)) * (total_int_deg / i_sum_bin)

    ax2.bar(
        bin_c,
        click_mod,
        width=bin_w * 0.86,
        color=violet,
        alpha=0.35,
        edgecolor=violet,
        linewidth=0.6,
        label=r"3,500 Discrete Click Commits",
    )
    ax2.plot(th, fringe_cl, color=rose, linestyle=":", linewidth=2.0, label=r"Classical Packets ($\equiv 1.000$)")
    ax2.plot(th, fringe_yg, color=amber, linestyle="--", linewidth=1.8, label=r"Analytic Young Fit")
    ax2.plot(th, fringe_qc, color=cyan, linewidth=2.1, label=r"Quasicrystal Signed Wave ($I_{AB}/(I_A+I_B)$)")

    ds95 = df_ds[np.isclose(df_ds["omega"], 0.95)].iloc[0]
    ax2.set_title(
        r"Exp 7A: Double-Slit Fringe Modulation vs. Classical Control ($\omega = 0.95$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel(r"Detector Arc Angle $\theta$ (deg)", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"Normalized Fringe Ratio $I_{AB} / (I_A + I_B)$", color=fg_col, fontsize=10)
    ax2.set_xlim(-70.0, 70.0)
    ax2.set_ylim(0.0, 2.75)
    leg2 = ax2.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=7.8)
    for txt in leg2.get_texts():
        txt.set_color(fg_col)

    ax2.text(
        0.03,
        0.97,
        rf"Central Boost = {ds95['central_boost']:.3f}$\times$ ($R^2 = {ds95['R2_young']:.4f}$)"
        "\n"
        rf"Dark Fringe ($\approx \pm 30^\circ$): $I_{{AB}}/\Sigma = {ds95['dark_over_sum']:.3f}$"
        "\n"
        rf"$I_{{AB}}/\min(I_A, I_B) = {ds95['dark_over_min_single']:.3f}$ | $V_s = {ds95['V_side']:.3f}$"
        "\n"
        rf"Sup Err = {ds95['sup_err']:.1e} | Cl Err = {ds95['classical_add_err']:.1e}",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        color="#ecfeff",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    # Panel 3 (Bottom-Left): Quasicrystal Dispersion & Bragg Decoherence Cutoff
    ax3 = axes[1, 0]
    c0_ref = float(df_disp.iloc[0]["c_phase"])
    lam_nom = 2.0 * np.pi * c0_ref / df_disp["omega"].to_numpy()
    coh = df_disp["coherence_3d"].to_numpy()
    c_ph = df_disp["c_phase"].to_numpy()

    ax3.axvspan(3.0, 4.8, color=rose, alpha=0.12, label=r"Bond-Scale Bragg Regime ($\lambda < 4.8$)")
    ax3.axvspan(4.8, 9.6, color=emerald, alpha=0.09, label=r"Coherent Passband ($\lambda \geq 4.8$)")
    (l1,) = ax3.plot(
        lam_nom,
        coh,
        color=cyan,
        marker="o",
        markersize=5.5,
        linewidth=2.1,
        label=r"3D Phase Coherence $|\langle \psi / |\psi| \rangle|$",
    )

    ax3_r = ax3.twinx()
    ax3_r.tick_params(colors=amber, labelsize=9)
    for spine in ax3_r.spines.values():
        spine.set_color("#334155")
    pass_m = coh > 0.50
    (l2,) = ax3_r.plot(
        lam_nom[pass_m],
        c_ph[pass_m],
        color=amber,
        linestyle="--",
        marker="s",
        markersize=4.5,
        linewidth=1.8,
        label=r"Passband Phase Speed $c_{\mathrm{phase}}$",
    )

    ax3.set_title(
        r"Exp 7A: Quasicrystal Phase Coherence & Bragg Cutoff",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax3.set_xlabel(r"Nominal Wavelength $\lambda_{\mathrm{nom}} = 2\pi c_0 / \omega$ (Bonds)", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"3D Shell Coherence (Left Axis)", color=cyan, fontsize=10)
    ax3_r.set_ylabel(r"Passband Phase Speed $c_{\mathrm{phase}}$ (Right Axis)", color=amber, fontsize=10)
    ax3.set_xlim(3.0, 9.6)
    ax3.set_ylim(0.25, 1.12)
    ax3_r.set_ylim(0.84, 1.00)

    h3, lab3 = ax3.get_legend_handles_labels()
    h3r, lab3r = ax3_r.get_legend_handles_labels()
    leg3 = ax3.legend(
        h3 + h3r,
        lab3 + lab3r,
        loc="lower right",
        facecolor="#0f172a",
        edgecolor="#334155",
        fontsize=7.6,
    )
    for txt in leg3.get_texts():
        txt.set_color(fg_col)

    # Panel 4 (Bottom-Right): Exp 7B & 7C Bell/CHSH Architectural Audit
    ax4 = axes[1, 1]
    order_models = [
        ("local_50bit_hv", "Local 50b\nHV", rose),
        ("swapping_unconditioned", "Swap\nUncond.", "#64748b"),
        ("backend_A_first", "Shared\nA-1st", cyan),
        ("backend_B_first", "Shared\nB-1st", cyan),
        ("backend_random_order", "Shared\nRand.", cyan),
        ("swapping_Phi+", r"Swap" "\n" r"$\Phi^+$", emerald),
        ("swapping_Phi-", r"Swap" "\n" r"$\Phi^-$", emerald),
        ("swapping_Psi+", r"Swap" "\n" r"$\Psi^+$", emerald),
        ("swapping_Psi-", r"Swap" "\n" r"$\Psi^-$", emerald),
    ]
    b_map = {str(row["model"]): row for _, row in df_bell.iterrows()}
    x_pos = np.arange(len(order_models), dtype=np.float64)
    y_vals = [float(b_map[m]["S_chsh"]) for m, _, _ in order_models]
    labels_x = [lbl for _, lbl, _ in order_models]
    cols_x = [col for _, _, col in order_models]

    ax4.bar(x_pos, y_vals, color=cols_x, width=0.66, alpha=0.88, edgecolor="#020617", linewidth=0.7)
    ax4.axhline(2.0, color=rose, linestyle="--", linewidth=1.6, label=r"Bell Local Ceiling ($S = 2.00$)")
    ax4.axhline(
        2.0 * np.sqrt(2.0),
        color=amber,
        linestyle=":",
        linewidth=1.8,
        label=rf"Tsirelson Quantum Limit ($2\sqrt{{2}} = {2.0*np.sqrt(2.0):.3f}$)",
    )
    for xi, yi in zip(x_pos, y_vals):
        ax4.text(
            xi,
            yi + 0.06,
            f"{yi:.2f}",
            ha="center",
            va="bottom",
            color="#f8fafc",
            fontsize=7.6,
            fontweight="bold",
        )

    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(labels_x, fontsize=7.7)
    ax4.set_title(
        r"Exp 7B–7C: Spatial-Hop ($d_{\mathrm{UI}}$) vs. Shared-State ($d_{\mathrm{top}} = 1$) Bell/CHSH & Pointer Swap",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax4.set_ylabel(r"CHSH Witness Score $|S|$", color=fg_col, fontsize=10)
    ax4.set_ylim(0.0, 3.55)
    leg4 = ax4.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.8)
    for txt in leg4.get_texts():
        txt.set_color(fg_col)

    d_ui = int(b_map["backend_A_first"]["d_UI_hops"])
    max_ns = float(
        max(
            df_bell.loc[df_bell["model"].isin(["backend_A_first", "backend_B_first", "backend_random_order"]), "max_nosig_A"].max(),
            df_bell.loc[df_bell["model"].isin(["backend_A_first", "backend_B_first", "backend_random_order"]), "max_nosig_B"].max(),
        )
    )
    ax4.text(
        0.97,
        0.97,
        f"Architectural Consistency Audit:\n"
        f"Spatial Hop Distance d_UI = {d_ui} Hops vs. d_top = 1\n"
        f"Max Shared-State No-Signaling = {max_ns:.4f} (< 0.01)",
        transform=ax4.transAxes,
        ha="right",
        va="top",
        color="#ecfeff",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    fig.subplots_adjust(left=0.068, right=0.942, bottom=0.075, top=0.905, wspace=0.26, hspace=0.33)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def main() -> None:
    """Execute Experiments 7A, 7B, and 7C and export all Phase 7 artifacts."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    out_dir.mkdir(parents=True, exist_ok=True)

    qc = IcosahedralQuasicrystal6D3D.build_patch(R_phys=14.5)
    assert qc.N_sites == 19585, f"Expected 19585 sites at R=14.5, got {qc.N_sites}"
    assert len(qc.edges) == 55704, f"Expected 55704 edges at R=14.5, got {len(qc.edges)}"

    df_disp, df_ds, df_prof, click_angles, eq_slice = run_experiment_7a(qc, out_dir)
    df_bell = run_experiments_7b_7c(qc, out_dir)

    fig_path = out_dir / "phase7_quantum_interference_bell.png"
    render_phase7_figure(df_disp, df_ds, df_prof, click_angles, eq_slice, df_bell, fig_path)

    print("\n[5] Phase 7 Verification Checks Passed")
    print("    Exp 7A (Emergent)       : Double-slit coherence, Bragg cutoff & linear superposition")
    print("    Exp 7B-7C (Audit)       : d_top=1 Bell CHSH (2*sqrt(2)), no-signaling & swapping")
    print(f"    Saved diagnostic figure : {fig_path}")


if __name__ == "__main__":
    main()
