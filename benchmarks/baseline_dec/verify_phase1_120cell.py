"""Phase 1 headless verification suite: 120-cell topology, isotropy, and kappa = 50 FSM."""

from __future__ import annotations

import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.constants import (
    BASE_FACE_FRACTION,
    KAPPA,
    N_ANTIPODAL_AXES,
    N_CELLS,
    N_FACES_PER_CELL,
    N_INTERNAL_PAIRS,
    N_INTERNAL_SLOTS,
    N_SHARED_FACES,
    PHI,
    TOTAL_120CELL_SLOTS,
)
from core.topology_120cell import Topology120Cell
from engines.global_120cell_fsm import Global120CellFSM, VALID_RULES


def verify_constants_and_topology() -> tuple[Topology120Cell, dict[str, float | int]]:
    """Construct and validate exact constants, 120-cell invariants, and tensor isotropy."""
    assert abs(BASE_FACE_FRACTION - 0.24) < 1e-15
    assert TOTAL_120CELL_SLOTS == 6000

    topo = Topology120Cell()
    iso = topo.verify_dodecahedral_isotropy()

    assert topo.V.shape == (N_CELLS, 4)
    assert topo.nbr.shape == (N_CELLS, N_FACES_PER_CELL)
    assert int(topo.adj.sum()) // 2 == N_SHARED_FACES
    assert abs(topo.geodesic_edge_angle_deg - 36.0) < 1e-6
    assert topo.shell_counts == (1, 12, 32, 42, 32, 1)
    assert topo.geodesic_period == 10
    assert topo.laplacian_multiplicities.tolist() == [1, 4, 9, 16, 25, 36, 9, 16, 4]
    assert iso["dodec_rank2_err"] < 1e-14
    assert iso["dodec_rank4_err"] < 1e-14
    assert abs(float(iso["cubic_rank4_err"]) - 0.8) < 1e-12

    print("=" * 78)
    print("PHASE 1 VERIFICATION: EXACT 120-CELL (S^3 COVER OF S^3/I*) & KAPPA = 50 FSM")
    print("=" * 78)
    print("[1] Constants & 120-Cell Topology Invariants")
    print(f"    KAPPA                = {KAPPA} (12 directional + {N_INTERNAL_SLOTS} internal)")
    print(f"    Universe register    = {N_CELLS} x {KAPPA} = {TOTAL_120CELL_SLOTS:,} binary slots")
    print(f"    PHI                  = {PHI:.12f}")
    print(f"    BASE_FACE_FRACTION   = {BASE_FACE_FRACTION:.4f} (12 / 50)")
    print(f"    Cells / Degree       = {N_CELLS} / {N_FACES_PER_CELL} ({N_SHARED_FACES} shared faces)")
    print(f"    Edge geodesic angle  = {topo.geodesic_edge_angle_deg:.6f} deg")
    print(f"    BFS geodesic shells  = {list(topo.shell_counts)} (hops 0..5, antipode 180 deg)")
    print(f"    Geodesic circuit     = {topo.geodesic_period} hops (10 x 36 deg = 360 deg)")
    print(f"    Laplacian eig mults  = {topo.laplacian_multiplicities.tolist()}")
    print(
        f"    Dodecahedral isotropy: Rank-2 err = {iso['dodec_rank2_err']:.2e}, "
        f"Rank-4 err = {iso['dodec_rank4_err']:.2e}"
    )
    print(
        f"    Cubic isotropy       : Rank-2 err = {iso['cubic_rank2_err']:.2e}, "
        f"Rank-4 err = {iso['cubic_rank4_err']:.6f}"
    )
    return topo, iso


def verify_pythagorean_duty_cycles() -> pd.DataFrame:
    """Evaluate integer Pythagorean duty-cycle constraint U^2 + H^2 = 50^2."""
    rows: list[dict[str, float | int]] = []
    for u in (0, 10, 25, 30, 40, 49, 50):
        h = round(math.sqrt(KAPPA ** 2 - u ** 2))
        v_over_c = h / KAPPA
        residual = (u ** 2) + (h ** 2) - (KAPPA ** 2)
        rows.append(
            {
                "U_internal": u,
                "H_translational": h,
                "v_over_c": v_over_c,
                "pythagorean_residual": residual,
            }
        )

    df_duty = pd.DataFrame(rows)
    row_30 = df_duty[df_duty["U_internal"] == 30].iloc[0]
    row_40 = df_duty[df_duty["U_internal"] == 40].iloc[0]
    assert row_30["H_translational"] == 40 and row_30["pythagorean_residual"] == 0
    assert abs(float(row_30["v_over_c"]) - 0.8) < 1e-15
    assert row_40["H_translational"] == 30 and row_40["pythagorean_residual"] == 0
    assert abs(float(row_40["v_over_c"]) - 0.6) < 1e-15

    print("\n[2] Integer Pythagorean Duty-Cycle Check (kappa = 50)")
    print(df_duty.to_string(index=False))
    return df_duty


def build_initial_seeds(
    topo: Topology120Cell,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build deterministic (seed=50) localized Node-0 + Hop-1 initial bit configurations."""
    hop1_cells = np.where(topo.shell_dist == 1)[0]

    # Rule 1 seed: directional channels only, antipodal pairs on Hop 0 (full) and Hop 1 (~45%)
    rng1 = np.random.default_rng(50)
    dir0_r1 = np.zeros((N_CELLS, N_FACES_PER_CELL), dtype=np.int8)
    int0_r1 = np.zeros((N_CELLS, N_INTERNAL_SLOTS), dtype=np.int8)
    dir0_r1[0, :] = 1
    for c in hop1_cells:
        for a in range(N_ANTIPODAL_AXES):
            if rng1.random() < 0.45:
                dir0_r1[c, topo.pairs[c, a, 0]] = 1
                dir0_r1[c, topo.pairs[c, a, 1]] = 1

    # Rules 2 & 3 seed: Node 0 saturated (50/50) + ~45% paired fill on Hop 1
    rng23 = np.random.default_rng(50)
    dir0_r23 = np.zeros((N_CELLS, N_FACES_PER_CELL), dtype=np.int8)
    int0_r23 = np.zeros((N_CELLS, N_INTERNAL_SLOTS), dtype=np.int8)
    dir0_r23[0, :] = 1
    int0_r23[0, :] = 1
    for c in hop1_cells:
        for a in range(N_ANTIPODAL_AXES):
            if rng23.random() < 0.45:
                dir0_r23[c, topo.pairs[c, a, 0]] = 1
                dir0_r23[c, topo.pairs[c, a, 1]] = 1
        for k in range(N_INTERNAL_PAIRS):
            if rng23.random() < 0.45:
                int0_r23[c, 2 * k] = 1
                int0_r23[c, 2 * k + 1] = 1

    return {
        "pure_13th_vector": (dir0_r1, int0_r1),
        "zero_momentum_pair_trap": (dir0_r23, int0_r23),
        "full_kappa50_equipartition": (dir0_r23.copy(), int0_r23.copy()),
    }


def run_fsm_benchmarks(
    topo: Topology120Cell,
    n_ticks: int = 1000,
) -> dict[str, dict[str, object]]:
    """Run all 3 FSM rules for 1,000 forward + 1,000 backward ticks and assert invariants."""
    fsm = Global120CellFSM(topo)
    seeds = build_initial_seeds(topo)
    results: dict[str, dict[str, object]] = {}

    for rule in VALID_RULES:
        dir0, int0 = seeds[rule]
        res = fsm.run_simulation(dir0, int0, n_ticks=n_ticks, rule=rule)

        assert res["bit_errors_total"] == 0, (
            f"Rule {rule} failed exact reversibility: {res['bit_errors_total']} bit errors"
        )
        assert res["packet_conservation_error"] == 0, (
            f"Rule {rule} violated packet conservation: {res['packet_conservation_error']}"
        )
        assert res["total_swaps"] > 0, f"Rule {rule} had zero collisions"
        assert res["final_dir"].dtype == np.int8 and res["final_int"].dtype == np.int8

        results[rule] = res

    r1 = results["pure_13th_vector"]
    r2 = results["zero_momentum_pair_trap"]
    r3 = results["full_kappa50_equipartition"]

    assert r1["shell_occ"][200, 0] == r1["shell_occ"][0, 0], (
        f"Rule 1 lost 10-tick antipodal echo at t=200: "
        f"{r1['shell_occ'][200, 0]} != {r1['shell_occ'][0, 0]}"
    )

    for thermal_rule, res in (("zero_momentum_pair_trap", r2), ("full_kappa50_equipartition", r3)):
        svar_init = float(res["shell_var"][0])
        svar_settled = float(np.mean(res["shell_var"][300:]))
        ratio = svar_init / svar_settled
        assert ratio > 10.0, (
            f"Rule {thermal_rule} failed shell variance drop >10x (got {ratio:.2f}x)"
        )

    f_dir_r3_mean = float(np.mean(r3["f_dir"][300:]))
    assert abs(f_dir_r3_mean - BASE_FACE_FRACTION) < 0.025, (
        f"Rule 3 f_dir settled mean {f_dir_r3_mean:.4f} too far from {BASE_FACE_FRACTION:.4f}"
    )

    return results


def export_csv_outputs(
    topo: Topology120Cell,
    iso: dict[str, float | int],
    results: dict[str, dict[str, object]],
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Export shell geometry, Phase 1 summary, and full time-series CSV tables."""
    # 1. Topology shells + isotropy CSV
    shell_rows: list[dict[str, object]] = []
    for hop in range(6):
        mask = topo.shell_dist == hop
        angles = topo.geodesic_angles_from_origin[mask]
        u_ang, u_cnt = np.unique(np.round(angles, 4), return_counts=True)
        breakdown = "; ".join(f"{ang:.1f}deg:{cnt}" for ang, cnt in zip(u_ang, u_cnt))
        shell_rows.append(
            {
                "hop": hop,
                "cell_count": int(np.sum(mask)),
                "mean_geodesic_angle_deg": float(np.mean(angles)),
                "min_geodesic_angle_deg": float(np.min(angles)),
                "max_geodesic_angle_deg": float(np.max(angles)),
                "angle_breakdown": breakdown,
                "dodec_rank2_err": float(iso["dodec_rank2_err"]),
                "dodec_rank4_err": float(iso["dodec_rank4_err"]),
                "cubic_rank2_err": float(iso["cubic_rank2_err"]),
                "cubic_rank4_err": float(iso["cubic_rank4_err"]),
            }
        )
    df_shells = pd.DataFrame(shell_rows)
    df_shells.to_csv(out_dir / "topology_shells.csv", index=False)

    # 2. FSM Phase 1 summary CSV
    summary_rows: list[dict[str, object]] = []
    ts_frames: list[pd.DataFrame] = []

    for rule in VALID_RULES:
        res = results[rule]
        f_dir = np.asarray(res["f_dir"])
        shell_occ = np.asarray(res["shell_occ"])
        shell_var = np.asarray(res["shell_var"])
        s_spatial = np.asarray(res["S_spatial"])
        ticks = np.asarray(res["ticks"])

        summary_rows.append(
            {
                "rule": rule,
                "N_packets": int(res["N_packets"]),
                "n_ticks": int(res["n_ticks"]),
                "total_swaps": int(res["total_swaps"]),
                "settled_f_dir_mean": float(np.mean(f_dir[300:])),
                "settled_f_dir_std": float(np.std(f_dir[300:])),
                "shell_var_init": float(shell_var[0]),
                "shell_var_settled": float(np.mean(shell_var[300:])),
                "S_spatial_init": float(s_spatial[0]),
                "S_spatial_final": float(s_spatial[-1]),
                "bit_errors_2000_ticks": int(res["bit_errors_total"]),
                "runtime_s": float(res["runtime_s"]),
            }
        )

        ts_frames.append(
            pd.DataFrame(
                {
                    "rule": rule,
                    "t": ticks,
                    "f_dir": f_dir,
                    "shell_0": shell_occ[:, 0],
                    "shell_1": shell_occ[:, 1],
                    "shell_2": shell_occ[:, 2],
                    "shell_3": shell_occ[:, 3],
                    "shell_4": shell_occ[:, 4],
                    "shell_5": shell_occ[:, 5],
                    "shell_var": shell_var,
                    "S_spatial": s_spatial,
                }
            )
        )

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(out_dir / "fsm_phase1_summary.csv", index=False)

    df_ts = pd.concat(ts_frames, ignore_index=True)
    df_ts.to_csv(out_dir / "fsm_thermalization_timeseries.csv", index=False)

    print("\n[3] 120-Cell Geodesic Shells & Isotropy (outputs/topology_shells.csv)")
    print(df_shells.to_string(index=False))
    print("\n[4] Bit-Reversible FSM Summary (outputs/fsm_phase1_summary.csv)")
    print(df_summary.to_string(index=False))
    return df_shells, df_summary, df_ts


def render_diagnostic_figure(
    iso: dict[str, float | int],
    results: dict[str, dict[str, object]],
    out_path: Path,
) -> None:
    """Create dark-theme 4-panel Phase 1 diagnostic figure."""
    bg_fig = "#0b1120"
    bg_ax = "#111827"
    grid_col = "#1e293b"
    fg_col = "#f8fafc"
    muted_col = "#94a3b8"

    colors = {
        "pure_13th_vector": "#38bdf8",
        "zero_momentum_pair_trap": "#f59e0b",
        "full_kappa50_equipartition": "#10b981",
    }
    labels = {
        "pure_13th_vector": "Rule 1: Pure Antipodal Channel",
        "zero_momentum_pair_trap": "Rule 2: Zero-Mom Pair Trap",
        "full_kappa50_equipartition": r"Rule 3: Full $\kappa=50$ Equipartition",
    }
    ref_rose = "#f43f5e"

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=bg_fig)
    fig.suptitle(
        r"Phase 1: Exact 120-Cell ($S^3$ Cover of $S^3/\mathcal{I}^*$) Topology, Rank-4 Isotropy & Bit-Reversible $\kappa = 50$ FSM",
        color=fg_col,
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    for ax in axes.ravel():
        ax.set_facecolor(bg_ax)
        ax.grid(True, color=grid_col, linestyle="-", linewidth=0.7, alpha=0.85)
        ax.tick_params(colors=fg_col, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Panel 1: Node-0 Shell Occupancy over t = 0..100
    ax1 = axes[0, 0]
    for tick_mult in range(0, 101, 10):
        ax1.axvline(tick_mult, color="#334155", linestyle=":", linewidth=0.8, alpha=0.65)
    for rule in VALID_RULES:
        res = results[rule]
        t_sub = res["ticks"][:101]
        s0_sub = res["shell_occ"][:101, 0]
        ax1.plot(t_sub, s0_sub, color=colors[rule], linewidth=2.0, label=labels[rule])

    ax1.set_title(
        r"Node-0 Shell Occupancy $shell_0(t)$: 10-Tick Echo vs. Mixing",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("Tick $t$", color=fg_col, fontsize=10)
    ax1.set_ylabel("Node-0 Packets (max $\\kappa = 50$)", color=fg_col, fontsize=10)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-2, 54)
    leg1 = ax1.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=8.5)
    for txt in leg1.get_texts():
        txt.set_color(fg_col)

    # Panel 2: log10(shell_var(t)) & S_spatial(t) over t = 0..1000
    ax2 = axes[0, 1]
    ax2_r = ax2.twinx()
    ax2_r.tick_params(colors=muted_col, labelsize=9)
    for spine in ax2_r.spines.values():
        spine.set_color("#334155")

    lines_l = []
    lines_r = []
    for rule in VALID_RULES:
        res = results[rule]
        t_arr = res["ticks"]
        log_var = np.log10(np.maximum(res["shell_var"], 1e-12))
        s_spat = res["S_spatial"]
        is_r1 = rule == "pure_13th_vector"
        (ln1,) = ax2.plot(
            t_arr,
            log_var,
            color=colors[rule],
            linewidth=0.85 if is_r1 else 1.35,
            alpha=0.48 if is_r1 else 0.90,
            zorder=2 if is_r1 else 3,
            label=f"{labels[rule]} (var)",
        )
        (ln2,) = ax2_r.plot(
            t_arr,
            s_spat,
            color=colors[rule],
            linewidth=1.1 if is_r1 else 1.6,
            linestyle="--",
            alpha=0.65 if is_r1 else 0.92,
            zorder=2 if is_r1 else 4,
            label=f"{labels[rule]} (S)",
        )
        lines_l.append(ln1)
        lines_r.append(ln2)

    s_max = math.log(N_CELLS)
    ln_ceil = ax2_r.axhline(
        s_max,
        color=ref_rose,
        linestyle=":",
        linewidth=1.4,
        label=rf"Max Entropy $\ln(120) = {s_max:.3f}$",
    )

    ax2.set_title(
        r"Spatial Shell Uniformity $\log_{10}(\mathrm{Var})$ & Entropy $S_{\mathrm{spatial}}(t)$",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel("Tick $t$", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"$\log_{10}(\mathrm{shell\_var})$ (solid)", color=fg_col, fontsize=10)
    ax2_r.set_ylabel(r"Spatial Shannon Entropy $S_{\mathrm{spatial}}$ (dashed)", color=muted_col, fontsize=10)
    ax2.set_xlim(0, 999)
    ax2.set_ylim(-3.1, 2.95)
    ax2_r.set_ylim(0.5, 5.15)

    all_handles = [lines_l[0], lines_l[1], lines_l[2], ln_ceil]
    all_labels = [
        r"Rule 1: Pure Antipodal Channel (solid var / dashed $S$)",
        r"Rule 2: Zero-Mom Pair Trap (solid var / dashed $S$)",
        r"Rule 3: Full $\kappa=50$ Equipartition (solid var / dashed $S$)",
        rf"Max Entropy $\ln(120) = {s_max:.3f}$",
    ]
    leg2 = ax2.legend(
        all_handles,
        all_labels,
        loc="lower right",
        facecolor="#0f172a",
        edgecolor="#334155",
        framealpha=0.94,
        fontsize=8,
    )
    for txt in leg2.get_texts():
        txt.set_color(fg_col)

    # Panel 3: Emergent Directional Antipodal Fraction f_dir(t)
    ax3 = axes[1, 0]
    for rule in ("zero_momentum_pair_trap", "full_kappa50_equipartition"):
        res = results[rule]
        ax3.plot(res["ticks"], res["f_dir"], color=colors[rule], linewidth=1.8, label=labels[rule])

    ax3.axhline(
        BASE_FACE_FRACTION,
        color=ref_rose,
        linestyle="--",
        linewidth=1.8,
        label=rf"Bare-Metal Partition $12 / 50 = {BASE_FACE_FRACTION:.4f}$",
    )
    r3_mean = float(np.mean(results["full_kappa50_equipartition"]["f_dir"][300:]))
    r3_std = float(np.std(results["full_kappa50_equipartition"]["f_dir"][300:]))
    ax3.text(
        0.97,
        0.10,
        rf"Rule 3 settled ($t \geq 300$): ${r3_mean:.4f} \pm {r3_std:.4f}$",
        transform=ax3.transAxes,
        ha="right",
        va="bottom",
        color="#a7f3d0",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#064e3b", edgecolor="#10b981", alpha=0.85),
    )

    ax3.set_title(
        r"Emergent Directional Antipodal Fraction $f_{\mathrm{dir}}(t)$",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax3.set_xlabel("Tick $t$", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"Directional Fraction $f_{\mathrm{dir}}$", color=fg_col, fontsize=10)
    ax3.set_xlim(0, 999)
    ax3.set_ylim(0.0, 0.72)
    leg3 = ax3.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=8.5)
    for txt in leg3.get_texts():
        txt.set_color(fg_col)

    # Panel 4: Dodecahedral vs Cubic Isotropy + Exact Reversibility Badge
    ax4 = axes[1, 1]
    x_pos = np.array([0.0, 1.0])
    width = 0.34
    dodec_errs = [float(iso["dodec_rank2_err"]), float(iso["dodec_rank4_err"])]
    cubic_errs = [float(iso["cubic_rank2_err"]), float(iso["cubic_rank4_err"])]

    bars_d = ax4.bar(
        x_pos - width / 2,
        dodec_errs,
        width=width,
        color="#10b981",
        edgecolor="#6ee7b7",
        linewidth=1.0,
        label="Dodecahedral (12 faces)",
    )
    bars_c = ax4.bar(
        x_pos + width / 2,
        cubic_errs,
        width=width,
        color=ref_rose,
        edgecolor="#fda4af",
        linewidth=1.0,
        label="Cubic (6 faces)",
    )

    for bar, val in zip(bars_d, dodec_errs):
        ax4.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.025,
            f"{val:.1e}",
            ha="center",
            va="bottom",
            color="#a7f3d0",
            fontsize=8.5,
            fontweight="bold",
        )
    for bar, val in zip(bars_c, cubic_errs):
        ax4.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.025,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            color="#fecdd3",
            fontsize=8.5,
            fontweight="bold",
        )

    ax4.text(
        0.5,
        0.64,
        "0 / 6,000 Bit Errors\nAfter 2,000-Tick Time Reversal\n(All 3 Rules Verified)",
        transform=ax4.transAxes,
        ha="center",
        va="center",
        color="#ecfeff",
        fontsize=10,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#0f172a", edgecolor="#38bdf8", linewidth=1.6),
    )

    ax4.set_title(
        "Rank-2 & Rank-4 Isotropy Error + Reversibility Audit",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(["Rank-2 Tensor Error", "Rank-4 Tensor Error"], color=fg_col, fontsize=10)
    ax4.set_ylabel("Max Tensor Isotropy Deviation", color=fg_col, fontsize=10)
    ax4.set_ylim(0.0, 1.08)
    leg4 = ax4.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=8.5)
    for txt in leg4.get_texts():
        txt.set_color(fg_col)

    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.94])
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def main() -> None:
    """Run complete Phase 1 verification suite and generate outputs."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    out_dir.mkdir(parents=True, exist_ok=True)

    topo, iso = verify_constants_and_topology()
    verify_pythagorean_duty_cycles()
    results = run_fsm_benchmarks(topo, n_ticks=1000)
    export_csv_outputs(topo, iso, results, out_dir)
    fig_path = out_dir / "phase1_120cell_fsm.png"
    render_diagnostic_figure(iso, results, fig_path)

    print("\n[5] Verification Checks Passed")
    print(f"    Rule 1 10-tick echo     : shell_0(t=0)={results['pure_13th_vector']['shell_occ'][0,0]:.0f}, "
          f"shell_0(t=200)={results['pure_13th_vector']['shell_occ'][200,0]:.0f}")
    for rname in ("zero_momentum_pair_trap", "full_kappa50_equipartition"):
        sv0 = float(results[rname]["shell_var"][0])
        svs = float(np.mean(results[rname]["shell_var"][300:]))
        print(f"    {rname:<26s}: shell_var drop = {sv0 / svs:.2f}x ({sv0:.2f} -> {svs:.4f})")
    r3_fdir = float(np.mean(results["full_kappa50_equipartition"]["f_dir"][300:]))
    print(f"    Rule 3 settled f_dir    : {r3_fdir:.4f} (target 12/50 = {BASE_FACE_FRACTION:.4f})")
    print(f"    Bit-reversal errors     : 0 / {TOTAL_120CELL_SLOTS:,} across all 3 rules (2,000 ticks)")
    print(f"    Saved diagnostic figure : {fig_path}")


if __name__ == "__main__":
    main()
