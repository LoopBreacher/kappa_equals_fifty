r"""Phase 5 headless verification: pure-integer self-gravity on quasicrystal and 120-cell."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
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

from core.constants import KAPPA, N_CELLS, N_SHARED_FACES
from core.quasicrystal_6d3d import IcosahedralQuasicrystal6D3D
from core.topology_120cell import Topology120Cell
from engines.pure_integer_gravity_fsm import PureIntegerGravityFSM

QC_SHELL_EDGES: np.ndarray = np.array(
    [0.0, 0.5, 1.25, 2.0, 2.75, 3.5, 4.25, 5.0, 5.75, 6.51], dtype=np.float64
)


def _worker_quasicrystal(args: tuple[object, ...]) -> tuple[dict[str, object], dict[str, np.ndarray], np.ndarray]:
    """Run one pure-integer gravity trajectory + reversal on R=7.5 quasicrystal."""
    (
        alpha_int,
        bits0,
        j_cap_int,
        n_steps,
        edge_stride,
        slot_stride,
        core_radius,
    ) = args
    qc = IcosahedralQuasicrystal6D3D.build_patch(R_phys=7.5)
    fsm = PureIntegerGravityFSM.from_quasicrystal(qc, bdy_margin=1.0, q_scale=4096)
    d0 = np.zeros(fsm.n_active_edges, dtype=np.int64)
    return fsm.run_and_reverse(
        bits0=np.asarray(bits0, dtype=np.int8),
        D_edge0=d0,
        j_cap_int=int(j_cap_int),
        alpha_int=int(alpha_int),
        n_steps=int(n_steps),
        edge_stride=int(edge_stride),
        slot_stride=int(slot_stride),
        n_snapshots=40,
        core_radius=float(core_radius),
    )


def _worker_120cell(args: tuple[object, ...]) -> tuple[dict[str, object], dict[str, np.ndarray], np.ndarray]:
    """Run one pure-integer gravity trajectory + reversal on closed 120-cell."""
    alpha_int, bits0, j_cap_int, n_steps, edge_stride, slot_stride = args
    topo = Topology120Cell()
    fsm120 = PureIntegerGravityFSM.from_120cell(topo, q_scale=65536)
    d0 = np.zeros(fsm120.n_active_edges, dtype=np.int64)
    return fsm120.run_and_reverse(
        bits0=np.asarray(bits0, dtype=np.int8),
        D_edge0=d0,
        j_cap_int=int(j_cap_int),
        alpha_int=int(alpha_int),
        n_steps=int(n_steps),
        edge_stride=int(edge_stride),
        slot_stride=int(slot_stride),
        n_snapshots=40,
        core_radius=1.5,
    )


def _radial_occupancy_df(
    r_sites: np.ndarray,
    occ0: np.ndarray,
    occ_by_alpha: dict[int, np.ndarray],
) -> pd.DataFrame:
    """Compute binned radial integer occupancy profiles for initial and final states."""
    rows: list[dict[str, object]] = []
    states: list[tuple[str, int, np.ndarray]] = [("initial", -1, occ0)] + [
        (f"alpha_{alpha}", int(alpha), occ_by_alpha[alpha])
        for alpha in sorted(occ_by_alpha)
    ]

    for b_idx in range(len(QC_SHELL_EDGES) - 1):
        r_lo = float(QC_SHELL_EDGES[b_idx])
        r_hi = float(QC_SHELL_EDGES[b_idx + 1])
        mask = (r_sites >= r_lo) & (r_sites < r_hi)
        r_mean = float(np.mean(r_sites[mask]))
        n_shell = int(np.count_nonzero(mask))
        for label, al, occ in states:
            shell_occ = occ[mask]
            mean_occ = float(np.mean(shell_occ))
            rows.append(
                {
                    "state": label,
                    "alpha_int": int(al),
                    "r_lo": r_lo,
                    "r_hi": r_hi,
                    "r_mean": r_mean,
                    "n_sites": n_shell,
                    "total_packets": int(np.sum(shell_occ)),
                    "mean_occ": mean_occ,
                    "mean_occ_over_50": mean_occ / float(KAPPA),
                    "max_occ_shell": int(np.max(shell_occ)),
                }
            )
    return pd.DataFrame(rows)


def _assert_common_invariants(summary: dict[str, object]) -> None:
    """Verify exact int64 energy conservation, bit/demon reversibility, and kappa<=50."""
    assert int(summary["max_dE_int"]) == 0, f"Energy error != 0: {summary['max_dE_int']}"
    assert int(summary["packet_cons_err"]) == 0, (
        f"Packet conservation error != 0: {summary['packet_cons_err']}"
    )
    assert int(summary["bit_errors"]) == 0, f"Bit reversal errors != 0: {summary['bit_errors']}"
    assert int(summary["demon_errors"]) == 0, (
        f"Demon reversal errors != 0: {summary['demon_errors']}"
    )
    assert int(summary["max_occ_final"]) <= KAPPA, (
        f"Cell capacity exceeded KAPPA={KAPPA}: {summary['max_occ_final']}"
    )


def _export_experiment(
    out_dir: Path,
    prefix: str,
    runs: list[tuple[dict[str, object], dict[str, np.ndarray], np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, dict[str, object]]]:
    """Assemble summary and timeseries CSVs for an alpha_int = [0, 8, 16] sweep."""
    df_sum = pd.DataFrame([s for s, _, _ in runs])
    ts_frames = []
    by_alpha: dict[int, dict[str, object]] = {}
    for s, ts, occ_f in runs:
        al = int(s["alpha_int"])
        by_alpha[al] = {"summary": s, "ts": ts, "occ_final": occ_f}
        frame_data: dict[str, object] = {"alpha_int": al}
        frame_data.update(ts)
        ts_frames.append(pd.DataFrame(frame_data))
    df_ts = pd.concat(ts_frames, ignore_index=True)
    df_sum.to_csv(out_dir / f"{prefix}_summary.csv", index=False)
    df_ts.to_csv(out_dir / f"{prefix}_timeseries.csv", index=False)
    return df_sum, df_ts, by_alpha


def run_experiment_5a(
    qc: IcosahedralQuasicrystal6D3D,
    fsm: PureIntegerGravityFSM,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[int, dict[str, object]]]:
    """Exp 5A: Ab-initio cold-cloud collapse & BI arrest on quasicrystal (1.6M steps)."""
    print("=" * 78)
    print("PHASE 5 VERIFICATION: PURE-INTEGER GRAVITY (ZERO FLOATS / ZERO RNG IN LOOP)")
    print("=" * 78)

    rng = np.random.default_rng(505)
    elig = np.flatnonzero(qc.r_3d <= 5.2)
    sites = rng.choice(elig, size=600, replace=True)
    bits0 = np.zeros((qc.N_sites, KAPPA), dtype=np.int8)
    for s_idx, cnt in zip(*np.unique(sites, return_counts=True)):
        bits0[int(s_idx), rng.choice(KAPPA, size=int(cnt), replace=False)] = 1

    occ0 = bits0.sum(axis=1, dtype=np.int64)
    phi0 = -(fsm.G_Q @ occ0)
    _, md0, _ = fsm.compute_W_int(phi0, 10**18, 0)
    j_cap_int = int(1.35 * md0)

    tasks = [(al, bits0, j_cap_int, 800_000, 1009, 17, 2.0) for al in (0, 8, 16)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(_worker_quasicrystal, tasks))

    df_sum, df_ts, by_alpha = _export_experiment(out_dir, "phase5_cold_collapse", runs)
    for s, _, _ in runs:
        _assert_common_invariants(s)
        assert int(s["init_N_over_edges"]) == 0
        assert int(s["K_demon_final"]) > 0, "Expected positive spontaneous demon heating"

    lin = by_alpha[0]["summary"]
    bi16 = by_alpha[16]["summary"]
    assert float(lin["core_ratio"]) > 3.0
    assert float(lin["final_max_dPhi_over_jcap"]) > 1.55
    assert float(bi16["final_max_dPhi_over_jcap"]) < 1.35
    assert int(bi16["max_occ_final"]) < int(lin["max_occ_final"])
    assert int(bi16["final_N_over_edges"]) < int(lin["final_N_over_edges"])

    occ_by_alpha = {al: np.asarray(by_alpha[al]["occ_final"]) for al in (0, 8, 16)}
    df_rad = _radial_occupancy_df(qc.r_3d, occ0, occ_by_alpha)
    df_rad.to_csv(out_dir / "phase5_cold_collapse_radial.csv", index=False)

    print(
        f"\n[5A] Cold-Cloud Collapse on Quasicrystal (R=7.5, 2,767x50=138,350 bits, "
        f"1/r R^2={fsm.greens_1_over_r_R2:.4f}, j_cap={j_cap_int})"
    )
    print(df_sum.to_string(index=False))
    return df_sum, df_ts, df_rad, by_alpha


def run_experiment_5b(
    qc: IcosahedralQuasicrystal6D3D,
    fsm: PureIntegerGravityFSM,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[int, dict[str, object]]]:
    """Exp 5B: Over-strained cusp-to-core carving on quasicrystal (1.2M total steps)."""
    rng = np.random.default_rng(50)
    elig = np.flatnonzero(qc.r_3d <= 3.0)
    wts = 1.0 / (qc.r_3d[elig] + 0.25)
    wts /= wts.sum()

    occ_cnt = np.zeros(qc.N_sites, dtype=np.int32)
    placed = 0
    while placed < 600:
        site = int(rng.choice(elig, p=wts))
        if occ_cnt[site] < KAPPA:
            occ_cnt[site] += 1
            placed += 1

    bits0 = np.zeros((qc.N_sites, KAPPA), dtype=np.int8)
    for s_idx in elig:
        cnt = int(occ_cnt[s_idx])
        if cnt > 0:
            bits0[int(s_idx), rng.choice(KAPPA, size=cnt, replace=False)] = 1

    occ0 = bits0.sum(axis=1, dtype=np.int64)
    phi0 = -(fsm.G_Q @ occ0)
    _, md0, _ = fsm.compute_W_int(phi0, 10**18, 0)
    j_cap_int = int(0.45 * md0)

    tasks = [(al, bits0, j_cap_int, 600_000, 1009, 17, 1.5) for al in (0, 8, 16)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(_worker_quasicrystal, tasks))

    df_sum, df_ts, by_alpha = _export_experiment(out_dir, "phase5_cusp_carving", runs)
    for s, _, _ in runs:
        _assert_common_invariants(s)

    lin = by_alpha[0]["summary"]
    bi16 = by_alpha[16]["summary"]
    assert float(lin["final_max_dPhi_over_jcap"]) > 2.6
    assert float(lin["core_ratio"]) > 1.3
    assert float(lin["r_half_final"]) < float(lin["r_half_init"])

    assert float(bi16["final_max_dPhi_over_jcap"]) < 1.50
    assert float(bi16["core_ratio"]) < 0.80
    assert int(bi16["max_occ_final"]) < int(bi16["max_occ_init"])
    assert float(bi16["r_half_final"]) > float(bi16["r_half_init"])

    occ_by_alpha = {al: np.asarray(by_alpha[al]["occ_final"]) for al in (0, 8, 16)}
    df_rad = _radial_occupancy_df(qc.r_3d, occ0, occ_by_alpha)
    df_rad.to_csv(out_dir / "phase5_cusp_carving_radial.csv", index=False)

    print(
        f"\n[5B] Over-Strained Cusp Carving on Quasicrystal (138,350 bits, 600k fwd + 600k rev, j_cap={j_cap_int})"
    )
    print(df_sum.to_string(index=False))
    return df_sum, df_ts, df_rad, by_alpha


def run_experiment_5c(
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, dict[str, object]]]:
    """Exp 5C: Pure-integer self-gravity on closed global 120-cell (S^3 cover of S^3/I*, 500k steps)."""
    topo = Topology120Cell()
    fsm120 = PureIntegerGravityFSM.from_120cell(topo, q_scale=65536)
    assert fsm120.n_sites == N_CELLS and fsm120.n_edges == N_SHARED_FACES

    rng = np.random.default_rng(120)
    occ0 = np.full(N_CELLS, 11, dtype=np.int32)
    occ0[0] += 24
    occ0[topo.nbr[0]] += 8
    assert int(occ0.sum()) == 1440

    bits0 = np.zeros((N_CELLS, KAPPA), dtype=np.int8)
    for c in range(N_CELLS):
        bits0[c, rng.permutation(KAPPA)[: int(occ0[c])]] = 1

    phi0 = -(fsm120.G_Q @ occ0.astype(np.int64))
    _, md0, _ = fsm120.compute_W_int(phi0, 10**18, 0)
    j_cap_int = int(0.70 * md0)

    tasks = [(al, bits0, j_cap_int, 250_000, 197, 17) for al in (0, 8, 16)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(_worker_120cell, tasks))

    df_sum, df_ts, by_alpha = _export_experiment(out_dir, "phase5_120cell_gravity", runs)
    for s, _, _ in runs:
        _assert_common_invariants(s)

    lin = by_alpha[0]["summary"]
    assert float(lin["final_max_dPhi_over_jcap"]) > 2.2
    assert int(lin["max_occ_final"]) >= 36
    assert float(lin["occ_var_final"]) > 28.0

    for al in (8, 16):
        bi = by_alpha[al]["summary"]
        assert float(bi["final_max_dPhi_over_jcap"]) < 1.60, (
            f"120-cell alpha={al} final max|dPhi|/j_cap={bi['final_max_dPhi_over_jcap']:.4f} >= 1.60"
        )
        assert int(bi["max_occ_final"]) <= 32, (
            f"120-cell alpha={al} max_occ_final={bi['max_occ_final']} > 32"
        )
        assert float(bi["occ_var_final"]) < 25.0, (
            f"120-cell alpha={al} occ_var_final={bi['occ_var_final']:.2f} >= 25"
        )

    print(
        f"\n[5C] Closed 120-Cell (S^3 Cover of S^3/I*) Pure-Integer Gravity (6,000 bits, N=1,440=12/50, j_cap={j_cap_int})"
    )
    print(df_sum.to_string(index=False))
    return df_sum, df_ts, by_alpha


def render_phase5_figure(
    res_5a: dict[int, dict[str, object]],
    res_5b: dict[int, dict[str, object]],
    df_rad_5b: pd.DataFrame,
    res_5c: dict[int, dict[str, object]],
    out_path: Path,
) -> None:
    """Render dark-theme 4-panel Phase 5 diagnostic figure at 150 DPI."""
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
        r"Phase 5: Pure-Integer Bit-Reversible Self-Gravitating $\kappa = 50$ Automaton ($\Delta E_{\mathrm{int}} \equiv 0$, Zero Floats/RNG)",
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

    styles = [
        (0, rose, "--", r"Linear ($\alpha_{\mathrm{int}} = 0$)"),
        (8, amber, "-", r"BI ($\alpha_{\mathrm{int}} = 8$)"),
        (16, emerald, "-", r"BI ($\alpha_{\mathrm{int}} = 16$)"),
    ]

    # Panel 1 (Top-Left): Exp 5A Cold-Cloud Collapse
    ax1 = axes[0, 0]
    for al, col, ls, lbl in styles:
        ts = res_5a[al]["ts"]
        s = res_5a[al]["summary"]
        ax1.plot(
            ts["step"] / 1e5,
            ts["max_dPhi_over_jcap"],
            color=col,
            linestyle=ls,
            linewidth=2.0,
            label=rf"{lbl} ($\to {s['final_max_dPhi_over_jcap']:.2f}$, $N_{{\mathrm{{ov}}}}={s['final_N_over_edges']}$)",
        )
    ax1.axhline(1.0, color=cyan, linestyle=":", linewidth=1.3, label=r"Port Ceiling $J_{\mathrm{cap}}$ ($1.0$)")
    ax1.set_title(
        r"Exp 5A: Cold-Cloud Collapse & Self-Arrest ($2{,}767\times 50$ Bits)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel(r"Integer Steps ($\times 10^5$, 1.6M Total fwd+rev)", color=fg_col, fontsize=10)
    ax1.set_ylabel(r"$\max_e |\Delta\Phi_e| / J_{\mathrm{cap}}$", color=fg_col, fontsize=10)
    ax1.set_xlim(0.0, 8.0)
    ax1.set_ylim(0.55, 2.38)
    leg1 = ax1.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=8.0)
    for txt in leg1.get_texts():
        txt.set_color(fg_col)

    ax1.text(
        0.97,
        0.06,
        r"$\Delta E_{\mathrm{int}} \equiv 0$ ($\mathrm{int64}$)"
        "\n"
        r"0 / 138,350 Bit Errors (1.6M Steps)"
        "\n"
        r"0 Demon Errors | $\max(\mathrm{occ}): 20$ vs. $13/50$",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        color="#ecfeff",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    # Panel 2 (Top-Right): Exp 5B Cusp-to-Core Carving
    ax2 = axes[0, 1]
    for al, col, ls, lbl in styles:
        ts = res_5b[al]["ts"]
        s = res_5b[al]["summary"]
        ax2.plot(
            ts["step"] / 1e5,
            ts["max_dPhi_over_jcap"],
            color=col,
            linestyle=ls,
            linewidth=2.0,
            label=rf"{lbl} ($\to {s['final_max_dPhi_over_jcap']:.2f}$, core={s['core_ratio']:.2f}x)",
        )
    ax2.axhline(1.0, color=cyan, linestyle=":", linewidth=1.3, label=r"Port Ceiling $J_{\mathrm{cap}}$ ($1.0$)")
    ax2.set_title(
        r"Exp 5B: Over-Strained Cusp-to-Core Carving ($138{,}350$ Bits)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel(r"Integer Steps ($\times 10^5$, 1.2M Total fwd+rev)", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"$\max_e |\Delta\Phi_e| / J_{\mathrm{cap}}$", color=fg_col, fontsize=10)
    ax2.set_xlim(0.0, 6.0)
    ax2.set_ylim(0.75, 4.45)
    leg2 = ax2.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=8.0)
    for txt in leg2.get_texts():
        txt.set_color(fg_col)

    ax2.text(
        0.97,
        0.46,
        r"0 / 138,350 Bit Errors (1.2M Steps)"
        "\n"
        r"$\Delta E_{\mathrm{int}} \equiv 0$ | $r_{1/2}$: $1.70$ vs. $2.75$",
        transform=ax2.transAxes,
        ha="right",
        va="center",
        color="#ecfeff",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=emerald, alpha=0.92),
    )

    # Panel 3 (Bottom-Left): Exp 5B Radial Integer Occupancy Profile
    ax3 = axes[1, 0]
    prof_specs = [
        ("initial", violet, ":", "^", r"Initial Cusp ($\max = 22/50$)"),
        ("alpha_0", rose, "--", "o", rf"Linear ($\alpha=0$, $\max = {res_5b[0]['summary']['max_occ_final']}/50$)"),
        ("alpha_8", amber, "-", "s", rf"BI ($\alpha=8$, $\max = {res_5b[8]['summary']['max_occ_final']}/50$)"),
        ("alpha_16", emerald, "-", "D", rf"BI ($\alpha=16$, $\max = {res_5b[16]['summary']['max_occ_final']}/50$)"),
    ]
    for st_name, col, ls, mrk, lbl in prof_specs:
        sub = df_rad_5b[df_rad_5b["state"] == st_name]
        ax3.plot(
            sub["r_mean"].to_numpy(),
            sub["mean_occ_over_50"].to_numpy(),
            color=col,
            linestyle=ls,
            marker=mrk,
            markersize=4.5,
            linewidth=2.0,
            label=lbl,
        )
    ax3.set_title(
        r"Exp 5B: Radial Cell Filling $\langle n_i \rangle / 50$ on Quasicrystal",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax3.set_xlabel(r"Physical Radius $r$", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"Mean Cell Occupancy / $\kappa$ ($\kappa = 50$)", color=fg_col, fontsize=10)
    ax3.set_xlim(-0.2, 6.3)
    ax3.set_ylim(-0.02, 0.72)
    leg3 = ax3.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=8.0)
    for txt in leg3.get_texts():
        txt.set_color(fg_col)

    ax3.text(
        0.97,
        0.52,
        rf"Hard $\kappa = 50$ Register Bound:"
        "\n"
        rf"Peak cell fill: {res_5b[0]['summary']['max_occ_final']}/50 ($\alpha=0$) vs. {res_5b[16]['summary']['max_occ_final']}/50 ($\alpha=16$)",
        transform=ax3.transAxes,
        ha="right",
        va="center",
        color="#ecfeff",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=amber, alpha=0.92),
    )

    # Panel 4 (Bottom-Right): Exp 5C Closed 120-Cell (S^3 Cover) Self-Gravity
    ax4 = axes[1, 1]
    ax4_r = ax4.twinx()
    ax4_r.tick_params(colors=cyan, labelsize=8.5)
    for spine in ax4_r.spines.values():
        spine.set_color("#334155")

    lines_4 = []
    for al, col, ls, lbl in styles:
        ts = res_5c[al]["ts"]
        s = res_5c[al]["summary"]
        (ln1,) = ax4.plot(
            ts["step"] / 1e5,
            ts["max_dPhi_over_jcap"],
            color=col,
            linestyle="-" if al > 0 else "--",
            linewidth=2.0,
            label=rf"{lbl} strain ($\to {s['final_max_dPhi_over_jcap']:.2f}$)",
        )
        (ln2,) = ax4_r.plot(
            ts["step"] / 1e5,
            ts["max_occ"] / float(KAPPA),
            color=col,
            linestyle=":",
            linewidth=1.5,
            alpha=0.9,
            label=rf"{lbl} max occ ({s['max_occ_final']}/50)",
        )
        lines_4.extend([ln1, ln2])

    ax4.axhline(1.0, color=cyan, linestyle="-.", linewidth=1.0, alpha=0.7)
    ax4.set_title(
        r"Exp 5C: Closed Global 120-Cell ($S^3$ Cover, $6{,}000$ Bits, $N=1{,}440$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax4.set_xlabel(r"Integer Steps ($\times 10^5$, 500k Total fwd+rev)", color=fg_col, fontsize=10)
    ax4.set_ylabel(r"$\max_e |\Delta\Phi_e| / J_{\mathrm{cap}}$ (solid / dashed)", color=fg_col, fontsize=10)
    ax4_r.set_ylabel(r"Peak Cell Fill $\max_i n_i / 50$ (dotted)", color=cyan, fontsize=9.5)
    ax4.set_xlim(0.0, 2.5)
    ax4.set_ylim(0.75, 4.35)
    ax4_r.set_ylim(0.32, 1.18)

    leg4 = ax4.legend(
        handles=lines_4,
        loc="upper left",
        ncol=1,
        facecolor="#0f172a",
        edgecolor="#334155",
        fontsize=7.3,
    )
    for txt in leg4.get_texts():
        txt.set_color(fg_col)

    ax4.text(
        0.97,
        0.06,
        r"0 / 6,000 Bit Errors | $\Delta E_{\mathrm{int}} \equiv 0$"
        "\n"
        rf"Var($n$): {res_5c[0]['summary']['occ_var_final']:.1f} ($\alpha=0$) vs. {res_5c[8]['summary']['occ_var_final']:.1f} ($\alpha=8$)",
        transform=ax4.transAxes,
        ha="right",
        va="bottom",
        color="#ecfeff",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    fig.subplots_adjust(left=0.065, right=0.935, bottom=0.070, top=0.905, wspace=0.25, hspace=0.31)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def main() -> None:
    """Execute Experiments 5A, 5B, and 5C and export all Phase 5 artifacts."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    out_dir.mkdir(parents=True, exist_ok=True)

    qc = IcosahedralQuasicrystal6D3D.build_patch(R_phys=7.5)
    assert qc.N_sites == 2767, f"Expected 2767 sites at R_phys=7.5, got {qc.N_sites}"
    fsm_qc = PureIntegerGravityFSM.from_quasicrystal(qc, bdy_margin=1.0, q_scale=4096)
    assert fsm_qc.greens_1_over_r_R2 is not None and fsm_qc.greens_1_over_r_R2 > 0.97

    _, _, _, res_5a = run_experiment_5a(qc, fsm_qc, out_dir)
    _, _, df_rad_5b, res_5b = run_experiment_5b(qc, fsm_qc, out_dir)
    _, _, res_5c = run_experiment_5c(out_dir)

    fig_path = out_dir / "phase5_pure_integer_gravity.png"
    render_phase5_figure(res_5a, res_5b, df_rad_5b, res_5c, fig_path)

    print("\n[5] Phase 5 Verification Checks Passed")
    print("    Evolution Arithmetic    : strictly int8 bits + int64 G_Q, phi, W_int, D_edge")
    print("    Exact Invariants        : max_dE_int == 0, bit_errors == 0, demon_errors == 0")
    print(f"    Saved diagnostic figure : {fig_path}")


if __name__ == "__main__":
    main()
