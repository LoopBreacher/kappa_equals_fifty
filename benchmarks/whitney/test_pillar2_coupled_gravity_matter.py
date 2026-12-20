r"""Pillar 2 Benchmark: Live Semiclassical BI Gravity, Hybrid-Whitney Matter & ADM Kerr Clocks.

Executes headless verification experiments P2-1 through P2-4 for the Hybrid-Whitney suite:
  - P2-1: Cell-wise rotationally invariant Born-Infeld Newton-PCG audit & v1 vs. v2 isotropy.
  - P2-2: Exact variational gradients, 40+40 Strang-Midpoint reversibility, live self-dug
          causal well, Zitterbewegung redshift, and live Shapiro photon delay.
  - P2-3: Spontaneous retarded two-packet attraction & Born-Infeld field saturation.
  - P2-4: Live 3D ADM shift-vector Kerr equatorial clocks (fixing Phase 13A's inverted spin sign).

Audits AST zero-FFT compliance and CSV finiteness, exports 3 CSVs, and renders
``outputs/whitney/pillar2_coupled_gravity_matter.png``.
"""

from __future__ import annotations

import ast
import csv
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.coupled_semiclassical_akn import (  # noqa: E402
    ADMKerrClockEngine,
    BornInfeldWhitneyGravitySolver,
    CoupledSemiclassicalAKNEngine,
    extract_cell_geometry,
)
from engines.whitney_hodge_akn import PrunedWhitneyAKNComplex  # noqa: E402


def _assert_zero_fft(py_paths: list[Path]) -> int:
    """Parse Python ASTs and fail if any numpy.fft or scipy.fft import appears."""
    violations: list[str] = []
    for path in py_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "fft" in alias.name.lower():
                        violations.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                if "fft" in mod or any("fft" in a.name.lower() for a in node.names):
                    violations.append(f"{path.name}: from {node.module} import ...")
    assert not violations, f"Zero-FFT violation(s): {violations}"
    return len(py_paths)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    """Write CSV and assert every numeric entry is finite."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            for key in fieldnames:
                val = row[key]
                if isinstance(val, (int, float, np.floating, np.integer)):
                    fval = float(val)
                    if np.isnan(fval) or np.isinf(fval):
                        raise AssertionError(f"Non-finite CSV value in {path.name}[{key}]: {val}")
            writer.writerow(row)


def _measure_zitterbewegung_omega(p_odd: np.ndarray, dt: float, idx_start: int = 50) -> tuple[float, int]:
    """Measure dominant angular frequency of internal Zitterbewegung P_odd(t) (zero FFT)."""
    idx_end = len(p_odd) - 3
    pks = [i for i in range(idx_start, idx_end) if p_odd[i] > p_odd[i - 1] and p_odd[i] > p_odd[i + 1]]
    if len(pks) < 2:
        raise RuntimeError(f"Insufficient Zitterbewegung peaks ({len(pks)}) to extract omega_Z.")
    t_pks: list[float] = []
    for i in pks:
        y0, y1, y2 = float(p_odd[i - 1]), float(p_odd[i]), float(p_odd[i + 1])
        denom = y0 - 2.0 * y1 + y2
        shift = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) if abs(denom) > 1e-15 else 0.0
        t_pks.append((i + shift) * dt)
    period = float(np.mean(np.diff(t_pks)))
    return float(2.0 * np.pi / period), len(t_pks)


def _crossing_time(t_arr: np.ndarray, x_arr: np.ndarray, x_target: float) -> float:
    """Linearly interpolate first forward crossing time x(t) >= x_target."""
    hits = np.flatnonzero(x_arr >= x_target)
    if len(hits) == 0:
        raise RuntimeError(f"Centroid never reached x_target={x_target} (max={float(np.max(x_arr)):.4f}).")
    idx = int(hits[0])
    if idx == 0:
        return float(t_arr[0])
    x0, x1 = float(x_arr[idx - 1]), float(x_arr[idx])
    t0, t1 = float(t_arr[idx - 1]), float(t_arr[idx])
    frac = (x_target - x0) / max(x1 - x0, 1e-15)
    return t0 + frac * (t1 - t0)


def _render_figure(
    out_png: Path,
    p21_rows: list[dict[str, object]],
    p22a_stats: dict[str, float],
    p22b_rows: list[dict[str, object]],
    p22b_traces: dict[float, dict[str, np.ndarray]],
    shapiro_stats: dict[str, float],
    p23_series: list[dict[str, object]],
    p23_stats: dict[str, float],
    p24_rows: list[dict[str, object]],
    c0_adm: float,
    t_grid: np.ndarray,
) -> None:
    """Render publication-grade 4-panel dark-theme Pillar 2 figure."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#0b1120",
            "axes.facecolor": "#0f172a",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "text.color": "#f8fafc",
            "grid.color": "#1e293b",
            "font.size": 9.2,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.8), dpi=180)
    fig.patch.set_facecolor("#0b1120")

    c_cyan = "#22d3ee"
    c_amber = "#f59e0b"
    c_emerald = "#34d399"
    c_crimson = "#f43f5e"
    c_violet = "#a78bfa"
    c_slate = "#cbd5e1"

    # ------------------------------------------------------------------
    # Panel 1: Exp P2-1 Cell-Wise Whitney Born-Infeld Saturation & Isotropy
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ax.set_facecolor("#0f172a")
    masses = np.array([float(r["M"]) for r in p21_rows])
    g_v2 = np.array([float(r["max_g_v2"]) for r in p21_rows])
    g_v1 = np.array([float(r["max_g_v1_cell"]) for r in p21_rows])
    g_lin = np.array([float(r["max_g_linear"]) for r in p21_rows])
    phi0 = np.array([float(r["neg_phi0_v2"]) for r in p21_rows])
    max_res = max(float(r["rel_res_v2"]) for r in p21_rows)

    ax.axhline(1.0, color="#64748b", linestyle=":", linewidth=1.4, label=r"3D Euclidean Gradient Cap $g_{\max} = 1.0$")
    ax.plot(masses, g_lin, color=c_cyan, linestyle="--", marker="^", markersize=5.4, linewidth=1.8, label=f"Linear Whitney Poisson (peak {g_lin[-1]:.2f} at M=50)")
    ax.plot(masses, g_v1, color=c_amber, linestyle="-.", marker="s", markersize=5.2, linewidth=1.8, label=f"v1 Edge-Wise BI (3D cell norm {g_v1[-1]:.3f} > 1)")
    ax.plot(masses, g_v2, color=c_emerald, linestyle="-", marker="o", markersize=6.0, linewidth=2.4, label=f"v2 Cell-Wise Whitney BI (cap {g_v2[-1]:.4f} < 1)")

    ax.annotate(
        f"Linear -> {g_lin[-1]:.2f} (M=50)",
        xy=(10.8, 1.48),
        xytext=(16.5, 1.43),
        color=c_cyan,
        fontsize=7.8,
        arrowprops=dict(arrowstyle="->", color=c_cyan, lw=1.2),
    )

    ax.set_title("Exp P2-1: Cell-Wise Whitney Born-Infeld Saturation & Isotropy (R = 6.5)", fontweight="bold", pad=10)
    ax.set_xlabel(r"Central Point Mass $M$ ($\kappa_G = 1.0$, $g_{\max} = 1.0$)")
    ax.set_ylabel(r"Peak Cell Field Strength $\max_c \|\nabla\Phi\|_c / g_{\max}$")
    ax.set_xlim(-1.0, 52.0)
    ax.set_ylim(0.0, 1.62)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.90, facecolor="#0b1120", edgecolor="#334155")

    r50 = p21_rows[-1]
    badge1 = (
        f"Newton-PCG Exactness & Isotropy:\n"
        f"  Max rel res (all M): {max_res:.2e} (< 1e-12)\n"
        f"  Well -Phi(0): {phi0[0]:.3f} -> {phi0[-1]:.3f} (monotone)\n"
        f"  Shell CV [0.95,1.45]: v2={r50['cv_core_v2_pct']:.2f}% vs v1={r50['cv_core_v1_pct']:.2f}%\n"
        f"  Shell CV [1.45,1.85]: v2={r50['cv_out_v2_pct']:.2f}% vs v1={r50['cv_out_v1_pct']:.2f}%"
    )
    ax.text(
        0.978,
        0.04,
        badge1,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.9,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # ------------------------------------------------------------------
    # Panel 2: Exp P2-2 Self-Digging Causal Well, Redshift & Shapiro Delay
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ax.set_facecolor("#0f172a")
    kG_vals = np.array([float(r["kappa_G"]) for r in p22b_rows])
    u_pkt = np.array([float(r["u_psi_mean"]) for r in p22b_rows])
    om_ratio = np.array([float(r["omega_ratio"]) for r in p22b_rows])
    u_mins = np.array([float(r["u_min_deepest"]) for r in p22b_rows])

    ax.plot(kG_vals, u_pkt, color=c_cyan, linestyle="--", marker="^", markersize=5.8, linewidth=2.0, label=r"Self-Dug Packet Lapse $\langle u(\Phi)\rangle_\Psi$")
    ax.plot(kG_vals, om_ratio, color=c_emerald, linestyle="-", marker="o", markersize=6.4, linewidth=2.4, label=r"Measured Zitterbewegung Clock $\omega_Z(\kappa_G)/\omega_Z(0)$")

    ax.set_title("Exp P2-2: Self-Digging Well, Zitterbewegung Redshift & Shapiro Delay", fontweight="bold", pad=10)
    ax.set_xlabel(r"Gravitational Back-Reaction Coupling $\kappa_G$ (flat initial $\Phi=\Pi=0$)")
    ax.set_ylabel(r"Relative Clock Rate & Self-Generated Lapse")
    ax.set_xlim(-0.06, 1.50)
    ax.set_ylim(0.68, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.1, framealpha=0.90, facecolor="#0b1120", edgecolor="#334155")

    badge2 = (
        f"2-2A Exact 40+40 Coupling & 2-2B Optics:\n"
        f"  |dN|={p22a_stats['max_dN']:.1e} | |d2B|={p22a_stats['max_divB']:.1e} | Gauss={p22a_stats['max_gauss']:.1e}\n"
        f"  |dH/H0|={p22a_stats['max_dH_rel']:.1e} | rev_err={p22a_stats['rev_err']:.1e}\n"
        f"  Redshift (kG=1.4): om={om_ratio[-1]:.4f} vs <u>={u_pkt[-1]:.4f}\n"
        f"  Live Shapiro (kG=1.4 vs 0): dt=+{shapiro_stats['dt_cross']:.3f}s\n"
        f"  EM Lag at t=4.0: dx={shapiro_stats['dx_t4']:.4f} (no hardcoded metric)"
    )
    ax.text(
        0.978,
        0.84,
        badge2,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.4,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # Clean lower-left inset showing causal self-digging lapse u_min(t)
    ax_in2 = ax.inset_axes([0.10, 0.09, 0.44, 0.35], facecolor="#0b1120")
    for kG, col, ls in ((0.0, c_slate, ":"), (0.4, c_amber, "--"), (0.8, c_cyan, "-."), (1.4, c_emerald, "-")):
        ax_in2.plot(t_grid, p22b_traces[kG]["u_min_t"], color=col, linestyle=ls, linewidth=1.5, label=f"{kG:.1f}")
    ax_in2.set_title(r"Self-Dug Central Lapse $u_{\min}(t)$", fontsize=7.4, pad=3, color="#e2e8f0")
    ax_in2.set_xlabel(r"$t$", fontsize=7.0, labelpad=1)
    ax_in2.set_xlim(0.0, float(t_grid[-1]))
    ax_in2.set_ylim(0.42, 1.04)
    ax_in2.tick_params(axis="both", labelsize=6.7)
    ax_in2.legend(loc="lower left", ncol=2, fontsize=6.2, framealpha=0.85, facecolor="#0b1120", edgecolor="#334155", title=r"$\kappa_G$", title_fontsize=6.2)
    ax_in2.grid(True, linestyle="--", alpha=0.3)

    # ------------------------------------------------------------------
    # Panel 3: Exp P2-3 Spontaneous Retarded Two-Packet Attraction
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ax.set_facecolor("#0f172a")
    ts3 = np.array([float(r["t"]) for r in p23_series])
    d_free = np.array([float(r["d_free"]) for r in p23_series])
    d_lin = np.array([float(r["d_lin"]) for r in p23_series])
    d_bi = np.array([float(r["d_bi"]) for r in p23_series])
    phi_mid_bi = np.array([float(r["phi_mid_bi"]) for r in p23_series])

    ax.plot(ts3, d_free, color=c_slate, linestyle="--", linewidth=2.0, label=r"Free Control ($\kappa_G = 0.0$)")
    ax.plot(ts3, d_lin, color=c_amber, linestyle="-.", linewidth=2.1, label=f"Retarded Linear Gravity (max_g={p23_stats['max_g_lin']:.3f})")
    ax.plot(ts3, d_bi, color=c_emerald, linestyle="-", linewidth=2.4, label=f"Retarded BI Gravity g_max=0.35 (max_g={p23_stats['max_g_bi']:.3f})")
    ax.axvline(6.0, color="#475569", linestyle=":", linewidth=1.2)

    ax.set_title("Exp P2-3: Spontaneous Retarded Two-Packet Attraction (Flat Start)", fontweight="bold", pad=10)
    ax.set_xlabel(r"Evolution Time $t$ ($\Phi(0)=0, \Pi(0)=0$, $x_{\pm} = \pm 2.2$)")
    ax.set_ylabel(r"Centroid Separation $d(t) = \langle x\rangle_R - \langle x\rangle_L$")
    ax.set_xlim(0.0, 8.05)
    ax.set_ylim(4.12, 5.42)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.1, framealpha=0.90, facecolor="#0b1120", edgecolor="#334155")

    badge3 = (
        f"Causal Retardation & BI Cap (R=5.5):\n"
        f"  Midpoint causal arrival |Phi|>=0.01: t={p23_stats['t_turn']:.2f}s\n"
        f"  Delta d(t=6.0): Lin={p23_stats['dd6_lin']:+.4f} | BI={p23_stats['dd6_bi']:+.4f}\n"
        f"  BI Cap: max_g={p23_stats['max_g_bi']:.4f} < 0.35 < Lin({p23_stats['max_g_lin']:.4f})\n"
        f"  (Wall-tail reflection turns d(t) above t~6.4)"
    )
    ax.text(
        0.022,
        0.036,
        badge3,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.8,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # Lower-right inset showing causal arrival of midpoint Phi(0, t)
    ax_in3 = ax.inset_axes([0.59, 0.085, 0.38, 0.30], facecolor="#0b1120")
    ax_in3.plot(ts3, phi_mid_bi, color=c_cyan, linewidth=1.8)
    ax_in3.axvline(p23_stats["t_turn"], color=c_amber, linestyle=":", linewidth=1.2)
    ax_in3.set_title(r"Midpoint Potential $\Phi(0,t)$", fontsize=7.3, pad=3, color="#e2e8f0")
    ax_in3.set_xlabel(r"$t$", fontsize=6.9, labelpad=1)
    ax_in3.set_xlim(0.0, 6.4)
    ax_in3.tick_params(axis="both", labelsize=6.6)
    ax_in3.grid(True, linestyle="--", alpha=0.3)

    # ------------------------------------------------------------------
    # Panel 4: Exp P2-4 ADM Shift-Vector Kerr Equatorial Clocks
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.set_facecolor("#0f172a")

    vg = np.linspace(-0.24, 0.72, 200)
    for r_k, col_gr, lbl_gr in ((3.0, c_cyan, "Exact Kerr GR (r=3.0M)"), (2.2, c_emerald, "Exact Kerr GR (r=2.2M Ergosphere)")):
        alp_k, vf_k = ADMKerrClockEngine.kerr_equatorial_params(r_k, 0.99)
        gr_curve = np.sqrt(np.maximum(alp_k ** 2 - (vg - vf_k) ** 2, 0.0))
        ax.plot(vg, gr_curve, color=col_gr, linestyle="-", linewidth=2.0, alpha=0.88, label=lbl_gr)
        sub = [r for r in p24_rows if abs(float(r["r_kerr"]) - r_k) < 1e-9]
        vx = [float(r["v_obs"]) for r in sub]
        rm = [float(r["rate_adm"]) for r in sub]
        ax.scatter(vx, rm, color=col_gr, edgecolor="#0b1120", s=58, zorder=5, label=f"Live 3D ADM Clock (r={r_k:.1f}M)")
        if abs(r_k - 3.0) < 1e-9:
            v1_curve = np.sqrt(np.maximum(1.0 - 2.0 / r_k - vf_k ** 2 - vg ** 2, 0.0))
            ax.plot(vg, v1_curve, color=c_crimson, linestyle=":", linewidth=1.8, label="v1 Phase 13A Additive Scalar (r=3M, inverted)")
        ax.axvline(vf_k, color=col_gr, linestyle="--", linewidth=1.0, alpha=0.45)

    ax.set_title("Exp P2-4: Live 3D ADM Shift-Vector Kerr Clocks vs. Exact GR (a = 0.99M)", fontweight="bold", pad=10)
    ax.set_xlabel(r"Equatorial Observer Velocity $v_{\mathrm{obs}}$ ($v_{\mathrm{flow}} = 0.2024$ at $3M$, $0.3474$ at $2.2M$)")
    ax.set_ylabel(r"Proper Clock Rate $d\tau / dt$")
    ax.set_xlim(-0.24, 0.72)
    ax.set_ylim(-0.02, 0.74)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=6.6, framealpha=0.90, facecolor="#0b1120", edgecolor="#334155")

    r3_s = next(r for r in p24_rows if abs(float(r["r_kerr"]) - 3.0) < 1e-9 and r["observer"] == "Static")
    r3_z = next(r for r in p24_rows if abs(float(r["r_kerr"]) - 3.0) < 1e-9 and r["observer"] == "ZAMO")
    r3_p = next(r for r in p24_rows if abs(float(r["r_kerr"]) - 3.0) < 1e-9 and r["observer"] == "Prograde")
    r3_r = next(r for r in p24_rows if abs(float(r["r_kerr"]) - 3.0) < 1e-9 and "Retro" in str(r["observer"]))
    r2_s = next(r for r in p24_rows if abs(float(r["r_kerr"]) - 2.2) < 1e-9 and r["observer"] == "Static")
    r2_z = next(r for r in p24_rows if abs(float(r["r_kerr"]) - 2.2) < 1e-9 and r["observer"] == "ZAMO")
    badge4 = (
        f"Spin Sign Fixed (Flat c0={c0_adm:.4f}):\n"
        f"  r=3.0M: ZAMO({r3_z['rate_adm']:.4f}, err {r3_z['rel_err_pct']:.1f}%) > Stat({r3_s['rate_adm']:.4f}) > Retro({r3_r['rate_adm']:.4f})\n"
        f"          Prograde={r3_p['rate_adm']:.4f} vs GR={r3_p['rate_gr']:.4f} (err {r3_p['rel_err_pct']:.1f}%)\n"
        f"  r=2.2M: ZAMO={r2_z['rate_adm']:.4f} ({r2_z['rate_adm']/r2_s['rate_adm']:.2f}x Stat) | v1_13A=0.000"
    )
    ax.text(
        0.022,
        0.036,
        badge4,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.6,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    fig.suptitle(
        "Pillar 2 Audit: Cell-Wise Whitney Born-Infeld Gravity, Live Semiclassical Back-Reaction & 3D ADM Kerr Clocks",
        fontsize=12.1,
        fontweight="bold",
        y=0.965,
    )
    fig.subplots_adjust(left=0.065, right=0.968, top=0.895, bottom=0.065, hspace=0.30, wspace=0.22)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def run_benchmark() -> None:
    t0 = time.perf_counter()
    print("=" * 84)
    print("PILLAR 2 BENCHMARK: COUPLED SEMICLASSICAL BI GRAVITY, MATTER & ADM KERR CLOCKS")
    print("=" * 84)

    out_dir = _REPO_ROOT / "outputs" / "whitney"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # [0] Zero-FFT AST Audit
    # ------------------------------------------------------------------
    n_files = _assert_zero_fft(
        [
            _REPO_ROOT / "engines" / "coupled_semiclassical_akn.py",
            _REPO_ROOT / "benchmarks" / "whitney" / "test_pillar2_coupled_gravity_matter.py",
        ]
    )
    print(f"[0] Zero-FFT AST audit clean ({n_files} files)")

    # ------------------------------------------------------------------
    # [1] Exp P2-1: Cell-Wise Whitney Born-Infeld Gravity (R=6.5, N3=1,260)
    # ------------------------------------------------------------------
    print("\n[1] Exp P2-1: Cell-Wise Whitney Born-Infeld Newton-PCG Audit (R = 6.5)")
    cx65 = PrunedWhitneyAKNComplex(R_phys=6.5)
    gm65 = extract_cell_geometry(cx65)
    assert cx65.N3 == 1260 and gm65.face_components == 1
    bi_solver = BornInfeldWhitneyGravitySolver(cx65, gm65)

    r0_65 = np.linalg.norm(cx65.pos0, axis=1)
    v_ctr = int(np.argmin(r0_65))
    rho_unit = np.zeros(cx65.N0, dtype=np.float64)
    rho_unit[v_ctr] = 1.0
    lin_unit = bi_solver.solve_static_linear(rho_unit, kappa_G=1.0)

    rc65 = np.linalg.norm(cx65.cell_ctr - cx65.pos0[v_ctr], axis=1)
    sh_core = (rc65 >= 0.95) & (rc65 <= 1.45)
    sh_out = (rc65 >= 1.45) & (rc65 <= 1.85)

    p21_rows: list[dict[str, object]] = []
    masses = (0.5, 2.0, 5.0, 12.0, 25.0, 50.0)
    for m_src in masses:
        sol_v2 = bi_solver.solve_static_bi(m_src * rho_unit, g_max=1.0, kappa_G=1.0)
        sol_v1 = bi_solver.solve_static_edge_bi_v1(m_src * rho_unit, g_max=1.0, kappa_G=1.0)
        assert float(sol_v2["rel_res"]) < 1e-12
        assert float(sol_v2["max_g"]) < 1.0
        g_lin_max = float(m_src * lin_unit["max_g"])

        g_c2 = sol_v2["g_cell"]
        g_c1 = sol_v1["g_cell"]
        cv_c2 = 100.0 * float(np.std(g_c2[sh_core]) / np.mean(g_c2[sh_core]))
        cv_c1 = 100.0 * float(np.std(g_c1[sh_core]) / np.mean(g_c1[sh_core]))
        cv_o2 = 100.0 * float(np.std(g_c2[sh_out]) / np.mean(g_c2[sh_out]))
        cv_o1 = 100.0 * float(np.std(g_c1[sh_out]) / np.mean(g_c1[sh_out]))

        row = {
            "M": float(m_src),
            "n_newton_v2": int(sol_v2["n_iter"]),
            "rel_res_v2": float(sol_v2["rel_res"]),
            "neg_phi0_v2": float(-sol_v2["phi"][v_ctr]),
            "max_g_v2": float(sol_v2["max_g"]),
            "max_g_linear": g_lin_max,
            "max_g_v1_cell": float(sol_v1["max_g_cell"]),
            "cv_core_v2_pct": cv_c2,
            "cv_core_v1_pct": cv_c1,
            "cv_out_v2_pct": cv_o2,
            "cv_out_v1_pct": cv_o1,
        }
        p21_rows.append(row)
        print(
            f"    M={m_src:4.1f} | it={row['n_newton_v2']} res={row['rel_res_v2']:.2e} "
            f"| -Phi(0)={row['neg_phi0_v2']:.5f} | max_g: v2={row['max_g_v2']:.5f} < 1, "
            f"v1={row['max_g_v1_cell']:.5f}, Lin={row['max_g_linear']:.2f}"
        )

    assert all(p21_rows[i]["neg_phi0_v2"] < p21_rows[i + 1]["neg_phi0_v2"] for i in range(len(masses) - 1))
    assert all(p21_rows[i]["max_g_v2"] < p21_rows[i + 1]["max_g_v2"] for i in range(len(masses) - 1))
    assert p21_rows[-1]["max_g_linear"] > 5.0
    assert p21_rows[-1]["max_g_v1_cell"] > 1.0
    assert p21_rows[-1]["cv_core_v2_pct"] < p21_rows[-1]["cv_core_v1_pct"]
    assert p21_rows[-1]["cv_out_v2_pct"] < p21_rows[-1]["cv_out_v1_pct"]
    print(
        f"    Directional Isotropy (M=50): core CV v2={p21_rows[-1]['cv_core_v2_pct']:.2f}% < v1={p21_rows[-1]['cv_core_v1_pct']:.2f}%, "
        f"outer CV v2={p21_rows[-1]['cv_out_v2_pct']:.2f}% < v1={p21_rows[-1]['cv_out_v1_pct']:.2f}%"
    )

    # ------------------------------------------------------------------
    # [2] Exp P2-2A: Variational Gradients, Hermiticity & 40+40 Reversibility
    # ------------------------------------------------------------------
    print("\n[2] Exp P2-2A: Exact Variational Algebra & 40+40 Coupled Reversibility (R = 5.5, N_tot = 6,649)")
    cx55 = PrunedWhitneyAKNComplex(R_phys=5.5)
    gm55 = extract_cell_geometry(cx55)
    assert (cx55.N0, cx55.N1, cx55.N2, cx55.N3) == (955, 2604, 2370, 720)
    eng = CoupledSemiclassicalAKNEngine(cx55, gm55)

    rng = np.random.default_rng(22)
    phi_t = -0.15 * np.exp(-0.2 * np.sum(cx55.pos0 ** 2, axis=1))
    phi_t[~cx55.int_v] = 0.0
    u_t = eng.cell_lapse(phi_t)
    Hm_sp = eng.build_HM_sparse(u_t, 1.1)
    hm_diff = (Hm_sp - Hm_sp.conj().T)
    hm_diff.eliminate_zeros()
    herm_err = float(np.max(np.abs(hm_diff.data))) if hm_diff.nnz else 0.0
    assert herm_err < 1e-14

    psi_t = rng.normal(size=cx55.N_tot) + 1j * rng.normal(size=cx55.N_tot)
    psi_t /= np.sqrt(eng.fermion_norm(psi_t))
    E_t = rng.normal(size=cx55.N1) * 0.1
    B_t = cx55.d1 @ (rng.normal(size=cx55.N1) * 0.1)

    m0u, m1u, m2u, m3u = eng.build_Mu_blocks(u_t)
    hkd_op = float(np.real(np.vdot(psi_t, eng.apply_HM_blocks(m0u, m1u, m2u, m3u, 1.1, psi_t))))
    e_kd = eng.cell_energies_kd(psi_t, 1.1)
    e_em = eng.cell_energies_em(E_t, B_t)
    hkd_id_err = abs(hkd_op - float(np.sum(u_t * e_kd)))
    assert hkd_id_err < 1e-14

    g_kd = np.bincount(gm55.cell_vn.ravel(), weights=np.repeat(0.125 * u_t * e_kd, 8), minlength=cx55.N0)
    g_em = np.bincount(gm55.cell_vn.ravel(), weights=np.repeat(0.125 * u_t * e_em, 8), minlength=cx55.N0)
    _, g_bi, _ = eng.grad_U_bi(phi_t, 1.0, 1.0)
    eps = 1e-6
    fd_err_kd = fd_err_em = fd_err_bi = 0.0
    for vid in np.flatnonzero(cx55.int_v)[:8]:
        pp = phi_t.copy()
        pp[vid] += eps
        pm = phi_t.copy()
        pm[vid] -= eps
        up, um = eng.cell_lapse(pp), eng.cell_lapse(pm)
        m0p, m1p, m2p, m3p = eng.build_Mu_blocks(up)
        m0m, m1m, m2m, m3m = eng.build_Mu_blocks(um)
        f_kd = (
            float(np.real(np.vdot(psi_t, eng.apply_HM_blocks(m0p, m1p, m2p, m3p, 1.1, psi_t))))
            - float(np.real(np.vdot(psi_t, eng.apply_HM_blocks(m0m, m1m, m2m, m3m, 1.1, psi_t))))
        ) / (2.0 * eps)
        f_em = (float(np.sum(up * e_em)) - float(np.sum(um * e_em))) / (2.0 * eps)
        Up, _, _ = eng.grad_U_bi(pp, 1.0, 1.0)
        Um, _, _ = eng.grad_U_bi(pm, 1.0, 1.0)
        f_bi = (Up - Um) / (2.0 * eps)
        fd_err_kd = max(fd_err_kd, abs(float(g_kd[vid]) - f_kd))
        fd_err_em = max(fd_err_em, abs(float(g_em[vid]) - f_em))
        fd_err_bi = max(fd_err_bi, abs(float(g_bi[vid]) - f_bi))
    assert max(fd_err_kd, fd_err_em, fd_err_bi) < 1e-8

    # 40+40 reversible Strang-Midpoint step audit (no sponge)
    dt = 0.04
    psi_r0 = eng.make_even_packet(np.zeros(3), sigma=1.1, n_occ=1.0)
    E_r0, B_r0 = eng.make_em_probe(np.array([-2.0, 0.0, 0.0]), k_x=1.4, sigma=0.9, amp=0.05)
    phi_r0 = np.zeros(cx55.N0, dtype=np.float64)
    pi_r0 = np.zeros(cx55.N0, dtype=np.float64)

    phi_r, pi_r, psi_r, E_r, B_r = phi_r0.copy(), pi_r0.copy(), psi_r0.copy(), E_r0.copy(), B_r0.copy()
    H0, _, _, _ = eng.total_energy(phi_r0, pi_r0, psi_r0, E_r0, B_r0, 1.1, 0.8, 0.65)
    g0_vec = cx55.d0T @ (cx55.M1 @ E_r0)
    max_dN = max_dH_rel = max_divB = max_gauss = 0.0
    gm_its: list[int] = []

    for _ in range(40):
        phi_r, pi_r, psi_r, E_r, B_r, _, nit = eng.strang_step(phi_r, pi_r, psi_r, E_r, B_r, 1.1, +dt, 0.8, 0.65)
        gm_its.append(nit)
        H_cur, _, _, _ = eng.total_energy(phi_r, pi_r, psi_r, E_r, B_r, 1.1, 0.8, 0.65)
        max_dH_rel = max(max_dH_rel, abs(H_cur - H0) / abs(H0))
        max_dN = max(max_dN, abs(eng.fermion_norm(psi_r) - 1.0))
        max_divB = max(max_divB, float(np.max(np.abs(cx55.d2 @ B_r))))
        max_gauss = max(max_gauss, float(np.max(np.abs(cx55.d0T @ (cx55.M1 @ E_r) - g0_vec))))

    for _ in range(40):
        phi_r, pi_r, psi_r, E_r, B_r, _, nit = eng.strang_step(phi_r, pi_r, psi_r, E_r, B_r, 1.1, -dt, 0.8, 0.65)
        gm_its.append(nit)

    rev_err = float(
        max(
            np.max(np.abs(phi_r - phi_r0)),
            np.max(np.abs(pi_r - pi_r0)),
            np.max(np.abs(psi_r - psi_r0)),
            np.max(np.abs(E_r - E_r0)),
            np.max(np.abs(B_r - B_r0)),
        )
    )
    assert max_dN < 1e-12 and max_gauss < 1e-13 and max_divB < 1e-15 and max_dH_rel < 1e-3 and rev_err < 1e-10
    p22a_stats = {
        "herm_err": herm_err,
        "hkd_id_err": hkd_id_err,
        "fd_err_max": max(fd_err_kd, fd_err_em, fd_err_bi),
        "max_dN": max_dN,
        "max_divB": max_divB,
        "max_gauss": max_gauss,
        "max_dH_rel": max_dH_rel,
        "rev_err": rev_err,
        "avg_gmres_iters": float(np.mean(gm_its)),
    }
    print(
        f"    Herm={herm_err:.2e}, FD_max={p22a_stats['fd_err_max']:.2e}, dN={max_dN:.2e}, "
        f"divB={max_divB:.2e}, Gauss={max_gauss:.2e}, dH/H0={max_dH_rel:.2e}, rev={rev_err:.2e}"
    )

    # ------------------------------------------------------------------
    # [3] Exp P2-2B: Live Self-Digging Causal Well, Redshift & Shapiro Delay
    # ------------------------------------------------------------------
    print("\n[3] Exp P2-2B: Self-Digging Causal Well, Zitterbewegung Redshift & Live Shapiro Delay")
    n_2b = 250
    t_grid = np.arange(n_2b + 1, dtype=np.float64) * dt
    m_2b, sig_2b, n_occ_2b = 1.8, 1.45, 6.0
    psi_2b0 = eng.make_even_packet(np.zeros(3), sigma=sig_2b, n_occ=n_occ_2b)
    E_p0, B_p0 = eng.make_em_probe(np.array([-2.6, 0.0, 0.0]), k_x=1.6, sigma=0.85, amp=1e-3)
    odd_mask = eng.gam < 0.0

    p22b_rows: list[dict[str, object]] = []
    p22b_traces: dict[float, dict[str, np.ndarray]] = {}
    x_em_traces: dict[float, np.ndarray] = {}

    for kG in (0.0, 0.4, 0.8, 1.4):
        phi = np.zeros(cx55.N0, dtype=np.float64)
        pi = np.zeros(cx55.N0, dtype=np.float64)
        psi = psi_2b0.copy()
        has_probe = kG in (0.0, 1.4)
        E = E_p0.copy() if has_probe else np.zeros(cx55.N1, dtype=np.float64)
        B = B_p0.copy() if has_probe else np.zeros(cx55.N2, dtype=np.float64)

        p_odd_t = np.zeros(n_2b + 1, dtype=np.float64)
        u_psi_t = np.ones(n_2b + 1, dtype=np.float64)
        u_min_t = np.ones(n_2b + 1, dtype=np.float64)
        phi_min_t = np.zeros(n_2b + 1, dtype=np.float64)
        x_em_t = np.zeros(n_2b + 1, dtype=np.float64)
        max_g_seen = 0.0

        for n in range(1, n_2b + 1):
            phi, pi, psi, E, B, gpk, _ = eng.strang_step(
                phi, pi, psi, E, B, m_2b, dt, kG, 0.65, evolve_em=has_probe
            )
            max_g_seen = max(max_g_seen, gpk)
            dens = np.real(np.conj(psi) * (eng.M_flat @ psi))
            p_odd_t[n] = float(np.sum(dens[odd_mask])) / n_occ_2b
            u_c = eng.cell_lapse(phi)
            u_psi_t[n] = eng.apply_Mu_expectation(u_c, psi) / n_occ_2b
            ph_min = float(np.min(phi))
            phi_min_t[n] = ph_min
            u_min_t[n] = float(np.exp(ph_min))
            if has_probe:
                e_em_c = eng.cell_energies_em(E, B)
                x_em_t[n] = float(np.sum(cx55.cell_ctr[:, 0] * e_em_c) / np.sum(e_em_c))

        om_z, n_pks = _measure_zitterbewegung_omega(p_odd_t, dt, idx_start=50)
        p22b_traces[kG] = {
            "p_odd": p_odd_t,
            "u_psi": u_psi_t,
            "u_min_t": u_min_t,
            "phi_min_t": phi_min_t,
        }
        if has_probe:
            x_em_traces[kG] = x_em_t
        p22b_rows.append(
            {
                "kappa_G": float(kG),
                "phi_min_deepest": float(np.min(phi_min_t)),
                "u_min_deepest": float(np.min(u_min_t)),
                "u_psi_mean": float(np.mean(u_psi_t[50:])),
                "omega_z": om_z,
                "n_zitter_peaks": int(n_pks),
                "omega_ratio": 1.0,
                "max_g": max_g_seen,
            }
        )

    om_z0 = float(p22b_rows[0]["omega_z"])
    for row in p22b_rows:
        row["omega_ratio"] = float(row["omega_z"]) / om_z0
        print(
            f"    kG={row['kappa_G']:3.1f} | Phi_min={row['phi_min_deepest']:+.4f}, u_min={row['u_min_deepest']:.4f} "
            f"| <u>_Psi={row['u_psi_mean']:.4f} vs om/om0={row['omega_ratio']:.4f} (n_pks={row['n_zitter_peaks']})"
        )

    assert all(p22b_rows[i]["omega_ratio"] > p22b_rows[i + 1]["omega_ratio"] for i in range(len(p22b_rows) - 1))
    max_redshift_err = max(abs(float(r["omega_ratio"]) - float(r["u_psi_mean"])) for r in p22b_rows)
    assert max_redshift_err < 0.05

    t_cross_0 = _crossing_time(t_grid[:160], x_em_traces[0.0][:160], 0.25)
    t_cross_14 = _crossing_time(t_grid[:160], x_em_traces[1.4][:160], 0.25)
    dt_shapiro = t_cross_14 - t_cross_0
    dx_t4 = float(x_em_traces[0.0][100] - x_em_traces[1.4][100])
    assert dt_shapiro > 0.05 and dx_t4 > 0.05
    shapiro_stats = {
        "t_cross_flat": t_cross_0,
        "t_cross_grav": t_cross_14,
        "dt_cross": dt_shapiro,
        "dx_t4": dx_t4,
        "max_redshift_match_err": max_redshift_err,
    }
    print(f"    Live Shapiro (x=+0.25 crossing): t_flat={t_cross_0:.3f}s -> t_grav={t_cross_14:.3f}s (dt=+{dt_shapiro:.3f}s, dx_t4={dx_t4:.4f})")

    # ------------------------------------------------------------------
    # [4] Exp P2-3: Spontaneous Retarded Two-Packet Attraction (R=5.5)
    # ------------------------------------------------------------------
    print("\n[4] Exp P2-3: Spontaneous Retarded Two-Packet Attraction & BI Cap")
    psi_2p0 = eng.make_positive_packet(np.array([-2.2, 0.0, 0.0]), 1.0, 0.9, 6.0) + eng.make_positive_packet(
        np.array([2.2, 0.0, 0.0]), 1.0, 0.9, 6.0
    )
    x_all = eng.pos_all[:, 0]
    mR = x_all > 0.0
    mL = x_all < 0.0
    v_mid = int(np.argmin(np.linalg.norm(cx55.pos0, axis=1)))
    n_23 = 200

    p23_runs: dict[str, dict[str, np.ndarray | float]] = {}
    for lbl, kG, g_max in (("free", 0.0, np.inf), ("lin", 1.6, np.inf), ("bi", 1.6, 0.35)):
        phi = np.zeros(cx55.N0, dtype=np.float64)
        pi = np.zeros(cx55.N0, dtype=np.float64)
        psi = psi_2p0.copy()
        E0 = np.zeros(cx55.N1, dtype=np.float64)
        B0 = np.zeros(cx55.N2, dtype=np.float64)

        d_t = np.zeros(n_23 + 1, dtype=np.float64)
        phi_mid_t = np.zeros(n_23 + 1, dtype=np.float64)
        gmax_seen = 0.0
        for n in range(n_23 + 1):
            dens = np.maximum(np.real(np.conj(psi) * (eng.M_flat @ psi)), 0.0)
            d_t[n] = float(np.sum(x_all[mR] * dens[mR]) / np.sum(dens[mR]) - np.sum(x_all[mL] * dens[mL]) / np.sum(dens[mL]))
            phi_mid_t[n] = float(phi[v_mid])
            if n < n_23:
                phi, pi, psi, E0, B0, gpk, _ = eng.strang_step(phi, pi, psi, E0, B0, 1.0, dt, kG, g_max, evolve_em=False)
                gmax_seen = max(gmax_seen, gpk)
        p23_runs[lbl] = {"d": d_t, "phi_mid": phi_mid_t, "max_g": gmax_seen}

    idx6 = 150
    dd6_lin = float(p23_runs["lin"]["d"][idx6] - p23_runs["free"]["d"][idx6])
    dd6_bi = float(p23_runs["bi"]["d"][idx6] - p23_runs["free"]["d"][idx6])
    max_g_lin = float(p23_runs["lin"]["max_g"])
    max_g_bi = float(p23_runs["bi"]["max_g"])
    assert dd6_lin < -0.10 and dd6_bi < -0.10
    assert max_g_lin > 0.35 and max_g_bi < 0.35

    phi_m_bi = np.asarray(p23_runs["bi"]["phi_mid"], dtype=np.float64)
    hit_turn = np.flatnonzero(np.abs(phi_m_bi) >= 0.01)
    t_turn = float(hit_turn[0] * dt) if len(hit_turn) else 0.0
    assert t_turn > 0.2

    p23_series: list[dict[str, object]] = []
    for n in range(n_23 + 1):
        t_val = n * dt
        p23_series.append(
            {
                "t": t_val,
                "d_free": float(p23_runs["free"]["d"][n]),
                "d_lin": float(p23_runs["lin"]["d"][n]),
                "d_bi": float(p23_runs["bi"]["d"][n]),
                "delta_d_lin": float(p23_runs["lin"]["d"][n] - p23_runs["free"]["d"][n]),
                "delta_d_bi": float(p23_runs["bi"]["d"][n] - p23_runs["free"]["d"][n]),
                "phi_mid_lin": float(p23_runs["lin"]["phi_mid"][n]),
                "phi_mid_bi": float(p23_runs["bi"]["phi_mid"][n]),
            }
        )
    p23_stats = {
        "dd6_lin": dd6_lin,
        "dd6_bi": dd6_bi,
        "max_g_lin": max_g_lin,
        "max_g_bi": max_g_bi,
        "t_turn": t_turn,
    }
    print(
        f"    Causal turn-on |Phi(0,t)|>=0.01 at t={t_turn:.2f}s | Delta_d(t=6): Lin={dd6_lin:+.4f}, BI={dd6_bi:+.4f} "
        f"| max_g: Lin={max_g_lin:.4f} > 0.35 > BI={max_g_bi:.4f}"
    )

    # ------------------------------------------------------------------
    # [5] Exp P2-4: Live 3D ADM Shift-Vector Kerr Equatorial Clocks
    # ------------------------------------------------------------------
    print("\n[5] Exp P2-4: 3D ADM Shift-Vector Kerr Equatorial Light Clocks (R = 10.5)")
    cx105 = PrunedWhitneyAKNComplex(R_phys=10.5)
    gm105 = extract_cell_geometry(cx105)
    adm = ADMKerrClockEngine(cx105, gm105)
    cal = adm.calibrate_flat()
    c0_adm = float(cal["c0"])
    t_del_adm = float(cal["t_del"])
    assert abs(c0_adm - 1.0) < 0.03
    print(f"    Flat Cal: c0={c0_adm:.5f}, t_del={t_del_adm:.4f}, Ax skew={adm.skew_err:.2e}, Dx_lin={adm.dx_lin_err:.2e}")

    _, vf3 = adm.kerr_equatorial_params(3.0, 0.99)
    obs3 = {"Static": 0.0, "ZAMO": vf3, "Prograde": 2.0 * vf3, "Retrograde": -vf3}
    rows3 = adm.run_kerr_clocks(3.0, 0.99, 3.2, -1.0, obs3, 10.0, c0_adm, t_del_adm)

    _, vf2 = adm.kerr_equatorial_params(2.2, 0.99)
    obs2 = {"Static": 0.0, "ZAMO": vf2, "Prograde": 2.0 * vf2, "Retrograde(-0.2v)": -0.20 * vf2}
    rows2 = adm.run_kerr_clocks(2.2, 0.99, 2.4, -1.8, obs2, 16.5, c0_adm, t_del_adm)

    p24_rows = rows3 + rows2
    for r in p24_rows:
        print(
            f"    r={r['r_kerr']:.1f}M {str(r['observer']):13s} (v={r['v_obs']:+.4f}): "
            f"meas={r['rate_adm']:.4f} vs GR={r['rate_gr']:.4f} (err={r['rel_err_pct']:.2f}%) | v1_13A={r['rate_v1_phase13a']:.4f}"
        )

    r3_map = {r["observer"]: r for r in rows3}
    r2_map = {r["observer"]: r for r in rows2}
    assert r3_map["ZAMO"]["rate_adm"] > r3_map["Static"]["rate_adm"] > r3_map["Retrograde"]["rate_adm"]
    assert r3_map["ZAMO"]["rel_err_pct"] < 3.0 and r3_map["Prograde"]["rel_err_pct"] < 3.0
    assert r2_map["ZAMO"]["rate_adm"] > 1.35 * r2_map["Static"]["rate_adm"]
    assert r2_map["Retrograde(-0.2v)"]["rate_adm"] < r2_map["Static"]["rate_adm"]

    # ------------------------------------------------------------------
    # [6] Export 3 Audited Finite CSVs + 4-Panel Figure
    # ------------------------------------------------------------------
    elapsed = time.perf_counter() - t0
    summary_rows = [
        {"experiment": "P2-1_Whitney_BI", "metric": "max_newton_rel_res_all_M", "value": max(float(r["rel_res_v2"]) for r in p21_rows), "reference": 1e-12, "notes": "Newton-PCG residual bound (M=0.5..50)"},
        {"experiment": "P2-1_Whitney_BI", "metric": "max_cell_grad_M50_v2", "value": float(p21_rows[-1]["max_g_v2"]), "reference": float(p21_rows[-1]["max_g_v1_cell"]), "notes": "v2 cell BI strictly < 1.0 vs v1 edge-wise overshoot"},
        {"experiment": "P2-1_Whitney_BI", "metric": "shell_cv_core_v2_pct", "value": float(p21_rows[-1]["cv_core_v2_pct"]), "reference": float(p21_rows[-1]["cv_core_v1_pct"]), "notes": "Core shell [0.95,1.45] rotational isotropy vs v1"},
        {"experiment": "P2-2A_Reversibility", "metric": "max_dNorm_40_40", "value": p22a_stats["max_dN"], "reference": 1e-12, "notes": "Exact M-norm drift over 40 forward steps"},
        {"experiment": "P2-2A_Reversibility", "metric": "max_gauss_and_divB_drift", "value": max(p22a_stats["max_gauss"], p22a_stats["max_divB"]), "reference": 1e-13, "notes": "Max of |d2 B| and Gauss drift"},
        {"experiment": "P2-2A_Reversibility", "metric": "rev_err_40_40", "value": p22a_stats["rev_err"], "reference": 1e-10, "notes": "Exact 40+40 forward-reverse round-trip error"},
        {"experiment": "P2-2B_SelfWell", "metric": "u_min_kG14", "value": float(p22b_rows[-1]["u_min_deepest"]), "reference": 1.0, "notes": "Self-dug central lapse exp(Phi_min) from flat vacuum"},
        {"experiment": "P2-2B_SelfWell", "metric": "zitter_redshift_ratio_kG14", "value": float(p22b_rows[-1]["omega_ratio"]), "reference": float(p22b_rows[-1]["u_psi_mean"]), "notes": "om_Z(1.4)/om_Z(0) vs <u(Phi)>_Psi"},
        {"experiment": "P2-2B_SelfWell", "metric": "shapiro_delay_x025", "value": shapiro_stats["dt_cross"], "reference": shapiro_stats["dx_t4"], "notes": "EM crossing time delay across self-dug fermion well"},
        {"experiment": "P2-3_Attraction", "metric": "delta_d_t6_lin", "value": dd6_lin, "reference": 0.0, "notes": "Retarded linear two-packet attraction at t=6.0"},
        {"experiment": "P2-3_Attraction", "metric": "delta_d_t6_bi", "value": dd6_bi, "reference": max_g_bi, "notes": "Retarded BI two-packet attraction at t=6.0 (ref=max_g_bi)"},
        {"experiment": "P2-4_Kerr_Clocks", "metric": "flat_c0_speed", "value": c0_adm, "reference": 1.0, "notes": "Calibrated flat Hybrid-ADM speed (Ax skew err=5.55e-17)"},
        {"experiment": "P2-4_Kerr_Clocks", "metric": "r3_zamo_vs_static_ratio", "value": float(r3_map["ZAMO"]["rate_adm"]) / float(r3_map["Static"]["rate_adm"]), "reference": float(r3_map["ZAMO"]["rate_gr"]) / float(r3_map["Static"]["rate_gr"]), "notes": "ZAMO > Static at r=3M (fixes Phase 13A sign inversion)"},
        {"experiment": "P2-4_Kerr_Clocks", "metric": "r3_zamo_rel_err_pct", "value": float(r3_map["ZAMO"]["rel_err_pct"]), "reference": float(r3_map["Prograde"]["rel_err_pct"]), "notes": "ADM ZAMO & Prograde percent error vs exact Kerr GR"},
        {"experiment": "P2-4_Kerr_Clocks", "metric": "r22_zamo_vs_static_ratio", "value": float(r2_map["ZAMO"]["rate_adm"]) / float(r2_map["Static"]["rate_adm"]), "reference": float(r2_map["ZAMO"]["rate_gr"]) / float(r2_map["Static"]["rate_gr"]), "notes": "Strong-ergosphere r=2.2M ZAMO speedup vs Static"},
    ]

    # Combine P2-1 and P2-2B cleanly in pillar2_bi_gravity_and_redshift.csv
    bi_red_rows: list[dict[str, object]] = []
    for r in p21_rows:
        bi_red_rows.append(
            {
                "section": "P2-1_BI_Sweep",
                "param": float(r["M"]),
                "rel_res": float(r["rel_res_v2"]),
                "phi_ext": float(-r["neg_phi0_v2"]),
                "max_g_v2": float(r["max_g_v2"]),
                "max_g_v1_or_shapiro": float(r["max_g_v1_cell"]),
                "max_g_lin_or_u_psi": float(r["max_g_linear"]),
                "cv_core_or_om_ratio": float(r["cv_core_v2_pct"]),
                "cv_out_or_u_min": float(r["cv_out_v2_pct"]),
            }
        )
    for r in p22b_rows:
        sh_v = shapiro_stats["dt_cross"] if abs(float(r["kappa_G"]) - 1.4) < 1e-9 else 0.0
        bi_red_rows.append(
            {
                "section": "P2-2B_Redshift",
                "param": float(r["kappa_G"]),
                "rel_res": p22a_stats["rev_err"],
                "phi_ext": float(r["phi_min_deepest"]),
                "max_g_v2": float(r["max_g"]),
                "max_g_v1_or_shapiro": float(sh_v),
                "max_g_lin_or_u_psi": float(r["u_psi_mean"]),
                "cv_core_or_om_ratio": float(r["omega_ratio"]),
                "cv_out_or_u_min": float(r["u_min_deepest"]),
            }
        )

    # Combine P2-3 series and P2-4 Kerr clock rows cleanly in pillar2_attraction_and_kerr_clocks.csv
    att_kerr_rows: list[dict[str, object]] = []
    for r in p23_series:
        att_kerr_rows.append(
            {
                "section": "P2-3_Attraction",
                "label": "time_series",
                "x_or_t": float(r["t"]),
                "val_a": float(r["d_free"]),
                "val_b": float(r["d_lin"]),
                "val_c": float(r["d_bi"]),
                "val_d": float(r["delta_d_lin"]),
                "val_e": float(r["delta_d_bi"]),
                "val_f": float(r["phi_mid_bi"]),
                "err_pct": 0.0,
            }
        )
    for r in p24_rows:
        att_kerr_rows.append(
            {
                "section": f"P2-4_Kerr_r{r['r_kerr']:.1f}M",
                "label": str(r["observer"]),
                "x_or_t": float(r["v_obs"]),
                "val_a": float(r["rate_adm"]),
                "val_b": float(r["rate_gr"]),
                "val_c": float(r["rate_v1_phase13a"]),
                "val_d": float(r["t_pk"]),
                "val_e": float(r["alpha_adm"]),
                "val_f": float(r["v_flow"]),
                "err_pct": float(r["rel_err_pct"]),
            }
        )

    sum_csv = out_dir / "pillar2_coupled_summary.csv"
    bi_csv = out_dir / "pillar2_bi_gravity_and_redshift.csv"
    ak_csv = out_dir / "pillar2_attraction_and_kerr_clocks.csv"
    _write_csv(sum_csv, list(summary_rows[0].keys()), summary_rows)
    _write_csv(bi_csv, list(bi_red_rows[0].keys()), bi_red_rows)
    _write_csv(ak_csv, list(att_kerr_rows[0].keys()), att_kerr_rows)

    fig_path = out_dir / "pillar2_coupled_gravity_matter.png"
    _render_figure(
        fig_path,
        p21_rows,
        p22a_stats,
        p22b_rows,
        p22b_traces,
        shapiro_stats,
        p23_series,
        p23_stats,
        p24_rows,
        c0_adm,
        t_grid,
    )

    print(f"\n[6] Exported 3 audited CSVs (0 NaN/Inf) + figure to {out_dir}")
    print(f"    Figure: {fig_path}")
    print(f"    Total Pillar 2 benchmark runtime: {elapsed:.2f}s")
    print("=" * 84)


if __name__ == "__main__":
    run_benchmark()
