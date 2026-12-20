r"""Pillar 1B-2 Benchmark: Single-Component Thick Bar (|x| <= 18, r_perp = 2.40, face_components = 1).

Executes headless verification experiments P1B2-1 through P1B2-4 for the Hybrid-Whitney suite
using Exact Real Chiral SVD and Matrix-Free Backward Detector Probes across
``N_tot = 5,733`` cochains comparing ``diag`` (v1 pruned) vs. ``whitney_lumped_m0``
(v2 Hybrid Whitney), audits AST zero-FFT compliance and CSV finiteness, exports 3 CSVs,
and renders ``outputs/whitney/pillar1b2_thick_bar_hawking.png``.
"""

from __future__ import annotations

import ast
import csv
import math
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.whitney_hawking_dirac_sea import (  # noqa: E402
    ChiralSVDHawkingEngine,
    FastPrunedAKNBar,
)

THICK_MODES: tuple[str, ...] = ("diag", "whitney_lumped_m0")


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


def _load_pinched_baseline(pinched_csv: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read r_perp=1.65 (24 pinch clusters) sweep ratios from Pillar 1B CSV for Panel 2 overlay."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if not pinched_csv.exists():
        return out
    grouped: dict[str, list[tuple[float, float]]] = {m: [] for m in THICK_MODES}
    with pinched_csv.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            m = row["mode"]
            if m in grouped and float(row["kappa_H"]) >= 0.25:
                grouped[m].append((float(row["kappa_H"]), float(row["T_free_ratio"])))
    for m, pairs in grouped.items():
        if pairs:
            pairs.sort(key=lambda x: x[0])
            out[m] = (
                np.array([p[0] for p in pairs], dtype=np.float64),
                np.array([p[1] for p in pairs], dtype=np.float64),
            )
    return out


def _render_figure(
    out_png: Path,
    bar: FastPrunedAKNBar,
    summary_by_mode: dict[str, dict[str, float]],
    sweep_rows: list[dict[str, object]],
    ramp_rows: list[dict[str, object]],
    cone_data: tuple[np.ndarray, np.ndarray, np.ndarray],
    pinched_overlay: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Render 4-panel dark-theme Pillar 1B-2 figure matching the Pillar 1/1B palette."""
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
            "font.size": 9.5,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6), dpi=180)
    fig.patch.set_facecolor("#0b1120")

    colors = {"diag": "#f59e0b", "whitney_lumped_m0": "#34d399"}
    labels = {"diag": "v1 Diag (r=2.40)", "whitney_lumped_m0": "v2 Hybrid Whitney (r=2.40)"}
    c_cyan = "#22d3ee"
    c_ref = "#cbd5e1"
    c_violet = "#a78bfa"

    # ------------------------------------------------------------------
    # Panel 1: Dynamical Hawking Law T_H(kappa_H) over [0.25, 1.20]
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ax.set_facecolor("#0f172a")
    k_grid = np.linspace(0.20, 1.25, 200)
    ax.plot(k_grid, k_grid / (2.0 * math.pi), linestyle="--", linewidth=1.8, color=c_ref, label=r"Continuum $\kappa_H/(2\pi)$")

    for mode in THICK_MODES:
        rows_m = [r for r in sweep_rows if r["mode"] == mode and float(r["kappa_H"]) <= 1.20]
        rows_m.sort(key=lambda r: float(r["kappa_H"]))
        ks = np.array([float(r["kappa_H"]) for r in rows_m])
        tf = np.array([float(r["T_free"]) for r in rows_m])
        tc = np.array([float(r["T_chiral"]) for r in rows_m])
        ax.plot(ks, tf, marker="o", linewidth=2.2, markersize=6.2, color=colors[mode], label=f"{labels[mode]} ($T_{{free}}$)")
        ax.plot(ks, tc, marker="s", linewidth=1.4, linestyle=":", markersize=4.8, color=colors[mode], alpha=0.9, label=f"{labels[mode]} ($T_{{chiral}}$)")

    ax.axvspan(0.25, 0.65, color="#1e293b", alpha=0.45, zorder=0)
    ax.set_title("Exp P1B2-2: Dynamical Hawking Law ($|x|\\leq 18$, $r_\\perp=2.40$, 1 comp)", fontweight="bold", pad=10)
    ax.set_xlabel(r"Surface Gravity Parameter $\kappa_H$")
    ax.set_ylabel(r"Fitted Radiation Temperature $T_H$")
    ax.set_xlim(0.20, 1.26)
    ax.set_ylim(0.0, 0.28)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.88, facecolor="#0b1120", edgecolor="#334155")

    badge1 = (
        f"c_AKN jump (r=1.65 -> 2.40):\n"
        f"  Diag:   1.029 -> {summary_by_mode['diag']['c_AKN']:.3f}\n"
        f"  Hybrid: 0.757 -> {summary_by_mode['whitney_lumped_m0']['c_AKN']:.3f}\n"
        f"Passband [0.25,0.65] Slope / (1/2pi):\n"
        f"  Diag:   {summary_by_mode['diag']['pb_slope_free_ratio']:.2f}x (fr) | {summary_by_mode['diag']['pb_slope_chiral_ratio']:.2f}x (ch, R2={summary_by_mode['diag']['pb_R2_chiral']:.4f})\n"
        f"  Hybrid: {summary_by_mode['whitney_lumped_m0']['pb_slope_free_ratio']:.2f}x (fr) | {summary_by_mode['whitney_lumped_m0']['pb_slope_chiral_ratio']:.2f}x (ch, R2={summary_by_mode['whitney_lumped_m0']['pb_R2_chiral']:.4f})"
    )
    ax.text(
        0.97,
        0.04,
        badge1,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # ------------------------------------------------------------------
    # Panel 2: Temperature Ratio T_fit / T_cont: r=1.65 (24 pinches) vs r=2.40 (1 comp)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ax.set_facecolor("#0f172a")
    ax.axhline(1.0, linestyle="--", linewidth=1.6, color=c_ref, label=r"Exact Continuum ($T/T_{\rm cont}=1$)")
    ax.axvspan(2.2, 9.5, color="#311022", alpha=0.35, zorder=0, label="UV Brillouin Ceiling")

    for mode in THICK_MODES:
        if mode in pinched_overlay:
            pk, pr = pinched_overlay[mode]
            ax.semilogx(
                pk,
                pr,
                linestyle="--",
                marker="^",
                markersize=4.5,
                linewidth=1.5,
                alpha=0.58,
                color=colors[mode],
                label=f"{mode.split('_')[0].title()} r=1.65 (24 pinches)",
            )
        rows_m = [r for r in sweep_rows if r["mode"] == mode]
        rows_m.sort(key=lambda r: float(r["kappa_H"]))
        ks = np.array([float(r["kappa_H"]) for r in rows_m])
        rf = np.array([float(r["T_free_ratio"]) for r in rows_m])
        rc = np.array([float(r["T_chiral_ratio"]) for r in rows_m])
        ax.semilogx(ks, rf, linestyle="-", marker="o", markersize=5.8, linewidth=2.2, color=colors[mode], label=f"{labels[mode]} ($T_{{free}}/T_c$)")
        ax.semilogx(ks, rc, linestyle=":", marker="s", markersize=4.3, linewidth=1.3, color=colors[mode], alpha=0.88)

    ax.set_title("Exp P1B2-2 & P1B2-4: Pinched (r=1.65) vs. Solid (r=2.40) + UV Roll-Off", fontweight="bold", pad=10)
    ax.set_xlabel(r"Surface Gravity $\kappa_H$ (log scale)")
    ax.set_ylabel(r"Temperature Ratio $T_{\rm fit} / (\kappa_H / 2\pi)$")
    ax.set_xlim(0.22, 9.5)
    ax.set_ylim(0.0, 7.2)
    ax.set_xticks([0.25, 0.40, 0.65, 1.0, 2.0, 4.5, 8.0])
    ax.set_xticklabels(["0.25", "0.40", "0.65", "1.0", "2.0", "4.5", "8.0"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.88, facecolor="#0b1120", edgecolor="#334155")

    badge2 = (
        f"kap=0.40 Overshoot Collapse:\n"
        f"  Diag:   2.195x -> {summary_by_mode['diag']['kap040_Tfree_ratio']:.3f}x ({summary_by_mode['diag']['kap040_Tchiral_ratio']:.3f}x ch)\n"
        f"  Hybrid: 2.113x -> {summary_by_mode['whitney_lumped_m0']['kap040_Tfree_ratio']:.3f}x ({summary_by_mode['whitney_lumped_m0']['kap040_Tchiral_ratio']:.3f}x ch)\n"
        f"UV Ceiling (kap=8.00, <0.35):\n"
        f"  Diag:   Tmax={summary_by_mode['diag']['uv_Tmax_k8']:.3f}, spr={summary_by_mode['diag']['uv_sat_spread_pct']:.1f}%\n"
        f"  Hybrid: Tmax={summary_by_mode['whitney_lumped_m0']['uv_Tmax_k8']:.3f}, spr={summary_by_mode['whitney_lumped_m0']['uv_sat_spread_pct']:.1f}%"
    )
    ax.text(
        0.97,
        0.53,
        badge2,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.2,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # ------------------------------------------------------------------
    # Panel 3: Adiabatic Ramp Convergence (tau_c = 0, 6, 12 at kap = 0.40)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ax.set_facecolor("#0f172a")
    ax.axhline(1.0, linestyle="--", linewidth=1.6, color=c_ref, label="Continuum Target (1.0)")

    for mode in THICK_MODES:
        rm = [r for r in ramp_rows if r["mode"] == mode]
        rm.sort(key=lambda r: float(r["tau_c"]))
        taus = np.array([float(r["tau_c"]) for r in rm])
        tf = np.array([float(r["T_free_ratio"]) for r in rm])
        tc = np.array([float(r["T_chiral_ratio"]) for r in rm])
        ax.plot(taus, tf, marker="o", linewidth=2.2, markersize=6.4, color=colors[mode], label=f"{labels[mode]} ($T_{{free}}/T_c$)")
        ax.plot(taus, tc, marker="s", linewidth=1.6, linestyle=":", markersize=5.2, color=colors[mode], label=f"{labels[mode]} ($T_{{chiral}}/T_c$)")

    ax.set_title("Exp P1B2-3: Adiabatic RK4 Ramp Convergence ($\\kappa_H=0.40$, $t_{\\rm obs}=15+\\tau_c/2$)", fontweight="bold", pad=10)
    ax.set_xlabel(r"Adiabatic Horizon Ramp Time $\tau_c$")
    ax.set_ylabel(r"Temperature Ratio $T_{\rm fit} / T_{\rm cont}$")
    ax.set_xlim(-0.8, 12.8)
    ax.set_ylim(0.45, 1.48)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.88, facecolor="#0b1120", edgecolor="#334155")

    badge3 = (
        f"Adiabatic Convergence (tau=0 -> 12):\n"
        f"  Diag:   Tf/Tc {summary_by_mode['diag']['ramp_tau0_Tfree_ratio']:.3f} -> {summary_by_mode['diag']['ramp_tau12_Tfree_ratio']:.3f} "
        f"(Tch {summary_by_mode['diag']['ramp_tau12_Tchiral_ratio']:.3f})\n"
        f"  Hybrid: Tf/Tc {summary_by_mode['whitney_lumped_m0']['ramp_tau0_Tfree_ratio']:.3f} -> {summary_by_mode['whitney_lumped_m0']['ramp_tau12_Tfree_ratio']:.3f} "
        f"(Tch {summary_by_mode['whitney_lumped_m0']['ramp_tau12_Tchiral_ratio']:.3f})\n"
        f"Max RK4 unitarity drift: {max(summary_by_mode['diag']['max_ramp_unit_err'], summary_by_mode['whitney_lumped_m0']['max_ramp_unit_err']):.2e} (< 1e-7)"
    )
    ax.text(
        0.025,
        0.035,
        badge3,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # ------------------------------------------------------------------
    # Panel 4: Matrix-Free Pair-Creation Cone log10 n_exc(x, t)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.set_facecolor("#0f172a")
    t_slices, x_mid, st_grid = cone_data
    c_hyb = summary_by_mode["whitney_lumped_m0"]["c_AKN"]

    log_cone = np.log10(np.maximum(st_grid, 1e-5))
    mesh = ax.imshow(
        log_cone,
        origin="lower",
        aspect="auto",
        extent=[float(x_mid[0]) - 0.5, float(x_mid[-1]) + 0.5, float(t_slices[0]), float(t_slices[-1])],
        cmap="inferno",
        vmin=-3.6,
        vmax=0.6,
    )
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.042)
    cbar.set_label(r"$\log_{10}\, n_{\rm exc}(x, t)$", color="#e2e8f0", labelpad=6)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")

    ax.axvline(0.0, linestyle="--", linewidth=1.4, color=c_cyan, alpha=0.9, label="Horizon $x=0$")
    ax.plot(c_hyb * t_slices, t_slices, linestyle=":", linewidth=1.5, color=colors["whitney_lumped_m0"], label=rf"Light Cone $\pm c_{{\rm AKN}} t$ ({c_hyb:.3f})")
    ax.plot(-c_hyb * t_slices, t_slices, linestyle=":", linewidth=1.5, color=colors["whitney_lumped_m0"])
    ax.axvline(4.0, linestyle="-.", linewidth=1.1, color=c_violet, alpha=0.85, label="Detector $[4.0, 14.5]$")
    ax.axvline(14.5, linestyle="-.", linewidth=1.1, color=c_violet, alpha=0.85)

    ax.set_title("Exp P1B2-2: Hybrid Whitney Pair Cone ($N_{\\rm tot}=5{,}733$, 1 Component)", fontweight="bold", pad=10)
    ax.set_xlabel("Waveguide Coordinate $x$")
    ax.set_ylabel("Evolution Time $t$")
    ax.set_xlim(-bar.L_half, bar.L_half)
    ax.set_ylim(0.0, float(t_slices[-1]))
    ax.legend(loc="upper right", fontsize=7.4, framealpha=0.88, facecolor="#0b1120", edgecolor="#334155")

    badge4 = (
        f"Chiral SVD & Rindler (N=5,733):\n"
        f"  face_comps = {bar.face_components} (orphans=0)\n"
        f"  orth_err   = {summary_by_mode['whitney_lumped_m0']['svd_orth_err']:.1e}\n"
        f"  eig_res    = {summary_by_mode['whitney_lumped_m0']['svd_eig_res']:.1e}\n"
        f"  Rindler alpha_H:\n"
        f"    Diag   = {summary_by_mode['diag']['rindler_alpha_H']:.3f} (R2={summary_by_mode['diag']['rindler_R2']:.3f})\n"
        f"    Hybrid = {summary_by_mode['whitney_lumped_m0']['rindler_alpha_H']:.3f} (R2={summary_by_mode['whitney_lumped_m0']['rindler_R2']:.3f})"
    )
    ax.text(
        0.025,
        0.96,
        badge4,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    fig.suptitle(
        f"Pillar 1B-2 Confirmation: Single-Component AKN Waveguide (|x|<=18, r_perp=2.40, N_tot={bar.N_tot})",
        fontsize=12.6,
        fontweight="bold",
        y=0.965,
    )
    fig.subplots_adjust(left=0.065, right=0.935, top=0.895, bottom=0.065, hspace=0.31, wspace=0.22)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def run_benchmark() -> None:
    t0 = time.perf_counter()
    print("=" * 84)
    print("PILLAR 1B-2 BENCHMARK: SINGLE-COMPONENT THICK AKN BAR VIA EXACT REAL CHIRAL SVD")
    print("=" * 84)

    out_dir = _REPO_ROOT / "outputs" / "whitney"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # [0] Zero-FFT AST Audit & Pruned Bar Construction (face_components == 1)
    # ------------------------------------------------------------------
    n_files = _assert_zero_fft(
        [
            _REPO_ROOT / "engines" / "whitney_hawking_dirac_sea.py",
            _REPO_ROOT / "benchmarks" / "whitney" / "test_pillar1b_thick_bar.py",
        ]
    )
    bar = FastPrunedAKNBar(L_half=18.0, r_perp=2.40)
    assert (bar.N0, bar.N1, bar.N2, bar.N3) == (952, 2356, 1915, 510)
    assert bar.N_tot == 5733
    assert bar.face_components == 1
    assert bar.nnz_d1d0 == 0 and bar.nnz_d2d1 == 0
    print(
        f"[0] Zero-FFT AST audit clean ({n_files} files)\n"
        f"[1] Thick Bar (|x|<=18, r<=2.40): N=({bar.N0},{bar.N1},{bar.N2},{bar.N3}), "
        f"N_tot={bar.N_tot}, raw_orphans={bar.orphans}, face_components={bar.face_components}, "
        f"V_tot={bar.V_tot:.3f} (built in {bar.build_s:.3f}s)"
    )

    # ------------------------------------------------------------------
    # [1] Exp P1B2-1: Chiral SVD Accuracy, c_AKN Recovery & Static Rindler
    # ------------------------------------------------------------------
    engines: dict[str, ChiralSVDHawkingEngine] = {}
    probes_by_mode: dict[str, dict[str, object]] = {}
    svd_audits: dict[str, dict[str, float]] = {}
    rindler_res: dict[str, dict[str, float]] = {}

    for mode in THICK_MODES:
        eng = ChiralSVDHawkingEngine(bar, mode=mode, m0=1e-3)
        alg = eng.audit_chiral_svd_accuracy(kappa_test=0.40)
        assert alg["nilp_10"] < 1e-13 and alg["nilp_21"] < 1e-13
        assert alg["orth_err"] < 1e-13 and alg["eig_res"] < 1e-13
        assert eng.c_AKN > 0.94, f"Expected c_AKN > 0.94 on solid r=2.40 bar, got {eng.c_AKN}"

        rin = eng.calibrate_static_rindler(a_rin=1.0, e_min=0.05, e_max=1.20)
        assert rin["R2_unruh"] > 0.80, f"Low Rindler R2 on {mode}: {rin}"

        engines[mode] = eng
        svd_audits[mode] = alg
        rindler_res[mode] = rin
        probes_by_mode[mode] = eng.prepare_backward_probes(4.0, 14.5, taper=1.0, e_min=0.08, e_max=1.35)
        print(
            f"    Exp P1B2-1 [{mode:17s}]: orth={alg['orth_err']:.2e}, eig_res={alg['eig_res']:.2e} | "
            f"c_AKN={eng.c_AKN:.5f}, Rindler alpha_H={rin['alpha_H']:.4f} (R2={rin['R2_unruh']:.4f}, n={rin['n_fit']}) | "
            f"probes={probes_by_mode[mode]['n_valid']}"
        )

    assert abs(rindler_res["whitney_lumped_m0"]["alpha_H"] - 1.0) < abs(rindler_res["diag"]["alpha_H"] - 1.0)

    # ------------------------------------------------------------------
    # [2] Exp P1B2-2 & P1B2-4: Resolved Dynamical Hawking Sweep + UV Ceiling
    # ------------------------------------------------------------------
    print("\n[2] Exp P1B2-2 & P1B2-4: Dynamical Hawking Sweep (tau_c=0, t_obs=16.0, det=[4.0, 14.5])")
    kaps = (0.25, 0.35, 0.40, 0.50, 0.65, 0.85, 1.20, 2.80, 4.50, 8.00)
    sweep_rows: list[dict[str, object]] = []
    cached040: dict[str, tuple[np.ndarray, dict[str, object]]] = {}
    cone_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    pb_stats: dict[str, dict[str, float]] = {}
    uv_stats: dict[str, dict[str, float]] = {}
    res040_16: dict[str, dict[str, float]] = {}

    for mode in THICK_MODES:
        eng = engines[mode]
        prb = probes_by_mode[mode]
        mode_rows: list[dict[str, object]] = []
        for kap in kaps:
            is_040 = abs(kap - 0.40) < 1e-9
            c_svd = eng.precompute_curved_svd(kap)
            if is_040:
                cached040[mode] = c_svd
                if mode == "whitney_lumped_m0":
                    cone_data = eng.compute_pair_creation_cone(c_svd, t_max=16.0, n_slices=17, n_bins=36)
            res = eng.evolve_quench_probe(kap, prb, t_obs=16.0, cached_svd=c_svd)
            assert res["probe_unit_err"] < 1e-12
            if is_040:
                res040_16[mode] = res

            row: dict[str, object] = {
                "mode": mode,
                "regime": "passband" if kap <= 0.65 else ("transition" if kap <= 1.20 else "uv_ceiling"),
                "kappa_H": float(kap),
                "t_obs": 16.0,
                "T_cont": res["T_cont"],
                "T_cont_cAKN": res["T_cont_cAKN"],
                "T_free": res["T_free"],
                "A_free": res["A_free"],
                "R2_free": res["R2_free"],
                "T_chiral": res["T_chiral"],
                "R2_chiral": res["R2_chiral"],
                "T_free_ratio": res["T_free_ratio"],
                "T_free_ratio_cAKN": res["T_free_ratio_cAKN"],
                "T_chiral_ratio": res["T_chiral_ratio"],
                "E_out": res["E_out"],
                "N_out": res["N_out"],
                "mean_E": res["mean_E"],
                "min_dn": res["min_dn"],
                "probe_unit_err": res["probe_unit_err"],
            }
            sweep_rows.append(row)
            mode_rows.append(row)

        pb = [r for r in mode_rows if float(r["kappa_H"]) <= 0.65]
        k_pb = np.array([float(r["kappa_H"]) for r in pb])
        tf_pb = np.array([float(r["T_free"]) for r in pb])
        tc_pb = np.array([float(r["T_chiral"]) for r in pb])
        poly_f = np.polyfit(k_pb, tf_pb, 1)
        poly_c = np.polyfit(k_pb, tc_pb, 1)
        r2_pb_f = 1.0 - float(np.sum((tf_pb - np.polyval(poly_f, k_pb)) ** 2) / np.sum((tf_pb - np.mean(tf_pb)) ** 2))
        r2_pb_c = 1.0 - float(np.sum((tc_pb - np.polyval(poly_c, k_pb)) ** 2) / np.sum((tc_pb - np.mean(tc_pb)) ** 2))
        inv_2pi = 1.0 / (2.0 * math.pi)
        assert r2_pb_c > 0.98, f"Expected linear passband R2_chiral > 0.98 on {mode}, got {r2_pb_c}"
        assert res040_16[mode]["T_free_ratio"] < 1.35
        assert 0.90 < res040_16[mode]["T_chiral_ratio"] < 1.15

        pb_stats[mode] = {
            "slope_free_ratio": float(poly_f[0] / inv_2pi),
            "slope_chiral_ratio": float(poly_c[0] / inv_2pi),
            "R2_free": r2_pb_f,
            "R2_chiral": r2_pb_c,
            "mean_ov_free_pct": 100.0 * (float(np.mean([float(r["T_free_ratio"]) for r in pb])) - 1.0),
            "mean_ov_chiral_pct": 100.0 * (float(np.mean([float(r["T_chiral_ratio"]) for r in pb])) - 1.0),
        }

        r_45 = next(r for r in mode_rows if abs(float(r["kappa_H"]) - 4.50) < 1e-9)
        r_80 = next(r for r in mode_rows if abs(float(r["kappa_H"]) - 8.00) < 1e-9)
        spr = 100.0 * abs(float(r_80["T_free"]) - float(r_45["T_free"])) / float(r_80["T_free"])
        assert float(r_80["T_free"]) < 0.45 and spr < 10.0 and float(r_80["T_free_ratio"]) < 0.35
        uv_stats[mode] = {
            "Tmax_k8": float(r_80["T_free"]),
            "sat_spread_pct": spr,
            "mean_E_max": float(max(float(r["mean_E"]) for r in mode_rows)),
        }
        r04 = res040_16[mode]
        print(
            f"    [{mode:17s}] kap=0.40: Tf/Tc={r04['T_free_ratio']:.3f}, Tf/(cAKN*Tc)={r04['T_free_ratio_cAKN']:.3f}, "
            f"Tch/Tc={r04['T_chiral_ratio']:.3f} (R2={r04['R2_free']:.4f}) | "
            f"pb slope={pb_stats[mode]['slope_chiral_ratio']:.2f}x ch (R2={r2_pb_c:.4f}), {pb_stats[mode]['slope_free_ratio']:.2f}x fr | "
            f"UV Tmax={uv_stats[mode]['Tmax_k8']:.4f} (spr {spr:.2f}%)"
        )

    assert cone_data is not None

    # ------------------------------------------------------------------
    # [3] Exp P1B2-3: Adiabatic RK4 Ramp at kap = 0.40 (tau = 0, 6, 12)
    # ------------------------------------------------------------------
    print("\n[3] Exp P1B2-3: Adiabatic RK4 Ramp Convergence (kap=0.40, t_obs = 15.0 + tau_c/2)")
    ramp_rows: list[dict[str, object]] = []
    ramp_summary: dict[str, dict[str, float]] = {}

    for mode in THICK_MODES:
        eng = engines[mode]
        prb = probes_by_mode[mode]
        c_svd = cached040[mode]
        mode_ramps: dict[float, dict[str, float]] = {}
        for tau_c in (0.0, 6.0, 12.0):
            t_obs = 15.0 + 0.5 * tau_c
            res_r = eng.evolve_ramp_probe_rk4(0.40, prb, tau_c=tau_c, t_obs=t_obs, cached_svd=c_svd)
            assert res_r["probe_unit_err"] < 1e-7, f"RK4 unitarity drift too high on {mode}: {res_r}"
            mode_ramps[tau_c] = res_r
            ramp_rows.append(
                {
                    "mode": mode,
                    "kappa_H": 0.40,
                    "tau_c": float(tau_c),
                    "t_obs": float(t_obs),
                    "T_cont": res_r["T_cont"],
                    "T_free": res_r["T_free"],
                    "A_free": res_r["A_free"],
                    "R2_free": res_r["R2_free"],
                    "T_chiral": res_r["T_chiral"],
                    "R2_chiral": res_r["R2_chiral"],
                    "T_free_ratio": res_r["T_free_ratio"],
                    "T_free_ratio_cAKN": res_r["T_free_ratio_cAKN"],
                    "T_chiral_ratio": res_r["T_chiral_ratio"],
                    "probe_unit_err": res_r["probe_unit_err"],
                    "elapsed_s": res_r["elapsed_s"],
                }
            )
            print(
                f"    [{mode:17s}] tau={tau_c:4.1f} (t_obs={t_obs:4.1f}, {res_r['elapsed_s']:5.2f}s, "
                f"unit_err={res_r['probe_unit_err']:.2e}): Tf/Tc={res_r['T_free_ratio']:.3f} "
                f"(A={res_r['A_free']:.3f}, R2={res_r['R2_free']:.4f}) | Tch/Tc={res_r['T_chiral_ratio']:.3f}"
            )
        assert mode_ramps[12.0]["T_free_ratio"] < mode_ramps[0.0]["T_free_ratio"]
        ramp_summary[mode] = {
            "tau0_Tfree": mode_ramps[0.0]["T_free_ratio"],
            "tau0_Tchiral": mode_ramps[0.0]["T_chiral_ratio"],
            "tau12_Tfree": mode_ramps[12.0]["T_free_ratio"],
            "tau12_Tchiral": mode_ramps[12.0]["T_chiral_ratio"],
            "max_unit_err": max(r["probe_unit_err"] for r in mode_ramps.values()),
        }

    # ------------------------------------------------------------------
    # [4] Export 3 Audited Finite CSVs + 4-Panel Figure
    # ------------------------------------------------------------------
    summary_rows: list[dict[str, object]] = []
    summary_by_mode: dict[str, dict[str, float]] = {}
    for mode in THICK_MODES:
        s_row: dict[str, object] = {
            "mode": mode,
            "N_tot": bar.N_tot,
            "face_components": bar.face_components,
            "c_AKN": engines[mode].c_AKN,
            "svd_orth_err": svd_audits[mode]["orth_err"],
            "svd_eig_res": svd_audits[mode]["eig_res"],
            "nilp_10": svd_audits[mode]["nilp_10"],
            "nilp_21": svd_audits[mode]["nilp_21"],
            "rindler_alpha_H": rindler_res[mode]["alpha_H"],
            "rindler_R2": rindler_res[mode]["R2_unruh"],
            "pb_slope_free_ratio": pb_stats[mode]["slope_free_ratio"],
            "pb_slope_chiral_ratio": pb_stats[mode]["slope_chiral_ratio"],
            "pb_R2_free": pb_stats[mode]["R2_free"],
            "pb_R2_chiral": pb_stats[mode]["R2_chiral"],
            "pb_mean_ov_free_pct": pb_stats[mode]["mean_ov_free_pct"],
            "pb_mean_ov_chiral_pct": pb_stats[mode]["mean_ov_chiral_pct"],
            "kap040_Tfree_ratio": res040_16[mode]["T_free_ratio"],
            "kap040_Tfree_ratio_cAKN": res040_16[mode]["T_free_ratio_cAKN"],
            "kap040_Tchiral_ratio": res040_16[mode]["T_chiral_ratio"],
            "ramp_tau0_Tfree_ratio": ramp_summary[mode]["tau0_Tfree"],
            "ramp_tau0_Tchiral_ratio": ramp_summary[mode]["tau0_Tchiral"],
            "ramp_tau12_Tfree_ratio": ramp_summary[mode]["tau12_Tfree"],
            "ramp_tau12_Tchiral_ratio": ramp_summary[mode]["tau12_Tchiral"],
            "max_ramp_unit_err": ramp_summary[mode]["max_unit_err"],
            "uv_Tmax_k8": uv_stats[mode]["Tmax_k8"],
            "uv_sat_spread_pct": uv_stats[mode]["sat_spread_pct"],
            "uv_mean_E_max": uv_stats[mode]["mean_E_max"],
        }
        summary_rows.append(s_row)
        summary_by_mode[mode] = {k: float(v) for k, v in s_row.items() if k != "mode"}

    sum_csv = out_dir / "pillar1b2_thick_bar_summary.csv"
    sweep_csv = out_dir / "pillar1b2_thick_bar_sweep.csv"
    ramp_csv = out_dir / "pillar1b2_thick_bar_ramps.csv"

    _write_csv(sum_csv, list(summary_rows[0].keys()), summary_rows)
    _write_csv(sweep_csv, list(sweep_rows[0].keys()), sweep_rows)
    _write_csv(ramp_csv, list(ramp_rows[0].keys()), ramp_rows)

    pinched_overlay = _load_pinched_baseline(out_dir / "pillar1b_hawking_sweep.csv")
    fig_path = out_dir / "pillar1b2_thick_bar_hawking.png"
    _render_figure(fig_path, bar, summary_by_mode, sweep_rows, ramp_rows, cone_data, pinched_overlay)

    elapsed = time.perf_counter() - t0
    print(f"\n[4] Exported 3 audited CSVs (0 NaN/Inf) + figure to {out_dir}")
    print(f"    Figure: {fig_path}")
    print(f"    Total Pillar 1B-2 benchmark runtime: {elapsed:.2f}s")
    print("=" * 84)


if __name__ == "__main__":
    run_benchmark()
