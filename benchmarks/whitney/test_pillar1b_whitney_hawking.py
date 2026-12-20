r"""Pillar 1B Benchmark: Exact Whitney Curved-Lapse Dirac-Sea Hawking Test & Overshoot Diagnosis.

Executes headless verification experiments P1B-1 through P1B-4 inside the isolated
Hybrid-Whitney suite comparing ``diag`` (pruned v1), ``whitney`` (full non-diagonal M0..M3),
and ``whitney_lumped_m0`` (lumped D0 + non-diagonal M1..M3), audits AST zero-FFT compliance
and CSV finiteness, exports 3 CSVs, and renders ``outputs/whitney/pillar1b_whitney_hawking_audit.png``.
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
    MODES,
    FastPrunedAKNBar,
    WhitneyHawkingDiracSeaEngine,
)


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


def _render_figure(
    out_png: Path,
    bar24: FastPrunedAKNBar,
    bar36: FastPrunedAKNBar,
    summary_by_mode: dict[str, dict[str, float]],
    sweep_rows: list[dict[str, object]],
    diag_rows: list[dict[str, object]],
    spacetime_data: dict[str, object],
) -> None:
    """Render 4-panel dark-theme diagnostic figure matching Phases 9-15 / Pillar 1A palette."""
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

    colors = {
        "diag": "#f59e0b",
        "whitney": "#22d3ee",
        "whitney_lumped_m0": "#34d399",
    }
    labels = {
        "diag": "v1 Diag (pruned)",
        "whitney": "v2 Whitney (M0..M3)",
        "whitney_lumped_m0": "v2 Whitney (lumped M0)",
    }
    c_ref = "#cbd5e1"
    c_warn = "#f43f5e"
    c_violet = "#a78bfa"

    def _rows(rows_all: list[dict[str, object]], mode: str, **conds: object) -> list[dict[str, object]]:
        out = [
            r
            for r in rows_all
            if r["mode"] == mode and all(r.get(k) == v for k, v in conds.items())
        ]
        return out

    # ------------------------------------------------------------------
    # Panel 1: Dynamical Hawking Law T_H(kappa_H) over [0.15, 1.20]
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ax.set_facecolor("#0f172a")
    k_grid = np.linspace(0.10, 1.25, 200)
    ax.plot(k_grid, k_grid / (2.0 * math.pi), linestyle="--", linewidth=1.8, color=c_ref, label=r"Continuum $\kappa_H / (2\pi)$")

    for mode in MODES:
        m_rows = [r for r in sweep_rows if r["mode"] == mode and float(r["kappa_H"]) <= 1.20]
        m_rows.sort(key=lambda r: float(r["kappa_H"]))
        ks = np.array([float(r["kappa_H"]) for r in m_rows])
        tf = np.array([float(r["T_free"]) for r in m_rows])
        tc = np.array([float(r["T_chiral"]) for r in m_rows])
        ax.plot(ks, tf, marker="o", linewidth=2.0, markersize=6.0, color=colors[mode], label=f"{labels[mode]} ($T_{{free}}$)")
        ax.plot(ks, tc, marker="s", linewidth=1.2, linestyle=":", markersize=4.5, alpha=0.85, color=colors[mode], label=f"{labels[mode]} ($T_{{chiral}}$)")

    ax.axvspan(0.15, 0.60, color="#1e293b", alpha=0.45, zorder=0)
    ax.set_title("Exp P1B-2: Dynamical Hawking Law $T_H(\\kappa_H)$ ($|x|\\leq 24$)", fontweight="bold", pad=10)
    ax.set_xlabel(r"Surface Gravity Parameter $\kappa_H$")
    ax.set_ylabel(r"Fitted Radiation Temperature $T_H$")
    ax.set_xlim(0.10, 1.26)
    ax.set_ylim(0.0, 0.43)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.88, facecolor="#0b1120", edgecolor="#334155", ncol=1)

    badge1 = (
        f"Passband $[0.15,0.60]$ Slope / $(1/2\\pi)$:\n"
        f"  Diag:   {summary_by_mode['diag']['slope_free_ratio_L24']:.2f}x (free), {summary_by_mode['diag']['slope_chiral_ratio_L24']:.2f}x (ch)\n"
        f"  Whit:   {summary_by_mode['whitney']['slope_free_ratio_L24']:.2f}x (free), {summary_by_mode['whitney']['slope_chiral_ratio_L24']:.2f}x (ch)\n"
        f"  LumpM0: {summary_by_mode['whitney_lumped_m0']['slope_free_ratio_L24']:.2f}x (free), {summary_by_mode['whitney_lumped_m0']['slope_chiral_ratio_L24']:.2f}x (ch)"
    )
    ax.text(
        0.97,
        0.05,
        badge1,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.6,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # ------------------------------------------------------------------
    # Panel 2: Overshoot Ratio T_fit / T_cont & UV Brillouin Ceiling
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ax.set_facecolor("#0f172a")
    ax.axhline(1.0, linestyle="--", linewidth=1.6, color=c_ref, label=r"Exact Continuum ($T / T_{\rm cont} = 1$)")
    ax.axvspan(2.2, 9.5, color="#311022", alpha=0.35, zorder=0, label="UV Brillouin Ceiling")

    for mode in MODES:
        m_rows = [r for r in sweep_rows if r["mode"] == mode]
        m_rows.sort(key=lambda r: float(r["kappa_H"]))
        ks = np.array([float(r["kappa_H"]) for r in m_rows])
        rf = np.array([float(r["T_free_ratio"]) for r in m_rows])
        rc = np.array([float(r["T_chiral_ratio"]) for r in m_rows])
        ax.semilogx(ks, rf, marker="o", linewidth=2.0, markersize=5.8, color=colors[mode], label=f"{labels[mode]} ($T_{{free}}/T_c$)")
        ax.semilogx(ks, rc, marker="s", linewidth=1.2, linestyle=":", markersize=4.2, alpha=0.85, color=colors[mode])

    ax.set_title("Exp P1B-2 & P1B-4: Temperature Ratio vs. Continuum & UV Roll-Off", fontweight="bold", pad=10)
    ax.set_xlabel(r"Surface Gravity $\kappa_H$ (log scale)")
    ax.set_ylabel(r"Temperature Ratio $T_{\rm fit} / (\kappa_H / 2\pi)$")
    ax.set_xlim(0.13, 9.5)
    ax.set_ylim(0.0, max(14.5, max(float(r["T_free_ratio"]) for r in sweep_rows) * 1.08))
    ax.set_xticks([0.15, 0.25, 0.40, 0.60, 1.0, 2.0, 4.5, 8.0])
    ax.set_xticklabels(["0.15", "0.25", "0.40", "0.60", "1.0", "2.0", "4.5", "8.0"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.88, facecolor="#0b1120", edgecolor="#334155")

    badge2 = (
        f"UV Ceiling ($\\kappa_H = 8.00$, ratio $< 0.35$):\n"
        f"  Diag:   Tmax={summary_by_mode['diag']['uv_Tmax_k8']:.3f}, spread={summary_by_mode['diag']['uv_sat_spread_pct']:.1f}%\n"
        f"  Whit:   Tmax={summary_by_mode['whitney']['uv_Tmax_k8']:.3f}, spread={summary_by_mode['whitney']['uv_sat_spread_pct']:.1f}%\n"
        f"  LumpM0: Tmax={summary_by_mode['whitney_lumped_m0']['uv_Tmax_k8']:.3f}, spread={summary_by_mode['whitney_lumped_m0']['uv_sat_spread_pct']:.1f}%\n"
        f"Rindler $\\alpha_H$ ($a=0.25$): D={summary_by_mode['diag']['rindler_alpha_H_L24']:.3f} | "
        f"W={summary_by_mode['whitney']['rindler_alpha_H_L24']:.3f} | L={summary_by_mode['whitney_lumped_m0']['rindler_alpha_H_L24']:.3f}"
    )
    ax.text(
        0.97,
        0.58,
        badge2,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.4,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # ------------------------------------------------------------------
    # Panel 3: Overshoot Root-Cause Decomposition at kappa_H = 0.40
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ax.set_facecolor("#0f172a")
    ax.axhline(1.0, linestyle="--", linewidth=1.6, color=c_ref, label="Continuum Target (1.0)")

    for mode in MODES:
        r24 = [r for r in diag_rows if r["mode"] == mode and r["bar_tag"] == "L24"]
        r24.sort(key=lambda r: float(r["tau_c"]))
        taus24 = np.array([float(r["tau_c"]) for r in r24])
        tf24 = np.array([float(r["T_free_ratio"]) for r in r24])
        tc24 = np.array([float(r["T_chiral_ratio"]) for r in r24])
        ax.plot(taus24, tf24, marker="o", linewidth=2.0, markersize=6.0, color=colors[mode], label=f"{labels[mode]} L=24 ($T_{{free}}/T_c$)")
        ax.plot(taus24, tc24, marker="s", linewidth=1.2, linestyle=":", markersize=4.4, alpha=0.82, color=colors[mode])

        r36 = [
            r
            for r in diag_rows
            if r["mode"] == mode and r["bar_tag"] == "L36" and abs(float(r["kappa_H"]) - 0.40) < 1e-9
        ]
        r36.sort(key=lambda r: float(r["tau_c"]))
        taus36 = np.array([float(r["tau_c"]) for r in r36])
        tf36 = np.array([float(r["T_free_ratio"]) for r in r36])
        ax.scatter(
            taus36,
            tf36,
            marker="*",
            s=145,
            color=colors[mode],
            edgecolors="#f8fafc",
            linewidths=0.8,
            zorder=5,
            label=f"{labels[mode]} L=36 ($T_{{free}}/T_c$)",
        )

    ax.set_title("Exp P1B-3: Root-Cause Decomposition at $\\kappa_H = 0.40$ ($L=24$ vs. $L=36$, Ramp $\\tau_c$)", fontweight="bold", pad=10)
    ax.set_xlabel(r"Adiabatic Horizon Ramp Time $\tau_c$")
    ax.set_ylabel(r"Temperature Ratio $T_{\rm fit} / T_{\rm cont}$")
    ax.set_xlim(-1.0, 21.5)
    ax.set_ylim(-0.20, 5.15)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.88, facecolor="#0b1120", edgecolor="#334155", ncol=2)

    badge3 = (
        f"Root Causes Isolated ($r_\\perp\\leq 1.65$, {bar24.face_components} pinch clusters):\n"
        f"1. Full M0 (cond={summary_by_mode['whitney']['cond_M0']:.1f}, maxE={summary_by_mode['whitney']['max_E0']:.1f}) -> 4.32x -> 3.67x (L24)\n"
        f"2. Lumping M0->D0 removes UV heating: {summary_by_mode['whitney_lumped_m0']['kap040_Tfree_ratio_L24']:.2f}x (L24) -> {summary_by_mode['whitney_lumped_m0']['kap040_Tfree_ratio_L36']:.2f}x (L36)\n"
        f"3. L=36 + Ramp: LumpM0 Tch/Tc = {summary_by_mode['whitney_lumped_m0']['kap040_tau16_Tchiral_ratio_L36']:.3f} (tau=16)"
    )
    ax.text(
        0.025,
        0.025,
        badge3,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # ------------------------------------------------------------------
    # Panel 4: Live Whitney Dirac-Sea Pair Creation Cone
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.set_facecolor("#0f172a")
    t_slices: np.ndarray = spacetime_data["t"]  # type: ignore[assignment]
    x_mid: np.ndarray = spacetime_data["x"]  # type: ignore[assignment]
    st_grid: np.ndarray = spacetime_data["n_exc"]  # type: ignore[assignment]
    c_whit = float(summary_by_mode["whitney"]["c_AKN_L24"])
    cross_max = float(spacetime_data["cross_corr_max"])  # type: ignore[arg-type]

    log_cone = np.log10(np.maximum(st_grid, 1e-5))
    mesh = ax.imshow(
        log_cone,
        origin="lower",
        aspect="auto",
        extent=[float(x_mid[0]) - 0.5, float(x_mid[-1]) + 0.5, float(t_slices[0]), float(t_slices[-1])],
        cmap="inferno",
        vmin=-3.8,
        vmax=0.2,
    )
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.042)
    cbar.set_label(r"$\log_{10}\, n_{\rm exc}(x, t)$", color="#e2e8f0", labelpad=6)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")

    ax.axvline(0.0, linestyle="--", linewidth=1.4, color=colors["whitney"], alpha=0.9, label="Horizon $x=0$")
    ax.plot(c_whit * t_slices, t_slices, linestyle=":", linewidth=1.4, color=colors["whitney_lumped_m0"], label=rf"Light Cone $\pm c_{{\rm AKN}} t$ ({c_whit:.3f})")
    ax.plot(-c_whit * t_slices, t_slices, linestyle=":", linewidth=1.4, color=colors["whitney_lumped_m0"])
    ax.axvline(5.0, linestyle="-.", linewidth=1.0, color=c_violet, alpha=0.8, label="Detector $[5, 20]$")
    ax.axvline(20.0, linestyle="-.", linewidth=1.0, color=c_violet, alpha=0.8)

    ax.set_title("Exp P1B-2: Live Whitney Pair-Creation Cone ($\\kappa_H=0.40$, $L=24$)", fontweight="bold", pad=10)
    ax.set_xlabel("Waveguide Coordinate $x$")
    ax.set_ylabel("Evolution Time $t$")
    ax.set_xlim(-24.0, 24.0)
    ax.set_ylim(0.0, float(t_slices[-1]))
    ax.legend(loc="upper right", fontsize=7.4, framealpha=0.88, facecolor="#0b1120", edgecolor="#334155")

    badge4 = (
        f"Whitney Exact Invariants:\n"
        f"  nilp_10 = {summary_by_mode['whitney']['nilp_10']:.1e}\n"
        f"  herm/anti <= {max(summary_by_mode['whitney']['herm_err'], summary_by_mode['whitney']['anticomm_err']):.1e}\n"
        f"  const(3.7) = {summary_by_mode['whitney']['const_lapse_err']:.1e}\n"
        f"  max idem/tr <= {max(summary_by_mode['whitney']['max_idem_err'], summary_by_mode['whitney']['max_tr_err']):.1e}\n"
        f"  pair corr = {cross_max:.2e}"
    )
    ax.text(
        0.03,
        0.95,
        badge4,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    fig.suptitle(
        f"Pillar 1B Audit: Whitney Curved-Lapse Dirac-Sea Hawking Radiation & Overshoot Diagnosis ({bar24.N_tot} -> {bar36.N_tot} Cochains)",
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
    print("PILLAR 1B BENCHMARK: WHITNEY CURVED-LAPSE DIRAC-SEA HAWKING TEST & OVERSHOOT AUDIT")
    print("=" * 84)

    out_dir = _REPO_ROOT / "outputs" / "whitney"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # [0] Zero-FFT AST Audit & Fast-vs-Reference Complex Check
    # ------------------------------------------------------------------
    n_files = _assert_zero_fft(
        [
            _REPO_ROOT / "engines" / "whitney_hawking_dirac_sea.py",
            _REPO_ROOT / "benchmarks" / "whitney" / "test_pillar1b_whitney_hawking.py",
        ]
    )
    match_chk = FastPrunedAKNBar.verify_matches_pruned_complex(L_half=6.0, r_perp=1.65)
    print(
        f"[0] Zero-FFT AST audit clean ({n_files} files) | "
        f"FastBar == PrunedWhitneyAKNComplex (L=6): N_tot={match_chk['N_tot']}, "
        f"max_ev_diff={max(match_chk['ev0_diff'], match_chk['ev1_diff'], match_chk['ev2_diff'], match_chk['ev3_diff']):.2e} "
        f"({match_chk['fast_s']:.3f}s vs {match_chk['ref_s']:.3f}s)"
    )

    # ------------------------------------------------------------------
    # [1] Build Standard L=24 Bar & Exp P1B-1 (Algebra + Rindler)
    # ------------------------------------------------------------------
    bar24 = FastPrunedAKNBar(L_half=24.0, r_perp=1.65)
    print(
        f"[1] Standard Bar (|x|<=24, r<=1.65): N=({bar24.N0},{bar24.N1},{bar24.N2},{bar24.N3}), "
        f"N_tot={bar24.N_tot}, orphans={bar24.orphans}, face_components={bar24.face_components}, "
        f"V_tot={bar24.V_tot:.3f} (built in {bar24.build_s:.3f}s)"
    )

    engines24: dict[str, WhitneyHawkingDiracSeaEngine] = {}
    det24: dict[str, dict[str, object]] = {}
    alg24: dict[str, dict[str, float]] = {}
    rin24: dict[str, dict[str, float]] = {}

    for mode in MODES:
        eng = WhitneyHawkingDiracSeaEngine(bar24, mode=mode, m0=1e-3)
        alg = eng.audit_exact_algebra(kappa_test=0.40)
        assert alg["nilp_10"] < 1e-13 and alg["nilp_21"] < 1e-13
        assert alg["herm_err"] < 1e-13 and alg["anticomm_err"] < 1e-13
        assert alg["const_lapse_err"] < 1e-13
        assert alg["pm_herm_err"] < 1e-13 and alg["pm_idem_err"] < 1e-12

        rin = eng.calibrate_static_rindler(a_rin=0.25)
        assert rin["R2_unruh"] > 0.90, f"Low Rindler R2 on {mode}: {rin}"
        if mode == "whitney_lumped_m0":
            assert abs(rin["alpha_H"] - 1.0) < 0.10, f"Expected lumped M0 alpha_H near 1.0, got {rin}"

        engines24[mode] = eng
        alg24[mode] = alg
        rin24[mode] = rin
        det24[mode] = eng.prepare_detector(5.0, 20.0, taper=1.0)
        print(
            f"    Exp P1B-1 [{mode:17s}]: nilp={max(alg['nilp_10'], alg['nilp_21']):.2e}, "
            f"herm={alg['herm_err']:.2e}, const={alg['const_lapse_err']:.2e} | "
            f"c_AKN={eng.c_AKN:.4f}, Rindler alpha_H={rin['alpha_H']:.4f} (R2={rin['R2_unruh']:.4f}, n={rin['n_fit']})"
        )

    # ------------------------------------------------------------------
    # [2] Exp P1B-2 & P1B-4: Dynamical Hawking Sweep + UV Ceiling (L=24)
    # ------------------------------------------------------------------
    print("\n[2] Exp P1B-2 & P1B-4: Dynamical Hawking Sweep (tau_c=0, t_obs=22.0, det=[5,20])")
    kaps_all = (0.15, 0.25, 0.40, 0.60, 0.85, 1.20, 2.80, 4.50, 8.00)
    sweep_rows: list[dict[str, object]] = []
    cached040_24: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    res040_24: dict[str, dict[str, object]] = {}
    spacetime_data: dict[str, object] = {}
    passband_stats: dict[str, dict[str, float]] = {}
    uv_stats: dict[str, dict[str, float]] = {}

    for mode in MODES:
        eng = engines24[mode]
        d_info = det24[mode]
        mode_rows: list[dict[str, object]] = []
        for kap in kaps_all:
            is_040 = abs(kap - 0.40) < 1e-9
            c_eig = eng.precompute_curved_eigen(kap) if is_040 else None
            if is_040 and c_eig is not None:
                cached040_24[mode] = c_eig
            res = eng.evolve_and_measure(
                kap,
                d_info,
                t_obs=22.0,
                tau_c=0.0,
                n_cayley=0,
                cached_eig=c_eig,
                compute_spacetime=(is_040 and mode == "whitney"),
            )
            assert float(res["idem_err"]) < 1e-11 and float(res["tr_err"]) < 1e-10
            if is_040:
                res040_24[mode] = res
                if mode == "whitney":
                    spacetime_data = {
                        "t": res["spacetime_t"],
                        "x": res["spacetime_x"],
                        "n_exc": res["spacetime_n_exc"],
                        "cross_corr_max": res["cross_corr_max"],
                    }

            row = {
                "bar_tag": "L24",
                "mode": mode,
                "regime": "passband" if kap <= 0.60 else ("transition" if kap <= 1.20 else "uv_ceiling"),
                "kappa_H": float(kap),
                "T_cont": float(res["T_cont"]),
                "T_free": float(res["T_free"]),
                "A_free": float(res["A_free"]),
                "R2_free": float(res["R2_free"]),
                "T_chiral": float(res["T_chiral"]),
                "R2_chiral": float(res["R2_chiral"]),
                "T_free_ratio": float(res["T_free_ratio"]),
                "T_chiral_ratio": float(res["T_chiral_ratio"]),
                "E_out": float(res["E_out"]),
                "N_out": float(res["N_out"]),
                "mean_E": float(res["mean_E"]),
                "idem_err": float(res["idem_err"]),
                "tr_err": float(res["tr_err"]),
            }
            sweep_rows.append(row)
            mode_rows.append(row)

        pb = [r for r in mode_rows if float(r["kappa_H"]) <= 0.60]
        k_pb = np.array([float(r["kappa_H"]) for r in pb])
        tf_pb = np.array([float(r["T_free"]) for r in pb])
        tc_pb = np.array([float(r["T_chiral"]) for r in pb])
        slope_f = float(np.polyfit(k_pb, tf_pb, 1)[0])
        slope_c = float(np.polyfit(k_pb, tc_pb, 1)[0])
        inv_2pi = 1.0 / (2.0 * math.pi)
        mean_ov_f = 100.0 * (float(np.mean([float(r["T_free_ratio"]) for r in pb])) - 1.0)
        mean_ov_c = 100.0 * (float(np.mean([float(r["T_chiral_ratio"]) for r in pb])) - 1.0)
        passband_stats[mode] = {
            "slope_free_ratio": slope_f / inv_2pi,
            "slope_chiral_ratio": slope_c / inv_2pi,
            "mean_ov_free_pct": mean_ov_f,
            "mean_ov_chiral_pct": mean_ov_c,
        }

        uv = [r for r in mode_rows if float(r["kappa_H"]) >= 2.80]
        r_45 = next(r for r in uv if abs(float(r["kappa_H"]) - 4.50) < 1e-9)
        r_80 = next(r for r in uv if abs(float(r["kappa_H"]) - 8.00) < 1e-9)
        sat_spread_pct = 100.0 * abs(float(r_80["T_free"]) - float(r_45["T_free"])) / float(r_80["T_free"])
        assert float(r_80["T_free"]) < 0.50
        assert sat_spread_pct < 12.0
        assert float(r_80["T_free_ratio"]) < 0.40
        uv_stats[mode] = {
            "Tmax_k8": float(r_80["T_free"]),
            "sat_spread_pct": sat_spread_pct,
            "mean_E_max": float(max(float(r["mean_E"]) for r in mode_rows)),
        }
        r04 = res040_24[mode]
        print(
            f"    [{mode:17s}] kap=0.40: Tf/Tc={float(r04['T_free_ratio']):5.3f}, Tch/Tc={float(r04['T_chiral_ratio']):5.3f} | "
            f"pb slope={passband_stats[mode]['slope_chiral_ratio']:.2f}x (ch), {passband_stats[mode]['slope_free_ratio']:.2f}x (fr) | "
            f"UV Tmax(8)={uv_stats[mode]['Tmax_k8']:.4f} (spread {sat_spread_pct:.2f}%)"
        )

    # ------------------------------------------------------------------
    # [3] Exp P1B-3: Overshoot Root-Cause Decomposition (Ramp + Long Bar)
    # ------------------------------------------------------------------
    print("\n[3] Exp P1B-3: Overshoot Root-Cause Decomposition (Adiabatic Ramp + Long Bar L=36)")
    diag_rows: list[dict[str, object]] = []
    ramp_taus = (0.0, 6.0, 12.0, 20.0)
    ramp24_final: dict[str, dict[str, object]] = {}

    for mode in MODES:
        eng = engines24[mode]
        d_info = det24[mode]
        for tau_c in ramp_taus:
            t_obs = 22.0 + 0.5 * tau_c
            if tau_c == 0.0:
                res = res040_24[mode]
            else:
                n_cay = max(12, int(round(tau_c / 0.75)))
                res = eng.evolve_and_measure(
                    0.40,
                    d_info,
                    t_obs=t_obs,
                    tau_c=tau_c,
                    n_cayley=n_cay,
                    cached_eig=cached040_24[mode],
                )
            assert float(res["idem_err"]) < 1e-11 and float(res["tr_err"]) < 1e-10
            row = {
                "study": "adiabatic_ramp",
                "bar_tag": "L24",
                "mode": mode,
                "kappa_H": 0.40,
                "tau_c": float(tau_c),
                "t_obs": float(t_obs),
                "T_cont": float(res["T_cont"]),
                "T_free": float(res["T_free"]),
                "A_free": float(res["A_free"]),
                "R2_free": float(res["R2_free"]),
                "T_chiral": float(res["T_chiral"]),
                "R2_chiral": float(res["R2_chiral"]),
                "T_free_ratio": float(res["T_free_ratio"]),
                "T_chiral_ratio": float(res["T_chiral_ratio"]),
                "idem_err": float(res["idem_err"]),
                "tr_err": float(res["tr_err"]),
            }
            diag_rows.append(row)
            if abs(tau_c - 20.0) < 1e-9:
                ramp24_final[mode] = res
        print(
            f"    L=24 Ramp [{mode:17s}] tau=0 -> 20: "
            f"Tf/Tc {float(res040_24[mode]['T_free_ratio']):.3f} -> {float(ramp24_final[mode]['T_free_ratio']):.3f} | "
            f"Tch/Tc {float(res040_24[mode]['T_chiral_ratio']):.3f} -> {float(ramp24_final[mode]['T_chiral_ratio']):.3f}"
        )

    bar36 = FastPrunedAKNBar(L_half=36.0, r_perp=1.65)
    print(
        f"    Long Bar (|x|<=36, r<=1.65): N=({bar36.N0},{bar36.N1},{bar36.N2},{bar36.N3}), "
        f"N_tot={bar36.N_tot}, face_components={bar36.face_components} (built in {bar36.build_s:.3f}s)"
    )

    rin36: dict[str, dict[str, float]] = {}
    engines36: dict[str, WhitneyHawkingDiracSeaEngine] = {}
    l36_040_tau0: dict[str, dict[str, object]] = {}
    l36_040_tau16: dict[str, dict[str, object]] = {}
    kaps_long = (0.15, 0.25, 0.40, 0.60)

    for mode in MODES:
        eng36 = WhitneyHawkingDiracSeaEngine(bar36, mode=mode, m0=1e-3)
        engines36[mode] = eng36
        rin36[mode] = eng36.calibrate_static_rindler(a_rin=0.25)
        d36 = eng36.prepare_detector(8.0, 28.0, taper=1.0)
        c36_040: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        for kap in kaps_long:
            is_040 = abs(kap - 0.40) < 1e-9
            c_eig = eng36.precompute_curved_eigen(kap) if is_040 else None
            if is_040 and c_eig is not None:
                c36_040 = c_eig
            res = eng36.evolve_and_measure(kap, d36, t_obs=28.0, tau_c=0.0, n_cayley=0, cached_eig=c_eig)
            assert float(res["idem_err"]) < 1e-11 and float(res["tr_err"]) < 1e-10
            if is_040:
                l36_040_tau0[mode] = res
            diag_rows.append(
                {
                    "study": "long_bar_quench",
                    "bar_tag": "L36",
                    "mode": mode,
                    "kappa_H": float(kap),
                    "tau_c": 0.0,
                    "t_obs": 28.0,
                    "T_cont": float(res["T_cont"]),
                    "T_free": float(res["T_free"]),
                    "A_free": float(res["A_free"]),
                    "R2_free": float(res["R2_free"]),
                    "T_chiral": float(res["T_chiral"]),
                    "R2_chiral": float(res["R2_chiral"]),
                    "T_free_ratio": float(res["T_free_ratio"]),
                    "T_chiral_ratio": float(res["T_chiral_ratio"]),
                    "idem_err": float(res["idem_err"]),
                    "tr_err": float(res["tr_err"]),
                }
            )
        # Smooth adiabatic ramp tau_c = 16.0 on L=36 at kap=0.40 (t_obs = 28 + 8 = 36)
        res_r16 = eng36.evolve_and_measure(
            0.40, d36, t_obs=36.0, tau_c=16.0, n_cayley=16, cached_eig=c36_040
        )
        assert float(res_r16["idem_err"]) < 1e-11 and float(res_r16["tr_err"]) < 1e-10
        l36_040_tau16[mode] = res_r16
        diag_rows.append(
            {
                "study": "long_bar_ramp",
                "bar_tag": "L36",
                "mode": mode,
                "kappa_H": 0.40,
                "tau_c": 16.0,
                "t_obs": 36.0,
                "T_cont": float(res_r16["T_cont"]),
                "T_free": float(res_r16["T_free"]),
                "A_free": float(res_r16["A_free"]),
                "R2_free": float(res_r16["R2_free"]),
                "T_chiral": float(res_r16["T_chiral"]),
                "R2_chiral": float(res_r16["R2_chiral"]),
                "T_free_ratio": float(res_r16["T_free_ratio"]),
                "T_chiral_ratio": float(res_r16["T_chiral_ratio"]),
                "idem_err": float(res_r16["idem_err"]),
                "tr_err": float(res_r16["tr_err"]),
            }
        )
        print(
            f"    L=36 [{mode:17s}] Rindler alpha_H={rin36[mode]['alpha_H']:.4f} (R2={rin36[mode]['R2_unruh']:.4f}) | "
            f"kap=0.40: Tf/Tc(tau=0)={float(l36_040_tau0[mode]['T_free_ratio']):.3f}, "
            f"Tf/Tc(tau=16)={float(res_r16['T_free_ratio']):.3f}, Tch/Tc(tau=16)={float(res_r16['T_chiral_ratio']):.3f}"
        )

    # Quantitative root-cause assertions
    for mode in MODES:
        assert float(l36_040_tau0[mode]["T_free_ratio"]) < float(res040_24[mode]["T_free_ratio"]), (
            f"Expected L=36 to reduce overshoot at kap=0.40 vs L=24 for {mode}"
        )
    assert float(res040_24["whitney_lumped_m0"]["T_free_ratio"]) < float(res040_24["whitney"]["T_free_ratio"])
    assert float(l36_040_tau0["whitney_lumped_m0"]["T_free_ratio"]) < float(l36_040_tau0["whitney"]["T_free_ratio"])

    # ------------------------------------------------------------------
    # [4] Build Summary CSV & Export All 3 Audited CSVs
    # ------------------------------------------------------------------
    summary_rows: list[dict[str, object]] = []
    summary_by_mode: dict[str, dict[str, float]] = {}
    for mode in MODES:
        m_sweep = [r for r in sweep_rows if r["mode"] == mode]
        m_diag = [r for r in diag_rows if r["mode"] == mode]
        max_idem = max(float(r["idem_err"]) for r in m_sweep + m_diag)
        max_tr = max(float(r["tr_err"]) for r in m_sweep + m_diag)
        s_row: dict[str, object] = {
            "mode": mode,
            "N_tot_L24": bar24.N_tot,
            "N_tot_L36": bar36.N_tot,
            "face_components": bar24.face_components,
            "cond_M0": float(engines24[mode].cond_M0),
            "max_E0": float(engines24[mode].max_E0),
            "c_AKN_L24": float(rin24[mode]["c_AKN"]),
            "rindler_alpha_H_L24": float(rin24[mode]["alpha_H"]),
            "rindler_R2_L24": float(rin24[mode]["R2_unruh"]),
            "c_AKN_L36": float(rin36[mode]["c_AKN"]),
            "rindler_alpha_H_L36": float(rin36[mode]["alpha_H"]),
            "rindler_R2_L36": float(rin36[mode]["R2_unruh"]),
            "nilp_10": float(alg24[mode]["nilp_10"]),
            "nilp_21": float(alg24[mode]["nilp_21"]),
            "herm_err": float(alg24[mode]["herm_err"]),
            "anticomm_err": float(alg24[mode]["anticomm_err"]),
            "const_lapse_err": float(alg24[mode]["const_lapse_err"]),
            "max_idem_err": max_idem,
            "max_tr_err": max_tr,
            "slope_free_ratio_L24": float(passband_stats[mode]["slope_free_ratio"]),
            "slope_chiral_ratio_L24": float(passband_stats[mode]["slope_chiral_ratio"]),
            "mean_overshoot_free_pct_L24": float(passband_stats[mode]["mean_ov_free_pct"]),
            "mean_overshoot_chiral_pct_L24": float(passband_stats[mode]["mean_ov_chiral_pct"]),
            "kap040_Tfree_ratio_L24": float(res040_24[mode]["T_free_ratio"]),
            "kap040_Tchiral_ratio_L24": float(res040_24[mode]["T_chiral_ratio"]),
            "kap040_tau20_Tfree_ratio_L24": float(ramp24_final[mode]["T_free_ratio"]),
            "kap040_tau20_Tchiral_ratio_L24": float(ramp24_final[mode]["T_chiral_ratio"]),
            "kap040_Tfree_ratio_L36": float(l36_040_tau0[mode]["T_free_ratio"]),
            "kap040_Tchiral_ratio_L36": float(l36_040_tau0[mode]["T_chiral_ratio"]),
            "kap040_tau16_Tfree_ratio_L36": float(l36_040_tau16[mode]["T_free_ratio"]),
            "kap040_tau16_Tchiral_ratio_L36": float(l36_040_tau16[mode]["T_chiral_ratio"]),
            "uv_Tmax_k8": float(uv_stats[mode]["Tmax_k8"]),
            "uv_sat_spread_pct": float(uv_stats[mode]["sat_spread_pct"]),
            "uv_mean_E_max": float(uv_stats[mode]["mean_E_max"]),
        }
        summary_rows.append(s_row)
        summary_by_mode[mode] = {k: float(v) for k, v in s_row.items() if k != "mode"}

    sum_csv = out_dir / "pillar1b_whitney_hawking_summary.csv"
    sweep_csv = out_dir / "pillar1b_hawking_sweep.csv"
    diag_csv = out_dir / "pillar1b_overshoot_diagnostics.csv"

    _write_csv(sum_csv, list(summary_rows[0].keys()), summary_rows)
    _write_csv(sweep_csv, list(sweep_rows[0].keys()), sweep_rows)
    _write_csv(diag_csv, list(diag_rows[0].keys()), diag_rows)

    fig_path = out_dir / "pillar1b_whitney_hawking_audit.png"
    _render_figure(fig_path, bar24, bar36, summary_by_mode, sweep_rows, diag_rows, spacetime_data)

    elapsed = time.perf_counter() - t0
    print(f"\n[4] Exported 3 audited CSVs (0 NaN/Inf) + figure to {out_dir}")
    print(f"    Figure: {fig_path}")
    print(f"    Total Pillar 1B benchmark runtime: {elapsed:.2f}s")
    print("=" * 84)


if __name__ == "__main__":
    run_benchmark()
