r"""Pillar 5 Benchmark: Bare-Metal 3D Preferred-Frame 1-Loop Speed-of-Light & Birefringence Audit.

Executes headless verification experiments P5-1 through P5-4 for the Hybrid-Whitney suite:
  - P5-1: Exact continuum Collins et al. (PRL 2004) non-decoupling & finite-tick roots.
  - P5-2: Ward photon-mass decay, 6-geometry 1-loop QED birefringence on 3x3x3 supercells
          (AKN 2/1 vs. Hybrid-Whitney Cubic 5^3, m=0.60 and m=1.20), plus large-volume
          kb=0 comparison (AKN 3/2 vs. Cubic 8^3).
  - P5-3: Mass-independent non-decoupling sweep (m=0.30..1.20) for Yukawa & QED + SME |kappa_tr|.
  - P5-4: Bare-metal finite-tick bandwidth matching (Omega_t = 1.5..14.0, inf) & Brent root-finding.

Audits AST zero-FFT compliance and CSV finiteness, exports 3 CSVs, and renders
``outputs/whitney/pillar5_preferred_frame_loop_audit.png``.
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
import numpy as np  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.preferred_frame_loop_akn import (  # noqa: E402
    E2_QED,
    EXACT_COLLINS_QED,
    EXACT_COLLINS_YUK,
    PeriodicBlochCubic,
    PeriodicBlochWhitneyAKN,
    get_six_qed_geometries,
    run_continuum_collins_audit,
    run_kb0_large_audit,
    run_supercell_3x3x3_audit,
    verify_bloch_invariants,
)

# Dark-theme palette matching Pillars 1--4
BG_FIG = "#0b1120"
BG_AX = "#0f172a"
GRID_COL = "#1e293b"
TXT_MAIN = "#e2e8f0"
TXT_MUTED = "#94a3b8"
C_CYAN = "#22d3ee"
C_AMBER = "#f59e0b"
C_EMERALD = "#34d399"
C_CRIMSON = "#f43f5e"
C_VIOLET = "#a78bfa"


def _assert_zero_fft(py_paths: list[Path]) -> int:
    """Parse Python ASTs and fail if any FFT import appears."""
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
    assert not violations, f"FFT violations detected: {violations}"
    return len(py_paths)


def _write_and_audit_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> int:
    """Write CSV and assert zero NaN/Inf in all numeric values."""
    non_finite = 0
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            for k, v in row.items():
                if isinstance(v, (float, np.floating)):
                    if not math.isfinite(float(v)):
                        non_finite += 1
                        raise ValueError(f"Non-finite value in {path.name} col {k}: {v}")
            writer.writerow(row)
    assert non_finite == 0
    return len(rows)


def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(BG_AX)
    ax.set_title(title, color=TXT_MAIN, fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=TXT_MUTED, fontsize=10)
    ax.set_ylabel(ylabel, color=TXT_MUTED, fontsize=10)
    ax.tick_params(colors=TXT_MUTED, labelsize=9)
    ax.grid(True, color=GRID_COL, linewidth=0.75, alpha=0.85)
    for spine in ax.spines.values():
        spine.set_color("#334155")
        spine.set_linewidth(0.9)


def _render_figure(
    out_path: Path,
    cont: dict[str, object],
    akn21: dict[str, object],
    cub5: dict[str, object],
    akn32: dict[str, object],
    cub8: dict[str, object],
) -> None:
    """Render 4-panel dark-theme Pillar 5 diagnostic figure."""
    plt.rcParams.update(
        {
            "figure.facecolor": BG_FIG,
            "savefig.facecolor": BG_FIG,
            "text.color": TXT_MAIN,
            "font.family": "DejaVu Sans",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.8), dpi=180)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.885, bottom=0.085, hspace=0.34, wspace=0.25)

    fig.suptitle(
        "Pillar 5: 3D Preferred-Frame 1-Loop Renormalization, Vacuum Birefringence & Finite-Tick Matching",
        fontsize=15.0,
        fontweight="bold",
        color=TXT_MAIN,
        y=0.955,
    )
    fig.text(
        0.5,
        0.922,
        "Hybrid-Whitney Periodic Fibonacci AKN (2/1, 3/2) vs. Periodic Cubic (5³, 8³)  |  Zero FFTs  |  Exact Daleckii–Krein & Deflated Chiral SVD",
        ha="center",
        va="center",
        fontsize=10.0,
        color=TXT_MUTED,
    )

    # --- Panel 1: Exp P5-1 Continuum Collins et al. (PRL 2004) ---
    ax1 = axes[0, 0]
    _style_ax(
        ax1,
        "Exp P5-1: Continuum Collins et al. (2004) Finite-Tick Wall (Λ/m = 40)",
        r"Temporal / Spatial Cutoff Ratio  $\eta = \Omega_t / \Lambda$",
        r"1-Loop Speed Shift  $\delta c^2 / g^2$ or $\delta c^2 / e^2$",
    )
    eta_rows = cont["eta_rows"]
    etas = [r["eta"] for r in eta_rows]
    cyuk = [r["dc2_yuk"] for r in eta_rows]
    cqed = [r["dc2_qed"] for r in eta_rows]
    eta_y = float(cont["eta_star_yuk"])
    eta_q = float(cont["eta_star_qed"])
    lam80 = cont["lam_rows"][-1]

    ax1.axhline(0.0, color="#64748b", lw=1.0, ls="-")
    ax1.axhline(EXACT_COLLINS_YUK, color=C_CYAN, lw=1.2, ls="--", alpha=0.8)
    ax1.axhline(EXACT_COLLINS_QED, color=C_AMBER, lw=1.2, ls="--", alpha=0.8)
    ax1.plot(etas, cyuk, color=C_CYAN, lw=2.2, marker="o", ms=5.5, label=r"Yukawa ($\Omega_t=\eta\Lambda$)")
    ax1.plot(etas, cqed, color=C_AMBER, lw=2.2, marker="s", ms=5.0, label=r"QED ($\Omega_t=\eta\Lambda$)")
    ax1.axvline(eta_y, color=C_CYAN, lw=0.9, ls=":", alpha=0.7)
    ax1.axvline(eta_q, color=C_AMBER, lw=0.9, ls=":", alpha=0.7)
    ax1.scatter([eta_y, eta_q], [0.0, 0.0], s=110, marker="*", c=[C_CYAN, C_AMBER], zorder=6, edgecolors="#0b1120", linewidths=0.5)

    ax1.text(2.01, EXACT_COLLINS_YUK + 0.00018, r"$+1/(24\pi^2)$", color=C_CYAN, fontsize=8.0, ha="right", va="bottom")
    ax1.text(2.01, EXACT_COLLINS_QED - 0.00018, r"$+1/(30\pi^2)$", color=C_AMBER, fontsize=8.0, ha="right", va="top")
    ax1.set_xlim(0.45, 2.06)
    ax1.set_ylim(-0.0041, 0.0053)
    ax1.legend(loc="upper left", facecolor="#0b1120", edgecolor="#334155", fontsize=8.6, labelcolor=TXT_MAIN)

    badge1 = (
        f"Λ/m = 80 (Ω_t = ∞):\n"
        f"  Yuk = {lam80['dc2_yuk']:+.6f} (exact {EXACT_COLLINS_YUK:+.6f})\n"
        f"  QED = {lam80['dc2_qed']:+.6f} (exact {EXACT_COLLINS_QED:+.6f})\n"
        f"Roots: η*_Yuk = {eta_y:.4f}, η*_QED = {eta_q:.4f}\n"
        f"Cross-sector mismatch:\n"
        f"  Yuk(η*_QED) = {cont['yuk_at_eta_qed']:+.2e}\n"
        f"  QED(η*_Yuk) = {cont['qed_at_eta_yuk']:+.2e}"
    )
    ax1.text(
        0.975,
        0.055,
        badge1,
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.8,
        family="monospace",
        color=TXT_MAIN,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # --- Panel 2: Exp P5-2 6-Geometry QED Birefringence Decomposition ---
    ax2 = axes[0, 1]
    _style_ax(
        ax2,
        "Exp P5-2: 1-Loop QED 6-Geometry Audit & Rank-2 Decomposition (m = 0.60, 1.20)",
        r"Transverse Propagation / Polarization Geometry  $(\hat{\mathbf{q}}, \hat{\boldsymbol{\epsilon}})$",
        r"1-Loop Photon Speed Shift  $\delta c_\gamma^2 / e^2$",
    )
    g_labels = [g[0] for g in get_six_qed_geometries()]
    x_pos = np.arange(len(g_labels), dtype=np.float64)
    tick_lbls = ["001\nE100", "110\nE001", "110\nE1−10", "111\nE1−10", "ico\nE1", "ico\nE2"]

    akn_6g = [akn21["geom_dc2"][k] for k in g_labels]
    cub_6g = [cub5["geom_dc2"][k] for k in g_labels]
    x_m120 = np.array([0.0, 1.0, 2.0])
    akn_m120 = [akn21["geom_dc2_m120"][k] for k in g_labels[:3]]
    cub_m120 = [cub5["geom_dc2_m120"][k] for k in g_labels[:3]]

    ax2.plot(x_pos, akn_6g, color=C_CYAN, lw=2.0, marker="o", ms=6.5, label=r"AKN 2/1 (3×3×3, $m=0.60$)")
    ax2.plot(x_pos, cub_6g, color=C_AMBER, lw=2.0, marker="s", ms=6.0, label=r"Cubic 5³ (3×3×3, $m=0.60$)")
    ax2.plot(x_m120, akn_m120, color=C_VIOLET, lw=1.4, ls="--", marker="D", ms=5.5, label=r"AKN 2/1 (3×3×3, $m=1.20$)")
    ax2.plot(x_m120, cub_m120, color=C_EMERALD, lw=1.4, ls="--", marker="^", ms=6.0, label=r"Cubic 5³ (3×3×3, $m=1.20$)")

    ax2.axvspan(0.75, 2.25, color="#334155", alpha=0.22, zorder=0)
    ax2.text(1.5, -0.00050, "(1,1,0) split", ha="center", va="bottom", color=TXT_MUTED, fontsize=8.0)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(tick_lbls, fontsize=8.8)
    ax2.set_xlim(-0.4, 5.4)
    ax2.set_ylim(-0.00295, -0.00038)
    ax2.legend(loc="upper right", facecolor="#0b1120", edgecolor="#334155", fontsize=8.0, labelcolor=TXT_MAIN, ncol=1)

    badge2 = (
        f"(1,1,0) |Δδc²/e²| Decomposition:\n"
        f"  Cubic 5³ (3×3×3, m=0.6): {cub5['biref_110']:.2e} ({cub5['biref_110_pct']:.2f}%)\n"
        f"  Cubic 5³ (3×3×3, m=1.2): {cub5['biref_110_m120']:.2e} (O_h exact)\n"
        f"  AKN 2/1  (3×3×3, m=0.6): {akn21['biref_110']:.2e} ({akn21['biref_110_pct']:.2f}%)\n"
        f"  AKN 2/1  (3×3×3, m=1.2): {akn21['biref_110_m120']:.2e} (phason)\n"
        f"Finite-torus kb=0 (m=0.6):\n"
        f"  AKN 3/2 (L=7.21): {akn32['biref_110']:.2e}  |  Cub 8³ (L=8): {cub8['biref_110']:.2e}"
    )
    ax2.text(
        0.025,
        0.045,
        badge2,
        transform=ax2.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.6,
        family="monospace",
        color=TXT_MAIN,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # --- Panel 3: Exp P5-3 Bare-Metal Non-Decoupling Mass Sweep ---
    ax3 = axes[1, 0]
    _style_ax(
        ax3,
        "Exp P5-3: Bare-Metal Non-Decoupling Mass Sweep (3×3×3 Supercell)",
        r"Fermion Mass  $m$  (lattice units)",
        r"1-Loop Speed Shift  $\delta c^2 / g^2$ or $\delta c^2 / e^2$",
    )
    ms = sorted(akn21["mass_yuk"].keys())
    ay = [akn21["mass_yuk"][m] for m in ms]
    aq = [akn21["mass_qed"][m] for m in ms]
    cy = [cub5["mass_yuk"][m] for m in ms]
    cq = [cub5["mass_qed"][m] for m in ms]

    ax3.axhline(0.0, color="#64748b", lw=1.0)
    ax3.axhline(EXACT_COLLINS_YUK, color=C_CYAN, lw=1.1, ls="--", alpha=0.65)
    ax3.axhline(EXACT_COLLINS_QED, color=C_AMBER, lw=1.1, ls="--", alpha=0.65)
    ax3.plot(ms, ay, color=C_CYAN, lw=2.2, marker="o", ms=6.0, label="AKN 2/1 Yukawa (Γ)")
    ax3.plot(ms, aq, color=C_AMBER, lw=2.2, marker="s", ms=5.5, label="AKN 2/1 QED (q001)")
    ax3.plot(ms, cy, color=C_EMERALD, lw=2.0, marker="^", ms=6.0, label="Cubic 5³ Yukawa (Γ)")
    ax3.plot(ms, cq, color=C_CRIMSON, lw=2.0, marker="D", ms=5.2, label="Cubic 5³ QED (q001)")

    ax3.text(1.23, EXACT_COLLINS_YUK + 0.00035, r"Cont. $+1/(24\pi^2)$", color=C_CYAN, fontsize=7.6, ha="right", va="bottom")
    ax3.text(1.23, EXACT_COLLINS_QED - 0.00035, r"Cont. $+1/(30\pi^2)$", color=C_AMBER, fontsize=7.6, ha="right", va="top")
    ax3.set_xlim(0.25, 1.25)
    ax3.set_ylim(-0.0178, 0.0074)
    ax3.legend(
        loc="upper left",
        facecolor="#0b1120",
        edgecolor="#334155",
        fontsize=8.1,
        labelcolor=TXT_MAIN,
        ncol=2,
    )

    badge3 = (
        f"Ward m_γ² Decay (1×1×1 → 3×3×3):\n"
        f"  AKN 2/1 : {akn21['ward_1x1x1']:+.2e} → {akn21['ward_3x3x3']:+.2e} ({akn21['ward_decay_ratio']:.0f}×)\n"
        f"  Cubic 5³: {cub5['ward_1x1x1']:+.2e} → {cub5['ward_3x3x3']:+.2e} ({cub5['ward_decay_ratio']:.0f}×)\n"
        f"Plateau SME |κ̃_tr| (e² = 4π/137.036):\n"
        f"  AKN 2/1  (m=0.60): {akn21['kappa_tr_m060']:.2e}\n"
        f"  Cubic 5³ (m=0.60): {cub5['kappa_tr_m060']:.2e}"
    )
    ax3.text(
        0.975,
        0.048,
        badge3,
        transform=ax3.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.6,
        family="monospace",
        color=TXT_MAIN,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # --- Panel 4: Exp P5-4 Bare-Metal Finite-Tick Bandwidth Matching ---
    ax4 = axes[1, 1]
    _style_ax(
        ax4,
        "Exp P5-4: Bare-Metal Finite-Tick Bandwidth Matching (m = 0.60, 3×3×3)",
        r"Euclidean Temporal Cutoff  $\Omega_t = \pi / \Delta t$",
        r"1-Loop Speed Shift  $\delta c^2 / g^2$ or $\delta c^2 / e^2$",
    )
    oms = np.array(akn21["omega_t_grid"], dtype=np.float64)
    x_inf = 23.0
    x_div = 18.0
    ax4.set_xscale("log")
    ax4.axhline(0.0, color="#64748b", lw=1.0)
    ax4.axvline(x_div, color="#475569", lw=1.0, ls=":", alpha=0.9)

    ax4.plot(oms, akn21["tick_yuk"], color=C_CYAN, lw=2.2, marker="o", ms=5.5, label="AKN 2/1 Yukawa")
    ax4.plot(oms, akn21["tick_qed"], color=C_AMBER, lw=2.2, marker="s", ms=5.0, label="AKN 2/1 QED")
    ax4.plot(oms, cub5["tick_yuk"], color=C_EMERALD, lw=2.0, marker="^", ms=5.5, label="Cubic 5³ Yukawa")
    ax4.plot(oms, cub5["tick_qed"], color=C_CRIMSON, lw=2.0, marker="D", ms=4.8, label="Cubic 5³ QED")

    # Rightmost Omega_t = inf continuous-time markers
    ax4.scatter([x_inf], [akn21["mass_yuk"][0.60]], color=C_CYAN, s=55, marker="o", edgecolors=TXT_MAIN, linewidths=0.7, zorder=6)
    ax4.scatter([x_inf], [akn21["mass_qed"][0.60]], color=C_AMBER, s=50, marker="s", edgecolors=TXT_MAIN, linewidths=0.7, zorder=6)
    ax4.scatter([x_inf], [cub5["mass_yuk"][0.60]], color=C_EMERALD, s=55, marker="^", edgecolors=TXT_MAIN, linewidths=0.7, zorder=6)
    ax4.scatter([x_inf], [cub5["mass_qed"][0.60]], color=C_CRIMSON, s=48, marker="D", edgecolors=TXT_MAIN, linewidths=0.7, zorder=6)

    ry = akn21["tick_roots"]["yuk"]
    if bool(ry["root_found"]):
        om_star = float(ry["omega_star"])
        ax4.scatter([om_star], [0.0], color=C_CYAN, s=155, marker="*", edgecolors="#0b1120", linewidths=0.6, zorder=7)
        ax4.annotate(
            f"AKN Yukawa root\nΩ_t* = {om_star:.3f}",
            xy=(om_star, 0.0),
            xytext=(om_star * 0.48, 0.00205),
            color=C_CYAN,
            fontsize=8.2,
            fontweight="bold",
            ha="center",
            arrowprops=dict(arrowstyle="->", color=C_CYAN, lw=1.2),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0b1120", edgecolor=C_CYAN, alpha=0.88),
        )

    ax4.set_xticks([1.5, 2.2, 3.0, 4.0, 5.5, 8.0, 14.0, x_inf])
    ax4.set_xticklabels(["1.5", "2.2", "3.0", "4.0", "5.5", "8.0", "14", "∞"])
    ax4.set_xlim(1.3, 28.0)
    ax4.set_ylim(-0.0205, 0.0044)
    ax4.legend(loc="lower right", facecolor="#0b1120", edgecolor="#334155", fontsize=8.4, labelcolor=TXT_MAIN)

    badge4 = (
        f"Discrete Tick-Rate Wall:\n"
        f"  AKN 2/1 Yuk: crosses 0 at Ω_t*={float(ry['omega_star']):.3f}\n"
        f"  AKN 2/1 QED: < 0 for ALL Ω_t (no root)\n"
        f"  Cubic 5³   : Yuk & QED < 0 for ALL Ω_t"
    )
    ax4.text(
        0.025,
        0.038,
        badge4,
        transform=ax4.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.5,
        family="monospace",
        color=TXT_MAIN,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_benchmark() -> None:
    t_start = time.perf_counter()
    print("=" * 88)
    print("PILLAR 5 BENCHMARK: 3D PREFERRED-FRAME 1-LOOP AUDIT (HYBRID-WHITNEY AKN VS. CUBIC)")
    print("=" * 88)

    out_dir = _REPO_ROOT / "outputs" / "whitney"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_checked = _assert_zero_fft(
        [_REPO_ROOT / "engines" / "preferred_frame_loop_akn.py", _REPO_ROOT / "benchmarks" / "whitney" / "test_pillar5_loop_audit.py"]
    )
    print(f"[0] Zero-FFT AST audit clean ({n_checked} files)")

    # --- Exp P5-1: Continuum Collins et al. (PRL 2004) ---
    cont = run_continuum_collins_audit()
    lam80 = cont["lam_rows"][-1]
    eta_y = float(cont["eta_star_yuk"])
    eta_q = float(cont["eta_star_qed"])
    print("\n[1] Exp P5-1 Continuum Collins et al. (PRL 2004):")
    for r in cont["lam_rows"]:
        print(
            f"    Lam/m={r['lam_over_m']:4.0f} (inf): Yuk={r['dc2_yuk']:+.8f} (err={r['err_yuk']:+.2e}) | "
            f"QED={r['dc2_qed']:+.8f} (err={r['err_qed']:+.2e})"
        )
    print(
        f"    Finite-tick roots (Lam/m=40): eta*_Yuk={eta_y:.8f}, eta*_QED={eta_q:.8f} | "
        f"Yuk(eta*_QED)={cont['yuk_at_eta_qed']:+.8f}, QED(eta*_Yuk)={cont['qed_at_eta_yuk']:+.8f}"
    )

    assert abs(lam80["dc2_yuk"] - EXACT_COLLINS_YUK) < 5e-6
    assert abs(lam80["dc2_qed"] - EXACT_COLLINS_QED) < 5e-6
    assert 0.815 < eta_y < 0.828
    assert 0.852 < eta_q < 0.864
    assert float(cont["yuk_at_eta_qed"]) > 2.0e-4
    assert float(cont["qed_at_eta_yuk"]) < -1.5e-4

    # --- Build complexes & verify exact Bloch-Whitney invariants ---
    akn21_cx = PeriodicBlochWhitneyAKN(1, 2)
    cub5_cx = PeriodicBlochCubic(5, whitney=True)
    print(f"\n[2] Startup Bloch-Whitney Invariant Checks:")
    inv_akn = verify_bloch_invariants(akn21_cx, m_chk=0.60)
    inv_cub = verify_bloch_invariants(cub5_cx, m_chk=0.60)
    for label, inv in (("AKN_2/1", inv_akn), ("Cubic_5^3", inv_cub)):
        print(
            f"    {label:9s} | d1d0={inv['nilp_d1d0']:.2e} d2d1={inv['nilp_d2d1']:.2e} | "
            f"td1td0={inv['ortho_td1d0']:.2e} td2td1={inv['ortho_td2d1']:.2e} | "
            f"Bloch={inv['bloch_err']:.2e} | DK={inv['dk_grad_err']:.2e} | "
            f"Inv={inv['inv_sym_err']:.2e} | EuclDiff=({inv['eucl_qed_diff']:.2e},{inv['eucl_yuk_diff']:.2e})"
        )
        assert inv["nilp_d1d0"] < 1e-14 and inv["nilp_d2d1"] < 1e-14
        assert inv["ortho_td1d0"] < 1e-12 and inv["ortho_td2d1"] < 1e-12
        assert inv["bloch_err"] < 1e-12
        assert inv["dk_grad_err"] < 1e-6
        assert inv["inv_sym_err"] < 1e-11
        assert inv["eucl_qed_diff"] < 1e-5 and inv["eucl_yuk_diff"] < 1e-5

    # --- Exps P5-2, P5-3, P5-4 on 3x3x3 supercells ---
    print("\n[3] Single-pass 3x3x3 supercell audits (AKN 2/1 & Cubic 5^3)...")
    akn21 = run_supercell_3x3x3_audit(akn21_cx)
    cub5 = run_supercell_3x3x3_audit(cub5_cx)

    for res in (akn21, cub5):
        print(f"    --- {res['name']} (L_eff={res['L_eff']:.4f}, runtime={res['runtime_s']:.2f}s) ---")
        print(
            f"      Ward m_gamma^2: 1x1x1={res['ward_1x1x1']:+.3e} -> 3x3x3={res['ward_3x3x3']:+.3e} "
            f"(decay={res['ward_decay_ratio']:.1f}x)"
        )
        g_str = ", ".join(f"{k}={v:+.7f}" for k, v in res["geom_dc2"].items())
        print(f"      6-geom (m=0.60): {g_str}")
        print(
            f"      (110) biref: m=0.60 -> {res['biref_110']:.7f} ({res['biref_110_pct']:.2f}%) | "
            f"m=1.20 -> {res['biref_110_m120']:.7f} ({res['biref_110_m120_pct']:.2f}%) | "
            f"6g spread={res['spread_6g']:.7f}"
        )
        m_str = ", ".join(f"m={m:.2f}: Y={res['mass_yuk'][m]:+.6f}/Q={res['mass_qed'][m]:+.6f}" for m in sorted(res["mass_yuk"]))
        print(f"      Mass sweep: {m_str}")
        print(f"      SME |kappa_tr| (e^2=4pi/137): m=0.30->{res['kappa_tr_m030']:.3e}, m=0.60->{res['kappa_tr_m060']:.3e}, m=1.20->{res['kappa_tr_m120']:.3e}")
        print(f"      Tick roots: Yuk={res['tick_roots']['yuk']} | QED={res['tick_roots']['qed']}")

    # Assertions for Exps P5-2, P5-3, P5-4
    assert akn21["ward_decay_ratio"] > 300.0 and abs(akn21["ward_3x3x3"]) < 5e-5
    assert cub5["ward_decay_ratio"] > 5000.0 and abs(cub5["ward_3x3x3"]) < 5e-5
    assert cub5["biref_110_m120"] < 2e-6

    assert abs(akn21["mass_qed"][0.60]) > 1e-3 and abs(akn21["mass_qed"][1.20]) > 8e-4
    assert abs(cub5["mass_qed"][0.60]) > 1e-3 and abs(cub5["mass_qed"][1.20]) > 8e-4
    assert akn21["mass_yuk"][1.20] > 2.5e-3
    assert cub5["mass_yuk"][0.30] < -1.0e-2
    assert akn21["kappa_tr_m060"] > 5e-5

    ry_akn = akn21["tick_roots"]["yuk"]
    rq_akn = akn21["tick_roots"]["qed"]
    ry_cub = cub5["tick_roots"]["yuk"]
    rq_cub = cub5["tick_roots"]["qed"]
    assert bool(ry_akn["root_found"]) and 4.5 < float(ry_akn["omega_star"]) < 7.5
    assert abs(float(ry_akn["residual"])) < 1e-7
    assert not bool(rq_akn["root_found"]) and all(v < -1e-3 for v in akn21["tick_qed"])
    assert not bool(ry_cub["root_found"]) and not bool(rq_cub["root_found"])
    assert all(v < 0.0 for v in cub5["tick_yuk"]) and all(v < 0.0 for v in cub5["tick_qed"])

    # --- Large-volume kb = 0 audit: AKN 3/2 vs Cubic 8^3 ---
    print("\n[4] Large-volume kb=0 audit (AKN 3/2 vs Cubic 8^3)...")
    akn32_cx = PeriodicBlochWhitneyAKN(2, 3)
    cub8_cx = PeriodicBlochCubic(8, whitney=True)
    akn32 = run_kb0_large_audit(akn32_cx, m_ref=0.60)
    cub8 = run_kb0_large_audit(cub8_cx, m_ref=0.60)
    for res in (akn32, cub8):
        print(
            f"    {res['name']:18s} | N_tot={res['N_tot']:4d} L={res['L_box']:.4f} | "
            f"001={res['geom_dc2']['q001_E100']:+.7f} 110z={res['geom_dc2']['q110_E001']:+.7f} "
            f"110xy={res['geom_dc2']['q110_E1m10']:+.7f} | biref={res['biref_110']:.7f} ({res['biref_110_pct']:.2f}%) "
            f"in {res['runtime_s']:.2f}s"
        )
    casimir_ratio = cub8["biref_110"] / max(akn32["biref_110"], 1e-18)
    print(f"    Finite-torus kb=0 ratio biref(Cub8) / biref(AKN3/2) = {casimir_ratio:.4f}")
    assert 0.5 < casimir_ratio < 1.5

    # --- Export 3 Audited Finite CSVs ---
    summary_rows: list[dict[str, object]] = [
        {"section": "Audit", "metric": "zero_fft_files_clean", "value": float(n_checked), "unit_or_ref": "files", "notes": "AST audit passed"},
        {"section": "P5-1", "metric": "exact_collins_yukawa", "value": EXACT_COLLINS_YUK, "unit_or_ref": "1/(24*pi^2)", "notes": "PRL 93, 191301 (2004)"},
        {"section": "P5-1", "metric": "exact_collins_qed", "value": EXACT_COLLINS_QED, "unit_or_ref": "1/(30*pi^2)", "notes": "PRL 93, 191301 (2004)"},
        {"section": "P5-1", "metric": "continuum_yuk_lam80", "value": lam80["dc2_yuk"], "unit_or_ref": "dc2/g^2", "notes": f"err={lam80['err_yuk']:+.2e}"},
        {"section": "P5-1", "metric": "continuum_qed_lam80", "value": lam80["dc2_qed"], "unit_or_ref": "dc2/e^2", "notes": f"err={lam80['err_qed']:+.2e}"},
        {"section": "P5-1", "metric": "eta_star_yuk_lam40", "value": eta_y, "unit_or_ref": "Omega_t/Lambda", "notes": "brentq root"},
        {"section": "P5-1", "metric": "eta_star_qed_lam40", "value": eta_q, "unit_or_ref": "Omega_t/Lambda", "notes": "brentq root"},
        {"section": "P5-1", "metric": "yuk_residual_at_eta_qed", "value": float(cont["yuk_at_eta_qed"]), "unit_or_ref": "dc2/g^2", "notes": "multi-sector wall"},
        {"section": "P5-1", "metric": "qed_residual_at_eta_yuk", "value": float(cont["qed_at_eta_yuk"]), "unit_or_ref": "dc2/e^2", "notes": "multi-sector wall"},
        {"section": "Invariants", "metric": "akn21_bloch_periodicity_err", "value": inv_akn["bloch_err"], "unit_or_ref": "<1e-12", "notes": "E(Gx)-E(0)"},
        {"section": "Invariants", "metric": "cub5_bloch_periodicity_err", "value": inv_cub["bloch_err"], "unit_or_ref": "<1e-12", "notes": "E(Gx)-E(0)"},
        {"section": "Invariants", "metric": "akn21_nilp_d1d0", "value": inv_akn["nilp_d1d0"], "unit_or_ref": "<1e-14", "notes": "raw coboundary"},
        {"section": "Invariants", "metric": "akn21_nilp_d2d1", "value": inv_akn["nilp_d2d1"], "unit_or_ref": "<1e-14", "notes": "raw coboundary"},
        {"section": "Invariants", "metric": "akn21_ortho_td1td0", "value": inv_akn["ortho_td1d0"], "unit_or_ref": "<1e-12", "notes": "Whitney orthonormal"},
        {"section": "Invariants", "metric": "akn21_ortho_td2td1", "value": inv_akn["ortho_td2d1"], "unit_or_ref": "<1e-12", "notes": "Whitney orthonormal"},
        {"section": "Invariants", "metric": "akn21_dk_grad_err", "value": inv_akn["dk_grad_err"], "unit_or_ref": "<1e-6", "notes": "Daleckii-Krein vs FD"},
        {"section": "Invariants", "metric": "akn21_inversion_sym_err", "value": inv_akn["inv_sym_err"], "unit_or_ref": "<1e-11", "notes": "dc2(+kb)-dc2(-kb)"},
        {"section": "Invariants", "metric": "akn21_eucl_vs_cont_qed_diff", "value": inv_akn["eucl_qed_diff"], "unit_or_ref": "<1e-5", "notes": "Omega_t=1e4 vs inf"},
        {"section": "Invariants", "metric": "akn21_eucl_vs_cont_yuk_diff", "value": inv_akn["eucl_yuk_diff"], "unit_or_ref": "<1e-5", "notes": "Omega_t=1e4 vs inf"},
        {"section": "Invariants", "metric": "cub5_dk_grad_err", "value": inv_cub["dk_grad_err"], "unit_or_ref": "<1e-6", "notes": "Kronecker-DK vs FD"},
        {"section": "Invariants", "metric": "cub5_inversion_sym_err", "value": inv_cub["inv_sym_err"], "unit_or_ref": "<1e-11", "notes": "dc2(+kb)-dc2(-kb)"},
        {"section": "Invariants", "metric": "cub5_eucl_vs_cont_qed_diff", "value": inv_cub["eucl_qed_diff"], "unit_or_ref": "<1e-5", "notes": "Omega_t=1e4 vs inf"},
        {"section": "Invariants", "metric": "cub5_eucl_vs_cont_yuk_diff", "value": inv_cub["eucl_yuk_diff"], "unit_or_ref": "<1e-5", "notes": "Omega_t=1e4 vs inf"},
        {"section": "P5-2", "metric": "akn21_ward_1x1x1", "value": akn21["ward_1x1x1"], "unit_or_ref": "m_gamma^2", "notes": "m=0.60"},
        {"section": "P5-2", "metric": "akn21_ward_3x3x3", "value": akn21["ward_3x3x3"], "unit_or_ref": "m_gamma^2", "notes": f"decay={akn21['ward_decay_ratio']:.1f}x"},
        {"section": "P5-2", "metric": "akn21_ward_decay_ratio", "value": akn21["ward_decay_ratio"], "unit_or_ref": "ratio", "notes": "1x1x1 / 3x3x3"},
        {"section": "P5-2", "metric": "cub5_ward_1x1x1", "value": cub5["ward_1x1x1"], "unit_or_ref": "m_gamma^2", "notes": "m=0.60"},
        {"section": "P5-2", "metric": "cub5_ward_3x3x3", "value": cub5["ward_3x3x3"], "unit_or_ref": "m_gamma^2", "notes": f"decay={cub5['ward_decay_ratio']:.1f}x"},
        {"section": "P5-2", "metric": "cub5_ward_decay_ratio", "value": cub5["ward_decay_ratio"], "unit_or_ref": "ratio", "notes": "1x1x1 / 3x3x3"},
        {"section": "P5-2", "metric": "akn21_biref_110_m060", "value": akn21["biref_110"], "unit_or_ref": "dc2/e^2", "notes": f"{akn21['biref_110_pct']:.2f}% of |mean|"},
        {"section": "P5-2", "metric": "cub5_biref_110_m060", "value": cub5["biref_110"], "unit_or_ref": "dc2/e^2", "notes": f"{cub5['biref_110_pct']:.2f}% of |mean|"},
        {"section": "P5-2", "metric": "akn21_biref_110_m120", "value": akn21["biref_110_m120"], "unit_or_ref": "dc2/e^2", "notes": f"{akn21['biref_110_m120_pct']:.2f}% phason offset"},
        {"section": "P5-2", "metric": "cub5_biref_110_m120", "value": cub5["biref_110_m120"], "unit_or_ref": "dc2/e^2", "notes": "O_h rank-2 isotropy"},
        {"section": "P5-2", "metric": "akn21_spread_6g_m060", "value": akn21["spread_6g"], "unit_or_ref": "dc2/e^2", "notes": f"CV={akn21['cv_6g_pct']:.2f}%"},
        {"section": "P5-2", "metric": "cub5_spread_6g_m060", "value": cub5["spread_6g"], "unit_or_ref": "dc2/e^2", "notes": f"CV={cub5['cv_6g_pct']:.2f}%"},
        {"section": "P5-2", "metric": "akn32_kb0_biref_110", "value": akn32["biref_110"], "unit_or_ref": "dc2/e^2", "notes": f"L=7.2068, {akn32['biref_110_pct']:.2f}%"},
        {"section": "P5-2", "metric": "cub8_kb0_biref_110", "value": cub8["biref_110"], "unit_or_ref": "dc2/e^2", "notes": f"L=8.0000, {cub8['biref_110_pct']:.2f}%"},
        {"section": "P5-2", "metric": "kb0_biref_ratio_cub8_over_akn32", "value": casimir_ratio, "unit_or_ref": "ratio", "notes": "finite-torus Casimir exp(-mL)"},
        {"section": "P5-3", "metric": "akn21_yuk_m030", "value": akn21["mass_yuk"][0.30], "unit_or_ref": "dc2/g^2", "notes": "m*L_eff=4.01"},
        {"section": "P5-3", "metric": "akn21_qed_m030", "value": akn21["mass_qed"][0.30], "unit_or_ref": "dc2/e^2", "notes": "m*L_eff=4.01"},
        {"section": "P5-3", "metric": "akn21_yuk_m060", "value": akn21["mass_yuk"][0.60], "unit_or_ref": "dc2/g^2", "notes": "plateau"},
        {"section": "P5-3", "metric": "akn21_qed_m060", "value": akn21["mass_qed"][0.60], "unit_or_ref": "dc2/e^2", "notes": "non-decoupling plateau"},
        {"section": "P5-3", "metric": "akn21_kappa_tr_m060", "value": akn21["kappa_tr_m060"], "unit_or_ref": "SME |k_tr|", "notes": f"e^2={E2_QED:.6f}"},
        {"section": "P5-3", "metric": "cub5_yuk_m030", "value": cub5["mass_yuk"][0.30], "unit_or_ref": "dc2/g^2", "notes": "negative across m"},
        {"section": "P5-3", "metric": "cub5_qed_m030", "value": cub5["mass_qed"][0.30], "unit_or_ref": "dc2/e^2", "notes": "m*L_eff=4.50"},
        {"section": "P5-3", "metric": "cub5_yuk_m060", "value": cub5["mass_yuk"][0.60], "unit_or_ref": "dc2/g^2", "notes": "negative across m"},
        {"section": "P5-3", "metric": "cub5_qed_m060", "value": cub5["mass_qed"][0.60], "unit_or_ref": "dc2/e^2", "notes": "non-decoupling plateau"},
        {"section": "P5-3", "metric": "cub5_kappa_tr_m060", "value": cub5["kappa_tr_m060"], "unit_or_ref": "SME |k_tr|", "notes": f"e^2={E2_QED:.6f}"},
        {"section": "P5-4", "metric": "akn21_yuk_omega_star", "value": float(ry_akn["omega_star"]), "unit_or_ref": "Omega_t", "notes": f"found={ry_akn['root_found']}, res={float(ry_akn['residual']):+.2e}"},
        {"section": "P5-4", "metric": "akn21_qed_root_found", "value": 1.0 if bool(rq_akn["root_found"]) else 0.0, "unit_or_ref": "bool", "notes": "strictly <0 all Omega_t"},
        {"section": "P5-4", "metric": "cub5_yuk_root_found", "value": 1.0 if bool(ry_cub["root_found"]) else 0.0, "unit_or_ref": "bool", "notes": "strictly <0 all Omega_t"},
        {"section": "P5-4", "metric": "cub5_qed_root_found", "value": 1.0 if bool(rq_cub["root_found"]) else 0.0, "unit_or_ref": "bool", "notes": "strictly <0 all Omega_t"},
    ]
    n_sum = _write_and_audit_csv(
        out_dir / "pillar5_loop_summary.csv",
        ["section", "metric", "value", "unit_or_ref", "notes"],
        summary_rows,
    )

    bm_rows: list[dict[str, object]] = []
    for exp_tag, res in (
        ("P5-2_AKN_2/1_3x3x3", akn21),
        ("P5-2_Cubic_5^3_3x3x3", cub5),
    ):
        for lbl, val in res["geom_dc2"].items():
            bm_rows.append(
                {
                    "experiment": exp_tag,
                    "lattice": res["name"],
                    "L_eff": res["L_eff"],
                    "sector": "QED",
                    "geometry_or_axis": lbl,
                    "mass": res["m_ref"],
                    "dc2": val,
                    "sme_kappa_tr": 0.5 * E2_QED * abs(val),
                }
            )
        for lbl, val in res["geom_dc2_m120"].items():
            bm_rows.append(
                {
                    "experiment": f"{exp_tag}_m120",
                    "lattice": res["name"],
                    "L_eff": res["L_eff"],
                    "sector": "QED",
                    "geometry_or_axis": lbl,
                    "mass": 1.20,
                    "dc2": val,
                    "sme_kappa_tr": 0.5 * E2_QED * abs(val),
                }
            )
    for exp_tag, res in (
        ("P5-2_AKN_3/2_kb0", akn32),
        ("P5-2_Cubic_8^3_kb0", cub8),
    ):
        for lbl, val in res["geom_dc2"].items():
            bm_rows.append(
                {
                    "experiment": exp_tag,
                    "lattice": res["name"],
                    "L_eff": res["L_box"],
                    "sector": "QED",
                    "geometry_or_axis": lbl,
                    "mass": res["m_ref"],
                    "dc2": val,
                    "sme_kappa_tr": 0.5 * E2_QED * abs(val),
                }
            )
    for res in (akn21, cub5):
        for m_val in sorted(res["mass_yuk"].keys()):
            bm_rows.append(
                {
                    "experiment": "P5-3_mass_sweep",
                    "lattice": res["name"],
                    "L_eff": res["L_eff"],
                    "sector": "Yukawa",
                    "geometry_or_axis": "q001_Gamma",
                    "mass": m_val,
                    "dc2": res["mass_yuk"][m_val],
                    "sme_kappa_tr": 0.0,
                }
            )
            bm_rows.append(
                {
                    "experiment": "P5-3_mass_sweep",
                    "lattice": res["name"],
                    "L_eff": res["L_eff"],
                    "sector": "QED",
                    "geometry_or_axis": "q001_E100",
                    "mass": m_val,
                    "dc2": res["mass_qed"][m_val],
                    "sme_kappa_tr": 0.5 * E2_QED * abs(res["mass_qed"][m_val]),
                }
            )
    n_bm = _write_and_audit_csv(
        out_dir / "pillar5_birefringence_and_mass.csv",
        ["experiment", "lattice", "L_eff", "sector", "geometry_or_axis", "mass", "dc2", "sme_kappa_tr"],
        bm_rows,
    )

    ct_rows: list[dict[str, object]] = []
    for r in cont["lam_rows"]:
        ct_rows.append(
            {
                "experiment": "P5-1A_continuum_lam",
                "system": "Continuum_inf_time",
                "param_name": "lam_over_m",
                "param_value": r["lam_over_m"],
                "dc2_yuk": r["dc2_yuk"],
                "dc2_qed": r["dc2_qed"],
                "notes": "Omega_t=inf",
            }
        )
    for r in cont["eta_rows"]:
        ct_rows.append(
            {
                "experiment": "P5-1B_continuum_eta",
                "system": "Continuum_Lam40",
                "param_name": "eta",
                "param_value": r["eta"],
                "dc2_yuk": r["dc2_yuk"],
                "dc2_qed": r["dc2_qed"],
                "notes": "Omega_t=eta*Lambda",
            }
        )
    for res in (akn21, cub5):
        for om, vy, vq in zip(res["omega_t_grid"], res["tick_yuk"], res["tick_qed"]):
            ct_rows.append(
                {
                    "experiment": "P5-4_bare_metal_tick",
                    "system": res["name"],
                    "param_name": "omega_t",
                    "param_value": om,
                    "dc2_yuk": vy,
                    "dc2_qed": vq,
                    "notes": "m=0.60, 3x3x3",
                }
            )
        ct_rows.append(
            {
                "experiment": "P5-4_bare_metal_inf_ref",
                "system": res["name"],
                "param_name": "omega_t_inf_sentinel",
                "param_value": 1e4,
                "dc2_yuk": res["mass_yuk"][0.60],
                "dc2_qed": res["mass_qed"][0.60],
                "notes": "exact continuous-time limit (Omega_t=inf)",
            }
        )
    n_ct = _write_and_audit_csv(
        out_dir / "pillar5_continuum_and_tick_matching.csv",
        ["experiment", "system", "param_name", "param_value", "dc2_yuk", "dc2_qed", "notes"],
        ct_rows,
    )

    fig_path = out_dir / "pillar5_preferred_frame_loop_audit.png"
    _render_figure(fig_path, cont, akn21, cub5, akn32, cub8)

    elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 88)
    print(
        f"PILLAR 5 COMPLETE in {elapsed:.2f}s | CSV rows: ({n_sum}, {n_bm}, {n_ct}) finite | "
        f"Figure: {fig_path.name}"
    )
    print("=" * 88)


if __name__ == "__main__":
    run_benchmark()
