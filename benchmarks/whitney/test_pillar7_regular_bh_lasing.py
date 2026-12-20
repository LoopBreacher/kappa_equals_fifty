r"""Pillar 7 Benchmark — 3D AKN Regular BH Lasing, Pauli Quenching, Blueshift & Core Erosion.

Runs for the Hybrid-Whitney suite with zero FFT imports and zero edits to ``v1.0`` or Pillars 1-6.
Exports 5 strictly rectangular zero-NaN CSVs and 1 four-panel dark-theme diagnostic figure to ``outputs/whitney/``.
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
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.regular_bh_laser_akn import (  # noqa: E402
    AKNBosonicRiverEngine,
    AKNFermionicRiverEngine,
    build_matched_cubic_bar,
    build_rotated_cubic_bar,
    hayward_horizon_params,
    hayward_river,
    sech_horizon_params,
)
from engines.whitney_hawking_dirac_sea import FastPrunedAKNBar  # noqa: E402

_OUT_DIR = _REPO_ROOT / "outputs" / "whitney"
_SUMMARY_CSV = _OUT_DIR / "pillar7_regular_bh_summary.csv"
_STAB_CSV = _OUT_DIR / "pillar7_stability_phase_diagram.csv"
_LASE_CSV = _OUT_DIR / "pillar7_lasing_vs_pauli.csv"
_BLUE_CSV = _OUT_DIR / "pillar7_inner_horizon_blueshift.csv"
_BACK_CSV = _OUT_DIR / "pillar7_local_backreaction.csv"
_OLD_CSVS = (
    _OUT_DIR / "pillar7_stability_and_blueshift.csv",
    _OUT_DIR / "pillar7_lasing_vs_pauli_and_erosion.csv",
)
_FIG_PATH = _OUT_DIR / "pillar7_regular_bh_lasing_audit.png"

_BG_FIG = "#0b1120"
_BG_AX = "#0f172a"
_GRID = "#1e293b"
_TXT = "#e2e8f0"
_MUTED = "#94a3b8"
_CYAN = "#22d3ee"
_AMBER = "#f59e0b"
_EMERALD = "#34d399"
_CRIMSON = "#f43f5e"
_VIOLET = "#a78bfa"


def _audit_zero_fft(paths: list[Path]) -> int:
    """AST-audit modules to verify strictly zero FFT imports or calls."""
    fft_hits = 0
    for p in paths:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "fft" in alias.name.lower():
                        fft_hits += 1
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                if "fft" in mod or any("fft" in a.name.lower() for a in node.names):
                    fft_hits += 1
            elif isinstance(node, ast.Attribute) and node.attr.lower() in ("fft", "rfft", "ifft", "fftn", "rfftn"):
                fft_hits += 1
    assert fft_hits == 0, f"Zero-FFT violation detected: {fft_hits} hits"
    return fft_hits


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    """Write strictly rectangular CSV and verify zero empty, NaN, or Inf cells."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for ri, row in enumerate(rows):
        assert set(row.keys()) == set(fieldnames), f"Schema mismatch in {path.name} row {ri}"
        for k in fieldnames:
            v = row[k]
            assert v is not None and v != "", f"Empty/None cell in {path.name} row {ri} col {k}"
            if isinstance(v, (int, float, np.floating, np.integer)):
                assert math.isfinite(float(v)), f"Non-finite value in {path.name} row {ri} col {k}: {v}"
            elif isinstance(v, str):
                assert v.strip().lower() not in ("nan", "inf", "-inf", "none", "null"), (
                    f"Invalid sentinel string in {path.name} row {ri} col {k}: {v!r}"
                )
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(_BG_AX)
    ax.tick_params(colors=_TXT, labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(True, color=_GRID, linewidth=0.65, alpha=0.85)


def _render_figure(
    v_max_list: list[float],
    p1_lump: list[dict[str, object]],
    p1_cons: list[dict[str, object]],
    hay_lump: list[dict[str, object]],
    hay_cons: list[dict[str, object]],
    mode_prof_lump: tuple[np.ndarray, np.ndarray],
    mode_prof_cons: tuple[np.ndarray, np.ndarray],
    xh_prof: float,
    p2_lump: dict[str, object],
    p2_cons: dict[str, object],
    p2_ferm: dict[str, object],
    p3_akn: dict[str, object],
    p3_rot_cub: dict[str, object],
    p3_cub: dict[str, object],
    p4_runs: dict[float, dict[str, object]],
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.titlecolor": _TXT,
            "axes.labelcolor": _TXT,
            "text.color": _TXT,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.2), facecolor=_BG_FIG)
    fig.subplots_adjust(left=0.065, right=0.935, top=0.89, bottom=0.075, wspace=0.25, hspace=0.28)
    fig.suptitle(
        "Pillar 7 — 3D AKN Regular Black-Hole Lasing vs. Pauli Quenching, "
        "Blueshift Saturation & Core Erosion",
        fontsize=13.5,
        fontweight="bold",
        color=_TXT,
        y=0.955,
    )
    fig.text(
        0.5,
        0.922,
        "Covariant 3+1D Painleve-Gullstrand River (sech w_c = 3.8 & Hayward ell = 2.2)  |  "
        "Single-Component Pruned AKN Bar (face_components = 1, Zero FFTs)",
        ha="center",
        fontsize=9.2,
        color=_MUTED,
    )

    # --- Panel 1: Stability Phase Diagram ---
    ax1 = axes[0, 0]
    _style_ax(ax1)
    vm = np.asarray(v_max_list, dtype=np.float64)
    g_lump = np.asarray([float(r["Gamma_max"]) for r in p1_lump])
    g_cons = np.asarray([float(r["Gamma_max"]) for r in p1_cons])
    g_ferm = np.zeros_like(vm)

    ax1.plot(vm, g_cons, "-o", color=_CRIMSON, lw=2.1, ms=5.0, label="Boson: Consistent Whitney M0 (superluminal)")
    ax1.plot(vm, g_lump, "-s", color=_CYAN, lw=2.1, ms=4.8, label="Boson: Lumped M0 (subluminal)")
    ax1.plot(vm, g_ferm, "-^", color=_EMERALD, lw=2.0, ms=4.8, label="Fermion: Hybrid-Whitney KD (Im=0 exact)")
    ax1.axvline(1.0, color=_AMBER, ls="--", lw=1.3, alpha=0.9, label="Horizon Nucleation (v_max = 1.0)")
    ax1.set_xlim(0.55, 2.12)
    ax1.set_ylim(-0.14, 3.18)
    ax1.set_xlabel(r"Peak River Speed $v_{\max}$")
    ax1.set_ylabel(r"Max Laser Growth Rate $\Gamma_{\max} = \max\,\mathrm{Re}(\lambda)$")
    ax1.set_title("Exp P7-1: Regular BH Stability Phase Diagram", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(loc="upper left", fontsize=7.6, facecolor=_BG_FIG, edgecolor="#334155", framealpha=0.92)

    hay_txt = (
        "Hayward Check (ell = 2.2):\n"
        f"M/M_crit = 0.85: L={float(hay_lump[0]['Gamma_max']):.3f}, C={float(hay_cons[0]['Gamma_max']):.3f}\n"
        f"M/M_crit = 1.40: L={float(hay_lump[1]['Gamma_max']):.4f}, C={float(hay_cons[1]['Gamma_max']):.4f}"
    )
    ax1.text(
        0.47,
        0.13,
        hay_txt,
        transform=ax1.transAxes,
        fontsize=7.3,
        color=_TXT,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": _BG_FIG, "edgecolor": "#475569", "alpha": 0.92},
    )

    # Inset: cavity mode localization at v_max = 1.85
    ins = ax1.inset_axes([0.08, 0.34, 0.39, 0.31])
    ins.set_facecolor(_BG_FIG)
    bx_l, bd_l = mode_prof_lump
    bx_c, bd_c = mode_prof_cons
    ins.axvspan(-xh_prof, xh_prof, color=_AMBER, alpha=0.14, lw=0)
    ins.plot(bx_c, bd_c, color=_CRIMSON, lw=1.35, label="Cons.")
    ins.plot(bx_l, bd_l, color=_CYAN, lw=1.35, label="Lump.")
    ins.axvline(-xh_prof, color=_AMBER, ls=":", lw=0.8)
    ins.axvline(xh_prof, color=_AMBER, ls=":", lw=0.8)
    ins.set_xlim(-14.0, 14.0)
    ins.set_ylim(bottom=0.0)
    ins.set_title(r"Fastest Mode $|\psi(x)|^2$ ($v_{\max}=1.85$)", fontsize=7.0, color=_TXT, pad=3)
    ins.tick_params(colors=_MUTED, labelsize=6.5)
    for sp in ins.spines.values():
        sp.set_color("#475569")

    # --- Panel 2: Bosonic Explosion vs Fermionic Pauli Quenching ---
    ax2 = axes[0, 1]
    _style_ax(ax2)
    t_b = np.asarray(p2_lump["t"], dtype=np.float64)
    eb_l = np.asarray(p2_lump["E_ratio"], dtype=np.float64)
    eb_c = np.asarray(p2_cons["E_ratio"], dtype=np.float64)
    g_l_ref = float(p2_lump["Gamma_max"])
    eb_ref = 0.08 * np.exp(2.0 * g_l_ref * t_b)
    t_f = np.asarray(p2_ferm["t"], dtype=np.float64)
    nf_f = np.asarray(p2_ferm["N_ferm"], dtype=np.float64)
    mo_f = np.asarray(p2_ferm["max_occ"], dtype=np.float64)
    log10_cons_end = float(p2_cons["log10_E_ratio"][-1])  # type: ignore[index]

    ax2.semilogy(t_b, np.maximum(eb_c, 1e-3), color=_CRIMSON, lw=2.2, label="Boson Cons. Whitney E(t)/E0")
    ax2.semilogy(t_b, np.maximum(eb_l, 1e-3), color=_CYAN, lw=2.2, label="Boson Lumped M0 E(t)/E0")
    ax2.semilogy(
        t_b,
        np.maximum(eb_ref, 1e-3),
        "--",
        color=_AMBER,
        lw=1.4,
        alpha=0.9,
        label=rf"Ref $\propto e^{{2\Gamma_{{\max}} t}}$ ($\Gamma={g_l_ref:.4f}$)",
    )
    ax2.semilogy(t_f, np.maximum(nf_f, 1e-3), "-o", color=_EMERALD, lw=1.9, ms=2.8, label="Fermion KD pair count N_ferm(t)")
    ax2.semilogy(t_f, np.maximum(mo_f, 1e-3), "-s", color=_VIOLET, lw=1.6, ms=2.3, label="Fermion max mode occ(t)")
    ax2.axhline(1.0, color="#cbd5e1", ls=":", lw=1.2, label="Hard Pauli Ceiling (occ = 1.0)")
    ax2.set_xlim(0.0, 162.0)
    ax2.set_ylim(2e-2, 5e11)
    ax2.set_xlabel("Time t")
    ax2.set_ylabel("Energy Ratio / Occupation (log scale)")
    ax2.set_title(r"Exp P7-2: Bosonic Laser Runaway vs. Pauli Quenching ($v_{\max}=1.75$)", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(
        loc="upper left",
        bbox_to_anchor=(0.20, 0.80),
        fontsize=7.2,
        facecolor=_BG_FIG,
        edgecolor="#334155",
        framealpha=0.92,
    )
    ax2.annotate(
        rf"Cons. M0 exits frame:" + "\n" + rf"$E(160)/E_0 = 10^{{{log10_cons_end:.1f}}}$",
        xy=(14.0, 2.0e11),
        xytext=(31.0, 1.3e10),
        color=_CRIMSON,
        fontsize=7.6,
        arrowprops={"arrowstyle": "->", "color": _CRIMSON, "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.28", "facecolor": _BG_FIG, "edgecolor": _CRIMSON, "alpha": 0.9},
    )

    # --- Panel 3: Inner-Horizon Blueshift Pileup & Upper Spectral Ceiling ---
    ax3 = axes[1, 0]
    _style_ax(ax3)
    k0_nom = float(p3_akn["k0_nominal"])
    t3_a = np.asarray(p3_akn["t"], dtype=np.float64)
    t3_r = np.asarray(p3_rot_cub["t"], dtype=np.float64)
    t3_c = np.asarray(p3_cub["t"], dtype=np.float64)
    kr_a = np.asarray(p3_akn["k_eff"], dtype=np.float64) / k0_nom
    kr_r = np.asarray(p3_rot_cub["k_eff"], dtype=np.float64) / k0_nom
    kr_c = np.asarray(p3_cub["k_eff"], dtype=np.float64) / k0_nom
    kb_a = float(p3_akn["k_bragg"]) / k0_nom
    kb_c = float(p3_cub["k_bragg"]) / k0_nom

    ax3.plot(t3_a, kr_a, color=_CYAN, lw=2.2, label=r"3D AKN Bar ($N_0=952$)")
    ax3.plot(t3_r, kr_r, color=_EMERALD, lw=2.0, ls="-.", label=r"Rotated 3D Cubic ($N_0=933$)")
    ax3.plot(t3_c, kr_c, color=_AMBER, lw=2.0, label=r"Aligned 3D Cubic ($N_0=1025$)")
    ax3.axhline(kb_a, color=_CYAN, ls=":", lw=1.35, alpha=0.85, label=rf"AKN $k_{{\max}}$ Ceiling ({kb_a:.2f}$\,k_0$)")
    ax3.axhline(kb_c, color=_AMBER, ls=":", lw=1.35, alpha=0.85, label=rf"Cubic $k_{{\max}}$ Ceiling ({kb_c:.2f}$\,k_0$)")
    ax3.set_xlim(0.0, 44.5)
    ax3.set_ylim(0.5, 12.8)
    ax3.set_xlabel("Time t")
    ax3.set_ylabel(r"Normalized Local Wavenumber $k_{\mathrm{eff}}(t) / k_0$")
    ax3.set_title(r"Exp P7-3: 3-Way Blueshift & Spectral Ceiling $k_{\max}$ ($k_0=0.45$)", fontsize=10.2, fontweight="bold", pad=8)
    ax3.legend(loc="upper left", fontsize=7.2, facecolor=_BG_FIG, edgecolor="#334155", framealpha=0.92)

    txt3 = (
        "Peak Blueshift & Transverse Leakage:\n"
        f"AKN       k_pk/k0 = {float(p3_akn['k_peak'])/k0_nom:.2f}x ({float(p3_akn['k_peak'])/float(p3_akn['k_bragg']):.3f} k_max), f_perp={float(p3_akn['f_perp_max'])*100:.2f}%\n"
        f"Rot. Cub. k_pk/k0 = {float(p3_rot_cub['k_peak'])/k0_nom:.2f}x ({float(p3_rot_cub['k_peak'])/float(p3_rot_cub['k_bragg']):.3f} k_max), f_perp={float(p3_rot_cub['f_perp_max'])*100:.2f}%\n"
        f"Aln. Cub. k_pk/k0 = {float(p3_cub['k_peak'])/k0_nom:.2f}x ({float(p3_cub['k_peak'])/float(p3_cub['k_bragg']):.3f} k_max), f_perp={float(p3_cub['f_perp_max'])*100:.2f}%"
    )
    ax3.text(
        0.025,
        0.56,
        txt3,
        transform=ax3.transAxes,
        fontsize=6.5,
        color=_TXT,
        va="center",
        ha="left",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": _BG_FIG, "edgecolor": "#475569", "alpha": 0.92},
    )

    # --- Panel 4: First-Principles Local 3+1D PG + lam*phi^4 Back-Reaction ---
    ax4 = axes[1, 1]
    _style_ax(ax4)
    ax4r = ax4.twinx()
    ax4r.tick_params(colors=_TXT, labelsize=8.5)
    for sp in ax4r.spines.values():
        sp.set_color("#334155")

    r_lin = p4_runs["linear_static"]
    r_pg = p4_runs["pg_metric_only"]
    r_l4 = p4_runs["lam4_only"]
    r_c05 = p4_runs["pg_plus_lam4_005"]
    r_c15 = p4_runs["pg_plus_lam4_015"]

    l1, = ax4.semilogy(r_lin["t"], np.maximum(r_lin["E_cav"], 1e-3), color=_CRIMSON, lw=2.0, label=r"$E_{\mathrm{cav}}$: Linear $(0, 0)$")
    l2, = ax4.semilogy(r_pg["t"], np.maximum(r_pg["E_cav"], 1e-3), color=_AMBER, lw=2.0, label=r"$E_{\mathrm{cav}}$: PG only $(0.01, 0)$")
    ax4.semilogy([r_pg["t"][-1]], [r_pg["E_cav"][-1]], "X", color=_AMBER, ms=7.0, zorder=6)  # type: ignore[index]
    l3, = ax4.semilogy(r_l4["t"], np.maximum(r_l4["E_cav"], 1e-3), color=_VIOLET, lw=1.9, label=r"$E_{\mathrm{cav}}$: $\lambda\phi^4$ only $(0, 0.05)$")
    l4, = ax4.semilogy(r_c05["t"], np.maximum(r_c05["E_cav"], 1e-3), color=_CYAN, lw=2.0, label=r"$E_{\mathrm{cav}}$: PG+$\lambda\phi^4$ $(0.01, 0.05)$")
    l5, = ax4.semilogy(r_c15["t"], np.maximum(r_c15["E_cav"], 1e-3), color=_EMERALD, lw=2.0, label=r"$E_{\mathrm{cav}}$: PG+$\lambda\phi^4$ $(0.01, 0.15)$")

    l6, = ax4r.plot(r_pg["t"], r_pg["v_peak"], "--", color=_AMBER, lw=1.6, alpha=0.95, label=r"$v_{\mathrm{pk}}$: PG only (infl.)")
    l7, = ax4r.plot(r_c05["t"], r_c05["v_peak"], "--", color=_CYAN, lw=1.6, alpha=0.95, label=r"$v_{\mathrm{pk}}$: PG+$\lambda\phi^4$ $(0.05)$")
    l8 = ax4r.axhline(1.75, color="#cbd5e1", ls=":", lw=1.1, alpha=0.75, label=r"$v_{\mathrm{peak}}(0) = 1.75$")

    ax4.set_xlim(0.0, 202.0)
    ax4.set_ylim(2e-1, 1e11)
    ax4r.set_ylim(1.45, 3.30)
    ax4.set_xlabel("Time t")
    ax4.set_ylabel(r"Cavity Energy $E_{\mathrm{cav}}(t)$ (log scale)")
    ax4r.set_ylabel(r"Peak River Speed $v_{\mathrm{peak}}(t)$", color=_TXT)
    ax4.set_title(r"Exp P7-4: Local 3+1D PG + $\lambda\phi^4$ Back-Reaction", fontsize=10.5, fontweight="bold", pad=8)

    lines = [l1, l2, l3, l4, l5, l6, l7, l8]
    labels = [ln.get_label() for ln in lines]
    ax4.legend(lines, labels, loc="upper left", fontsize=6.5, facecolor=_BG_FIG, edgecolor="#334155", framealpha=0.92, ncol=1)

    supp_05 = float(r_lin["E_cav"][-1]) / max(float(r_c05["E_cav"][-1]), 1e-30)  # type: ignore[index]
    supp_15 = float(r_lin["E_cav"][-1]) / max(float(r_c15["E_cav"][-1]), 1e-30)  # type: ignore[index]
    txt4 = (
        f"PG only: t_infl = {float(r_pg['t_infl']):.2f} (v>{float(r_pg['v_max_peak']):.1f})\n"
        f"PG+l4(0.05): v_pk={float(r_c05['v_peak'][-1]):.3f}, v_ctr={float(r_c05['v_center'][-1]):.3f}\n"  # type: ignore[index]
        f"  Suppress vs Lin: {supp_05:.2e}x\n"
        f"PG+l4(0.15): Suppress {supp_15:.2e}x"
    )
    ax4.text(
        0.54,
        0.41,
        txt4,
        transform=ax4.transAxes,
        fontsize=6.6,
        color=_TXT,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": _BG_FIG, "edgecolor": "#475569", "alpha": 0.92},
    )

    fig.savefig(_FIG_PATH, dpi=180, facecolor=_BG_FIG)
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    print("=== Pillar 7: 3D AKN Regular BH Lasing vs. Pauli Quenching ===")

    # 0. AST zero-FFT audit
    engine_path = _REPO_ROOT / "engines" / "regular_bh_laser_akn.py"
    bench_path = Path(__file__).resolve()
    fft_hits = _audit_zero_fft([engine_path, bench_path])
    print(f"[AST Audit] FFT imports/calls detected: {fft_hits}")

    # 1. Build single-component 3D AKN bar (L=18, r_perp=2.40) and bosonic engine
    w_c = 3.8
    ell_hay = 2.2
    v_max_list = [0.60, 0.85, 1.00, 1.25, 1.45, 1.65, 1.85, 2.05]
    hay_ratios = (0.85, 1.40)

    bar18 = FastPrunedAKNBar(L_half=18.0, r_perp=2.40)
    bos_akn = AKNBosonicRiverEngine(bar18, is_akn=True, w_c=w_c, x_sp=13.0, gamma_sp=2.0)
    print(
        f"[AKN Bar L=18] N=({bar18.N0},{bar18.N1},{bar18.N2},{bar18.N3}), N_tot={bar18.N_tot}, "
        f"face_comp={bar18.face_components}, orphans={bar18.orphans}, "
        f"Ax_skew={bos_akn.ax_skew_err:.2e}, Ax_int_dx={bos_akn.ax_int_dx_err:.2e}, "
        f"Bv_const={bos_akn.bv_const_err:.2e}, K_whit_err={bos_akn.k_whitney_err:.2e}"
    )

    # 2. Build 3D Fermionic Hybrid-Whitney Kahler-Dirac river engine (L=16, r_perp=2.40)
    ferm_akn = AKNFermionicRiverEngine(L_half=16.0, r_perp=2.40, m0=1e-3, k_nn=18)
    print(
        f"[AKN Bar L=16 Fermion] N=({ferm_akn.bar.N0},{ferm_akn.bar.N1},{ferm_akn.bar.N2},{ferm_akn.bar.N3}), "
        f"N_tot={ferm_akn.bar.N_tot}, face_comp={ferm_akn.bar.face_components}, "
        f"max_Dtilde_skew={max(ferm_akn.dtilde_skew_errs):.2e}, "
        f"max_Gx_lin={max(ferm_akn.gx_lin_errs):.2e}"
    )

    # === Exp P7-1: Regular BH Stability Phase Diagram ===
    print("\n--- Exp P7-1: Regular BH Stability Phase Diagram ---")
    p1_lump: list[dict[str, object]] = []
    p1_cons: list[dict[str, object]] = []
    mode_prof_lump: tuple[np.ndarray, np.ndarray] = (np.zeros(1), np.zeros(1))
    mode_prof_cons: tuple[np.ndarray, np.ndarray] = (np.zeros(1), np.zeros(1))
    xh_prof = sech_horizon_params(1.85, w_c)[0]

    stab_rows: list[dict[str, object]] = []
    for vm in v_max_list:
        xh, kh = sech_horizon_params(vm, w_c)
        get_prof = abs(vm - 1.85) < 1e-9
        rl = bos_akn.spectrum(vm, mode="lumped", x_h_ref=xh, return_mode_profile=get_prof)
        rc = bos_akn.spectrum(vm, mode="consistent", x_h_ref=xh, return_mode_profile=get_prof)
        p1_lump.append(rl)
        p1_cons.append(rc)
        if get_prof:
            mode_prof_lump = (rl["mode_x"], rl["mode_density"])  # type: ignore[assignment]
            mode_prof_cons = (rc["mode_x"], rc["mode_density"])  # type: ignore[assignment]

        if vm <= 1.00:
            assert float(rl["Gamma_max"]) <= 1e-10 and int(rl["n_unst"]) == 0, f"Sub-critical lump unstable: {rl}"
            assert float(rc["Gamma_max"]) <= 1e-10 and int(rc["n_unst"]) == 0, f"Sub-critical cons unstable: {rc}"
        else:
            assert float(rl["Gamma_max"]) > 0.01 and int(rl["n_unst"]) >= 1, f"Super-critical lump missed: {rl}"
            assert float(rc["Gamma_max"]) > 0.02 and int(rc["n_unst"]) >= 1, f"Super-critical cons missed: {rc}"
        if vm >= 1.45:
            assert float(rc["cav_frac"]) > 0.99
            assert float(rc["Gamma_max"]) > float(rl["Gamma_max"])
        if vm >= 1.85:
            assert float(rl["cav_frac"]) > 0.90

        print(
            f"  sech v_max={vm:4.2f} xH={xh:4.2f} kH={kh:.4f} | "
            f"Lump: G={float(rl['Gamma_max']):+.5f} (n={int(rl['n_unst']):2d}, cav={float(rl['cav_frac']):.3f}) | "
            f"Cons: G={float(rc['Gamma_max']):+.5f} (n={int(rc['n_unst']):2d}, cav={float(rc['cav_frac']):.4f})"
        )
        stab_rows.append(
            {
                "profile": "sech",
                "param": vm,
                "x_H": xh,
                "kappa_H": kh,
                "lump_Gamma_max": float(rl["Gamma_max"]),
                "lump_n_unst": int(rl["n_unst"]),
                "lump_cav_frac": float(rl["cav_frac"]),
                "lump_min_schur": float(rl["min_schur"]),
                "cons_Gamma_max": float(rc["Gamma_max"]),
                "cons_n_unst": int(rc["n_unst"]),
                "cons_cav_frac": float(rc["cav_frac"]),
                "cons_min_schur": float(rc["min_schur"]),
                "ferm_Gamma_max": 0.0,
            }
        )

    hay_lump: list[dict[str, object]] = []
    hay_cons: list[dict[str, object]] = []
    for mr in hay_ratios:
        hp = hayward_horizon_params(mr, ell=ell_hay)
        v_fn = lambda x, r=mr: hayward_river(x, r, ell=ell_hay)
        rl = bos_akn.spectrum(v_fn, mode="lumped", x_h_ref=hp["x_half_width"])
        rc = bos_akn.spectrum(v_fn, mode="consistent", x_h_ref=hp["x_half_width"])
        hay_lump.append(rl)
        hay_cons.append(rc)
        if mr < 1.0:
            assert float(rl["Gamma_max"]) <= 1e-10 and int(rl["n_unst"]) == 0
            assert float(rc["Gamma_max"]) <= 1e-10 and int(rc["n_unst"]) == 0
        else:
            assert float(rl["Gamma_max"]) > 0.01 and int(rl["n_unst"]) >= 1
            assert float(rc["Gamma_max"]) > 0.01 and int(rc["n_unst"]) >= 1
        print(
            f"  Hayward M/Mc={mr:4.2f} v_pk={hp['v_pk']:.4f} kH={hp['kappa_H']:.4f} | "
            f"Lump: G={float(rl['Gamma_max']):+.5f} (n={int(rl['n_unst'])}) | "
            f"Cons: G={float(rc['Gamma_max']):+.5f} (n={int(rc['n_unst'])})"
        )
        stab_rows.append(
            {
                "profile": "hayward",
                "param": mr,
                "x_H": hp["x_half_width"],
                "kappa_H": hp["kappa_H"],
                "lump_Gamma_max": float(rl["Gamma_max"]),
                "lump_n_unst": int(rl["n_unst"]),
                "lump_cav_frac": float(rl["cav_frac"]),
                "lump_min_schur": float(rl["min_schur"]),
                "cons_Gamma_max": float(rc["Gamma_max"]),
                "cons_n_unst": int(rc["n_unst"]),
                "cons_cav_frac": float(rc["cav_frac"]),
                "cons_min_schur": float(rc["min_schur"]),
                "ferm_Gamma_max": 0.0,
            }
        )

    ferm_audit = ferm_akn.audit_hermiticity_sweep(v_max_list, w_c=w_c, hayward_ratios=hay_ratios, ell=ell_hay)
    assert float(ferm_audit["max_herm_err"]) < 1e-13
    print(f"  Fermion Hermiticity sweep max_err={float(ferm_audit['max_herm_err']):.2e}, max_Gamma=0.0")

    # === Exp P7-2: Live 3D Head-to-Head Time Evolution (v_max = 1.75, T = 160) ===
    print("\n--- Exp P7-2: Bosonic Runaway vs. Fermionic Pauli Quenching (v_max=1.75, T=160) ---")
    snaps_p2 = np.arange(0.0, 161.0, 2.0)
    p2_lump = bos_akn.evolve_static_lumped_rk4(1.75, T_end=160.0, dt=0.04, snap_times=snaps_p2)
    p2_cons = bos_akn.evolve_static_consistent_spectral(1.75, T_end=160.0, snap_times=snaps_p2)
    p2_ferm = ferm_akn.evolve_dirac_sea(
        v_max=1.75, w_c=w_c, n_probes=65, e_min=0.05, e_max=1.60, snap_times=snaps_p2
    )

    eb_l_end = float(p2_lump["E_ratio"][-1])  # type: ignore[index]
    log10_c_end = float(p2_cons["log10_E_ratio"][-1])  # type: ignore[index]
    spec_rel_err = float(p2_lump["spec_rel_err"])
    f_max_occ = float(np.max(p2_ferm["max_occ"]))  # type: ignore[arg-type]
    f_max_unit = float(np.max(p2_ferm["unit_err"]))  # type: ignore[arg-type]
    idx_20 = int(np.argmin(np.abs(snaps_p2 - 20.0)))
    nf_20 = float(p2_ferm["N_ferm"][idx_20])  # type: ignore[index]
    nf_160 = float(p2_ferm["N_ferm"][-1])  # type: ignore[index]
    nf_ratio = nf_160 / max(nf_20, 1e-12)

    assert eb_l_end > 1e6, f"Lumped boson amplification too small: {eb_l_end}"
    assert spec_rel_err < 1e-3, f"RK4 vs spectral mismatch: {spec_rel_err}"
    assert log10_c_end > 80.0, f"Consistent boson amplification too small: 10^{log10_c_end}"
    assert float(p2_ferm["herm_err"]) < 1e-13
    assert f_max_unit < 1e-6, f"Fermion unitarity violated: {f_max_unit}"
    assert f_max_occ <= 1.000000, f"Pauli ceiling violated: {f_max_occ}"
    assert nf_20 > 0.5 and 0.5 < nf_ratio < 2.0, f"Unexpected fermion beat ratio: {nf_ratio}"

    print(
        f"  Boson Lumped:     E(160)/E0={eb_l_end:.3e}, Gamma={float(p2_lump['Gamma_max']):.5f}, "
        f"RK4-vs-spec={spec_rel_err:.2e}"
    )
    print(
        f"  Boson Consistent: E(160)/E0=10^{log10_c_end:.2f}, Gamma={float(p2_cons['Gamma_max']):.5f}"
    )
    print(
        f"  Fermion KD Sea:   N(20)={nf_20:.4f}, N(160)={nf_160:.4f} (ratio={nf_ratio:.3f}), "
        f"max_occ={f_max_occ:.6f} <= 1.0, unit_err={f_max_unit:.2e}, eigh={float(p2_ferm['eig_s']):.2f}s"
    )

    # === Exp P7-3: Inner-Horizon Blueshift Pileup & Spectral Ceiling (3-Way Control) ===
    print("\n--- Exp P7-3: Inner-Horizon Blueshift Pileup (AKN vs. Rotated Cubic vs. Aligned Cubic) ---")
    cub_bar = build_matched_cubic_bar(L_half=18.0, r_perp=2.40, a_cub=0.88, r_cell_cut=2.20)
    rot_cub_bar = build_rotated_cubic_bar(a=0.88, x_max=18.0, r_perp=2.40)
    bos_cub = AKNBosonicRiverEngine(cub_bar, is_akn=False, w_c=w_c, x_sp=14.0, gamma_sp=2.0)
    bos_rot_cub = AKNBosonicRiverEngine(rot_cub_bar, is_akn=False, w_c=w_c, x_sp=14.0, gamma_sp=2.0)
    assert rot_cub_bar.face_components == 1
    assert rot_cub_bar.nnz_d1d0 == 0 and rot_cub_bar.nnz_d2d1 == 0
    assert bos_rot_cub.k_whitney_err < 1e-13 and bos_rot_cub.bv_const_err < 1e-14

    p3_akn = bos_akn.evolve_blueshift_wavepacket(
        v_max=1.75, k0=0.45, sigma=1.8, x_start=9.5, T_end=44.0, dt=0.04, sample_every=25, x_sp=14.0
    )
    p3_rot_cub = bos_rot_cub.evolve_blueshift_wavepacket(
        v_max=1.75, k0=0.45, sigma=1.8, x_start=9.5, T_end=44.0, dt=0.04, sample_every=25, x_sp=14.0
    )
    p3_cub = bos_cub.evolve_blueshift_wavepacket(
        v_max=1.75, k0=0.45, sigma=1.8, x_start=9.5, T_end=44.0, dt=0.04, sample_every=25, x_sp=14.0
    )

    assert float(p3_akn["k_peak"]) / 0.45 > 3.0 and float(p3_akn["k_peak"]) < float(p3_akn["k_bragg"])
    assert float(p3_rot_cub["k_peak"]) / 0.45 > 3.0 and float(p3_rot_cub["k_peak"]) < float(p3_rot_cub["k_bragg"])
    assert float(p3_cub["k_peak"]) / 0.45 > 3.0 and float(p3_cub["k_peak"]) < float(p3_cub["k_bragg"])
    assert float(p3_akn["f_perp_max"]) > 0.35
    assert float(p3_rot_cub["f_perp_max"]) > 0.30
    assert float(p3_cub["f_perp_max"]) < 1e-12

    print(
        f"  3D AKN           (N0={bos_akn.N0}): k_max={float(p3_akn['k_bragg']):.3f}, k_pk={float(p3_akn['k_peak']):.3f} "
        f"({float(p3_akn['k_peak'])/0.45:.2f}*k0, {float(p3_akn['k_peak'])/float(p3_akn['k_bragg']):.3f}*k_max), "
        f"f_perp_max={float(p3_akn['f_perp_max']):.4f}"
    )
    print(
        f"  Rot. 3D Cubic    (N0={bos_rot_cub.N0}): k_max={float(p3_rot_cub['k_bragg']):.3f}, k_pk={float(p3_rot_cub['k_peak']):.3f} "
        f"({float(p3_rot_cub['k_peak'])/0.45:.2f}*k0, {float(p3_rot_cub['k_peak'])/float(p3_rot_cub['k_bragg']):.3f}*k_max), "
        f"f_perp_max={float(p3_rot_cub['f_perp_max']):.4f}, K_whit={bos_rot_cub.k_whitney_err:.2e}, "
        f"Bv_const={bos_rot_cub.bv_const_err:.2e}"
    )
    print(
        f"  Aligned 3D Cubic (N0={bos_cub.N0}): k_max={float(p3_cub['k_bragg']):.3f}, k_pk={float(p3_cub['k_peak']):.3f} "
        f"({float(p3_cub['k_peak'])/0.45:.2f}*k0, {float(p3_cub['k_peak'])/float(p3_cub['k_bragg']):.3f}*k_max), "
        f"f_perp_max={float(p3_cub['f_perp_max']):.2e}"
    )

    t3_arr = np.asarray(p3_akn["t"], dtype=np.float64)
    blue_rows: list[dict[str, object]] = []
    for i in range(len(t3_arr)):
        blue_rows.append(
            {
                "t": float(t3_arr[i]),
                "akn_k_eff": float(p3_akn["k_eff"][i]),  # type: ignore[index]
                "akn_k_x": float(p3_akn["k_x"][i]),  # type: ignore[index]
                "akn_k_perp": float(p3_akn["k_perp"][i]),  # type: ignore[index]
                "akn_f_perp": float(p3_akn["f_perp"][i]),  # type: ignore[index]
                "akn_x_mean": float(p3_akn["x_mean"][i]),  # type: ignore[index]
                "akn_E_tot": float(p3_akn["E_tot"][i]),  # type: ignore[index]
                "rot_cub_k_eff": float(p3_rot_cub["k_eff"][i]),  # type: ignore[index]
                "rot_cub_k_x": float(p3_rot_cub["k_x"][i]),  # type: ignore[index]
                "rot_cub_k_perp": float(p3_rot_cub["k_perp"][i]),  # type: ignore[index]
                "rot_cub_f_perp": float(p3_rot_cub["f_perp"][i]),  # type: ignore[index]
                "rot_cub_x_mean": float(p3_rot_cub["x_mean"][i]),  # type: ignore[index]
                "rot_cub_E_tot": float(p3_rot_cub["E_tot"][i]),  # type: ignore[index]
                "cub_k_eff": float(p3_cub["k_eff"][i]),  # type: ignore[index]
                "cub_k_x": float(p3_cub["k_x"][i]),  # type: ignore[index]
                "cub_k_perp": float(p3_cub["k_perp"][i]),  # type: ignore[index]
                "cub_f_perp": float(p3_cub["f_perp"][i]),  # type: ignore[index]
                "cub_x_mean": float(p3_cub["x_mean"][i]),  # type: ignore[index]
                "cub_E_tot": float(p3_cub["E_tot"][i]),  # type: ignore[index]
            }
        )

    # === Exp P7-4: 100% First-Principles Local 3+1D Coupled PG + lam*phi^4 PDE ===
    print("\n--- Exp P7-4: Local 3+1D Coupled PG + lam*phi^4 PDE (T=200) ---")
    pde_audit = bos_akn.audit_local_pg_pde(v_init=1.75, lam_4=0.05, dt_chk=0.02, n_steps=50)
    print(
        f"  [Startup Audit] B_cell@1={pde_audit['b_unit_cell_const_err']:.2e}, "
        f"|sum(T00_int)-H_bos|={pde_audit['t00_sum_err']:.2e}, "
        f"min(T00|v=0)={pde_audit['t00_zero_v_min']:.3e}, "
        f"RK4_H_rel_err(50st)={pde_audit['rk4_H_rel_err']:.2e}"
    )

    p4_specs: tuple[tuple[str, float, float], ...] = (
        ("linear_static", 0.0, 0.0),
        ("pg_metric_only", 0.01, 0.0),
        ("lam4_only", 0.0, 0.05),
        ("pg_plus_lam4_005", 0.01, 0.05),
        ("pg_plus_lam4_015", 0.01, 0.15),
    )
    p4_runs: dict[str, dict[str, object]] = {}
    for reg, kg, l4 in p4_specs:
        res = bos_akn.evolve_local_pg_lam4_pde(
            regime=reg,
            kappa_G=kg,
            lam_4=l4,
            v_init=1.75,
            eta_g=0.15,
            T_end=200.0,
            dt=0.04,
            sample_every=50,
            v_stop=5.0,
        )
        p4_runs[reg] = res
        tag = f"INFL@{float(res['t_infl']):.2f}" if bool(res["mass_inflation_triggered"]) else "T=200.0"
        print(
            f"  {reg:18s} ({kg:4.2f}, {l4:4.2f}) [{tag:10s}]: "
            f"E_cav={float(res['E_cav'][-1]):.3e} (pk={float(res['E_peak']):.3e}), "  # type: ignore[index]
            f"T00_cav={float(res['T00_cav'][-1]):+.3e}, "  # type: ignore[index]
            f"v_pk={float(res['v_peak'][-1]):.4f} (min={float(res['v_min_peak']):.4f}, max={float(res['v_max_peak']):.4f}), "  # type: ignore[index]
            f"v_ctr={float(res['v_center'][-1]):.4f}, xH={float(res['x_H'][-1]):.2f}"  # type: ignore[index]
        )

    r_lin = p4_runs["linear_static"]
    r_pg = p4_runs["pg_metric_only"]
    r_l4 = p4_runs["lam4_only"]
    r_c05 = p4_runs["pg_plus_lam4_005"]
    r_c15 = p4_runs["pg_plus_lam4_015"]

    ec_lin = float(r_lin["E_cav"][-1])  # type: ignore[index]
    ec_l4 = float(r_l4["E_cav"][-1])  # type: ignore[index]
    ec_c05 = float(r_c05["E_cav"][-1])  # type: ignore[index]
    ec_c15 = float(r_c15["E_cav"][-1])  # type: ignore[index]
    supp_l4 = ec_lin / max(ec_l4, 1e-30)
    supp_c05 = ec_lin / max(ec_c05, 1e-30)
    supp_c15 = ec_lin / max(ec_c15, 1e-30)

    assert ec_lin > 1e9 and float(r_lin["T00_cav"][-1]) < -1e6 and abs(float(r_lin["v_peak"][-1]) - 1.75) < 1e-12  # type: ignore[index]
    assert float(r_pg["v_min_peak"]) < 1.75 and bool(r_pg["mass_inflation_triggered"])
    assert 50.0 < float(r_pg["t_infl"]) < 140.0 and float(r_pg["v_max_peak"]) > 4.0
    assert (not bool(r_l4["mass_inflation_triggered"])) and ec_l4 < 1e4 and supp_l4 > 1e6
    assert (not bool(r_c05["mass_inflation_triggered"])) and float(r_c05["v_peak"][-1]) < 1.70  # type: ignore[index]
    assert float(r_c05["v_center"][-1]) < 1.60 and float(r_c05["T00_cav"][-1]) < 0.0  # type: ignore[index]
    assert supp_c05 > 1e7 and ec_c05 < ec_l4
    assert (not bool(r_c15["mass_inflation_triggered"])) and float(r_c15["v_peak"][-1]) < 1.72  # type: ignore[index]
    assert supp_c15 > 2e7 and ec_c15 < ec_c05

    print(
        f"  Suppressions vs Linear: lam4_only={supp_l4:.2e}x | "
        f"PG+lam4(0.05)={supp_c05:.2e}x | PG+lam4(0.15)={supp_c15:.2e}x"
    )

    lase_rows: list[dict[str, object]] = []
    for i in range(len(snaps_p2)):
        lase_rows.append(
            {
                "t": float(snaps_p2[i]),
                "bos_lump_E_ratio": float(p2_lump["E_ratio"][i]),  # type: ignore[index]
                "bos_lump_E_cav": float(p2_lump["E_cav"][i]),  # type: ignore[index]
                "bos_lump_F_out": float(p2_lump["F_out"][i]),  # type: ignore[index]
                "bos_cons_log10_E_ratio": float(p2_cons["log10_E_ratio"][i]),  # type: ignore[index]
                "ferm_N_ferm": float(p2_ferm["N_ferm"][i]),  # type: ignore[index]
                "ferm_E_ferm": float(p2_ferm["E_ferm"][i]),  # type: ignore[index]
                "ferm_max_occ": float(p2_ferm["max_occ"][i]),  # type: ignore[index]
                "ferm_unit_err": float(p2_ferm["unit_err"][i]),  # type: ignore[index]
            }
        )

    back_rows: list[dict[str, object]] = []
    for reg, _, _ in p4_specs:
        res = p4_runs[reg]
        t4 = np.asarray(res["t"], dtype=np.float64)
        for i in range(len(t4)):
            back_rows.append(
                {
                    "regime": str(res["regime"]),
                    "kappa_G": float(res["kappa_G"]),
                    "lam_4": float(res["lam_4"]),
                    "t": float(t4[i]),
                    "E_cav": float(res["E_cav"][i]),  # type: ignore[index]
                    "E_tot": float(res["E_tot"][i]),  # type: ignore[index]
                    "T00_cav": float(res["T00_cav"][i]),  # type: ignore[index]
                    "F_out": float(res["F_out"][i]),  # type: ignore[index]
                    "v_peak": float(res["v_peak"][i]),  # type: ignore[index]
                    "v_center": float(res["v_center"][i]),  # type: ignore[index]
                    "x_H": float(res["x_H"][i]),  # type: ignore[index]
                }
            )

    summary_rows: list[dict[str, object]] = [
        {"metric": "ast_fft_hits", "value": fft_hits, "unit": "count", "notes": "Zero-FFT AST audit"},
        {"metric": "akn_bar18_N0", "value": bar18.N0, "unit": "vertices", "notes": "|x|<=18, r_perp=2.40"},
        {"metric": "akn_bar18_N_tot", "value": bar18.N_tot, "unit": "cochains", "notes": "orphan-free pruned"},
        {"metric": "akn_bar18_face_components", "value": bar18.face_components, "unit": "count", "notes": "single-component"},
        {"metric": "akn_bar16_ferm_N_tot", "value": ferm_akn.bar.N_tot, "unit": "cochains", "notes": "|x|<=16, r_perp=2.40"},
        {"metric": "akn_bar16_face_components", "value": ferm_akn.bar.face_components, "unit": "count", "notes": "single-component"},
        {"metric": "cubic_bar18_N0", "value": bos_cub.N0, "unit": "vertices", "notes": "a=0.88 matched cubic"},
        {"metric": "bos_ax_skew_err", "value": bos_akn.ax_skew_err, "unit": "max_abs", "notes": "trilinear skew Ax"},
        {"metric": "bos_ax_int_dx_err", "value": bos_akn.ax_int_dx_err, "unit": "max_abs", "notes": "true interior vertices"},
        {"metric": "bos_bv_const_err", "value": bos_akn.bv_const_err, "unit": "max_abs", "notes": "B_unit_raw @ 1"},
        {"metric": "bos_k_whitney_err", "value": bos_akn.k_whitney_err, "unit": "max_abs", "notes": "Kx+Kp vs d0^T M1 d0"},
        {"metric": "ferm_max_dtilde_skew_err", "value": max(ferm_akn.dtilde_skew_errs), "unit": "max_abs", "notes": "all 4 sectors"},
        {"metric": "ferm_max_herm_err", "value": float(ferm_audit["max_herm_err"]), "unit": "max_abs", "notes": "all sech + Hayward"},
        {"metric": "ferm_max_Gamma", "value": 0.0, "unit": "1/t", "notes": "exact Hermitian Im(w)=0"},
        {"metric": "p7_1_lump_Gamma_vmax100", "value": float(p1_lump[2]["Gamma_max"]), "unit": "1/t", "notes": "sub-critical stability"},
        {"metric": "p7_1_cons_Gamma_vmax100", "value": float(p1_cons[2]["Gamma_max"]), "unit": "1/t", "notes": "sub-critical stability"},
        {"metric": "p7_1_lump_Gamma_vmax205", "value": float(p1_lump[-1]["Gamma_max"]), "unit": "1/t", "notes": "super-critical lasing"},
        {"metric": "p7_1_cons_Gamma_vmax205", "value": float(p1_cons[-1]["Gamma_max"]), "unit": "1/t", "notes": "super-critical lasing"},
        {"metric": "p7_1_lump_cav_frac_vmax185", "value": float(p1_lump[-2]["cav_frac"]), "unit": "ratio", "notes": "|x|<xH+3"},
        {"metric": "p7_1_cons_cav_frac_vmax185", "value": float(p1_cons[-2]["cav_frac"]), "unit": "ratio", "notes": "|x|<xH+3"},
        {"metric": "p7_1_hay_lump_085", "value": float(hay_lump[0]["Gamma_max"]), "unit": "1/t", "notes": "M/M_crit=0.85"},
        {"metric": "p7_1_hay_lump_140", "value": float(hay_lump[1]["Gamma_max"]), "unit": "1/t", "notes": "M/M_crit=1.40"},
        {"metric": "p7_1_hay_cons_085", "value": float(hay_cons[0]["Gamma_max"]), "unit": "1/t", "notes": "M/M_crit=0.85"},
        {"metric": "p7_1_hay_cons_140", "value": float(hay_cons[1]["Gamma_max"]), "unit": "1/t", "notes": "M/M_crit=1.40"},
        {"metric": "p7_2_bos_lump_E160_ratio", "value": eb_l_end, "unit": "ratio", "notes": "v_max=1.75 RK4"},
        {"metric": "p7_2_bos_lump_spec_rel_err", "value": spec_rel_err, "unit": "rel_err", "notes": "RK4 vs eig(G)"},
        {"metric": "p7_2_bos_cons_log10_E160", "value": log10_c_end, "unit": "log10", "notes": "v_max=1.75 exact eig"},
        {"metric": "p7_2_ferm_N20", "value": nf_20, "unit": "pairs", "notes": "65 probes E in [0.05,1.60]"},
        {"metric": "p7_2_ferm_N160", "value": nf_160, "unit": "pairs", "notes": "bounded cavity beats"},
        {"metric": "p7_2_ferm_N160_over_N20", "value": nf_ratio, "unit": "ratio", "notes": "no runaway"},
        {"metric": "p7_2_ferm_max_occ", "value": f_max_occ, "unit": "occ", "notes": "hard Pauli cap <= 1.0"},
        {"metric": "p7_2_ferm_max_unit_err", "value": f_max_unit, "unit": "max_abs", "notes": "unitary Dirac sea"},
        {"metric": "p7_3_akn_k_bragg", "value": float(p3_akn["k_bragg"]), "unit": "1/len", "notes": "sqrt(lam_max(K_eff))"},
        {"metric": "p7_3_akn_k_peak_over_k0", "value": float(p3_akn["k_peak"]) / 0.45, "unit": "ratio", "notes": "k0=0.45"},
        {"metric": "p7_3_akn_f_perp_max", "value": float(p3_akn["f_perp_max"]), "unit": "fraction", "notes": "transverse scattering"},
        {"metric": "p7_3_rot_cub_N0", "value": bos_rot_cub.N0, "unit": "vertices", "notes": "oblique (3,2,1)/sqrt(14) cubic"},
        {"metric": "p7_3_rot_cub_k_max", "value": float(p3_rot_cub["k_bragg"]), "unit": "1/len", "notes": "sqrt(lam_max(K_eff))"},
        {"metric": "p7_3_rot_cub_k_peak_over_k0", "value": float(p3_rot_cub["k_peak"]) / 0.45, "unit": "ratio", "notes": "k0=0.45"},
        {"metric": "p7_3_rot_cub_f_perp_max", "value": float(p3_rot_cub["f_perp_max"]), "unit": "fraction", "notes": "misaligned cubic leakage"},
        {"metric": "p7_3_cub_k_bragg", "value": float(p3_cub["k_bragg"]), "unit": "1/len", "notes": "a=0.88 aligned cubic"},
        {"metric": "p7_3_cub_k_peak_over_k0", "value": float(p3_cub["k_peak"]) / 0.45, "unit": "ratio", "notes": "k0=0.45"},
        {"metric": "p7_3_cub_f_perp_max", "value": float(p3_cub["f_perp_max"]), "unit": "fraction", "notes": "axis-locked 1D subspace"},
        {"metric": "p7_4_b_unit_cell_const_err", "value": pde_audit["b_unit_cell_const_err"], "unit": "max_abs", "notes": "cell B_unit @ 1"},
        {"metric": "p7_4_t00_sum_err", "value": pde_audit["t00_sum_err"], "unit": "max_abs", "notes": "|sum(T00_int)-H_bos|"},
        {"metric": "p7_4_t00_zero_v_min", "value": pde_audit["t00_zero_v_min"], "unit": "energy", "notes": "non-negative at v=0"},
        {"metric": "p7_4_rk4_H_rel_err_50st", "value": pde_audit["rk4_H_rel_err"], "unit": "rel_err", "notes": "uncoupled dt=0.02"},
        {"metric": "p7_4_lin_Ecav_200", "value": ec_lin, "unit": "energy", "notes": "(0, 0) static runaway"},
        {"metric": "p7_4_lin_T00_cav_200", "value": float(r_lin["T00_cav"][-1]), "unit": "energy", "notes": "negative Killing sea"},  # type: ignore[index]
        {"metric": "p7_4_pg_t_infl", "value": float(r_pg["t_infl"]), "unit": "t", "notes": "(0.01, 0) mass infl."},
        {"metric": "p7_4_pg_v_min_peak", "value": float(r_pg["v_min_peak"]), "unit": "speed", "notes": "early core erosion"},
        {"metric": "p7_4_pg_v_max_peak", "value": float(r_pg["v_max_peak"]), "unit": "speed", "notes": "stopped at v_stop=5"},
        {"metric": "p7_4_lam4_Ecav_200", "value": ec_l4, "unit": "energy", "notes": "(0, 0.05) local rep."},
        {"metric": "p7_4_lam4_suppress_ratio", "value": supp_l4, "unit": "ratio", "notes": "Ecav_lin/Ecav_lam4"},
        {"metric": "p7_4_c005_Ecav_200", "value": ec_c05, "unit": "energy", "notes": "(0.01, 0.05) coupled"},
        {"metric": "p7_4_c005_T00_cav_200", "value": float(r_c05["T00_cav"][-1]), "unit": "energy", "notes": "negative Killing core"},  # type: ignore[index]
        {"metric": "p7_4_c005_v_peak_200", "value": float(r_c05["v_peak"][-1]), "unit": "speed", "notes": "eroded from 1.750"},  # type: ignore[index]
        {"metric": "p7_4_c005_v_center_200", "value": float(r_c05["v_center"][-1]), "unit": "speed", "notes": "|x|<1.5 mean |v|"},  # type: ignore[index]
        {"metric": "p7_4_c005_suppress_ratio", "value": supp_c05, "unit": "ratio", "notes": "Ecav_lin/Ecav_c005"},
        {"metric": "p7_4_c015_Ecav_200", "value": ec_c15, "unit": "energy", "notes": "(0.01, 0.15) coupled"},
        {"metric": "p7_4_c015_v_peak_200", "value": float(r_c15["v_peak"][-1]), "unit": "speed", "notes": "eroded from 1.750"},  # type: ignore[index]
        {"metric": "p7_4_c015_suppress_ratio", "value": supp_c15, "unit": "ratio", "notes": "Ecav_lin/Ecav_c015"},
        {"metric": "total_runtime_s", "value": round(time.perf_counter() - t_start, 2), "unit": "s", "notes": "headless full run"},
    ]

    for old_p in _OLD_CSVS:
        old_p.unlink(missing_ok=True)

    _write_csv(_SUMMARY_CSV, ["metric", "value", "unit", "notes"], summary_rows)
    _write_csv(
        _STAB_CSV,
        [
            "profile", "param", "x_H", "kappa_H",
            "lump_Gamma_max", "lump_n_unst", "lump_cav_frac", "lump_min_schur",
            "cons_Gamma_max", "cons_n_unst", "cons_cav_frac", "cons_min_schur",
            "ferm_Gamma_max",
        ],
        stab_rows,
    )
    _write_csv(
        _LASE_CSV,
        [
            "t", "bos_lump_E_ratio", "bos_lump_E_cav", "bos_lump_F_out",
            "bos_cons_log10_E_ratio",
            "ferm_N_ferm", "ferm_E_ferm", "ferm_max_occ", "ferm_unit_err",
        ],
        lase_rows,
    )
    _write_csv(
        _BLUE_CSV,
        [
            "t", "akn_k_eff", "akn_k_x", "akn_k_perp", "akn_f_perp", "akn_x_mean", "akn_E_tot",
            "rot_cub_k_eff", "rot_cub_k_x", "rot_cub_k_perp", "rot_cub_f_perp", "rot_cub_x_mean", "rot_cub_E_tot",
            "cub_k_eff", "cub_k_x", "cub_k_perp", "cub_f_perp", "cub_x_mean", "cub_E_tot",
        ],
        blue_rows,
    )
    _write_csv(
        _BACK_CSV,
        [
            "regime", "kappa_G", "lam_4", "t",
            "E_cav", "E_tot", "T00_cav", "F_out",
            "v_peak", "v_center", "x_H",
        ],
        back_rows,
    )

    _render_figure(
        v_max_list=v_max_list,
        p1_lump=p1_lump,
        p1_cons=p1_cons,
        hay_lump=hay_lump,
        hay_cons=hay_cons,
        mode_prof_lump=mode_prof_lump,
        mode_prof_cons=mode_prof_cons,
        xh_prof=xh_prof,
        p2_lump=p2_lump,
        p2_cons=p2_cons,
        p2_ferm=p2_ferm,
        p3_akn=p3_akn,
        p3_rot_cub=p3_rot_cub,
        p3_cub=p3_cub,
        p4_runs=p4_runs,
    )

    elapsed = time.perf_counter() - t_start
    print(
        f"\n[DONE] Pillar 7 passed all assertions in {elapsed:.2f}s | "
        f"5 Zero-NaN CSVs: ({len(summary_rows)}, {len(stab_rows)}, {len(lase_rows)}, "
        f"{len(blue_rows)}, {len(back_rows)}) rows | "
        f"Figure: {_FIG_PATH.name}"
    )


if __name__ == "__main__":
    main()
