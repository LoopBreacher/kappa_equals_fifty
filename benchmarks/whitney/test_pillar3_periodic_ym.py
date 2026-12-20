r"""Pillar 3 Benchmark: Exact Periodic Fibonacci AKN Approximant (0% Boundary Faces) Yang-Mills Audit.

Executes headless verification experiments P3-1 through P3-4 for the Hybrid-Whitney suite:
  - P3-1: Periodic Fibonacci AKN topology (1/1, 2/1, 3/2, 5/3), 0% boundary faces, and beta-scale matching.
  - P3-2: Confound-free 0%-boundary hysteresis & freezing sweep on AKN 3/2 vs. Cubic 8^3.
  - P3-3: Staggered bulk species freezing (pp vs. op vs. oo) & Open-Ball surface confound decomposition.
  - P3-4: 4.24x finite-volume persistence on AKN 5/3 (N2=7,320) vs. Cubic 13^3 (N2=6,591).

Audits AST zero-FFT compliance and CSV finiteness, exports 3 CSVs, and renders
``outputs/whitney/pillar3_periodic_ym_audit.png``.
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

from engines.periodic_akn_approximant import (  # noqa: E402
    PeriodicAKNYangMillsRunner,
    build_open_akn_ball,
    build_periodic_akn_approximant,
    build_periodic_cubic_torus,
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


def _link_weight_summary(cx_p: dict[str, object]) -> tuple[float, float, float]:
    """Compute fractions of deg_face == 3 links and w_link == phi^2 (minimal Hodge bundle) links."""
    fe = cx_p["face_edges"]
    wh = cx_p["w_hodge"]
    n1 = int(cx_p["N1"])
    deg = np.bincount(fe.ravel(), minlength=n1)
    w_link = np.bincount(fe.ravel(), weights=np.repeat(wh, 4), minlength=n1)
    phi_sq = float(((1.0 + np.sqrt(5.0)) / 2.0) ** 2)
    frac_deg3 = float(np.mean(deg == 3))
    frac_min_w = float(np.mean(np.abs(w_link - phi_sq) < 1e-3))
    return frac_deg3, frac_min_w, phi_sq


def _peak_metrics(rows: list[dict[str, object]]) -> dict[str, float]:
    """Extract Cv peak, hysteresis loop metrics, equilibrium cold slope, and beta=14 floor."""
    best = max(rows, key=lambda r: float(r["Cv"]))
    best_hyst = max(rows, key=lambda r: float(r["hysteresis"]))
    r14 = next(r for r in rows if abs(float(r["beta"]) - 14.0) < 1e-9)

    sub = sorted([r for r in rows if float(r["beta"]) >= 8.5 - 1e-9], key=lambda r: float(r["beta"]))
    b_sub = np.array([float(r["beta"]) for r in sub], dtype=np.float64)
    s_cold_sub = np.array([float(r["s_cold"]) for r in sub], dtype=np.float64)
    hyst_pos = np.array([max(float(r["s_mean"]) - float(r["s_cold"]), 0.0) for r in sub], dtype=np.float64)
    b_mid = 0.5 * (b_sub[1:] + b_sub[:-1])
    hyst_area = float(np.trapezoid(hyst_pos, b_sub))
    max_cold_slope = float(np.max(-(b_mid ** 2) * np.diff(s_cold_sub) / np.diff(b_sub)))

    return {
        "beta_peak": float(best["beta"]),
        "Cv_max": float(best["Cv"]),
        "Cv_pooled_at_peak": float(best["Cv_pooled"]),
        "Cv_peak_err": float(best["Cv_err"]),
        "max_hyst": float(best_hyst["hysteresis"]),
        "beta_hyst_peak": float(best_hyst["beta"]),
        "hyst_area": hyst_area,
        "max_cold_slope": max_cold_slope,
        "s_14": float(r14["s_cold"]),
        "s_hot_14": float(r14["s_mean"]),
        "s_unw_14": float(r14["s_unw_cold"]),
        "s_int_14": float(r14["s_int_cold"]),
        "s_bdy_14": float(r14["s_bdy_cold"]),
    }


def _render_figure(
    out_png: Path,
    akn32: dict[str, object],
    akn53: dict[str, object],
    open_ball: dict[str, object],
    sweeps_by_name: dict[str, list[dict[str, object]]],
    peaks: dict[str, dict[str, float]],
    mimicry_err: float,
    sc_rel_diff_32: float,
    sc_rel_diff_53: float,
    deg3_pct_53: float,
    minw_pct_53: float,
) -> None:
    """Render 4-panel dark-theme Pillar 3 diagnostic figure."""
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
            "font.size": 9.3,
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

    def _xy(name: str, key: str, b_min: float = 0.0, b_max: float = 99.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sub = [r for r in sweeps_by_name[name] if (b_min - 1e-9) <= float(r["beta"]) <= (b_max + 1e-9)]
        sub.sort(key=lambda r: float(r["beta"]))
        bx = np.array([float(r["beta"]) for r in sub])
        yv = np.array([float(r[key]) for r in sub])
        err_key = "Cv_err" if key == "Cv" else "s_err"
        ev = np.array([float(r.get(err_key, 0.0)) for r in sub])
        return bx, yv, ev

    # ------------------------------------------------------------------
    # Panel 1: Hot Cooling vs Cold Heating Hysteresis Loops (Vol 2 & Open Ball)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ax.set_facecolor("#0f172a")
    loop_specs = [
        ("cub13_istar", f"Cubic 13^3 I* (0% bdy, hyst={peaks['cub13_istar']['max_hyst']:.4f})", c_slate, "^", 0.14),
        ("akn53_istar_unif", f"AKN 5/3 I* Unif (0% bdy, hyst={peaks['akn53_istar_unif']['max_hyst']:.4f})", c_amber, "s", 0.14),
        ("akn53_istar_hodge", f"AKN 5/3 I* Hodge (0% bdy, hyst={peaks['akn53_istar_hodge']['max_hyst']:.4f})", c_emerald, "o", 0.18),
        ("open_r65_istar_hodge", f"Open Ball R=6.5 (19.98% bdy, hyst={peaks['open_r65_istar_hodge']['max_hyst']:.4f})", c_crimson, "D", 0.12),
    ]
    for name, lbl, col, mk, fa in loop_specs:
        bx, s_hot, _ = _xy(name, "s_mean", 8.5, 10.5)
        _, s_cld, _ = _xy(name, "s_cold", 8.5, 10.5)
        ax.fill_between(bx, np.minimum(s_hot, s_cld), np.maximum(s_hot, s_cld), color=col, alpha=fa)
        ax.plot(bx, s_hot, linestyle="-", marker=mk, markersize=4.8, linewidth=2.0, color=col, label=lbl)
        ax.plot(bx, s_cld, linestyle="--", marker=mk, markersize=3.8, linewidth=1.6, color=col, alpha=0.88)

    ax.plot([], [], linestyle="--", color="#94a3b8", linewidth=1.6, label="Dashed curves: downward cold-start branch")

    lh_32_h = 100.0 * peaks["akn32_istar_hodge"]["max_hyst"] / peaks["cub8_istar"]["max_hyst"]
    lh_53_h = 100.0 * peaks["akn53_istar_hodge"]["max_hyst"] / peaks["cub13_istar"]["max_hyst"]
    ax.set_title("Exp P3-2 & P3-3: Cooling vs. Heating Hysteresis Loops (Confound Isolation)", fontweight="bold", pad=10)
    ax.set_xlabel(r"Inverse Coupling $\beta$")
    ax.set_ylabel(r"Weighted Plaquette Action $\langle s \rangle$ (Solid: Cool, Dashed: Warm)")
    ax.set_xlim(8.42, 10.58)
    ax.set_ylim(-0.005, 0.124)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=6.9, framealpha=0.90, facecolor="#0b1120", edgecolor="#334155")

    badge1 = (
        f"Latent-Heat Loops (ds_max | Area):\n"
        f"  3/2: C={peaks['cub8_istar']['max_hyst']:.4f} | U={peaks['akn32_istar_unif']['max_hyst']:.4f} | H={peaks['akn32_istar_hodge']['max_hyst']:.4f} ({lh_32_h:.0f}% C)\n"
        f"  5/3: C={peaks['cub13_istar']['max_hyst']:.4f} | U={peaks['akn53_istar_unif']['max_hyst']:.4f} | H={peaks['akn53_istar_hodge']['max_hyst']:.4f} ({lh_53_h:.0f}% C)\n"
        f"  Open R=6.5: {peaks['open_r65_istar_hodge']['max_hyst']:.4f} (area={peaks['open_r65_istar_hodge']['hyst_area']:.4f}, ~{peaks['akn53_istar_hodge']['max_hyst']/peaks['open_r65_istar_hodge']['max_hyst']:.1f}x smaller)"
    )
    ax.text(
        0.022,
        0.032,
        badge1,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.7,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # ------------------------------------------------------------------
    # Panel 2: Staggered Bulk Rhombohedral Species (pp, op, oo) on Periodic AKN 5/3
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ax.set_facecolor("#0f172a")
    w_sp = akn53["species_weights"]
    bx_c, s_c13, _ = _xy("cub13_istar", "s_mean", 8.0, 14.0)
    ax.plot(bx_c, s_c13, linestyle="--", marker="^", markersize=5.2, linewidth=1.8, color=c_slate, label="Periodic Cubic 13^3 (w = 1.000)")

    for key, lbl_p, col, mk in (
        ("pp", f"AKN 5/3 pp (w={w_sp['pp']:.3f}, n={int(np.sum(akn53['species_masks']['pp']))})", c_cyan, "o"),
        ("op", f"AKN 5/3 op (w={w_sp['op']:.3f}, n={int(np.sum(akn53['species_masks']['op']))})", c_emerald, "s"),
        ("oo", f"AKN 5/3 oo (w={w_sp['oo']:.3f}, n={int(np.sum(akn53['species_masks']['oo']))})", c_crimson, "D"),
    ):
        bx_k, sk, _ = _xy("akn53_istar_hodge", f"s_{key}", 8.0, 14.0)
        ax.plot(bx_k, sk, linestyle="-", marker=mk, markersize=5.3, linewidth=2.1, color=col, label=lbl_p)

    r945 = next(r for r in sweeps_by_name["akn53_istar_hodge"] if abs(float(r["beta"]) - 9.45) < 1e-9)
    r975 = next(r for r in sweeps_by_name["akn53_istar_hodge"] if abs(float(r["beta"]) - 9.75) < 1e-9)
    r14 = next(r for r in sweeps_by_name["akn53_istar_hodge"] if abs(float(r["beta"]) - 14.0) < 1e-9)
    ax.set_title("Exp P3-3 & P3-4: Staggered Freezing of Bulk Faces (AKN 5/3, 0% Boundary)", fontweight="bold", pad=10)
    ax.set_xlabel(r"Inverse Coupling $\beta$")
    ax.set_ylabel(r"Unweighted Species Plaquette Action $\langle s_{\rm species} \rangle$")
    ax.set_xlim(7.9, 14.2)
    ax.set_ylim(-0.005, 0.165)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.90, facecolor="#0b1120", edgecolor="#334155")

    badge2 = (
        f"Measured Species Stratification (AKN 5/3 Hodge):\n"
        f"  b=9.45:  pp={float(r945['s_pp']):.5f} < op={float(r945['s_op']):.5f} < oo={float(r945['s_oo']):.5f}\n"
        f"  b=9.75:  pp={float(r975['s_pp']):.5f} < op={float(r975['s_op']):.5f} < oo={float(r975['s_oo']):.5f}\n"
        f"  b=14.0*  pp={float(r14['s_pp_cold']):.5f} < op={float(r14['s_op_cold']):.5f} < oo={float(r14['s_oo_cold']):.5f}\n"
        f"  (*vortex-free cold branch: oo/pp = {float(r14['s_oo_cold'])/max(float(r14['s_pp_cold']), 1e-9):.1f}x)"
    )
    ax.text(
        0.978,
        0.50,
        badge2,
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=6.9,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # ------------------------------------------------------------------
    # Panel 3: Open-Ball vs Periodic-Bulk Confound Decomposition (Cold Branch, Log Y)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ax.set_facecolor("#0f172a")
    curves_p3 = [
        ("open_r65_istar_hodge", "s_bdy_cold", f"Open Ball Boundary (n={open_ball['n_bdy_faces']}, f_inc=1)", c_crimson, "-", "D"),
        ("open_r65_istar_hodge", "s_cold", "Open Ball Total Weighted (Phase 12 domain)", "#fb7185", "--", "o"),
        ("open_r65_istar_hodge", "s_int_cold", f"Open Ball Interior (n={open_ball['n_int_faces']}, f_inc=2)", c_violet, ":", "v"),
        ("akn53_istar_hodge", "s_cold", "Periodic AKN 5/3 Hodge (0% bdy, Bulk)", c_emerald, "-", "o"),
        ("akn53_istar_unif", "s_cold", "Periodic AKN 5/3 Unif (0% bdy, Topology)", c_amber, "-.", "s"),
        ("cub13_istar", "s_cold", "Periodic Cubic 13^3 (0% bdy, Ref)", c_slate, "--", "^"),
    ]
    for name, key, lbl, col, ls, mk in curves_p3:
        bx_c, yv, _ = _xy(name, key, 8.5, 14.0)
        ax.semilogy(bx_c, np.maximum(yv, 1e-5), linestyle=ls, marker=mk, markersize=5.0, linewidth=1.9, color=col, label=lbl)

    p_open = peaks["open_r65_istar_hodge"]
    p_53h = peaks["akn53_istar_hodge"]
    p_53u = peaks["akn53_istar_unif"]
    p_c13 = peaks["cub13_istar"]
    ax.set_title("Exp P3-3: Open-Ball Surface Artifact vs. True Periodic Bulk (Cold Eq.)", fontweight="bold", pad=10)
    ax.set_xlabel(r"Inverse Coupling $\beta$")
    ax.set_ylabel(r"Frozen Residual Plaquette Action $\langle s_{\rm cold} \rangle$ (log scale)")
    ax.set_xlim(8.35, 14.2)
    ax.set_ylim(1.2e-4, 0.40)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.90, facecolor="#0b1120", edgecolor="#334155")

    badge3 = (
        f"beta=14.0 Vortex-Free Decomposition:\n"
        f"  Open Bdy (f=1):   {p_open['s_bdy_14']:.5f} ({p_open['s_bdy_14']/p_c13['s_14']:.1f}x Cub)\n"
        f"  Open Total (R=6.5): {p_open['s_14']:.5f} ({p_open['s_14']/p_c13['s_14']:.1f}x Cub)\n"
        f"  Open Interior:    {p_open['s_int_14']:.5f} ({p_open['s_int_14']/p_c13['s_14']:.1f}x Cub)\n"
        f"  Per. 5/3 Hodge:   {p_53h['s_14']:.5f} ({p_53h['s_14']/p_c13['s_14']:.1f}x Cub)\n"
        f"  Per. 5/3 Uniform: {p_53u['s_14']:.5f} ({p_53u['s_14']/p_c13['s_14']:.1f}x Cub)\n"
        f"  Per. Cubic 13^3:  {p_c13['s_14']:.5f} (1.0x)"
    )
    ax.text(
        0.024,
        0.035,
        badge3,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.9,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # ------------------------------------------------------------------
    # Panel 4: Finite-Volume Persistence (max_hyst vs N2) + Open Ball + beta=14 Inset
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.set_facecolor("#0f172a")
    n2_cub = np.array([1536.0, 6591.0])
    n2_akn = np.array([float(akn32["N2"]), float(akn53["N2"])])

    hy_cub = np.array([peaks["cub8_istar"]["max_hyst"], peaks["cub13_istar"]["max_hyst"]])
    hy_unif = np.array([peaks["akn32_istar_unif"]["max_hyst"], peaks["akn53_istar_unif"]["max_hyst"]])
    hy_hodge = np.array([peaks["akn32_istar_hodge"]["max_hyst"], peaks["akn53_istar_hodge"]["max_hyst"]])

    ax.plot(n2_cub, hy_cub, marker="^", markersize=7.8, linewidth=2.4, color=c_slate, label=f"Periodic Cubic I* ({hy_cub[0]:.4f}->{hy_cub[1]:.4f})")
    ax.plot(n2_akn, hy_unif, marker="s", markersize=7.4, linewidth=2.2, color=c_amber, label=f"Periodic AKN I* Unif ({hy_unif[0]:.4f}->{hy_unif[1]:.4f})")
    ax.plot(n2_akn, hy_hodge, marker="o", markersize=7.8, linewidth=2.5, color=c_emerald, label=f"Periodic AKN I* Hodge ({hy_hodge[0]:.4f}->{hy_hodge[1]:.4f})")
    ax.plot(
        [float(open_ball["N2"])],
        [p_open["max_hyst"]],
        marker="*",
        linestyle="None",
        markersize=12.5,
        color=c_crimson,
        label=f"Open Ball R=6.5 ({open_ball['bdy_pct']:.1f}% bdy, {p_open['max_hyst']:.4f})",
    )

    ax.set_title("Exp P3-4: 4.24x Finite-Volume Latent-Heat Persistence & Mimicry Audit", fontweight="bold", pad=10)
    ax.set_xlabel(r"Face Count $N_2$ ($3/2$: $1,728$ | $8^3$: $1,536$ | Open: $4,224$ | $13^3$: $6,591$ | $5/3$: $7,320$)")
    ax.set_ylabel(r"Peak Hysteresis Loop $\Delta s_{\rm hyst}^{\max}$")
    ax.set_xlim(950.0, 8000.0)
    ax.set_ylim(-0.003, 0.118)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=6.6, framealpha=0.90, facecolor="#0b1120", edgecolor="#334155")

    badge4 = (
        f"Periodic Torus Exactness (0% Bdy):\n"
        f"  AKN 3/2 & 5/3: chi=0, 0 bdy/orphan\n"
        f"  5/3 links: {deg3_pct_53:.1f}% deg=3 | {minw_pct_53:.1f}% w=phi^2\n"
        f"  beta=1 SU(2): {sc_rel_diff_32:.3f}% (3/2), {sc_rel_diff_53:.3f}% (5/3)\n"
        f"  Mimicry (b<=5): max|dS|={mimicry_err:.4f}\n"
        f"  Vol 2 Cv_pk: Op={p_open['Cv_max']:.1f}, H={p_53h['Cv_max']:.1f}, U={p_53u['Cv_max']:.1f}, C={p_c13['Cv_max']:.1f}"
    )
    ax.text(
        0.018,
        0.725,
        badge4,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.4,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # Upper-right inset completely above all curves showing beta=14 vortex-free activity
    ax_in = ax.inset_axes([0.60, 0.53, 0.37, 0.38], facecolor="#0b1120")
    bar_labels = ["Open Bdy", "Open Int", "5/3 Hodge", "5/3 Unif", "Cubic 13^3"]
    bar_vals = [p_open["s_bdy_14"], p_open["s_int_14"], p_53h["s_14"], p_53u["s_14"], p_c13["s_14"]]
    bar_cols = [c_crimson, c_violet, c_emerald, c_amber, c_slate]
    y_pos = np.arange(len(bar_labels))
    ax_in.barh(y_pos, bar_vals, color=bar_cols, edgecolor="#334155", height=0.66)
    ax_in.set_xscale("log")
    ax_in.set_xlim(1e-4, 2.5e-1)
    ax_in.set_yticks(y_pos)
    ax_in.set_yticklabels(bar_labels, fontsize=6.9)
    ax_in.invert_yaxis()
    ax_in.set_title(r"$\beta=14$ Cold Eq. Activity (log)", fontsize=7.4, pad=4, color="#e2e8f0")
    ax_in.tick_params(axis="x", labelsize=6.7)
    ax_in.grid(True, axis="x", linestyle="--", alpha=0.3)

    fig.suptitle(
        "Pillar 3 Audit: Periodic Fibonacci AKN (0% Boundary) Yang-Mills Hysteresis, Bulk Species Stratification & Confound Isolation",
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
    print("PILLAR 3 BENCHMARK: PERIODIC FIBONACCI AKN APPROXIMANT (0% BOUNDARY) YANG-MILLS")
    print("=" * 84)

    out_dir = _REPO_ROOT / "outputs" / "whitney"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # [0] Zero-FFT AST Audit & Exp P3-1 Geometry + Strong-Coupling Checks
    # ------------------------------------------------------------------
    n_files = _assert_zero_fft(
        [
            _REPO_ROOT / "engines" / "periodic_akn_approximant.py",
            _REPO_ROOT / "benchmarks" / "whitney" / "test_pillar3_periodic_ym.py",
        ]
    )
    print(f"[0] Zero-FFT AST audit clean ({n_files} files)")

    akn11 = build_periodic_akn_approximant(1, 1)
    akn21 = build_periodic_akn_approximant(1, 2)
    akn32 = build_periodic_akn_approximant(2, 3)
    akn53 = build_periodic_akn_approximant(3, 5)
    cub8 = build_periodic_cubic_torus(8)
    cub13 = build_periodic_cubic_torus(13)
    open_ball = build_open_akn_ball(R_phys=6.5)

    assert (akn32["N0"], akn32["N1"], akn32["N2"], akn32["N3"]) == (576, 1728, 1728, 576)
    assert (akn53["N0"], akn53["N1"], akn53["N2"], akn53["N3"]) == (2440, 7320, 7320, 2440)
    for cx_p in (akn11, akn21, akn32, akn53):
        assert cx_p["chi"] == 0 and cx_p["vol_err"] < 1e-13 and cx_p["n_bdy_faces"] == 0

    deg3_32, minw_32, phi_sq = _link_weight_summary(akn32)
    deg3_53, minw_53, _ = _link_weight_summary(akn53)

    runner = PeriodicAKNYangMillsRunner()
    st_32 = runner.verify_staple_identity(akn32["lat_hodge"], seed=301, color=0)
    st_53 = runner.verify_staple_identity(akn53["lat_hodge"], seed=302, color=0)
    st_c8 = runner.verify_staple_identity(cub8["lat_uniform"], seed=303, color=0)
    st_ob = runner.verify_staple_identity(open_ball["lat_hodge"], seed=304, color=3)
    assert max(st_32, st_53, st_c8, st_ob) < 1e-13

    print("[1] Exp P3-1 Periodic Approximants & Open Ball:")
    for cx_p in (akn11, akn21, akn32, akn53):
        print(
            f"    {cx_p['name']:8s} | N=({cx_p['N0']},{cx_p['N1']},{cx_p['N2']},{cx_p['N3']}) "
            f"| L={cx_p['L_box']:.4f} | chi={cx_p['chi']} | bdy={cx_p['n_bdy_faces']} "
            f"| colors={cx_p['n_colors']} | link_deg={cx_p['deg_face_counts']}"
        )
    print(
        f"    Link weights: AKN3/2 deg_face==3 {100*deg3_32:.1f}% (w=phi^2={phi_sq:.3f}: {100*minw_32:.1f}%) | "
        f"AKN5/3 deg_face==3 {100*deg3_53:.1f}% (w=phi^2: {100*minw_53:.1f}%)"
    )
    print(
        f"    OpenBall | N=({open_ball['N0']},{open_ball['N1']},{open_ball['N2']},{open_ball['N3']}) "
        f"| int={open_ball['n_int_faces']}, bdy={open_ball['n_bdy_faces']} ({open_ball['bdy_pct']:.2f}% bdy+orphan)"
    )
    print(f"    Staple identity max err: {max(st_32, st_53, st_c8, st_ob):.2e} (< 1e-13)")

    # Beta = 1.0 continuous SU(2) strong-coupling normalization verification
    sc_32u = runner.run_beta_point(akn32["lat_uniform"], 1.0, mode="su2", n_therm=50, n_meas=150, seed=11)
    sc_32h = runner.run_beta_point(akn32["lat_hodge"], 1.0, mode="su2", n_therm=50, n_meas=150, seed=12)
    sc_53u = runner.run_beta_point(akn53["lat_uniform"], 1.0, mode="su2", n_therm=50, n_meas=150, seed=13)
    sc_53h = runner.run_beta_point(akn53["lat_hodge"], 1.0, mode="su2", n_therm=50, n_meas=150, seed=14)
    sc_c8 = runner.run_beta_point(cub8["lat_uniform"], 1.0, mode="su2", n_therm=50, n_meas=150, seed=15)
    sc_c13 = runner.run_beta_point(cub13["lat_uniform"], 1.0, mode="su2", n_therm=50, n_meas=150, seed=16)

    d32_u = abs(sc_32u["s_mean"] - sc_c8["s_mean"]) / sc_c8["s_mean"]
    d53_u = abs(sc_53u["s_mean"] - sc_c13["s_mean"]) / sc_c13["s_mean"]
    d32_unw = abs(sc_32h["s_unw_mean"] - sc_c8["s_mean"]) / sc_c8["s_mean"]
    d_32_53_h = abs(sc_32h["s_mean"] - sc_53h["s_mean"]) / sc_53h["s_mean"]
    jensen_pred = 0.25 * float(np.var(akn53["w_hodge"]))
    assert max(d32_u, d53_u, d32_unw, d_32_53_h) < 0.005
    print(
        f"    Strong-coupling beta=1.0 SU(2): Cub8={sc_c8['s_mean']:.5f}, AKN3/2_U={sc_32u['s_mean']:.5f} (diff={100*d32_u:.3f}%), "
        f"Cub13={sc_c13['s_mean']:.5f}, AKN5/3_U={sc_53u['s_mean']:.5f} (diff={100*d53_u:.3f}%)"
    )
    print(
        f"    Hodge beta=1.0 SU(2): AKN3/2_H={sc_32h['s_mean']:.5f} (unw={sc_32h['s_unw_mean']:.5f}, diff_c8={100*d32_unw:.3f}%), "
        f"AKN5/3_H={sc_53h['s_mean']:.5f} (shift=-{sc_53u['s_mean']-sc_53h['s_mean']:.5f} vs Jensen -0.25*Var(w)=-{jensen_pred:.5f})"
    )

    # ------------------------------------------------------------------
    # [2] Exp P3-2: Confound-Free 0%-Boundary Sweeps on Vol 1 (3/2 vs 8^3)
    # ------------------------------------------------------------------
    print("\n[2] Exp P3-2: Confound-Free 0%-Boundary Hysteresis & Freezing Sweep (AKN 3/2 vs. Cubic 8^3)")
    betas_v1 = (1.0, 3.0, 5.0, 7.0, 8.0, 8.5, 9.0, 9.15, 9.3, 9.45, 9.6, 9.75, 9.9, 10.1, 10.5, 11.0, 12.0, 14.0)
    cold_v1 = (8.5, 9.0, 9.15, 9.3, 9.45, 9.6, 9.75, 9.9, 10.1, 10.5, 11.0, 12.0, 14.0)

    sweeps_by_name: dict[str, list[dict[str, object]]] = {}
    sweeps_by_name["akn32_su2_hodge"] = runner.run_beta_sweep(
        "akn32_su2_hodge",
        akn32["lat_hodge"],
        betas_v1,
        mode="su2",
        n_reps=1,
        n_therm_out=40,
        n_meas_out=80,
        n_therm_tr=50,
        n_meas_tr=100,
        tr_window=(9.0, 9.9),
        seed_base=1100,
    )
    sweeps_by_name["akn32_istar_hodge"] = runner.run_beta_sweep(
        "akn32_istar_hodge",
        akn32["lat_hodge"],
        betas_v1,
        mode="istar",
        n_reps=3,
        n_therm_out=35,
        n_meas_out=70,
        n_therm_tr=100,
        n_meas_tr=180,
        tr_window=(9.0, 9.9),
        seed_base=1200,
        cold_betas=cold_v1,
        n_reps_cold=2,
        n_therm_cold=60,
        n_meas_cold=100,
        sub_masks=akn32["species_masks"],
    )
    sweeps_by_name["akn32_istar_unif"] = runner.run_beta_sweep(
        "akn32_istar_unif",
        akn32["lat_uniform"],
        betas_v1,
        mode="istar",
        n_reps=3,
        n_therm_out=35,
        n_meas_out=70,
        n_therm_tr=100,
        n_meas_tr=180,
        tr_window=(9.0, 9.9),
        seed_base=1300,
        cold_betas=cold_v1,
        n_reps_cold=2,
        n_therm_cold=60,
        n_meas_cold=100,
        sub_masks=akn32["species_masks"],
    )
    sweeps_by_name["cub8_istar"] = runner.run_beta_sweep(
        "cub8_istar",
        cub8["lat_uniform"],
        betas_v1,
        mode="istar",
        n_reps=3,
        n_therm_out=35,
        n_meas_out=70,
        n_therm_tr=100,
        n_meas_tr=180,
        tr_window=(9.0, 9.9),
        seed_base=1400,
        cold_betas=cold_v1,
        n_reps_cold=2,
        n_therm_cold=60,
        n_meas_cold=100,
    )

    mimicry_err = max(
        abs(float(r_i["s_mean"]) - float(r_s["s_mean"]))
        for r_i, r_s in zip(sweeps_by_name["akn32_istar_hodge"], sweeps_by_name["akn32_su2_hodge"])
        if float(r_i["beta"]) <= 5.0
    )
    assert mimicry_err < 0.015, f"Strong-coupling I* mimicry failed: {mimicry_err}"

    # ------------------------------------------------------------------
    # [3] Exp P3-3: Open-Ball R=6.5 Decomposition (Interior vs Boundary)
    # ------------------------------------------------------------------
    print("\n[3] Exp P3-3: Open-Ball R=6.5 Confound Decomposition & Bulk Staggered Species")
    betas_open = (5.0, 8.0, 8.5, 9.0, 9.15, 9.3, 9.45, 9.6, 9.75, 9.9, 10.1, 10.5, 11.0, 12.0, 14.0)
    cold_open = cold_v1
    open_masks = {"int": open_ball["int_mask"], "bdy": open_ball["bdy_mask"], **open_ball["species_masks"]}
    sweeps_by_name["open_r65_istar_hodge"] = runner.run_beta_sweep(
        "open_r65_istar_hodge",
        open_ball["lat_hodge"],
        betas_open,
        mode="istar",
        n_reps=1,
        n_therm_out=35,
        n_meas_out=70,
        n_therm_tr=100,
        n_meas_tr=180,
        tr_window=(8.5, 9.9),
        seed_base=2100,
        cold_betas=cold_open,
        n_reps_cold=1,
        n_therm_cold=60,
        n_meas_cold=100,
        sub_masks=open_masks,
    )

    # ------------------------------------------------------------------
    # [4] Exp P3-4: 4.24x Finite-Volume Persistence on Vol 2 (5/3 vs 13^3)
    # ------------------------------------------------------------------
    print("\n[4] Exp P3-4: 4.24x Finite-Volume Persistence Sweep (AKN 5/3 vs. Cubic 13^3)")
    betas_v2 = betas_open
    cold_v2 = cold_v1

    sweeps_by_name["akn53_istar_hodge"] = runner.run_beta_sweep(
        "akn53_istar_hodge",
        akn53["lat_hodge"],
        betas_v2,
        mode="istar",
        n_reps=2,
        n_therm_out=30,
        n_meas_out=60,
        n_therm_tr=80,
        n_meas_tr=140,
        tr_window=(9.15, 9.9),
        seed_base=3100,
        cold_betas=cold_v2,
        n_reps_cold=1,
        n_therm_cold=60,
        n_meas_cold=100,
        sub_masks=akn53["species_masks"],
    )
    sweeps_by_name["akn53_istar_unif"] = runner.run_beta_sweep(
        "akn53_istar_unif",
        akn53["lat_uniform"],
        betas_v2,
        mode="istar",
        n_reps=2,
        n_therm_out=30,
        n_meas_out=60,
        n_therm_tr=80,
        n_meas_tr=140,
        tr_window=(9.15, 9.9),
        seed_base=3200,
        cold_betas=cold_v2,
        n_reps_cold=1,
        n_therm_cold=60,
        n_meas_cold=100,
        sub_masks=akn53["species_masks"],
    )
    sweeps_by_name["cub13_istar"] = runner.run_beta_sweep(
        "cub13_istar",
        cub13["lat_uniform"],
        betas_v2,
        mode="istar",
        n_reps=2,
        n_therm_out=30,
        n_meas_out=60,
        n_therm_tr=80,
        n_meas_tr=140,
        tr_window=(9.15, 9.9),
        seed_base=3300,
        cold_betas=cold_v2,
        n_reps_cold=1,
        n_therm_cold=60,
        n_meas_cold=100,
    )

    # ------------------------------------------------------------------
    # [5] Compute Peaks & Enforce Physically Airtight Assertions
    # ------------------------------------------------------------------
    peaks: dict[str, dict[str, float]] = {
        name: _peak_metrics(rows) for name, rows in sweeps_by_name.items() if "su2" not in name
    }

    for nm, pk in peaks.items():
        print(
            f"    {nm:21s} | max_hyst={pk['max_hyst']:.5f} (@{pk['beta_hyst_peak']:4.2f}, area={pk['hyst_area']:.5f}) "
            f"| Cv_pk={pk['Cv_max']:5.2f}+/-{pk['Cv_peak_err']:4.2f} (@{pk['beta_peak']:4.2f}) "
            f"| s_cold(14)={pk['s_14']:.5f} (hot={pk['s_hot_14']:.5f})"
        )

    # Open-ball surface-melting confound proof
    assert peaks["open_r65_istar_hodge"]["max_hyst"] < 0.40 * peaks["akn32_istar_hodge"]["max_hyst"]
    assert peaks["open_r65_istar_hodge"]["max_hyst"] < 0.40 * peaks["akn53_istar_hodge"]["max_hyst"]
    assert peaks["open_r65_istar_hodge"]["Cv_max"] < peaks["akn32_istar_hodge"]["Cv_max"]
    assert peaks["open_r65_istar_hodge"]["Cv_max"] < peaks["akn53_istar_hodge"]["Cv_max"]

    # Genuine 0%-boundary bulk latent-heat reduction vs matched periodic Cubic
    assert peaks["akn32_istar_hodge"]["max_hyst"] < peaks["cub8_istar"]["max_hyst"]
    assert peaks["akn32_istar_unif"]["max_hyst"] < peaks["cub8_istar"]["max_hyst"]
    assert peaks["akn53_istar_hodge"]["max_hyst"] < peaks["cub13_istar"]["max_hyst"]
    assert peaks["akn53_istar_unif"]["max_hyst"] < peaks["cub13_istar"]["max_hyst"]

    # First-order persistence across 4.24x volume on 0%-boundary periodic tori
    assert peaks["akn53_istar_hodge"]["max_hyst"] > 0.020
    assert peaks["akn53_istar_unif"]["max_hyst"] > 0.020
    assert peaks["cub13_istar"]["max_hyst"] > 0.030

    # Vortex-free cold-equilibrium beta=14.0 activity hierarchy & volume invariance
    assert (
        peaks["akn32_istar_hodge"]["s_14"]
        > peaks["akn32_istar_unif"]["s_14"]
        > peaks["cub8_istar"]["s_14"]
    ), "Vol 1 cold beta=14 ordering failed"

    assert (
        peaks["akn53_istar_hodge"]["s_14"]
        > peaks["akn53_istar_unif"]["s_14"]
        > peaks["cub13_istar"]["s_14"]
    ), "Vol 2 cold beta=14 ordering failed"

    assert (
        peaks["open_r65_istar_hodge"]["s_bdy_14"]
        > peaks["open_r65_istar_hodge"]["s_14"]
        > peaks["open_r65_istar_hodge"]["s_int_14"]
        > peaks["akn53_istar_hodge"]["s_14"]
    ), "OpenBall vs Periodic AKN 5/3 cold beta=14 ordering failed"

    rel_s14_fv = abs(peaks["akn53_istar_hodge"]["s_14"] - peaks["akn32_istar_hodge"]["s_14"]) / peaks["akn53_istar_hodge"]["s_14"]
    assert rel_s14_fv < 0.15, f"Finite-volume s_14 invariance check failed: {rel_s14_fv}"

    # Staggered bulk species freezing on both periodic volumes
    for ens in ("akn32_istar_hodge", "akn53_istar_hodge"):
        for b_chk in (9.45, 9.75):
            rc = next(r for r in sweeps_by_name[ens] if abs(float(r["beta"]) - b_chk) < 1e-9)
            assert float(rc["s_pp"]) < float(rc["s_op"]) < float(rc["s_oo"]), (
                f"Expected s_pp < s_op < s_oo on {ens} beta={b_chk}: {rc}"
            )
        r14 = next(r for r in sweeps_by_name[ens] if abs(float(r["beta"]) - 14.0) < 1e-9)
        assert float(r14["s_pp_cold"]) < float(r14["s_op_cold"]) < float(r14["s_oo_cold"]), (
            f"Expected s_pp_cold < s_op_cold < s_oo_cold on {ens} beta=14.0: {r14}"
        )

    soft32_c = peaks["cub8_istar"]["Cv_max"] / peaks["akn32_istar_hodge"]["Cv_max"]
    soft32_u = peaks["akn32_istar_unif"]["Cv_max"] / peaks["akn32_istar_hodge"]["Cv_max"]
    soft53_c = peaks["cub13_istar"]["Cv_max"] / peaks["akn53_istar_hodge"]["Cv_max"]
    soft53_u = peaks["akn53_istar_unif"]["Cv_max"] / peaks["akn53_istar_hodge"]["Cv_max"]
    grow_cub = peaks["cub13_istar"]["Cv_max"] / peaks["cub8_istar"]["Cv_max"]
    grow_unif = peaks["akn53_istar_unif"]["Cv_max"] / peaks["akn32_istar_unif"]["Cv_max"]
    grow_hodge = peaks["akn53_istar_hodge"]["Cv_max"] / peaks["akn32_istar_hodge"]["Cv_max"]
    print(f"\n    Hysteresis ratio (0% Bdy): 3/2 H/Cub={100*peaks['akn32_istar_hodge']['max_hyst']/peaks['cub8_istar']['max_hyst']:.1f}%, 5/3 H/Cub={100*peaks['akn53_istar_hodge']['max_hyst']/peaks['cub13_istar']['max_hyst']:.1f}%")
    print(f"    Cv_max Softening (Vol 2):  5/3 -> Cub/Hodge={soft53_c:.2f}x, Unif/Hodge={soft53_u:.2f}x | OpenBall={peaks['open_r65_istar_hodge']['Cv_max']:.2f}")
    print(
        f"    beta=14 Cold Eq.:          Open_Bdy={peaks['open_r65_istar_hodge']['s_bdy_14']:.5f}, "
        f"Open_Tot={peaks['open_r65_istar_hodge']['s_14']:.5f}, Open_Int={peaks['open_r65_istar_hodge']['s_int_14']:.5f}, "
        f"Per5/3_H={peaks['akn53_istar_hodge']['s_14']:.5f}, Per5/3_U={peaks['akn53_istar_unif']['s_14']:.5f}, "
        f"Cub13={peaks['cub13_istar']['s_14']:.5f}"
    )

    # ------------------------------------------------------------------
    # [6] Export 3 Audited Finite CSVs + 4-Panel Figure
    # ------------------------------------------------------------------
    all_sweep_rows = [row for rows in sweeps_by_name.values() for row in rows]

    overlap_betas = (8.5, 9.0, 9.15, 9.3, 9.45, 9.6, 9.75, 9.9, 10.1, 10.5, 11.0, 12.0, 14.0)
    decomp_rows: list[dict[str, object]] = []
    for bf in overlap_betas:
        ro = next(r for r in sweeps_by_name["open_r65_istar_hodge"] if abs(float(r["beta"]) - bf) < 1e-9)
        r32h = next(r for r in sweeps_by_name["akn32_istar_hodge"] if abs(float(r["beta"]) - bf) < 1e-9)
        r32u = next(r for r in sweeps_by_name["akn32_istar_unif"] if abs(float(r["beta"]) - bf) < 1e-9)
        rc8 = next(r for r in sweeps_by_name["cub8_istar"] if abs(float(r["beta"]) - bf) < 1e-9)
        r53h = next(r for r in sweeps_by_name["akn53_istar_hodge"] if abs(float(r["beta"]) - bf) < 1e-9)
        r53u = next(r for r in sweeps_by_name["akn53_istar_unif"] if abs(float(r["beta"]) - bf) < 1e-9)
        rc13 = next(r for r in sweeps_by_name["cub13_istar"] if abs(float(r["beta"]) - bf) < 1e-9)
        decomp_rows.append(
            {
                "beta": bf,
                "branch": "downward_cold",
                "open_total": float(ro["s_cold"]),
                "open_int": float(ro["s_int_cold"]),
                "open_bdy": float(ro["s_bdy_cold"]),
                "open_oo": float(ro["s_oo_cold"]),
                "open_op": float(ro["s_op_cold"]),
                "open_pp": float(ro["s_pp_cold"]),
                "akn32_hodge": float(r32h["s_cold"]),
                "akn32_unif": float(r32u["s_cold"]),
                "cub8": float(rc8["s_cold"]),
                "akn53_hodge": float(r53h["s_cold"]),
                "akn53_unif": float(r53u["s_cold"]),
                "cub13": float(rc13["s_cold"]),
            }
        )

    vol_map = {
        "akn32_istar_hodge": ("AKN_3/2", "Periodic", 0.0, akn32["N2"], akn32["n_colors"], grow_hodge, "cub8_istar", "akn32_istar_unif"),
        "akn32_istar_unif": ("AKN_3/2", "Periodic", 0.0, akn32["N2"], akn32["n_colors"], grow_unif, "cub8_istar", "akn32_istar_unif"),
        "cub8_istar": ("Cubic_8^3", "Periodic", 0.0, cub8["N2"], cub8["n_colors"], grow_cub, "cub8_istar", "akn32_istar_unif"),
        "open_r65_istar_hodge": ("OpenBall_R6.5", "OpenBall", open_ball["bdy_pct"], open_ball["N2"], 12, 1.0, "cub13_istar", "akn53_istar_unif"),
        "akn53_istar_hodge": ("AKN_5/3", "Periodic", 0.0, akn53["N2"], akn53["n_colors"], grow_hodge, "cub13_istar", "akn53_istar_unif"),
        "akn53_istar_unif": ("AKN_5/3", "Periodic", 0.0, akn53["N2"], akn53["n_colors"], grow_unif, "cub13_istar", "akn53_istar_unif"),
        "cub13_istar": ("Cubic_13^3", "Periodic", 0.0, cub13["N2"], cub13["n_colors"], grow_cub, "cub13_istar", "akn53_istar_unif"),
    }
    summary_rows: list[dict[str, object]] = []
    for ens_name, (lat_nm, bdy_tp, bdy_pct, n2_v, n_col, fv_grow, ref_cub, ref_unif) in vol_map.items():
        pk = peaks[ens_name]
        soft_vs_cub = peaks[ref_cub]["Cv_max"] / pk["Cv_max"]
        soft_vs_unif = peaks[ref_unif]["Cv_max"] / pk["Cv_max"]
        summary_rows.append(
            {
                "ensemble": ens_name,
                "lattice": lat_nm,
                "boundary_type": bdy_tp,
                "bdy_pct": float(bdy_pct),
                "N2": int(n2_v),
                "n_colors": int(n_col),
                "beta_peak": pk["beta_peak"],
                "Cv_max": pk["Cv_max"],
                "Cv_pooled_at_peak": pk["Cv_pooled_at_peak"],
                "Cv_peak_err": pk["Cv_peak_err"],
                "softening_vs_matched_cubic": float(soft_vs_cub),
                "softening_vs_matched_unif": float(soft_vs_unif),
                "fv_growth_factor": float(fv_grow),
                "max_hysteresis": pk["max_hyst"],
                "beta_hyst_peak": pk["beta_hyst_peak"],
                "hyst_area": pk["hyst_area"],
                "max_cold_slope": pk["max_cold_slope"],
                "s_beta14": pk["s_14"],
                "s_hot_beta14": pk["s_hot_14"],
                "s_int_beta14": pk["s_int_14"],
                "s_bdy_beta14": pk["s_bdy_14"],
                "su2_sc_diff_32_pct": float(100.0 * d32_u),
                "su2_sc_diff_53_pct": float(100.0 * d53_u),
                "mimicry_err_max": float(mimicry_err),
            }
        )

    sum_csv = out_dir / "pillar3_periodic_ym_summary.csv"
    sweep_csv = out_dir / "pillar3_beta_sweeps.csv"
    decomp_csv = out_dir / "pillar3_boundary_decomposition.csv"

    _write_csv(sum_csv, list(summary_rows[0].keys()), summary_rows)
    _write_csv(sweep_csv, list(all_sweep_rows[0].keys()), all_sweep_rows)
    _write_csv(decomp_csv, list(decomp_rows[0].keys()), decomp_rows)

    fig_path = out_dir / "pillar3_periodic_ym_audit.png"
    _render_figure(
        fig_path,
        akn32,
        akn53,
        open_ball,
        sweeps_by_name,
        peaks,
        mimicry_err,
        100.0 * d32_u,
        100.0 * d53_u,
        100.0 * deg3_53,
        100.0 * minw_53,
    )

    elapsed = time.perf_counter() - t0
    print(f"\n[5] Exported 3 audited CSVs (0 NaN/Inf) + figure to {out_dir}")
    print(f"    Figure: {fig_path}")
    print(f"    Total Pillar 3 benchmark runtime: {elapsed:.2f}s")
    print("=" * 84)


if __name__ == "__main__":
    run_benchmark()
