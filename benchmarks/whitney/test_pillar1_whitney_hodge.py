r"""Pillar 1 Benchmark: Diagonal Barycentric (v1) vs. Whitney Non-Diagonal (v2) Hodge Stars.

Executes headless verification experiments P1-A through P1-D in the
Hybrid-Whitney suite, audits AST zero-FFT compliance and CSV finiteness, exports 4 rectangular CSVs,
and renders ``outputs/whitney/pillar1_whitney_hodge_audit.png``.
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

from engines.whitney_hodge_akn import (  # noqa: E402
    PrunedWhitneyAKNComplex,
    WhitneyHodgeAuditEngine,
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
    ball: PrunedWhitneyAKNComplex,
    bar: PrunedWhitneyAKNComplex,
    p1a: dict[str, object],
    p1b: dict[str, object],
    p1c: dict[str, object],
    p1d: dict[str, dict[str, float]],
) -> None:
    """Render 4-panel dark-theme diagnostic figure matching Phases 9-15 palette."""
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

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=180)
    fig.patch.set_facecolor("#0b1120")

    c_diag = "#f59e0b"
    c_whit = "#22d3ee"
    c_em = "#34d399"
    c_kd = "#a78bfa"
    c_warn = "#f43f5e"

    # ------------------------------------------------------------------
    # Panel 1: Patch Test & Static Linear Harmonic Error (Log Scale)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ax.set_facecolor("#0f172a")
    sum_a = p1a["summary"]
    sum_b = p1b["summary"]
    labels = [
        "Cell 1-Form\nPatch Max",
        "Cell 2-Form\nPatch Max",
        "Bar Global\n1-Form Max",
        "Bar Global\n2-Form Max",
        "Harmonic\n|Phi - k.x|",
    ]
    diag_vals = [
        max(sum_a["diag"]["ball_cell_1f_max"], 1e-16),
        max(sum_a["diag"]["ball_cell_2f_max"], 1e-16),
        max(sum_a["diag"]["bar_global_1f_max"], 1e-16),
        max(sum_a["diag"]["bar_global_2f_max"], 1e-16),
        max(sum_b["diag"]["max_lin_err"], 1e-16),
    ]
    whit_vals = [
        max(sum_a["whitney"]["ball_cell_1f_max"], 1e-16),
        max(sum_a["whitney"]["ball_cell_2f_max"], 1e-16),
        max(sum_a["whitney"]["bar_global_1f_max"], 1e-16),
        max(sum_a["whitney"]["bar_global_2f_max"], 1e-16),
        max(sum_b["whitney"]["max_lin_err"], 1e-16),
    ]
    x_pos = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x_pos - w / 2, diag_vals, width=w, color=c_diag, alpha=0.92, label="v1 Diagonal Barycentric")
    b2 = ax.bar(x_pos + w / 2, whit_vals, width=w, color=c_whit, alpha=0.92, label="v2 Exact Whitney")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 5.0e6)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Relative / Max Error (log10)")
    ax.set_title("Exp P1-A / P1-B: Exact Patch Test & Harmonic Linearity", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.axhline(1e-13, color="#64748b", linestyle=":", linewidth=1.0, label="1e-13 Exactness Threshold")

    for rect, val in zip(b1, diag_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, val * 1.5, f"{val:.1e}", ha="center", va="bottom", fontsize=7.0, color=c_diag, rotation=35)
    for rect, val in zip(b2, whit_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, val * 1.5, f"{val:.1e}", ha="center", va="bottom", fontsize=7.0, color=c_whit, rotation=35)

    badge1 = (
        f"Pruned R=6.5: {ball.N0},{ball.N1},{ball.N2},{ball.N3}\n"
        f"Orphans: {ball.orphans[0]}/{ball.orphans[1]}/{ball.orphans[2]}\n"
        f"eps_eff: {sum_b['diag']['eps_eff_mean']:.5f} -> {sum_b['whitney']['eps_eff_mean']:.8f}\n"
        f"mu^-1:   {sum_b['diag']['mu_inv_eff_mean']:.5f} -> {sum_b['whitney']['mu_inv_eff_mean']:.8f}"
    )
    ax.text(
        0.02,
        0.97,
        badge1,
        transform=ax.transAxes,
        fontsize=7.4,
        family="monospace",
        va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#020617", edgecolor="#334155", alpha=0.92),
    )
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.88, facecolor="#020617", edgecolor="#334155")

    # ------------------------------------------------------------------
    # Panel 2: Internal Form-Sector Consistency & Eigenvalue Ratios
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ax.set_facecolor("#0f172a")
    cats = ["Static\nsqrt(mu^-1/eps)", "Neumann Ball\nsqrt(lam3/lam0)", "Dirichlet/Nat\nsqrt(lam3/lam0)"]
    d_rat = [
        sum_b["diag"]["constitutive_speed_ratio"],
        sum_b["diag"]["neumann_speed_ratio"],
        sum_b["diag"]["dirichlet_speed_ratio"],
    ]
    w_rat = [
        sum_b["whitney"]["constitutive_speed_ratio"],
        sum_b["whitney"]["neumann_speed_ratio"],
        sum_b["whitney"]["dirichlet_speed_ratio"],
    ]
    xp2 = np.arange(len(cats))
    r1 = ax.bar(xp2 - w / 2, d_rat, width=w, color=c_diag, alpha=0.92, label="v1 Diagonal Barycentric")
    r2 = ax.bar(xp2 + w / 2, w_rat, width=w, color=c_whit, alpha=0.92, label="v2 Exact Whitney")
    ax.axhline(1.0, color=c_em, linestyle="--", linewidth=1.3, label="Exact Continuum Isospectrality (1.0)")
    ax.set_ylim(0.85, 1.30)
    ax.set_xticks(xp2)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylabel("Sector Ratio (2/3-Form vs. 0/1-Form)")
    ax.set_title("Exp P1-B: Constitutive & Cavity Eigenmode Alignment", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    for rect, val in zip(r1, d_rat):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.005, f"{val:.4f}", ha="center", va="bottom", fontsize=7.8, color=c_diag)
    for rect, val in zip(r2, w_rat):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.005, f"{val:.4f}", ha="center", va="bottom", fontsize=7.8, color=c_whit)

    badge2 = (
        f"Static Constitutive Split:\n"
        f"  v1 Diag   : {sum_b['diag']['constitutive_split_pct']:.3f}%\n"
        f"  v2 Whitney: {sum_b['whitney']['constitutive_split_pct']:.2e}%\n"
        f"Neumann (same boundary):\n"
        f"  {sum_b['diag']['neumann_split_pct']:.2f}% -> {sum_b['whitney']['neumann_split_pct']:.2f}%"
    )
    ax.text(
        0.98,
        0.74,
        badge2,
        transform=ax.transAxes,
        fontsize=7.3,
        family="monospace",
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#020617", edgecolor="#334155", alpha=0.92),
    )
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.88, facecolor="#020617", edgecolor="#334155")

    # ------------------------------------------------------------------
    # Panel 3: Live Whitney Wave Profiles on Shared Pruned Bar
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ax.set_facecolor("#0f172a")
    snaps = p1c["snapshots"]
    xs_s = snaps["x_snap"]
    em_re = snaps["em_by_re_x"]
    em_env = snaps["em_by_env_x"]
    em_scale = float(np.max(em_env)) if float(np.max(em_env)) > 0.0 else 1.0
    ax.plot(xs_s, em_env / em_scale, color=c_em, linewidth=1.7, label="Whitney Maxwell |B_y(x)| env (om=1.22)")
    ax.plot(xs_s, em_re / em_scale, color="#6ee7b7", linewidth=1.0, alpha=0.8, linestyle="--", label="Whitney Maxwell Re(B_y) snapshot")
    ax.plot(xs_s, snaps["kd_t0"], color="#94a3b8", linewidth=1.5, linestyle=":", label="Whitney KD |Psi(x)|^2 (t = 0.0)")
    ax.plot(
        xs_s,
        snaps["kd_t96"],
        color=c_kd,
        linewidth=2.0,
        label=f"Whitney KD |Psi(x)|^2 (t = 9.6, vg={p1c['summary']['whitney']['vg_kd_pkt']:.3f})",
    )
    ax.axvline(-12.0, color=c_warn, linestyle=":", linewidth=0.9, alpha=0.65)
    ax.axvline(12.0, color=c_warn, linestyle=":", linewidth=0.9, alpha=0.65, label="CW Sponge Start (|x| = 12)")
    ax.set_xlim(-18.0, 18.0)
    ax.set_ylim(-0.90, 1.52)
    ax.set_xlabel("Axial Position x [AKN bonds] (|x| <= 18, r_perp <= 2.4)")
    ax.set_ylabel("Normalized Amplitude / Density")
    ax.set_title(f"Exp P1-C: Live Waves on Shared Bar ({bar.N_tot:,} Cochains)", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.88, facecolor="#020617", edgecolor="#334155")

    # ------------------------------------------------------------------
    # Panel 4: Measured Wave Speeds & Photon-Fermion Split + Invariants
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.set_facecolor("#0f172a")
    sum_c = p1c["summary"]
    groups = ["v1 Diagonal\nBarycentric", "v2 Exact\nWhitney"]
    gx = np.arange(len(groups))
    w3 = 0.23
    c_ems = [sum_c["diag"]["c_em"], sum_c["whitney"]["c_em"]]
    c_kds = [sum_c["diag"]["c_kd_cw"], sum_c["whitney"]["c_kd_cw"]]
    v_pkts = [sum_c["diag"]["vg_kd_pkt"], sum_c["whitney"]["vg_kd_pkt"]]

    g1 = ax.bar(gx - w3, c_ems, width=w3, color=c_em, alpha=0.92, label="c_EM (Maxwell Bar Dispersion)")
    g2 = ax.bar(gx, c_kds, width=w3, color=c_whit, alpha=0.92, label="c_KD (Implicit Midpoint CW)")
    g3 = ax.bar(gx + w3, v_pkts, width=w3, color=c_kd, alpha=0.92, label="v_g,KD (Dressed Packet)")

    ax.axhline(1.0, color="#64748b", linestyle="--", linewidth=1.1, label="Continuum Light Speed c = 1.0")
    ax.set_ylim(0.0, 1.48)
    ax.set_xticks(gx)
    ax.set_xticklabels(groups, fontsize=9.2)
    ax.set_ylabel("Measured Propagation Speed [bonds / tick]")
    ax.set_title("Exp P1-C / P1-D: Photon-Fermion Speed Split & Invariants", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    for bars, col in ((g1, c_em), (g2, c_whit), (g3, c_kd)):
        for rect in bars:
            val = rect.get_height()
            y_txt = max(val + 0.015, 1.02) if 0.94 <= val < 1.0 else val + 0.015
            ax.text(rect.get_x() + rect.get_width() / 2, y_txt, f"{val:.4f}", ha="center", va="bottom", fontsize=7.5, color=col)

    dw = p1d["whitney"]
    badge4 = (
        f"EM-KD CW Split |c_EM - c_KD|/c_EM:\n"
        f"  v1 Diag   : {sum_c['diag']['speed_split_cw_pct']:.3f}%\n"
        f"  v2 Whitney: {sum_c['whitney']['speed_split_cw_pct']:.3f}% ({sum_c['diag']['speed_split_cw_pct']/sum_c['whitney']['speed_split_cw_pct']:.2f}x tighter)\n"
        f"v2 40+40 Exact Reversibility:\n"
        f"  divB={dw['max_divB']:.1e} | Gauss={dw['max_gauss_drift']:.1e}\n"
        f"  dNorm={dw['max_dNorm_kd']:.1e} | rev={max(dw['rev_E'], dw['rev_B'], dw['rev_kd']):.1e}"
    )
    ax.text(
        0.02,
        0.97,
        badge4,
        transform=ax.transAxes,
        fontsize=7.3,
        family="monospace",
        va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#020617", edgecolor="#334155", alpha=0.92),
    )
    ax.legend(loc="upper right", fontsize=7.4, framealpha=0.88, facecolor="#020617", edgecolor="#334155")

    fig.suptitle(
        "Pillar 1: Diagonal Barycentric vs. Exact Whitney Hodge Duals on Pruned 3D AKN Quasicrystal",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.07, hspace=0.33, wspace=0.25)
    fig.savefig(out_png, dpi=180, facecolor="#0b1120")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    out_dir = _REPO_ROOT / "outputs" / "whitney"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Zero-FFT AST check
    checked_files = _assert_zero_fft(
        [
            _REPO_ROOT / "engines" / "whitney_hodge_akn.py",
            Path(__file__).resolve(),
        ]
    )
    print(f"[AST] Zero-FFT verified across {checked_files} Hybrid-Whitney files.")

    # 2. Construct pruned AKN ball (R=6.5) and waveguide bar (|x|<=18, r_perp<=2.4)
    ball = PrunedWhitneyAKNComplex(R_phys=6.5)
    bar = PrunedWhitneyAKNComplex(
        R_phys=18.5,
        domain_fn=lambda p: abs(p[0]) <= 18.0 and (p[1] ** 2 + p[2] ** 2 <= 2.4 ** 2),
    )

    assert ball.orphans == (44, 88, 44), f"Unexpected ball orphans: {ball.orphans}"
    assert ball.nnz_d1d0 == 0 and ball.nnz_d2d1 == 0
    assert bar.nnz_d1d0 == 0 and bar.nnz_d2d1 == 0
    print(
        f"[AKN Pruned] Ball N=({ball.N0},{ball.N1},{ball.N2},{ball.N3}), orphans={ball.orphans}, V={ball.V_tot:.6f}\n"
        f"             Bar  N=({bar.N0},{bar.N1},{bar.N2},{bar.N3}), orphans={bar.orphans}, N_tot={bar.N_tot}"
    )

    eng = WhitneyHodgeAuditEngine()

    # 3. Execute all 4 experiments
    p1a = eng.audit_patch_test(ball, bar)
    p1b = eng.audit_static_homogenization_and_eigenmodes(ball)
    p1c = eng.audit_bar_wave_speeds(bar, dt=0.08)
    p1d = eng.audit_reversibility_and_invariants(bar, dt=0.08, n_steps=40)

    sa = p1a["summary"]
    sb = p1b["summary"]
    sc = p1c["summary"]

    # 4. Assertions
    assert sa["whitney"]["ball_global_1f_max"] < 1e-13
    assert sa["whitney"]["ball_global_2f_max"] < 1e-13
    assert sa["whitney"]["ball_cell_1f_max"] < 1e-13
    assert sa["whitney"]["ball_cell_2f_max"] < 1e-13
    assert sa["whitney"]["bar_global_1f_max"] < 1e-13
    assert sa["whitney"]["bar_global_2f_max"] < 1e-13
    assert sa["diag"]["ball_cell_1f_max"] > 0.50
    assert sa["diag"]["ball_cell_2f_max"] > 0.50
    assert sa["diag"]["bar_global_1f_max"] > 0.04

    assert abs(sb["whitney"]["eps_eff_mean"] - 1.0) < 1e-12
    assert sb["whitney"]["max_lin_err"] < 1e-12
    assert abs(sb["whitney"]["mu_inv_eff_mean"] - 1.0) < 1e-12
    assert sb["whitney"]["max_q_err"] < 1e-11
    assert abs(sb["whitney"]["constitutive_speed_ratio"] - 1.0) < 1e-12
    assert abs(sb["diag"]["eps_eff_mean"] - 1.0) > 0.02
    assert abs(sb["diag"]["mu_inv_eff_mean"] - 1.0) > 0.15

    assert sc["diag"]["r2_em_disp"] > 0.95 and sc["whitney"]["r2_em_disp"] > 0.95
    assert sc["diag"]["r2_kd_min"] > 0.98 and sc["whitney"]["r2_kd_min"] > 0.98
    assert sc["whitney"]["max_dNorm_pkt"] < 1e-13
    assert sc["whitney"]["speed_split_cw_pct"] < 0.5 * sc["diag"]["speed_split_cw_pct"], (
        f"Expected Whitney split < 0.5x diag split: {sc['whitney']['speed_split_cw_pct']:.3f}% vs {sc['diag']['speed_split_cw_pct']:.3f}%"
    )

    dw = p1d["whitney"]
    dd = p1d["diag"]
    assert dw["max_divB"] < 1e-14 and dd["max_divB"] < 1e-14
    assert dw["max_gauss_drift"] < 1e-13 and dd["max_gauss_drift"] < 1e-13
    assert dw["max_dNorm_kd"] < 1e-13 and dd["max_dNorm_kd"] < 1e-13
    assert dw["rev_E"] < 1e-12 and dw["rev_B"] < 1e-12 and dw["rev_kd"] < 1e-12

    # 5. Print concise console report
    print("\n=== Exp P1-A: Constant-Field Patch Test ===")
    for m in ("diag", "whitney"):
        print(
            f"  {m:7s}: ball_cell_max=(1f:{sa[m]['ball_cell_1f_max']:.2e}, 2f:{sa[m]['ball_cell_2f_max']:.2e}) | "
            f"bar_max=(1f:{sa[m]['bar_global_1f_max']:.2e}, 2f:{sa[m]['bar_global_2f_max']:.2e})"
        )

    print("\n=== Exp P1-B: Static Constitutive & Eigenmode Audit (R=6.5) ===")
    for m in ("diag", "whitney"):
        print(
            f"  {m:7s}: eps_eff={sb[m]['eps_eff_mean']:.8f} (lin_err={sb[m]['max_lin_err']:.2e}) | "
            f"mu_inv={sb[m]['mu_inv_eff_mean']:.8f} (q_err={sb[m]['max_q_err']:.2e}) | "
            f"const_rat={sb[m]['constitutive_speed_ratio']:.8f} | "
            f"neu_rat={sb[m]['neumann_speed_ratio']:.6f} | dir_rat={sb[m]['dirichlet_speed_ratio']:.6f}"
        )

    print("\n=== Exp P1-C: Bar Maxwell vs. Kahler-Dirac Wave Speeds ===")
    for m in ("diag", "whitney"):
        print(
            f"  {m:7s}: c_EM={sc[m]['c_em']:.5f} (om_c={sc[m]['om_cutoff']:.4f}, R2={sc[m]['r2_em_disp']:.5f}) | "
            f"c_KD_CW={sc[m]['c_kd_cw']:.5f} (min_R2={sc[m]['r2_kd_min']:.5f}) | "
            f"vg_KD={sc[m]['vg_kd_pkt']:.5f} | split={sc[m]['speed_split_cw_pct']:.3f}%"
        )

    print("\n=== Exp P1-D: 40+40 Exact Reversibility & Conservation ===")
    for m in ("diag", "whitney"):
        r = p1d[m]
        print(
            f"  {m:7s}: max_divB={r['max_divB']:.2e}, max_gauss={r['max_gauss_drift']:.2e}, "
            f"rev_E={r['rev_E']:.2e}, rev_B={r['rev_B']:.2e}, "
            f"dNorm_kd={r['max_dNorm_kd']:.2e}, dE_kd={r['max_dEnergy_kd']:.2e}, rev_kd={r['rev_kd']:.2e}"
        )

    # 6. Export strictly rectangular CSVs (split patch tests & ball homogenization)
    patch_cols = [
        "domain",
        "mode",
        "field",
        "global_err_1form",
        "global_err_2form",
        "cell_max_err_1form",
        "cell_mean_err_1form",
        "cell_max_err_2form",
        "cell_mean_err_2form",
    ]
    _write_csv(
        out_dir / "pillar1_patch_tests.csv",
        patch_cols,
        [{k: row[k] for k in patch_cols} for row in p1a["records"]],
    )

    homog_cols = [
        "domain",
        "mode",
        "field",
        "eps_eff",
        "max_lin_err",
        "mu_inv_eff",
        "max_q_err",
        "max_p_err",
        "constitutive_ratio",
    ]
    homog_rows: list[dict[str, object]] = [
        {
            "domain": "ball",
            "mode": r["mode"],
            "field": r["field"],
            "eps_eff": r["eps_eff"],
            "max_lin_err": r["max_lin_err"],
            "mu_inv_eff": r["mu_inv_eff"],
            "max_q_err": r["max_q_err"],
            "max_p_err": r["max_p_err"],
            "constitutive_ratio": r["constitutive_ratio"],
        }
        for r in p1b["field_rows"]
    ]
    _write_csv(
        out_dir / "pillar1_ball_homogenization.csv",
        homog_cols,
        homog_rows,
    )

    wave_rows: list[dict[str, object]] = []
    for row in p1c["dispersion"]:
        wave_rows.append(
            {
                "record_type": "dispersion_point",
                "mode": row["mode"],
                "sector": row["sector"],
                "omega": row["omega"],
                "k_meas": row["k_meas"],
                "phase_r2": row["phase_r2"],
                "c_em": sc[row["mode"]]["c_em"],
                "c_kd_cw": sc[row["mode"]]["c_kd_cw"],
                "vg_kd_pkt": sc[row["mode"]]["vg_kd_pkt"],
                "speed_split_cw_pct": sc[row["mode"]]["speed_split_cw_pct"],
            }
        )
    for m in ("diag", "whitney"):
        wave_rows.append(
            {
                "record_type": "mode_summary",
                "mode": m,
                "sector": "all",
                "omega": 0.0,
                "k_meas": 0.0,
                "phase_r2": sc[m]["r2_kd_min"],
                "c_em": sc[m]["c_em"],
                "c_kd_cw": sc[m]["c_kd_cw"],
                "vg_kd_pkt": sc[m]["vg_kd_pkt"],
                "speed_split_cw_pct": sc[m]["speed_split_cw_pct"],
            }
        )
    _write_csv(
        out_dir / "pillar1_wave_speed_comparison.csv",
        [
            "record_type",
            "mode",
            "sector",
            "omega",
            "k_meas",
            "phase_r2",
            "c_em",
            "c_kd_cw",
            "vg_kd_pkt",
            "speed_split_cw_pct",
        ],
        wave_rows,
    )

    summary_rows: list[dict[str, object]] = []
    for m in ("diag", "whitney"):
        summary_rows.append(
            {
                "mode": m,
                "ball_N0": ball.N0,
                "ball_N1": ball.N1,
                "ball_N2": ball.N2,
                "ball_N3": ball.N3,
                "ball_orphans_012": f"{ball.orphans[0]}/{ball.orphans[1]}/{ball.orphans[2]}",
                "bar_N0": bar.N0,
                "bar_N1": bar.N1,
                "bar_N2": bar.N2,
                "bar_N3": bar.N3,
                "ball_cell_1f_max": sa[m]["ball_cell_1f_max"],
                "ball_cell_2f_max": sa[m]["ball_cell_2f_max"],
                "bar_global_1f_max": sa[m]["bar_global_1f_max"],
                "bar_global_2f_max": sa[m]["bar_global_2f_max"],
                "eps_eff_mean": sb[m]["eps_eff_mean"],
                "max_lin_err": sb[m]["max_lin_err"],
                "mu_inv_eff_mean": sb[m]["mu_inv_eff_mean"],
                "max_q_err": sb[m]["max_q_err"],
                "constitutive_speed_ratio": sb[m]["constitutive_speed_ratio"],
                "constitutive_split_pct": sb[m]["constitutive_split_pct"],
                "lam0_neu_1": sb[m]["lam0_neu_1"],
                "lam3_neu_1": sb[m]["lam3_neu_1"],
                "neumann_speed_ratio": sb[m]["neumann_speed_ratio"],
                "neumann_split_pct": sb[m]["neumann_split_pct"],
                "lam0_dir_1": sb[m]["lam0_dir_1"],
                "lam3_nat_1": sb[m]["lam3_nat_1"],
                "dirichlet_speed_ratio": sb[m]["dirichlet_speed_ratio"],
                "c_em": sc[m]["c_em"],
                "om_cutoff": sc[m]["om_cutoff"],
                "c_kd_cw": sc[m]["c_kd_cw"],
                "vg_kd_pkt": sc[m]["vg_kd_pkt"],
                "speed_split_cw_pct": sc[m]["speed_split_cw_pct"],
                "max_divB": p1d[m]["max_divB"],
                "max_gauss_drift": p1d[m]["max_gauss_drift"],
                "rev_E": p1d[m]["rev_E"],
                "rev_B": p1d[m]["rev_B"],
                "max_dNorm_kd": p1d[m]["max_dNorm_kd"],
                "max_dEnergy_kd": p1d[m]["max_dEnergy_kd"],
                "rev_kd": p1d[m]["rev_kd"],
            }
        )
    _write_csv(
        out_dir / "pillar1_whitney_summary.csv",
        list(summary_rows[0].keys()),
        summary_rows,
    )

    # 7. Render dark-theme diagnostic figure
    fig_path = out_dir / "pillar1_whitney_hodge_audit.png"
    _render_figure(fig_path, ball, bar, p1a, p1b, p1c, p1d)
    print(f"\n[DONE] Pillar 1 verified in {time.perf_counter() - t0:.2f}s -> {fig_path}")


if __name__ == "__main__":
    main()
