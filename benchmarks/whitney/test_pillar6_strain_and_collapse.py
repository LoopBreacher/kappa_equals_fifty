r"""Pillar 6 Benchmark: Pure-3D Elastic-Metric Strain Waves, LIGO Optics & Live BI Collapse Hawking.

Executes headless verification experiments P6-1 through P6-4 for the Hybrid-Whitney suite:
  - P6-1: Exact Riemannian-metric Whitney patch test & Born--Huang Rank-4 elastic shear isotropy.
  - P6-2: Live pure-3D +/x strain waves, 4-arm LIGO quadrupole optics & Riemannian Maxwell equivalence.
  - P6-3: Live orbiting-source quadrupole metric-strain radiation (2*Omega_orb, 90 deg, 1/r, TT ratio).
  - P6-4: Retarded cell-wise BI horizon collapse -> live unitary Hybrid-Whitney Dirac-sea Hawking turn-on.

Audits AST zero-FFT compliance and CSV finiteness, exports 3 CSVs, and renders
``outputs/whitney/pillar6_elastic_metric_and_collapse.png``.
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

from engines.elastic_metric_strain_akn import (  # noqa: E402
    run_born_huang_elasticity_audit,
    run_dynamical_collapse_hawking_audit,
    run_orbiting_quadrupole_radiation_audit,
    run_riemannian_patch_and_harmonic_audit,
    run_strain_wave_and_ligo_audit,
    traceless_expm_batch,
)
from engines.whitney_hawking_dirac_sea import _fermi_dirac  # noqa: E402

# Dark-theme palette matching Pillars 1--5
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
    """Write CSV and assert zero NaN/Inf across all numeric cells."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            for k, v in row.items():
                if isinstance(v, (float, np.floating)):
                    if not math.isfinite(float(v)):
                        raise ValueError(f"Non-finite value in {path.name} col {k}: {v}")
            writer.writerow(row)
    return len(rows)


def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(BG_AX)
    ax.set_title(title, color=TXT_MAIN, fontsize=11.3, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=TXT_MUTED, fontsize=9.8)
    ax.set_ylabel(ylabel, color=TXT_MUTED, fontsize=9.8)
    ax.tick_params(colors=TXT_MUTED, labelsize=8.8)
    ax.grid(True, color=GRID_COL, linewidth=0.75, alpha=0.85)
    for spine in ax.spines.values():
        spine.set_color("#334155")
        spine.set_linewidth(0.9)


def _render_figure(
    out_path: Path,
    p61a: dict[str, object],
    p61b: dict[str, object],
    p62: dict[str, object],
    p63: dict[str, object],
    p64: dict[str, object],
) -> None:
    """Render 4-panel dark-theme Pillar 6 diagnostic figure."""
    plt.rcParams.update(
        {
            "figure.facecolor": BG_FIG,
            "savefig.facecolor": BG_FIG,
            "text.color": TXT_MAIN,
            "font.family": "DejaVu Sans",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.8), dpi=180)
    fig.subplots_adjust(left=0.072, right=0.975, top=0.885, bottom=0.082, hspace=0.35, wspace=0.25)

    fig.suptitle(
        "Pillar 6: Pure-3D Elastic-Metric Strain Waves, LIGO Quadrupole Optics & Live BI Collapse Hawking",
        fontsize=14.6,
        fontweight="bold",
        color=TXT_MAIN,
        y=0.955,
    )
    fig.text(
        0.5,
        0.922,
        "Riemannian Hybrid-Whitney AKN Complex  |  Zero Graviton Particles  |  Zero Hardcoded Horizons  |  Zero FFTs",
        ha="center",
        va="center",
        fontsize=10.0,
        color=TXT_MUTED,
    )

    # --- Panel 1: Exp P6-1 Born-Huang Shear Wave Speeds & Patch Test ---
    ax1 = axes[0, 0]
    _style_ax(
        ax1,
        "Exp P6-1: Rank-4 Shear Speeds (AKN 6-Axis vs. Cubic NN+NNN)",
        "Crystal Propagation Direction",
        r"Transverse Acoustic Speed  $c_T$  (affine bond units)",
    )
    dirs = ["(1,0,0)", "(1,1,0)", "(1,1,1)", "(0,1,phi)"]
    x_d = np.arange(len(dirs), dtype=np.float64)
    dir_rows = p61b["dir_rows"]

    def _get_speeds(lat: str, key: str) -> list[float]:
        lookup = {r["direction"]: float(r[key]) for r in dir_rows if r["lattice"] == lat}
        return [lookup[d] for d in dirs]

    akn_t1 = _get_speeds("AKN_3/2", "c_T1")
    cub_t1 = _get_speeds("Cubic_NN+NNN", "c_T1")
    cub_t2 = _get_speeds("Cubic_NN+NNN", "c_T2")

    ax1.fill_between(x_d, cub_t1, cub_t2, color=C_AMBER, alpha=0.16, label="Cubic shear split (18.35% @ 110)")
    ax1.plot(x_d, cub_t2, color=C_AMBER, lw=2.0, ls="--", marker="s", ms=5.5, label="Cubic NN+NNN c_T2 (A=0.667)")
    ax1.plot(x_d, cub_t1, color=C_CRIMSON, lw=2.0, ls=":", marker="D", ms=5.2, label="Cubic NN+NNN c_T1 (A=0.667)")
    ax1.plot(x_d, akn_t1, color=C_CYAN, lw=2.4, marker="o", ms=6.5, label="AKN 2/1 & 3/2 c_T1=c_T2 (A=1.000, 0%)")

    ax1.set_xticks(x_d)
    ax1.set_xticklabels(["(1,0,0)", "(1,1,0)", "(1,1,1)", "(0,1,φ)"], fontsize=9.2)
    ax1.set_xlim(-0.35, 3.35)
    ax1.set_ylim(0.28, 1.12)
    ax1.legend(loc="upper left", facecolor="#0b1120", edgecolor="#334155", fontsize=7.9, labelcolor=TXT_MAIN)

    rlx = p61b["relax_rows"][-1]
    badge1 = (
        f"P6-1A Riemannian Whitney Patch (3 strains):\n"
        f"  |det g - 1| ≤ {p61a['max_det_err']:.1e}\n"
        f"  1f / 2f err ≤ {max(p61a['max_e1_err'], p61a['max_e2_err']):.1e}\n"
        f"  Φ_int / ε_eff ≤ {p61a['max_phi_err']:.1e} / {p61a['max_eps_err']:.1e}\n"
        f"P6-1B AKN 2/1 Braced (kb=0.50): A_rel={rlx['A_rel']:.4f}"
    )
    ax1.text(
        0.975,
        0.045,
        badge1,
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.4,
        family="monospace",
        color=TXT_MAIN,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # --- Panel 2: Exp P6-2 Live 4-Arm LIGO Quadrupole Optical Interferometer ---
    ax2 = axes[0, 1]
    _style_ax(
        ax2,
        "Exp P6-2: Live 4-Arm LIGO Quadrupole Optics (L = 4.5, h = 0.20)",
        r"Arm Azimuth  $\theta$  (degrees in $xy$ plane)",
        r"Relative Arrival Delay  $\Delta t(\theta) / T_{0,\mathrm{eff}}$",
    )
    th_dense = np.linspace(-5.0, 145.0, 200)
    gp = traceless_expm_batch(np.array([0.20, 0.0, 0.0, 0.0, 0.0]))
    gx = traceless_expm_batch(np.array([0.0, 0.20, 0.0, 0.0, 0.0]))
    gr_p = [math.sqrt(math.cos(math.radians(t)) ** 2 * gp[0, 0] + math.sin(math.radians(t)) ** 2 * gp[1, 1]) - 1.0 for t in th_dense]
    gr_x = [
        math.sqrt(
            math.cos(math.radians(t)) ** 2 * gx[0, 0]
            + math.sin(math.radians(t)) ** 2 * gx[1, 1]
            + 2.0 * math.cos(math.radians(t)) * math.sin(math.radians(t)) * gx[0, 1]
        )
        - 1.0
        for t in th_dense
    ]

    ax2.axhline(0.0, color="#64748b", lw=0.9)
    ax2.plot(th_dense, gr_p, color=C_CYAN, lw=1.6, ls="--", alpha=0.85, label="Exact GR (+) h=0.20")
    ax2.plot(th_dense, gr_x, color=C_AMBER, lw=1.6, ls="--", alpha=0.85, label="Exact GR (×) h=0.20")

    lrows = p62["ligo_rows"]
    for m_lbl, col, mk, leg in (
        ("static_plus", C_CYAN, "o", "Static (+)"),
        ("static_cross", C_AMBER, "s", "Static (×)"),
        ("live_plus", C_VIOLET, "D", f"Live (+) <h>={p62['live_h_avgs']['live_plus']:.3f}"),
        ("live_cross", C_EMERALD, "^", f"Live (×) <h>={p62['live_h_avgs']['live_cross']:.3f}"),
    ):
        sub = [r for r in lrows if r["mode"] == m_lbl]
        ax2.scatter(
            [r["theta_deg"] for r in sub],
            [r["dt_over_t0_meas"] for r in sub],
            color=col,
            marker=mk,
            s=62,
            zorder=6,
            edgecolors="#0b1120",
            linewidths=0.6,
            label=leg,
        )

    ax2.set_xticks([0, 45, 90, 135])
    ax2.set_xticklabels(["0° (x)", "45°", "90° (y)", "135°"])
    ax2.set_xlim(-8.0, 148.0)
    ax2.set_ylim(-0.185, 0.165)
    ax2.legend(loc="upper right", facecolor="#0b1120", edgecolor="#334155", fontsize=7.6, labelcolor=TXT_MAIN, ncol=2)

    em_ey = p62["em_results"]["h_plus_0.20_Ey"]
    em_ez = p62["em_results"]["h_plus_0.20_Ez"]
    badge2 = (
        f"Static / Live RMSE: {p62['static_rmse']:.4f} / {p62['live_rmse']:.4f}\n"
        f"Riem. Maxwell (h+=0.20, e^-0.1={em_ey['c_exact']:.4f}):\n"
        f"  c_x(Ey)={em_ey['c_meas']:.4f}, c_x(Ez)={em_ez['c_meas']:.4f} (split {p62['em_strained_split_pct']:.2f}%)\n"
        f"Live D=M1(g(t))E: Gauss {p62['live_maxwell_gauss']:.1e}, divB {p62['live_maxwell_divB']:.1e}"
    )
    ax2.text(
        0.025,
        0.038,
        badge2,
        transform=ax2.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
        family="monospace",
        color=TXT_MAIN,
        bbox=dict(boxstyle="round,pad=0.40", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # --- Panel 3: Exp P6-3 Live Orbiting-Source Quadrupole Radiation ---
    ax3 = axes[1, 0]
    _style_ax(
        ax3,
        "Exp P6-3: Orbiting-Source Quadrupole Metric-Strain Radiation (r = 4.6)",
        r"Time  $t$  (Robin–Sommerfeld outer boundary)",
        r"Radiated Polar Strain  $h_+, h_\times$",
    )
    ts3 = p63["ts"]
    ax3.axhline(0.0, color="#64748b", lw=0.8)
    ax3.plot(ts3, p63["hp_r46"], color=C_CYAN, lw=1.9, label=r"$h_+(t)$ (polar $+z$)")
    ax3.plot(ts3, p63["hx_r46"], color=C_AMBER, lw=1.9, ls="--", label=r"$h_\times(t)$ (90° quadrature)")
    ax3.set_xlim(0.0, float(ts3[-1]))
    ax3.set_ylim(-0.072, 0.044)
    ax3.legend(loc="upper left", facecolor="#0b1120", edgecolor="#334155", fontsize=8.2, labelcolor=TXT_MAIN, ncol=2)

    badge3 = (
        f"Ω_orb = {p63['Omega_orb']:.2f}  →  ω_GW = {p63['omega_gw_meas']:.4f}\n"
        f"  ω_GW / Ω_orb = {p63['freq_ratio']:.4f}  (GR: 2.000)\n"
        f"  Polar phase  = {p63['phase_deg']:.2f}°  (GR: 90.0°)\n"
        f"  1/r slope    = {p63['slope_1_over_r']:.3f}  (GR: -1.00)\n"
        f"  TT pole/eq   = {p63['tt_polar_eq_ratio']:.3f}  (GR: {p63['tt_ratio_gr_exact']:.3f})"
    )
    ax3.text(
        0.025,
        0.045,
        badge3,
        transform=ax3.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
        family="monospace",
        color=TXT_MAIN,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    ins3 = ax3.inset_axes([0.56, 0.08, 0.41, 0.30])
    ins3.set_facecolor("#0b1120")
    r_p = np.array(p63["r_probes"], dtype=np.float64)
    a_p = np.array(p63["amps"], dtype=np.float64)
    c_fit = float(np.exp(np.mean(np.log(a_p) + np.log(r_p))))
    ins3.loglog(r_p, a_p, "o", color=C_EMERALD, ms=5.0, label="Measured")
    r_d = np.linspace(r_p[0] * 0.95, r_p[-1] * 1.05, 50)
    ins3.loglog(r_d, c_fit / r_d, "--", color=C_CYAN, lw=1.2, label="∝ 1/r")
    ins3.set_title("1/r Decay (r ∈ [3.0, 6.2])", color=TXT_MAIN, fontsize=7.6, pad=3)
    ins3.tick_params(colors=TXT_MUTED, labelsize=6.8, which="both")
    ins3.grid(True, color=GRID_COL, lw=0.5, alpha=0.7)
    for sp in ins3.spines.values():
        sp.set_color("#475569")
        sp.set_linewidth(0.7)

    # --- Panel 4: Exp P6-4 Self-Gravitating BI Collapse & Live Hawking Turn-On ---
    ax4 = axes[1, 1]
    _style_ax(
        ax4,
        "Exp P6-4: Self-Dug BI Collapse Lapse & Live Dirac-Sea Hawking Turn-On",
        r"Collapse Time  $t$  (flat vacuum $\Phi=0, u=1$ at $t=0$)",
        r"Minimum Self-Dug Lapse  $u_{\min}(t)$",
    )
    regs = p64["regimes"]
    ax4.axhline(0.0, color=C_AMBER, lw=1.0, ls=":", alpha=0.9, label="Horizon u = 0")
    ax4.plot(regs["Flat"]["ts"], regs["Flat"]["u_min"], color="#94a3b8", lw=1.6, ls="--", label="Flat (κ_G=0)")
    ax4.plot(regs["SubCrit"]["ts"], regs["SubCrit"]["u_min"], color=C_EMERALD, lw=2.2, label="Sub-Crit (κ_G=14)")
    ax4.plot(regs["SuperCrit"]["ts"], regs["SuperCrit"]["u_min"], color=C_CRIMSON, lw=2.3, label="Super-Crit (κ_G=42)")
    ax4.set_xlim(0.0, 15.0)
    ax4.set_ylim(-1.12, 1.32)
    ax4.legend(loc="upper right", facecolor="#0b1120", edgecolor="#334155", fontsize=7.6, labelcolor=TXT_MAIN, ncol=2)

    rsup = regs["SuperCrit"]
    badge4 = (
        f"Live BI Collapse (max_g={float(np.max(rsup['max_g'])):.3f} < {p64['g_max']:.2f}):\n"
        f"  x_H = {rsup['x_H_end']:.2f}, κ_eff = {rsup['kappa_eff'][-1]:.3f}\n"
        f"  Turn-on N: {p64['turnon_ratio_N']:.0f}× | E: {p64['turnon_ratio_E']:.0f}×\n"
        f"  unit_err ≤ {max(regs['Flat']['unit_err'], regs['SubCrit']['unit_err'], rsup['unit_err']):.1e}"
    )
    ax4.text(
        0.025,
        0.042,
        badge4,
        transform=ax4.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
        family="monospace",
        color=TXT_MAIN,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    ins4 = ax4.inset_axes([0.45, 0.25, 0.51, 0.36])
    ins4.set_facecolor("#0b1120")
    ew = p64["ew"]
    ins4.plot(ew, regs["SubCrit"]["dn"], "o", color=C_EMERALD, ms=2.6, alpha=0.85, label="SubCrit")
    ins4.plot(ew, rsup["dn"], "o", color=C_CRIMSON, ms=2.8, alpha=0.85, label="SuperCrit")
    e_dense = np.linspace(float(ew.min()), float(ew.max()), 120)
    ins4.plot(
        e_dense,
        _fermi_dirac(e_dense, float(rsup["A_free"]), float(rsup["T_free"])),
        color=C_CYAN,
        lw=1.4,
        label=f"FD T={rsup['T_free']:.2f} (R²={rsup['R2_free']:.2f})",
    )
    ins4.set_title("Exterior ΔN(E) (x ∈ [5.0, 13.5])", color=TXT_MAIN, fontsize=7.6, pad=3)
    ins4.tick_params(colors=TXT_MUTED, labelsize=6.8)
    ins4.grid(True, color=GRID_COL, lw=0.5, alpha=0.7)
    ins4.legend(loc="upper right", facecolor="#0b1120", edgecolor="#334155", fontsize=6.4, labelcolor=TXT_MAIN)
    for sp in ins4.spines.values():
        sp.set_color("#475569")
        sp.set_linewidth(0.7)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_benchmark() -> None:
    t_start = time.perf_counter()
    print("=" * 90)
    print("PILLAR 6 BENCHMARK: PURE-3D ELASTIC-METRIC STRAIN WAVES & LIVE BI COLLAPSE HAWKING")
    print("=" * 90)

    out_dir = _REPO_ROOT / "outputs" / "whitney"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_checked = _assert_zero_fft(
        [
            _REPO_ROOT / "engines" / "elastic_metric_strain_akn.py",
            _REPO_ROOT / "benchmarks" / "whitney" / "test_pillar6_strain_and_collapse.py",
        ]
    )
    print(f"[0] Zero-FFT AST audit clean ({n_checked} files)")

    # --- Exp P6-1A & P6-1B ---
    print("\n[1] Exp P6-1: Riemannian Whitney Patch Test & Born-Huang Elasticity...")
    p61a = run_riemannian_patch_and_harmonic_audit(R_phys=6.5)
    for r in p61a["rows"]:
        print(
            f"    P6-1A {r['strain']:16s} | |det-1|={r['det_err']:.1e} | e1={r['e1_rel_err']:.2e} "
            f"e2={r['e2_rel_err']:.2e} | phi={r['phi_inf_err']:.2e} eps={r['eps_eff_err']:.2e}"
        )
    assert p61a["max_det_err"] < 1e-14
    assert p61a["max_e1_err"] < 1e-13 and p61a["max_e2_err"] < 1e-13
    assert p61a["max_phi_err"] < 1e-12 and p61a["max_eps_err"] < 1e-13

    p61b = run_born_huang_elasticity_audit()
    for name, s in p61b["summary"].items():
        print(
            f"    P6-1B {name:12s} | z={s['z_coord']:5.2f} | A_aff={s['zener_A']:.6f} | "
            f"(110) split={s['split_110_pct']:.4f}%"
        )
    for r in p61b["relax_rows"]:
        print(
            f"    P6-1B AKN 2/1 relax kb={r['kb']:4.2f} | floppy={int(r['n_floppy']):2d} | "
            f"C44 {r['C44_aff']:.4f}->{r['C44_rel']:.4f} | A_rel={r['A_rel']:.4f}"
        )
    assert abs(p61b["summary"]["AKN_2/1"]["z_coord"] - 6.0) < 1e-12
    assert abs(p61b["summary"]["AKN_3/2"]["z_coord"] - 6.0) < 1e-12
    assert abs(p61b["summary"]["AKN_2/1"]["zener_A"] - 1.0) < 1e-12
    assert abs(p61b["summary"]["AKN_3/2"]["zener_A"] - 1.0) < 1e-12
    assert p61b["summary"]["AKN_2/1"]["split_110_pct"] < 1e-12
    assert p61b["summary"]["AKN_3/2"]["split_110_pct"] < 1e-12
    assert p61b["summary"]["Cubic_NN"]["zener_A"] < 1e-12
    assert abs(p61b["summary"]["Cubic_NN+NNN"]["zener_A"] - (2.0 / 3.0)) < 1e-12
    assert abs(p61b["summary"]["Cubic_NN+NNN"]["split_110_pct"] - 18.3503) < 0.01
    assert p61b["relax_rows"][0]["n_floppy"] > 0 and p61b["relax_rows"][1]["n_floppy"] == 0
    assert p61b["relax_rows"][-1]["A_rel"] > 0.95

    # --- Exp P6-2 ---
    print("\n[2] Exp P6-2: Strain Wave Isotropy, 4-Arm LIGO Optics & Riemannian Maxwell...")
    p62 = run_strain_wave_and_ligo_audit(R_phys=8.5, L_arm=4.5)
    print(
        f"    GW speeds: c(+z)={p62['c_gw_plus_z']:.5f}, c(xz)={p62['c_gw_cross_z']:.5f}, "
        f"c(ico)={p62['c_gw_ico']:.5f}, c(+x)={p62['c_gw_x']:.5f} (dir iso={p62['dir_iso_pct']:.3f}%)"
    )
    print(
        f"    LIGO RMSE: static={p62['static_rmse']:.5f}, live={p62['live_rmse']:.5f} "
        f"(<h_+>={p62['live_h_avgs']['live_plus']:.4f}, <h_x>={p62['live_h_avgs']['live_cross']:.4f})"
    )
    for k, d in p62["em_results"].items():
        print(
            f"    Maxwell {k:14s}: c_x={d['c_meas']:.5f} (exact {d['c_exact']:.5f}, err={d['rel_err_pct']:.2f}%) | "
            f"gauss={d['gauss_err']:.2e}, divB={d['divB_err']:.2e}"
        )
    print(
        f"    Live-metric D=M1(g(t))E bar (fc={p62['bar12_face_components']}): "
        f"gauss={p62['live_maxwell_gauss']:.2e}, divB={p62['live_maxwell_divB']:.2e}, "
        f"mean_CG={p62['live_maxwell_mean_cg']:.1f}"
    )

    assert abs(p62["c_gw_plus_z"] - p62["c_gw_cross_z"]) < 1e-12
    assert p62["dir_iso_pct"] < 1.0
    assert p62["static_rmse"] < 0.012 and p62["live_rmse"] < 0.012
    # Verify exact quadrupole signs on static & live arms
    for mode_p in ("static_plus", "live_plus"):
        lk = {r["theta_deg"]: r["dt_over_t0_meas"] for r in p62["ligo_rows"] if r["mode"] == mode_p}
        assert lk[0.0] > 0.0 and lk[90.0] < 0.0
    for mode_x in ("static_cross", "live_cross"):
        lk = {r["theta_deg"]: r["dt_over_t0_meas"] for r in p62["ligo_rows"] if r["mode"] == mode_x}
        assert lk[45.0] > 0.0 and lk[135.0] < 0.0
    assert p62["em_results"]["h_plus_0.20_Ey"]["rel_err_pct"] < 2.5
    assert p62["em_results"]["h_plus_0.20_Ez"]["rel_err_pct"] < 2.5
    assert p62["em_strained_split_pct"] < 2.5
    assert p62["live_maxwell_gauss"] < 1e-13 and p62["live_maxwell_divB"] < 1e-14

    # --- Exp P6-3 ---
    print("\n[3] Exp P6-3: Live Orbiting-Source Quadrupole Radiation...")
    p63 = run_orbiting_quadrupole_radiation_audit(p62["helper_85"])
    print(
        f"    w_GW={p63['omega_gw_meas']:.5f} (w_GW/Omega={p63['freq_ratio']:.4f}, n_zc={p63['n_zero_crossings']}) | "
        f"phase={p63['phase_deg']:.2f} deg | 1/r slope={p63['slope_1_over_r']:.4f}"
    )
    print(
        f"    TT rms pole={p63['tt_pole_rms']:.5f}, eq={p63['tt_eq_rms']:.5f}, "
        f"ratio={p63['tt_polar_eq_ratio']:.4f} (GR {p63['tt_ratio_gr_exact']:.4f}) | eq_h_cross_TT={p63['eq_h_cross_tt_max']:.2e}"
    )
    assert 1.95 < p63["freq_ratio"] < 2.05
    assert 87.0 < p63["phase_deg"] < 93.0
    assert -1.30 < p63["slope_1_over_r"] < -0.80
    assert 2.30 < p63["tt_polar_eq_ratio"] < 3.40
    assert p63["eq_h_cross_tt_max"] < 1e-14

    # --- Exp P6-4 ---
    print("\n[4] Exp P6-4: Dynamical Self-Gravitating BI Collapse & Live Hawking Turn-On...")
    p64 = run_dynamical_collapse_hawking_audit()
    regs = p64["regimes"]
    print(
        f"    Bar N={p64['N_counts']} | fc={p64['face_components']} | "
        f"align=({p64['align_m1_err']:.1e},{p64['align_m2_err']:.1e}) | probes={p64['n_probes']}"
    )
    for lbl in ("Flat", "SubCrit", "SuperCrit"):
        rg = regs[lbl]
        print(
            f"    {lbl:9s} (kG={rg['kappa_G']:4.1f}): phi_min={rg['phi_min'][-1]:+.3f}, u_min={rg['u_min'][-1]:+.3f}, "
            f"max_g={np.max(rg['max_g']):.4f}/{p64['g_max']:.2f}, u_det={rg['u_det_min']:.3f} | "
            f"unit_err={rg['unit_err']:.2e}, N_out={rg['N_out']:.5f}, E_out={rg['E_out']:.5f}"
        )
    rsup = regs["SuperCrit"]
    print(
        f"    SuperCrit Hawking: x_H={rsup['x_H_end']:.2f}, keff={rsup['kappa_eff'][-1]:.4f}, "
        f"T_free={rsup['T_free']:.4f} (A={rsup['A_free']:.3f}, R2={rsup['R2_free']:.4f}), "
        f"T_chiral={rsup['T_chiral']:.4f} (R2={rsup['R2_chiral']:.4f}) vs T_H_eff={rsup['T_H_eff']:.4f} | "
        f"turn-on N={p64['turnon_ratio_N']:.1f}x, E={p64['turnon_ratio_E']:.1f}x"
    )
    for br in p64["bi_sweep_rows"]:
        print(
            f"    BI sweep kG={br['kappa_G']:4.1f}: phi={br['phi_min_end']:+.3f}, u={br['u_min_end']:+.3f}, "
            f"max_g/g_max={br['max_g_ratio']:.4f}, x_H={br['x_H_end']:.2f}"
        )
        assert br["max_g_ratio"] < 1.0

    assert p64["face_components"] == 1
    assert regs["Flat"]["N_out"] < 1e-12
    assert regs["SubCrit"]["u_min"][-1] > 0.3
    assert rsup["u_min"][-1] < -0.3
    assert float(np.max(rsup["max_g"])) < p64["g_max"]
    assert rsup["u_det_min"] > 0.85
    assert max(regs["Flat"]["unit_err"], regs["SubCrit"]["unit_err"], rsup["unit_err"]) < 1e-6
    assert p64["turnon_ratio_N"] > 40.0 and p64["turnon_ratio_E"] > 60.0
    assert rsup["R2_free"] > 0.80 and rsup["R2_chiral"] > 0.75

    # --- Export 3 Audited Finite CSVs ---
    sum_rows: list[dict[str, object]] = [
        {"section": "Audit", "metric": "zero_fft_files_clean", "value": float(n_checked), "unit_or_ref": "files", "notes": "AST audit passed"},
        {"section": "P6-1A", "metric": "max_det_g_err", "value": p61a["max_det_err"], "unit_or_ref": "<1e-14", "notes": "3 traceless strains"},
        {"section": "P6-1A", "metric": "max_e1_rel_err", "value": p61a["max_e1_err"], "unit_or_ref": "<1e-13", "notes": "1-form patch"},
        {"section": "P6-1A", "metric": "max_e2_rel_err", "value": p61a["max_e2_err"], "unit_or_ref": "<1e-13", "notes": "2-form patch"},
        {"section": "P6-1A", "metric": "max_phi_inf_err", "value": p61a["max_phi_err"], "unit_or_ref": "<1e-12", "notes": "harmonic linear"},
        {"section": "P6-1A", "metric": "max_eps_eff_err", "value": p61a["max_eps_err"], "unit_or_ref": "<1e-13", "notes": "k^T g^-1 k"},
        {"section": "P6-1B", "metric": "akn21_zener_A_aff", "value": p61b["summary"]["AKN_2/1"]["zener_A"], "unit_or_ref": "1.000", "notes": "z=6.0000"},
        {"section": "P6-1B", "metric": "akn32_zener_A_aff", "value": p61b["summary"]["AKN_3/2"]["zener_A"], "unit_or_ref": "1.000", "notes": "z=6.0000"},
        {"section": "P6-1B", "metric": "akn32_shear_split_110_pct", "value": p61b["summary"]["AKN_3/2"]["split_110_pct"], "unit_or_ref": "%", "notes": "0.0000%"},
        {"section": "P6-1B", "metric": "cub_nn_zener_A", "value": p61b["summary"]["Cubic_NN"]["zener_A"], "unit_or_ref": "0.000", "notes": "100% split"},
        {"section": "P6-1B", "metric": "cub_nnn_zener_A", "value": p61b["summary"]["Cubic_NN+NNN"]["zener_A"], "unit_or_ref": "0.667", "notes": "18.35% split"},
        {"section": "P6-1B", "metric": "cub_nnn_shear_split_110_pct", "value": p61b["summary"]["Cubic_NN+NNN"]["split_110_pct"], "unit_or_ref": "%", "notes": "anisotropic"},
        {"section": "P6-1B", "metric": "akn21_floppy_kb0", "value": p61b["relax_rows"][0]["n_floppy"], "unit_or_ref": "modes", "notes": "unbraced"},
        {"section": "P6-1B", "metric": "akn21_A_rel_kb050", "value": p61b["relax_rows"][-1]["A_rel"], "unit_or_ref": "Zener A", "notes": "braced kb=0.50"},
        {"section": "P6-2", "metric": "c_gw_plus_z", "value": p62["c_gw_plus_z"], "unit_or_ref": "speed", "notes": "equal to cross"},
        {"section": "P6-2", "metric": "c_gw_ico", "value": p62["c_gw_ico"], "unit_or_ref": "speed", "notes": f"iso={p62['dir_iso_pct']:.3f}%"},
        {"section": "P6-2", "metric": "dir_iso_pct", "value": p62["dir_iso_pct"], "unit_or_ref": "%", "notes": "<1.0%"},
        {"section": "P6-2", "metric": "ligo_static_rmse", "value": p62["static_rmse"], "unit_or_ref": "dt/T0", "notes": "4-arm + & x"},
        {"section": "P6-2", "metric": "ligo_live_rmse", "value": p62["live_rmse"], "unit_or_ref": "dt/T0", "notes": "live propagating + & x"},
        {"section": "P6-2", "metric": "em_hplus_cx_Ey", "value": p62["em_results"]["h_plus_0.20_Ey"]["c_meas"], "unit_or_ref": "e^-0.1=0.9048", "notes": f"err={p62['em_results']['h_plus_0.20_Ey']['rel_err_pct']:.2f}%"},
        {"section": "P6-2", "metric": "em_hplus_cx_Ez", "value": p62["em_results"]["h_plus_0.20_Ez"]["c_meas"], "unit_or_ref": "e^-0.1=0.9048", "notes": f"err={p62['em_results']['h_plus_0.20_Ez']['rel_err_pct']:.2f}%"},
        {"section": "P6-2", "metric": "em_strained_split_pct", "value": p62["em_strained_split_pct"], "unit_or_ref": "%", "notes": "zero EM biref"},
        {"section": "P6-2", "metric": "live_maxwell_gauss_err", "value": p62["live_maxwell_gauss"], "unit_or_ref": "<1e-13", "notes": "80 steps D=M1(g(t))E"},
        {"section": "P6-2", "metric": "live_maxwell_divB_err", "value": p62["live_maxwell_divB"], "unit_or_ref": "<1e-14", "notes": "exact d2 B = 0"},
        {"section": "P6-3", "metric": "omega_gw_over_omega_orb", "value": p63["freq_ratio"], "unit_or_ref": "GR=2.000", "notes": "zero-crossing"},
        {"section": "P6-3", "metric": "polar_quadrature_phase_deg", "value": p63["phase_deg"], "unit_or_ref": "GR=90.0", "notes": "circular pol"},
        {"section": "P6-3", "metric": "radial_1_over_r_slope", "value": p63["slope_1_over_r"], "unit_or_ref": "GR=-1.00", "notes": "r in [3.0,6.2]"},
        {"section": "P6-3", "metric": "tt_polar_eq_ratio", "value": p63["tt_polar_eq_ratio"], "unit_or_ref": "GR=2.828", "notes": "exact TT projector"},
        {"section": "P6-3", "metric": "eq_h_cross_tt_max", "value": p63["eq_h_cross_tt_max"], "unit_or_ref": "GR=0", "notes": "linear at equator"},
        {"section": "P6-4", "metric": "flat_N_out", "value": regs["Flat"]["N_out"], "unit_or_ref": "particles", "notes": "kG=0"},
        {"section": "P6-4", "metric": "subcrit_N_out", "value": regs["SubCrit"]["N_out"], "unit_or_ref": "particles", "notes": f"u_min={regs['SubCrit']['u_min'][-1]:+.3f}"},
        {"section": "P6-4", "metric": "supercrit_N_out", "value": rsup["N_out"], "unit_or_ref": "particles", "notes": f"u_min={rsup['u_min'][-1]:+.3f}"},
        {"section": "P6-4", "metric": "supercrit_E_out", "value": rsup["E_out"], "unit_or_ref": "energy", "notes": f"Sub={regs['SubCrit']['E_out']:.5f}"},
        {"section": "P6-4", "metric": "hawking_turnon_ratio_N", "value": p64["turnon_ratio_N"], "unit_or_ref": "Super/Sub", "notes": "horizon nucleation"},
        {"section": "P6-4", "metric": "hawking_turnon_ratio_E", "value": p64["turnon_ratio_E"], "unit_or_ref": "Super/Sub", "notes": "horizon nucleation"},
        {"section": "P6-4", "metric": "supercrit_max_g", "value": float(np.max(rsup["max_g"])), "unit_or_ref": f"<{p64['g_max']:.2f}", "notes": "BI gradient cap"},
        {"section": "P6-4", "metric": "supercrit_x_H", "value": rsup["x_H_end"], "unit_or_ref": "length", "notes": "apparent horizon"},
        {"section": "P6-4", "metric": "supercrit_kappa_eff", "value": float(rsup["kappa_eff"][-1]), "unit_or_ref": "|du/dx|_H", "notes": "live slope"},
        {"section": "P6-4", "metric": "supercrit_T_free", "value": rsup["T_free"], "unit_or_ref": f"R2={rsup['R2_free']:.4f}", "notes": f"A={rsup['A_free']:.3f}"},
        {"section": "P6-4", "metric": "supercrit_T_chiral", "value": rsup["T_chiral"], "unit_or_ref": f"R2={rsup['R2_chiral']:.4f}", "notes": "A=0.5 fixed"},
        {"section": "P6-4", "metric": "supercrit_T_H_eff", "value": rsup["T_H_eff"], "unit_or_ref": "keff/(2pi)", "notes": "live surface gravity"},
        {"section": "P6-4", "metric": "supercrit_unit_err", "value": rsup["unit_err"], "unit_or_ref": "<1e-6", "notes": "600-step RK4"},
    ]
    n_sum = _write_and_audit_csv(
        out_dir / "pillar6_strain_collapse_summary.csv",
        ["section", "metric", "value", "unit_or_ref", "notes"],
        sum_rows,
    )

    el_rows: list[dict[str, object]] = []
    for r in p61b["dir_rows"]:
        el_rows.append(
            {
                "experiment": "P6-1B_elastic",
                "label": r["lattice"],
                "param": r["direction"],
                "val1": r["c_T1"],
                "val2": r["c_T2"],
                "val3": r["c_L"],
                "val4": r["shear_split_pct"],
            }
        )
    for r in p62["ligo_rows"]:
        el_rows.append(
            {
                "experiment": "P6-2_ligo",
                "label": r["mode"],
                "param": f"{r['theta_deg']:.0f}",
                "val1": r["dt_over_t0_meas"],
                "val2": r["dt_over_t0_gr"],
                "val3": r["h_avg"],
                "val4": r["t_strained"] - r["t_flat"],
            }
        )
    for rp, amp, r_amp in zip(p63["r_probes"], p63["amps"], p63["r_times_amp"]):
        el_rows.append(
            {
                "experiment": "P6-3_radial",
                "label": "polar_z",
                "param": f"{rp:.2f}",
                "val1": amp,
                "val2": r_amp,
                "val3": p63["slope_1_over_r"],
                "val4": p63["tt_polar_eq_ratio"],
            }
        )
    # Downsampled P6-3 waveform (every 4th sample -> 175 rows)
    for idx in range(0, len(p63["ts"]), 4):
        el_rows.append(
            {
                "experiment": "P6-3_wave",
                "label": "r4.6",
                "param": f"{float(p63['ts'][idx]):.3f}",
                "val1": float(p63["hp_r46"][idx]),
                "val2": float(p63["hx_r46"][idx]),
                "val3": p63["freq_ratio"],
                "val4": p63["phase_deg"],
            }
        )
    n_el = _write_and_audit_csv(
        out_dir / "pillar6_elastic_and_ligo_optics.csv",
        ["experiment", "label", "param", "val1", "val2", "val3", "val4"],
        el_rows,
    )

    ch_rows: list[dict[str, object]] = []
    ts4 = rsup["ts"]
    for idx in range(0, len(ts4), 6):
        t_v = float(ts4[idx])
        ch_rows.append(
            {
                "record_type": "timeseries",
                "regime_or_x": "all",
                "x_or_t": t_v,
                "val1": float(regs["SubCrit"]["u_min"][idx]),
                "val2": float(rsup["u_min"][idx]),
                "val3": float(rsup["max_g"][idx]),
                "val4": float(rsup["kappa_eff"][idx]),
            }
        )
    for br in p64["bi_sweep_rows"]:
        ch_rows.append(
            {
                "record_type": "bi_sweep",
                "regime_or_x": f"kG={br['kappa_G']:.1f}",
                "x_or_t": br["kappa_G"],
                "val1": br["phi_min_end"],
                "val2": br["u_min_end"],
                "val3": br["max_g_peak"],
                "val4": br["max_g_ratio"],
            }
        )
    ew = p64["ew"]
    for ei in range(len(ew)):
        e_v = float(ew[ei])
        ch_rows.append(
            {
                "record_type": "spectrum",
                "regime_or_x": "Flat_Sub_Super_FD",
                "x_or_t": e_v,
                "val1": float(regs["Flat"]["dn"][ei]),
                "val2": float(regs["SubCrit"]["dn"][ei]),
                "val3": float(rsup["dn"][ei]),
                "val4": float(_fermi_dirac(np.array([e_v]), rsup["A_free"], rsup["T_free"])[0]),
            }
        )
    n_ch = _write_and_audit_csv(
        out_dir / "pillar6_dynamical_collapse_hawking.csv",
        ["record_type", "regime_or_x", "x_or_t", "val1", "val2", "val3", "val4"],
        ch_rows,
    )

    fig_path = out_dir / "pillar6_elastic_metric_and_collapse.png"
    _render_figure(fig_path, p61a, p61b, p62, p63, p64)

    elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 90)
    print(
        f"PILLAR 6 COMPLETE in {elapsed:.2f}s | CSV rows: ({n_sum}, {n_el}, {n_ch}) finite | "
        f"Figure: {fig_path.name}"
    )
    print("=" * 90)


if __name__ == "__main__":
    run_benchmark()
