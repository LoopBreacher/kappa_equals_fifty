r"""Pillar 4 Benchmark: Hybrid Quantum Horizon Interface (3D AKN Shell + 12-Face Scrambler).

Executes headless verification experiments P4-1 through P4-4 for the Hybrid-Whitney suite:
  - P4-1: Carved AKN cavity topology (face_components == 1, 0 orphans), exact
          ground-state symmetry, vacuum fixed-point stability, and 60+60
          forward-reverse Strang-split Ehrenfest reversibility.
  - P4-2: Live 3D North-Pole wavepacket absorption, scrambling (S_vN & I_3 < 0),
          and causal antipodal South-Pole bulk re-radiation vs. Uncoupled (J=0)
          and Passive (g_int=0) controls.
  - P4-3: Geometry-weighted 12-qubit Page curve & 14-qubit antipodal
          Hayden-Preskill decoding (AKN vs. Cubic vs. Uncoupled, exact
          complementarity I(R:E,L) + I(R:B_rem) = 2.0).
  - P4-4: Emergent discrete horizon heating sweep Delta S_hor vs. Delta E_hor
          across A_in = 0.6..4.0.

Audits AST zero-FFT compliance and CSV finiteness, exports 3 CSVs, and renders
``outputs/whitney/pillar4_hybrid_horizon_audit.png``.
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

from engines.hybrid_horizon_interface import (  # noqa: E402
    CarvedAKNHorizonShell,
    HybridBulkHorizonEngine,
    IcosahedralHorizonScrambler,
    build_cubic_cavity_port_weights,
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


def _configure_dark_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0b1120",
            "axes.facecolor": "#0f172a",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "text.color": "#e2e8f0",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "grid.color": "#1e293b",
            "grid.alpha": 0.75,
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
        }
    )


def _render_figure(
    out_png: Path,
    shell: CarvedAKNHorizonShell,
    scram: IcosahedralHorizonScrambler,
    p41: dict[str, float],
    p42: dict[str, object],
    p43: dict[str, object],
    p44: dict[str, object],
    cub_info: dict[str, object],
) -> None:
    """Render the 4-panel dark-theme Pillar 4 Hybrid Quantum Horizon diagnostic figure."""
    _configure_dark_theme()
    c_cyan = "#22d3ee"
    c_amber = "#f59e0b"
    c_emerald = "#34d399"
    c_crimson = "#f43f5e"
    c_violet = "#a78bfa"
    c_slate = "#94a3b8"

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.4), dpi=180)
    fig.patch.set_facecolor("#0b1120")

    # ------------------------------------------------------------------
    # Panel 1: Exp P4-2A Live Bulk-Horizon Energy Exchange & Scrambling
    # ------------------------------------------------------------------
    ax1 = axes[0, 0]
    ax1.set_facecolor("#0f172a")
    hs = p42["Scrambling"]
    ts = hs["t"]
    e_extr = hs["H0"] - hs["H_bulk"]
    dh_tot = hs["H_tot"] - hs["H0"]

    l1, = ax1.plot(ts, hs["H_hor"], color=c_amber, linewidth=2.3, label=r"$H_{\mathrm{hor}}(t)$ (Horizon Excitation)")
    l2, = ax1.plot(ts, e_extr, color=c_cyan, linestyle="--", linewidth=1.9, label=r"$H_0 - H_{\mathrm{bulk}}(t)$ (Extracted Bulk $E$)")
    l3, = ax1.plot(ts, dh_tot, color=c_slate, linestyle=":", linewidth=1.4, label=r"$H_{\mathrm{tot}}(t) - H_0$ (Conservation)")

    ax1_r = ax1.twinx()
    ax1_r.spines["right"].set_color("#334155")
    ax1_r.tick_params(axis="y", colors="#cbd5e1", labelsize=8.0)
    l4, = ax1_r.plot(ts, hs["S_vN"], color=c_emerald, linewidth=2.1, label=r"$S_{\mathrm{vN}}(A_6)$ [bits]")
    l5, = ax1_r.plot(ts, hs["I3"], color=c_violet, linestyle="-.", linewidth=1.9, label=r"$I_3(A:B:C)$ [bits]")
    ax1_r.axhline(0.0, color="#475569", linewidth=0.8, linestyle=":")

    ax1.set_title("Exp P4-1/2A: Live 3D AKN Energy Transfer & Horizon Scrambling", fontweight="bold", pad=10)
    ax1.set_xlabel(r"Evolution Time $t$ (Infalling N-Pole Beam, $A_{\mathrm{in}} = 3.5$, $g_{\mathrm{int}} = 0.65$)")
    ax1.set_ylabel("Energy [Discrete Units]")
    ax1_r.set_ylabel("Quantum Information [bits]", color="#cbd5e1")
    ax1.set_xlim(0.0, 10.0)
    e_hi = max(float(np.max(hs["H_hor"])), float(np.max(e_extr))) * 1.56
    e_lo = min(-2.5, float(np.min(dh_tot)) - 1.5, float(np.min(e_extr)) - 1.0)
    ax1.set_ylim(e_lo, e_hi)
    s_hi = max(2.8, float(np.max(hs["S_vN"])) * 1.68)
    i3_lo = min(-0.55, float(np.min(hs["I3"])) - 0.30)
    ax1_r.set_ylim(i3_lo, s_hi)
    ax1.grid(True, linestyle="--", alpha=0.35)

    lines_1 = [l1, l2, l3, l4, l5]
    labels_1 = [str(ln.get_label()) for ln in lines_1]
    ax1.legend(
        lines_1, labels_1, loc="upper left", ncol=1, fontsize=6.2,
        framealpha=0.90, facecolor="#0b1120", edgecolor="#334155",
    )

    badge1 = (
        f"P4-1 Exact Algebra & 60+60 Rev:\n"
        f"  Cavity N=({shell.N0},{shell.N1},{shell.N2},{shell.N3}), comp={shell.face_components}\n"
        f"  GS gap={scram.gap:.3f}, std(sx)={scram.sx_gs_std:.1e}\n"
        f"  Vac drift={p41['vac_fixed_point_drift']:.1e}, dN={p41['max_dNorm_60_60']:.1e}\n"
        f"  Rev(60+60)={p41['rev_err_max']:.2e}, I3_min={p42['I3_min_scr']:+.3f}"
    )
    ax1.text(
        0.985, 0.975, badge1, transform=ax1.transAxes, ha="right", va="top",
        fontsize=6.3, family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # ------------------------------------------------------------------
    # Panel 2: Exp P4-2B Antipodal South-Pole Bulk Re-Radiation
    # ------------------------------------------------------------------
    ax2 = axes[0, 1]
    ax2.set_facecolor("#0f172a")
    hu = p42["Uncoupled"]
    t_cut = float(p42["t_causal_cut"])

    ax2.axvspan(0.0, t_cut, color="#22d3ee", alpha=0.09, label=rf"Pre-Diffraction Causal Window ($t \leq {t_cut:.1f}$)")
    ax2.axvline(t_cut, color="#475569", linestyle=":", linewidth=1.1)

    p2_l1, = ax2.plot(ts, hs["E_rad_south"], color=c_cyan, linewidth=2.3, label=r"Scrambling ($J=-0.45$): $E_{\mathrm{rad,south}}$")
    p2_l2, = ax2.plot(ts, hu["E_rad_south"], color=c_crimson, linestyle="--", linewidth=2.1, label=r"Uncoupled ($J=0$): $E_{\mathrm{rad,south}}$")

    ax2_r = ax2.twinx()
    ax2_r.spines["right"].set_color("#334155")
    ax2_r.tick_params(axis="y", colors="#cbd5e1", labelsize=8.0)
    p2_l3, = ax2_r.plot(ts, np.abs(hs["dZ6"]), color=c_emerald, linestyle="-.", linewidth=1.6, alpha=0.9, label=r"Scrambling $|\Delta Z_6|$ (South Port)")
    p2_l4, = ax2_r.plot(ts, np.abs(hu["dZ6"]), color=c_amber, linestyle=":", linewidth=1.6, alpha=0.9, label=r"Uncoupled $|\Delta Z_6|$ (South Port)")

    ax2.set_title("Exp P4-2B: Antipodal South-Pole Bulk Re-Radiation (N-Pole Impact)", fontweight="bold", pad=10)
    ax2.set_xlabel(r"Evolution Time $t$ (South Cone: $\hat{\mathbf{r}}\cdot\hat{\mathbf{n}}_6 > 0.7$, $r \in [2.2, 5.8]$)")
    ax2.set_ylabel(r"Re-Radiated South-Cone Energy $E_{\mathrm{rad,south}}$")
    ax2_r.set_ylabel(r"Antipodal Port-6 Excitation $|\Delta\langle Z_6\rangle|$", color="#cbd5e1")
    ax2.set_xlim(0.0, 10.0)
    er_max = max(float(np.max(hs["E_rad_south"])), float(np.max(hu["E_rad_south"])))
    ax2.set_ylim(-0.04 * er_max, er_max * 1.42)
    dz_max = max(float(np.max(np.abs(hs["dZ6"]))), float(np.max(np.abs(hu["dZ6"]))), 0.6)
    ax2_r.set_ylim(-0.04 * dz_max, dz_max * 1.88)
    ax2.grid(True, linestyle="--", alpha=0.35)

    lines_2 = [p2_l1, p2_l2, p2_l3, p2_l4]
    ax2.legend(
        lines_2, [str(ln.get_label()) for ln in lines_2],
        loc="upper left", fontsize=6.1, framealpha=0.90, facecolor="#0b1120", edgecolor="#334155",
    )

    # Inset zooming on causal pre-diffraction window t <= t_cut (log scale)
    ax_in2 = ax2.inset_axes([0.085, 0.36, 0.33, 0.31], facecolor="#0b1120")
    early = ts <= t_cut
    ax_in2.semilogy(ts[early], np.maximum(hs["E_rad_south"][early], 1e-6), color=c_cyan, linewidth=1.8, label="Scr")
    ax_in2.semilogy(ts[early], np.maximum(hu["E_rad_south"][early], 1e-6), color=c_crimson, linestyle="--", linewidth=1.7, label="Unc")
    ax_in2.set_title(rf"Early Causal ($t \leq {t_cut:.1f}$, log)", fontsize=6.9, pad=3, color="#e2e8f0")
    ax_in2.set_xlim(0.2, t_cut)
    ax_in2.set_ylim(1e-5, max(1.0, float(np.max(hs["E_rad_south"][early])) * 3.0))
    ax_in2.tick_params(axis="both", labelsize=6.2)
    ax_in2.grid(True, linestyle="--", alpha=0.3)

    badge2 = (
        f"Pre-Diffraction South Excess (t<={t_cut:.1f}):\n"
        f"  Int E_rad ratio = {p42['south_early_int_ratio']:.2f}x\n"
        f"  Max |dZ6| ratio = {p42['dZ6_early_ratio']:.2f}x\n"
        f"  S_max = {p42['S_max_scr']:.3f}b vs Unc={p42['S_max_unc']:.1e}"
    )
    ax2.text(
        0.985, 0.975, badge2, transform=ax2.transAxes, ha="right", va="top",
        fontsize=6.3, family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # ------------------------------------------------------------------
    # Panel 3: Exp P4-3 Geometry-Weighted Page Curve & Antipodal HP Decoding
    # ------------------------------------------------------------------
    ax3 = axes[1, 0]
    ax3.set_facecolor("#0f172a")
    ks_hp = np.arange(7)
    hp_el = p43["hp_i_el"]
    ax3.plot(ks_hp, hp_el["AKN"], color=c_cyan, marker="o", markersize=5.0, linewidth=2.3, label=r"AKN 12-Port ($W_{\mathrm{raw}}$ CV=" + f"{100*shell.port_w_cv:.2f}%)")
    ax3.plot(ks_hp, hp_el["Cubic"], color=c_amber, marker="s", markersize=4.5, linestyle="--", linewidth=1.9, label=r"Cubic 12-Port ($W_{\mathrm{raw}}$ CV=" + f"{100*float(cub_info['cv_canon']):.2f}%)")
    ax3.plot(ks_hp, hp_el["Uncoupled"], color=c_crimson, marker="^", markersize=4.8, linestyle=":", linewidth=2.0, label="Uncoupled Control ($J = 0$)")
    ax3.axhline(2.0, color=c_slate, linestyle="--", linewidth=1.1, label=r"2-Bit Bell Limit $I_{\max} = 2.0$")

    ax3.set_title(r"Exp P4-3: 14-Qubit Antipodal Hayden–Preskill Decoding ($N\to S$)", fontweight="bold", pad=10)
    ax3.set_xlabel(r"Late South-Pole Emitted Qubits $k_{\mathrm{late}}$ (Message Injected at North Port 0)")
    ax3.set_ylabel(r"Recovered Mutual Info $I(R : E, L_{\mathrm{south}})$ [bits]")
    ax3.set_xlim(-0.1, 6.1)
    ax3.set_ylim(-0.08, 2.18)
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(loc="upper left", fontsize=6.6, framealpha=0.90, facecolor="#0b1120", edgecolor="#334155")

    badge3 = (
        f"Exact 14q HP & 12q Page Audit:\n"
        f"  I_HP(k=3): AKN={hp_el['AKN'][3]:.4f}, Cub={hp_el['Cubic'][3]:.4f}, Unc={hp_el['Uncoupled'][3]:.2e}\n"
        f"  max|I(R:EL)+I(R:B)-2| = {p43['hp_comp_err']:.2e}\n"
        f"  Page RMSE: AKN={p43['page_rmse']['AKN']:.4f}, Cub={p43['page_rmse']['Cubic']:.4f}"
    )
    ax3.text(
        0.022, 0.25, badge3, transform=ax3.transAxes, ha="left", va="bottom",
        fontsize=6.3, family="monospace",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    # Lower-right inset: 12-Qubit Geometry-Weighted Page Curve (k = 0..12)
    ax_in3 = ax3.inset_axes([0.55, 0.14, 0.42, 0.43], facecolor="#0b1120")
    ks_pg = np.arange(13)
    pg_c = p43["page_curves"]
    ax_in3.plot(ks_pg, p43["page_ref"], color="#e2e8f0", linestyle="--", linewidth=1.4, label="Page 1993")
    ax_in3.plot(ks_pg, pg_c["AKN"], color=c_cyan, linewidth=1.7, label="AKN")
    ax_in3.plot(ks_pg, pg_c["Cubic"], color=c_amber, linestyle="-.", linewidth=1.4, label="Cubic")
    ax_in3.plot(ks_pg, pg_c["Uncoupled"], color=c_crimson, linestyle=":", linewidth=1.4, label="Unc")
    ax_in3.set_title("12-Qubit Page Curve", fontsize=7.2, pad=3, color="#e2e8f0")
    ax_in3.set_xlabel(r"$k_{\mathrm{emitted}}$", fontsize=6.6, labelpad=1)
    ax_in3.set_xlim(0, 12)
    ax_in3.set_ylim(-0.15, 5.75)
    ax_in3.tick_params(axis="both", labelsize=6.3)
    ax_in3.legend(loc="upper center", ncol=2, fontsize=5.6, framealpha=0.85, facecolor="#0b1120", edgecolor="#334155")
    ax_in3.grid(True, linestyle="--", alpha=0.3)

    # ------------------------------------------------------------------
    # Panel 4: Exp P4-4 Emergent Discrete Horizon Heating Curve dS(dE)
    # ------------------------------------------------------------------
    ax4 = axes[1, 1]
    ax4.set_facecolor("#0f172a")
    th_rows = p44["rows"]
    dE_arr = np.array([r["dE_hor"] for r in th_rows], dtype=np.float64)
    dS_arr = np.array([r["dS_hor"] for r in th_rows], dtype=np.float64)
    A_arr = np.array([r["A_in"] for r in th_rows], dtype=np.float64)

    ax4.plot(dE_arr, dS_arr, color=c_cyan, linewidth=2.2, zorder=4, label=r"Live Coupled Horizon ($t \in [4.5, 8.5]$)")
    ax4.scatter(dE_arr, dS_arr, color=c_emerald, edgecolor="#0b1120", s=58, zorder=5)

    # Fit line over inelastic branch A_in >= 1.0
    e_fit = np.linspace(float(np.min(dE_arr[1:])), float(np.max(dE_arr)), 100)
    s_fit = float(p44["beta_eff_inelastic"]) * e_fit + float(p44["intercept_inelastic"])
    ax4.plot(
        e_fit, s_fit, color=c_amber, linestyle="--", linewidth=1.8,
        label=rf"Linear Fit ($A \geq 1$): $\beta_{{\mathrm{{eff}}}} = {p44['beta_eff_inelastic']:.4f}$ ($R^2={p44['r2_inelastic']:.3f}$)",
    )
    ax4.axhline(float(p44["page_ceiling_6q"]), color=c_violet, linestyle=":", linewidth=1.4, label=rf"6-Qubit Page Ceiling ($S_{{\max}} = {p44['page_ceiling_6q']:.3f}$ bits)")

    offsets = [(12, -3), (-16, 13), (8, -12), (8, -12), (-32, 11), (-14, 12)]
    for idx, (e_v, s_v, a_v) in enumerate(zip(dE_arr, dS_arr, A_arr)):
        dx_o, dy_o = offsets[idx]
        ax4.annotate(
            f"A={a_v:.1f}",
            xy=(e_v, s_v),
            xytext=(dx_o, dy_o),
            textcoords="offset points",
            fontsize=7.1,
            color="#e2e8f0",
        )

    ax4.set_title(r"Exp P4-4: Emergent Horizon Heating Curve ($\Delta S_{\mathrm{vN}}$ vs. $\Delta E_{\mathrm{hor}}$)", fontweight="bold", pad=10)
    ax4.set_xlabel(r"Settled Horizon Excitation Energy $\Delta E_{\mathrm{hor}}$ ($t \in [4.5, 8.5]$)")
    ax4.set_ylabel(r"Settled Half-Horizon Entropy $\Delta S_{\mathrm{vN}}(A_6)$ [bits]")
    ax4.set_xlim(-0.5, max(20.0, float(np.max(dE_arr)) * 1.12))
    ax4.set_ylim(-0.15, float(p44["page_ceiling_6q"]) * 1.14)
    ax4.grid(True, linestyle="--", alpha=0.35)
    ax4.legend(loc="upper left", fontsize=6.7, framealpha=0.90, facecolor="#0b1120", edgecolor="#334155")

    t_eff = 1.0 / max(float(p44["beta_eff_inelastic"]), 1e-12)
    badge4 = (
        f"Thermodynamic Sweep (A_in = 0.6..4.0):\n"
        f"  Strict dS monotonicity: {p44['strictly_monotone_dS']}\n"
        f"  dS range: {dS_arr[0]:.4f} -> {dS_arr[-1]:.4f} bits\n"
        f"  beta_eff (A>=1)={p44['beta_eff_inelastic']:.4f} (T_eff={t_eff:.2f})\n"
        f"  max ||Psi|| drift across sweep: {p44['max_dNorm_all']:.2e}"
    )
    ax4.text(
        0.98, 0.04, badge4, transform=ax4.transAxes, ha="right", va="bottom",
        fontsize=6.4, family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#0b1120", edgecolor="#334155", alpha=0.92),
    )

    fig.suptitle(
        "Pillar 4 Audit: 3D Hybrid-Whitney AKN Shell Coupled to 12-Face Icosahedral Quantum Horizon Scrambler",
        fontsize=12.0,
        fontweight="bold",
        y=0.965,
    )
    fig.subplots_adjust(left=0.062, right=0.935, top=0.895, bottom=0.065, hspace=0.31, wspace=0.31)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def run_benchmark() -> None:
    t0 = time.perf_counter()
    print("=" * 84)
    print("PILLAR 4 BENCHMARK: HYBRID QUANTUM HORIZON INTERFACE (3D AKN SHELL + 12-FACE)")
    print("=" * 84)

    out_dir = _REPO_ROOT / "outputs" / "whitney"
    out_dir.mkdir(parents=True, exist_ok=True)

    # [0] Zero-FFT AST Audit
    n_files = _assert_zero_fft(
        [
            _REPO_ROOT / "engines" / "hybrid_horizon_interface.py",
            _REPO_ROOT / "benchmarks" / "whitney" / "test_pillar4_hybrid_horizon.py",
        ]
    )
    print(f"[0] Zero-FFT AST audit clean ({n_files} files)")

    # [1] Carved 3D AKN Horizon Shell & 12-Qubit Icosahedral Scrambler
    print("\n[1] Exp P4-1: Carved AKN Shell Topology, GS Symmetry & 60+60 Reversibility")
    shell = CarvedAKNHorizonShell(R_out=6.5, r_H=2.0)
    scram = IcosahedralHorizonScrambler(shell.edges30, J_ico=-0.45, Delta_zz=0.80, h_z=1.25, h_x=0.30)
    eng = HybridBulkHorizonEngine(shell, scram)

    assert (shell.N0, shell.N1, shell.N2, shell.N3) == (1677, 4530, 4059, 1204)
    assert shell.post_orphans == (0, 0, 0)
    assert shell.face_components == 1
    assert shell.nnz_d1d0 == 0 and shell.nnz_d2d1 == 0
    assert scram.gap > 0.10 and scram.sx_gs_std < 1e-8

    p41 = eng.run_exp_p4_1_reversibility(g_int=0.55, A_in=1.5, kappa_in=2.0, dt=0.025, n_vac=40, n_rev=60)
    assert p41["vac_fixed_point_drift"] < 1e-13
    assert p41["max_dNorm_60_60"] < 1e-13
    assert p41["max_dH_rel_60_60"] < 1e-3
    assert p41["rev_err_max"] < 1e-11
    print(
        f"    Shell N=({shell.N0}, {shell.N1}, {shell.N2}, {shell.N3}), face_comp={shell.face_components}, "
        f"V_tot={shell.V_tot:.3f}"
    )
    print(
        f"    Ico Scrambler: E_GS={scram.E_GS:.6f}, gap={scram.gap:.6f}, std(<sx>_GS)={scram.sx_gs_std:.2e}"
    )
    print(
        f"    Vac drift={p41['vac_fixed_point_drift']:.2e} | 60+60: dNorm={p41['max_dNorm_60_60']:.2e}, "
        f"dH/H0={p41['max_dH_rel_60_60']:.2e}, rev={p41['rev_err_max']:.2e}"
    )

    # [2] Exp P4-2: Live Wave Absorption, Scrambling & Antipodal Re-Radiation
    print("\n[2] Exp P4-2: Live 3D North-Pole Absorption, Scrambling & Antipodal South Re-Radiation")
    p42 = eng.run_exp_p4_2_live_antipodal(
        g_int=0.65, A_in=3.5, kappa_in=4.0, dt=0.025, n_steps=400, sample_every=4, t_causal_cut=2.5
    )
    hs = p42["Scrambling"]
    hu = p42["Uncoupled"]
    hp = p42["Passive"]
    assert hs["max_dNorm"] < 1e-12
    assert p42["S_max_scr"] > 0.8 and p42["I3_min_scr"] < -0.05
    assert p42["south_early_int_ratio"] > 3.0 and p42["dZ6_early_ratio"] > 3.0
    print(
        f"    Scrambling: max H_hor={p42['peak_absorbed_E']:.3f} ({100*p42['peak_absorbed_frac']:.1f}% of H0={hs['H0']:.2f}), "
        f"S_max={p42['S_max_scr']:.4f} bits, I3_min={p42['I3_min_scr']:+.4f} bits"
    )
    print(
        f"    Uncoupled : max H_hor={np.max(hu['H_hor']):.3f}, S_max={p42['S_max_unc']:.2e}, "
        f"dNorm_scr={hs['max_dNorm']:.2e}, dH/H0={hs['max_dH_rel']:.2e}"
    )
    print(
        f"    South-Pole Causal Excess (t<=2.5): int E_rad ratio={p42['south_early_int_ratio']:.2f}x "
        f"({p42['south_early_int_scr']:.4f} vs {p42['south_early_int_unc']:.4f}), "
        f"max |dZ6| ratio={p42['dZ6_early_ratio']:.2f}x ({p42['dZ6_early_max_scr']:.4f} vs {p42['dZ6_early_max_unc']:.4f})"
    )

    # [3] Exp P4-3: Geometry-Weighted 12-Qubit Page Curve & 14-Qubit Antipodal HP
    print("\n[3] Exp P4-3: Geometry-Weighted 12q Page Curve & 14q Antipodal Hayden-Preskill")
    cub_info = build_cubic_cavity_port_weights(shell.normals, r_H=2.0, R_out=6.5)
    p43 = eng.run_exp_p4_3_page_and_hp(cub_info["W_raw_canon"])
    assert p43["page_rmse"]["AKN"] < 0.25 and p43["page_rmse"]["Uncoupled"] > 2.5
    assert p43["hp_i_el"]["AKN"][3] > 1.5 and p43["hp_i_el"]["Uncoupled"][3] < 1e-10
    assert p43["hp_comp_err"] < 1e-13
    print(
        f"    Skin Port CV: AKN={100*shell.port_w_cv:.3f}% vs Cubic(canon)={100*float(cub_info['cv_canon']):.3f}% "
        f"| Cubic(z-aligned)={100*float(cub_info['cv_z']):.3f}%"
    )
    print(
        f"    12q Page RMSE vs Page(1993): AKN={p43['page_rmse']['AKN']:.4f}, "
        f"Cubic={p43['page_rmse']['Cubic']:.4f}, Uncoupled={p43['page_rmse']['Uncoupled']:.4f}"
    )
    print(
        f"    14q Antipodal HP (k_late=3): I_AKN={p43['hp_i_el']['AKN'][3]:.4f}, "
        f"I_Cubic={p43['hp_i_el']['Cubic'][3]:.4f}, I_Unc={p43['hp_i_el']['Uncoupled'][3]:.2e} "
        f"| comp_err={p43['hp_comp_err']:.2e}"
    )

    # [4] Exp P4-4: Emergent Discrete Horizon Thermodynamics Sweep
    print("\n[4] Exp P4-4: Emergent Horizon Heating Sweep (A_in = 0.6..4.0)")
    p44 = eng.run_exp_p4_4_thermo_sweep()
    assert p44["strictly_monotone_dS"], "Delta S_hor failed strict monotonicity across A_in sweep"
    assert p44["rows"][-1]["dS_hor"] > 2.5
    assert p44["beta_eff_inelastic"] > 0.0
    assert p44["max_dNorm_all"] < 1e-12
    for row in p44["rows"]:
        print(
            f"    A_in={row['A_in']:.1f} | H0={row['H0_init']:6.2f} | dE_hor={row['dE_hor']:6.3f} "
            f"| dS_hor={row['dS_hor']:.4f} bits (S_max={row['S_max']:.4f}) | dN={row['max_dNorm']:.2e}"
        )
    print(
        f"    Heating Fit (A>=1.0): beta_eff={p44['beta_eff_inelastic']:.4f} bits/E (R2={p44['r2_inelastic']:.4f}), "
        f"full beta_eff={p44['beta_eff_full']:.4f} (R2={p44['r2_full']:.4f})"
    )

    # [5] Export 3 Audited Finite CSVs + Dark-Theme 4-Panel Figure
    elapsed = time.perf_counter() - t0
    summary_rows: list[dict[str, object]] = [
        {"experiment": "P4-1_Cavity", "metric": "carved_N0_N3_components", "value": float(shell.N0), "reference": float(shell.N3), "notes": f"N=({shell.N0},{shell.N1},{shell.N2},{shell.N3}), orphans={shell.post_orphans}, face_comp={shell.face_components}"},
        {"experiment": "P4-1_Cavity", "metric": "scrambler_gs_gap", "value": scram.gap, "reference": 0.10, "notes": f"E_GS={scram.E_GS:.6f}, std(<sx>_GS)={scram.sx_gs_std:.2e}"},
        {"experiment": "P4-1_Reversibility", "metric": "vac_fixed_point_drift", "value": p41["vac_fixed_point_drift"], "reference": 1e-13, "notes": "40 Strang steps from phi=pi=0, |Psi_GS>"},
        {"experiment": "P4-1_Reversibility", "metric": "rev_err_60_60", "value": p41["rev_err_max"], "reference": 1e-11, "notes": f"max_dNorm={p41['max_dNorm_60_60']:.2e}, dH/H0={p41['max_dH_rel_60_60']:.2e}"},
        {"experiment": "P4-2_Antipodal", "metric": "peak_absorbed_horizon_E", "value": p42["peak_absorbed_E"], "reference": float(hs["H0"]), "notes": f"{100*p42['peak_absorbed_frac']:.2f}% peak absorption into 12-qubit horizon"},
        {"experiment": "P4-2_Antipodal", "metric": "S_vN_A6_max_bits", "value": p42["S_max_scr"], "reference": p42["S_max_unc"], "notes": f"Half-horizon entanglement vs Uncoupled ({p42['S_max_unc']:.2e})"},
        {"experiment": "P4-2_Antipodal", "metric": "I3_min_bits", "value": p42["I3_min_scr"], "reference": 0.0, "notes": "Negative tripartite mutual information under N-pole impact"},
        {"experiment": "P4-2_Antipodal", "metric": "south_causal_Erad_int_ratio", "value": p42["south_early_int_ratio"], "reference": 1.0, "notes": f"t<=2.5 integrated South-cone E_rad Scrambling/Uncoupled ({p42['south_early_int_scr']:.4f}/{p42['south_early_int_unc']:.4f})"},
        {"experiment": "P4-2_Antipodal", "metric": "south_causal_dZ6_ratio", "value": p42["dZ6_early_ratio"], "reference": 1.0, "notes": f"t<=2.5 max |dZ6| Scrambling/Uncoupled ({p42['dZ6_early_max_scr']:.4f}/{p42['dZ6_early_max_unc']:.4f})"},
        {"experiment": "P4-3_Page_HP", "metric": "port_weight_cv_akn_vs_cubic", "value": shell.port_w_cv, "reference": float(cub_info["cv_canon"]), "notes": f"Cubic z-aligned CV={float(cub_info['cv_z']):.5f}"},
        {"experiment": "P4-3_Page_HP", "metric": "page_12q_rmse_akn", "value": p43["page_rmse"]["AKN"], "reference": p43["page_rmse"]["Cubic"], "notes": f"Uncoupled Page RMSE={p43['page_rmse']['Uncoupled']:.4f}"},
        {"experiment": "P4-3_Page_HP", "metric": "antipodal_hp_I_klate3_akn", "value": float(p43["hp_i_el"]["AKN"][3]), "reference": float(p43["hp_i_el"]["Cubic"][3]), "notes": f"Uncoupled={float(p43['hp_i_el']['Uncoupled'][3]):.2e}, comp_err={p43['hp_comp_err']:.2e}"},
        {"experiment": "P4-4_Thermo", "metric": "beta_eff_inelastic", "value": p44["beta_eff_inelastic"], "reference": p44["r2_inelastic"], "notes": f"Linear dS/dE over A_in=1.0..4.0 (strict monotone dS={p44['strictly_monotone_dS']})"},
        {"experiment": "P4-4_Thermo", "metric": "dS_hor_max_A40", "value": float(p44["rows"][-1]["dS_hor"]), "reference": float(p44["page_ceiling_6q"]), "notes": f"A_in=4.0 settled dS vs 6q Page ceiling, max dNorm={p44['max_dNorm_all']:.2e}"},
    ]

    ts_rows: list[dict[str, object]] = []
    for run_name in ("Scrambling", "Uncoupled", "Passive"):
        h_r = p42[run_name]
        for idx, t_val in enumerate(h_r["t"]):
            ts_rows.append(
                {
                    "run": run_name,
                    "t": float(t_val),
                    "H_bulk": float(h_r["H_bulk"][idx]),
                    "H_hor": float(h_r["H_hor"][idx]),
                    "H_int": float(h_r["H_int"][idx]),
                    "H_tot": float(h_r["H_tot"][idx]),
                    "S_vN": float(h_r["S_vN"][idx]),
                    "I3": float(h_r["I3"][idx]),
                    "dZ_port0": float(h_r["dZ0"][idx]),
                    "dZ_eq_mean": float(h_r["dZ_eq"][idx]),
                    "dZ_port6": float(h_r["dZ6"][idx]),
                    "E_rad_north": float(h_r["E_rad_north"][idx]),
                    "E_rad_south": float(h_r["E_rad_south"][idx]),
                }
            )

    pht_rows: list[dict[str, object]] = []
    for k in range(13):
        pht_rows.append(
            {
                "section": "P4-3_Page12",
                "param": float(k),
                "val_akn": float(p43["page_curves"]["AKN"][k]),
                "val_cubic": float(p43["page_curves"]["Cubic"][k]),
                "val_uncoupled": float(p43["page_curves"]["Uncoupled"][k]),
                "val_ref": float(p43["page_ref"][k]),
                "aux_a": 0.0,
                "aux_b": 0.0,
            }
        )
    for k in range(7):
        pht_rows.append(
            {
                "section": "P4-3_HP14_Antipodal",
                "param": float(k),
                "val_akn": float(p43["hp_i_el"]["AKN"][k]),
                "val_cubic": float(p43["hp_i_el"]["Cubic"][k]),
                "val_uncoupled": float(p43["hp_i_el"]["Uncoupled"][k]),
                "val_ref": float(p43["hp_i_brem"]["AKN"][k]),
                "aux_a": float(p43["hp_i_brem"]["Cubic"][k]),
                "aux_b": float(abs(p43["hp_i_el"]["AKN"][k] + p43["hp_i_brem"]["AKN"][k] - 2.0)),
            }
        )
    for row in p44["rows"]:
        pht_rows.append(
            {
                "section": "P4-4_ThermoSweep",
                "param": float(row["A_in"]),
                "val_akn": float(row["dE_hor"]),
                "val_cubic": float(row["dS_hor"]),
                "val_uncoupled": float(row["S_max"]),
                "val_ref": float(row["H0_init"]),
                "aux_a": float(row["I3_min"]),
                "aux_b": float(row["max_dNorm"]),
            }
        )

    sum_csv = out_dir / "pillar4_hybrid_horizon_summary.csv"
    ts_csv = out_dir / "pillar4_live_bulk_horizon_timeseries.csv"
    pht_csv = out_dir / "pillar4_page_hp_and_thermo.csv"
    _write_csv(sum_csv, list(summary_rows[0].keys()), summary_rows)
    _write_csv(ts_csv, list(ts_rows[0].keys()), ts_rows)
    _write_csv(pht_csv, list(pht_rows[0].keys()), pht_rows)

    fig_path = out_dir / "pillar4_hybrid_horizon_audit.png"
    _render_figure(fig_path, shell, scram, p41, p42, p43, p44, cub_info)

    print(f"\n[5] Exported 3 audited CSVs (0 NaN/Inf) + figure to {out_dir}")
    print(f"    Figure: {fig_path}")
    print(f"    Total Pillar 4 benchmark runtime: {elapsed:.2f}s")
    print("=" * 84)


if __name__ == "__main__":
    run_benchmark()
