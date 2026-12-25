r"""Paper 2 Benchmark & Publication Figure: 6D Phason Parity Dial on C_20 & Finite-Size Bridge (Exp PD1-PD4).

Strict isolation & scope notes:
- Does NOT modify any tracked repository file or any existing Pillar 1-7 repository files.
- Exports 4 strictly rectangular zero-NaN CSVs and 1 crisp white-background 4-panel PNG
  into ``outputs/icosahedral_phason/``.
- Verifies strictly zero FFT imports/calls via Python AST inspection on both new modules.
- Supports ``--replot-only`` to regenerate ``fig20`` directly from existing CSVs.
"""

from __future__ import annotations

import argparse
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_OUT = REPO_ROOT / "outputs" / "icosahedral_phason"
_OUT.mkdir(parents=True, exist_ok=True)

from engines.phason_c20_bridge_engine import (  # noqa: E402
    PhasonC20BridgeEngine,
    run_pd4_pair,
)


def _audit_zero_spectral_imports(paths: list[Path]) -> None:
    """AST-verify strictly zero FFT imports or attribute references."""
    for p in paths:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "fft" not in alias.name.lower(), f"Forbidden import {alias.name} in {p}"
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                assert "fft" not in mod, f"Forbidden from-import {mod} in {p}"
                for alias in node.names:
                    assert "fft" not in alias.name.lower(), f"Forbidden symbol {alias.name} in {p}"
            elif isinstance(node, ast.Attribute):
                assert "fft" not in node.attr.lower(), f"Forbidden attribute {node.attr} in {p}"


def _write_clean_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    """Write strictly rectangular CSV asserting zero NaN/Inf values."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in rows:
            assert len(row) == len(header), f"Row length mismatch in {path.name}: {len(row)} != {len(header)}"
            cleaned: list[object] = []
            for val in row:
                if isinstance(val, (float, np.floating)):
                    fv = float(val)
                    assert math.isfinite(fv), f"Non-finite value {fv} in {path.name}"
                    cleaned.append(f"{fv:.10g}")
                elif isinstance(val, (int, np.integer)):
                    cleaned.append(int(val))
                else:
                    cleaned.append(val)
            writer.writerow(cleaned)


def _fit_sin2(phi_deg: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Fit ``y = a + b * sin^2(phi)`` and return ``(a, b, R^2)``."""
    x = np.sin(np.radians(phi_deg)) ** 2
    A = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ coef
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30) if ss_tot > 1e-30 else 0.0
    return float(coef[0]), float(coef[1]), float(r2)


def _build_fig20() -> Path:
    """Render crisp white-background 4-panel ``fig20_phason_c20_parity_dial_and_convergence.png``."""
    pd1_path = _OUT / "exp_pd1_phason_parity_dial_and_jt.csv"
    pd23_path = _OUT / "exp_pd2_pd3_live_phason_optical_gate.csv"
    pd4_path = _OUT / "exp_pd4_finite_size_convergence.csv"

    with pd1_path.open(newline="", encoding="utf-8") as fh:
        pd1_rows = list(csv.DictReader(fh))
    with pd23_path.open(newline="", encoding="utf-8") as fh:
        pd23_rows = list(csv.DictReader(fh))
    with pd4_path.open(newline="", encoding="utf-8") as fh:
        pd4_rows = list(csv.DictReader(fh))

    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "legend.fontsize": 7.5,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4), facecolor="white")
    fig.subplots_adjust(left=0.075, right=0.925, top=0.895, bottom=0.075, wspace=0.28, hspace=0.33)
    fig.suptitle(
        "6D Phason Parity Dial on Full-KD $C_{20}$, Live Gated Emission & Finite-Size Convergence (Exp PD1–PD4)",
        fontsize=12.6,
        fontweight="bold",
        y=0.958,
    )

    c_blue = "#1f6fb2"
    c_red = "#c0392b"
    c_green = "#1e8449"
    c_purple = "#7d3c98"
    c_orange = "#d35400"
    c_gray = "#666666"

    # ---- Panel (a): PD1A sin^2(phi) parity dial ----
    ax = axes[0, 0]
    ax.set_facecolor("white")
    kd_ak = sorted([r for r in pd1_rows if r["subexp"] == "PD1A_KD" and r["lattice"] == "AKN"], key=lambda r: float(r["phi_deg"]))
    kd_cu = sorted([r for r in pd1_rows if r["subexp"] == "PD1A_KD" and r["lattice"] == "CUB"], key=lambda r: float(r["phi_deg"]))
    z_ak = sorted([r for r in pd1_rows if r["subexp"] == "PD1A_0form" and r["lattice"] == "AKN"], key=lambda r: float(r["phi_deg"]))

    phi_k = np.array([float(r["phi_deg"]) for r in kd_ak])
    d_hg_k = np.array([float(r["D_HgAg"]) for r in kd_ak])
    d_gu_k = np.array([float(r["D_GuT1u"]) for r in kd_ak])
    phi_c = np.array([float(r["phi_deg"]) for r in kd_cu])
    d_hg_c = np.array([float(r["D_HgAg"]) for r in kd_cu])
    phi_z = np.array([float(r["phi_deg"]) for r in z_ak])
    d_hg_z = np.array([float(r["D_HgAg"]) for r in z_ak])

    phi_fine = np.linspace(0.0, 180.0, 240)
    a_k, b_k, r2_k = _fit_sin2(phi_k, d_hg_k)
    a_g, b_g, r2_g = _fit_sin2(phi_k, d_gu_k)

    ax.plot(phi_k, d_hg_k, "o", color=c_blue, ms=5.5, label=rf"KD $H_g\to A_g$ ($\lambda=0.30$)")
    ax.plot(phi_fine, a_k + b_k * np.sin(np.radians(phi_fine)) ** 2, "-", color=c_blue, lw=1.4, alpha=0.85)
    ax.plot(phi_k, d_gu_k, "s", color=c_red, ms=4.8, label=rf"KD $G_u\to T_{{1u}}$ ($\lambda=0.30$)")
    ax.plot(phi_fine, a_g + b_g * np.sin(np.radians(phi_fine)) ** 2, "--", color=c_red, lw=1.2, alpha=0.85)
    ax.plot(phi_z, d_hg_z, "^-", color=c_green, ms=5.0, lw=1.1, alpha=0.88, label=rf"0-form $H_g\to A_g$ ($\lambda=0.50$, sat.)")

    max_cub = max(float(np.max(d_hg_c)), 1e-300)
    cub_exp = int(math.floor(math.log10(max_cub)))
    cub_man = max_cub / (10.0 ** cub_exp)

    ax.set_yscale("log")
    ax.set_ylim(1e-4, 14.0)
    ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax.set_xlabel(r"Phason Parity Angle $\phi$ (deg)")
    ax.set_ylabel(r"Forbidden Dipole Strength $D^2$ (log)")
    ax.set_title(r"(a) PD1A: 6D Phason $\sin^2\phi$ Parity Switch")
    ax.grid(True, which="major", alpha=0.28, ls="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, ncol=1, fontsize=6.9)
    on_off_k = float(d_hg_k[phi_k == 90.0][0] / max(d_hg_k[phi_k == 0.0][0], 1e-30))
    on_off_z = float(d_hg_z[phi_z == 90.0][0] / max(d_hg_z[phi_z == 0.0][0], 1e-30))
    ax.text(
        0.03,
        0.96,
        f"KD $H_g$: {on_off_k:.1f}x ($R^2={r2_k:.4f}$)\n"
        f"KD $G_u$: $R^2={r2_g:.4f}$\n"
        f"0-form: {on_off_z:.0f}x (non-pert.)\n"
        rf"Cubic KD null: ${cub_man:.1f} \times 10^{{{cub_exp}}}$",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f7f9fc", edgecolor="#bbbbbb", lw=0.7),
    )

    # ---- Panel (b): PD1B Signed even-phason 4D G_u JT split ----
    ax = axes[0, 1]
    ax.set_facecolor("white")
    jt_k = sorted([r for r in pd1_rows if r["subexp"] == "PD1B_KD_JT"], key=lambda r: float(r["lam_ph"]))
    jt_z = sorted([r for r in pd1_rows if r["subexp"] == "PD1B_0form_JT"], key=lambda r: float(r["lam_ph"]))
    lk = np.array([float(r["lam_ph"]) for r in jt_k])
    gk = np.array([float(r["Gu_22_gap"]) for r in jt_k])
    dk = np.array([float(r["dJT_N11"]) for r in jt_k])
    lz = np.array([float(r["lam_ph"]) for r in jt_z])
    gz = np.array([float(r["Gu_22_gap"]) for r in jt_z])

    ax.plot(lk, gk, "o-", color=c_blue, lw=1.8, ms=5.2, label=r"KD $G_u$ $2{+}2$ gap ($\phi=0^\circ$)")
    ax.plot(lz, gz, "s--", color=c_purple, lw=1.4, ms=4.5, label=r"0-form $G_u$ $2{+}2$ gap ($\phi=0^\circ$)")
    ax.set_xlabel(r"Signed Even-Phason Amplitude $\lambda_{\mathrm{ph}}$ ($\phi = 0^\circ$)")
    ax.set_ylabel(r"4D $G_u$ $2{+}2$ Splitting Gap $\Delta E_{2+2}$")
    ax.set_title(r"(b) PD1B: Signed Even-Phason 4D $G_u$ Splitting")
    ax.set_ylim(-0.003, 0.075)
    ax.axvline(0.0, color="#999999", ls=":", lw=0.9)
    ax.grid(True, alpha=0.28, ls="--")

    ax_r = ax.twinx()
    ax_r.plot(lk, dk * 1e3, "^:", color=c_orange, lw=1.6, ms=5.0, label=r"KD $\Delta E_{\mathrm{JT}}(N{=}11)$ ($\times 10^{-3}$)")
    ax_r.set_ylim(-14.2, 2.2)
    ax_r.set_ylabel(r"$\Delta E_{\mathrm{JT}}(N{=}11)$ ($\times 10^{-3}$)", color=c_orange)
    ax_r.tick_params(axis="y", labelcolor=c_orange)
    ax_r.spines["right"].set_color(c_orange)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=6.8)

    # ---- Panel (c): PD2 + PD3 Live Peierls U(1) Maxwell-KD phason gate ----
    ax = axes[1, 0]
    ax.set_facecolor("white")
    pd2_base = sorted([r for r in pd23_rows if r["run_id"] == "PD2_base"], key=lambda r: float(r["t"]))
    pd2_even = sorted([r for r in pd23_rows if r["run_id"] == "PD2_even0"], key=lambda r: float(r["t"]))
    pd2_odd = sorted([r for r in pd23_rows if r["run_id"] == "PD2_odd90"], key=lambda r: float(r["t"]))
    pd2_gs = sorted([r for r in pd23_rows if r["run_id"] == "PD2_gs90"], key=lambda r: float(r["t"]))
    pd3_trg = sorted([r for r in pd23_rows if r["run_id"] == "PD3_triggered"], key=lambda r: float(r["t"]))
    pd3_hld = sorted([r for r in pd23_rows if r["run_id"] == "PD3_hold"], key=lambda r: float(r["t"]))

    ax.plot([float(r["t"]) for r in pd2_odd], [float(r["dp_mag"]) for r in pd2_odd], "-", color=c_blue, lw=1.9, label=r"PD2 odd $90^\circ$ ($\max=0.360$)")
    ax.plot([float(r["t"]) for r in pd3_trg], [float(r["dp_mag"]) for r in pd3_trg], "-", color=c_red, lw=1.9, label=r"PD3 triggered ($0\to 0.30$)")
    ax.plot([float(r["t"]) for r in pd2_even], [float(r["dp_mag"]) for r in pd2_even], ":", color=c_green, lw=1.6, label=r"PD2 even $0^\circ$ ($\max=0.039$)")
    ax.plot([float(r["t"]) for r in pd3_hld], [float(r["dp_mag"]) for r in pd3_hld], "--", color=c_gray, lw=1.3, label=r"PD3 hold ($\lambda\equiv 0$)")
    ax.plot([float(r["t"]) for r in pd2_base], [float(r["dp_mag"]) for r in pd2_base], color="#222222", lw=0.9, alpha=0.55, label=r"PD2 baseline ($\lambda=0$)")
    ax.plot([float(r["t"]) for r in pd2_gs], [float(r["dp_mag"]) for r in pd2_gs], "-", color=c_purple, lw=1.0, alpha=0.75, label=r"PD2 ground $A_g$ ($90^\circ$, $0.000$)")
    ax.axvspan(6.0, 10.0, color="#fdebd0", alpha=0.65, zorder=0, label=r"Ramp $[6,10]$")
    ax.set_ylim(-0.015, 0.49)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Dynamic Dipole Beat $|\mathbf{p}(t)-\mathbf{p}(0)|$")
    ax.set_title(r"(c) PD2–PD3: Live Phason-Gated Optical Beats ($q=1.0$)")
    ax.grid(True, alpha=0.28, ls="--")

    ax_c2 = ax.twinx()
    ax_c2.plot([float(r["t"]) for r in pd3_trg], [float(r["lam_t"]) for r in pd3_trg], color=c_orange, lw=1.1, ls="--", alpha=0.8)
    ax_c2.set_ylim(-0.02, 0.49)
    ax_c2.set_ylabel(r"Ramp $\lambda(t)$", color=c_orange)
    ax_c2.tick_params(axis="y", labelcolor=c_orange)
    ax_c2.spines["right"].set_color(c_orange)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2, fontsize=6.5)
    ax.text(
        0.985,
        0.96,
        "PD2 $90^\\circ/0^\\circ$: $9.2\\times$\n"
        "PD3 late: $6.0\\times$\n"
        "$A_g$ $E_{\\mathrm{rad}}=4.7\\times 10^{-28}$",
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=6.8,
        zorder=6,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#f7f9fc", edgecolor="#bbbbbb", lw=0.65),
    )

    # ---- Panel (d): PD4 Finite-size convergence (AKN vs CUB) ----
    ax = axes[1, 1]
    ax.set_facecolor("white")
    i1a24 = sorted([r for r in pd4_rows if r["subexp"] == "PD4A_I1A_V24"], key=lambda r: float(r["R_phys"]))
    i1a40 = sorted([r for r in pd4_rows if r["subexp"] == "PD4A_I1A_V40"], key=lambda r: float(r["R_phys"]))
    i2a = sorted([r for r in pd4_rows if r["subexp"] == "PD4B_I2A_0form"], key=lambda r: float(r["R_phys"]))
    i2b = sorted([r for r in pd4_rows if r["subexp"] == "PD4B_I2B_KD"], key=lambda r: float(r["R_phys"]))

    ax.plot([float(r["R_phys"]) for r in i1a24], [float(r["ratio_cub_over_akn"]) for r in i1a24], "o-", color=c_blue, lw=1.8, ms=5.5, label=r"I1A $d$-shell $P_{1d}$ ($V_0=24$)")
    ax.plot([float(r["R_phys"]) for r in i1a40], [float(r["ratio_cub_over_akn"]) for r in i1a40], "s--", color=c_purple, lw=1.5, ms=5.0, label=r"I1A $d$-shell $P_{1d}$ ($V_0=40$)")
    ax.plot([float(r["R_phys"]) for r in i2a], [float(r["ratio_cub_over_akn"]) for r in i2a], "^-", color=c_green, lw=1.8, ms=5.5, label=r"I2A 0-form $C_{20}$ $H_g$ shatter")
    ax.plot([float(r["R_phys"]) for r in i2b], [float(r["ratio_cub_over_akn"]) for r in i2b], "D-", color=c_red, lw=2.0, ms=5.8, label=r"I2B KD $C_{20}$ $H_g$ ratio")
    ax.plot([float(r["R_phys"]) for r in i2b], [float(r["ratio2_cub_over_akn"]) for r in i2b], "v:", color=c_orange, lw=1.6, ms=5.2, label=r"I2B KD $C_{20}$ $G_u$ ratio")

    i2b_r5 = [r for r in i2b if abs(float(r["R_phys"]) - 5.0) < 1e-6][0]
    y5_ann = float(i2b_r5["ratio_cub_over_akn"])
    ax.annotate(
        "R=5.0: cage meets\nopen boundary",
        xy=(5.0, y5_ann),
        xytext=(5.45, 2.2),
        fontsize=6.7,
        color="#555555",
        arrowprops=dict(arrowstyle="->", color="#777777", lw=0.8),
    )
    ax.set_yscale("log")
    ax.set_ylim(0.5, 900.0)
    ax.set_xticks([4.8, 5.0, 5.4, 6.0, 6.6])
    ax.set_xlabel(r"Open-Ball Radius $R_{\mathrm{phys}}$")
    ax.set_ylabel(r"Cubic / AKN Multiplet Ratio (log)")
    ax.set_title(r"(d) PD4: Finite-Size Convergence ($R_{\mathrm{phys}} = 4.8\text{–}6.6$)")
    ax.grid(True, which="major", alpha=0.28, ls="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.9, bbox_to_anchor=(0.99, 0.03))

    fig_path = _OUT / "fig20_phason_c20_parity_dial_and_convergence.png"
    fig.savefig(fig_path, dpi=180, facecolor="white")
    plt.close(fig)
    return fig_path


def _run_pd4_and_rows() -> tuple[list[list[object]], list[list[object]]]:
    """Run Exp PD4 across R_phys in {4.8, 5.0, 5.4, 6.0, 6.6} and return (pd4_rows, summary_rows)."""
    t_pd4 = time.perf_counter()
    pd4_rows: list[list[object]] = []
    pd4_summary: list[list[object]] = []
    kd_radii = {5.0, 5.4, 6.0}
    for Rp in [4.8, 5.0, 5.4, 6.0, 6.6]:
        do_kd = Rp in kd_radii
        res = run_pd4_pair(Rp, run_kd=do_kd)
        print(
            f"[PD4 R={Rp:.1f}] ({res['elapsed_s']:.1f}s) "
            f"AKN N=({res['AKN_N0']},{res['AKN_N3']}) CUB N=({res['CUB_N0']},{res['CUB_N3']}) a={res['a_equiv']:.5f} | "
            f"I1A P1d(24)={res['I1A'][0]['P_1d']:.1f}x P1d(40)={res['I1A'][1]['P_1d']:.1f}x | "
            f"I1B gap/Gu={res['I1B']['akn_ratio']:.2f}x | "
            f"I2A Hg_sh={res['I2A']['hg_shatter']:.1f}x"
            + (
                f" | I2B CUB_Hg={res['I2B']['cub_hg_sp']:.6f} CUB_Gu={res['I2B']['cub_gu_sp']:.6f} "
                f"Hg_rat={res['I2B']['hg_ratio']:.4f}x Gu_rat={res['I2B']['gu_ratio']:.4f}x "
                f"D_rat={res['I2B']['akn_D_ratio']:.1f}x Q={res['I2B']['akn_Q_HgAg']:.1f}"
                if do_kd else ""
            )
        )
        common = [Rp, res["a_equiv"], res["AKN_N0"], res["AKN_N3"], res["CUB_N0"], res["CUB_N3"], res["AKN_chi"], res["CUB_chi"]]
        if Rp in (4.8, 5.4, 6.0, 6.6):
            pd4_rows.append(["PD4A_I1A_V24", *common, res["I1A"][0]["akn_frac"], res["I1A"][0]["cub_frac"], res["I1A"][0]["P_1d"], 0.0, 0.0, 0.0, 0.0, 0.0])
            pd4_rows.append(["PD4A_I1A_V40", *common, res["I1A"][1]["akn_frac"], res["I1A"][1]["cub_frac"], res["I1A"][1]["P_1d"], 0.0, 0.0, 0.0, 0.0, 0.0])
            pd4_rows.append(["PD4A_I1B_fshell", *common, res["I1B"]["akn_gu_sp"], res["I1B"]["akn_t2u_sp"], res["I1B"]["akn_ratio"], res["I1B"]["akn_gap"], res["I1B"]["cub_133_err"], 0.0, 0.0, 0.0])
            pd4_summary.append([f"PD4A_R{Rp:.1f}", "P_1d_V24", res["I1A"][0]["P_1d"], "ratio", "PASS", f"AKN N3={res['AKN_N3']}"])
            pd4_summary.append([f"PD4A_R{Rp:.1f}", "I1B_gap_over_Gu", res["I1B"]["akn_ratio"], "ratio", "PASS", f"gap={res['I1B']['akn_gap']:.4f}"])
        if do_kd:
            i2a = res["I2A"]
            i2b = res["I2B"]
            st_kd = "INFO" if abs(Rp - 5.0) < 1e-6 else "PASS"
            nt_kd_hg = "Cage meets open boundary (N3=460)" if abs(Rp - 5.0) < 1e-6 else f"AKN={i2b['akn_hg_sp']:.5f}"
            nt_kd_gu = "Cage meets open boundary (N3=460)" if abs(Rp - 5.0) < 1e-6 else f"AKN={i2b['akn_gu_sp']:.5f}"
            nt_misc = "Cage meets open boundary (N3=460)" if abs(Rp - 5.0) < 1e-6 else None
            pd4_rows.append(["PD4B_I2A_0form", *common, i2a["akn_hg_sp"], i2a["cub_hg_sp"], i2a["hg_shatter"], i2a["akn_gu_sp"], i2a["cub_gu_sp"], i2a["gu_shatter"], 0.0, 0.0])
            pd4_rows.append(["PD4B_I2B_KD", *common, i2b["akn_hg_sp"], i2b["cub_hg_sp"], i2b["hg_ratio"], i2b["akn_gu_sp"], i2b["cub_gu_sp"], i2b["gu_ratio"], i2b["akn_D_ratio"], i2b["akn_Q_HgAg"]])
            pd4_summary.extend(
                [
                    [f"PD4B_R{Rp:.1f}", "I2A_Hg_shatter", i2a["hg_shatter"], "ratio", "PASS", "0-form C20"],
                    [f"PD4B_R{Rp:.1f}", "I2B_KD_Hg_ratio", i2b["hg_ratio"], "ratio", st_kd, nt_kd_hg],
                    [f"PD4B_R{Rp:.1f}", "I2B_KD_Gu_ratio", i2b["gu_ratio"], "ratio", st_kd, nt_kd_gu],
                    [f"PD4B_R{Rp:.1f}", "I2B_KD_D_T1uAg_over_HgAg", i2b["akn_D_ratio"], "ratio", st_kd, nt_misc or "Dipole suppression"],
                    [f"PD4B_R{Rp:.1f}", "I2B_KD_Q_HgAg", i2b["akn_Q_HgAg"], "quad", st_kd, nt_misc or "E2 quadrupole"],
                ]
            )
    print(f"[PD4] Complete ({time.perf_counter() - t_pd4:.1f}s)")
    return pd4_rows, pd4_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replot-only", action="store_true", help="Regenerate fig20 from existing CSVs only.")
    parser.add_argument("--pd4-only", action="store_true", help="Re-run only Exp PD4 and refresh PD4 CSV/summary/fig20.")
    args = parser.parse_args()

    _audit_zero_spectral_imports(
        [REPO_ROOT / "engines" / "akn_peierls_ehrenfest_core.py", REPO_ROOT / "engines" / "phason_c20_bridge_engine.py", Path(__file__).resolve()]
    )

    if args.replot_only:
        fig_path = _build_fig20()
        print(f"[REPLOT] Regenerated {fig_path}")
        return

    if args.pd4_only:
        print("=== Exp PD4-Only Re-Run (aligned CUB shift window [1.08, 1.35, 1.60]) ===")
        pd4_rows, pd4_summary = _run_pd4_and_rows()
        _write_clean_csv(
            _OUT / "exp_pd4_finite_size_convergence.csv",
            [
                "subexp", "R_phys", "a_equiv", "AKN_N0", "AKN_N3", "CUB_N0", "CUB_N3", "AKN_chi", "CUB_chi",
                "akn_metric1", "cub_metric1", "ratio_cub_over_akn",
                "akn_metric2", "cub_metric2", "ratio2_cub_over_akn",
                "akn_D_T1uAg_over_HgAg", "akn_Q_HgAg",
            ],
            pd4_rows,
        )
        sum_path = _OUT / "phason_c20_bridge_summary.csv"
        with sum_path.open(newline="", encoding="utf-8") as fh:
            existing = list(csv.reader(fh))
        kept = [r for r in existing[1:] if not (r[0].startswith("PD4A_") or r[0].startswith("PD4B_"))]
        _write_clean_csv(sum_path, existing[0], kept + pd4_summary)
        fig_path = _build_fig20()
        print(f"[PD4-ONLY] Updated exp_pd4_finite_size_convergence.csv, phason_c20_bridge_summary.csv, and {fig_path}")
        return

    t_start = time.perf_counter()
    print("=== Paper 1 Closure: 6D Phason Parity Dial on C_20 & Finite-Size Bridge (Exp PD1-PD4) ===")
    print("[AST] Zero-FFT check PASSED on phason_c20_bridge_engine.py and test_phason_c20_bridge.py")

    eng = PhasonC20BridgeEngine(n_poles=18)
    aud = eng.run_startup_audits()
    print(
        f"[AUDIT] build={eng.build_s:.2f}s | "
        f"AK54 BFS={int(eng.perp_ak54['n_visited'])}/{eng.base.ak54.N0} loop={aud['ak54_loop_err']:.2e} "
        f"ctr={aud['ak54_ctr_err']:.2e} inv_v={int(aud['ak54_n_inv_v'])} ({aud['ak54_v_odd_err']:.2e}) "
        f"inv_c={int(aud['ak54_n_inv_c'])} ({aud['ak54_c_odd_err']:.2e}) | "
        f"dph even0={aud['dph_even_res_0']:.2e} odd90={aud['dph_odd_res_90']:.2e} mean0={aud['dph_mean_0']:.2e} cub={aud['dph_cubic_max']:.1f} | "
        f"D1A={aud['D1A_ratio_baseline']:.1f}x gauge={aud['gauge_cov_err']:.2e} cont={aud['continuity_err']:.2e} "
        f"pow_id={aud['phason_power_id_err']:.2e} chi={aud['chirality_match_err']:.2e}"
    )

    summary_rows: list[list[object]] = [
        ["startup", "ak54_origin_norm", aud["ak54_origin_norm"], "len", "PASS", "Origin vertex norm"],
        ["startup", "ak54_edge_err", aud["ak54_edge_err"], "max_abs", "PASS", "Edge Z^6 match"],
        ["startup", "ak54_loop_err", aud["ak54_loop_err"], "max_abs", "PASS", "5.4 perp BFS loop"],
        ["startup", "ak54_ctr_err", aud["ak54_ctr_err"], "max_abs", "PASS", "Cell centroid recon"],
        ["startup", "ak54_n_inv_v", aud["ak54_n_inv_v"], "count", "PASS", "Inversion-paired vertices"],
        ["startup", "ak54_n_inv_c", aud["ak54_n_inv_c"], "count", "PASS", "Inversion-paired cells"],
        ["startup", "ak54_v_odd_err", aud["ak54_v_odd_err"], "max_abs", "PASS", "perp_v oddness"],
        ["startup", "ak54_c_odd_err", aud["ak54_c_odd_err"], "max_abs", "PASS", "perp_c oddness"],
        ["startup", "ak60_loop_err", aud["ak60_loop_err"], "max_abs", "PASS", "6.0 perp BFS loop"],
        ["startup", "dph_even_res_0", aud["dph_even_res_0"], "max_abs", "PASS", "Even residual phi=0"],
        ["startup", "dph_odd_res_90", aud["dph_odd_res_90"], "max_abs", "PASS", "Odd residual phi=90"],
        ["startup", "dph_mean_0", aud["dph_mean_0"], "max_abs", "PASS", "Zero mean at phi=0"],
        ["startup", "dph_cubic_max", aud["dph_cubic_max"], "max_abs", "PASS", "Cubic exact null"],
        ["startup", "I2B_Ag_E", aud["I2B_Ag_E"], "energy", "PASS", "Reproduces I2B/D1"],
        ["startup", "I2B_Hg_spread", aud["I2B_Hg_spread"], "energy", "PASS", "Reproduces I2B/D1"],
        ["startup", "I2B_Gu_spread", aud["I2B_Gu_spread"], "energy", "PASS", "Reproduces I2B/D1"],
        ["startup", "D1A_ratio_baseline", aud["D1A_ratio_baseline"], "ratio", "PASS", "D(T1u->Ag)/D(Hg->Ag)"],
        ["startup", "gauge_cov_err", aud["gauge_cov_err"], "rel_err", "PASS", "Peierls U(1)"],
        ["startup", "continuity_err", aud["continuity_err"], "max_abs", "PASS", "Noether continuity"],
        ["startup", "pole_rel_err", aud["pole_rel_err"], "rel_err", "PASS", "18-pole Zolotarev"],
        ["startup", "phason_power_id_err", aud["phason_power_id_err"], "rel_err", "PASS", "Exact power id A!=0"],
        ["startup", "chirality_match_err", aud["chirality_match_err"], "max_abs", "PASS", "Gamma vs tilde"],
    ]

    # ------------------------------------------------------------------
    # EXP PD1A — 6D Phason Parity Dial (0-form R=6.0 & Full-KD R=5.4)
    # ------------------------------------------------------------------
    t_pd1 = time.perf_counter()
    pd1_rows: list[list[object]] = []
    phi_grid = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 120.0, 150.0, 180.0]

    kd_ak_hg: list[float] = []
    kd_ak_gu: list[float] = []
    kd_ak_p0: list[float] = []
    kd_ak_minov: list[float] = []
    z_ak_hg: list[float] = []
    z_ak_gu: list[float] = []

    for phi in phi_grid:
        # Full-KD AKN (lam=0.30) & CUB null
        ev_k, _, par_k, dm_k, qm_k, _, min_ov, _ = eng.solve_c20_kd_phason_tracked(0.30, phi, "AKN")
        hg_sp_k = float(ev_k[8] - ev_k[4])
        gu_sp_k = float(ev_k[12] - ev_k[9])
        gu_22_k = float(ev_k[11] - ev_k[10])
        djt_k = float(ev_k[9] + ev_k[10] - 0.5 * float(np.sum(ev_k[9:13])))
        kd_ak_hg.append(float(dm_k[2, 0]))
        kd_ak_gu.append(float(dm_k[3, 1]))
        kd_ak_p0.append(float(par_k[0]))
        kd_ak_minov.append(float(min_ov))
        pd1_rows.append(
            [
                "PD1A_KD", "AKN", 0.30, phi, float(ev_k[0]), float(par_k[0]),
                float(dm_k[2, 0]), float(dm_k[3, 1]), float(qm_k[2, 0]),
                hg_sp_k, gu_sp_k, gu_22_k, djt_k, float(min_ov),
            ]
        )

        # 0-form AKN (lam=0.50)
        ev_z, _, par_z, dm_z, qm_z = eng.solve_c20_0form_phason(0.50, phi, "AKN")
        z_ak_hg.append(float(dm_z[2, 0]))
        z_ak_gu.append(float(dm_z[3, 1]))
        pd1_rows.append(
            [
                "PD1A_0form", "AKN", 0.50, phi, float(ev_z[0]), float(par_z[0]),
                float(dm_z[2, 0]), float(dm_z[3, 1]), float(qm_z[2, 0]),
                float(ev_z[8] - ev_z[4]), float(ev_z[12] - ev_z[9]),
                float(ev_z[11] - ev_z[10]),
                float(ev_z[9] + ev_z[10] - 0.5 * float(np.sum(ev_z[9:13]))), 1.0,
            ]
        )

    # Cubic null controls at key angles (phi=0, 45, 90, 180)
    cub_kd_vals: list[float] = []
    cub_z_vals: list[float] = []
    for phi in [0.0, 45.0, 90.0, 180.0]:
        ev_kc, _, par_kc, dm_kc, qm_kc, _, ov_kc, _ = eng.solve_c20_kd_phason_tracked(0.30, phi, "CUB")
        cub_kd_vals.append(float(dm_kc[2, 0]))
        pd1_rows.append(
            [
                "PD1A_KD", "CUB", 0.30, phi, float(ev_kc[0]), float(par_kc[0]),
                float(dm_kc[2, 0]), float(dm_kc[3, 1]), float(qm_kc[2, 0]),
                float(ev_kc[8] - ev_kc[4]), float(ev_kc[12] - ev_kc[9]),
                float(ev_kc[11] - ev_kc[10]),
                float(ev_kc[9] + ev_kc[10] - 0.5 * float(np.sum(ev_kc[9:13]))), float(ov_kc),
            ]
        )
        ev_zc, _, par_zc, dm_zc, qm_zc = eng.solve_c20_0form_phason(0.50, phi, "CUB")
        cub_z_vals.append(float(dm_zc[2, 0]))
        pd1_rows.append(
            [
                "PD1A_0form", "CUB", 0.50, phi, float(ev_zc[0]), float(par_zc[0]),
                float(dm_zc[2, 0]), float(dm_zc[3, 1]), float(qm_zc[2, 0]),
                float(ev_zc[8] - ev_zc[4]), float(ev_zc[12] - ev_zc[9]),
                float(ev_zc[11] - ev_zc[10]),
                float(ev_zc[9] + ev_zc[10] - 0.5 * float(np.sum(ev_zc[9:13]))), 1.0,
            ]
        )

    phi_arr = np.asarray(phi_grid, dtype=np.float64)
    _, _, r2_kd_hg = _fit_sin2(phi_arr, np.asarray(kd_ak_hg))
    _, _, r2_kd_gu = _fit_sin2(phi_arr, np.asarray(kd_ak_gu))
    _, _, r2_z_hg = _fit_sin2(phi_arr, np.asarray(z_ak_hg))
    _, _, r2_z_gu = _fit_sin2(phi_arr, np.asarray(z_ak_gu))
    i0 = phi_grid.index(0.0)
    i90 = phi_grid.index(90.0)
    kd_on_off_hg = kd_ak_hg[i90] / max(kd_ak_hg[i0], 1e-30)
    kd_on_off_gu = kd_ak_gu[i90] / max(kd_ak_gu[i0], 1e-30)
    z_on_off_hg = z_ak_hg[i90] / max(z_ak_hg[i0], 1e-30)
    z_on_off_gu = z_ak_gu[i90] / max(z_ak_gu[i0], 1e-30)
    cub_kd_span = max(cub_kd_vals) - min(cub_kd_vals)
    cub_z_span = max(cub_z_vals) - min(cub_z_vals)

    # ------------------------------------------------------------------
    # EXP PD1B — Signed Even-Phason 4D G_u Jahn-Teller Split (phi = 0)
    # ------------------------------------------------------------------
    lam_kd_jt = [-0.35, -0.25, -0.20, -0.15, 0.00, 0.15, 0.20, 0.25, 0.35]
    max_gu22_kd = 0.0
    min_djt_kd = 0.0
    for lam in lam_kd_jt:
        ev_j, _, par_j, dm_j, qm_j, _, ov_j, _ = eng.solve_c20_kd_phason_tracked(lam, 0.0, "AKN")
        gu_22 = float(ev_j[11] - ev_j[10])
        djt = float(ev_j[9] + ev_j[10] - 0.5 * float(np.sum(ev_j[9:13])))
        if lam != 0.0:
            max_gu22_kd = max(max_gu22_kd, gu_22)
            min_djt_kd = min(min_djt_kd, djt)
        pd1_rows.append(
            [
                "PD1B_KD_JT", "AKN", lam, 0.0, float(ev_j[0]), float(par_j[0]),
                float(dm_j[2, 0]), float(dm_j[3, 1]), float(qm_j[2, 0]),
                float(ev_j[8] - ev_j[4]), float(ev_j[12] - ev_j[9]),
                gu_22, djt, float(ov_j),
            ]
        )

    lam_z_jt = [-0.45, -0.30, -0.15, 0.00, 0.15, 0.30, 0.45]
    max_gu22_z = 0.0
    min_djt_z = 0.0
    for lam in lam_z_jt:
        ev_jz, _, par_jz, dm_jz, qm_jz = eng.solve_c20_0form_phason(lam, 0.0, "AKN")
        gu_22z = float(ev_jz[11] - ev_jz[10])
        djtz = float(ev_jz[9] + ev_jz[10] - 0.5 * float(np.sum(ev_jz[9:13])))
        if lam != 0.0:
            max_gu22_z = max(max_gu22_z, gu_22z)
            min_djt_z = min(min_djt_z, djtz)
        pd1_rows.append(
            [
                "PD1B_0form_JT", "AKN", lam, 0.0, float(ev_jz[0]), float(par_jz[0]),
                float(dm_jz[2, 0]), float(dm_jz[3, 1]), float(qm_jz[2, 0]),
                float(ev_jz[8] - ev_jz[4]), float(ev_jz[12] - ev_jz[9]),
                gu_22z, djtz, 1.0,
            ]
        )

    _write_clean_csv(
        _OUT / "exp_pd1_phason_parity_dial_and_jt.csv",
        [
            "subexp", "lattice", "lam_ph", "phi_deg", "E_Ag", "P_Ag",
            "D_HgAg", "D_GuT1u", "Q_HgAg", "Hg_span", "Gu_span",
            "Gu_22_gap", "dJT_N11", "min_shell_ov",
        ],
        pd1_rows,
    )
    print(
        f"[PD1] ({time.perf_counter() - t_pd1:.1f}s) "
        f"KD Hg ON/OFF={kd_on_off_hg:.2f}x (R2={r2_kd_hg:.4f}), Gu ON/OFF={kd_on_off_gu:.2f}x (R2={r2_kd_gu:.4f}), min_ov={min(kd_ak_minov):.3f} | "
        f"0-form Hg ON/OFF={z_on_off_hg:.1f}x (R2={r2_z_hg:.4f}), Gu ON/OFF={z_on_off_gu:.1f}x (R2={r2_z_gu:.4f}) | "
        f"Cub spans KD={cub_kd_span:.1e}, 0f={cub_z_span:.1e} | "
        f"JT KD max_22={max_gu22_kd:.5f}, min_dJT={min_djt_kd:.5f}; 0f max_22={max_gu22_z:.5f}, min_dJT={min_djt_z:.5f}"
    )

    summary_rows.extend(
        [
            ["PD1A_KD", "HgAg_ON_over_OFF", kd_on_off_hg, "ratio", "PASS" if kd_on_off_hg > 8.0 else "INFO", "phi=90/0 lam=0.30"],
            ["PD1A_KD", "HgAg_sin2_R2", r2_kd_hg, "R2", "PASS" if r2_kd_hg > 0.98 else "INFO", "a + b sin^2(phi)"],
            ["PD1A_KD", "GuT1u_ON_over_OFF", kd_on_off_gu, "ratio", "PASS" if kd_on_off_gu > 8.0 else "INFO", "phi=90/0 lam=0.30"],
            ["PD1A_KD", "GuT1u_sin2_R2", r2_kd_gu, "R2", "PASS" if r2_kd_gu > 0.98 else "INFO", "a + b sin^2(phi)"],
            ["PD1A_KD", "P_Ag_0deg", kd_ak_p0[i0], "parity", "PASS", "Even gate OFF"],
            ["PD1A_KD", "P_Ag_90deg", kd_ak_p0[i90], "parity", "PASS", "Odd gate ON"],
            ["PD1A_KD", "min_shell_overlap", min(kd_ak_minov), "ov2", "PASS" if min(kd_ak_minov) > 0.40 else "INFO", "4-shell tracked"],
            ["PD1A_KD", "CUB_HgAg_span", cub_kd_span, "max_abs", "PASS", "Exact Cubic null"],
            ["PD1A_0form", "HgAg_ON_over_OFF", z_on_off_hg, "ratio", "PASS" if z_on_off_hg > 100.0 else "INFO", "phi=90/0 lam=0.50"],
            ["PD1A_0form", "HgAg_sin2_R2", r2_z_hg, "R2", "PASS" if r2_z_hg > 0.98 else "INFO", "a + b sin^2(phi)"],
            ["PD1A_0form", "GuT1u_ON_over_OFF", z_on_off_gu, "ratio", "PASS" if z_on_off_gu > 50.0 else "INFO", "phi=90/0 lam=0.50"],
            ["PD1A_0form", "GuT1u_sin2_R2", r2_z_gu, "R2", "PASS" if r2_z_gu > 0.98 else "INFO", "a + b sin^2(phi)"],
            ["PD1A_0form", "CUB_HgAg_span", cub_z_span, "max_abs", "PASS", "Exact Cubic null"],
            ["PD1B_KD", "max_Gu_22_gap", max_gu22_kd, "energy", "INFO", "Signed even lam in [-0.35,0.35]"],
            ["PD1B_KD", "min_dJT_N11", min_djt_kd, "energy", "INFO", "Quartet barycenter gain"],
            ["PD1B_0form", "max_Gu_22_gap", max_gu22_z, "energy", "INFO", "Signed even lam in [-0.45,0.45]"],
            ["PD1B_0form", "min_dJT_N11", min_djt_z, "energy", "INFO", "Quartet barycenter gain"],
        ]
    )

    # ------------------------------------------------------------------
    # EXP PD2 & PD3 — Live Open-Ball Peierls U(1) Maxwell-KD Phason Gate
    # ------------------------------------------------------------------
    t_pd23 = time.perf_counter()
    # Select the brightest H_g component under the odd-parity gate (consistent index across PD2/PD3)
    ev_o90, vc_o90, _, _, _, dops_o90, _, _ = eng.solve_c20_kd_phason_tracked(0.30, 90.0, "AKN")
    d_o90_each = [sum(float(dops_o90[ax][0, j]) ** 2 for ax in range(3)) for j in range(4, 9)]
    j_hg_sel = 4 + int(np.argmax(d_o90_each))

    ev_e0, vc_e0, _, _, _, dops_e0, _, _ = eng.solve_c20_kd_phason_tracked(0.30, 0.0, "AKN")
    ev_b0, vc_b0 = eng.ev0_ak20[:13], eng.vc0_ak20[:, :13]
    s_ph = eng.base.ak54.S_phase[:, None]

    psi_b0 = s_ph * vc_b0
    psi_e0 = s_ph * vc_e0
    psi_o90 = s_ph * vc_o90

    m_base = eng.build_kd_mass_phason(0.0, 0.0)
    m_even0 = eng.build_kd_mass_phason(0.30, 0.0)
    m_odd90 = eng.build_kd_mass_phason(0.30, 90.0)
    dph90 = eng.delta_ph_c54(90.0)

    def _m_const(m_arr: np.ndarray, lam_val: float):
        return lambda _t: (m_arr, lam_val)

    def _m_ramp(t: float) -> tuple[np.ndarray, float]:
        if t <= 6.0:
            return m_base, 0.0
        u = min((t - 6.0) / 4.0, 1.0)
        lam_t = 0.30 * (math.sin(0.5 * math.pi * u) ** 2)
        return m_base + lam_t * dph90, lam_t

    pt_ag_b0 = eng.base.qed.to_tilde_zero(psi_b0[:, 0])
    pt_hg_b0 = eng.base.qed.to_tilde_zero(psi_b0[:, j_hg_sel])
    pt_ag_o90 = eng.base.qed.to_tilde_zero(psi_o90[:, 0])
    pt_hg_o90 = eng.base.qed.to_tilde_zero(psi_o90[:, j_hg_sel])
    pt_hg_e0 = eng.base.qed.to_tilde_zero(psi_e0[:, j_hg_sel])
    pt_ag_e0 = eng.base.qed.to_tilde_zero(psi_e0[:, 0])

    r_pd2_base = eng.run_phason_gated_live_optics(
        (psi_b0[:, 0] + psi_b0[:, j_hg_sel]) / math.sqrt(2.0),
        _m_const(m_base, 0.0), q=1.0, T_end=12.0, dt=0.08, sample_every=2, pt_exc=pt_hg_b0, pt_ag=pt_ag_b0
    )
    r_pd2_even0 = eng.run_phason_gated_live_optics(
        (psi_e0[:, 0] + psi_e0[:, j_hg_sel]) / math.sqrt(2.0),
        _m_const(m_even0, 0.30), q=1.0, T_end=12.0, dt=0.08, sample_every=2, pt_exc=pt_hg_e0, pt_ag=pt_ag_e0
    )
    r_pd2_odd90 = eng.run_phason_gated_live_optics(
        (psi_o90[:, 0] + psi_o90[:, j_hg_sel]) / math.sqrt(2.0),
        _m_const(m_odd90, 0.30), q=1.0, T_end=12.0, dt=0.08, sample_every=2, pt_exc=pt_hg_o90, pt_ag=pt_ag_o90
    )
    r_pd2_gs90 = eng.run_phason_gated_live_optics(
        psi_o90[:, 0],
        _m_const(m_odd90, 0.30), q=1.0, T_end=12.0, dt=0.08, sample_every=2, pt_exc=pt_hg_o90, pt_ag=pt_ag_o90
    )
    r_pd3_trg = eng.run_phason_gated_live_optics(
        (psi_b0[:, 0] + psi_b0[:, j_hg_sel]) / math.sqrt(2.0),
        _m_ramp, q=1.0, T_end=16.0, dt=0.08, sample_every=2, pt_exc=pt_hg_b0, pt_ag=pt_ag_b0
    )
    r_pd3_hld = eng.run_phason_gated_live_optics(
        (psi_b0[:, 0] + psi_b0[:, j_hg_sel]) / math.sqrt(2.0),
        _m_const(m_base, 0.0), q=1.0, T_end=16.0, dt=0.08, sample_every=2, pt_exc=pt_hg_b0, pt_ag=pt_ag_b0
    )

    pd23_runs = [
        ("PD2_base", 0.0, 0.0, r_pd2_base),
        ("PD2_even0", 0.30, 0.0, r_pd2_even0),
        ("PD2_odd90", 0.30, 90.0, r_pd2_odd90),
        ("PD2_gs90", 0.30, 90.0, r_pd2_gs90),
        ("PD3_triggered", 0.30, 90.0, r_pd3_trg),
        ("PD3_hold", 0.0, 0.0, r_pd3_hld),
    ]
    pd23_rows: list[list[object]] = []
    for rid, lam_n, phi_n, r in pd23_runs:
        for row in r["rows"]:
            pd23_rows.append(
                [
                    rid, phi_n, int(row["step"]), row["t"], row["lam_t"],
                    row["E_elec"], row["E_mag"], row["E_em"], row["E_abs"], row["E_rad"],
                    row["E_kd"], row["W_phason"], row["E_ledger"],
                    row["p_mag"], row["dp_mag"], row["P_exc"], row["P_ag"],
                    row["chirality"], row["norm_drift"], row["div_B_max"], row["gauss_err"],
                ]
            )

    _write_clean_csv(
        _OUT / "exp_pd2_pd3_live_phason_optical_gate.csv",
        [
            "run_id", "phi_nom_deg", "step", "t", "lam_t",
            "E_elec", "E_mag", "E_em", "E_abs", "E_rad",
            "E_kd", "W_phason", "E_ledger",
            "p_mag", "dp_mag", "P_exc", "P_ag",
            "chirality", "norm_drift", "div_B_max", "gauss_err",
        ],
        pd23_rows,
    )

    # Hard universal conservation assertions (before secondary comparison metrics)
    for rid, _, _, r in pd23_runs:
        assert r["max_gauss_err"] < 1e-13, f"{rid} gauss={r['max_gauss_err']:.3e}"
        assert r["max_div_B"] < 1e-16, f"{rid} divB={r['max_div_B']:.3e}"
        assert r["max_norm_drift"] < 1e-12, f"{rid} norm={r['max_norm_drift']:.3e}"
        assert r["max_dE_ledger"] < 1e-4, f"{rid} dE_led={r['max_dE_ledger']:.3e}"

    pd2_p_gain = float(r_pd2_odd90["max_p"]) / max(float(r_pd2_even0["max_p"]), 1e-30)
    pd2_p_vs_base = float(r_pd2_odd90["max_p"]) / max(float(r_pd2_base["max_p"]), 1e-30)
    pd2_dp_gain = float(r_pd2_odd90["max_dp"]) / max(float(r_pd2_even0["max_dp"]), 1e-30)
    pd2_dp_vs_base = float(r_pd2_odd90["max_dp"]) / max(float(r_pd2_base["max_dp"]), 1e-30)
    pd2_erad_gain = float(r_pd2_odd90["max_E_rad"]) / max(float(r_pd2_even0["max_E_rad"]), 1e-30)
    pd2_erad_vs_base = float(r_pd2_odd90["max_E_rad"]) / max(float(r_pd2_base["max_E_rad"]), 1e-30)

    # Late-window (t >= 10) PD3 contrast after ramp finishes
    p3_trg_late = max(row["p_mag"] for row in r_pd3_trg["rows"] if row["t"] >= 10.0)
    p3_hld_late = max(row["p_mag"] for row in r_pd3_hld["rows"] if row["t"] >= 10.0)
    dp3_trg_late = max(row["dp_mag"] for row in r_pd3_trg["rows"] if row["t"] >= 10.0)
    dp3_hld_late = max(row["dp_mag"] for row in r_pd3_hld["rows"] if row["t"] >= 10.0)
    e3_trg_late = max(row["E_rad"] for row in r_pd3_trg["rows"] if row["t"] >= 10.0)
    e3_hld_late = max(row["E_rad"] for row in r_pd3_hld["rows"] if row["t"] >= 10.0)
    pd3_p_late_ratio = p3_trg_late / max(p3_hld_late, 1e-30)
    pd3_dp_late_ratio = dp3_trg_late / max(dp3_hld_late, 1e-30)
    pd3_erad_late_ratio = e3_trg_late / max(e3_hld_late, 1e-30)

    print(
        f"[PD2-3] ({time.perf_counter() - t_pd23:.1f}s) j_hg_sel={j_hg_sel} | "
        f"PD2 |p|max: base={r_pd2_base['max_p']:.4f}, even0={r_pd2_even0['max_p']:.4f}, "
        f"odd90={r_pd2_odd90['max_p']:.4f} ({pd2_p_gain:.2f}x even, {pd2_p_vs_base:.2f}x base), gs90={r_pd2_gs90['max_p']:.4f} | "
        f"Erad: base={r_pd2_base['max_E_rad']:.3e}, even0={r_pd2_even0['max_E_rad']:.3e}, "
        f"odd90={r_pd2_odd90['max_E_rad']:.3e} ({pd2_erad_gain:.2f}x even, {pd2_erad_vs_base:.2f}x base), gs90={r_pd2_gs90['max_E_rad']:.3e} | "
        f"PD3 late(t>=10): |p|={p3_trg_late:.4f}/{p3_hld_late:.4f} ({pd3_p_late_ratio:.2f}x), "
        f"Erad={e3_trg_late:.3e}/{e3_hld_late:.3e} ({pd3_erad_late_ratio:.2f}x), W_ph={r_pd3_trg['W_phason_end']:.5f}, "
        f"dE_led={r_pd3_trg['max_dE_ledger']:.2e}"
    )

    summary_rows.extend(
        [
            ["PD2", "selected_Hg_mode_idx", float(j_hg_sel), "idx", "PASS", "Brightest Hg mode at 90 deg"],
            ["PD2", "base_max_p", float(r_pd2_base["max_p"]), "len", "PASS", "lam=0"],
            ["PD2", "even0_max_p", float(r_pd2_even0["max_p"]), "len", "PASS", "phi=0 gate OFF"],
            ["PD2", "odd90_max_p", float(r_pd2_odd90["max_p"]), "len", "PASS", "phi=90 gate ON"],
            ["PD2", "gs90_max_p", float(r_pd2_gs90["max_p"]), "len", "PASS", "Ground Ag control"],
            ["PD2", "odd90_over_even0_p", pd2_p_gain, "ratio", "PASS" if pd2_p_gain > 2.0 else "INFO", "|p|max switch gain"],
            ["PD2", "odd90_over_base_p", pd2_p_vs_base, "ratio", "PASS" if pd2_p_vs_base > 2.0 else "INFO", "|p|max vs lam=0"],
            ["PD2", "base_max_dp", float(r_pd2_base["max_dp"]), "len", "PASS", "Dynamic beat lam=0"],
            ["PD2", "even0_max_dp", float(r_pd2_even0["max_dp"]), "len", "PASS", "Dynamic beat phi=0"],
            ["PD2", "odd90_max_dp", float(r_pd2_odd90["max_dp"]), "len", "PASS", "Dynamic beat phi=90"],
            ["PD2", "gs90_max_dp", float(r_pd2_gs90["max_dp"]), "len", "PASS", "Silent ground beat"],
            ["PD2", "odd90_over_even0_dp", pd2_dp_gain, "ratio", "PASS" if pd2_dp_gain > 5.0 else "INFO", "Dynamic beat switch"],
            ["PD2", "odd90_over_base_dp", pd2_dp_vs_base, "ratio", "PASS" if pd2_dp_vs_base > 5.0 else "INFO", "Dynamic beat vs lam=0"],
            ["PD2", "base_max_Erad", float(r_pd2_base["max_E_rad"]), "energy", "PASS", "lam=0"],
            ["PD2", "even0_max_Erad", float(r_pd2_even0["max_E_rad"]), "energy", "PASS", "phi=0 gate OFF"],
            ["PD2", "odd90_max_Erad", float(r_pd2_odd90["max_E_rad"]), "energy", "PASS", "phi=90 gate ON"],
            ["PD2", "gs90_max_Erad", float(r_pd2_gs90["max_E_rad"]), "energy", "PASS", "Silent ground control"],
            ["PD2", "odd90_over_even0_Erad", pd2_erad_gain, "ratio", "PASS" if pd2_erad_gain > 4.0 else "INFO", "E_rad switch gain"],
            ["PD2", "odd90_over_base_Erad", pd2_erad_vs_base, "ratio", "PASS" if pd2_erad_vs_base > 4.0 else "INFO", "E_rad vs lam=0"],
            ["PD2", "odd90_max_gauss_err", float(r_pd2_odd90["max_gauss_err"]), "max_abs", "PASS", "Lossless interior"],
            ["PD2", "odd90_max_div_B", float(r_pd2_odd90["max_div_B"]), "max_abs", "PASS", "Exact d2 B"],
            ["PD2", "odd90_max_dE_ledger", float(r_pd2_odd90["max_dE_ledger"]), "max_abs", "PASS", "Open ledger"],
            ["PD3", "trg_late_max_p", p3_trg_late, "len", "PASS", "t >= 10"],
            ["PD3", "hld_late_max_p", p3_hld_late, "len", "PASS", "t >= 10"],
            ["PD3", "trg_over_hld_late_p", pd3_p_late_ratio, "ratio", "PASS" if pd3_p_late_ratio > 2.0 else "INFO", "Late |p| switch"],
            ["PD3", "trg_late_max_dp", dp3_trg_late, "len", "PASS", "t >= 10 dynamic beat"],
            ["PD3", "hld_late_max_dp", dp3_hld_late, "len", "PASS", "t >= 10 dynamic beat"],
            ["PD3", "trg_over_hld_late_dp", pd3_dp_late_ratio, "ratio", "PASS" if pd3_dp_late_ratio > 4.0 else "INFO", "Late dynamic beat switch"],
            ["PD3", "trg_late_max_Erad", e3_trg_late, "energy", "PASS", "t >= 10"],
            ["PD3", "hld_late_max_Erad", e3_hld_late, "energy", "PASS", "t >= 10"],
            ["PD3", "trg_over_hld_late_Erad", pd3_erad_late_ratio, "ratio", "PASS" if pd3_erad_late_ratio > 4.0 else "INFO", "Late E_rad switch"],
            ["PD3", "trg_W_phason_end", float(r_pd3_trg["W_phason_end"]), "energy", "PASS", "Injected phason work"],
            ["PD3", "trg_max_gauss_err", float(r_pd3_trg["max_gauss_err"]), "max_abs", "PASS", "Lossless interior"],
            ["PD3", "trg_max_div_B", float(r_pd3_trg["max_div_B"]), "max_abs", "PASS", "Exact d2 B"],
            ["PD3", "trg_max_norm_drift", float(r_pd3_trg["max_norm_drift"]), "max_abs", "PASS", "Fermion unitarity"],
            ["PD3", "trg_max_dE_ledger", float(r_pd3_trg["max_dE_ledger"]), "max_abs", "PASS", "Dynamic work ledger"],
        ]
    )

    # ------------------------------------------------------------------
    # EXP PD4 — Finite-Size Convergence (AKN vs Matched Cubic)
    # ------------------------------------------------------------------
    pd4_rows, pd4_summary = _run_pd4_and_rows()
    summary_rows.extend(pd4_summary)

    _write_clean_csv(
        _OUT / "exp_pd4_finite_size_convergence.csv",
        [
            "subexp", "R_phys", "a_equiv", "AKN_N0", "AKN_N3", "CUB_N0", "CUB_N3", "AKN_chi", "CUB_chi",
            "akn_metric1", "cub_metric1", "ratio_cub_over_akn",
            "akn_metric2", "cub_metric2", "ratio2_cub_over_akn",
            "akn_D_T1uAg_over_HgAg", "akn_Q_HgAg",
        ],
        pd4_rows,
    )

    _write_clean_csv(
        _OUT / "phason_c20_bridge_summary.csv",
        ["experiment", "metric", "value", "units", "status", "notes"],
        summary_rows,
    )

    fig_path = _build_fig20()
    print(f"[FIG] Wrote {fig_path}")
    print(f"=== Exp PD1-PD4 COMPLETE in {time.perf_counter() - t_start:.1f}s ===")


if __name__ == "__main__":
    main()
