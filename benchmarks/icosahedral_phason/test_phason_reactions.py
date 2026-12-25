r"""Paper 2 Benchmark & Publication Figures: Phason-Driven Geometric Reactions (Exp Ph1-Ph4).

Strict isolation & scope notes:
- Does NOT modify any tracked repository file or any existing repository file.
- Exports 4 strictly rectangular zero-NaN CSVs and 2 crisp white-background 4-panel PNGs
  into ``outputs/icosahedral_phason/``.
- Verifies strictly zero FFT imports/calls via Python AST inspection on both new modules.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import ast
from concurrent.futures import ProcessPoolExecutor
import csv
import math
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_OUT = REPO_ROOT / "outputs" / "icosahedral_phason"
_OUT.mkdir(parents=True, exist_ok=True)

from engines.phason_reactions_engine import (  # noqa: E402
    D_HOP_EXACT,
    PHI,
    MatchedPeriodicCubicDimer,
    PeriodicAKNPhasonEngine,
    _worker_init_ph,
    _worker_run_ph,
    solve_ph1b_snapshot,
)

# Okabe-Ito publication palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_SLATE = "#334155"
C_DARK = "#0f172a"
C_GRID = "#e2e8f0"
BOX_KW = dict(boxstyle="round,pad=0.30", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.95, linewidth=0.8)


def _audit_zero_fft(paths: list[Path]) -> int:
    tokens = ("fft", "pyfftw", "fftw")
    names = frozenset(
        {
            "fft", "rfft", "ifft", "fftn", "rfftn", "fft2", "ifft2", "irfft",
            "irfftn", "irfft2", "fftfreq", "rfftfreq", "fftshift", "ifftshift",
            "hfft", "ihfft", "fftpack",
        }
    )
    hits: list[str] = []
    for p in paths:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.lower().split(".")
                    if any(tok in parts for tok in tokens) or alias.name.lower() in names:
                        hits.append(f"{p.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                parts = mod.split(".") if mod else []
                if any(tok in parts for tok in tokens):
                    hits.append(f"{p.name}:{node.lineno} from {mod}")
                for alias in node.names:
                    if alias.name.lower() in names:
                        hits.append(f"{p.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.Attribute) and node.attr.lower() in names:
                hits.append(f"{p.name}:{node.lineno} .{node.attr}")
    assert not hits, f"Forbidden FFT references found: {hits}"
    return len(paths)


def _write_clean_csv(path: Path, headers: list[str], rows: list[list[Any]]) -> None:
    for r_idx, row in enumerate(rows):
        assert len(row) == len(headers), f"{path.name} row {r_idx}: len {len(row)} != {len(headers)}"
        for c_idx, val in enumerate(row):
            if isinstance(val, (float, np.floating)):
                assert math.isfinite(float(val)), f"Non-finite in {path.name} [{r_idx},{c_idx}]: {val}"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerows(rows)


def _linear_r2(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(xs, ys, 1)
    y_hat = slope * xs + intercept
    ss_res = float(np.sum((ys - y_hat) ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    return float(slope), float(intercept), r2


def _dyn_rows(subexp: str, res: dict[str, Any]) -> list[list[Any]]:
    out: list[list[Any]] = []
    for rw in res["rows"]:
        out.append(
            [
                subexp, res["label"], res["system"], res["w_ratio"], res["area_mult"],
                res["q_charge"], 1 if res["backaction"] else 0,
                int(round(rw["step"])), rw["t"], rw["phi_ph"], rw["d_mi"], rw["d_unw"],
                rw["P_1s"], rw["P_1s_star"], rw["T_kin"], rw["V_core"], rw["E_kd"],
                rw["E_elec_ind"], rw["E_mag_ind"], rw["E_em_ind"], rw["W_phason"],
                rw["E_ledger"], rw["dE_ledger"], rw["gauss_err"], rw["div_B_max"],
                rw["norm_drift"], int(round(rw["is_pop_ckpt"])),
            ]
        )
    return out


def _render_figures(
    *,
    ph1a: list[dict[str, Any]],
    ph1b: list[dict[str, Any]],
    ph2a_akn: list[dict[str, Any]],
    ph2a_cub: list[dict[str, Any]],
    ph2b_akn: list[dict[str, Any]],
    ph2b_trs: dict[str, Any],
    ph2b_cub: list[dict[str, Any]],
    p3a_ratios: list[float],
    ph3a_res: list[dict[str, Any]],
    ph3b_res: dict[str, Any],
    ph3b_blue4: dict[str, Any],
    cub_ph3: dict[str, Any],
    ph4a: dict[str, Any],
    ph4b_list: list[dict[str, Any]],
    ph4b_q15: dict[str, Any],
    ph4c_blue: dict[str, Any],
    cub_ph4: dict[str, Any],
    qs: np.ndarray,
    exact_dx: float,
    tot_flips: int,
    max_hop_err: float,
    ph1b_dq_pp: float,
    ph1b_e_pp: float,
    ph2a_dq0_pp: float,
    ph2a_px_pp: float,
    ph2a_closure: float,
    ph2b_r2: float,
    fvi_ph_recoil: float,
    q2_slope: float,
    q2_int: float,
    q2_r2: float,
    Tp_fiss: float,
) -> None:
    dq0_a = np.array([x["dQ_0"] for x in ph2a_akn], dtype=np.float64)
    dq1_a = np.array([x["dQ_1"] for x in ph2a_akn], dtype=np.float64)
    px_a = np.array([x["p_x"] for x in ph2a_akn], dtype=np.float64)
    rw_list = [float(x["R_w"]) for x in ph2b_akn]
    rw2 = np.array([x["R_w"] ** 2 for x in ph2b_akn], dtype=np.float64)
    gb_a = np.array([x["gamma_Berry"] for x in ph2b_akn], dtype=np.float64)
    ph3a_peak = max(ph3a_res, key=lambda x: x["d_max"])
    ph3a_w200 = next(x for x in ph3a_res if abs(x["w_ratio"] - 2.00) < 1e-9)
    eem_q = np.array([rr["E_em_max"] for rr in ph4b_list], dtype=np.float64)

    # ------------------------------------------------------------------
    # Figure 14: Discrete Re-Tiling, Adiabatic Pump & 2D Berry Holonomy
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), facecolor="white")
    plt.subplots_adjust(left=0.062, right=0.932, top=0.895, bottom=0.075, wspace=0.38, hspace=0.33)
    fig.suptitle(
        "Discrete 6D→3D Phason Pumping, Charge Pump & 2D Berry Holonomy (AKN 3/2 vs. Matched Cubic, E_ext ≡ 0)",
        fontsize=12.6, fontweight="bold", color=C_DARK, y=0.96,
    )

    # (a) Exp Ph1A
    ax = axes[0, 0]
    s_a = np.array([r["s"] for r in ph1a])
    cf_a = np.array([r["cum_flips"] for r in ph1a])
    dx_a = np.array([r["dx_pump"] for r in ph1a])
    l1 = ax.step(s_a, cf_a, where="post", color=C_BLUE, lw=2.2, label="Cumulative tile flips")[0]
    ax.set_xlabel(r"Fundamental phason shift $s$ along $\Delta\mathbf{w}_x$", fontsize=10, color=C_DARK)
    ax.set_ylabel("Cumulative tile flips", fontsize=10, color=C_BLUE)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.set_ylim(-10.0, 192.0)
    ax.grid(True, color=C_GRID, lw=0.7)
    ax2 = ax.twinx()
    l2 = ax2.plot(s_a, dx_a, "-o", color=C_VERM, lw=1.9, ms=4.2, label=r"Bragg pump $\Delta x_{\mathrm{pump}}(s)$")[0]
    ax2.axhline(exact_dx, color=C_SLATE, ls="--", lw=1.0, alpha=0.8)
    ax2.set_ylabel(r"Pumping displacement $\Delta x_{\mathrm{pump}}$", fontsize=10, color=C_VERM)
    ax2.tick_params(axis="y", labelcolor=C_VERM)
    ax.set_title("(a) Exp Ph1A: Re-Tiling Cascade & Exact Pumping", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="center left", bbox_to_anchor=(0.015, 0.72), fontsize=7.6, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.text(0.025, 0.50, f"Flips: {tot_flips}\n$d_{{\\mathrm{{hop}}}}={D_HOP_EXACT:.4f}$ (err {max_hop_err:.1e})\n$-L/\\varphi^2={exact_dx:.4f}$", transform=ax.transAxes, ha="left", va="center", fontsize=7.4, bbox=BOX_KW)

    # (b) Exp Ph1B
    ax = axes[0, 1]
    s_b = np.array([r["s"] for r in ph1b])
    dq_b = np.array([r["dQ_flip"] for r in ph1b])
    e1_b = np.array([r["E_1s"] for r in ph1b])
    l1 = ax.plot(s_b, dq_b, "-o", color=C_VERM, lw=2.1, ms=5.0, label=r"AKN $\Delta Q_{\mathrm{flip}}(s)$")[0]
    l3 = ax.axhline(0.0, color=C_GREEN, ls=":", lw=1.8, label="Cubic null (0.000)")
    ax.set_xlabel(r"Discrete re-tiling coordinate $s$", fontsize=10, color=C_DARK)
    ax.set_ylabel(r"Mulliken charge bias $\Delta Q_{\mathrm{flip}}$", fontsize=10, color=C_VERM)
    ax.tick_params(axis="y", labelcolor=C_VERM)
    ax.set_ylim(-0.255, 0.020)
    ax.grid(True, color=C_GRID, lw=0.7)
    ax2 = ax.twinx()
    l2 = ax2.plot(s_b, e1_b, "--s", color=C_BLUE, lw=1.8, ms=4.5, label=r"Bonding $E_{1s}(s)$")[0]
    ax2.set_ylabel(r"Bonding level $E_{1s}(s)$", fontsize=10, color=C_BLUE)
    ax2.tick_params(axis="y", labelcolor=C_BLUE)
    ax2.set_ylim(0.9935, 1.0275)
    ax.set_title("(b) Exp Ph1B: Pure Tile-Flip Orbital Modulation", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend([l1, l2, l3], [l1.get_label(), l2.get_label(), l3.get_label()], loc="center left", bbox_to_anchor=(0.14, 0.49), fontsize=7.6, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.text(0.97, 0.94, f"$\\Delta Q$ swing: {ph1b_dq_pp:.3f}\n$E_{{1s}}$ swing: {ph1b_e_pp:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=7.6, bbox=BOX_KW)

    # (c) Exp Ph2A
    ax = axes[1, 0]
    phis = np.array([r["param"] for r in ph2a_akn]) / math.pi
    l1 = ax.plot(phis, dq0_a, "-o", color=C_BLUE, lw=2.1, ms=4.2, label=r"AKN $\Delta Q_0(\phi)$ (1s)")[0]
    l2 = ax.plot(phis, dq1_a, "--^", color=C_VERM, lw=1.8, ms=4.0, label=r"AKN $\Delta Q_1(\phi)$ (1s*)")[0]
    l3 = ax.plot(phis, [r["dQ_0"] for r in ph2a_cub], ":", color=C_GREEN, lw=2.0, label="Cubic null (0.000)")[0]
    ax.set_xlabel(r"Global 5-fold phason phase $\phi_{\mathrm{ph}} / \pi$", fontsize=10, color=C_DARK)
    ax.set_ylabel(r"Mulliken charge bias $\Delta Q$", fontsize=10, color=C_DARK)
    ax.set_ylim(-0.155, 0.245)
    ax.grid(True, color=C_GRID, lw=0.7)
    ax2 = ax.twinx()
    l4 = ax2.plot(phis, px_a, "-.", color=C_PURPLE, lw=1.8, label=r"Dipole $p_x(\phi)$")[0]
    ax2.set_ylabel(r"Induced dipole $p_x(\phi)$", fontsize=10, color=C_PURPLE)
    ax2.tick_params(axis="y", labelcolor=C_PURPLE)
    ax2.set_ylim(-0.185, 0.235)
    ax.set_title("(c) Exp Ph2A: Adiabatic Global Phason Charge Pump", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend([l1, l2, l3, l4], [x.get_label() for x in (l1, l2, l3, l4)], loc="upper center", ncol=2, fontsize=7.1, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.text(0.025, 0.04, f"$\\Delta Q_0$ pp: {ph2a_dq0_pp:.3f} | $p_x$ pp: {ph2a_px_pp:.3f}\nClosure: {ph2a_closure:.1e}", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.4, bbox=BOX_KW)

    # (d) Exp Ph2B
    ax = axes[1, 1]
    rw2_fit = np.linspace(0.0, 0.27, 100)
    slope_b, int_b, _ = _linear_r2(rw2, gb_a)
    ax.plot(rw2_fit, (slope_b * rw2_fit + int_b) * 1e5, "--", color=C_BLUE, lw=1.5, alpha=0.8, label=fr"Linear $R_w^2$ fit ($R^2={ph2b_r2:.4f}$)")
    ax.plot(rw2, gb_a * 1e5, "o", color=C_BLUE, ms=7.0, label=r"AKN ($\Phi_0=0.08$)")
    ax.plot([ph2b_trs["R_w"] ** 2], [ph2b_trs["gamma_Berry"] * 1e5], "D", color=C_AMBER, ms=7.0, label=r"AKN TRS ($\Phi_0=0$)")
    ax.plot(rw2, np.array([x["gamma_Berry"] for x in ph2b_cub]) * 1e5, ":s", color=C_GREEN, lw=1.8, ms=5.0, label="Cubic null (0.000)")
    ax.set_xlabel(r"Enclosed phason loop parameter $R_w^2$", fontsize=10, color=C_DARK)
    ax.set_ylabel(r"Berry phase $\gamma_{\mathrm{Berry}}$ ($\times 10^{-5}$ rad)", fontsize=10, color=C_DARK)
    ax.grid(True, color=C_GRID, lw=0.7)
    ax.set_title("(d) Exp Ph2B: 2D Phason-Loop Berry Holonomy", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ins = ax.inset_axes([0.11, 0.56, 0.28, 0.34])
    ths = np.linspace(0.0, 2.0 * math.pi, 120)
    for rw in rw_list:
        ins.plot(rw * np.cos(ths), rw * np.sin(ths), lw=1.3, color=C_BLUE)
    ins.set_aspect("equal")
    ins.set_xticks([-0.5, 0.0, 0.5])
    ins.set_yticks([-0.5, 0.0, 0.5])
    ins.tick_params(labelsize=6.2)
    ins.set_title(r"$(w_1, w_2)$ loops", fontsize=6.8, pad=2)
    ins.grid(True, color=C_GRID, lw=0.5)

    fig14_path = _OUT / "fig14_phason_pumping_and_berry.png"
    fig.savefig(fig14_path, dpi=220, facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 15: Phason-Fission & Live Phason-to-Photon Transduction
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), facecolor="white")
    plt.subplots_adjust(left=0.062, right=0.932, top=0.895, bottom=0.075, wspace=0.36, hspace=0.33)
    fig.suptitle(
        "Autonomous Resonant Phason-Fission & Live Phason-to-Photon Transduction (AKN 3/2 vs. Cubic, E_ext ≡ 0)",
        fontsize=12.6, fontweight="bold", color=C_DARK, y=0.96,
    )

    # (a) Exp Ph3A Action Spectrum
    ax = axes[0, 0]
    wrs = np.array(p3a_ratios)
    dms = np.array([r["d_max"] for r in ph3a_res])
    ws = np.array([r["W_phason"] for r in ph3a_res])
    ax.axvspan(0.50, 0.95, color=C_AMBER, alpha=0.13)
    ax.axhline(3.4, color=C_SLATE, ls="--", lw=1.0, alpha=0.8)
    l1 = ax.plot(wrs, dms, "-o", color=C_BLUE, lw=2.2, ms=6.0, label=r"Max sep. $d_{\max}$")[0]
    ax.set_xlabel(r"Phason frequency $\omega_{\mathrm{ph}} / \omega_0$", fontsize=10, color=C_DARK)
    ax.set_ylabel(r"Max unwrapped separation $d_{\max}$", fontsize=10, color=C_BLUE)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.set_ylim(1.9, max(8.8, float(dms.max()) + 1.1))
    ax.grid(True, color=C_GRID, lw=0.7)
    ax2 = ax.twinx()
    l2 = ax2.plot(wrs, ws, "--s", color=C_VERM, lw=1.9, ms=5.0, label=r"Phason work $W_{\mathrm{phason}}$")[0]
    ax2.set_ylabel(r"Absorbed phason work $W_{\mathrm{phason}}(T_p)$", fontsize=10, color=C_VERM)
    ax2.tick_params(axis="y", labelcolor=C_VERM)
    ax.set_title("(a) Exp Ph3A: Phason-Fission Action Spectrum", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="upper left", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.text(0.97, 0.28, f"Peak d: {ph3a_peak['w_ratio']:.2f}$\\omega_0$ ({ph3a_peak['d_max']:.2f})\nBlue 2.00$\\omega_0$: {ph3a_w200['d_max']:.2f}", transform=ax.transAxes, ha="right", va="center", fontsize=7.6, bbox=BOX_KW)

    # (b) Exp Ph3B Frequency Beats Power & Cubic Null
    ax = axes[0, 1]
    for rr, lbl, col, ls in [
        (ph3b_res, r"AKN 0.90$\omega_0$, 1$\times$ power (FISSION)", C_VERM, "-"),
        (ph3b_blue4, r"AKN 2.00$\omega_0$, 4$\times$ power (BOUND)", C_BLUE, "--"),
        (cub_ph3, r"Cubic 0.90$\omega_0$, matched (DEAD QUIET)", C_GREEN, ":"),
    ]:
        ts = np.array([rw["t"] for rw in rr["rows"]])
        ds = np.array([rw["d_unw"] for rw in rr["rows"]])
        ax.plot(ts, ds, color=col, ls=ls, lw=2.2 if col == C_VERM else 1.9, label=lbl)
    ax.axvspan(0.0, Tp_fiss, color=C_SKY, alpha=0.09, label=r"Phason pulse $[0, T_p]$")
    ax.axhline(3.4, color=C_SLATE, ls="--", lw=0.9, alpha=0.7)
    ax.set_xlabel("Time $t$", fontsize=10, color=C_DARK)
    ax.set_ylabel(r"Unwrapped dimer separation $d(t)$", fontsize=10, color=C_DARK)
    ax.set_ylim(1.9, max(8.5, float(ph3b_res["d_max"]) + 0.9))
    ax.grid(True, color=C_GRID, lw=0.7)
    ax.set_title("(b) Exp Ph3B: Frequency Beats Power & Cubic Null", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.text(0.97, 0.36, f"Recoil (1x/4x): {fvi_ph_recoil:.1f}x\nCubic $P_{{1s^*}}={cub_ph3['P_1s_star_Tp']:.1e}$", transform=ax.transAxes, ha="right", va="center", fontsize=7.6, bbox=BOX_KW)

    # (c) Exp Ph4A/B/C/D Live Phason-to-Photon Transduction + Larmor q^2 inset
    ax = axes[1, 0]
    for rr, lbl, col, ls in [
        (ph4a, r"Ph4A AKN 0.90$\omega_0$ fission ($q=1.5$)", C_VERM, "-"),
        (ph4b_q15, r"Ph4B AKN 1.00$\omega_0$ bound ($q=1.5$)", C_BLUE, "--"),
        (ph4c_blue, r"Ph4C AKN 2.00$\omega_0$ blue ($q=1.5$)", C_PURPLE, "-."),
        (cub_ph4, r"Ph4D Cubic 1.00$\omega_0$ null ($q=1.5$)", C_GREEN, ":"),
    ]:
        ts = np.array([rw["t"] for rw in rr["rows"]])
        em = np.array([rw["E_em_ind"] for rw in rr["rows"]])
        ax.plot(ts, em, color=col, ls=ls, lw=2.0, label=lbl)
    ax.set_xlabel("Time $t$", fontsize=10, color=C_DARK)
    ax.set_ylabel(r"Radiated Maxwell energy $E_{\mathrm{EM,ind}}(t)$", fontsize=10, color=C_DARK)
    ax.set_ylim(-0.001, max(0.062, float(ph4a["E_em_max"]) * 1.30))
    ax.grid(True, color=C_GRID, lw=0.7)
    ax.set_title(r"(c) Exp Ph4: Live Phason-to-Photon Light ($E_{\mathrm{ext}}\equiv 0$)", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend(loc="upper left", ncol=2, fontsize=6.6, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ins2 = ax.inset_axes([0.11, 0.39, 0.38, 0.36])
    q2 = qs * qs
    q2_line = np.linspace(0.0, 2.4, 80)
    ins2.plot(q2_line, (q2_slope * q2_line + q2_int) * 1e2, "--", color=C_BLUE, lw=1.3)
    ins2.plot(q2, eem_q * 1e2, "o", color=C_VERM, ms=5.0)
    ins2.set_xlabel(r"$q^2$", fontsize=7.0, labelpad=1)
    ins2.set_ylabel(r"$E_{\mathrm{EM}}\ (\times 10^{-2})$", fontsize=6.6, labelpad=1)
    ins2.set_title(fr"Larmor $q^2$ ($R^2={q2_r2:.4f}$)", fontsize=6.8, pad=2)
    ins2.tick_params(labelsize=6.2)
    ins2.grid(True, color=C_GRID, lw=0.5)

    # (d) Exp Ph4A Exact Phason Work = Matter + Photon Ledger
    ax = axes[1, 1]
    ts4 = np.array([rw["t"] for rw in ph4a["rows"]])
    w4 = np.array([rw["W_phason"] for rw in ph4a["rows"]])
    e0_m = ph4a["rows"][0]["T_kin"] + ph4a["rows"][0]["V_core"] + ph4a["rows"][0]["E_kd"]
    d_mat = np.array([(rw["T_kin"] + rw["V_core"] + rw["E_kd"]) - e0_m for rw in ph4a["rows"]])
    e_em4 = np.array([rw["E_em_ind"] for rw in ph4a["rows"]])
    led4 = np.array([rw["dE_ledger"] for rw in ph4a["rows"]])
    ax.plot(ts4, w4, "-", color=C_BLUE, lw=2.2, label=r"Phason work $W_{\mathrm{phason}}(t)$")
    ax.plot(ts4, d_mat + e_em4, "--", color=C_VERM, lw=2.0, label=r"$\Delta E_{\mathrm{dimer}} + E_{\mathrm{EM,ind}}$")
    ax.plot(ts4, 3.0 * e_em4, "-.", color=C_GREEN, lw=1.8, label=r"$3\times E_{\mathrm{EM,ind}}(t)$")
    ax.plot(ts4, 100.0 * led4, ":", color=C_DARK, lw=1.5, label=r"$100\times \Delta E_{\mathrm{ledger}}(t)$")
    ax.axvspan(0.0, Tp_fiss, color=C_SKY, alpha=0.09)
    ax.set_xlabel("Time $t$", fontsize=10, color=C_DARK)
    ax.set_ylabel("Energy change / work", fontsize=10, color=C_DARK)
    ax.set_ylim(-0.036, 0.305)
    ax.grid(True, color=C_GRID, lw=0.7)
    ax.set_title("(d) Exp Ph4A: Phason Work = Matter + Light Ledger", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.text(
        0.025, 0.56,
        (
            f"Conv. $E_{{\\mathrm{{EM}}}}/W$: {100*ph4a['E_em_max']/ph4a['W_phason']:.1f}%\n"
            f"max |ΔE_led|: {ph4a['max_dE_ledger']:.2e}\n"
            f"Gauss: {ph4a['max_gauss_err']:.2e} | d2B: {ph4a['max_div_B']:.2e}\n"
            f"Norm: {ph4a['max_norm_drift']:.2e}"
        ),
        transform=ax.transAxes, ha="left", va="center", fontsize=7.4, bbox=BOX_KW,
    )

    fig15_path = _OUT / "fig15_phason_fission_and_transduction.png"
    fig.savefig(fig15_path, dpi=220, facecolor="white")
    plt.close(fig)


def _replot_from_csvs() -> None:
    ph1a: list[dict[str, Any]] = []
    ph1b: list[dict[str, Any]] = []
    with (_OUT / "exp_ph1_discrete_retiling_pumping.csv").open(encoding="utf-8") as fh:
        for rw in csv.DictReader(fh):
            d = {k: float(v) if k != "subexp" else v for k, v in rw.items()}
            (ph1a if d["subexp"] == "Ph1A_cascade" else ph1b).append(d)

    ph2a_akn: list[dict[str, Any]] = []
    ph2a_cub: list[dict[str, Any]] = []
    ph2b_akn: list[dict[str, Any]] = []
    ph2b_cub: list[dict[str, Any]] = []
    ph2b_trs: dict[str, Any] = {}
    with (_OUT / "exp_ph2_adiabatic_pump_and_berry.csv").open(encoding="utf-8") as fh:
        for rw in csv.DictReader(fh):
            d = {k: float(v) if k not in ("subexp", "system") else v for k, v in rw.items()}
            sub = d["subexp"]
            if sub == "Ph2A_AKN":
                ph2a_akn.append(d)
            elif sub == "Ph2A_Cubic":
                ph2a_cub.append(d)
            elif sub == "Ph2B_AKN_bias":
                ph2b_akn.append(d)
            elif sub == "Ph2B_AKN_TRS":
                ph2b_trs = d
            elif sub == "Ph2B_Cubic_bias":
                ph2b_cub.append(d)

    by_run: dict[str, dict[str, Any]] = {}
    with (_OUT / "exp_ph3_ph4_phason_fission_and_transduction.csv").open(encoding="utf-8") as fh:
        for rw in csv.DictReader(fh):
            rid = rw["run_id"]
            if rid not in by_run:
                by_run[rid] = {
                    "label": rid,
                    "system": rw["system"],
                    "w_ratio": float(rw["w_ratio"]),
                    "rows": [],
                }
            by_run[rid]["rows"].append({
                "t": float(rw["t"]),
                "d_unw": float(rw["d_unw"]),
                "P_1s_star": float(rw["P_1s_star"]),
                "T_kin": float(rw["T_kin"]),
                "V_core": float(rw["V_core"]),
                "E_kd": float(rw["E_kd"]),
                "E_em_ind": float(rw["E_em_ind"]),
                "W_phason": float(rw["W_phason"]),
                "dE_ledger": float(rw["dE_ledger"]),
                "gauss_err": float(rw["gauss_err"]),
                "div_B_max": float(rw["div_B_max"]),
                "norm_drift": float(rw["norm_drift"]),
                "is_pop_ckpt": float(rw["is_pop_ckpt"]),
            })
    for info in by_run.values():
        rows = info["rows"]
        info["d_max"] = max(r["d_unw"] for r in rows)
        info["E_em_max"] = max(r["E_em_ind"] for r in rows)
        info["W_phason"] = rows[-1]["W_phason"]
        info["max_dE_ledger"] = max(abs(r["dE_ledger"]) for r in rows)
        info["max_gauss_err"] = max(abs(r["gauss_err"]) for r in rows)
        info["max_div_B"] = max(abs(r["div_B_max"]) for r in rows)
        info["max_norm_drift"] = max(abs(r["norm_drift"]) for r in rows)
        ck = [r for r in rows if r["is_pop_ckpt"] > 0.5]
        info["P_1s_star_Tp"] = ck[-1]["P_1s_star"] if ck else rows[-1]["P_1s_star"]

    sm: dict[tuple[str, str], float] = {}
    with (_OUT / "phason_reactions_summary.csv").open(encoding="utf-8") as fh:
        for rw in csv.DictReader(fh):
            sm[(rw["experiment"], rw["metric"])] = float(rw["value"])

    p3a_ratios = [0.35, 0.55, 0.75, 0.90, 1.00, 1.25, 1.60, 2.00]
    qs = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    ph4b_list = [by_run[f"Ph4B_Sub_q{q:.1f}"] for q in qs]
    eem_q = np.array([rr["E_em_max"] for rr in ph4b_list], dtype=np.float64)
    q2_slope, q2_int, q2_r2 = _linear_r2(qs * qs, eem_q)

    cub_ph3 = by_run["Ph3B_Cubic_Res"]
    cub_ph3["P_1s_star_Tp"] = sm[("Ph3B", "cubic_P1ss_Tp")]
    _render_figures(
        ph1a=ph1a,
        ph1b=ph1b,
        ph2a_akn=ph2a_akn,
        ph2a_cub=ph2a_cub,
        ph2b_akn=ph2b_akn,
        ph2b_trs=ph2b_trs,
        ph2b_cub=ph2b_cub,
        p3a_ratios=p3a_ratios,
        ph3a_res=[by_run[f"Ph3A_w{wr:.2f}"] for wr in p3a_ratios],
        ph3b_res=by_run["Ph3A_w0.90"],
        ph3b_blue4=by_run["Ph3B_Blue_2.00_4x"],
        cub_ph3=cub_ph3,
        ph4a=by_run["Ph4A_Res_Fission_BA"],
        ph4b_list=ph4b_list,
        ph4b_q15=by_run["Ph4B_Sub_q1.5"],
        ph4c_blue=by_run["Ph4C_Blue_q1.5"],
        cub_ph4=by_run["Ph4D_Cubic_Res_q1.5"],
        qs=qs,
        exact_dx=ph1a[-1]["exact_dx_target"],
        tot_flips=int(round(sm[("Ph1A", "tot_flips")])),
        max_hop_err=sm[("Ph1A", "max_hop_err")],
        ph1b_dq_pp=sm[("Ph1B", "dQ_flip_pp")],
        ph1b_e_pp=sm[("Ph1B", "E_1s_pp")],
        ph2a_dq0_pp=sm[("Ph2A", "akn_dQ0_pp")],
        ph2a_px_pp=sm[("Ph2A", "akn_px_pp")],
        ph2a_closure=sm[("Ph2A", "akn_closure_err")],
        ph2b_r2=sm[("Ph2B", "akn_Rw2_R2")],
        fvi_ph_recoil=sm[("Ph3B", "fvi_recoil_ratio")],
        q2_slope=q2_slope,
        q2_int=q2_int,
        q2_r2=q2_r2,
        Tp_fiss=120.0,
    )
    print(f"[REPLOT] Re-rendered fig14 and fig15 cleanly from CSVs in {_OUT}.")


def main() -> None:
    if "--replot-only" in sys.argv:
        _replot_from_csvs()
        return
    t_start = time.perf_counter()
    n_aud = _audit_zero_fft([REPO_ROOT / "engines" / "akn_peierls_ehrenfest_core.py", REPO_ROOT / "engines" / "phason_reactions_engine.py", Path(__file__).resolve()])
    print("=" * 86)
    print("Phason-Driven Geometric Reactions Suite (Exp Ph1-Ph4) — AKN 3/2 vs. Matched Cubic")
    print("=" * 86)
    print(f"[AUDIT] Zero-FFT AST check passed across {n_aud} new Python files.")

    eng = PeriodicAKNPhasonEngine(n_poles=14)
    cub = MatchedPeriodicCubicDimer(L_box=eng.L_box, n=8, n_poles=14)
    cal = eng.calib
    w0 = float(cal["w0"])
    print(
        f"[INIT] AKN built in {eng.build_s:.2f}s | L_box={eng.L_box:.6f} | d_eq={cal['d_eq']:.6f} | w0={w0:.6f} | "
        f"a_fund={eng.a_fund} (V_ph01={eng.v01_fund_unit:.5f}) | a_dyn={eng.a_dyn} mult=3 (V_ph01={eng.v01_dyn_unit:.5f}, phi0={eng.phi0_dyn:+.4f})"
    )
    print(
        f"[INIT] Cubic 8x8x8 built in {cub.build_s:.2f}s | a_cub={cub.a_cub:.6f} | d_eq={cub.calib['d_eq']:.6f} | w0={cub.calib['w0']:.6f}"
    )

    st = eng.run_startup_audits()
    print(
        f"[STARTUP] |B_perp T^T|={st['perp_orth_err']:.2e} | BFS closure={st['bfs_loop_err']:.2e} | "
        f"win_margin={st['min_window_margin']:.2e} | Thm1(-L/phi^2)={st['pump_thm1_err']:.2e} | Thm2(-b_par0)={st['pump_thm2_err']:.2e}"
    )
    print(
        f"[STARTUP] HF(phi!=phi0) FD={st['hf_fd_err']:.2e} | power_id={st['power_id_err']:.2e} | "
        f"20-step Rabi: {st['rabi_20_P_akn']:.6e} vs {st['rabi_20_P_2l']:.6e} (rel={st['rabi_20_rel_err']:.3%}) | "
        f"silent d_dev={st['silent_d_dev']:.2e}, dE/E={st['silent_rel_dE']:.2e}, E_em={st['silent_E_em_max']:.2e}"
    )

    # ------------------------------------------------------------------
    # Exp Ph1 — Discrete 6D->3D Re-Tiling Cascade & Orbital Modulation
    # ------------------------------------------------------------------
    t_ph1 = time.perf_counter()
    ph1a = eng.run_ph1a_retiling_cascade(n_steps=25)
    tot_flips = int(ph1a[-1]["cum_flips"])
    max_hop_err = max(r["max_hop_err"] for r in ph1a)
    dx_pump_end = ph1a[-1]["dx_pump"]
    exact_dx = -eng.L_box / (PHI * PHI)
    pump_err = abs(dx_pump_end - exact_dx)
    assert tot_flips == 176, f"Expected 176 flips, got {tot_flips}"
    assert max_hop_err < 1e-12 and pump_err < 1e-12

    s17 = np.linspace(0.0, 1.0, 17)
    with ProcessPoolExecutor(max_workers=6) as ex:
        ph1b = list(ex.map(solve_ph1b_snapshot, [(float(sk), eng.L_box, 2.20) for sk in s17]))
    ph1b_dq_pp = max(r["dQ_flip"] for r in ph1b) - min(r["dQ_flip"] for r in ph1b)
    ph1b_e_pp = max(r["E_1s"] for r in ph1b) - min(r["E_1s"] for r in ph1b)
    assert ph1b_dq_pp > 0.15 and ph1b_e_pp > 0.015
    print(
        f"[Ph1] ({time.perf_counter()-t_ph1:.1f}s) tot_flips={tot_flips} | max|hop-d_hop|={max_hop_err:.2e} | "
        f"dx_pump={dx_pump_end:.6f} (err={pump_err:.2e}) | Ph1B dQ_pp={ph1b_dq_pp:.4f}, E1s_pp={ph1b_e_pp:.4f}"
    )

    # ------------------------------------------------------------------
    # Exp Ph2 — Adiabatic Phason Charge Pump & 2D Berry Holonomy
    # ------------------------------------------------------------------
    t_ph2 = time.perf_counter()
    ph2a_akn = eng.run_ph2a_adiabatic_pump(n_steps=25, lam_ph=0.45)
    ph2a_cub = cub.run_ph2a_adiabatic(n_steps=25, lam_ph=0.45, g_vec=eng.g_dyn, phi0=eng.phi0_dyn)
    dq0_a = np.array([x["dQ_0"] for x in ph2a_akn])
    dq1_a = np.array([x["dQ_1"] for x in ph2a_akn])
    px_a = np.array([x["p_x"] for x in ph2a_akn])
    ph2a_dq0_pp = float(np.ptp(dq0_a))
    ph2a_px_pp = float(np.ptp(px_a))
    ph2a_closure = float(abs(dq0_a[-1] - dq0_a[0]))
    ph2a_corr = float(np.corrcoef(dq0_a, dq1_a)[0, 1])
    cub_dq0_max = float(max(abs(x["dQ_0"]) for x in ph2a_cub))
    cub_px_max = float(max(abs(x["p_x"]) for x in ph2a_cub))
    assert ph2a_dq0_pp > 0.10 and ph2a_closure < 1e-12 and ph2a_corr < -0.5
    assert cub_dq0_max < 1e-13 and cub_px_max < 1e-13

    rw_list = [0.05, 0.15, 0.30, 0.50]
    ph2b_akn = [eng.run_ph2b_berry_loop(rw, n_pts=48, phi_bias=0.08, lam_2d=0.45) for rw in rw_list]
    ph2b_trs = eng.run_ph2b_berry_loop(0.30, n_pts=48, phi_bias=0.0, lam_2d=0.45)
    ph2b_cub = [
        cub.run_ph2b_berry_loop(rw, n_pts=48, phi_bias=0.08, lam_2d=0.45, g1=eng.g1_2d, g2=eng.g2_2d, e1p=eng.e1_perp, e2p=eng.e2_perp)
        for rw in rw_list
    ]
    rw2 = np.array([x["R_w"] ** 2 for x in ph2b_akn])
    gb_a = np.array([x["gamma_Berry"] for x in ph2b_akn])
    _, _, ph2b_r2 = _linear_r2(rw2, gb_a)
    cub_gb_max = float(max(abs(x["gamma_Berry"]) for x in ph2b_cub))
    trs_gb = abs(ph2b_trs["gamma_Berry"])
    assert ph2b_r2 > 0.99, f"Ph2B R^2={ph2b_r2:.4f}"
    assert trs_gb < 1e-12 or abs(trs_gb - math.pi) < 1e-12, f"TRS Berry={trs_gb:.3e}"
    assert cub_gb_max < 1e-13, f"Cubic Berry={cub_gb_max:.3e}"
    print(
        f"[Ph2] ({time.perf_counter()-t_ph2:.1f}s) Ph2A dQ0_pp={ph2a_dq0_pp:.4f}, px_pp={ph2a_px_pp:.4f}, "
        f"corr(0,1)={ph2a_corr:+.3f}, closure={ph2a_closure:.2e}, cubic_max={cub_dq0_max:.2e}"
    )
    print(
        f"[Ph2] Ph2B AKN gamma={[round(float(x), 7) for x in gb_a]} | R^2(Rw^2)={ph2b_r2:.5f} | "
        f"TRS={trs_gb:.2e} | Cubic_max={cub_gb_max:.2e}"
    )

    # ------------------------------------------------------------------
    # Exp Ph3 & Ph4 — Parallel Pool Across 6 Workers (Longest First)
    # ------------------------------------------------------------------
    Tp_fiss, T_end_fiss = 120.0, 152.0
    Tp_sub, T_end_sub = 60.0, 66.0
    p3a_ratios = [0.35, 0.55, 0.75, 0.90, 1.00, 1.25, 1.60, 2.00]
    specs: list[dict[str, Any]] = [
        # Exp Ph4A (longest, live coupled Maxwell radiation during fission)
        dict(label="Ph4A_Res_Fission_BA", w_ratio=0.90, area_mult=0.90, Tp=Tp_fiss, T_end=T_end_fiss, dt=0.18, M_core=12.0, lam_ph=1.0, backaction=True, q_charge=1.5, record_every=4, gmres_rtol=1e-14),
        # Exp Ph4B (4 Larmor q^2 scaling runs)
        dict(label="Ph4B_Sub_q1.5", w_ratio=1.00, area_mult=0.40, Tp=Tp_sub, T_end=T_end_sub, dt=0.18, M_core=12.0, lam_ph=1.0, backaction=True, q_charge=1.5, record_every=4, gmres_rtol=1e-14),
        dict(label="Ph4B_Sub_q1.0", w_ratio=1.00, area_mult=0.40, Tp=Tp_sub, T_end=T_end_sub, dt=0.18, M_core=12.0, lam_ph=1.0, backaction=True, q_charge=1.0, record_every=4, gmres_rtol=1e-14),
        dict(label="Ph4B_Sub_q0.5", w_ratio=1.00, area_mult=0.40, Tp=Tp_sub, T_end=T_end_sub, dt=0.18, M_core=12.0, lam_ph=1.0, backaction=True, q_charge=0.5, record_every=4, gmres_rtol=1e-14),
        dict(label="Ph4B_Sub_q0.0", w_ratio=1.00, area_mult=0.40, Tp=Tp_sub, T_end=T_end_sub, dt=0.18, M_core=12.0, lam_ph=1.0, backaction=True, q_charge=0.0, record_every=4, gmres_rtol=1e-14),
        # Exp Ph4C (off-resonant blue & zero-phason controls)
        dict(label="Ph4C_Blue_q1.5", w_ratio=2.00, area_mult=0.40, Tp=Tp_sub, T_end=T_end_sub, dt=0.18, M_core=12.0, lam_ph=1.0, backaction=True, q_charge=1.5, record_every=4, gmres_rtol=1e-14),
        dict(label="Ph4C_ZeroPhason_q1.5", w_ratio=1.00, area_mult=0.00, Tp=Tp_sub, T_end=T_end_sub, dt=0.18, M_core=12.0, lam_ph=1.0, backaction=True, q_charge=1.5, record_every=4, gmres_rtol=1e-14),
        # Exp Ph3B (blue 4x-power; resonant 1x reuses Ph3A_w0.90)
        dict(label="Ph3B_Blue_2.00_4x", w_ratio=2.00, area_mult=1.80, Tp=Tp_fiss, T_end=T_end_fiss, dt=0.18, M_core=12.0, lam_ph=1.0, backaction=False, q_charge=0.0, record_every=4, gmres_rtol=1e-12),
    ]
    for wr in p3a_ratios:
        specs.append(
            dict(
                label=f"Ph3A_w{wr:.2f}", w_ratio=wr, area_mult=0.90, Tp=Tp_fiss, T_end=T_end_fiss,
                dt=0.18, M_core=12.0, lam_ph=1.0, backaction=False, q_charge=0.0, record_every=4, gmres_rtol=1e-12,
            )
        )

    print(f"\n[RUN] Executing {len(specs)} full-4608-DOF zero-E-field AKN phason trajectories across 6 workers...")
    t_pool = time.perf_counter()
    res_map: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=6, initializer=_worker_init_ph, initargs=(eng.calib,)) as ex:
        for res in ex.map(_worker_run_ph, specs):
            res_map[res["label"]] = res
            tag = "FISSION" if res["fission"] else "BOUND  "
            print(
                f"  {res['label']:22s} | {tag} | d_max={res['d_max']:.4f} | P1*(Tp)={res['P_1s_star_Tp']:.4f} | "
                f"W_ph={res['W_phason']:+.4f} Tkin={res['T_kin_max']:.4f} E_em={res['E_em_max']:.3e} | "
                f"dE={res['max_dE_ledger']:.2e} g={res['max_gauss_err']:.1e} ({res['elapsed_s']:.1f}s)",
                flush=True,
            )
    print(f"[POOL] Completed {len(specs)} AKN runs in {time.perf_counter()-t_pool:.1f}s.")

    # Matched Periodic Cubic live null controls (E_ext === 0)
    a_ph_res = 0.90 * eng.A_ph_pi(Tp_fiss, lam_ph=1.0)
    a_ph_sub = 0.40 * eng.A_ph_pi(Tp_sub, lam_ph=1.0)
    cub_ph3 = cub.run_ph3_ehrenfest(
        "Ph3B_Cubic_Res", 0.90, a_ph_res, Tp_fiss, T_end_fiss, dt=0.18, M_core=12.0, lam_ph=1.0, g_vec=eng.g_dyn, phi0=eng.phi0_dyn
    )
    cub_ph4 = cub.run_ph4_coupled_maxwell(
        "Ph4D_Cubic_Res_q1.5", 1.5, 1.00, a_ph_sub, Tp_sub, T_end_sub, dt=0.18, M_core=12.0, lam_ph=1.0, g_vec=eng.g_dyn, phi0=eng.phi0_dyn, gmres_rtol=1e-14
    )
    print(f"  {cub_ph3['label']:22s} | BOUND   | d_max={cub_ph3['d_max']:.4f} | P1*(Tp)={cub_ph3['P_1s_star_Tp']:.2e} | Tkin={cub_ph3['T_kin_max']:.2e} ({cub_ph3['elapsed_s']:.1f}s)")
    print(f"  {cub_ph4['label']:22s} | BOUND   | d_max={cub_ph4['d_max']:.4f} | E_em={cub_ph4['E_em_max']:.2e} | g={cub_ph4['max_gauss_err']:.1e} divB={cub_ph4['max_div_B']:.1e} ({cub_ph4['elapsed_s']:.1f}s)")

    # ------------------------------------------------------------------
    # Analyze & Assert Exp Ph3 & Ph4 Physics
    # ------------------------------------------------------------------
    for rr in list(res_map.values()) + [cub_ph3, cub_ph4]:
        assert rr["max_dE_ledger"] < 1e-3, f"{rr['label']} ledger err {rr['max_dE_ledger']:.3e}"
        if rr["backaction"]:
            assert rr["max_gauss_err"] < 1e-13, f"{rr['label']} gauss err {rr['max_gauss_err']:.3e}"
            assert rr["max_div_B"] < 1e-16, f"{rr['label']} divB err {rr['max_div_B']:.3e}"
            assert rr["max_norm_drift"] < 1e-12, f"{rr['label']} norm err {rr['max_norm_drift']:.3e}"

    ph3a_res = [res_map[f"Ph3A_w{wr:.2f}"] for wr in p3a_ratios]
    ph3a_peak = max(ph3a_res, key=lambda x: x["d_max"])
    assert 0.55 <= ph3a_peak["w_ratio"] <= 0.90 and ph3a_peak["fission"] and ph3a_peak["d_max"] > 5.0
    assert (not res_map["Ph3A_w2.00"]["fission"]) and res_map["Ph3A_w2.00"]["d_max"] < 2.8

    ph3b_res = res_map["Ph3A_w0.90"]
    ph3b_blue4 = res_map["Ph3B_Blue_2.00_4x"]
    fvi_ph_recoil = ph3b_res["T_kin_max"] / max(ph3b_blue4["T_kin_max"], 1e-12)
    assert ph3b_res["fission"] and ph3b_res["d_max"] > 5.0
    assert (not ph3b_blue4["fission"]) and ph3b_blue4["d_max"] < 3.1 and fvi_ph_recoil > 5.0
    assert (not cub_ph3["fission"]) and cub_ph3["P_1s_star_Tp"] < 1e-12 and cub_ph3["T_kin_max"] < 1e-8

    ph4a = res_map["Ph4A_Res_Fission_BA"]
    assert ph4a["fission"] and ph4a["d_max"] > 5.0 and ph4a["E_em_max"] > 1e-2

    qs = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    ph4b_list = [res_map[f"Ph4B_Sub_q{q:.1f}"] for q in qs]
    for rr in ph4b_list:
        assert (not rr["fission"]) and rr["d_max"] < 3.0
    assert ph4b_list[0]["E_em_max"] < 1e-26
    eem_q = np.array([rr["E_em_max"] for rr in ph4b_list], dtype=np.float64)
    q2_slope, q2_int, q2_r2 = _linear_r2(qs * qs, eem_q)
    assert q2_r2 > 0.99, f"Larmor q^2 fit R^2={q2_r2:.5f}"

    ph4c_blue = res_map["Ph4C_Blue_q1.5"]
    ph4c_zero = res_map["Ph4C_ZeroPhason_q1.5"]
    ph4b_q15 = res_map["Ph4B_Sub_q1.5"]
    trans_raw_ratio = ph4b_q15["E_em_max"] / max(ph4c_blue["E_em_max"], 1e-30)
    eff_res = ph4b_q15["E_em_max"] / max(abs(ph4b_q15["W_phason"]), 1e-30)
    eff_blue = ph4c_blue["E_em_max"] / max(abs(ph4c_blue["W_phason"]), 1e-30)
    trans_eff_ratio = eff_res / max(eff_blue, 1e-30)
    assert ph4b_q15["E_em_max"] > ph4c_blue["E_em_max"]
    assert ph4c_zero["E_em_max"] < 1e-18
    assert cub_ph4["E_em_max"] < 1e-24

    print(
        f"\n[Ph3] Peak d_max={ph3a_peak['d_max']:.4f} at w/w0={ph3a_peak['w_ratio']:.2f} | "
        f"Ph3B recoil (1x res / 4x blue)={fvi_ph_recoil:.2f}x | Cubic P1*={cub_ph3['P_1s_star_Tp']:.2e}"
    )
    print(
        f"[Ph4] Ph4A: d_max={ph4a['d_max']:.4f}, W_ph={ph4a['W_phason']:.4f}, E_em_max={ph4a['E_em_max']:.3e}, "
        f"conv={100*ph4a['E_em_max']/ph4a['W_phason']:.1f}%, dE={ph4a['max_dE_ledger']:.2e}, g={ph4a['max_gauss_err']:.2e}, divB={ph4a['max_div_B']:.2e}"
    )
    print(
        f"[Ph4] Larmor q^2 R^2={q2_r2:.5f} | Res/Blue EM raw={trans_raw_ratio:.2f}x, eff={trans_eff_ratio:.2f}x | "
        f"ZeroPh={ph4c_zero['E_em_max']:.2e} | Cubic={cub_ph4['E_em_max']:.2e}"
    )

    # ------------------------------------------------------------------
    # Export 4 Strictly Rectangular Zero-NaN CSVs
    # ------------------------------------------------------------------
    ph1_hdr = ["subexp", "step", "s", "N0", "N1", "N2", "N3", "chi", "step_flips", "cum_flips", "max_hop_err", "dx_pump", "exact_dx_target", "E_1s", "E_1s_star", "gap", "dQ_flip", "cubic_dQ_null"]
    ph1_rows: list[list[Any]] = []
    for rw in ph1a:
        ph1_rows.append(["Ph1A_cascade", int(rw["step"]), rw["s"], int(rw["N0"]), int(rw["N1"]), int(rw["N2"]), int(rw["N3"]), int(rw["chi"]), int(rw["step_flips"]), int(rw["cum_flips"]), rw["max_hop_err"], rw["dx_pump"], rw["exact_dx_target"], 0.0, 0.0, 0.0, 0.0, 0.0])
    for i, rw in enumerate(ph1b):
        ph1_rows.append(["Ph1B_orbital", i, rw["s"], int(rw["N0"]), int(rw["N1"]), int(rw["N2"]), int(rw["N3"]), int(rw["chi"]), 0, 0, 0.0, 0.0, exact_dx, rw["E_1s"], rw["E_1s_star"], rw["gap"], rw["dQ_flip"], 0.0])
    _write_clean_csv(_OUT / "exp_ph1_discrete_retiling_pumping.csv", ph1_hdr, ph1_rows)

    ph2_hdr = ["subexp", "system", "idx", "param", "phi_bias", "R_w", "E_1s", "E_1s_star", "dQ_0", "dQ_1", "p_x", "gamma_Berry", "gamma_over_Rw2", "max_eig_res"]
    ph2_rows: list[list[Any]] = []
    for rw in ph2a_akn:
        ph2_rows.append(["Ph2A_AKN", "AKN_3/2", int(rw["idx"]), rw["param"], 0.0, 0.0, rw["E_1s"], rw["E_1s_star"], rw["dQ_0"], rw["dQ_1"], rw["p_x"], 0.0, 0.0, 0.0])
    for rw in ph2a_cub:
        ph2_rows.append(["Ph2A_Cubic", "Cubic_8x8x8", int(rw["idx"]), rw["param"], 0.0, 0.0, rw["E_1s"], rw["E_1s_star"], rw["dQ_0"], rw["dQ_1"], rw["p_x"], 0.0, 0.0, 0.0])
    for i, rw in enumerate(ph2b_akn):
        ph2_rows.append(["Ph2B_AKN_bias", "AKN_3/2", i, rw["R_w"], rw["phi_bias"], rw["R_w"], 0.0, 0.0, 0.0, 0.0, 0.0, rw["gamma_Berry"], rw["gamma_over_Rw2"], rw["max_eig_res"]])
    ph2_rows.append(["Ph2B_AKN_TRS", "AKN_3/2", 0, ph2b_trs["R_w"], 0.0, ph2b_trs["R_w"], 0.0, 0.0, 0.0, 0.0, 0.0, ph2b_trs["gamma_Berry"], ph2b_trs["gamma_over_Rw2"], ph2b_trs["max_eig_res"]])
    for i, rw in enumerate(ph2b_cub):
        ph2_rows.append(["Ph2B_Cubic_bias", "Cubic_8x8x8", i, rw["R_w"], rw["phi_bias"], rw["R_w"], 0.0, 0.0, 0.0, 0.0, 0.0, rw["gamma_Berry"], rw["gamma_over_Rw2"], rw["max_eig_res"]])
    _write_clean_csv(_OUT / "exp_ph2_adiabatic_pump_and_berry.csv", ph2_hdr, ph2_rows)

    ph34_hdr = ["subexp", "run_id", "system", "w_ratio", "area_mult", "q_charge", "backaction", "step", "t", "phi_ph", "d_mi", "d_unw", "P_1s", "P_1s_star", "T_kin", "V_core", "E_kd", "E_elec_ind", "E_mag_ind", "E_em_ind", "W_phason", "E_ledger", "dE_ledger", "gauss_err", "div_B_max", "norm_drift", "is_pop_ckpt"]
    ph34_rows: list[list[Any]] = []
    for rr in ph3a_res:
        ph34_rows.extend(_dyn_rows("Ph3A_spectrum", rr))
    for rr in (ph3b_blue4, cub_ph3):
        ph34_rows.extend(_dyn_rows("Ph3B_fvi_cubic", rr))
    ph34_rows.extend(_dyn_rows("Ph4A_fission_BA", ph4a))
    for rr in ph4b_list:
        ph34_rows.extend(_dyn_rows("Ph4B_larmor_q", rr))
    for rr in (ph4c_blue, ph4c_zero):
        ph34_rows.extend(_dyn_rows("Ph4C_controls", rr))
    ph34_rows.extend(_dyn_rows("Ph4D_cubic_null", cub_ph4))
    _write_clean_csv(_OUT / "exp_ph3_ph4_phason_fission_and_transduction.csv", ph34_hdr, ph34_rows)

    sum_rows: list[list[Any]] = [
        ["startup", "L_box", eng.L_box, "len", "PASS", "Periodic AKN 3/2"],
        ["startup", "perp_orth_err", st["perp_orth_err"], "max_abs", "PASS", "max|B_perp_r @ T^T|"],
        ["startup", "bfs_loop_err", st["bfs_loop_err"], "max_abs", "PASS", "576-vertex BFS closure"],
        ["startup", "min_window_margin", st["min_window_margin"], "len", "PASS", "15-facet acceptance window"],
        ["startup", "pump_thm1_err", st["pump_thm1_err"], "max_abs", "PASS", "Shift -L_box/phi^2"],
        ["startup", "pump_thm2_err", st["pump_thm2_err"], "max_abs", "PASS", "Shift -b_par[:,0]"],
        ["startup", "hf_fd_err", st["hf_fd_err"], "rel_err", "PASS", "HF force at phi_ph != phi0"],
        ["startup", "power_id_err", st["power_id_err"], "abs", "PASS", "|sum s_c dm/dphi - <dH/dphi>|"],
        ["startup", "rabi_20_rel_err", st["rabi_20_rel_err"], "rel_err", "PASS", "20-step phason Rabi vs 2L"],
        ["startup", "silent_d_dev", st["silent_d_dev"], "len", "PASS", "Zero-phason dimer drift"],
        ["startup", "silent_rel_dE", st["silent_rel_dE"], "ratio", "PASS", "Zero-phason |dE/E|"],
        ["startup", "silent_E_em_max", st["silent_E_em_max"], "energy", "PASS", "Zero-phason EM noise"],
        ["Ph1A", "tot_flips", float(tot_flips), "count", "PASS", "Discrete tile flips across s in [0,1]"],
        ["Ph1A", "d_hop_exact", D_HOP_EXACT, "len", "PASS", "2/(phi*sqrt(1+phi^2))"],
        ["Ph1A", "max_hop_err", max_hop_err, "max_abs", "PASS", "1-to-1 flip hop deviation"],
        ["Ph1A", "dx_pump_end", dx_pump_end, "len", "PASS", "n=2 Bragg pumping displacement"],
        ["Ph1A", "dx_pump_err", pump_err, "abs", "PASS", "|dx_pump - (-L_box/phi^2)|"],
        ["Ph1B", "dQ_flip_pp", ph1b_dq_pp, "charge", "PASS", "Tile-flip Mulliken swing"],
        ["Ph1B", "E_1s_pp", ph1b_e_pp, "energy", "PASS", "Tile-flip 1s modulation"],
        ["Ph2A", "akn_dQ0_pp", ph2a_dq0_pp, "charge", "PASS", "1D global phason charge pump"],
        ["Ph2A", "akn_px_pp", ph2a_px_pp, "dipole", "PASS", "Induced dipole swing"],
        ["Ph2A", "akn_closure_err", ph2a_closure, "abs", "PASS", "|dQ0(2pi)-dQ0(0)|"],
        ["Ph2A", "akn_mirror_corr", ph2a_corr, "corr", "PASS", "corr(dQ0, dQ1)"],
        ["Ph2A", "cubic_dQ0_max", cub_dq0_max, "charge", "PASS", "Matched cubic null"],
        ["Ph2B", "akn_Rw2_R2", ph2b_r2, "R2", "PASS", "gamma_Berry vs R_w^2 (phi_bias=0.08)"],
        ["Ph2B", "akn_gamma_Rw050", float(gb_a[-1]), "rad", "PASS", "Largest 2D loop holonomy"],
        ["Ph2B", "akn_TRS_gamma", trs_gb, "rad", "PASS", "TRS-unbroken Z2 control"],
        ["Ph2B", "cubic_gamma_max", cub_gb_max, "rad", "PASS", "Matched cubic null"],
        ["Ph3A", "peak_w_ratio", ph3a_peak["w_ratio"], "ratio", "PASS", "Bond-softening phason peak"],
        ["Ph3A", "peak_d_max", ph3a_peak["d_max"], "len", "PASS", "FISSION (E_ext === 0)"],
        ["Ph3A", "w200_d_max", res_map["Ph3A_w2.00"]["d_max"], "len", "PASS", "Blue cutoff 2.00 w0 (BOUND)"],
        ["Ph3B", "res_090_d_max", ph3b_res["d_max"], "len", "PASS", "1x resonant AKN FISSION"],
        ["Ph3B", "blue_200_4x_d_max", ph3b_blue4["d_max"], "len", "PASS", "4x-power blue AKN BOUND"],
        ["Ph3B", "fvi_recoil_ratio", fvi_ph_recoil, "ratio", "PASS", "Tkin(1x res)/Tkin(4x blue)"],
        ["Ph3B", "cubic_P1ss_Tp", cub_ph3["P_1s_star_Tp"], "prob", "PASS", "Matched cubic dead quiet"],
        ["Ph3B", "cubic_Tkin_max", cub_ph3["T_kin_max"], "energy", "PASS", "Matched cubic recoil null"],
        ["Ph4A", "d_max", ph4a["d_max"], "len", "PASS", "Live phason-fission + radiation"],
        ["Ph4A", "W_phason", ph4a["W_phason"], "energy", "PASS", "Phason work injected"],
        ["Ph4A", "E_em_max", ph4a["E_em_max"], "energy", "PASS", "Radiated Maxwell EM energy"],
        ["Ph4A", "conversion_pct", 100.0 * ph4a["E_em_max"] / ph4a["W_phason"], "pct", "PASS", "E_em_max / W_phason"],
        ["Ph4A", "max_dE_ledger", ph4a["max_dE_ledger"], "energy", "PASS", "Closed work-matter-EM ledger"],
        ["Ph4A", "max_gauss_err", ph4a["max_gauss_err"], "max_abs", "PASS", "Exact Gauss law"],
        ["Ph4A", "max_div_B", ph4a["max_div_B"], "max_abs", "PASS", "Exact d2 B = 0"],
        ["Ph4A", "max_norm_drift", ph4a["max_norm_drift"], "max_abs", "PASS", "Fermion norm drift"],
        ["Ph4B", "larmor_q2_R2", q2_r2, "R2", "PASS", "E_em_max vs q^2"],
        ["Ph4B", "larmor_q2_slope", q2_slope, "energy", "PASS", "Fit slope"],
        ["Ph4B", "q0_E_em_max", ph4b_list[0]["E_em_max"], "energy", "PASS", "Zero charge null"],
        ["Ph4C", "res_over_blue_raw", trans_raw_ratio, "ratio", "PASS", "E_em(1.0w0)/E_em(2.0w0)"],
        ["Ph4C", "res_over_blue_eff", trans_eff_ratio, "ratio", "PASS", "(E_em/W)_res/(E_em/W)_blue"],
        ["Ph4C", "zero_phason_E_em", ph4c_zero["E_em_max"], "energy", "PASS", "A_ph=0 EM noise"],
        ["Ph4D", "cubic_E_em_max", cub_ph4["E_em_max"], "energy", "PASS", "Matched cubic transduction null"],
    ]
    _write_clean_csv(_OUT / "phason_reactions_summary.csv", ["experiment", "metric", "value", "units", "status", "notes"], sum_rows)

    _render_figures(
        ph1a=ph1a,
        ph1b=ph1b,
        ph2a_akn=ph2a_akn,
        ph2a_cub=ph2a_cub,
        ph2b_akn=ph2b_akn,
        ph2b_trs=ph2b_trs,
        ph2b_cub=ph2b_cub,
        p3a_ratios=p3a_ratios,
        ph3a_res=ph3a_res,
        ph3b_res=ph3b_res,
        ph3b_blue4=ph3b_blue4,
        cub_ph3=cub_ph3,
        ph4a=ph4a,
        ph4b_list=ph4b_list,
        ph4b_q15=ph4b_q15,
        ph4c_blue=ph4c_blue,
        cub_ph4=cub_ph4,
        qs=qs,
        exact_dx=exact_dx,
        tot_flips=tot_flips,
        max_hop_err=max_hop_err,
        ph1b_dq_pp=ph1b_dq_pp,
        ph1b_e_pp=ph1b_e_pp,
        ph2a_dq0_pp=ph2a_dq0_pp,
        ph2a_px_pp=ph2a_px_pp,
        ph2a_closure=ph2a_closure,
        ph2b_r2=ph2b_r2,
        fvi_ph_recoil=fvi_ph_recoil,
        q2_slope=q2_slope,
        q2_int=q2_int,
        q2_r2=q2_r2,
        Tp_fiss=Tp_fiss,
    )
    print(f"\n[DONE] Exported 4 zero-NaN CSVs + fig14 + fig15 in {_OUT} | Total runtime: {time.perf_counter()-t_start:.1f}s")


if __name__ == "__main__":
    main()
