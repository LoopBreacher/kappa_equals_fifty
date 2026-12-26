r"""Paper 3 Benchmark & Diagnostic Figures: GW Resonance, Transduction & Weyl Tidal Fission (Exp GW1-GW4).

Exports 4 strictly rectangular zero-NaN CSVs and 2 crisp white-background 4-panel PNGs
into ``outputs/curved_gr_gw/``.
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

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OUT = _REPO_ROOT / "outputs" / "curved_gr_gw"
_OUT.mkdir(parents=True, exist_ok=True)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.gw_tidal_fission_engine import (  # noqa: E402
    PeriodicAKNGWTidalEngine,
    _worker_init_gw,
    _worker_run_gw,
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


def _fit_cos2_2theta(thetas_deg: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    basis = np.cos(2.0 * np.radians(thetas_deg)) ** 2
    des = np.column_stack([basis, np.ones_like(basis)])
    coef, _, _, _ = np.linalg.lstsq(des, ys, rcond=None)
    y_hat = des @ coef
    ss_res = float(np.sum((ys - y_hat) ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    return float(coef[0]), float(coef[1]), r2


def _linear_r2(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(xs, ys, 1)
    y_hat = slope * xs + intercept
    ss_res = float(np.sum((ys - y_hat) ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    return float(slope), float(intercept), r2


def _gw12_rows(subexp: str, res: dict[str, Any], w_vib_sym: float) -> list[list[Any]]:
    out: list[list[Any]] = []
    for rw in res["rows"]:
        out.append(
            [
                subexp, res["label"], res["w_gw"] / w_vib_sym, res["h0"], res["theta_deg"],
                int(round(rw["step"])), rw["t"], rw["h_plus"], rw["h_cross"],
                rw["d_phys_mi"], rw["d_phys_unw"], rw["T_kin"], rw["V_steric"],
                rw["E_kd"], rw["W_gw"], rw["E_ledger"], rw["dE_ledger"], rw["norm_drift"],
            ]
        )
    return out


def _gw3_rows(subexp: str, res: dict[str, Any]) -> list[list[Any]]:
    out: list[list[Any]] = []
    for rw in res["rows"]:
        out.append(
            [
                subexp, res["label"], res["dimer"], res["h0"], res["theta_deg"], res["q_charge"],
                int(round(rw["step"])), rw["t"], rw["h_plus"], rw["h_cross"],
                rw["d_phys_mi"], rw["d_phys_unw"], rw["T_kin"], rw["V_steric"], rw["E_kd"],
                rw["E_elec"], rw["E_mag"], rw["E_em"], rw["W_gw"], rw["E_ledger"],
                rw["dE_ledger"], rw["gauss_err"], rw["div_B_max"], rw["norm_drift"],
            ]
        )
    return out


def _render_figures(
    *,
    w_ratios: list[float],
    gw1a_res: list[dict[str, Any]],
    thetas_deg: np.ndarray,
    gw1b_res: list[dict[str, Any]],
    cos2_W_coef: tuple[float, float, float],
    extinct_ratio: float,
    gw2b_res: dict[str, Any],
    gw2b_blue: dict[str, Any],
    gw2b_hx: dict[str, Any],
    tkin_res_over_blue: float,
    tkin_res_over_hx: float,
    flux_ratio_blue: float,
    gw3a_q15: dict[str, Any],
    gw3b_sym: dict[str, Any],
    gw3c_hx: dict[str, Any],
    gw3_qs: np.ndarray,
    gw3_eem: np.ndarray,
    larmor_fit: tuple[float, float, float],
    pol_sym_ratio: float,
    hx_ratio_gw3: float,
    Tp_gw1: float,
    Tp_gw3: float,
    d_eq_sym: float,
    roche_s: np.ndarray,
    roche_curves: dict[float, np.ndarray],
    roche_mk_list: list[float],
    mk_roche: float,
    gw4_sub: dict[str, Any],
    gw4_near: dict[str, Any],
    gw4_sup: dict[str, Any],
    T_ramp: float,
) -> None:
    # ------------------------------------------------------------------
    # Figure 16: GW Weber-Bar Resonance, Spin-2 Pattern, Dissociation & Transduction
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), facecolor="white")
    plt.subplots_adjust(left=0.062, right=0.932, top=0.895, bottom=0.075, wspace=0.36, hspace=0.33)
    fig.suptitle(
        "Gravitational-Wave Resonance, Spin-2 Antenna, Dissociation & Graviton-to-Photon Light (AKN 3/2, α_C = 0)",
        fontsize=12.3, fontweight="bold", color=C_DARK, y=0.96,
    )

    # (a) Exp GW1A Weber-Bar Resonance Spectrum
    ax = axes[0, 0]
    wrs = np.array(w_ratios, dtype=np.float64)
    w_abs = np.array([r["W_gw"] for r in gw1a_res], dtype=np.float64)
    tk_p = np.array([r["T_kin_post"] for r in gw1a_res], dtype=np.float64)
    dd_p = np.array([r["d_phys_unw_max"] - d_eq_sym for r in gw1a_res], dtype=np.float64)
    l1 = ax.plot(wrs, w_abs, "-o", color=C_BLUE, lw=2.2, ms=6.0, label=r"Absorbed GW work $W_{\mathrm{GW}}$")[0]
    l2 = ax.plot(wrs, tk_p, "--^", color=C_GREEN, lw=1.9, ms=5.5, label=r"Post-pulse recoil $T_{\mathrm{kin}}$")[0]
    ax.axvline(1.0, color=C_SLATE, ls=":", lw=1.1, alpha=0.8)
    ax.set_xlabel(r"GW frequency $\omega_{\mathrm{GW}} / \omega_{\mathrm{vib}}$", fontsize=10, color=C_DARK)
    ax.set_ylabel(r"Energy ($W_{\mathrm{GW}}$, $T_{\mathrm{kin,post}}$)", fontsize=10, color=C_BLUE)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.set_ylim(-0.002, max(0.036, float(np.max(w_abs)) * 1.24))
    ax.grid(True, color=C_GRID, lw=0.7)
    ax2 = ax.twinx()
    l3 = ax2.plot(wrs, dd_p, "-.s", color=C_VERM, lw=1.8, ms=4.8, label=r"Peak stretch $\Delta d_{\mathrm{phys},\max}$")[0]
    ax2.set_ylabel(r"Peak proper stretch $\Delta d_{\mathrm{phys},\max}$", fontsize=10, color=C_VERM)
    ax2.tick_params(axis="y", labelcolor=C_VERM)
    ax2.set_ylim(-0.02, max(0.48, float(np.max(dd_p)) * 1.24))
    ax.set_title("(a) Exp GW1A: Microscopic Weber-Bar Resonance", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend([l1, l2, l3], [x.get_label() for x in (l1, l2, l3)], loc="upper right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ipk = int(np.argmax(tk_p))
    ax.text(
        0.025, 0.72,
        f"Peak: {wrs[ipk]:.2f}$\\omega_{{\\mathrm{{vib}}}}$\n$T_{{\\mathrm{{kin}}}}$(1.0/2.0): {tk_p[ipk]/max(tk_p[-1],1e-12):.0f}x\n(2.0$\\omega_v$ ionizes e$^-$)",
        transform=ax.transAxes, ha="left", va="center", fontsize=7.2, bbox=BOX_KW,
    )

    # (b) Exp GW1B Spin-2 cos^2(2 theta) Antenna Pattern
    ax = axes[0, 1]
    w_th = np.array([r["W_gw"] for r in gw1b_res], dtype=np.float64)
    tk_th = np.array([r["T_kin_post"] for r in gw1b_res], dtype=np.float64)
    th_line = np.linspace(0.0, 90.0, 200)
    a_c, b_c, r2_w = cos2_W_coef
    ax.plot(th_line, (a_c * (np.cos(2.0 * np.radians(th_line)) ** 2) + b_c) * 1e2, "-", color=C_BLUE, lw=1.8, alpha=0.85, label=fr"$\cos^2(2\theta)$ fit ($R^2={r2_w:.5f}$)")
    ax.plot(thetas_deg, w_th * 1e2, "o", color=C_BLUE, ms=6.8, label=r"$W_{\mathrm{GW}}(\theta)$")
    ax.plot(thetas_deg, tk_th * 1e2, "^", color=C_VERM, ms=5.8, label=r"$T_{\mathrm{kin,post}}(\theta)$")
    ax.axvline(45.0, color=C_SLATE, ls="--", lw=1.0, alpha=0.75)
    ax.set_xlabel(r"GW polarization angle $\theta$ (deg)", fontsize=10, color=C_DARK)
    ax.set_ylabel(r"Absorbed / recoil energy ($\times 10^{-2}$)", fontsize=10, color=C_DARK)
    ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_ylim(-0.18, max(3.6, float(np.max(w_th)) * 122.0))
    ax.grid(True, color=C_GRID, lw=0.7)
    ax.set_title(r"(b) Exp GW1B: Spin-2 $\cos^2(2\theta)$ Antenna Pattern", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend(loc="upper center", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.text(0.50, 0.42, f"$h_+$ (0°) / $h_\\times$ (45°)\nextinction: {extinct_ratio:.0f}x", transform=ax.transAxes, ha="center", va="center", fontsize=7.6, bbox=BOX_KW)

    # (c) Exp GW2B GW-Induced Covalent Dissociation & 3-Way Lockout
    ax = axes[1, 0]
    for rr, lbl, col, ls in [
        (gw2b_res, r"Resonant $h_+$ 0.90$\omega_v$ (FISSION)", C_VERM, "-"),
        (gw2b_blue, fr"Blue $h_+$ 2.40$\omega_v$, {flux_ratio_blue:.0f}$\times$ flux (BOUND)", C_BLUE, "--"),
        (gw2b_hx, r"Resonant $h_\times$ 0.90$\omega_v$, 45° (BOUND)", C_GREEN, ":"),
    ]:
        ts = np.array([rw["t"] for rw in rr["rows"]])
        ds = np.array([rw["d_phys_unw"] for rw in rr["rows"]])
        ax.plot(ts, ds, color=col, ls=ls, lw=2.2 if col == C_VERM else 1.9, label=lbl)
    ax.axvspan(0.0, Tp_gw1, color=C_SKY, alpha=0.09, label=r"GW burst $[0, T_p]$")
    ax.axhline(3.6, color=C_SLATE, ls="--", lw=0.9, alpha=0.75)
    ax.set_xlabel("Time $t$", fontsize=10, color=C_DARK)
    ax.set_ylabel(r"Proper geodesic separation $d_{\mathrm{phys}}(t)$", fontsize=10, color=C_DARK)
    ax.set_ylim(1.8, max(13.8, float(gw2b_res["d_phys_unw_max"]) + 1.4))
    ax.grid(True, color=C_GRID, lw=0.7)
    ax.set_title("(c) Exp GW2B: GW Bond Dissociation & Spin-2 Lockout", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.text(
        0.025, 0.44,
        f"Res $d_{{\\max}}$: {gw2b_res['d_phys_unw_max']:.2f}\n$T_{{\\mathrm{{kin}}}}$(res/blue): {tkin_res_over_blue:.0f}x\n$T_{{\\mathrm{{kin}}}}$(res/$h_\\times$): {tkin_res_over_hx:.0f}x",
        transform=ax.transAxes, ha="left", va="center", fontsize=7.4, bbox=BOX_KW,
    )

    # (d) Exp GW3 Curved-Spacetime Graviton-to-Photon Transduction + Larmor q^2 inset
    ax = axes[1, 1]
    for rr, lbl, col, ls in [
        (gw3a_q15, r"Polar $h_+$ ($q=1.50$)", C_VERM, "-"),
        (gw3b_sym, r"Symmetric $h_+$ ($q=1.50$)", C_BLUE, "--"),
        (gw3c_hx, r"Polar $h_\times$ 45° ($q=1.50$)", C_GREEN, ":"),
    ]:
        ts = np.array([rw["t"] for rw in rr["rows"]])
        em = np.array([rw["E_em"] for rw in rr["rows"]]) * 1e3
        ax.plot(ts, em, color=col, ls=ls, lw=2.1 if col == C_VERM else 1.8, label=lbl)
    ax.axvspan(0.0, Tp_gw3, color=C_SKY, alpha=0.07)
    ax.set_xlabel("Time $t$", fontsize=10, color=C_DARK)
    ax.set_ylabel(r"Maxwell EM energy $E_{\mathrm{EM}}(t)$ ($\times 10^{-3}$)", fontsize=10, color=C_DARK)
    ax.set_ylim(-0.04, max(1.88, float(gw3a_q15["E_em_max"]) * 2350.0))
    ax.grid(True, color=C_GRID, lw=0.7)
    ax.set_title(r"(d) Exp GW3: Graviton-to-Photon Light ($E_{\mathrm{ext}}\equiv 0$)", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.text(
        0.025, 0.62,
        (
            f"Polar/Sym: {pol_sym_ratio:.1f}x | $h_+/h_\\times$: {hx_ratio_gw3:.0f}x\n"
            f"|ΔE_led|: {gw3a_q15['max_dE_ledger']:.1e}\n"
            f"Gauss: {gw3a_q15['max_gauss_err']:.1e} | d2B: {gw3a_q15['max_div_B']:.1e}"
        ),
        transform=ax.transAxes, ha="left", va="center", fontsize=6.9, bbox=BOX_KW,
    )
    ins = ax.inset_axes([0.55, 0.57, 0.41, 0.36])
    q2 = gw3_qs * gw3_qs
    sl_q, in_q, r2_q = larmor_fit
    q2_line = np.linspace(0.0, float(np.max(q2)) * 1.06, 80)
    ins.plot(q2_line, (sl_q * q2_line + in_q) * 1e3, "--", color=C_BLUE, lw=1.3)
    ins.plot(q2, gw3_eem * 1e3, "o", color=C_VERM, ms=4.8)
    ins.set_xlabel(r"$q^2$", fontsize=6.8, labelpad=1)
    ins.set_ylabel(r"$E_{\mathrm{EM}}\ (\times 10^{-3})$", fontsize=6.4, labelpad=1)
    ins.set_title(fr"Larmor $q^2$ ($R^2={r2_q:.4f}$)", fontsize=6.6, pad=2)
    ins.tick_params(labelsize=6.0)
    ins.grid(True, color=C_GRID, lw=0.5)

    fig.savefig(_OUT / "fig16_gw_resonance_and_transduction.png", dpi=220, facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 17: Vacuum Weyl Tidal Fission (4 -> 2 + 2) on Magic Tetrahedron
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), facecolor="white")
    plt.subplots_adjust(left=0.062, right=0.932, top=0.895, bottom=0.075, wspace=0.34, hspace=0.33)
    fig.suptitle(
        "Vacuum Ricci-Flat Weyl Tidal Fission (4 → 2 + 2) of the Magic Tetrahedron (AKN 3/2, α_C = 0, v(0) = 0)",
        fontsize=12.4, fontweight="bold", color=C_DARK, y=0.96,
    )

    # (a) Exp GW4A Static Roche Barrier Curves
    ax = axes[0, 0]
    pal = [C_DARK, C_BLUE, C_SKY, C_AMBER, C_PURPLE, C_VERM]
    for mk, col in zip(roche_mk_list, pal):
        lbl = fr"$M\kappa={mk:.2f}$" + (" (≈Roche)" if abs(mk - mk_roche) < 0.015 else "")
        ax.plot(roche_s, roche_curves[mk], "-o", color=col, lw=1.9, ms=4.0, label=lbl)
    ax.axhline(0.0, color=C_SLATE, ls="--", lw=0.9, alpha=0.8)
    ax.set_xlabel(r"Quadrupole elongation $s$ along $\hat{z}$", fontsize=10, color=C_DARK)
    ax.set_ylabel(r"Effective potential $V_{\mathrm{eff}}(s; \kappa) - V_{\mathrm{eff}}(0)$", fontsize=10, color=C_DARK)
    ax.grid(True, color=C_GRID, lw=0.7)
    ax.set_title("(a) Exp GW4A: Static Vacuum Weyl Roche Barrier", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend(loc="lower left", ncol=2, fontsize=7.0, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.text(0.03, 0.94, f"$M\\kappa_{{\\mathrm{{Roche}}}} = {mk_roche:.4f}$\n$Q_{{zz}}(0) < 10^{{-14}}$", transform=ax.transAxes, ha="left", va="top", fontsize=7.5, bbox=BOX_KW)

    # (b) Exp GW4B Live 4-Core Nuclear Spaghettification
    ax = axes[0, 1]
    for rr, lbl, col, ls in [
        (gw4_sup, r"Super-Roche $1.40\,\kappa_R$: $d_{\mathrm{pair}}$", C_VERM, "-"),
        (gw4_near, r"Near-Roche $0.95\,\kappa_R$: $d_{\mathrm{pair}}$", C_AMBER, "--"),
        (gw4_sub, r"Sub-Roche $0.55\,\kappa_R$: $d_{\mathrm{pair}}$", C_BLUE, "-."),
    ]:
        ts = np.array([rw["t"] for rw in rr["rows"]])
        dp = np.array([rw["d_pair_unw"] for rw in rr["rows"]])
        ax.plot(ts, dp, color=col, ls=ls, lw=2.1, label=lbl)
    ts_s = np.array([rw["t"] for rw in gw4_sup["rows"]])
    ax.plot(ts_s, [rw["d_01"] for rw in gw4_sup["rows"]], ":", color=C_GREEN, lw=1.8, label=r"Daughter $d_{01}(t)$ (Super)")
    ax.plot(ts_s, [rw["d_23"] for rw in gw4_sup["rows"]], ":", color=C_PURPLE, lw=1.8, label=r"Daughter $d_{23}(t)$ (Super)")
    ax.axvspan(0.0, T_ramp, color=C_SKY, alpha=0.09, label=r"Tidal ramp $[0, T_{\mathrm{ramp}}]$")
    ax.set_xlabel("Time $t$", fontsize=10, color=C_DARK)
    ax.set_ylabel("Pair / daughter bond distance", fontsize=10, color=C_DARK)
    ax.set_ylim(1.2, max(5.5, float(gw4_sup["dp_end"]) + 0.6))
    ax.grid(True, color=C_GRID, lw=0.7)
    ax.set_title("(b) Exp GW4B: Live 4 → 2 + 2 Tidal Spaghettification", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", edgecolor="#cbd5e1")

    # (c) Exp GW4B Super-Roche Closed Tidal Energy Ledger
    ax = axes[1, 0]
    e0_kd = gw4_sup["rows"][0]["E_kd"]
    e0_vc = gw4_sup["rows"][0]["V_core"]
    tk_s = np.array([rw["T_kin"] for rw in gw4_sup["rows"]])
    d_ek = np.array([rw["E_kd"] - e0_kd for rw in gw4_sup["rows"]])
    d_vc = np.array([rw["V_core"] - e0_vc for rw in gw4_sup["rows"]])
    vt_s = np.array([rw["V_tidal"] for rw in gw4_sup["rows"]])
    wt_s = np.array([rw["W_tidal"] for rw in gw4_sup["rows"]])
    dl_s = np.array([rw["dE_ledger"] for rw in gw4_sup["rows"]])
    ax.plot(ts_s, tk_s, "-", color=C_VERM, lw=2.0, label=r"$T_{\mathrm{kin}}(t)$")
    ax.plot(ts_s, d_ek + d_vc, "--", color=C_BLUE, lw=1.9, label=r"$\Delta(E_{\mathrm{KD}} + V_{\mathrm{steric}})$")
    ax.plot(ts_s, vt_s, "-.", color=C_PURPLE, lw=1.9, label=r"$V_{\mathrm{tidal}}(t)$")
    ax.plot(ts_s, wt_s, "-", color=C_GREEN, lw=2.0, label=r"Ramp work $W_{\mathrm{tidal}}(t)$")
    ax.plot(ts_s, 100.0 * dl_s, ":", color=C_DARK, lw=1.6, label=r"$100\times \Delta E_{\mathrm{ledger}}(t)$")
    ax.axvspan(0.0, T_ramp, color=C_SKY, alpha=0.09)
    ax.set_xlabel("Time $t$", fontsize=10, color=C_DARK)
    ax.set_ylabel("Energy change / work", fontsize=10, color=C_DARK)
    ax.grid(True, color=C_GRID, lw=0.7)
    ax.set_title("(c) Exp GW4B: Tidal Work-Energy Ledger (Super-Roche)", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.text(
        0.03, 0.94,
        f"max |ΔE_led|: {gw4_sup['max_dE_ledger']:.2e}\nPauli orth: {gw4_sup['max_orth_err']:.2e}\nBO fid min: {gw4_sup['fid_min']:.4f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.3, bbox=BOX_KW,
    )

    # (d) Exp GW4B Visual (x, z) Core Trajectories — Longitudinal Pull & Transverse Squeeze
    ax = axes[1, 1]
    core_cols = [C_VERM, C_VERM, C_BLUE, C_BLUE]
    for k in range(4):
        xs = np.array([rw[f"c{k}x"] for rw in gw4_sup["rows"]])
        zs = np.array([rw[f"c{k}z"] for rw in gw4_sup["rows"]])
        lbl = None
        if k == 0:
            lbl = "Upper daughter (0, 1)"
        elif k == 2:
            lbl = "Lower daughter (2, 3)"
        ax.plot(xs, zs, "-", color=core_cols[k], lw=2.0, alpha=0.85, label=lbl)
        ax.plot([xs[0]], [zs[0]], "o", color=core_cols[k], ms=6.2, markerfacecolor="white", markeredgewidth=1.8)
        ax.plot([xs[-1]], [zs[-1]], "o", color=core_cols[k], ms=7.2)
    # Connect initial and final daughter pairs
    r0, rf = gw4_sup["rows"][0], gw4_sup["rows"][-1]
    ax.plot([r0["c0x"], r0["c1x"]], [r0["c0z"], r0["c1z"]], "--", color=C_VERM, lw=1.1, alpha=0.6)
    ax.plot([r0["c2x"], r0["c3x"]], [r0["c2z"], r0["c3z"]], "--", color=C_BLUE, lw=1.1, alpha=0.6)
    ax.plot([rf["c0x"], rf["c1x"]], [rf["c0z"], rf["c1z"]], "-", color=C_VERM, lw=1.5, alpha=0.7)
    ax.plot([rf["c2x"], rf["c3x"]], [rf["c2z"], rf["c3z"]], "-", color=C_BLUE, lw=1.5, alpha=0.7)
    ax.annotate("", xy=(1.35, 2.35), xytext=(1.35, 0.90), arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=1.3))
    ax.annotate("", xy=(-1.35, -2.35), xytext=(-1.35, -0.90), arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=1.3))
    ax.text(1.42, 1.62, r"$+\hat{z}$ pull", fontsize=7.5, color=C_SLATE, va="center")
    ax.text(-1.42, -1.62, r"$-\hat{z}$ pull", fontsize=7.5, color=C_SLATE, ha="right", va="center")
    ax.set_xlabel(r"Core coordinate $x$", fontsize=10, color=C_DARK)
    ax.set_ylabel(r"Tidal axis coordinate $z$", fontsize=10, color=C_DARK)
    ax.set_xlim(-2.05, 2.05)
    ax.set_ylim(-3.55, 3.35)
    ax.grid(True, color=C_GRID, lw=0.7)
    ax.set_title("(d) Exp GW4B: (x, z) Scission Snapshot (Super-Roche)", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
    ax.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.text(
        0.97, 0.04,
        f"$d_{{\\mathrm{{pair}}}}$: {r0['d_pair_unw']:.2f} → {rf['d_pair_unw']:.2f}\n$d_{{01}}$: {rf['d_01']:.2f} | $d_{{23}}$: {rf['d_23']:.2f}\n(pair 2,3 bond ∥ ŷ)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.1, bbox=BOX_KW,
    )

    fig.savefig(_OUT / "fig17_weyl_tidal_fission.png", dpi=220, facecolor="white")
    plt.close(fig)


def _replot_from_csvs() -> None:
    sm: dict[tuple[str, str], float] = {}
    with (_OUT / "gw_tidal_fission_summary.csv").open(encoding="utf-8") as fh:
        for rw in csv.DictReader(fh):
            sm[(rw["experiment"], rw["metric"])] = float(rw["value"])

    by_gw12: dict[str, dict[str, Any]] = {}
    with (_OUT / "exp_gw1_gw2_weber_resonance_and_dissociation.csv").open(encoding="utf-8") as fh:
        for rw in csv.DictReader(fh):
            rid = rw["run_id"]
            if rid not in by_gw12:
                by_gw12[rid] = {"label": rid, "w_ratio": float(rw["w_ratio"]), "h0": float(rw["h0"]), "theta_deg": float(rw["theta_deg"]), "rows": []}
            by_gw12[rid]["rows"].append(
                {
                    "t": float(rw["t"]), "d_phys_unw": float(rw["d_phys_unw"]),
                    "T_kin": float(rw["T_kin"]), "W_gw": float(rw["W_gw"]),
                    "dE_ledger": float(rw["dE_ledger"]),
                }
            )
    Tp_gw1 = sm[("GW1", "Tp_gw1")]
    for info in by_gw12.values():
        rows = info["rows"]
        info["W_gw"] = rows[-1]["W_gw"]
        info["d_phys_unw_max"] = max(r["d_phys_unw"] for r in rows)
        info["T_kin_post"] = max(r["T_kin"] for r in rows if r["t"] >= Tp_gw1 - 1e-9)

    by_gw3: dict[str, dict[str, Any]] = {}
    with (_OUT / "exp_gw3_graviton_to_photon_transduction.csv").open(encoding="utf-8") as fh:
        for rw in csv.DictReader(fh):
            rid = rw["run_id"]
            if rid not in by_gw3:
                by_gw3[rid] = {"label": rid, "q_charge": float(rw["q_charge"]), "rows": []}
            by_gw3[rid]["rows"].append(
                {
                    "t": float(rw["t"]), "E_em": float(rw["E_em"]),
                    "dE_ledger": float(rw["dE_ledger"]), "gauss_err": float(rw["gauss_err"]),
                    "div_B_max": float(rw["div_B_max"]),
                }
            )
    for info in by_gw3.values():
        rows = info["rows"]
        info["E_em_max"] = max(r["E_em"] for r in rows)
        info["max_dE_ledger"] = max(abs(r["dE_ledger"]) for r in rows)
        info["max_gauss_err"] = max(abs(r["gauss_err"]) for r in rows)
        info["max_div_B"] = max(abs(r["div_B_max"]) for r in rows)

    roche_curves: dict[float, list[tuple[float, float]]] = {}
    by_gw4: dict[str, dict[str, Any]] = {}
    with (_OUT / "exp_gw4_weyl_tidal_tetrahedral_fission.csv").open(encoding="utf-8") as fh:
        for rw in csv.DictReader(fh):
            sub = rw["subexp"]
            if sub == "GW4A_static":
                mk = round(float(rw["M_kappa"]), 4)
                roche_curves.setdefault(mk, []).append((float(rw["s_or_t"]), float(rw["V_eff_rel"])))
            else:
                if sub not in by_gw4:
                    by_gw4[sub] = {"rows": []}
                by_gw4[sub]["rows"].append({k: float(v) for k, v in rw.items() if k != "subexp"})
    roche_mk_list = sorted(roche_curves.keys())
    roche_s = np.array([pt[0] for pt in roche_curves[roche_mk_list[0]]], dtype=np.float64)
    roche_c_arr = {mk: np.array([pt[1] for pt in roche_curves[mk]], dtype=np.float64) for mk in roche_mk_list}
    for info in by_gw4.values():
        rows = info["rows"]
        info["dp_end"] = rows[-1]["d_pair_unw"]
        info["d01_end"] = rows[-1]["d_01"]
        info["d23_end"] = rows[-1]["d_23"]
        info["max_dE_ledger"] = max(abs(r["dE_ledger"]) for r in rows)
        info["max_orth_err"] = max(abs(r["orth_err"]) for r in rows)
        info["fid_min"] = min(r["adiabatic_fidelity"] for r in rows)
        for r in rows:
            r["t"] = r["s_or_t"]

    w_ratios = [0.45, 0.75, 0.92, 1.00, 1.12, 1.50, 2.00]
    thetas_deg = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0], dtype=np.float64)
    gw1b_res = [by_gw12["GW1A_w1.00"]] + [by_gw12[f"GW1B_th{int(th):02d}"] for th in thetas_deg[1:]]
    gw3_qs = np.array([0.00, 0.50, 1.00, 1.50], dtype=np.float64)
    gw3_eem = np.array([by_gw3[f"GW3A_Polar_q{q:.2f}"]["E_em_max"] for q in gw3_qs], dtype=np.float64)

    _render_figures(
        w_ratios=w_ratios,
        gw1a_res=[by_gw12[f"GW1A_w{wr:.2f}"] for wr in w_ratios],
        thetas_deg=thetas_deg,
        gw1b_res=gw1b_res,
        cos2_W_coef=_fit_cos2_2theta(thetas_deg, np.array([r["W_gw"] for r in gw1b_res])),
        extinct_ratio=sm[("GW1B", "extinction_0_over_45")],
        gw2b_res=by_gw12["GW2A_h0.22"],
        gw2b_blue=by_gw12["GW2B_Blue_HighFlux"],
        gw2b_hx=by_gw12["GW2B_Cross_Pol"],
        tkin_res_over_blue=sm[("GW2B", "tkin_res_over_blue")],
        tkin_res_over_hx=sm[("GW2B", "tkin_res_over_hx")],
        flux_ratio_blue=sm[("GW2B", "flux_ratio_blue_over_res")],
        gw3a_q15=by_gw3["GW3A_Polar_q1.50"],
        gw3b_sym=by_gw3["GW3B_Sym_q1.50"],
        gw3c_hx=by_gw3["GW3C_Polar_hx_q1.50"],
        gw3_qs=gw3_qs,
        gw3_eem=gw3_eem,
        larmor_fit=_linear_r2(gw3_qs * gw3_qs, gw3_eem),
        pol_sym_ratio=sm[("GW3B", "polar_over_sym")],
        hx_ratio_gw3=sm[("GW3C", "hplus_over_hcross")],
        Tp_gw1=Tp_gw1,
        Tp_gw3=sm[("GW3", "Tp_gw3")],
        d_eq_sym=sm[("calib", "sym_d_eq")],
        roche_s=roche_s,
        roche_curves=roche_c_arr,
        roche_mk_list=roche_mk_list,
        mk_roche=sm[("GW4A", "M_kappa_Roche")],
        gw4_sub=by_gw4["GW4B_SubRoche"],
        gw4_near=by_gw4["GW4B_NearRoche"],
        gw4_sup=by_gw4["GW4B_SuperRoche"],
        T_ramp=8.0,
    )
    print(f"[REPLOT] Re-rendered fig16 and fig17 cleanly from CSVs in {_OUT}.")


def main() -> None:
    if "--replot-only" in sys.argv:
        _replot_from_csvs()
        return

    t_start = time.perf_counter()
    n_aud = _audit_zero_fft([_REPO_ROOT / "engines" / "gw_tidal_fission_engine.py", Path(__file__).resolve()])
    print("=" * 88)
    print("GW Resonance, Graviton-to-Photon Transduction & Weyl Tidal Fission (Exp GW1-GW4)")
    print("=" * 88)
    print(f"[AUDIT] Zero-FFT AST check passed across {n_aud} new Python files.")

    eng = PeriodicAKNGWTidalEngine(n_poles=18)
    sym = eng.calib["sym"]
    pol = eng.calib["polar"]
    print(
        f"[INIT] Built in {eng.build_s:.2f}s | L_box={eng.L_box:.6f} | pole_rel_err={eng.pole_rel_err:.2e}\n"
        f"       sym  : d_eq={sym['d_eq']:.6f} |g|={sym['grad_norm']:.2e} T_vib={sym['T_vib']:.3f} w_vib={sym['w_vib']:.5f} dip={sym['dip_e1']:+.5f}\n"
        f"       polar: d_eq={pol['d_eq']:.6f} |g|={pol['grad_norm']:.2e} T_vib={pol['T_vib']:.3f} w_vib={pol['w_vib']:.5f} dip={pol['dip_e1']:+.5f}"
    )

    st = eng.run_startup_audits()
    print(
        f"[STARTUP] patch={st['patch_err']:.2e} det={st['det_err']:.2e} | "
        f"g_cov={st['gauge_cov_err']:.2e} cont={st['continuity_err']:.2e} | "
        f"HF_FD={st['hf_curved_fd_err']:.2e} st_FD={st['steric_curved_fd_err']:.2e}"
    )
    print(
        f"[STARTUP] 20-step strong QED: dE={st['chk20_dE_ledger']:.2e} dn={st['chk20_norm_drift']:.2e} "
        f"g={st['chk20_gauss_err']:.2e} d2B={st['chk20_div_B']:.2e} | "
        f"lap_Phi={st['lap_phi_tidal']:.1e} Qzz(0)={st['Q_zz_0']:.2e} dip_ratio={st['dip_ratio']:.1f}x"
    )

    # Exp GW4A: Static Vacuum Weyl Roche Barrier Scan on Main Process
    t_r = time.perf_counter()
    roche = eng.scan_tetrahedron_roche(M_core=6.0)
    mk_roche = float(roche["M_kappa_Roche"])
    assert 0.10 < mk_roche < 0.25, f"Unexpected M_kappa_Roche={mk_roche:.4f}"
    print(
        f"[GW4A] ({time.perf_counter()-t_r:.1f}s) gap={roche['tet_gap']:.4f} | "
        f"bar(0)={roche['bar_0']:.4f} | M*kappa_Roche={mk_roche:.4f} | Qzz(0)={roche['Q_zz'][0]:.2e}"
    )

    # Build unified 30-trajectory queue (longest first for optimal load balance)
    w_vs = float(sym["w_vib"])
    T_vs = float(sym["T_vib"])
    w_vp = float(pol["w_vib"])
    T_vp = float(pol["T_vib"])
    Tp_gw1 = 6.0 * T_vs
    T_end_gw1 = 7.0 * T_vs
    Tp_gw3 = 2.0 * T_vp
    T_end_gw3 = Tp_gw3 + 8.0
    T_ramp = 8.0
    T_end_gw4 = 19.2

    w_ratios = [0.45, 0.75, 0.92, 1.00, 1.12, 1.50, 2.00]
    thetas_deg = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0], dtype=np.float64)
    h0_list = [0.04, 0.08, 0.14, 0.22, 0.30]
    gw3_qs = np.array([0.00, 0.50, 1.00, 1.50], dtype=np.float64)

    specs: list[dict[str, Any]] = []
    # GW3 (7 live curved-metric Peierls Maxwell runs, gmres_rtol = 1e-14)
    for qv in (1.50, 1.00, 0.50, 0.00):
        specs.append(dict(kind="gw", label=f"GW3A_Polar_q{qv:.2f}", dimer_key="polar", h0=0.10, w_gw=w_vp, theta_deg=0.0, Tp=Tp_gw3, T_end=T_end_gw3, dt=0.24, M_core=6.0, backaction=True, q_charge=qv, record_every=4, gmres_rtol=1e-14))
    specs.append(dict(kind="gw", label="GW3B_Sym_q1.50", dimer_key="sym", h0=0.10, w_gw=w_vp, theta_deg=0.0, Tp=Tp_gw3, T_end=T_end_gw3, dt=0.24, M_core=6.0, backaction=True, q_charge=1.50, record_every=4, gmres_rtol=1e-14))
    specs.append(dict(kind="gw", label="GW3C_Polar_hx_q1.50", dimer_key="polar", h0=0.10, w_gw=w_vp, theta_deg=45.0, Tp=Tp_gw3, T_end=T_end_gw3, dt=0.24, M_core=6.0, backaction=True, q_charge=1.50, record_every=4, gmres_rtol=1e-14))
    specs.append(dict(kind="gw", label="GW3C_Polar_ZeroGW_q1.50", dimer_key="polar", h0=0.00, w_gw=w_vp, theta_deg=0.0, Tp=Tp_gw3, T_end=T_end_gw3, dt=0.24, M_core=6.0, backaction=True, q_charge=1.50, record_every=4, gmres_rtol=1e-14))

    # GW2 (7 runs; GW2B reuses GW2A_h0.22; tightened gmres_rtol = 1e-14)
    for h0v in h0_list:
        dt_h = 0.18 if h0v >= 0.28 else (0.20 if h0v >= 0.20 else 0.24)
        specs.append(dict(kind="gw", label=f"GW2A_h{h0v:.2f}", dimer_key="sym", h0=h0v, w_gw=0.90 * w_vs, theta_deg=0.0, Tp=Tp_gw1, T_end=T_end_gw1, dt=dt_h, M_core=6.0, backaction=False, q_charge=0.0, record_every=4, gmres_rtol=1e-14))
    specs.append(dict(kind="gw", label="GW2B_Blue_HighFlux", dimer_key="sym", h0=0.33, w_gw=2.40 * w_vs, theta_deg=0.0, Tp=Tp_gw1, T_end=T_end_gw1, dt=0.20, M_core=6.0, backaction=False, q_charge=0.0, record_every=4, gmres_rtol=1e-14))
    specs.append(dict(kind="gw", label="GW2B_Cross_Pol", dimer_key="sym", h0=0.22, w_gw=0.90 * w_vs, theta_deg=45.0, Tp=Tp_gw1, T_end=T_end_gw1, dt=0.20, M_core=6.0, backaction=False, q_charge=0.0, record_every=4, gmres_rtol=1e-14))

    # GW1 (13 runs; GW1B reuses GW1A_w1.00 for theta=0)
    for wr in w_ratios:
        specs.append(dict(kind="gw", label=f"GW1A_w{wr:.2f}", dimer_key="sym", h0=0.04, w_gw=wr * w_vs, theta_deg=0.0, Tp=Tp_gw1, T_end=T_end_gw1, dt=0.24, M_core=6.0, backaction=False, q_charge=0.0, record_every=4, gmres_rtol=1e-13))
    for th in thetas_deg[1:]:
        specs.append(dict(kind="gw", label=f"GW1B_th{int(th):02d}", dimer_key="sym", h0=0.04, w_gw=w_vs, theta_deg=float(th), Tp=Tp_gw1, T_end=T_end_gw1, dt=0.24, M_core=6.0, backaction=False, q_charge=0.0, record_every=4, gmres_rtol=1e-13))

    # GW4B (3 live 4-fermion Weyl tidal trajectories)
    for lbl, mult in [("GW4B_SubRoche", 0.55), ("GW4B_NearRoche", 0.95), ("GW4B_SuperRoche", 1.40)]:
        specs.append(dict(kind="tidal", label=lbl, M_kappa_max=mult * mk_roche, psi4_0=roche["psi4_0"], T_ramp=T_ramp, T_end=T_end_gw4, dt=0.12, M_core=6.0, fidelity_every=20))

    print(f"\n[RUN] Executing {len(specs)} trajectories across 6 workers...")
    t_pool = time.perf_counter()
    res_map: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=6, initializer=_worker_init_gw, initargs=(eng.calib,)) as ex:
        for res in ex.map(_worker_run_gw, specs):
            res_map[res["label"]] = res
            if res["label"].startswith("GW4B_"):
                print(
                    f"  {res['label']:24s} | dp_end={res['dp_end']:.3f} d01={res['d01_end']:.3f} d23={res['d23_end']:.3f} | "
                    f"fid_min={res['fid_min']:.4f} dE={res['max_dE_ledger']:.2e} orth={res['max_orth_err']:.2e} ({res['elapsed_s']:.1f}s)",
                    flush=True,
                )
            else:
                tag = "FISSION" if res["fission"] else "BOUND  "
                print(
                    f"  {res['label']:24s} | {tag} | d_max={res['d_phys_unw_max']:.4f} | "
                    f"W_gw={res['W_gw']:+.5f} Tkin={res['T_kin_post']:.5f} E_em={res['E_em_max']:.3e} | "
                    f"dE={res['max_dE_ledger']:.2e} dn={res['max_norm_drift']:.1e} g={res['max_gauss_err']:.1e} ({res['elapsed_s']:.1f}s)",
                    flush=True,
                )
    print(f"[POOL] Completed {len(specs)} runs in {time.perf_counter()-t_pool:.1f}s.")

    # ------------------------------------------------------------------
    # Analyze & Assert All GW1-GW4 Physics & Conservation Laws
    # ------------------------------------------------------------------
    gw_all = [r for k, r in res_map.items() if not k.startswith("GW4B_")]
    for rr in gw_all:
        assert rr["max_norm_drift"] < 1e-12, f"{rr['label']} norm drift {rr['max_norm_drift']:.3e}"
        assert rr["max_dE_ledger"] < 1e-3, f"{rr['label']} ledger err {rr['max_dE_ledger']:.3e}"
        if rr["label"].startswith("GW1"):
            assert rr["max_dE_ledger"] < 1e-4, f"{rr['label']} GW1 ledger err {rr['max_dE_ledger']:.3e}"
        if rr["backaction"]:
            assert rr["max_gauss_err"] < 1e-13, f"{rr['label']} gauss err {rr['max_gauss_err']:.3e}"
            assert rr["max_div_B"] < 1e-16, f"{rr['label']} divB err {rr['max_div_B']:.3e}"

    # Exp GW1A & GW1B
    gw1a_res = [res_map[f"GW1A_w{wr:.2f}"] for wr in w_ratios]
    gw1a_peak = max(gw1a_res, key=lambda x: x["T_kin_post"])
    peak_wr = gw1a_peak["w_gw"] / w_vs
    assert 0.90 <= peak_wr <= 1.02, f"GW1A peak wr={peak_wr:.3f}"
    tk_r_lo = gw1a_peak["T_kin_post"] / max(res_map["GW1A_w0.45"]["T_kin_post"], 1e-12)
    tk_r_hi = gw1a_peak["T_kin_post"] / max(res_map["GW1A_w2.00"]["T_kin_post"], 1e-12)
    w_r_lo = gw1a_peak["W_gw"] / max(res_map["GW1A_w0.45"]["W_gw"], 1e-12)
    w_r_hi = gw1a_peak["W_gw"] / max(res_map["GW1A_w2.00"]["W_gw"], 1e-12)
    assert tk_r_lo > 10.0 and tk_r_hi > 10.0 and w_r_lo > 10.0 and w_r_hi > 2.0

    gw1b_res = [res_map["GW1A_w1.00"]] + [res_map[f"GW1B_th{int(th):02d}"] for th in thetas_deg[1:]]
    cos2_W_coef = _fit_cos2_2theta(thetas_deg, np.array([r["W_gw"] for r in gw1b_res]))
    cos2_T_coef = _fit_cos2_2theta(thetas_deg, np.array([r["T_kin_post"] for r in gw1b_res]))
    extinct_ratio = res_map["GW1A_w1.00"]["W_gw"] / max(res_map["GW1B_th45"]["W_gw"], 1e-12)
    assert cos2_W_coef[2] > 0.99 and cos2_T_coef[2] > 0.99 and extinct_ratio > 100.0

    # Exp GW2A & GW2B
    gw2a_res = [res_map[f"GW2A_h{h:.2f}"] for h in h0_list]
    gw2a_dmax = np.array([r["d_phys_unw_max"] for r in gw2a_res], dtype=np.float64)
    assert gw2a_dmax[0] < 2.8 and res_map["GW2A_h0.14"]["fission"] and res_map["GW2A_h0.22"]["d_phys_unw_max"] > 4.5
    h_crit = float(np.interp(3.6, gw2a_dmax[:4], np.asarray(h0_list[:4], dtype=np.float64)))
    assert 0.06 < h_crit < 0.15, f"Unexpected h_crit={h_crit:.4f}"

    gw2b_res = res_map["GW2A_h0.22"]
    gw2b_blue = res_map["GW2B_Blue_HighFlux"]
    gw2b_hx = res_map["GW2B_Cross_Pol"]
    flux_ratio_blue = (2.40 * 0.33) ** 2 / ((0.90 * 0.22) ** 2)
    tkin_res_over_blue = gw2b_res["T_kin_post"] / max(gw2b_blue["T_kin_post"], 1e-12)
    tkin_res_over_hx = gw2b_res["T_kin_post"] / max(gw2b_hx["T_kin_post"], 1e-12)
    assert (not gw2b_blue["fission"]) and gw2b_blue["d_phys_unw_max"] < 2.9
    assert (not gw2b_hx["fission"]) and gw2b_hx["d_phys_unw_max"] < 2.6
    assert tkin_res_over_blue > 20.0 and tkin_res_over_hx > 50.0

    # Exp GW3
    gw3a_list = [res_map[f"GW3A_Polar_q{q:.2f}"] for q in gw3_qs]
    gw3a_q15 = res_map["GW3A_Polar_q1.50"]
    gw3b_sym = res_map["GW3B_Sym_q1.50"]
    gw3c_hx = res_map["GW3C_Polar_hx_q1.50"]
    gw3c_zero = res_map["GW3C_Polar_ZeroGW_q1.50"]
    for rr in gw3a_list + [gw3b_sym, gw3c_hx, gw3c_zero]:
        assert (not rr["fission"]) and rr["d_phys_unw_max"] < 3.6, f"{rr['label']} dissociated: {rr['d_phys_unw_max']:.3f}"
    gw3_eem = np.array([rr["E_em_max"] for rr in gw3a_list], dtype=np.float64)
    larmor_fit = _linear_r2(gw3_qs * gw3_qs, gw3_eem)
    pol_sym_ratio = gw3a_q15["E_em_max"] / max(gw3b_sym["E_em_max"], 1e-30)
    hx_ratio_gw3 = gw3a_q15["E_em_max"] / max(gw3c_hx["E_em_max"], 1e-30)
    assert gw3a_list[0]["E_em_max"] < 1e-26
    assert gw3c_zero["E_em_max"] < 1e-22, f"ZeroGW noise={gw3c_zero['E_em_max']:.3e}"
    assert larmor_fit[2] > 0.99, f"GW3 Larmor R^2={larmor_fit[2]:.5f}"
    assert pol_sym_ratio > 3.0, f"Polar/Sym={pol_sym_ratio:.2f}"
    assert hx_ratio_gw3 > 20.0, f"Polar h+/hx={hx_ratio_gw3:.2f}"

    # Exp GW4B
    gw4_sub = res_map["GW4B_SubRoche"]
    gw4_near = res_map["GW4B_NearRoche"]
    gw4_sup = res_map["GW4B_SuperRoche"]
    for rr in (gw4_sub, gw4_near, gw4_sup):
        assert rr["max_orth_err"] < 1e-12 and rr["max_dE_ledger"] < 1e-3
    assert gw4_sub["dp_end"] < 2.5
    assert gw4_sup["dp_end"] > 4.5
    assert 1.90 <= gw4_sup["d01_end"] <= 2.45 and 1.90 <= gw4_sup["d23_end"] <= 2.45

    print(
        f"\n[GW1] Peak w={peak_wr:.2f} w_vib | Tkin(pk/0.45)={tk_r_lo:.0f}x, (pk/2.00)={tk_r_hi:.0f}x | "
        f"cos^2(2th) R^2: W={cos2_W_coef[2]:.5f}, Tkin={cos2_T_coef[2]:.5f} | 0/45 ext={extinct_ratio:.0f}x"
    )
    print(
        f"[GW2] h_crit={h_crit:.4f} | flux_ratio(blue/res)={flux_ratio_blue:.1f}x | "
        f"Tkin(res/blue)={tkin_res_over_blue:.1f}x, (res/hx)={tkin_res_over_hx:.1f}x"
    )
    print(
        f"[GW3] Larmor q^2 R^2={larmor_fit[2]:.5f} | Polar/Sym={pol_sym_ratio:.2f}x | "
        f"h+/hx={hx_ratio_gw3:.1f}x | q0={gw3a_list[0]['E_em_max']:.2e} | ZeroGW={gw3c_zero['E_em_max']:.2e}"
    )
    print(
        f"[GW4] Roche M*k={mk_roche:.4f} | Sub dp={gw4_sub['dp_end']:.3f} | Near dp={gw4_near['dp_end']:.3f} | "
        f"Super dp={gw4_sup['dp_end']:.3f} (d01={gw4_sup['d01_end']:.3f}, d23={gw4_sup['d23_end']:.3f})"
    )

    # ------------------------------------------------------------------
    # Export 4 Strictly Rectangular Zero-NaN CSVs
    # ------------------------------------------------------------------
    gw12_hdr = ["subexp", "run_id", "w_ratio", "h0", "theta_deg", "step", "t", "h_plus", "h_cross", "d_phys_mi", "d_phys_unw", "T_kin", "V_steric", "E_kd", "W_gw", "E_ledger", "dE_ledger", "norm_drift"]
    gw12_rows: list[list[Any]] = []
    for rr in gw1a_res:
        gw12_rows.extend(_gw12_rows("GW1A_spectrum", rr, w_vs))
    for rr in gw1b_res[1:]:
        gw12_rows.extend(_gw12_rows("GW1B_antenna", rr, w_vs))
    for rr in gw2a_res:
        gw12_rows.extend(_gw12_rows("GW2A_threshold", rr, w_vs))
    for rr in (gw2b_blue, gw2b_hx):
        gw12_rows.extend(_gw12_rows("GW2B_lockout", rr, w_vs))
    _write_clean_csv(_OUT / "exp_gw1_gw2_weber_resonance_and_dissociation.csv", gw12_hdr, gw12_rows)

    gw3_hdr = ["subexp", "run_id", "dimer", "h0", "theta_deg", "q_charge", "step", "t", "h_plus", "h_cross", "d_phys_mi", "d_phys_unw", "T_kin", "V_steric", "E_kd", "E_elec", "E_mag", "E_em", "W_gw", "E_ledger", "dE_ledger", "gauss_err", "div_B_max", "norm_drift"]
    gw3_rows: list[list[Any]] = []
    for rr in gw3a_list:
        gw3_rows.extend(_gw3_rows("GW3A_larmor", rr))
    gw3_rows.extend(_gw3_rows("GW3B_parity", gw3b_sym))
    gw3_rows.extend(_gw3_rows("GW3C_controls", gw3c_hx))
    gw3_rows.extend(_gw3_rows("GW3C_controls", gw3c_zero))
    _write_clean_csv(_OUT / "exp_gw3_graviton_to_photon_transduction.csv", gw3_hdr, gw3_rows)

    gw4_hdr = [
        "subexp", "M_kappa", "s_or_t", "d_pair_unw", "d_pair_mi", "d_01", "d_23", "Q_zz",
        "V_eff_rel", "T_kin", "V_core", "V_tidal", "E_kd", "W_tidal", "E_ledger", "dE_ledger",
        "orth_err", "adiabatic_fidelity", "is_fid_ckpt",
        "c0x", "c0y", "c0z", "c1x", "c1y", "c1z", "c2x", "c2y", "c2z", "c3x", "c3y", "c3z",
    ]
    gw4_rows: list[list[Any]] = []
    for mk in roche["mk_list"]:
        curve = roche["curves"][mk]
        for i, s_v in enumerate(roche["s_grid"]):
            dz = 2.20 / (2.0 * math.sqrt(2.0)) + 0.5 * float(s_v)
            gw4_rows.append(
                [
                    "GW4A_static", float(mk), float(s_v), 2.0 * dz, 2.0 * dz, 2.20, 2.20,
                    float(roche["Q_zz"][i]), float(curve[i]), 0.0, float(roche["V_steric_static"][i]),
                    -0.5 * float(mk) * float(roche["Q_zz"][i]), float(roche["E_kd_static"][i]),
                    0.0, 0.0, 0.0, 0.0, 1.0, 1,
                    -1.1, 0.0, dz, 1.1, 0.0, dz, 0.0, -1.1, -dz, 0.0, 1.1, -dz,
                ]
            )
    for rr in (gw4_sub, gw4_near, gw4_sup):
        for rw in rr["rows"]:
            gw4_rows.append(
                [
                    rr["label"], rw["M_kappa"], rw["t"], rw["d_pair_unw"], rw["d_pair_mi"],
                    rw["d_01"], rw["d_23"], rw["Q_zz"], 0.0, rw["T_kin"], rw["V_core"],
                    rw["V_tidal"], rw["E_kd"], rw["W_tidal"], rw["E_ledger"], rw["dE_ledger"],
                    rw["orth_err"], rw["adiabatic_fidelity"], int(round(rw["is_fid_ckpt"])),
                    rw["c0x"], rw["c0y"], rw["c0z"], rw["c1x"], rw["c1y"], rw["c1z"],
                    rw["c2x"], rw["c2y"], rw["c2z"], rw["c3x"], rw["c3y"], rw["c3z"],
                ]
            )
    _write_clean_csv(_OUT / "exp_gw4_weyl_tidal_tetrahedral_fission.csv", gw4_hdr, gw4_rows)

    sum_rows: list[list[Any]] = [
        ["calib", "L_box", eng.L_box, "len", "PASS", "Periodic AKN 3/2"],
        ["calib", "sym_d_eq", sym["d_eq"], "len", "PASS", "BFGS relaxed symmetric dimer"],
        ["calib", "sym_grad_norm", sym["grad_norm"], "force", "PASS", "BFGS residual"],
        ["calib", "sym_w_vib", sym["w_vib"], "rad/t", "PASS", "Live free-breathing M=6"],
        ["calib", "sym_dip_e1", sym["dip_e1"], "dipole", "PASS", "Residual mesh asymmetry"],
        ["calib", "polar_d_eq", pol["d_eq"], "len", "PASS", "BFGS relaxed polar dimer"],
        ["calib", "polar_grad_norm", pol["grad_norm"], "force", "PASS", "BFGS residual"],
        ["calib", "polar_w_vib", pol["w_vib"], "rad/t", "PASS", "Live free-breathing M=6"],
        ["calib", "polar_dip_e1", pol["dip_e1"], "dipole", "PASS", "Heteronuclear permanent dipole"],
        ["startup", "pole_rel_err", st["pole_rel_err"], "rel_err", "PASS", "18-pole strained Zolotarev"],
        ["startup", "patch_err", st["patch_err"], "max_abs", "PASS", "Riemannian patch test (0.15,-0.08)"],
        ["startup", "det_err", st["det_err"], "abs", "PASS", "|det(g)-1|"],
        ["startup", "gauge_cov_err", st["gauge_cov_err"], "rel_err", "PASS", "Curved Peierls gauge covariance"],
        ["startup", "continuity_err", st["continuity_err"], "max_abs", "PASS", "Curved Noether continuity"],
        ["startup", "hf_curved_fd_err", st["hf_curved_fd_err"], "rel_err", "PASS", "Curved HF force vs FD"],
        ["startup", "steric_curved_fd_err", st["steric_curved_fd_err"], "rel_err", "PASS", "Curved steric force vs FD"],
        ["startup", "chk20_dE_ledger", st["chk20_dE_ledger"], "energy", "PASS", "20-step strong h0=0.25 QED"],
        ["startup", "chk20_norm_drift", st["chk20_norm_drift"], "max_abs", "PASS", "20-step strong h0=0.25 QED"],
        ["startup", "chk20_gauss_err", st["chk20_gauss_err"], "max_abs", "PASS", "20-step strong h0=0.25 QED"],
        ["startup", "chk20_div_B", st["chk20_div_B"], "max_abs", "PASS", "20-step strong h0=0.25 QED"],
        ["startup", "lap_phi_tidal", st["lap_phi_tidal"], "abs", "PASS", "Ricci-flat Weyl Laplacian"],
        ["startup", "Q_zz_0", st["Q_zz_0"], "len^2", "PASS", "Regular tetrahedron quadrupole"],
        ["startup", "dip_ratio_polar_sym", st["dip_ratio"], "ratio", "PASS", "|dip_polar / dip_sym|"],
        ["GW1", "Tp_gw1", Tp_gw1, "time", "PASS", "6 breathing cycles"],
        ["GW1A", "peak_w_ratio", peak_wr, "ratio", "PASS", "Weber-bar resonance peak"],
        ["GW1A", "peak_W_gw", gw1a_peak["W_gw"], "energy", "PASS", "Peak absorbed GW work"],
        ["GW1A", "peak_T_kin_post", gw1a_peak["T_kin_post"], "energy", "PASS", "Peak post-pulse recoil"],
        ["GW1A", "tkin_pk_over_045", tk_r_lo, "ratio", "PASS", "Resonance vs red wing"],
        ["GW1A", "tkin_pk_over_200", tk_r_hi, "ratio", "PASS", "Resonance vs blue wing"],
        ["GW1A", "W_pk_over_045", w_r_lo, "ratio", "PASS", "Work vs red wing"],
        ["GW1A", "W_pk_over_200", w_r_hi, "ratio", "PASS", "Work vs blue wing (e- ionization)"],
        ["GW1B", "cos2_2theta_R2_W", cos2_W_coef[2], "R2", "PASS", "W_gw vs cos^2(2 theta)"],
        ["GW1B", "cos2_2theta_R2_Tkin", cos2_T_coef[2], "R2", "PASS", "T_kin_post vs cos^2(2 theta)"],
        ["GW1B", "extinction_0_over_45", extinct_ratio, "ratio", "PASS", "h+ (0 deg) / hx (45 deg)"],
        ["GW2A", "h_crit", h_crit, "strain", "PASS", "Interp threshold at d_phys=3.6"],
        ["GW2A", "h030_dephase_d_max", res_map["GW2A_h0.30"]["d_phys_unw_max"], "len", "PASS", "Over-driven Morse anharmonic dephasing at 0.90 w_vib"],
        ["GW2B", "res_d_phys_max", gw2b_res["d_phys_unw_max"], "len", "PASS", "Resonant h+ FISSION"],
        ["GW2B", "blue_d_phys_max", gw2b_blue["d_phys_unw_max"], "len", "PASS", "High-flux blue BOUND"],
        ["GW2B", "hx_d_phys_max", gw2b_hx["d_phys_unw_max"], "len", "PASS", "Cross-polarized h_x BOUND"],
        ["GW2B", "flux_ratio_blue_over_res", flux_ratio_blue, "ratio", "PASS", "(w_b h_b / w_r h_r)^2"],
        ["GW2B", "tkin_res_over_blue", tkin_res_over_blue, "ratio", "PASS", "Recoil res / blue"],
        ["GW2B", "tkin_res_over_hx", tkin_res_over_hx, "ratio", "PASS", "Recoil res / h_x"],
        ["GW3", "Tp_gw3", Tp_gw3, "time", "PASS", "2 polar breathing cycles"],
        ["GW3A", "larmor_q2_R2", larmor_fit[2], "R2", "PASS", "E_em_max vs q^2"],
        ["GW3A", "q0_E_em_max", gw3a_list[0]["E_em_max"], "energy", "PASS", "Zero charge null"],
        ["GW3A", "q15_E_em_max", gw3a_q15["E_em_max"], "energy", "PASS", "Polar h+ transduction"],
        ["GW3A", "q15_max_dE_ledger", gw3a_q15["max_dE_ledger"], "energy", "PASS", "GW work = matter + EM"],
        ["GW3A", "q15_max_gauss_err", gw3a_q15["max_gauss_err"], "max_abs", "PASS", "Curved Gauss law"],
        ["GW3A", "q15_max_div_B", gw3a_q15["max_div_B"], "max_abs", "PASS", "Exact d2 B = 0"],
        ["GW3B", "polar_over_sym", pol_sym_ratio, "ratio", "PASS", "E_em(polar)/E_em(sym)"],
        ["GW3C", "hplus_over_hcross", hx_ratio_gw3, "ratio", "PASS", "E_em(h+)/E_em(h_x)"],
        ["GW3C", "zero_gw_E_em_max", gw3c_zero["E_em_max"], "energy", "PASS", "h0=0 noise floor"],
        ["GW4A", "tet_gap", roche["tet_gap"], "energy", "PASS", "Closed-shell magic gap"],
        ["GW4A", "M_kappa_Roche", mk_roche, "M*kappa", "PASS", "Static Roche threshold"],
        ["GW4B", "sub_dp_end", gw4_sub["dp_end"], "len", "PASS", "0.55 Roche BOUND"],
        ["GW4B", "near_dp_end", gw4_near["dp_end"], "len", "PASS", "0.95 Roche saddle dwell"],
        ["GW4B", "super_dp_end", gw4_sup["dp_end"], "len", "PASS", "1.40 Roche 4->2+2 FISSION"],
        ["GW4B", "super_d01_end", gw4_sup["d01_end"], "len", "PASS", "Upper daughter intact"],
        ["GW4B", "super_d23_end", gw4_sup["d23_end"], "len", "PASS", "Lower daughter intact"],
        ["GW4B", "super_max_orth_err", gw4_sup["max_orth_err"], "max_abs", "PASS", "4-fermion Pauli orth"],
        ["GW4B", "super_max_dE_ledger", gw4_sup["max_dE_ledger"], "energy", "PASS", "Closed tidal ledger"],
        ["GW4B", "super_fid_min", gw4_sup["fid_min"], "ratio", "PASS", "4-fermion BO fidelity"],
    ]
    _write_clean_csv(_OUT / "gw_tidal_fission_summary.csv", ["experiment", "metric", "value", "units", "status", "notes"], sum_rows)

    _render_figures(
        w_ratios=w_ratios,
        gw1a_res=gw1a_res,
        thetas_deg=thetas_deg,
        gw1b_res=gw1b_res,
        cos2_W_coef=cos2_W_coef,
        extinct_ratio=extinct_ratio,
        gw2b_res=gw2b_res,
        gw2b_blue=gw2b_blue,
        gw2b_hx=gw2b_hx,
        tkin_res_over_blue=tkin_res_over_blue,
        tkin_res_over_hx=tkin_res_over_hx,
        flux_ratio_blue=flux_ratio_blue,
        gw3a_q15=gw3a_q15,
        gw3b_sym=gw3b_sym,
        gw3c_hx=gw3c_hx,
        gw3_qs=gw3_qs,
        gw3_eem=gw3_eem,
        larmor_fit=larmor_fit,
        pol_sym_ratio=pol_sym_ratio,
        hx_ratio_gw3=hx_ratio_gw3,
        Tp_gw1=Tp_gw1,
        Tp_gw3=Tp_gw3,
        d_eq_sym=float(sym["d_eq"]),
        roche_s=roche["s_grid"],
        roche_curves=roche["curves"],
        roche_mk_list=roche["mk_list"],
        mk_roche=mk_roche,
        gw4_sub=gw4_sub,
        gw4_near=gw4_near,
        gw4_sup=gw4_sup,
        T_ramp=T_ramp,
    )
    print(f"\n[DONE] Exported 4 zero-NaN CSVs + fig16 + fig17 in {_OUT} | Total runtime: {time.perf_counter()-t_start:.1f}s")


if __name__ == "__main__":
    main()
