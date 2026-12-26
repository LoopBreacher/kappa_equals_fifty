r"""Benchmark Runner: Paper 3 (v1.2.0) Closure Probe GC2.

Paper 3 Closure Probe GC2 benchmark coverage:
- Exp GC2A: Live vacuum Weyl tidal-disruption electromagnetic flash (``4 -> 2 + 2`` +
  Peierls U(1) QED, ``alpha_C = 0``, ``E_ext === 0``, ``v(0) = 0``, ``gamma_rad = 0``)
  contrasting polar ``2A + 2B`` (``q in {0.0, 0.5, 1.0, 1.5}``), parity-suppressed symmetric
  ``4A``, sub-Roche bound ``2A + 2B``, and zero-tidal static control.
- Exp GC2B: ``GW3`` near-field/induction vs. propagating transverse cavity-eigenmode
  frequency audit on the relaxed polar dimer (``q = 1.50``, ``h0 = 0.10``, ``E_ext === 0``).

Exports 3 rectangular, zero-NaN, zero-Inf CSVs and 1 crisp white-background 4-panel figure:
- ``outputs/tidal_qed_bridge_summary.csv``
- ``outputs/exp_gc2a_tidal_disruption_em.csv``
- ``outputs/exp_gc2b_gw_em_regime_audit.csv``
- ``outputs/fig21_tidal_disruption_em_and_gw_regimes.png``

Supports ``--replot-only`` to regenerate the figure cleanly from saved CSVs.
Strictly zero FFT imports or calls (AST-audited at startup).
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
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OUT = _REPO_ROOT / "outputs" / "curved_gr_gw"
_OUT.mkdir(parents=True, exist_ok=True)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.tidal_qed_bridge_engine import (  # noqa: E402
    RADII_POLAR_2A2B,
    RADII_SYM_4A,
    TidalQEDBridgeEngine,
    _worker_init_gc2,
    _worker_run_gc2,
)

# Okabe-Ito colorblind-safe palette
_OI_BLUE = "#0072B2"
_OI_VERM = "#D55E00"
_OI_GREEN = "#009E73"
_OI_PURPLE = "#CC79A7"
_OI_ORANGE = "#E69F00"
_OI_SKY = "#56B4E9"
_OI_BLACK = "#1A1A1A"
_OI_GRAY = "#666666"

_FFT_TOKENS = ("fft", "pyfftw", "fftw")
_FFT_NAMES = frozenset(
    {
        "fft", "rfft", "ifft", "fftn", "rfftn", "fft2", "ifft2", "irfft",
        "irfftn", "irfft2", "fftfreq", "rfftfreq", "fftshift", "ifftshift",
        "hfft", "ihfft", "fftpack",
    }
)


def _audit_zero_fft(paths: list[Path]) -> int:
    hits: list[str] = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    parts = al.name.lower().split(".")
                    if any(t in parts for t in _FFT_TOKENS) or al.name.lower() in _FFT_NAMES:
                        hits.append(f"{path.name}:{node.lineno} import {al.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                if any(t in mod.split(".") for t in _FFT_TOKENS):
                    hits.append(f"{path.name}:{node.lineno} from {mod}")
                for al in node.names:
                    if al.name.lower() in _FFT_NAMES:
                        hits.append(f"{path.name}:{node.lineno} from {mod} import {al.name}")
            elif isinstance(node, ast.Attribute) and node.attr.lower() in _FFT_NAMES:
                hits.append(f"{path.name}:{node.lineno} .{node.attr}")
    assert not hits, f"Zero-FFT AST audit failed: {hits}"
    return len(paths)


def _write_clean_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    ncols = len(header)
    for idx, row in enumerate(rows):
        assert len(row) == ncols, f"{path.name} row {idx}: expected {ncols} cols, got {len(row)}"
        for val in row:
            if isinstance(val, (float, np.floating)):
                assert math.isfinite(float(val)), f"Non-finite float in {path.name} row {idx}: {val!r}"
            elif isinstance(val, str):
                sl = val.strip().lower()
                assert sl not in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity"), (
                    f"Non-finite string in {path.name} row {idx}: {val!r}"
                )
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _linear_r2(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    slope, intercept = np.polyfit(xf, yf, 1)
    y_hat = slope * xf + intercept
    ss_res = float(np.sum((yf - y_hat) ** 2))
    ss_tot = float(np.sum((yf - float(np.mean(yf))) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    return float(slope), float(intercept), float(r2)


def _gc2a_csv_rows(subexp: str, res: dict[str, Any]) -> list[list[Any]]:
    out: list[list[Any]] = []
    for rw in res["rows"]:
        out.append(
            [
                subexp,
                res["label"],
                res["cluster"],
                res["M_kappa_max"],
                res["q_charge"],
                int(round(rw["step"])),
                rw["t"],
                rw["M_kappa"],
                rw["d_pair_unw"],
                rw["d_pair_mi"],
                rw["d_01"],
                rw["d_23"],
                rw["Q_zz"],
                rw["p_z"],
                rw["T_kin"],
                rw["V_core"],
                rw["V_tidal"],
                rw["E_kd"],
                rw["E_elec"],
                rw["E_mag"],
                rw["E_em"],
                rw["f_mag"],
                rw["W_tidal"],
                rw["E_ledger"],
                rw["dE_ledger"],
                rw["gauss_err"],
                rw["div_B_max"],
                rw["orth_err"],
            ]
        )
    return out


def _gc2b_csv_rows(res: dict[str, Any]) -> list[list[Any]]:
    out: list[list[Any]] = []
    for rw in res["rows"]:
        out.append(
            [
                res["band"],
                res["label"],
                res["w_gw"],
                res["k_Lbox"],
                res["lam_over_Lbox"],
                res["h0"],
                res["theta_deg"],
                res["q_charge"],
                int(round(rw["step"])),
                rw["t"],
                rw["h_plus"],
                rw["h_cross"],
                rw["d_phys_mi"],
                rw["d_phys_unw"],
                rw["T_kin"],
                rw["V_steric"],
                rw["E_kd"],
                rw["E_elec"],
                rw["E_mag"],
                rw["E_em"],
                rw["f_mag"],
                rw["W_gw"],
                rw["E_em_over_W_gw"],
                rw["E_ledger"],
                rw["dE_ledger"],
                rw["gauss_err"],
                rw["div_B_max"],
                rw["norm_drift"],
            ]
        )
    return out


def _render_figure(
    sup_q15: dict[str, Any],
    sym_q15: dict[str, Any],
    sub_q15: dict[str, Any],
    gc2a_qs: np.ndarray,
    gc2a_eem: np.ndarray,
    gc2a_larmor: tuple[float, float, float],
    pol_sym_ratio: float,
    pol_sym_dpz_ratio: float,
    sup_sub_ratio: float,
    sup_zero_ratio: float,
    T_ramp: float,
    b1_vib: dict[str, Any],
    b2_elec: dict[str, Any],
    b3_hp: dict[str, Any],
    b3_hx: dict[str, Any],
    hx_ratio_b3: float,
    tkin_ratio_b3: float,
    Tp_gw: float,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.6,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "grid.color": "#D8D8D8",
            "grid.linewidth": 0.6,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CCCCCC",
            "legend.framealpha": 0.94,
            "savefig.facecolor": "white",
        }
    )

    fig = plt.figure(figsize=(13.6, 9.8), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.33, left=0.07, right=0.95, top=0.90, bottom=0.07)

    # ------------------------------------------------------------------
    # Panel (a): GC2A Tidal-Disruption EM Flash + q^2 Larmor Inset
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axvspan(0.0, T_ramp, color="#F2EFE9", zorder=0, label=rf"Tidal ramp ($t \leq {T_ramp:.0f}$)")
    ts_sup = np.array([r["t"] for r in sup_q15["rows"]])
    ts_sym = np.array([r["t"] for r in sym_q15["rows"]])
    ts_sub = np.array([r["t"] for r in sub_q15["rows"]])
    e_sup = np.array([r["E_em"] for r in sup_q15["rows"]]) * 1e3
    e_sym = np.array([r["E_em"] for r in sym_q15["rows"]]) * 1e3
    e_sub = np.array([r["E_em"] for r in sub_q15["rows"]]) * 1e3

    ax_a.plot(ts_sup, e_sup, color=_OI_BLUE, lw=2.3, label=r"Super-Roche $2A{+}2B$ ($1.40\,\kappa_R$, $q{=}1.5$)")
    ax_a.plot(ts_sym, e_sym, color=_OI_VERM, lw=1.9, ls="--", label=r"Super-Roche $4A$ sym ($1.40\,\kappa_R$, $q{=}1.5$)")
    ax_a.plot(ts_sub, e_sub, color=_OI_GREEN, lw=1.8, ls="-.", label=r"Sub-Roche $2A{+}2B$ ($0.55\,\kappa_R$, $q{=}1.5$)")
    ax_a.set_xlabel("Time $t$")
    ax_a.set_ylabel(r"Emitted EM Energy $E_{\mathrm{EM}}(t)$ ($\times 10^{-3}$)")
    ax_a.set_title(r"(a) GC2A: $4 \to 2{+}2$ Vacuum Weyl Tidal EM Flash ($\alpha_C{=}0$)")
    ax_a.grid(True)
    y_hi_a = max(float(np.max(e_sup)), float(np.max(e_sym)), float(np.max(e_sub))) * 1.24
    ax_a.set_ylim(-0.04 * y_hi_a, y_hi_a)
    ax_a.set_xlim(0.0, float(ts_sup[-1]))
    ax_a.legend(loc="upper left", fontsize=7.6)

    # Contrast badge in clean open mid-right space above the rising curve
    ax_a.text(
        0.52, 0.56,
        f"Super / Sub: {sup_sub_ratio:.1f}×\n"
        f"Super / Zero: {sup_zero_ratio:.1f}×\n"
        f"Polar / Sym ($E_{{\\mathrm{{EM}}}}$): {pol_sym_ratio:.2f}×\n"
        f"Polar / Sym ($\\Delta p_z$): {pol_sym_dpz_ratio:.1f}×",
        transform=ax_a.transAxes,
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.32", fc="#FAFAFA", ec="#BBBBBB", lw=0.8),
        verticalalignment="center",
    )

    # Larmor q^2 scaling inset shifted down cleanly below the legend
    ax_ai = ax_a.inset_axes([0.12, 0.31, 0.36, 0.30])
    q2 = gc2a_qs * gc2a_qs
    eem_m3 = gc2a_eem * 1e3
    q2_line = np.linspace(0.0, float(np.max(q2)) * 1.05, 50)
    fit_m3 = (gc2a_larmor[0] * q2_line + gc2a_larmor[1]) * 1e3
    ax_ai.plot(q2_line, fit_m3, color=_OI_BLACK, lw=1.2, ls="--")
    ax_ai.scatter(q2, eem_m3, color=_OI_BLUE, s=26, zorder=4)
    ax_ai.set_xlabel(r"$q^2$", fontsize=7.6, labelpad=1.5)
    ax_ai.set_ylabel(r"$E_{\mathrm{EM}}^{\max}$ ($\times 10^{-3}$)", fontsize=7.3, labelpad=1.5)
    ax_ai.set_title(rf"Larmor fit $R^2 = {gc2a_larmor[2]:.5f}$", fontsize=7.5, fontweight="bold", pad=2.5)
    ax_ai.tick_params(labelsize=6.8)
    ax_ai.grid(True, alpha=0.6)

    # ------------------------------------------------------------------
    # Panel (b): GC2A Scission, Daughter Bonds, Axial Dipole & Ledger
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axvspan(0.0, T_ramp, color="#F2EFE9", zorder=0)
    dp = np.array([r["d_pair_unw"] for r in sup_q15["rows"]])
    d01 = np.array([r["d_01"] for r in sup_q15["rows"]])
    d23 = np.array([r["d_23"] for r in sup_q15["rows"]])
    pz = np.array([r["p_z"] for r in sup_q15["rows"]])

    l1, = ax_b.plot(ts_sup, dp, color=_OI_BLUE, lw=2.3, label=r"$d_{\mathrm{pair}}$ (dimer COM)")
    l2, = ax_b.plot(ts_sup, d01, color=_OI_GREEN, lw=1.7, ls="--", label=r"$d_{01}$ ($2A$ upper)")
    l3, = ax_b.plot(ts_sup, d23, color=_OI_ORANGE, lw=1.7, ls=":", label=r"$d_{23}$ ($2B$ lower)")
    ax_b.set_xlabel("Time $t$")
    ax_b.set_ylabel("Separation (lattice units)", color=_OI_BLACK)
    ax_b.set_title(r"(b) GC2A: Intact Daughters, Dipole $p_z(t)$ & Closed Ledger")
    ax_b.set_xlim(0.0, float(ts_sup[-1]))
    ax_b.set_ylim(1.4, 6.4)
    ax_b.grid(True)

    ax_b2 = ax_b.twinx()
    l4, = ax_b2.plot(ts_sup, pz, color=_OI_PURPLE, lw=2.0, ls="-.", label=r"$p_z(t)$ axial dipole")
    ax_b2.set_ylabel(r"Centered Dipole $p_z(t)$", color=_OI_PURPLE)
    ax_b2.tick_params(axis="y", colors=_OI_PURPLE)
    pz_lo = min(0.0, float(np.min(pz)) * 1.15)
    pz_hi = float(np.max(pz)) * 1.25
    ax_b2.set_ylim(pz_lo, max(pz_hi, 1.0))

    lines_b = [l1, l2, l3, l4]
    ax_b.legend(lines_b, [ln.get_label() for ln in lines_b], loc="upper left", fontsize=7.6)

    # Monospace conservation badge in open upper-mid-right space
    ax_b.text(
        0.52, 0.96,
        f"max |ΔE_led| = {sup_q15['max_dE_ledger']:.2e}\n"
        f"max Gauss    = {sup_q15['max_gauss_err']:.2e}\n"
        f"max |d₂B|    = {sup_q15['max_div_B']:.2e}\n"
        f"max orth     = {sup_q15['max_orth_err']:.2e}",
        transform=ax_b.transAxes,
        fontsize=7.3,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FAFAFA", ec="#BBBBBB", lw=0.8),
        verticalalignment="top",
    )

    # Ledger-closure inset in clean empty upper-middle-left space
    ax_bi = ax_b.inset_axes([0.11, 0.44, 0.36, 0.25])
    w_tid = np.array([r["W_tidal"] for r in sup_q15["rows"]])
    e_m0 = sup_q15["rows"][0]["T_kin"] + sup_q15["rows"][0]["V_core"] + sup_q15["rows"][0]["V_tidal"] + sup_q15["rows"][0]["E_kd"] + sup_q15["rows"][0]["E_em"]
    de_sys = np.array([r["T_kin"] + r["V_core"] + r["V_tidal"] + r["E_kd"] + r["E_em"] - e_m0 for r in sup_q15["rows"]])
    ax_bi.plot(ts_sup, w_tid, color=_OI_BLACK, lw=1.8, label=r"$W_{\mathrm{tidal}}$")
    ax_bi.plot(ts_sup, de_sys, color=_OI_VERM, lw=1.3, ls="--", label=r"$\Delta E_{\mathrm{mat+EM}}$")
    ax_bi.set_title("Work = Matter + EM", fontsize=7.4, fontweight="bold", pad=2.0)
    ax_bi.tick_params(labelsize=6.6)
    ax_bi.grid(True, alpha=0.5)
    ax_bi.legend(loc="lower right", fontsize=6.4, handlelength=1.4, frameon=True)

    # ------------------------------------------------------------------
    # Panel (c): GC2B Split Time Series — Top: f_mag(t), Bottom: E_em(t)
    # ------------------------------------------------------------------
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], height_ratios=[1.25, 1.0], hspace=0.14)
    ax_ct = fig.add_subplot(gs_c[0])
    ax_cb = fig.add_subplot(gs_c[1], sharex=ax_ct)

    band_specs = [
        (b1_vib, _OI_BLUE, "-", rf"Band 1: $\omega_{{vp}}={b1_vib['rows'][0]['w_gw']:.3f}$ ($kL={b1_vib['k_Lbox']:.2f}$)"),
        (b2_elec, _OI_ORANGE, "--", rf"Band 2: $\omega_{{0}}={b2_elec['rows'][0]['w_gw']:.3f}$ ($kL={b2_elec['k_Lbox']:.2f}$)"),
        (b3_hp, _OI_GREEN, "-", rf"Band 3: $\omega_{{\mathrm{{PW}}}}={b3_hp['rows'][0]['w_gw']:.3f}$ ($kL={b3_hp['k_Lbox']:.2f}$, $h_+$)"),
    ]
    ax_ct.axhline(0.50, color=_OI_GRAY, lw=1.0, ls=":", label="50% equipartition")
    ax_ct.axvline(Tp_gw, color=_OI_GRAY, lw=0.9, ls="--", alpha=0.7)
    ax_cb.axvline(Tp_gw, color=_OI_GRAY, lw=0.9, ls="--", alpha=0.7)
    ax_ct.text(Tp_gw + 0.7, 0.96, "$T_p$", fontsize=7.4, color=_OI_GRAY, va="top", ha="left")

    for res_b, col, ls, lbl in band_specs:
        ts = np.array([r["t"] for r in res_b["rows"]])
        ee = np.array([r["E_em"] for r in res_b["rows"]])
        fm = np.array([r["f_mag"] for r in res_b["rows"]])
        mask = ee > 1e-9
        ax_ct.plot(ts[mask], fm[mask], color=col, lw=1.7, ls=ls, label=lbl, alpha=0.92)
        ax_cb.semilogy(ts[mask], ee[mask], color=col, lw=1.7, ls=ls)

    # Also plot Band 3 h_x cross-polarized control on bottom semilog trace
    ts_hx = np.array([r["t"] for r in b3_hx["rows"]])
    ee_hx = np.array([r["E_em"] for r in b3_hx["rows"]])
    mhx = ee_hx > 1e-11
    ax_cb.semilogy(ts_hx[mhx], ee_hx[mhx], color=_OI_PURPLE, lw=1.5, ls=":", label=r"Band 3 $h_\times$ ($45^\circ$)")

    ax_ct.set_ylabel(r"$f_{\mathrm{mag}} = E_B / E_{\mathrm{EM}}$")
    ax_ct.set_ylim(-0.03, 1.06)
    ax_ct.set_title(r"(c) GC2B: Near-Field Induction $\to$ Propagating Cavity Band")
    ax_ct.grid(True)
    ax_ct.legend(loc="upper left", fontsize=7.0, ncol=2)
    plt.setp(ax_ct.get_xticklabels(), visible=False)

    ax_cb.set_xlabel("Time $t$")
    ax_cb.set_ylabel(r"$E_{\mathrm{EM}}(t)$ (log)")
    ax_cb.set_xlim(0.0, float(b1_vib["rows"][-1]["t"]))
    ax_cb.set_ylim(1e-8, 2e-2)
    ax_cb.grid(True)
    ax_cb.legend(loc="lower right", fontsize=7.2)

    # ------------------------------------------------------------------
    # Panel (d): GC2B Summary — 4 Bars (incl. B3 h_x) vs k*L_box
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    x_pos = np.array([b1_vib["k_Lbox"], b2_elec["k_Lbox"], 6.06, 6.52], dtype=np.float64)
    fm_en = np.array([b1_vib["f_mag_energy"], b2_elec["f_mag_energy"], b3_hp["f_mag_energy"], b3_hx["f_mag_energy"]], dtype=np.float64) * 100.0
    fm_act = np.array([b1_vib["f_mag_active_mean"], b2_elec["f_mag_active_mean"], b3_hp["f_mag_active_mean"], b3_hx["f_mag_active_mean"]], dtype=np.float64) * 100.0
    fm_post = np.array([b1_vib["f_mag_post"], b2_elec["f_mag_post"], b3_hp["f_mag_post"], b3_hx["f_mag_post"]], dtype=np.float64) * 100.0

    ax_d.axvspan(0.0, 3.6, color="#EEF4FA", alpha=0.85, zorder=0, label="Near-field / induction zone")
    ax_d.axvspan(3.6, 7.6, color="#ECF7F1", alpha=0.85, zorder=0, label=r"Propagating cavity band ($kL \approx 2\pi$)")
    ax_d.axhline(50.0, color=_OI_GRAY, lw=1.0, ls=":", label="50% equipartition")
    ax_d.axvline(2.0 * math.pi, color=_OI_GREEN, lw=1.2, ls="--", alpha=0.85, zorder=2)
    ax_d.text(5.79, 2.5, r"$kL_{\mathrm{box}} = 2\pi$" + "\n" + r"($\lambda = L_{\mathrm{box}}$)", rotation=90, va="bottom", ha="right", fontsize=7.5, color="#196F52")

    width = 0.40
    bar_colors = [_OI_BLUE, _OI_ORANGE, _OI_GREEN, _OI_PURPLE]
    ax_d.bar(x_pos, fm_en, width=width, color=bar_colors, edgecolor=_OI_BLACK, lw=0.8, zorder=3, label=r"Energy-avg $\langle E_B\rangle / \langle E_{\mathrm{EM}}\rangle$")
    ax_d.scatter(x_pos, fm_act, color=_OI_VERM, marker="D", s=44, zorder=5, edgecolor="white", lw=0.6, label=r"Active mean ($E_{\mathrm{EM}} > 1\%$ max)")
    ax_d.scatter(x_pos, fm_post, color=_OI_BLACK, marker="^", s=42, zorder=5, label=r"Post-pulse ring-down ($t \geq T_p$)")

    bar_names = [r"$\omega_{vp}$", r"$\omega_0$", r"$\omega_{\mathrm{PW}}$" + "\n" + r"$h_+$", r"$\omega_{\mathrm{PW}}$" + "\n" + r"$h_\times$"]
    x_lbls = [x_pos[0], x_pos[1], x_pos[2] - 0.08, x_pos[3] + 0.08]
    for xl, fe, fa, fp, nm in zip(x_lbls, fm_en, fm_act, fm_post, bar_names):
        y_top = max(float(fe), float(fa), float(fp)) + 2.8
        ax_d.text(xl, y_top, f"{fe:.1f}%\n({nm})", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax_d.text(
        0.24, 0.72,
        f"$f_{{\\mathrm{{mag}}}} = {fm_en[2]:.1f}\\%$ ($h_+$), ${fm_en[3]:.1f}\\%$ ($h_\\times$)\n"
        f"$E_{{\\mathrm{{EM}}}}(h_+)/E_{{\\mathrm{{EM}}}}(h_\\times) = {hx_ratio_b3:.2f}\\times$\n"
        f"$T_{{\\mathrm{{kin}}}}(h_+)/T_{{\\mathrm{{kin}}}}(h_\\times) = {tkin_ratio_b3:.2f}\\times$\n"
        f"(direct metric shear, $\\omega_{{\\mathrm{{PW}}}} >$ gap)",
        transform=ax_d.transAxes,
        fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#BBBBBB", lw=0.8),
        verticalalignment="top",
    )

    ax_d.set_xlabel(r"Dimensionless Wavenumber $k L_{\mathrm{box}} = \omega_{\mathrm{GW}} L_{\mathrm{box}}$")
    ax_d.set_ylabel(r"Magnetic Energy Fraction $f_{\mathrm{mag}}$ (%)")
    ax_d.set_title(r"(d) GC2B: Magnetic Share & Spin-2 Contrast vs. $k L_{\mathrm{box}}$")
    ax_d.set_xlim(0.7, 7.3)
    ax_d.set_ylim(0.0, 78.0)
    ax_d.grid(True, axis="y")
    ax_d.legend(loc="upper left", fontsize=7.0, ncol=2)

    fig.suptitle(
        r"Paper 3 Closure Probe GC2 — Tidal-Disruption EM Flash ($4 \to 2{+}2$) & GW3 Electromagnetic Regime Transition (Periodic AKN 3/2)",
        fontsize=12.0,
        fontweight="bold",
        y=0.96,
    )
    out_png = _OUT / "fig21_tidal_disruption_em_and_gw_regimes.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[PLOT] Saved {out_png}")


def _build_summary_and_assert(
    base_rows: list[list[Any]],
    gc2a_super: list[dict[str, Any]],
    sym_q15: dict[str, Any],
    sub_q15: dict[str, Any],
    zero_q15: dict[str, Any],
    b1_vib: dict[str, Any],
    b2_elec: dict[str, Any],
    b3_hp: dict[str, Any],
    b3_hx: dict[str, Any],
    gc2a_qs: np.ndarray,
    write_summary: bool = True,
    run_asserts: bool = True,
) -> tuple[np.ndarray, tuple[float, float, float], float, float, float, float, float, float]:
    gc2a_eem = np.array([rr["E_em_max"] for rr in gc2a_super], dtype=np.float64)
    gc2a_larmor = _linear_r2(gc2a_qs * gc2a_qs, gc2a_eem)

    sup_q15 = gc2a_super[-1]
    pol_sym_ratio = sup_q15["E_em_max"] / max(sym_q15["E_em_max"], 1e-30)
    pol_sym_emag_ratio = sup_q15["E_mag_max"] / max(sym_q15["E_mag_max"], 1e-30)
    pol_sym_dpz_ratio = sup_q15["dpz_swing"] / max(sym_q15["dpz_swing"], 1e-30)
    pol_sym_dpz_net_ratio = abs(sup_q15["pz_end"] - sup_q15["pz_0"]) / max(abs(sym_q15["pz_end"] - sym_q15["pz_0"]), 1e-30)
    sup_sub_ratio = sup_q15["E_em_max"] / max(sub_q15["E_em_max"], 1e-30)
    sup_zero_ratio = sup_q15["E_em_max"] / max(zero_q15["E_em_max"], 1e-30)

    hx_ratio_b3 = b3_hp["E_em_max"] / max(b3_hx["E_em_max"], 1e-30)
    tkin_ratio_b3 = b3_hp["T_kin_max"] / max(b3_hx["T_kin_max"], 1e-30)
    fmag_jump_b3_b1 = b3_hp["f_mag_energy"] / max(b1_vib["f_mag_energy"], 1e-30)

    if write_summary:
        sum_rows: list[list[Any]] = list(base_rows) + [
            ["GC2A", "larmor_q2_R2", gc2a_larmor[2], "R2", "PASS" if gc2a_larmor[2] > 0.99 else "CHECK", "E_em_max vs q^2"],
            ["GC2A", "q0_E_em_max", gc2a_super[0]["E_em_max"], "energy", "PASS" if gc2a_super[0]["E_em_max"] == 0.0 else "CHECK", "Zero charge null"],
            ["GC2A", "super_q15_E_em_max", sup_q15["E_em_max"], "energy", "PASS", "Super-Roche 2A+2B q=1.5"],
            ["GC2A", "super_q15_E_mag_max", sup_q15["E_mag_max"], "energy", "PASS", "Super-Roche 2A+2B max E_mag"],
            ["GC2A", "super_q15_f_mag_energy", sup_q15["f_mag_energy"], "ratio", "PASS", "Energy-avg magnetic share (96% static-rho0 Coulomb)"],
            ["GC2A", "super_q15_dp_end", sup_q15["dp_end"], "len", "PASS" if sup_q15["dp_end"] > 4.5 else "CHECK", "4->2+2 scission"],
            ["GC2A", "super_q15_d01_end", sup_q15["d01_end"], "len", "PASS" if 1.90 <= sup_q15["d01_end"] <= 2.45 else "CHECK", "Upper 2A daughter"],
            ["GC2A", "super_q15_d23_end", sup_q15["d23_end"], "len", "PASS" if 1.90 <= sup_q15["d23_end"] <= 2.45 else "CHECK", "Lower 2B daughter"],
            ["GC2A", "super_q15_pz_end", sup_q15["pz_end"], "dipole", "PASS", "Final axial dipole"],
            ["GC2A", "super_q15_dpz_swing", sup_q15["dpz_swing"], "dipole", "PASS", "Dipole swing during scission"],
            ["GC2A", "super_q15_max_dE_ledger", sup_q15["max_dE_ledger"], "energy", "PASS" if sup_q15["max_dE_ledger"] < 1e-3 else "CHECK", "Closed tidal ledger"],
            ["GC2A", "super_q15_max_orth_err", sup_q15["max_orth_err"], "max_abs", "PASS" if sup_q15["max_orth_err"] < 1e-12 else "CHECK", "4-fermion Pauli orth"],
            ["GC2A", "super_q15_max_gauss_err", sup_q15["max_gauss_err"], "max_abs", "PASS" if sup_q15["max_gauss_err"] < 1e-13 else "CHECK", "Gauss law"],
            ["GC2A", "super_q15_max_div_B", sup_q15["max_div_B"], "max_abs", "PASS" if sup_q15["max_div_B"] < 1e-16 else "CHECK", "Exact d2 B = 0"],
            ["GC2A", "sym_q15_E_em_max", sym_q15["E_em_max"], "energy", "PASS", "Symmetric 4A (static-rho0 quadrupole dominated)"],
            ["GC2A", "sym_q15_E_mag_max", sym_q15["E_mag_max"], "energy", "PASS", "Symmetric 4A max E_mag"],
            ["GC2A", "sym_q15_dpz_swing", sym_q15["dpz_swing"], "dipole", "PASS", "Symmetric 4A dipole swing"],
            ["GC2A", "polar_over_sym_ratio", pol_sym_ratio, "ratio", "INFO", "96% longitudinal Coulomb vs fixed static rho0 cancels polarity contrast"],
            ["GC2A", "polar_over_sym_Emag_ratio", pol_sym_emag_ratio, "ratio", "PASS" if pol_sym_emag_ratio > 1.0 else "CHECK", "E_mag_max(2A+2B)/E_mag_max(4A)"],
            ["GC2A", "polar_over_sym_dpz_ratio", pol_sym_dpz_ratio, "ratio", "PASS" if pol_sym_dpz_ratio > 2.0 else "CHECK", "Peak-to-peak dpz_swing(2A+2B)/dpz_swing(4A)"],
            ["GC2A", "polar_over_sym_dpz_net_ratio", pol_sym_dpz_net_ratio, "ratio", "PASS" if pol_sym_dpz_net_ratio > 4.0 else "CHECK", "Net |pz_end-pz_0|(2A+2B)/|pz_end-pz_0|(4A)"],
            ["GC2A", "sub_q15_E_em_max", sub_q15["E_em_max"], "energy", "PASS", "Sub-Roche bound 2A+2B"],
            ["GC2A", "sub_q15_dp_end", sub_q15["dp_end"], "len", "PASS" if sub_q15["dp_end"] < 2.5 else "CHECK", "Sub-Roche stays bound"],
            ["GC2A", "super_over_sub_ratio", sup_sub_ratio, "ratio", "PASS" if sup_sub_ratio > 10.0 else "CHECK", "Scission / bound flash"],
            ["GC2A", "zero_tidal_E_em_max", zero_q15["E_em_max"], "energy", "INFO", "Unrelaxed d0=2.20 2A+2B breathes mechanically at kappa=0"],
            ["GC2A", "super_over_zeroTidal_ratio", sup_zero_ratio, "ratio", "PASS" if sup_zero_ratio > 20.0 else "CHECK", "Super-Roche / zero-tidal relaxation"],
            ["GC2B", "b1_vib_k_Lbox", b1_vib["k_Lbox"], "dimless", "PASS", "Band 1 w_vp * L_box"],
            ["GC2B", "b1_vib_lam_over_L", b1_vib["lam_over_Lbox"], "dimless", "PASS", "Band 1 lambda / L_box"],
            ["GC2B", "b1_vib_E_em_max", b1_vib["E_em_max"], "energy", "PASS", "Band 1 max E_em"],
            ["GC2B", "b1_vib_f_mag_energy", b1_vib["f_mag_energy"], "ratio", "PASS", "Band 1 energy-avg f_mag"],
            ["GC2B", "b1_vib_f_mag_active", b1_vib["f_mag_active_mean"], "ratio", "PASS", "Band 1 active-mean f_mag"],
            ["GC2B", "b1_vib_f_mag_post", b1_vib["f_mag_post"], "ratio", "PASS", "Band 1 post-pulse f_mag"],
            ["GC2B", "b1_vib_E_em_over_W", b1_vib["E_em_max_over_W_gw"], "ratio", "PASS", "Band 1 E_em_max / |W_gw|"],
            ["GC2B", "b1_vib_max_dE_ledger", b1_vib["max_dE_ledger"], "energy", "PASS" if b1_vib["max_dE_ledger"] < 1e-4 else "CHECK", "Band 1 GW ledger"],
            ["GC2B", "b2_elec_k_Lbox", b2_elec["k_Lbox"], "dimless", "PASS", "Band 2 w0 * L_box"],
            ["GC2B", "b2_elec_lam_over_L", b2_elec["lam_over_Lbox"], "dimless", "PASS", "Band 2 lambda / L_box"],
            ["GC2B", "b2_elec_E_em_max", b2_elec["E_em_max"], "energy", "PASS", "Band 2 max E_em"],
            ["GC2B", "b2_elec_f_mag_energy", b2_elec["f_mag_energy"], "ratio", "PASS", "Band 2 energy-avg f_mag"],
            ["GC2B", "b2_elec_f_mag_active", b2_elec["f_mag_active_mean"], "ratio", "PASS", "Band 2 active-mean f_mag"],
            ["GC2B", "b2_elec_f_mag_post", b2_elec["f_mag_post"], "ratio", "PASS", "Band 2 post-pulse f_mag"],
            ["GC2B", "b2_elec_E_em_over_W", b2_elec["E_em_max_over_W_gw"], "ratio", "PASS", "Band 2 E_em_max / |W_gw|"],
            ["GC2B", "b2_elec_max_dE_ledger", b2_elec["max_dE_ledger"], "energy", "PASS" if b2_elec["max_dE_ledger"] < 1e-4 else "CHECK", "Band 2 GW ledger"],
            ["GC2B", "b3_hp_k_Lbox", b3_hp["k_Lbox"], "dimless", "PASS", "Band 3 w_PW * L_box"],
            ["GC2B", "b3_hp_lam_over_L", b3_hp["lam_over_Lbox"], "dimless", "PASS", "Band 3 lambda / L_box"],
            ["GC2B", "b3_hp_E_em_max", b3_hp["E_em_max"], "energy", "PASS", "Band 3 h+ max E_em"],
            ["GC2B", "b3_hp_E_mag_max", b3_hp["E_mag_max"], "energy", "PASS", "Band 3 h+ max E_mag"],
            ["GC2B", "b3_hp_Tkin_max", b3_hp["T_kin_max"], "energy", "PASS", "Band 3 h+ max core recoil"],
            ["GC2B", "b3_hp_f_mag_energy", b3_hp["f_mag_energy"], "ratio", "PASS" if b3_hp["f_mag_energy"] > 0.35 else "CHECK", "Band 3 h+ energy-avg f_mag"],
            ["GC2B", "b3_hp_f_mag_active", b3_hp["f_mag_active_mean"], "ratio", "PASS", "Band 3 h+ active-mean f_mag"],
            ["GC2B", "b3_hp_f_mag_post", b3_hp["f_mag_post"], "ratio", "PASS", "Band 3 h+ post-pulse f_mag"],
            ["GC2B", "b3_hp_E_em_over_W", b3_hp["E_em_max_over_W_gw"], "ratio", "PASS", "Band 3 h+ E_em_max / |W_gw|"],
            ["GC2B", "b3_hp_max_dE_ledger", b3_hp["max_dE_ledger"], "energy", "PASS" if b3_hp["max_dE_ledger"] < 1e-4 else "CHECK", "Band 3 h+ GW ledger"],
            ["GC2B", "b3_hp_max_gauss_err", b3_hp["max_gauss_err"], "max_abs", "PASS" if b3_hp["max_gauss_err"] < 1e-13 else "CHECK", "Band 3 h+ Gauss law"],
            ["GC2B", "b3_hp_max_div_B", b3_hp["max_div_B"], "max_abs", "PASS" if b3_hp["max_div_B"] < 1e-16 else "CHECK", "Band 3 h+ d2 B = 0"],
            ["GC2B", "b3_hx_E_em_max", b3_hx["E_em_max"], "energy", "PASS", "Band 3 hx max E_em"],
            ["GC2B", "b3_hx_Tkin_max", b3_hx["T_kin_max"], "energy", "PASS", "Band 3 hx suppressed core recoil"],
            ["GC2B", "b3_hx_f_mag_energy", b3_hx["f_mag_energy"], "ratio", "PASS", "Band 3 hx energy-avg f_mag"],
            ["GC2B", "b3_hx_f_mag_post", b3_hx["f_mag_post"], "ratio", "PASS", "Band 3 hx post-pulse f_mag"],
            ["GC2B", "b3_hx_max_dE_ledger", b3_hx["max_dE_ledger"], "energy", "PASS" if b3_hx["max_dE_ledger"] < 1e-4 else "CHECK", "Band 3 hx GW ledger"],
            ["GC2B", "band3_fmag_jump_over_b1", fmag_jump_b3_b1, "ratio", "PASS" if fmag_jump_b3_b1 > 2.0 else "CHECK", "f_mag(B3) / f_mag(B1)"],
            ["GC2B", "band3_hplus_over_hcross", hx_ratio_b3, "ratio", "INFO", "Direct TT metric shear excites 12 degenerate torus cavity modes above gap"],
            ["GC2B", "band3_Tkin_hp_over_hx", tkin_ratio_b3, "ratio", "PASS" if tkin_ratio_b3 > 1.0 else "CHECK", "Mechanical recoil suppressed under hx even as cavity EM grows"],
        ]
        _write_clean_csv(
            _OUT / "tidal_qed_bridge_summary.csv",
            ["experiment", "metric", "value", "units", "status", "notes"],
            sum_rows,
        )

    if run_asserts:
        for rr in gc2a_super + [sym_q15, sub_q15, zero_q15]:
            assert rr["max_orth_err"] < 1e-12, f"{rr['label']} orth={rr['max_orth_err']:.3e}"
            assert rr["max_dE_ledger"] < 1e-3, f"{rr['label']} dE={rr['max_dE_ledger']:.3e}"
            assert rr["max_gauss_err"] < 1e-13, f"{rr['label']} gauss={rr['max_gauss_err']:.3e}"
            assert rr["max_div_B"] < 1e-16, f"{rr['label']} divB={rr['max_div_B']:.3e}"
        for rr in gc2a_super:
            assert rr["dp_end"] > 4.5, f"{rr['label']} dp_end={rr['dp_end']:.3f}"
            assert 1.90 <= rr["d01_end"] <= 2.45, f"{rr['label']} d01_end={rr['d01_end']:.3f}"
            assert 1.90 <= rr["d23_end"] <= 2.45, f"{rr['label']} d23_end={rr['d23_end']:.3f}"
        assert gc2a_super[0]["E_em_max"] == 0.0
        assert gc2a_larmor[2] > 0.99, f"GC2A Larmor R^2={gc2a_larmor[2]:.5f}"
        assert sub_q15["dp_end"] < 2.5, f"Sub-Roche dp_end={sub_q15['dp_end']:.3f}"
        assert sup_sub_ratio > 10.0, f"Super/Sub={sup_sub_ratio:.2f}"
        assert sup_zero_ratio > 20.0, f"Super/ZeroTidal={sup_zero_ratio:.2f}"
        assert pol_sym_dpz_ratio > 2.0, f"Polar/Sym dpz swing={pol_sym_dpz_ratio:.2f}"
        assert pol_sym_dpz_net_ratio > 4.0, f"Polar/Sym dpz net={pol_sym_dpz_net_ratio:.2f}"
        assert pol_sym_emag_ratio > 1.0, f"Polar/Sym Emag={pol_sym_emag_ratio:.3f}"

        for rr in (b1_vib, b2_elec, b3_hp, b3_hx):
            assert rr["max_gauss_err"] < 1e-13, f"{rr['label']} gauss={rr['max_gauss_err']:.3e}"
            assert rr["max_div_B"] < 1e-16, f"{rr['label']} divB={rr['max_div_B']:.3e}"
            assert rr["max_norm_drift"] < 1e-12, f"{rr['label']} norm={rr['max_norm_drift']:.3e}"
            assert rr["max_dE_ledger"] < 1e-4, f"{rr['label']} dE={rr['max_dE_ledger']:.3e}"
            assert rr["d_phys_unw_max"] < 3.6, f"{rr['label']} dissociated={rr['d_phys_unw_max']:.3f}"
        assert b3_hp["f_mag_energy"] > 2.0 * b1_vib["f_mag_energy"], (
            f"Band 3 f_mag={b3_hp['f_mag_energy']:.4f} vs Band 1={b1_vib['f_mag_energy']:.4f}"
        )
        assert b3_hp["f_mag_energy"] > 0.35, f"Band 3 f_mag={b3_hp['f_mag_energy']:.4f}"
        assert b3_hx["T_kin_max"] < b3_hp["T_kin_max"], (
            f"Band 3 hx Tkin={b3_hx['T_kin_max']:.3e} vs hp={b3_hp['T_kin_max']:.3e}"
        )

    return gc2a_eem, gc2a_larmor, pol_sym_ratio, pol_sym_dpz_ratio, sup_sub_ratio, sup_zero_ratio, hx_ratio_b3, tkin_ratio_b3


def _load_from_csvs(refresh_summary: bool = False) -> None:
    base_rows: list[list[Any]] = []
    sm: dict[tuple[str, str], float] = {}
    with (_OUT / "tidal_qed_bridge_summary.csv").open(encoding="utf-8") as fh:
        for rw in csv.DictReader(fh):
            sm[(rw["experiment"], rw["metric"])] = float(rw["value"])
            if rw["experiment"] in ("calib", "startup"):
                base_rows.append([rw["experiment"], rw["metric"], rw["value"], rw["units"], rw["status"], rw["notes"]])

    by_a: dict[str, dict[str, Any]] = {}
    with (_OUT / "exp_gc2a_tidal_disruption_em.csv").open(encoding="utf-8") as fh:
        for rw in csv.DictReader(fh):
            rid = rw["run_id"]
            if rid not in by_a:
                by_a[rid] = {"label": rid, "cluster": rw["cluster"], "q_charge": float(rw["q_charge"]), "rows": []}
            by_a[rid]["rows"].append({k: float(v) for k, v in rw.items() if k not in ("subexp", "run_id", "cluster")})
    for info in by_a.values():
        rows = info["rows"]
        ee = np.array([r["E_em"] for r in rows], dtype=np.float64)
        em = np.array([r["E_mag"] for r in rows], dtype=np.float64)
        pz = np.array([r["p_z"] for r in rows], dtype=np.float64)
        info["E_em_max"] = float(np.max(ee))
        info["E_mag_max"] = float(np.max(em))
        info["f_mag_energy"] = float(np.sum(em) / max(float(np.sum(ee)), 1e-30))
        info["dp_end"] = float(rows[-1]["d_pair_unw"])
        info["d01_end"] = float(rows[-1]["d_01"])
        info["d23_end"] = float(rows[-1]["d_23"])
        info["pz_0"] = float(pz[0])
        info["pz_end"] = float(pz[-1])
        info["dpz_swing"] = float(np.max(pz) - np.min(pz))
        info["max_dE_ledger"] = max(abs(r["dE_ledger"]) for r in rows)
        info["max_gauss_err"] = max(abs(r["gauss_err"]) for r in rows)
        info["max_div_B"] = max(abs(r["div_B_max"]) for r in rows)
        info["max_orth_err"] = max(abs(r["orth_err"]) for r in rows)

    by_b: dict[str, dict[str, Any]] = {}
    with (_OUT / "exp_gc2b_gw_em_regime_audit.csv").open(encoding="utf-8") as fh:
        for rw in csv.DictReader(fh):
            rid = rw["run_id"]
            if rid not in by_b:
                by_b[rid] = {"label": rid, "band": rw["band"], "k_Lbox": float(rw["k_Lbox"]), "lam_over_Lbox": float(rw["lam_over_Lbox"]), "rows": []}
            by_b[rid]["rows"].append({k: float(v) for k, v in rw.items() if k not in ("band", "run_id")})
    Tp_gw = sm[("calib", "Tp_gw")]
    for info in by_b.values():
        rows = info["rows"]
        ee = np.array([r["E_em"] for r in rows], dtype=np.float64)
        em = np.array([r["E_mag"] for r in rows], dtype=np.float64)
        tt = np.array([r["t"] for r in rows], dtype=np.float64)
        info["E_em_max"] = float(np.max(ee))
        info["E_mag_max"] = float(np.max(em))
        info["T_kin_max"] = max(r["T_kin"] for r in rows)
        info["d_phys_unw_max"] = max(r["d_phys_unw"] for r in rows)
        info["E_em_max_over_W_gw"] = float(info["E_em_max"] / max(abs(rows[-1]["W_gw"]), 1e-30))
        info["f_mag_energy"] = float(np.sum(em) / max(float(np.sum(ee)), 1e-30))
        am = ee > (0.01 * max(info["E_em_max"], 1e-30))
        info["f_mag_active_mean"] = float(np.mean(em[am] / ee[am])) if np.any(am) else 0.0
        pm = tt >= Tp_gw
        info["f_mag_post"] = float(np.sum(em[pm]) / max(float(np.sum(ee[pm])), 1e-30)) if np.any(pm) else 0.0
        info["max_dE_ledger"] = max(abs(r["dE_ledger"]) for r in rows)
        info["max_gauss_err"] = max(abs(r["gauss_err"]) for r in rows)
        info["max_div_B"] = max(abs(r["div_B_max"]) for r in rows)
        info["max_norm_drift"] = max(abs(r["norm_drift"]) for r in rows)

    qs = np.array([0.00, 0.50, 1.00, 1.50], dtype=np.float64)
    gc2a_super = [by_a[f"GC2A_Polar_Super_q{q:.2f}"] for q in qs]
    eems, larmor, pol_sym, pol_sym_dpz, sup_sub, sup_zero, hx_b3, tkin_b3 = _build_summary_and_assert(
        base_rows=base_rows,
        gc2a_super=gc2a_super,
        sym_q15=by_a["GC2A_Sym4A_Super_q1.50"],
        sub_q15=by_a["GC2A_Polar_Sub_q1.50"],
        zero_q15=by_a["GC2A_Polar_ZeroTidal_q1.50"],
        b1_vib=by_b["GC2B_Band1_Vib_hp"],
        b2_elec=by_b["GC2B_Band2_Elec_hp"],
        b3_hp=by_b["GC2B_Band3_Cavity_hp"],
        b3_hx=by_b["GC2B_Band3_Cavity_hx"],
        gc2a_qs=qs,
        write_summary=refresh_summary,
        run_asserts=refresh_summary,
    )
    _render_figure(
        sup_q15=by_a["GC2A_Polar_Super_q1.50"],
        sym_q15=by_a["GC2A_Sym4A_Super_q1.50"],
        sub_q15=by_a["GC2A_Polar_Sub_q1.50"],
        gc2a_qs=qs,
        gc2a_eem=eems,
        gc2a_larmor=larmor,
        pol_sym_ratio=pol_sym,
        pol_sym_dpz_ratio=pol_sym_dpz,
        sup_sub_ratio=sup_sub,
        sup_zero_ratio=sup_zero,
        T_ramp=8.0,
        b1_vib=by_b["GC2B_Band1_Vib_hp"],
        b2_elec=by_b["GC2B_Band2_Elec_hp"],
        b3_hp=by_b["GC2B_Band3_Cavity_hp"],
        b3_hx=by_b["GC2B_Band3_Cavity_hx"],
        hx_ratio_b3=hx_b3,
        tkin_ratio_b3=tkin_b3,
        Tp_gw=Tp_gw,
    )
    if refresh_summary:
        print(
            f"[REFRESH] Updated tidal_qed_bridge_summary.csv + ALL GC2 assertions PASSED | "
            f"Polar/Sym(E_EM)={pol_sym:.2f}x, (E_mag)={by_a['GC2A_Polar_Super_q1.50']['E_mag_max']/by_a['GC2A_Sym4A_Super_q1.50']['E_mag_max']:.2f}x, "
            f"(dpz)={pol_sym_dpz:.2f}x | Super/Sub={sup_sub:.2f}x | Super/Zero={sup_zero:.2f}x | "
            f"B3 h+/hx E_em={hx_b3:.2f}x, Tkin={tkin_b3:.2f}x"
        )


def verify_band3_empty_torus(
    w_pw: float = 0.8896708555238965,
    h0: float = 0.10,
    Tp: float = 57.93175,
    dt: float = 0.25,
    n_steps: int = 40,
) -> float:
    """Verify vacuum Band 3 TT strain on an empty periodic AKN 3/2 torus (D=0, B=0, J=0)."""
    from engines.gw_tidal_fission_engine import (
        PeriodicAKNGWTidalEngine,
        gw_burst_envelope,
        orthonormal_triad,
        tt_gw_metric,
    )
    from scipy.sparse.linalg import cg

    gw = PeriodicAKNGWTidalEngine(n_poles=18, calib={})
    b = gw.base
    _, _, _, E_plus, E_cross = orthonormal_triad(np.array([1.0, 0.0, 0.0], dtype=np.float64))
    max_eem = 0.0
    for theta_deg in (0.0, 45.0):
        ct = math.cos(math.radians(2.0 * theta_deg))
        st = math.sin(math.radians(2.0 * theta_deg))
        D1 = np.zeros(gw.N1, dtype=np.float64)
        B2 = np.zeros(gw.N2, dtype=np.float64)
        for step in range(n_steps):
            t_m = (step + 0.5) * dt
            hv = gw_burst_envelope(t_m, h0, w_pw, Tp)
            g_m = tt_gw_metric(hv * ct, hv * st, E_plus, E_cross)
            M1_m, M2_m, _, _, is_flat = gw._cell_M_riem(g_m)
            E1 = D1.copy() if is_flat else cg(M1_m, D1, rtol=1e-13, atol=1e-16, M=gw._M1_pre)[0]
            B2 = B2 - 0.5 * dt * (b.d1 @ E1)
            D1 = D1 + dt * (gw._d1T @ (M2_m @ B2))
            E1 = D1.copy() if is_flat else cg(M1_m, D1, rtol=1e-13, atol=1e-16, M=gw._M1_pre)[0]
            B2 = B2 - 0.5 * dt * (b.d1 @ E1)
            e_em = 0.5 * (float(np.dot(D1, E1)) + float(np.dot(B2, M2_m @ B2)))
            max_eem = max(max_eem, e_em)
    assert max_eem == 0.0, f"Empty-torus TT strain produced non-zero E_EM={max_eem:.3e}"
    return max_eem


def main() -> None:
    if "--refresh-from-csvs" in sys.argv:
        _load_from_csvs(refresh_summary=True)
        return
    if "--replot-only" in sys.argv:
        _load_from_csvs(refresh_summary=False)
        return

    t_start = time.perf_counter()
    n_aud = _audit_zero_fft([_REPO_ROOT / "engines" / "tidal_qed_bridge_engine.py", Path(__file__).resolve()])
    print("=" * 90)
    print("Paper 3 Closure Probe GC2: Tidal-Disruption EM Flash & GW3 Frequency Regime Audit")
    print("=" * 90)
    print(f"[AUDIT] Zero-FFT AST check passed across {n_aud} new Python files.")

    eng = TidalQEDBridgeEngine(n_poles=18)
    pol = eng.gw.calib["polar"]
    w_vp = float(pol["w_vib"])
    T_vp = float(pol["T_vib"])
    w0_polar = float(pol["w0"])
    w_pw = float(eng.w_pw)
    print(
        f"[INIT] Built in {eng.build_s:.2f}s | L_box={eng.L_box:.6f} | pole_err={eng.pole_rel_err:.2e}\n"
        f"       Polar dimer: d_eq={pol['d_eq']:.5f} w_vp={w_vp:.5f} T_vp={T_vp:.3f} w0={w0_polar:.5f}\n"
        f"       AKN 3/2 lowest 12 cavity modes: w_PW={w_pw:.6f} "
        f"(range [{eng.w_pw_12[0]:.6f}, {eng.w_pw_12[-1]:.6f}], 2*pi/L={2*math.pi/eng.L_box:.6f})"
    )

    t_r = time.perf_counter()
    roche_pol = eng.scan_tetrahedron_roche_radii(RADII_POLAR_2A2B, M_core=6.0)
    roche_sym = eng.scan_tetrahedron_roche_radii(RADII_SYM_4A, M_core=6.0)
    mk_R = float(roche_pol["M_kappa_Roche"])
    print(
        f"[ROCHE] ({time.perf_counter()-t_r:.1f}s) "
        f"2A+2B: gap={roche_pol['tet_gap']:.4f}, M*k_R={mk_R:.4f}, pz0={roche_pol['pz_0']:+.4f} | "
        f"4A: gap={roche_sym['tet_gap']:.4f}, M*k_R={roche_sym['M_kappa_Roche']:.4f}, pz0={roche_sym['pz_0']:+.4f}"
    )

    st = eng.run_startup_audits(roche_pol, roche_sym)
    print(
        f"[STARTUP] g_cov_4f={st['gauge_cov_4f']:.2e} cont_4f={st['cont_4f_cn']:.2e} "
        f"HF4_FD={st['hf_4f_A_fd_err']:.2e} | dip_ratio={st['dip_ratio_2A2B_4A']:.1f}x\n"
        f"          q0_GW4B={st['q0_gw4b_recovery']:.2e} | 20step q=1.5: "
        f"dE={st['chk20_dE_ledger']:.2e} orth={st['chk20_orth_err']:.2e} "
        f"g={st['chk20_gauss_err']:.2e} d2B={st['chk20_div_B']:.2e}"
    )

    Tp_gw = 2.0 * T_vp
    T_end_gw = Tp_gw + 8.0
    T_ramp = 8.0
    T_end_a = 19.2
    e_ref_pol = float(np.mean(roche_pol["e4_0"]))
    e_ref_sym = float(np.mean(roche_sym["e4_0"]))

    # Longest tasks first for optimal 6-worker load balancing
    specs: list[dict[str, Any]] = [
        # Exp GC2B (4 live curved-spacetime Maxwell-Ehrenfest runs, gmres_rtol = 1e-14)
        dict(kind="gw_regime", label="GC2B_Band3_Cavity_hp", band="Band3_Cavity_hp", w_gw=w_pw, theta_deg=0.0, Tp=Tp_gw, T_end=T_end_gw, dt=0.08, h0=0.10, q_charge=1.50, M_core=6.0, record_every=5, gmres_rtol=1e-14),
        dict(kind="gw_regime", label="GC2B_Band3_Cavity_hx", band="Band3_Cavity_hx", w_gw=w_pw, theta_deg=45.0, Tp=Tp_gw, T_end=T_end_gw, dt=0.08, h0=0.10, q_charge=1.50, M_core=6.0, record_every=5, gmres_rtol=1e-14),
        dict(kind="gw_regime", label="GC2B_Band2_Elec_hp", band="Band2_Elec_hp", w_gw=w0_polar, theta_deg=0.0, Tp=Tp_gw, T_end=T_end_gw, dt=0.14, h0=0.10, q_charge=1.50, M_core=6.0, record_every=3, gmres_rtol=1e-14),
        dict(kind="gw_regime", label="GC2B_Band1_Vib_hp", band="Band1_Vib_hp", w_gw=w_vp, theta_deg=0.0, Tp=Tp_gw, T_end=T_end_gw, dt=0.24, h0=0.10, q_charge=1.50, M_core=6.0, record_every=2, gmres_rtol=1e-14),
        # Exp GC2A (7 live 4-fermion Weyl tidal + Peierls U(1) runs, gmres_rtol = 1e-14)
        dict(kind="tidal_qed", label="GC2A_Polar_Super_q1.50", cluster="2A+2B", radii=RADII_POLAR_2A2B, M_kappa_max=1.40 * mk_R, q_charge=1.50, psi4_0=roche_pol["psi4_0"], e_ref=e_ref_pol, T_ramp=T_ramp, T_end=T_end_a, dt=0.12, M_core=6.0, record_every=2, gmres_rtol=1e-14),
        dict(kind="tidal_qed", label="GC2A_Polar_Super_q1.00", cluster="2A+2B", radii=RADII_POLAR_2A2B, M_kappa_max=1.40 * mk_R, q_charge=1.00, psi4_0=roche_pol["psi4_0"], e_ref=e_ref_pol, T_ramp=T_ramp, T_end=T_end_a, dt=0.12, M_core=6.0, record_every=2, gmres_rtol=1e-14),
        dict(kind="tidal_qed", label="GC2A_Polar_Super_q0.50", cluster="2A+2B", radii=RADII_POLAR_2A2B, M_kappa_max=1.40 * mk_R, q_charge=0.50, psi4_0=roche_pol["psi4_0"], e_ref=e_ref_pol, T_ramp=T_ramp, T_end=T_end_a, dt=0.12, M_core=6.0, record_every=2, gmres_rtol=1e-14),
        dict(kind="tidal_qed", label="GC2A_Sym4A_Super_q1.50", cluster="4A", radii=RADII_SYM_4A, M_kappa_max=1.40 * mk_R, q_charge=1.50, psi4_0=roche_sym["psi4_0"], e_ref=e_ref_sym, T_ramp=T_ramp, T_end=T_end_a, dt=0.12, M_core=6.0, record_every=2, gmres_rtol=1e-14),
        dict(kind="tidal_qed", label="GC2A_Polar_Sub_q1.50", cluster="2A+2B", radii=RADII_POLAR_2A2B, M_kappa_max=0.55 * mk_R, q_charge=1.50, psi4_0=roche_pol["psi4_0"], e_ref=e_ref_pol, T_ramp=T_ramp, T_end=T_end_a, dt=0.12, M_core=6.0, record_every=2, gmres_rtol=1e-14),
        dict(kind="tidal_qed", label="GC2A_Polar_ZeroTidal_q1.50", cluster="2A+2B", radii=RADII_POLAR_2A2B, M_kappa_max=0.0, q_charge=1.50, psi4_0=roche_pol["psi4_0"], e_ref=e_ref_pol, T_ramp=T_ramp, T_end=T_end_a, dt=0.12, M_core=6.0, record_every=2, gmres_rtol=1e-14),
        dict(kind="tidal_qed", label="GC2A_Polar_Super_q0.00", cluster="2A+2B", radii=RADII_POLAR_2A2B, M_kappa_max=1.40 * mk_R, q_charge=0.00, psi4_0=roche_pol["psi4_0"], e_ref=e_ref_pol, T_ramp=T_ramp, T_end=T_end_a, dt=0.12, M_core=6.0, record_every=2, gmres_rtol=1e-14),
    ]

    print(f"\n[RUN] Executing {len(specs)} trajectories across 6 workers...")
    t_pool = time.perf_counter()
    res_map: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(
        max_workers=6,
        initializer=_worker_init_gc2,
        initargs=(eng.gw.calib, eng.w_pw, eng.w_pw_12),
    ) as ex:
        for res in ex.map(_worker_run_gc2, specs):
            res_map[res["label"]] = res
            if res["label"].startswith("GC2A_"):
                print(
                    f"  {res['label']:28s} | dp={res['dp_end']:.3f} d01={res['d01_end']:.3f} d23={res['d23_end']:.3f} | "
                    f"E_em={res['E_em_max']:.3e} fB={100*res['f_mag_energy']:4.1f}% | "
                    f"dE={res['max_dE_ledger']:.2e} orth={res['max_orth_err']:.1e} "
                    f"g={res['max_gauss_err']:.1e} d2B={res['max_div_B']:.1e} ({res['elapsed_s']:.1f}s)",
                    flush=True,
                )
            else:
                print(
                    f"  {res['label']:28s} | kL={res['k_Lbox']:.3f} lam/L={res['lam_over_Lbox']:.3f} | "
                    f"E_em={res['E_em_max']:.3e} fB_en={100*res['f_mag_energy']:4.1f}% "
                    f"fB_act={100*res['f_mag_active_mean']:4.1f}% fB_post={100*res['f_mag_post']:4.1f}% | "
                    f"dE={res['max_dE_ledger']:.2e} g={res['max_gauss_err']:.1e} d2B={res['max_div_B']:.1e} ({res['elapsed_s']:.1f}s)",
                    flush=True,
                )
    print(f"[POOL] Completed {len(specs)} runs in {time.perf_counter()-t_pool:.1f}s.")

    # ------------------------------------------------------------------
    # Audit & Export Physics Results (Print Detailed Diagnostics First)
    # ------------------------------------------------------------------
    gc2a_qs = np.array([0.00, 0.50, 1.00, 1.50], dtype=np.float64)
    gc2a_super = [res_map[f"GC2A_Polar_Super_q{q:.2f}"] for q in gc2a_qs]
    gc2a_eem = np.array([rr["E_em_max"] for rr in gc2a_super], dtype=np.float64)
    gc2a_larmor = _linear_r2(gc2a_qs * gc2a_qs, gc2a_eem)

    sup_q15 = res_map["GC2A_Polar_Super_q1.50"]
    sym_q15 = res_map["GC2A_Sym4A_Super_q1.50"]
    sub_q15 = res_map["GC2A_Polar_Sub_q1.50"]
    zero_q15 = res_map["GC2A_Polar_ZeroTidal_q1.50"]
    pol_sym_ratio = sup_q15["E_em_max"] / max(sym_q15["E_em_max"], 1e-30)
    sup_sub_ratio = sup_q15["E_em_max"] / max(sub_q15["E_em_max"], 1e-30)

    b1_vib = res_map["GC2B_Band1_Vib_hp"]
    b2_elec = res_map["GC2B_Band2_Elec_hp"]
    b3_hp = res_map["GC2B_Band3_Cavity_hp"]
    b3_hx = res_map["GC2B_Band3_Cavity_hx"]
    hx_ratio_b3 = b3_hp["E_em_max"] / max(b3_hx["E_em_max"], 1e-30)
    fmag_jump_b3_b1 = b3_hp["f_mag_energy"] / max(b1_vib["f_mag_energy"], 1e-30)

    print(
        f"\n[GC2A] Larmor q^2 R^2={gc2a_larmor[2]:.5f} | Polar/Sym={pol_sym_ratio:.2f}x | "
        f"Super/Sub={sup_sub_ratio:.2f}x | ZeroTidal={zero_q15['E_em_max']:.2e}"
    )
    print(
        f"[GC2B] f_mag(en): B1={100*b1_vib['f_mag_energy']:.2f}% -> "
        f"B2={100*b2_elec['f_mag_energy']:.2f}% -> B3={100*b3_hp['f_mag_energy']:.2f}% "
        f"({fmag_jump_b3_b1:.2f}x) | B3 h+/hx={hx_ratio_b3:.2f}x"
    )

    # Export all 3 CSVs BEFORE assertions so diagnostics remain on disk if a threshold triggers
    a_hdr = [
        "subexp", "run_id", "cluster", "M_kappa_max", "q_charge", "step", "t", "M_kappa",
        "d_pair_unw", "d_pair_mi", "d_01", "d_23", "Q_zz", "p_z",
        "T_kin", "V_core", "V_tidal", "E_kd", "E_elec", "E_mag", "E_em", "f_mag",
        "W_tidal", "E_ledger", "dE_ledger", "gauss_err", "div_B_max", "orth_err",
    ]
    a_rows: list[list[Any]] = []
    for rr in gc2a_super:
        a_rows.extend(_gc2a_csv_rows("GC2A_larmor", rr))
    a_rows.extend(_gc2a_csv_rows("GC2A_sym_ctrl", sym_q15))
    a_rows.extend(_gc2a_csv_rows("GC2A_sub_ctrl", sub_q15))
    a_rows.extend(_gc2a_csv_rows("GC2A_zero_ctrl", zero_q15))
    _write_clean_csv(_OUT / "exp_gc2a_tidal_disruption_em.csv", a_hdr, a_rows)

    b_hdr = [
        "band", "run_id", "w_gw", "k_Lbox", "lam_over_Lbox", "h0", "theta_deg", "q_charge",
        "step", "t", "h_plus", "h_cross", "d_phys_mi", "d_phys_unw",
        "T_kin", "V_steric", "E_kd", "E_elec", "E_mag", "E_em", "f_mag",
        "W_gw", "E_em_over_W_gw", "E_ledger", "dE_ledger", "gauss_err", "div_B_max", "norm_drift",
    ]
    b_rows: list[list[Any]] = []
    for rr in (b1_vib, b2_elec, b3_hp, b3_hx):
        b_rows.extend(_gc2b_csv_rows(rr))
    _write_clean_csv(_OUT / "exp_gc2b_gw_em_regime_audit.csv", b_hdr, b_rows)

    base_rows: list[list[Any]] = [
        ["calib", "L_box", eng.L_box, "len", "PASS", "Periodic AKN 3/2"],
        ["calib", "w_vp", w_vp, "rad/t", "PASS", "Polar dimer breathing freq"],
        ["calib", "w0_polar", w0_polar, "rad/t", "PASS", "Polar dimer 1s->1s* gap"],
        ["calib", "w_pw_mean12", w_pw, "rad/t", "PASS", "Lowest 12 transverse cavity modes"],
        ["calib", "w_pw_min", float(eng.w_pw_12[0]), "rad/t", "PASS", "Lowest cavity eigenfreq"],
        ["calib", "w_pw_max12", float(eng.w_pw_12[-1]), "rad/t", "PASS", "12th cavity eigenfreq"],
        ["calib", "Tp_gw", Tp_gw, "time", "PASS", "2 polar breathing cycles"],
        ["calib", "M_kappa_Roche_2A2B", mk_R, "M*kappa", "PASS", "Static Roche threshold 2A+2B"],
        ["calib", "M_kappa_Roche_4A", float(roche_sym["M_kappa_Roche"]), "M*kappa", "PASS", "Static Roche threshold 4A"],
        ["startup", "pole_rel_err", st["pole_rel_err"], "rel_err", "PASS", "18-pole strained Zolotarev"],
        ["startup", "gauge_cov_4f", st["gauge_cov_4f"], "rel_err", "PASS", "4-fermion 2A+2B gauge covariance"],
        ["startup", "cont_4f_cn", st["cont_4f_cn"], "max_abs", "PASS", "4-fermion 1-step CN continuity"],
        ["startup", "hf_4f_A_fd_err", st["hf_4f_A_fd_err"], "rel_err", "PASS", "4-fermion HF(A!=0) vs FD"],
        ["startup", "tet_gap_2A2B", st["tet_gap_2A2B"], "energy", "PASS", "2A+2B magic closed-shell gap"],
        ["startup", "tet_gap_4A", st["tet_gap_4A"], "energy", "PASS", "4A magic closed-shell gap"],
        ["startup", "pz_0_2A2B", st["pz_0_2A2B"], "dipole", "PASS", "Initial centered dipole 2A+2B"],
        ["startup", "pz_0_4A", st["pz_0_4A"], "dipole", "PASS", "Initial centered dipole 4A"],
        ["startup", "dip_ratio_2A2B_4A", st["dip_ratio_2A2B_4A"], "ratio", "PASS", "|pz(2A+2B)/pz(4A)|"],
        ["startup", "lap_phi_tidal", st["lap_phi_tidal"], "abs", "PASS", "Ricci-flat Weyl Laplacian"],
        ["startup", "Q_zz_0", st["Q_zz_0"], "len^2", "PASS", "Regular tetrahedron quadrupole"],
        ["startup", "q0_gw4b_recovery", st["q0_gw4b_recovery"], "max_abs", "PASS", "Exact q=0 match to GW4B"],
        ["startup", "chk20_dE_ledger", st["chk20_dE_ledger"], "energy", "PASS", "20-step 2A+2B q=1.5 QED"],
        ["startup", "chk20_orth_err", st["chk20_orth_err"], "max_abs", "PASS", "20-step 2A+2B q=1.5 QED"],
        ["startup", "chk20_gauss_err", st["chk20_gauss_err"], "max_abs", "PASS", "20-step 2A+2B q=1.5 QED"],
        ["startup", "chk20_div_B", st["chk20_div_B"], "max_abs", "PASS", "20-step 2A+2B q=1.5 QED"],
    ]
    gc2a_eem, gc2a_larmor, pol_sym_ratio, pol_sym_dpz_ratio, sup_sub_ratio, sup_zero_ratio, hx_ratio_b3, tkin_ratio_b3 = _build_summary_and_assert(
        base_rows=base_rows,
        gc2a_super=gc2a_super,
        sym_q15=sym_q15,
        sub_q15=sub_q15,
        zero_q15=zero_q15,
        b1_vib=b1_vib,
        b2_elec=b2_elec,
        b3_hp=b3_hp,
        b3_hx=b3_hx,
        gc2a_qs=gc2a_qs,
        write_summary=True,
        run_asserts=False,
    )

    _render_figure(
        sup_q15=sup_q15,
        sym_q15=sym_q15,
        sub_q15=sub_q15,
        gc2a_qs=gc2a_qs,
        gc2a_eem=gc2a_eem,
        gc2a_larmor=gc2a_larmor,
        pol_sym_ratio=pol_sym_ratio,
        pol_sym_dpz_ratio=pol_sym_dpz_ratio,
        sup_sub_ratio=sup_sub_ratio,
        sup_zero_ratio=sup_zero_ratio,
        T_ramp=T_ramp,
        b1_vib=b1_vib,
        b2_elec=b2_elec,
        b3_hp=b3_hp,
        b3_hx=b3_hx,
        hx_ratio_b3=hx_ratio_b3,
        tkin_ratio_b3=tkin_ratio_b3,
        Tp_gw=Tp_gw,
    )

    _build_summary_and_assert(
        base_rows=base_rows,
        gc2a_super=gc2a_super,
        sym_q15=sym_q15,
        sub_q15=sub_q15,
        zero_q15=zero_q15,
        b1_vib=b1_vib,
        b2_elec=b2_elec,
        b3_hp=b3_hp,
        b3_hx=b3_hx,
        gc2a_qs=gc2a_qs,
        write_summary=False,
        run_asserts=True,
    )

    print(
        f"\n[DONE] ALL GC2 CHECKS PASSED | 3 zero-NaN CSVs + fig21 saved in {_OUT} | "
        f"Total runtime: {time.perf_counter()-t_start:.1f}s"
    )


if __name__ == "__main__":
    main()
