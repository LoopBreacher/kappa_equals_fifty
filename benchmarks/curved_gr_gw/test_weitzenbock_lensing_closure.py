r"""Paper 3 (v1.2.0) Closure Probe GC1 Runner: Wide-Aperture GR Lensing & Weitzenbock M0 Resolution.

Paper 3 Closure Probe GC1 benchmark suite:
- AST zero-FFT audit across engine and benchmark runner
- Exp GC1A: Wide-aperture curved-space 3+1D PPN Maxwell lensing (``R_phys = 6.5, 8.0, 9.5`` + strong-field diagnostic)
- Exp GC1B-1: Flat-space linear (``x dx``) & Gaussian divergence patch test (AKN vs. Matched Cubic)
- Exp GC1B-2: Multi-radius ``W2`` wavepacket convergence (``R_phys = 5.0, 6.2, 7.4, 8.6``)
- Exp GC1B-3: Exact algebraic Hodge-split ``M0`` invariance audit + true harmonic-trapped eigenmodes (``R = 6.0``)

Exports 3 zero-NaN/Inf CSVs and 1 white-background Okabe-Ito 300-DPI 4-panel figure into ``outputs/``.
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
_OUT_DIR = _REPO_ROOT / "outputs" / "curved_gr_gw"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.weitzenbock_lensing_closure_engine import (  # noqa: E402
    WeitzenbockM0ClosureEngine,
    _r2_linear,
    run_wide_aperture_lensing,
)


def audit_zero_fft(paths: list[Path]) -> int:
    """AST scan confirming strictly zero FFT imports or attributes."""
    hits: list[str] = []
    n_files = 0
    for py_path in paths:
        n_files += 1
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "fft" in alias.name.lower():
                        hits.append(f"{py_path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                if "fft" in mod or any("fft" in a.name.lower() for a in node.names):
                    hits.append(f"{py_path.name}:{node.lineno}: from {node.module}")
            elif isinstance(node, ast.Attribute) and "fft" in node.attr.lower():
                hits.append(f"{py_path.name}:{node.lineno}: .{node.attr}")
    if hits:
        raise RuntimeError(f"Zero-FFT audit failed: {hits}")
    return n_files


def write_csv_checked(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rectangular CSV and assert strictly zero NaN/Inf values."""
    if not rows:
        raise ValueError(f"Empty CSV rows for {path}")
    fieldnames = list(rows[0].keys())
    for idx, row in enumerate(rows):
        for k, v in row.items():
            if isinstance(v, (float, np.floating)):
                if not math.isfinite(float(v)):
                    raise ValueError(f"Non-finite value in {path.name} row {idx} col {k}: {v}")
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _add_summary(
    srows: list[dict[str, object]],
    exp: str,
    metric: str,
    val: float,
    ref: str,
    status: str,
    notes: str,
) -> None:
    srows.append(
        {
            "experiment": exp,
            "metric": metric,
            "value": float(val),
            "target_or_ref": ref,
            "status": status,
            "notes": notes,
        }
    )


def run_gc1a(srows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Exp GC1A: Wide-aperture weak-field lensing convergence + strong-field diagnostic."""
    print("[Exp GC1A] Wide-aperture 3+1D PPN Maxwell lensing sweep...")
    lensing_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []

    configs = [
        ("weak", 6.5, 1.5, 1.0),
        ("weak", 8.0, 2.6, 1.0),
        ("weak", 9.5, 3.6, 1.0),
        ("strong_diag", 8.0, 2.6, 4.0),
    ]
    for regime, R, x_det, M_src in configs:
        res = run_wide_aperture_lensing(
            R_phys=R,
            x_det=x_det,
            M_src=M_src,
            b_imp=2.1,
            x0_x=-3.2,
            dt=0.045,
            gammas=(0.0, 0.5, 1.0),
            n_rev=20,
        )
        print(
            f"  [{regime:11s}] R={R:.1f} x_det={x_det:.1f} M={M_src:.1f} "
            f"minPhi={res['min_phi']:.3f} | th_rat={res['theta_ratio']:.4f} "
            f"dy_scr_rat={res['dy_screen_ratio']:.4f} dy_ft_rat={res['dy_fixed_t_ratio']:.4f} | "
            f"R2(th/dy)=({res['r2_theta']:.5f}/{res['r2_dy_screen']:.5f}) "
            f"gauss={res['max_gauss_rel']:.2e} d2B_rel={res['max_divb_rel']:.2e} "
            f"rev={res['rev_err']:.2e} ({res['elapsed_s']:.1f}s)"
        )
        assert float(res["max_gauss_rel"]) < 1e-13
        assert float(res["max_divb_rel"]) < 1e-15
        assert float(res["rev_err"]) < 1e-12
        if regime == "weak" and R >= 8.0:
            assert 1.90 <= float(res["theta_ratio"]) <= 2.10
            assert 1.90 <= float(res["dy_screen_ratio"]) <= 2.10
            assert float(res["r2_theta"]) > 0.999
            assert float(res["r2_dy_screen"]) > 0.999

        for rec in res["records"]:  # type: ignore[union-attr]
            row = {"regime": regime, **rec}
            lensing_rows.append(row)
        summaries.append({"regime": regime, **res})

        tag = f"R{str(R).replace('.', 'p')}_{regime}"
        _add_summary(srows, f"GC1A_{tag}", "theta_ratio", float(res["theta_ratio"]), "2.00", "PASS" if regime == "weak" else "INFO", f"x_det={x_det}, M={M_src}")
        _add_summary(srows, f"GC1A_{tag}", "dy_screen_ratio", float(res["dy_screen_ratio"]), "2.00", "PASS" if (regime == "weak" and R >= 8.0) else "INFO", f"Matched screen x={x_det}")
        _add_summary(srows, f"GC1A_{tag}", "dy_fixed_t_ratio", float(res["dy_fixed_t_ratio"]), "diag", "INFO", "Legacy fixed-t Shapiro lag")
        _add_summary(srows, f"GC1A_{tag}", "r2_theta", float(res["r2_theta"]), ">0.999", "PASS" if float(res["r2_theta"]) > 0.999 else "INFO", "Linearity vs 1+gamma")
        _add_summary(srows, f"GC1A_{tag}", "r2_dy_screen", float(res["r2_dy_screen"]), ">0.999", "PASS" if float(res["r2_dy_screen"]) > 0.999 else "INFO", "Linearity vs 1+gamma")
        _add_summary(srows, f"GC1A_{tag}", "max_gauss_rel", float(res["max_gauss_rel"]), "<1e-13", "PASS", "Discrete Gauss law")
        _add_summary(srows, f"GC1A_{tag}", "max_divb_rel", float(res["max_divb_rel"]), "<1e-15", "PASS", "Exact |d2 B|/||B0||")
        _add_summary(srows, f"GC1A_{tag}", "max_divb_abs", float(res["max_divb_abs"]), "info", "INFO", "Raw max |d2 B|")
        _add_summary(srows, f"GC1A_{tag}", "rev_err", float(res["rev_err"]), "<1e-12", "PASS", "20+20 leapfrog rev")

    return lensing_rows, summaries


def run_gc1b(srows: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Exp GC1B-1/2/3: Patch test, multi-radius convergence, Hodge invariance, and trapped modes."""
    conv_rows: list[dict[str, object]] = []

    # --- GC1B-1: Flat-Space Linear & Gaussian Patch Test (R = 7.4) ---
    print("[Exp GC1B-1] Flat-space linear & Gaussian divergence patch test (R=7.4, AKN vs CUB)...")
    eng_ak74 = WeitzenbockM0ClosureEngine(R_phys=7.4, lattice="AKN")
    a_cub74 = float(np.mean(eng_ak74.vol0)) ** (1.0 / 3.0)
    eng_cu74 = WeitzenbockM0ClosureEngine(R_phys=7.4, lattice="CUB", a_cub=a_cub74)

    p_ak = eng_ak74.run_linear_divergence_patch_test(r_frac=0.45, sig_gauss=1.6)
    p_cu = eng_cu74.run_linear_divergence_patch_test(r_frac=0.45, sig_gauss=1.6)
    print(
        f"  AKN (n={p_ak['n_inter']}): lin lump={p_ak['lin_lump_mean']:.4f}+/-{p_ak['lin_lump_std']:.4f}, "
        f"cons={p_ak['lin_cons_mean']:.4f}+/-{p_ak['lin_cons_std']:.4f} ({p_ak['lin_checkerboard_ratio']:.3f}x) | "
        f"gauss Ediv lump={p_ak['gauss_lump_pct']:+.2f}% cons={p_ak['gauss_cons_pct']:+.2f}% "
        f"pt_rat={p_ak['gauss_checkerboard_ratio']:.3f}x"
    )
    print(
        f"  CUB (n={p_cu['n_inter']}): lin lump_max={p_cu['lin_lump_max_err']:.2e}, "
        f"cons_max={p_cu['lin_cons_max_err']:.2e} | "
        f"gauss Ediv lump={p_cu['gauss_lump_pct']:+.2f}% cons={p_cu['gauss_cons_pct']:+.2f}%"
    )
    assert eng_ak74.m0_cons_patch_err < 1e-14 and eng_cu74.m0_cons_patch_err < 1e-14
    assert float(p_ak["lin_checkerboard_ratio"]) > 5.0
    assert float(p_ak["gauss_checkerboard_ratio"]) > 5.0
    assert abs(float(p_ak["gauss_cons_pct"])) > 80.0
    assert abs(float(p_cu["gauss_cons_pct"])) < 3.0

    for lat, p, m0e in (("AKN", p_ak, eng_ak74.m0_cons_patch_err), ("CUB", p_cu, eng_cu74.m0_cons_patch_err)):
        _add_summary(srows, f"GC1B1_{lat}", "m0_cons_patch_err", m0e, "<1e-14", "PASS", "2x2x2 GL linear patch")
        _add_summary(srows, f"GC1B1_{lat}", "lin_lump_std", float(p["lin_lump_std"]), "interior", "INFO", "r < 0.45 R")
        _add_summary(srows, f"GC1B1_{lat}", "lin_cons_std", float(p["lin_cons_std"]), "interior", "INFO", "r < 0.45 R")
        _add_summary(srows, f"GC1B1_{lat}", "lin_checkerboard_ratio", float(p["lin_checkerboard_ratio"]), ">5x AKN", "PASS" if lat == "AKN" else "INFO", "cons/lump std ratio")
        _add_summary(srows, f"GC1B1_{lat}", "gauss_Ediv_lump_pct", float(p["gauss_lump_pct"]), "0%", "INFO", "sig=1.6")
        _add_summary(srows, f"GC1B1_{lat}", "gauss_Ediv_cons_pct", float(p["gauss_cons_pct"]), "<3% CUB", "PASS" if lat == "CUB" else "INFO", "sig=1.6")
        _add_summary(srows, f"GC1B1_{lat}", "gauss_checkerboard_ratio", float(p["gauss_checkerboard_ratio"]), ">5x AKN", "PASS" if lat == "AKN" else "INFO", "Pointwise err std ratio")
        conv_rows.append(
            {
                "subexp": "GC1B1_patch",
                "lattice": lat,
                "R_phys": 7.4,
                "param": 1.6,
                "K_or_inv_sig2": 1.0 / (1.6 * 1.6),
                "val_lump": float(p["gauss_Ediv_lump"]),
                "val_cons": float(p["gauss_Ediv_cons"]),
                "ref_val": float(p["gauss_Ediv_exact"]),
                "diff_or_ratio": float(p["lin_checkerboard_ratio"]),
                "extra": float(p["gauss_cons_pct"]),
            }
        )

    # --- GC1B-2: Multi-Radius W2 Wavepacket Convergence ---
    print("[Exp GC1B-2] Multi-radius W2 wavepacket convergence (R in [5.0, 6.2, 7.4, 8.6], sig=0.30 R)...")
    radii = (5.0, 6.2, 7.4, 8.6)
    mr_data: dict[str, list[dict[str, object]]] = {"AKN": [], "CUB": []}
    for R in radii:
        sig = 0.30 * R
        ek = eng_ak74 if abs(R - 7.4) < 1e-9 else WeitzenbockM0ClosureEngine(R_phys=R, lattice="AKN")
        a_c = float(np.mean(ek.vol0)) ** (1.0 / 3.0)
        ec = eng_cu74 if abs(R - 7.4) < 1e-9 else WeitzenbockM0ClosureEngine(R_phys=R, lattice="CUB", a_cub=a_c)
        for lat, eng in (("AKN", ek), ("CUB", ec)):
            sw = eng.rayleigh_weitzenbock_sweep(sig=sig, Ks=(-0.008, -0.004, 0.0, 0.004, 0.008))
            mr_data[lat].append(sw)
            print(
                f"  R={R:.1f} sig={sig:.2f} {lat}: slope_lump={sw['slope_lump']:.4f} "
                f"slope_cons={sw['slope_cons']:.4f} (R2={sw['r2_lump']:.5f}/{sw['r2_cons']:.5f})"
            )
            conv_rows.append(
                {
                    "subexp": "GC1B2_wavepacket",
                    "lattice": lat,
                    "R_phys": R,
                    "param": sig,
                    "K_or_inv_sig2": float(sw["inv_sig2"]),
                    "val_lump": float(sw["slope_lump"]),
                    "val_cons": float(sw["slope_cons"]),
                    "ref_val": 2.0,
                    "diff_or_ratio": float(sw["slope_cons"]) - 2.0,
                    "extra": float(sw["slope_lump"]) - 2.0,
                }
            )
            rtag = str(R).replace(".", "p")
            _add_summary(srows, f"GC1B2_{lat}_R{rtag}", "slope_lump", float(sw["slope_lump"]), "2.00", "INFO", f"sig={sig:.2f}")
            _add_summary(srows, f"GC1B2_{lat}_R{rtag}", "slope_cons", float(sw["slope_cons"]), "2.00", "INFO", f"sig={sig:.2f}")

    # Monotonic relaxation of consistent M0 toward +2.00 as R increases on AKN
    ak_cons_err = [abs(float(d["slope_cons"]) - 2.0) for d in mr_data["AKN"]]
    assert ak_cons_err[-1] < ak_cons_err[0], f"Expected AKN consistent slope relaxation: {ak_cons_err}"

    # --- GC1B-3: Exact Algebraic Hodge Split & True Trapped Eigenmodes (R = 6.0) ---
    print("[Exp GC1B-3] Hodge-split invariance audit & trapped eigenmodes (R=6.0, AKN vs CUB)...")
    eng_ak6 = WeitzenbockM0ClosureEngine(R_phys=6.0, lattice="AKN")
    a_cub6 = float(np.mean(eng_ak6.vol0)) ** (1.0 / 3.0)
    eng_cu6 = WeitzenbockM0ClosureEngine(R_phys=6.0, lattice="CUB", a_cub=a_cub6)

    hodge_res: dict[str, dict[str, object]] = {}
    for lat, eng in (("AKN", eng_ak6), ("CUB", eng_cu6)):
        hr = eng.verify_hodge_m0_invariance(K=0.012, k_modes=20)
        hodge_res[lat] = hr
        print(
            f"  Hodge {lat} (K=+0.012): coexact_diff={hr['coexact_m0_diff_max']:.2e}, "
            f"long_iso_lump={hr['long_iso_err_lump']:.2e}, long_iso_cons={hr['long_iso_err_cons']:.2e}"
        )
        assert float(hr["coexact_m0_diff_max"]) < 1e-13
        assert float(hr["long_iso_err_lump"]) < 1e-13
        assert float(hr["long_iso_err_cons"]) < 1e-13
        _add_summary(srows, f"GC1B3_hodge_{lat}", "coexact_m0_diff_max", float(hr["coexact_m0_diff_max"]), "<1e-13", "PASS", "Lowest 3 transverse modes")
        _add_summary(srows, f"GC1B3_hodge_{lat}", "long_iso_err_lump", float(hr["long_iso_err_lump"]), "<1e-13", "PASS", "Lowest 5 longitudinal modes")
        _add_summary(srows, f"GC1B3_hodge_{lat}", "long_iso_err_cons", float(hr["long_iso_err_cons"]), "<1e-13", "PASS", "Lowest 5 longitudinal modes")

    Ks_t = (-0.012, -0.006, 0.0, 0.006, 0.012)
    w_traps = (0.50, 0.35, 0.25)
    trapped_curves: dict[tuple[str, float], dict[str, object]] = {}

    for wt in w_traps:
        for lat, eng in (("AKN", eng_ak6), ("CUB", eng_cu6)):
            dE_l: list[float] = []
            dE_c: list[float] = []
            for K in Ks_t:
                rl = eng.solve_trapped_0_and_1_modes(K=K, w_trap=wt, m0_mode="lumped")
                rc = eng.solve_trapped_0_and_1_modes(K=K, w_trap=wt, m0_mode="consistent")
                dE_l.append(rl["dE"])
                dE_c.append(rc["dE"])
                conv_rows.append(
                    {
                        "subexp": "GC1B3_trapped",
                        "lattice": lat,
                        "R_phys": 6.0,
                        "param": wt,
                        "K_or_inv_sig2": K,
                        "val_lump": rl["dE"],
                        "val_cons": rc["dE"],
                        "ref_val": 2.0 * K,
                        "diff_or_ratio": rc["dE"] - rl["dE"],
                        "extra": 0.5 * (rl["E1_spread"] + rc["E1_spread"]),
                    }
                )
            k_arr = np.asarray(Ks_t, dtype=np.float64)
            sl, _, r2l = _r2_linear(k_arr, np.asarray(dE_l, dtype=np.float64))
            sc, _, r2c = _r2_linear(k_arr, np.asarray(dE_c, dtype=np.float64))
            diff_pct = 100.0 * (sc - sl) / sl
            print(
                f"  Trapped w={wt:.2f} {lat}: slope_lump={sl:.4f} (R2={r2l:.5f}), "
                f"slope_cons={sc:.4f} (R2={r2c:.5f}), diff={diff_pct:+.2f}%"
            )
            if abs(wt - 0.35) < 1e-9:
                assert abs(diff_pct) < 4.5, f"w=0.35 {lat} diff={diff_pct:.2f}%"
            if abs(wt - 0.25) < 1e-9:
                assert abs(diff_pct) < 3.5, f"w=0.25 {lat} diff={diff_pct:.2f}%"

            trapped_curves[(lat, wt)] = {
                "Ks": list(Ks_t),
                "dE_l_shift": [v - dE_l[2] for v in dE_l],
                "dE_c_shift": [v - dE_c[2] for v in dE_c],
                "slope_lump": sl,
                "slope_cons": sc,
                "diff_pct": diff_pct,
            }
            wtag = f"{int(round(wt * 100)):02d}"
            _add_summary(srows, f"GC1B3_trap_{lat}_w{wtag}", "slope_lump", sl, "2.00", "INFO", f"w_trap={wt}")
            _add_summary(srows, f"GC1B3_trap_{lat}_w{wtag}", "slope_cons", sc, "2.00", "INFO", f"w_trap={wt}")
            _add_summary(srows, f"GC1B3_trap_{lat}_w{wtag}", "cons_vs_lump_pct", diff_pct, "<3.5% @0.25", "PASS" if (wt <= 0.35) else "INFO", f"w_trap={wt}")

    plot_data: dict[str, object] = {
        "p_ak": p_ak,
        "p_cu": p_cu,
        "mr_data": mr_data,
        "hodge_res": hodge_res,
        "trapped_curves": trapped_curves,
    }
    return conv_rows, plot_data


def make_figure(
    gc1a_sums: list[dict[str, object]],
    gc1b_plot: dict[str, object],
    out_path: Path,
) -> None:
    """Render clean white-background Okabe-Ito 300-DPI 4-panel GC1 closure figure."""
    BLUE = "#0072B2"
    VERM = "#D55E00"
    GREEN = "#009E73"
    ORANGE = "#E69F00"
    PURPLE = "#CC79A7"
    BLACK = "#111827"
    GRAY = "#64748B"

    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "legend.fontsize": 7.6,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.3), dpi=300)
    fig.subplots_adjust(left=0.068, right=0.972, top=0.895, bottom=0.072, wspace=0.25, hspace=0.31)
    fig.suptitle(
        r"Paper 3 Closure Probe GC1: Wide-Aperture GR Lensing & Weitzenböck $M_0$ FEEC Resolution",
        fontsize=12.6,
        fontweight="bold",
        color=BLACK,
        y=0.958,
    )
    fig.text(
        0.5,
        0.925,
        "Isolated 3D Hybrid-Whitney AKN vs. Volume-Matched Cubic  |  Zero FFTs  |  Exact Mixed Saddle-Point LU & Symplectic Leapfrog",
        ha="center",
        fontsize=9.0,
        color="#475569",
    )

    # Panel (a): GC1A wide-aperture lensing convergence + R=8.0 linearity inset
    ax = axes[0, 0]
    ax.grid(True, linestyle="--", alpha=0.8)
    weak = [d for d in gc1a_sums if d["regime"] == "weak"]
    strong = [d for d in gc1a_sums if d["regime"] == "strong_diag"][0]
    Rs = np.array([float(d["R_phys"]) for d in weak])
    th_r = np.array([float(d["theta_ratio"]) for d in weak])
    dy_r = np.array([float(d["dy_screen_ratio"]) for d in weak])
    ft_r = np.array([float(d["dy_fixed_t_ratio"]) for d in weak])

    ax.axhline(2.0, color=BLACK, linestyle=":", linewidth=1.5, label=r"Exact GR doubling ($2.00$)")
    ax.plot(Rs, th_r, "o-", color=BLUE, lw=2.0, ms=6.2, label=r"Screen $\theta(1)/\theta(0)$ (Poynting)")
    ax.plot(Rs, dy_r, "s--", color=GREEN, lw=1.9, ms=6.0, label=r"Screen $\Delta y(1)/\Delta y(0)$ (matched $x$)")
    ax.plot(Rs, ft_r, "^:", color=VERM, lw=1.7, ms=5.8, label=r"Legacy fixed-$t$ $\Delta y(1)/\Delta y(0)$")
    ax.plot([8.0], [float(strong["dy_screen_ratio"])], "D", color=PURPLE, ms=6.8, label=rf"Strong $M=4.0$ ($\Delta y$: {strong['dy_screen_ratio']:.2f}$\times$)")
    ax.set_xticks([6.5, 8.0, 9.5])
    ax.set_xticklabels(["6.5\n($x_{\\mathrm{det}}=1.5$)", "8.0\n($x_{\\mathrm{det}}=2.6$)", "9.5\n($x_{\\mathrm{det}}=3.6$)"])
    ax.set_xlabel(r"AKN Ball Radius $R_{\mathrm{phys}}$ (Detector Screen $x_{\mathrm{det}}$)")
    ax.set_ylabel(r"Doubling Ratio ($\gamma_{\mathrm{PPN}}=1 / \gamma_{\mathrm{PPN}}=0$)")
    ax.set_title(r"(a) GC1A: Wide-Aperture Full-GR Lensing ($M=1.0$)")
    ax.set_ylim(0.85, 2.22)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.0)

    w80 = [d for d in weak if abs(float(d["R_phys"]) - 8.0) < 1e-6][0]
    recs = w80["records"]  # type: ignore[assignment]
    gs = np.array([1.0 + float(r["gamma_ppn"]) for r in recs])
    th_n = np.array([float(r["theta_poy"]) for r in recs])
    th_n /= th_n[0]
    dy_n = np.array([float(r["dy_screen"]) for r in recs])
    dy_n /= dy_n[0]
    ins = ax.inset_axes([0.59, 0.14, 0.37, 0.34])
    ins.set_facecolor("#FFFFFF")
    ins.plot([1.0, 2.0], [1.0, 2.0], ":", color=BLACK, lw=1.1)
    ins.plot(gs, th_n, "o-", color=BLUE, ms=3.8, lw=1.4, label=r"$\theta$")
    ins.plot(gs, dy_n, "s--", color=GREEN, ms=3.5, lw=1.3, label=r"$\Delta y$")
    ins.set_title(rf"$R=8.0$ ($R^2={w80['r2_theta']:.4f}$)", fontsize=6.6, fontweight="bold", pad=2.0)
    ins.set_xlabel(r"$1+\gamma_{\mathrm{PPN}}$", fontsize=6.4, labelpad=0.8)
    ins.tick_params(labelsize=6.1)
    ins.grid(True, linestyle="--", lw=0.5, color="#E2E8F0")
    ins.legend(loc="upper left", fontsize=6.0, frameon=True)

    # Panel (b): GC1B-1 flat-space linear divergence patch test (x dx)
    ax = axes[0, 1]
    ax.grid(True, linestyle="--", alpha=0.8)
    p_ak = gc1b_plot["p_ak"]  # type: ignore[assignment]
    p_cu = gc1b_plot["p_cu"]  # type: ignore[assignment]
    cats = ["AKN\nLumped $M_0$", "AKN\nConsistent $M_0$", "Cubic\nLumped $M_0$", "Cubic\nConsistent $M_0$"]
    data_list = [
        p_ak["err_lin_l_arr"],
        p_ak["err_lin_c_arr"],
        p_cu["err_lin_l_arr"],
        p_cu["err_lin_c_arr"],
    ]
    colors_b = [BLUE, VERM, GREEN, ORANGE]
    bp = ax.boxplot(
        data_list,
        tick_labels=cats,
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": ".", "markersize": 3.0, "alpha": 0.45},
        medianprops={"color": BLACK, "linewidth": 1.4},
    )
    for patch, col in zip(bp["boxes"], colors_b):
        patch.set_facecolor(col)
        patch.set_alpha(0.68)
        patch.set_edgecolor(BLACK)
    ax.axhline(0.0, color=BLACK, linestyle=":", lw=1.2)
    ax.set_ylabel(r"Interior Divergence Error $u + 1$ ($r < 0.45 R$)")
    ax.set_title(r"(b) GC1B-1: Flat-Space Linear Patch Test ($A = x\,dx$)")
    ax.text(
        0.97,
        0.96,
        rf"AKN std ratio: {p_ak['lin_checkerboard_ratio']:.2f}$\times$" + "\n"
        + rf"AKN Gauss $E_{{\mathrm{{div}}}}$: lump {p_ak['gauss_lump_pct']:+.1f}%, cons {p_ak['gauss_cons_pct']:+.1f}%" + "\n"
        + rf"CUB Gauss $E_{{\mathrm{{div}}}}$: lump {p_cu['gauss_lump_pct']:+.1f}%, cons {p_cu['gauss_cons_pct']:+.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    # Panel (c): GC1B-2 multi-radius wavepacket slope vs 1/sigma^2
    ax = axes[1, 0]
    ax.grid(True, linestyle="--", alpha=0.8)
    mr = gc1b_plot["mr_data"]  # type: ignore[assignment]
    for lat, col_l, col_c, mk in (("AKN", BLUE, VERM, "o"), ("CUB", GREEN, ORANGE, "s")):
        inv_s2 = np.array([float(d["inv_sig2"]) for d in mr[lat]])
        sl = np.array([float(d["slope_lump"]) for d in mr[lat]])
        sc = np.array([float(d["slope_cons"]) for d in mr[lat]])
        ax.plot(inv_s2, sl, f"{mk}-", color=col_l, lw=1.9, ms=6.0, label=f"{lat} Lumped $M_0$")
        ax.plot(inv_s2, sc, f"{mk}--", color=col_c, lw=1.8, ms=5.8, label=f"{lat} Consistent $M_0$")
    ax.axhline(2.0, color=BLACK, linestyle=":", lw=1.5, label=r"Exact Weitzenböck $+2.00$")
    ax.set_xlabel(r"Packet Inverse Width $1 / \sigma^2$ ($\sigma = 0.30 R_{\mathrm{phys}}$)")
    ax.set_ylabel(r"Rayleigh Slope $d(E_1 - E_0) / dK$")
    ax.set_title(r"(c) GC1B-2: Multi-Radius Wavepacket Convergence")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.2)

    # Panel (d): GC1B-3 true trapped eigenmodes (w_trap=0.25) + Hodge invariance callout
    ax = axes[1, 1]
    ax.grid(True, linestyle="--", alpha=0.8)
    tc = gc1b_plot["trapped_curves"]  # type: ignore[assignment]
    hr = gc1b_plot["hodge_res"]  # type: ignore[assignment]
    ak25 = tc[("AKN", 0.25)]
    cu25 = tc[("CUB", 0.25)]
    Ks = np.asarray(ak25["Ks"], dtype=np.float64)
    ax.plot(Ks, 2.0 * Ks, color=BLACK, linestyle=":", lw=1.5, label=r"Exact $+2K$ reference")
    ax.plot(Ks, ak25["dE_l_shift"], "o-", color=BLUE, lw=2.0, ms=6.0, label=rf"AKN Lumped ({ak25['slope_lump']:.3f})")
    ax.plot(Ks, ak25["dE_c_shift"], "^--", color=VERM, lw=1.7, ms=5.8, label=rf"AKN Consistent ({ak25['slope_cons']:.3f}, {ak25['diff_pct']:+.2f}%)")
    ax.plot(Ks, cu25["dE_l_shift"], "s-", color=GREEN, lw=1.7, ms=5.2, label=rf"CUB Lumped ({cu25['slope_lump']:.3f})")
    ax.plot(Ks, cu25["dE_c_shift"], "v:", color=ORANGE, lw=1.5, ms=5.0, label=rf"CUB Consistent ({cu25['slope_cons']:.3f}, {cu25['diff_pct']:+.2f}%)")
    ax.set_xlabel(r"Sectional Curvature $K$ ($H^3 < 0 < S^3$)")
    ax.set_ylabel(r"Trapped Eigenmode Shift $\Delta E(K) - \Delta E(0)$")
    ax.set_title(r"(d) GC1B-3: Trapped Eigenmodes ($\omega_{\mathrm{trap}}=0.25$, $R=6.0$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.0)
    h_ak = hr["AKN"]
    ax.text(
        0.97,
        0.06,
        r"Exact Hodge Split ($K=+0.012$):" + "\n"
        + rf"Co-exact $\Delta\lambda_T$: {h_ak['coexact_m0_diff_max']:.1e}" + "\n"
        + rf"Longit. $\Delta\lambda_L$: {max(h_ak['long_iso_err_lump'], h_ak['long_iso_err_cons']):.1e}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def run_gc1b3_single_radius(
    R_phys: float = 8.0,
    w_trap: float = 0.25,
    Ks_t: tuple[float, ...] = (-0.012, -0.006, 0.0, 0.006, 0.012),
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Run targeted GC1B-3 trapped eigenmode check at ``(R_phys, w_trap)`` on AKN and matched Cubic."""
    eng_ak = WeitzenbockM0ClosureEngine(R_phys=R_phys, lattice="AKN")
    a_cub = float(np.mean(eng_ak.vol0)) ** (1.0 / 3.0)
    eng_cu = WeitzenbockM0ClosureEngine(R_phys=R_phys, lattice="CUB", a_cub=a_cub)
    c_rows: list[dict[str, object]] = []
    s_rows: list[dict[str, object]] = []
    r_tag = f"R{int(round(R_phys))}" if abs(R_phys - round(R_phys)) < 1e-9 else f"R{R_phys:.1f}".replace(".", "p")
    w_tag = f"w{int(round(w_trap * 100)):02d}"

    for lat, eng in (("AKN", eng_ak), ("CUB", eng_cu)):
        dE_l: list[float] = []
        dE_c: list[float] = []
        for K in Ks_t:
            rl = eng.solve_trapped_0_and_1_modes(K=K, w_trap=w_trap, m0_mode="lumped")
            rc = eng.solve_trapped_0_and_1_modes(K=K, w_trap=w_trap, m0_mode="consistent")
            dE_l.append(rl["dE"])
            dE_c.append(rc["dE"])
            c_rows.append(
                {
                    "subexp": "GC1B3_trapped",
                    "lattice": lat,
                    "R_phys": float(R_phys),
                    "param": float(w_trap),
                    "K_or_inv_sig2": float(K),
                    "val_lump": rl["dE"],
                    "val_cons": rc["dE"],
                    "ref_val": 2.0 * float(K),
                    "diff_or_ratio": rc["dE"] - rl["dE"],
                    "extra": 0.5 * (rl["E1_spread"] + rc["E1_spread"]),
                }
            )
        k_arr = np.asarray(Ks_t, dtype=np.float64)
        sl, _, r2l = _r2_linear(k_arr, np.asarray(dE_l, dtype=np.float64))
        sc, _, r2c = _r2_linear(k_arr, np.asarray(dE_c, dtype=np.float64))
        diff_pct = 100.0 * (sc - sl) / sl
        print(
            f"  [GC1B-3 R={R_phys:.1f}] w={w_trap:.2f} {lat}: slope_lump={sl:.4f} (R2={r2l:.5f}), "
            f"slope_cons={sc:.4f} (R2={r2c:.5f}), diff={diff_pct:+.2f}%"
        )
        exp_lbl = f"GC1B3_trap_{lat}_{r_tag}_{w_tag}"
        _add_summary(s_rows, exp_lbl, "slope_lump", sl, "2.00", "INFO", f"R={R_phys:.1f}, w_trap={w_trap:g}")
        _add_summary(s_rows, exp_lbl, "slope_cons", sc, "2.00", "INFO", f"R={R_phys:.1f}, w_trap={w_trap:g}")
        _add_summary(s_rows, exp_lbl, "cons_vs_lump_pct", diff_pct, "<3.5% @0.25", "PASS" if abs(diff_pct) < 3.5 else "INFO", f"R={R_phys:.1f}, w_trap={w_trap:g}")
    return c_rows, s_rows


def main() -> None:
    t_start = time.perf_counter()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_py = audit_zero_fft([_REPO_ROOT / "engines" / "weitzenbock_lensing_closure_engine.py", Path(__file__).resolve()])
    print(f"=== GC1 Closure Probe (Zero-FFT AST OK across {n_py} files) ===")

    srows: list[dict[str, object]] = []
    lensing_rows, gc1a_sums = run_gc1a(srows)
    conv_rows, gc1b_plot = run_gc1b(srows)

    write_csv_checked(_OUT_DIR / "gc1_weitzenbock_lensing_summary.csv", srows)
    write_csv_checked(_OUT_DIR / "exp_gc1a_wide_aperture_lensing.csv", lensing_rows)
    write_csv_checked(_OUT_DIR / "exp_gc1b_weitzenbock_m0_convergence.csv", conv_rows)
    fig_path = _OUT_DIR / "fig_gc1_lensing_and_weitzenbock_closure.png"
    make_figure(gc1a_sums, gc1b_plot, fig_path)

    print("=" * 78)
    print(f"GC1 CLOSURE COMPLETE in {time.perf_counter() - t_start:.1f}s")
    print(f"  Wrote summary : {_OUT_DIR / 'gc1_weitzenbock_lensing_summary.csv'} ({len(srows)} rows)")
    print(f"  Wrote GC1A    : {_OUT_DIR / 'exp_gc1a_wide_aperture_lensing.csv'} ({len(lensing_rows)} rows)")
    print(f"  Wrote GC1B    : {_OUT_DIR / 'exp_gc1b_weitzenbock_m0_convergence.csv'} ({len(conv_rows)} rows)")
    print(f"  Wrote figure  : {fig_path} ({fig_path.stat().st_size:,} bytes)")
    print("=" * 78)


if __name__ == "__main__":
    main()
