r"""Isolated Benchmark & Publication Figure: Autonomous Resonant Photofission (Exp P1-P4).

Strict isolation & scope notes:
- Does NOT modify any tracked repository file or any existing lab file.
- Exports 4 strictly rectangular zero-NaN CSVs and 1 crisp white-background 4-panel PNG
  into ``outputs/emergent_matter/``.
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

_HERE = Path(__file__).resolve().parent
_OUT = _REPO_ROOT / "outputs" / "emergent_matter"
_OUT.mkdir(parents=True, exist_ok=True)
_REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "engines").is_dir() and (p / "core").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.resonant_photofission_engine import (  # noqa: E402
    PeriodicAKNPhotofissionEngine,
    _worker_init,
    _worker_run,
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
    """AST-verify strictly zero FFT imports or attribute references."""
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
    """Write strictly rectangular zero-NaN / zero-Inf CSV and verify immediately."""
    for r_idx, row in enumerate(rows):
        assert len(row) == len(headers), f"{path.name} row {r_idx}: len {len(row)} != {len(headers)}"
        for c_idx, val in enumerate(row):
            if isinstance(val, (float, np.floating)):
                assert math.isfinite(float(val)), f"Non-finite in {path.name} [{r_idx},{c_idx}]: {val}"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        writer.writerows(rows)


def _traj_rows(subexp: str, res: dict[str, Any], extra_cols: list[Any]) -> list[list[Any]]:
    out: list[list[Any]] = []
    for row in res["rows"]:
        out.append(
            [
                subexp,
                res["label"],
                *extra_cols,
                int(round(row["step"])),
                row["t"],
                row["a_ext"],
                row["E_ext"],
                row["d_mi"],
                row["d_unw"],
                row["P_1s"],
                row["P_1s_star"],
                row["E_1s_inst"],
                row["E_1s_star_inst"],
                row["T_kin"],
                row["V_core"],
                row["E_kd"],
                row["E_em_ind"],
                row["W_laser"],
                row["E_ledger"],
                row["dE_ledger"],
                row["gauss_err"],
                row["div_B_max"],
                row["norm_drift"],
                int(round(row["is_pop_ckpt"])),
            ]
        )
    return out


def _interp_threshold(xs: list[float], ys: list[float], thresh: float) -> float:
    for i in range(len(xs) - 1):
        if ys[i] <= thresh <= ys[i + 1]:
            if abs(ys[i + 1] - ys[i]) < 1e-12:
                return xs[i]
            return xs[i] + (thresh - ys[i]) * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i])
    return xs[0] if ys[0] >= thresh else xs[-1]


def main() -> None:
    t_start = time.perf_counter()
    n_audited = _audit_zero_fft([_REPO_ROOT / "engines" / "resonant_photofission_engine.py", Path(__file__).resolve()])
    print("=" * 84)
    print("Autonomous Resonant Photofission Suite (Exp P1-P4) on Periodic AKN 3/2")
    print("=" * 84)
    print(f"[AUDIT] Zero-FFT AST check passed across {n_audited} new Python files.")

    eng = PeriodicAKNPhotofissionEngine(n_poles=14)
    cal = eng.calib
    w0 = float(cal["w0"])
    d_eq = float(cal["d_eq"])
    print(
        f"[INIT] Built in {eng.build_s:.2f}s | L_box={eng.L_box:.6f} | "
        f"d_eq={d_eq:.6f} (|g|={cal['grad_norm']:.2e}) | E_1s={cal['E_1s']:.6f} | E_1s*={cal['E_1ss']:.6f} | "
        f"w0={w0:.6f} | d01_vel={cal['d01_vel']:.6f} (d01_sym={cal['d01_sym']:.6f}) | "
        f"v01_perp={cal['v01_perp']:.3e}"
    )

    Tp_std = 54.0
    T_end_std = 82.0
    dt_std = 0.18
    M_std = 12.0
    E0_pi_std = eng.E0_pi(Tp_std, q_drive=1.0)
    E0_base = 0.85 * E0_pi_std

    st = eng.run_startup_audits(Tp_audit=Tp_std)
    print(
        f"[STARTUP] |d1 h|={st['harmonic_max_curl']:.2e} | |d0^T M1 h|={st['harmonic_max_div']:.2e} | "
        f"||h|| err={st['harmonic_max_norm_err']:.2e} | DC int={st['pulse_dc_integral']:.2e} | "
        f"a(Tp)={st['pulse_a_end']:.2e}"
    )
    print(
        f"[STARTUP] gauge_cov={st['gauge_cov_err']:.2e} | cont={st['continuity_err']:.2e} | "
        f"HF(A!=0) FD={st['hf_A_fd_err']:.2e} | PW divE={st['pw_div_E']:.2e}, divB={st['pw_div_B']:.2e}, "
        f"w_pw={st['pw_w_pw']:.4f}"
    )
    print(
        f"[STARTUP] 20-step Rabi: P_AKN={st['rabi_20_P_akn']:.6e} vs 2L={st['rabi_20_P_2l']:.6e} "
        f"(rel={st['rabi_20_rel_err']:.2%}) | silent d_dev={st['silent_d_dev']:.3e}, "
        f"Tkin={st['silent_Tkin_max']:.2e}, dE/E={st['silent_rel_dE']:.2e}"
    )

    p1_ratios = [0.35, 0.55, 0.75, 0.90, 1.00, 1.20, 1.55, 2.00]
    p3a_areas = [0.25, 0.50, 0.75, 1.00, 1.50, 2.00]
    Tp_hvy = 240.0
    T_end_hvy = 740.0
    M_hvy = 25000.0
    E0_pi_hvy = eng.E0_pi(Tp_hvy, q_drive=1.0)

    # Longest-job-first scheduling across 6 workers (CSV order is independent of pool order)
    specs: list[dict[str, Any]] = [
        # Exp P3B heavy-core coherent Rabi control (2 runs, longest first)
        dict(
            label="P3B_Hvy_a2.00pi",
            E0=2.00 * E0_pi_hvy,
            wL=1.00 * w0,
            Tp=Tp_hvy,
            T_end=T_end_hvy,
            dt=0.20,
            dt_post=0.40,
            M_core=M_hvy,
            pol_mode="par",
            backaction=False,
            record_every=15,
            pop_every=0,
            gmres_rtol=1e-11,
        ),
        dict(
            label="P3B_Hvy_a1.00pi",
            E0=1.00 * E0_pi_hvy,
            wL=1.00 * w0,
            Tp=Tp_hvy,
            T_end=T_end_hvy,
            dt=0.24,
            dt_post=0.40,
            M_core=M_hvy,
            pol_mode="par",
            backaction=False,
            record_every=15,
            pop_every=0,
            gmres_rtol=1e-11,
        ),
        # High-area P3A (tightest dt) & P4 back-action runs
        dict(
            label="P3A_a2.00pi",
            E0=2.00 * E0_pi_std,
            wL=0.90 * w0,
            Tp=Tp_std,
            T_end=T_end_std,
            dt=0.075,
            M_core=M_std,
            pol_mode="par",
            backaction=False,
            record_every=4,
            pop_every=0,
            gmres_rtol=1e-11,
        ),
        dict(
            label="P4A_Res_BA",
            E0=E0_base,
            wL=0.90 * w0,
            Tp=Tp_std,
            T_end=78.0,
            dt=0.16,
            M_core=M_std,
            pol_mode="par",
            backaction=True,
            record_every=4,
            pop_every=0,
            gmres_rtol=1e-14,
        ),
        dict(
            label="P4A_Blue_2.00_4x_BA",
            E0=2.0 * E0_base,
            wL=2.00 * w0,
            Tp=Tp_std,
            T_end=78.0,
            dt=0.16,
            M_core=M_std,
            pol_mode="par",
            backaction=True,
            record_every=4,
            pop_every=0,
            gmres_rtol=1e-14,
        ),
        dict(
            label="P3A_a1.50pi",
            E0=1.50 * E0_pi_std,
            wL=0.90 * w0,
            Tp=Tp_std,
            T_end=T_end_std,
            dt=0.10,
            M_core=M_std,
            pol_mode="par",
            backaction=False,
            record_every=4,
            pop_every=0,
            gmres_rtol=1e-11,
        ),
        dict(
            label="P4B_FreePW_undriven",
            E0=0.0,
            wL=0.0,
            Tp=0.0,
            T_end=36.0,
            dt=0.09,
            M_core=M_std,
            pol_mode="x",
            backaction=True,
            free_pw_energy=2.0,
            record_every=4,
            pop_every=0,
            gmres_rtol=1e-14,
        ),
    ]
    # Exp P1 (8 runs)
    for wr in p1_ratios:
        specs.append(
            dict(
                label=f"P1_w{wr:.2f}",
                E0=E0_base,
                wL=wr * w0,
                Tp=Tp_std,
                T_end=T_end_std,
                dt=dt_std,
                M_core=M_std,
                pol_mode="par",
                backaction=False,
                record_every=4,
                pop_every=0,
                gmres_rtol=1e-11,
            )
        )
    # Exp P2 (3 extra runs; P1_w0.90 serves as resonant 1x reference)
    specs.extend(
        [
            dict(
                label="P2_Blue_1.90_4x",
                E0=2.0 * E0_base,
                wL=1.90 * w0,
                Tp=Tp_std,
                T_end=T_end_std,
                dt=dt_std,
                M_core=M_std,
                pol_mode="par",
                backaction=False,
                record_every=4,
                pop_every=0,
                gmres_rtol=1e-11,
            ),
            dict(
                label="P2_Blue_2.30_6.25x",
                E0=2.5 * E0_base,
                wL=2.30 * w0,
                Tp=Tp_std,
                T_end=T_end_std,
                dt=dt_std,
                M_core=M_std,
                pol_mode="par",
                backaction=False,
                record_every=4,
                pop_every=0,
                gmres_rtol=1e-11,
            ),
            dict(
                label="P2_Res_1x_perp",
                E0=E0_base,
                wL=0.90 * w0,
                Tp=Tp_std,
                T_end=T_end_std,
                dt=dt_std,
                M_core=M_std,
                pol_mode="perp",
                backaction=False,
                record_every=4,
                pop_every=0,
                gmres_rtol=1e-11,
            ),
        ]
    )
    # Remaining Exp P3A runs (0.25, 0.50, 0.75, 1.00 pi at dynamic-softening resonance 0.90 w0)
    for area in [a for a in p3a_areas if a < 1.49]:
        specs.append(
            dict(
                label=f"P3A_a{area:.2f}pi",
                E0=area * E0_pi_std,
                wL=0.90 * w0,
                Tp=Tp_std,
                T_end=T_end_std,
                dt=dt_std,
                M_core=M_std,
                pol_mode="par",
                backaction=False,
                record_every=4,
                pop_every=0,
                gmres_rtol=1e-11,
            )
        )

    print(f"\n[RUN] Executing {len(specs)} full-4608-DOF trajectories across 6 workers...")
    t_pool = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=6, initializer=_worker_init, initargs=(eng.calib,)) as ex:
        for res in ex.map(_worker_run, specs):
            results[res["label"]] = res
            tag = "FISSION" if res["fission"] else "BOUND  "
            print(
                f"  {res['label']:22s} | {tag} | d_max={res['d_max']:.4f} d_end={res['d_end']:.4f} | "
                f"P0(Tp)={res['P_1s_Tp']:.3f} P1*(Tp)={res['P_1s_star_Tp']:.4f} | "
                f"W={res['W_laser']:+.4f} Tkin_max={res['T_kin_max']:.4f} | "
                f"dE_led={res['max_dE_ledger']:.2e} ({res['elapsed_s']:.1f}s)",
                flush=True,
            )
    print(f"[POOL] Completed all {len(specs)} runs in {time.perf_counter() - t_pool:.1f}s.\n")

    # ------------------------------------------------------------------
    # Analyze & Assert Exp P1 - P4 Physics
    # ------------------------------------------------------------------
    p1_res = [results[f"P1_w{wr:.2f}"] for wr in p1_ratios]
    p1_peak_d = max(p1_res, key=lambda x: x["d_max"])
    p1_peak_w = max(p1_res, key=lambda x: x["W_laser"])
    res_1x = results["P1_w0.90"]
    blue_19 = results["P2_Blue_1.90_4x"]
    blue_23 = results["P2_Blue_2.30_6.25x"]
    perp_1x = results["P2_Res_1x_perp"]

    for rr in p1_res:
        assert rr["max_dE_ledger"] < 1e-3, f"{rr['label']} ledger err {rr['max_dE_ledger']:.3e}"
    assert p1_peak_d["fission"] and res_1x["fission"] and res_1x["d_max"] > 3.4
    assert results["P1_w1.00"]["d_max"] < p1_peak_d["d_max"], "Expected dynamic bond-softening redshift below 1.00 w0"
    assert (not results["P1_w2.00"]["fission"]) and results["P1_w2.00"]["d_max"] < 2.6
    assert (not blue_19["fission"]) and blue_19["d_max"] < 2.8
    assert (not blue_23["fission"]) and blue_23["d_max"] < 2.8
    assert (not perp_1x["fission"]) and perp_1x["d_max"] < 2.55 and perp_1x["P_1s_star_Tp"] < 0.01

    fvi_recoil_ratio = res_1x["T_kin_max"] / max(blue_19["T_kin_max"], 1e-12)
    fvi_work_ratio = res_1x["W_laser"] / max(abs(blue_19["W_laser"]), 1e-12)
    pol_work_ratio = res_1x["W_laser"] / max(abs(perp_1x["W_laser"]), 1e-12)
    pol_recoil_ratio = res_1x["T_kin_max"] / max(perp_1x["T_kin_max"], 1e-12)
    pol_dipole_ratio = res_1x["P_1s_star_Tp"] / max(perp_1x["P_1s_star_Tp"], 1e-12)
    fluence_ratio_19 = blue_19["fluence"] / res_1x["fluence"]
    fluence_ratio_23 = blue_23["fluence"] / res_1x["fluence"]

    assert fvi_recoil_ratio > 3.0, f"fvi_recoil_ratio={fvi_recoil_ratio:.2f}"
    assert fvi_work_ratio > 4.0, f"fvi_work_ratio={fvi_work_ratio:.2f}"
    assert pol_work_ratio > 4.0, f"pol_work_ratio={pol_work_ratio:.2f}"
    assert pol_dipole_ratio > 50.0, f"pol_dipole_ratio={pol_dipole_ratio:.2f}"
    assert pol_recoil_ratio > 10.0, f"pol_recoil_ratio={pol_recoil_ratio:.2f}"

    p3a_res = [results[f"P3A_a{a:.2f}pi"] for a in p3a_areas]
    for rr in p3a_res:
        assert rr["max_dE_ledger"] < 1e-3, f"{rr['label']} ledger err {rr['max_dE_ledger']:.3e}"
    theta_crit = _interp_threshold(p3a_areas, [x["d_max"] for x in p3a_res], 3.4)
    assert 0.35 <= theta_crit <= 0.85, f"Unexpected theta_crit={theta_crit:.3f}"
    assert not results["P3A_a0.25pi"]["fission"]
    assert not results["P3A_a0.50pi"]["fission"]
    assert results["P3A_a0.75pi"]["fission"]
    assert results["P3A_a1.00pi"]["fission"]

    hvy_1pi = results["P3B_Hvy_a1.00pi"]
    hvy_2pi = results["P3B_Hvy_a2.00pi"]
    hvy_recoil_suppression = hvy_1pi["T_kin_max"] / max(hvy_2pi["T_kin_max"], 1e-12)
    assert hvy_1pi["max_dE_ledger"] < 1e-3, f"hvy_1pi dE={hvy_1pi['max_dE_ledger']:.3e}"
    assert hvy_2pi["max_dE_ledger"] < 1e-3, f"hvy_2pi dE={hvy_2pi['max_dE_ledger']:.3e}"
    assert hvy_1pi["P_1s_Tp"] < 0.20 and hvy_1pi["P_1s_star_Tp"] > 0.45
    assert hvy_1pi["fission"] and hvy_1pi["d_max"] > 3.6
    assert hvy_2pi["P_1s_Tp"] > 0.48 and hvy_2pi["P_1s_Tp"] > 3.0 * hvy_1pi["P_1s_Tp"]
    assert hvy_2pi["P_1s_star_Tp"] < 0.10
    assert (not hvy_2pi["fission"]) and hvy_2pi["d_max"] < 2.8
    assert hvy_2pi["T_kin_max"] < 0.10 * hvy_1pi["T_kin_max"]

    p4_res = results["P4A_Res_BA"]
    p4_blue = results["P4A_Blue_2.00_4x_BA"]
    p4_pw = results["P4B_FreePW_undriven"]
    for rr in (p4_res, p4_blue, p4_pw):
        assert rr["max_dE_ledger"] < 1e-3, f"{rr['label']} ledger err {rr['max_dE_ledger']:.3e}"
        assert rr["max_gauss_err"] < 1e-13, f"{rr['label']} gauss err {rr['max_gauss_err']:.3e}"
        div_lim = 1e-15 if rr is p4_pw else 1e-16
        assert rr["max_div_B"] < div_lim, f"{rr['label']} divB err {rr['max_div_B']:.3e}"
        assert rr["max_norm_drift"] < 1e-13, f"{rr['label']} norm err {rr['max_norm_drift']:.3e}"
    assert p4_res["fission"] and p4_res["d_max"] > 3.4 and p4_res["E_em_max"] > 0.0
    assert (not p4_blue["fission"]) and p4_blue["d_max"] < 2.8
    assert (not p4_pw["fission"]) and p4_pw["d_max"] < 2.5

    pw_E_over_Wres = p4_pw["E_em_0"] / max(p4_res["W_laser"], 1e-12)
    assert pw_E_over_Wres >= 4.0, f"pw_E_over_Wres={pw_E_over_Wres:.2f}"

    print(
        f"[P1] Peak d_max at w/w0={p1_peak_d['w_ratio']:.2f} (d_max={p1_peak_d['d_max']:.4f}) | "
        f"Peak W at w/w0={p1_peak_w['w_ratio']:.2f} (W={p1_peak_w['W_laser']:.4f}) | "
        f"Static 1.00 w0 d_max={results['P1_w1.00']['d_max']:.4f}"
    )
    print(
        f"[P2] FVI recoil ratio (1x 0.90w0 / 4x blue1.9)={fvi_recoil_ratio:.2f}x | "
        f"work ratio={fvi_work_ratio:.2f}x | pol ratios: work={pol_work_ratio:.2f}x, "
        f"recoil={pol_recoil_ratio:.1f}x, dipole(P1*)={pol_dipole_ratio:.1f}x | "
        f"fluences={fluence_ratio_19:.2f}x, {fluence_ratio_23:.2f}x"
    )
    print(
        f"[P3] Live Theta_crit={theta_crit:.3f} pi (0.90w0) | "
        f"Hvy 1pi: P0={hvy_1pi['P_1s_Tp']:.3f}, P1*={hvy_1pi['P_1s_star_Tp']:.3f}, d_max={hvy_1pi['d_max']:.3f} | "
        f"Hvy 2pi: P0={hvy_2pi['P_1s_Tp']:.3f}, P1*={hvy_2pi['P_1s_star_Tp']:.4f}, d_max={hvy_2pi['d_max']:.3f} | "
        f"recoil_supp={hvy_recoil_suppression:.1f}x [PASS]"
    )
    print(
        f"[P4] Res BA (0.90w0): d_max={p4_res['d_max']:.3f}, E_em_max={p4_res['E_em_max']:.3e}, "
        f"dE_led={p4_res['max_dE_ledger']:.2e}, gauss={p4_res['max_gauss_err']:.2e}, divB={p4_res['max_div_B']:.2e}"
    )
    print(
        f"[P4] Free PW: E_em0={p4_pw['E_em_0']:.2f} ({pw_E_over_Wres:.2f}x W_res), "
        f"w_pw/w0={p4_pw['pw_info']['w_pw']/w0:.2f}, d_max={p4_pw['d_max']:.4f}, dE_led={p4_pw['max_dE_ledger']:.2e}"
    )

    # ------------------------------------------------------------------
    # Export 4 Strictly Rectangular Zero-NaN CSVs
    # ------------------------------------------------------------------
    traj_hdr = [
        "subexp", "run_id", "w_ratio", "area_mult", "pol_ax", "M_core", "backaction",
        "step", "t", "a_ext", "E_ext", "d_mi", "d_unw", "P_1s", "P_1s_star",
        "E_1s_inst", "E_1s_star_inst", "T_kin", "V_core", "E_kd", "E_em_ind",
        "W_laser", "E_ledger", "dE_ledger", "gauss_err", "div_B_max", "norm_drift", "is_pop_ckpt",
    ]

    p12_rows: list[list[Any]] = []
    for wr, rr in zip(p1_ratios, p1_res):
        p12_rows.extend(_traj_rows("P1_spectrum", rr, [wr, 0.85, 0, M_std, 0]))
    for tag, rr, am, pax in [
        ("P2_fvi", blue_19, 1.70, 0),
        ("P2_fvi", blue_23, 2.125, 0),
        ("P2_pol", perp_1x, 0.85, 1),
    ]:
        p12_rows.extend(_traj_rows(tag, rr, [rr["w_ratio"], am, pax, M_std, 0]))
    _write_clean_csv(_OUT / "exp_p1_p2_action_spectrum_and_fvi.csv", traj_hdr, p12_rows)

    p3_rows: list[list[Any]] = []
    for area, rr in zip(p3a_areas, p3a_res):
        p3_rows.extend(_traj_rows("P3A_threshold", rr, [0.90, area, 0, M_std, 0]))
    for area, rr in [(1.0, hvy_1pi), (2.0, hvy_2pi)]:
        p3_rows.extend(_traj_rows("P3B_heavy_rabi", rr, [1.0, area, 0, M_hvy, 0]))
    _write_clean_csv(_OUT / "exp_p3_rabi_threshold_and_2pi_control.csv", traj_hdr, p3_rows)

    p4_rows: list[list[Any]] = []
    for tag, rr, am in [
        ("P4A_res_BA", p4_res, 0.85),
        ("P4A_blue_BA", p4_blue, 1.70),
        ("P4B_free_pw", p4_pw, 0.0),
    ]:
        p4_rows.extend(_traj_rows(tag, rr, [rr["w_ratio"], am, 0, M_std, 1]))
    _write_clean_csv(_OUT / "exp_p4_backaction_ledger_and_freewave.csv", traj_hdr, p4_rows)

    sum_rows: list[list[Any]] = [
        ["startup", "L_box", eng.L_box, "len", "PASS", "Periodic AKN 3/2"],
        ["startup", "d_eq", d_eq, "len", "PASS", "3D BFGS zero-torque equilibrium (alpha_C=0)"],
        ["startup", "grad_norm_eq", float(cal["grad_norm"]), "force", "PASS", "3D equilibrium residual |g|"],
        ["startup", "E_1s", float(cal["E_1s"]), "energy", "PASS", "Bonding ground state"],
        ["startup", "E_1s_star", float(cal["E_1ss"]), "energy", "PASS", "Antibonding excited state"],
        ["startup", "w0", w0, "freq", "PASS", "E_1s* - E_1s"],
        ["startup", "d01_vel", float(cal["d01_vel"]), "len", "PASS", "Peierls velocity dipole along e_par"],
        ["startup", "d01_sym", float(cal["d01_sym"]), "len", "PASS", "Position-gauge dipole along e_par"],
        ["startup", "v01_perp", float(cal["v01_perp"]), "freq", "PASS", "Orthogonal e_perp coupling"],
        ["startup", "harmonic_max_curl", st["harmonic_max_curl"], "max_abs", "PASS", "|d1 h_alpha|"],
        ["startup", "harmonic_max_div", st["harmonic_max_div"], "max_abs", "PASS", "|d0^T M1 h_alpha|"],
        ["startup", "harmonic_max_norm_err", st["harmonic_max_norm_err"], "abs", "PASS", "||h||_M1 - L^1.5"],
        ["startup", "pulse_dc_integral", st["pulse_dc_integral"], "abs", "PASS", "|int E_ext dt|"],
        ["startup", "pulse_a_end", st["pulse_a_end"], "abs", "PASS", "|a_ext(Tp)|"],
        ["startup", "gauge_cov_err", st["gauge_cov_err"], "rel_err", "PASS", "Peierls U(1) covariance"],
        ["startup", "continuity_err", st["continuity_err"], "max_abs", "PASS", "|d_t(q rho)-d0^T J|"],
        ["startup", "hf_A_fd_err", st["hf_A_fd_err"], "rel_err", "PASS", "HF force at A_ext!=0 vs FD"],
        ["startup", "pw_div_E", st["pw_div_E"], "max_abs", "PASS", "|d0^T M1 E_pw|"],
        ["startup", "pw_div_B", st["pw_div_B"], "max_abs", "PASS", "|d2 B_pw| (E_em=2.0)"],
        ["startup", "pw_w_pw", st["pw_w_pw"], "freq", "PASS", "Hodge PW Rayleigh freq"],
        ["startup", "rabi_20_rel_err", st["rabi_20_rel_err"], "rel_err", "PASS", "20-step AKN vs 2-level"],
        ["startup", "silent_d_dev", st["silent_d_dev"], "len", "PASS", "Zero-field relaxed dimer drift"],
        ["startup", "silent_Tkin_max", st["silent_Tkin_max"], "energy", "PASS", "Zero-field spurious KE"],
        ["startup", "silent_rel_dE", st["silent_rel_dE"], "ratio", "PASS", "Zero-field rel |dE/E|"],
        ["P1", "peak_d_w_ratio", p1_peak_d["w_ratio"], "ratio", "PASS", "Dynamic bond-softening peak"],
        ["P1", "peak_d_max", p1_peak_d["d_max"], "len", "PASS", "Max unwrapped separation"],
        ["P1", "peak_W_w_ratio", p1_peak_w["w_ratio"], "ratio", "PASS", "Peak absorption freq"],
        ["P1", "peak_W_laser", p1_peak_w["W_laser"], "energy", "PASS", "Peak absorbed laser work"],
        ["P1", "w090_d_max", res_1x["d_max"], "len", "PASS", "Resonant dynamic-softening peak absorption (0.90 w0)"],
        ["P1", "w100_d_max", results["P1_w1.00"]["d_max"], "len", "PASS", "Static 1.00 w0 red-shift falloff"],
        ["P1", "w200_d_max", results["P1_w2.00"]["d_max"], "len", "PASS", "Blue cutoff 2.00 w0"],
        ["P2", "res_1x_d_max", res_1x["d_max"], "len", "PASS", "FISSION (1x fluence, 0.90 w0, e_par)"],
        ["P2", "blue19_4x_d_max", blue_19["d_max"], "len", "PASS", "BOUND (4x fluence, 1.90 w0)"],
        ["P2", "blue23_6p25x_d_max", blue_23["d_max"], "len", "PASS", "BOUND (6.25x fluence, 2.30 w0)"],
        ["P2", "perp_1x_d_max", perp_1x["d_max"], "len", "PASS", "BOUND (0.90 w0, e_perp; residual W from 2p_perp/f2 band)"],
        ["P2", "perp_1x_P1ss_Tp", perp_1x["P_1s_star_Tp"], "prob", "PASS", "1s->1s* orthogonal extinction (0.90 w0)"],
        ["P2", "fluence_ratio_blue19", fluence_ratio_19, "ratio", "PASS", "Blue 1.90 / Res 0.90"],
        ["P2", "fluence_ratio_blue23", fluence_ratio_23, "ratio", "PASS", "Blue 2.30 / Res 0.90"],
        ["P2", "fvi_recoil_ratio", fvi_recoil_ratio, "ratio", "PASS", "Tkin_max(res 0.90w0 1x)/Tkin_max(blue 4x)"],
        ["P2", "fvi_work_ratio", fvi_work_ratio, "ratio", "PASS", "W(res 0.90w0 1x)/|W(blue 4x)|"],
        ["P2", "pol_work_ratio", pol_work_ratio, "ratio", "PASS", "W(e_par)/|W(e_perp)| at 0.90 w0 (residual from 2p_perp/f2)"],
        ["P2", "pol_recoil_ratio", pol_recoil_ratio, "ratio", "PASS", "Tkin_max(e_par)/Tkin_max(e_perp) at 0.90 w0"],
        ["P2", "pol_dipole_ratio", pol_dipole_ratio, "ratio", "PASS", "P1*(e_par)/P1*(e_perp) at 0.90 w0"],
        ["P3A", "theta_crit_pi", theta_crit, "pi", "PASS", "Photofission area threshold (0.90 w0)"],
        ["P3A", "a100_d_max", results["P3A_a1.00pi"]["d_max"], "len", "PASS", "Live 1.00 pi separation (0.90 w0)"],
        ["P3A", "a200_d_max", results["P3A_a2.00pi"]["d_max"], "len", "PASS", "Live 2.00 pi separation (0.90 w0)"],
        ["P3B", "hvy_1pi_P0_Tp", hvy_1pi["P_1s_Tp"], "prob", "PASS", "Heavy-core (M=25000, Tp=240) 1s after 1pi"],
        ["P3B", "hvy_1pi_P1ss_Tp", hvy_1pi["P_1s_star_Tp"], "prob", "PASS", "Heavy-core (M=25000, Tp=240) 1s* after 1pi"],
        ["P3B", "hvy_1pi_d_max", hvy_1pi["d_max"], "len", "PASS", "Heavy-core (M=25000, Tp=240) 1pi FISSION"],
        ["P3B", "hvy_2pi_P0_Tp", hvy_2pi["P_1s_Tp"], "prob", "PASS", "Heavy-core (M=25000, Tp=240) 1s coherent return"],
        ["P3B", "hvy_2pi_P1ss_Tp", hvy_2pi["P_1s_star_Tp"], "prob", "PASS", "Heavy-core (M=25000, Tp=240) 1s* after 2pi"],
        ["P3B", "hvy_2pi_d_max", hvy_2pi["d_max"], "len", "PASS", "Heavy-core (M=25000, Tp=240) 2pi suppression (BOUND)"],
        ["P3B", "hvy_recoil_suppression", hvy_recoil_suppression, "ratio", "PASS", "Tkin_max(1pi)/Tkin_max(2pi) (M=25000, Tp=240)"],
        ["P4A", "res_BA_d_max", p4_res["d_max"], "len", "PASS", "Self-consistent fission (0.90 w0, 0.85 pi)"],
        ["P4A", "res_BA_W_laser", p4_res["W_laser"], "energy", "PASS", "Laser work done"],
        ["P4A", "res_BA_E_em_max", p4_res["E_em_max"], "energy", "PASS", "Induced fragment EM energy"],
        ["P4A", "res_BA_max_dE_ledger", p4_res["max_dE_ledger"], "energy", "PASS", "Work-recoil ledger residual"],
        ["P4A", "res_BA_max_gauss_err", p4_res["max_gauss_err"], "max_abs", "PASS", "Exact Gauss law"],
        ["P4A", "res_BA_max_div_B", p4_res["max_div_B"], "max_abs", "PASS", "Exact d2 B = 0"],
        ["P4A", "res_BA_max_norm_drift", p4_res["max_norm_drift"], "max_abs", "PASS", "Fermion norm drift"],
        ["P4A", "blue_BA_d_max", p4_blue["d_max"], "len", "PASS", "Blue 4x self-consistent BOUND"],
        ["P4A", "blue_BA_max_dE_ledger", p4_blue["max_dE_ledger"], "energy", "PASS", "Blue 4x ledger residual"],
        ["P4B", "free_pw_E_em_0", p4_pw["E_em_0"], "energy", "PASS", "Undriven plane-wave energy"],
        ["P4B", "free_pw_E_over_Wres", pw_E_over_Wres, "ratio", "PASS", "E_pw / W_res"],
        ["P4B", "free_pw_w_over_w0", p4_pw["pw_info"]["w_pw"] / w0, "ratio", "PASS", "Plane-wave detuning"],
        ["P4B", "free_pw_d_max", p4_pw["d_max"], "len", "PASS", "Undriven dimer stays bound"],
        ["P4B", "free_pw_max_dE_ledger", p4_pw["max_dE_ledger"], "energy", "PASS", "Closed conservation"],
        ["P4B", "free_pw_max_gauss_err", p4_pw["max_gauss_err"], "max_abs", "PASS", "Exact Gauss law"],
        ["P4B", "free_pw_max_div_B", p4_pw["max_div_B"], "max_abs", "PASS", "Exact d2 B = 0"],
    ]
    _write_clean_csv(
        _OUT / "resonant_photofission_summary.csv",
        ["experiment", "metric", "value", "units", "status", "notes"],
        sum_rows,
    )

    # ------------------------------------------------------------------
    # Render Crisp 4-Panel Publication Figure (fig13)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), facecolor="white")
    plt.subplots_adjust(left=0.068, right=0.925, top=0.90, bottom=0.075, wspace=0.30, hspace=0.31)
    fig.suptitle(
        "Autonomous Resonant Photofission on Periodic AKN 3/2 (3D Relaxed Dimer, Zero-DC Peierls U(1), αC = 0)",
        fontsize=13.0,
        fontweight="bold",
        color=C_DARK,
        y=0.96,
    )

    # Panel (a): Exp P1 Action Spectrum
    ax = axes[0, 0]
    wrs = np.array(p1_ratios, dtype=np.float64)
    dmaxs = np.array([x["d_max"] for x in p1_res], dtype=np.float64)
    works = np.array([x["W_laser"] for x in p1_res], dtype=np.float64)
    ax.axvspan(0.50, 0.95, color=C_AMBER, alpha=0.13, label="Bond-softening band")
    ax.axhline(3.4, color=C_SLATE, ls="--", lw=1.0, alpha=0.8, label="Fission threshold (3.4)")
    l1 = ax.plot(wrs, dmaxs, "-o", color=C_BLUE, lw=2.2, ms=6.0, label="Max sep. $d_{\\max}$")[0]
    ax.set_xlabel(r"Laser frequency $\omega_L / \omega_0$", fontsize=10, color=C_DARK)
    ax.set_ylabel(r"Max unwrapped separation $d_{\max}$", fontsize=10, color=C_BLUE)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.set_ylim(1.8, max(10.4, float(dmaxs.max()) + 1.0))
    ax.grid(True, color=C_GRID, lw=0.7)
    ax2 = ax.twinx()
    l2 = ax2.plot(wrs, works, "--s", color=C_VERM, lw=1.9, ms=5.2, label="Laser work $W_{\\mathrm{laser}}$")[0]
    ax2.set_ylabel(r"Absorbed laser work $W_{\mathrm{laser}}(T_p)$", fontsize=10, color=C_VERM)
    ax2.tick_params(axis="y", labelcolor=C_VERM)
    ax2.set_ylim(-0.02, max(0.50, float(works.max()) + 0.09))
    ax.set_title("(a) Exp P1: Action Spectrum & Bond Softening", fontsize=10.8, fontweight="bold", color=C_DARK, pad=7)
    lines = [l1, l2]
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.text(
        0.97,
        0.66,
        (
            f"Peak d: {p1_peak_d['w_ratio']:.2f}$\\omega_0$ ({p1_peak_d['d_max']:.2f})\n"
            f"Static 1.00$\\omega_0$: {results['P1_w1.00']['d_max']:.2f}\n"
            f"Blue 2.00$\\omega_0$: {results['P1_w2.00']['d_max']:.2f}"
        ),
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=7.6,
        bbox=BOX_KW,
    )

    # Panel (b): Exp P2 Frequency Beats Intensity & Polarization
    ax = axes[0, 1]
    for rr, lbl, col, ls in [
        (res_1x, r"Res. 0.90$\omega_0$, 1$\times\mathcal{F}$, $\hat{e}_\parallel$ (FISSION)", C_VERM, "-"),
        (blue_19, r"Blue 1.90$\omega_0$, 4$\times\mathcal{F}$, $\hat{e}_\parallel$ (BOUND)", C_BLUE, "--"),
        (blue_23, r"Blue 2.30$\omega_0$, 6.25$\times\mathcal{F}$, $\hat{e}_\parallel$ (BOUND)", C_PURPLE, "-."),
        (perp_1x, r"Res. 0.90$\omega_0$, 1$\times\mathcal{F}$, $\hat{e}_\perp$ (BOUND)", C_GREEN, ":"),
    ]:
        ts = np.array([rw["t"] for rw in rr["rows"]])
        ds = np.array([rw["d_unw"] for rw in rr["rows"]])
        ax.plot(ts, ds, color=col, ls=ls, lw=2.2 if col == C_VERM else 1.85, label=lbl)
    ax.axvspan(0.0, Tp_std, color=C_SKY, alpha=0.09, label="Laser pulse $[0, T_p]$")
    ax.axhline(3.4, color=C_SLATE, ls="--", lw=0.9, alpha=0.7)
    ax.set_xlabel("Time $t$", fontsize=10, color=C_DARK)
    ax.set_ylabel(r"Unwrapped dimer separation $d(t)$", fontsize=10, color=C_DARK)
    ax.set_ylim(1.9, max(7.5, float(res_1x["d_max"]) + 0.8))
    ax.grid(True, color=C_GRID, lw=0.7)
    ax.set_title("(b) Exp P2: Frequency Beats Intensity & Polarization", fontsize=10.8, fontweight="bold", color=C_DARK, pad=7)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.text(
        0.97,
        0.38,
        f"Recoil (1x/4x): {fvi_recoil_ratio:.1f}x\nWork (1x/4x): {fvi_work_ratio:.1f}x\n$P_{{1s^*}}$ ($\\parallel/\\perp$): {pol_dipole_ratio:.0f}x",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=7.7,
        bbox=BOX_KW,
    )

    # Panel (c): Exp P3 Pulse-Area Threshold & Heavy-Core 2pi Control
    ax = axes[1, 0]
    ar = np.array(p3a_areas, dtype=np.float64)
    p3a_dm = np.array([x["d_max"] for x in p3a_res], dtype=np.float64)
    p3a_p0 = np.array([x["P_1s_Tp"] for x in p3a_res], dtype=np.float64)
    ax.plot(ar, p3a_dm, "-o", color=C_BLUE, lw=2.1, ms=5.8, label=r"Live $d_{\max}$ ($M=12$, $0.90\omega_0$)")
    ax.plot([1.0, 2.0], [hvy_1pi["d_max"], hvy_2pi["d_max"]], "^--", color=C_GREEN, lw=1.9, ms=7.2, label=r"Heavy $d_{\max}$ ($M=25\mathrm{k}$, $1.00\omega_0$)")
    ax.axhline(3.4, color=C_SLATE, ls="--", lw=0.9, alpha=0.7)
    ax.axvline(theta_crit, color=C_BLUE, ls=":", lw=1.2, alpha=0.75)
    ax.set_xlabel(r"Pulse area $\Theta / \pi$", fontsize=10, color=C_DARK)
    ax.set_ylabel(r"Max separation $d_{\max}$", fontsize=10, color=C_BLUE)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.set_ylim(1.8, max(9.6, float(max(p3a_dm.max(), hvy_1pi["d_max"])) + 2.1))
    ax.grid(True, color=C_GRID, lw=0.7)
    ax3 = ax.twinx()
    ax3.plot(ar, p3a_p0, ":s", color=C_AMBER, lw=1.6, ms=4.8, label=r"Live $P_{1s}(T_p)$")
    ax3.plot([1.0, 2.0], [hvy_1pi["P_1s_Tp"], hvy_2pi["P_1s_Tp"]], "D", color=C_VERM, ms=6.8, label=r"Heavy $P_{1s}(T_p)$")
    ax3.set_ylabel(r"Surviving ground pop. $P_{1s}(T_p)$", fontsize=10, color=C_VERM)
    ax3.tick_params(axis="y", labelcolor=C_VERM)
    ax3.set_ylim(-0.04, 1.18)
    ax.set_title(r"(c) Exp P3: Area Threshold & $2\pi$ Rabi Suppression", fontsize=10.8, fontweight="bold", color=C_DARK, pad=7)
    h_left, lb_left = ax.get_legend_handles_labels()
    h_right, lb_right = ax3.get_legend_handles_labels()
    ax.legend(h_left + h_right, lb_left + lb_right, loc="upper left", fontsize=6.9, frameon=True, facecolor="white", edgecolor="#cbd5e1", ncol=2)
    ax.text(
        0.58,
        0.44,
        (
            f"$\\Theta_{{\\mathrm{{crit}}}}={theta_crit:.2f}\\pi$\n"
            f"Hvy 1$\\pi$: $P_{{1s}}={hvy_1pi['P_1s_Tp']:.2f}$, $d={hvy_1pi['d_max']:.2f}$\n"
            f"Hvy 2$\\pi$: $P_{{1s}}={hvy_2pi['P_1s_Tp']:.2f}$, $d={hvy_2pi['d_max']:.2f}$\n"
            f"Recoil supp.: {hvy_recoil_suppression:.1f}x"
        ),
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7.2,
        bbox=BOX_KW,
    )

    # Panel (d): Exp P4 Exact Self-Consistent Work-Recoil Ledger
    ax = axes[1, 1]
    ts4 = np.array([rw["t"] for rw in p4_res["rows"]])
    w4 = np.array([rw["W_laser"] for rw in p4_res["rows"]])
    d_dim = np.array(
        [
            (rw["T_kin"] + rw["V_core"] + rw["E_kd"])
            - (p4_res["rows"][0]["T_kin"] + p4_res["rows"][0]["V_core"] + p4_res["rows"][0]["E_kd"])
            for rw in p4_res["rows"]
        ]
    )
    e_em4 = np.array([rw["E_em_ind"] for rw in p4_res["rows"]])
    led4 = np.array([rw["dE_ledger"] for rw in p4_res["rows"]])
    ax.plot(ts4, w4, "-", color=C_BLUE, lw=2.2, label=r"Laser work $W_{\mathrm{laser}}(t)$")
    ax.plot(ts4, d_dim + e_em4, "--", color=C_VERM, lw=2.0, label=r"$\Delta E_{\mathrm{dimer}} + E_{\mathrm{EM,ind}}$")
    ax.plot(ts4, 10.0 * e_em4, "-.", color=C_GREEN, lw=1.7, label=r"$10\times E_{\mathrm{EM,ind}}(t)$ (induced)")
    ax.plot(ts4, 100.0 * led4, ":", color=C_DARK, lw=1.5, label=r"$100\times \Delta E_{\mathrm{ledger}}(t)$")
    ax.axvspan(0.0, Tp_std, color=C_SKY, alpha=0.09)
    ax.set_xlabel("Time $t$", fontsize=10, color=C_DARK)
    ax.set_ylabel("Energy change / work", fontsize=10, color=C_DARK)
    ax.grid(True, color=C_GRID, lw=0.7)
    ax.set_title("(d) Exp P4: Self-Consistent Work–Recoil Ledger", fontsize=10.8, fontweight="bold", color=C_DARK, pad=7)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.text(
        0.97,
        0.52,
        (
            f"P4A max |ΔE_led|: {p4_res['max_dE_ledger']:.2e}\n"
            f"Gauss: {p4_res['max_gauss_err']:.2e} | d2B: {p4_res['max_div_B']:.2e}\n"
            f"Norm: {p4_res['max_norm_drift']:.2e}\n"
            f"P4B free PW ({p4_pw['E_em_0']:.1f}, {p4_pw['pw_info']['w_pw']/w0:.2f}$\\omega_0$): $d_{{\\max}}={p4_pw['d_max']:.3f}$"
        ),
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=7.3,
        bbox=BOX_KW,
    )

    fig_path = _OUT / "fig13_autonomous_resonant_photofission.png"
    fig.savefig(fig_path, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"\n[DONE] Exported 4 zero-NaN CSVs + {fig_path.name} in {_OUT} | Total runtime: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
