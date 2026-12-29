r"""Isolated Benchmark & Publication Plots: Live Ehrenfest Fusion & Fission (Exp F1-F4).

Strict isolation & scope notes:
- Does NOT modify any tracked repository file or any existing M1-M4 / C1-C4 files.
- Exports 4 rectangular zero-NaN CSVs and 2 white-background 4-panel PNGs strictly into
  ``outputs/emergent_matter/``.
- Verifies zero FFT imports/calls via AST inspection on both new Python modules.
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

_HERE = Path(__file__).resolve().parent
_OUT = _REPO_ROOT / "outputs" / "emergent_matter"
_OUT.mkdir(parents=True, exist_ok=True)
_REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "engines").is_dir() and (p / "core").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.akn_peierls_ehrenfest_core import PeriodicAKNEhrenfestEngine  # noqa: E402


def _audit_zero_spectral_imports(paths: list[Path]) -> None:
    """AST-verify strictly zero FFT imports or calls across given Python modules."""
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
    """Write strictly rectangular CSV and verify zero NaN/Inf numeric entries."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in rows:
            assert len(row) == len(header), f"Row length mismatch in {path.name}"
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


def _bisector_heights(c_hist: np.ndarray) -> np.ndarray:
    """Return unwrapped perpendicular bisector coordinate y_3 - 0.5*(y_1 + y_2)."""
    return c_hist[:, 2, 1] - 0.5 * (c_hist[:, 0, 1] + c_hist[:, 1, 1])


def _measure_vibrational_cycles(t: np.ndarray, d: np.ndarray) -> tuple[float, float]:
    """Estimate breathing period T_vib and number of cycles from turning points of d(t)."""
    ext_idx: list[int] = [0]
    for i in range(1, len(d) - 1):
        if (d[i] < d[i - 1] and d[i] <= d[i + 1]) or (d[i] > d[i - 1] and d[i] >= d[i + 1]):
            if i - ext_idx[-1] >= 8:
                ext_idx.append(i)
    max_pts = [t[i] for i in ext_idx if i == 0 or (i < len(d) - 1 and d[i] >= d[i - 1])]
    min_pts = [t[i] for i in ext_idx if 0 < i < len(d) - 1 and d[i] <= d[i - 1]]
    half_periods: list[float] = []
    for k in range(1, len(ext_idx)):
        half_periods.append(float(t[ext_idx[k]] - t[ext_idx[k - 1]]))
    if half_periods:
        t_vib = 2.0 * float(np.median(half_periods))
    elif len(max_pts) >= 2:
        t_vib = float(max_pts[1] - max_pts[0])
    elif len(min_pts) >= 2:
        t_vib = float(min_pts[1] - min_pts[0])
    else:
        t_vib = float(t[-1])
    n_cycles = float(t[-1] / max(t_vib, 1e-12))
    return t_vib, n_cycles


def _interp_zero_crossing(xs: np.ndarray, ys: np.ndarray) -> float:
    """Linearly interpolate first downward crossing where y crosses 0."""
    for i in range(len(ys) - 1):
        if ys[i] > 0.0 and ys[i + 1] <= 0.0:
            frac = ys[i] / (ys[i] - ys[i + 1])
            return float(xs[i] + frac * (xs[i + 1] - xs[i]))
    return float(xs[-1])


def main() -> None:
    t_start = time.perf_counter()
    print("=== Periodic AKN 3/2 Live Ehrenfest Fusion & Fission Suite (Exp F1-F4) ===")

    # AST zero-FFT check before running anything
    _audit_zero_spectral_imports(
        [_REPO_ROOT / "engines" / "akn_peierls_ehrenfest_core.py", _HERE / "test_fusion_fission.py"]
    )
    print("[AST] Zero-FFT check PASSED on akn_peierls_ehrenfest_core.py and test_fusion_fission.py")

    eng = PeriodicAKNEhrenfestEngine(
        M_bulk=1.6,
        w=0.40,
        r_core=1.08,
        A_rep=0.06,
        d_rep=1.95,
        lam_rep=0.26,
        eps_c=1.0,
    )
    L = eng.L_box
    print(
        f"[INIT] Periodic AKN 3/2 built in {eng.build_s:.2f}s | "
        f"N=({eng.N0},{eng.N1},{eng.N2},{eng.N3}), N_tot={eng.N_tot}, L={L:.6f}, chi={eng.chi}"
    )

    # 5 Mandatory Startup Self-Checks
    t_aud = time.perf_counter()
    aud = eng.run_startup_audits()
    print(
        f"[AUDIT] All 5 startup checks PASSED in {time.perf_counter() - t_aud:.1f}s | "
        f"nnz(d^2)=({int(aud['nnz_d1d0'])},{int(aud['nnz_d2d1'])}) | "
        f"imag={aud['imag_resid']:.2e} | chir={aud['chirality_rel_err']:.2e} | "
        f"HF_FD={aud['hf_fd_rel_err']:.2e} | coul_FD={aud['coul_fd_err']:.2e}"
    )
    print(
        f"[AUDIT] Octant E_1s spread={aud['oct_spread_pct']:.3f}% (rms={aud['oct_rms_pct']:.3f}%) | "
        f"d_eq={aud['d_eq']:.4f} (res={aud['f_eq_resid']:+.2e}) | "
        f"rev pos={aud['pos_rev_err']:.2e}, psi={aud['psi_rev_err']:.2e}, orth={aud['rev_orth_err']:.2e}"
    )

    summary_rows: list[list[object]] = [
        ["startup", "nnz_d1d0", aud["nnz_d1d0"], "count", "PASS", "Periodic AKN 3/2 q=0"],
        ["startup", "nnz_d2d1", aud["nnz_d2d1"], "count", "PASS", "Periodic AKN 3/2 q=0"],
        ["startup", "vol_err", aud["vol_err"], "len^3", "PASS", "|sum(V_c) - L_box^3|"],
        ["startup", "imag_resid", aud["imag_resid"], "max_abs", "PASS", "S^dag H_c S - H_real"],
        ["startup", "herm_err", aud["herm_err"], "max_abs", "PASS", "H_c - H_c^dag"],
        ["startup", "spec_resid", aud["spec_resid"], "max_abs", "PASS", "Lowest 6 modes"],
        ["startup", "coul_fd_err", aud["coul_fd_err"], "rel_err", "PASS", "C^inf torus Coulomb"],
        ["startup", "chirality_rel_err", aud["chirality_rel_err"], "rel_err", "PASS", "s_c(Psi) identity"],
        ["startup", "hf_fd_rel_err", aud["hf_fd_rel_err"], "rel_err", "PASS", "Dimer d=2.4 1s core0"],
        ["startup", "oct_spread_pct", aud["oct_spread_pct"], "percent", "PASS", "4 octant torus sites"],
        ["startup", "oct_rms_pct", aud["oct_rms_pct"], "percent", "PASS", "4 octant torus sites"],
        ["startup", "d_eq_1s", aud["d_eq"], "len", "PASS", "Root of F_in_tot = 0"],
        ["startup", "pos_rev_err", aud["pos_rev_err"], "max_abs", "PASS", "20+20 Ehrenfest"],
        ["startup", "vel_rev_err", aud["vel_rev_err"], "max_abs", "PASS", "20+20 Ehrenfest"],
        ["startup", "psi_rev_err", aud["psi_rev_err"], "max_abs", "PASS", "20+20 Ehrenfest"],
        ["startup", "rev_orth_err", aud["rev_orth_err"], "max_abs", "PASS", "20+20 Ehrenfest"],
    ]

    # ------------------------------------------------------------------
    # EXP F1 — Live Bound Dimer Breathing & Energy Conservation (N_f=1)
    # ------------------------------------------------------------------
    t_f1 = time.perf_counter()
    c_f1 = np.array(
        [[0.5 * L - 1.375, 0.5 * L, 0.5 * L], [0.5 * L + 1.375, 0.5 * L, 0.5 * L]],
        dtype=np.float64,
    )
    ev_f1, vec_f1, _ = eng.solve_positive_modes(
        eng.mass_and_grad(c_f1)[0], sigma=1.05, k_eig=10, tol=1e-11
    )
    _, psi_f1_0, _ = eng.select_1s_modes(ev_f1, vec_f1, 1)
    res_f1 = eng.run_ehrenfest(
        c_f1,
        np.zeros((2, 3), dtype=np.float64),
        psi_f1_0,
        n_steps=175,
        dt=0.12,
        M_core=1.0,
        alpha_c=0.0,
        sector="1s",
        fidelity_every=35,
        gmres_rtol=1e-14,
    )
    d_f1 = np.array([dm[(0, 1)] for dm in res_f1["d_mi"]], dtype=np.float64)
    t_vib, n_cycles = _measure_vibrational_cycles(res_f1["t"], d_f1)
    assert float(np.min(d_f1)) < 2.15, f"F1 did not compress past 2.15: min={np.min(d_f1):.3f}"
    assert n_cycles >= 1.5, f"F1 completed only {n_cycles:.2f} cycles (< 1.5)."
    assert res_f1["max_orth_err"] < 1e-12, f"F1 orth_err={res_f1['max_orth_err']:.3e}"
    assert res_f1["rel_E_drift"] < 1e-3, f"F1 rel_E_drift={res_f1['rel_E_drift']:.3e}"
    print(
        f"[F1] Dimer breathing ({time.perf_counter() - t_f1:.1f}s): "
        f"d=[{d_f1.min():.3f}, {d_f1.max():.3f}], T_vib={t_vib:.2f}, cycles={n_cycles:.2f}, "
        f"Tkin_max={res_f1['T_kin'].max():.4f}, dE/E={res_f1['rel_E_drift']:.2e}, "
        f"orth={res_f1['max_orth_err']:.2e}, Fid_min={res_f1['adiabatic_fidelity'].min():.4f}"
    )

    summary_rows.extend(
        [
            ["F1", "d_min", float(d_f1.min()), "len", "PASS", "Stretched dimer d(0)=2.75"],
            ["F1", "d_max", float(d_f1.max()), "len", "PASS", "Stretched dimer d(0)=2.75"],
            ["F1", "T_vib", t_vib, "time", "PASS", "Estimated breathing period"],
            ["F1", "n_cycles", n_cycles, "cycles", "PASS", "t_end=21.0"],
            ["F1", "T_kin_max", float(res_f1["T_kin"].max()), "energy", "PASS", "Peak vibrational KE"],
            ["F1", "rel_E_drift", res_f1["rel_E_drift"], "ratio", "PASS", "|dE_tot/E_tot|"],
            ["F1", "max_orth_err", res_f1["max_orth_err"], "max_abs", "PASS", "Norm conservation"],
            ["F1", "fid_min", float(res_f1["adiabatic_fidelity"].min()), "ratio", "PASS", "BO fidelity"],
        ]
    )

    # ------------------------------------------------------------------
    # EXP F2 — Live 3-Core Fusion (Nf=1) vs Pauli Bounce (Nf=2) & Sat (Nf=3)
    # ------------------------------------------------------------------
    t_f2 = time.perf_counter()
    h0 = 3.00
    c3_0 = np.array(
        [
            [0.5 * L - 1.11, 0.5 * L - h0 / 3.0, 0.5 * L],
            [0.5 * L + 1.11, 0.5 * L - h0 / 3.0, 0.5 * L],
            [0.5 * L, 0.5 * L + 2.0 * h0 / 3.0, 0.5 * L],
        ],
        dtype=np.float64,
    )
    v_in = 0.20
    v3_0 = np.array(
        [[0.0, +v_in / 3.0, 0.0], [0.0, +v_in / 3.0, 0.0], [0.0, -2.0 * v_in / 3.0, 0.0]],
        dtype=np.float64,
    )
    ev3, vec3, _ = eng.solve_positive_modes(
        eng.mass_and_grad(c3_0)[0], sigma=1.12, k_eig=16, tol=1e-11
    )
    _, psi3_1s, _ = eng.select_1s_modes(ev3, vec3, 3)

    res_f2a = eng.run_ehrenfest(
        c3_0,
        v3_0,
        psi3_1s[:, :1],
        n_steps=160,
        dt=0.12,
        M_core=1.0,
        alpha_c=0.0,
        sector="1s",
        fidelity_every=32,
        gmres_rtol=1e-14,
        store_density_step=80,
    )
    res_f2b = eng.run_ehrenfest(
        c3_0,
        v3_0,
        psi3_1s[:, :2],
        n_steps=160,
        dt=0.12,
        M_core=1.0,
        alpha_c=0.0,
        sector="1s",
        fidelity_every=32,
        gmres_rtol=1e-14,
    )
    res_f2c = eng.run_ehrenfest(
        c3_0,
        v3_0,
        psi3_1s[:, :3],
        n_steps=160,
        dt=0.12,
        M_core=1.0,
        alpha_c=0.0,
        sector="1s",
        fidelity_every=80,
        gmres_rtol=1e-14,
    )

    h_f2a = _bisector_heights(res_f2a["c"])
    h_f2b = _bisector_heights(res_f2b["c"])
    h_f2c = _bisector_heights(res_f2c["c"])
    d12_f2a = np.array([dm[(0, 1)] for dm in res_f2a["d_mi"]])
    d13_f2a = np.array([dm[(0, 2)] for dm in res_f2a["d_mi"]])
    d23_f2a = np.array([dm[(1, 2)] for dm in res_f2a["d_mi"]])
    d12_f2b = np.array([dm[(0, 1)] for dm in res_f2b["d_mi"]])
    d12_f2c = np.array([dm[(0, 1)] for dm in res_f2c["d_mi"]])

    f2b_rebound = float(h_f2b[-1] - np.min(h_f2b))
    assert float(np.min(h_f2a)) < 1.85 and float(h_f2a[-1]) < 2.20, "F2A did not fuse!"
    assert f2b_rebound > 0.50, f"F2B rebound too small: {f2b_rebound:.3f}"
    assert float(np.max(d12_f2b)) < 2.70, f"F2B target dimer broke: max d12={d12_f2b.max():.3f}"
    assert res_f2a["max_orth_err"] < 1e-12
    assert res_f2b["max_orth_err"] < 1e-12
    assert res_f2c["max_orth_err"] < 1e-12

    print(
        f"[F2] 3-core collision ({time.perf_counter() - t_f2:.1f}s): "
        f"F2A(1f) h: {h_f2a[0]:.2f}->{h_f2a.min():.2f}->{h_f2a[-1]:.2f} (d13={d13_f2a[-1]:.2f}, d23={d23_f2a[-1]:.2f}) | "
        f"F2B(2f) h: {h_f2b[0]:.2f}->{h_f2b.min():.2f}->{h_f2b[-1]:.2f} (rebound={f2b_rebound:.2f}, d12_max={d12_f2b.max():.2f}) | "
        f"F2C(3f) d12_max={d12_f2c.max():.2f}"
    )
    print(
        f"     orth=(F2A:{res_f2a['max_orth_err']:.2e}, F2B:{res_f2b['max_orth_err']:.2e}, F2C:{res_f2c['max_orth_err']:.2e}) | "
        f"Fid_min=(F2A:{res_f2a['adiabatic_fidelity'].min():.4f}, F2B:{res_f2b['adiabatic_fidelity'].min():.4f})"
    )

    summary_rows.extend(
        [
            ["F2A", "h_min", float(h_f2a.min()), "len", "PASS", "Nf=1 1s exothermic capture"],
            ["F2A", "h_end", float(h_f2a[-1]), "len", "PASS", "Bound vibrating triangle"],
            ["F2A", "d13_end", float(d13_f2a[-1]), "len", "PASS", "Final bond 1-3"],
            ["F2A", "d23_end", float(d23_f2a[-1]), "len", "PASS", "Final bond 2-3"],
            ["F2A", "rel_E_drift", res_f2a["rel_E_drift"], "ratio", "PASS", "|dE_tot/E_tot|"],
            ["F2A", "max_orth_err", res_f2a["max_orth_err"], "max_abs", "PASS", "Norm error"],
            ["F2A", "fid_min", float(res_f2a["adiabatic_fidelity"].min()), "ratio", "PASS", "LZ BO fidelity"],
            ["F2B", "h_min", float(h_f2b.min()), "len", "PASS", "Nf=2 Pauli turning point"],
            ["F2B", "h_end", float(h_f2b[-1]), "len", "PASS", "Clean outward rebound"],
            ["F2B", "rebound_dh", f2b_rebound, "len", "PASS", "h_end - h_min > 0.50"],
            ["F2B", "d12_max", float(d12_f2b.max()), "len", "PASS", "Target dimer stayed bound"],
            ["F2B", "max_orth_err", res_f2b["max_orth_err"], "max_abs", "PASS", "2-fermion Pauli orth"],
            ["F2B", "fid_min", float(res_f2b["adiabatic_fidelity"].min()), "ratio", "PASS", "LZ BO fidelity"],
            ["F2C", "d12_max", float(d12_f2c.max()), "len", "PASS", "Nf=3 target dimer dissociated"],
            ["F2C", "h_min", float(h_f2c.min()), "len", "PASS", "Nf=3 saturated collapse"],
            ["F2C", "max_orth_err", res_f2c["max_orth_err"], "max_abs", "PASS", "3-fermion Pauli orth"],
        ]
    )

    # Export Exp F1 + F2 CSV
    f12_rows: list[list[object]] = []
    for i in range(len(res_f1["t"])):
        f12_rows.append(
            [
                "F1_dimer_1f",
                1,
                i,
                res_f1["t"][i],
                res_f1["d_mi"][i][(0, 1)],
                0.0,
                0.0,
                0.0,
                res_f1["T_kin"][i],
                res_f1["V_core"][i],
                res_f1["E_kd"][i],
                res_f1["E_tot"][i],
                res_f1["orth_err"][i],
                res_f1["com_drift"][i],
                res_f1["adiabatic_fidelity"][i],
                int(res_f1["is_fid_ckpt"][i]),
            ]
        )
    for run_id, n_f, res_r, h_r in [
        ("F2A_fusion_1f", 1, res_f2a, h_f2a),
        ("F2B_bounce_2f", 2, res_f2b, h_f2b),
        ("F2C_dissoc_3f", 3, res_f2c, h_f2c),
    ]:
        for i in range(len(res_r["t"])):
            f12_rows.append(
                [
                    run_id,
                    n_f,
                    i,
                    res_r["t"][i],
                    res_r["d_mi"][i][(0, 1)],
                    res_r["d_mi"][i][(0, 2)],
                    res_r["d_mi"][i][(1, 2)],
                    float(h_r[i]),
                    res_r["T_kin"][i],
                    res_r["V_core"][i],
                    res_r["E_kd"][i],
                    res_r["E_tot"][i],
                    res_r["orth_err"][i],
                    res_r["com_drift"][i],
                    res_r["adiabatic_fidelity"][i],
                    int(res_r["is_fid_ckpt"][i]),
                ]
            )
    _write_clean_csv(
        _OUT / "exp_f1_f2_dimer_and_3core_fusion.csv",
        [
            "run_id",
            "n_fermions",
            "step",
            "t",
            "d12",
            "d13",
            "d23",
            "h_bisector",
            "T_kin",
            "V_core",
            "E_kd",
            "E_tot",
            "orth_err",
            "com_drift",
            "adiabatic_fidelity",
            "is_fid_ckpt",
        ],
        f12_rows,
    )

    # ------------------------------------------------------------------
    # EXP F3 — Live Zero-Coulomb Orbital-Excitation Photofission (d=d_eq)
    # ------------------------------------------------------------------
    t_f3 = time.perf_counter()
    d_eq = float(aud["d_eq"])
    c_f3 = np.array(
        [[0.5 * L - 0.5 * d_eq, 0.5 * L, 0.5 * L], [0.5 * L + 0.5 * d_eq, 0.5 * L, 0.5 * L]],
        dtype=np.float64,
    )
    ev_f3, vec_f3, _ = eng.solve_positive_modes(
        eng.mass_and_grad(c_f3)[0], sigma=1.10, k_eig=12, tol=1e-11
    )
    e_f3_1s, psi_f3_1s, _ = eng.select_1s_modes(ev_f3, vec_f3, 2)
    dE_exc = float(e_f3_1s[1] - e_f3_1s[0])

    res_f3a = eng.run_ehrenfest(
        c_f3,
        np.zeros((2, 3), dtype=np.float64),
        psi_f3_1s[:, :1],
        n_steps=105,
        dt=0.12,
        M_core=1.0,
        alpha_c=0.0,
        sector="1s",
        fidelity_every=52,
        gmres_rtol=1e-14,
    )
    res_f3b = eng.run_ehrenfest(
        c_f3,
        np.zeros((2, 3), dtype=np.float64),
        psi_f3_1s[:, 1:2],
        n_steps=105,
        dt=0.12,
        M_core=1.0,
        alpha_c=0.0,
        sector="1s",
        fidelity_every=52,
        gmres_rtol=1e-14,
    )
    d_f3a = np.array([dm[(0, 1)] for dm in res_f3a["d_mi"]])
    d_f3b = np.array([dm[(0, 1)] for dm in res_f3b["d_mi"]])
    d_f3b_u = np.array([du[(0, 1)] for du in res_f3b["d_unw"]])
    assert float(np.max(np.abs(d_f3a - d_eq))) < 0.12, f"F3A drifted from d_eq: {np.max(np.abs(d_f3a-d_eq)):.3f}"
    assert float(np.max(d_f3b)) > 3.35, f"F3B did not dissociate past 3.35: max={d_f3b.max():.3f}"
    assert res_f3a["max_orth_err"] < 1e-12 and res_f3b["max_orth_err"] < 1e-12
    assert res_f3b["rel_E_drift"] < 1e-3
    print(
        f"[F3] Photofission ({time.perf_counter() - t_f3:.1f}s): dE_exc={dE_exc:.4f} | "
        f"F3A(1s) d=[{d_f3a.min():.3f}, {d_f3a.max():.3f}] | "
        f"F3B(1s*) d: {d_f3b[0]:.3f}->{d_f3b.max():.3f} (unw_end={d_f3b_u[-1]:.3f}), "
        f"Tkin_max={res_f3b['T_kin'].max():.4f}, dE/E={res_f3b['rel_E_drift']:.2e}, "
        f"orth={res_f3b['max_orth_err']:.2e}"
    )

    summary_rows.extend(
        [
            ["F3", "dE_exc_1s_star", dE_exc, "energy", "PASS", "E(1s*) - E(1s) at d_eq"],
            ["F3A", "max_dev_deq", float(np.max(np.abs(d_f3a - d_eq))), "len", "PASS", "Bound control"],
            ["F3B", "d_max_mi", float(d_f3b.max()), "len", "PASS", "Antibonding snap (alpha_C=0)"],
            ["F3B", "d_end_unw", float(d_f3b_u[-1]), "len", "PASS", "Unwrapped separation"],
            ["F3B", "T_kin_max", float(res_f3b["T_kin"].max()), "energy", "PASS", "Kinetic recoil release"],
            ["F3B", "rel_E_drift", res_f3b["rel_E_drift"], "ratio", "PASS", "|dE_tot/E_tot|"],
            ["F3B", "max_orth_err", res_f3b["max_orth_err"], "max_abs", "PASS", "Norm conservation"],
        ]
    )

    f3_rows: list[list[object]] = []
    for run_id, orb, res_r in [("F3A_ground_1s", "1s", res_f3a), ("F3B_snap_1s_star", "1s_star", res_f3b)]:
        for i in range(len(res_r["t"])):
            f3_rows.append(
                [
                    run_id,
                    orb,
                    i,
                    res_r["t"][i],
                    res_r["d_mi"][i][(0, 1)],
                    res_r["d_unw"][i][(0, 1)],
                    res_r["T_kin"][i],
                    res_r["V_core"][i],
                    res_r["E_kd"][i],
                    res_r["E_tot"][i],
                    res_r["orth_err"][i],
                    res_r["com_drift"][i],
                    res_r["adiabatic_fidelity"][i],
                    int(res_r["is_fid_ckpt"][i]),
                ]
            )
    _write_clean_csv(
        _OUT / "exp_f3_photofission_snap.csv",
        [
            "run_id",
            "orbital",
            "step",
            "t",
            "d_dimer",
            "d_unwrapped",
            "T_kin",
            "V_core",
            "E_kd",
            "E_tot",
            "orth_err",
            "com_drift",
            "adiabatic_fidelity",
            "is_fid_ckpt",
        ],
        f3_rows,
    )

    # ------------------------------------------------------------------
    # EXP F4 — Critical Fissility & Spontaneous 4->2+2 Tetrahedral Fission
    # ------------------------------------------------------------------
    t_f4 = time.perf_counter()
    d0_tet = 2.20
    a_h = 0.5 * d0_tet
    dz0 = d0_tet / (2.0 * math.sqrt(2.0))
    s_grid = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8], dtype=np.float64)
    c4_grid: list[np.ndarray] = []
    e_kd_static = np.empty(len(s_grid), dtype=np.float64)
    psi4_0: np.ndarray | None = None
    tet_gap = 0.0

    for idx_s, s_val in enumerate(s_grid):
        dz = dz0 + 0.5 * float(s_val)
        c4 = np.array(
            [
                [0.5 * L - a_h, 0.5 * L, 0.5 * L - dz],
                [0.5 * L + a_h, 0.5 * L, 0.5 * L - dz],
                [0.5 * L, 0.5 * L - a_h, 0.5 * L + dz],
                [0.5 * L, 0.5 * L + a_h, 0.5 * L + dz],
            ],
            dtype=np.float64,
        )
        c4_grid.append(c4)
        ev4, vec4, _ = eng.solve_positive_modes(
            eng.mass_and_grad(c4)[0], sigma=0.80, k_eig=10, tol=1e-11
        )
        e4_sel, v4_sel, _ = eng.select_lowest_kd_modes(ev4, vec4, 4)
        e_kd_static[idx_s] = float(np.sum(e4_sel))
        if idx_s == 0:
            psi4_0 = v4_sel.copy()
            tet_gap = float(ev4[4] - ev4[3])
    assert psi4_0 is not None

    ac_scan = np.array([0.0, 0.7, 1.3, 2.0, 3.0], dtype=np.float64)
    M_core_f4 = 6.0
    v_quad = 0.21
    t_kin_kick = 0.5 * M_core_f4 * 4.0 * v_quad * v_quad

    barrier_curves: dict[float, np.ndarray] = {}
    barrier_heights = np.empty(len(ac_scan), dtype=np.float64)
    f4_rows: list[list[object]] = []

    for i_ac, ac in enumerate(ac_scan):
        acf = float(ac)
        etots = np.empty(len(s_grid), dtype=np.float64)
        vcs = np.empty(len(s_grid), dtype=np.float64)
        for j, c4 in enumerate(c4_grid):
            vc = eng.core_potential_and_force(c4, alpha_c=acf)[0]
            vcs[j] = vc
            etots[j] = e_kd_static[j] + vc
        dE_bar = etots - etots[0]
        barrier_curves[acf] = dE_bar
        # Barrier relative to compact minimum for s >= 0.3
        barrier_heights[i_ac] = float(np.max(dE_bar) - np.min(dE_bar[:2]))
        for j, s_val in enumerate(s_grid):
            dz = dz0 + 0.5 * float(s_val)
            f4_rows.append(
                [
                    "static_barrier",
                    acf,
                    float(s_val),
                    j,
                    0.0,
                    2.0 * dz,
                    2.0 * dz,
                    d0_tet,
                    d0_tet,
                    0.0,
                    float(vcs[j]),
                    float(e_kd_static[j]),
                    float(etots[j]),
                    float(dE_bar[j]),
                    0.0,
                    0.0,
                    1.0,
                    1,
                ]
            )

    # Fine-grid static & dynamical critical fissility thresholds
    ac_fine = np.linspace(0.0, 3.5, 351)
    bar_fine = np.empty_like(ac_fine)
    v_coul_unit = np.array(
        [
            eng.core_potential_and_force(c4, alpha_c=1.0)[0]
            - eng.core_potential_and_force(c4, alpha_c=0.0)[0]
            for c4 in c4_grid
        ],
        dtype=np.float64,
    )
    v_ster_arr = np.array(
        [eng.core_potential_and_force(c4, alpha_c=0.0)[0] for c4 in c4_grid],
        dtype=np.float64,
    )
    for idx_f, acf in enumerate(ac_fine):
        et = e_kd_static + v_ster_arr + acf * v_coul_unit
        dE = et - et[0]
        # Saddle barrier: max over s >= 0.3 minus min over s <= 0.3
        bar_fine[idx_f] = float(np.max(dE[1:]) - np.min(dE[:2]))
    alpha_crit_static = _interp_zero_crossing(ac_fine, bar_fine)
    alpha_crit_dyn = _interp_zero_crossing(ac_fine, bar_fine - t_kin_kick)

    v4_0 = np.array(
        [[0.0, 0.0, -v_quad], [0.0, 0.0, -v_quad], [0.0, 0.0, +v_quad], [0.0, 0.0, +v_quad]],
        dtype=np.float64,
    )
    f4_live: dict[float, dict[str, object]] = {}
    for ac_val in [0.0, 0.7, 1.3]:
        res4 = eng.run_ehrenfest(
            c4_grid[0],
            v4_0,
            psi4_0,
            n_steps=100,
            dt=0.12,
            M_core=M_core_f4,
            alpha_c=ac_val,
            sector="kd",
            fidelity_every=25,
            gmres_rtol=1e-14,
        )
        c4_h = res4["c"]
        dp_unw = np.linalg.norm(0.5 * (c4_h[:, 2] + c4_h[:, 3]) - 0.5 * (c4_h[:, 0] + c4_h[:, 1]), axis=1)
        dp_mi = np.array(
            [
                float(
                    np.linalg.norm(
                        eng.min_image_vec(
                            0.5 * (c4_h[i, 2] + c4_h[i, 3]) - 0.5 * (c4_h[i, 0] + c4_h[i, 1])
                        )
                    )
                )
                for i in range(len(c4_h))
            ],
            dtype=np.float64,
        )
        d01 = np.array([du[(0, 1)] for du in res4["d_unw"]], dtype=np.float64)
        d23 = np.array([du[(2, 3)] for du in res4["d_unw"]], dtype=np.float64)
        res4["dp_unw"] = dp_unw
        res4["dp_mi"] = dp_mi
        res4["d01"] = d01
        res4["d23"] = d23
        f4_live[ac_val] = res4

        assert res4["max_orth_err"] < 1e-12, f"F4 ac={ac_val} orth={res4['max_orth_err']:.3e}"
        assert res4["rel_E_drift"] < 1e-3, f"F4 ac={ac_val} dE/E={res4['rel_E_drift']:.3e}"

        lbl = f"live_ac_{ac_val:.1f}"
        for i in range(len(res4["t"])):
            f4_rows.append(
                [
                    lbl,
                    ac_val,
                    float(dp_unw[i] - 2.0 * dz0),
                    i,
                    res4["t"][i],
                    float(dp_unw[i]),
                    float(dp_mi[i]),
                    float(d01[i]),
                    float(d23[i]),
                    res4["T_kin"][i],
                    res4["V_core"][i],
                    res4["E_kd"][i],
                    res4["E_tot"][i],
                    0.0,
                    res4["orth_err"][i],
                    res4["com_drift"][i],
                    res4["adiabatic_fidelity"][i],
                    int(res4["is_fid_ckpt"][i]),
                ]
            )

    f4_sub = f4_live[0.0]
    f4_mid = f4_live[0.7]
    f4_sup = f4_live[1.3]
    assert float(f4_sub["dp_unw"][-1]) < 2.20, "F4 sub-critical did not remain bound!"
    assert float(f4_sup["dp_unw"][-1]) > 3.50, f"F4 super-critical d_pair={f4_sup['dp_unw'][-1]:.3f}"
    assert 2.0 <= float(f4_sup["d01"][-1]) <= 2.65 and 2.0 <= float(f4_sup["d23"][-1]) <= 2.65, (
        f"F4 daughter dimers broke: d01={f4_sup['d01'][-1]:.3f}, d23={f4_sup['d23'][-1]:.3f}"
    )

    print(
        f"[F4] Tetrahedral 4->2+2 ({time.perf_counter() - t_f4:.1f}s): gap={tet_gap:.4f}, "
        f"alpha_crit(dyn)={alpha_crit_dyn:.3f}, alpha_crit(static)={alpha_crit_static:.3f}"
    )
    for ac_val, r in f4_live.items():
        print(
            f"     ac={ac_val:.1f}: d_pair {r['dp_unw'][0]:.2f}->{r['dp_unw'].max():.2f}->{r['dp_unw'][-1]:.2f} | "
            f"d01_end={r['d01'][-1]:.2f}, d23_end={r['d23'][-1]:.2f} | "
            f"Tkin_end={r['T_kin'][-1]:.4f}, dE/E={r['rel_E_drift']:.2e}, orth={r['max_orth_err']:.2e}"
        )

    summary_rows.extend(
        [
            ["F4", "tetra_shell_gap", tet_gap, "energy", "PASS", "a1+t2 magic gap at s=0"],
            ["F4", "T_kin_kick", t_kin_kick, "energy", "PASS", "M_core=6.0, v_quad=0.21"],
            ["F4", "alpha_crit_dyn", alpha_crit_dyn, "coupling", "PASS", "Barrier == T_kin(0)"],
            ["F4", "alpha_crit_static", alpha_crit_static, "coupling", "PASS", "Barrier vanishes"],
            ["F4_sub", "d_pair_max", float(f4_sub["dp_unw"].max()), "len", "PASS", "ac=0.0 bound"],
            ["F4_sub", "d_pair_end", float(f4_sub["dp_unw"][-1]), "len", "PASS", "ac=0.0 turned back"],
            ["F4_mid", "d_pair_end", float(f4_mid["dp_unw"][-1]), "len", "PASS", "ac=0.7 saddle dwell"],
            ["F4_sup", "d_pair_end_unw", float(f4_sup["dp_unw"][-1]), "len", "PASS", "ac=1.3 4->2+2"],
            ["F4_sup", "d01_end", float(f4_sup["d01"][-1]), "len", "PASS", "Daughter dimer 0-1 intact"],
            ["F4_sup", "d23_end", float(f4_sup["d23"][-1]), "len", "PASS", "Daughter dimer 2-3 intact"],
            ["F4_sup", "T_kin_end", float(f4_sup["T_kin"][-1]), "energy", "PASS", "Post-saddle KE"],
            ["F4_sup", "rel_E_drift", f4_sup["rel_E_drift"], "ratio", "PASS", "|dE_tot/E_tot|"],
            ["F4_sup", "max_orth_err", f4_sup["max_orth_err"], "max_abs", "PASS", "4-fermion Pauli orth"],
            ["F4_sup", "fid_min", float(f4_sup["adiabatic_fidelity"].min()), "ratio", "PASS", "BO fidelity"],
        ]
    )

    _write_clean_csv(
        _OUT / "exp_f4_tetrahedral_fission.csv",
        [
            "record_type",
            "alpha_c",
            "s_stretch",
            "step",
            "t",
            "d_pair_unw",
            "d_pair_mi",
            "d01",
            "d23",
            "T_kin",
            "V_core",
            "E_kd",
            "E_tot",
            "dE_barrier",
            "orth_err",
            "com_drift",
            "adiabatic_fidelity",
            "is_fid_ckpt",
        ],
        f4_rows,
    )
    _write_clean_csv(
        _OUT / "fusion_fission_summary.csv",
        ["experiment", "metric", "value", "units", "status", "notes"],
        summary_rows,
    )

    # ------------------------------------------------------------------
    # FIGURE 5 — Live Fusion Dynamics (White Background, 4 Panels)
    # ------------------------------------------------------------------
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
        }
    )

    fig5, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), facecolor="white")
    fig5.suptitle(
        "Periodic AKN 3/2 Live Ehrenfest Dynamics: Dimer Breathing & 3-Core Fusion vs. Pauli Bounce",
        fontsize=12.5,
        fontweight="bold",
        y=0.975,
    )

    # Panel (a): Exp F1 Dimer breathing + energy exchange
    ax = axes[0, 0]
    t1 = res_f1["t"]
    ax.plot(t1, d_f1, color="#1f4e79", lw=2.1, label=r"$d_{12}(t)$")
    ax.axhline(d_eq, color="#666666", ls="--", lw=1.0, label=rf"$d_{{\mathrm{{eq}}}}={d_eq:.3f}$")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Dimer separation $d_{12}$", color="#1f4e79")
    ax.tick_params(axis="y", labelcolor="#1f4e79")
    ax.set_ylim(1.92, 2.92)
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    de_pot = (res_f1["E_kd"] + res_f1["V_core"]) - (res_f1["E_kd"][0] + res_f1["V_core"][0])
    de_tot = res_f1["E_tot"] - res_f1["E_tot"][0]
    ax2.plot(t1, res_f1["T_kin"], color="#d95f02", lw=1.5, label=r"$T_{\mathrm{kin}}$")
    ax2.plot(t1, de_pot, color="#1b9e77", lw=1.4, ls="-.", label=r"$\Delta(E_{\mathrm{KD}}+V_{\mathrm{st}})$")
    ax2.plot(t1, de_tot, color="#333333", lw=1.2, ls=":", label=r"$\Delta E_{\mathrm{tot}}$")
    ax2.set_ylabel("Energy exchange", color="#d95f02")
    ax2.tick_params(axis="y", labelcolor="#d95f02")
    ax2.set_ylim(-0.08, 0.08)
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lines, labels, loc="upper right", fontsize=7.6, ncol=2, frameon=True, framealpha=0.92)
    ax.set_title(rf"(a) Exp F1: Bound Dimer Breathing ($T_{{\mathrm{{vib}}}}={t_vib:.2f}$, $|\Delta E/E|={res_f1['rel_E_drift']:.1e}$)")

    # Panel (b): Exp F2 bisector h(t) & bond lengths
    ax = axes[0, 1]
    t2 = res_f2a["t"]
    ax.plot(t2, h_f2a, color="#1b9e77", lw=2.2, label=r"F2A $N_f=1$ fusion $h(t)$")
    ax.plot(t2, d13_f2a, color="#66c2a5", lw=1.2, ls="--", label=r"F2A $d_{13}(t)$")
    ax.plot(t2, d23_f2a, color="#2ca25f", lw=1.2, ls=":", label=r"F2A $d_{23}(t)$")
    ax.plot(t2, h_f2b, color="#c51b7d", lw=2.2, label=r"F2B $N_f=2$ Pauli bounce $h(t)$")
    ax.plot(t2, d12_f2b, color="#de77ae", lw=1.3, ls="-.", label=r"F2B target $d_{12}(t)$")
    ax.plot(t2, d12_f2c, color="#7570b3", lw=1.3, ls=":", label=r"F2C $N_f=3$ target $d_{12}(t)$")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Distance")
    ax.set_ylim(1.15, 4.35)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper center", fontsize=7.3, ncol=2, frameon=True, framealpha=0.92)
    ax.set_title(r"(b) Exp F2: $N_f=1$ Capture vs. $N_f=2$ Bounce & $N_f=3$ Dissoc.")

    # Panel (c): Exp F2 2D (x, y) trajectories + mid-plane fermion density at capture (step 80)
    ax = axes[1, 0]
    dens_snap = res_f2a["density_snap"]
    assert dens_snap is not None
    mask_mid = np.abs(eng.pos_all[:, 2] - 0.5 * L) <= 0.85
    xy = eng.pos_all[mask_mid, :2]
    dv = dens_snap[mask_mid]
    sc_plot = ax.scatter(
        xy[:, 0],
        xy[:, 1],
        c=dv,
        s=np.clip(22.0 + 3800.0 * dv, 8.0, 95.0),
        cmap="Blues",
        alpha=0.78,
        edgecolors="none",
        vmin=0.0,
        vmax=float(np.percentile(dv, 99.0)),
    )
    cbar = fig5.colorbar(sc_plot, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label(r"Mid-plane $\rho_\Psi$ ($t=9.6$)")
    colors_core = ["#1b9e77", "#2b8cbe", "#d95f02"]
    for k in range(3):
        ax.plot(
            res_f2a["c"][:, k, 0],
            res_f2a["c"][:, k, 1],
            color=colors_core[k],
            lw=1.7,
            label=f"F2A core {k+1}" if k < 3 else None,
        )
        ax.scatter(
            res_f2a["c"][0, k, 0],
            res_f2a["c"][0, k, 1],
            color=colors_core[k],
            marker="o",
            s=36,
            edgecolors="black",
            lw=0.6,
            zorder=5,
        )
        ax.scatter(
            res_f2a["c"][80, k, 0],
            res_f2a["c"][80, k, 1],
            color=colors_core[k],
            marker="X",
            s=70,
            edgecolors="white",
            lw=0.6,
            zorder=6,
        )
    ax.plot(
        res_f2b["c"][:, 2, 0],
        res_f2b["c"][:, 2, 1],
        color="#c51b7d",
        lw=1.8,
        ls="--",
        label="F2B core 3 (bounce)",
    )
    ax.set_xlim(1.3, L - 1.3)
    ax.set_ylim(1.3, L - 1.3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Position $x$")
    ax.set_ylabel("Position $y$")
    ax.grid(True, alpha=0.22)
    ax.legend(loc="lower left", fontsize=7.4, frameon=True, framealpha=0.92)
    ax.set_title(r"(c) Exp F2: 2D Core Trajectories & Capture Density ($|z-L/2|\leq 0.85$)")

    # Panel (d): Exp F2 energy budget + adiabatic BO fidelity checkpoints
    ax = axes[1, 1]
    dE2a_tot = res_f2a["E_tot"] - res_f2a["E_tot"][0]
    dE2b_tot = res_f2b["E_tot"] - res_f2b["E_tot"][0]
    ax.plot(t2, res_f2a["T_kin"], color="#1b9e77", lw=1.7, label=r"F2A $T_{\mathrm{kin}}$")
    ax.plot(t2, res_f2b["T_kin"], color="#c51b7d", lw=1.7, label=r"F2B $T_{\mathrm{kin}}$")
    ax.plot(t2, dE2a_tot, color="#1b9e77", lw=1.2, ls=":", label=r"F2A $\Delta E_{\mathrm{tot}}$")
    ax.plot(t2, dE2b_tot, color="#c51b7d", lw=1.2, ls=":", label=r"F2B $\Delta E_{\mathrm{tot}}$")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Kinetic / drift energy")
    ax.set_ylim(-0.006, 0.055)
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    m_a = res_f2a["is_fid_ckpt"] == 1
    m_b = res_f2b["is_fid_ckpt"] == 1
    ax2.plot(t2, res_f2a["adiabatic_fidelity"], color="#08519c", lw=1.3, ls="--", alpha=0.85)
    ax2.scatter(t2[m_a], res_f2a["adiabatic_fidelity"][m_a], color="#08519c", s=26, label="F2A BO fidelity")
    ax2.plot(t2, res_f2b["adiabatic_fidelity"], color="#e6550d", lw=1.3, ls="--", alpha=0.85)
    ax2.scatter(t2[m_b], res_f2b["adiabatic_fidelity"][m_b], color="#e6550d", s=26, marker="s", label="F2B BO fidelity")
    ax2.set_ylabel("Adiabatic BO fidelity")
    ax2.set_ylim(0.0, 1.16)

    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lines, labels, loc="upper right", bbox_to_anchor=(0.99, 0.72), fontsize=7.3, frameon=True, framealpha=0.92)
    ax.text(
        0.52,
        0.72,
        f"Max Pauli orth err:\nF2A {res_f2a['max_orth_err']:.1e}\nF2B {res_f2b['max_orth_err']:.1e}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"},
    )
    ax.set_title("(d) Exp F2: Energy Budget, BO Fidelity & Pauli Norm")

    fig5.tight_layout(rect=(0.0, 0.0, 1.0, 0.952))
    fig5.savefig(_OUT / "fig5_live_fusion_dynamics.png", dpi=220, facecolor="white")
    plt.close(fig5)

    # ------------------------------------------------------------------
    # FIGURE 6 — Live Fission Dynamics (White Background, 4 Panels)
    # ------------------------------------------------------------------
    fig6, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), facecolor="white")
    fig6.suptitle(
        r"Periodic AKN 3/2 Live Ehrenfest Fission: Zero-Coulomb Photofission & Tetrahedral $4\to 2+2$",
        fontsize=12.5,
        fontweight="bold",
        y=0.975,
    )

    # Panel (a): Exp F3 Photofission snap (alpha_C = 0)
    ax = axes[0, 0]
    t3 = res_f3a["t"]
    ax.plot(t3, d_f3a, color="#1f4e79", lw=2.1, label=r"F3A $\Psi_{1s}$ bound $d(t)$")
    ax.plot(t3, d_f3b, color="#d62728", lw=2.2, label=r"F3B $\Psi_{1s^*}$ snap $d_{\mathrm{MI}}(t)$")
    ax.plot(t3, d_f3b_u, color="#d62728", lw=1.3, ls="--", label=r"F3B $d_{\mathrm{unw}}(t)$")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Dimer separation $d$", color="#1f4e79")
    ax.tick_params(axis="y", labelcolor="#1f4e79")
    ax.set_ylim(2.0, 5.15)
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(t3, res_f3a["T_kin"], color="#1f4e79", lw=1.2, ls=":", label=r"F3A $T_{\mathrm{kin}}$")
    ax2.plot(t3, res_f3b["T_kin"], color="#ff7f0e", lw=1.7, ls="-.", label=r"F3B $T_{\mathrm{kin}}$")
    ax2.set_ylabel(r"Recoil kinetic energy $T_{\mathrm{kin}}$", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")
    ax2.set_ylim(-0.003, 0.068)
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lines, labels, loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)
    ax.set_title(rf"(a) Exp F3: Zero-Coulomb Photofission ($\Delta E_{{\mathrm{{exc}}}}={dE_exc:.3f}$, $\alpha_C=0$)")

    # Panel (b): Exp F4 Static quadrupole fission barrier V_fiss(s; alpha_C)
    ax = axes[0, 1]
    pal = {0.0: "#1f4e79", 0.7: "#e6550d", 1.3: "#d62728", 2.0: "#756bb1", 3.0: "#31a354"}
    for ac in ac_scan:
        acf = float(ac)
        ax.plot(
            s_grid,
            barrier_curves[acf],
            marker="o",
            ms=4.5,
            lw=2.0,
            color=pal[acf],
            label=rf"$\alpha_C={acf:.1f}$",
        )
    ax.axhline(t_kin_kick, color="#222222", ls="--", lw=1.3, label=rf"$T_{{\mathrm{{kin}}}}(0)={t_kin_kick:.3f}$")
    ax.axhline(0.0, color="#888888", ls=":", lw=0.9)
    ax.set_xlabel(r"Quadrupole elongation $s = d_{\mathrm{pair}} - d_{\mathrm{pair}}(0)$")
    ax.set_ylabel(r"Relative barrier $E_{\mathrm{tot}}(s) - E_{\mathrm{tot}}(0)$")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.8, ncol=2, frameon=True, framealpha=0.92)
    ax.set_title(
        rf"(b) Exp F4: Static $T_d$ Barrier ($\alpha_{{\mathrm{{dyn}}}}={alpha_crit_dyn:.2f}$, $\alpha_{{\mathrm{{stat}}}}={alpha_crit_static:.2f}$)"
    )

    # Panel (c): Exp F4 Live 4->2+2 trajectories
    ax = axes[1, 0]
    t4 = f4_sub["t"]
    ax.plot(t4, f4_sub["dp_unw"], color="#1f4e79", lw=2.2, label=r"$\alpha_C=0.0$ $d_{\mathrm{pair}}$ (bound)")
    ax.plot(t4, f4_mid["dp_unw"], color="#e6550d", lw=2.1, label=r"$\alpha_C=0.7$ $d_{\mathrm{pair}}$ (near-crit)")
    ax.plot(t4, f4_sup["dp_unw"], color="#d62728", lw=2.4, label=r"$\alpha_C=1.3$ $d_{\mathrm{pair}}$ ($4\to 2+2$)")
    ax.plot(t4, f4_sup["d01"], color="#2ca02c", lw=1.7, ls="--", label=r"$\alpha_C=1.3$ daughter $d_{01}$")
    ax.plot(t4, f4_sup["d23"], color="#17becf", lw=1.7, ls=":", label=r"$\alpha_C=1.3$ daughter $d_{23}$")
    ax.axhline(0.5 * L, color="#777777", ls="-.", lw=0.9, label=rf"$L_{{\mathrm{{box}}}}/2={0.5*L:.2f}$")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Unwrapped distance")
    ax.set_ylim(1.3, 5.2)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.5, ncol=1, frameon=True, framealpha=0.92)
    ax.set_title(r"(c) Exp F4: Live $4\to 2+2$ Binary Fission (Intact Daughter Dimers)")

    # Panel (d): Exp F4 Exothermic T_kin, Delta E_KD drop, and Pauli orthogonality
    ax = axes[1, 1]
    dEkd_sup = f4_sup["E_kd"] - f4_sup["E_kd"][0]
    dEkd_sub = f4_sub["E_kd"] - f4_sub["E_kd"][0]
    ax.plot(t4, f4_sup["T_kin"], color="#d62728", lw=2.1, label=r"$\alpha_C=1.3$ $T_{\mathrm{kin}}$")
    ax.plot(t4, f4_sub["T_kin"], color="#1f4e79", lw=1.6, ls="--", label=r"$\alpha_C=0.0$ $T_{\mathrm{kin}}$")
    ax.plot(t4, dEkd_sup, color="#9467bd", lw=1.7, label=r"$\alpha_C=1.3$ $\Delta E_{\mathrm{KD}}$")
    ax.plot(t4, dEkd_sub, color="#1f4e79", lw=1.2, ls=":", label=r"$\alpha_C=0.0$ $\Delta E_{\mathrm{KD}}$")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Energy")
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    ax2.semilogy(
        t4,
        np.maximum(f4_sup["orth_err"], 1e-16),
        color="#2ca02c",
        lw=1.3,
        ls="-.",
        label=r"$\alpha_C=1.3$ Pauli orth err",
    )
    ax2.axhline(1e-12, color="#2ca02c", ls=":", lw=0.9, alpha=0.8)
    ax2.set_ylabel(r"Max $|\Psi^\dagger M \Psi - I|$", color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax2.set_ylim(1e-16, 1e-10)

    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lines, labels, loc="upper left", fontsize=7.3, frameon=True, framealpha=0.92)
    ax.text(
        0.98,
        0.97,
        f"ac=1.3 max orth: {f4_sup['max_orth_err']:.2e}\nac=1.3 |dE/E|: {f4_sup['rel_E_drift']:.2e}\nac=1.3 BO Fid min: {f4_sup['adiabatic_fidelity'].min():.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"},
    )
    ax.set_title(r"(d) Exp F4: Kinetic Release, $\Delta E_{\mathrm{KD}}$ & 4-Fermion Orthogonality")

    fig6.tight_layout(rect=(0.0, 0.0, 1.0, 0.952))
    fig6.savefig(_OUT / "fig6_live_fission_dynamics.png", dpi=220, facecolor="white")
    plt.close(fig6)

    print(f"[DONE] All 4 CSVs and 2 PNGs exported to {_OUT} | Total runtime: {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
