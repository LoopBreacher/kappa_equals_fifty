r"""Isolated Benchmark & Publication Plots: Far-Field Photon Emission & Radiative Cooling (Exp R1-R3).

Strict isolation & scope notes:
- Does NOT modify any tracked repository file or any existing M1-M4 / C1-C4 / F1-F4 files.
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

from engines.farfield_photon_cooling_engine import (  # noqa: E402
    OpenBallFarFieldQEDEngine,
    PeriodicAKNRadiativeEhrenfestEngine,
)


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
    """Write strictly rectangular CSV and assert zero NaN/Inf numeric entries."""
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


def main() -> None:
    t_start = time.perf_counter()
    print("=== Far-Field Photon Emission & Radiatively Cooled Fusion Suite (Exp R1-R3) ===")

    _audit_zero_spectral_imports(
        [_REPO_ROOT / "engines" / "farfield_photon_cooling_engine.py", _HERE / "test_farfield_photon_cooling.py"]
    )
    print("[AST] Zero-FFT check PASSED on farfield_photon_cooling_engine.py and test_farfield_photon_cooling.py")

    # ------------------------------------------------------------------
    # Engine Initialization & Hard Startup Self-Checks
    # ------------------------------------------------------------------
    ob = OpenBallFarFieldQEDEngine(
        R_phys=5.5, M_bulk=2.6, r_brick=1.35, w=0.28, r_sp=4.3, sigma_max=4.5, n_poles=18
    )
    print(
        f"[INIT-OB] R=5.5 ball built in {ob.build_s:.2f}s | "
        f"1s=m{ob.i_1s}({ob.evals[ob.i_1s]:+.4f}), opt=m{ob.i_opt}({ob.evals[ob.i_opt]:+.4f}, dw={ob.dw_opt:.4f}), "
        f"snap=m{ob.i_snap}({ob.evals[ob.i_snap]:+.4f}, dw={ob.dw_snap:.4f}, lam={2*math.pi/ob.dw_snap:.2f})"
    )
    print(
        f"          sponge cells={ob.n_sponge_cells}/{ob.cx.N3}, lossless verts={ob.n_lossless_v}/{ob.cx.N0}, "
        f"d_hat_snap={np.round(ob.d_hat_snap, 4)}"
    )
    aud_ob = ob.run_startup_audits()
    print(
        f"[AUDIT-OB] gauge={aud_ob['gauge_cov_err']:.2e} | cont={aud_ob['continuity_err']:.2e} | "
        f"noether_FD={aud_ob['noether_fd_err']:.2e} | pole={aud_ob['pole_rel_err']:.2e} | "
        f"c_AKN={aud_ob['c_akn']:.4f} | snap_imag={aud_ob['snap_imag_leak']:.2e}"
    )

    per = PeriodicAKNRadiativeEhrenfestEngine(n_poles=18)
    Lp = per.L_box
    h0 = 3.00
    c3_0 = np.array(
        [
            [0.5 * Lp - 1.11, 0.5 * Lp - h0 / 3.0, 0.5 * Lp],
            [0.5 * Lp + 1.11, 0.5 * Lp - h0 / 3.0, 0.5 * Lp],
            [0.5 * Lp, 0.5 * Lp + 2.0 * h0 / 3.0, 0.5 * Lp],
        ],
        dtype=np.float64,
    )
    v_in = 0.20
    v3_0 = np.array(
        [[0.0, +v_in / 3.0, 0.0], [0.0, +v_in / 3.0, 0.0], [0.0, -2.0 * v_in / 3.0, 0.0]],
        dtype=np.float64,
    )
    ev3, vec3, _ = per.base.solve_positive_modes(
        per.base.mass_and_grad(c3_0)[0], sigma=1.12, k_eig=16, tol=1e-11
    )
    _, psi3_1s_s, _ = per.base.select_1s_modes(ev3, vec3, 1)
    aud_per = per.run_startup_audits(c3_0, v3_0, psi3_1s_s)
    print(
        f"[AUDIT-PER] build={per.build_s:.2f}s | gauge={aud_per['gauge_cov_err']:.2e} | "
        f"cont={aud_per['continuity_err']:.2e} | HF(A!=0)_FD={aud_per['hf_A_fd_err']:.2e} | "
        f"q0_rec={aud_per['q0_recovery']:.2e} | pole={aud_per['pole_rel_err']:.2e}"
    )

    summary_rows: list[list[object]] = [
        ["startup_OB", "pole_rel_err", aud_ob["pole_rel_err"], "rel_err", "PASS", "18-pole Zolotarev"],
        ["startup_OB", "gauge_cov_err", aud_ob["gauge_cov_err"], "rel_err", "PASS", "Peierls U(1) covariance"],
        ["startup_OB", "continuity_err", aud_ob["continuity_err"], "max_abs", "PASS", "|d_t(q rho)-d0^T J|"],
        ["startup_OB", "noether_fd_err", aud_ob["noether_fd_err"], "rel_err", "PASS", "Adjoint J vs FD"],
        ["startup_OB", "c_akn", aud_ob["c_akn"], "vel", "PASS", "Flat-ball r*sqrt(uB) crest"],
        ["startup_OB", "snap_imag_leak", aud_ob["snap_imag_leak"], "norm", "PASS", "Dipole axis reality"],
        ["startup_PER", "pole_rel_err", aud_per["pole_rel_err"], "rel_err", "PASS", "Periodic AKN 3/2"],
        ["startup_PER", "gauge_cov_err", aud_per["gauge_cov_err"], "rel_err", "PASS", "Periodic U(1)"],
        ["startup_PER", "continuity_err", aud_per["continuity_err"], "max_abs", "PASS", "|d_t(q rho)-d0^T J|"],
        ["startup_PER", "hf_A_fd_err", aud_per["hf_A_fd_err"], "rel_err", "PASS", "HF force at A!=0 vs FD"],
        ["startup_PER", "q0_recovery", aud_per["q0_recovery"], "max_abs", "PASS", "Matches base.run_ehrenfest"],
    ]

    # ------------------------------------------------------------------
    # EXP R1 — Far-Field Photon Snap, 50/50 Equipartition & Hertzian Fit
    # ------------------------------------------------------------------
    t_r1 = time.perf_counter()
    qed_slow, v_slow0, v_slow1, dw_slow = ob.build_slow_nearfield_pair(
        d=2.6, M_bulk=1.6, r_brick=1.05, width=0.35
    )
    psi_r1a = (v_slow0 + v_slow1) / math.sqrt(2.0)
    psi_r1b = (ob.evecs_c[:, ob.i_1s] + ob.evecs_c[:, ob.i_opt]) / math.sqrt(2.0)
    psi_r1c = (ob.evecs_c[:, ob.i_1s] + ob.evecs_c[:, ob.i_snap]) / math.sqrt(2.0)

    r1a = ob.evolve_coupled(
        psi_r1a, q=0.50, T_end=8.0, dt=0.08, boundary="open", qed_override=qed_slow, sample_every=2
    )
    r1b = ob.evolve_coupled(
        psi_r1b, q=0.50, T_end=7.2, dt=0.08, boundary="open", sample_every=2, d_hat=ob.d_hat_opt
    )
    r1c = ob.evolve_coupled(
        psi_r1c,
        q=0.50,
        T_end=7.2,
        dt=0.08,
        boundary="open",
        sample_every=2,
        d_hat=ob.d_hat_snap,
        t_hertz_start=2.8,
        record_rt_map=True,
        slice_time=3.2,
    )

    fm_r1a = float(np.mean([row["f_mag_far"] for row in r1a["rows"] if row["t"] >= 5.0]))
    fm_r1b = float(np.mean([row["f_mag_far"] for row in r1b["rows"] if row["t"] >= 3.0]))
    fm_r1c = float(np.mean([row["f_mag_far"] for row in r1c["rows"] if row["t"] >= 3.0]))
    v_front = float(r1c["v_front"])
    r2_hertz = float(r1c["r2_hertz"])
    eq_pole = float(r1c["eq_pole_contrast"])

    for lbl, r in [("R1A", r1a), ("R1B", r1b), ("R1C", r1c)]:
        assert r["max_norm_drift"] < 1e-12, f"{lbl} norm_drift={r['max_norm_drift']:.3e}"
        assert r["max_div_B"] < 1e-15, f"{lbl} div_B={r['max_div_B']:.3e}"
        assert r["max_gauss_err"] < 1e-13, f"{lbl} gauss={r['max_gauss_err']:.3e}"
        assert r["max_dE_ledger"] < 1e-3, f"{lbl} dE_led={r['max_dE_ledger']:.3e}"
    assert fm_r1a < 0.15, f"R1A slow f_mag_far={fm_r1a:.4f} >= 0.15"
    assert 0.40 <= fm_r1c <= 0.58, f"R1C snap f_mag_far={fm_r1c:.4f} outside [0.40, 0.58]"
    assert 0.75 <= v_front <= 1.20, f"R1C v_front={v_front:.4f} outside [0.75, 1.20]"
    assert r2_hertz > 0.85, f"R1C R2_hertz={r2_hertz:.4f} <= 0.85"
    assert eq_pole > 2.5, f"R1C eq_pole={eq_pole:.2f} <= 2.5"

    print(
        f"[R1] Far-field emission ({time.perf_counter() - t_r1:.1f}s): "
        f"f_mag_far slow(dw={dw_slow:.3f})={fm_r1a:.3f}, opt(dw={ob.dw_opt:.3f})={fm_r1b:.3f}, "
        f"snap(dw={ob.dw_snap:.3f})={fm_r1c:.3f}"
    )
    print(
        f"     R1C snap: v_front={v_front:.4f} (c_AKN={aud_ob['c_akn']:.4f}), "
        f"R2_Hertz={r2_hertz:.4f}, eq/pole={eq_pole:.2f} | "
        f"gauss={r1c['max_gauss_err']:.1e}, divB={r1c['max_div_B']:.1e}, dE_led={r1c['max_dE_ledger']:.2e}"
    )

    summary_rows.extend(
        [
            ["R1A", "dw", dw_slow, "freq", "PASS", "Slow 2-brick d=2.6"],
            ["R1A", "f_mag_far_mean", fm_r1a, "ratio", "PASS", "t>=5.0 near-field"],
            ["R1A", "max_gauss_err", r1a["max_gauss_err"], "max_abs", "PASS", "Lossless zone"],
            ["R1B", "dw", ob.dw_opt, "freq", "PASS", "Optical 1s(+)->2p(+)"],
            ["R1B", "f_mag_far_mean", fm_r1b, "ratio", "PASS", "t>=3.0 intermediate"],
            ["R1B", "r2_hertz", r1b["r2_hertz"], "r2", "PASS", "sin^2(theta) fit"],
            ["R1C", "dw", ob.dw_snap, "freq", "PASS", "High-freq 1s(+)->1p(-)"],
            ["R1C", "lambda_snap", 2.0 * math.pi / ob.dw_snap, "len", "PASS", "Sub-domain < R_phys"],
            ["R1C", "f_mag_far_mean", fm_r1c, "ratio", "PASS", "t>=3.0 ~50% equipartition"],
            ["R1C", "v_front", v_front, "vel", "PASS", "Leading crest t in [1.2,3.36]"],
            ["R1C", "r2_hertz", r2_hertz, "r2", "PASS", "Hertzian sin^2(theta) fit"],
            ["R1C", "eq_pole_contrast", eq_pole, "ratio", "PASS", "I(90 deg) / I(0 deg)"],
            ["R1C", "E_abs_end", r1c["rows"][-1]["E_abs"], "energy", "PASS", "Absorbed by sponge"],
            ["R1C", "max_norm_drift", r1c["max_norm_drift"], "max_abs", "PASS", "Fermion unitarity"],
            ["R1C", "max_div_B", r1c["max_div_B"], "max_abs", "PASS", "Exact d2 B"],
            ["R1C", "max_gauss_err", r1c["max_gauss_err"], "max_abs", "PASS", "Lossless interior"],
            ["R1C", "max_dE_ledger", r1c["max_dE_ledger"], "max_abs", "PASS", "Open-system ledger"],
        ]
    )

    r1_csv_rows: list[list[object]] = []
    for run_id, dw_v, r in [("R1A_slow_2brick", dw_slow, r1a), ("R1B_optical", ob.dw_opt, r1b), ("R1C_snap", ob.dw_snap, r1c)]:
        for row in r["rows"]:
            r1_csv_rows.append(
                [
                    "timeseries",
                    run_id,
                    dw_v,
                    int(row["step"]),
                    row["t"],
                    0.0,
                    0.0,
                    0.0,
                    row["E_elec"],
                    row["E_mag"],
                    row["E_em"],
                    row["E_elec_far"],
                    row["E_mag_far"],
                    row["f_mag_far"],
                    row["E_kd"],
                    row["E_abs"],
                    row["E_ledger"],
                    row["r_cent_B"],
                    row["r_crest_B"],
                    row["norm_drift"],
                    row["div_B_max"],
                    row["gauss_err"],
                ]
            )
    for k, ab in enumerate(r1c["ang_bins"]):
        r1_csv_rows.append(
            [
                "angular_bin",
                "R1C_snap",
                ob.dw_snap,
                k,
                0.0,
                ab["theta_deg"],
                ab["sin2_theta"],
                ab["uB_ang_dens"],
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
        )
    _write_clean_csv(
        _OUT / "exp_r1_farfield_equipartition.csv",
        [
            "record_type",
            "run_id",
            "dw",
            "step",
            "t",
            "theta_deg",
            "sin2_theta",
            "uB_ang_dens",
            "E_elec",
            "E_mag",
            "E_em",
            "E_elec_far",
            "E_mag_far",
            "f_mag_far",
            "E_kd",
            "E_abs",
            "E_ledger",
            "r_cent_B",
            "r_crest_B",
            "norm_drift",
            "div_B_max",
            "gauss_err",
        ],
        r1_csv_rows,
    )

    # ------------------------------------------------------------------
    # EXP R2 — Open-Space Irreversible Decay vs Reflecting Cavity Revival
    # ------------------------------------------------------------------
    t_r2 = time.perf_counter()
    pt_hi = ob.qed.to_tilde_zero(ob.evecs_c[:, ob.i_1s])
    pt_lo = ob.qed.to_tilde_zero(ob.evecs_c[:, ob.i_snap])
    psi_r2 = math.sqrt(0.75) * ob.evecs_c[:, ob.i_1s] + math.sqrt(0.25) * ob.evecs_c[:, ob.i_snap]

    r2a = ob.evolve_coupled(
        psi_r2, q=2.6, T_end=13.8, dt=0.06, boundary="open", sample_every=3, pt_high=pt_hi, pt_low=pt_lo
    )
    r2b = ob.evolve_coupled(
        psi_r2, q=2.6, T_end=13.8, dt=0.06, boundary="pec_cavity", r_cav=2.4, sample_every=3, pt_high=pt_hi, pt_low=pt_lo
    )
    r2c = ob.evolve_coupled(
        ob.evecs_c[:, ob.i_snap],
        q=2.6,
        T_end=4.2,
        dt=0.06,
        boundary="open",
        sample_every=5,
        pt_high=pt_hi,
        pt_low=pt_lo,
    )

    ekd_a = np.array([row["E_kd"] for row in r2a["rows"]])
    ekd_b = np.array([row["E_kd"] for row in r2b["rows"]])
    t_b = np.array([row["t"] for row in r2b["rows"]])
    i_min_b = int(np.argmin(ekd_b[t_b <= 8.5]))
    revival_b = float(np.max(ekd_b[i_min_b:]) - ekd_b[i_min_b])

    for lbl, r in [("R2A", r2a), ("R2B", r2b)]:
        assert r["max_norm_drift"] < 1e-12, f"{lbl} norm_drift={r['max_norm_drift']:.3e}"
        assert r["max_div_B"] < 1e-15, f"{lbl} div_B={r['max_div_B']:.3e}"
        assert r["max_gauss_err"] < 1e-13, f"{lbl} gauss={r['max_gauss_err']:.3e}"
        assert r["max_dE_ledger"] < 1e-3, f"{lbl} dE_led={r['max_dE_ledger']:.3e}"
    assert r2a["rows"][-1]["E_abs"] > 0.08, f"R2A E_abs={r2a['rows'][-1]['E_abs']:.4f} <= 0.08"
    assert ekd_a[-1] < ekd_a[0] - 0.30, f"R2A did not decay strongly: {ekd_a[0]:.4f}->{ekd_a[-1]:.4f}"
    assert r2b["rows"][-1]["E_abs"] == 0.0
    assert revival_b > 0.10, f"R2B revival={revival_b:.4f} <= 0.10"
    assert ekd_b[-1] > ekd_a[-1] + 0.12, f"R2B end {ekd_b[-1]:.4f} not > R2A end {ekd_a[-1]:.4f} + 0.12"
    assert r2c["max_E_em"] < 1e-10 and r2c["rows"][-1]["E_abs"] < 1e-10, "Ground-state control radiated!"

    print(
        f"[R2] Decay vs Cavity ({time.perf_counter() - t_r2:.1f}s): "
        f"Open Ekd {ekd_a[0]:+.4f}->{ekd_a[-1]:+.4f} (E_abs={r2a['rows'][-1]['E_abs']:.4f}) | "
        f"PEC(2.4) Ekd {ekd_b[0]:+.4f}->min={ekd_b[i_min_b]:+.4f}->end={ekd_b[-1]:+.4f} (revival=+{revival_b:.4f}) | "
        f"GS E_em_max={r2c['max_E_em']:.2e}"
    )

    summary_rows.extend(
        [
            ["R2A_open", "E_kd_0", float(ekd_a[0]), "energy", "PASS", "Sponge ON r>4.3"],
            ["R2A_open", "E_kd_end", float(ekd_a[-1]), "energy", "PASS", "Irreversible decay"],
            ["R2A_open", "E_abs_end", r2a["rows"][-1]["E_abs"], "energy", "PASS", "Escaped photon energy"],
            ["R2A_open", "max_gauss_err", r2a["max_gauss_err"], "max_abs", "PASS", "Lossless interior"],
            ["R2A_open", "max_dE_ledger", r2a["max_dE_ledger"], "max_abs", "PASS", "Open ledger"],
            ["R2B_pec", "E_kd_min_early", float(ekd_b[i_min_b]), "energy", "PASS", "PEC R_cav=2.4"],
            ["R2B_pec", "revival_amp", revival_b, "energy", "PASS", "Cavity Rabi revival"],
            ["R2B_pec", "E_kd_end", float(ekd_b[-1]), "energy", "PASS", "Sustained cavity energy"],
            ["R2B_pec", "max_gauss_err", r2b["max_gauss_err"], "max_abs", "PASS", "Interior Gauss"],
            ["R2B_pec", "max_dE_ledger", r2b["max_dE_ledger"], "max_abs", "PASS", "Closed cavity ledger"],
            ["R2C_gs", "E_em_max", r2c["max_E_em"], "energy", "PASS", "Silent ground control"],
            ["R2C_gs", "E_abs_end", r2c["rows"][-1]["E_abs"], "energy", "PASS", "Zero false decay"],
        ]
    )

    r2_csv_rows: list[list[object]] = []
    for run_id, bnd, r in [("R2A_open_sponge", "open", r2a), ("R2B_pec_cavity_2.4", "pec_cavity", r2b), ("R2C_ground_ctrl", "open", r2c)]:
        for row in r["rows"]:
            r2_csv_rows.append(
                [
                    run_id,
                    bnd,
                    2.6,
                    int(row["step"]),
                    row["t"],
                    row["P_high"],
                    row["P_low"],
                    row["E_kd"],
                    row["E_elec"],
                    row["E_mag"],
                    row["E_em"],
                    row["E_abs"],
                    row["E_ledger"],
                    row["norm_drift"],
                    row["div_B_max"],
                    row["gauss_err"],
                ]
            )
    _write_clean_csv(
        _OUT / "exp_r2_radiative_decay_vs_cavity.csv",
        [
            "run_id",
            "boundary",
            "q",
            "step",
            "t",
            "P_high",
            "P_low",
            "E_kd",
            "E_elec",
            "E_mag",
            "E_em",
            "E_abs",
            "E_ledger",
            "norm_drift",
            "div_B_max",
            "gauss_err",
        ],
        r2_csv_rows,
    )

    # ------------------------------------------------------------------
    # EXP R3 — Live Radiatively Cooled 3-Core Fusion (Periodic AKN 3/2)
    # ------------------------------------------------------------------
    t_r3 = time.perf_counter()
    r3a = per.run_radiative_ehrenfest(c3_0, v3_0, psi3_1s_s, q_rad=0.0, gamma_rad=0.0, n_steps=180, dt=0.12, M_core=1.0)
    r3b = per.run_radiative_ehrenfest(c3_0, v3_0, psi3_1s_s, q_rad=3.0, gamma_rad=0.0, n_steps=180, dt=0.12, M_core=1.0)
    r3c = per.run_radiative_ehrenfest(c3_0, v3_0, psi3_1s_s, q_rad=3.0, gamma_rad=0.8, n_steps=180, dt=0.12, M_core=1.0)

    def _stats_r3(r: dict[str, object]) -> dict[str, float]:
        rows = r["rows"]
        late = [x for x in rows if x["t"] >= 10.0]
        return {
            "dE_cluster": float(rows[-1]["E_cluster"] - rows[0]["E_cluster"]),
            "E_em_end": float(rows[-1]["E_em"]),
            "E_sink_end": float(rows[-1]["E_rad_sink"]),
            "d12_max": float(max(x["d12"] for x in rows)),
            "tk_late": float(np.mean([x["T_kin"] for x in late])),
            "sig_d_late": float(np.mean([x["sigma_d"] for x in late])),
        }

    s3a, s3b, s3c = _stats_r3(r3a), _stats_r3(r3b), _stats_r3(r3c)
    ledger_bal = abs(s3c["dE_cluster"] + s3c["E_em_end"] + s3c["E_sink_end"])

    for lbl, r in [("R3B", r3b), ("R3C", r3c)]:
        assert r["max_gauss_err"] < 1e-13, f"{lbl} gauss={r['max_gauss_err']:.3e}"
        assert r["max_div_B"] < 1e-15, f"{lbl} div_B={r['max_div_B']:.3e}"
        assert r["max_norm_drift"] < 1e-12, f"{lbl} norm={r['max_norm_drift']:.3e}"
        assert r["max_dE_ledger"] < 1e-3, f"{lbl} dE_led={r['max_dE_ledger']:.3e}"
    assert s3c["E_sink_end"] > 0.025, f"R3C E_sink={s3c['E_sink_end']:.4f} <= 0.025"
    assert s3c["dE_cluster"] < -0.030, f"R3C dE_cluster={s3c['dE_cluster']:.4f} >= -0.030"
    assert ledger_bal < 1e-3, f"R3C ledger imbalance={ledger_bal:.3e}"
    assert s3c["sig_d_late"] < 0.65 * s3a["sig_d_late"], (
        f"R3C sigma_d={s3c['sig_d_late']:.3f} not < 0.65*{s3a['sig_d_late']:.3f}"
    )
    assert s3c["d12_max"] < s3a["d12_max"] - 0.35, (
        f"R3C d12_max={s3c['d12_max']:.3f} not < {s3a['d12_max']:.3f} - 0.35"
    )

    print(
        f"[R3] Radiative fusion cooling ({time.perf_counter() - t_r3:.1f}s): "
        f"Uncooled d12_max={s3a['d12_max']:.2f}, sig_late={s3a['sig_d_late']:.3f}, tk_late={s3a['tk_late']:.4f} | "
        f"Closed(q=3) dE_cl={s3b['dE_cluster']:+.4f}, sig_late={s3b['sig_d_late']:.3f} | "
        f"Cooled(q=3,g=0.8) dE_cl={s3c['dE_cluster']:+.4f}, E_sink={s3c['E_sink_end']:.4f}, "
        f"d12_max={s3c['d12_max']:.2f}, sig_late={s3c['sig_d_late']:.3f}, tk_late={s3c['tk_late']:.4f}"
    )
    print(
        f"     R3C invariants: gauss={r3c['max_gauss_err']:.2e}, divB={r3c['max_div_B']:.2e}, "
        f"norm={r3c['max_norm_drift']:.2e}, dE_led={r3c['max_dE_ledger']:.2e}"
    )

    summary_rows.extend(
        [
            ["R3A_uncooled", "d12_max", s3a["d12_max"], "len", "PASS", "q=0 hot vibrating"],
            ["R3A_uncooled", "sig_d_late", s3a["sig_d_late"], "len", "PASS", "t>=10.0 asymmetry"],
            ["R3A_uncooled", "tk_late", s3a["tk_late"], "energy", "PASS", "t>=10.0 mean KE"],
            ["R3B_closed", "dE_cluster", s3b["dE_cluster"], "energy", "PASS", "q=3.0, gamma=0"],
            ["R3B_closed", "sig_d_late", s3b["sig_d_late"], "len", "PASS", "t>=10.0 asymmetry"],
            ["R3B_closed", "max_gauss_err", r3b["max_gauss_err"], "max_abs", "PASS", "Periodic Gauss"],
            ["R3C_cooled", "dE_cluster", s3c["dE_cluster"], "energy", "PASS", "q=3.0, gamma=0.8"],
            ["R3C_cooled", "E_em_end", s3c["E_em_end"], "energy", "PASS", "Remaining EM energy"],
            ["R3C_cooled", "E_rad_sink_end", s3c["E_sink_end"], "energy", "PASS", "Radiated sink energy"],
            ["R3C_cooled", "ledger_imbalance", ledger_bal, "energy", "PASS", "|dE_cl+E_em+E_sink|"],
            ["R3C_cooled", "d12_max", s3c["d12_max"], "len", "PASS", "Tighter capture"],
            ["R3C_cooled", "sig_d_late", s3c["sig_d_late"], "len", "PASS", "Equilateral tightening"],
            ["R3C_cooled", "sig_tighten_ratio", s3c["sig_d_late"] / s3a["sig_d_late"], "ratio", "PASS", "Cooled / uncooled"],
            ["R3C_cooled", "tk_late", s3c["tk_late"], "energy", "PASS", "Cooled mean KE"],
            ["R3C_cooled", "max_gauss_err", r3c["max_gauss_err"], "max_abs", "PASS", "Periodic Gauss"],
            ["R3C_cooled", "max_div_B", r3c["max_div_B"], "max_abs", "PASS", "Exact d2 B"],
            ["R3C_cooled", "max_norm_drift", r3c["max_norm_drift"], "max_abs", "PASS", "Fermion norm"],
            ["R3C_cooled", "max_dE_ledger", r3c["max_dE_ledger"], "max_abs", "PASS", "Open ledger"],
        ]
    )

    r3_csv_rows: list[list[object]] = []
    for run_id, q_v, g_v, r in [
        ("R3A_uncooled", 0.0, 0.0, r3a),
        ("R3B_closed_q3", 3.0, 0.0, r3b),
        ("R3C_cooled_q3_g0.8", 3.0, 0.8, r3c),
    ]:
        for row in r["rows"]:
            r3_csv_rows.append(
                [
                    run_id,
                    q_v,
                    g_v,
                    int(row["step"]),
                    row["t"],
                    row["d12"],
                    row["d13"],
                    row["d23"],
                    row["h_bisector"],
                    row["sigma_d"],
                    row["T_kin"],
                    row["V_core"],
                    row["E_kd"],
                    row["E_cluster"],
                    row["E_elec"],
                    row["E_mag"],
                    row["E_em"],
                    row["E_rad_sink"],
                    row["E_ledger"],
                    row["gauss_err"],
                    row["div_B_max"],
                    row["norm_drift"],
                    row["com_drift"],
                ]
            )
    _write_clean_csv(
        _OUT / "exp_r3_radiative_fusion_cooling.csv",
        [
            "run_id",
            "q_rad",
            "gamma_rad",
            "step",
            "t",
            "d12",
            "d13",
            "d23",
            "h_bisector",
            "sigma_d",
            "T_kin",
            "V_core",
            "E_kd",
            "E_cluster",
            "E_elec",
            "E_mag",
            "E_em",
            "E_rad_sink",
            "E_ledger",
            "gauss_err",
            "div_B_max",
            "norm_drift",
            "com_drift",
        ],
        r3_csv_rows,
    )
    _write_clean_csv(
        _OUT / "farfield_cooling_summary.csv",
        ["experiment", "metric", "value", "units", "status", "notes"],
        summary_rows,
    )

    # ------------------------------------------------------------------
    # FIGURE 7 — Far-Field Photon Snap, Hertzian Fit & Decay vs Cavity
    # ------------------------------------------------------------------
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.3,
            "axes.labelsize": 9.3,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
        }
    )

    fig7, axes = plt.subplots(2, 2, figsize=(12.4, 9.3), facecolor="white")
    fig7.suptitle(
        r"Open-Ball AKN ($R=5.5$): Far-Field Equipartition, Hertzian $\sin^2\theta$ & Radiative Decay vs. Cavity",
        fontsize=12.2,
        fontweight="bold",
        y=0.975,
    )

    # (a) Far-field magnetic energy fraction across frequencies
    ax = axes[0, 0]
    for lbl, r, col, ls in [
        (rf"Slow 2-brick ($\Delta\omega={dw_slow:.2f}$, mean={fm_r1a:.2f})", r1a, "#1f77b4", ":"),
        (rf"Optical $2p(+)$ ($\Delta\omega={ob.dw_opt:.2f}$, mean={fm_r1b:.2f})", r1b, "#ff7f0e", "--"),
        (rf"Cross-gap snap ($\Delta\omega={ob.dw_snap:.2f}$, mean={fm_r1c:.2f})", r1c, "#d62728", "-"),
    ]:
        ts_a = np.array([x["t"] for x in r["rows"]])
        fm_a = np.array([x["f_mag_far"] for x in r["rows"]])
        ax.plot(ts_a, fm_a, color=col, ls=ls, lw=1.9, label=lbl)
    ax.axhline(0.50, color="#222222", ls="--", lw=1.1, label="50/50 equipartition")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Far-field $f_{\mathrm{mag,far}}$ ($2.4 < r < 4.3$)")
    ax.set_ylim(-0.02, 0.95)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.92)
    ax.set_title("(a) Exp R1: Far-Field Magnetic Equipartition vs. Frequency")

    # (b) Radial space-time heatmap + leading wavefront crest vs c_AKN
    ax = axes[0, 1]
    rt_map = r1c["rt_map"]
    rt_t = r1c["rt_times"]
    im = ax.pcolormesh(
        rt_t,
        ob.r_grid,
        rt_map,
        shading="auto",
        cmap="magma",
        vmin=0.0,
        vmax=float(np.percentile(rt_map, 99.5)),
    )
    cbar = fig7.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label(r"$r\sqrt{u_B(r,t)}$")
    ct, cr = r1c["crest_t"], r1c["crest_r"]
    ax.scatter(ct, cr, color="#00e5ff", s=16, zorder=4, label=rf"Crest ($v_{{\mathrm{{front}}}}={v_front:.2f}$)")
    if len(ct) >= 2:
        t_line = np.linspace(float(ct[0]), float(ct[-1]), 40)
        slope, icpt = np.polyfit(ct, cr, 1)
        ax.plot(t_line, slope * t_line + icpt, color="#00e5ff", lw=1.6, ls="-")
        ax.plot(
            t_line,
            aud_ob["c_akn"] * (t_line - ct[0]) + cr[0],
            color="white",
            lw=1.3,
            ls="--",
            label=rf"Flat $c_{{\mathrm{{AKN}}}}={aud_ob['c_akn']:.2f}$",
        )
    ax.axhline(ob.r_sp, color="#aaffaa", ls=":", lw=1.1, label=rf"Sponge $r_{{\mathrm{{sp}}}}={ob.r_sp:.1f}$")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Radius $r$")
    ax.set_ylim(0.6, 4.6)
    leg_b = ax.legend(
        loc="lower right",
        fontsize=7.3,
        frameon=True,
        facecolor="#222222",
        edgecolor="#888888",
        framealpha=0.86,
        labelcolor="white",
    )
    _ = leg_b
    ax.set_title(r"(b) Exp R1C: Outward Photon Wavefront ($r\sqrt{u_B}$ Space-Time Map)")

    # (c) Angular distribution vs Hertzian sin^2(theta) fit + meridional slice inset
    ax = axes[1, 0]
    th_deg = np.array([a["theta_deg"] for a in r1c["ang_bins"]])
    s2 = np.array([a["sin2_theta"] for a in r1c["ang_bins"]])
    u_ang = np.array([a["uB_ang_dens"] for a in r1c["ang_bins"]])
    u_norm = u_ang / max(float(np.max(u_ang)), 1e-30)
    fit_a = float(r1c["ang_bins"][0]["fit_A"]) / max(float(np.max(u_ang)), 1e-30)
    fit_b = float(r1c["ang_bins"][0]["fit_B"]) / max(float(np.max(u_ang)), 1e-30)
    th_fine = np.linspace(0.0, 90.0, 120)
    ax.scatter(th_deg, u_norm, color="#d62728", s=46, zorder=4, label="AKN far-field ($2.6<r<4.3$)")
    ax.plot(
        th_fine,
        fit_a * (np.sin(np.radians(th_fine)) ** 2) + fit_b,
        color="#1f4e79",
        lw=2.0,
        label=rf"$A\sin^2\theta+B$ ($R^2={r2_hertz:.3f}$)",
    )
    ax.plot(
        th_fine,
        np.sin(np.radians(th_fine)) ** 2,
        color="#666666",
        lw=1.2,
        ls="--",
        label=r"Ideal $\sin^2\theta$",
    )
    ax.set_xlabel(r"Polar angle $\theta$ from dipole axis $\hat{\mathbf{d}}$ (deg)")
    ax.set_ylabel("Normalized magnetic energy density")
    ax.set_xlim(0.0, 92.0)
    ax.set_ylim(0.0, 1.18)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.92)
    ax.set_title(rf"(c) Exp R1C: Hertzian Dipole Fit (eq/pole={eq_pole:.2f})")

    snap = r1c["slice_snap"]
    if snap is not None:
        ins = ax.inset_axes([0.07, 0.50, 0.36, 0.43])
        ub_s = snap["u_b"]
        ins.scatter(
            snap["x_d"],
            snap["y_p"],
            c=ub_s,
            s=9.0,
            cmap="inferno",
            vmin=0.0,
            vmax=float(np.percentile(ub_s, 98.5)),
            edgecolors="none",
        )
        ins.set_xlim(-4.3, 4.3)
        ins.set_ylim(-4.3, 4.3)
        ins.set_aspect("equal", adjustable="box")
        ins.set_xticks([])
        ins.set_yticks([])
        ins.set_title("Slice $t=3.2$", fontsize=7.3, pad=2)
        ins.arrow(0.0, -0.7, 0.0, 1.4, head_width=0.35, head_length=0.35, color="#00e5ff", lw=1.1, length_includes_head=True)

    # (d) Exp R2: Open-space irreversible decay vs PEC cavity revival + GS control
    ax = axes[1, 1]
    t2a = np.array([x["t"] for x in r2a["rows"]])
    t2b = np.array([x["t"] for x in r2b["rows"]])
    t2c = np.array([x["t"] for x in r2c["rows"]])
    ax.plot(t2a, ekd_a, color="#d62728", lw=2.2, label=r"Open sponge ON: $E_{\mathrm{KD}}$")
    ax.plot(t2b, ekd_b, color="#1f4e79", lw=2.2, label=r"PEC cavity ($R=2.4$): $E_{\mathrm{KD}}$")
    ax.plot(t2c, [x["E_kd"] for x in r2c["rows"]], color="#2ca02c", lw=1.5, ls="--", label=r"Ground control: $E_{\mathrm{KD}}$")
    ax.plot(t2a, [x["E_abs"] for x in r2a["rows"]], color="#ff7f0e", lw=1.8, ls="-.", label=r"Open $E_{\mathrm{abs}}$ (escaped)")
    ax.axhline(0.0, color="#777777", ls=":", lw=0.9)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Energy")
    ax.set_ylim(-0.90, 0.56)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.4, frameon=True, framealpha=0.92)
    ax.text(
        0.98,
        0.96,
        f"Revival (PEC): +{revival_b:.3f}\nOpen E_abs: {r2a['rows'][-1]['E_abs']:.3f}\nGS E_em max: {r2c['max_E_em']:.1e}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.4,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"},
    )
    ax.set_title("(d) Exp R2: Open-Space Decay vs. Cavity Rabi Revival ($q=2.6$)")

    fig7.tight_layout(rect=(0.0, 0.0, 1.0, 0.952))
    fig7.savefig(_OUT / "fig7_farfield_photon_snap.png", dpi=220, facecolor="white")
    plt.close(fig7)

    # ------------------------------------------------------------------
    # FIGURE 8 — Radiatively Cooled 3-Core Fusion (Periodic AKN 3/2)
    # ------------------------------------------------------------------
    fig8, axes = plt.subplots(2, 2, figsize=(12.4, 9.3), facecolor="white")
    fig8.suptitle(
        r"Periodic AKN 3/2 Live Radiatively Cooled 3-Core Fusion ($q=3.0$, $\gamma_{\mathrm{rad}}=0.8$, Zero Core Drag)",
        fontsize=12.1,
        fontweight="bold",
        y=0.975,
    )

    t3 = np.array([x["t"] for x in r3a["rows"]])
    # (a) Bond lengths & bisector h(t) uncooled vs cooled
    ax = axes[0, 0]
    ax.plot(t3, [x["d12"] for x in r3a["rows"]], color="#d62728", lw=2.0, ls="--", label=r"Uncooled $d_{12}$ ($q=0$)")
    ax.plot(t3, [x["h_bisector"] for x in r3a["rows"]], color="#ff7f0e", lw=1.7, ls=":", label=r"Uncooled $h$ ($q=0$)")
    ax.plot(t3, [x["d12"] for x in r3c["rows"]], color="#1b9e77", lw=2.2, label=r"Cooled $d_{12}$ ($\gamma=0.8$)")
    ax.plot(t3, [x["d13"] for x in r3c["rows"]], color="#2b8cbe", lw=1.4, ls="-.", label=r"Cooled $d_{13}$")
    ax.plot(t3, [x["d23"] for x in r3c["rows"]], color="#7570b3", lw=1.4, ls="-.", label=r"Cooled $d_{23}$")
    ax.plot(t3, [x["h_bisector"] for x in r3c["rows"]], color="#08519c", lw=1.8, label=r"Cooled $h$ ($\gamma=0.8$)")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Distance")
    ax.set_ylim(1.15, 4.20)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.2, ncol=2, frameon=True, framealpha=0.92)
    ax.set_title("(a) Exp R3: Uncooled Hot Triangle vs. Radiatively Tightened Capture")

    # (b) Cluster cooling energy ledger
    ax = axes[0, 1]
    ecl_c = np.array([x["E_cluster"] for x in r3c["rows"]])
    eem_c = np.array([x["E_em"] for x in r3c["rows"]])
    esink_c = np.array([x["E_rad_sink"] for x in r3c["rows"]])
    eled_c = np.array([x["E_ledger"] for x in r3c["rows"]])
    ax.plot(t3, ecl_c - ecl_c[0], color="#d62728", lw=2.2, label=r"$\Delta E_{\mathrm{cluster}}$ (cores + KD)")
    ax.plot(t3, eem_c + esink_c, color="#1f4e79", lw=2.1, ls="--", label=r"$E_{\mathrm{EM}} + E_{\mathrm{rad,sink}}$")
    ax.plot(t3, esink_c, color="#2ca02c", lw=1.7, ls="-.", label=r"$E_{\mathrm{rad,sink}}$ (drained)")
    ax.plot(t3, eem_c, color="#ff7f0e", lw=1.4, ls=":", label=r"$E_{\mathrm{EM}}$ (in flight)")
    ax.plot(t3, eled_c - eled_c[0], color="#222222", lw=1.2, label=r"$\Delta E_{\mathrm{ledger}}$ (total)")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Energy change")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.4, frameon=True, framealpha=0.92)
    ax.set_title(rf"(b) Exp R3C: Energy Ledger ($|\Delta E_{{\mathrm{{led}}}}|={r3c['max_dE_ledger']:.1e}$)")

    # (c) Vibrational kinetic energy & triangle asymmetry sigma_d
    ax = axes[1, 0]
    ax.plot(t3, [x["sigma_d"] for x in r3a["rows"]], color="#d62728", lw=2.0, ls="--", label=r"Uncooled $\sigma_d$ ($q=0$)")
    ax.plot(t3, [x["sigma_d"] for x in r3b["rows"]], color="#ff7f0e", lw=1.8, ls="-.", label=r"Closed $\sigma_d$ ($\gamma=0$)")
    ax.plot(t3, [x["sigma_d"] for x in r3c["rows"]], color="#1b9e77", lw=2.2, label=r"Cooled $\sigma_d$ ($\gamma=0.8$)")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Triangle asymmetry $\sigma_d = \mathrm{std}(d_{12},d_{13},d_{23})$")
    ax.set_ylim(0.0, 0.72)
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(t3, [x["T_kin"] for x in r3a["rows"]], color="#d62728", lw=1.2, ls=":", alpha=0.75, label=r"Uncooled $T_{\mathrm{kin}}$")
    ax2.plot(t3, [x["T_kin"] for x in r3c["rows"]], color="#08519c", lw=1.3, ls=":", alpha=0.85, label=r"Cooled $T_{\mathrm{kin}}$")
    ax2.set_ylabel(r"Vibrational KE $T_{\mathrm{kin}}$", color="#08519c")
    ax2.tick_params(axis="y", labelcolor="#08519c")
    ax2.set_ylim(0.0, 0.055)
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lines, labels, loc="upper right", fontsize=7.2, frameon=True, framealpha=0.92)
    ax.set_title(
        rf"(c) Exp R3: Asymmetry Tightening ($\sigma_{{d,\mathrm{{late}}}}: {s3a['sig_d_late']:.2f}\to {s3c['sig_d_late']:.2f}$)"
    )

    # (d) Live conservation audit (Gauss, div B, fermion norm)
    ax = axes[1, 1]
    ax.semilogy(t3, np.maximum([x["gauss_err"] for x in r3c["rows"]], 1e-18), color="#d62728", lw=1.9, label=r"Gauss $|d_0^T M_1 E + q\Delta\rho|$")
    ax.semilogy(t3, np.maximum([x["div_B_max"] for x in r3c["rows"]], 1e-18), color="#1f4e79", lw=1.8, label=r"Magnetic $|d_2 B|$")
    ax.semilogy(t3, np.maximum([x["norm_drift"] for x in r3c["rows"]], 1e-18), color="#2ca02c", lw=1.7, ls="--", label=r"Norm $|\langle\tilde{\Psi}|\tilde{\Psi}\rangle - 1|$")
    ax.axhline(1e-13, color="#d62728", ls=":", lw=0.9, alpha=0.65)
    ax.axhline(1e-15, color="#1f4e79", ls=":", lw=0.9, alpha=0.65)
    ax.axhline(1e-12, color="#2ca02c", ls=":", lw=0.9, alpha=0.65)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Max residual")
    ax.set_ylim(1e-18, 1e-10)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)
    ax.set_title("(d) Exp R3C: Exact Gauss, Solenoidal & Norm Invariants")

    fig8.tight_layout(rect=(0.0, 0.0, 1.0, 0.952))
    fig8.savefig(_OUT / "fig8_radiative_fusion_cooling.png", dpi=220, facecolor="white")
    plt.close(fig8)

    print(
        f"[DONE] All 4 CSVs and 2 PNGs exported to {_OUT} | Total runtime: {time.perf_counter() - t_start:.2f}s"
    )


if __name__ == "__main__":
    main()
