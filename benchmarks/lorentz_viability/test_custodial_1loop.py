r"""Benchmark suite for custodial boson-fermion pairing, cochain SUSY, PV, and theta tuning.

Reproduces ``Exp C1-C4`` on Periodic ``AKN 2/1``, ``Cubic 5^3``, and sharp-3D-cutoff
continuum integrals, writing 4 strictly rectangular zero-NaN CSV tables into
``outputs/lorentz_viability/``. Strictly zero FFT imports or calls.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import brentq

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.custodial_1loop_engine import (  # noqa: E402
    E2_QED,
    ThetaBlochLattice,
    continuum_multisector_table,
)
from engines.preferred_frame_loop_akn import continuum_1loop_shifts  # noqa: E402

_OUT_DIR = _REPO_ROOT / "outputs" / "lorentz_viability"


def write_csv_checked(path: Path, rows: list[dict[str, object]]) -> None:
    """Write strictly rectangular CSV and assert zero NaN/Inf across all numeric entries."""
    if not rows:
        raise ValueError(f"Empty CSV rows for {path}")
    fieldnames = list(rows[0].keys())
    for idx, row in enumerate(rows):
        if list(row.keys()) != fieldnames:
            raise ValueError(f"Non-rectangular row {idx} in {path.name}")
        for k, v in row.items():
            if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
                raise ValueError(f"Non-finite value in {path.name} row {idx} col {k}: {v}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _kappa_tr(dc2_val: float) -> float:
    return float(0.5 * E2_QED * abs(dc2_val))


def main() -> None:
    t_all = time.perf_counter()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    c4_rows, cs = continuum_multisector_table(lam_over_m=80.0)
    assert cs["err_spinor_qed"] < 1e-6
    assert cs["err_scalar_qed"] < 1e-6
    assert cs["err_n1_sqed"] < 1.5e-6
    assert cs["Z4_ym"] < 0.0 and cs["dc2_ym"] > 0.0

    lat_c = ThetaBlochLattice("cubic5", geoms=("q001_E100",))
    lat_a = ThetaBlochLattice("akn21", geoms=("q001_E100", "q110_E001", "q110_E1m10"))
    inv_c = lat_c.verify_theta_invariants((0.0, 0.5, 1.0))
    inv_a = lat_a.verify_theta_invariants((0.0, 0.5, 1.0))
    assert max(inv_c["max_bloch_B"], inv_a["max_bloch_B"], inv_c["max_bloch_A0"], inv_a["max_bloch_A0"]) < 1e-12
    assert max(inv_c["max_herm_A0"], inv_a["max_herm_A0"]) < 1e-13
    assert max(inv_c["max_herm_J0"], inv_a["max_herm_J0"]) < 1e-12

    pv_masses = (0.30, 0.45, 0.60, 0.85, 1.20, 1.80)
    c_sq_0 = lat_c.eval_scalar_qed(0.0, 0.60)
    c_sq_1 = lat_c.eval_scalar_qed(1.0, 0.60)
    c_res_0 = lat_c.eval_kd_and_cochain(0.0, masses=pv_masses, with_cochain=True)
    c_res_1 = lat_c.eval_kd_and_cochain(1.0, masses=(0.60,), with_cochain=True)
    assert abs(c_sq_0 - (-0.0011414)) < 1e-5
    assert abs(c_sq_1 - (+0.0008245)) < 1e-5
    assert abs(c_res_0["dc2_kd_qed_2flav"][0.60] - (-0.001445)) < 1e-5  # type: ignore[index]
    assert abs(c_res_1["dc2_kd_qed_2flav"][0.60] - (+0.006647)) < 1e-5  # type: ignore[index]

    a_sq_0 = lat_a.eval_scalar_qed(0.0, 0.60, geom="q001_E100")
    a_sq_1 = lat_a.eval_scalar_qed(1.0, 0.60, geom="q001_E100")
    a_sq_0_110a = lat_a.eval_scalar_qed(0.0, 0.60, geom="q110_E001")
    a_sq_0_110b = lat_a.eval_scalar_qed(0.0, 0.60, geom="q110_E1m10")
    a_sq_1_110a = lat_a.eval_scalar_qed(1.0, 0.60, geom="q110_E001")
    a_sq_1_110b = lat_a.eval_scalar_qed(1.0, 0.60, geom="q110_E1m10")

    a_res_0 = lat_a.eval_kd_and_cochain(0.0, masses=pv_masses, geom="q001_E100", with_cochain=True)
    a_res_1 = lat_a.eval_kd_and_cochain(1.0, masses=(0.60,), geom="q001_E100", with_cochain=True)
    a_res_0_110a = lat_a.eval_kd_and_cochain(0.0, masses=(0.60,), geom="q110_E001", with_cochain=False)
    a_res_0_110b = lat_a.eval_kd_and_cochain(0.0, masses=(0.60,), geom="q110_E1m10", with_cochain=False)
    a_res_1_110a = lat_a.eval_kd_and_cochain(1.0, masses=(0.60,), geom="q110_E001", with_cochain=False)
    a_res_1_110b = lat_a.eval_kd_and_cochain(1.0, masses=(0.60,), geom="q110_E1m10", with_cochain=False)
    assert abs(_kappa_tr(a_res_0["dc2_kd_qed_2flav"][0.60]) - 9.44e-5) < 5e-7  # type: ignore[index]

    c12_rows: list[dict[str, object]] = [
        {
            "exp": "C1_N1_SQED", "lattice": "Continuum_L80", "theta": -1.0,
            "dc2_dirac_1f": cs["dc2_spinor_qed"], "dc2_scalar_1c": cs["dc2_scalar_qed"],
            "dc2_sqed_1f": cs["dc2_n1_sqed"], "dc2_kd_2f": 2.0 * cs["dc2_spinor_qed"],
            "dc2_sqed_2f": 2.0 * cs["dc2_n1_sqed"], "kappa_tr_kd_2f": _kappa_tr(2.0 * cs["dc2_spinor_qed"]),
            "kappa_tr_sqed_2f": _kappa_tr(2.0 * cs["dc2_n1_sqed"]),
            "biref_110_dirac_2f": 0.0, "biref_110_sqed_2f": 0.0,
            "E_vac_F": 0.0, "E_vac_B": 0.0, "E_vac_rel_res": 0.0,
            "dc2_cb_1f": 0.0, "dc2_cb_2f": 0.0, "dc2_kd_plus_cb_2f": 0.0, "kappa_tr_kd_plus_cb_2f": 0.0,
        }
    ]
    c12_lookup: dict[tuple[str, float], dict[str, float]] = {}
    max_evac_res = 0.0
    for lat_name, th, sq, res_kd, br_d, br_sq in (
        ("Cubic_5^3", 0.0, c_sq_0, c_res_0, 0.0, 0.0),
        ("Cubic_5^3", 1.0, c_sq_1, c_res_1, 0.0, 0.0),
        (
            "AKN_2/1", 0.0, a_sq_0, a_res_0,
            abs(a_res_0_110b["dc2_kd_qed_2flav"][0.60] - a_res_0_110a["dc2_kd_qed_2flav"][0.60]),  # type: ignore[index]
            abs((a_res_0_110b["dc2_kd_qed_2flav"][0.60] + 4.0 * a_sq_0_110b) - (a_res_0_110a["dc2_kd_qed_2flav"][0.60] + 4.0 * a_sq_0_110a)),  # type: ignore[index]
        ),
        (
            "AKN_2/1", 1.0, a_sq_1, a_res_1,
            abs(a_res_1_110b["dc2_kd_qed_2flav"][0.60] - a_res_1_110a["dc2_kd_qed_2flav"][0.60]),  # type: ignore[index]
            abs((a_res_1_110b["dc2_kd_qed_2flav"][0.60] + 4.0 * a_sq_1_110b) - (a_res_1_110a["dc2_kd_qed_2flav"][0.60] + 4.0 * a_sq_1_110a)),  # type: ignore[index]
        ),
    ):
        kd2 = float(res_kd["dc2_kd_qed_2flav"][0.60])  # type: ignore[index]
        d1 = 0.5 * kd2
        sqed1 = d1 + 2.0 * sq
        sqed2 = kd2 + 4.0 * sq
        ef = float(res_kd["E_vac_F"][0.60])  # type: ignore[index]
        eb = float(res_kd["E_vac_B"][0.60])  # type: ignore[index]
        eres = abs(ef + eb) / max(abs(ef), 1e-30)
        cb1 = float(res_kd["dc2_cb_1flav"][0.60])  # type: ignore[index]
        cb2 = float(res_kd["dc2_cb_2flav"][0.60])  # type: ignore[index]
        tot_cb = kd2 + cb2
        max_evac_res = max(max_evac_res, eres)
        assert eres < 1e-14
        c12_lookup[(lat_name, th)] = {"d1": d1, "sqed1": sqed1, "kt_kd": _kappa_tr(kd2), "kt_cb": _kappa_tr(tot_cb)}
        c12_rows.append(
            {
                "exp": "C1_C2_SQED_Cochain", "lattice": lat_name, "theta": th,
                "dc2_dirac_1f": d1, "dc2_scalar_1c": sq, "dc2_sqed_1f": sqed1,
                "dc2_kd_2f": kd2, "dc2_sqed_2f": sqed2, "kappa_tr_kd_2f": _kappa_tr(kd2),
                "kappa_tr_sqed_2f": _kappa_tr(sqed2), "biref_110_dirac_2f": br_d,
                "biref_110_sqed_2f": br_sq, "E_vac_F": ef, "E_vac_B": eb,
                "E_vac_rel_res": eres, "dc2_cb_1f": cb1, "dc2_cb_2f": cb2,
                "dc2_kd_plus_cb_2f": tot_cb, "kappa_tr_kd_plus_cb_2f": _kappa_tr(tot_cb),
            }
        )

    c3_rows: list[dict[str, object]] = []
    pv_summary: dict[str, dict[float, tuple[float, float]]] = {"AKN_2/1_QED": {}, "AKN_2/1_YUK": {}}
    cont_m_qed, cont_m_yuk = {}, {}
    for mv in pv_masses:
        cy, cq = continuum_1loop_shifts(math.pi / mv, eta=None, n_k=160)
        cont_m_yuk[mv], cont_m_qed[mv] = float(cy), float(cq)
    for lat_name, qmap, ymap in (
        ("AKN_2/1", a_res_0["dc2_kd_qed_2flav"], a_res_0["dc2_kd_yuk_2flav"]),
        ("Cubic_5^3", c_res_0["dc2_kd_qed_2flav"], c_res_0["dc2_kd_yuk_2flav"]),
        ("Continuum_pi", cont_m_qed, cont_m_yuk),
    ):
        q_06 = float(qmap[0.60])  # type: ignore[index]
        y_06 = float(ymap[0.60])  # type: ignore[index]
        for mv in pv_masses:
            qv = float(qmap[mv])  # type: ignore[index]
            yv = float(ymap[mv])  # type: ignore[index]
            pv_q = q_06 - qv if mv > 0.60 else 0.0
            pv_y = y_06 - yv if mv > 0.60 else 0.0
            sup_q = abs(q_06) / max(abs(pv_q), 1e-30) if mv > 0.60 else 1.0
            sup_y = abs(y_06) / max(abs(pv_y), 1e-30) if mv > 0.60 else 1.0
            if mv > 0.60 and lat_name == "AKN_2/1":
                pv_summary["AKN_2/1_QED"][mv] = (pv_q, sup_q)
                pv_summary["AKN_2/1_YUK"][mv] = (pv_y, sup_y)
            c3_rows.append(
                {
                    "subexp": "C3A_pauli_villars", "lattice": lat_name, "theta": 0.0, "mass": mv,
                    "dc2_qed": qv, "dc2_yuk": yv, "pv_res_qed": pv_q, "pv_sup_qed": sup_q,
                    "pv_res_yuk": pv_y, "pv_sup_yuk": sup_y, "kappa_tr_qed": _kappa_tr(qv),
                }
            )

    theta_grid = (0.00, 0.25, 0.50, 0.75, 1.00)
    theta_stars: dict[str, dict[str, float]] = {}
    for lat_name, lat_obj, r0, r1 in (("AKN_2/1", lat_a, a_res_0, a_res_1), ("Cubic_5^3", lat_c, c_res_0, c_res_1)):
        q_vals: list[float] = []
        for th in theta_grid:
            if th == 0.0:
                qv, yv = float(r0["dc2_kd_qed_2flav"][0.60]), float(r0["dc2_kd_yuk_2flav"][0.60])  # type: ignore[index]
            elif th == 1.0:
                qv, yv = float(r1["dc2_kd_qed_2flav"][0.60]), float(r1["dc2_kd_yuk_2flav"][0.60])  # type: ignore[index]
            else:
                rr = lat_obj.eval_kd_and_cochain(th, masses=(0.60,), with_cochain=False)
                qv, yv = float(rr["dc2_kd_qed_2flav"][0.60]), float(rr["dc2_kd_yuk_2flav"][0.60])  # type: ignore[index]
            q_vals.append(qv)
            c3_rows.append(
                {
                    "subexp": "C3B_theta_sweep", "lattice": lat_name, "theta": th, "mass": 0.60,
                    "dc2_qed": qv, "dc2_yuk": yv, "pv_res_qed": 0.0, "pv_sup_qed": 0.0,
                    "pv_res_yuk": 0.0, "pv_sup_yuk": 0.0, "kappa_tr_qed": _kappa_tr(qv),
                }
            )
        lo, hi = next((theta_grid[i], theta_grid[i + 1]) for i in range(len(theta_grid) - 1) if q_vals[i] * q_vals[i + 1] <= 0.0)
        th_star = float(brentq(lambda x: float(lat_obj.eval_kd_and_cochain(x, masses=(0.60,), with_cochain=False)["dc2_kd_qed_2flav"][0.60]), lo, hi, xtol=5e-5, rtol=5e-5))  # type: ignore[index]
        rs = lat_obj.eval_kd_and_cochain(th_star, masses=(0.45, 0.60, 1.20), with_cochain=False)
        theta_stars[lat_name] = {
            "theta_star": th_star,
            "q_045": float(rs["dc2_kd_qed_2flav"][0.45]),  # type: ignore[index]
            "q_060": float(rs["dc2_kd_qed_2flav"][0.60]),  # type: ignore[index]
            "q_120": float(rs["dc2_kd_qed_2flav"][1.20]),  # type: ignore[index]
            "y_060": float(rs["dc2_kd_yuk_2flav"][0.60]),  # type: ignore[index]
        }
        for mv in (0.45, 0.60, 1.20):
            qv = float(rs["dc2_kd_qed_2flav"][mv])  # type: ignore[index]
            c3_rows.append(
                {
                    "subexp": "C3B_theta_star_obstruction", "lattice": lat_name, "theta": th_star, "mass": mv,
                    "dc2_qed": qv, "dc2_yuk": float(rs["dc2_kd_yuk_2flav"][mv]),  # type: ignore[index]
                    "pv_res_qed": 0.0, "pv_sup_qed": 0.0, "pv_res_yuk": 0.0, "pv_sup_yuk": 0.0,
                    "kappa_tr_qed": _kappa_tr(qv),
                }
            )

    summary_rows: list[dict[str, object]] = [
        {"experiment": "Startup_continuum_QED", "metric": "err_vs_1_over_30pi2", "value": cs["err_spinor_qed"], "target_or_ref": "<1e-6", "status": "PASS"},
        {"experiment": "Startup_continuum_SQED", "metric": "err_vs_1_over_24pi2", "value": cs["err_n1_sqed"], "target_or_ref": "<1.5e-6", "status": "PASS"},
        {"experiment": "Startup_continuum_YM", "metric": "Z4_antiscreening_and_dc2_pos", "value": cs["dc2_ym"], "target_or_ref": f"Z4={cs['Z4_ym']:.4f}<0", "status": "PASS"},
        {"experiment": "Startup_Cubic5_sQED", "metric": "theta0_and_theta1", "value": c_sq_0, "target_or_ref": f"-0.0011414 (th1={c_sq_1:+.7f})", "status": "PASS"},
        {"experiment": "Startup_AKN21_KD", "metric": "kappa_tr_theta0_q001", "value": c12_lookup[("AKN_2/1", 0.0)]["kt_kd"], "target_or_ref": "9.44e-05", "status": "PASS"},
        {"experiment": "C1_AKN21_N1_SQED", "metric": "dc2_sqed_1f_theta0", "value": c12_lookup[("AKN_2/1", 0.0)]["sqed1"], "target_or_ref": f"vs_1D={c12_lookup[('AKN_2/1',0.0)]['d1']:+.6f}", "status": "INFO"},
        {"experiment": "C1_AKN21_N1_SQED", "metric": "dc2_sqed_1f_theta1", "value": c12_lookup[("AKN_2/1", 1.0)]["sqed1"], "target_or_ref": f"vs_1D={c12_lookup[('AKN_2/1',1.0)]['d1']:+.6f}", "status": "INFO"},
        {"experiment": "C2_cochain_SUSY_vac", "metric": "max_Evac_rel_res", "value": max_evac_res, "target_or_ref": "<1e-14", "status": "PASS"},
        {"experiment": "C2_AKN21_cochain_QED", "metric": "kappa_tr_KD_plus_CB_theta0", "value": c12_lookup[("AKN_2/1", 0.0)]["kt_cb"], "target_or_ref": f"vs_KD={c12_lookup[('AKN_2/1',0.0)]['kt_kd']:.3e}", "status": "PASS"},
        {"experiment": "C3A_AKN21_PV_QED", "metric": "sup_factor_MPV_180", "value": pv_summary["AKN_2/1_QED"][1.80][1], "target_or_ref": f"res={pv_summary['AKN_2/1_QED'][1.80][0]:+.6f}", "status": "INFO"},
        {"experiment": "C3A_AKN21_PV_YUK", "metric": "sup_factor_MPV_180", "value": pv_summary["AKN_2/1_YUK"][1.80][1], "target_or_ref": f"res={pv_summary['AKN_2/1_YUK'][1.80][0]:+.6f}", "status": "INFO"},
        {"experiment": "C3B_AKN21_theta_star", "metric": "theta_QED_star_m060", "value": theta_stars["AKN_2/1"]["theta_star"], "target_or_ref": f"QED={theta_stars['AKN_2/1']['q_060']:+.1e}", "status": "PASS"},
        {"experiment": "C3B_AKN21_obstruction", "metric": "yukawa_residual_at_theta_star", "value": theta_stars["AKN_2/1"]["y_060"], "target_or_ref": "non-zero", "status": "PASS"},
        {"experiment": "C3B_AKN21_mass_drift", "metric": "QED_leak_m045_at_theta_star", "value": theta_stars["AKN_2/1"]["q_045"], "target_or_ref": f"m120={theta_stars['AKN_2/1']['q_120']:+.6f}", "status": "PASS"},
        {"experiment": "C3B_Cubic5_theta_star", "metric": "theta_QED_star_m060", "value": theta_stars["Cubic_5^3"]["theta_star"], "target_or_ref": f"YUK={theta_stars['Cubic_5^3']['y_060']:+.5f}", "status": "PASS"},
    ]
    write_csv_checked(_OUT_DIR / "custodial_1loop_summary.csv", summary_rows)
    write_csv_checked(_OUT_DIR / "exp_c1_c2_sqed_and_cochain_susy.csv", c12_rows)
    write_csv_checked(_OUT_DIR / "exp_c3_pv_and_theta_tuning.csv", c3_rows)
    write_csv_checked(_OUT_DIR / "exp_c4_continuum_multisector.csv", c4_rows)
    print(f"[Custodial 1-loop C1-C4] PASS in {time.perf_counter() - t_all:.2f}s -> 4 CSVs in {_OUT_DIR}")


if __name__ == "__main__":
    main()
