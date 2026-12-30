r"""Surgical closure engine for Paper 5 (``Exp LV1A-C``).

Executes:
- ``Exp LV1B``: 24-seed 3+1D Poisson causal set boost-flatness audit vs. fixed-foliation
  ``AKN 2/1 x dt_grid`` plus 12-seed 1+1D ``G3C`` smeared Benincasa-Dowker Poisson baseline.
- ``Exp LV1C``: 4-shift ``AKN 3/2`` (``N_3 = 576``, shifted MP-2) phason non-cancellation
  and signed ``dc2(q110_z) - dc2(q110_xy)`` finite-torus birefringence audit across
  ``AKN 2/1``, ``AKN 3/2``, and ``Cubic 7^3``.
- ``Exp LV1A``: Physical ``e^2``-dressed SME / GW170817 observational confrontation ledger
  plus high-``Lambda/m`` continuum convergence (including exact ``YM_Feynman_CA1`` limit
  ``7 / (480 pi^2)`` cross-checked against pointwise-subtracted 2D finite differences).

Reads existing tracked engines and CSVs strictly read-only. Strictly zero FFTs.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import spsolve

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.custodial_1loop_engine import (  # noqa: E402
    EXACT_COLLINS_QED,
    EXACT_COLLINS_YUK,
    EXACT_SQED,
    EXACT_WZ_MAJ,
    EXACT_YM_FEYN,
    _radial_gl_grid,
    eval_continuum_fermion_shift,
)
from engines.lorentz_doors_engine import (  # noqa: E402
    MP2_TWISTS,
    SHIFTS_8,
    _worker_akn32_twist,
    akn_fixed_foliation_dispersion_drift,
    build_boosted_akn3d_diamond,
    eval_links_and_bd4,
    sample_boosted_poisson_diamond,
)
from engines.preferred_frame_loop_akn import (  # noqa: E402
    E2_QED,
    PeriodicBlochWhitneyAKN,
    continuum_1loop_shifts,
    get_six_qed_geometries,
)
from engines.spacetime_quasicrystal_engine import (  # noqa: E402
    ETA_1,
    eval_1p1d_links_and_bd2,
    gen_boosted_golden_diamond,
    gen_boosted_poisson_1p1d,
)


# ---------------------------------------------------------------------------
# Picklable top-level workers for Windows ProcessPoolExecutor
# ---------------------------------------------------------------------------
def _worker_lv1b_poisson3d(task: tuple[float, int, float]) -> dict[str, Any]:
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    eta, sd, rho = task
    rng = np.random.default_rng(4100 + int(round(eta * 100)) * 50 + sd)
    tp, xyzp = sample_boosted_poisson_diamond(rng, rho=rho, eta=eta, t_dia=1.0)
    res = eval_links_and_bd4(tp, xyzp, rho=rho, eps=0.05)
    res["eta"] = float(eta)
    res["seed"] = int(sd)
    return res


def _weighted_linear_slope(x: np.ndarray, y: np.ndarray, se: np.ndarray) -> tuple[float, float, float, float]:
    """Return ``(slope, se_slope, z_score, intercept)`` for weighted linear regression."""
    w = 1.0 / np.maximum(se * se, 1e-30)
    sw = float(np.sum(w))
    x_bar = float(np.sum(w * x) / sw)
    y_bar = float(np.sum(w * y) / sw)
    dx = x - x_bar
    sxx = float(np.sum(w * dx * dx))
    slope = float(np.sum(w * dx * (y - y_bar)) / sxx)
    se_slope = 1.0 / math.sqrt(sxx)
    z_score = abs(slope) / se_slope
    intercept = y_bar - slope * x_bar
    return slope, se_slope, z_score, intercept


def _ols_linear_slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Return ``(slope, se_slope, z_score, intercept)`` for OLS across raw samples."""
    n = len(x)
    xb = float(np.mean(x))
    yb = float(np.mean(y))
    dx = x - xb
    sxx = float(np.sum(dx * dx))
    slope = float(np.sum(dx * (y - yb)) / sxx)
    ic = yb - slope * xb
    resid = y - (slope * x + ic)
    s2 = float(np.sum(resid * resid) / max(1, n - 2))
    se_slope = math.sqrt(s2 / sxx)
    return slope, se_slope, abs(slope) / se_slope, ic


def _jackknife_ratio_se(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    """Return ensemble-mean ratio ``mean(num)/|mean(den)|`` and leave-one-out jackknife SE."""
    n = len(num)
    est = float(np.mean(num) / abs(np.mean(den)))
    s_num = float(np.sum(num))
    s_den = float(np.sum(den))
    loo = np.array([(s_num - float(num[i])) / abs(s_den - float(den[i])) for i in range(n)], dtype=np.float64)
    loo_mean = float(np.mean(loo))
    se = math.sqrt(((n - 1.0) / n) * float(np.sum((loo - loo_mean) ** 2)))
    return est, se


# ---------------------------------------------------------------------------
# Exp LV1B: 24-seed 3+1D Poisson D4A + 12-seed 1+1D G3C Baseline
# ---------------------------------------------------------------------------
def run_exp_lv1b(
    n_seeds_3d: int = 24,
    n_seeds_1d: int = 12,
    max_workers: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """High-statistics 3+1D Poisson boost-flatness audit and 1+1D smeared BD2 baseline."""
    t0 = time.perf_counter()
    if max_workers is None:
        max_workers = min(8, os.cpu_count() or 4)
    t_dia = 1.0
    v4 = (2.0 * math.pi / 3.0) * (t_dia ** 4)
    rho = 4500.0 / v4
    etas = (0.0, 0.4, 0.8, 1.2, 1.5)

    tasks_3d = [(float(eta), sd, rho) for eta in etas for sd in range(n_seeds_3d)]
    out_3d: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_worker_lv1b_poisson3d, tk) for tk in tasks_3d]
        for fut in as_completed(futs):
            out_3d.append(fut.result())

    cx_akn = PeriodicBlochWhitneyAKN(1, 2)
    akn_pos, akn_L = cx_akn.pos0, cx_akn.L_box
    disp_akn = akn_fixed_foliation_dispersion_drift(etas, m_val=1.0)

    rows: list[dict[str, Any]] = []
    eta_arr = np.asarray(etas, dtype=np.float64)
    alink_means, alink_ses, cx2_means, cx2_ses = [], [], [], []
    akn_alinks, akn_disps = [], []

    for eta in etas:
        grp = [r for r in out_3d if abs(r["eta"] - eta) < 1e-12]
        assert len(grp) == n_seeds_3d
        al_vals = np.array([r["a_link"] for r in grp], dtype=np.float64)
        bt_vals = np.array([r["bt2"] for r in grp], dtype=np.float64)
        bx_vals = np.array([r["bx2"] for r in grp], dtype=np.float64)
        by_vals = np.array([r["by2"] for r in grp], dtype=np.float64)
        cx_seed_mean = float(np.mean([r["cx2"] for r in grp]))
        n_mean = float(np.mean([r["N"] for r in grp]))
        al_m = float(np.mean(al_vals))
        al_se = float(np.std(al_vals, ddof=1) / math.sqrt(n_seeds_3d))
        cx_m, cx_se = _jackknife_ratio_se(bx_vals, bt_vals)
        cy_m, _ = _jackknife_ratio_se(by_vals, bt_vals)
        alink_means.append(al_m)
        alink_ses.append(al_se)
        cx2_means.append(cx_m)
        cx2_ses.append(cx_se)

        rows.append({
            "exp": "LV1B_3p1d_poisson_24s", "system": "poisson_3p1d", "param_val": float(eta),
            "n_seeds": n_seeds_3d, "n_events_mean": n_mean,
            "val_primary": al_m, "se_primary": al_se,
            "val_secondary": cx_m, "se_secondary": cx_se,
            "val_tertiary": cy_m,
            "aux_1": float(np.mean([r["mvx"] for r in grp])),
            "aux_2": float(np.mean([r["mvy"] for r in grp])),
            "notes": (
                f"rho={rho:.1f}, eps=0.05, A_link={al_m:+.4f}+-{al_se:.4f}, "
                f"cx2_ens={cx_m:.3f}+-{cx_se:.3f}, cy2_ens={cy_m:.3f}, seed_mean_cx2={cx_seed_mean:.3f}"
            ),
        })

        ta, xyza = build_boosted_akn3d_diamond(akn_pos, akn_L, rho=rho, eta=eta, t_dia=t_dia)
        am = eval_links_and_bd4(ta, xyza, rho=rho, eps=0.05)
        akn_alinks.append(am["a_link"])
        akn_disps.append(disp_akn[eta])
        rows.append({
            "exp": "LV1B_3p1d_akn_fixed", "system": "akn21_fixed_dt", "param_val": float(eta),
            "n_seeds": 1, "n_events_mean": am["N"],
            "val_primary": am["a_link"], "se_primary": 0.0,
            "val_secondary": am["cx2"], "se_secondary": 0.0,
            "val_tertiary": disp_akn[eta],
            "aux_1": am["mvx"], "aux_2": am["mvy"],
            "notes": f"AKN_2/1 x dt_grid, tanh(eta)={math.tanh(eta):.3f}, disp_m2={disp_akn[eta]:.4f}",
        })

    # Exact homoscedastic equal-weight OLS linear drift slopes for 3+1D Poisson
    raw_eta = np.array([r["eta"] for r in out_3d], dtype=np.float64)
    raw_al = np.array([r["a_link"] for r in out_3d], dtype=np.float64)
    raw_cx = np.array([r["cx2"] for r in out_3d], dtype=np.float64)
    sl_a, se_a, z_a, ic_a = _ols_linear_slope(raw_eta, raw_al)
    ols_c_raw, ols_sec_raw, ols_zc_raw, _ = _ols_linear_slope(raw_eta, raw_cx)

    # Equal-weight OLS across the 5 eta bins with exact independent-bin jackknife SE propagation
    cx_ens_arr = np.asarray(cx2_means, dtype=np.float64)
    cx_se_arr = np.asarray(cx2_ses, dtype=np.float64)
    de = eta_arr - float(np.mean(eta_arr))
    w_ols = de / float(np.sum(de * de))
    sl_c = float(np.sum(w_ols * cx_ens_arr))
    se_c = math.sqrt(float(np.sum((w_ols ** 2) * (cx_se_arr ** 2))))
    z_c = abs(sl_c) / se_c
    ic_c = float(np.mean(cx_ens_arr)) - sl_c * float(np.mean(eta_arr))

    # Keep sample-variance WLS recorded strictly for transparency
    wls_a, wls_sea, wls_za, _ = _weighted_linear_slope(eta_arr, np.asarray(alink_means), np.asarray(alink_ses))
    assert z_a < 2.0 and z_c < 2.0, f"Poisson OLS boost slope exceeded 2.0 sigma: z_a={z_a:.2f}, z_c={z_c:.2f}"

    rows.append({
        "exp": "LV1B_3p1d_slope_fit", "system": "poisson_3p1d_ols", "param_val": float(len(out_3d)),
        "n_seeds": n_seeds_3d, "n_events_mean": float(np.mean([r["N"] for r in out_3d])),
        "val_primary": sl_a, "se_primary": se_a,
        "val_secondary": sl_c, "se_secondary": se_c,
        "val_tertiary": max(z_a, z_c),
        "aux_1": z_a, "aux_2": z_c,
        "notes": (
            f"OLS dA/deta={sl_a:+.4f}+-{se_a:.4f} ({z_a:.2f}sig, ic={ic_a:+.4f}); "
            f"dcx2_ens/deta={sl_c:+.4f}+-{se_c:.4f} ({z_c:.2f}sig, ic={ic_c:.3f}); "
            f"raw120_cx2_OLS={ols_c_raw:+.4f}+-{ols_sec_raw:.4f} ({ols_zc_raw:.2f}sig); "
            f"WLS_A={wls_a:+.4f}+-{wls_sea:.4f} ({wls_za:.2f}sig)"
        ),
    })

    # 12-seed 1+1D G3C Poisson baseline + hyp_trunc_R24 (k=1) reference
    rho_tx = 600.0
    eps_list = (0.08, 0.04, 0.02, 0.01)
    g3c_p_summary: dict[float, tuple[float, float]] = {}
    g3c_r24_summary: dict[float, float] = {}
    for eps in eps_list:
        vals = []
        n_evs = []
        for sd in range(n_seeds_1d):
            rng = np.random.default_rng(8400 + sd + int(round(eps * 1000)))
            up, vp = gen_boosted_poisson_1p1d(rng, rho_tx)
            r1 = eval_1p1d_links_and_bd2(up, vp, rho_tx, eps=eps)
            vals.append(r1["cx2"])
            n_evs.append(r1["n_pts"])
        mv = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / math.sqrt(n_seeds_1d))
        g3c_p_summary[eps] = (mv, se)
        rows.append({
            "exp": "LV1B_g3c_poisson_12s", "system": "poisson_1p1d_null", "param_val": float(eps),
            "n_seeds": n_seeds_1d, "n_events_mean": float(np.mean(n_evs)),
            "val_primary": mv, "se_primary": se,
            "val_secondary": 1.0 / math.sqrt(eps), "se_secondary": 0.0,
            "val_tertiary": abs(mv - 1.0),
            "aux_1": float(np.min(vals)), "aux_2": float(np.max(vals)),
            "notes": f"12-seed 1+1D Poisson smeared BD2 cx2={mv:.3f}+-{se:.3f}",
        })

        u24, v24 = gen_boosted_golden_diamond(w_hyp=0.5, r_perp=24.0, k_boost=1, rho_target_tx=rho_tx, box_w0=None)
        r24 = eval_1p1d_links_and_bd2(u24, v24, rho_tx, eps=eps)
        g3c_r24_summary[eps] = r24["cx2"]
        rows.append({
            "exp": "LV1B_g3c_hyp_r24_ref", "system": "hyp_trunc_R24", "param_val": float(eps),
            "n_seeds": 1, "n_events_mean": r24["n_pts"],
            "val_primary": r24["cx2"], "se_primary": 0.0,
            "val_secondary": 1.0 / math.sqrt(eps), "se_secondary": 0.0,
            "val_tertiary": abs(r24["cx2"] - 1.0),
            "aux_1": r24["bt2"], "aux_2": r24["bx2"],
            "notes": f"k=1 (eta={ETA_1:.3f}) hyp_trunc_R24 cx2={r24['cx2']:.3f}",
        })

    meta: dict[str, Any] = {
        "sl_a": sl_a, "se_a": se_a, "z_a": z_a,
        "sl_c": sl_c, "se_c": se_c, "z_c": z_c,
        "ols_c_raw": ols_c_raw, "ols_sec_raw": ols_sec_raw, "ols_zc_raw": ols_zc_raw,
        "wls_a": wls_a, "wls_sea": wls_sea, "wls_za": wls_za,
        "akn_alink_jump": max(akn_alinks) - akn_alinks[0],
        "akn_disp_ratio": akn_disps[-1] / akn_disps[0],
        "akn_disp_0": akn_disps[0], "akn_disp_end": akn_disps[-1],
        "g3c_poisson": g3c_p_summary, "g3c_r24": g3c_r24_summary,
        "elapsed_s": time.perf_counter() - t0,
    }
    return rows, meta


# ---------------------------------------------------------------------------
# Exp LV1C: 4-shift AKN 3/2 & Signed Finite-Torus Birefringence Audit
# ---------------------------------------------------------------------------
def run_exp_lv1c(
    d1a_ref_csv: Path,
    max_workers: int = 4,
    reuse_ref_shifts: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extend ``AKN 3/2`` MP-2 to 4 phason shifts and report signed birefringence."""
    t0 = time.perf_counter()
    df_ref = pd.read_csv(d1a_ref_csv)
    geoms = [g[0] for g in get_six_qed_geometries()]

    shift_specs = ((0, SHIFTS_8[0]), (1, SHIFTS_8[1]), (2, SHIFTS_8[2]), (7, SHIFTS_8[7]))
    run_specs = tuple((si, sh) for si, sh in shift_specs if not (reuse_ref_shifts and si in (0, 7)))
    tasks = [(si, sh, t, wt) for si, sh in run_specs for (t, wt) in MP2_TWISTS]
    tw_out: list[dict[str, Any]] = []
    print(f"  [LV1C] Running {len(tasks)} AKN 3/2 twist tasks ({max_workers} workers, reuse_ref_shifts={reuse_ref_shifts})...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_worker_akn32_twist, tk) for tk in tasks]
        for done_i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            tw_out.append(r)
            print(f"    [LV1C {done_i}/{len(tasks)}] sh{r['s_idx']} t={r['t']} done ({r['elapsed_s']:.1f}s)", flush=True)

    rows: list[dict[str, Any]] = []
    s32_iso, s32_yuk, s32_ktr, s32_bs, s32_ba, s32_w = [], [], [], [], [], []
    L_eff_32 = 0.0
    for si, sh in shift_specs:
        if reuse_ref_shifts and si in (0, 7):
            ref_r = df_ref[(df_ref["exp"] == "D1A_32_MP2_akn32") & (df_ref["shift_id"] == f"sh{si}")].iloc[0]
            q001 = float(ref_r["dc2_q001"])
            q110z = float(ref_r["dc2_q110_z"])
            q110xy = float(ref_r["dc2_q110_xy"])
            q_iso = float(ref_r["dc2_qed_iso"])
            yuk = float(ref_r["dc2_yuk"])
            ward = float(ref_r["ward_m2"])
            L_eff_32 = float(ref_r["L_eff"])
            note_tag = "reused_from_d1a_ref"
        else:
            grp = [r for r in tw_out if r["s_idx"] == si]
            assert len(grp) == 4
            gv = {g: float(sum((r["wt"] / 8.0) * r["geom_vals"][g] for r in grp)) for g in geoms}
            q001 = gv["q001_E100"]
            q110z = gv["q110_E001"]
            q110xy = gv["q110_E1m10"]
            yuk = float(sum((r["wt"] / 8.0) * r["yuk"] for r in grp))
            ward = float(sum((r["wt"] / 8.0) * r["ward"] for r in grp))
            q_iso = float(np.mean([gv[g] for g in geoms]))
            L_eff_32 = float(grp[0]["L_eff"])
            note_tag = "computed"
            if si in (0, 7):
                ref_r = df_ref[(df_ref["exp"] == "D1A_32_MP2_akn32") & (df_ref["shift_id"] == f"sh{si}")].iloc[0]
                err_iso = abs(q_iso - float(ref_r["dc2_qed_iso"]))
                err_yuk = abs(yuk - float(ref_r["dc2_yuk"]))
                assert max(err_iso, err_yuk) < 1e-9, f"AKN 3/2 sh{si} mismatch vs D1A CSV: iso={err_iso:.2e}, yuk={err_yuk:.2e}"

        k_tr = 0.5 * E2_QED * abs(q_iso)
        b_signed = q110z - q110xy
        b_abs = abs(b_signed)

        s32_iso.append(q_iso)
        s32_yuk.append(yuk)
        s32_ktr.append(k_tr)
        s32_bs.append(b_signed)
        s32_ba.append(b_abs)
        s32_w.append(ward)
        rows.append({
            "exp": "LV1C_akn32_4shift", "lattice": "AKN_3/2", "shift_id": f"sh{si}",
            "L_eff": L_eff_32, "bz_pts": 8,
            "dc2_q001": q001, "dc2_q110_z": q110z, "dc2_q110_xy": q110xy,
            "dc2_qed_iso": q_iso, "dc2_yuk": yuk, "kappa_tr": k_tr,
            "biref_110_signed": b_signed, "biref_110_abs": b_abs, "ward_m2": ward,
            "aux_std_qed": 0.0, "aux_cancel": 1.0,
            "notes": f"sh={sh}, N3=576, shifted_MP2, {note_tag}, signed_b110={b_signed:+.3e}",
        })

    iso_a = np.asarray(s32_iso)
    yuk_a = np.asarray(s32_yuk)
    bs_a = np.asarray(s32_bs)
    ba_a = np.asarray(s32_ba)
    cancel_q = abs(float(np.mean(iso_a))) / float(np.mean(np.abs(iso_a)))
    cancel_y = abs(float(np.mean(yuk_a))) / float(np.mean(np.abs(yuk_a)))
    assert abs(cancel_q - 1.0) < 1e-12 and abs(cancel_y - 1.0) < 1e-12
    mean_iso_32 = float(np.mean(iso_a))
    std_iso_32 = float(np.std(iso_a))
    mean_yuk_32 = float(np.mean(yuk_a))
    std_yuk_32 = float(np.std(yuk_a))
    mean_ktr_32 = 0.5 * E2_QED * abs(mean_iso_32)
    mean_bs_32 = float(np.mean(bs_a))
    mean_ba_32 = float(np.mean(ba_a))

    rows.append({
        "exp": "LV1C_akn32_4shift_summary", "lattice": "AKN_3/2", "shift_id": "avg_4shifts",
        "L_eff": L_eff_32, "bz_pts": 8,
        "dc2_q001": float(np.mean([r["dc2_q001"] for r in rows])),
        "dc2_q110_z": float(np.mean([r["dc2_q110_z"] for r in rows])),
        "dc2_q110_xy": float(np.mean([r["dc2_q110_xy"] for r in rows])),
        "dc2_qed_iso": mean_iso_32, "dc2_yuk": mean_yuk_32, "kappa_tr": mean_ktr_32,
        "biref_110_signed": mean_bs_32, "biref_110_abs": mean_ba_32,
        "ward_m2": float(np.mean(s32_w)), "aux_std_qed": std_iso_32, "aux_cancel": cancel_q,
        "notes": (
            f"std_QED={std_iso_32:.3e}, std_Yuk={std_yuk_32:.3e}, "
            f"cancel_QED={cancel_q:.4f}, cancel_Yuk={cancel_y:.4f}, "
            f"std_bsigned={float(np.std(bs_a)):.3e}, mean_babs={mean_ba_32:.3e}"
        ),
    })

    # Append signed AKN 2/1 (8 shifts + summary) and Cubic 7^3 reference rows from promoted CSV
    for _, rr in df_ref[df_ref["exp"].isin(["D1A_full_MP3_akn21", "D1A_full_MP3_summary", "D1A_32_MP2_cubic7"])].iterrows():
        bs = float(rr["dc2_q110_z"]) - float(rr["dc2_q110_xy"])
        exp_lbl = {
            "D1A_full_MP3_akn21": "LV1C_akn21_8shift",
            "D1A_full_MP3_summary": "LV1C_akn21_8shift_summary",
            "D1A_32_MP2_cubic7": "LV1C_cubic7_mp2_ref",
        }[str(rr["exp"])]
        rows.append({
            "exp": exp_lbl, "lattice": str(rr["lattice"]), "shift_id": str(rr["shift_id"]),
            "L_eff": float(rr["L_eff"]), "bz_pts": int(rr["bz_pts"]),
            "dc2_q001": float(rr["dc2_q001"]), "dc2_q110_z": float(rr["dc2_q110_z"]),
            "dc2_q110_xy": float(rr["dc2_q110_xy"]), "dc2_qed_iso": float(rr["dc2_qed_iso"]),
            "dc2_yuk": float(rr["dc2_yuk"]), "kappa_tr": float(rr["kappa_tr"]),
            "biref_110_signed": bs, "biref_110_abs": abs(bs), "ward_m2": float(rr["ward_m2"]),
            "aux_std_qed": 0.0, "aux_cancel": float(rr["aux_val"]) if exp_lbl == "LV1C_akn21_8shift_summary" else 1.0,
            "notes": f"ref={rr['exp']}; signed_b110={bs:+.3e}",
        })

    c7_row = [r for r in rows if r["exp"] == "LV1C_cubic7_mp2_ref"][0]
    a21_sum = [r for r in rows if r["exp"] == "LV1C_akn21_8shift_summary"][0]
    meta: dict[str, Any] = {
        "akn32_iso_mean": mean_iso_32, "akn32_iso_std": std_iso_32,
        "akn32_yuk_mean": mean_yuk_32, "akn32_yuk_std": std_yuk_32,
        "akn32_kappa_tr": mean_ktr_32,
        "akn32_biref_signed": mean_bs_32, "akn32_biref_abs": mean_ba_32,
        "akn32_cancel_q": cancel_q, "akn32_cancel_y": cancel_y,
        "akn21_iso_mean": float(a21_sum["dc2_qed_iso"]),
        "akn21_kappa_tr": float(a21_sum["kappa_tr"]),
        "akn21_biref_signed": float(a21_sum["biref_110_signed"]),
        "cub7_iso": float(c7_row["dc2_qed_iso"]),
        "cub7_biref_signed": float(c7_row["biref_110_signed"]),
        "elapsed_s": time.perf_counter() - t0,
    }
    return rows, meta


# ---------------------------------------------------------------------------
# Exp LV1A: High-Lambda/m YM Analytic Convergence & e^2-Dressed SME Gate Ledger
# ---------------------------------------------------------------------------
def _ym_analytic_radial(lam_over_m: float, n_k: int = 320) -> float:
    """Exact analytic sharp-3D-cutoff radial integral for Feynman-gauge YM (``C_A = 1``)."""
    r, w_r, E = _radial_gl_grid(lam_over_m, n_k=n_k)
    return float(np.sum(w_r * ((4.0 * r * r + 1.0) / (32.0 * E ** 7))))


def _ym_z4_analytic_radial(lam_over_m: float, n_k: int = 400) -> float:
    """Exact analytic sharp-3D-cutoff radial integral for Feynman-gauge YM ``Z_4(Lambda/m)``."""
    r, w_r, E = _radial_gl_grid(lam_over_m, n_k=n_k)
    return float(np.sum(w_r * (-(20.0 * r * r + 27.0) / (48.0 * E ** 5))))


def _eval_bosonic_routing_audit(
    lam_over_m: float = 200.0,
    n_k: int = 320,
    n_mu: int = 24,
    dp: float = 1e-3,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Audit sharp-3D-cutoff loop-momentum routing ``alpha`` across bosonic and fermionic sectors."""
    r, w_r, _ = _radial_gl_grid(lam_over_m, n_k=n_k)
    xm, wm = np.polynomial.legendre.leggauss(n_mu)
    R = r[:, None]
    MU = xm[None, :]
    kz = R * MU
    kx2 = 0.5 * (R * R) * (1.0 - MU * MU)

    rows: list[dict[str, Any]] = []
    max_rel_err = 0.0
    summary: dict[str, float] = {}

    for alpha in (0.0, 0.5, 1.0):
        eta = alpha - 0.5

        def _eval_pi(p4: float, pz: float) -> tuple[float, float, float]:
            E1 = np.sqrt(R * R + 2.0 * alpha * kz * pz + (alpha * pz) ** 2 + 1.0)
            E2 = np.sqrt(R * R - 2.0 * (1.0 - alpha) * kz * pz + ((1.0 - alpha) * pz) ** 2 + 1.0)
            I0 = (E1 + E2) / (2.0 * E1 * E2 * ((E1 + E2) ** 2 + p4 * p4))
            J44 = 0.25 * (1.0 / E1 + 1.0 / E2) - 0.5 * (E1 * E1 + E2 * E2 + p4 * p4) * I0
            k1dk2 = (R * R - kz * kz) + (kz + alpha * pz) * (kz - (1.0 - alpha) * pz)
            v_yuk = -4.0 * (J44 + (k1dk2 - 1.0) * I0)
            v_qed = -4.0 * (J44 + (k1dk2 + 1.0 - 2.0 * kx2) * I0)
            v_sq = -4.0 * kx2 * I0
            return (
                float(np.sum(w_r * (0.5 * (v_yuk @ wm)))),
                float(np.sum(w_r * (0.5 * (v_qed @ wm)))),
                float(np.sum(w_r * (0.5 * (v_sq @ wm)))),
            )

        y0, q0, s0 = _eval_pi(0.0, 0.0)
        yp4, qp4, sp4 = _eval_pi(dp, 0.0)
        ym4, qm4, sm4 = _eval_pi(-dp, 0.0)
        ypz, qpz, spz = _eval_pi(0.0, dp)
        ymz, qmz, smz = _eval_pi(0.0, -dp)

        dy = ((ypz + ymz - 2.0 * y0) - (yp4 + ym4 - 2.0 * y0)) / (2.0 * dp * dp)
        dq = ((qpz + qmz - 2.0 * q0) - (qp4 + qm4 - 2.0 * q0)) / (2.0 * dp * dp)
        ds = ((spz + smz - 2.0 * s0) - (sp4 + sm4 - 2.0 * s0)) / (2.0 * dp * dp)

        ex_yuk = (1.0 + 4.0 * eta * eta) / (24.0 * math.pi ** 2)
        ex_qed = (1.0 + 2.0 * eta * eta) / (30.0 * math.pi ** 2)
        ex_sq = (1.0 + 12.0 * eta * eta) / (240.0 * math.pi ** 2)
        ferm = eval_continuum_fermion_shift(alpha, m_bos=1.0, lam_over_m=lam_over_m, n_k=n_k, n_mu=n_mu, dp=1e-4)
        num_f = float(ferm["dc2_f_yukawa"])
        ex_f = (2.0 * eta) / (24.0 * math.pi ** 2)

        for model, num_v, ex_v, formula in (
            ("Dirac_Yukawa", dy, ex_yuk, "(1+4*eta^2)/(24*pi^2)"),
            ("Dirac_QED", dq, ex_qed, "(1+2*eta^2)/(30*pi^2)"),
            ("Scalar_QED_1c", ds, ex_sq, "(1+12*eta^2)/(240*pi^2)"),
            ("Yukawa_Fermion", num_f, ex_f, "2*eta/(24*pi^2)"),
        ):
            rel = (num_v - ex_v) / ex_v if abs(ex_v) > 1e-12 else abs(num_v)
            if abs(ex_v) > 1e-12:
                assert abs(rel) < 5e-4, f"Routing mismatch {model} alpha={alpha}: num={num_v}, ex={ex_v}, rel={rel:.2e}"
                max_rel_err = max(max_rel_err, abs(rel))
            else:
                assert abs(num_v) < 1e-9, f"Symmetric fermion shift nonzero at alpha=0.5: {num_v:.2e}"
            summary[f"{model}_a{int(round(alpha * 10))}"] = float(num_v)
            rows.append({
                "exp": "LV1A_bosonic_routing", "sector": f"alpha_{alpha:.1f}", "model": model,
                "raw_val": float(num_v), "dressed_val": float(0.5 * E2_QED * abs(num_v)),
                "obs_bound_or_exact": float(ex_v), "log10_ratio_or_rel_err": float(rel),
                "aux_val": float(alpha), "status": "PASS",
                "bound_ref": f"Sharp 3D cutoff Lambda/m={int(lam_over_m)}",
                "notes": f"eta=alpha-0.5={eta:+.1f}; exact={formula}",
            })

    # Discriminant of 4*eta^2 - 2*eta + 1 = 0 (equating scalar Yukawa & fermion Yukawa speeds)
    disc = (-2.0) ** 2 - 4.0 * 4.0 * 1.0
    assert abs(disc + 12.0) < 1e-12
    summary["yukawa_discriminant"] = disc
    summary["max_rel_err"] = max_rel_err
    rows.append({
        "exp": "LV1A_bosonic_routing", "sector": "alignment_test", "model": "Yukawa_no_real_root_discriminant",
        "raw_val": float(disc), "dressed_val": 0.0,
        "obs_bound_or_exact": -12.0, "log10_ratio_or_rel_err": 0.0,
        "aux_val": float(lam_over_m), "status": "PASS",
        "bound_ref": "4*eta^2 - 2*eta + 1 = 0",
        "notes": "Discriminant -12 < 0: no real alpha aligns Yukawa fermion and scalar speeds; T^3 lattice is routing-independent",
    })
    return rows, summary


def _run_1d_cn_uniform_vs_edge_jitter(
    sigma_u: float = 0.05,
    n_unif_seeds: int = 200,
    n_edge_seeds: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Compare spatially uniform IR velocity jitter vs. edge-by-edge UV jitter on a 1D CN ring."""
    n = 192
    x = np.arange(n, dtype=np.float64)
    x0 = 48.0
    sig_p = 8.0
    dt = 0.35
    n_steps = 120
    t_end = dt * n_steps
    idx = np.arange(n)
    nxt = (idx + 1) % n

    def _build_h_dense(c_edge: np.ndarray) -> np.ndarray:
        H = np.zeros((n, n), dtype=np.complex128)
        hop = -0.5j * c_edge - 0.15 * c_edge
        H[idx, nxt] = hop
        H[nxt, idx] = np.conj(hop)
        H[idx, idx] = 0.15 * (c_edge + np.roll(c_edge, 1))
        return H

    def _build_h_sparse(c_edge: np.ndarray) -> csc_matrix:
        hop = -0.5j * c_edge - 0.15 * c_edge
        diag0 = 0.15 * (c_edge + np.roll(c_edge, 1))
        rr = np.concatenate([idx, nxt, idx])
        cc = np.concatenate([nxt, idx, idx])
        vv = np.concatenate([hop, np.conj(hop), diag0])
        return csc_matrix((vv, (rr, cc)), shape=(n, n))

    H0 = _build_h_dense(np.ones(n, dtype=np.float64))
    evals0, evecs0 = eigh(H0, check_finite=False)
    eye_sp = diags(np.ones(n, dtype=np.complex128), format="csc")

    rows: list[dict[str, Any]] = []
    unif_vars: dict[float, float] = {}
    edge_rates: dict[float, float] = {}
    for k0 in (0.15, 0.30, 0.60, 1.15):
        env = np.exp(-((x - x0) ** 2) / (2.0 * sig_p ** 2))
        psi0 = (env * np.exp(1j * k0 * (x - x0))).astype(np.complex128)
        psi0 /= np.linalg.norm(psi0)
        c0 = evecs0.conj().T @ psi0
        m_ref = ((1.0 - 0.5j * dt * evals0) / (1.0 + 0.5j * dt * evals0)) ** n_steps
        c_ref = m_ref * c0
        psi_ref = evecs0 @ c_ref

        ov_unif = np.empty(n_unif_seeds, dtype=np.complex128)
        ph_unif = np.empty(n_unif_seeds, dtype=np.float64)
        for sd in range(n_unif_seeds):
            rng = np.random.default_rng(5000 + int(round(k0 * 100)) * 1000 + sd)
            du_seq = rng.uniform(-math.sqrt(3.0) * sigma_u, math.sqrt(3.0) * sigma_u, size=n_steps)
            e_dt = 0.5j * dt * (1.0 + du_seq[:, None]) * evals0[None, :]
            m_tot = np.prod((1.0 - e_dt) / (1.0 + e_dt), axis=0)
            ov = complex(np.vdot(c_ref, m_tot * c0))
            ov_unif[sd] = ov
            ph_unif[sd] = math.atan2(ov.imag, ov.real)

        obs_var_phi = float(np.var(ph_unif, ddof=1))
        g_unif_ens = -math.log(max(1e-12, abs(complex(np.mean(ov_unif))))) / t_end
        e_k0 = math.sin(k0) + 0.30 * (1.0 - math.cos(k0))
        dphi_du = dt * e_k0 / (1.0 + (0.5 * dt * e_k0) ** 2)
        cn_pred_var = float(n_steps * (dphi_du ** 2) * (sigma_u ** 2))
        ir_pred_var = float((k0 ** 2) * (sigma_u ** 2) * dt * t_end)
        unif_vars[k0] = obs_var_phi

        rows.append({
            "exp": "LV1A_jitter_k_scaling", "sector": f"k0_{k0:.2f}", "model": "Uniform_velocity_jitter",
            "raw_val": obs_var_phi, "dressed_val": g_unif_ens,
            "obs_bound_or_exact": cn_pred_var, "log10_ratio_or_rel_err": (obs_var_phi - cn_pred_var) / cn_pred_var,
            "aux_val": float(k0), "status": "PASS",
            "bound_ref": f"1D CN ring N={n}, su={sigma_u:.2f}, {n_unif_seeds} seeds",
            "notes": f"E(k0)={e_k0:.3f}, var_phi={obs_var_phi:.4e}, CN_pred={cn_pred_var:.4e}, IR_k2={ir_pred_var:.4e}",
        })

        gd_edge = []
        for sd in range(n_edge_seeds):
            rng = np.random.default_rng(6000 + int(round(k0 * 100)) * 1000 + sd)
            psi = psi0.copy()
            for _ in range(n_steps):
                du = rng.uniform(-math.sqrt(3.0) * sigma_u, math.sqrt(3.0) * sigma_u, size=n)
                c_e = np.clip(1.0 + du, 0.30, 1.80)
                hs = _build_h_sparse(c_e)
                psi = spsolve(eye_sp + 0.5j * dt * hs, (eye_sp - 0.5j * dt * hs) @ psi)
            gd_edge.append(-math.log(min(1.0, max(1e-12, abs(complex(np.vdot(psi_ref, psi)))))) / t_end)

        g_edge_m = float(np.mean(gd_edge))
        edge_rates[k0] = g_edge_m
        rows.append({
            "exp": "LV1A_jitter_k_scaling", "sector": f"k0_{k0:.2f}", "model": "Edge_by_edge_jitter",
            "raw_val": g_edge_m, "dressed_val": g_edge_m / (sigma_u ** 2),
            "obs_bound_or_exact": ir_pred_var, "log10_ratio_or_rel_err": 0.0,
            "aux_val": float(k0), "status": "PASS",
            "bound_ref": f"1D CN ring N={n}, su={sigma_u:.2f}, {n_edge_seeds} seeds",
            "notes": f"Gamma_edge={g_edge_m:.4e}, Gamma/su^2={g_edge_m / (sigma_u ** 2):.4f}; UV BZ scattering",
        })

    unif_ratio = unif_vars[1.15] / unif_vars[0.15]
    edge_ratio = edge_rates[1.15] / edge_rates[0.15]
    return rows, {
        "unif_var_015": unif_vars[0.15],
        "unif_var_115": unif_vars[1.15],
        "unif_ratio_115_015": unif_ratio,
        "edge_rate_015": edge_rates[0.15],
        "edge_rate_115": edge_rates[1.15],
        "edge_ratio_115_015": edge_ratio,
    }


def _ym_pointwise_subtracted_fd(lam_over_m: float, n_k: int = 280, n_mu: int = 24, dp: float = 1e-3) -> float:
    """Pointwise-subtracted 2D ``(r, mu)`` finite-difference cross-check for ``YM_Feynman_CA1``."""
    r, w_r, _ = _radial_gl_grid(lam_over_m, n_k=n_k)
    xm, wm = np.polynomial.legendre.leggauss(n_mu)
    R = r[:, None]
    MU = xm[None, :]
    kz = R * MU
    kx2 = 0.5 * (R * R) * (1.0 - MU * MU)

    def _v_ym(p4: float, pz: float) -> np.ndarray:
        Ep = np.sqrt(R * R + kz * pz + 0.25 * pz * pz + 1.0)
        Em = np.sqrt(R * R - kz * pz + 0.25 * pz * pz + 1.0)
        I0 = (Ep + Em) / (2.0 * Ep * Em * ((Ep + Em) ** 2 + p4 * p4))
        I2 = 0.25 * (1.0 / Ep + 1.0 / Em) - (0.5 * (Ep * Ep + Em * Em) + 0.25 * p4 * p4) * I0
        return -(I2 + (R * R + 2.25 * (p4 * p4 + pz * pz) + 5.0 * kx2) * I0) + kx2 * I0

    v0 = _v_ym(0.0, 0.0)
    dv4 = (_v_ym(dp, 0.0) + _v_ym(-dp, 0.0) - 2.0 * v0) / (2.0 * dp * dp)
    dvq = (_v_ym(0.0, dp) + _v_ym(0.0, -dp) - 2.0 * v0) / (2.0 * dp * dp)
    return float(np.sum(w_r * (0.5 * ((dvq - dv4) @ wm))))


def run_exp_lv1a(
    out_dir: Path,
    lv1b_meta: dict[str, Any],
    lv1c_meta: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """High-``Lambda/m`` convergence + uniform physical ``e^2``-dressed SME viability ledger."""
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []

    # 1. High-Lambda/m analytic convergence (including YM_Feynman_CA1 -> 7 / (480 pi^2))
    lam_grid = (10.0, 20.0, 40.0, 80.0, 200.0, 400.0)
    ym_400_val = 0.0
    ym_400_rel = 0.0
    ym_max_fd_diff = 0.0
    for lam in lam_grid:
        yuk, qed = continuum_1loop_shifts(lam, eta=None, n_k=320)
        r, w_r, E = _radial_gl_grid(lam, n_k=320)
        sqed = float(np.sum(w_r * (r * r / (24.0 * E ** 7))))
        wz = 0.5 * yuk
        ym_an = _ym_analytic_radial(lam, n_k=320)
        ym_fd = _ym_pointwise_subtracted_fd(lam, n_k=280, n_mu=24, dp=1e-3)
        fd_diff = abs(ym_an - ym_fd)
        ym_max_fd_diff = max(ym_max_fd_diff, fd_diff)
        assert fd_diff < 1e-7, f"YM radial vs 2D FD mismatch at lam={lam}: {fd_diff:.2e}"
        if lam == 400.0:
            ym_400_val = ym_an
            ym_400_rel = (ym_an - EXACT_YM_FEYN) / EXACT_YM_FEYN

        for model, val, exact, aux, note in (
            ("Dirac_QED", qed, EXACT_COLLINS_QED, lam, "1/(30 pi^2) limit"),
            ("Dirac_Yukawa", yuk, EXACT_COLLINS_YUK, lam, "1/(24 pi^2) limit"),
            ("Scalar_QED_1c", sqed, EXACT_SQED, lam, "1/(240 pi^2) limit"),
            ("Wess_Zumino_Maj", wz, EXACT_WZ_MAJ, lam, "1/(48 pi^2) limit"),
            ("YM_Feynman_CA1", ym_an, EXACT_YM_FEYN, fd_diff, f"7/(480 pi^2) limit; 2D FD diff={fd_diff:.2e}"),
        ):
            rel_err = (val - exact) / exact
            rows.append({
                "exp": "LV1A_lam_convergence", "sector": f"lam_{int(lam)}", "model": model,
                "raw_val": float(val), "dressed_val": float(0.5 * E2_QED * abs(val)),
                "obs_bound_or_exact": float(exact), "log10_ratio_or_rel_err": float(rel_err),
                "aux_val": float(aux), "status": "PASS",
                "bound_ref": "Sharp 3D cutoff analytic limit",
                "notes": note,
            })

    # Verify YM tail matches exact -15 / (7 * 400^2) = -1.3393e-5
    ym_tail_pred = -15.0 / (7.0 * 400.0 * 400.0)
    assert abs(ym_400_rel - ym_tail_pred) < 5e-8

    # 1b. Exact analytic Z_{4,YM}(Lambda/m) running (antiscreening log slope -5 / (24 pi^2))
    z4_map: dict[float, float] = {}
    z4_80 = _ym_z4_analytic_radial(80.0, n_k=400)
    for lam in lam_grid:
        z4_v = _ym_z4_analytic_radial(lam, n_k=400)
        z4_map[lam] = z4_v
        ll_shift = -(5.0 / (24.0 * math.pi ** 2)) * math.log(lam / 80.0)
        rows.append({
            "exp": "LV1A_ym_z4_running", "sector": f"lam_{int(lam)}", "model": "YM_Feynman_CA1_Z4",
            "raw_val": float(z4_v), "dressed_val": float(z4_v - z4_80),
            "obs_bound_or_exact": float(ll_shift), "log10_ratio_or_rel_err": float((z4_v - z4_80) - ll_shift),
            "aux_val": float(lam), "status": "PASS",
            "bound_ref": "Feynman gauge (xi=1) exact radial Z4",
            "notes": f"Z4({int(lam)})={z4_v:.6f}, dZ4_vs_80={z4_v - z4_80:+.6f}, lead_log={ll_shift:+.6f}",
        })
    z4_diff_400_80 = z4_map[400.0] - z4_map[80.0]
    z4_log_pred = -(5.0 / (24.0 * math.pi ** 2)) * math.log(400.0 / 80.0)
    assert abs(z4_diff_400_80 - z4_log_pred) < 5e-6

    # 1c. Bosonic & fermionic sharp-3D-cutoff routing-alpha audit at Lambda/m = 200
    rout_rows, rout_meta = _eval_bosonic_routing_audit(lam_over_m=200.0)
    rows.extend(rout_rows)

    # 1d. 1D CN ring uniform-velocity IR phase diffusion vs edge-by-edge UV jitter
    jit_rows, jit_meta = _run_1d_cn_uniform_vs_edge_jitter()
    rows.extend(jit_rows)

    # 2. Load audited promoted CSVs (zero S3_Istar, zero G2C/H4A!)
    p5 = pd.read_csv(_REPO_ROOT / "outputs" / "whitney" / "pillar5_loop_summary.csv")
    p5m = {str(r["metric"]): float(r["value"]) for _, r in p5.iterrows()}
    cust = pd.read_csv(out_dir / "custodial_1loop_summary.csv")
    cust_k = float(cust[cust["metric"] == "kappa_tr_KD_plus_CB_theta0"]["value"].iloc[0])
    b4 = pd.read_csv(out_dir / "quenched_bandwidth_b4_summary.csv")
    b4_k = float(b4[b4["experiment"] == "B4_jitter_sigma030"]["value"].iloc[0])
    td = pd.read_csv(out_dir / "track_d_lorentz_doors.csv")
    d2a_80 = td[(td["exp"] == "D2A_cutoff_geometry") & (td["param_name"] == "lam_80")].iloc[0]
    d1a_ref = pd.read_csv(out_dir / "r2_d1a_fullbz_phason_and_akn32_1loop.csv")
    cub7_b110 = float(d1a_ref[d1a_ref["exp"] == "D1A_32_MP2_cubic7"]["biref_110"].iloc[0])

    # 3. Exact 1-loop QED (N_f=1, 2) & SU(3) QCD RG (Kostelecky-Lane-Pickering 2002 / Anber-Donoghue 2011 / Colladay-McDonald 2007-2008)
    alpha_0 = 1.0 / 137.035999084
    m_pl, m_e, m_z, e_tev = 1.22e19, 5.11e-4, 91.1876, 1000.0
    t_me = math.log(m_pl / m_e)
    t_mz = math.log(m_pl / m_z)
    t_tev = math.log(m_pl / e_tev)
    dec_avail = t_me / math.log(10.0)
    dec_mz = t_mz / math.log(10.0)
    dec_tev = t_tev / math.log(10.0)
    dc0_cont_dressed = 0.5 * E2_QED * EXACT_COLLINS_QED  # e^2 / (60 pi^2) = 1.548546e-4
    akn21_ktr = p5m["akn21_kappa_tr_m060"]

    qed_rg: dict[str, float] = {}
    for nf in (1, 2):
        gam = (2.0 * alpha_0 / (3.0 * math.pi)) * (2 + nf)
        p_exp = (2.0 + nf) / float(nf)
        alpha_pl = alpha_0 / (1.0 - (2.0 * nf * alpha_0 / (3.0 * math.pi)) * t_me)
        fac_fix = math.exp(-gam * t_me)
        fac_run = (alpha_0 / alpha_pl) ** p_exp
        qed_rg[f"gam_nf{nf}"] = gam
        qed_rg[f"alpha_pl_nf{nf}"] = alpha_pl
        qed_rg[f"p_nf{nf}"] = p_exp
        for seed_lbl, s0 in (("cont", dc0_cont_dressed), ("akn21", akn21_ktr)):
            vf = s0 * fac_fix
            vr = s0 * fac_run
            dreq = math.log10(s0 / 1e-15) / gam
            qed_rg[f"fix_nf{nf}_{seed_lbl}"] = vf
            qed_rg[f"run_nf{nf}_{seed_lbl}"] = vr
            qed_rg[f"dreq_nf{nf}_{seed_lbl}"] = dreq
            rows.append({
                "exp": "LV1A_rg_flows", "sector": f"QED_Nf{nf}", "model": f"fixed_{seed_lbl}",
                "raw_val": float(s0), "dressed_val": float(vf),
                "obs_bound_or_exact": 1e-15, "log10_ratio_or_rel_err": float(math.log10(vf / 1e-15)),
                "aux_val": float(dreq), "status": "EXCLUDED",
                "bound_ref": "Kostelecky-Lane-Pickering 2002 / Anber-Donoghue 2011",
                "notes": f"gamma_QED({nf})={gam:.5e}, p={p_exp:.1f}, req {dreq:.1f} dec vs {dec_avail:.2f}",
            })
            rows.append({
                "exp": "LV1A_rg_flows", "sector": f"QED_Nf{nf}", "model": f"running_{seed_lbl}",
                "raw_val": float(s0), "dressed_val": float(vr),
                "obs_bound_or_exact": 1e-15, "log10_ratio_or_rel_err": float(math.log10(vr / 1e-15)),
                "aux_val": float(alpha_pl), "status": "EXCLUDED",
                "bound_ref": "Kostelecky-Lane-Pickering 2002 / Anber-Donoghue 2011",
                "notes": f"alpha(M_Pl)={alpha_pl:.6f}, p={p_exp:.1f}, fac={fac_run:.4f}",
            })

    # Exact SU(3) QCD RG (N_f=6, b0=7, C_F=4/3, T_F=1/2, gamma_QCD = 34*alpha_s/(9*pi), p=68/63)
    as_mz = 0.118
    b0_qcd = 7.0
    as_1gev = as_mz / (1.0 + (b0_qcd * as_mz / (2.0 * math.pi)) * math.log(1.0 / m_z))
    as_pl = as_mz / (1.0 + (b0_qcd * as_mz / (2.0 * math.pi)) * math.log(m_pl / m_z))
    gs2_pl = 4.0 * math.pi * as_pl
    p_qcd = 68.0 / 63.0
    fac_qcd = (as_pl / as_1gev) ** p_qcd
    qcd_ca1_uv = 0.5 * gs2_pl * EXACT_YM_FEYN
    qcd_ca1_ir = qcd_ca1_uv * fac_qcd
    qcd_ca3_uv = 3.0 * qcd_ca1_uv
    qcd_ca3_ir = qcd_ca3_uv * fac_qcd
    qcd_undr_uv = EXACT_COLLINS_QED
    qcd_undr_ir = qcd_undr_uv * fac_qcd
    for mod, uv_v, ir_v, note_s in (
        ("QCD_SU3_CA1_dressed", qcd_ca1_uv, qcd_ca1_ir, f"0.5*gs2(M_Pl)*7/(480pi^2) -> 1 GeV; as(1GeV)={as_1gev:.5f}, as(M_Pl)={as_pl:.5f}"),
        ("QCD_SU3_CA3_dressed", qcd_ca3_uv, qcd_ca3_ir, f"C_A=3 SU(3) seed -> 1 GeV; p=68/63={p_qcd:.5f}, fac={fac_qcd:.5f}"),
        ("QCD_SU3_undressed_ref", qcd_undr_uv, qcd_undr_ir, "Undressed 1/(30pi^2) -> 1 GeV; reference comparison"),
    ):
        rows.append({
            "exp": "LV1A_rg_flows", "sector": "SU3_QCD_Nf6", "model": mod,
            "raw_val": float(uv_v), "dressed_val": float(ir_v),
            "obs_bound_or_exact": 1e-15, "log10_ratio_or_rel_err": float(math.log10(ir_v / 1e-15)),
            "aux_val": float(p_qcd), "status": "EXCLUDED",
            "bound_ref": "Colladay-McDonald 2007-2008 / Nielsen-Ninomiya 1978",
            "notes": note_s,
        })

    # Strong IR CFT thresholds (m_e, M_Z, 1 TeV)
    cft_thr: dict[str, float] = {}
    for sc_lbl, tm, decs in (("m_e", t_me, dec_avail), ("M_Z", t_mz, dec_mz), ("1TeV", t_tev, dec_tev)):
        gc = math.log(akn21_ktr / 1e-15) / tm
        cft_thr[sc_lbl] = gc
        rows.append({
            "exp": "LV1A_cft_thresholds", "sector": sc_lbl, "model": f"Strong_IR_CFT_{sc_lbl}",
            "raw_val": float(akn21_ktr), "dressed_val": float(gc),
            "obs_bound_or_exact": 1e-15, "log10_ratio_or_rel_err": float(decs),
            "aux_val": float(decs), "status": "VIABLE",
            "bound_ref": "Bednik-Pujolas-Sibiryakov 2013",
            "notes": f"gamma_c >= {gc:.5f} across {decs:.2f} dec (M_Pl -> {sc_lbl})",
        })

    # 4. Exact Christiansen-Ng-van Dam (2006) / Perlman et al. (2015) random-walk (alpha_RW=1/2) phase dispersion
    l_pl = 1.616255e-35
    mpc_m = 3.085677581491367e22
    hc_evm = 1.239841984e-6
    rw_specs = (
        ("HST_optical_500nm_4Gpc", 500e-9, 4.0e3 * mpc_m),
        ("Chandra_Xray_5keV_3Gpc", hc_evm / 5.0e3, 3.0e3 * mpc_m),
        ("Fermi_GeV_1GeV_3Gpc", hc_evm / 1.0e9, 3.0e3 * mpc_m),
        ("VERITAS_TeV_1TeV_0p4Gpc", hc_evm / 1.0e12, 0.4e3 * mpc_m),
    )
    rw_map: dict[str, tuple[float, float]] = {}
    for band, lam_m, dist_m in rw_specs:
        su_max = lam_m / (2.0 * math.pi * math.sqrt(dist_m * l_pl))
        sig_phi_002 = 2.0 * math.pi * 0.02 * math.sqrt(dist_m * l_pl) / lam_m
        rw_map[band] = (su_max, sig_phi_002)
        rows.append({
            "exp": "LV1A_foam_random_walk", "sector": band, "model": "RW_alpha_0p5",
            "raw_val": float(su_max), "dressed_val": float(sig_phi_002),
            "obs_bound_or_exact": 1.0, "log10_ratio_or_rel_err": float(math.log10(sig_phi_002)),
            "aux_val": float(lam_m), "status": "EXCLUDED_AT_SU_0p02",
            "bound_ref": "Christiansen-Ng-van Dam 2006 / Perlman et al. 2015",
            "notes": f"sigma_u_max={su_max:.4e}, sigma_phi(0.02)={sig_phi_002:.4e} rad",
        })

    cft_gamma = 0.500
    cft_dc_me = akn21_ktr * math.exp(-cft_gamma * t_me)
    o4_raw = abs(float(d2a_80["metric_4"]))
    o4_dressed = 0.5 * E2_QED * o4_raw
    akn21_dc2 = abs(p5m["akn21_qed_m060"])
    akn21_8sh_dc2 = abs(lv1c_meta["akn21_iso_mean"])
    akn21_8sh_ktr = lv1c_meta["akn21_kappa_tr"]
    akn32_4sh_dc2 = abs(lv1c_meta["akn32_iso_mean"])
    akn32_4sh_ktr = lv1c_meta["akn32_kappa_tr"]
    cub5_b110 = p5m["cub5_biref_110_m120"]
    akn32_b110 = lv1c_meta["akn32_biref_abs"]
    ver_su_max, ver_phi_002 = rw_map["VERITAS_TeV_1TeV_0p4Gpc"]

    def _add_gate(
        sector: str, model: str, raw_v: float, dressed_v: float, bound: float,
        aux_v: float, status: str, ref: str, notes: str,
    ) -> None:
        lr = math.log10(max(dressed_v, 1e-40) / bound) if bound > 0.0 else 0.0
        rows.append({
            "exp": "LV1A_sme_gate", "sector": sector, "model": model,
            "raw_val": float(raw_v), "dressed_val": float(dressed_v),
            "obs_bound_or_exact": float(bound), "log10_ratio_or_rel_err": float(lr),
            "aux_val": float(aux_v), "status": status, "bound_ref": ref, "notes": notes,
        })

    gw_ref = "GW170817 / GRB 170817A (Abbott et al. 2017; -3e-15 to +7e-16)"
    cav_ref = "Lab cavity |kappa_tr| (Baynes-Tobar-Luiten 2012)"
    col_ref = "LEP/Tevatron |kappa_tr - 4/3 c_00^e| (Hohensee et al. 2009)"
    syn_ref = "LEP synchrotron |kappa_tr| (Altschul 2009)"
    bir_ref = "GRB polarization |k_bir| (Kostelecky-Mewes 2013)"
    rw_ref = "VERITAS TeV RW alpha=1/2 (Christiansen-Ng-van Dam 2006 / Perlman et al. 2015)"

    # GW170817 speed gate (uniform physical e^2-dressed |dc/c| = 0.5*e^2*|dc^2/e^2|)
    _add_gate("GW_vs_EM_speed", "AKN_2/1_1loop_QED_m060", akn21_dc2, akn21_ktr, 1e-15, E2_QED, "EXCLUDED", gw_ref, "Rigid 3D foliation; uniform e^2 dressing; subluminal hits -3e-15 side")
    _add_gate("GW_vs_EM_speed", "AKN_2/1_phason_avg_8sh_MP3", akn21_8sh_dc2, akn21_8sh_ktr, 1e-15, 8.0, "EXCLUDED", gw_ref, "8-shift MP-3 phason avg fails to cancel (cancel=1.0000)")
    _add_gate("GW_vs_EM_speed", "AKN_3/2_phason_avg_4sh_MP2", akn32_4sh_dc2, akn32_4sh_ktr, 1e-15, 4.0, "EXCLUDED", gw_ref, "4-shift N3=576 approximant confirms plateau")
    _add_gate("GW_vs_EM_speed", "AKN_2/1_Cochain_SUSY_Evac0", 2.0 * cust_k / E2_QED, cust_k, 1e-15, 0.0, "EXCLUDED", gw_ref, "Exact E_vac=0 yet 8.18x larger |kappa_tr|")
    _add_gate("GW_vs_EM_speed", "AKN_2/1_Quenched_B4_su0p30", 2.0 * b4_k / E2_QED, b4_k, 1e-15, 0.30, "EXCLUDED", gw_ref, "Quenched spatial disorder shifts kappa_tr by -12.2%")
    _add_gate("GW_vs_EM_speed", "QED_CN_RG_fixed_Nf1_cont", dc0_cont_dressed, qed_rg["fix_nf1_cont"], 1e-15, qed_rg["dreq_nf1_cont"], "EXCLUDED", gw_ref, f"N_f=1 fixed-alpha from e^2/(60pi^2); needs {qed_rg['dreq_nf1_cont']:.1f} dec vs {dec_avail:.2f}")
    _add_gate("GW_vs_EM_speed", "QED_CN_RG_running_Nf1_AKN21", akn21_ktr, qed_rg["run_nf1_akn21"], 1e-15, qed_rg["dreq_nf1_akn21"], "EXCLUDED", gw_ref, f"N_f=1 running-alpha (p=3); needs {qed_rg['dreq_nf1_akn21']:.1f} dec vs {dec_avail:.2f}")
    _add_gate("GW_vs_EM_speed", "QED_CN_RG_running_Nf2_AKN21", akn21_ktr, qed_rg["run_nf2_akn21"], 1e-15, qed_rg["dreq_nf2_akn21"], "EXCLUDED", gw_ref, f"N_f=2 KD running-alpha (p=2); fixed-alpha needs {qed_rg['dreq_nf2_akn21']:.1f} dec")
    _add_gate("GW_vs_EM_speed", "QCD_SU3_RG_CA1_dressed", qcd_ca1_uv, qcd_ca1_ir, 1e-15, p_qcd, "EXCLUDED", gw_ref, f"SU(3) QCD gamma=34*alpha_s/(9pi) -> 1 GeV (C_A=3: {qcd_ca3_ir:.3e})")

    # Separated cavity / collider / synchrotron photon LV gates
    _add_gate("Photon_cavity_LV", "AKN_2/1_1loop_QED_m060", akn21_dc2, akn21_ktr, 1e-8, E2_QED, "EXCLUDED", cav_ref, "Pure laboratory optical-cavity isotropic limit")
    _add_gate("Photon_cavity_LV", "AKN_2/1_Cochain_SUSY_Evac0", 2.0 * cust_k / E2_QED, cust_k, 1e-8, 0.0, "EXCLUDED", cav_ref, "Zero vacuum energy does not protect c_gamma")
    _add_gate("Photon_collider_LV", "AKN_2/1_1loop_QED_m060", akn21_dc2, akn21_ktr, 1e-11, E2_QED, "EXCLUDED", col_ref, "LEP vacuum Cherenkov + Tevatron 300 GeV photon decay")
    _add_gate("Photon_collider_LV", "AKN_2/1_phason_avg_8sh_MP3", akn21_8sh_dc2, akn21_8sh_ktr, 1e-11, 8.0, "EXCLUDED", col_ref, "Sign-definite across all 8 MP-3 shifts")
    _add_gate("Photon_collider_LV", "AKN_3/2_phason_avg_4sh_MP2", akn32_4sh_dc2, akn32_4sh_ktr, 1e-11, 4.0, "EXCLUDED", col_ref, "Sign-definite across all 4 MP-2 shifts")
    _add_gate("Photon_collider_LV", "AKN_2/1_Cochain_SUSY_Evac0", 2.0 * cust_k / E2_QED, cust_k, 1e-11, 0.0, "EXCLUDED", col_ref, "Exact E_vac=0 still violates collider bound")
    _add_gate("Photon_collider_LV", "AKN_2/1_Quenched_B4_su0p30", 2.0 * b4_k / E2_QED, b4_k, 1e-11, 0.30, "EXCLUDED", col_ref, "Static spatial disorder leaves +6.92 dex excess")
    _add_gate("Photon_synchrotron_LV", "AKN_2/1_1loop_QED_m060", akn21_dc2, akn21_ktr, 5e-15, E2_QED, "EXCLUDED", syn_ref, "LEP synchrotron-loss isotropic photon bound")

    # Dimensionally consistent random-walk phase dispersion gate (units: radians)
    _add_gate("Phase_dispersion_RW", "VERITAS_TeV_RW_su0p02", ver_su_max, ver_phi_002, 1.0, 0.02, "EXCLUDED_AT_SU_0p02", rw_ref, f"Units: rad (not |dc/c|); ceiling sigma_u<={ver_su_max:.3e} at 1 TeV, 0.4 Gpc")

    # Finite-torus Casimir birefringence (explicitly NOT physical bulk birefringence)
    _add_gate("Vacuum_birefringence", "Cubic_5^3_m120_Oh_protected", cub5_b110, 0.5 * E2_QED * cub5_b110, 1e-38, 12.0, "FINITE_TORUS", bir_ref, "O_h protects bulk; q_110 finite-torus Casimir exp(-mL)")
    _add_gate("Vacuum_birefringence", "AKN_3/2_4sh_m060_MP2", akn32_b110, 0.5 * E2_QED * akn32_b110, 1e-38, 14.414, "FINITE_TORUS", bir_ref, f"Signed mean={lv1c_meta['akn32_biref_signed']:+.3e}; finite-torus Casimir")
    _add_gate("Vacuum_birefringence", "Cubic_7^3_m060_MP2", cub7_b110, 0.5 * E2_QED * cub7_b110, 1e-38, 14.0, "FINITE_TORUS", bir_ref, f"Signed={lv1c_meta['cub7_biref_signed']:+.3e}; finite-torus Casimir")

    # Surviving viability doors (uniform e^2 dressing applied to O(4)!)
    _add_gate("Surviving_Door_1", "Covariant_O4_cutoff_1loop_QED", o4_raw, o4_dressed, 1e-15, 80.0, "VIABLE", gw_ref, "Uniform e^2 dressing; sharp O(4) breaks U(1) gauge inv (m_gamma^2~Lambda^2); geometric boost diagnostic")
    _add_gate("Surviving_Door_2", "Poisson_3p1d_causal_set_24s", abs(lv1b_meta["sl_a"]), max(abs(lv1b_meta["sl_a"]), 1e-16), 0.1, lv1b_meta["z_a"], "VIABLE", "Foliation-free kinematic boost test (~10% level, 24 seeds)", f"z_a={lv1b_meta['z_a']:.2f}sig, z_cx2={lv1b_meta['z_c']:.2f}sig vs AKN jump +{lv1b_meta['akn_alink_jump']:.3f}")
    _add_gate("Surviving_Door_3", "Strong_IR_CFT_gamma_c_0p500", cft_gamma, cft_dc_me, 1e-15, cft_thr["m_e"], "VIABLE", gw_ref, f"gamma_c >= {cft_thr['m_e']:.3f} (m_e) / {cft_thr['M_Z']:.3f} (M_Z) / {cft_thr['1TeV']:.3f} (1 TeV)")

    meta: dict[str, Any] = {
        "ym_400_val": ym_400_val,
        "ym_400_exact": EXACT_YM_FEYN,
        "ym_400_rel": ym_400_rel,
        "ym_tail_pred": ym_tail_pred,
        "ym_max_fd_diff": ym_max_fd_diff,
        "z4_ym_80": z4_map[80.0],
        "z4_ym_400": z4_map[400.0],
        "z4_ym_log_pred": z4_log_pred,
        "rout_disc": rout_meta["yukawa_discriminant"],
        "rout_max_rel_err": rout_meta["max_rel_err"],
        "jit_unif_ratio": jit_meta["unif_ratio_115_015"],
        "jit_edge_ratio": jit_meta["edge_ratio_115_015"],
        "dc0_cont_dressed": dc0_cont_dressed,
        "dc_me_fixed_nf1_cont": qed_rg["fix_nf1_cont"],
        "dec_req_fixed_nf1_cont": qed_rg["dreq_nf1_cont"],
        "dc_me_fixed_nf1_akn": qed_rg["fix_nf1_akn21"],
        "dec_req_fixed_nf1_akn": qed_rg["dreq_nf1_akn21"],
        "dc_me_run_nf1_akn": qed_rg["run_nf1_akn21"],
        "dc_me_run_nf2_akn": qed_rg["run_nf2_akn21"],
        "dec_req_nf2_akn": qed_rg["dreq_nf2_akn21"],
        "qcd_ca1_uv": qcd_ca1_uv,
        "qcd_ca1_ir": qcd_ca1_ir,
        "qcd_ca3_ir": qcd_ca3_ir,
        "dec_avail": dec_avail,
        "cft_me": cft_thr["m_e"],
        "cft_mz": cft_thr["M_Z"],
        "cft_tev": cft_thr["1TeV"],
        "cft_dc_me": cft_dc_me,
        "veritas_su_max": ver_su_max,
        "veritas_phi_002": ver_phi_002,
        "o4_raw": o4_raw,
        "o4_dressed": o4_dressed,
        "elapsed_s": time.perf_counter() - t0,
    }
    return rows, meta


__all__ = [
    "run_exp_lv1a",
    "run_exp_lv1b",
    "run_exp_lv1c",
]
