r"""Lorentz-viability doors engine: phason averaging, temporal jitter, RG, and 3+1D causal sets.

Synthesizes flat-spacetime viability tests ``D1A`` (single-twist and full 27-pt MP-3 8-shift
phason averaging plus ``AKN 3/2`` / ``Cubic 7^3`` shifted MP-2), ``D1B`` (unitary Crank-Nicolson
time-fluctuating bandwidth jitter dephasing), ``D2A`` (sharp 3D vs. covariant ``O(4)`` cutoff),
``D2B`` / ``D4A`` (1+1D and 3+1D Poisson causal set vs. fixed-foliation AKN boost tests), and
``D3`` (Chadha-Nielsen perturbative RG and strong IR CFT ``gamma_c`` sweep).

Imports ``engines.preferred_frame_loop_akn`` read-only. Strictly zero FFT imports or calls.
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
from scipy.integrate import solve_ivp
from scipy.linalg import eigh, solve as la_solve

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.preferred_frame_loop_akn import (  # noqa: E402
    E2_QED,
    EXACT_COLLINS_QED,
    EXACT_COLLINS_YUK,
    PeriodicBlochCubic,
    PeriodicBlochWhitneyAKN,
    _eval_cont_dc2_qed,
    _eval_cont_dc2_yuk,
    _unique_mp3_twists,
    continuum_1loop_shifts,
    deflated_chiral_svd,
    eval_ward_single_twist,
    get_six_qed_geometries,
)

SHIFTS_8: tuple[tuple[float, float, float], ...] = (
    (0.013, 0.017, 0.019),
    (0.113, -0.071, 0.053),
    (-0.191, 0.137, -0.083),
    (0.233, 0.041, -0.173),
    (-0.067, -0.211, 0.149),
    (0.157, 0.181, 0.097),
    (-0.143, 0.029, 0.227),
    (0.310, 0.470, 0.610),
)

MP2_TWISTS: tuple[tuple[tuple[int, int, int], float], ...] = (
    ((1, 1, 1), 2.0),
    ((1, 1, -1), 2.0),
    ((1, -1, 1), 2.0),
    ((-1, 1, 1), 2.0),
)


# ---------------------------------------------------------------------------
# D1A (single oblique twist), D1B (temporal jitter), D2A/B, and D3 (RG / CFT)
# ---------------------------------------------------------------------------
def run_exp_d1a_phason_averaging() -> list[dict[str, Any]]:
    """Test whether averaging over 8 generic 6D phason shifts cancels AKN 2/1 1-loop LV."""
    shifts = [
        (0.013, 0.017, 0.019),
        (0.11, -0.07, 0.05),
        (-0.19, 0.13, -0.08),
        (0.23, 0.04, -0.17),
        (-0.06, -0.21, 0.14),
        (0.15, 0.18, 0.09),
        (-0.14, 0.02, 0.22),
        (0.08, -0.16, -0.19),
    ]
    geoms = get_six_qed_geometries()
    _, q0, e0 = geoms[0]
    _, q1, e1 = geoms[4]
    m_val = 0.60
    dq = 1e-3
    dw = 1e-3

    dc2_qed_0: list[float] = []
    dc2_yuk_0: list[float] = []
    kappa_list: list[float] = []
    rows: list[dict[str, Any]] = []

    for idx, sh in enumerate(shifts):
        cx = PeriodicBlochWhitneyAKN(1, 2, shift=sh)
        kb = np.array([2.0 * math.pi / (3.0 * cx.L_box), -2.0 * math.pi / (3.0 * cx.L_box), 2.0 * math.pi / (3.0 * cx.L_box)])
        B0, dB0 = cx.build_B_and_grad(kb, with_grad=True)
        assert dB0 is not None
        U0, s0, V0e = deflated_chiral_svd(B0)

        def _eval_dir(qh: np.ndarray, eh: np.ndarray) -> tuple[float, float]:
            Bm, _ = cx.build_B_and_grad(kb - dq * qh, with_grad=False)
            Bp, _ = cx.build_B_and_grad(kb + dq * qh, with_grad=False)
            Um, sm, Vme = deflated_chiral_svd(Bm)
            Up, sp, Vpe = deflated_chiral_svd(Bp)
            dB_e = eh[0] * dB0[0] + eh[1] * dB0[1] + eh[2] * dB0[2]
            vq = _eval_cont_dc2_qed(U0, s0, V0e, Um, sm, Vme, Up, sp, Vpe, dB_e, m_val, cx.V_tot, dq=dq, dw=dw)
            vy = _eval_cont_dc2_yuk(U0, s0, V0e, Um, sm, Vme, Up, sp, Vpe, m_val, cx.V_tot, dq=dq, dw=dw)
            return vq, vy

        vq0, vy0 = _eval_dir(q0, e0)
        vq1, _ = _eval_dir(q1, e1)
        kap = vq0 - vq1
        dc2_qed_0.append(vq0)
        dc2_yuk_0.append(vy0)
        kappa_list.append(kap)
        rows.append({
            "exp": "D1A_phason_1loop", "param_name": f"shift_{idx}", "param_val": float(idx),
            "metric_1": vq0, "metric_2": vq1, "metric_3": vy0, "metric_4": kap,
            "aux_1": float(cx.N0), "aux_2": float(cx.N3), "notes": f"sh={sh}",
        })

    q_arr = np.asarray(dc2_qed_0)
    y_arr = np.asarray(dc2_yuk_0)
    k_arr = np.asarray(kappa_list)
    mean_q = float(np.mean(q_arr))
    cancel_q = abs(mean_q) / max(1e-15, float(np.mean(np.abs(q_arr))))
    mean_y = float(np.mean(y_arr))
    cancel_y = abs(mean_y) / max(1e-15, float(np.mean(np.abs(y_arr))))
    rows.append({
        "exp": "D1A_phason_summary", "param_name": "phason_avg_8shifts", "param_val": float(len(shifts)),
        "metric_1": mean_q, "metric_2": float(np.std(q_arr)), "metric_3": mean_y, "metric_4": cancel_q,
        "aux_1": cancel_y, "aux_2": float(np.mean(k_arr)),
        "notes": f"sign_definite_QED={bool(np.all(q_arr > 0) or np.all(q_arr < 0))}, sign_definite_Yuk={bool(np.all(y_arr > 0) or np.all(y_arr < 0))}",
    })
    return rows


def run_exp_d1b_fluctuating_bandwidth_wave() -> list[dict[str, Any]]:
    """Unitary Crank-Nicolson 1D wavepacket through time-fluctuating bandwidth ``c_x(t)``."""
    n = 192
    x = np.arange(n, dtype=np.float64)
    x0 = 48.0
    sig_p = 8.0
    k0 = 1.15
    dt = 0.35
    n_steps = 120
    t_end = dt * n_steps

    env = np.exp(-((x - x0) ** 2) / (2.0 * sig_p ** 2))
    psi_init = (env * np.exp(1j * k0 * (x - x0))).astype(np.complex128)
    psi_init /= np.linalg.norm(psi_init)

    def _build_H(c_edge: np.ndarray) -> np.ndarray:
        H = np.zeros((n, n), dtype=np.complex128)
        idx = np.arange(n)
        nxt = (idx + 1) % n
        hop = -0.5j * c_edge - 0.15 * c_edge
        H[idx, nxt] = hop
        H[nxt, idx] = np.conj(hop)
        return H

    def _run_case(sigma_u: float, seed: int) -> tuple[float, float, np.ndarray, float]:
        rng = np.random.default_rng(seed)
        psi = psi_init.copy()
        max_norm_err = 0.0
        eye = np.eye(n, dtype=np.complex128)
        for _ in range(n_steps):
            if sigma_u > 0.0:
                du = rng.uniform(-math.sqrt(3.0) * sigma_u, math.sqrt(3.0) * sigma_u, size=n)
                c_edge = np.clip(1.0 + du, 0.30, 1.80)
            else:
                c_edge = np.ones(n, dtype=np.float64)
            H = _build_H(c_edge)
            psi = la_solve(eye + 0.5j * dt * H, (eye - 0.5j * dt * H) @ psi)
            max_norm_err = max(max_norm_err, abs(float(np.linalg.norm(psi)) - 1.0))

        prob = np.abs(psi) ** 2
        ang = 2.0 * math.pi * x / n
        x_cen = (math.atan2(float(np.sum(prob * np.sin(ang))), float(np.sum(prob * np.cos(ang)))) % (2.0 * math.pi)) * n / (2.0 * math.pi)
        return x_cen, max_norm_err, psi, float(np.sum(prob))

    x_ref, nerr_ref, psi_ref, _ = _run_case(0.0, 0)
    vg_ref = ((x_ref - x0) % n) / t_end
    d_circ = np.minimum(np.abs(x - x_ref), n - np.abs(x - x_ref))
    core_mask = d_circ <= 2.5 * sig_p

    sig_list = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20)
    n_seeds = 5
    rows: list[dict[str, Any]] = []
    deph_rates: list[float] = []
    sig2_list: list[float] = []
    for su in sig_list:
        seeds = [0] if su == 0.0 else [900 + int(round(su * 1000)) + k for k in range(n_seeds)]
        dvgs, halos, cohs, gds, nerrs, vgs = [], [], [], [], [], []
        for sd in seeds:
            xc, nerr, psi_f, nrm = _run_case(su, sd)
            vg = ((xc - x0) % n) / t_end
            coh = min(1.0, max(1e-12, abs(complex(np.vdot(psi_ref, psi_f)))))
            gd = -math.log(coh) / t_end
            f_halo = max(0.0, float(1.0 - np.sum((np.abs(psi_f) ** 2)[core_mask]) / nrm))
            dvgs.append(vg - vg_ref)
            halos.append(f_halo)
            cohs.append(coh)
            gds.append(gd)
            nerrs.append(nerr)
            vgs.append(vg)
        deph_rates.append(float(np.mean(gds)))
        sig2_list.append(su * su)
        rows.append({
            "exp": "D1B_fluct_bw_wave", "param_name": "sigma_u", "param_val": float(su),
            "metric_1": float(np.mean(dvgs)), "metric_2": float(np.mean(halos)),
            "metric_3": float(np.mean(gds)), "metric_4": float(np.mean(cohs)),
            "aux_1": float(max(nerrs)), "aux_2": float(np.mean(vgs)),
            "notes": f"Unitary CN ring N={n}, seeds={len(seeds)}, max|norm-1|={max(nerrs):.2e}",
        })

    s2 = np.asarray(sig2_list)
    gd_a = np.asarray(deph_rates)
    sl, ic = np.polyfit(s2, gd_a, 1)
    pred = sl * s2 + ic
    r2_s2 = float(1.0 - np.sum((gd_a - pred) ** 2) / max(1e-15, np.sum((gd_a - np.mean(gd_a)) ** 2)))
    rows.append({
        "exp": "D1B_dephasing_fit", "param_name": "gamma_vs_sigma_u2", "param_val": float(sl),
        "metric_1": r2_s2, "metric_2": float(ic), "metric_3": float(gd_a[-1]),
        "metric_4": float(vg_ref), "aux_1": float(nerr_ref), "aux_2": 0.0,
        "notes": "Unitary 5-seed mean dephasing rate vs sigma_u^2",
    })
    return rows


def run_exp_d2_foliation_and_causal_set() -> list[dict[str, Any]]:
    """Compare rigid 3D spatial cutoff vs. covariant ``O(4)`` sphere and 1+1D boost test."""
    rows: list[dict[str, Any]] = []
    for lam in (10.0, 40.0, 80.0):
        yuk_3d, qed_3d = continuum_1loop_shifts(lam, eta=None, n_k=128)
        xi_k, wi_k = np.polynomial.legendre.leggauss(96)
        u_max = math.asinh(lam)
        u = 0.5 * u_max * (xi_k + 1.0)
        du = 0.5 * u_max * wi_k
        K = np.sinh(u)
        dK = np.cosh(u) * du
        xi_a, wi_a = np.polynomial.legendre.leggauss(96)
        chi = 0.5 * math.pi * (xi_a + 1.0)
        dchi = 0.5 * math.pi * wi_a
        wK = (K ** 3 * dK)[:, None]
        wA = ((2.0 / math.pi) * (np.sin(chi) ** 2) * dchi)[None, :]
        K2 = (K ** 2)[:, None]
        D = K2 + 1.0
        C2 = (np.cos(chi) ** 2)[None, :]
        S2 = (np.sin(chi) ** 2)[None, :]
        f_yuk_o4 = 4.0 * (K2 - 1.0) * (K2 * (C2 - S2 / 3.0)) / (D ** 4)
        f_qed_o4 = 4.0 * (
            (K2 + 1.0) * (K2 * (C2 - S2 / 3.0))
            - (2.0 / 3.0) * (K2 * C2) * (K2 * S2)
            + (2.0 / 15.0) * (K2 * S2) ** 2
        ) / (D ** 4)
        yuk_o4 = float(np.sum(wK * wA * f_yuk_o4) / (2.0 * math.pi ** 2))
        qed_o4 = float(np.sum(wK * wA * f_qed_o4) / (2.0 * math.pi ** 2))
        rows.append({
            "exp": "D2A_cutoff_geometry", "param_name": f"lam_{int(lam)}", "param_val": float(lam),
            "metric_1": yuk_3d, "metric_2": qed_3d, "metric_3": yuk_o4, "metric_4": qed_o4,
            "aux_1": EXACT_COLLINS_YUK, "aux_2": EXACT_COLLINS_QED,
            "notes": "3D spatial cutoff non-decoupling vs exact O(4) sphere == 0",
        })

    rng = np.random.default_rng(2026)
    n_pts = 800
    g_n = 28
    coords = np.linspace(-1.0, 1.0, g_n)
    tt, xx = np.meshgrid(coords, coords, indexing="ij")
    mask = (np.abs(tt) + np.abs(xx)) <= 1.0 - 1e-9
    t_g = tt[mask]
    x_g = xx[mask]

    def _link_anisotropy(t_arr: np.ndarray, x_arr: np.ndarray) -> tuple[float, float]:
        idx_int = np.where((np.abs(t_arr) + np.abs(x_arr)) <= 0.55)[0]
        v_abs = []
        for i in idx_int[:160]:
            dt_v = t_arr - t_arr[i]
            dx_v = x_arr - x_arr[i]
            fut = (dt_v > 1e-9) & (dt_v > np.abs(dx_v) + 1e-9)
            if not np.any(fut):
                continue
            j = int(np.argmin(np.sqrt(dt_v[fut] ** 2 - dx_v[fut] ** 2)))
            v_abs.append(abs(float(dx_v[fut][j] / dt_v[fut][j])))
        va = np.asarray(v_abs)
        return float(np.mean(va)), float(np.mean(va < 0.5))

    for eta in (0.0, 0.3, 0.6, 1.0, 1.4):
        e_p = math.exp(eta)
        e_m = math.exp(-eta)
        ug = t_g + x_g
        vg = t_g - x_g
        tb_g = 0.5 * (e_p * ug + e_m * vg)
        xb_g = 0.5 * (e_p * ug - e_m * vg)
        u_p2 = rng.uniform(-1.0 / e_p, 1.0 / e_p, size=n_pts)
        v_p2 = rng.uniform(-1.0 / e_m, 1.0 / e_m, size=n_pts)
        tb_p2 = 0.5 * (e_p * u_p2 + e_m * v_p2)
        xb_p2 = 0.5 * (e_p * u_p2 - e_m * v_p2)
        mv_p, ft_p = _link_anisotropy(tb_p2, xb_p2)
        mv_g, ft_g = _link_anisotropy(tb_g, xb_g)
        rows.append({
            "exp": "D2B_boost_foliation", "param_name": "rapidity_eta", "param_val": float(eta),
            "metric_1": mv_g, "metric_2": ft_g, "metric_3": mv_p, "metric_4": ft_p,
            "aux_1": float(math.tanh(eta)), "aux_2": float(n_pts),
            "notes": "Regular lattice nearest-link distortion vs boost-invariant Poisson sprinkling",
        })
    return rows


def run_exp_d3_ir_rg_flow() -> list[dict[str, Any]]:
    """Chadha-Nielsen / Anber-Donoghue 1-loop coupled-sector IR RG speed convergence."""
    m_pl = 1.22e19
    m_ew = 91.19
    m_e = 5.11e-4
    t_ew = math.log(m_pl / m_ew)
    t_me = math.log(m_pl / m_e)
    rows: list[dict[str, Any]] = []

    def _run_qed(dc0: float, label: str, running: bool) -> dict[str, Any]:
        def _rhs(t: float, y: np.ndarray) -> np.ndarray:
            a0 = 1.0 / 128.0 if running else 1.0 / 137.036
            alpha_t = a0 / (1.0 + (2.0 * a0 / (3.0 * math.pi)) * t) if running else a0
            gamma = (8.0 / (3.0 * math.pi)) * alpha_t
            return np.array([-gamma * y[0]])

        sol = solve_ivp(_rhs, (0.0, t_me), np.array([dc0]), max_step=0.25, dense_output=True)
        g_eff = (8.0 / (3.0 * math.pi)) * (1.0 / 137.036)
        dec_req = math.log10(dc0 / 1e-15) / g_eff
        return {
            "exp": "D3_ir_rg_flow", "param_name": label, "param_val": float(dc0),
            "metric_1": float(sol.sol(t_ew)[0]), "metric_2": float(sol.sol(t_me)[0]),
            "metric_3": dec_req, "metric_4": g_eff,
            "aux_1": float(t_me / math.log(10.0)), "aux_2": 1e-15,
            "notes": "QED Chadha-Nielsen 1-loop RG (dec_req to reach 1e-15)",
        }

    rows.append(_run_qed(3.377e-3, "qed_fixed_3p38e-3", running=False))
    rows.append(_run_qed(9.44e-5, "qed_running_9p44e-5", running=True))

    t_qcd = math.log(m_pl / 1.0)
    b0 = 7.0
    a_mz = 0.118

    def _rhs_qcd(t: float, y: np.ndarray) -> np.ndarray:
        inv_a = (1.0 / a_mz) + (b0 / (2.0 * math.pi)) * (t_ew - t)
        a_s = 1.0 / max(1.0, inv_a)
        return np.array([-(8.0 / (3.0 * math.pi)) * a_s * y[0]])

    sol_q = solve_ivp(_rhs_qcd, (0.0, t_qcd), np.array([3.377e-3]), max_step=0.2, dense_output=True)
    rows.append({
        "exp": "D3_ir_rg_flow", "param_name": "qcd_running_3p38e-3", "param_val": 3.377e-3,
        "metric_1": float(sol_q.sol(t_ew)[0]), "metric_2": float(sol_q.sol(t_qcd)[0]),
        "metric_3": float(t_qcd / math.log(10.0)),
        "metric_4": float(math.log(3.377e-3 / float(sol_q.sol(t_qcd)[0])) / t_qcd),
        "aux_1": float(t_qcd / math.log(10.0)), "aux_2": 1e-15,
        "notes": "QCD-like 1-loop running stopped at mu=1 GeV",
    })

    dc_start = 9.44e-5
    gamma_req_me = math.log(dc_start / 1e-15) / t_me
    gamma_req_ew = math.log(dc_start / 1e-15) / t_ew
    for gc in (0.006, 0.05, 0.15, 0.30, 0.47, 0.70, 1.00):
        dc_ew = dc_start * math.exp(-gc * t_ew)
        dc_me = dc_start * math.exp(-gc * t_me)
        dec_req = math.log10(dc_start / 1e-15) / gc
        rows.append({
            "exp": "D3_ir_cft_sweep", "param_name": f"gamma_c_{gc:.3f}", "param_val": float(gc),
            "metric_1": dc_ew, "metric_2": dc_me, "metric_3": dec_req,
            "metric_4": gamma_req_me, "aux_1": gamma_req_ew, "aux_2": 1e-15,
            "notes": f"passes_1e-15_at_me={dc_me <= 1e-15}",
        })
    return rows


# ---------------------------------------------------------------------------
# Full MP-3 8-Shift AKN 2/1 & Shifted MP-2 AKN 3/2 / Cubic 7^3 (D1A-Full)
# ---------------------------------------------------------------------------
def eval_single_twist_6geom(
    cx: PeriodicBlochWhitneyAKN | PeriodicBlochCubic,
    kb: np.ndarray,
    m_ref: float = 0.60,
    dq: float = 1e-3,
    dw: float = 1e-3,
    do_ward: bool = True,
) -> dict[str, Any]:
    """Evaluate all 6 QED geometries, Yukawa (q001), and optional Ward mass at one Bloch twist."""
    geoms = get_six_qed_geometries()
    q_unique = [geoms[0][1], geoms[1][1], geoms[3][1], geoms[4][1]]
    geom_q_idx = [0, 1, 1, 2, 3, 3]

    B0, dB = cx.build_B_and_grad(kb, with_grad=True)
    assert dB is not None
    U0, s0, V0e = deflated_chiral_svd(B0)

    ward = 0.0
    if do_ward:
        d2Bx = cx.build_d2B_axis(kb, axis=0, h2=1e-4)
        ward = eval_ward_single_twist(U0, s0, V0e, dB[0], d2Bx, m_ref, cx.V_tot)

    q_pairs = []
    for qh in q_unique:
        Bp, _ = cx.build_B_and_grad(kb + 0.5 * dq * qh, with_grad=False)
        Bm, _ = cx.build_B_and_grad(kb - 0.5 * dq * qh, with_grad=False)
        Up, sp, Vpe = deflated_chiral_svd(Bp)
        Um, sm, Vme = deflated_chiral_svd(Bm)
        q_pairs.append((Um, sm, Vme, Up, sp, Vpe))

    geom_vals: dict[str, float] = {}
    for gi, (lbl, _, eh) in enumerate(geoms):
        Um, sm, Vme, Up, sp, Vpe = q_pairs[geom_q_idx[gi]]
        dB_e = eh[0] * dB[0] + eh[1] * dB[1] + eh[2] * dB[2]
        geom_vals[lbl] = _eval_cont_dc2_qed(
            U0, s0, V0e, Um, sm, Vme, Up, sp, Vpe, dB_e, m_ref, cx.V_tot, dq, dw
        )

    Um0, sm0, Vm0, Up0, sp0, Vp0 = q_pairs[0]
    yuk_val = _eval_cont_dc2_yuk(U0, s0, V0e, Um0, sm0, Vm0, Up0, sp0, Vp0, m_ref, cx.V_tot, dq, dw)
    return {"geom_vals": geom_vals, "yuk": yuk_val, "ward": ward}


def _worker_akn21_shift(args: tuple[int, tuple[float, float, float]]) -> dict[str, Any]:
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    idx, sh = args
    t0 = time.perf_counter()
    cx = PeriodicBlochWhitneyAKN(1, 2, shift=sh)
    nilp_err = 0.0
    ortho_err = 0.0
    if idx == 0:
        d0, d1, d2, td0, td1, td2, _, _ = cx.build_raw_cochain_matrices(np.array([0.17, -0.23, 0.31]))
        nilp_err = max(float(np.max(np.abs(d1 @ d0))), float(np.max(np.abs(d2 @ d1))))
        ortho_err = max(float(np.max(np.abs(td1 @ td0))), float(np.max(np.abs(td2 @ td1))))
        assert nilp_err < 1e-14 and ortho_err < 1e-12

    geoms = [g[0] for g in get_six_qed_geometries()]
    geom_acc = {lbl: 0.0 for lbl in geoms}
    yuk_acc = 0.0
    ward_acc = 0.0
    for t, wt in _unique_mp3_twists():
        kb = (2.0 * math.pi / (3.0 * cx.L_box)) * np.array(t, dtype=np.float64)
        res = eval_single_twist_6geom(cx, kb, m_ref=0.60, dq=1e-3, dw=1e-3, do_ward=True)
        wf = wt / 27.0
        for lbl in geoms:
            geom_acc[lbl] += wf * res["geom_vals"][lbl]
        yuk_acc += wf * res["yuk"]
        ward_acc += wf * res["ward"]

    deg = np.bincount(np.concatenate([cx.edges_u, cx.edges_v]), minlength=cx.N0)
    return {
        "idx": idx, "shift": sh, "L_box": cx.L_box, "L_eff": 3.0 * cx.L_box,
        "N0": cx.N0, "N3": cx.N3, "deg_z12": int(np.sum(deg == 12)),
        "geom_vals": geom_acc, "yuk": yuk_acc, "ward_mp3": ward_acc,
        "nilp_err": nilp_err, "ortho_err": ortho_err,
        "elapsed_s": time.perf_counter() - t0,
    }


def _worker_akn32_twist(args: tuple[int, tuple[float, float, float], tuple[int, int, int], float]) -> dict[str, Any]:
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    s_idx, sh, t, wt = args
    t0 = time.perf_counter()
    cx = PeriodicBlochWhitneyAKN(2, 3, shift=sh)
    kb = (math.pi / (2.0 * cx.L_box)) * np.array(t, dtype=np.float64)
    nilp_err = 0.0
    if s_idx == 0 and t == (1, 1, 1):
        d0, d1, d2, _, _, _, _, _ = cx.build_raw_cochain_matrices(kb)
        nilp_err = max(float(np.max(np.abs(d1 @ d0))), float(np.max(np.abs(d2 @ d1))))
        assert nilp_err < 1e-13
    res = eval_single_twist_6geom(cx, kb, m_ref=0.60, dq=1e-3, dw=1e-3, do_ward=True)
    return {
        "s_idx": s_idx, "shift": sh, "t": t, "wt": wt,
        "L_box": cx.L_box, "L_eff": 2.0 * cx.L_box, "N0": cx.N0, "N3": cx.N3,
        "geom_vals": res["geom_vals"], "yuk": res["yuk"], "ward": res["ward"],
        "nilp_err": nilp_err, "elapsed_s": time.perf_counter() - t0,
    }


def eval_cubic7_mp2() -> dict[str, Any]:
    """Matched ``Cubic 7^3`` Whitney reference on the shifted MP-2 mesh."""
    t0 = time.perf_counter()
    cx = PeriodicBlochCubic(7, whitney=True)
    geoms = [g[0] for g in get_six_qed_geometries()]
    geom_acc = {lbl: 0.0 for lbl in geoms}
    yuk_acc = 0.0
    ward_acc = 0.0
    for t, wt in MP2_TWISTS:
        kb = (math.pi / (2.0 * cx.L_box)) * np.array(t, dtype=np.float64)
        res = eval_single_twist_6geom(cx, kb, m_ref=0.60, dq=1e-3, dw=1e-3, do_ward=True)
        wf = wt / 8.0
        for lbl in geoms:
            geom_acc[lbl] += wf * res["geom_vals"][lbl]
        yuk_acc += wf * res["yuk"]
        ward_acc += wf * res["ward"]
    return {
        "L_box": cx.L_box, "L_eff": 2.0 * cx.L_box, "N0": cx.N0, "N3": cx.N3,
        "geom_vals": geom_acc, "yuk": yuk_acc, "ward": ward_acc,
        "elapsed_s": time.perf_counter() - t0,
    }


def run_d1a_fullbz_phason_and_akn32(
    out_csv: Path | None = None,
    max_workers_21: int = 8,
    max_workers_32: int = 4,
) -> dict[str, Any]:
    """Run full 27-pt MP-3 8-shift ``AKN 2/1`` + 2-shift ``AKN 3/2`` + ``Cubic 7^3`` MP-2."""
    geoms = [g[0] for g in get_six_qed_geometries()]
    res_21: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers_21) as ex:
        futs = [ex.submit(_worker_akn21_shift, (i, sh)) for i, sh in enumerate(SHIFTS_8)]
        for fut in as_completed(futs):
            res_21.append(fut.result())
    res_21.sort(key=lambda d: d["idx"])

    rows: list[dict[str, Any]] = []
    q_isos, yuks, b110s, g_mat = [], [], [], []
    for r in res_21:
        gv = r["geom_vals"]
        q_iso = float(np.mean([gv[g] for g in geoms]))
        b110 = abs(gv["q110_E1m10"] - gv["q110_E001"])
        q_isos.append(q_iso)
        yuks.append(r["yuk"])
        b110s.append(b110)
        g_mat.append([gv[g] for g in geoms])
        rows.append({
            "exp": "D1A_full_MP3_akn21", "lattice": "AKN_2/1", "shift_id": f"sh{r['idx']}",
            "L_eff": r["L_eff"], "bz_pts": 27, "dc2_q001": gv["q001_E100"],
            "dc2_q110_z": gv["q110_E001"], "dc2_q110_xy": gv["q110_E1m10"],
            "dc2_q111": gv["q111_E1m10"], "dc2_qico_1": gv["qico_E1"], "dc2_qico_2": gv["qico_E2"],
            "dc2_qed_iso": q_iso, "dc2_yuk": r["yuk"], "kappa_tr": 0.5 * E2_QED * abs(q_iso),
            "biref_110": b110, "ward_m2": r["ward_mp3"], "aux_val": float(r["deg_z12"]),
            "notes": f"sh={r['shift']}",
        })

    q_arr = np.asarray(q_isos)
    y_arr = np.asarray(yuks)
    g_mean = np.mean(np.asarray(g_mat), axis=0)
    b110_avg = abs(float(g_mean[2] - g_mean[1]))
    cancel_q = abs(float(np.mean(q_arr))) / float(np.mean(np.abs(q_arr)))
    cancel_y = abs(float(np.mean(y_arr))) / float(np.mean(np.abs(y_arr)))
    rows.append({
        "exp": "D1A_full_MP3_summary", "lattice": "AKN_2/1", "shift_id": "avg_8shifts",
        "L_eff": res_21[0]["L_eff"], "bz_pts": 27, "dc2_q001": float(g_mean[0]),
        "dc2_q110_z": float(g_mean[1]), "dc2_q110_xy": float(g_mean[2]),
        "dc2_q111": float(g_mean[3]), "dc2_qico_1": float(g_mean[4]), "dc2_qico_2": float(g_mean[5]),
        "dc2_qed_iso": float(np.mean(q_arr)), "dc2_yuk": float(np.mean(y_arr)),
        "kappa_tr": 0.5 * E2_QED * abs(float(np.mean(q_arr))),
        "biref_110": b110_avg, "ward_m2": float(np.mean([r["ward_mp3"] for r in res_21])),
        "aux_val": cancel_q,
        "notes": (
            f"std_QED={float(np.std(q_arr)):.3e}, std_Yuk={float(np.std(y_arr)):.3e}, "
            f"cancel_QED={cancel_q:.4f}, cancel_Yuk={cancel_y:.4f}, "
            f"mean_b110={float(np.mean(b110s)):.3e} -> avg_b110={b110_avg:.3e}"
        ),
    })

    shifts_32 = (SHIFTS_8[0], SHIFTS_8[7])
    tasks_32 = [(si, sh, t, wt) for si, sh in enumerate(shifts_32) for (t, wt) in MP2_TWISTS]
    tw_out: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers_32) as ex:
        futs = [ex.submit(_worker_akn32_twist, tk) for tk in tasks_32]
        for fut in as_completed(futs):
            tw_out.append(fut.result())

    for si, sh in enumerate(shifts_32):
        grp = [r for r in tw_out if r["s_idx"] == si]
        gv = {g: float(sum((r["wt"] / 8.0) * r["geom_vals"][g] for r in grp)) for g in geoms}
        yuk = float(sum((r["wt"] / 8.0) * r["yuk"] for r in grp))
        ward = float(sum((r["wt"] / 8.0) * r["ward"] for r in grp))
        q_iso = float(np.mean([gv[g] for g in geoms]))
        rows.append({
            "exp": "D1A_32_MP2_akn32", "lattice": "AKN_3/2", "shift_id": f"sh{0 if si == 0 else 7}",
            "L_eff": grp[0]["L_eff"], "bz_pts": 8, "dc2_q001": gv["q001_E100"],
            "dc2_q110_z": gv["q110_E001"], "dc2_q110_xy": gv["q110_E1m10"],
            "dc2_q111": gv["q111_E1m10"], "dc2_qico_1": gv["qico_E1"], "dc2_qico_2": gv["qico_E2"],
            "dc2_qed_iso": q_iso, "dc2_yuk": yuk, "kappa_tr": 0.5 * E2_QED * abs(q_iso),
            "biref_110": abs(gv["q110_E1m10"] - gv["q110_E001"]), "ward_m2": ward,
            "aux_val": grp[0]["L_box"], "notes": f"sh={sh}, N3=576, shifted_MP2",
        })

    c7 = eval_cubic7_mp2()
    gv7 = c7["geom_vals"]
    q_iso7 = float(np.mean([gv7[g] for g in geoms]))
    rows.append({
        "exp": "D1A_32_MP2_cubic7", "lattice": "Cubic_7^3_Whitney", "shift_id": "periodic",
        "L_eff": c7["L_eff"], "bz_pts": 8, "dc2_q001": gv7["q001_E100"],
        "dc2_q110_z": gv7["q110_E001"], "dc2_q110_xy": gv7["q110_E1m10"],
        "dc2_q111": gv7["q111_E1m10"], "dc2_qico_1": gv7["qico_E1"], "dc2_qico_2": gv7["qico_E2"],
        "dc2_qed_iso": q_iso7, "dc2_yuk": c7["yuk"], "kappa_tr": 0.5 * E2_QED * abs(q_iso7),
        "biref_110": abs(gv7["q110_E1m10"] - gv7["q110_E001"]), "ward_m2": c7["ward"],
        "aux_val": c7["L_box"], "notes": f"N3=343, shifted_MP2, elapsed={c7['elapsed_s']:.1f}s",
    })

    df = pd.DataFrame(rows)
    if out_csv is not None:
        df.to_csv(out_csv, index=False)
    return {"df": df, "cancel_q": cancel_q, "cancel_y": cancel_y}


# ---------------------------------------------------------------------------
# D4A: 3+1D Poisson Causal Set vs. Fixed-Foliation AKN Boost Audit
# ---------------------------------------------------------------------------
def sample_boosted_poisson_diamond(
    rng: np.random.Generator,
    rho: float,
    eta: float,
    t_dia: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-boundary-bias 3+1D Poisson sprinkling in boosted diamond ``|t'|+|r'|<=t_dia``."""
    v_slab = 2.0 * math.pi * (t_dia ** 4)
    n_exp = int(rng.poisson(rho * v_slab))
    e_p = math.exp(eta)
    e_m = math.exp(-eta)
    u = rng.uniform(-t_dia * e_m, t_dia * e_m, size=n_exp)
    v = rng.uniform(-t_dia * e_p, t_dia * e_p, size=n_exp)
    rr = t_dia * np.sqrt(rng.uniform(0.0, 1.0, size=n_exp))
    ph = rng.uniform(0.0, 2.0 * math.pi, size=n_exp)
    y = rr * np.cos(ph)
    z = rr * np.sin(ph)
    up = e_p * u
    vp = e_m * v
    tp = 0.5 * (up + vp)
    xp = 0.5 * (up - vp)
    keep = (np.abs(tp) + np.sqrt(xp * xp + y * y + z * z)) <= t_dia
    return tp[keep], np.column_stack([xp[keep], y[keep], z[keep]])


def build_boosted_akn3d_diamond(
    akn_pos_unit: np.ndarray,
    l_cell_unit: float,
    rho: float,
    eta: float,
    t_dia: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-foliation 3+1D AKN product lattice (``AKN_3D x dt_grid``) boosted by ``eta``."""
    rho_unit = len(akn_pos_unit) / (l_cell_unit ** 3)
    s = (rho_unit / rho) ** 0.25
    l_sp = l_cell_unit * s
    dt_sl = s
    x_max = t_dia * math.cosh(eta) + l_sp
    t_max = t_dia * math.cosh(eta) + dt_sl
    ix_lim = int(math.ceil(x_max / l_sp))
    iyz_lim = int(math.ceil((t_dia + l_sp) / l_sp))

    pts3_list = []
    base = akn_pos_unit * s
    for ix in range(-ix_lim, ix_lim + 1):
        ox = ix * l_sp
        for iy in range(-iyz_lim, iyz_lim + 1):
            oy = iy * l_sp
            for iz in range(-iyz_lim, iyz_lim + 1):
                oz = iz * l_sp
                p = base + np.array([ox, oy, oz])
                m = (np.abs(p[:, 1]) <= t_dia + 1e-6) & (np.abs(p[:, 2]) <= t_dia + 1e-6) & (np.abs(p[:, 0]) <= x_max)
                if np.any(m):
                    pts3_list.append(p[m])
    pts3 = np.vstack(pts3_list)
    pts3 = pts3[(pts3[:, 1] ** 2 + pts3[:, 2] ** 2) <= t_dia ** 2]

    it_lim = int(math.ceil(t_max / dt_sl))
    tp_list, xyz_list = [], []
    ch, sh = math.cosh(eta), math.sinh(eta)
    for it in range(-it_lim, it_lim + 1):
        t0 = it * dt_sl
        tp = ch * t0 - sh * pts3[:, 0]
        xp = -sh * t0 + ch * pts3[:, 0]
        keep = (np.abs(tp) + np.sqrt(xp * xp + pts3[:, 1] ** 2 + pts3[:, 2] ** 2)) <= t_dia
        if np.any(keep):
            tp_list.append(tp[keep])
            xyz_list.append(np.column_stack([xp[keep], pts3[keep, 1], pts3[keep, 2]]))
    return np.concatenate(tp_list), np.vstack(xyz_list)


def eval_links_and_bd4(
    t: np.ndarray,
    xyz: np.ndarray,
    rho: float,
    eps: float = 0.04,
) -> dict[str, float]:
    """Shortest-proper-time link anisotropy and smeared 3+1D Benincasa-Dowker d'Alembertian."""
    ord_t = np.argsort(t)
    t = t[ord_t]
    xyz = xyz[ord_t]
    ell = rho ** (-0.25)

    r_xyz = np.linalg.norm(xyz, axis=1)
    idx_link = np.where((np.abs(t) + r_xyz) <= 0.45)[0]
    if len(idx_link) > 260:
        idx_link = idx_link[:: max(1, len(idx_link) // 260)][:260]
    vx_l, vy_l, vz_l = [], [], []
    for i in idx_link:
        dt_v = t[i + 1 :] - t[i]
        d_v = xyz[i + 1 :] - xyz[i][None, :]
        dx2 = np.sum(d_v * d_v, axis=1)
        fut = (dt_v > 1e-12) & (dt_v * dt_v > dx2)
        if not np.any(fut):
            continue
        j = int(np.argmin(dt_v[fut] ** 2 - dx2[fut]))
        dtj = float(dt_v[fut][j])
        vx_l.append(abs(float(d_v[fut][j, 0])) / dtj)
        vy_l.append(abs(float(d_v[fut][j, 1])) / dtj)
        vz_l.append(abs(float(d_v[fut][j, 2])) / dtj)
    mvx = float(np.mean(vx_l))
    mvy = float(np.mean(vy_l))
    mvz = float(np.mean(vz_l))
    a_link = mvx / max(1e-12, 0.5 * (mvy + mvz)) - 1.0

    dt_mat = t[None, :] - t[:, None]
    r2 = np.sum(xyz * xyz, axis=1)
    dx2_mat = r2[:, None] + r2[None, :] - 2.0 * (xyz @ xyz.T)
    C = (dt_mat > 0.0) & (dt_mat * dt_mat > dx2_mat)
    del dt_mat, dx2_mat
    eval_idx = np.where((t >= 0.35) & (t <= 0.72) & (r_xyz <= 0.25))[0]
    if len(eval_idx) == 0:
        eval_idx = np.where((t >= 0.20) & (r_xyz <= 0.35))[0][:40]
    Cf = C.astype(np.float32)
    Nmat = Cf @ Cf[:, eval_idx]
    pref = (4.0 / math.sqrt(6.0)) * math.sqrt(eps) / (ell * ell)
    q = 1.0 - eps
    r_e = eps / q
    bt2, bx2, by2, bm2 = [], [], [], []
    phi = np.exp(1j * t)

    for k, xi in enumerate(eval_idx):
        past = C[:, xi]
        if not np.any(past):
            continue
        n = Nmat[past, k].astype(np.float64)
        f4 = (q ** n) * (
            1.0 - 9.0 * r_e * n + 8.0 * (r_e ** 2) * n * (n - 1.0)
            - (4.0 / 3.0) * (r_e ** 3) * n * (n - 1.0) * (n - 2.0)
        )
        w = pref * eps * f4
        b1 = -pref + float(np.sum(w))
        bt2.append(-pref * (t[xi] ** 2) + float(np.dot(w, t[past] ** 2)) - (t[xi] ** 2) * b1)
        bx2.append(-pref * (xyz[xi, 0] ** 2) + float(np.dot(w, xyz[past, 0] ** 2)) - (xyz[xi, 0] ** 2) * b1)
        by2.append(-pref * (xyz[xi, 1] ** 2) + float(np.dot(w, xyz[past, 1] ** 2)) - (xyz[xi, 1] ** 2) * b1)
        bp = -pref * phi[xi] + complex(np.dot(w, phi[past])) - phi[xi] * b1
        bm2.append(float(np.real(np.conj(phi[xi]) * bp)))

    m_bt2 = float(np.mean(bt2))
    m_bx2 = float(np.mean(bx2))
    m_by2 = float(np.mean(by2))
    return {
        "N": float(len(t)), "mvx": mvx, "mvy": mvy, "mvz": mvz, "a_link": a_link,
        "bt2": m_bt2, "bx2": m_bx2, "by2": m_by2,
        "cx2": m_bx2 / max(1e-12, abs(m_bt2)),
        "cy2": m_by2 / max(1e-12, abs(m_bt2)),
        "m2_wave": float(np.mean(bm2)),
    }


def akn_fixed_foliation_dispersion_drift(etas: tuple[float, ...], m_val: float = 1.0) -> dict[float, float]:
    """Exact fixed-foliation 3+1D ``AKN 2/1`` Whitney scalar dispersion ``k_mu k^mu(eta)``."""
    cx = PeriodicBlochWhitneyAKN(1, 2)
    a_eff = cx.L_box / (cx.N0 ** (1.0 / 3.0))
    out: dict[float, float] = {}
    for eta in etas:
        om = m_val * math.cosh(eta)
        kx = m_val * math.sinh(eta)
        _, _, _, td0, _, _, _, _ = cx.build_raw_cochain_matrices(np.array([kx, 0.0, 0.0], dtype=np.float64))
        L0 = td0.conj().T @ td0
        L0 = 0.5 * (L0 + L0.conj().T)
        lam_k = float(max(0.0, np.sort(eigh(L0, eigvals_only=True))[0]))
        om_lat_sq = (2.0 / a_eff * math.sin(0.5 * om * a_eff)) ** 2
        out[float(eta)] = om_lat_sq - lam_k
    return out


def run_d4a_3p1d_boosts(
    n_seeds: int = 6,
    etas: tuple[float, ...] = (0.0, 0.4, 0.8, 1.2, 1.5),
    seed_base: int = 4000,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run ``D4A`` 3+1D Poisson causal set vs. fixed-foliation 3+1D AKN across boosts."""
    t_dia = 1.0
    v4 = (2.0 * math.pi / 3.0) * (t_dia ** 4)
    rho = 4500.0 / v4

    cx_akn = PeriodicBlochWhitneyAKN(1, 2)
    akn_pos = cx_akn.pos0
    akn_L = cx_akn.L_box
    disp_akn = akn_fixed_foliation_dispersion_drift(etas, m_val=1.0)

    rows: list[dict[str, Any]] = []
    pois_stats = []
    akn_stats = []
    for eta in etas:
        p_runs = []
        for sd in range(n_seeds):
            rng = np.random.default_rng(seed_base + int(round(eta * 100)) * 20 + sd)
            tp, xyzp = sample_boosted_poisson_diamond(rng, rho=rho, eta=eta, t_dia=t_dia)
            p_runs.append(eval_links_and_bd4(tp, xyzp, rho=rho, eps=0.05))
        pm = {k: float(np.mean([r[k] for r in p_runs])) for k in p_runs[0]}
        p_se_alink = float(np.std([r["a_link"] for r in p_runs]) / math.sqrt(n_seeds))
        p_se_cx2 = float(np.std([r["cx2"] for r in p_runs]) / math.sqrt(n_seeds))

        ta, xyza = build_boosted_akn3d_diamond(akn_pos, akn_L, rho=rho, eta=eta, t_dia=t_dia)
        am = eval_links_and_bd4(ta, xyza, rho=rho, eps=0.05)

        pois_stats.append((eta, pm, p_se_alink, p_se_cx2))
        akn_stats.append((eta, am, disp_akn[eta]))
        rows.append({
            "exp": "D4A_3p1d_poisson_cs", "eta": float(eta), "N_events": pm["N"],
            "mvx": pm["mvx"], "mvy": pm["mvy"], "a_link": pm["a_link"], "a_link_se": p_se_alink,
            "bt2": pm["bt2"], "bx2": pm["bx2"], "cx2_eff": pm["cx2"], "cy2_eff": pm["cy2"],
            "cx2_se": p_se_cx2, "m2_eff": pm["m2_wave"], "disp_akn_m2": 1.0,
            "notes": f"seeds={n_seeds}, rho={rho:.1f}, eps=0.05",
        })
        rows.append({
            "exp": "D4A_3p1d_akn_fixed", "eta": float(eta), "N_events": am["N"],
            "mvx": am["mvx"], "mvy": am["mvy"], "a_link": am["a_link"], "a_link_se": 0.0,
            "bt2": am["bt2"], "bx2": am["bx2"], "cx2_eff": am["cx2"], "cy2_eff": am["cy2"],
            "cx2_se": 0.0, "m2_eff": am["m2_wave"], "disp_akn_m2": disp_akn[eta],
            "notes": f"AKN_2/1 x dt_grid, tanh(eta)={math.tanh(eta):.3f}, disp_m2={disp_akn[eta]:.4f}",
        })
    return {"pois": pois_stats, "akn": akn_stats, "disp_akn": disp_akn}, rows


__all__ = [
    "MP2_TWISTS",
    "SHIFTS_8",
    "_worker_akn21_shift",
    "_worker_akn32_twist",
    "akn_fixed_foliation_dispersion_drift",
    "build_boosted_akn3d_diamond",
    "eval_cubic7_mp2",
    "eval_links_and_bd4",
    "eval_single_twist_6geom",
    "run_d1a_fullbz_phason_and_akn32",
    "run_d4a_3p1d_boosts",
    "run_exp_d1a_phason_averaging",
    "run_exp_d1b_fluctuating_bandwidth_wave",
    "run_exp_d2_foliation_and_causal_set",
    "run_exp_d3_ir_rg_flow",
    "sample_boosted_poisson_diamond",
]
