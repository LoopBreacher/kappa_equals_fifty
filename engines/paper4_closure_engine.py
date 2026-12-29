r"""Pre-promotion closure probes EC1 (Dirac-sea audit) and EC2 (undriven free-wave photofission).

Reuses ``engines.akn_peierls_ehrenfest_core``,
``engines.resonant_photofission_engine``, and ``engines.self_assembly_engine``
strictly read-only.

Strict constraints:
- Zero FFT libraries or FFT calls (AST-audited by ``test_paper4_closure.py``).
- Exact Zolotarev rational sign-function projector ``sign(H_tilde) = H_tilde (H_tilde^2)^{-1/2}``
  evaluated via M-inner-product Frommer (2003) multishift CG across the full spectrum.
- Exact cell-anchored Peierls U(1) Maxwell-Ehrenfest evolution (``gmres_rtol = 1e-14``).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.sparse import bmat, block_diag, csc_matrix, diags
from scipy.sparse.linalg import eigsh, gmres, splu

_REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "engines").is_dir() and (p / "core").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.akn_peierls_ehrenfest_core import _hht_inv_sqrt_poles  # noqa: E402
from engines.resonant_photofission_engine import (  # noqa: E402
    PeriodicAKNPhotofissionEngine,
)
from engines.self_assembly_engine import (  # noqa: E402
    PeriodicAKNSelfAssemblyEngine,
    _compute_late_stats,
)


def compute_sea_leakage(
    eng: Any,
    ops: tuple,
    pt_cols: np.ndarray,
    e_lo: float = 0.08,
    e_hi: float = 11.0,
    n_poles: int = 20,
    tol: float = 1e-13,
    maxiter: int = 2500,
) -> dict[str, Any]:
    r"""Exact positive/negative-band spectral projector via Zolotarev sign function.

    Computes ``sign(H_tilde) = H_tilde (H_tilde^2)^{-1/2}`` in physical ``M_a``
    coordinates using Frommer (2003) multishift CG in the ``M_a`` inner product
    ``<x, y>_M = x^dag M_a y``, requiring zero dense eigendecompositions and zero
    indefinite complex sparse LU factorizations.
    """
    sigmas, weights = _hht_inv_sqrt_poles(float(e_lo) ** 2, float(e_hi) ** 2, n_poles=int(n_poles))
    order = np.argsort(sigmas)
    sigmas = sigmas[order]
    weights = weights[order]

    xs_chk = np.geomspace(float(e_lo), float(e_hi), 400)
    approx = xs_chk * np.sum(weights[:, None] / (xs_chk[None, :] ** 2 + sigmas[:, None]), axis=0)
    scalar_err = float(np.max(np.abs(approx - 1.0)))

    b = eng.base
    rad = eng.rad
    n0, n1, n2 = int(eng.N0), int(eng.N1), int(eng.N2)
    m_a, h_ma = eng._assemble_cn_mats(ops)
    m1_a, m2_a = ops[3], ops[4]
    is_zero = bool(ops[-1])

    inv_s0 = b._inv_s0
    inv_s3 = b._inv_s3
    if is_zero:
        lu1, lu2 = b._lu_M1, b._lu_M2

        def _inv_m(v: np.ndarray) -> np.ndarray:
            p1 = v[n0 : n0 + n1]
            p2 = v[n0 + n1 : n0 + n1 + n2]
            return np.concatenate(
                [
                    inv_s0 * v[:n0],
                    lu1.solve(p1.real) + 1j * lu1.solve(p1.imag),
                    lu2.solve(p2.real) + 1j * lu2.solve(p2.imag),
                    inv_s3 * v[n0 + n1 + n2 :],
                ]
            )
    else:
        lu1 = splu(m1_a.tocsc(), permc_spec="COLAMD")
        lu2 = splu(m2_a.tocsc(), permc_spec="COLAMD")

        def _inv_m(v: np.ndarray) -> np.ndarray:
            return np.concatenate(
                [
                    inv_s0 * v[:n0],
                    lu1.solve(v[n0 : n0 + n1]),
                    lu2.solve(v[n0 + n1 : n0 + n1 + n2]),
                    inv_s3 * v[n0 + n1 + n2 :],
                ]
            )

    cols = np.asarray(pt_cols, dtype=np.complex128)
    if cols.ndim == 1:
        cols = cols[:, None]
    nf = cols.shape[1]
    n_tot = cols.shape[0]
    n_sh = len(sigmas)
    sig0 = float(sigmas[0])
    d_sig = sigmas - sig0

    def _ekd_tilde(v: np.ndarray) -> float:
        u_v = rad._apply_S(ops, v)
        return float(np.real(np.vdot(u_v, rad._apply_HM(ops, u_v))))

    p_minus_list: list[float] = []
    p_plus_list: list[float] = []
    sum_err_max = 0.0
    orth_pm_max = 0.0
    e_tot_sum = 0.0
    e_pos_sum = 0.0
    e_neg_sum = 0.0
    max_iters_used = 0

    for k in range(nf):
        pt = cols[:, k]
        u = rad._apply_S(ops, pt)
        b_v = _inv_m(h_ma @ u)
        r = b_v.copy()
        mr = m_a @ r
        rz = float(np.real(np.vdot(r, mr)))
        b_norm = math.sqrt(max(rz, 1e-30))

        p = r.copy()
        x_s = np.zeros((n_sh, n_tot), dtype=np.complex128)
        p_s = np.broadcast_to(r[None, :], (n_sh, n_tot)).copy()
        z_prev = np.ones(n_sh, dtype=np.float64)
        z_cur = np.ones(n_sh, dtype=np.float64)
        alpha_prev = 1.0
        beta_prev = 0.0
        active = np.ones(n_sh, dtype=bool)
        it_done = 0

        if b_norm > 1e-30:
            for it in range(1, maxiter + 1):
                it_done = it
                kp = _inv_m(h_ma @ p)
                hkp = h_ma @ kp
                map_v = hkp + sig0 * (m_a @ p)
                p_map = float(np.real(np.vdot(p, map_v)))
                if p_map <= 0.0:
                    break
                alpha = rz / p_map
                ap = _inv_m(hkp) + sig0 * p
                r_new = r - alpha * ap
                mr_new = mr - alpha * map_v
                rz_new = float(np.real(np.vdot(r_new, mr_new)))
                if rz_new <= 0.0:
                    act = active
                    if np.any(act):
                        sa = d_sig[act]
                        zp = z_prev[act]
                        zc = z_cur[act]
                        denom = zp * alpha_prev * (1.0 + alpha * sa) + alpha * beta_prev * (zp - zc)
                        zn = (zc * zp * alpha_prev) / denom
                        x_s[act] += (alpha * (zn / zc))[:, None] * p_s[act]
                    break
                beta = rz_new / rz
                r_norm = math.sqrt(rz_new)

                act = active
                if np.any(act):
                    sa = d_sig[act]
                    zp = z_prev[act]
                    zc = z_cur[act]
                    denom = zp * alpha_prev * (1.0 + alpha * sa) + alpha * beta_prev * (zp - zc)
                    zn = (zc * zp * alpha_prev) / denom
                    x_s[act] += (alpha * (zn / zc))[:, None] * p_s[act]
                    p_s[act] = (
                        zn[:, None] * r_new[None, :]
                        + (beta * (zn / zc) ** 2)[:, None] * p_s[act]
                    )
                    z_prev[act] = zc
                    z_cur[act] = zn
                    active[act] = (r_norm * np.abs(zn)) > (tol * b_norm)

                if not np.any(active):
                    break
                p = r_new + beta * p
                r = r_new
                mr = mr_new
                rz = rz_new
                alpha_prev = alpha
                beta_prev = beta

        max_iters_used = max(max_iters_used, it_done)
        s_pt = rad._apply_M_sqrt(ops, weights @ x_s)
        pi_p = 0.5 * (pt + s_pt)
        pi_m = 0.5 * (pt - s_pt)

        pt_n2 = float(np.real(np.vdot(pt, pt)))
        pp = float(np.real(np.vdot(pi_p, pi_p)))
        pm_proj = float(np.real(np.vdot(pi_m, pi_m)))
        pm_sign = 0.5 * (pt_n2 - float(np.real(np.vdot(pt, s_pt))))
        sum_err_max = max(sum_err_max, abs(pp + pm_proj - pt_n2), abs(pm_proj - pm_sign))
        orth_pm_max = max(orth_pm_max, float(abs(np.vdot(pi_p, pi_m))))

        p_plus_list.append(pp)
        p_minus_list.append(pm_proj)
        e_tot_sum += _ekd_tilde(pt)
        e_pos_sum += _ekd_tilde(pi_p)
        e_neg_sum += _ekd_tilde(pi_m)

    e_split_err = abs(e_pos_sum + e_neg_sum - e_tot_sum)
    return {
        "P_minus_mean": float(np.mean(p_minus_list)),
        "P_minus_max": float(np.max(p_minus_list)),
        "P_plus_mean": float(np.mean(p_plus_list)),
        "sum_err": float(sum_err_max),
        "orth_pm_max": float(orth_pm_max),
        "E_kd_tot": float(e_tot_sum),
        "E_kd_pos": float(e_pos_sum),
        "E_kd_neg": float(e_neg_sum),
        "E_split_err": float(e_split_err),
        "scalar_err": float(scalar_err),
        "max_iters": int(max_iters_used),
        "per_fermion_P_minus": p_minus_list,
    }


def run_ec1_projector_audit(sa_eng: PeriodicAKNSelfAssemblyEngine) -> dict[str, float]:
    """Verify exact Zolotarev sign-function projector accuracy (<1e-12) at A=0 and A!=0."""
    sa_eng.base.M_bulk = 1.6
    sa_eng.base.r_core = 1.00
    gas = sa_eng.sample_disordered_gas(6, [1.0] * 6, seed=11, d_min_init=2.85, T_kin_target=0.045)
    mc, _ = sa_eng.base.mass_and_grad(gas["centers"], radii=[1.0] * 6)
    _, vecs_1s = sa_eng.solve_1s_modes(mc, 1)
    h_r = sa_eng.base.build_H_real(mc)
    _, vc_neg = eigsh(h_r, k=1, M=sa_eng.base.M_flat, sigma=-1.0, which="LM")

    pt_pos = sa_eng.rad.to_tilde_zero(vecs_1s[:, 0], mc)
    pt_neg = sa_eng.rad.to_tilde_zero(vc_neg[:, 0], mc)
    pt_mix = math.sqrt(0.7) * pt_pos + math.sqrt(0.3) * pt_neg
    pt_mix /= float(np.linalg.norm(pt_mix))

    ops0 = sa_eng.rad.build_ops(np.zeros(sa_eng.N1, dtype=np.float64), 0.0, mc)
    res0 = compute_sea_leakage(sa_eng, ops0, np.column_stack([pt_pos, pt_neg, pt_mix]))
    pm0 = res0["per_fermion_P_minus"]

    rng = np.random.default_rng(12345)
    a_rand = 0.25 * rng.standard_normal(sa_eng.N1)
    ops_a = sa_eng.rad.build_ops(a_rand, 1.5, mc)
    res_a = compute_sea_leakage(sa_eng, ops_a, pt_pos[:, None])

    pos_err = abs(pm0[0])
    neg_err = abs(pm0[1] - 1.0)
    mix_err = abs(pm0[2] - 0.30)

    assert res0["scalar_err"] < 1e-12, f"Zolotarev scalar err={res0['scalar_err']:.3e}"
    assert pos_err < 1e-12, f"A=0 pos state P_-={pm0[0]:.3e}"
    assert neg_err < 1e-12, f"A=0 neg state P_-={pm0[1]:.15f}"
    assert mix_err < 1e-12, f"A=0 mix state P_-={pm0[2]:.15f}"
    assert res0["sum_err"] < 1e-12, f"A=0 sum_err={res0['sum_err']:.3e}"
    assert res_a["sum_err"] < 1e-12, f"A!=0 sum_err={res_a['sum_err']:.3e}"
    assert res_a["orth_pm_max"] < 1e-12, f"A!=0 orth_pm={res_a['orth_pm_max']:.3e}"
    assert res_a["E_split_err"] < 1e-12, f"A!=0 E_split_err={res_a['E_split_err']:.3e}"

    return {
        "scalar_err": res0["scalar_err"],
        "a0_pos_P_minus": pos_err,
        "a0_neg_err": neg_err,
        "a0_mix_err": mix_err,
        "a0_sum_err": res0["sum_err"],
        "a0_E_split_err": res0["E_split_err"],
        "a_nonzero_sum_err": res_a["sum_err"],
        "a_nonzero_orth_pm": res_a["orth_pm_max"],
        "a_nonzero_E_split_err": res_a["E_split_err"],
    }


def solve_1s_modes_mbulk(
    sa_eng: PeriodicAKNSelfAssemblyEngine,
    m_c: np.ndarray,
    n_f: int,
    M_bulk: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive 1s mode finder supporting both M_bulk=1.6 (exact delegation) and M_bulk=2.4."""
    if float(M_bulk) <= 1.8:
        return sa_eng.solve_1s_modes(m_c, n_f)

    sa_eng.base.M_bulk = float(M_bulk)
    cands: list[tuple[float, np.ndarray, float]] = []
    f0_min = 0.35
    e_min = 0.10
    e_max_primary = 1.62
    e_max_fallback = 1.95

    def _merge(ev: np.ndarray, vec: np.ndarray, e_cap: float) -> None:
        for i in range(len(ev)):
            e = float(ev[i])
            if e <= e_min or e >= e_cap:
                continue
            vi = vec[:, i].copy()
            f0 = float(sa_eng.base.form_fractions(vi)[0])
            if f0 <= f0_min:
                continue
            w = vi.copy()
            for prev_e, prev_v, _prev_f0 in cands:
                if abs(e - prev_e) < 1e-3:
                    w -= float(np.dot(prev_v, sa_eng.base.M_flat @ w)) * prev_v
            nrm = math.sqrt(max(float(np.dot(w, sa_eng.base.M_flat @ w)), 0.0))
            if nrm > 0.5:
                wu = w / nrm
                f0_u = float(sa_eng.base.form_fractions(wu)[0])
                if f0_u > f0_min:
                    if not any(abs(e - pe) < 1e-5 for pe, _, _ in cands):
                        cands.append((e, wu, f0_u))

    ev1, v1, _ = sa_eng.base.solve_positive_modes(m_c, sigma=0.85, k_eig=24, tol=1e-11)
    _merge(ev1, v1, e_max_primary)
    ev2, v2, _ = sa_eng.base.solve_positive_modes(m_c, sigma=1.38, k_eig=24, tol=1e-11)
    _merge(ev2, v2, e_max_primary)

    if len(cands) < n_f:
        ev3, v3, _ = sa_eng.base.solve_positive_modes(m_c, sigma=1.15, k_eig=28, tol=1e-11)
        _merge(ev3, v3, e_max_fallback)
        _merge(ev1, v1, e_max_fallback)
        _merge(ev2, v2, e_max_fallback)

    cands.sort(key=lambda z: z[0])
    assert len(cands) >= n_f, f"M_bulk={M_bulk}: found only {len(cands)} 1s modes (need {n_f})."
    chosen = cands[:n_f]
    sel_e = np.array([x[0] for x in chosen], dtype=np.float64)
    sel_v = [x[1] for x in chosen]

    needs_gs = False
    for i in range(n_f):
        mi = sa_eng.base.M_flat @ sel_v[i]
        for j in range(i + 1, n_f):
            if abs(float(np.dot(mi, sel_v[j]))) > 1e-10:
                needs_gs = True
                break
        if needs_gs:
            break
    if needs_gs:
        sel_v = sa_eng._m_gram_schmidt(sel_v)
    return sel_e, np.column_stack(sel_v)


def compute_static_1s_floors(
    sa_eng: PeriodicAKNSelfAssemblyEngine,
    M_bulk: float,
) -> dict[str, float]:
    """Compute minimum static positive-band 1s electronic energy for K=6 Oct and K=4 Tet."""
    old_mb = sa_eng.base.M_bulk
    old_rc = sa_eng.base.r_core
    sa_eng.base.M_bulk = float(M_bulk)
    L = sa_eng.L_box
    ctr = np.array([0.5 * L, 0.5 * L, 0.5 * L], dtype=np.float64)
    d_grid = (1.95, 2.05, 2.15, 2.25, 2.35)

    oct_min = float("inf")
    oct_d = 0.0
    r6 = 1.00
    sa_eng.base.r_core = r6
    for d in d_grid:
        a = d / math.sqrt(2.0)
        c_oct = ctr + a * np.array(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            dtype=np.float64,
        )
        mc, _ = sa_eng.base.mass_and_grad(c_oct, radii=[r6] * 6)
        eigs, _ = solve_1s_modes_mbulk(sa_eng, mc, 1, M_bulk)
        val = float(eigs[0])
        if val < oct_min:
            oct_min = val
            oct_d = float(d)

    tet_mins = {1: float("inf"), 2: float("inf"), 4: float("inf")}
    tet_ds = {1: 0.0, 2: 0.0, 4: 0.0}
    r4 = 1.05
    sa_eng.base.r_core = r4
    for d in d_grid:
        a = d / math.sqrt(8.0)
        c_tet = ctr + a * np.array(
            [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]],
            dtype=np.float64,
        )
        mc, _ = sa_eng.base.mass_and_grad(c_tet, radii=[r4] * 4)
        eigs, _ = solve_1s_modes_mbulk(sa_eng, mc, 4, M_bulk)
        for nf in (1, 2, 4):
            val = float(np.sum(eigs[:nf]))
            if val < tet_mins[nf]:
                tet_mins[nf] = val
                tet_ds[nf] = float(d)

    sa_eng.base.M_bulk = old_mb
    sa_eng.base.r_core = old_rc
    return {
        "K6_Oct_Nf1_min": oct_min,
        "K6_Oct_Nf1_d": oct_d,
        "K4_Tet_Nf1_min": tet_mins[1],
        "K4_Tet_Nf1_d": tet_ds[1],
        "K4_Tet_Nf2_min": tet_mins[2],
        "K4_Tet_Nf2_d": tet_ds[2],
        "K4_Tet_Nf4_min": tet_mins[4],
        "K4_Tet_Nf4_d": tet_ds[4],
    }


def run_ec1_trajectory(sa_eng: PeriodicAKNSelfAssemblyEngine, job: dict[str, Any]) -> dict[str, Any]:
    """Run one live radiative trajectory (R3C, SA1, or SA2A) with exact Zolotarev sea audits."""
    t0 = time.perf_counter()
    run_id = str(job["run_id"])
    group = str(job["group"])
    is_r3 = bool(job.get("is_r3", False))
    k_cnt = int(job["K"])
    rads = np.asarray(job["radii"], dtype=np.float64).copy()
    nf = int(job["n_f"])
    qf = float(job["q_rad"])
    gam = float(job["gamma_rad"])
    m_bulk = float(job["M_bulk"])
    dt_f = float(job["dt"])
    n_steps = int(job["n_steps"])
    mc_mass = float(job["M_core"])
    sample_every = int(job.get("sample_every", 5))
    t_late = float(job["t_late"])
    ckpt_steps = sorted({0, n_steps, *[int(s) for s in job["ckpt_steps"]]})
    ckpt_set = set(ckpt_steps)

    sa_eng.base.M_bulk = m_bulk
    sa_eng.base.r_core = float(rads[0])

    if is_r3:
        Lp = sa_eng.L_box
        h0 = 3.00
        c = np.array(
            [
                [0.5 * Lp - 1.11, 0.5 * Lp - h0 / 3.0, 0.5 * Lp],
                [0.5 * Lp + 1.11, 0.5 * Lp - h0 / 3.0, 0.5 * Lp],
                [0.5 * Lp, 0.5 * Lp + 2.0 * h0 / 3.0, 0.5 * Lp],
            ],
            dtype=np.float64,
        )
        v_in = 0.20
        v = np.array(
            [[0.0, +v_in / 3.0, 0.0], [0.0, +v_in / 3.0, 0.0], [0.0, -2.0 * v_in / 3.0, 0.0]],
            dtype=np.float64,
        )
        mc0, dm0 = sa_eng.base.mass_and_grad(c)
        ev3, vec3, _ = sa_eng.base.solve_positive_modes(mc0, sigma=1.12, k_eig=16, tol=1e-11)
        eigs0, vecs0, _ = sa_eng.base.select_1s_modes(ev3, vec3, 1)
        vecs0 = vecs0[:, None] if vecs0.ndim == 1 else vecs0
        pt = sa_eng.rad.to_tilde_zero(vecs0[:, 0], mc0)[:, None]
        e_ref = float(eigs0[0])
    else:
        gas = sa_eng.sample_disordered_gas(
            k_cnt,
            rads,
            seed=int(job["seed"]),
            d_min_init=float(job["d_min_init"]),
            T_kin_target=float(job["T_kin_target"]),
            M_core=mc_mass,
        )
        c = gas["centers"].copy()
        v = gas["velocities"].copy()
        mc0, dm0 = sa_eng.base.mass_and_grad(c, radii=rads)
        eigs0, vecs0 = solve_1s_modes_mbulk(sa_eng, mc0, nf, m_bulk)
        pt = np.column_stack([sa_eng.rad.to_tilde_zero(vecs0[:, a], mc0) for a in range(nf)])
        e_ref = float(np.mean(eigs0))

    gram0 = pt.conj().T @ pt
    if float(np.max(np.abs(gram0 - np.eye(nf)))) > 1e-13:
        pt, _ = np.linalg.qr(pt)

    a_vec = np.zeros(sa_eng.N1, dtype=np.float64)
    e_vec = np.zeros(sa_eng.N1, dtype=np.float64)
    b_vec = np.zeros(sa_eng.N2, dtype=np.float64)
    e_rad_sink = 0.0
    damp = math.exp(-0.5 * gam * dt_f) if (qf > 0.0 and gam > 0.0) else 1.0
    sink_fac = 0.5 * (1.0 - damp * damp)

    def _total_rho(pt_cols: np.ndarray) -> np.ndarray:
        rho = np.zeros(sa_eng.N0, dtype=np.float64)
        rho_tot = np.sum(pt_cols.real * pt_cols.real + pt_cols.imag * pt_cols.imag, axis=1)
        np.add.at(rho, sa_eng.rad.base_all, qf * rho_tot)
        return rho

    def _pot_force(c_cur: np.ndarray) -> tuple[float, np.ndarray]:
        if is_r3:
            return sa_eng.base.core_potential_and_force(c_cur, alpha_c=0.0)
        return sa_eng.steric_potential_and_force(c_cur, rads)

    def _mass_grad(c_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if is_r3:
            return sa_eng.base.mass_and_grad(c_cur)
        return sa_eng.base.mass_and_grad(c_cur, radii=rads)

    rho0 = _total_rho(pt)
    ops = sa_eng.rad.build_ops(a_vec, qf, mc0)
    psi_q0: np.ndarray | None = None
    if qf == 0.0:
        psi_q0 = np.column_stack([sa_eng.rad._apply_S(ops, pt[:, a]) for a in range(nf)])
        sc_tot0 = np.zeros(sa_eng.N3, dtype=np.float64)
        e_kd = 0.0
        for a in range(nf):
            pa = psi_q0[:, a]
            sc_tot0 += sa_eng.rad.chirality_A(ops, pa)
            e_kd += float(np.real(np.vdot(pa, sa_eng.rad._apply_HM(ops, pa))))
        f_hf = -np.einsum("c,ckd->kd", sc_tot0, dm0)
        f_hf -= f_hf.mean(axis=0, keepdims=True)
    else:
        f_hf, e_kd = sa_eng._multi_hf_and_ekd(ops, pt, dm0)
    v_core, f_ster = _pot_force(c)
    f_cur = f_hf + f_ster

    e0_ledger = 0.5 * mc_mass * float(np.sum(v * v)) + v_core + e_kd
    e_kd_min = float(e_kd)

    m1_flat = sa_eng.base.M1_flat
    m2_flat = sa_eng.base.M2_flat
    d0_t = sa_eng.rad._d0T
    d1_t = sa_eng.rad._d1T
    d1_op = sa_eng.base.d1
    d2_op = sa_eng.base.d2
    lu_m1 = sa_eng.base._lu_M1
    m_pre = sa_eng.base.M_pre
    eye_nf = np.eye(nf, dtype=np.complex128)

    rows: list[dict[str, float]] = []
    ckpt_rows: list[dict[str, float]] = []
    max_gauss = 0.0
    max_div_b = 0.0
    max_orth = 0.0
    max_led = 0.0
    max_p_minus = 0.0

    def _record(st: int, e_kd_val: float, v_c_val: float, ops_cur: tuple, is_ckpt: bool) -> None:
        nonlocal max_gauss, max_div_b, max_orth, max_led, max_p_minus
        t = float(st * dt_f)
        t_kin = 0.5 * mc_mass * float(np.sum(v * v))
        m1e = m1_flat @ e_vec
        m2b = m2_flat @ b_vec
        e_el = 0.5 * float(np.dot(e_vec, m1e))
        e_mg = 0.5 * float(np.dot(b_vec, m2b))
        e_em = e_el + e_mg
        e_cluster = t_kin + v_c_val + e_kd_val
        e_ledger = e_cluster + e_em + e_rad_sink
        de_led = e_ledger - e0_ledger
        p_rad = gam * float(np.dot(b_vec, m2b)) if (qf > 0.0 and gam > 0.0) else 0.0

        if qf > 0.0:
            gauss_err = float(np.max(np.abs(-(d0_t @ m1e) - (_total_rho(pt) - rho0))))
            div_b = float(np.max(np.abs(d2_op @ b_vec)))
        else:
            gauss_err = 0.0
            div_b = 0.0
        orth_err = float(np.max(np.abs(pt.conj().T @ pt - eye_nf)))

        max_gauss = max(max_gauss, gauss_err)
        max_div_b = max(max_div_b, div_b)
        max_orth = max(max_orth, orth_err)
        max_led = max(max_led, abs(de_led))

        cl = sa_eng.analyze_cluster_frame(c, rads, pt)
        rec = {
            "t": t,
            "T_kin": t_kin,
            "V_core": v_c_val,
            "E_kd": e_kd_val,
            "E_cluster": e_cluster,
            "E_elec": e_el,
            "E_mag": e_mg,
            "E_em": e_em,
            "E_rad_sink": e_rad_sink,
            "P_rad": p_rad,
            "E_ledger": e_ledger,
            "dE_ledger": de_led,
            "gauss_err": gauss_err,
            "div_B_max": div_b,
            "orth_err": orth_err,
            "E_kd_pos": 0.0,
            "E_kd_neg": 0.0,
            "P_minus_mean": 0.0,
            "P_minus_max": 0.0,
            "sea_sum_err": 0.0,
            "sea_E_split_err": 0.0,
        }
        for k, val in cl.items():
            if k != "Q_cores":
                rec[k] = float(val)

        if is_ckpt:
            sea = compute_sea_leakage(sa_eng, ops_cur, pt, e_lo=0.08, e_hi=11.0, n_poles=20)
            rec["E_kd_pos"] = sea["E_kd_pos"]
            rec["E_kd_neg"] = sea["E_kd_neg"]
            rec["P_minus_mean"] = sea["P_minus_mean"]
            rec["P_minus_max"] = sea["P_minus_max"]
            rec["sea_sum_err"] = sea["sum_err"]
            rec["sea_E_split_err"] = sea["E_split_err"]
            max_p_minus = max(max_p_minus, sea["P_minus_max"])
            ckpt_rows.append(dict(rec))

        if (st % sample_every == 0) or (st == n_steps):
            rows.append(rec)

    _record(0, e_kd, v_core, ops, 0 in ckpt_set)

    for st in range(1, n_steps + 1):
        v_h = v + (0.5 * dt_f / mc_mass) * f_cur
        c_m = c + 0.5 * dt_f * v_h
        a_h = a_vec - 0.5 * dt_f * e_vec

        if qf > 0.0:
            if gam > 0.0:
                e_rad_sink += sink_fac * float(np.dot(b_vec, m2_flat @ b_vec))
                b_1 = damp * b_vec
            else:
                b_1 = b_vec
            b_m = b_1 - 0.5 * dt_f * (d1_op @ e_vec)

        mc_m, _ = _mass_grad(c_m)
        ops_m = sa_eng.rad.build_ops(a_h, qf, mc_m)
        m_a, h_ma = sa_eng._assemble_cn_mats(ops_m)
        h_sh = h_ma - e_ref * m_a
        a_cn = m_a + 0.5j * dt_f * h_sh
        b_cn = m_a - 0.5j * dt_f * h_sh

        if qf == 0.0 and psi_q0 is not None:
            psi_next = np.empty_like(psi_q0)
            for a in range(nf):
                pn = psi_q0[:, a]
                sol, info = gmres(
                    a_cn,
                    b_cn @ pn,
                    x0=pn,
                    M=m_pre,
                    rtol=1e-14,
                    atol=0.0,
                    restart=40,
                    maxiter=200,
                )
                assert info == 0, f"[{run_id}] GMRES failed at step {st}, f={a}: info={info}"
                psi_next[:, a] = sol
            psi_q0 = psi_next
            c = c_m + 0.5 * dt_f * v_h
            mc, dm_dc = _mass_grad(c)
            ops = sa_eng.rad.build_ops(a_vec, 0.0, mc)
            sc_tot = np.zeros(sa_eng.N3, dtype=np.float64)
            e_kd = 0.0
            for a in range(nf):
                pa = psi_q0[:, a]
                sc_tot += sa_eng.rad.chirality_A(ops, pa)
                e_kd += float(np.real(np.vdot(pa, sa_eng.rad._apply_HM(ops, pa))))
            f_hf = -np.einsum("c,ckd->kd", sc_tot, dm_dc)
            f_hf -= f_hf.mean(axis=0, keepdims=True)
            v_core, f_ster = _pot_force(c)
            f_cur = f_hf + f_ster
            v = v_h + (0.5 * dt_f / mc_mass) * f_cur
            e_kd_min = min(e_kd_min, float(e_kd))

            is_ck = st in ckpt_set
            if (st % sample_every == 0) or (st == n_steps) or is_ck:
                pt = np.column_stack([sa_eng.rad._apply_M_sqrt(ops, psi_q0[:, a]) for a in range(nf)])
                _record(st, e_kd, v_core, ops, is_ck)
        else:
            pt_new = np.empty_like(pt)
            j_tot = np.zeros(sa_eng.N1, dtype=np.float64)
            for a in range(nf):
                psi_n = sa_eng.rad._apply_S(ops_m, pt[:, a])
                sol, info = gmres(
                    a_cn,
                    b_cn @ psi_n,
                    x0=psi_n,
                    M=m_pre,
                    rtol=1e-14,
                    atol=0.0,
                    restart=40,
                    maxiter=200,
                )
                assert info == 0, f"[{run_id}] GMRES failed at step {st}, f={a}: info={info}"
                pt_new[:, a] = sa_eng.rad._apply_M_sqrt(ops_m, sol)
                j_tot += sa_eng.rad.exact_noether_current(
                    ops_m, a_h, qf, 0.5 * (pt[:, a] + pt_new[:, a])
                )

            e_vec = e_vec + dt_f * lu_m1.solve(d1_t @ (m2_flat @ b_m) - j_tot)
            b_2 = b_m - 0.5 * dt_f * (d1_op @ e_vec)
            if gam > 0.0:
                e_rad_sink += sink_fac * float(np.dot(b_2, m2_flat @ b_2))
                b_vec = damp * b_2
            else:
                b_vec = b_2
            a_vec = a_h - 0.5 * dt_f * e_vec

            pt = pt_new
            c = c_m + 0.5 * dt_f * v_h
            mc, dm_dc = _mass_grad(c)
            ops = sa_eng.rad.build_ops(a_vec, qf, mc)
            f_hf, e_kd = sa_eng._multi_hf_and_ekd(ops, pt, dm_dc)
            v_core, f_ster = _pot_force(c)
            f_cur = f_hf + f_ster
            v = v_h + (0.5 * dt_f / mc_mass) * f_cur
            e_kd_min = min(e_kd_min, float(e_kd))

            is_ck = st in ckpt_set
            if (st % sample_every == 0) or (st == n_steps) or is_ck:
                _record(st, e_kd, v_core, ops, is_ck)

    late_stats = _compute_late_stats(rows, t_late, None)
    last_ck = ckpt_rows[-1]
    return {
        "run_id": run_id,
        "group": group,
        "K": k_cnt,
        "n_f": nf,
        "M_bulk": m_bulk,
        "q_rad": qf,
        "gamma_rad": gam,
        "T_end": float(n_steps * dt_f),
        "dt": dt_f,
        "rows": rows,
        "ckpt_rows": ckpt_rows,
        "late_stats": late_stats,
        "max_gauss_err": max_gauss,
        "max_div_B": max_div_b,
        "max_orth_err": max_orth,
        "max_dE_ledger": max_led,
        "max_P_minus": max_p_minus,
        "P_minus_end": float(last_ck["P_minus_mean"]),
        "P_minus_max_end": float(last_ck["P_minus_max"]),
        "E_kd_min": e_kd_min,
        "E_kd_end": float(last_ck["E_kd"]),
        "E_kd_pos_end": float(last_ck["E_kd_pos"]),
        "E_kd_neg_end": float(last_ck["E_kd_neg"]),
        "max_sea_sum_err": float(max(r["sea_sum_err"] for r in ckpt_rows)),
        "max_sea_E_split_err": float(max(r["sea_E_split_err"] for r in ckpt_rows)),
        "runtime_s": float(time.perf_counter() - t0),
    }


class PeriodicAKNDielectricFreeWaveEngine:
    r"""100% undriven (``E_ext == 0``) free-wave photofission engine on periodic ``AKN 3/2``.

    Embeds the canonical BFGS-relaxed 1-fermion dimer (``M_bulk=1.6, r_core=1.08,
    alpha_C=0, d_eq=2.1949, w0=0.2887``) in a homogeneous dielectric AKN medium
    ``n_ref = 3.45`` (``eps_r = n_ref^2 = 11.9025``), placing the fundamental
    ``k=(1,0,0)`` torus standing wave right at the dynamic bond-softening resonance
    ``w_free = 0.2592 = 0.898 w0``. Enforces the exact Bianchi identity ``B(t) = d1 A(t)``
    at every step so ``max |d2 B| < 1e-16`` strictly.
    """

    def __init__(self, n_ref: float = 3.45, n_poles: int = 16) -> None:
        t0 = time.perf_counter()
        self.n_ref: float = float(n_ref)
        self.eps_r: float = self.n_ref * self.n_ref
        self.inv_eps_r: float = 1.0 / self.eps_r

        self.pf: PeriodicAKNPhotofissionEngine = PeriodicAKNPhotofissionEngine(n_poles=int(n_poles))
        self.base = self.pf.base
        self.rad = self.pf.rad
        self.L_box: float = float(self.base.L_box)
        self.N0: int = int(self.base.N0)
        self.N1: int = int(self.base.N1)
        self.N2: int = int(self.base.N2)
        self.N3: int = int(self.base.N3)
        self.N_tot: int = int(self.base.N_tot)

        self.calib = self.pf.calib
        self.c_eq: np.ndarray = self.calib["c_eq"].copy()
        self.v_1s_s: np.ndarray = self.calib["v_1s_s"].copy()
        self.d_eq: float = float(self.calib["d_eq"])
        self.w0: float = float(self.calib["w0"])
        self.e_par: np.ndarray = self.calib["e_par"].copy()

        # Transverse polarizations relative to k_res = (1, 0, 0) and k_off = (2, 1, 0)
        k_res_hat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        pol_par = self.e_par - float(np.dot(self.e_par, k_res_hat)) * k_res_hat
        self.pol_par: np.ndarray = pol_par / float(np.linalg.norm(pol_par))
        pol_perp = np.cross(k_res_hat, self.pol_par)
        self.pol_perp: np.ndarray = pol_perp / float(np.linalg.norm(pol_perp))

        k_off_hat = np.array([2.0, 1.0, 0.0], dtype=np.float64)
        k_off_hat /= float(np.linalg.norm(k_off_hat))
        pol_off = self.e_par - float(np.dot(self.e_par, k_off_hat)) * k_off_hat
        self.pol_off: np.ndarray = pol_off / float(np.linalg.norm(pol_off))

        self._s0_csr = diags(self.base.s0_flat, format="csr")
        self._s3_csr = diags(self.base.s3, format="csr")
        self._Z02 = csc_matrix((self.N0, self.N2), dtype=np.complex128)
        self._Z03 = csc_matrix((self.N0, self.N3), dtype=np.complex128)
        self._Z13 = csc_matrix((self.N1, self.N3), dtype=np.complex128)
        self._Z20 = csc_matrix((self.N2, self.N0), dtype=np.complex128)
        self._Z30 = csc_matrix((self.N3, self.N0), dtype=np.complex128)
        self._Z31 = csc_matrix((self.N3, self.N1), dtype=np.complex128)
        self.edge_pos: np.ndarray = self.base.pos_all[self.N0 : self.N0 + self.N1]
        self.build_s: float = float(time.perf_counter() - t0)

    def _assemble_cn_mats(self, ops: tuple) -> tuple[Any, Any]:
        d0_a, d1_a, d2_a, m1_a, m2_a, m1m_a, m2m_a, _, _, m0_d, m3_d, *_ = ops
        m_a = block_diag([self._s0_csr, m1_a, m2_a, self._s3_csr], format="csr")
        h_ma = bmat(
            [
                [diags(m0_d), -1j * (d0_a.conj().T @ m1_a), self._Z02, self._Z03],
                [1j * (m1_a @ d0_a), -m1m_a, -1j * (d1_a.conj().T @ m2_a), self._Z13],
                [self._Z20, 1j * (m2_a @ d1_a), m2m_a, -1j * (d2_a.conj().T @ self._s3_csr)],
                [self._Z30, self._Z31, 1j * (self._s3_csr @ d2_a), diags(-m3_d)],
            ],
            format="csr",
        )
        return m_a, h_ma

    def build_free_standing_wave(
        self,
        target_E_em: float,
        pol_vec: np.ndarray,
        k_int: tuple[int, int, int],
    ) -> dict[str, Any]:
        """Construct zero-quench divergence-free standing free wave ``(E(0), B(0)=0, A(0)=0)``."""
        b = self.base
        m1, m2, d1, d2 = b.M1_flat, b.M2_flat, b.d1, b.d2
        d0_t = self.rad._d0T
        kv = (2.0 * math.pi / self.L_box) * np.asarray(k_int, dtype=np.float64)
        h_pol = self.pf.harmonic_form(pol_vec)
        ctr = np.mean(self.c_eq, axis=0)
        e_cos = self.pf._hodge_project_div_free(
            np.cos((self.edge_pos - ctr[None, :]) @ kv) * h_pol
        )
        b_cos = d1 @ e_cos
        w_free = math.sqrt(float(b_cos @ (m2 @ b_cos)) / float(e_cos @ (m1 @ e_cos))) / self.n_ref
        e_unit = 0.5 * self.eps_r * float(e_cos @ (m1 @ e_cos))
        amp = math.sqrt(float(target_E_em) / e_unit) if float(target_E_em) > 0.0 else 0.0
        e_vec = amp * e_cos
        b_vec = np.zeros(self.N2, dtype=np.float64)
        div_e = float(np.max(np.abs(d0_t @ (self.eps_r * (m1 @ e_vec)))))
        div_b = float(np.max(np.abs(d2 @ b_vec)))
        e_em = 0.5 * self.eps_r * float(e_vec @ (m1 @ e_vec))
        assert div_e < 1e-13, f"Initial div(eps E) error: {div_e:.3e}"
        assert div_b == 0.0
        return {
            "E_vec": e_vec,
            "B_vec": b_vec,
            "w_free": w_free,
            "w_over_w0": w_free / self.w0,
            "E_em_0": e_em,
            "div_E_0": div_e,
            "div_B_0": div_b,
        }

    def run_startup_audit(self) -> dict[str, float]:
        """Verify transversality, divergence-free wave, and matter-free dielectric Maxwell."""
        k_hat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        dot_perp_epar = float(abs(np.dot(self.pol_perp, self.e_par)))
        dot_par_k = float(abs(np.dot(self.pol_par, k_hat)))
        dot_par_epar = float(np.dot(self.pol_par, self.e_par))
        assert dot_perp_epar < 1e-15, f"pol_perp not orthogonal to e_par: {dot_perp_epar:.3e}"
        assert dot_par_k < 1e-15, f"pol_par not transverse to k: {dot_par_k:.3e}"

        pw_res = self.build_free_standing_wave(1.60, self.pol_par, (1, 0, 0))
        pw_off = self.build_free_standing_wave(3.20, self.pol_off, (2, 1, 0))
        b = self.base
        m1, m2, d1, d2 = b.M1_flat, b.M2_flat, b.d1, b.d2
        d0_t, d1_t = self.rad._d0T, self.rad._d1T
        e_vec = pw_res["E_vec"].copy()
        a_vec = np.zeros(self.N1, dtype=np.float64)
        dt = 0.05
        e0 = pw_res["E_em_0"]
        max_div_e = pw_res["div_E_0"]
        max_div_b = 0.0
        max_rel_dE = 0.0
        e_mag_max = 0.0

        for _ in range(100):
            ah = a_vec - 0.5 * dt * e_vec
            bm = d1 @ ah
            e_vec = e_vec + (dt * self.inv_eps_r) * b._lu_M1.solve(d1_t @ (m2 @ bm))
            a_vec = ah - 0.5 * dt * e_vec
            b_vec = d1 @ a_vec
            e_el = 0.5 * self.eps_r * float(e_vec @ (m1 @ e_vec))
            e_mg = 0.5 * float(b_vec @ (m2 @ b_vec))
            e_mag_max = max(e_mag_max, e_mg)
            max_div_e = max(max_div_e, float(np.max(np.abs(d0_t @ (self.eps_r * (m1 @ e_vec))))))
            max_div_b = max(max_div_b, float(np.max(np.abs(d2 @ b_vec))))
            max_rel_dE = max(max_rel_dE, abs((e_el + e_mg) - e0) / e0)

        assert max_div_e < 1e-13, f"Vacuum dielectric div(eps E)={max_div_e:.3e}"
        assert max_div_b < 1e-16, f"Vacuum dielectric div(B)={max_div_b:.3e}"
        assert max_rel_dE < 1e-4, f"Vacuum dielectric leapfrog rel_dE={max_rel_dE:.3e}"
        assert e_mag_max > 0.45 * e0, f"Standing wave failed to oscillate into B: {e_mag_max:.4f}"

        return {
            "d_eq": self.d_eq,
            "w0": self.w0,
            "w_res": pw_res["w_free"],
            "w_off": pw_off["w_free"],
            "w_off_over_w_res": pw_off["w_free"] / pw_res["w_free"],
            "pol_par_dot_epar": dot_par_epar,
            "pol_perp_dot_epar": dot_perp_epar,
            "pol_par_dot_k": dot_par_k,
            "vac_max_div_E": max_div_e,
            "vac_max_div_B": max_div_b,
            "vac_max_rel_dE": max_rel_dE,
            "vac_Emag_frac_max": e_mag_max / e0,
        }

    def run_ec2_freewave(
        self,
        run_id: str,
        mode_tag: str,
        E0_em: float,
        pol_vec: np.ndarray,
        k_int: tuple[int, int, int],
        q_val: float = 2.0,
        M_core: float = 1.0,
        dt: float = 0.05,
        n_steps: int = 900,
        sample_every: int = 5,
        ckpt_steps: tuple[int, ...] = (0, 300, 600, 900),
    ) -> dict[str, Any]:
        """Run one 100% undriven (E_ext == 0, alpha_C == 0) dielectric free-wave trajectory."""
        t0 = time.perf_counter()
        b = self.base
        rad = self.rad
        m1, m2, d1, d2 = b.M1_flat, b.M2_flat, b.d1, b.d2
        d0_t, d1_t = rad._d0T, rad._d1T
        qf = float(q_val)
        dt_f = float(dt)
        mc_mass = float(M_core)
        ckpt_set = set({0, int(n_steps), *[int(s) for s in ckpt_steps]})

        pw = self.build_free_standing_wave(E0_em, pol_vec, k_int)
        e_vec = pw["E_vec"].copy()
        b_vec = pw["B_vec"].copy()
        a_vec = np.zeros(self.N1, dtype=np.float64)
        e_em_0 = float(pw["E_em_0"])

        c = self.c_eq.copy()
        v = np.zeros_like(c)
        mc, dm = b.mass_and_grad(c)
        pt = rad.to_tilde_zero(self.v_1s_s, mc)

        rho0 = np.zeros(self.N0, dtype=np.float64)
        np.add.at(rho0, rad.base_all, qf * (np.abs(pt) ** 2))
        ops = rad.build_ops(a_vec, qf, mc)
        psi = rad._apply_S(ops, pt)
        f_hf = -np.einsum("c,ckd->kd", rad.chirality_A(ops, psi), dm)
        f_hf -= f_hf.mean(axis=0, keepdims=True)
        v_core, f_core = b.core_potential_and_force(c, alpha_c=0.0)
        f_cur = f_hf + f_core
        e_kd = float(np.real(np.vdot(psi, rad._apply_HM(ops, psi))))
        e_mat_0 = v_core + e_kd
        e_led_0 = e_mat_0 + e_em_0

        rows: list[dict[str, float]] = []
        ckpt_rows: list[dict[str, float]] = []
        d_max = float(np.linalg.norm(c[1] - c[0]))
        d_min = d_max
        tk_max = 0.0
        de_em_min = 0.0
        max_g = 0.0
        max_db = 0.0
        max_orth = 0.0
        max_dE = 0.0
        max_p_minus = 0.0

        def _record(st: int, e_kd_val: float, v_c_val: float, ops_cur: tuple, is_ckpt: bool) -> None:
            nonlocal d_max, d_min, tk_max, de_em_min, max_g, max_db, max_orth, max_dE, max_p_minus
            t = float(st * dt_f)
            d_unw = float(np.linalg.norm(c[1] - c[0]))
            d_mi = float(np.linalg.norm(b.min_image_vec(c[1] - c[0])))
            d_max = max(d_max, d_unw)
            d_min = min(d_min, d_unw)

            t_kin = 0.5 * mc_mass * float(np.sum(v * v))
            tk_max = max(tk_max, t_kin)
            m1e = m1 @ e_vec
            m2b = m2 @ b_vec
            e_el = 0.5 * self.eps_r * float(np.dot(e_vec, m1e))
            e_mg = 0.5 * float(np.dot(b_vec, m2b))
            e_em = e_el + e_mg
            de_em = e_em - e_em_0
            de_em_min = min(de_em_min, de_em)
            de_mat = (t_kin + v_c_val + e_kd_val) - e_mat_0
            e_led = t_kin + v_c_val + e_kd_val + e_em
            de_led = e_led - e_led_0

            rho = np.zeros(self.N0, dtype=np.float64)
            np.add.at(rho, rad.base_all, qf * (np.abs(pt) ** 2))
            g_err = float(np.max(np.abs(-(d0_t @ (self.eps_r * m1e)) - (rho - rho0))))
            div_b = float(np.max(np.abs(d2 @ b_vec)))
            orth = abs(float(np.real(np.vdot(pt, pt))) - 1.0)

            max_g = max(max_g, g_err)
            max_db = max(max_db, div_b)
            max_orth = max(max_orth, orth)
            max_dE = max(max_dE, abs(de_led))

            rec = {
                "t": t,
                "d_unw": d_unw,
                "d_mi": d_mi,
                "T_kin": t_kin,
                "V_core": v_c_val,
                "E_kd": e_kd_val,
                "E_kd_pos": 0.0,
                "E_kd_neg": 0.0,
                "P_minus": 0.0,
                "E_elec": e_el,
                "E_mag": e_mg,
                "E_em": e_em,
                "dE_em": de_em,
                "dE_matter": de_mat,
                "E_ledger": e_led,
                "dE_ledger": de_led,
                "gauss_err": g_err,
                "div_B_max": div_b,
                "orth_err": orth,
            }
            if is_ckpt:
                sea = compute_sea_leakage(self, ops_cur, pt[:, None], e_lo=0.08, e_hi=11.0, n_poles=20)
                rec["E_kd_pos"] = sea["E_kd_pos"]
                rec["E_kd_neg"] = sea["E_kd_neg"]
                rec["P_minus"] = sea["P_minus_mean"]
                max_p_minus = max(max_p_minus, sea["P_minus_max"])
                ckpt_rows.append(dict(rec))
            if (st % sample_every == 0) or (st == n_steps):
                rows.append(rec)

        _record(0, e_kd, v_core, ops, 0 in ckpt_set)

        for st in range(1, n_steps + 1):
            vh = v + (0.5 * dt_f / mc_mass) * f_cur
            cm = c + 0.5 * dt_f * vh
            ah = a_vec - 0.5 * dt_f * e_vec
            bm = d1 @ ah

            mc_m, _ = b.mass_and_grad(cm)
            ops_m = rad.build_ops(ah, qf, mc_m)
            m_a, h_ma = self._assemble_cn_mats(ops_m)
            psi_n = rad._apply_S(ops_m, pt)
            rhs = (m_a - 0.5j * dt_f * h_ma) @ psi_n
            lhs = m_a + 0.5j * dt_f * h_ma
            psi_np1, info = gmres(
                lhs, rhs, x0=psi_n, M=b.M_pre, rtol=1e-14, atol=0.0, restart=30, maxiter=200
            )
            assert info == 0, f"[{run_id}] GMRES failed at step {st}: info={info}"
            pt_np1 = rad._apply_M_sqrt(ops_m, psi_np1)

            jd = rad.exact_noether_current(ops_m, ah, qf, 0.5 * (pt + pt_np1))
            e_vec = e_vec + (dt_f * self.inv_eps_r) * b._lu_M1.solve(d1_t @ (m2 @ bm) - jd)
            a_vec = ah - 0.5 * dt_f * e_vec
            b_vec = d1 @ a_vec
            pt = pt_np1

            c = cm + 0.5 * dt_f * vh
            mc, dm = b.mass_and_grad(c)
            ops = rad.build_ops(a_vec, qf, mc)
            psi = rad._apply_S(ops, pt)
            f_hf = -np.einsum("c,ckd->kd", rad.chirality_A(ops, psi), dm)
            f_hf -= f_hf.mean(axis=0, keepdims=True)
            v_core, f_core = b.core_potential_and_force(c, alpha_c=0.0)
            f_cur = f_hf + f_core
            e_kd = float(np.real(np.vdot(psi, rad._apply_HM(ops, psi))))
            v = vh + (0.5 * dt_f / mc_mass) * f_cur

            is_ck = st in ckpt_set
            if (st % sample_every == 0) or (st == n_steps) or is_ck:
                _record(st, e_kd, v_core, ops, is_ck)

        return {
            "run_id": run_id,
            "mode_tag": mode_tag,
            "n_ref": self.n_ref,
            "q_val": qf,
            "w_free": float(pw["w_free"]),
            "w_over_w0": float(pw["w_over_w0"]),
            "E_em_0": e_em_0,
            "d_eq": self.d_eq,
            "d_max": d_max,
            "d_min": d_min,
            "d_end": float(rows[-1]["d_unw"]),
            "d_dev": float(max(abs(d_max - self.d_eq), abs(d_min - self.d_eq))),
            "tk_max": tk_max,
            "dE_em_min": de_em_min,
            "dE_em_end": float(rows[-1]["dE_em"]),
            "dE_matter_end": float(rows[-1]["dE_matter"]),
            "max_gauss_err": max_g,
            "max_div_B": max_db,
            "max_orth_err": max_orth,
            "max_dE_ledger": max_dE,
            "rel_dE": float(max_dE / max(abs(e_led_0), 1e-30)),
            "max_P_minus": max_p_minus,
            "P_minus_end": float(ckpt_rows[-1]["P_minus"]),
            "rows": rows,
            "ckpt_rows": ckpt_rows,
            "runtime_s": float(time.perf_counter() - t0),
        }


# ---------------------------------------------------------------------------
# ProcessPoolExecutor worker hooks (module-level for Windows spawn)
# ---------------------------------------------------------------------------
_W_SA: PeriodicAKNSelfAssemblyEngine | None = None
_W_FW: PeriodicAKNDielectricFreeWaveEngine | None = None


def _worker_init_ec1(n_poles: int = 14) -> None:
    global _W_SA
    _W_SA = PeriodicAKNSelfAssemblyEngine(n_poles=int(n_poles))


def _worker_run_ec1(job: dict[str, Any]) -> dict[str, Any]:
    assert _W_SA is not None
    return run_ec1_trajectory(_W_SA, job)


def _worker_init_stage2(n_poles_sa: int = 14, n_ref: float = 3.45, n_poles_fw: int = 16) -> None:
    global _W_SA, _W_FW
    _W_SA = PeriodicAKNSelfAssemblyEngine(n_poles=int(n_poles_sa))
    _W_FW = PeriodicAKNDielectricFreeWaveEngine(n_ref=float(n_ref), n_poles=int(n_poles_fw))


def _worker_run_stage2(job: dict[str, Any]) -> dict[str, Any]:
    kind = str(job["kind"])
    if kind == "ec1":
        assert _W_SA is not None
        return run_ec1_trajectory(_W_SA, job)
    if kind == "ec2":
        assert _W_FW is not None
        pol_map = {
            "par": _W_FW.pol_par,
            "perp": _W_FW.pol_perp,
            "off": _W_FW.pol_off,
        }
        return _W_FW.run_ec2_freewave(
            run_id=str(job["run_id"]),
            mode_tag=str(job["mode_tag"]),
            E0_em=float(job["E0_em"]),
            pol_vec=pol_map[str(job["pol_key"])],
            k_int=tuple(int(x) for x in job["k_int"]),
            q_val=float(job["q_val"]),
            M_core=float(job["M_core"]),
            dt=float(job["dt"]),
            n_steps=int(job["n_steps"]),
            sample_every=int(job["sample_every"]),
            ckpt_steps=tuple(int(x) for x in job["ckpt_steps"]),
        )
    raise ValueError(f"Unknown stage2 job kind: {kind!r}")
