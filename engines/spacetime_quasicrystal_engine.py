r"""Deterministic Lorentzian spacetime quasicrystals and Coxeter ``H^2`` escape-test engine.

Implements:
- ``F1A-C``: Golden ``SL(2, Z[phi])`` 1+1D cut-and-project quasicrystal, exact hyperbolic
  boost bijection vs. bounded-box collapse, Bombelli-Henson-Sorkin local-density blowup
  (zero-shift linear + 16-shift ensemble log law), and finite-cutoff operator tradeoff.
- ``G3A-C``: Fibonacci inflation-deflation ``L x S`` product shear, Boyle-Mygdalas ``(2,4,5)``
  hyperbolic Coxeter group on Milne ``H^2`` shells (constant degree 4, exact boost bijection,
  flat-Minkowski time-translation breaking), and smeared Benincasa-Dowker ``B^(2)_eps`` test.

Strictly self-contained with zero FFT imports or calls.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

PHI: float = 0.5 * (1.0 + math.sqrt(5.0))
PHI_BAR: float = 0.5 * (1.0 - math.sqrt(5.0))
SQRT5: float = math.sqrt(5.0)
ETA_1: float = math.log(PHI)


# ---------------------------------------------------------------------------
# F1: Golden SL(2, Z[phi]) 1+1D Lorentzian Quasicrystal
# ---------------------------------------------------------------------------
def gen_1d_golden_pairs(
    l_par: float,
    r_perp: float,
    delta_perp: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate ``(n1, n2)`` with ``|n1+n2*phi|<=l_par`` and ``|n1+n2*phi_bar+delta_perp|<=r_perp``."""
    n2_lim = int(math.floor((l_par + r_perp + abs(delta_perp)) / SQRT5)) + 2
    n1_list: list[np.ndarray] = []
    n2_list: list[np.ndarray] = []
    for n2 in range(-n2_lim, n2_lim + 1):
        lo = math.ceil(max(-l_par - n2 * PHI, -r_perp - delta_perp - n2 * PHI_BAR) - 1e-12)
        hi = math.floor(min(l_par - n2 * PHI, r_perp - delta_perp - n2 * PHI_BAR) + 1e-12)
        if hi >= lo:
            arr1 = np.arange(lo, hi + 1, dtype=np.int64)
            n1_list.append(arr1)
            n2_list.append(np.full(arr1.size, n2, dtype=np.int64))
    if not n1_list:
        z = np.empty(0, dtype=np.int64)
        zf = np.empty(0, dtype=np.float64)
        return z, z, zf, zf
    n1 = np.concatenate(n1_list)
    n2 = np.concatenate(n2_list)
    x_par = n1.astype(np.float64) + n2.astype(np.float64) * PHI
    x_perp = n1.astype(np.float64) + n2.astype(np.float64) * PHI_BAR + delta_perp
    keep = (np.abs(x_par) <= l_par + 1e-12) & (np.abs(x_perp) <= r_perp + 1e-12)
    return n1[keep], n2[keep], x_par[keep], x_perp[keep]


def build_golden_window_points(
    u_lim: float,
    v_lim: float,
    w_hyp: float,
    r_perp: float,
    box_w0: float | None = None,
    delta_u: float = 0.0,
    delta_v: float = 0.0,
) -> dict[str, np.ndarray]:
    """Generate 1+1D golden QC points in ``|u_par|<=u_lim, |v_par|<=v_lim``."""
    r_use = box_w0 if box_w0 is not None else r_perp
    n1, n2, up, uq = gen_1d_golden_pairs(u_lim, r_use, delta_perp=delta_u)
    m1, m2, vp, vq = gen_1d_golden_pairs(v_lim, r_use, delta_perp=delta_v)

    if box_w0 is not None:
        un1 = np.repeat(n1, m1.size)
        un2 = np.repeat(n2, m1.size)
        vm1 = np.tile(m1, n1.size)
        vm2 = np.tile(m2, n1.size)
        u_par = np.repeat(up, m1.size)
        v_par = np.tile(vp, n1.size)
        u_perp = np.repeat(uq, m1.size)
        v_perp = np.tile(vq, n1.size)
    else:
        ord_v = np.argsort(np.abs(vq))
        avq = np.abs(vq[ord_v])
        m1s, m2s, vps, vqs = m1[ord_v], m2[ord_v], vp[ord_v], vq[ord_v]
        auq = np.abs(uq)
        v_caps = np.where(auq > 1e-15, np.minimum(r_perp, w_hyp / np.maximum(auq, 1e-15)), r_perp)
        counts = np.searchsorted(avq, v_caps - 1e-12, side="right")
        tot = int(np.sum(counts))
        ui_idx = np.repeat(np.arange(n1.size, dtype=np.int64), counts)
        starts = np.cumsum(counts) - counts
        vi_idx = np.arange(tot, dtype=np.int64) - np.repeat(starts, counts)
        un1, un2 = n1[ui_idx], n2[ui_idx]
        vm1, vm2 = m1s[vi_idx], m2s[vi_idx]
        u_par, v_par = up[ui_idx], vps[vi_idx]
        u_perp, v_perp = uq[ui_idx], vqs[vi_idx]

    return {
        "n1": un1, "n2": un2, "m1": vm1, "m2": vm2,
        "u_par": u_par, "v_par": v_par, "u_perp": u_perp, "v_perp": v_perp,
    }


def apply_golden_boost_int(
    n1: np.ndarray, n2: np.ndarray, m1: np.ndarray, m2: np.ndarray, k_pow: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact unimodular ``SL(2, Z[phi])`` boost ``Lambda_1^k: (u, v) -> (phi^k u, phi^-k v)``."""
    a1, a2 = n1.copy(), n2.copy()
    b1, b2 = m1.copy(), m2.copy()
    if k_pow >= 0:
        for _ in range(k_pow):
            a1, a2 = a2, a1 + a2
            b1, b2 = b2 - b1, b1
    else:
        for _ in range(-k_pow):
            a1, a2 = a2 - a1, a1
            b1, b2 = b2, b1 + b2
    return a1, a2, b1, b2


def eval_1p1d_links_and_bd2(
    u: np.ndarray,
    v: np.ndarray,
    rho_tx: float,
    eps: float = 0.08,
) -> dict[str, float]:
    """Shortest-proper-time link anisotropy and smeared 1+1D Benincasa-Dowker d'Alembertian."""
    t = 0.5 * (u + v)
    x = 0.5 * (u - v)
    ord_t = np.argsort(t)
    t, x, u, v = t[ord_t], x[ord_t], u[ord_t], v[ord_t]
    ell = rho_tx ** (-0.5)

    idx_link = np.where((np.abs(t) + np.abs(x)) <= 0.48)[0]
    if idx_link.size > 320:
        idx_link = idx_link[:: max(1, idx_link.size // 320)][:320]
    abs_vx, sgn_vx = [], []
    for i in idx_link:
        du = u[i + 1 :] - u[i]
        dv = v[i + 1 :] - v[i]
        fut = (du > 1e-12) & (dv > 1e-12)
        if not np.any(fut):
            continue
        j = int(np.argmin(du[fut] * dv[fut]))
        dtj = 0.5 * (float(du[fut][j]) + float(dv[fut][j]))
        dxj = 0.5 * (float(du[fut][j]) - float(dv[fut][j]))
        abs_vx.append(abs(dxj) / dtj)
        sgn_vx.append(dxj / dtj)

    C = (u[None, :] > u[:, None] + 1e-12) & (v[None, :] > v[:, None] + 1e-12)
    eval_idx = np.where((t >= 0.25) & (t <= 0.78) & (np.abs(x) <= 0.22))[0]
    if eval_idx.size > 200:
        eval_idx = eval_idx[:: max(1, eval_idx.size // 200)][:200]
    if eval_idx.size < 10:
        eval_idx = np.where((t >= 0.15) & (np.abs(x) <= 0.35))[0][:60]

    Cf = C.astype(np.float32)
    Nmat = Cf @ Cf[:, eval_idx]
    pref = 2.0 * eps / (ell * ell)
    q = 1.0 - eps
    r_e = eps / q
    bt2, bx2 = [], []
    for col_k, xi in enumerate(eval_idx):
        past = C[:, xi]
        if not np.any(past):
            continue
        n = Nmat[past, col_k].astype(np.float64)
        f2 = (q ** n) * (1.0 - 2.0 * r_e * n + 0.5 * (r_e ** 2) * n * (n - 1.0))
        w = pref * 2.0 * eps * f2
        b1 = -pref + float(np.sum(w))
        bt2.append(-pref * (t[xi] ** 2) + float(np.dot(w, t[past] ** 2)) - (t[xi] ** 2) * b1)
        bx2.append(-pref * (x[xi] ** 2) + float(np.dot(w, x[past] ** 2)) - (x[xi] ** 2) * b1)

    m_bt2 = float(np.mean(bt2))
    m_bx2 = float(np.mean(bx2))
    return {
        "n_pts": float(u.size),
        "mean_abs_vx": float(np.mean(abs_vx)),
        "mean_sgn_vx": float(np.mean(sgn_vx)),
        "bt2": m_bt2, "bx2": m_bx2,
        "cx2": m_bx2 / max(1e-12, abs(m_bt2)),
    }


def gen_boosted_golden_diamond(
    w_hyp: float,
    r_perp: float,
    k_boost: int,
    rho_target_tx: float,
    box_w0: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate boosted 1+1D golden QC in fixed diamond ``|t'|+|x'|<=1.0`` at matched density."""
    a_int = 4.0 * box_w0 * box_w0 if box_w0 is not None else 4.0 * w_hyp * (1.0 + math.log((r_perp * r_perp) / w_hyp))
    rho_0_tx = 2.0 * a_int / 5.0
    s = math.sqrt(rho_0_tx / rho_target_tx)
    e_p = PHI ** k_boost
    e_m = PHI ** (-k_boost)
    pts = build_golden_window_points(e_m / s, e_p / s, w_hyp=w_hyp, r_perp=r_perp, box_w0=box_w0)
    up = s * e_p * pts["u_par"]
    vp = s * e_m * pts["v_par"]
    keep = (np.abs(up) <= 1.0 + 1e-12) & (np.abs(vp) <= 1.0 + 1e-12)
    return up[keep], vp[keep]


def gen_boosted_poisson_1p1d(rng: np.random.Generator, rho_tx: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact ``SO^+(1,1)``-invariant 1+1D Poisson sprinkling inside ``|t|+|x|<=1.0``."""
    n_ev = int(rng.poisson(rho_tx * 2.0))
    return rng.uniform(-1.0, 1.0, size=n_ev), rng.uniform(-1.0, 1.0, size=n_ev)


def run_f1a_exact_boost_invariance() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify exact bijection under ``Lambda_1^k`` (``k=1..3``) vs. bounded box window loss."""
    w_hyp = 0.8
    r_perp = 45.0
    u_lim_base = 4.0
    v_lim_base = 4.0
    r_core = r_perp / (PHI ** 3)
    pts = build_golden_window_points(u_lim_base, v_lim_base, w_hyp=w_hyp, r_perp=r_perp)
    key_set = set(zip(pts["n1"].tolist(), pts["n2"].tolist(), pts["m1"].tolist(), pts["m2"].tolist()))

    box_w0 = 2.5
    box_pts = build_golden_window_points(u_lim_base, v_lim_base, w_hyp=w_hyp, r_perp=box_w0, box_w0=box_w0)
    box_set = set(zip(box_pts["n1"].tolist(), box_pts["n2"].tolist(), box_pts["m1"].tolist(), box_pts["m2"].tolist()))

    rows: list[dict[str, Any]] = []
    inv_summary: list[dict[str, Any]] = []
    for k in (1, 2, 3):
        m_core = (
            (np.abs(pts["u_par"]) * (PHI ** k) <= u_lim_base - 1e-12)
            & (np.abs(pts["v_par"]) * (PHI ** (-k)) <= v_lim_base - 1e-12)
            & (np.abs(pts["u_perp"]) <= r_core)
            & (np.abs(pts["v_perp"]) <= r_core)
        )
        n_core = int(np.sum(m_core))
        bn1, bn2, bm1, bm2 = apply_golden_boost_int(
            pts["n1"][m_core], pts["n2"][m_core], pts["m1"][m_core], pts["m2"][m_core], k
        )
        max_u_err = float(np.max(np.abs((bn1 + bn2 * PHI) - (PHI ** k) * pts["u_par"][m_core])))
        max_v_err = float(np.max(np.abs((bm1 + bm2 * PHI) - (PHI ** (-k)) * pts["v_par"][m_core])))
        max_uv_perp_err = float(
            np.max(np.abs((bn1 + bn2 * PHI_BAR) * (bm1 + bm2 * PHI_BAR) - pts["u_perp"][m_core] * pts["v_perp"][m_core]))
        )
        assert max_u_err < 1e-11 and max_v_err < 1e-11 and max_uv_perp_err < 1e-11
        n_hit = sum((int(a1), int(a2), int(c1), int(c2)) in key_set for a1, a2, c1, c2 in zip(bn1.tolist(), bn2.tolist(), bm1.tolist(), bm2.tolist()))
        hyp_miss = n_core - n_hit
        assert hyp_miss == 0

        mb_core = (
            (np.abs(box_pts["u_par"]) * (PHI ** k) <= u_lim_base - 1e-12)
            & (np.abs(box_pts["v_par"]) * (PHI ** (-k)) <= v_lim_base - 1e-12)
        )
        nb_core = int(np.sum(mb_core))
        xn1, xn2, xm1, xm2 = apply_golden_boost_int(
            box_pts["n1"][mb_core], box_pts["n2"][mb_core], box_pts["m1"][mb_core], box_pts["m2"][mb_core], k
        )
        nb_hit = sum((int(a1), int(a2), int(c1), int(c2)) in box_set for a1, a2, c1, c2 in zip(xn1.tolist(), xn2.tolist(), xm1.tolist(), xm2.tolist()))
        box_frac_kept = float(nb_hit) / max(1, nb_core)
        eta_k = k * ETA_1
        rows.append({
            "exp": "F1A_boost_invariance", "window": "hyperbolic_vs_box",
            "k_boost": float(k), "eta": eta_k, "v_over_c": math.tanh(eta_k), "r_perp": r_perp,
            "n_points": float(n_core), "n_pred": float(nb_core),
            "frac_preserved_hyp": float(n_hit) / max(1, n_core),
            "frac_preserved_box": box_frac_kept,
            "phi_minus_k_theory": float(PHI ** (-k)),
            "a_link": 0.0, "drift_dx_dt": 0.0, "cx2_eff": 1.0,
            "max_alg_err": max(max_u_err, max_v_err, max_uv_perp_err),
            "notes": f"hyp_miss={hyp_miss}, cosh={math.cosh(eta_k):.5f}, sinh={math.sinh(eta_k):.5f}",
        })
        inv_summary.append({"k": k, "vc": math.tanh(eta_k), "hyp_kept": 1.0, "box_kept": box_frac_kept, "theory": PHI ** (-k)})
    return {"inv_summary": inv_summary}, rows


def run_f1b_local_density_divergence() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify zero-shift linear divergence, single-shift saturation, and 16-shift log law."""
    w_hyp = 0.5
    t_dia_sing = 1.0
    t_dia_shift = 6.0
    a_uv_shift = 4.0 * (t_dia_shift ** 2)
    cutoffs = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)

    rng_s = np.random.default_rng(1317)
    shifts = [(0.131, 0.173)] + [(float(a), float(b)) for a, b in rng_s.uniform(-0.5, 0.5, size=(15, 2))]

    rows: list[dict[str, Any]] = []
    n_sing_list, n_sing_pred_list, n_ens_list, npred_list = [], [], [], []
    for rp in cutoffs:
        pts_s = build_golden_window_points(t_dia_sing, t_dia_sing, w_hyp=w_hyp, r_perp=rp)
        ns_obs = float(pts_s["u_par"].size)
        ns_lin_pred = (8.0 * t_dia_sing / SQRT5) * rp
        n_sing_list.append(ns_obs)
        n_sing_pred_list.append(ns_lin_pred)
        rows.append({
            "exp": "F1B_local_div_singular", "window": "hyperbolic_zero_shift",
            "k_boost": 0.0, "eta": 0.0, "v_over_c": 0.0, "r_perp": float(rp),
            "n_points": ns_obs, "n_pred": ns_lin_pred, "frac_preserved_hyp": 1.0, "frac_preserved_box": 0.0,
            "phi_minus_k_theory": abs(ns_obs - ns_lin_pred) / ns_lin_pred,
            "a_link": 0.0, "drift_dx_dt": 0.0, "cx2_eff": 1.0,
            "max_alg_err": abs(ns_obs - ns_lin_pred) / ns_lin_pred,
            "notes": f"null-ray linear blowup: 8T/sqrt(5)*R_perp={ns_lin_pred:.1f}",
        })

        pts_one = build_golden_window_points(t_dia_shift, t_dia_shift, w_hyp=w_hyp, r_perp=rp, delta_u=0.131, delta_v=0.173)
        n_one = float(pts_one["u_par"].size)
        n_pred = (a_uv_shift / 5.0) * 4.0 * w_hyp * (1.0 + math.log((rp * rp) / w_hyp))

        ens_counts = [n_one]
        for du_s, dv_s in shifts[1:]:
            p_i = build_golden_window_points(t_dia_shift, t_dia_shift, w_hyp=w_hyp, r_perp=rp, delta_u=du_s, delta_v=dv_s)
            ens_counts.append(float(p_i["u_par"].size))
        n_ens = float(np.mean(ens_counts))
        rel_err = abs(n_ens - n_pred) / n_pred

        u, v = pts_one["u_par"], pts_one["v_par"]
        m_sub = min(len(u), 300)
        rng = np.random.default_rng(100 + int(rp))
        sel = rng.choice(len(u), size=m_sub, replace=False) if m_sub < len(u) else np.arange(len(u))
        degs = [
            int(np.sum((u - u[idx] > 1e-12) & (v - v[idx] > 1e-12)) + np.sum((u - u[idx] < -1e-12) & (v - v[idx] < -1e-12)))
            for idx in sel
        ]
        n_ens_list.append(n_ens)
        npred_list.append(n_pred)
        rows.append({
            "exp": "F1B_local_divergence", "window": "hyperbolic_shifted_single",
            "k_boost": 0.0, "eta": 0.0, "v_over_c": 0.0, "r_perp": float(rp),
            "n_points": n_one, "n_pred": n_pred, "frac_preserved_hyp": 1.0, "frac_preserved_box": 0.0,
            "phi_minus_k_theory": abs(n_one - n_pred) / n_pred,
            "a_link": float(np.mean(degs)), "drift_dx_dt": 0.0, "cx2_eff": 1.0,
            "max_alg_err": abs(n_one - n_pred) / n_pred,
            "notes": "single shift (0.131,0.173) saturates when R_perp > W/d_min(T,delta)",
        })
        rows.append({
            "exp": "F1B_local_div_ensemble", "window": "hyperbolic_shifted_16avg",
            "k_boost": 0.0, "eta": 0.0, "v_over_c": 0.0, "r_perp": float(rp),
            "n_points": n_ens, "n_pred": n_pred, "frac_preserved_hyp": 1.0, "frac_preserved_box": 0.0,
            "phi_minus_k_theory": float(rel_err),
            "a_link": float(np.std(ens_counts)), "drift_dx_dt": 0.0, "cx2_eff": 1.0,
            "max_alg_err": rel_err,
            "notes": f"16-shift avg vs log law 4T^2/5*4W(1+ln(R^2/W))={n_pred:.1f}, err={100*rel_err:.2f}%",
        })

    assert abs(n_sing_list[-1] - n_sing_pred_list[-1]) / n_sing_pred_list[-1] < 0.05
    assert n_ens_list[-1] > 2.5 * n_ens_list[0]
    assert abs(n_ens_list[-1] - npred_list[-1]) / npred_list[-1] < 0.25
    return {"cutoffs": list(cutoffs), "n_obs": n_ens_list, "n_pred": npred_list, "n_sing": n_sing_list}, rows


def run_f1c_finite_cutoff_tradeoff() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare boost-anisotropy tradeoff across ``k=0..3`` for Box QC, Truncated Hyp QC, and Poisson."""
    rho_tx = 600.0
    w_hyp = 0.5
    box_w0 = 3.0
    ks = (0, 1, 2, 3)
    rows: list[dict[str, Any]] = []

    p_runs = []
    for sd in range(8):
        rng = np.random.default_rng(7100 + sd)
        up, vp = gen_boosted_poisson_1p1d(rng, rho_tx)
        p_runs.append(eval_1p1d_links_and_bd2(up, vp, rho_tx, eps=0.08))
    p_mvx0 = float(np.mean([r["mean_abs_vx"] for r in p_runs]))
    p_svx0 = float(np.mean([r["mean_sgn_vx"] for r in p_runs]))
    p_cx20 = float(np.mean([r["cx2"] for r in p_runs]))
    p_se_vx = float(np.std([r["mean_abs_vx"] for r in p_runs]) / math.sqrt(8.0))
    for k in ks:
        rows.append({
            "exp": "F1C_boost_tradeoff", "window": "poisson_1p1d_null",
            "k_boost": float(k), "eta": k * ETA_1, "v_over_c": math.tanh(k * ETA_1), "r_perp": 0.0,
            "n_points": float(np.mean([r["n_pts"] for r in p_runs])), "n_pred": rho_tx * 2.0,
            "frac_preserved_hyp": 1.0, "frac_preserved_box": 1.0, "phi_minus_k_theory": 1.0,
            "a_link": 0.0, "drift_dx_dt": p_svx0, "cx2_eff": p_cx20, "max_alg_err": p_se_vx,
            "notes": f"exact SO+(1,1) null, <|vx|>={p_mvx0:.4f}+-{p_se_vx:.4f}, cx2={p_cx20:.3f}",
        })

    configs: list[tuple[str, float, float | None]] = [
        ("box_W0_3", 3.0, box_w0),
        ("hyp_trunc_R6", 6.0, None),
        ("hyp_trunc_R12", 12.0, None),
        ("hyp_trunc_R24", 24.0, None),
    ]
    curves: dict[str, dict[str, list[float]]] = {}
    for label, rp, bw0 in configs:
        etas, a_links, drifts, cx2s = [], [], [], []
        mvx_0 = 0.0
        for k in ks:
            u, v = gen_boosted_golden_diamond(w_hyp=w_hyp, r_perp=rp, k_boost=k, rho_target_tx=rho_tx, box_w0=bw0)
            res = eval_1p1d_links_and_bd2(u, v, rho_tx, eps=0.08)
            if k == 0:
                mvx_0 = res["mean_abs_vx"]
            a_lnk = res["mean_abs_vx"] / max(1e-12, mvx_0) - 1.0
            etas.append(k * ETA_1)
            a_links.append(a_lnk)
            drifts.append(res["mean_sgn_vx"])
            cx2s.append(res["cx2"])
            enh = 1.0 if bw0 is not None else (1.0 + math.log((rp * rp) / w_hyp))
            rows.append({
                "exp": "F1C_boost_tradeoff", "window": label,
                "k_boost": float(k), "eta": k * ETA_1, "v_over_c": math.tanh(k * ETA_1), "r_perp": float(rp),
                "n_points": res["n_pts"], "n_pred": rho_tx * 2.0,
                "frac_preserved_hyp": 1.0 if bw0 is None else 0.0,
                "frac_preserved_box": float(PHI ** (-k)) if bw0 is not None else 0.0,
                "phi_minus_k_theory": enh, "a_link": a_lnk,
                "drift_dx_dt": res["mean_sgn_vx"], "cx2_eff": res["cx2"],
                "max_alg_err": abs(res["cx2"] - 1.0),
                "notes": f"<|vx|>={res['mean_abs_vx']:.4f}, enh={enh:.2f}, eta_cut={0.0 if bw0 is not None else math.log(rp/math.sqrt(w_hyp)):.2f}",
            })
        curves[label] = {"eta": etas, "a_link": a_links, "drift": drifts, "cx2": cx2s}
    return {"curves": curves, "poisson": {"mvx": p_mvx0, "se": p_se_vx, "cx2": p_cx20}}, rows


# ---------------------------------------------------------------------------
# G3: Fibonacci Product Shear, (2,4,5) Coxeter H^2 & Smeared BD2 Rescue
# ---------------------------------------------------------------------------
def fibonacci_word_coords(n_gen: int = 11) -> np.ndarray:
    """Symmetric 1D Fibonacci substitution coords (``L -> LS, S -> L``, lengths ``phi, 1``)."""
    w = "L"
    for _ in range(n_gen):
        w = "".join("LS" if ch == "L" else "L" for ch in w)
    lens = np.array([PHI if ch == "L" else 1.0 for ch in w], dtype=np.float64)
    coords = np.concatenate([[0.0], np.cumsum(lens)])
    coords -= coords[len(coords) // 2]
    return coords


def run_g3a_fibonacci_product() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """1+1D Fibonacci inflation-deflation product tiling boost-shear test."""
    u_base = fibonacci_word_coords(n_gen=10)
    mean_sp = float(np.mean(np.diff(u_base)))
    s = math.sqrt((2.0 / (mean_sp * mean_sp)) / 600.0)
    u_s = u_base * s
    v_s = u_base * s

    rows: list[dict[str, Any]] = []
    a_links, cx2s, etas = [], [], []
    mvx0 = 0.0
    for k in (0, 1, 2, 3):
        uu = u_s * (PHI ** k)
        vv = v_s * (PHI ** (-k))
        U, V = np.meshgrid(uu[np.abs(uu) <= 1.0], vv[np.abs(vv) <= 1.0], indexing="ij")
        res = eval_1p1d_links_and_bd2(U.ravel(), V.ravel(), rho_tx=600.0, eps=0.08)
        if k == 0:
            mvx0 = res["mean_abs_vx"]
        a_lnk = res["mean_abs_vx"] / max(1e-12, mvx0) - 1.0
        a_links.append(a_lnk)
        cx2s.append(res["cx2"])
        etas.append(k * ETA_1)
        rows.append({
            "exp": "G3A_fib_product", "system": "Fib_LxS_product", "param_val": float(k),
            "eta": k * ETA_1, "eps_smear": 0.08, "n_points": res["n_pts"],
            "metric_1": a_lnk, "metric_2": res["mean_sgn_vx"], "metric_3": res["cx2"],
            "metric_4": mean_sp, "inv_err": abs(res["cx2"] - 1.0),
            "notes": f"finite Delone density; boost shears L/S aspect ratio (A_link={a_lnk:+.3f})",
        })
    return {"eta": etas, "a_link": a_links, "cx2": cx2s}, rows


def run_g3b_hyperbolic_coxeter_245() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Exact ``(2, 4, 5)`` hyperbolic Coxeter reflection group in ``O^+(2, 1)`` on Milne ``H^2``."""
    G = np.array([
        [1.0, 0.0, -0.5 * PHI],
        [0.0, 1.0, -1.0 / math.sqrt(2.0)],
        [-0.5 * PHI, -1.0 / math.sqrt(2.0), 1.0],
    ], dtype=np.float64)
    ew, U = np.linalg.eigh(G)
    assert ew[0] < 0.0 and ew[1] > 0.0 and ew[2] > 0.0
    V = U * np.sqrt(np.abs(ew))[None, :]
    eta_m = np.diag([-1.0, 1.0, 1.0])
    Rs = [np.eye(3) - 2.0 * np.outer(V[i], eta_m @ V[i]) for i in range(3)]
    max_orth = max(float(np.max(np.abs(R.T @ eta_m @ R - eta_m))) for R in Rs)
    max_rel = max(
        float(np.max(np.abs(np.linalg.matrix_power(Rs[0] @ Rs[1], 2) - np.eye(3)))),
        float(np.max(np.abs(np.linalg.matrix_power(Rs[1] @ Rs[2], 4) - np.eye(3)))),
        float(np.max(np.abs(np.linalg.matrix_power(Rs[0] @ Rs[2], 5) - np.eye(3)))),
    )
    assert max_orth < 1e-13 and max_rel < 1e-12

    _, _, Vh = np.linalg.svd(V[:2] @ eta_m)
    p0 = Vh[2]
    if p0[0] < 0.0:
        p0 = -p0
    p0 /= math.sqrt(p0[0] ** 2 - p0[1] ** 2 - p0[2] ** 2)

    t_cap = 12.0
    pts_l = [p0]
    seen = {tuple(np.round(p0, 6))}
    queue = [0]
    while queue and len(pts_l) < 1500:
        p = pts_l[queue.pop(0)]
        for R in Rs:
            q = R @ p
            if q[0] > t_cap or q[0] < 0.99:
                continue
            ky = tuple(np.round(q, 6))
            if ky not in seen:
                seen.add(ky)
                pts_l.append(q)
                queue.append(len(pts_l) - 1)
    pts = np.asarray(pts_l, dtype=np.float64)
    inner = -(pts @ eta_m @ pts.T)
    np.fill_diagonal(inner, 1e9)
    d_nn = float(np.median(np.min(inner, axis=1)))
    interior = np.where(pts[:, 0] <= 4.5)[0]
    degs = np.sum(np.abs(inner[interior] - d_nn) < 1e-3, axis=1)
    deg_min, deg_max = int(np.min(degs)), int(np.max(degs))
    assert deg_min == deg_max and deg_min >= 2

    g_prop = Rs[0] @ Rs[1] @ Rs[2] @ Rs[0]
    core_idx = np.where(pts[:, 0] <= 3.0)[0]
    eta_cox = math.acosh(max(1.0, float((g_prop @ np.array([1.0, 0.0, 0.0]))[0])))
    n_test = int(np.sum([(g_prop @ pts[i])[0] <= t_cap for i in core_idx]))
    boost_hits = sum(
        1 for i in core_idx
        if (g_prop @ pts[i])[0] <= t_cap and tuple(np.round(g_prop @ pts[i], 6)) in seen
    )
    assert boost_hits == n_test

    rows: list[dict[str, Any]] = [{
        "exp": "G3B_coxeter_245_H2", "system": "Gamma_245_Oplus21", "param_val": float(pts.shape[0]),
        "eta": eta_cox, "eps_smear": 0.0, "n_points": float(n_test),
        "metric_1": float(deg_min), "metric_2": float(deg_max), "metric_3": float(boost_hits / max(1, n_test)),
        "metric_4": math.acosh(max(1.0, d_nn)), "inv_err": max(max_orth, max_rel),
        "notes": f"miss=0, exact const deg={deg_min} on H^2 (zero BHS blowup!), eta_boost={eta_cox:.3f}",
    }]
    trans_errs = []
    dts = (0.0, 0.05, 0.10, 0.25, 0.50)
    for dt_sh in dts:
        p_sh = pts[interior].copy()
        p_sh[:, 0] += dt_sh
        taus_sh = np.sqrt(np.maximum(1e-12, p_sh[:, 0] ** 2 - p_sh[:, 1] ** 2 - p_sh[:, 2] ** 2))
        spread = float((np.max(taus_sh) - np.min(taus_sh)) / np.mean(taus_sh))
        trans_errs.append(spread)
        rows.append({
            "exp": "G3B_translation_price", "system": "Milne_shell_shift", "param_val": float(dt_sh),
            "eta": 0.0, "eps_smear": 0.0, "n_points": float(interior.size),
            "metric_1": spread, "metric_2": float(np.mean(taus_sh)), "metric_3": float(np.std(taus_sh)),
            "metric_4": float(np.max(taus_sh) - np.min(taus_sh)), "inv_err": spread,
            "notes": f"Flat shift t->t+{dt_sh:.2f} breaks Milne shell tau=1 invariance by {100*spread:.2f}%",
        })
    return {
        "pts": pts, "interior": interior, "deg": deg_min, "eta_cox": eta_cox,
        "dts": list(dts), "trans_errs": trans_errs, "d_nn_hyp": math.acosh(max(1.0, d_nn)),
    }, rows


def run_g3c_smeared_bd2_rescue(
    n_poisson_seeds: int = 6,
    seed_base: int = 8300,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Proper-time-smeared covariant ``B^(2)_eps`` rescue test on truncated golden QC vs. Poisson."""
    rho_tx = 600.0
    w_hyp = 0.5
    eps_list = (0.08, 0.04, 0.02, 0.01)
    configs = [
        ("box_W0_3", 3.0, 3.0),
        ("hyp_trunc_R6", 6.0, None),
        ("hyp_trunc_R12", 12.0, None),
        ("hyp_trunc_R24", 24.0, None),
    ]
    rows: list[dict[str, Any]] = []
    cx2_curves: dict[str, list[float]] = {}

    p_cx2 = []
    for eps in eps_list:
        vals = []
        for sd in range(n_poisson_seeds):
            rng = np.random.default_rng(seed_base + sd + int(round(eps * 1000)))
            up, vp = gen_boosted_poisson_1p1d(rng, rho_tx)
            vals.append(eval_1p1d_links_and_bd2(up, vp, rho_tx, eps=eps)["cx2"])
        mv = float(np.mean(vals))
        se = float(np.std(vals) / math.sqrt(n_poisson_seeds))
        p_cx2.append(mv)
        rows.append({
            "exp": "G3C_smeared_bd2", "system": "poisson_1p1d_null", "param_val": 0.0,
            "eta": 0.0, "eps_smear": float(eps), "n_points": rho_tx * 2.0,
            "metric_1": mv, "metric_2": se, "metric_3": 0.0, "metric_4": 1.0, "inv_err": abs(mv - 1.0),
            "notes": f"Poisson null ({n_poisson_seeds} seeds) smeared BD2 cx2={mv:.3f}+-{se:.3f}",
        })
    cx2_curves["poisson_1p1d_null"] = p_cx2

    for label, rp, bw0 in configs:
        cl = []
        for eps in eps_list:
            u, v = gen_boosted_golden_diamond(w_hyp=w_hyp, r_perp=rp, k_boost=1, rho_target_tx=rho_tx, box_w0=bw0)
            res = eval_1p1d_links_and_bd2(u, v, rho_tx, eps=eps)
            cl.append(res["cx2"])
            rows.append({
                "exp": "G3C_smeared_bd2", "system": label, "param_val": float(rp),
                "eta": ETA_1, "eps_smear": float(eps), "n_points": res["n_pts"],
                "metric_1": res["cx2"], "metric_2": res["bt2"], "metric_3": res["bx2"],
                "metric_4": 1.0 / math.sqrt(eps), "inv_err": abs(res["cx2"] - 1.0),
                "notes": f"k=1 (eta={ETA_1:.3f}), l_smear/ell={1.0/math.sqrt(eps):.1f}, cx2={res['cx2']:.3f}",
            })
        cx2_curves[label] = cl
    return {"eps_list": list(eps_list), "cx2_curves": cx2_curves}, rows


__all__ = [
    "ETA_1",
    "PHI",
    "PHI_BAR",
    "SQRT5",
    "apply_golden_boost_int",
    "build_golden_window_points",
    "eval_1p1d_links_and_bd2",
    "fibonacci_word_coords",
    "gen_1d_golden_pairs",
    "gen_boosted_golden_diamond",
    "gen_boosted_poisson_1p1d",
    "run_f1a_exact_boost_invariance",
    "run_f1b_local_density_divergence",
    "run_f1c_finite_cutoff_tradeoff",
    "run_g3a_fibonacci_product",
    "run_g3b_hyperbolic_coxeter_245",
    "run_g3c_smeared_bd2_rescue",
]
