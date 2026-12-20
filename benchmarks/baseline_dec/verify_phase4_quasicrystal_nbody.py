r"""Phase 4 headless verification: live variational N-body dynamics on 6D -> 3D quasicrystal."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.constants import BURKERT_PC_OVER_PCAP
from core.quasicrystal_6d3d import IcosahedralQuasicrystal6D3D
from engines.quasicrystal_nbody import QuasicrystalVariationalNBody

PROF_EDGES: np.ndarray = np.geomspace(0.35, 5.5, 15)


def _radial_density_profile(
    pos: np.ndarray, m_part: float, center: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute binned radial number counts and density relative to halo COM."""
    cen = pos.mean(axis=0) if center is None else np.asarray(center, dtype=np.float64)
    r = np.linalg.norm(pos - cen, axis=1)
    counts, _ = np.histogram(r, bins=PROF_EDGES)
    vols = (4.0 / 3.0) * np.pi * (PROF_EDGES[1:] ** 3 - PROF_EDGES[:-1] ** 3)
    rho = counts.astype(np.float64) * float(m_part) / vols
    r_mid = np.sqrt(PROF_EDGES[:-1] * PROF_EDGES[1:])
    return r_mid, rho, counts


def _run_4b_worker(args: tuple[object, ...]) -> dict[str, object]:
    """Execute one 15-t_cross NFW core-carving run on the R_phys=10.5 quasicrystal."""
    (
        model_name,
        alpha,
        steps_per_cross,
        pos0,
        vel0,
        m_p,
        pN0,
        j_cap,
        t_cross,
        r_half0,
        n_core0,
        K0,
    ) = args

    t_start = time.perf_counter()
    qc = IcosahedralQuasicrystal6D3D.build_patch(R_phys=10.5)
    eng = QuasicrystalVariationalNBody(qc)

    pos = np.asarray(pos0, dtype=np.float64).copy()
    vel = np.asarray(vel0, dtype=np.float64).copy()
    m_arr = np.asarray(m_p, dtype=np.float64)

    n_cross = 15
    n_steps = n_cross * int(steps_per_cross)
    dt = float(t_cross) / float(steps_per_cross)

    acc, p_n, p_t, w_g, md, n_ov, res0, it0 = eng.step_field(
        pos, m_arr, j_cap=float(j_cap), alpha=float(alpha), pN_prev=pN0, pT_prev=pN0, tol=1e-10
    )
    e0 = 0.5 * float(np.sum(m_arr[:, None] * vel * vel)) + w_g

    t_arr = np.zeros(n_steps + 1, dtype=np.float64)
    md_arr = np.zeros(n_steps + 1, dtype=np.float64)
    n_over_arr = np.zeros(n_steps + 1, dtype=np.int32)
    de_arr = np.zeros(n_steps + 1, dtype=np.float64)
    res_arr = np.zeros(n_steps + 1, dtype=np.float64)
    it_arr = np.zeros(n_steps + 1, dtype=np.int32)

    md_arr[0] = md / float(j_cap)
    n_over_arr[0] = n_ov
    res_arr[0] = res0
    it_arr[0] = it0
    n_bounces = 0

    for step in range(1, n_steps + 1):
        acc, p_n, p_t, w_g, md, n_ov, rel_res, iters, bnc = eng.kdk_step_self_consistent(
            pos,
            vel,
            acc,
            m_arr,
            dt=dt,
            j_cap=float(j_cap),
            alpha=float(alpha),
            pN_prev=p_n,
            pT_prev=p_t,
            tol=1e-9,
        )
        n_bounces += bnc
        k_now = 0.5 * float(np.sum(m_arr[:, None] * vel * vel))
        t_arr[step] = float(step) / float(steps_per_cross)
        md_arr[step] = md / float(j_cap)
        n_over_arr[step] = n_ov
        de_arr[step] = abs(k_now + w_g - e0) / float(K0)
        res_arr[step] = rel_res
        it_arr[step] = iters

    com = pos.mean(axis=0)
    r_final = np.linalg.norm(pos - com, axis=1)
    core_ratio = float(np.count_nonzero(r_final < 1.2)) / float(n_core0)
    rh_ratio = float(np.median(r_final)) / float(r_half0)
    settled_slice = slice(int(0.6 * len(md_arr)), None)

    r_mid, rho_bin, counts = _radial_density_profile(pos, float(m_arr[0]), center=com)
    runtime_s = float(time.perf_counter() - t_start)

    return {
        "model": model_name,
        "alpha": float(alpha),
        "steps_per_cross": int(steps_per_cross),
        "settled_max_dPhi_over_jcap": float(np.mean(md_arr[settled_slice])),
        "final_max_dPhi_over_jcap": float(md_arr[-1]),
        "final_N_over_edges": int(n_over_arr[-1]),
        "core_ratio": core_ratio,
        "r_half_final_over_init": rh_ratio,
        "energy_drift_over_K0": float(np.max(de_arr)),
        "mean_pcg_res": float(np.mean(res_arr[1:])),
        "mean_pcg_iters": float(np.mean(it_arr[1:])),
        "n_wall_bounces": int(n_bounces),
        "runtime_s": runtime_s,
        "t_over_tcross": t_arr,
        "max_dPhi_over_jcap": md_arr,
        "N_over_edges_ts": n_over_arr,
        "dE_over_K0": de_arr,
        "r_mid": r_mid,
        "rho_bin": rho_bin,
        "counts": counts,
    }


def _run_4c_worker(args: tuple[object, ...]) -> dict[str, object]:
    """Execute one supersonic two-halo merger on the R_phys=11.0 quasicrystal."""
    (
        model_name,
        alpha,
        pos0,
        vel0,
        m_all,
        n_each,
        j_cap,
        T_coll,
        n_steps,
        r_half_init,
    ) = args

    t_start = time.perf_counter()
    qc = IcosahedralQuasicrystal6D3D.build_patch(R_phys=11.0)
    eng = QuasicrystalVariationalNBody(qc)

    pos = np.asarray(pos0, dtype=np.float64).copy()
    vel = np.asarray(vel0, dtype=np.float64).copy()
    m_arr = np.asarray(m_all, dtype=np.float64)
    n1 = int(n_each)
    dt = float(T_coll) / float(n_steps)

    acc, p_n, p_t, w_g, md, n_ov, res0, it0 = eng.step_field(
        pos, m_arr, j_cap=float(j_cap), alpha=float(alpha), tol=1e-10
    )
    k0 = 0.5 * float(np.sum(m_arr[:, None] * vel * vel))
    e0 = k0 + w_g

    t_arr = np.zeros(n_steps + 1, dtype=np.float64)
    dx_med_arr = np.zeros(n_steps + 1, dtype=np.float64)
    dx_com_arr = np.zeros(n_steps + 1, dtype=np.float64)
    md_arr = np.zeros(n_steps + 1, dtype=np.float64)
    n_over_arr = np.zeros(n_steps + 1, dtype=np.int32)
    de_arr = np.zeros(n_steps + 1, dtype=np.float64)
    res_arr = np.zeros(n_steps + 1, dtype=np.float64)
    it_arr = np.zeros(n_steps + 1, dtype=np.int32)

    dx_med_arr[0] = float(np.median(pos[:n1, 0]) - np.median(pos[n1:, 0]))
    dx_com_arr[0] = float(np.mean(pos[:n1, 0]) - np.mean(pos[n1:, 0]))
    md_arr[0] = md / float(j_cap)
    n_over_arr[0] = n_ov
    res_arr[0] = res0
    it_arr[0] = it0
    n_bounces = 0

    for step in range(1, n_steps + 1):
        acc, p_n, p_t, w_g, md, n_ov, rel_res, iters, bnc = eng.kdk_step_self_consistent(
            pos,
            vel,
            acc,
            m_arr,
            dt=dt,
            j_cap=float(j_cap),
            alpha=float(alpha),
            pN_prev=p_n,
            pT_prev=p_t,
            tol=1e-9,
        )
        n_bounces += bnc
        k_now = 0.5 * float(np.sum(m_arr[:, None] * vel * vel))
        t_arr[step] = float(step) / float(n_steps)
        dx_med_arr[step] = float(np.median(pos[:n1, 0]) - np.median(pos[n1:, 0]))
        dx_com_arr[step] = float(np.mean(pos[:n1, 0]) - np.mean(pos[n1:, 0]))
        md_arr[step] = md / float(j_cap)
        n_over_arr[step] = n_ov
        de_arr[step] = abs(k_now + w_g - e0) / k0
        res_arr[step] = rel_res
        it_arr[step] = iters

    p1 = pos[:n1]
    p2 = pos[n1:]
    c1_f = np.median(p1, axis=0)
    c2_f = np.median(p2, axis=0)
    rh1 = float(np.median(np.linalg.norm(p1 - c1_f, axis=1)))
    rh2 = float(np.median(np.linalg.norm(p2 - c2_f, axis=1)))
    rh_ratio = 0.5 * (rh1 + rh2) / float(r_half_init)
    runtime_s = float(time.perf_counter() - t_start)

    return {
        "model": model_name,
        "alpha": float(alpha),
        "dx_init": float(dx_med_arr[0]),
        "dx_final": float(dx_med_arr[-1]),
        "dx_com_final": float(dx_com_arr[-1]),
        "peak_max_dPhi_over_jcap": float(np.max(md_arr)),
        "peak_N_over_edges": int(np.max(n_over_arr)),
        "r_half_final_over_init": rh_ratio,
        "energy_drift_over_K0": float(np.max(de_arr)),
        "mean_pcg_res": float(np.mean(res_arr[1:])),
        "mean_pcg_iters": float(np.mean(it_arr[1:])),
        "n_wall_bounces": int(n_bounces),
        "runtime_s": runtime_s,
        "t_over_Tcoll": t_arr,
        "dx_med": dx_med_arr,
        "dx_com": dx_com_arr,
        "max_dPhi_over_jcap": md_arr,
        "N_over_edges_ts": n_over_arr,
        "dE_over_K0": de_arr,
    }


def run_experiment_4a(
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Verify exact Wendland variational forces and 3-orbit Keplerian glider on R=9.5."""
    print("=" * 78)
    print("PHASE 4 VERIFICATION: LIVE N-BODY DYNAMICS ON 6D -> 3D QUASICRYSTAL")
    print("=" * 78)

    qc = IcosahedralQuasicrystal6D3D.build_patch(R_phys=9.5)
    assert qc.N_sites == 5481, f"Expected 5481 sites at R_phys=9.5, got {qc.N_sites}"
    eng = QuasicrystalVariationalNBody(qc)
    assert eng.min_dist_to_k_neigh > eng.h_kern
    assert np.allclose(qc.pos_3d[0], 0.0)

    audit_rows: list[dict[str, object]] = []

    # 4A-1: Fixed-potential gradient check
    rho0 = np.zeros(qc.N_sites, dtype=np.float64)
    rho0[0] = 1.0
    phi_central, res_c, it_c = eng.solve_graph_pcg(-rho0, tol=1e-13, max_iter=500)
    assert res_c < 1e-11, f"Central point-mass PCG residual too high: {res_c}"

    x0 = np.array([[2.3, -1.7, 0.9]], dtype=np.float64)
    rho_chk, cache0 = eng.deposit_and_cache(x0, np.array([1.0], dtype=np.float64))
    assert abs(float(rho_chk.sum()) - 1.0) < 1e-14, "Partition-of-Unity mass conservation failed"
    acc0 = eng.eval_variational_accel(phi_central, cache0)[0]

    eps = 1e-6
    acc_fd = np.zeros(3, dtype=np.float64)
    for ax in range(3):
        xp = x0.copy()
        xp[0, ax] += eps
        xm = x0.copy()
        xm[0, ax] -= eps
        _, cp = eng.deposit_and_cache(xp, np.array([1.0], dtype=np.float64))
        _, cm = eng.deposit_and_cache(xm, np.array([1.0], dtype=np.float64))
        up = float(eng.eval_potential_at_particles(phi_central, cp)[0])
        um = float(eng.eval_potential_at_particles(phi_central, cm)[0])
        acc_fd[ax] = -(up - um) / (2.0 * eps)

    rel_4a1 = float(np.linalg.norm(acc0 - acc_fd) / np.linalg.norm(acc_fd))
    assert rel_4a1 < 1e-8, f"4A-1 fixed-potential FD rel_err={rel_4a1:.3e} >= 1e-8"
    audit_rows.append(
        {
            "test": "4A-1_fixed_potential_fd",
            "alpha": 0.0,
            "rel_err_max": rel_4a1,
            "dE_max_over_K0": 0.0,
            "dL_max_over_L0": 0.0,
            "r_min_or_N_over": float(it_c),
            "r_max_or_tol": res_c,
            "eccentricity": 0.0,
            "notes": f"min_d40={eng.min_dist_to_k_neigh:.4f}",
        }
    )

    # 4A-2: Self-consistent 40-body per-edge Born-Infeld variational check
    rng = np.random.default_rng(123)
    pos40 = np.clip(rng.normal(0.0, 1.5, size=(40, 3)), -3.5, 3.5)
    m40 = np.full(40, 1.0 / 40.0, dtype=np.float64)
    _, _, _, _, max_d0, _, _, _ = eng.step_field(
        pos40, m40, j_cap=1e9, alpha=0.0, tol=1e-13, max_iter=500
    )
    j_cap_4a2 = 0.45 * max_d0
    max_4a2_err = 0.0

    for alpha in (0.0, 1.0, BURKERT_PC_OVER_PCAP):
        acc_an, _, _, _, _, n_ov, res_sc, _ = eng.step_field(
            pos40, m40, j_cap=j_cap_4a2, alpha=alpha, tol=1e-13, max_iter=500
        )
        assert n_ov > 0 and res_sc < 1e-11
        p_errs: list[float] = []
        for pid in (0, 13, 27):
            fd_a = np.zeros(3, dtype=np.float64)
            for ax in range(3):
                pp = pos40.copy()
                pp[pid, ax] += eps
                pm = pos40.copy()
                pm[pid, ax] -= eps
                _, _, _, wp, _, _, _, _ = eng.step_field(
                    pp, m40, j_cap=j_cap_4a2, alpha=alpha, tol=1e-13, max_iter=500
                )
                _, _, _, wm, _, _, _, _ = eng.step_field(
                    pm, m40, j_cap=j_cap_4a2, alpha=alpha, tol=1e-13, max_iter=500
                )
                fd_a[ax] = -(wp - wm) / (2.0 * eps * m40[pid])
            p_errs.append(float(np.linalg.norm(acc_an[pid] - fd_a) / np.linalg.norm(fd_a)))

        err_al = max(p_errs)
        max_4a2_err = max(max_4a2_err, err_al)
        assert err_al < 1e-6, f"4A-2 alpha={alpha} FD rel_err={err_al:.3e} >= 1e-6"
        audit_rows.append(
            {
                "test": f"4A-2_40body_BI_alpha_{alpha:.5f}",
                "alpha": float(alpha),
                "rel_err_max": err_al,
                "dE_max_over_K0": 0.0,
                "dL_max_over_L0": 0.0,
                "r_min_or_N_over": float(n_ov),
                "r_max_or_tol": res_sc,
                "eccentricity": 0.0,
                "notes": "pids=(0,13,27)_central_FD",
            }
        )

    # 4A-3: 3-orbit Keplerian glider (600 KDK steps)
    r0 = 3.5
    pos_g = np.array([[r0, 0.0, 0.0]], dtype=np.float64)
    _, cg0 = eng.deposit_and_cache(pos_g, np.array([1.0], dtype=np.float64))
    acc_g = eng.eval_variational_accel(phi_central, cg0)
    a_r = -float(acc_g[0, 0])
    v_c = float(np.sqrt(r0 * abs(a_r)))
    t_orb = 2.0 * np.pi * r0 / v_c
    n_steps = 600
    dt = 3.0 * t_orb / float(n_steps)
    vel_g = np.array([[0.0, v_c, 0.0]], dtype=np.float64)

    u0 = float(eng.eval_potential_at_particles(phi_central, cg0)[0])
    k0 = 0.5 * float(np.sum(vel_g * vel_g))
    e0 = k0 + u0
    l0 = float(np.linalg.norm(np.cross(pos_g[0], vel_g[0])))

    traj_rows: list[dict[str, float | int]] = [
        {
            "step": 0,
            "t": 0.0,
            "t_over_Torb": 0.0,
            "x": float(pos_g[0, 0]),
            "y": float(pos_g[0, 1]),
            "z": float(pos_g[0, 2]),
            "r": r0,
            "vx": float(vel_g[0, 0]),
            "vy": float(vel_g[0, 1]),
            "vz": float(vel_g[0, 2]),
            "K": k0,
            "U": u0,
            "E": e0,
            "L": l0,
            "dE_over_K0": 0.0,
            "dL_over_L0": 0.0,
        }
    ]

    for step in range(1, n_steps + 1):
        acc_g, phi_bar, _ = eng.kdk_step_fixed_potential(
            pos_g, vel_g, acc_g, phi_central, dt
        )
        k_now = 0.5 * float(np.sum(vel_g * vel_g))
        u_now = float(phi_bar[0])
        e_now = k_now + u_now
        l_now = float(np.linalg.norm(np.cross(pos_g[0], vel_g[0])))
        r_now = float(np.linalg.norm(pos_g[0]))
        traj_rows.append(
            {
                "step": step,
                "t": step * dt,
                "t_over_Torb": (step * dt) / t_orb,
                "x": float(pos_g[0, 0]),
                "y": float(pos_g[0, 1]),
                "z": float(pos_g[0, 2]),
                "r": r_now,
                "vx": float(vel_g[0, 0]),
                "vy": float(vel_g[0, 1]),
                "vz": float(vel_g[0, 2]),
                "K": k_now,
                "U": u_now,
                "E": e_now,
                "L": l_now,
                "dE_over_K0": abs(e_now - e0) / k0,
                "dL_over_L0": abs(l_now - l0) / l0,
            }
        )

    df_traj = pd.DataFrame(traj_rows)
    r_min = float(df_traj["r"].min())
    r_max = float(df_traj["r"].max())
    ecc = (r_max - r_min) / (r_max + r_min)
    de_max_k0 = float(df_traj["dE_over_K0"].max())
    dl_max_l0 = float(df_traj["dL_over_L0"].max())
    assert de_max_k0 < 5e-3, f"Glider energy drift {de_max_k0:.3e} >= 5e-3"

    audit_rows.append(
        {
            "test": "4A-3_3orbit_kepler_glider",
            "alpha": 0.0,
            "rel_err_max": rel_4a1,
            "dE_max_over_K0": de_max_k0,
            "dL_max_over_L0": dl_max_l0,
            "r_min_or_N_over": r_min,
            "r_max_or_tol": r_max,
            "eccentricity": ecc,
            "notes": f"v_c={v_c:.5f},T_orb={t_orb:.2f},600_KDK",
        }
    )

    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(out_dir / "phase4_variational_and_orbit_audit.csv", index=False)
    df_traj.to_csv(out_dir / "phase4_glider_orbit_trajectory.csv", index=False)

    print("\n[4A] Variational Derivative & 3-Orbit Keplerian Glider Audit (R_phys = 9.5, 5,481 sites)")
    print(df_audit.to_string(index=False))

    slab = qc.pos_3d[np.abs(qc.pos_3d[:, 2]) < 0.6, :2]
    info_4a = {
        "rel_4a1": rel_4a1,
        "max_4a2_err": max_4a2_err,
        "dE_max_over_K0": de_max_k0,
        "dL_max_over_L0": dl_max_l0,
        "ecc": ecc,
        "r_min": r_min,
        "r_max": r_max,
        "slab_xy": slab,
        "N_sites": qc.N_sites,
    }
    return df_audit, df_traj, info_4a


def _build_nfw_halo_4b() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, int, float, np.ndarray, np.ndarray, np.ndarray
]:
    """Build deterministic Jeans-virialized NFW halo on the R_phys=10.5 quasicrystal."""
    qc = IcosahedralQuasicrystal6D3D.build_patch(R_phys=10.5)
    assert qc.N_sites == 7523, f"Expected 7523 sites at R_phys=10.5, got {qc.N_sites}"
    eng = QuasicrystalVariationalNBody(qc)
    assert eng.min_dist_to_k_neigh > eng.h_kern

    n_part = 2500
    r_s = 1.2
    r_cut = 4.8
    m_tot = 1.0
    rng = np.random.default_rng(50)

    r_grid = np.linspace(1e-4, r_cut, 5000)
    x_g = r_grid / r_s
    m_norm = np.log(1.0 + x_g) - x_g / (1.0 + x_g)
    m_norm /= m_norm[-1]
    r_part = np.interp(rng.random(n_part), m_norm, r_grid)

    cos_th = 2.0 * rng.random(n_part) - 1.0
    sin_th = np.sqrt(1.0 - cos_th * cos_th)
    az = 2.0 * np.pi * rng.random(n_part)
    pos0 = np.column_stack(
        [r_part * sin_th * np.cos(az), r_part * sin_th * np.sin(az), r_part * cos_th]
    )
    pos0 -= pos0.mean(axis=0)
    m_p = np.full(n_part, m_tot / float(n_part), dtype=np.float64)

    r_j = np.geomspace(1e-3, r_cut, 2000)
    xj = r_j / r_s
    rho_j = 1.0 / (xj * (1.0 + xj) ** 2)
    m_j = np.log(1.0 + xj) - xj / (1.0 + xj)
    integ = rho_j * m_j / (r_j * r_j)
    trap = 0.5 * (integ[:-1] + integ[1:]) * np.diff(r_j)
    i_r = np.zeros_like(r_j)
    i_r[:-1] = np.cumsum(trap[::-1])[::-1]
    sig_r = np.sqrt(np.maximum(i_r / rho_j, 0.0))

    r_act = np.linalg.norm(pos0, axis=1)
    vel0 = rng.normal(0.0, 1.0, size=(n_part, 3)) * np.interp(r_act, r_j, sig_r)[:, None]
    vel0 -= vel0.mean(axis=0)

    acc0, p_n0, _, _, max_d0, _, _, _ = eng.step_field(
        pos0, m_p, j_cap=1e9, alpha=0.0, tol=1e-11
    )
    w_vir = float(np.sum(m_p[:, None] * pos0 * acc0))
    k_raw = 0.5 * float(np.sum(m_p[:, None] * vel0 * vel0))
    vel0 *= np.sqrt(max(-0.5 * w_vir / k_raw, 1e-12))

    k0 = 0.5 * float(np.sum(m_p[:, None] * vel0 * vel0))
    v_rms = float(np.sqrt(2.0 * k0 / m_tot))
    r_half0 = float(np.median(r_act))
    t_cross = 2.0 * r_half0 / v_rms
    n_core0 = int(np.count_nonzero(r_act < 1.2))
    j_cap = 0.55 * max_d0

    r_mid0, rho0, cnt0 = _radial_density_profile(pos0, float(m_p[0]), center=np.zeros(3))
    print(
        f"\n[4B] Initial NFW Halo (N={n_part}, 7,523 sites): r_half0={r_half0:.4f}, "
        f"t_cross={t_cross:.3f}, max_d0/j_cap={max_d0 / j_cap:.4f}, 2K/|W_vir|={2 * k0 / abs(w_vir):.4f}"
    )
    return pos0, vel0, m_p, p_n0, j_cap, t_cross, r_half0, n_core0, k0, r_mid0, rho0, cnt0


def run_experiment_4b(
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, dict[str, object]], np.ndarray, np.ndarray]:
    """Run 3 parallel live NFW core-carving simulations on R_phys=10.5 quasicrystal."""
    pos0, vel0, m_p, p_n0, j_cap, t_cross, r_half0, n_core0, k0, r_mid0, rho0, cnt0 = (
        _build_nfw_halo_4b()
    )

    specs = [
        ("QC Linear Control (alpha = 0.0)", 0.0, 25),
        ("QC Per-Edge Born-Infeld Wall (alpha = 8.12077)", BURKERT_PC_OVER_PCAP, 25),
        ("QC Per-Edge Born-Infeld Wall (alpha = 16.0)", 16.0, 40),
    ]
    tasks = [
        (name, alpha, spc, pos0, vel0, m_p, p_n0, j_cap, t_cross, r_half0, n_core0, k0)
        for name, alpha, spc in specs
    ]

    with ProcessPoolExecutor(max_workers=3) as pool:
        outputs = list(pool.map(_run_4b_worker, tasks))

    res_map = {o["model"]: o for o in outputs}
    ctrl = res_map["QC Linear Control (alpha = 0.0)"]
    bi8 = res_map["QC Per-Edge Born-Infeld Wall (alpha = 8.12077)"]
    bi16 = res_map["QC Per-Edge Born-Infeld Wall (alpha = 16.0)"]

    for o in outputs:
        assert float(o["energy_drift_over_K0"]) < 0.02, (
            f"{o['model']} dE/K0={o['energy_drift_over_K0']:.4f} >= 0.02"
        )
        assert float(o["mean_pcg_res"]) < 1e-8, (
            f"{o['model']} mean_pcg_res={o['mean_pcg_res']:.3e} >= 1e-8"
        )

    assert float(ctrl["settled_max_dPhi_over_jcap"]) > 2.5
    assert float(ctrl["core_ratio"]) > 0.85

    for bi in (bi8, bi16):
        assert float(bi["settled_max_dPhi_over_jcap"]) < 1.45, (
            f"{bi['model']} settled max|dPhi|/j_cap={bi['settled_max_dPhi_over_jcap']:.4f} >= 1.45"
        )
        assert float(bi["core_ratio"]) < 0.60, (
            f"{bi['model']} core_ratio={bi['core_ratio']:.4f} >= 0.60"
        )
        assert int(bi["final_N_over_edges"]) < int(ctrl["final_N_over_edges"])

    sum_cols = [
        "model",
        "alpha",
        "steps_per_cross",
        "settled_max_dPhi_over_jcap",
        "final_max_dPhi_over_jcap",
        "final_N_over_edges",
        "core_ratio",
        "r_half_final_over_init",
        "energy_drift_over_K0",
        "mean_pcg_res",
        "mean_pcg_iters",
        "n_wall_bounces",
        "runtime_s",
    ]
    df_sum = pd.DataFrame([{c: o[c] for c in sum_cols} for o in outputs])
    df_ts = pd.concat(
        [
            pd.DataFrame(
                {
                    "model": o["model"],
                    "alpha": o["alpha"],
                    "t_over_tcross": o["t_over_tcross"],
                    "max_dPhi_over_jcap": o["max_dPhi_over_jcap"],
                    "N_over_edges": o["N_over_edges_ts"],
                    "dE_over_K0": o["dE_over_K0"],
                }
            )
            for o in outputs
        ],
        ignore_index=True,
    )

    prof_frames = [
        pd.DataFrame(
            {
                "model": "Initial NFW (t = 0)",
                "r_mid": r_mid0,
                "rho": rho0,
                "counts": cnt0,
            }
        )
    ]
    for o in outputs:
        prof_frames.append(
            pd.DataFrame(
                {
                    "model": o["model"],
                    "r_mid": o["r_mid"],
                    "rho": o["rho_bin"],
                    "counts": o["counts"],
                }
            )
        )
    df_prof = pd.concat(prof_frames, ignore_index=True)

    df_sum.to_csv(out_dir / "phase4_qc_nbody_carving_summary.csv", index=False)
    df_ts.to_csv(out_dir / "phase4_qc_nbody_carving_timeseries.csv", index=False)
    df_prof.to_csv(out_dir / "phase4_qc_nbody_radial_profiles.csv", index=False)

    print("\n[4B] Live Quasicrystal N-Body NFW Core Carving Summary (15 t_cross)")
    print(df_sum.to_string(index=False))
    return df_sum, df_ts, df_prof, res_map, r_mid0, rho0


def _build_twin_burkert_4c() -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float, float, float]:
    """Construct two Jeans-virialized Burkert halos for supersonic collision on R=11.0."""
    qc = IcosahedralQuasicrystal6D3D.build_patch(R_phys=11.0)
    assert qc.N_sites == 8543, f"Expected 8543 sites at R_phys=11.0, got {qc.N_sites}"
    eng = QuasicrystalVariationalNBody(qc)
    assert eng.min_dist_to_k_neigh > eng.h_kern

    n_each = 1200
    r0 = 0.85
    r_cut = 2.6
    m_each = 0.5
    rng = np.random.default_rng(120)

    r_grid = np.linspace(1e-4, r_cut, 5000)
    xg = r_grid / r0
    m_norm = np.log(1.0 + xg) + 0.5 * np.log(1.0 + xg * xg) - np.arctan(xg)
    m_norm /= m_norm[-1]
    r_part = np.interp(rng.random(n_each), m_norm, r_grid)

    cos_th = 2.0 * rng.random(n_each) - 1.0
    sin_th = np.sqrt(1.0 - cos_th * cos_th)
    az = 2.0 * np.pi * rng.random(n_each)
    p1_rel = np.column_stack(
        [r_part * sin_th * np.cos(az), r_part * sin_th * np.sin(az), r_part * cos_th]
    )
    p1_rel -= p1_rel.mean(axis=0)
    m_one = np.full(n_each, m_each / float(n_each), dtype=np.float64)

    r_j = np.geomspace(1e-3, r_cut, 2000)
    xj = r_j / r0
    rho_j = 1.0 / ((1.0 + xj) * (1.0 + xj * xj))
    m_j = np.log(1.0 + xj) + 0.5 * np.log(1.0 + xj * xj) - np.arctan(xj)
    integ = rho_j * m_j / (r_j * r_j)
    trap = 0.5 * (integ[:-1] + integ[1:]) * np.diff(r_j)
    i_r = np.zeros_like(r_j)
    i_r[:-1] = np.cumsum(trap[::-1])[::-1]
    sig_r = np.sqrt(np.maximum(i_r / rho_j, 0.0))

    r_act = np.linalg.norm(p1_rel, axis=1)
    v1_rel = rng.normal(0.0, 1.0, size=(n_each, 3)) * np.interp(r_act, r_j, sig_r)[:, None]
    v1_rel -= v1_rel.mean(axis=0)

    acc1, _, _, _, md_single, _, _, _ = eng.step_field(
        p1_rel, m_one, j_cap=1e9, alpha=0.0, tol=1e-11
    )
    w_vir = float(np.sum(m_one[:, None] * p1_rel * acc1))
    k_raw = 0.5 * float(np.sum(m_one[:, None] * v1_rel * v1_rel))
    v1_rel *= np.sqrt(max(-0.5 * w_vir / k_raw, 1e-12))

    k_one = 0.5 * float(np.sum(m_one[:, None] * v1_rel * v1_rel))
    sig_1d = float(np.sqrt(2.0 * k_one / (3.0 * m_each)))
    r_half_init = float(np.median(r_act))
    j_cap = 1.05 * md_single

    # Verify isolated single halo sits cleanly below j_cap
    _, _, _, _, _, n_over_single, _, _ = eng.step_field(
        p1_rel, m_one, j_cap=j_cap, alpha=1.0, tol=1e-11
    )
    assert n_over_single == 0, f"Isolated halo exceeded j_cap: N_over={n_over_single}"

    v_rel = 5.0 * sig_1d
    t_coll = 13.5 / v_rel
    c1 = np.array([-3.5, -0.35, 0.0], dtype=np.float64)
    c2 = np.array([+3.5, +0.35, 0.0], dtype=np.float64)
    pos0 = np.vstack([p1_rel + c1, -p1_rel + c2])
    vel0 = np.vstack(
        [
            v1_rel + np.array([+0.5 * v_rel, 0.0, 0.0], dtype=np.float64),
            -v1_rel + np.array([-0.5 * v_rel, 0.0, 0.0], dtype=np.float64),
        ]
    )
    m_all = np.full(2 * n_each, m_each / float(n_each), dtype=np.float64)

    print(
        f"\n[4C] Supersonic Two-Halo Merger Init (2x{n_each}=2,400, 8,543 sites): "
        f"sig_1D={sig_1d:.5f}, v_rel={v_rel:.5f} (5*sig_1D), T_coll={t_coll:.3f}, j_cap={j_cap:.5f}"
    )
    return pos0, vel0, m_all, n_each, j_cap, t_coll, r_half_init, v_rel


def run_experiment_4c(
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, object]], float]:
    """Run 3 parallel supersonic two-halo mergers on the R_phys=11.0 quasicrystal."""
    pos0, vel0, m_all, n_each, j_cap, t_coll, r_half_init, v_rel = _build_twin_burkert_4c()

    n_steps = 160
    specs = [
        ("QC Linear Collision (alpha = 0.0)", 0.0),
        ("QC Per-Edge Born-Infeld Cap (alpha = 1.0, 0-param)", 1.0),
        ("QC Per-Edge Born-Infeld Wall (alpha = 8.12077)", BURKERT_PC_OVER_PCAP),
    ]
    tasks = [
        (name, alpha, pos0, vel0, m_all, n_each, j_cap, t_coll, n_steps, r_half_init)
        for name, alpha in specs
    ]

    with ProcessPoolExecutor(max_workers=3) as pool:
        outputs = list(pool.map(_run_4c_worker, tasks))

    res_map = {o["model"]: o for o in outputs}
    lin = res_map["QC Linear Collision (alpha = 0.0)"]
    bi1 = res_map["QC Per-Edge Born-Infeld Cap (alpha = 1.0, 0-param)"]

    for o in outputs:
        assert float(o["dx_final"]) > 5.5, f"{o['model']} dx_final={o['dx_final']:.3f} <= 5.5"
        assert float(o["energy_drift_over_K0"]) < 0.005, (
            f"{o['model']} dE/K0={o['energy_drift_over_K0']:.4e} >= 0.005"
        )
        assert float(o["r_half_final_over_init"]) < 1.65, (
            f"{o['model']} r_half_ratio={o['r_half_final_over_init']:.4f} >= 1.65"
        )
        assert float(o["mean_pcg_res"]) < 1e-8

    assert float(lin["peak_max_dPhi_over_jcap"]) > 2.0, "Core overlap failed to spike > 2 j_cap"
    assert float(bi1["r_half_final_over_init"]) < float(lin["r_half_final_over_init"]), (
        "Expected BI Cap (alpha=1.0) to show strictly lower tidal heating than Linear"
    )

    sum_cols = [
        "model",
        "alpha",
        "dx_init",
        "dx_final",
        "dx_com_final",
        "peak_max_dPhi_over_jcap",
        "peak_N_over_edges",
        "r_half_final_over_init",
        "energy_drift_over_K0",
        "mean_pcg_res",
        "mean_pcg_iters",
        "n_wall_bounces",
        "runtime_s",
    ]
    df_sum = pd.DataFrame([{c: o[c] for c in sum_cols} for o in outputs])
    df_ts = pd.concat(
        [
            pd.DataFrame(
                {
                    "model": o["model"],
                    "alpha": o["alpha"],
                    "t_over_Tcoll": o["t_over_Tcoll"],
                    "dx_med": o["dx_med"],
                    "dx_com": o["dx_com"],
                    "max_dPhi_over_jcap": o["max_dPhi_over_jcap"],
                    "N_over_edges": o["N_over_edges_ts"],
                    "dE_over_K0": o["dE_over_K0"],
                }
            )
            for o in outputs
        ],
        ignore_index=True,
    )

    df_sum.to_csv(out_dir / "phase4_qc_merger_summary.csv", index=False)
    df_ts.to_csv(out_dir / "phase4_qc_merger_timeseries.csv", index=False)

    print("\n[4C] Live Supersonic Two-Halo Merger Summary (160 KDK Steps)")
    print(df_sum.to_string(index=False))
    return df_sum, df_ts, res_map, v_rel


def render_phase4_figure(
    df_traj: pd.DataFrame,
    info_4a: dict[str, object],
    res_4b: dict[str, dict[str, object]],
    r_mid0: np.ndarray,
    rho0: np.ndarray,
    res_4c: dict[str, dict[str, object]],
    out_path: Path,
) -> None:
    """Render dark-theme 4-panel Phase 4 diagnostic figure at 150 DPI."""
    bg_fig = "#0b1120"
    bg_ax = "#111827"
    fg_col = "#e5e7eb"
    grid_col = "#1f2937"
    cyan = "#22d3ee"
    amber = "#f59e0b"
    rose = "#fb7185"
    emerald = "#34d399"
    violet = "#a78bfa"

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), facecolor=bg_fig)
    fig.suptitle(
        r"Phase 4: Live Variational N-Body Dynamics on the Frustrated 12-Face $6\mathrm{D}\to 3\mathrm{D}$ Quasicrystal (Zero FFTs)",
        color="#f8fafc",
        fontsize=13.5,
        fontweight="bold",
        y=0.965,
    )

    for ax in axes.flat:
        ax.set_facecolor(bg_ax)
        ax.grid(True, color=grid_col, linewidth=0.7, alpha=0.9)
        ax.tick_params(colors=fg_col, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Panel 1 (Top-Left): Experiment 4A 3-Orbit Keplerian Glider
    ax1 = axes[0, 0]
    slab = np.asarray(info_4a["slab_xy"])
    ax1.scatter(
        slab[:, 0],
        slab[:, 1],
        s=7,
        color="#64748b",
        alpha=0.28,
        edgecolors="none",
        label=rf"Quasicrystal Sites ($|z| < 0.6$, $N={info_4a['N_sites']:,}$)",
    )
    ax1.plot(
        df_traj["x"].to_numpy(),
        df_traj["y"].to_numpy(),
        color=cyan,
        linewidth=1.8,
        label=r"3-Orbit Glider ($600$ KDK steps)",
    )
    ax1.scatter([0.0], [0.0], s=85, color=amber, marker="*", zorder=5, label="Central Mass ($r=0$)")
    ax1.scatter([3.5], [0.0], s=40, color=emerald, zorder=5, label="Launch $(3.5, 0, 0)$")
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlim(-6.8, 6.8)
    ax1.set_ylim(-6.8, 6.8)
    ax1.set_title(
        r"Exp 4A: $C^2$ Wendland Variational Keplerian Glider Orbit",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel(r"$x$ (Quasicrystal Units)", color=fg_col, fontsize=10)
    ax1.set_ylabel(r"$y$ (Quasicrystal Units)", color=fg_col, fontsize=10)
    leg1 = ax1.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.8)
    for txt in leg1.get_texts():
        txt.set_color(fg_col)

    ax1.text(
        0.97,
        0.97,
        f"4A-1 Fixed FD err = {info_4a['rel_4a1']:.2e}\n"
        f"4A-2 40-Body BI err = {info_4a['max_4a2_err']:.2e}\n"
        rf"Orbit $|\Delta E|/K_0$ = {info_4a['dE_max_over_K0']:.2e}"
        "\n"
        rf"$|\Delta L|/L_0$ = {info_4a['dL_max_over_L0']:.3f} ($e={info_4a['ecc']:.3f}$)",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        color="#ecfeff",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    # Panel 2 (Top-Right): Experiment 4B max|dPhi|/j_cap time series
    ax2 = axes[0, 1]
    styles_4b = [
        ("QC Linear Control (alpha = 0.0)", rose, "--", r"Linear Control ($\alpha = 0$)"),
        ("QC Per-Edge Born-Infeld Wall (alpha = 8.12077)", amber, "-", r"Per-Edge BI ($\alpha = 8.1208$)"),
        ("QC Per-Edge Born-Infeld Wall (alpha = 16.0)", emerald, "-", r"Per-Edge BI ($\alpha = 16.0$)"),
    ]
    for key, col, ls, lbl in styles_4b:
        o = res_4b[key]
        ax2.plot(
            o["t_over_tcross"],
            o["max_dPhi_over_jcap"],
            color=col,
            linestyle=ls,
            linewidth=1.9,
            label=f"{lbl} (settled {o['settled_max_dPhi_over_jcap']:.2f})",
        )
    ax2.axhline(1.0, color=cyan, linestyle=":", linewidth=1.4, label=r"Port Ceiling $j_{\mathrm{cap}}$ ($1.0$)")
    ax2.set_title(
        r"Exp 4B: Edge Strain Relaxation $\max|\Delta\Phi|/j_{\mathrm{cap}}$ ($N=2{,}500$, $15\,t_{\mathrm{cross}}$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel(r"$t / t_{\mathrm{cross}}$", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"$\max_e |\Delta\Phi_e| / j_{\mathrm{cap}}$", color=fg_col, fontsize=10)
    ax2.set_xlim(0.0, 15.0)
    ax2.set_ylim(0.6, 6.4)
    leg2 = ax2.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=8.0)
    for txt in leg2.get_texts():
        txt.set_color(fg_col)

    # Panel 3 (Bottom-Left): Experiment 4B Final Radial Density Profiles
    ax3 = axes[1, 0]
    m0 = rho0 > 0.0
    ax3.plot(
        r_mid0[m0],
        rho0[m0],
        color=violet,
        linestyle=":",
        marker="^",
        markersize=4,
        linewidth=1.7,
        label=r"Initial NFW Cusp ($t = 0$)",
    )
    for key, col, ls, lbl in styles_4b:
        o = res_4b[key]
        rm = np.asarray(o["r_mid"])
        rh = np.asarray(o["rho_bin"])
        msk = rh > 0.0
        ax3.plot(
            rm[msk],
            rh[msk],
            color=col,
            linestyle=ls,
            marker="o",
            markersize=3.8,
            linewidth=1.9,
            label=rf"{lbl} (core={o['core_ratio']:.3f})",
        )
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_title(
        r"Exp 4B: Live NFW-to-Core Carving Profiles at $t = 15\,t_{\mathrm{cross}}$",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax3.set_xlabel(r"Radius $r$ from Halo COM", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"Mass Density $\rho(r)$", color=fg_col, fontsize=10)
    leg3 = ax3.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.9)
    for txt in leg3.get_texts():
        txt.set_color(fg_col)

    bi8_o = res_4b["QC Per-Edge Born-Infeld Wall (alpha = 8.12077)"]
    bi16_o = res_4b["QC Per-Edge Born-Infeld Wall (alpha = 16.0)"]
    ctrl_o = res_4b["QC Linear Control (alpha = 0.0)"]
    ax3.text(
        0.97,
        0.97,
        f"Energy Drift |dE|/K0:\n"
        f"  Linear = {ctrl_o['energy_drift_over_K0']:.2e}\n"
        f"  BI 8.12 = {bi8_o['energy_drift_over_K0']:.2e}\n"
        f"  BI 16.0 = {bi16_o['energy_drift_over_K0']:.2e}",
        transform=ax3.transAxes,
        ha="right",
        va="top",
        color="#ecfeff",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=emerald, alpha=0.92),
    )

    # Panel 4 (Bottom-Right): Experiment 4C Supersonic Two-Halo Merger
    ax4 = axes[1, 1]
    styles_4c = [
        ("QC Linear Collision (alpha = 0.0)", rose, "--", r"Linear ($\alpha = 0$)"),
        ("QC Per-Edge Born-Infeld Cap (alpha = 1.0, 0-param)", cyan, "-", r"BI Cap ($\alpha = 1.0$)"),
        ("QC Per-Edge Born-Infeld Wall (alpha = 8.12077)", amber, "-", r"BI Wall ($\alpha = 8.1208$)"),
    ]
    for key, col, ls, lbl in styles_4c:
        o = res_4c[key]
        ax4.plot(
            o["t_over_Tcoll"],
            o["dx_med"],
            color=col,
            linestyle=ls,
            linewidth=2.0,
            label=rf"{lbl} ($\Delta x_f={o['dx_final']:+.2f}$, $r_{{h}}/r_{{h0}}={o['r_half_final_over_init']:.3f}$)",
        )
    ax4.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.2)
    ax4.set_title(
        r"Exp 4C: Supersonic Two-Halo Merger ($2\times 1{,}200$ Particles, $v_{\mathrm{rel}} = 5\sigma_{\mathrm{1D}}$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax4.set_xlabel(r"$t / T_{\mathrm{coll}}$", color=fg_col, fontsize=10)
    ax4.set_ylabel(r"Signed Separation $x_1(t) - x_2(t)$", color=fg_col, fontsize=10)
    ax4.set_xlim(0.0, 1.0)
    leg4 = ax4.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=7.8)
    for txt in leg4.get_texts():
        txt.set_color(fg_col)

    lin_m = res_4c["QC Linear Collision (alpha = 0.0)"]
    bi1_m = res_4c["QC Per-Edge Born-Infeld Cap (alpha = 1.0, 0-param)"]
    bi8_m = res_4c["QC Per-Edge Born-Infeld Wall (alpha = 8.12077)"]
    ax4.text(
        0.97,
        0.05,
        f"Reversible KDK |dE|/K0:\n"
        f"  Linear = {lin_m['energy_drift_over_K0']:.2e}\n"
        f"  BI Cap 1.0 = {bi1_m['energy_drift_over_K0']:.2e}\n"
        f"  BI Wall 8.12 = {bi8_m['energy_drift_over_K0']:.2e}\n"
        f"Overlap Peak: {lin_m['peak_max_dPhi_over_jcap']:.2f} j_cap",
        transform=ax4.transAxes,
        ha="right",
        va="bottom",
        color="#ecfeff",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.065, top=0.905, wspace=0.22, hspace=0.29)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def main() -> None:
    """Execute Experiments 4A, 4B, and 4C and export all Phase 4 artifacts."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    out_dir.mkdir(parents=True, exist_ok=True)

    _, df_traj, info_4a = run_experiment_4a(out_dir)
    _, _, _, res_4b, r_mid0, rho0 = run_experiment_4b(out_dir)
    _, _, res_4c, _ = run_experiment_4c(out_dir)

    fig_path = out_dir / "phase4_quasicrystal_nbody.png"
    render_phase4_figure(df_traj, info_4a, res_4b, r_mid0, rho0, res_4c, fig_path)

    print("\n[5] Phase 4 Verification Checks Passed")
    print("    Zero-FFT & Zero-Grid    : Jacobi-PCG on static CSR quasicrystal L_int")
    print("    Sparse Array Layout     : Static CSR operators + fixed-width (N_p, K=40) arrays")
    print(f"    Saved diagnostic figure : {fig_path}")


if __name__ == "__main__":
    main()
