"""Phase 2 headless verification: 3D FCHC D3Q18 + 32-slot gas, identity, and Zero-FFT carving."""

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
from scipy.optimize import curve_fit

from core.constants import (
    BURKERT_PC_OVER_PCAP,
    KAPPA,
    LOCAL_D3Q18_FACE_FRACTION,
    N_D3Q18_INTERNAL_SLOTS,
    N_D3Q18_PORTS,
    SIGMA_POCKET_GALAXY_MSUN_PC2,
    SIGMA_TARGET_DIMLESS,
)
from core.local_stencils import (
    compute_rank2_rank4_isotropy,
    get_stencil,
    regular_dodecahedron_normals,
    verify_port_cap_born_infeld_identity,
)
from engines.local_d3q18_automaton import (
    LocalKappa50LatticeGas,
    ZeroFFTLocalPortSolver,
)

BOX_L: float = 14.0
GRID_N_CARVING: int = 48
N_PARTICLES: int = 10000


def _periodic_rel(pos: np.ndarray, center: np.ndarray, box_l: float) -> np.ndarray:
    return ((pos - center + 0.5 * box_l) % box_l) - 0.5 * box_l


def _fit_burkert_profile(
    edges: np.ndarray, rho_bin: np.ndarray, mask: np.ndarray
) -> dict[str, object]:
    """Fit 2-parameter Burkert profile and inner log slope to binned radial densities."""
    rc = np.sqrt(edges[:-1] * edges[1:])

    def log_burkert(rr: np.ndarray, log_rho0: float, log_r0: float) -> np.ndarray:
        r0 = 10.0 ** log_r0
        return log_rho0 - np.log10((1.0 + rr / r0) * (1.0 + (rr / r0) ** 2))

    popt, _ = curve_fit(
        log_burkert,
        rc[mask],
        np.log10(rho_bin[mask]),
        p0=[0.0, 0.0],
        bounds=([-4.0, -1.5], [4.0, 1.5]),
    )
    rho0_fit = float(10.0 ** popt[0])
    r0_fit = float(10.0 ** popt[1])
    pred_log = log_burkert(rc[mask], float(popt[0]), float(popt[1]))
    rmse_dex = float(np.sqrt(np.mean((np.log10(rho_bin[mask]) - pred_log) ** 2)))

    sigma_p_dimless = rho0_fit * r0_fit
    sigma_p_phys = (sigma_p_dimless / SIGMA_TARGET_DIMLESS) * SIGMA_POCKET_GALAXY_MSUN_PC2

    inner_mask = mask & (rc <= 1.0)
    inner_slope = float(
        np.polyfit(np.log10(rc[inner_mask]), np.log10(rho_bin[inner_mask]), 1)[0]
    )

    return {
        "rc": rc,
        "rho_bin": rho_bin,
        "mask": mask,
        "rho0_fit": rho0_fit,
        "r0_fit": r0_fit,
        "Sigma_p_fit_Msun_pc2": float(sigma_p_phys),
        "burkert_rmse_dex": rmse_dex,
        "inner_log_slope": inner_slope,
    }


def _measure_radial_profile(
    pos: np.ndarray,
    m_part: float,
    box_l: float,
    center: np.ndarray | None = None,
) -> dict[str, object]:
    """Compute COM, binned density profile, and 2-param Burkert fit."""
    if center is None:
        ang = (2.0 * np.pi / box_l) * pos
        com = (
            np.arctan2(np.mean(np.sin(ang), axis=0), np.mean(np.cos(ang), axis=0))
            % (2.0 * np.pi)
        ) * (box_l / (2.0 * np.pi))
    else:
        com = np.asarray(center, dtype=np.float64)

    rel = _periodic_rel(pos, com, box_l)
    r = np.linalg.norm(rel, axis=1)

    edges = np.geomspace(0.20, 4.5, 19)
    counts, _ = np.histogram(r, bins=edges)
    vols = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    rho_bin = counts.astype(np.float64) * m_part / vols
    mask = counts >= 8

    fit = _fit_burkert_profile(edges, rho_bin, mask)
    box_center = np.full(3, 0.5 * box_l, dtype=np.float64)
    com_drift = float(np.linalg.norm(_periodic_rel(com[None, :], box_center, box_l)))

    fit["r_half"] = float(np.median(r))
    fit["com_drift_norm"] = com_drift
    return fit


def _run_carving_worker(args: tuple[object, ...]) -> dict[str, object]:
    """Run one Zero-FFT local port-capped NFW simulation via MG-PCG (top-level worker)."""
    (
        model_name,
        alpha,
        steps_per_cross,
        mg_tol,
        box_l,
        grid_n,
        pos0,
        vel0,
        m_part,
        phi_n0,
        r_half0,
        t_cross,
        sig_v0,
    ) = args

    t_start = time.perf_counter()
    solver = ZeroFFTLocalPortSolver(box_l=box_l, grid_n=grid_n, stencil_kind="fchc_d3q18")
    pos_u = pos0.copy()
    vel = vel0.copy()
    dt = t_cross / float(steps_per_cross)
    n_steps = 20 * int(steps_per_cross)

    state0 = solver.solve_field(
        pos_u % box_l, m_part, phi_n0, phi_n0, alpha=alpha, mg_tol=1e-11, max_iter=20
    )
    acc = np.asarray(state0["acc"])
    phi_n = np.asarray(state0["phi_N"])
    phi_t = np.asarray(state0["phi_T"])
    w0 = float(state0["W_tot"])
    e0 = 0.5 * m_part * float(np.sum(vel * vel)) + w0
    w_scale = max(abs(w0), 1e-12)

    t_series = np.zeros(n_steps + 1, dtype=np.float64)
    ug_series = np.zeros(n_steps + 1, dtype=np.float64)
    nover_series = np.zeros(n_steps + 1, dtype=np.int32)
    drift_series = np.zeros(n_steps + 1, dtype=np.float64)
    res_series = np.zeros(n_steps + 1, dtype=np.float64)
    iters_series = np.zeros(n_steps + 1, dtype=np.float64)

    ug_series[0] = float(state0["ug_max_over_3Pdelta"])
    nover_series[0] = int(state0["N_over"])
    res_series[0] = float(state0["mean_rel_res"])
    iters_series[0] = float(state0["mean_mg_iters"])

    edges = np.geomspace(0.20, 4.5, 19)
    vols = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    hist_accum = np.zeros(len(edges) - 1, dtype=np.float64)
    n_prof_snaps = 0
    r_now = np.empty(pos_u.shape[0], dtype=np.float64)

    for step in range(1, n_steps + 1):
        vel += 0.5 * dt * acc
        pos_u += dt * vel
        field = solver.solve_field(
            pos_u % box_l, m_part, phi_n, phi_t, alpha=alpha, mg_tol=mg_tol, max_iter=15
        )
        acc = np.asarray(field["acc"])
        phi_n = np.asarray(field["phi_N"])
        phi_t = np.asarray(field["phi_T"])
        vel += 0.5 * dt * acc

        e_now = 0.5 * m_part * float(np.sum(vel * vel)) + float(field["W_tot"])
        t_now = float(step) / float(steps_per_cross)
        t_series[step] = t_now
        ug_series[step] = float(field["ug_max_over_3Pdelta"])
        nover_series[step] = int(field["N_over"])
        drift_series[step] = abs(e_now - e0) / w_scale
        res_series[step] = float(field["mean_rel_res"])
        iters_series[step] = float(field["mean_mg_iters"])

        if t_now >= 15.0 and (step % 5 == 0 or step == n_steps):
            com_now = pos_u.mean(axis=0) % box_l
            r_now = np.linalg.norm(_periodic_rel(pos_u % box_l, com_now, box_l), axis=1)
            hist_accum += np.histogram(r_now, bins=edges)[0]
            n_prof_snaps += 1

    com_vec = pos_u.mean(axis=0)
    com_drift_norm = float(np.linalg.norm(com_vec - 0.5 * box_l))
    momentum_drift_norm = float(np.linalg.norm(vel.mean(axis=0)) / sig_v0)

    rho_settled = (hist_accum / float(n_prof_snaps)) * m_part / vols
    mask_settled = hist_accum >= 20.0
    prof = _fit_burkert_profile(edges, rho_settled, mask_settled)
    r_half_final = float(np.median(r_now))

    settled_mask = t_series >= 12.0
    runtime_s = float(time.perf_counter() - t_start)

    return {
        "model": model_name,
        "alpha": float(alpha),
        "steps_per_cross": int(steps_per_cross),
        "mg_tol": float(mg_tol),
        "mean_mg_iters": float(np.mean(iters_series[1:])),
        "Sigma_p_fit_Msun_pc2": float(prof["Sigma_p_fit_Msun_pc2"]),
        "rho0_fit": float(prof["rho0_fit"]),
        "r0_fit": float(prof["r0_fit"]),
        "settled_ug_over_3Pdelta": float(np.mean(ug_series[settled_mask])),
        "inner_log_slope": float(prof["inner_log_slope"]),
        "burkert_rmse_dex": float(prof["burkert_rmse_dex"]),
        "N_over_cells": int(nover_series[-1]),
        "r_half_final_over_init": r_half_final / float(r_half0),
        "energy_drift_max": float(np.max(drift_series)),
        "com_drift_norm": com_drift_norm,
        "momentum_drift_norm": momentum_drift_norm,
        "mean_local_poisson_res": float(np.mean(res_series[1:])),
        "runtime_s": runtime_s,
        "t_series": t_series,
        "ug_series": ug_series,
        "nover_series": nover_series,
        "drift_series": drift_series,
        "res_series": res_series,
        "iters_series": iters_series,
        "rc": prof["rc"],
        "rho_bin": prof["rho_bin"],
        "mask": prof["mask"],
    }


def run_experiment_2a(out_dir: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    """Verify Rank-2/4 isotropy, Born-Infeld port identity, and 33^3 point-source accuracy."""
    print("=" * 78)
    print("PHASE 2 VERIFICATION: LOCAL 3D FCHC D3Q18 + 32-SLOT (KAPPA = 50) & ZERO-FFT")
    print("=" * 78)

    stencil_specs = [
        ("Cubic D3Q6", "cubic_d3q6", (), False, "unnorm"),
        ("FCC D3Q12", "fcc_d3q12", (), True, "norm"),
        ("Fib(1,1)", "fib_d3q12_ab", (1, 1), True, "norm"),
        ("Fib(1,2)", "fib_d3q12_ab", (1, 2), True, "norm"),
        ("Fib(2,3)", "fib_d3q12_ab", (2, 3), True, "norm"),
        ("Fib(3,5)", "fib_d3q12_ab", (3, 5), True, "norm"),
        ("Fib(5,8)", "fib_d3q12_ab", (5, 8), True, "norm"),
        ("FCHC D3Q18", "fchc_d3q18", (), False, "w=(2,1)"),
    ]

    csv_rows: list[dict[str, object]] = []
    iso_chart: list[dict[str, object]] = []

    for label, kind, ab, normalize, param_tag in stencil_specs:
        dirs, weights, c_l, w_tot, d_norms = get_stencil(kind, *ab)
        vecs = dirs.astype(np.float64) / d_norms[:, None] if normalize else dirs.astype(np.float64)
        iso = compute_rank2_rank4_isotropy(vecs, weights)
        csv_rows.append(
            {
                "category": "stencil_isotropy",
                "label": label,
                "param": param_tag,
                "c_L": c_l,
                "W_tot": w_tot,
                "err2_or_diff": iso["err2"],
                "err4_or_cv": iso["err4"],
                "T_xxxx_or_gR2_mean": iso["T_xxxx"],
                "three_T_xxyy_or_rel_res": iso["three_T_xxyy"],
            }
        )
        if label != "Fib(1,1)":
            iso_chart.append({"label": label, "err2": iso["err2"], "err4": iso["err4"]})

    dodec_vecs = regular_dodecahedron_normals()
    dodec_iso = compute_rank2_rank4_isotropy(dodec_vecs)
    csv_rows.append(
        {
            "category": "stencil_isotropy",
            "label": "Regular Dodec",
            "param": "norm",
            "c_L": 4.0,
            "W_tot": 12.0,
            "err2_or_diff": dodec_iso["err2"],
            "err4_or_cv": dodec_iso["err4"],
            "T_xxxx_or_gR2_mean": dodec_iso["T_xxxx"],
            "three_T_xxyy_or_rel_res": dodec_iso["three_T_xxyy"],
        }
    )
    iso_chart.append({"label": "Regular Dodec", "err2": dodec_iso["err2"], "err4": dodec_iso["err4"]})

    err4_by_label = {row["label"]: row["err4_or_cv"] for row in csv_rows}
    assert abs(float(err4_by_label["Cubic D3Q6"]) - 2.0) < 1e-12
    assert abs(float(err4_by_label["FCC D3Q12"]) - 1.0) < 1e-12
    assert float(err4_by_label["Fib(1,2)"]) > float(err4_by_label["Fib(2,3)"])
    assert float(err4_by_label["Fib(2,3)"]) > float(err4_by_label["Fib(3,5)"])
    assert float(err4_by_label["Fib(3,5)"]) > float(err4_by_label["Fib(5,8)"])
    assert float(err4_by_label["Regular Dodec"]) < 1e-14
    assert float(err4_by_label["FCHC D3Q18"]) < 1e-14

    id_results = verify_port_cap_born_infeld_identity((1.0, BURKERT_PC_OVER_PCAP, 16.0))
    for item in id_results:
        csv_rows.append(
            {
                "category": "port_bi_identity",
                "label": f"alpha_{item['alpha']:.6f}",
                "param": "g_in_[-4,4]",
                "c_L": 0.0,
                "W_tot": 0.0,
                "err2_or_diff": item["max_abs_diff"],
                "err4_or_cv": 0.0,
                "T_xxxx_or_gR2_mean": 0.0,
                "three_T_xxyy_or_rel_res": 0.0,
            }
        )

    # Zero-FFT 33^3 Gaussian point-source spherical accuracy test (isolated monopole boundary)
    n33 = 33
    coords = np.arange(n33, dtype=np.float64) - (n33 // 2)
    xg, yg, zg = np.meshgrid(coords, coords, coords, indexing="ij")
    rad = np.sqrt(xg * xg + yg * yg + zg * zg)
    rho = np.exp(-0.5 * (rad / 1.8) ** 2)
    rho /= np.sum(rho)

    bmask = (np.abs(xg) == n33 // 2) | (np.abs(yg) == n33 // 2) | (np.abs(zg) == n33 // 2)
    phi_bc = np.where(rad > 0.0, -1.0 / np.maximum(rad, 1e-12), 0.0)

    ps_metrics: dict[tuple[str, str], float] = {}
    for kind in ("cubic_d3q6", "fchc_d3q18"):
        solver33 = ZeroFFTLocalPortSolver(box_l=float(n33), grid_n=n33, stencil_kind=kind)
        rhs = 0.5 * solver33.c_L * (solver33.dx ** 2) * (4.0 * np.pi * rho)
        phi_sol, rel_res = solver33.local_solve_rhs(
            rhs,
            phi_bc,
            n_sweeps=350,
            omega_mom=0.85,
            dirichlet_mask=bmask,
            dirichlet_values=phi_bc,
        )
        gx, gy, gz = solver33.stencil_neg_grad(phi_sol)
        gmag = np.sqrt(gx * gx + gy * gy + gz * gz)
        gr2 = gmag * (rad * rad)

        for rlo, rhi in ((4.5, 5.5), (7.5, 8.5)):
            shell_m = (rad >= rlo) & (rad <= rhi)
            gr2_shell = gr2[shell_m]
            g_mean = float(np.mean(gr2_shell))
            cv = float(np.std(gr2_shell) / g_mean)
            ps_metrics[(kind, f"{rlo:.1f}_{rhi:.1f}")] = cv
            csv_rows.append(
                {
                    "category": "point_source_33",
                    "label": f"{kind}_R_{rlo:.1f}_{rhi:.1f}",
                    "param": "dirichlet_350sweeps",
                    "c_L": solver33.c_L,
                    "W_tot": solver33.W_tot,
                    "err2_or_diff": 0.0,
                    "err4_or_cv": cv,
                    "T_xxxx_or_gR2_mean": g_mean,
                    "three_T_xxyy_or_rel_res": rel_res,
                }
            )

    assert ps_metrics[("fchc_d3q18", "4.5_5.5")] < ps_metrics[("cubic_d3q6", "4.5_5.5")]
    assert ps_metrics[("fchc_d3q18", "7.5_8.5")] * 10.0 < ps_metrics[("cubic_d3q6", "7.5_8.5")]

    solver24 = ZeroFFTLocalPortSolver(box_l=BOX_L, grid_n=24, stencil_kind="fchc_d3q18")
    op_ids = solver24.verify_operator_identities(test_n=24)
    assert op_ids["skew_adjoint_rel_err"] < 1e-13
    assert op_ids["prolong_restrict_rel_err"] < 1e-14
    assert op_ids["v_cycle_spd_sym_rel_err"] < 1e-14

    for lbl, err_val, aux_val in (
        ("skew_adjoint_grad_div", op_ids["skew_adjoint_rel_err"], 0.0),
        ("adjoint_prolong_restrict", op_ids["prolong_restrict_rel_err"], 8.0),
        ("v_cycle_spd_symmetry", op_ids["v_cycle_spd_sym_rel_err"], op_ids["v_cycle_spd_pos_val"]),
    ):
        csv_rows.append(
            {
                "category": "operator_adjoint",
                "label": lbl,
                "param": "24^3_fchc",
                "c_L": solver24.c_L,
                "W_tot": solver24.W_tot,
                "err2_or_diff": err_val,
                "err4_or_cv": 0.0,
                "T_xxxx_or_gR2_mean": aux_val,
                "three_T_xxyy_or_rel_res": 0.0,
            }
        )

    df_2a = pd.DataFrame(csv_rows)
    df_2a.to_csv(out_dir / "phase2_stencils_and_identity.csv", index=False)

    print("\n[2A] Stencil Isotropy, Port-Cap Identity, Operator Adjointness & 33^3 Point Source")
    print(df_2a.to_string(index=False))
    return df_2a, {"iso_chart": iso_chart, "ps_metrics": ps_metrics, "op_ids": op_ids}


def run_experiment_2b(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Run pure-integer 3D 16^3 kappa = 50 lattice gas for 200 forward + 200 backward ticks."""
    grid_n = 16
    n_ticks = 200
    gas = LocalKappa50LatticeGas(grid_n=grid_n)

    # Rule 1: localized central directional burst with nonzero integer momentum P0 != 0
    rng = np.random.default_rng(50)
    d0_el = np.zeros((grid_n, grid_n, grid_n, N_D3Q18_PORTS), dtype=np.int8)
    r0_el = np.zeros((grid_n, grid_n, grid_n, N_D3Q18_INTERNAL_SLOTS), dtype=np.int8)
    d0_el[6:10, 6:10, 6:10, :] = (rng.random((4, 4, 4, N_D3Q18_PORTS)) < 0.55).astype(np.int8)

    # Rule 2: 4x4x4 saturated central cube (all 50 slots = 1, N_packets = 3,200)
    d0_eq = np.zeros((grid_n, grid_n, grid_n, N_D3Q18_PORTS), dtype=np.int8)
    r0_eq = np.zeros((grid_n, grid_n, grid_n, N_D3Q18_INTERNAL_SLOTS), dtype=np.int8)
    d0_eq[6:10, 6:10, 6:10, :] = 1
    r0_eq[6:10, 6:10, 6:10, :] = 1

    res_el = gas.run_simulation(d0_el, r0_el, n_ticks=n_ticks, rule="fchc_elastic_only")
    res_eq = gas.run_simulation(d0_eq, r0_eq, n_ticks=n_ticks, rule="local_kappa50_equipartition")

    assert res_el["bit_errors_total"] == 0
    assert res_el["packet_conservation_error"] == 0
    assert res_el["max_momentum_err"] == 0
    assert res_el["P0"] != [0, 0, 0]
    assert res_el["total_swaps"] > 0

    assert res_eq["bit_errors_total"] == 0
    assert res_eq["packet_conservation_error"] == 0
    assert res_eq["total_swaps"] > 0

    eq_fdir = np.asarray(res_eq["f_dir"])
    eq_svar = np.asarray(res_eq["shell_var"])
    eq_fdir_mean = float(np.mean(eq_fdir[100:]))
    eq_fdir_std = float(np.std(eq_fdir[100:]))
    eq_drop = float(eq_svar[0]) / float(np.mean(eq_svar[100:]))

    assert abs(eq_fdir_mean - LOCAL_D3Q18_FACE_FRACTION) < 0.02
    assert eq_fdir_std > 0.0
    assert eq_drop > 20.0

    summary_rows = []
    ts_frames = []
    for res in (res_el, res_eq):
        f_dir = np.asarray(res["f_dir"])
        svar = np.asarray(res["shell_var"])
        s_spat = np.asarray(res["S_spatial"])
        p0 = res["P0"]
        svar_set = float(np.mean(svar[100:]))
        summary_rows.append(
            {
                "rule": res["rule"],
                "grid_n": grid_n,
                "total_slots": int(res["total_slots"]),
                "N_packets": int(res["N_packets"]),
                "n_ticks": n_ticks,
                "total_swaps": int(res["total_swaps"]),
                "settled_f_dir_mean": float(np.mean(f_dir[100:])),
                "settled_f_dir_std": float(np.std(f_dir[100:])),
                "shell_var_init": float(svar[0]),
                "shell_var_settled": svar_set,
                "shell_var_drop_ratio": float(svar[0]) / svar_set,
                "S_spatial_init": float(s_spat[0]),
                "S_spatial_final": float(s_spat[-1]),
                "P0_x": int(p0[0]),
                "P0_y": int(p0[1]),
                "P0_z": int(p0[2]),
                "max_momentum_err": int(res["max_momentum_err"]),
                "packet_cons_err": int(res["packet_conservation_error"]),
                "bit_errors_400_ticks": int(res["bit_errors_total"]),
                "runtime_s": float(res["runtime_s"]),
            }
        )
        ts_frames.append(
            pd.DataFrame(
                {
                    "rule": res["rule"],
                    "t": np.asarray(res["ticks"]),
                    "f_dir": f_dir,
                    "shell_var": svar,
                    "S_spatial": s_spat,
                    "cum_swaps": np.asarray(res["cum_swaps"]),
                }
            )
        )

    df_summary = pd.DataFrame(summary_rows)
    df_ts = pd.concat(ts_frames, ignore_index=True)
    df_summary.to_csv(out_dir / "phase2_local_gas_summary.csv", index=False)
    df_ts.to_csv(out_dir / "phase2_local_gas_timeseries.csv", index=False)

    print("\n[2B] Pure-Integer 3D 16^3 kappa = 50 Lattice Gas (204,800 Bits, 400-Tick Reversal)")
    print(df_summary.to_string(index=False))
    return df_summary, df_ts, {"elastic": res_el, "equipartition": res_eq}


def build_initial_nfw_halo() -> tuple[
    np.ndarray, np.ndarray, float, np.ndarray, float, float, float, dict[str, object]
]:
    """Build deterministic virial-calibrated over-strained NFW halo (r_s=1, r_cut=5, g0=3.2)."""
    rng = np.random.default_rng(50)
    r_grid = np.linspace(1e-4, 5.0, 5000)
    m_norm = np.log(1.0 + r_grid) - r_grid / (1.0 + r_grid)
    m_norm /= m_norm[-1]
    r_part = np.interp(rng.random(N_PARTICLES), m_norm, r_grid)

    cos_th = 2.0 * rng.random(N_PARTICLES) - 1.0
    sin_th = np.sqrt(1.0 - cos_th * cos_th)
    az = 2.0 * np.pi * rng.random(N_PARTICLES)
    rel0 = np.column_stack(
        [r_part * sin_th * np.cos(az), r_part * sin_th * np.sin(az), r_part * cos_th]
    )
    rel0 -= rel0.mean(axis=0)
    pos0 = rel0 + 0.5 * BOX_L

    rho_s = 3.2 / (2.0 * np.pi)
    m_tot = 4.0 * np.pi * rho_s * (np.log(6.0) - 5.0 / 6.0)
    m_part = m_tot / float(N_PARTICLES)

    # Isotropic truncated-NFW Jeans velocity dispersion
    r_j = np.geomspace(1e-3, 5.0, 2000)
    rho_j = rho_s / (r_j * (1.0 + r_j) ** 2)
    m_j = 4.0 * np.pi * rho_s * (np.log(1.0 + r_j) - r_j / (1.0 + r_j))
    integrand = rho_j * m_j / (r_j * r_j)
    trap = 0.5 * (integrand[:-1] + integrand[1:]) * np.diff(r_j)
    i_r = np.zeros_like(r_j)
    i_r[:-1] = np.cumsum(trap[::-1])[::-1]
    sig_r = np.sqrt(np.maximum(i_r / rho_j, 0.0))

    r_actual = np.linalg.norm(rel0, axis=1)
    sig_p = np.interp(r_actual, r_j, sig_r)
    vel0 = rng.normal(0.0, 1.0, size=(N_PARTICLES, 3)) * sig_p[:, None]
    vel0 -= vel0.mean(axis=0)

    solver0 = ZeroFFTLocalPortSolver(box_l=BOX_L, grid_n=GRID_N_CARVING, stencil_kind="fchc_d3q18")
    zeros = np.zeros((GRID_N_CARVING, GRID_N_CARVING, GRID_N_CARVING), dtype=np.float64)
    st0 = solver0.solve_field(pos0, m_part, zeros, zeros, alpha=0.0, mg_tol=1e-11, max_iter=20)
    acc0 = np.asarray(st0["acc"])
    phi_n0 = np.asarray(st0["phi_N"])

    kinetic0 = 0.5 * m_part * float(np.sum(vel0 * vel0))
    virial0 = m_part * float(np.sum(rel0 * acc0))
    vel0 *= np.sqrt(max(-0.5 * virial0 / kinetic0, 1e-6))

    r_half0 = float(np.median(r_actual))
    v_char = float(np.sqrt(m_tot / (2.0 * r_half0)))
    t_cross = r_half0 / v_char
    sig_v0 = float(np.sqrt(np.mean(np.sum(vel0 * vel0, axis=1))))
    init_prof = _measure_radial_profile(pos0, m_part, BOX_L)

    print(
        f"\n[2C] Initial Over-Strained NFW Halo: M_tot={m_tot:.4f}, r_half0={r_half0:.4f}, "
        f"t_cross={t_cross:.4f}, ug_max/3Pd={st0['ug_max_over_3Pdelta']:.4f}, N_over={st0['N_over']}"
    )
    return pos0, vel0, m_part, phi_n0, r_half0, t_cross, sig_v0, init_prof


def run_experiment_2c(
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object], dict[str, object]]:
    """Run 3 Zero-FFT MG-PCG local port-capped NFW core-carving simulations in parallel."""
    pos0, vel0, m_part, phi_n0, r_half0, t_cross, sig_v0, init_prof = build_initial_nfw_halo()

    specs = [
        ("Zero-FFT Linear Control (alpha = 0.0)", 0.0, 30, 1e-9),
        ("Zero-FFT Port-Capped (alpha = 8.1208)", BURKERT_PC_OVER_PCAP, 30, 1e-9),
        ("Zero-FFT Port-Capped (alpha = 16.0)", 16.0, 45, 1e-9),
    ]
    tasks = [
        (
            name,
            alpha,
            spc,
            mg_tol,
            BOX_L,
            GRID_N_CARVING,
            pos0,
            vel0,
            m_part,
            phi_n0,
            r_half0,
            t_cross,
            sig_v0,
        )
        for name, alpha, spc, mg_tol in specs
    ]

    with ProcessPoolExecutor(max_workers=3) as pool:
        outputs = list(pool.map(_run_carving_worker, tasks))

    res_by_name = {o["model"]: o for o in outputs}
    ctrl = res_by_name["Zero-FFT Linear Control (alpha = 0.0)"]
    p_8 = res_by_name["Zero-FFT Port-Capped (alpha = 8.1208)"]
    p_16 = res_by_name["Zero-FFT Port-Capped (alpha = 16.0)"]

    for res in outputs:
        assert float(res["mean_local_poisson_res"]) < 1e-8, (
            f"{res['model']} Poisson residual {res['mean_local_poisson_res']:.2e} >= 1e-8"
        )
        assert float(res["energy_drift_max"]) < 0.05, (
            f"{res['model']} energy drift {res['energy_drift_max']:.4f} >= 0.05"
        )

    assert float(ctrl["com_drift_norm"]) < 1e-9, f"Control COM drift {ctrl['com_drift_norm']:.2e}"
    assert float(ctrl["momentum_drift_norm"]) < 1e-9, (
        f"Control momentum drift {ctrl['momentum_drift_norm']:.2e}"
    )
    assert float(ctrl["Sigma_p_fit_Msun_pc2"]) > 240.0
    assert float(ctrl["settled_ug_over_3Pdelta"]) > 2.0

    for port_res in (p_8, p_16):
        assert float(port_res["momentum_drift_norm"]) < 5e-3, (
            f"{port_res['model']} momentum drift {port_res['momentum_drift_norm']:.2e}"
        )
        assert float(port_res["com_drift_norm"]) < 5e-2, (
            f"{port_res['model']} COM drift {port_res['com_drift_norm']:.2e}"
        )
        assert float(port_res["settled_ug_over_3Pdelta"]) < 1.35
        assert float(port_res["inner_log_slope"]) - float(ctrl["inner_log_slope"]) > 0.30
        assert float(port_res["burkert_rmse_dex"]) < 0.08
        assert float(port_res["r_half_final_over_init"]) > 0.70
        assert (
            abs(float(port_res["Sigma_p_fit_Msun_pc2"]) - SIGMA_POCKET_GALAXY_MSUN_PC2) < 40.0
        )

    summary_cols = [
        "model",
        "alpha",
        "steps_per_cross",
        "mg_tol",
        "mean_mg_iters",
        "Sigma_p_fit_Msun_pc2",
        "rho0_fit",
        "r0_fit",
        "settled_ug_over_3Pdelta",
        "inner_log_slope",
        "burkert_rmse_dex",
        "N_over_cells",
        "r_half_final_over_init",
        "energy_drift_max",
        "com_drift_norm",
        "momentum_drift_norm",
        "mean_local_poisson_res",
        "runtime_s",
    ]
    df_summary = pd.DataFrame([{k: o[k] for k in summary_cols} for o in outputs])
    df_summary.to_csv(out_dir / "phase2_zero_fft_carving_summary.csv", index=False)

    ts_frames = [
        pd.DataFrame(
            {
                "model": o["model"],
                "alpha": o["alpha"],
                "t_cross": o["t_series"],
                "ug_max_over_3Pdelta": o["ug_series"],
                "N_over_cells": o["nover_series"],
                "energy_rel_drift": o["drift_series"],
                "mean_local_poisson_res": o["res_series"],
                "mg_iters": o["iters_series"],
            }
        )
        for o in outputs
    ]
    df_ts = pd.concat(ts_frames, ignore_index=True)
    df_ts.to_csv(out_dir / "phase2_zero_fft_carving_timeseries.csv", index=False)

    print("    Zero-FFT MG-PCG Core Carving Summary (outputs/phase2_zero_fft_carving_summary.csv)")
    print(df_summary.to_string(index=False))
    return df_summary, df_ts, res_by_name, init_prof


def render_phase2_figure(
    info_2a: dict[str, object],
    info_2b: dict[str, object],
    res_2c: dict[str, object],
    init_prof: dict[str, object],
    out_path: Path,
) -> None:
    """Create dark-theme 4-panel Phase 2 diagnostic figure."""
    bg_fig = "#0b1120"
    bg_ax = "#111827"
    grid_col = "#1e293b"
    fg_col = "#f8fafc"
    muted_col = "#94a3b8"

    cyan = "#38bdf8"
    amber = "#f59e0b"
    emerald = "#10b981"
    rose = "#f43f5e"

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=bg_fig)
    fig.suptitle(
        r"Phase 2: Local 3D FCHC D3Q18 ($\kappa = 50$) Automaton, Born–Infeld Port Identity & Zero-FFT Core Carving",
        color=fg_col,
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )

    for ax in axes.ravel():
        ax.set_facecolor(bg_ax)
        ax.grid(True, color=grid_col, linestyle="-", linewidth=0.7, alpha=0.85)
        ax.tick_params(colors=fg_col, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Panel 1: Rank-4 Isotropy across stencils + point-source spherical anisotropy badge
    ax1 = axes[0, 0]
    iso_chart = info_2a["iso_chart"]
    labels_p1 = [row["label"] for row in iso_chart]
    err4_vals = [float(row["err4"]) for row in iso_chart]
    x_p1 = np.arange(len(labels_p1))
    bar_colors = [
        rose,
        "#fb7185",
        amber,
        "#fbbf24",
        "#facc15",
        "#a3e635",
        emerald,
        cyan,
    ]
    bars = ax1.bar(x_p1, err4_vals, color=bar_colors, edgecolor="#334155", linewidth=0.9)
    for bar, val in zip(bars, err4_vals):
        txt_val = f"{val:.1e}" if val < 1e-6 else f"{val:.3f}"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.04,
            txt_val,
            ha="center",
            va="bottom",
            color=fg_col,
            fontsize=8,
            fontweight="bold",
        )

    ps = info_2a["ps_metrics"]
    cv_cub = ps[("cubic_d3q6", "7.5_8.5")]
    cv_fchc = ps[("fchc_d3q18", "7.5_8.5")]
    ax1.text(
        0.97,
        0.84,
        rf"$33^3$ Point Source ($R \in [7.5, 8.5]$):"
        "\n"
        rf"Cubic CV = {cv_cub:.4f} vs FCHC CV = {cv_fchc:.5f}"
        "\n"
        rf"({cv_cub / cv_fchc:.1f}x cleaner spherical isotropy)",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        color="#ecfeff",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    ax1.set_title(
        r"Rank-4 Tensor Isotropy Error Across 3D Integer Stencils",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xticks(x_p1)
    ax1.set_xticklabels(labels_p1, rotation=24, ha="right", color=fg_col, fontsize=8.5)
    ax1.set_ylabel("Max Rank-4 Tensor Deviation", color=fg_col, fontsize=10)
    ax1.set_ylim(0.0, 2.35)

    # Panel 2: Experiment 2B Pure-Integer 16^3 kappa=50 Lattice Gas
    ax2 = axes[0, 1]
    ax2_r = ax2.twinx()
    ax2_r.tick_params(colors=muted_col, labelsize=9)
    for spine in ax2_r.spines.values():
        spine.set_color("#334155")

    res_eq = info_2b["equipartition"]
    t_gas = res_eq["ticks"]
    f_dir_gas = res_eq["f_dir"]
    log_svar = np.log10(np.maximum(res_eq["shell_var"], 1e-12))

    (ln_f,) = ax2.plot(
        t_gas, f_dir_gas, color=emerald, linewidth=1.8, label=r"Directional $f_{\mathrm{dir}}(t)$"
    )
    ln_ref = ax2.axhline(
        LOCAL_D3Q18_FACE_FRACTION,
        color=rose,
        linestyle="--",
        linewidth=1.7,
        label=rf"Exact Partition $18 / 50 = {LOCAL_D3Q18_FACE_FRACTION:.4f}$",
    )
    (ln_v,) = ax2_r.plot(
        t_gas,
        log_svar,
        color=cyan,
        linewidth=1.5,
        linestyle=":",
        label=r"$\log_{10}(\mathrm{shell\_var})$ (right)",
    )

    ax2.text(
        0.96,
        0.84,
        "0 / 204,800 Bit Errors\nAfter 400-Tick Time Reversal\n(16^3 x 50 Integer Automaton)",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        color="#ecfeff",
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    ax2.set_title(
        r"Local $16^3$ $\kappa=50$ Lattice Gas: Partition & Thermalization",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel("Tick $t$", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"Directional Fraction $f_{\mathrm{dir}}$", color=fg_col, fontsize=10)
    ax2_r.set_ylabel(r"$\log_{10}(\mathrm{shell\_var})$", color=muted_col, fontsize=10)
    ax2.set_xlim(0, 199)
    ax2.set_ylim(0.22, 0.50)
    ax2_r.set_ylim(-2.8, 3.0)
    leg2 = ax2.legend(
        [ln_f, ln_ref, ln_v],
        [ln_f.get_label(), ln_ref.get_label(), ln_v.get_label()],
        loc="lower right",
        facecolor="#0f172a",
        edgecolor="#334155",
        framealpha=0.94,
        fontsize=8,
    )
    for txt in leg2.get_texts():
        txt.set_color(fg_col)

    # Panel 3: Experiment 2C u_g_max / (3 P_delta) over 0..20 t_cross
    ax3 = axes[1, 0]
    model_styles = [
        ("Zero-FFT Linear Control (alpha = 0.0)", rose, "Zero-FFT Linear Control (alpha = 0.0)"),
        (
            "Zero-FFT Port-Capped (alpha = 8.1208)",
            amber,
            r"Zero-FFT Port-Capped ($\alpha = 8.1208 = P_c/P_{\mathrm{cap}}$)",
        ),
        ("Zero-FFT Port-Capped (alpha = 16.0)", emerald, r"Zero-FFT Port-Capped ($\alpha = 16.0$)"),
    ]
    for mkey, col, lbl in model_styles:
        mo = res_2c[mkey]
        ax3.plot(mo["t_series"], mo["ug_series"], color=col, linewidth=1.8, label=lbl)

    ax3.axhline(
        1.0,
        color=cyan,
        linestyle="--",
        linewidth=1.5,
        label=r"Port Ceiling $u_g / (3 P_\delta) = 1.0$",
    )
    ax3.set_title(
        r"Zero-FFT MG-PCG Peak Stress $u_{g,\max} / (3 P_\delta)$ Over $20\,t_{\mathrm{cross}}$",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax3.set_xlabel(r"Crossing Time $t / t_{\mathrm{cross}}$", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"Peak Stress $u_{g,\max} / (3 P_\delta)$", color=fg_col, fontsize=10)
    ax3.set_xlim(0.0, 20.0)
    ax3.set_ylim(0.45, 3.70)
    leg3 = ax3.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=8)
    for txt in leg3.get_texts():
        txt.set_color(fg_col)

    ctrl_res = res_2c["Zero-FFT Linear Control (alpha = 0.0)"]
    p8 = res_2c["Zero-FFT Port-Capped (alpha = 8.1208)"]
    ax3.text(
        0.97,
        0.54,
        rf"Zero-FFT SPD MG-PCG ($t=20\,t_{{\mathrm{{cross}}}}$):"
        "\n"
        rf"Control: res = {ctrl_res['mean_local_poisson_res']:.1e}, $\Delta\mathrm{{COM}} = {ctrl_res['com_drift_norm']:.1e}$"
        "\n"
        rf"Port ($\alpha=8.12$): res = {p8['mean_local_poisson_res']:.1e}, $|\Delta P|/(M\sigma) = {p8['momentum_drift_norm']:.1e}$",
        transform=ax3.transAxes,
        ha="right",
        va="top",
        color="#ecfeff",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    # Panel 4: Experiment 2C Final Radial Density Profiles + Burkert Fit + Zero FFTs Badge
    ax4 = axes[1, 1]
    rc_init = np.asarray(init_prof["rc"])
    m_init = np.asarray(init_prof["mask"])
    ax4.loglog(
        rc_init[m_init],
        np.asarray(init_prof["rho_bin"])[m_init],
        color=muted_col,
        linestyle=":",
        linewidth=1.6,
        label="Initial NFW Cusp (t = 0)",
    )

    for mkey, col, lbl in model_styles:
        mo = res_2c[mkey]
        m_k = np.asarray(mo["mask"])
        rc_k = np.asarray(mo["rc"])[m_k]
        rho_k = np.asarray(mo["rho_bin"])[m_k]
        ax4.loglog(
            rc_k,
            rho_k,
            color=col,
            marker="o",
            markersize=3.5,
            linewidth=1.7,
            label=f"{lbl} (Sigma_p={mo['Sigma_p_fit_Msun_pc2']:.1f})",
        )

    r_smooth = np.geomspace(0.20, 4.5, 120)
    burk_curve = p8["rho0_fit"] / (
        (1.0 + r_smooth / p8["r0_fit"]) * (1.0 + (r_smooth / p8["r0_fit"]) ** 2)
    )
    ax4.loglog(
        r_smooth,
        burk_curve,
        color=cyan,
        linestyle="--",
        linewidth=1.8,
        label=rf"Burkert Fit (Target $\Sigma_p = {SIGMA_POCKET_GALAXY_MSUN_PC2:.2f}\;M_\odot/\mathrm{{pc}}^2$)",
    )

    ax4.text(
        0.04,
        0.06,
        "Zero FFTs\n(Local FCHC MG-PCG, res < 1e-9)",
        transform=ax4.transAxes,
        ha="left",
        va="bottom",
        color="#ecfeff",
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    ax4.set_title(
        r"Settled Radial Density Profiles $\rho(r)$ ($t \in [15, 20]\,t_{\mathrm{cross}}$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax4.set_xlabel(r"Radius $r / r_s$", color=fg_col, fontsize=10)
    ax4.set_ylabel(r"Mass Density $\rho(r)$", color=fg_col, fontsize=10)
    ax4.set_xlim(0.18, 4.8)
    leg4 = ax4.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=7.5)
    for txt in leg4.get_texts():
        txt.set_color(fg_col)

    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.94])
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def main() -> None:
    """Execute Experiments 2A, 2B, and 2C and export Phase 2 artifacts."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    out_dir.mkdir(parents=True, exist_ok=True)

    _, info_2a = run_experiment_2a(out_dir)
    _, _, info_2b = run_experiment_2b(out_dir)
    _, _, res_2c, init_prof = run_experiment_2c(out_dir)

    fig_path = out_dir / "phase2_local_automaton.png"
    render_phase2_figure(info_2a, info_2b, res_2c, init_prof, fig_path)

    print("\n[5] Phase 2 Verification Checks Passed")
    print(f"    KAPPA = {KAPPA} (18 D3Q18 + 32 internal, target f_dir = {LOCAL_D3Q18_FACE_FRACTION:.4f})")
    print("    Zero-FFT check          : strictly local FCHC D3Q18 SPD MG-PCG + np.pad sweeps")
    print("    Local integer gas audit : 0 / 204,800 bit errors after 400-tick time reversal")
    print(f"    Saved diagnostic figure : {fig_path}")


if __name__ == "__main__":
    main()
