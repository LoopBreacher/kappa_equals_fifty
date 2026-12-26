r"""Paper 3 verification suite for 3D kinematic clocks and cell-vs-gap curved optics (Exp B1-B3).

- Startup Python AST zero-FFT audit across engine and benchmark runner
- Exp B1: L1 linear vs. L2 Pythagorean time dilation on a live 3D consistent-M0 AKN waveguide
- Exp B2: Compiled cell core vs. uncompiled gap flux — Shapiro doubling & Fresnel mirror test
- Exp B3: Kugelblitz pure-light clock redshift & compiled->uncompiled Birkhoff test (eta=0 vs 1)

Exports 3 strictly rectangular zero-NaN CSV tables and 1 white-background Okabe-Ito figure.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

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

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OUT_DIR = _REPO_ROOT / "outputs" / "curved_gr_gw"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.curved_optics_clocks_engine import (  # noqa: E402
    CellGapGravityEngine,
    CellGapMaxwellEngine,
    ConsistentWhitneyWaveguideEngine,
    zero_crossing_freq,
)
from engines.whitney_hodge_akn import PrunedWhitneyAKNComplex  # noqa: E402


def audit_zero_fft(paths: list[Path]) -> int:
    """AST audit confirming strictly zero FFT imports or calls across target Python files."""
    hits: list[str] = []
    n_files = 0
    for py_path in paths:
        n_files += 1
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "fft" in alias.name.lower():
                        hits.append(f"{py_path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                if "fft" in mod or any("fft" in a.name.lower() for a in node.names):
                    hits.append(f"{py_path.name}:{node.lineno}: from {node.module} import ...")
            elif isinstance(node, ast.Attribute) and "fft" in node.attr.lower():
                hits.append(f"{py_path.name}:{node.lineno}: .{node.attr}")
    if hits:
        raise RuntimeError(f"Zero-FFT audit failed: {hits}")
    return n_files


def write_csv_checked(path: Path, rows: list[dict[str, object]]) -> None:
    """Write strictly rectangular CSV and assert zero NaN/Inf across all numeric entries."""
    if not rows:
        raise ValueError(f"Empty CSV rows for {path}")
    fieldnames = list(rows[0].keys())
    for idx, row in enumerate(rows):
        if list(row.keys()) != fieldnames:
            raise ValueError(f"Non-rectangular row {idx} in {path.name}")
        for k, v in row.items():
            if isinstance(v, (float, np.floating)):
                if not math.isfinite(float(v)):
                    raise ValueError(f"Non-finite value in {path.name} row {idx} col {k}: {v}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _rmse_and_r2(y_obs: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    diff = y_obs - y_pred
    rmse = float(np.sqrt(np.mean(diff * diff)))
    ss_res = float(np.sum(diff * diff))
    ss_tot = float(np.sum((y_obs - float(np.mean(y_obs))) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    return rmse, float(r2)


def run_exp_b1() -> tuple[list[dict[str, object]], dict[str, object]]:
    """Exp B1: L1 linear vs. L2 Pythagorean time dilation on live 3D consistent-M0 AKN waveguide."""
    print("[Exp B1] Building consistent-M0 3D AKN waveguide (|x|<=16.0, r_perp<=2.40)...")
    t0 = time.perf_counter()
    wg = ConsistentWhitneyWaveguideEngine(x_max=16.0, r_perp=2.40)
    cx = wg.cx
    print(
        f"  Waveguide N=({cx.N0},{cx.N1},{cx.N2},{cx.N3}), N_tot={cx.N_tot}, fc={wg.geom.face_components}, "
        f"c_AKN={wg.c_akn:.5f} (lumped ref={wg.c_akn_lump:.5f})"
    )

    kxs = (0.0, 0.35, 0.70, 1.10, 1.60, 2.20)
    m1, m2 = 1.6, 2.0
    dt, ns = 0.05, 90
    raw: list[dict[str, object]] = []
    w_clk0 = 0.0
    w_z0 = 0.0
    w_clk0_lump = 0.0
    max_norm_drift = 0.0

    for kx in kxs:
        pk = wg.prepare_boosted_packets(kx, m1=m1, m2=m2, x0=-6.0, sig=2.0)
        r1 = wg.evolve_midpoint_full3d(pk["psi1"], m_val=m1, dt=dt, n_steps=ns, store_states=True)
        r2 = wg.evolve_midpoint_full3d(pk["psi2"], m_val=m2, dt=dt, n_steps=ns, store_states=True)
        rz = wg.evolve_midpoint_full3d(pk["psi_zb"], m_val=m1, dt=dt, n_steps=ns, store_states=False)

        t_arr = np.asarray(r1["t"], dtype=np.float64)
        x_tr = np.asarray(r1["x0_tr"], dtype=np.float64)
        v_grp = float(np.polyfit(t_arr[5:60], x_tr[5:60], 1)[0])
        beta = v_grp / wg.c_akn

        st1: list[np.ndarray] = r1["states"]  # type: ignore[assignment]
        st2: list[np.ndarray] = r2["states"]  # type: ignore[assignment]
        ov = np.array([complex(np.vdot(st1[s], wg.M_cons @ st2[s])) for s in range(ns + 1)], dtype=np.complex128)
        w_clk = float(np.polyfit(t_arr[5:70], -np.unwrap(np.angle(ov))[5:70], 1)[0])
        w_clk_zc, n_zc_clk = zero_crossing_freq(t_arr, np.real(ov), 0.25, 4.25)

        gam_tr = np.asarray(rz["gam_tr"], dtype=np.float64)
        w_z, n_zc_z = zero_crossing_freq(t_arr, gam_tr, 0.0, 2.5)
        if kx == 0.0:
            w_clk0 = w_clk
            w_z0 = w_z

        beta_lump, w_clk_lump = wg.eval_lumped_ref(kx, m1=m1, m2=m2, x0=-6.0, sig=2.0, dt=dt, n_steps=ns)
        if kx == 0.0:
            w_clk0_lump = w_clk_lump

        dr = max(float(r1["max_norm_drift"]), float(r2["max_norm_drift"]), float(rz["max_norm_drift"]))
        max_norm_drift = max(max_norm_drift, dr)
        assert dr < 1e-12, f"Norm drift exceeded 1e-12 at kx={kx}: {dr:.2e}"

        raw.append(
            {
                "kx": kx,
                "v_grp": v_grp,
                "beta": beta,
                "w_clk": w_clk,
                "w_clk_zc": w_clk_zc,
                "n_zc_clk": n_zc_clk,
                "w_Z": w_z,
                "n_zc_z": n_zc_z,
                "beta_lumped_ref": beta_lump,
                "w_clk_lumped_ref": w_clk_lump,
                "max_norm_drift": dr,
            }
        )

    rows: list[dict[str, object]] = []
    betas, clk_r, wz_r, l2_p, l1_p = [], [], [], [], []
    betas_l, clk_l = [], []
    for item in raw:
        beta = float(item["beta"])
        cr = float(item["w_clk"]) / w_clk0
        wr = w_z0 / float(item["w_Z"])
        l2 = math.sqrt(max(1.0 - beta * beta, 0.0))
        l1 = 1.0 - abs(beta)
        cl = float(item["w_clk_lumped_ref"]) / w_clk0_lump
        betas.append(beta)
        clk_r.append(cr)
        wz_r.append(wr)
        l2_p.append(l2)
        l1_p.append(l1)
        betas_l.append(float(item["beta_lumped_ref"]))
        clk_l.append(cl)
        print(
            f"  kx={item['kx']:.2f}: v/c={beta:.4f} | clk/clk0={cr:.4f} | wZ0/wZ={wr:.4f} | "
            f"L2={l2:.4f} | L1={l1:.4f} | lump_v/c={item['beta_lumped_ref']:.4f} | drift={item['max_norm_drift']:.2e}"
        )
        rows.append(
            {
                "kx": item["kx"],
                "v_grp": item["v_grp"],
                "beta": beta,
                "w_clk": item["w_clk"],
                "clk_ratio": cr,
                "w_Z": item["w_Z"],
                "wZ_inv_ratio": wr,
                "l2_pred": l2,
                "l1_pred": l1,
                "beta_lumped_ref": item["beta_lumped_ref"],
                "clk_ratio_lumped_ref": cl,
                "max_norm_drift": item["max_norm_drift"],
            }
        )

    b_arr = np.asarray(betas)
    cr_arr = np.asarray(clk_r)
    wr_arr = np.asarray(wz_r)
    l2_arr = np.asarray(l2_p)
    l1_arr = np.asarray(l1_p)
    rmse_clk_l2, r2_clk_l2 = _rmse_and_r2(cr_arr, l2_arr)
    rmse_clk_l1, r2_clk_l1 = _rmse_and_r2(cr_arr, l1_arr)
    rmse_wz_l2, r2_wz_l2 = _rmse_and_r2(wr_arr, l2_arr)
    rmse_wz_l1, r2_wz_l1 = _rmse_and_r2(wr_arr, l1_arr)
    print(
        f"  [Exp B1] clk vs L2: RMSE={rmse_clk_l2:.4f}, R2={r2_clk_l2:.4f} | "
        f"vs L1: RMSE={rmse_clk_l1:.4f}, R2={r2_clk_l1:.4f}"
    )
    print(
        f"  [Exp B1] wZ  vs L2: RMSE={rmse_wz_l2:.4f}, R2={r2_wz_l2:.4f} | "
        f"vs L1: RMSE={rmse_wz_l1:.4f}, R2={r2_wz_l1:.4f} | done in {time.perf_counter() - t0:.2f}s"
    )
    assert rmse_clk_l2 < 0.05 and rmse_clk_l1 > 0.20 and r2_clk_l2 > 0.94

    meta: dict[str, object] = {
        "n_bar": (cx.N0, cx.N1, cx.N2, cx.N3),
        "c_akn": wg.c_akn,
        "c_akn_lump": wg.c_akn_lump,
        "betas": b_arr.tolist(),
        "clk_ratio": cr_arr.tolist(),
        "wZ_inv_ratio": wr_arr.tolist(),
        "betas_lump": betas_l,
        "clk_lump": clk_l,
        "rmse_clk_l2": rmse_clk_l2,
        "r2_clk_l2": r2_clk_l2,
        "rmse_clk_l1": rmse_clk_l1,
        "r2_clk_l1": r2_clk_l1,
        "rmse_wz_l2": rmse_wz_l2,
        "r2_wz_l2": r2_wz_l2,
        "rmse_wz_l1": rmse_wz_l1,
        "r2_wz_l1": r2_wz_l1,
        "max_norm_drift": max_norm_drift,
    }
    return rows, meta


def run_exp_b2() -> tuple[list[dict[str, object]], dict[str, object]]:
    """Exp B2: Compiled cell core vs. uncompiled gap flux — Shapiro doubling & Fresnel mirror."""
    print("[Exp B2] Building R_phys=6.5 pruned AKN ball for cell-vs-gap Maxwell optics...")
    t0 = time.perf_counter()
    cx = PrunedWhitneyAKNComplex(R_phys=6.5)
    mx = CellGapMaxwellEngine(cx)
    const = mx.verify_uniform_constitutive(eps_val=1.7, mu_inv_val=0.6)
    print(
        f"  Ball N=({cx.N0},{cx.N1},{cx.N2},{cx.N3}), uniform c_err={const['c_rel_err']:.2e}, "
        f"Z_err={const['Z_rel_err']:.2e}"
    )
    assert max(const["c_rel_err"], const["Z_rel_err"]) < 1e-13

    r_c = np.linalg.norm(cx.cell_ctr, axis=1)
    u_gauss = np.exp(-0.40 * np.exp(-0.5 * (r_c / 1.35) ** 2))
    u_sharp = np.where(cx.cell_ctr[:, 0] > 0.0, 0.67, 1.0)

    def _run_suite(
        subexp: str,
        u_c: np.ndarray,
        x0_x: float,
        k_x: float,
        sig_par: float,
        sig_perp: float,
        n_steps: int,
        check_rev: bool,
    ) -> tuple[list[dict[str, object]], dict[str, dict[str, float]]]:
        dt = 0.04
        snap_steps = (100, 125, 150)  # t = 4.0, 5.0, 6.0
        D0, B0 = mx.make_right_moving_pulse((x0_x, 0.0, 0.0), k_x=k_x, sig_par=sig_par, sig_perp=sig_perp, pol_axis=1)
        models = [
            ("decoupled", np.ones(cx.N3), np.ones(cx.N3), 1.0),
            ("scalar_bw_g0", u_c ** -1.0, u_c ** 1.0, 1.0),
            ("impedance_matched_gr_g1", u_c ** -2.0, u_c ** 2.0, 1.0),
            ("asymmetric_edge_tax", u_c ** -4.0, np.ones(cx.N3), float(np.min(u_c) ** 2)),
        ]
        print(f"  [{subexp}] kx={k_x:.2f}, u_min={float(np.min(u_c)):.4f}, n_steps={n_steps}")
        s_rows: list[dict[str, object]] = []
        summary: dict[str, dict[str, float]] = {}
        flat_res = None
        for mname, ec, mc, z_min in models:
            sys_m = mx.assemble_cell_gap_maxwell(ec, mc, factorize=True)
            n_rev = 40 if (check_rev and mname in ("impedance_matched_gr_g1", "asymmetric_edge_tax")) else 0
            res = mx.run_pulse(sys_m, D0, B0, dt=dt, n_steps=n_steps, x_det=2.4, det_sig=0.6, x_back=-1.5, snap_steps=snap_steps, n_rev=n_rev)
            assert float(res["max_gauss_rel"]) < 1e-13
            assert float(res["max_divb_rel"]) < 1e-13
            if n_rev > 0:
                assert float(res["rev_err"]) < 1e-12
            if mname == "decoupled":
                flat_res = res
            assert flat_res is not None
            dt_sh = float(res["t_peak"]) - float(flat_res["t_peak"])
            back_arr = np.asarray(res["back_frac"], dtype=np.float64)
            back_flat = np.asarray(flat_res["back_frac"], dtype=np.float64)
            r_back_t5 = float(back_arr[125] - back_flat[125])
            r_scat_t4 = mx.scattered_back_fraction(res["snaps"][100], flat_res["snaps"][100], float(flat_res["H0"]), x_back=-1.5)  # type: ignore[index]
            r_scat_t5 = mx.scattered_back_fraction(res["snaps"][125], flat_res["snaps"][125], float(flat_res["H0"]), x_back=-1.5)  # type: ignore[index]
            print(
                f"    {mname:24s}: t_pk={res['t_peak']:.3f} (dt={dt_sh:+.3f}), R_back(t=5)={r_back_t5:+.5f}, "
                f"R_scat(t=4/5)={r_scat_t4:.5f}/{r_scat_t5:.5f}, gauss={res['max_gauss_rel']:.2e}"
            )
            summary[mname] = {
                "t_peak": float(res["t_peak"]),
                "dt_delay": dt_sh,
                "R_back_t5": r_back_t5,
                "R_scat_t4": r_scat_t4,
                "R_scat_t5": r_scat_t5,
                "Z_min": z_min,
                "max_gauss": float(res["max_gauss_rel"]),
                "max_divb": float(res["max_divb_rel"]),
                "rev_err": float(res["rev_err"]),
            }
            s_rows.append(
                {
                    "exp": subexp,
                    "model_or_eta": mname,
                    "param_value": z_min,
                    "t_or_delay": dt_sh,
                    "obs_primary": float(res["t_peak"]),
                    "obs_secondary": r_back_t5,
                    "obs_tertiary": r_scat_t4,
                    "obs_quaternary": r_scat_t5,
                    "max_err_or_drift": max(float(res["max_gauss_rel"]), float(res["max_divb_rel"]), float(res["rev_err"])),
                }
            )
        return s_rows, summary

    r_b2a, s_b2a = _run_suite("B2A_gauss_kx08", u_gauss, -3.8, 0.80, 0.85, 1.80, 220, check_rev=True)
    r_b2a_hi, s_b2a_hi = _run_suite("B2A_gauss_kx18_ctrl", u_gauss, -3.8, 1.80, 0.75, 1.25, 220, check_rev=False)
    r_b2b, s_b2b = _run_suite("B2B_sharp_step_kx08", u_sharp, -3.4, 0.80, 0.85, 1.80, 200, check_rev=False)

    sh_ratio = s_b2a["impedance_matched_gr_g1"]["dt_delay"] / s_b2a["scalar_bw_g0"]["dt_delay"]
    mirror_ratio_t4 = s_b2b["asymmetric_edge_tax"]["R_scat_t4"] / max(s_b2b["impedance_matched_gr_g1"]["R_scat_t4"], 1e-30)
    mirror_ratio_t5 = s_b2b["asymmetric_edge_tax"]["R_scat_t5"] / max(s_b2b["impedance_matched_gr_g1"]["R_scat_t5"], 1e-30)
    print(
        f"  [Exp B2] Shapiro ratio GR/g0={sh_ratio:.3f}x | Sharp-step Fresnel mirror ratio "
        f"asym/GR: t=4 -> {mirror_ratio_t4:.2f}x, t=5 -> {mirror_ratio_t5:.2f}x | done in {time.perf_counter() - t0:.2f}s"
    )
    assert 1.7 < sh_ratio < 2.4
    assert mirror_ratio_t4 > 3.0

    meta: dict[str, object] = {
        "n_ball": (cx.N0, cx.N1, cx.N2, cx.N3),
        "c_rel_err": const["c_rel_err"],
        "Z_rel_err": const["Z_rel_err"],
        "b2a": s_b2a,
        "b2a_hi": s_b2a_hi,
        "b2b": s_b2b,
        "sh_ratio": sh_ratio,
        "mirror_ratio_t4": mirror_ratio_t4,
        "mirror_ratio_t5": mirror_ratio_t5,
    }
    return r_b2a + r_b2a_hi + r_b2b, meta


def run_exp_b3() -> tuple[list[dict[str, object]], dict[str, object]]:
    """Exp B3: Kugelblitz pure-light clock redshift (B3A) and Birkhoff conversion (B3B)."""
    print("[Exp B3] Building R_phys=5.5 ball with CellGapGravityEngine (kappa_G=1.2, g_max=1.0)...")
    t0 = time.perf_counter()
    cg = CellGapGravityEngine(R_phys=5.5)
    cx = cg.cx
    eng = cg.eng
    rev_err = cg.verify_reversibility(eta=1.0, n_rev=40, dt=0.04)
    print(f"  Ball N=({cx.N0},{cx.N1},{cx.N2},{cx.N3}), 40+40 Strang-Midpoint rev_err(eta=1)={rev_err:.2e}")
    assert rev_err < 1e-12

    rows: list[dict[str, object]] = []
    # --- B3A: Kugelblitz pure-light redshift ---
    print("  [B3A] Running pure-light Kugelblitz redshift (E_EM=6.0, weak KD probe N_occ=1e-3, m=1.8)...")
    B_kug = cg.make_central_em_template(sigma=1.3) * math.sqrt(6.0)
    psi_pr = eng.make_even_packet(np.zeros(3), sigma=1.1, n_occ=1e-3)
    dt = 0.05
    ns_a = 90
    t_a = np.arange(ns_a + 1, dtype=np.float64) * dt
    b3a_res: dict[float, dict[str, float]] = {}

    for eta in (0.0, 1.0):
        phi = np.zeros(cx.N0, dtype=np.float64)
        pi = np.zeros(cx.N0, dtype=np.float64)
        psi = psi_pr.copy()
        E = np.zeros(cx.N1, dtype=np.float64)
        B = B_kug.copy()
        pmin = np.zeros(ns_a + 1, dtype=np.float64)
        gtr = np.zeros(ns_a + 1, dtype=np.float64)
        for s in range(ns_a + 1):
            pmin[s] = float(np.min(phi))
            Mp = eng.M_flat @ psi
            gtr[s] = float(np.real(np.vdot(psi, eng.gam * Mp)) / max(float(np.real(np.vdot(psi, Mp))), 1e-30))
            if s < ns_a:
                phi, pi, psi, E, B = cg.strang_step_eta(phi, pi, psi, E, B, 1.8, dt, 1.2, 1.0, eta)
        wz, n_zc = zero_crossing_freq(t_a, gtr, 0.5, 4.0)
        b3a_res[eta] = {"phi_min": float(np.min(pmin)), "w_Z": wz, "n_zc": float(n_zc)}
        print(f"    eta={eta:.1f}: min(Phi)={np.min(pmin):.4f}, w_Z={wz:.4f} (n_zc={n_zc})")
        rows.append(
            {
                "exp": "B3A_kugelblitz",
                "model_or_eta": f"eta_{eta:.1f}",
                "param_value": eta,
                "t_or_delay": 4.5,
                "obs_primary": float(np.min(pmin)),
                "obs_secondary": wz,
                "obs_tertiary": float(n_zc),
                "obs_quaternary": 6.0,
                "max_err_or_drift": rev_err,
            }
        )

    kug_ratio = b3a_res[1.0]["w_Z"] / b3a_res[0.0]["w_Z"]
    print(f"    B3A Kugelblitz redshift ratio w_Z(eta=1)/w_Z(eta=0) = {kug_ratio:.4f}")
    assert b3a_res[0.0]["phi_min"] > -0.01
    assert b3a_res[1.0]["phi_min"] < -0.15
    assert kug_ratio < 0.94

    # --- B3B: Compiled-to-uncompiled Birkhoff conversion ---
    print("  [B3B] Running compiled->uncompiled Birkhoff test (t_conv=2.5, t_end=6.0)...")
    psi0 = eng.make_positive_packet(np.zeros(3), m_val=1.8, sigma=1.1, n_occ=1.0)
    psi0 *= math.sqrt(6.0 / float(np.sum(eng.cell_energies_kd(psi0, 1.8))))
    phi_stat = cg.solve_self_consistent_static_well(psi0, 1.8, kappa_G=1.2, g_max=1.0, n_fp=12)
    B_src = cg.make_central_em_template(sigma=1.1)

    rv = np.linalg.norm(cx.pos0, axis=1)
    sh = (rv >= 3.0) & (rv <= 3.4)
    r_c = np.linalg.norm(cx.cell_ctr, axis=1)
    phi_ext_stat = float(np.mean(phi_stat[sh]))

    ns_b = 120
    t_b = np.arange(ns_b + 1, dtype=np.float64) * dt
    t_conv = 2.5
    b3b_ext: dict[float, list[float]] = {}
    b3b_em_out: dict[float, list[float]] = {}
    max_xfer_all = 0.0

    for eta in (0.0, 1.0):
        phi = phi_stat.copy()
        pi = np.zeros(cx.N0, dtype=np.float64)
        psi = psi0.copy()
        E = np.zeros(cx.N1, dtype=np.float64)
        B = np.zeros(cx.N2, dtype=np.float64)
        f_prev = 1.0
        max_xfer = 0.0
        ext_tr: list[float] = []
        em_out_tr: list[float] = []
        for s in range(ns_b + 1):
            t_cur = float(t_b[s])
            ext_val = float(np.mean(phi[sh]))
            em_c = eng.cell_energies_em(E, B)
            em_out = float(np.sum(em_c[r_c >= 3.0]))
            kd_tot = float(np.sum(eng.cell_energies_kd(psi, 1.8)))
            em_tot = float(np.sum(em_c))
            ext_tr.append(ext_val)
            em_out_tr.append(em_out)
            if s % 10 == 0:  # log every 0.5 time units into CSV
                rows.append(
                    {
                        "exp": "B3B_birkhoff",
                        "model_or_eta": f"eta_{eta:.1f}",
                        "param_value": eta,
                        "t_or_delay": t_cur,
                        "obs_primary": ext_val,
                        "obs_secondary": em_out,
                        "obs_tertiary": kd_tot,
                        "obs_quaternary": em_tot,
                        "max_err_or_drift": max_xfer,
                    }
                )
            if s < ns_b:
                phi, pi, psi, E, B = cg.strang_step_eta(phi, pi, psi, E, B, 1.8, dt, 1.2, 1.0, eta)
                t_next = (s + 1) * dt
                if t_next <= t_conv + 1e-12:
                    f_next = 0.5 * (1.0 + math.cos(math.pi * min(t_next / t_conv, 1.0)))
                    psi, E, B, err_x = cg.uncompile_energy_transfer(psi, E, B, 1.8, B_src, f_prev, f_next)
                    max_xfer = max(max_xfer, err_x)
                    f_prev = f_next
        b3b_ext[eta] = ext_tr
        b3b_em_out[eta] = em_out_tr
        max_xfer_all = max(max_xfer_all, max_xfer)
        print(
            f"    eta={eta:.1f}: max_xfer={max_xfer:.2e} | Phi_ext(t=0,2,3.5,5,6)="
            f"{[round(ext_tr[int(round(tv/dt))], 4) for tv in (0.0, 2.0, 3.5, 5.0, 6.0)]}"
        )

    assert max_xfer_all < 1e-10
    i35 = int(round(3.5 / dt))
    d_eta1 = abs(b3b_ext[1.0][i35] - phi_ext_stat)
    d_eta0 = abs(b3b_ext[0.0][i35] - phi_ext_stat)
    birkhoff_ratio = d_eta1 / max(d_eta0, 1e-30)
    print(
        f"  [Exp B3] At t=3.5: |Phi_ext-Phi_stat| ratio (eta=1 / eta=0) = {birkhoff_ratio:.4f} | "
        f"done in {time.perf_counter() - t0:.2f}s"
    )
    assert birkhoff_ratio < 0.35

    meta: dict[str, object] = {
        "n_ball": (cx.N0, cx.N1, cx.N2, cx.N3),
        "rev_err": rev_err,
        "b3a": b3a_res,
        "kug_ratio": kug_ratio,
        "t_b": t_b.tolist(),
        "phi_ext_stat": phi_ext_stat,
        "b3b_ext_0": b3b_ext[0.0],
        "b3b_ext_1": b3b_ext[1.0],
        "b3b_em_out_1": b3b_em_out[1.0],
        "max_xfer_err": max_xfer_all,
        "birkhoff_ratio_t35": birkhoff_ratio,
    }
    return rows, meta

def make_figure(
    m1: dict[str, object],
    m2: dict[str, object],
    m3: dict[str, object],
    out_path: Path,
) -> None:
    """Render clean white-background Okabe-Ito 3-panel audit figure (Exp B1-B3)."""
    BLUE = "#0072B2"
    VERM = "#D55E00"
    GREEN = "#009E73"
    ORANGE = "#E69F00"
    BLACK = "#111827"
    GRAY = "#64748B"

    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "font.size": 9.3,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "legend.fontsize": 7.5,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=180)
    fig.subplots_adjust(left=0.052, right=0.955, top=0.835, bottom=0.145, wspace=0.33)
    fig.suptitle(
        "3D Kinematic Time Dilation & Compiled Cell vs. Uncompiled Gap Curved Optics (Exp B1-B3)",
        fontsize=12.4,
        fontweight="bold",
        color=BLACK,
        y=0.955,
    )
    fig.text(
        0.5,
        0.898,
        "Hybrid-Whitney AKN Quasicrystal  |  Zero FFTs  |  Exact Unitary & Symplectic Audits",
        ha="center",
        fontsize=9.0,
        color="#475569",
    )

    # Panel (a): Exp B1 — L1 vs L2 clock dilation
    ax = axes[0]
    ax.grid(True, linestyle="--", alpha=0.8)
    b_fine = np.linspace(0.0, 0.85, 100)
    ax.plot(b_fine, np.sqrt(1.0 - b_fine ** 2), color=BLACK, linewidth=1.8, label=r"L2 Pythagorean $\sqrt{1-(v/c)^2}$")
    ax.plot(b_fine, 1.0 - b_fine, color=GRAY, linestyle="--", linewidth=1.5, label=r"L1 Linear $1-|v|/c$")
    ax.plot(m1["betas"], m1["clk_ratio"], "o-", color=BLUE, linewidth=2.0, markersize=6.5, label=r"Live $\omega_{\mathrm{clk}}/\omega_{\mathrm{clk}}(0)$ (cons. $M_0$)")
    ax.plot(m1["betas"], m1["wZ_inv_ratio"], "s--", color=GREEN, linewidth=1.6, markersize=5.8, label=r"Live $\omega_Z(0)/\omega_Z(v)$ (ZB)")
    ax.plot(m1["betas_lump"], m1["clk_lump"], "^:", color=ORANGE, linewidth=1.3, markersize=5.0, alpha=0.85, label=r"Lumped $D_0$ ref (UV rollover)")
    ax.set_xlabel(r"Group velocity $v / c_{\mathrm{AKN}}$")
    ax.set_ylabel(r"Normalized clock rate")
    ax.set_title(r"(a) Exp B1: L1 vs. L2 Time Dilation (3D Waveguide)")
    ax.set_xlim(-0.02, 0.84)
    ax.set_ylim(0.18, 1.06)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="#CBD5E1")
    ax.text(
        0.97,
        0.95,
        f"clk vs L2: RMSE={m1['rmse_clk_l2']:.3f}, $R^2$={m1['r2_clk_l2']:.3f}\n"
        f"clk vs L1: RMSE={m1['rmse_clk_l1']:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    # Panel (b): Exp B2 — Shapiro doubling & Fresnel mirror test
    ax = axes[1]
    ax.grid(True, linestyle="--", alpha=0.8, axis="y")
    lbls = [
        "Decoupled\n($Z=1$)",
        r"Scalar $\gamma=0$" + "\n($Z=1$)",
        r"Full GR $\gamma=1$" + "\n($Z=1$)",
        "Asym. tax\n($Z=u^2$)",
    ]
    keys = ["decoupled", "scalar_bw_g0", "impedance_matched_gr_g1", "asymmetric_edge_tax"]
    x = np.arange(4)
    w = 0.36
    b2a = m2["b2a"]
    b2b = m2["b2b"]
    delays = [b2a[k]["dt_delay"] for k in keys]  # type: ignore[index]
    r_scats = [100.0 * b2b[k]["R_scat_t4"] for k in keys]  # type: ignore[index]
    ax.bar(x - w / 2, delays, width=w, color=BLUE, edgecolor=BLACK, linewidth=0.6, label=r"B2A Shapiro delay $\Delta t$ (smooth)")
    ax.set_ylabel(r"Arrival delay $\Delta t$ (code units)", color=BLUE)
    ax.tick_params(axis="y", labelcolor=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.9)
    ax.set_ylim(0.0, max(delays) * 1.32)
    ax2 = ax.twinx()
    ax2.bar(x + w / 2, r_scats, width=w, color=VERM, edgecolor=BLACK, linewidth=0.6, label=r"B2B Fresnel $R_{\mathrm{scat}}(t=4)$ (%)")
    ax2.set_ylabel(r"Scattered reflection $R_{\mathrm{scat}}$ (%)", color=VERM)
    ax2.tick_params(axis="y", labelcolor=VERM)
    ax2.set_ylim(0.0, max(r_scats) * 1.38)
    ax.set_title(r"(b) Exp B2: Shapiro Delay & Vacuum Fresnel Mirror")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CBD5E1")
    ax.text(
        0.03,
        0.74,
        f"GR/g0 delay: {m2['sh_ratio']:.2f}x\n"
        f"Asym/GR $R_{{\\mathrm{{scat}}}}$: {m2['mirror_ratio_t4']:.2f}x (t=4)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    # Panel (c): Exp B3 — Birkhoff exterior potential + Kugelblitz inset
    ax = axes[2]
    ax.grid(True, linestyle="--", alpha=0.8)
    tb = np.asarray(m3["t_b"], dtype=np.float64)
    ax.axhline(float(m3["phi_ext_stat"]), color=GRAY, linestyle=":", linewidth=1.3, label=r"Initial static $\Phi_{\mathrm{ext}}(0)$")
    ax.axvline(2.5, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax.text(2.56, -0.056, r"$t_{\mathrm{conv}}=2.5$", fontsize=7.2, color="#475569")
    ax.plot(tb, m3["b3b_ext_0"], color=VERM, linewidth=2.0, label=r"$\eta=0$ (light uncoupled)")
    ax.plot(tb, m3["b3b_ext_1"], color=BLUE, linewidth=2.0, label=r"$\eta=1$ (light gravitates)")
    ax.set_xlabel(r"Coordinate time $t$")
    ax.set_ylabel(r"Exterior potential $\Phi_{\mathrm{ext}}(r=3.2, t)$")
    ax.set_title(r"(c) Exp B3: Birkhoff Conversion & Kugelblitz Redshift")
    ax.set_xlim(0.0, 6.0)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="#CBD5E1")
    b3a = m3["b3a"]
    ax_in = ax.inset_axes([0.52, 0.56, 0.44, 0.36])
    ax_in.set_facecolor("#F8FAFC")
    ax_in.bar([0, 1], [b3a[0.0]["w_Z"], b3a[1.0]["w_Z"]], color=[VERM, BLUE], width=0.58, edgecolor=BLACK, linewidth=0.5)  # type: ignore[index]
    ax_in.set_xticks([0, 1])
    ax_in.set_xticklabels([r"$\eta=0$", r"$\eta=1$"], fontsize=7.3)
    ax_in.set_ylim(3.2, 4.4)
    ax_in.set_title(rf"B3A Probe $\omega_Z$ ($\times{m3['kug_ratio']:.3f}$)", fontsize=7.5, fontweight="bold")
    ax_in.tick_params(axis="y", labelsize=6.8)
    ax_in.grid(True, linestyle=":", alpha=0.6, axis="y")

    fig.savefig(out_path, dpi=180, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> None:
    t_all = time.perf_counter()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_ast = audit_zero_fft([_REPO_ROOT / "engines" / "curved_optics_clocks_engine.py", Path(__file__).resolve()])
    print(f"[AST Zero-FFT Audit] PASS ({n_ast} files, 0 FFT imports/calls)")

    b1_rows, m1 = run_exp_b1()
    b2_rows, m2 = run_exp_b2()
    b3_rows, m3 = run_exp_b3()

    summary_rows: list[dict[str, object]] = [
        {"experiment": "B1_time_dilation_L2", "metric": "rmse_clk_vs_L2", "value": m1["rmse_clk_l2"], "target_or_ref": "<0.05", "status": "PASS"},
        {"experiment": "B1_time_dilation_L2", "metric": "r2_clk_vs_L2", "value": m1["r2_clk_l2"], "target_or_ref": ">0.94", "status": "PASS"},
        {"experiment": "B1_time_dilation_L1", "metric": "rmse_clk_vs_L1", "value": m1["rmse_clk_l1"], "target_or_ref": ">0.20_falsified", "status": "PASS"},
        {"experiment": "B1_zb_dilation_L2", "metric": "rmse_wZ_vs_L2", "value": m1["rmse_wz_l2"], "target_or_ref": "info", "status": "INFO"},
        {"experiment": "B2_uniform_constit", "metric": "max_c_Z_rel_err", "value": max(float(m2["c_rel_err"]), float(m2["Z_rel_err"])), "target_or_ref": "<1e-13", "status": "PASS"},
        {"experiment": "B2A_shapiro_doubling", "metric": "ratio_gr_over_g0", "value": m2["sh_ratio"], "target_or_ref": "2.00", "status": "PASS"},
        {"experiment": "B2B_fresnel_mirror", "metric": "R_scat_asym_over_gr_t4", "value": m2["mirror_ratio_t4"], "target_or_ref": ">3.0", "status": "PASS"},
        {"experiment": "B2B_fresnel_mirror", "metric": "R_scat_asym_over_gr_t5", "value": m2["mirror_ratio_t5"], "target_or_ref": "info", "status": "INFO"},
        {"experiment": "B3_reversibility", "metric": "strang_40p40_rev_err_eta1", "value": m3["rev_err"], "target_or_ref": "<1e-12", "status": "PASS"},
        {"experiment": "B3A_kugelblitz", "metric": "wZ_eta1_over_eta0", "value": m3["kug_ratio"], "target_or_ref": "<0.94", "status": "PASS"},
        {"experiment": "B3B_birkhoff", "metric": "dPhi_ext_eta1_over_eta0_t35", "value": m3["birkhoff_ratio_t35"], "target_or_ref": "<0.35", "status": "PASS"},
        {"experiment": "B3B_birkhoff", "metric": "max_energy_transfer_err", "value": m3["max_xfer_err"], "target_or_ref": "<1e-10", "status": "PASS"},
    ]

    write_csv_checked(_OUT_DIR / "curved_optics_clocks_summary.csv", summary_rows)
    write_csv_checked(_OUT_DIR / "exp_b1_l1_l2_time_dilation.csv", b1_rows)
    write_csv_checked(_OUT_DIR / "exp_b2_b3_cell_gap_gravity.csv", b2_rows + b3_rows)
    fig_path = _OUT_DIR / "curved_optics_clocks_audit.png"
    make_figure(m1, m2, m3, fig_path)
    print(f"[ALL PASS] Exported 3 zero-NaN CSVs and {fig_path.name} in {time.perf_counter() - t_all:.2f}s")


if __name__ == "__main__":
    main()
