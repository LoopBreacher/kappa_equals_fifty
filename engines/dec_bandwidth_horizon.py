r"""Phase 13 engine: Finite-rate causal lapse budget, kappa=50 deadlock, 3D spherical horizon & area laws.

Implements all five Phase 13 investigations strictly without FFTs or periodic
global grids, reusing the canonical 120-cell (S^3 universal cover of S^3 / I*), frustrated 6D -> 3D
quasicrystal (shift = (0.013, 0.017, 0.019)), and Ammann-Kramer-Neri (AKN) DEC
cochain complex:

- Exp 13A: 3-channel causal lapse-budget competition (B_alloc = g^2 + alpha^2 + v^2 -> 1)
- Exp 13B: Pure-integer kappa=50 jamming & Born-Infeld deadlock prevention (dE_int === 0)
- Exp 13C: Kahler-Dirac Schwarzschild blueshift ceiling & charged antiparticle conversion
- Exp 13D: True 3D spherical Flamm-Schwarzschild horizon (3D Cubic vs 3D AKN DEC balls)
- Exp 13E: Holographic area law (S ~ r_H^2) vs volume law (S ~ r_H^3) across all 3 layers

Scope note: This module studies classical and first-quantized horizon kinematics
(blueshift saturation at the discrete Bragg ceiling, isotropic stretched-horizon
retention, and near-horizon Dirac-sea parity inversion) alongside static vacuum
and combinatorial area laws (S propto r_H^2). It does NOT model second-quantized
thermal Hawking evaporation or derive Newton's gravitational constant G_N.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix, diags
from scipy.spatial import cKDTree
from scipy.special import gammaln

from core.cochain_akn import AKNCochainComplex
from core.constants import KAPPA
from core.quasicrystal_6d3d import IcosahedralQuasicrystal6D3D
from core.topology_120cell import Topology120Cell
from engines.pure_integer_gravity_fsm import PureIntegerGravityFSM


@dataclass
class CubicDECComplex:
    """Minimal 3D cubic DEC ball (Z^3 intersected with ||n|| <= R_phys) matching AKNCochainComplex."""

    R_phys: float
    N0: int
    N1: int
    N2: int
    N3: int
    pos0: np.ndarray
    edge_mid: np.ndarray
    f_ctr: np.ndarray
    cell_ctr: np.ndarray
    d0: csr_matrix
    d1: csr_matrix
    d2: csr_matrix
    star0: np.ndarray
    star1: np.ndarray
    star2: np.ndarray
    star3: np.ndarray
    chi: int
    nnz_d1d0: int
    nnz_d2d1: int


def build_cubic_dec_ball(R_phys: float = 9.0) -> CubicDECComplex:
    """Construct exact DEC cochain complex on Z^3 inside Euclidean radius R_phys."""
    r_lim = int(math.floor(float(R_phys)))
    r2_lim = float(R_phys) ** 2 + 1e-12
    pts: list[tuple[float, float, float]] = []
    pmap: dict[tuple[int, int, int], int] = {}
    for x in range(-r_lim, r_lim + 1):
        for y in range(-r_lim, r_lim + 1):
            for z in range(-r_lim, r_lim + 1):
                if x * x + y * y + z * z <= r2_lim:
                    pmap[(x, y, z)] = len(pts)
                    pts.append((float(x), float(y), float(z)))

    pos0 = np.ascontiguousarray(pts, dtype=np.float64)
    n0 = len(pts)
    dirs = ((1, 0, 0), (0, 1, 0), (0, 0, 1))

    e_map: dict[tuple[int, int], int] = {}
    ev: list[int] = []
    eu: list[int] = []
    emid: list[tuple[float, float, float]] = []
    for i, (x, y, z) in enumerate(pts):
        ix, iy, iz = int(x), int(y), int(z)
        for a, (dx, dy, dz) in enumerate(dirs):
            j = pmap.get((ix + dx, iy + dy, iz + dz), -1)
            if j >= 0:
                e_map[(i, a)] = len(ev)
                ev.append(i)
                eu.append(j)
                emid.append((x + 0.5 * dx, y + 0.5 * dy, z + 0.5 * dz))

    n1 = len(ev)
    edges = np.column_stack([ev, eu]).astype(np.int32)
    edge_mid = np.ascontiguousarray(emid, dtype=np.float64)
    e_ar = np.arange(n1, dtype=np.int32)
    d0 = coo_matrix(
        (
            np.concatenate([-np.ones(n1, dtype=np.float64), np.ones(n1, dtype=np.float64)]),
            (np.concatenate([e_ar, e_ar]), np.concatenate([edges[:, 0], edges[:, 1]])),
        ),
        shape=(n1, n0),
    ).tocsr()

    f_map: dict[tuple[int, int, int], int] = {}
    d1_r: list[int] = []
    d1_c: list[int] = []
    d1_v: list[float] = []
    fctr: list[tuple[float, float, float]] = []
    for i, (x, y, z) in enumerate(pts):
        ix, iy, iz = int(x), int(y), int(z)
        for a in range(3):
            da = dirs[a]
            ia = pmap.get((ix + da[0], iy + da[1], iz + da[2]), -1)
            if ia < 0:
                continue
            for b in range(a + 1, 3):
                db = dirs[b]
                ib = pmap.get((ix + db[0], iy + db[1], iz + db[2]), -1)
                iab = pmap.get((ix + da[0] + db[0], iy + da[1] + db[1], iz + da[2] + db[2]), -1)
                if ib < 0 or iab < 0:
                    continue
                fid = len(fctr)
                f_map[(i, a, b)] = fid
                d1_r.extend((fid, fid, fid, fid))
                d1_c.extend((e_map[(i, a)], e_map[(ia, b)], e_map[(ib, a)], e_map[(i, b)]))
                d1_v.extend((1.0, 1.0, -1.0, -1.0))
                fctr.append(
                    (x + 0.5 * (da[0] + db[0]), y + 0.5 * (da[1] + db[1]), z + 0.5 * (da[2] + db[2]))
                )

    n2 = len(fctr)
    d1 = coo_matrix((d1_v, (d1_r, d1_c)), shape=(n2, n1)).tocsr()
    f_ctr = np.ascontiguousarray(fctr, dtype=np.float64)

    d2_r: list[int] = []
    d2_c: list[int] = []
    d2_v: list[float] = []
    cctr: list[tuple[float, float, float]] = []
    cid = 0
    for i, (x, y, z) in enumerate(pts):
        ix, iy, iz = int(x), int(y), int(z)
        if min(
            pmap.get((ix + dx, iy + dy, iz + dz), -1)
            for dx in (0, 1)
            for dy in (0, 1)
            for dz in (0, 1)
        ) < 0:
            continue
        ia = pmap[(ix + 1, iy, iz)]
        ib = pmap[(ix, iy + 1, iz)]
        ic = pmap[(ix, iy, iz + 1)]
        fbc0, fbc1 = f_map[(i, 1, 2)], f_map[(ia, 1, 2)]
        fac0, fac1 = f_map[(i, 0, 2)], f_map[(ib, 0, 2)]
        fab0, fab1 = f_map[(i, 0, 1)], f_map[(ic, 0, 1)]
        d2_r.extend((cid, cid, cid, cid, cid, cid))
        d2_c.extend((fbc1, fbc0, fac1, fac0, fab1, fab0))
        d2_v.extend((1.0, -1.0, -1.0, 1.0, 1.0, -1.0))
        cctr.append((x + 0.5, y + 0.5, z + 0.5))
        cid += 1

    n3 = cid
    d2 = coo_matrix((d2_v, (d2_r, d2_c)), shape=(n3, n2)).tocsr()
    cell_ctr = np.ascontiguousarray(cctr, dtype=np.float64)

    d1d0 = d1 @ d0
    d1d0.eliminate_zeros()
    d2d1 = d2 @ d1
    d2d1.eliminate_zeros()
    chi = n0 - n1 + n2 - n3
    assert chi == 1, f"Cubic 3-ball Euler characteristic must be 1, got {chi}"
    assert d1d0.nnz == 0, f"Cubic d1 @ d0 != 0 (nnz={d1d0.nnz})"
    assert d2d1.nnz == 0, f"Cubic d2 @ d1 != 0 (nnz={d2d1.nnz})"

    return CubicDECComplex(
        R_phys=float(R_phys),
        N0=n0,
        N1=n1,
        N2=n2,
        N3=n3,
        pos0=pos0,
        edge_mid=edge_mid,
        f_ctr=f_ctr,
        cell_ctr=cell_ctr,
        d0=d0,
        d1=d1,
        d2=d2,
        star0=np.ones(n0, dtype=np.float64),
        star1=np.ones(n1, dtype=np.float64),
        star2=np.ones(n2, dtype=np.float64),
        star3=np.ones(n3, dtype=np.float64),
        chi=chi,
        nnz_d1d0=int(d1d0.nnz),
        nnz_d2d1=int(d2d1.nnz),
    )


def build_cubic_graph(R_phys: float = 7.0) -> tuple[np.ndarray, np.ndarray]:
    """Return 3D positions and unit edges of Z^3 inside Euclidean radius R_phys."""
    r_lim = int(math.floor(float(R_phys)))
    r2_lim = float(R_phys) ** 2 + 1e-12
    pts: list[tuple[float, float, float]] = []
    pmap: dict[tuple[int, int, int], int] = {}
    for x in range(-r_lim, r_lim + 1):
        for y in range(-r_lim, r_lim + 1):
            for z in range(-r_lim, r_lim + 1):
                if x * x + y * y + z * z <= r2_lim:
                    pmap[(x, y, z)] = len(pts)
                    pts.append((float(x), float(y), float(z)))
    edges: list[tuple[int, int]] = []
    for i, (x, y, z) in enumerate(pts):
        ix, iy, iz = int(x), int(y), int(z)
        for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            j = pmap.get((ix + dx, iy + dy, iz + dz), -1)
            if j >= 0:
                edges.append((i, j))
    return np.ascontiguousarray(pts, dtype=np.float64), np.ascontiguousarray(edges, dtype=np.int32)


def build_kd_operators(
    cx: AKNCochainComplex | CubicDECComplex,
) -> tuple[csr_matrix, csr_matrix, csr_matrix, csr_matrix, csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Construct orthonormalized Kahler-Dirac cochain operators from a DEC complex."""
    s0h = np.sqrt(cx.star0)
    s1h = np.sqrt(cx.star1)
    s2h = np.sqrt(cx.star2)
    s3h = np.sqrt(cx.star3)

    td0 = (diags(s1h) @ cx.d0 @ diags(1.0 / s0h)).tocsr()
    td1 = (diags(s2h) @ cx.d1 @ diags(1.0 / s1h)).tocsr()
    td2 = (diags(s3h) @ cx.d2 @ diags(1.0 / s2h)).tocsr()
    d0_op = (td0.T @ td0).tocsr()

    a_kd = bmat(
        [
            [None, -td0.T, None, None],
            [td0, None, -td1.T, None],
            [None, td1, None, -td2.T],
            [None, None, td2, None],
        ],
        format="csr",
    )
    gam = np.ascontiguousarray(
        np.concatenate(
            [
                np.ones(cx.N0, dtype=np.float64),
                -np.ones(cx.N1, dtype=np.float64),
                np.ones(cx.N2, dtype=np.float64),
                -np.ones(cx.N3, dtype=np.float64),
            ]
        ),
        dtype=np.float64,
    )
    pos_all = np.ascontiguousarray(
        np.vstack([cx.pos0, cx.edge_mid, cx.f_ctr, cx.cell_ctr]), dtype=np.float64
    )
    return td0, td1, td2, d0_op, a_kd, gam, pos_all, s0h


def flamm_schwarzschild_lapse(
    r_euc: np.ndarray, r_H: float = 2.0, r_s: float = 2.5
) -> np.ndarray:
    """Invert exact Flamm-paraboloid proper radial distance rho(r_schw) to obtain lapse u(r)."""
    r_arr = np.asarray(r_euc, dtype=np.float64)
    rho = np.maximum(0.0, r_arr - float(r_H))
    u = np.zeros_like(r_arr, dtype=np.float64)
    mask = rho > 0.0
    if not np.any(mask):
        return u
    rh = rho[mask]
    rs = float(r_s)
    # Substitute y = sqrt(r_schw/r_s - 1) > 0 so f'(y) = 2*r_s*sqrt(1+y^2) is smooth at y=0
    y = rh / (2.0 * rs)
    for _ in range(15):
        sq = np.sqrt(1.0 + y * y)
        y = np.maximum(y - (rs * (y * sq + np.arcsinh(y)) - rh) / (2.0 * rs * sq), 0.0)
    u[mask] = y / np.sqrt(1.0 + y * y)
    return u


def _graph_laplacian(n_sites: int, edges: np.ndarray) -> csr_matrix:
    """Build combinatorial CSR graph Laplacian L = diag(deg) - A from undirected edges."""
    ei = np.ascontiguousarray(edges[:, 0], dtype=np.int32)
    ej = np.ascontiguousarray(edges[:, 1], dtype=np.int32)
    n_e = len(ei)
    e_idx = np.arange(n_e, dtype=np.int32)
    b_inc = coo_matrix(
        (
            np.concatenate([np.ones(n_e, dtype=np.float64), -np.ones(n_e, dtype=np.float64)]),
            (np.concatenate([ei, ej]), np.concatenate([e_idx, e_idx])),
        ),
        shape=(n_sites, n_e),
    ).tocsr()
    return (b_inc @ b_inc.T).tocsr()


def _dense_laplacian(n_sites: int, edges: np.ndarray) -> np.ndarray:
    """Build dense combinatorial graph Laplacian L = diag(deg) - A."""
    lap = np.zeros((n_sites, n_sites), dtype=np.float64)
    ei = edges[:, 0]
    ej = edges[:, 1]
    np.add.at(lap, (ei, ei), 1.0)
    np.add.at(lap, (ej, ej), 1.0)
    lap[ei, ej] = -1.0
    lap[ej, ei] = -1.0
    return lap


def _r2_zero_intercept(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit y = c * x through origin and return (c, R^2)."""
    denom = float(np.dot(x, x))
    coef = float(np.dot(x, y) / max(denom, 1e-30))
    pred = coef * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    return coef, 1.0 - ss_res / max(ss_tot, 1e-30)


class Phase13BandwidthHorizonEngine:
    """Unified Phase 13 verification engine spanning Exps 13A through 13E (zero FFTs)."""

    def run_exp13a_bandwidth_competition(
        self, R_phys: float = 14.5, dt: float = 0.20
    ) -> dict[str, object]:
        """Exp 13A: 3-channel causal lapse-budget competition B_alloc = g^2 + alpha^2 + v^2 -> 1."""
        t0 = time.perf_counter()
        qc = IcosahedralQuasicrystal6D3D(R_phys=float(R_phys))
        pos = qc.pos_3d
        r3 = qc.r_3d
        tree = cKDTree(pos)
        lap = _graph_laplacian(qc.N_sites, qc.edges)

        r_sp = np.maximum(0.0, r3 - 11.5)
        gam = 0.35 * (r_sp / 3.0) ** 2
        damp = 1.0 / (1.0 + 0.5 * float(dt) * gam)
        damp_m = 1.0 - 0.5 * float(dt) * gam

        inv_2s2_src = 0.5 / (1.05 ** 2)
        inv_2s2_read = 0.5 / (0.75 ** 2)
        dt2 = float(dt) ** 2

        def measure_arrival(
            x_emit: np.ndarray, d_arm: np.ndarray, v_vec: np.ndarray, max_steps: int = 140
        ) -> float:
            pp = np.zeros(qc.N_sites, dtype=np.float64)
            d2 = np.sum((pos - x_emit[None, :]) ** 2, axis=1)
            pc = float(dt) * np.exp(-d2 * inv_2s2_src)
            sig: list[float] = []
            ts: list[float] = []
            run_max = -1e9
            for k in range(1, max_steps + 1):
                t = k * float(dt)
                xm = x_emit + d_arm + v_vec * t
                if float(np.linalg.norm(xm)) > 11.4:
                    break
                r_dist = float(np.linalg.norm(xm - x_emit))
                idx = tree.query_ball_point(xm, 3.8)
                dd2 = np.sum((pos[idx] - xm[None, :]) ** 2, axis=1)
                w = np.exp(-dd2 * inv_2s2_read)
                val = r_dist * float(np.dot(w, pc[idx]) / max(float(np.sum(w)), 1e-30))
                sig.append(val)
                ts.append(t)
                if val > run_max:
                    run_max = val
                elif run_max > 0.25 and val < 0.70 * run_max and k > 10:
                    break
                pn = damp * (2.0 * pc - damp_m * pp - dt2 * lap.dot(pc))
                pp, pc = pc, pn

            sig_arr = np.asarray(sig, dtype=np.float64)
            ts_arr = np.asarray(ts, dtype=np.float64)
            kp = int(np.argmax(sig_arr[2:])) + 2
            if 1 <= kp < len(sig_arr) - 1:
                y0, y1, y2 = sig_arr[kp - 1], sig_arr[kp], sig_arr[kp + 1]
                denom = y0 - 2.0 * y1 + y2
                delta = (
                    float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                    if abs(denom) > 1e-30
                    else 0.0
                )
                return float(ts_arr[kp] + delta * float(dt))
            return float(ts_arr[kp])

        # Rest calibration across 3 transverse distances
        l_cal = (4.2, 6.2, 8.2)
        t_cal = [
            measure_arrival(np.zeros(3), np.array([dist_l, 0.0, 0.0]), np.zeros(3), max_steps=70)
            for dist_l in l_cal
        ]
        slope, t_delay = np.polyfit(np.asarray(l_cal, dtype=np.float64), np.asarray(t_cal), 1)
        c_pulse = float(1.0 / slope)
        t0_eff = float(t_cal[0] - float(t_delay))

        tracks = (
            ("Flat Vacuum", 0.00, 0.00, (0.00, 0.35, 0.55, 0.70, 0.80, 0.88)),
            ("Gravity Well", 0.25, 0.00, (0.00, 0.30, 0.50, 0.65, 0.75, 0.80)),
            ("Deep Kerr", 0.50, 0.25, (0.00, 0.18, 0.28, 0.36, 0.42)),
        )
        rows: list[dict[str, float | str]] = []
        u_meas_list: list[float] = []
        u_exact_list: list[float] = []

        for track_name, g2, a2, v_list in tracks:
            for v_om in v_list:
                b_alloc = float(g2 + a2 + v_om * v_om)
                u_exact = float(math.sqrt(max(0.0, 1.0 - b_alloc)))
                v_rel = c_pulse * np.array([v_om, -math.sqrt(a2), math.sqrt(g2)], dtype=np.float64)
                vn = float(np.linalg.norm(v_rel))
                if vn < 1e-12:
                    e_perp = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    x_emit = np.zeros(3, dtype=np.float64)
                else:
                    u_hat = v_rel / vn
                    ref = (
                        np.array([1.0, 0.0, 0.0], dtype=np.float64)
                        if abs(u_hat[0]) < 0.8
                        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
                    )
                    e_perp = np.cross(u_hat, ref)
                    e_perp /= float(np.linalg.norm(e_perp))
                    beta = vn / c_pulse
                    x_emit = -(8.5 * (beta * beta)) * u_hat - 1.5 * e_perp

                t_pk = measure_arrival(x_emit, 4.2 * e_perp, v_rel, max_steps=140)
                u_meas = float(t0_eff / (t_pk - float(t_delay)))
                u_meas_list.append(u_meas)
                u_exact_list.append(u_exact)
                rows.append(
                    {
                        "track": track_name,
                        "g_omega_sq": float(g2),
                        "alpha_omega_sq": float(a2),
                        "v_omega": float(v_om),
                        "B_alloc": b_alloc,
                        "t_peak": float(t_pk),
                        "u_omega_meas": u_meas,
                        "u_omega_exact": u_exact,
                        "u_omega_err": u_meas - u_exact,
                    }
                )

        u_m = np.asarray(u_meas_list, dtype=np.float64)
        u_e = np.asarray(u_exact_list, dtype=np.float64)
        ss_res = float(np.sum((u_m - u_e) ** 2))
        ss_tot = float(np.sum((u_e - float(np.mean(u_e))) ** 2))
        r2_collapse = float(1.0 - ss_res / max(ss_tot, 1e-30))
        rmse = float(np.sqrt(np.mean((u_m - u_e) ** 2)))

        return {
            "N_sites": int(qc.N_sites),
            "N_edges": int(len(qc.edges)),
            "c_pulse": c_pulse,
            "t_delay": float(t_delay),
            "T0_eff": t0_eff,
            "R2_collapse": r2_collapse,
            "rmse": rmse,
            "max_B_alloc": float(max(r["B_alloc"] for r in rows)),
            "rows": rows,
            "runtime_s": float(time.perf_counter() - t0),
        }

    def run_exp13b_kappa50_jamming_deadlock(
        self, seed: int = 120, n_steps: int = 25000
    ) -> dict[str, object]:
        """Exp 13B: Pure-integer kappa=50 hardware jamming & Born-Infeld deadlock prevention."""
        t0 = time.perf_counter()
        topo = Topology120Cell()
        fsm = PureIntegerGravityFSM.from_120cell(topo, q_scale=65536)
        fills = (0.02, 0.10, 0.24, 0.50, 0.70, 0.85, 0.92, 0.96, 0.98, 1.00)

        sched_e = ((np.arange(n_steps, dtype=np.int64) * 257) % fsm.n_active_edges).tolist()
        sched_s = ((np.arange(n_steps, dtype=np.int64) * 17) % KAPPA).tolist()

        rows: list[dict[str, float | int | str]] = []
        bits0_85: np.ndarray | None = None
        d0_85: np.ndarray | None = None
        j_cap_85 = 20000

        for fill in fills:
            rng = np.random.default_rng(seed)
            bits0 = np.zeros(fsm.n_sites * KAPPA, dtype=np.int8)
            n_pk = int(round(float(fill) * fsm.n_sites * KAPPA))
            if n_pk > 0:
                bits0[rng.choice(fsm.n_sites * KAPPA, size=n_pk, replace=False)] = 1
            bits0 = bits0.reshape(fsm.n_sites, KAPPA)
            occ0 = bits0.sum(axis=1, dtype=np.int64)
            phi0 = -(fsm.G_Q @ occ0)
            dphi0 = np.abs(phi0[fsm.ej] - phi0[fsm.ei])
            j_cap = max(int(np.percentile(dphi0, 70)), 20000)

            d_edge0 = np.full(fsm.n_active_edges, 2_000_000_000, dtype=np.int64)
            if abs(float(fill) - 0.85) < 1e-12:
                bits0_85 = bits0.copy()
                d0_85 = d_edge0.copy()
                j_cap_85 = j_cap

            for mode_name, alpha_int in (("Linear_alpha0", 0), ("BI_alpha16", 16)):
                bits = bits0.copy()
                d_edge = d_edge0.copy()
                _, _, _, occ_fin, _, _, _, _, max_de_int, n_diff, n_acc, _ = fsm.run_evolution(
                    bits,
                    d_edge,
                    j_cap_int=j_cap,
                    alpha_int=alpha_int,
                    sched_e=sched_e,
                    sched_s=sched_s,
                )
                pkt_err = abs(int(occ_fin.sum()) - int(occ0.sum()))
                rows.append(
                    {
                        "fill": float(fill),
                        "mode": mode_name,
                        "alpha_int": int(alpha_int),
                        "j_cap_int": int(j_cap),
                        "n_packets": int(n_pk),
                        "n_diff_slots": int(n_diff),
                        "n_accepted_swaps": int(n_acc),
                        "diff_rate": float(n_diff) / float(n_steps),
                        "acc_rate": float(n_acc) / float(n_steps),
                        "n_deadlocked": int(np.sum(occ_fin == KAPPA)),
                        "max_occ": int(occ_fin.max()),
                        "occ_var": float(np.var(occ_fin)),
                        "max_dE_int": int(max_de_int),
                        "packet_cons_err": int(pkt_err),
                    }
                )

        assert bits0_85 is not None and d0_85 is not None
        rev_sum, _, _ = fsm.run_and_reverse(
            bits0_85,
            d0_85,
            j_cap_int=j_cap_85,
            alpha_int=16,
            n_steps=n_steps,
            edge_stride=257,
            slot_stride=17,
            n_snapshots=10,
        )

        return {
            "n_steps": int(n_steps),
            "total_slots": int(fsm.n_sites * KAPPA),
            "rev_bit_errors": int(rev_sum["bit_errors"]),
            "rev_demon_errors": int(rev_sum["demon_errors"]),
            "rev_max_dE_int": int(rev_sum["max_dE_int"]),
            "rows": rows,
            "runtime_s": float(time.perf_counter() - t0),
        }

    def run_exp13c_kd_horizon(self, dt: float = 0.05) -> dict[str, object]:
        """Exp 13C: Kahler-Dirac Schwarzschild blueshift ceiling & charged antiparticle conversion."""
        t0 = time.perf_counter()
        cx = AKNCochainComplex(
            R_phys=14.5,
            domain_fn=lambda p: abs(p[0]) <= 13.5 and (p[1] ** 2 + p[2] ** 2 <= 4.0 ** 2),
        )
        td0, _, _, d0_op, a_kd, gam, pos_all, s0h = build_kd_operators(cx)
        n_tot = cx.N0 + cx.N1 + cx.N2 + cx.N3
        x_all = np.ascontiguousarray(pos_all[:, 0], dtype=np.float64)

        r_s = 2.8
        x_h = 6.0
        b_x = r_s / (r_s + np.maximum(x_h - x_all, 0.0))
        u_x = np.sqrt(np.maximum(0.0, 1.0 - b_x))
        u_op = diags(u_x)
        a_lapse = (0.5 * (u_op @ a_kd + a_kd @ u_op)).tocsr()

        anti_sum = a_lapse + a_lapse.T
        anti_sum.eliminate_zeros()
        antisym_err = float(np.max(np.abs(anti_sum.data))) if anti_sum.nnz > 0 else 0.0

        def make_pkt(k0: float, m_val: float) -> tuple[np.ndarray, float]:
            dx = cx.pos0[:, 0] - (-7.5)
            rp2 = cx.pos0[:, 1] ** 2 + cx.pos0[:, 2] ** 2
            p0 = (
                s0h
                * np.exp(-0.5 * (dx / 1.6) ** 2 - 0.5 * rp2 / (2.6 ** 2))
                * np.exp(1j * float(k0) * dx)
            )
            for _ in range(4):
                p0 = p0 - 0.045 * d0_op.dot(p0)
            p0 /= float(np.linalg.norm(p0))
            td0_p0 = td0.dot(p0)
            p_eff = float(np.linalg.norm(td0_p0))
            e_eff = float(math.sqrt(p_eff * p_eff + float(m_val) ** 2))
            psi = np.zeros(n_tot, dtype=np.complex128)
            psi[: cx.N0] = p0
            psi[cx.N0 : cx.N0 + cx.N1] = 1j * td0_p0 / (e_eff + float(m_val))
            psi /= float(np.linalg.norm(psi))
            return psi, p_eff

        def run_waveguide(
            m_val: float, k0: float, v_h: float, n_steps: int, snap_step: int | None = None
        ) -> tuple[float, float, float, float, float, list[tuple[float, float, float]], np.ndarray | None]:
            psi0, p_init = make_pkt(k0, m_val)
            m_diag = float(m_val) * u_x * gam + float(v_h) * b_x

            def apply_h(v: np.ndarray) -> np.ndarray:
                return 1j * a_lapse.dot(v) + m_diag * v

            psi1 = psi0.copy()
            term = psi0.copy()
            for k in range(1, 11):
                term = (-1j * float(dt) / float(k)) * apply_h(term)
                psi1 = psi1 + term

            n_s0 = float(np.real(np.vdot(psi0, psi1)))
            max_dn = 0.0
            pm, pc = psi0, psi1
            p_max = float(np.linalg.norm(a_kd.dot(psi0)))
            x_turn = float(np.dot(x_all, np.abs(psi0) ** 2))
            ts_list: list[tuple[float, float, float]] = [(0.0, p_max, x_turn)]
            snap_state: np.ndarray | None = None

            for st in range(1, n_steps):
                pn = pm - 2j * float(dt) * apply_h(pc)
                dn = abs(float(np.real(np.vdot(pc, pn))) - n_s0)
                if dn > max_dn:
                    max_dn = dn
                pm, pc = pc, pn
                step_num = st + 1
                if step_num % 5 == 0 or step_num == n_steps:
                    prob = np.abs(pc) ** 2
                    nrm = float(np.sum(prob))
                    xc = float(np.dot(x_all, prob) / nrm)
                    p_now = float(np.linalg.norm(a_kd.dot(pc)) / math.sqrt(nrm))
                    if p_now > p_max:
                        p_max = p_now
                    if xc > x_turn:
                        x_turn = xc
                    ts_list.append((step_num * float(dt), p_now, xc))
                if snap_step is not None and step_num == snap_step:
                    snap_state = pc.copy()

            return p_init, p_max, x_turn, max_dn, float(p_max), ts_list, snap_state

        # 200-tick symplectic time-reversal check inside curved lapse background
        psi0_rev, _ = make_pkt(0.65, 0.0)
        def _apply_h0(v: np.ndarray) -> np.ndarray:
            return 1j * a_lapse.dot(v)

        psi1_rev = psi0_rev.copy()
        t_rev = psi0_rev.copy()
        for k in range(1, 11):
            t_rev = (-1j * float(dt) / float(k)) * _apply_h0(t_rev)
            psi1_rev = psi1_rev + t_rev
        pm_r, pc_r = psi0_rev, psi1_rev
        for _ in range(1, 200):
            pn_r = pm_r - 2j * float(dt) * _apply_h0(pc_r)
            pm_r, pc_r = pc_r, pn_r
        rm_r, rc_r = pc_r, pm_r
        for _ in range(1, 200):
            rn_r = rm_r + 2j * float(dt) * _apply_h0(rc_r)
            rm_r, rc_r = rc_r, rn_r
        rev_err_200t = float(np.linalg.norm(rc_r - psi0_rev))

        # Part 13C-1: 7 blueshift runs (V_H = 0)
        cfg_13c1 = (
            (0.0, 0.20),
            (0.0, 0.40),
            (0.0, 0.65),
            (0.0, 0.95),
            (0.0, 1.35),
            (0.55, 0.40),
            (0.55, 0.85),
        )
        rows_13c: list[dict[str, float | str]] = []
        ts_13c1: dict[str, list[tuple[float, float, float]]] = {}
        for m_val, k0 in cfg_13c1:
            p_init, p_max, x_turn, max_dn, _, ts_l, _ = run_waveguide(m_val, k0, 0.0, 1100)
            b_turn = float(r_s / (r_s + max(x_h - x_turn, 0.0)))
            label = f"m={m_val:.2f},k0={k0:.2f}"
            ts_13c1[label] = ts_l
            rows_13c.append(
                {
                    "part": "13C-1_blueshift",
                    "m": float(m_val),
                    "k0": float(k0),
                    "V_H": 0.0,
                    "p_init": p_init,
                    "p_max": p_max,
                    "x_turn": x_turn,
                    "B_turn": b_turn,
                    "max_dN": max_dn,
                    "P_near": 0.0,
                    "gamma_near": 0.0,
                    "P_far": 0.0,
                    "gamma_far": 0.0,
                }
            )

        # Part 13C-2: Charged/ergosphere horizon sweep (snapshot at t = 25.00 -> step 500)
        m_near = x_all > 1.5
        m_far = x_all < -1.0
        x_bins = np.linspace(-10.0, 6.0, 25)
        x_bin_mid = 0.5 * (x_bins[:-1] + x_bins[1:])
        parity_profiles: dict[float, tuple[np.ndarray, np.ndarray]] = {}

        for v_h in (0.0, 1.4, 2.2, 3.0):
            p_init, p_max, x_turn, max_dn, _, _, snap25 = run_waveguide(
                0.55, 0.70, v_h, n_steps=800, snap_step=500
            )
            assert snap25 is not None
            prob = np.abs(snap25) ** 2
            p_near = float(np.sum(prob[m_near]))
            p_far = float(np.sum(prob[m_far]))
            g_near = float(np.sum(gam[m_near] * prob[m_near]) / max(p_near, 1e-30))
            g_far = float(np.sum(gam[m_far] * prob[m_far]) / max(p_far, 1e-30))
            rows_13c.append(
                {
                    "part": "13C-2_charged_horizon",
                    "m": 0.55,
                    "k0": 0.70,
                    "V_H": float(v_h),
                    "p_init": p_init,
                    "p_max": p_max,
                    "x_turn": x_turn,
                    "B_turn": float(r_s / (r_s + max(x_h - x_turn, 0.0))),
                    "max_dN": max_dn,
                    "P_near": p_near,
                    "gamma_near": g_near,
                    "P_far": p_far,
                    "gamma_far": g_far,
                }
            )
            if v_h in (0.0, 3.0):
                prof = np.zeros(len(x_bin_mid), dtype=np.float64)
                valid_m = np.zeros(len(x_bin_mid), dtype=bool)
                for bi in range(len(x_bin_mid)):
                    bm = (x_all >= x_bins[bi]) & (x_all < x_bins[bi + 1])
                    denom = float(np.sum(prob[bm]))
                    if denom > 1e-5:
                        valid_m[bi] = True
                        prof[bi] = float(np.sum(gam[bm] * prob[bm]) / denom)
                parity_profiles[float(v_h)] = (x_bin_mid[valid_m], prof[valid_m])

        return {
            "N0": cx.N0,
            "N1": cx.N1,
            "N2": cx.N2,
            "N3": cx.N3,
            "N_tot": n_tot,
            "chi": cx.chi,
            "antisym_err": antisym_err,
            "rev_err_200t": rev_err_200t,
            "rows": rows_13c,
            "ts_13c1": ts_13c1,
            "parity_profiles": parity_profiles,
            "runtime_s": float(time.perf_counter() - t0),
        }

    def run_exp13d_3d_spherical_horizon(self, dt: float = 0.05) -> dict[str, object]:
        """Exp 13D: True 3D spherical Flamm-Schwarzschild horizon (3D Cubic vs 3D AKN DEC balls)."""
        t0 = time.perf_counter()
        cx_akn = AKNCochainComplex(R_phys=9.0)
        cx_cub = build_cubic_dec_ball(R_phys=9.0)

        eps_fd = 1e-6
        du_drho = float(
            (flamm_schwarzschild_lapse(np.array([2.0 + eps_fd]), 2.0, 2.5)[0] - 0.0) / eps_fd
        )
        du_drho_err = abs(du_drho - 0.2)

        dirs26_raw = np.array(
            [
                [dx, dy, dz]
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
                if not (dx == 0 and dy == 0 and dz == 0)
            ],
            dtype=np.float64,
        )
        dirs26 = dirs26_raw / np.linalg.norm(dirs26_raw, axis=1, keepdims=True)

        results: dict[str, dict[str, object]] = {}
        for label, cx in (("Cubic", cx_cub), ("AKN", cx_akn)):
            td0, _, _, d0_op, a_kd, _, pos_all, s0h = build_kd_operators(cx)
            n_tot = cx.N0 + cx.N1 + cx.N2 + cx.N3
            r_all = np.linalg.norm(pos_all, axis=1)
            u_r = flamm_schwarzschild_lapse(r_all, r_H=2.0, r_s=2.5)
            u_op = diags(u_r)
            a_lapse = (0.5 * (u_op @ a_kd + a_kd @ u_op)).tocsr()

            sp = np.maximum(0.0, r_all - 7.2)
            sp_fac = np.exp(-1.5 * ((sp / 1.8) ** 2) * float(dt))
            m_skin = (r_all >= 2.0) & (r_all <= 3.8)
            m_det = (r_all >= 6.0) & (r_all <= 7.0)
            r_hat_skin = pos_all[m_skin] / np.maximum(r_all[m_skin, None], 1e-12)
            cap_masks = [(r_hat_skin @ d) > 0.90 for d in dirs26]

            def evolve_ball(
                psi0: np.ndarray, n_steps: int, track_curves: bool = False
            ) -> tuple[
                float, float, float, float, float, float, np.ndarray, list[float], list[float], list[float]
            ]:
                psi1 = psi0.copy()
                term = psi0.copy()
                for k in range(1, 9):
                    term = (-1j * float(dt) / float(k)) * (1j * a_lapse.dot(term))
                    psi1 = psi1 + term
                psi1 *= sp_fac
                pm, pc = psi0, psi1

                cv20 = 0.0
                p_max = 0.0
                t_list: list[float] = []
                det_list: list[float] = []
                p_list: list[float] = []

                for st in range(1, n_steps):
                    pn = (pm * sp_fac - 2j * float(dt) * (1j * a_lapse.dot(pc))) * sp_fac
                    pm, pc = pc, pn
                    step_num = st + 1
                    need_sample = track_curves and (step_num % 4 == 0 or step_num == 400 or step_num == n_steps)
                    if need_sample or (step_num % 20 == 0):
                        prob = np.abs(pc) ** 2
                        tot = float(np.sum(prob))
                        p_now = float(np.linalg.norm(a_kd.dot(pc)) / math.sqrt(max(tot, 1e-30)))
                        if p_now > p_max:
                            p_max = p_now
                        if need_sample:
                            t_list.append(step_num * float(dt))
                            det_list.append(float(np.sum(prob[m_det])))
                            p_list.append(p_now)
                        if step_num == 400:
                            c20 = np.array([float(np.sum(prob[m_skin][cm])) for cm in cap_masks])
                            cv20 = 100.0 * float(np.std(c20) / max(float(np.mean(c20)), 1e-30))

                prob_fin = np.abs(pc) ** 2
                c60 = np.array([float(np.sum(prob_fin[m_skin][cm])) for cm in cap_masks])
                cv60 = 100.0 * float(np.std(c60) / max(float(np.mean(c60)), 1e-30))

                t_echo = 0.0
                if track_curves and det_list:
                    t_arr = np.asarray(t_list, dtype=np.float64)
                    d_arr = np.asarray(det_list, dtype=np.float64)
                    win = (t_arr >= 10.0) & (t_arr <= 56.0)
                    t_win = t_arr[win]
                    d_win = d_arr[win]
                    t_echo = float(t_win[int(np.argmax(d_win))])

                return (
                    float(np.sum(prob_fin[m_skin])),
                    float(1.0 - np.sum(prob_fin)),
                    t_echo,
                    p_max,
                    cv20,
                    cv60,
                    prob_fin,
                    t_list,
                    det_list,
                    p_list,
                )

            # Part 13D-1: Spherical ingoing shell
            r0_v = np.linalg.norm(cx.pos0, axis=1)
            p0_s = s0h * np.exp(-0.5 * ((r0_v - 5.5) / 0.85) ** 2) * np.exp(-1j * 0.85 * r0_v)
            for _ in range(4):
                p0_s = p0_s - 0.045 * d0_op.dot(p0_s)
            p0_s /= float(np.linalg.norm(p0_s))
            td0_ps = td0.dot(p0_s)
            pe_s = float(np.linalg.norm(td0_ps))
            psi_sh = np.zeros(n_tot, dtype=np.complex128)
            psi_sh[: cx.N0] = p0_s
            psi_sh[cx.N0 : cx.N0 + cx.N1] = 1j * td0_ps / pe_s
            psi_sh /= float(np.linalg.norm(psi_sh))
            sk1, esc1, t_echo, pmax1, cv20, cv60, prob60, t_c, det_c, p_c = evolve_ball(
                psi_sh, 1200, track_curves=True
            )

            # Part 13D-2: Head-on collimated beam (b = 0)
            dx = cx.pos0[:, 0] - (-5.2)
            d2 = dx * dx + cx.pos0[:, 1] ** 2 + cx.pos0[:, 2] ** 2
            p0_b = s0h * np.exp(-0.5 * d2 / (1.15 ** 2)) * np.exp(1j * 0.85 * dx)
            for _ in range(4):
                p0_b = p0_b - 0.045 * d0_op.dot(p0_b)
            p0_b /= float(np.linalg.norm(p0_b))
            td0_pb = td0.dot(p0_b)
            pe_b = float(np.linalg.norm(td0_pb))
            psi_bm = np.zeros(n_tot, dtype=np.complex128)
            psi_bm[: cx.N0] = p0_b
            psi_bm[cx.N0 : cx.N0 + cx.N1] = 1j * td0_pb / pe_b
            psi_bm /= float(np.linalg.norm(psi_bm))
            sk2, esc2, _, _, _, _, _, _, _, _ = evolve_ball(psi_bm, 900, track_curves=False)

            m_eq = np.abs(pos_all[:, 2]) <= 0.75
            results[label] = {
                "N0": cx.N0,
                "N1": cx.N1,
                "N2": cx.N2,
                "N3": cx.N3,
                "N_tot": n_tot,
                "chi": cx.chi,
                "shell_skin_60": sk1,
                "shell_esc_60": esc1,
                "t_echo": t_echo,
                "p_max": pmax1,
                "cv_26_t20": cv20,
                "cv_26_t60": cv60,
                "beam_skin_45": sk2,
                "beam_esc_45": esc2,
                "t_curve": np.asarray(t_c, dtype=np.float64),
                "det_curve": np.asarray(det_c, dtype=np.float64),
                "p_curve": np.asarray(p_c, dtype=np.float64),
                "eq_xy": pos_all[m_eq, :2],
                "eq_prob": prob60[m_eq],
            }

        cub = results["Cubic"]
        akn = results["AKN"]
        rows_13d = [
            {
                "substrate": label,
                "N0": int(res["N0"]),  # type: ignore[arg-type]
                "N1": int(res["N1"]),  # type: ignore[arg-type]
                "N2": int(res["N2"]),  # type: ignore[arg-type]
                "N3": int(res["N3"]),  # type: ignore[arg-type]
                "N_tot": int(res["N_tot"]),  # type: ignore[arg-type]
                "chi": int(res["chi"]),  # type: ignore[arg-type]
                "shell_skin_60": float(res["shell_skin_60"]),  # type: ignore[arg-type]
                "shell_esc_60": float(res["shell_esc_60"]),  # type: ignore[arg-type]
                "t_echo": float(res["t_echo"]),  # type: ignore[arg-type]
                "p_max": float(res["p_max"]),  # type: ignore[arg-type]
                "cv_26_t20_pct": float(res["cv_26_t20"]),  # type: ignore[arg-type]
                "cv_26_t60_pct": float(res["cv_26_t60"]),  # type: ignore[arg-type]
                "beam_skin_45": float(res["beam_skin_45"]),  # type: ignore[arg-type]
                "beam_esc_45": float(res["beam_esc_45"]),  # type: ignore[arg-type]
            }
            for label, res in (("Cubic", cub), ("AKN", akn))
        ]

        return {
            "du_drho_horizon": du_drho,
            "du_drho_err": du_drho_err,
            "isotropy_ratio_cub_over_akn": float(cub["cv_26_t60"]) / max(float(akn["cv_26_t60"]), 1e-12),  # type: ignore[arg-type]
            "echo_delay_ratio_akn_over_cub": float(akn["t_echo"]) / max(float(cub["t_echo"]), 1e-12),  # type: ignore[arg-type]
            "beam_skin_ratio_akn_over_cub": float(akn["beam_skin_45"]) / max(float(cub["beam_skin_45"]), 1e-12),  # type: ignore[arg-type]
            "beam_esc_ratio_akn_over_cub": float(akn["beam_esc_45"]) / max(float(cub["beam_esc_45"]), 1e-12),  # type: ignore[arg-type]
            "Cubic": cub,
            "AKN": akn,
            "rows": rows_13d,
            "runtime_s": float(time.perf_counter() - t0),
        }

    def run_exp13e_area_law(self, seed: int = 50) -> dict[str, object]:
        """Exp 13E: Area law (S ~ r_H^2) vs volume law (S ~ r_H^3) across scalar, KD, and kappa=50."""
        t0 = time.perf_counter()
        rows: list[dict[str, float | int | str]] = []

        # --- Part 13E-1: Srednicki scalar vacuum entanglement (R_phys = 7.0) ---
        qc7 = IcosahedralQuasicrystal6D3D(R_phys=7.0)
        pos_c7, edges_c7 = build_cubic_graph(R_phys=7.0)
        radii1 = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], dtype=np.float64)
        scalar_stats: dict[str, dict[str, float | np.ndarray]] = {}

        for sub_name, pos_s, ed_s in (
            ("AKN", qc7.pos_3d, qc7.edges),
            ("Cubic", pos_c7, edges_c7),
        ):
            lap_d = _dense_laplacian(len(pos_s), ed_s)
            r_s = np.linalg.norm(pos_s, axis=1)
            for m_val in (0.05, 0.60):
                ev, ec = np.linalg.eigh(lap_d + (m_val * m_val) * np.eye(len(pos_s)))
                x_mat = 0.5 * (ec * (1.0 / np.sqrt(ev))[None, :]) @ ec.T
                p_mat = 0.5 * (ec * np.sqrt(ev)[None, :]) @ ec.T
                ss = np.zeros(len(radii1), dtype=np.float64)
                ns = np.zeros(len(radii1), dtype=np.float64)
                for i_r, rh in enumerate(radii1):
                    idx = np.flatnonzero(r_s <= rh)
                    lx = np.linalg.cholesky(x_mat[np.ix_(idx, idx)])
                    nu = np.sqrt(np.maximum(np.linalg.eigvalsh(lx.T @ p_mat[np.ix_(idx, idx)] @ lx), 0.25))
                    nu_v = nu[nu > 0.5 + 1e-14]
                    s_ee = float(np.sum((nu_v + 0.5) * np.log(nu_v + 0.5) - (nu_v - 0.5) * np.log(nu_v - 0.5)))
                    ss[i_r] = s_ee
                    ns[i_r] = float(len(idx))
                    rows.append(
                        {
                            "part": f"13E-1_scalar_{sub_name}",
                            "substrate": sub_name,
                            "param": float(m_val),
                            "r_H": float(rh),
                            "area_4pi_r2": float(4.0 * np.pi * rh * rh),
                            "interior_dof": int(ns[i_r]),
                            "S_entropy": s_ee,
                            "S_per_area": float(s_ee / (4.0 * np.pi * rh * rh)),
                            "extra_metric": 0.0,
                        }
                    )
                p_ee = float(np.polyfit(np.log(radii1), np.log(ss), 1)[0])
                p_vol = float(np.polyfit(np.log(radii1), np.log(ns), 1)[0])
                _, r2_area = _r2_zero_intercept(radii1 ** 2, ss)
                scalar_stats[f"{sub_name}_m{m_val:.2f}"] = {
                    "p_ee": p_ee,
                    "p_vol": p_vol,
                    "r2_area": r2_area,
                    "radii": radii1,
                    "S": ss,
                }

        # --- Part 13E-2: Kahler-Dirac Dirac-sea entanglement (R_phys = 4.3) ---
        cx43 = AKNCochainComplex(R_phys=4.3)
        td0, td1, td2, _, a_kd, gam, pos_all, _ = build_kd_operators(cx43)
        n_tot_43 = cx43.N0 + cx43.N1 + cx43.N2 + cx43.N3
        r_all_43 = np.linalg.norm(pos_all, axis=1)
        blocks_d = (
            (td0.T @ td0).toarray(),
            (td0 @ td0.T + td1.T @ td1).toarray(),
            (td1 @ td1.T + td2.T @ td2).toarray(),
            (td2 @ td2.T).toarray(),
        )
        offs = (
            0,
            cx43.N0,
            cx43.N0 + cx43.N1,
            cx43.N0 + cx43.N1 + cx43.N2,
            n_tot_43,
        )
        a_kd_dense = a_kd.toarray()
        radii2 = np.array([1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0], dtype=np.float64)
        kd_stats: dict[str, dict[str, float | np.ndarray]] = {}

        for m_kd in (0.15, 0.80):
            inv_abs = np.zeros((n_tot_43, n_tot_43), dtype=np.float64)
            for bi, d_blk in enumerate(blocks_d):
                ev, ec = np.linalg.eigh(d_blk + (m_kd * m_kd) * np.eye(d_blk.shape[0]))
                a0, a1 = offs[bi], offs[bi + 1]
                inv_abs[a0:a1, a0:a1] = (ec * (1.0 / np.sqrt(ev))[None, :]) @ ec.T
            h_dense = 1j * a_kd_dense + np.diag(float(m_kd) * gam)
            c_proj = 0.5 * (np.eye(n_tot_43, dtype=np.complex128) - h_dense @ inv_abs)
            herm_err = float(np.max(np.abs(c_proj - c_proj.conj().T)))
            idem_err = float(np.max(np.abs(c_proj @ c_proj - c_proj)))

            s_kd = np.zeros(len(radii2), dtype=np.float64)
            n_kd = np.zeros(len(radii2), dtype=np.float64)
            for i_r, rh in enumerate(radii2):
                idx = np.flatnonzero(r_all_43 <= rh)
                lam = np.clip(np.linalg.eigvalsh(c_proj[np.ix_(idx, idx)]), 1e-15, 1.0 - 1e-15)
                s_val = float(-np.sum(lam * np.log(lam) + (1.0 - lam) * np.log(1.0 - lam)))
                s_kd[i_r] = s_val
                n_kd[i_r] = float(len(idx))
                rows.append(
                    {
                        "part": "13E-2_kd_dirac_sea",
                        "substrate": "AKN_DEC",
                        "param": float(m_kd),
                        "r_H": float(rh),
                        "area_4pi_r2": float(4.0 * np.pi * rh * rh),
                        "interior_dof": int(n_kd[i_r]),
                        "S_entropy": s_val,
                        "S_per_area": float(s_val / (4.0 * np.pi * rh * rh)),
                        "extra_metric": float(idem_err),
                    }
                )
            p_kd = float(np.polyfit(np.log(radii2), np.log(s_kd), 1)[0])
            p_dof = float(np.polyfit(np.log(radii2), np.log(n_kd), 1)[0])
            _, r2_area_kd = _r2_zero_intercept(radii2 ** 2, s_kd)
            kd_stats[f"m{m_kd:.2f}"] = {
                "herm_err": herm_err,
                "idem_err": idem_err,
                "p_kd": p_kd,
                "p_dof": p_dof,
                "r2_area": r2_area_kd,
                "radii": radii2,
                "S": s_kd,
            }

        # --- Part 13E-3: Pure-integer kappa=50 thermal volume vs deadlocked 50/50 horizon area ---
        qc85 = IcosahedralQuasicrystal6D3D(R_phys=8.5)
        r85 = qc85.r_3d
        ei = np.ascontiguousarray(qc85.edges[:, 0], dtype=np.int32)
        ej = np.ascontiguousarray(qc85.edges[:, 1], dtype=np.int32)
        log2_binom = np.array(
            [(gammaln(KAPPA + 1) - gammaln(k + 1) - gammaln(KAPPA + 1 - k)) / math.log(2.0) for k in range(KAPPA + 1)],
            dtype=np.float64,
        )

        radii3 = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5], dtype=np.float64)
        s_th_arr = np.zeros(len(radii3), dtype=np.float64)
        s_bh_arr = np.zeros(len(radii3), dtype=np.float64)
        hops_arr = np.zeros(len(radii3), dtype=np.float64)
        rev_13e3_bit_err = -1

        for i_r, rh in enumerate(radii3):
            in_m = r85 <= float(rh)
            rng_k = np.random.default_rng(int(seed))
            bits_th = (rng_k.random((qc85.N_sites, KAPPA)) < (12.0 / float(KAPPA))).astype(np.int8)
            s_th = float(np.sum(log2_binom[bits_th.sum(axis=1)[in_m]]))

            bits_bh = bits_th.copy()
            bits_bh[in_m, :] = 1
            bits_bh_init = bits_bh.copy() if abs(float(rh) - 3.5) < 1e-12 else None

            cross_m = in_m[ei] != in_m[ej]
            hor_v = np.zeros(qc85.N_sites, dtype=bool)
            hor_v[ei[cross_m]] = True
            hor_v[ej[cross_m]] = True
            act_idx = np.flatnonzero(hor_v[ei] | hor_v[ej])
            n_hor_edges = len(act_idx)
            u_a = ei[act_idx]
            v_a = ej[act_idx]

            st_e = 1
            for cand in (257, 131, 67, 31, 17, 7, 3, 1):
                if math.gcd(cand, n_hor_edges) == 1:
                    st_e = cand
                    break

            hops = 0
            for p_pass in range(12):
                s_off = (p_pass * 4) % KAPPA
                for j_idx in range(n_hor_edges):
                    e_loc = (j_idx * st_e) % n_hor_edges
                    slot = (s_off + j_idx * 17) % KAPPA
                    u = int(u_a[e_loc])
                    v = int(v_a[e_loc])
                    bu = bits_bh[u, slot]
                    bv = bits_bh[v, slot]
                    if bu != bv:
                        bits_bh[u, slot] = bv
                        bits_bh[v, slot] = bu
                        hops += 1

            if bits_bh_init is not None:
                bits_rev = bits_bh.copy()
                for p_pass in range(11, -1, -1):
                    s_off = (p_pass * 4) % KAPPA
                    for j_idx in range(n_hor_edges - 1, -1, -1):
                        e_loc = (j_idx * st_e) % n_hor_edges
                        slot = (s_off + j_idx * 17) % KAPPA
                        u = int(u_a[e_loc])
                        v = int(v_a[e_loc])
                        bu = bits_rev[u, slot]
                        bv = bits_rev[v, slot]
                        if bu != bv:
                            bits_rev[u, slot] = bv
                            bits_rev[v, slot] = bu
                rev_13e3_bit_err = int(np.count_nonzero(bits_rev != bits_bh_init))

            s_bh = float(np.sum(log2_binom[bits_bh.sum(axis=1)[in_m]]))
            area = float(4.0 * np.pi * rh * rh)
            s_th_arr[i_r] = s_th
            s_bh_arr[i_r] = s_bh
            hops_arr[i_r] = float(hops)

            rows.append(
                {
                    "part": "13E-3_kappa50_thermal",
                    "substrate": "AKN_kappa50",
                    "param": 12.0,
                    "r_H": float(rh),
                    "area_4pi_r2": area,
                    "interior_dof": int(np.sum(in_m)),
                    "S_entropy": s_th,
                    "S_per_area": float(s_th / area),
                    "extra_metric": 0.0,
                }
            )
            rows.append(
                {
                    "part": "13E-3_kappa50_deadlock50",
                    "substrate": "AKN_kappa50",
                    "param": 50.0,
                    "r_H": float(rh),
                    "area_4pi_r2": area,
                    "interior_dof": int(np.sum(in_m)),
                    "S_entropy": s_bh,
                    "S_per_area": float(s_bh / area),
                    "extra_metric": float(hops),
                }
            )

        r_sub = radii3[1:]
        p_therm = float(np.polyfit(np.log(r_sub), np.log(s_th_arr[1:]), 1)[0])
        p_active = float(np.polyfit(np.log(r_sub), np.log(s_bh_arr[1:]), 1)[0])
        p_hops = float(np.polyfit(np.log(r_sub), np.log(hops_arr[1:]), 1)[0])
        _, r2_vol_therm = _r2_zero_intercept(r_sub ** 3, s_th_arr[1:])
        _, r2_area_active = _r2_zero_intercept(r_sub ** 2, s_bh_arr[1:])
        mean_bits_per_area = float(np.mean(s_bh_arr[1:] / (4.0 * np.pi * (r_sub ** 2))))

        return {
            "N_sites_7": int(qc7.N_sites),
            "N_sites_cubic_7": int(len(pos_c7)),
            "N_tot_kd_43": int(n_tot_43),
            "N_sites_85": int(qc85.N_sites),
            "scalar": scalar_stats,
            "kd": kd_stats,
            "kappa50": {
                "radii": radii3,
                "S_therm": s_th_arr,
                "S_active": s_bh_arr,
                "hops": hops_arr,
                "p_therm": p_therm,
                "p_active": p_active,
                "p_hops": p_hops,
                "r2_vol_therm": r2_vol_therm,
                "r2_area_active": r2_area_active,
                "mean_bits_per_area": mean_bits_per_area,
                "rev_bit_err_r35": rev_13e3_bit_err,
            },
            "rows": rows,
            "runtime_s": float(time.perf_counter() - t0),
        }
