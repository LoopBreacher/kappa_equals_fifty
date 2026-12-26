r"""Paper 3 (v1.2.0) Closure Probe GC1 Engine: wide-aperture GR lensing & Weitzenbock M0 FEEC resolution.

Paper 3 live engine module importing read-only from:
- ``engines.whitney_hodge_akn`` (``PrunedWhitneyAKNComplex``)
- ``engines.elastic_metric_strain_akn`` (``RiemannianWhitneyHelper``, ``_T1``)
- ``engines.icosahedral_shells_engine`` (``MatchedCubicWhitneyBall``)
- ``engines.full_gr_weitzenbock_engine`` (existing helpers, unmodified)

Strictly zero FFT libraries or FFT-based calls anywhere.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import bmat, coo_matrix, csc_matrix, diags
from scipy.sparse.linalg import LinearOperator, eigsh, splu

_REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "engines").is_dir() and (p / "core").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.elastic_metric_strain_akn import RiemannianWhitneyHelper, _T1  # noqa: E402
from engines.whitney_hodge_akn import PrunedWhitneyAKNComplex  # noqa: E402

from engines.icosahedral_shells_engine import MatchedCubicWhitneyBall  # noqa: E402
from engines.full_gr_weitzenbock_engine import (  # noqa: E402
    BornInfeldWhitneyGravitySolver,
    MetricMaxwell3p1Engine,
    RiemannianKDComplex,
    _GL3_W,
    _GL3_X,
    _M0_REF,
    _assemble_m1_m2_batch,
    make_isotropic_conformal_metric,
    make_ppn_metric_cells,
    s3_h3_omega,
)


def _r2_linear(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    return float(slope), float(intercept), float(r2)


def reconstruct_cell_eb(
    cx: PrunedWhitneyAKNComplex,
    helper: RiemannianWhitneyHelper,
    E: np.ndarray,
    B: np.ndarray,
    E_invT: np.ndarray | None = None,
    detE: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct exact cell-center Whitney 1-form ``E_c`` and 2-form ``B_c`` vectors."""
    if E_invT is None:
        E_invT = np.linalg.inv(np.swapaxes(helper.E_cells, 1, 2))
    if detE is None:
        detE = np.linalg.det(helper.E_cells)

    ec_avg = np.stack(
        [
            0.25 * np.sum(E[cx.cell_en[:, 0:4]], axis=1),
            0.25 * np.sum(E[cx.cell_en[:, 4:8]], axis=1),
            0.25 * np.sum(E[cx.cell_en[:, 8:12]], axis=1),
        ],
        axis=1,
    )
    E_c = np.einsum("cab,cb->ca", E_invT, ec_avg)

    bc_avg = np.stack(
        [
            0.5 * (B[cx.cell_fn[:, 0]] + B[cx.cell_fn[:, 1]]),
            -0.5 * (B[cx.cell_fn[:, 2]] + B[cx.cell_fn[:, 3]]),
            0.5 * (B[cx.cell_fn[:, 4]] + B[cx.cell_fn[:, 5]]),
        ],
        axis=1,
    )
    B_c = np.einsum("cab,cb->ca", helper.E_cells, bc_avg) / detE[:, None]
    return E_c, B_c


def verify_cell_eb_patch(cx: PrunedWhitneyAKNComplex, helper: RiemannianWhitneyHelper) -> tuple[float, float]:
    """Assert constant-field cell-center reconstruction exactness for ``E_c`` and ``B_c``."""
    e_const = np.array([-0.2, 0.4, 0.9], dtype=np.float64)
    b_const = np.array([0.3, -0.7, 0.5], dtype=np.float64)
    E_dof = cx.edge_vec @ e_const
    B_dof = (cx.f_nrm * cx.f_area[:, None]) @ b_const
    E_c, B_c = reconstruct_cell_eb(cx, helper, E_dof, B_dof)
    e_err = float(np.max(np.abs(E_c - e_const[None, :])))
    b_err = float(np.max(np.abs(B_c - b_const[None, :])))
    if max(e_err, b_err) >= 1e-14:
        raise AssertionError(f"Cell E/B reconstruction patch failed: e_err={e_err:.2e}, b_err={b_err:.2e}")
    return e_err, b_err


def run_wide_aperture_lensing(
    R_phys: float,
    x_det: float,
    M_src: float = 1.0,
    b_imp: float = 2.1,
    x0_x: float = -3.2,
    dt: float = 0.045,
    gammas: tuple[float, ...] = (0.0, 0.5, 1.0),
    n_rev: int = 20,
    half_win_steps: int = 18,
    scr_sig: float = 0.55,
) -> dict[str, object]:
    """Run wide-aperture 3+1D PPN Maxwell lensing on ``PrunedWhitneyAKNComplex(R_phys)``.

    Evaluates three complementary observables on identical wavepackets:
    - Forward-Poynting deflection angle ``theta_poy`` at spatial screen ``x = x_det``
    - Matched-screen transverse beam-centroid shift ``dy_screen`` at ``x = x_det``
    - Legacy fixed-time centroid shift ``dy_fixed_t`` at the flat-packet arrival time
    """
    t0 = time.perf_counter()
    cx = PrunedWhitneyAKNComplex(R_phys=R_phys)
    bi = BornInfeldWhitneyGravitySolver(cx)
    s0 = cx.D0.diagonal()
    rv2 = np.sum(cx.pos0 * cx.pos0, axis=1)
    rho_raw = s0 * np.exp(-rv2 / (2.0 * 0.9 * 0.9))
    rho_dual = rho_raw * (float(M_src) / float(np.sum(rho_raw)))
    sol = bi.solve_static_bi(rho_dual, g_max=1.0, kappa_G=1.0, max_newton=80, tol=1e-13)
    if float(sol["rel_res"]) >= 1e-12 or float(sol["max_g"]) >= 1.0:
        raise AssertionError(f"BI solve failed: rel_res={sol['rel_res']:.2e}, max_g={sol['max_g']:.6f}")
    phi_c = np.mean(np.asarray(sol["phi"], dtype=np.float64)[bi.geom.cell_vn], axis=1)

    mx = MetricMaxwell3p1Engine(cx)
    helper = mx.helper
    e_patch_err, b_patch_err = verify_cell_eb_patch(cx, helper)
    E_invT = np.linalg.inv(np.swapaxes(helper.E_cells, 1, 2))
    detE = np.linalg.det(helper.E_cells)

    x0 = (float(x0_x), float(b_imp), 0.0)
    def _phi_at(pt: tuple[float, float, float]) -> float:
        p = np.asarray(pt, dtype=np.float64)
        w = np.exp(-0.5 * np.sum((cx.cell_ctr - p[None, :]) ** 2, axis=1) / (0.65 * 0.65))
        return float(np.sum(w * phi_c) / np.sum(w))

    phi_x0 = _phi_at(x0)
    phi_b = _phi_at((0.0, float(b_imp), 0.0))
    w_scr = np.exp(-0.5 * ((cx.cell_ctr[:, 0] - float(x_det)) / float(scr_sig)) ** 2)
    t_max = (float(x_det) - float(x0_x)) * 1.25 + 1.4
    n_steps = int(math.ceil(t_max / float(dt)))

    def _run_one(phi_arr: np.ndarray, gam: float, do_rev: bool = False) -> dict[str, object]:
        ac, gc = make_ppn_metric_cells(phi_arr, gam)
        sg = mx.assemble_3p1_maxwell(ac, gc, factorize=True)
        M1_eff: csc_matrix = sg["M1_eff"]  # type: ignore[assignment]
        c_loc = math.exp((1.0 + gam) * phi_x0) if np.any(phi_arr != 0.0) else 1.0
        E0, B0, g0, db0 = mx.make_divfree_maxwell_packet(
            sg, x0=x0, k_x=1.8, sig_par=0.90, sig_perp=1.15, pol_axis=2, c_loc=c_loc
        )
        E, B = E0.copy(), B0.copy()
        H0, u0 = mx.energy_and_cells(sg, E, B)
        e_ref = max(float(np.linalg.norm(E0)), 1e-30)

        sx_tr = np.zeros(n_steps + 1, dtype=np.float64)
        sy_tr = np.zeros(n_steps + 1, dtype=np.float64)
        y_num = np.zeros(n_steps + 1, dtype=np.float64)
        u_den = np.zeros(n_steps + 1, dtype=np.float64)
        cy_global = np.zeros(n_steps + 1, dtype=np.float64)
        cx_global = np.zeros(n_steps + 1, dtype=np.float64)

        max_dH = 0.0
        max_gauss = max(g0, float(np.max(np.abs(mx.d0T @ (M1_eff @ E)))) / e_ref)
        max_divb_abs = max(
            db0 * max(float(np.linalg.norm(B0)), 1e-30),
            float(np.max(np.abs(mx.d2 @ B))),
        )
        b_ref = max(float(np.linalg.norm(B0)), 1e-30)
        max_divb_rel = max(db0, float(np.max(np.abs(mx.d2 @ B))) / b_ref)

        for st in range(n_steps + 1):
            if st == 0:
                H_now, uc = H0, u0
            else:
                H_now, uc = mx.energy_and_cells(sg, E, B)
            u_s = max(float(np.sum(uc)), 1e-30)
            cx_global[st] = float(np.dot(uc, cx.cell_ctr[:, 0]) / u_s)
            cy_global[st] = float(np.dot(uc, cx.cell_ctr[:, 1]) / u_s)

            Ec, Bc = reconstruct_cell_eb(cx, helper, E, B, E_invT=E_invT, detE=detE)
            S_vec = np.cross(Ec, Bc) * helper.vol0[:, None]
            fwd_mask = S_vec[:, 0] > 0.0
            fwd = np.where(fwd_mask, S_vec[:, 0], 0.0) * w_scr
            sx_tr[st] = float(np.sum(fwd))
            sy_tr[st] = float(np.dot(w_scr * fwd_mask, S_vec[:, 1]))
            y_num[st] = float(np.dot(fwd, cx.cell_ctr[:, 1]))
            u_den[st] = float(np.sum(fwd))

            max_dH = max(max_dH, abs(H_now - H0) / max(H0, 1e-30))
            max_gauss = max(max_gauss, float(np.max(np.abs(mx.d0T @ (M1_eff @ E)))) / e_ref)
            max_divb_abs = max(max_divb_abs, float(np.max(np.abs(mx.d2 @ B))))
            max_divb_rel = max(max_divb_rel, float(np.max(np.abs(mx.d2 @ B))) / b_ref)

            if st < n_steps:
                E, B = mx.step_leapfrog(sg, E, B, float(dt))

        ip = int(np.argmax(sx_tr))
        lo = max(0, ip - int(half_win_steps))
        hi = min(n_steps + 1, ip + int(half_win_steps) + 1)
        y_scr = float(np.sum(y_num[lo:hi]) / max(float(np.sum(u_den[lo:hi])), 1e-30))
        th_poy = math.atan2(-float(np.sum(sy_tr[lo:hi])), max(float(np.sum(sx_tr[lo:hi])), 1e-30))

        rev_err = 0.0
        if do_rev and n_rev > 0:
            Er, Br = E0.copy(), B0.copy()
            for _ in range(n_rev):
                Er, Br = mx.step_leapfrog(sg, Er, Br, float(dt))
            for _ in range(n_rev):
                Er, Br = mx.step_leapfrog(sg, Er, Br, -float(dt))
            b_ref = max(float(np.linalg.norm(B0)), 1e-30)
            rev_err = max(
                float(np.linalg.norm(Er - E0)) / e_ref,
                float(np.linalg.norm(Br - B0)) / b_ref,
            )

        return {
            "ip": ip,
            "t_peak": float(ip * dt),
            "y_scr": y_scr,
            "th_poy": th_poy,
            "cx_global": cx_global,
            "cy_global": cy_global,
            "max_dH_rel": float(max_dH),
            "max_gauss_rel": float(max_gauss),
            "max_divb_abs": float(max_divb_abs),
            "max_divb_rel": float(max_divb_rel),
            "rev_err": float(rev_err),
        }

    r_flat = _run_one(np.zeros(cx.N3, dtype=np.float64), 0.0, do_rev=False)
    ip_flat = int(r_flat["ip"])  # type: ignore[arg-type]
    y_flat_ft = float(r_flat["cy_global"][ip_flat] - r_flat["cy_global"][0])  # type: ignore[index]

    records: list[dict[str, float]] = []
    th_vals: list[float] = []
    dy_scr_vals: list[float] = []
    dy_ft_vals: list[float] = []
    max_gauss = float(r_flat["max_gauss_rel"])
    max_divb_abs = float(r_flat["max_divb_abs"])
    max_divb_rel = float(r_flat["max_divb_rel"])
    max_dH = float(r_flat["max_dH_rel"])
    rev_err = 0.0

    for gam in gammas:
        do_rev = abs(gam - 1.0) < 1e-12
        rg = _run_one(phi_c, gam, do_rev=do_rev)
        th_corr = float(rg["th_poy"]) - float(r_flat["th_poy"])
        dy_scr = float(rg["y_scr"]) - float(r_flat["y_scr"])
        dy_ft = float(rg["cy_global"][ip_flat] - rg["cy_global"][0]) - y_flat_ft  # type: ignore[index]

        th_vals.append(th_corr)
        dy_scr_vals.append(dy_scr)
        dy_ft_vals.append(dy_ft)
        max_gauss = max(max_gauss, float(rg["max_gauss_rel"]))
        max_divb_abs = max(max_divb_abs, float(rg["max_divb_abs"]))
        max_divb_rel = max(max_divb_rel, float(rg["max_divb_rel"]))
        max_dH = max(max_dH, float(rg["max_dH_rel"]))
        if do_rev:
            rev_err = float(rg["rev_err"])

        records.append(
            {
                "R_phys": float(R_phys),
                "x_det": float(x_det),
                "L_det": float(x_det),
                "M_src": float(M_src),
                "b_imp": float(b_imp),
                "gamma_ppn": float(gam),
                "t_peak": float(rg["t_peak"]),
                "t_flat_peak": float(r_flat["t_peak"]),
                "theta_poy": th_corr,
                "dy_screen": dy_scr,
                "dy_fixed_t": dy_ft,
                "cx_at_tflat": float(rg["cx_global"][ip_flat]),  # type: ignore[index]
                "max_dH_rel": float(rg["max_dH_rel"]),
                "max_gauss_rel": float(rg["max_gauss_rel"]),
                "max_divb_abs": float(rg["max_divb_abs"]),
                "max_divb_rel": float(rg["max_divb_rel"]),
                "rev_err": float(rg["rev_err"]),
            }
        )

    g_arr = 1.0 + np.asarray(gammas, dtype=np.float64)
    _, _, r2_th = _r2_linear(g_arr, np.asarray(th_vals, dtype=np.float64))
    _, _, r2_dy = _r2_linear(g_arr, np.asarray(dy_scr_vals, dtype=np.float64))
    theta_ratio = th_vals[-1] / th_vals[0]
    dy_screen_ratio = dy_scr_vals[-1] / dy_scr_vals[0]
    dy_fixed_t_ratio = dy_ft_vals[-1] / dy_ft_vals[0]

    return {
        "R_phys": float(R_phys),
        "x_det": float(x_det),
        "L_det": float(x_det),
        "M_src": float(M_src),
        "n_cells": int(cx.N3),
        "min_phi": float(np.min(phi_c)),
        "phi_b": float(phi_b),
        "bi_max_g": float(sol["max_g"]),
        "bi_rel_res": float(sol["rel_res"]),
        "e_patch_err": float(e_patch_err),
        "b_patch_err": float(b_patch_err),
        "theta_ratio": float(theta_ratio),
        "dy_screen_ratio": float(dy_screen_ratio),
        "dy_fixed_t_ratio": float(dy_fixed_t_ratio),
        "r2_theta": float(r2_th),
        "r2_dy_screen": float(r2_dy),
        "max_gauss_rel": float(max_gauss),
        "max_divb_abs": float(max_divb_abs),
        "max_divb_rel": float(max_divb_rel),
        "max_dH_rel": float(max_dH),
        "rev_err": float(rev_err),
        "elapsed_s": float(time.perf_counter() - t0),
        "records": records,
    }


def _canonical_cubic_cell_connectivity(
    cu: MatchedCubicWhitneyBall,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map ``MatchedCubicWhitneyBall`` edges/faces into exact ``_T1`` / ``_S_FACE_MAT`` cell order."""
    d0c = cu.d0.tocoo()
    tail = np.empty(cu.N1, dtype=np.int32)
    head = np.empty(cu.N1, dtype=np.int32)
    tail[d0c.row[d0c.data < 0.0]] = d0c.col[d0c.data < 0.0]
    head[d0c.row[d0c.data > 0.0]] = d0c.col[d0c.data > 0.0]
    e_lookup: dict[tuple[int, int], int] = {
        (int(tail[e]), int(head[e])): int(e) for e in range(cu.N1)
    }

    # Exact AKN/RiemannianWhitneyHelper lex vertex ordering:
    # (0,0,0), (0,0,1), (0,1,0), (0,1,1), (1,0,0), (1,0,1), (1,1,0), (1,1,1)
    # Edges: a=(0,4),(1,5),(2,6),(3,7); b=(0,2),(1,3),(4,6),(5,7); c=(0,1),(2,3),(4,5),(6,7)
    edge_pairs = (
        (0, 4), (1, 5), (2, 6), (3, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 1), (2, 3), (4, 5), (6, 7),
    )
    vn = cu.cell_vn
    cell_en = np.empty((cu.N3, 12), dtype=np.int32)
    for ic in range(cu.N3):
        v = vn[ic]
        for k, (i0, i1) in enumerate(edge_pairs):
            cell_en[ic, k] = e_lookup[(int(v[i0]), int(v[i1]))]

    # Faces in MatchedCubicWhitneyBall are already ordered:
    # [x-, x+, y-, y+, z-, z+] matching _S_FACE = [+1, +1, -1, -1, +1, +1]!
    cell_fn = np.ascontiguousarray(cu.cell_fn, dtype=np.int32)
    edge_vec = np.ascontiguousarray(cu.pos0[head] - cu.pos0[tail], dtype=np.float64)
    return cell_en, cell_fn, tail, head, edge_vec, np.ascontiguousarray(cu.fvec_const, dtype=np.float64)


class WeitzenbockM0ClosureEngine:
    """Unified FEEC Weitzenbock ``M0`` lumped-vs-consistent analyzer on AKN or Matched Cubic."""

    def __init__(
        self,
        R_phys: float,
        lattice: str = "AKN",
        a_cub: float | None = None,
    ) -> None:
        self.R_phys = float(R_phys)
        self.lattice = lattice.upper()
        if self.lattice == "AKN":
            kd = RiemannianKDComplex(R_phys=R_phys, r_H=None)
            self.N0, self.N1, self.N2, self.N3 = kd.N0, kd.N1, kd.N2, kd.N3
            self.d0, self.d1, self.d2 = kd.d0, kd.d1, kd.d2
            self.d0T, self.d1T, self.d2T = kd.d0T, kd.d1T, kd.d2T
            self.pos0 = kd.pos0
            self.cell_ctr = kd.cell_ctr
            self.cell_vn = kd.cell_vn
            self.cell_en = kd.cell_en
            self.cell_fn = kd.cell_fn
            self.E_cells = kd.E_cells
            self.vol0 = kd.vol0
            self.tail, self.head = kd.tail, kd.head
            self.edge_vec = kd.edge_vec
            self.gl3_pts = kd.gl3_pts
            self.f_vec = kd.f_nrm * kd.f_area[:, None]
            self._r0, self._c0 = kd._r0, kd._c0
            self._r1, self._c1 = kd._r1, kd._c1
            self._r2, self._c2 = kd._r2, kd._c2
        elif self.lattice == "CUB":
            if a_cub is None:
                raise ValueError("a_cub must be provided for lattice='CUB'")
            cu = MatchedCubicWhitneyBall(R_phys=R_phys, a_cub=float(a_cub))
            cell_en, cell_fn, tail, head, edge_vec, f_vec = _canonical_cubic_cell_connectivity(cu)
            self.N0, self.N1, self.N2, self.N3 = cu.N0, cu.N1, cu.N2, cu.N3
            self.d0, self.d1, self.d2 = cu.d0.tocsc(), cu.d1.tocsc(), cu.d2.tocsc()
            self.d0T, self.d1T, self.d2T = self.d0.T.tocsc(), self.d1.T.tocsc(), self.d2.T.tocsc()
            self.pos0 = cu.pos0
            self.cell_ctr = cu.cell_ctr
            self.cell_vn = cu.cell_vn
            self.cell_en = cell_en
            self.cell_fn = cell_fn
            self.E_cells = np.broadcast_to(
                float(a_cub) * np.eye(3, dtype=np.float64)[None, :, :], (self.N3, 3, 3)
            ).copy()
            self.vol0 = cu.cell_vols
            self.tail, self.head = tail, head
            self.edge_vec = edge_vec
            self.gl3_pts = self.pos0[tail][:, None, :] + _GL3_X[None, :, None] * edge_vec[:, None, :]
            self.f_vec = f_vec
            ii0, jj0 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
            self._r0 = np.ascontiguousarray(self.cell_vn[:, ii0].ravel(), dtype=np.int32)
            self._c0 = np.ascontiguousarray(self.cell_vn[:, jj0].ravel(), dtype=np.int32)
            ii1, jj1 = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
            self._r1 = np.ascontiguousarray(self.cell_en[:, ii1].ravel(), dtype=np.int32)
            self._c1 = np.ascontiguousarray(self.cell_en[:, jj1].ravel(), dtype=np.int32)
            ii2, jj2 = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
            self._r2 = np.ascontiguousarray(self.cell_fn[:, ii2].ravel(), dtype=np.int32)
            self._c2 = np.ascontiguousarray(self.cell_fn[:, jj2].ravel(), dtype=np.int32)
        else:
            raise ValueError(f"Unsupported lattice: {lattice!r}")

        self.r_v = np.linalg.norm(self.pos0, axis=1)
        self.g_flat = np.tile(np.eye(3, dtype=np.float64), (self.N3, 1, 1))
        self.m0_cons_patch_err = self._verify_m0_and_m1_m2_patch()

    def _verify_m0_and_m1_m2_patch(self) -> float:
        """Verify ``M0_cons`` sum/linear exactness and constant-field ``M1/M2`` patch exactness."""
        assert abs(float(np.sum(_M0_REF)) - 1.0) < 1e-15
        ms_c = self.assemble_masses(self.g_flat, m0_mode="consistent")
        M0: csc_matrix = ms_c["M0"]  # type: ignore[assignment]
        M1: csc_matrix = ms_c["M1"]  # type: ignore[assignment]
        M2: csc_matrix = ms_c["M2"]  # type: ignore[assignment]

        # Exact 2x2x2 GL check on linear field f(x) = x + 0.3 y - 0.7 z + 1.2
        g_pt = np.array([0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0)], dtype=np.float64)
        pts8 = np.array([(u, v, w) for u in g_pt for v in g_pt for w in g_pt], dtype=np.float64)
        qpts = self.pos0[self.cell_vn[:, 0]][:, None, :] + np.einsum("qa,cda->cqd", pts8, self.E_cells)
        fq = qpts[:, :, 0] + 0.3 * qpts[:, :, 1] - 0.7 * qpts[:, :, 2] + 1.2
        exact_l2 = float(np.sum(self.vol0 * np.mean(fq * fq, axis=1)))
        f_v = self.pos0[:, 0] + 0.3 * self.pos0[:, 1] - 0.7 * self.pos0[:, 2] + 1.2
        m0_err = abs(float(f_v @ (M0 @ f_v)) - exact_l2) / exact_l2

        # Constant-field M1/M2 identity check
        v_t = np.array([0.7, -0.4, 0.5], dtype=np.float64)
        b_t = np.array([-0.3, 0.8, 0.6], dtype=np.float64)
        e_dof = self.edge_vec @ v_t
        b_dof = self.f_vec @ b_t
        V0 = float(np.sum(self.vol0))
        m1_err = abs(float(e_dof @ (M1 @ e_dof)) / (V0 * float(np.dot(v_t, v_t))) - 1.0)
        m2_err = abs(float(b_dof @ (M2 @ b_dof)) / (V0 * float(np.dot(b_t, b_t))) - 1.0)
        if max(m0_err, m1_err, m2_err) >= 1e-13:
            raise AssertionError(
                f"{self.lattice} patch failed: m0={m0_err:.2e}, m1={m1_err:.2e}, m2={m2_err:.2e}"
            )
        return float(m0_err)

    def assemble_masses(self, g_cells: np.ndarray, m0_mode: str = "lumped") -> dict[str, object]:
        ones = np.ones(self.N3, dtype=np.float64)
        M1, M2, _, _, vol_g = _assemble_m1_m2_batch(
            alpha_cells=ones,
            g_cells=np.asarray(g_cells, dtype=np.float64),
            E_cells=self.E_cells,
            vol0=self.vol0,
            r1=self._r1,
            c1=self._c1,
            r2=self._r2,
            c2=self._c2,
            n1=self.N1,
            n2=self.N2,
        )
        if m0_mode == "lumped":
            s0 = np.bincount(self.cell_vn.ravel(), weights=np.repeat(0.125 * vol_g, 8), minlength=self.N0)
            M0: csc_matrix = diags(s0, format="csc")
            inv_s0: np.ndarray | None = 1.0 / s0
            lu_M0 = None
        elif m0_mode == "consistent":
            M0_c = vol_g[:, None, None] * _M0_REF[None, :, :]
            M0 = coo_matrix((M0_c.ravel(), (self._r0, self._c0)), shape=(self.N0, self.N0)).tocsc()
            M0 = (0.5 * (M0 + M0.T)).tocsc()
            inv_s0 = None
            lu_M0 = splu(M0)
        else:
            raise ValueError(f"Unsupported m0_mode: {m0_mode!r}")
        return {
            "M0": M0,
            "M1": M1,
            "M2": M2,
            "vol_g": vol_g,
            "m0_mode": m0_mode,
            "inv_s0": inv_s0,
            "lu_M0": lu_M0,
        }

    def _apply_M0_inv(self, masses: dict[str, object], v: np.ndarray) -> np.ndarray:
        if masses["inv_s0"] is not None:
            return masses["inv_s0"] * v  # type: ignore[operator]
        return masses["lu_M0"].solve(v)  # type: ignore[union-attr]

    def project_1form_gl3(self, field_fn) -> np.ndarray:
        flat = self.gl3_pts.reshape(-1, 3)
        vals = np.asarray(field_fn(flat), dtype=np.float64).reshape(self.N1, 3, 3)
        avg = np.einsum("q,eqd->ed", _GL3_W, vals)
        return np.sum(avg * self.edge_vec, axis=1)

    def run_linear_divergence_patch_test(
        self,
        r_frac: float = 0.45,
        sig_gauss: float = 1.6,
    ) -> dict[str, object]:
        """Flat-space linear (``x dx``) & Gaussian divergence patch test comparing lumped vs. consistent ``M0``."""
        ms_l = self.assemble_masses(self.g_flat, m0_mode="lumped")
        ms_c = self.assemble_masses(self.g_flat, m0_mode="consistent")
        M1: csc_matrix = ms_l["M1"]  # type: ignore[assignment]
        inter = self.r_v < (float(r_frac) * self.R_phys)

        # 1. Linear field A_lin = x dx -> exact -div A_lin = -1
        A_lin = self.project_1form_gl3(
            lambda p: np.column_stack([p[:, 0], np.zeros(len(p)), np.zeros(len(p))])
        )
        rhs_lin = self.d0T @ (M1 @ A_lin)
        u_lin_l = self._apply_M0_inv(ms_l, rhs_lin)
        u_lin_c = self._apply_M0_inv(ms_c, rhs_lin)
        err_lin_l = u_lin_l[inter] + 1.0
        err_lin_c = u_lin_c[inter] + 1.0
        lin_ratio = float(np.std(err_lin_c) / max(float(np.std(err_lin_l)), 1e-30))

        # 2. Compact Gaussian A_gauss = exp(-r^2 / (2 sig^2)) dx -> E_div_exact = 1 / (2 sig^2)
        s2 = float(sig_gauss) ** 2
        A_g = self.project_1form_gl3(
            lambda p: (np.exp(-0.5 * np.sum(p * p, axis=1) / s2))[:, None] * np.array([[1.0, 0.0, 0.0]])
        )
        rhs_g = self.d0T @ (M1 @ A_g)
        u_g_l = self._apply_M0_inv(ms_l, rhs_g)
        u_g_c = self._apply_M0_inv(ms_c, rhs_g)
        ex_g = (self.pos0[:, 0] / s2) * np.exp(-0.5 * np.sum(self.pos0 * self.pos0, axis=1) / s2)
        nA = float(A_g @ (M1 @ A_g))
        e_div_ex = 1.0 / (2.0 * s2)
        e_div_l = float(rhs_g @ u_g_l) / nA
        e_div_c = float(rhs_g @ u_g_c) / nA
        g_err_l = u_g_l[inter] - ex_g[inter]
        g_err_c = u_g_c[inter] - ex_g[inter]
        g_ratio = float(np.std(g_err_c) / max(float(np.std(g_err_l)), 1e-30))

        return {
            "lattice": self.lattice,
            "n_inter": int(np.sum(inter)),
            "lin_lump_mean": float(np.mean(u_lin_l[inter])),
            "lin_lump_std": float(np.std(u_lin_l[inter])),
            "lin_lump_max_err": float(np.max(np.abs(err_lin_l))),
            "lin_cons_mean": float(np.mean(u_lin_c[inter])),
            "lin_cons_std": float(np.std(u_lin_c[inter])),
            "lin_cons_max_err": float(np.max(np.abs(err_lin_c))),
            "lin_checkerboard_ratio": lin_ratio,
            "gauss_sig": float(sig_gauss),
            "gauss_Ediv_exact": float(e_div_ex),
            "gauss_Ediv_lump": float(e_div_l),
            "gauss_Ediv_cons": float(e_div_c),
            "gauss_lump_pct": float(100.0 * (e_div_l / e_div_ex - 1.0)),
            "gauss_cons_pct": float(100.0 * (e_div_c / e_div_ex - 1.0)),
            "gauss_pt_std_lump": float(np.std(g_err_l)),
            "gauss_pt_std_cons": float(np.std(g_err_c)),
            "gauss_checkerboard_ratio": g_ratio,
            "err_lin_l_arr": err_lin_l,
            "err_lin_c_arr": err_lin_c,
        }

    def rayleigh_weitzenbock_sweep(
        self,
        sig: float,
        Ks: tuple[float, ...] = (-0.008, -0.004, 0.0, 0.004, 0.008),
    ) -> dict[str, object]:
        """Evaluate 3-pt GL Gaussian Rayleigh ``d(E1-E0)/dK`` for lumped and consistent ``M0``."""
        s2 = float(sig) ** 2
        u0 = np.exp(-0.5 * np.sum(self.pos0 * self.pos0, axis=1) / s2)
        dE_l: list[float] = []
        dE_c: list[float] = []
        for K in Ks:
            g_c = make_isotropic_conformal_metric(self.cell_ctr, lambda p, Kv=K: s3_h3_omega(p, Kv))
            u1 = self.project_1form_gl3(
                lambda p, Kv=K: (
                    np.exp(-0.5 * np.sum(p * p, axis=1) / s2) * s3_h3_omega(p, Kv)
                )[:, None]
                * np.array([[0.0, 0.0, 1.0]])
            )
            ms_l = self.assemble_masses(g_c, m0_mode="lumped")
            ms_c = self.assemble_masses(g_c, m0_mode="consistent")
            for lst, ms in ((dE_l, ms_l), (dE_c, ms_c)):
                M0: csc_matrix = ms["M0"]  # type: ignore[assignment]
                M1: csc_matrix = ms["M1"]  # type: ignore[assignment]
                M2: csc_matrix = ms["M2"]  # type: ignore[assignment]
                du0 = self.d0 @ u0
                e0 = float(du0 @ (M1 @ du0)) / float(u0 @ (M0 @ u0))
                du1 = self.d1 @ u1
                e1_curl = float(du1 @ (M2 @ du1)) / float(u1 @ (M1 @ u1))
                cod = self.d0T @ (M1 @ u1)
                e1_div = float(cod @ self._apply_M0_inv(ms, cod)) / float(u1 @ (M1 @ u1))
                lst.append((e1_curl + e1_div) - e0)

        k_arr = np.asarray(Ks, dtype=np.float64)
        slope_l, _, r2_l = _r2_linear(k_arr, np.asarray(dE_l, dtype=np.float64))
        slope_c, _, r2_c = _r2_linear(k_arr, np.asarray(dE_c, dtype=np.float64))
        return {
            "R_phys": self.R_phys,
            "lattice": self.lattice,
            "sig": float(sig),
            "inv_sig2": 1.0 / s2,
            "slope_lump": float(slope_l),
            "slope_cons": float(slope_c),
            "r2_lump": float(r2_l),
            "r2_cons": float(r2_c),
            "Ks": list(Ks),
            "dE_lump": dE_l,
            "dE_cons": dE_c,
        }

    def verify_hodge_m0_invariance(self, K: float = 0.012, k_modes: int = 20) -> dict[str, object]:
        """Verify exact ``M0``-invariance of co-exact modes and longitudinal ``Delta_0<->Delta_1`` isospectrality."""
        g_c = make_isotropic_conformal_metric(self.cell_ctr, lambda p: s3_h3_omega(p, K))
        out: dict[str, dict[str, np.ndarray]] = {}
        for mode in ("lumped", "consistent"):
            ms = self.assemble_masses(g_c, m0_mode=mode)
            M0: csc_matrix = ms["M0"]  # type: ignore[assignment]
            M1: csc_matrix = ms["M1"]  # type: ignore[assignment]
            M2: csc_matrix = ms["M2"]  # type: ignore[assignment]

            L0 = (self.d0T @ M1 @ self.d0).tocsc()
            ev0, _ = eigsh(L0, k=8, M=M0, sigma=-1e-4, which="LM", tol=1e-13)
            ev0 = np.sort(np.real(ev0))
            ev0_nz = ev0[ev0 > 1e-8]

            B10 = (M1 @ self.d0).tocsc()
            K1_curl = (self.d1T @ M2 @ self.d1).tocsc()
            sig = 0.02
            Aug = bmat([[-M0, B10.T], [B10, K1_curl - sig * M1]], format="csc")
            lu = splu(Aug, permc_spec="MMD_AT_PLUS_A")
            N0, N1 = self.N0, self.N1

            def _opinv(v: np.ndarray) -> np.ndarray:
                rhs = np.zeros(N0 + N1, dtype=np.float64)
                rhs[N0:] = v
                return lu.solve(rhs)[N0:]

            def _mv(v: np.ndarray) -> np.ndarray:
                return K1_curl @ v + B10 @ self._apply_M0_inv(ms, B10.T @ v)

            ev1, evec1 = eigsh(
                LinearOperator((N1, N1), matvec=_mv, dtype=np.float64),
                k=k_modes,
                M=M1,
                OPinv=LinearOperator((N1, N1), matvec=_opinv, dtype=np.float64),
                sigma=sig,
                which="LM",
                tol=1e-12,
            )
            order = np.argsort(np.real(ev1))
            ev1 = np.real(ev1[order])
            evec1 = np.real(evec1[:, order])

            coexact: list[float] = []
            exact: list[float] = []
            for j in range(len(ev1)):
                u = evec1[:, j]
                m1u = M1 @ u
                cod_rel = float(np.linalg.norm(B10.T @ u) / max(float(np.linalg.norm(m1u)), 1e-30))
                curl_rel = float(np.linalg.norm(self.d1 @ u) / max(float(np.linalg.norm(u)), 1e-30))
                if cod_rel < 1e-9:
                    coexact.append(float(ev1[j]))
                elif curl_rel < 1e-9:
                    exact.append(float(ev1[j]))

            out[mode] = {
                "ev0_nz": ev0_nz,
                "coexact": np.asarray(coexact, dtype=np.float64),
                "exact": np.asarray(exact, dtype=np.float64),
            }

        tl = out["lumped"]["coexact"][:3]
        tc = out["consistent"]["coexact"][:3]
        ll = out["lumped"]["exact"][:5]
        lc = out["consistent"]["exact"][:5]
        e0l = out["lumped"]["ev0_nz"][:5]
        e0c = out["consistent"]["ev0_nz"][:5]
        assert len(tl) >= 3 and len(tc) >= 3 and len(ll) >= 5 and len(lc) >= 5

        coexact_diff = float(np.max(np.abs(tl - tc)))
        long_err_l = float(np.max(np.abs(ll - e0l)))
        long_err_c = float(np.max(np.abs(lc - e0c)))
        return {
            "lattice": self.lattice,
            "K": float(K),
            "n_coexact_lump": int(len(out["lumped"]["coexact"])),
            "n_exact_lump": int(len(out["lumped"]["exact"])),
            "coexact_m0_diff_max": coexact_diff,
            "long_iso_err_lump": long_err_l,
            "long_iso_err_cons": long_err_c,
            "lamT_3_lump": tl.tolist(),
            "lamL_5_lump": ll.tolist(),
        }

    def solve_trapped_0_and_1_modes(
        self,
        K: float,
        w_trap: float,
        m0_mode: str = "lumped",
    ) -> dict[str, float]:
        """Solve harmonic-trapped ground 0-form and lowest 3 vector 1-form eigenmodes via saddle LU."""
        g_c = make_isotropic_conformal_metric(self.cell_ctr, lambda p: s3_h3_omega(p, K))
        ms = self.assemble_masses(g_c, m0_mode=m0_mode)
        M0: csc_matrix = ms["M0"]  # type: ignore[assignment]
        M1: csc_matrix = ms["M1"]  # type: ignore[assignment]
        M2: csc_matrix = ms["M2"]  # type: ignore[assignment]
        vol_g: np.ndarray = ms["vol_g"]  # type: ignore[assignment]

        r_c = np.linalg.norm(self.cell_ctr, axis=1)
        if abs(K) < 1e-12:
            rg_c = r_c
        elif K > 0.0:
            rg_c = (2.0 / math.sqrt(K)) * np.arctan(0.5 * math.sqrt(K) * r_c)
        else:
            rg_c = (2.0 / math.sqrt(-K)) * np.arctanh(0.5 * math.sqrt(-K) * r_c)
        V_c = 0.5 * (float(w_trap) ** 2) * (rg_c * rg_c)

        if m0_mode == "lumped":
            s0v = np.bincount(self.cell_vn.ravel(), weights=np.repeat(0.125 * vol_g * V_c, 8), minlength=self.N0)
            M0_V: csc_matrix = diags(s0v, format="csc")
        else:
            m0v_c = (vol_g * V_c)[:, None, None] * _M0_REF[None, :, :]
            M0_V = coo_matrix((m0v_c.ravel(), (self._r0, self._c0)), shape=(self.N0, self.N0)).tocsc()
            M0_V = (0.5 * (M0_V + M0_V.T)).tocsc()

        G_c = np.einsum("cia,cij,cjb->cab", self.E_cells, g_c, self.E_cells)
        G_inv = np.linalg.inv(G_c)
        m1v_c = (vol_g * V_c)[:, None, None] * np.einsum("cab,abij->cij", G_inv, _T1)
        M1_V = coo_matrix((m1v_c.ravel(), (self._r1, self._c1)), shape=(self.N1, self.N1)).tocsc()
        M1_V = (0.5 * (M1_V + M1_V.T)).tocsc()

        K0 = (self.d0T @ M1 @ self.d0 + M0_V).tocsc()
        ev0, _ = eigsh(K0, k=1, M=M0, sigma=0.0, which="LM", tol=1e-11)
        e0 = float(np.real(ev0[0]))

        B10 = (M1 @ self.d0).tocsc()
        K1_base = (self.d1T @ M2 @ self.d1 + M1_V).tocsc()
        Aug = bmat([[-M0, B10.T], [B10, K1_base]], format="csc")
        lu = splu(Aug, permc_spec="MMD_AT_PLUS_A")
        N0, N1 = self.N0, self.N1

        def _opinv(v: np.ndarray) -> np.ndarray:
            rhs = np.zeros(N0 + N1, dtype=np.float64)
            rhs[N0:] = v
            return lu.solve(rhs)[N0:]

        def _mv(v: np.ndarray) -> np.ndarray:
            return K1_base @ v + B10 @ self._apply_M0_inv(ms, B10.T @ v)

        ev1, _ = eigsh(
            LinearOperator((N1, N1), matvec=_mv, dtype=np.float64),
            k=3,
            M=M1,
            OPinv=LinearOperator((N1, N1), matvec=_opinv, dtype=np.float64),
            sigma=0.0,
            which="LM",
            tol=1e-11,
        )
        ev1 = np.sort(np.real(ev1))
        e1_mean = float(np.mean(ev1))
        return {
            "E0": e0,
            "E1_mean": e1_mean,
            "E1_min": float(ev1[0]),
            "E1_max": float(ev1[-1]),
            "E1_spread": float(ev1[-1] - ev1[0]),
            "dE": e1_mean - e0,
        }
