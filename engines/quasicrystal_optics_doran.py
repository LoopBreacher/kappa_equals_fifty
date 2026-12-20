r"""Phase 6 optical & rotational engines: frustrated quasicrystal river optics, Doran Kerr rays, and GP-B."""

from __future__ import annotations

from collections import deque
import itertools

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial import cKDTree

from core.quasicrystal_6d3d import IcosahedralQuasicrystal6D3D


def _shared_pcg_solve(
    l_int: csr_matrix,
    inv_diag: np.ndarray,
    int_idx: np.ndarray,
    n_sites: int,
    rhs_full: np.ndarray,
    tol: float = 1e-13,
    max_iter: int = 1000,
) -> tuple[np.ndarray, float, int]:
    """Solve ``l_int @ x = rhs_full[int_idx]`` via Jacobi-preconditioned CG."""
    b = rhs_full[int_idx]
    bnorm = float(np.linalg.norm(b))
    out = np.zeros(n_sites, dtype=np.float64)
    if bnorm < 1e-30:
        return out, 0.0, 0

    x = np.zeros_like(b)
    r = b.copy()
    z = inv_diag * r
    p = z.copy()
    rz = float(np.dot(r, z))
    rel_res = 1.0
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        ap = l_int.dot(p)
        p_ap = float(np.dot(p, ap))
        if p_ap <= 1e-30:
            break
        alpha_cg = rz / p_ap
        x += alpha_cg * p
        r -= alpha_cg * ap
        rel_res = float(np.linalg.norm(r)) / bnorm
        if rel_res <= tol:
            break
        z = inv_diag * r
        rz_new = float(np.dot(r, z))
        p *= rz_new / max(rz, 1e-30)
        p += z
        rz = rz_new

    out[int_idx] = x
    return out, rel_res, iters


class QuasicrystalRiverOptics:
    r"""Emergent scalar/vector river & antipodal optical light-ray engine on ``IcosahedralQuasicrystal6D3D``.

    Strictly zero FFTs, zero periodic grids, and zero hardcoded analytic Kerr
    formulas: both the gravitational inflow scalar ``Phi_N`` and swirling river
    ``v_swirl`` emerge from solving the sparse interior graph Laplacian
    ``L_int`` for a spinning cluster of dodecahedral nodes.
    """

    def __init__(
        self,
        qc: IcosahedralQuasicrystal6D3D,
        bdy_margin: float = 1.0,
        h_kern: float = 1.90,
        k_neigh: int = 64,
    ) -> None:
        self.qc = qc
        self.n_sites: int = int(qc.N_sites)
        self.n_edges: int = int(len(qc.edges))
        self.bdy_margin: float = float(bdy_margin)
        self.h_kern: float = float(h_kern)
        self.k_neigh: int = int(k_neigh)
        self.pos_sites: np.ndarray = np.ascontiguousarray(qc.pos_3d, dtype=np.float64)

        self.bdy_mask: np.ndarray = np.ascontiguousarray(
            qc.r_3d > (qc.R_phys - self.bdy_margin), dtype=bool
        )
        self.int_mask: np.ndarray = ~self.bdy_mask
        self.int_idx: np.ndarray = np.ascontiguousarray(
            np.flatnonzero(self.int_mask), dtype=np.int32
        )

        ei = np.ascontiguousarray(qc.edges[:, 0], dtype=np.int32)
        ej = np.ascontiguousarray(qc.edges[:, 1], dtype=np.int32)
        e_idx = np.arange(self.n_edges, dtype=np.int32)
        rows_b = np.concatenate([ei, ej])
        cols_b = np.concatenate([e_idx, e_idx])
        vals_b = np.concatenate(
            [np.ones(self.n_edges, dtype=np.float64), -np.ones(self.n_edges, dtype=np.float64)]
        )
        b_inc = coo_matrix(
            (vals_b, (rows_b, cols_b)), shape=(self.n_sites, self.n_edges)
        ).tocsr()
        l_full = (b_inc @ b_inc.T).tocsr()
        self.L_int: csr_matrix = l_full[self.int_idx][:, self.int_idx].tocsr()
        self.inv_diag_int: np.ndarray = np.ascontiguousarray(
            1.0 / np.maximum(self.L_int.diagonal(), 1.0), dtype=np.float64
        )

        self.site_tree: cKDTree = cKDTree(self.pos_sites)
        d_chk, _ = self.site_tree.query(self.pos_sites[self.int_mask], k=self.k_neigh)
        self.min_dist_to_k_neigh: float = float(np.min(d_chk[:, -1]))
        assert self.min_dist_to_k_neigh > self.h_kern, (
            f"min_d_{self.k_neigh}={self.min_dist_to_k_neigh:.4f} <= h_kern={self.h_kern}"
        )

        # Populated by solve_spinning_cluster()
        self.phi_N: np.ndarray | None = None
        self.v_swirl: np.ndarray | None = None
        self.g_hat: np.ndarray | None = None
        self.G_eff: float = 0.0
        self.C0: float = 0.0
        self.R_beff: float = 0.0
        self.J_tot: float = 0.0
        self.R2_phi: float = 0.0
        self.R2_swirl: float = 0.0
        self._v_tot_cache: dict[tuple[float, float], np.ndarray] = {}

    def solve_graph_pcg(
        self, rhs_full: np.ndarray, tol: float = 1e-13, max_iter: int = 1000
    ) -> tuple[np.ndarray, float, int]:
        """Solve ``L_int x = rhs_full[int_idx]`` strictly via Jacobi-PCG."""
        return _shared_pcg_solve(
            self.L_int,
            self.inv_diag_int,
            self.int_idx,
            self.n_sites,
            rhs_full,
            tol=tol,
            max_iter=max_iter,
        )

    def eval_field_and_jac(
        self, x_pts: np.ndarray, field_sites: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate smooth C^2 Wendland Partition-of-Unity field values and spatial Jacobians."""
        pts = np.atleast_2d(np.asarray(x_pts, dtype=np.float64))
        f_arr = np.asarray(field_sites, dtype=np.float64)
        is_scalar = f_arr.ndim == 1
        if is_scalar:
            f_arr = f_arr[:, None]

        dists, nbr_idx = self.site_tree.query(pts, k=self.k_neigh)
        q = dists / self.h_kern
        mask = q < 1.0
        q_c = np.where(mask, q, 1.0)
        omq = 1.0 - q_c

        psi = np.where(mask, (omq**4) * (1.0 + 4.0 * q_c), 0.0)
        s_p = np.sum(psi, axis=1, keepdims=True)
        if not np.all(s_p > 0.0):
            raise ValueError("Evaluation point outside quasicrystal kernel support (S_p <= 0)")
        w = psi / s_p

        f_nbr = f_arr[nbr_idx]  # (N_pts, K, C)
        val = np.einsum("nk,nkc->nc", w, f_nbr)
        coeff = np.where(mask, (-20.0 / (self.h_kern**2)) * (omq**3), 0.0)
        gp = coeff[:, :, None] * (pts[:, None, :] - self.pos_sites[nbr_idx])  # (N_pts, K, 3)
        df = f_nbr - val[:, None, :]
        jac = np.einsum("nkc,nkd->ncd", df, gp) / s_p[:, :, None]

        if is_scalar:
            return val[:, 0], jac[:, 0, :]
        return val, jac

    def solve_spinning_cluster(
        self, r_cluster: float = 1.8, sigma_cluster: float = 0.85, tol: float = 1e-13
    ) -> dict[str, float]:
        """Solve scalar and vector graph Poisson for a rotating dodecahedral node cluster."""
        c_mask = self.qc.r_3d <= float(r_cluster)
        rho = np.where(c_mask, np.exp(-0.5 * (self.qc.r_3d / float(sigma_cluster)) ** 2), 0.0)
        rho /= np.sum(rho)

        x_s = self.pos_sites[:, 0]
        y_s = self.pos_sites[:, 1]
        j_x = -rho * y_s
        j_y = +rho * x_s
        self.J_tot = float(np.sum(rho * (x_s * x_s + y_s * y_s)))

        phi_n, res_p, it_p = self.solve_graph_pcg(-rho, tol=tol, max_iter=1000)
        vsw_x, res_vx, it_vx = self.solve_graph_pcg(+4.0 * j_x, tol=tol, max_iter=1000)
        vsw_y, res_vy, it_vy = self.solve_graph_pcg(+4.0 * j_y, tol=tol, max_iter=1000)

        self.phi_N = phi_n
        self.v_swirl = np.ascontiguousarray(
            np.column_stack([vsw_x, vsw_y, np.zeros(self.n_sites, dtype=np.float64)]),
            dtype=np.float64,
        )

        # Emergent G_eff, Dirichlet offset C0, and effective Dirichlet radius R_beff
        f_mask = (self.qc.r_3d >= 2.5) & (self.qc.r_3d <= 7.5)
        rf = self.qc.r_3d[f_mask]
        design = np.column_stack([-1.0 / rf, np.ones_like(rf)])
        coef, _, _, _ = np.linalg.lstsq(design, phi_n[f_mask], rcond=None)
        self.G_eff = float(coef[0])
        self.C0 = float(coef[1])
        self.R_beff = self.G_eff / self.C0

        pred_p = design @ coef
        ss_res_p = float(np.sum((phi_n[f_mask] - pred_p) ** 2))
        ss_tot_p = float(np.sum((phi_n[f_mask] - np.mean(phi_n[f_mask])) ** 2))
        self.R2_phi = 1.0 - ss_res_p / ss_tot_p

        factor = 2.0 * self.G_eff * self.J_tot * (1.0 / (rf**3) - 1.0 / (self.R_beff**3))
        vp_x = factor * (-y_s[f_mask])
        vp_y = factor * (+x_s[f_mask])
        v_obs = np.concatenate([vsw_x[f_mask], vsw_y[f_mask]])
        v_prd = np.concatenate([vp_x, vp_y])
        ss_res_v = float(np.sum((v_obs - v_prd) ** 2))
        ss_tot_v = float(np.sum((v_obs - np.mean(v_obs)) ** 2))
        self.R2_swirl = 1.0 - ss_res_v / ss_tot_v

        _, grad_phi = self.eval_field_and_jac(self.pos_sites, phi_n)
        g_sites = -grad_phi
        g_norm = np.linalg.norm(g_sites, axis=1, keepdims=True)
        self.g_hat = np.where(g_norm > 1e-15, g_sites / np.maximum(g_norm, 1e-15), 0.0)
        self._v_tot_cache.clear()

        return {
            "N_sites": float(self.n_sites),
            "N_edges": float(self.n_edges),
            "min_dist_k64": self.min_dist_to_k_neigh,
            "G_eff": self.G_eff,
            "C0": self.C0,
            "R_beff": self.R_beff,
            "J_tot": self.J_tot,
            "R2_phi": self.R2_phi,
            "R2_swirl": self.R2_swirl,
            "pcg_res_max": max(res_p, res_vx, res_vy),
            "pcg_iters_max": float(max(it_p, it_vx, it_vy)),
        }

    def audit_polar_frame_dragging(
        self, r_orb: float = 4.2, n_pts: int = 360
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """Evaluate swirling-river curl (1/2) curl(v_swirl) along a polar x-z orbit."""
        if self.v_swirl is None:
            raise RuntimeError("Call solve_spinning_cluster() before audit_polar_frame_dragging()")

        u_ang = np.linspace(0.0, 2.0 * np.pi, int(n_pts), endpoint=False)
        orb_pts = np.column_stack(
            [
                float(r_orb) * np.cos(u_ang),
                np.zeros_like(u_ang),
                float(r_orb) * np.sin(u_ang),
            ]
        )
        _, jac = self.eval_field_and_jac(orb_pts, self.v_swirl)
        om_x_qc = 0.5 * (jac[:, 2, 1] - jac[:, 1, 2])
        om_z_qc = 0.5 * (jac[:, 1, 0] - jac[:, 0, 1])

        scale = self.G_eff * self.J_tot / (float(r_orb) ** 3)
        dirichlet_off = 2.0 * self.G_eff * self.J_tot / (self.R_beff**3)
        om_z_gr = scale * (3.0 * np.sin(u_ang) ** 2 - 1.0) - dirichlet_off
        om_x_gr = scale * (3.0 * np.sin(u_ang) * np.cos(u_ang))

        r2_oz = 1.0 - float(
            np.sum((om_z_qc - om_z_gr) ** 2) / np.sum((om_z_qc - np.mean(om_z_qc)) ** 2)
        )
        r2_ox = 1.0 - float(
            np.sum((om_x_qc - om_x_gr) ** 2) / np.sum((om_x_qc - np.mean(om_x_qc)) ** 2)
        )
        om_z_corr_mean = float(np.mean(om_z_qc) + dirichlet_off)
        ratio_lt = om_z_corr_mean / (0.5 * scale)

        summary = {
            "r_orb": float(r_orb),
            "R2_omega_z": r2_oz,
            "R2_omega_x": r2_ox,
            "omega_z_eq_u0": float(om_z_qc[0]),
            "omega_z_pole_u90": float(om_z_qc[int(n_pts) // 4]),
            "dirichlet_offset": dirichlet_off,
            "orbit_avg_lt_ratio": ratio_lt,
        }
        profile = {
            "u_deg": np.degrees(u_ang),
            "om_z_qc": om_z_qc,
            "om_z_gr": om_z_gr,
            "om_x_qc": om_x_qc,
            "om_x_gr": om_x_gr,
        }
        return summary, profile

    def _get_site_river(self, m_grav: float, a_over_m: float) -> np.ndarray:
        """Return site-level inflow + scaled swirl river vector field."""
        if self.phi_N is None or self.v_swirl is None or self.g_hat is None:
            raise RuntimeError("Call solve_spinning_cluster() before tracing rays")
        key = (float(m_grav), float(a_over_m))
        cached = self._v_tot_cache.get(key)
        if cached is not None:
            return cached

        mg = float(m_grav)
        v_inflow = (
            np.sqrt(2.0 * (mg / self.G_eff) * np.maximum(self.C0 - self.phi_N, 0.0))[:, None]
            * self.g_hat
        )
        a_phys = float(a_over_m) * mg
        v_tot = v_inflow + (a_phys * mg / (self.G_eff * self.J_tot)) * self.v_swirl
        self._v_tot_cache[key] = v_tot
        return v_tot

    def _integrate_box_ray(
        self,
        b: float,
        u_fwd: np.ndarray,
        u_side: np.ndarray,
        x_lim: float,
        field_fn: object,
        rtol: float,
        atol: float,
    ) -> float:
        """Shared Hamiltonian moving-river ray integrator over ``[-x_lim, +x_lim]``."""
        u_lat = -u_side
        x0 = -float(x_lim) * u_fwd + float(b) * u_side
        v0, _ = field_fn(x0)  # type: ignore[operator]
        v_perp = v0 - float(np.dot(v0, u_fwd)) * u_fwd
        k0 = np.sqrt(max(1.0 - float(np.dot(v_perp, v_perp)), 1e-12)) * u_fwd - v_perp

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            x = y[:3]
            k = y[3:]
            v, jac = field_fn(x)  # type: ignore[operator]
            dx = k / float(np.linalg.norm(k)) + v
            dk = -(jac.T @ k)
            return np.concatenate([dx, dk])

        def ev_exit(_t: float, y: np.ndarray) -> float:
            return float(np.dot(y[:3], u_fwd)) - float(x_lim)

        ev_exit.terminal = True  # type: ignore[attr-defined]
        ev_exit.direction = 1.0  # type: ignore[attr-defined]

        sol = solve_ivp(
            rhs,
            (0.0, 3.0 * float(x_lim)),
            np.concatenate([x0, k0]),
            method="DOP853",
            events=ev_exit,
            rtol=rtol,
            atol=atol,
        )
        xf = sol.y_events[0][0][:3] if len(sol.t_events[0]) > 0 else sol.y[:3, -1]
        kf = sol.y_events[0][0][3:] if len(sol.t_events[0]) > 0 else sol.y[3:, -1]
        vf, _ = field_fn(xf)  # type: ignore[operator]
        v_ray = kf / float(np.linalg.norm(kf)) + vf
        return float(np.arctan2(float(np.dot(v_ray, u_lat)), float(np.dot(v_ray, u_fwd))))

    def trace_qc_ray(
        self,
        b: float,
        az_rad: float,
        M_grav: float = 0.025,
        a_over_M: float = 0.0,
        x_lim: float = 7.5,
    ) -> float:
        """Trace an antipodal optical light ray across the frustrated quasicrystal river."""
        v_sites = self._get_site_river(M_grav, a_over_M)
        u_fwd = np.array([np.cos(az_rad), np.sin(az_rad), 0.0], dtype=np.float64)
        u_side = np.array([-np.sin(az_rad), np.cos(az_rad), 0.0], dtype=np.float64)

        def qc_field(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            val, jac = self.eval_field_and_jac(x, v_sites)
            return val[0], jac[0]

        return self._integrate_box_ray(
            b=b,
            u_fwd=u_fwd,
            u_side=u_side,
            x_lim=x_lim,
            field_fn=qc_field,
            rtol=1e-10,
            atol=1e-12,
        )

    def trace_continuum_box(
        self,
        b: float,
        M_grav: float = 0.025,
        a_over_M: float = 0.0,
        x_lim: float = 7.5,
    ) -> float:
        """Trace the matching finite-box continuum GP + swirl river ray."""
        mg = float(M_grav)
        a_phys = float(a_over_M) * mg
        a_mat = np.array(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64
        )
        u_fwd = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        u_side = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        def cont_field(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            r2 = float(np.dot(x, x))
            r = float(np.sqrt(r2))
            c_in = -float(np.sqrt(2.0 * mg)) * (r**-1.5)
            v_in = c_in * x
            j_in = c_in * (np.eye(3, dtype=np.float64) - 1.5 * np.outer(x, x) / r2)
            c_sw = 2.0 * a_phys * mg * (r**-3.0)
            sw_dir = np.array([-x[1], x[0], 0.0], dtype=np.float64)
            v_sw = c_sw * sw_dir
            j_sw = c_sw * a_mat - 3.0 * c_sw * np.outer(sw_dir, x) / r2
            return v_in + v_sw, j_in + j_sw

        return self._integrate_box_ray(
            b=b,
            u_fwd=u_fwd,
            u_side=u_side,
            x_lim=x_lim,
            field_fn=cont_field,
            rtol=1e-11,
            atol=1e-13,
        )


class ExactDoranRiverBenchmark:
    """Exact equatorial Kerr/Doran geodesic integrator, flat swirling river, and GP-B solver."""

    G_SI: float = 6.67430e-11
    C_SI: float = 299792458.0
    GM_EARTH: float = 3.986004418e14
    I_EARTH: float = 8.034e37
    OMEGA_EARTH: float = 7.292115e-5
    R_GPB_ORB: float = 7018.0e3
    DEC_IM_PEG_DEG: float = 16.841

    @staticmethod
    def verify_doran_kerr_identity(
        r: float = 3.7, a: float = 0.99
    ) -> tuple[float, float]:
        """Verify ||J^T g_Doran J - g_Kerr_BL|| and inverse identity at (r, a)."""
        delta = r * r - 2.0 * r + a * a
        beta = np.sqrt(2.0 / r)
        alpha = r / np.sqrt(r * r + a * a)
        g_d = np.array(
            [
                [-(1.0 - 2.0 / r), alpha * beta, -2.0 * a / r],
                [alpha * beta, alpha * alpha, -a * alpha * beta],
                [-2.0 * a / r, -a * alpha * beta, r * r + a * a + 2.0 * a * a / r],
            ],
            dtype=np.float64,
        )
        jac = np.array(
            [
                [1.0, np.sqrt(2.0 * r * (r * r + a * a)) / delta, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, a * np.sqrt(2.0 * r / (r * r + a * a)) / delta, 1.0],
            ],
            dtype=np.float64,
        )
        g_k_exact = np.array(
            [
                [-(1.0 - 2.0 / r), 0.0, -2.0 * a / r],
                [0.0, r * r / delta, 0.0],
                [-2.0 * a / r, 0.0, r * r + a * a + 2.0 * a * a / r],
            ],
            dtype=np.float64,
        )
        r15 = r**1.5
        ra2 = r * r + a * a
        sq = np.sqrt(ra2)
        g_d_inv = np.array(
            [
                [-1.0, np.sqrt(2.0) * sq / r15, 0.0],
                [np.sqrt(2.0) * sq / r15, delta / (r * r), a * np.sqrt(2.0) / (r15 * sq)],
                [0.0, a * np.sqrt(2.0) / (r15 * sq), 1.0 / ra2],
            ],
            dtype=np.float64,
        )
        kerr_err = float(np.max(np.abs((jac.T @ g_d @ jac) - g_k_exact)))
        inv_err = float(np.max(np.abs((g_d @ g_d_inv) - np.eye(3, dtype=np.float64))))
        return kerr_err, inv_err

    @staticmethod
    def kerr_bcrit_exact(a: float, prograde: bool = True) -> float:
        """Exact analytic Kerr equatorial photon-sphere critical impact parameter."""
        if abs(a) < 1e-15:
            return float(3.0 * np.sqrt(3.0))
        s = 1.0 if prograde else -1.0
        r_ph = 2.0 * (1.0 + np.cos((2.0 / 3.0) * np.arccos(-s * float(a))))
        xi = -(r_ph * r_ph * (r_ph - 3.0) + a * a * (r_ph + 1.0)) / (a * (r_ph - 1.0))
        return float(abs(xi))

    @staticmethod
    def trace_doran_ray(
        b: float,
        a: float,
        prograde: bool = True,
        r_start: float | None = None,
        return_trajectory: bool = False,
    ) -> float | None | tuple[float | None, np.ndarray, np.ndarray]:
        """Integrate an exact equatorial Kerr null geodesic in Doran river coordinates."""
        s = 1.0 if prograde else -1.0
        l_ang = s * float(b)
        rs = max(200.0, 200.0 * float(b)) if r_start is None else float(r_start)
        r_h = 1.0 + float(np.sqrt(max(1.0 - float(a) * float(a), 0.0)))

        def inv_g_and_derivs(r: float) -> tuple[float, ...]:
            r2 = r * r
            ra2 = r2 + a * a
            sq = float(np.sqrt(ra2))
            r15 = r**1.5
            gtr = np.sqrt(2.0) * sq / r15
            grr = (r2 - 2.0 * r + a * a) / r2
            grp = a * np.sqrt(2.0) / (r15 * sq)
            gpp = 1.0 / ra2

            dgtr = np.sqrt(2.0) * (r / (sq * r15) - 1.5 * sq / (r**2.5))
            dgrr = 2.0 / r2 - 2.0 * a * a / (r**3)
            dgrp = -a * np.sqrt(2.0) * (1.5 / (r**2.5 * sq) + r / (r15 * ra2 * sq))
            dgpp = -2.0 * r / (ra2 * ra2)
            return gtr, grr, grp, gpp, dgtr, dgrr, dgrp, dgpp

        gtr0, grr0, grp0, gpp0, *_ = inv_g_and_derivs(rs)
        b_q = -gtr0 + l_ang * grp0
        c_q = -1.0 + l_ang * l_ang * gpp0
        pr0 = (-b_q - float(np.sqrt(max(b_q * b_q - grr0 * c_q, 0.0)))) / grr0

        phi0 = float(np.arctan2(-s * float(b), -np.sqrt(max(rs * rs - b * b, 1e-12)))) if return_trajectory else 0.0

        def rhs(_lam: float, y: np.ndarray) -> list[float]:
            r, _, pr = y
            gtr, grr, grp, gpp, dgtr, dgrr, dgrp, dgpp = inv_g_and_derivs(float(r))
            dr = -gtr + grr * pr + grp * l_ang
            dphi = grp * pr + gpp * l_ang
            dpr = -0.5 * (dgrr * pr * pr + 2.0 * (-dgtr + l_ang * dgrp) * pr + dgpp * l_ang * l_ang)
            return [dr, dphi, dpr]

        def ev_cap(_lam: float, y: np.ndarray) -> float:
            return float(y[0]) - (r_h + 1e-4)

        ev_cap.terminal = True  # type: ignore[attr-defined]
        ev_cap.direction = -1.0  # type: ignore[attr-defined]

        def ev_esc(_lam: float, y: np.ndarray) -> float:
            return float(y[0]) - rs

        ev_esc.terminal = True  # type: ignore[attr-defined]
        ev_esc.direction = 1.0  # type: ignore[attr-defined]

        max_step = 0.08 if return_trajectory else np.inf
        sol = solve_ivp(
            rhs,
            (0.0, 6.0 * rs),
            [rs, phi0, pr0],
            method="DOP853",
            events=[ev_cap, ev_esc],
            rtol=1e-13,
            atol=1e-15,
            max_step=max_step,
        )
        captured = len(sol.t_events[0]) > 0
        if captured:
            defl: float | None = None
        else:
            phi_end = float(sol.y_events[1][0][1]) if len(sol.t_events[1]) > 0 else float(sol.y[1, -1])
            dphi_tot = abs(phi_end - phi0)
            defl = float(dphi_tot - (np.pi - 2.0 * np.arcsin(min(float(b) / rs, 1.0))))

        if return_trajectory:
            r_arr = sol.y[0]
            p_arr = sol.y[1]
            return defl, r_arr * np.cos(p_arr), r_arr * np.sin(p_arr)
        return defl

    @staticmethod
    def trace_naive_swirl_ray(
        b: float,
        a: float,
        prograde: bool = True,
        r_start: float | None = None,
    ) -> float | None:
        """Integrate a flat-space GP + swirling-river optical ray."""
        s = 1.0 if prograde else -1.0
        l_ang = s * float(b)
        rs = max(200.0, 200.0 * float(b)) if r_start is None else float(r_start)

        vr0 = -float(np.sqrt(2.0 / rs))
        om0 = 2.0 * float(a) / (rs**3)
        e_eff = 1.0 - om0 * l_ang
        a_q = 1.0 - vr0 * vr0
        b_q = 2.0 * vr0 * e_eff
        c_q = (l_ang * l_ang) / (rs * rs) - e_eff * e_eff
        pr0 = (-b_q - float(np.sqrt(max(b_q * b_q - 4.0 * a_q * c_q, 0.0)))) / (2.0 * a_q)

        def rhs(_t: float, y: np.ndarray) -> list[float]:
            r, _, pr = y
            vr = -float(np.sqrt(2.0 / r))
            dvr = float(np.sqrt(0.5)) * (r**-1.5)
            om = 2.0 * float(a) / (r**3)
            dom = -6.0 * float(a) / (r**4)
            k = float(np.sqrt(pr * pr + (l_ang * l_ang) / (r * r)))
            dr = pr / k + vr
            dphi = l_ang / (r * r * k) + om
            dpr = (l_ang * l_ang) / ((r**3) * k) - dvr * pr - dom * l_ang
            return [dr, dphi, dpr]

        def ev_cap(_t: float, y: np.ndarray) -> float:
            return float(y[0]) - 0.5

        ev_cap.terminal = True  # type: ignore[attr-defined]
        ev_cap.direction = -1.0  # type: ignore[attr-defined]

        def ev_esc(_t: float, y: np.ndarray) -> float:
            return float(y[0]) - rs

        ev_esc.terminal = True  # type: ignore[attr-defined]
        ev_esc.direction = 1.0  # type: ignore[attr-defined]

        sol = solve_ivp(
            rhs,
            (0.0, 6.0 * rs),
            [rs, 0.0, pr0],
            method="DOP853",
            events=[ev_cap, ev_esc],
            rtol=1e-13,
            atol=1e-15,
        )
        if len(sol.t_events[0]) > 0:
            return None
        phi_end = float(sol.y_events[1][0][1]) if len(sol.t_events[1]) > 0 else float(sol.y[1, -1])
        return float(abs(phi_end) - (np.pi - 2.0 * np.arcsin(min(float(b) / rs, 1.0))))

    @staticmethod
    def find_critical_b(
        tracer_fn: object,
        a: float,
        prograde: bool = True,
        r_start: float = 1000.0,
        n_iter: int = 48,
    ) -> float:
        """Locate capture/escape threshold b_crit via bisection."""
        lo, hi = 1.0, 9.0
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            res = tracer_fn(mid, a, prograde=prograde, r_start=r_start)  # type: ignore[operator]
            if res is None:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    @classmethod
    def integrate_gravity_probe_b(cls) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """Verify (1/2) curl(v_swirl) == GR_LT and integrate full polar GP-B gyroscope orbit."""
        g_si = cls.G_SI
        c_si = cls.C_SI
        j_earth = cls.I_EARTH * cls.OMEGA_EARTH
        r0 = cls.R_GPB_ORB
        dec_rad = float(np.radians(cls.DEC_IM_PEG_DEG))
        j_vec = np.array([0.0, 0.0, j_earth], dtype=np.float64)

        def v_swirl_holo(r_vec: np.ndarray) -> np.ndarray:
            r_c = np.sqrt(np.sum(r_vec * r_vec))
            return (2.0 * g_si / (c_si * c_si * (r_c**3))) * np.cross(j_vec, r_vec)

        def omega_lt_gr(r_vec: np.ndarray) -> np.ndarray:
            r = float(np.linalg.norm(r_vec))
            r_hat = r_vec / r
            return (g_si / (c_si * c_si * (r**3))) * (
                3.0 * float(np.dot(j_vec, r_hat)) * r_hat - j_vec
            )

        # Holomorphic complex-step check: (1/2) curl(v_swirl) == Omega_LT_GR
        pt = np.array([r0 * np.cos(0.7), 0.0, r0 * np.sin(0.7)], dtype=np.complex128)
        eps_c = 1e-20 * r0
        j_num = np.zeros((3, 3), dtype=np.float64)
        for d in range(3):
            step_v = np.zeros(3, dtype=np.complex128)
            step_v[d] = 1j * eps_c
            j_num[:, d] = np.imag(v_swirl_holo(pt + step_v)) / eps_c
        om_curl = 0.5 * np.array(
            [j_num[2, 1] - j_num[1, 2], j_num[0, 2] - j_num[2, 0], j_num[1, 0] - j_num[0, 1]],
            dtype=np.float64,
        )
        om_exact = omega_lt_gr(np.real(pt))
        curl_rel_err = float(np.linalg.norm(om_curl - om_exact) / np.linalg.norm(om_exact))

        t_orb = 2.0 * np.pi * float(np.sqrt((r0**3) / cls.GM_EARTH))
        om_orb = 2.0 * np.pi / t_orb
        yr_s = 365.25 * 86400.0
        rad_to_mas = (180.0 / np.pi) * 3600.0 * 1000.0

        s0 = np.array([np.cos(dec_rad), 0.0, np.sin(dec_rad)], dtype=np.float64)
        e_ns = np.array([-np.sin(dec_rad), 0.0, np.cos(dec_rad)], dtype=np.float64)
        e_we = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        def rhs_s(t: float, s_vec: np.ndarray) -> np.ndarray:
            th = om_orb * t
            r_vec = r0 * np.array([np.cos(th), 0.0, np.sin(th)], dtype=np.float64)
            v_vec = (r0 * om_orb) * np.array([-np.sin(th), 0.0, np.cos(th)], dtype=np.float64)
            om_lt = omega_lt_gr(r_vec)
            om_geod = (1.5 * cls.GM_EARTH / (c_si * c_si * (r0**3))) * np.cross(r_vec, v_vec)
            return np.cross(om_lt + om_geod, s_vec)

        u_grid = np.linspace(0.0, 2.0 * np.pi, 361)
        t_eval = (u_grid / (2.0 * np.pi)) * t_orb
        sol = solve_ivp(
            rhs_s,
            (0.0, t_orb),
            s0,
            method="DOP853",
            t_eval=t_eval,
            rtol=1e-13,
            atol=1e-15,
        )

        ds_end = sol.y[:, -1] - s0
        rate_we_gr = abs(float(np.dot(ds_end, e_we))) * (yr_s / t_orb) * rad_to_mas
        rate_ns_geod = abs(float(np.dot(ds_end, e_ns))) * (yr_s / t_orb) * rad_to_mas

        # Cumulative West-East shift projected per year along the single polar orbit
        cum_we_mas_yr = np.abs(sol.y.T @ e_we) * (yr_s / t_orb) * rad_to_mas
        om_z_local_mas_yr = (
            (g_si * j_earth / (c_si * c_si * (r0**3)))
            * (3.0 * np.sin(u_grid) ** 2 - 1.0)
            * np.cos(dec_rad)
            * yr_s
            * rad_to_mas
        )

        summary = {
            "curl_vs_gr_rel_err": curl_rel_err,
            "J_earth_kg_m2_s": j_earth,
            "T_orb_s": t_orb,
            "rate_WE_gr_mas_yr": rate_we_gr,
            "rate_NS_geod_mas_yr": rate_ns_geod,
            "gpb_measured_WE_mas_yr": 37.2,
            "gpb_sigma_WE_mas_yr": 7.2,
        }
        profile = {
            "u_deg": np.degrees(u_grid),
            "cum_we_gr_mas_yr": cum_we_mas_yr,
            "om_z_local_mas_yr": om_z_local_mas_yr,
        }
        return summary, profile


class QuasicrystalCausalWaveEngine:
    r"""Strictly local nearest-neighbor leapfrog wave automaton on ``IcosahedralQuasicrystal6D3D``.

    Evolves scalar gravity strictly via nearest-neighbor CSR graph Laplacian sweeps
    (zero Poisson solves inside time stepping, zero matrix inversions, zero FFTs):
    ``phi^{n+1} = 2*phi^n - phi^{n-1} - dt^2 * (L_G phi^n + rho^n)``.
    """

    def __init__(
        self,
        qc: IcosahedralQuasicrystal6D3D,
        bdy_margin: float = 1.0,
        dt: float = 0.25,
    ) -> None:
        self.qc = qc
        self.n_sites: int = int(qc.N_sites)
        self.n_edges: int = int(len(qc.edges))
        self.bdy_margin: float = float(bdy_margin)
        self.dt: float = float(dt)

        self.bdy_mask: np.ndarray = np.ascontiguousarray(
            qc.r_3d > (qc.R_phys - self.bdy_margin), dtype=bool
        )
        self.int_idx: np.ndarray = np.ascontiguousarray(
            np.flatnonzero(~self.bdy_mask), dtype=np.int32
        )

        self.ei: np.ndarray = np.ascontiguousarray(qc.edges[:, 0], dtype=np.int32)
        self.ej: np.ndarray = np.ascontiguousarray(qc.edges[:, 1], dtype=np.int32)
        e_idx = np.arange(self.n_edges, dtype=np.int32)
        rows_b = np.concatenate([self.ei, self.ej])
        cols_b = np.concatenate([e_idx, e_idx])
        vals_b = np.concatenate(
            [np.ones(self.n_edges, dtype=np.float64), -np.ones(self.n_edges, dtype=np.float64)]
        )
        b_inc = coo_matrix(
            (vals_b, (rows_b, cols_b)), shape=(self.n_sites, self.n_edges)
        ).tocsr()
        self.L_G: csr_matrix = (b_inc @ b_inc.T).tocsr()
        self.L_int: csr_matrix = self.L_G[self.int_idx][:, self.int_idx].tocsr()
        self.inv_diag_int: np.ndarray = np.ascontiguousarray(
            1.0 / np.maximum(self.L_int.diagonal(), 1.0), dtype=np.float64
        )

        # Exact BFS hop distances from origin site 0
        assert np.allclose(qc.pos_3d[0], 0.0), "Expected site 0 at physical origin"
        hop = np.full(self.n_sites, -1, dtype=np.int32)
        hop[0] = 0
        queue: deque[int] = deque([0])
        indptr = self.L_G.indptr
        indices = self.L_G.indices
        while queue:
            u = queue.popleft()
            d_nxt = hop[u] + 1
            for k in range(indptr[u], indptr[u + 1]):
                v = int(indices[k])
                if hop[v] < 0:
                    hop[v] = d_nxt
                    queue.append(v)
        assert int(hop.min()) == 0, "Disconnected site in quasicrystal graph"
        self.hop_dist: np.ndarray = hop

        # Deterministic 40-step power iteration for lambda_max(L_G) and CFL check
        rng = np.random.default_rng(1)
        vec = rng.normal(size=self.n_sites)
        vec /= float(np.linalg.norm(vec))
        lam_max = 0.0
        for _ in range(40):
            vec = self.L_G.dot(vec)
            lam_max = float(np.linalg.norm(vec))
            vec /= lam_max
        self.lam_max: float = lam_max
        self.dt_cfl: float = 2.0 / float(np.sqrt(lam_max))
        assert self.dt < self.dt_cfl, f"CFL violated: dt={self.dt} >= dt_cfl={self.dt_cfl}"

    def wave_energy(self, phi_curr: np.ndarray, phi_prev: np.ndarray) -> float:
        """Compute exact conserved discrete symplectic wave Hamiltonian H."""
        vel = (phi_curr - phi_prev) / self.dt
        return 0.5 * float(np.dot(vel, vel)) + 0.5 * float(
            np.dot(phi_curr, self.L_G.dot(phi_prev))
        )

    @staticmethod
    def _find_r50(r_vals: np.ndarray, ratio_vals: np.ndarray) -> float:
        """Linearly interpolate leading 50% causal wavefront crossing radius."""
        for k in range(len(r_vals) - 1):
            if ratio_vals[k] >= 0.5 and ratio_vals[k + 1] < 0.5:
                frac = (0.5 - ratio_vals[k]) / (ratio_vals[k + 1] - ratio_vals[k])
                return float(r_vals[k] + frac * (r_vals[k + 1] - r_vals[k]))
        return float("nan")

    @classmethod
    def _measure_26cone_isotropy(
        cls, pos_pts: np.ndarray, r_pts: np.ndarray, ratios_pts: np.ndarray
    ) -> tuple[float, float]:
        """Evaluate 26-cone 3D spherical wavefront r_50 mean and coefficient of variation."""
        cones = [
            np.array([ix, iy, iz], dtype=np.float64)
            for ix, iy, iz in itertools.product((-1, 0, 1), repeat=3)
            if not (ix == 0 and iy == 0 and iz == 0)
        ]
        cones = [c / float(np.linalg.norm(c)) for c in cones]
        unit_pos = pos_pts / np.maximum(r_pts[:, None], 1e-15)
        cbins = np.linspace(5.0, 11.0, 16)
        cmids = 0.5 * (cbins[:-1] + cbins[1:])

        cone_r50: list[float] = []
        for u_hat in cones:
            cone_mask = (unit_pos @ u_hat) > 0.90
            vals: list[float] = []
            rm_ok: list[float] = []
            for k in range(15):
                bm = cone_mask & (r_pts >= cbins[k]) & (r_pts < cbins[k + 1])
                if np.any(bm):
                    vals.append(float(np.mean(ratios_pts[bm])))
                    rm_ok.append(float(cmids[k]))
            cone_r50.append(cls._find_r50(np.asarray(rm_ok), np.asarray(vals)))

        arr = np.asarray(cone_r50, dtype=np.float64)
        mean_r50 = float(np.mean(arr))
        iso_cv = float(np.std(arr)) / mean_r50
        return mean_r50, iso_cv

    def audit_light_cone_and_reversibility(self, n_ticks: int = 10) -> dict[str, float]:
        """Verify strict zero super-hop leakage, symplectic conservation, and time reversal."""
        dt2 = self.dt * self.dt
        pp0 = np.zeros(self.n_sites, dtype=np.float64)
        pc0 = np.zeros(self.n_sites, dtype=np.float64)
        pc0[0] = 1.0

        pp = pp0.copy()
        pc = pc0.copy()
        e0 = self.wave_energy(pc, pp)
        max_leak = 0.0
        max_de = 0.0

        for n in range(1, int(n_ticks) + 1):
            leak_pre = float(np.max(np.abs(pc[self.hop_dist > n - 1])))
            pn = 2.0 * pc - pp - dt2 * self.L_G.dot(pc)
            pp, pc = pc, pn
            leak_post = float(np.max(np.abs(pc[self.hop_dist > n])))
            max_leak = max(max_leak, leak_pre, leak_post)
            de = abs(self.wave_energy(pc, pp) - e0) / abs(e0)
            max_de = max(max_de, de)

        rf, rc = pc.copy(), pp.copy()
        for _ in range(int(n_ticks)):
            rn = 2.0 * rc - rf - dt2 * self.L_G.dot(rc)
            rf, rc = rc, rn

        rev_err = max(
            float(np.max(np.abs(rc - pp0))),
            float(np.max(np.abs(rf - pc0))),
        )
        return {
            "light_cone_max_leak": max_leak,
            "symplectic_dE_impulse": max_de,
            "time_reversal_err": rev_err,
        }

    def _run_cubic_d3q6_control(
        self, t_ramp: float, n_steps: int = 35
    ) -> tuple[float, float]:
        """Run matching 29^3 nearest-neighbor Cubic D3Q6 control (zero FFTs)."""
        coords = np.arange(-14, 15, dtype=np.float64)
        gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
        r_cub = np.sqrt(gx * gx + gy * gy + gz * gz)
        bdy_c = r_cub > 12.5
        rho_c = np.where(r_cub <= 3.5, np.exp(-0.5 * (r_cub / 1.0) ** 2), 0.0)
        rho_c /= np.sum(rho_c)

        def lap_cub(u: np.ndarray) -> np.ndarray:
            out = np.zeros_like(u)
            out[1:-1, 1:-1, 1:-1] = (
                6.0 * u[1:-1, 1:-1, 1:-1]
                - u[2:, 1:-1, 1:-1]
                - u[:-2, 1:-1, 1:-1]
                - u[1:-1, 2:, 1:-1]
                - u[1:-1, :-2, 1:-1]
                - u[1:-1, 1:-1, 2:]
                - u[1:-1, 1:-1, :-2]
            )
            out[bdy_c] = 0.0
            return out

        # Local CG static reference on 29^3 cubic stencil (zero FFT)
        b_rhs = -rho_c.copy()
        b_rhs[bdy_c] = 0.0
        bn = float(np.linalg.norm(b_rhs))
        x_c = np.zeros_like(b_rhs)
        res = b_rhs.copy()
        p_cg = res.copy()
        rr = float(np.sum(res * res))
        for _ in range(400):
            ap = lap_cub(p_cg)
            alpha_cg = rr / float(np.sum(p_cg * ap))
            x_c += alpha_cg * p_cg
            res -= alpha_cg * ap
            if float(np.linalg.norm(res)) / bn <= 1e-13:
                break
            rr_new = float(np.sum(res * res))
            p_cg = res + (rr_new / rr) * p_cg
            rr = rr_new

        fmc = (r_cub >= 3.0) & (r_cub <= 8.0)
        x_design = np.column_stack([-1.0 / r_cub[fmc], np.ones(int(np.count_nonzero(fmc)))])
        coef, _, _, _ = np.linalg.lstsq(x_design, x_c[fmc], rcond=None)
        phi_st_c_inf = x_c - float(coef[1])

        dt2 = self.dt * self.dt
        pp_c = np.zeros_like(r_cub)
        pc_c = np.zeros_like(r_cub)
        for n in range(1, int(n_steps) + 1):
            t = n * self.dt
            ramp = min(1.0, 0.5 * (1.0 - float(np.cos(np.pi * min(t / t_ramp, 1.0)))))
            pn_c = 2.0 * pc_c - pp_c - dt2 * (lap_cub(pc_c) + ramp * rho_c)
            pn_c[bdy_c] = 0.0
            pp_c, pc_c = pc_c, pn_c

        pos_c = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
        return self._measure_26cone_isotropy(
            pos_c, r_cub.ravel(), (pc_c / phi_st_c_inf).ravel()
        )

    def audit_huygens_wake_and_isotropy(
        self, t_ramp: float = 1.5, n_steps: int = 44
    ) -> tuple[
        dict[str, float],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
    ]:
        """Evolve retarded 1/r Huygens wake and measure c_eff, wake accuracy & 26-cone isotropy."""
        r_sites = self.qc.r_3d
        rho_src = np.where(r_sites <= 3.5, np.exp(-0.5 * (r_sites / 1.0) ** 2), 0.0)
        rho_src /= np.sum(rho_src)

        phi_st, _, _ = _shared_pcg_solve(
            self.L_int,
            self.inv_diag_int,
            self.int_idx,
            self.n_sites,
            -rho_src,
            tol=1e-13,
            max_iter=1000,
        )
        fmask = (r_sites >= 3.0) & (r_sites <= 8.0)
        rf_fit = r_sites[fmask]
        design = np.column_stack([-1.0 / rf_fit, np.ones_like(rf_fit)])
        coef, _, _, _ = np.linalg.lstsq(design, phi_st[fmask], rcond=None)
        g_eff, c0 = float(coef[0]), float(coef[1])
        phi_st_inf = phi_st - c0

        n_site = float(np.count_nonzero(r_sites <= 11.0)) / ((4.0 / 3.0) * np.pi * (11.0**3))
        c_theory = 1.0 / float(np.sqrt(4.0 * np.pi * n_site * g_eff))

        r_bins = np.linspace(1.5, 11.5, 26)
        r_mids = 0.5 * (r_bins[:-1] + r_bins[1:])
        bin_masks = [(r_sites >= r_bins[k]) & (r_sites < r_bins[k + 1]) for k in range(25)]
        bin_counts = np.array([int(np.count_nonzero(m)) for m in bin_masks], dtype=np.int32)
        assert int(bin_counts.min()) > 0, f"Empty radial bin encountered: {bin_counts}"

        dt2 = self.dt * self.dt
        pp = np.zeros(self.n_sites, dtype=np.float64)
        pc = np.zeros(self.n_sites, dtype=np.float64)
        snap_ticks = {12: "t3.0", 24: "t6.0", 36: "t9.0", 42: "t10.5"}
        ratio_snaps: dict[str, np.ndarray] = {}
        ts_t: list[float] = []
        ts_r50: list[float] = []
        phi_t9 = np.zeros(self.n_sites, dtype=np.float64)

        for n in range(1, int(n_steps) + 1):
            t = n * self.dt
            ramp = min(1.0, 0.5 * (1.0 - float(np.cos(np.pi * min(t / t_ramp, 1.0)))))
            pn = 2.0 * pc - pp - dt2 * (self.L_G.dot(pc) + ramp * rho_src)
            pn[self.bdy_mask] = 0.0
            pp, pc = pc, pn

            ratios = np.array([float(np.mean(pc[m] / phi_st_inf[m])) for m in bin_masks])
            if n in snap_ticks:
                ratio_snaps[snap_ticks[n]] = ratios.copy()
            if 3.25 <= t <= 10.5 + 1e-9:
                ts_t.append(t)
                ts_r50.append(self._find_r50(r_mids, ratios))
            if n == 36:
                phi_t9 = pc.copy()

        t_arr = np.asarray(ts_t, dtype=np.float64)
        r50_arr = np.asarray(ts_r50, dtype=np.float64)
        slope, intercept = np.polyfit(t_arr, r50_arr, 1)
        r50_fit = slope * t_arr + intercept
        r50_th = c_theory * (t_arr - 0.5 * float(t_ramp))
        c_eff_r2 = 1.0 - float(
            np.sum((r50_arr - r50_fit) ** 2) / np.sum((r50_arr - np.mean(r50_arr)) ** 2)
        )

        # Inside-cone Huygens wake accuracy at t = 9.0 (r in [1.5, 5.5])
        wmask = (r_sites >= 1.5) & (r_sites <= 5.5)
        p_c_in = phi_t9[wmask]
        p_s_in = phi_st_inf[wmask]
        wake_r2 = 1.0 - float(
            np.sum((p_c_in - p_s_in) ** 2) / np.sum((p_s_in - np.mean(p_s_in)) ** 2)
        )
        wake_rel_rmse = float(
            np.sqrt(np.mean((p_c_in - p_s_in) ** 2)) / np.sqrt(np.mean(p_s_in**2))
        )
        wake_med_ratio = float(np.median(p_c_in / p_s_in))
        ahead_max = float(np.max(np.abs(phi_t9[r_sites >= 11.8])))

        qc_r50_t9_mean, qc_iso_cv = self._measure_26cone_isotropy(
            self.qc.pos_3d, r_sites, phi_t9 / phi_st_inf
        )
        cubic_r50_mean, cubic_iso_cv = self._run_cubic_d3q6_control(t_ramp=t_ramp, n_steps=35)

        summary = {
            "G_eff": g_eff,
            "n_site": n_site,
            "c_theory": c_theory,
            "c_eff_meas": float(slope),
            "c_eff_R2": c_eff_r2,
            "c_eff_over_theory": float(slope) / c_theory,
            "wake_R2_inside_cone": wake_r2,
            "wake_rel_rmse": wake_rel_rmse,
            "wake_median_ratio": wake_med_ratio,
            "ahead_max_abs_phi": ahead_max,
            "qc_r50_t9_mean": qc_r50_t9_mean,
            "qc_iso_cv": qc_iso_cv,
            "cubic_r50_mean": cubic_r50_mean,
            "cubic_iso_cv": cubic_iso_cv,
            "iso_improvement_vs_cubic": cubic_iso_cv / qc_iso_cv,
        }
        ts_dict = {
            "t": t_arr,
            "r50_meas": r50_arr,
            "r50_linear_fit": r50_fit,
            "r50_theory": r50_th,
        }
        radial_dict = {
            "r_mid": r_mids,
            "n_sites_bin": bin_counts,
            "ratio_t3.0": ratio_snaps["t3.0"],
            "ratio_t6.0": ratio_snaps["t6.0"],
            "ratio_t9.0": ratio_snaps["t9.0"],
            "ratio_t10.5": ratio_snaps["t10.5"],
            "phi_causal_t9_mean": np.array([float(np.mean(phi_t9[m])) for m in bin_masks]),
            "phi_static_inf_mean": np.array([float(np.mean(phi_st_inf[m])) for m in bin_masks]),
        }
        eq_mask = np.abs(self.qc.pos_3d[:, 2]) < 0.75
        slice_dict = {
            "x_eq": self.qc.pos_3d[eq_mask, 0],
            "y_eq": self.qc.pos_3d[eq_mask, 1],
            "ratio_eq_t9": phi_t9[eq_mask] / phi_st_inf[eq_mask],
            "r_all": r_sites,
            "neg_phi_causal_t9": -phi_t9,
            "neg_phi_static_inf": -phi_st_inf,
        }
        return summary, ts_dict, radial_dict, slice_dict

    def audit_short_wavelength_dispersion(
        self, sigma: float = 1.2, n_steps: int = 34
    ) -> dict[str, float]:
        """Measure symplectic energy conservation and group speed of a narrow wavepacket."""
        dt2 = self.dt * self.dt
        p0 = np.exp(-0.5 * (self.qc.r_3d / float(sigma)) ** 2)
        pp = p0.copy()
        pc = p0.copy()
        e0 = self.wave_energy(pc, pp)
        max_de = 0.0

        ts_g: list[float] = []
        r_mean_g: list[float] = []
        for n in range(1, int(n_steps) + 1):
            t = n * self.dt
            pn = 2.0 * pc - pp - dt2 * self.L_G.dot(pc)
            pp, pc = pc, pn
            de = abs(self.wave_energy(pc, pp) - e0) / abs(e0)
            max_de = max(max_de, de)
            if 3.0 <= t <= 8.0 + 1e-9:
                vel = (pc - pp) / self.dt
                e_site = 0.5 * vel * vel
                df_e = pc[self.ej] - pc[self.ei]
                edge_term = 0.25 * df_e * df_e
                np.add.at(e_site, self.ei, edge_term)
                np.add.at(e_site, self.ej, edge_term)
                ts_g.append(t)
                r_mean_g.append(float(np.sum(e_site * self.qc.r_3d) / np.sum(e_site)))

        c_short = float(np.polyfit(np.asarray(ts_g), np.asarray(r_mean_g), 1)[0])
        return {
            "symplectic_dE_gauss": max_de,
            "c_short_wave": c_short,
        }
