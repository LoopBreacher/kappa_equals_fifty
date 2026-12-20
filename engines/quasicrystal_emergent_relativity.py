r"""Phase 8 engine: Emergent Special Relativity strictly from a 3D frustrated 12-face quasicrystal.

Implements scalar wave propagation on the aperiodic ``IcosahedralQuasicrystal6D3D``
nearest-neighbor graph Laplacian ``L_G`` with a $1/r$-preserving 3D spherical
Sommerfeld radiation boundary—with strictly zero 4th time axis, zero hardcoded
Lorentz factors (\gamma), and zero FFTs.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial import cKDTree

from core.quasicrystal_6d3d import IcosahedralQuasicrystal6D3D
from engines.quasicrystal_optics_doran import _shared_pcg_solve


class QuasicrystalEmergentRelativityEngine:
    r"""Emergent Lorentz contraction, clock dilation, and super-passband LIV engine.

    Evolves uncontracted spherical sources purely via the discrete 3D nearest-neighbor
    graph Laplacian ``L_G`` and an implicit-upwind $1/r$-preserving 3D spherical
    Sommerfeld outer boundary:
    ``phi^{n+1} = 2*phi^n - phi^{n-1} - dt^2 * (L_G phi^n + src_rhs^n)``.
    """

    def __init__(
        self,
        qc: IcosahedralQuasicrystal6D3D,
        bdy_margin: float = 1.1,
        dr_som: float = 1.2,
        dt: float = 0.25,
    ) -> None:
        self.qc = qc
        self.n_sites: int = int(qc.N_sites)
        self.n_edges: int = int(len(qc.edges))
        self.pos: np.ndarray = np.ascontiguousarray(qc.pos_3d, dtype=np.float64)
        self.r3: np.ndarray = np.ascontiguousarray(qc.r_3d, dtype=np.float64)
        self.bdy_margin: float = float(bdy_margin)
        self.dr_som: float = float(dr_som)
        self.dt: float = float(dt)

        # Build sparse CSR graph Laplacian L_G = B_inc @ B_inc.T (PSD: +deg diag, -1 edges)
        ei = np.ascontiguousarray(qc.edges[:, 0], dtype=np.int32)
        ej = np.ascontiguousarray(qc.edges[:, 1], dtype=np.int32)
        e_idx = np.arange(self.n_edges, dtype=np.int32)
        b_inc = coo_matrix(
            (
                np.concatenate(
                    [np.ones(self.n_edges, dtype=np.float64), -np.ones(self.n_edges, dtype=np.float64)]
                ),
                (np.concatenate([ei, ej]), np.concatenate([e_idx, e_idx])),
            ),
            shape=(self.n_sites, self.n_edges),
        ).tocsr()
        self.L_G: csr_matrix = (b_inc @ b_inc.T).tocsr()

        # Interior vs. outer radiating shell partition
        self.bdy_mask: np.ndarray = np.ascontiguousarray(
            self.r3 > (qc.R_phys - self.bdy_margin), dtype=bool
        )
        self.bdy_idx: np.ndarray = np.ascontiguousarray(np.flatnonzero(self.bdy_mask), dtype=np.int32)
        self.int_idx: np.ndarray = np.ascontiguousarray(np.flatnonzero(~self.bdy_mask), dtype=np.int32)
        self.L_int: csr_matrix = self.L_G[self.int_idx][:, self.int_idx].tocsr()
        self.inv_diag_int: np.ndarray = np.ascontiguousarray(
            1.0 / np.maximum(self.L_int.diagonal(), 1.0), dtype=np.float64
        )

        self.tree_all: cKDTree = cKDTree(self.pos)
        self.tree_int: cKDTree = cKDTree(self.pos[self.int_idx])

        # Calibrate baseline G_eff, site number density n_site, and long-wavelength wave speed c_0
        rhs0 = np.zeros(self.n_sites, dtype=np.float64)
        rhs0[0] = -1.0
        phi0, _, _ = _shared_pcg_solve(
            self.L_int, self.inv_diag_int, self.int_idx, self.n_sites, rhs0, tol=1e-13, max_iter=1500
        )
        m_cal = (~self.bdy_mask) & (self.r3 >= 3.0) & (self.r3 <= 12.0)
        a_cal = np.column_stack([-1.0 / self.r3[m_cal], np.ones(int(np.sum(m_cal)), dtype=np.float64)])
        g_eff, _ = np.linalg.lstsq(a_cal, phi0[m_cal], rcond=None)[0]
        self.G_eff: float = float(g_eff)
        self.n_site: float = float(np.sum(self.r3 <= 13.5) / ((4.0 / 3.0) * np.pi * (13.5**3)))
        self.c_0: float = float(1.0 / np.sqrt(4.0 * np.pi * self.n_site * self.G_eff))

        # Precompute strictly interior-sampled Wendland C^2 Sommerfeld radiation weights
        r_b = self.r3[self.bdy_idx]
        r_in = r_b - self.dr_som
        pts_in = self.pos[self.bdy_idx] * (r_in / r_b)[:, None]
        self.W_som: csr_matrix = self.build_wendland_matrix(
            pts_in, interior_only=True, h=1.65, k=32
        )
        self.a_som: float = float(self.c_0 * self.dt / self.dr_som)
        self._som_fac_b: float = float(1.0 / (1.0 + self.a_som))
        self._som_fac_in: np.ndarray = np.ascontiguousarray(
            (self.a_som / (1.0 + self.a_som)) * (r_in / r_b), dtype=np.float64
        )

    def build_wendland_matrix(
        self,
        pts_q: np.ndarray,
        interior_only: bool = False,
        h: float = 1.65,
        k: int = 32,
    ) -> csr_matrix:
        """Build a normalized CSR Wendland C^2 interpolation operator at ``pts_q``."""
        pts = np.atleast_2d(np.asarray(pts_q, dtype=np.float64))
        tree = self.tree_int if interior_only else self.tree_all
        dists, nbrs = tree.query(pts, k=k)
        dists = np.atleast_2d(dists)
        nbrs = np.atleast_2d(nbrs)

        q = np.clip(dists / h, 0.0, 1.0)
        w = ((1.0 - q) ** 4) * (4.0 * q + 1.0)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-30)

        n_q = dists.shape[0]
        rows = np.repeat(np.arange(n_q, dtype=np.int32), k)
        cols = (self.int_idx[nbrs.ravel()] if interior_only else nbrs.ravel()).astype(np.int32)
        return coo_matrix((w.ravel(), (rows, cols)), shape=(n_q, self.n_sites)).tocsr()

    def eval_field(
        self,
        phi: np.ndarray,
        pts_q: np.ndarray,
        h: float = 1.65,
        k: int = 32,
    ) -> np.ndarray:
        """Evaluate scalar field ``phi`` at arbitrary 3D points via Wendland C^2 weights."""
        return np.asarray(self.build_wendland_matrix(pts_q, interior_only=False, h=h, k=k).dot(phi), dtype=np.float64)

    def make_rho(self, center: np.ndarray, sigma: float = 0.95) -> np.ndarray:
        """Construct a strictly spherical Gaussian source centered at ``center``."""
        ctr = np.asarray(center, dtype=np.float64)
        d2 = np.sum((self.pos - ctr[None, :]) ** 2, axis=1)
        w = np.exp(-0.5 * d2 / (sigma * sigma))
        w[self.bdy_mask] = 0.0
        total = float(np.sum(w))
        if total > 0.0:
            w /= total
        return np.ascontiguousarray(w, dtype=np.float64)

    def solve_static_inf(self, rho_src: np.ndarray, x_src: np.ndarray) -> np.ndarray:
        """Solve infinite-space rest potential via interior PCG + asymptotic ``C0`` shift."""
        phi_raw, _, _ = _shared_pcg_solve(
            self.L_int,
            self.inv_diag_int,
            self.int_idx,
            self.n_sites,
            -rho_src,
            tol=1e-13,
            max_iter=1500,
        )
        dist = np.linalg.norm(self.pos - np.asarray(x_src, dtype=np.float64)[None, :], axis=1)
        m_fit = (~self.bdy_mask) & (dist >= 2.5) & (dist <= 6.5)
        c0_loc = float(np.median(phi_raw[m_fit] + self.G_eff / dist[m_fit]))
        phi_out = phi_raw - c0_loc
        phi_out[self.bdy_mask] = -self.G_eff / np.maximum(dist[self.bdy_mask], 1e-6)
        return np.ascontiguousarray(phi_out, dtype=np.float64)

    def step_sommerfeld(
        self,
        pp: np.ndarray,
        pc: np.ndarray,
        src_rhs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance one leapfrog step with 1/r-preserving implicit-upwind Sommerfeld BC."""
        pn = 2.0 * pc - pp - (self.dt * self.dt) * (self.L_G.dot(pc) + src_rhs)
        # Sample updated interior pn (never un-updated pc or boundary nodes) for exact 1/r equilibrium
        phi_in_val = self.W_som.dot(pn)
        pn[self.bdy_idx] = self._som_fac_b * pc[self.bdy_idx] + self._som_fac_in * phi_in_val
        return pc, pn

    def audit_sommerfeld_static(
        self,
        T_run: float = 30.0,
        sigma_src: float = 0.95,
        t_ramp: float = 1.5,
    ) -> dict[str, float]:
        """Verify smooth turn-on settles directly to ``-G_eff / r`` with zero offset subtracted."""
        rho_0 = self.make_rho(np.zeros(3, dtype=np.float64), sigma=sigma_src)
        pp = np.zeros(self.n_sites, dtype=np.float64)
        pc = np.zeros(self.n_sites, dtype=np.float64)
        n_steps = int(round(T_run / self.dt))
        for n in range(1, n_steps + 1):
            t_cur = (n - 1) * self.dt
            ramp = 0.5 * (1.0 - np.cos(np.pi * min(t_cur / t_ramp, 1.0)))
            pp, pc = self.step_sommerfeld(pp, pc, ramp * rho_0)

        m_eval = (~self.bdy_mask) & (self.r3 >= 2.5) & (self.r3 <= 12.0)
        y = pc[m_eval]
        y_ex = -self.G_eff / self.r3[m_eval]
        ss_res = float(np.sum((y - y_ex) ** 2))
        ss_tot = float(np.sum((y_ex - np.mean(y_ex)) ** 2))
        r2_som = 1.0 - ss_res / max(ss_tot, 1e-30)
        med_ratio_som = float(np.median(y / y_ex))
        bdy_med_ratio = float(np.median(pc[self.bdy_idx] / (-self.G_eff / self.r3[self.bdy_idx])))
        return {
            "r2_som": float(r2_som),
            "med_ratio_som": med_ratio_som,
            "bdy_med_ratio": bdy_med_ratio,
        }

    def run_bell_heaviside(
        self,
        beta: float,
        u_dir: np.ndarray | list[float],
        sigma_src: float = 0.95,
        r_ref: float = 3.6,
        return_slice: bool = False,
    ) -> dict[str, object]:
        """Experiment 8A: dynamically accelerate an uncontracted spherical source and measure Heaviside contraction."""
        ud = np.asarray(u_dir, dtype=np.float64)
        ud = ud / np.linalg.norm(ud)
        ref_ax = (
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(ud[2]) < 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        ep1 = np.cross(ref_ax, ud)
        ep1 /= np.linalg.norm(ep1)
        ep2 = np.cross(ud, ep1)

        v = float(beta) * self.c_0
        t_acc = 2.5
        t_cruise = 16.5 if beta >= 0.70 else 13.5
        n_st = int(round((t_acc + t_cruise) / self.dt))
        dist_tot = v * (0.5 * t_acc + t_cruise)
        x0 = -0.55 * dist_tot * ud

        def x_pos(t: float) -> np.ndarray:
            if t <= 0.0:
                return x0
            if t <= t_acc:
                s = 0.5 * v * (t - (t_acc / np.pi) * np.sin(np.pi * t / t_acc))
            else:
                s = 0.5 * v * t_acc + v * (t - t_acc)
            return x0 + s * ud

        phi_init = self.solve_static_inf(self.make_rho(x0, sigma=sigma_src), x0)
        pp = phi_init.copy()
        pc = phi_init.copy()
        for n in range(1, n_st + 1):
            src = self.make_rho(x_pos((n - 1) * self.dt), sigma=sigma_src)
            pp, pc = self.step_sommerfeld(pp, pc, src)

        # Time-centered field snapshot aligned with half-step source center
        phi_mid = 0.5 * (pp + pc)
        xc = x_pos((n_st - 0.5) * self.dt)

        thetas = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
        r_g = np.linspace(1.0, 5.8, 97)
        az_planes = (0.0, 0.25 * np.pi, 0.5 * np.pi, 0.75 * np.pi)
        phi_ring = np.zeros((len(thetas), len(r_g)), dtype=np.float64)
        for az in az_planes:
            e_p = np.cos(az) * ep1 + np.sin(az) * ep2
            pts_all = np.vstack(
                [xc[None, :] + r_g[:, None] * (np.cos(th) * ud + np.sin(th) * e_p)[None, :] for th in thetas]
            )
            phi_ring += self.eval_field(phi_mid, pts_all).reshape(len(thetas), len(r_g))
        phi_ring /= float(len(az_planes))

        idx_ref = int(np.argmin(np.abs(r_g - r_ref)))
        phi_ref = 0.5 * float(phi_ring[9, idx_ref] + phi_ring[27, idx_ref])
        r_iso = np.zeros(len(thetas), dtype=np.float64)
        for i in range(len(thetas)):
            idx = np.where(phi_ring[i] >= phi_ref)[0]
            if len(idx) > 0 and idx[0] > 0:
                k = int(idx[0])
                t_lin = (phi_ref - phi_ring[i, k - 1]) / max(phi_ring[i, k] - phi_ring[i, k - 1], 1e-12)
                r_iso[i] = r_g[k - 1] + t_lin * (r_g[k] - r_g[k - 1])
            else:
                r_iso[i] = r_g[-1]

        r_par = 0.5 * float(r_iso[0] + r_iso[18])
        r_perp = 0.5 * float(r_iso[9] + r_iso[27])
        aspect_meas = r_par / r_perp
        contr_exact = float(np.sqrt(1.0 - beta * beta))
        aspect_err_pct = (aspect_meas / contr_exact - 1.0) * 100.0

        idx_34 = int(np.argmin(np.abs(r_g - 3.4)))
        phi_perp_34 = 0.5 * float(phi_ring[9, idx_34] + phi_ring[27, idx_34])
        phi_par_34 = 0.5 * float(phi_ring[0, idx_34] + phi_ring[18, idx_34])
        gamma_meas = phi_perp_34 / phi_par_34
        gamma_exact = 1.0 / contr_exact
        gamma_err_pct = (gamma_meas / gamma_exact - 1.0) * 100.0

        r_ex = r_ref * contr_exact / np.sqrt(1.0 - (beta * np.sin(thetas)) ** 2)
        ellipse_rmse_pct = float(np.sqrt(np.mean(((r_iso - r_ex) / r_ex) ** 2)) * 100.0)

        out: dict[str, object] = {
            "beta": float(beta),
            "contr_exact": contr_exact,
            "aspect_meas": float(aspect_meas),
            "aspect_err_pct": float(aspect_err_pct),
            "gamma_exact": float(gamma_exact),
            "gamma_meas": float(gamma_meas),
            "gamma_err_pct": float(gamma_err_pct),
            "ellipse_rmse_pct": ellipse_rmse_pct,
            "theta_deg": np.degrees(thetas),
            "r_iso_qc": r_iso,
            "r_heaviside_exact": r_ex,
            "r_rest_circle": np.full_like(r_iso, float(r_ref)),
            "r_front": float(r_iso[0]),
            "r_back": float(r_iso[18]),
            "xc": xc,
        }
        if return_slice:
            m_sl = np.abs(self.pos[:, 2] - xc[2]) < 0.75
            out["slice_x"] = self.pos[m_sl, 0] - xc[0]
            out["slice_y"] = self.pos[m_sl, 1] - xc[1]
            out["slice_phi"] = phi_mid[m_sl]
        return out

    def _measure_one_leg_static(
        self,
        x_emit: np.ndarray,
        x_rec: np.ndarray,
        sigma: float = 0.85,
        t_ramp: float = 1.2,
        T_max: float = 20.0,
    ) -> float:
        """Measure arrival time of 50% ``-G_eff / d`` crossing at a stationary receiver."""
        d = float(np.linalg.norm(x_rec - x_emit))
        target = -0.5 * self.G_eff / d
        rho_e = self.make_rho(x_emit, sigma=sigma)
        w_rec = self.build_wendland_matrix(x_rec[None, :], interior_only=False, h=1.65, k=32)
        pp = np.zeros(self.n_sites, dtype=np.float64)
        pc = np.zeros(self.n_sites, dtype=np.float64)
        prev_val = 0.0
        n_max = int(round(T_max / self.dt))
        for n in range(1, n_max + 1):
            t_cur = (n - 1) * self.dt
            ramp = 0.5 * (1.0 - np.cos(np.pi * min(t_cur / t_ramp, 1.0)))
            pp, pc = self.step_sommerfeld(pp, pc, ramp * rho_e)
            val = float(w_rec.dot(pc)[0])
            if val <= target:
                frac = (target - prev_val) / min(val - prev_val, -1e-12)
                return float((n - 1 + frac) * self.dt)
            prev_val = val
        return float(T_max)

    def _measure_moving_leg(
        self,
        x_emit: np.ndarray,
        x_target_at_emit: np.ndarray,
        v_vec: np.ndarray,
        t_delay: float,
        sigma: float = 0.85,
        t_ramp: float = 1.2,
        T_max: float = 30.0,
    ) -> tuple[float, np.ndarray]:
        """Measure net flight time and hit position of a wave pulse catching a moving receiver."""
        rho_e = self.make_rho(x_emit, sigma=sigma)
        pp = np.zeros(self.n_sites, dtype=np.float64)
        pc = np.zeros(self.n_sites, dtype=np.float64)
        prev_diff = 1.0
        n_max = int(round(T_max / self.dt))
        for n in range(1, n_max + 1):
            t_cur = (n - 1) * self.dt
            ramp = 0.5 * (1.0 - np.cos(np.pi * min(t_cur / t_ramp, 1.0)))
            pp, pc = self.step_sommerfeld(pp, pc, ramp * rho_e)
            t_flight = n * self.dt - t_delay
            if t_flight <= 0.1:
                continue
            x_m = x_target_at_emit + v_vec * t_flight
            d_now = float(np.linalg.norm(x_m - x_emit))
            target = -0.5 * self.G_eff / d_now
            val = float(self.eval_field(pc, x_m[None, :])[0])
            diff = val - target
            if diff <= 0.0:
                frac = prev_diff / max(prev_diff - diff, 1e-12)
                t_fl_arr = (n - 1 + frac) * self.dt - t_delay
                return float(t_fl_arr), x_target_at_emit + v_vec * t_fl_arr
            prev_diff = diff
        return float(T_max), x_target_at_emit + v_vec * T_max

    def audit_light_clock_and_mm(
        self,
        betas: tuple[float, ...] | list[float] = (0.00, 0.30, 0.50, 0.65),
        heaviside_aspects: dict[float, float] | None = None,
        L_arm: float = 4.8,
        sigma: float = 0.85,
        t_ramp: float = 1.2,
    ) -> list[dict[str, float]]:
        """Experiment 8B: live moving 3D light-clock dilation and Michelson-Morley null audit."""
        d_cal = np.array([3.5, 5.0, 6.5, 8.0], dtype=np.float64)
        t_cal = np.array(
            [
                self._measure_one_leg_static(
                    np.zeros(3, dtype=np.float64),
                    np.array([float(d), 0.0, 0.0], dtype=np.float64),
                    sigma=sigma,
                    t_ramp=t_ramp,
                )
                for d in d_cal
            ],
            dtype=np.float64,
        )
        slope, t_delay = np.polyfit(d_cal, t_cal, 1)
        c_pulse = float(1.0 / slope)
        t_delay = float(t_delay)

        rows: list[dict[str, float]] = []
        t0_clock: float | None = None
        for b in betas:
            bf = float(b)
            v_vec = np.array([bf * c_pulse, 0.0, 0.0], dtype=np.float64)
            g_est = 1.0 / float(np.sqrt(1.0 - bf * bf))

            # 1. Transverse light-clock arm
            x_p0 = np.array([-bf * L_arm * g_est, 0.0, 0.0], dtype=np.float64)
            t1_p, x_m1 = self._measure_moving_leg(
                x_p0, x_p0 + np.array([0.0, L_arm, 0.0], dtype=np.float64), v_vec, t_delay, sigma, t_ramp
            )
            t2_p, _ = self._measure_moving_leg(x_m1, x_p0 + v_vec * t1_p, v_vec, t_delay, sigma, t_ramp)
            t_perp = t1_p + t2_p
            if abs(bf) < 1e-12 or t0_clock is None:
                t0_clock = t_perp

            # 2. Uncontracted rigid longitudinal arm
            d_out_u = L_arm / (1.0 - bf)
            x_u0 = np.array([-0.5 * bf * d_out_u, 0.0, 0.0], dtype=np.float64)
            t1_u, x_mu = self._measure_moving_leg(
                x_u0, x_u0 + np.array([L_arm, 0.0, 0.0], dtype=np.float64), v_vec, t_delay, sigma, t_ramp
            )
            t2_u, _ = self._measure_moving_leg(x_mu, x_u0 + v_vec * t1_u, v_vec, t_delay, sigma, t_ramp)
            t_par_uncontr = t1_u + t2_u

            # 3. Dynamically Heaviside-contracted longitudinal arm (using measured 8A aspect ratio)
            asp_b = (
                float(heaviside_aspects[bf])
                if heaviside_aspects is not None and bf in heaviside_aspects
                else float(np.sqrt(1.0 - bf * bf))
            )
            l_c = L_arm * asp_b
            d_out_c = l_c / (1.0 - bf)
            x_c0 = np.array([-0.5 * bf * d_out_c, 0.0, 0.0], dtype=np.float64)
            t1_c, x_mc = self._measure_moving_leg(
                x_c0, x_c0 + np.array([l_c, 0.0, 0.0], dtype=np.float64), v_vec, t_delay, sigma, t_ramp
            )
            t2_c, _ = self._measure_moving_leg(x_mc, x_c0 + v_vec * t1_c, v_vec, t_delay, sigma, t_ramp)
            t_par_contr = t1_c + t2_c

            u_omega_exact = float(np.sqrt(1.0 - bf * bf))
            u_omega_meas = float(t0_clock / t_perp)
            u_omega_err_pct = (u_omega_meas / u_omega_exact - 1.0) * 100.0
            mm_shift_uncontr_pct = (t_par_uncontr / t_perp - 1.0) * 100.0
            mm_shift_contr_pct = (t_par_contr / t_perp - 1.0) * 100.0

            rows.append(
                {
                    "beta": bf,
                    "c_pulse": c_pulse,
                    "t_delay": t_delay,
                    "T_perp": float(t_perp),
                    "T_par_uncontr": float(t_par_uncontr),
                    "T_par_contr": float(t_par_contr),
                    "u_omega_exact": u_omega_exact,
                    "u_omega_meas": u_omega_meas,
                    "u_omega_err_pct": float(u_omega_err_pct),
                    "mm_shift_uncontr_pct": float(mm_shift_uncontr_pct),
                    "mm_shift_contr_pct": float(mm_shift_contr_pct),
                }
            )
        return rows

    def run_superpassband_mach(
        self,
        mach: float = 1.30,
        sigma_src: float = 1.0,
        x_start: float = -11.0,
        x_end: float = 5.5,
        return_slice: bool = False,
    ) -> dict[str, object]:
        """Experiment 8C: drive source above long-wavelength ``c_0`` to expose the 3D Cherenkov shock cone."""
        v_sup = float(mach) * self.c_0
        t_run = (x_end - x_start) / v_sup
        n_sup = int(round(t_run / self.dt))
        pp = np.zeros(self.n_sites, dtype=np.float64)
        pc = np.zeros(self.n_sites, dtype=np.float64)

        for n in range(1, n_sup + 1):
            t_cur = (n - 1) * self.dt
            ramp = 0.5 * (1.0 - np.cos(np.pi * min(t_cur / 1.0, 1.0)))
            xs = np.array([x_start + v_sup * t_cur, 0.0, 0.0], dtype=np.float64)
            pp, pc = self.step_sommerfeld(pp, pc, ramp * self.make_rho(xs, sigma=sigma_src))

        x_now = float(x_start + v_sup * (n_sup - 0.5) * self.dt)
        val_ahead = abs(float(self.eval_field(pc, np.array([[x_now + 3.0, 0.0, 0.0]]))[0]))
        val_behind = abs(float(self.eval_field(pc, np.array([[x_now - 3.0, 0.0, 0.0]]))[0]))
        front_back_ratio = float(val_ahead / max(val_behind, 1e-12))

        dxs = np.array([-3.5, -4.5, -5.5, -6.5], dtype=np.float64)
        y_scan = np.linspace(0.5, 10.5, 201)
        y_peaks = []
        for dx in dxs:
            pts_p = np.column_stack([np.full_like(y_scan, x_now + dx), y_scan, np.zeros_like(y_scan)])
            pts_m = np.column_stack([np.full_like(y_scan, x_now + dx), -y_scan, np.zeros_like(y_scan)])
            prof = 0.5 * (np.abs(self.eval_field(pc, pts_p)) + np.abs(self.eval_field(pc, pts_m)))
            y_peaks.append(float(y_scan[int(np.argmax(prof))]))
        y_peaks_arr = np.asarray(y_peaks, dtype=np.float64)

        slope_m, intercept_m = np.polyfit(np.abs(dxs), y_peaks_arr, 1)
        theta_mach_meas_deg = float(np.degrees(np.arctan(slope_m)))
        theta_mach_exact_deg = float(np.degrees(np.arcsin(1.0 / mach)))
        c_shock_eff = float(v_sup * np.sin(np.radians(theta_mach_meas_deg)))

        out: dict[str, object] = {
            "mach": float(mach),
            "c_0": self.c_0,
            "v_sup": float(v_sup),
            "val_ahead": float(val_ahead),
            "val_behind": float(val_behind),
            "front_back_ratio": front_back_ratio,
            "theta_mach_meas_deg": theta_mach_meas_deg,
            "theta_mach_exact_deg": theta_mach_exact_deg,
            "c_shock_eff": c_shock_eff,
            "x_now": x_now,
            "dxs": dxs,
            "y_peaks": y_peaks_arr,
            "slope_m": float(slope_m),
            "intercept_m": float(intercept_m),
        }
        if return_slice:
            m_sl = np.abs(self.pos[:, 2]) < 0.75
            out["slice_x"] = self.pos[m_sl, 0]
            out["slice_y"] = self.pos[m_sl, 1]
            out["slice_phi"] = pc[m_sl]
        return out
