r"""Phase 9 (Option A) engine: bare-metal DEC Maxwell + Born-Infeld electromagnetism."""

from __future__ import annotations

import numpy as np
from scipy.sparse import diags
from scipy.special import gamma as gamma_fn

from core.cochain_akn import AKNCochainComplex
from engines.quasicrystal_optics_doran import _shared_pcg_solve


class DECMaxwellBornInfeldEngine:
    r"""Bare-metal DEC electrodynamics and Born-Infeld nonlinear electrostatics on ``AKNCochainComplex``.

    Uses strictly parameter-free geometric Hodge stars ($\star_0, \star_1, \star_2$)
    and exact nilpotent coboundaries ($d_0, d_1, d_2$) with zero FFTs and zero
    periodic cubic grids.
    """

    def __init__(self, cx: AKNCochainComplex) -> None:
        self.cx: AKNCochainComplex = cx

    def audit_exact_maxwell_invariants(
        self,
        dt: float = 0.20,
        n_drive: int = 4,
        n_free: int = 30,
    ) -> dict[str, float]:
        """Exp 9B-1: verify CFL, gauge invariance, div B=0, Gauss law, symplectic H, and time reversal."""
        cx = self.cx
        rng = np.random.default_rng(9)

        # Deterministic 40-iteration power estimate of lambda_max(*_1^{-1} d_1^T *_2 d_1)
        x_p = rng.standard_normal(cx.N1)
        x_p /= np.linalg.norm(x_p)
        lam_max = 0.0
        for _ in range(40):
            y_p = cx.inv_star1 * cx.d1T.dot(cx.star2 * cx.d1.dot(x_p))
            lam_max = float(np.linalg.norm(y_p))
            x_p = y_p / lam_max

        cfl_limit = float(2.0 / np.sqrt(lam_max))
        assert dt < cfl_limit, f"Yee step dt={dt} violates CFL limit {cfl_limit:.4f}"

        # Exact gauge invariance: d1(A + d0 Lambda) == d1(A)
        a_rand = rng.standard_normal(cx.N1)
        lam_rand = rng.standard_normal(cx.N0)
        gauge_err = float(np.max(np.abs(cx.d1.dot(a_rand + cx.d0.dot(lam_rand)) - cx.d1.dot(a_rand))))

        j_z = np.exp(-0.5 * (cx.r_e ** 2) / (0.85 ** 2)) * cx.edge_vec[:, 2]
        e_co = np.zeros(cx.N1, dtype=np.float64)
        b_co = np.zeros(cx.N2, dtype=np.float64)
        rho_co = np.zeros(cx.N0, dtype=np.float64)

        max_div_b = 0.0
        max_gauss_err = 0.0

        # Driven phase (n_drive ticks)
        for _ in range(n_drive):
            b_co = b_co - dt * cx.d1.dot(e_co)
            e_co = e_co + dt * cx.inv_star1 * cx.d1T.dot(cx.star2 * b_co) - dt * j_z
            rho_co = rho_co - dt * cx.d0T.dot(cx.star1 * j_z)
            max_div_b = max(max_div_b, float(np.max(np.abs(cx.d2.dot(b_co)))))
            max_gauss_err = max(max_gauss_err, float(np.max(np.abs(cx.d0T.dot(cx.star1 * e_co) - rho_co))))

        e_save = e_co.copy()
        b_save = b_co.copy()

        # Free wave phase (n_free ticks) tracking exact staggered symplectic energy
        h_vals: list[float] = []
        for step in range(n_free):
            b_next = b_co - dt * cx.d1.dot(e_co)
            if step > 0:
                h_symp = 0.5 * float(np.dot(e_co, cx.star1 * e_co)) + 0.5 * float(
                    np.dot(b_co, cx.star2 * b_next)
                )
                h_vals.append(h_symp)
            b_co = b_next
            e_co = e_co + dt * cx.inv_star1 * cx.d1T.dot(cx.star2 * b_co)
            max_div_b = max(max_div_b, float(np.max(np.abs(cx.d2.dot(b_co)))))
            max_gauss_err = max(max_gauss_err, float(np.max(np.abs(cx.d0T.dot(cx.star1 * e_co) - rho_co))))

        h_arr = np.asarray(h_vals, dtype=np.float64)
        max_symplectic_dh = float(np.max(np.abs(h_arr - h_arr[0])) / h_arr[0])

        # Exact time reversal back to end of drive phase
        b_co = -b_co
        for _ in range(n_free):
            e_co = e_co + dt * cx.inv_star1 * cx.d1T.dot(cx.star2 * b_co)
            b_co = b_co - dt * cx.d1.dot(e_co)
        b_co = -b_co

        rev_err_e = float(np.max(np.abs(e_co - e_save)))
        rev_err_b = float(np.max(np.abs(b_co - b_save)))

        return {
            "dt": float(dt),
            "lam_max": lam_max,
            "cfl_limit": cfl_limit,
            "gauge_err": gauge_err,
            "max_divB": max_div_b,
            "max_gauss_err": max_gauss_err,
            "max_symplectic_dH": max_symplectic_dh,
            "rev_err_E": rev_err_e,
            "rev_err_B": rev_err_b,
        }

    def audit_hertzian_dipole_wave(
        self,
        omega: float = 0.90,
        dt: float = 0.20,
        n_steps: int = 65,
        r_obs: float = 6.0,
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """Exp 9B-2: measure Hertzian dipole c_phase, sin^2(theta) Poynting pattern, and polarization."""
        cx = self.cx
        sig_e = np.where(cx.r_e > 8.2, 0.08 * ((cx.r_e - 8.2) ** 2), 0.0)
        damp_num = (1.0 - 0.5 * dt * sig_e) / (1.0 + 0.5 * dt * sig_e)
        damp_dt = dt / (1.0 + 0.5 * dt * sig_e)
        j0 = np.exp(-0.5 * (cx.r_e ** 2) / (0.85 ** 2)) * cx.edge_vec[:, 2]

        e_re = np.zeros(cx.N1, dtype=np.float64)
        e_im = np.zeros(cx.N1, dtype=np.float64)
        b_re = np.zeros(cx.N2, dtype=np.float64)
        b_im = np.zeros(cx.N2, dtype=np.float64)

        for step in range(n_steps):
            t_e = (step + 0.5) * dt
            ramp = 0.5 * (1.0 - np.cos(np.pi * min(t_e / 2.5, 1.0)))
            b_re = b_re - dt * cx.d1.dot(e_re)
            b_im = b_im - dt * cx.d1.dot(e_im)
            e_re = damp_num * e_re + damp_dt * (
                cx.inv_star1 * cx.d1T.dot(cx.star2 * b_re) - ramp * np.cos(omega * t_e) * j0
            )
            e_im = damp_num * e_im + damp_dt * (
                cx.inv_star1 * cx.d1T.dot(cx.star2 * b_im) + ramp * np.sin(omega * t_e) * j0
            )

        # Time-center B onto final integer step matching E
        b_re_c = 0.5 * (b_re + (b_re - dt * cx.d1.dot(e_re)))
        b_im_c = 0.5 * (b_im + (b_im - dt * cx.d1.dot(e_im)))

        # Extract harmonic wave speed c_phase_em along equatorial ray x in [2.8, 7.2]
        xs = np.linspace(2.8, 7.2, 45)
        pts_x = np.column_stack([xs, np.zeros_like(xs), np.zeros_like(xs)])
        bx_re, bx_im = cx.reconstruct_vec_field(
            pts_x, b_re_c, b_im_c, cx.f_nrm, cx.tree_f, h_k=1.8, k_n=60, scale=1.0 / cx.A_f
        )
        phase_by = np.unwrap(np.angle(bx_re[:, 1] + 1j * bx_im[:, 1]))
        k_em, _ = np.polyfit(xs, phase_by, 1)
        c_phase_em = float(omega / abs(k_em))

        # 35 polar angles averaged over 4 azimuths on R_obs = 6.0
        thetas_deg = np.linspace(5.0, 175.0, 35)
        azs = np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False)
        s_rad_prof = np.zeros(len(thetas_deg), dtype=np.float64)
        pol_eq_list: list[float] = []
        tr_list: list[float] = []
        orth_list: list[float] = []
        align_list: list[float] = []

        for i, th_d in enumerate(thetas_deg):
            th = float(np.radians(th_d))
            pts_ring = np.array(
                [
                    [r_obs * np.sin(th) * np.cos(az), r_obs * np.sin(th) * np.sin(az), r_obs * np.cos(th)]
                    for az in azs
                ],
                dtype=np.float64,
            )
            r_hats = pts_ring / r_obs
            er, ei = cx.reconstruct_vec_field(
                pts_ring, e_re, e_im, cx.edge_vec, cx.tree_e, h_k=1.8, k_n=60, scale=1.0
            )
            br, bi = cx.reconstruct_vec_field(
                pts_ring, b_re_c, b_im_c, cx.f_nrm, cx.tree_f, h_k=1.8, k_n=60, scale=1.0 / cx.A_f
            )
            ec = er + 1j * ei
            bc = br + 1j * bi
            s_vec = 0.5 * np.real(np.cross(ec, np.conj(bc)))
            s_rad = np.sum(s_vec * r_hats, axis=1)
            s_rad_prof[i] = float(np.mean(s_rad))

            if 65.0 <= th_d <= 115.0:
                b_norm = np.maximum(np.linalg.norm(bc, axis=1), 1e-12)
                e_norm = np.maximum(np.linalg.norm(ec, axis=1), 1e-12)
                s_norm_v = np.maximum(np.linalg.norm(s_vec, axis=1), 1e-12)
                tr_list.extend((np.abs(np.sum(bc * r_hats, axis=1)) / b_norm).tolist())
                orth_list.extend((np.abs(np.sum(ec * np.conj(bc), axis=1)) / (e_norm * b_norm)).tolist())
                align_list.extend((s_rad / s_norm_v).tolist())
            if abs(th_d - 90.0) < 1e-6:
                e_norm = np.maximum(np.linalg.norm(ec, axis=1), 1e-12)
                pol_eq_list.extend((np.abs(ec[:, 2]) / e_norm).tolist())

        s_norm = s_rad_prof / float(np.max(s_rad_prof))
        sin2_ex = np.sin(np.radians(thetas_deg)) ** 2
        ss_res = float(np.sum((s_norm - sin2_ex) ** 2))
        ss_tot = float(np.sum((sin2_ex - np.mean(sin2_ex)) ** 2))
        r2_dipole = 1.0 - ss_res / max(ss_tot, 1e-30)
        pole_to_eq_ratio = float(s_norm[0] / s_norm[len(thetas_deg) // 2])

        metrics = {
            "omega": float(omega),
            "r_obs": float(r_obs),
            "c_phase_em": c_phase_em,
            "r2_dipole": float(r2_dipole),
            "pole_to_eq_ratio": pole_to_eq_ratio,
            "z_pol_purity": float(np.mean(pol_eq_list)),
            "b_transversality": float(np.mean(tr_list)),
            "eb_orthogonality": float(np.mean(orth_list)),
            "poynting_radial_align": float(np.mean(align_list)),
        }

        # Reconstruct E_z on xz meridian slice (|y| < 0.75) for clean wavefront visualization
        m_sl = np.abs(cx.edge_mid[:, 1]) < 0.75
        pts_sl = cx.edge_mid[m_sl]
        e_vec_sl = cx.reconstruct_vec_field(
            pts_sl, e_re, None, cx.edge_vec, cx.tree_e, h_k=1.8, k_n=60, scale=1.0
        )
        arrays = {
            "theta_deg": thetas_deg,
            "S_rad_qc_norm": s_norm,
            "sin2_theta_exact": sin2_ex,
            "slice_x": pts_sl[:, 0],
            "slice_z": pts_sl[:, 2],
            "slice_Ez": e_vec_sl[:, 2],
        }
        return metrics, arrays

    def audit_born_infeld_point_charge(
        self,
        q_list: tuple[float, ...] | list[float] = (1.0, 6.0, 15.0, 35.0, 80.0, 160.0, 260.0),
        E_max: float = 1.0,
    ) -> tuple[list[dict[str, float]], dict[str, float]]:
        """Exp 9C: linear DEC Coulomb check and nonlinear Born-Infeld q^(3/2) point-charge law."""
        cx = self.cx
        bdy_v = cx.r0 > (cx.R_phys - 1.0)
        int_v = np.ascontiguousarray(np.flatnonzero(~bdy_v), dtype=np.int32)
        assert int(int_v[0]) == 0, "Expected site 0 (origin) inside interior vertices"

        d0_int = cx.d0[:, int_v].tocsr()
        d0_int_t = d0_int.T.tocsr()
        n_int = len(int_v)
        int_arange = np.arange(n_int, dtype=np.int32)

        l_coul = (d0_int_t @ diags(cx.star1) @ d0_int).tocsr()
        inv_diag_c = 1.0 / np.maximum(l_coul.diagonal(), 1e-12)
        rhs_unit = np.zeros(cx.N0, dtype=np.float64)
        rhs_unit[0] = 1.0
        phi_lin, _, _ = _shared_pcg_solve(
            l_coul, inv_diag_c, int_v, cx.N0, rhs_unit, tol=1e-13, max_iter=1500
        )

        m_c = (~bdy_v) & (cx.r0 >= 2.2) & (cx.r0 <= 7.8)
        a_lin = np.column_stack([1.0 / cx.r0[m_c], np.ones(int(np.sum(m_c)), dtype=np.float64)])
        pref_c, c_off = np.linalg.lstsq(a_lin, phi_lin[m_c], rcond=None)[0]
        pred_c = pref_c / cx.r0[m_c] + c_off
        r2_coulomb = 1.0 - float(
            np.sum((phi_lin[m_c] - pred_c) ** 2)
            / np.sum((phi_lin[m_c] - np.mean(phi_lin[m_c])) ** 2)
        )
        pref_exact = float(1.0 / (4.0 * np.pi))
        pref_err_pct = float((pref_c / pref_exact - 1.0) * 100.0)

        # Born-Infeld damped Newton-PCG across charges q_list
        r_b_coul = cx.R_phys - 1.0
        bi_const = float(4.0 * np.pi * (gamma_fn(0.25) ** 2) / (6.0 * np.sqrt(np.pi)))
        rows: list[dict[str, float]] = []
        phi_prev: np.ndarray | None = None

        for q_raw in q_list:
            q_val = float(q_raw)
            rhs_q = np.zeros(n_int, dtype=np.float64)
            rhs_q[0] = q_val

            phi_i = np.zeros(n_int, dtype=np.float64) if phi_prev is None else phi_prev.copy()
            e_cur = -d0_int.dot(phi_i)
            m_e = float(np.max(np.abs(e_cur)))
            if m_e >= 0.95 * E_max:
                phi_i *= (0.90 * E_max) / m_e

            def _psi(p_i: np.ndarray) -> float:
                e_vec = -d0_int.dot(p_i)
                if float(np.max(np.abs(e_vec))) >= E_max:
                    return float(np.inf)
                x = (e_vec / E_max) ** 2
                rad = np.sqrt(1.0 - x)
                # Cancellation-free form: 1 - sqrt(1 - x) = x / (1 + sqrt(1 - x))
                return float(np.sum(cx.star1 * (E_max**2) * (x / (1.0 + rad))) - q_val * p_i[0])

            for _ in range(35):
                e_cur = -d0_int.dot(phi_i)
                x_cur = (e_cur / E_max) ** 2
                rad_cur = np.sqrt(1.0 - x_cur)
                d_bi = e_cur / rad_cur
                grad = -d0_int_t.dot(cx.star1 * d_bi) - rhs_q
                g_rel = float(np.max(np.abs(grad))) / q_val
                if g_rel < 1e-12:
                    break

                w_h = cx.star1 / (rad_cur ** 3)
                hess = (d0_int_t @ diags(w_h) @ d0_int).tocsr()
                inv_dh = 1.0 / np.maximum(hess.diagonal(), 1e-12)
                dp, _, _ = _shared_pcg_solve(
                    hess, inv_dh, int_arange, n_int, -grad, tol=1e-12, max_iter=1000
                )

                de = -d0_int.dot(dp)
                al_lim = 1.0
                pm = de > 1e-15
                if np.any(pm):
                    al_lim = min(al_lim, 0.95 * float(np.min((E_max - e_cur[pm]) / de[pm])))
                nm = de < -1e-15
                if np.any(nm):
                    al_lim = min(al_lim, 0.95 * float(np.min((-E_max - e_cur[nm]) / de[nm])))

                al = min(1.0, max(al_lim, 1e-6))
                psi0 = _psi(phi_i)
                slope_dir = float(np.dot(grad, dp))
                while al > 1e-10:
                    cand = phi_i + al * dp
                    if _psi(cand) <= psi0 + 1e-4 * al * slope_dir:
                        break
                    e_cand = -d0_int.dot(cand)
                    if float(np.max(np.abs(e_cand))) < E_max:
                        rad_c = np.sqrt(1.0 - (e_cand / E_max) ** 2)
                        g_cand = float(np.max(np.abs(-d0_int_t.dot(cx.star1 * (e_cand / rad_c)) - rhs_q))) / q_val
                        if g_cand < 0.5 * g_rel:
                            break
                    al *= 0.5
                phi_i += al * dp

            phi_prev = phi_i
            e_fin = -d0_int.dot(phi_i)
            x_fin = (e_fin / E_max) ** 2
            rad_fin = np.sqrt(1.0 - x_fin)
            gauss_res = float(np.max(np.abs(-d0_int_t.dot(cx.star1 * (e_fin / rad_fin)) - rhs_q))) / q_val
            # Cancellation-free form: 1/sqrt(1 - x) - 1 = x / (sqrt(1 - x) * (1 + sqrt(1 - x)))
            u_bi_box = float(np.sum(cx.star1 * (E_max**2) * (x_fin / (rad_fin * (1.0 + rad_fin)))))
            r0_bi = float(np.sqrt(q_val / (4.0 * np.pi * E_max)))
            u_bi_inf_corr = float(u_bi_box + (q_val**2) / (8.0 * np.pi * r_b_coul))
            u_bi_1934_exact = float(bi_const * (E_max**2) * (r0_bi**3))

            e_maxw = -cx.d0.dot(q_val * phi_lin)
            u_maxwell = 0.5 * float(np.sum(cx.star1 * (e_maxw**2)))

            rows.append(
                {
                    "q": q_val,
                    "r0_bi": r0_bi,
                    "max_E_over_Emax": float(np.max(np.abs(e_fin)) / E_max),
                    "U_bi_box": u_bi_box,
                    "U_bi_inf_corr": u_bi_inf_corr,
                    "U_bi_1934_exact": u_bi_1934_exact,
                    "U_maxwell": u_maxwell,
                    "gauss_res": gauss_res,
                }
            )

        # High-q self-energy exponent (q >= 35, r0 > 1.5 bonds)
        q_hi = np.array([r["q"] for r in rows if r["q"] >= 35.0], dtype=np.float64)
        u_hi_inf = np.array([r["U_bi_inf_corr"] for r in rows if r["q"] >= 35.0], dtype=np.float64)
        u_hi_box = np.array([r["U_bi_box"] for r in rows if r["q"] >= 35.0], dtype=np.float64)
        bi_power_exp_inf = float(np.polyfit(np.log(q_hi), np.log(u_hi_inf), 1)[0])
        bi_power_exp_box = float(np.polyfit(np.log(q_hi), np.log(u_hi_box), 1)[0])

        summary = {
            "r2_coulomb": float(r2_coulomb),
            "coulomb_prefactor": float(pref_c),
            "coulomb_pref_exact": pref_exact,
            "coulomb_pref_err_pct": pref_err_pct,
            "bi_power_exp_inf": bi_power_exp_inf,
            "bi_power_exp_box": bi_power_exp_box,
        }
        return rows, summary

    def audit_hodge1_swirl_crosscheck(
        self,
        r_orb: float = 4.2,
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """Exp 9D: solve coordinate-free Hodge-1 Laplacian for divergence-free swirl and polar LT dipole."""
        cx = self.cx
        m_face = np.where(
            cx.r_f <= 1.8,
            np.exp(-0.5 * (cx.r_f ** 2) / (0.85 ** 2)) * cx.f_nrm[:, 2] * cx.f_area,
            0.0,
        )
        j1_raw = cx.inv_star1 * cx.d1T.dot(cx.star2 * m_face)
        mu_z_raw = 0.5 * float(
            np.sum(
                cx.star1
                * j1_raw
                * (cx.edge_mid[:, 0] * cx.edge_vec[:, 1] - cx.edge_mid[:, 1] * cx.edge_vec[:, 0])
            )
        )
        j_1 = j1_raw / mu_z_raw
        div_j1_max = float(np.max(np.abs(cx.d0T.dot(cx.star1 * j_1))))

        int_e = np.ascontiguousarray(np.flatnonzero(cx.r_e <= (cx.R_phys - 1.0)), dtype=np.int32)
        s1_d0 = diags(cx.star1) @ cx.d0
        delta_1 = (s1_d0 @ diags(cx.inv_star0) @ s1_d0.T + cx.d1T @ diags(cx.star2) @ cx.d1).tocsr()
        delta_1_int = delta_1[int_e][:, int_e].tocsr()
        inv_d1_diag = 1.0 / np.maximum(delta_1_int.diagonal(), 1e-12)

        a_1, _, hodge1_iters = _shared_pcg_solve(
            delta_1_int, inv_d1_diag, int_e, cx.N1, cx.star1 * j_1, tol=1e-12, max_iter=1500
        )
        b_2 = cx.d1.dot(a_1)
        div_b2_max = float(np.max(np.abs(cx.d2.dot(b_2))))

        # Direct rhombic face-flux dipole correlation in r in [3.8, 4.6]
        m_fd = (cx.r_f >= 3.8) & (cx.r_f <= 4.6)
        rf_hat = cx.f_ctr[m_fd] / cx.r_f[m_fd, None]
        z_unit = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
        b_dip_f = (1.0 / (4.0 * np.pi * (cx.r_f[m_fd, None] ** 3))) * (3.0 * rf_hat[:, 2:3] * rf_hat - z_unit)
        flux_exact = np.sum(b_dip_f * cx.f_nrm[m_fd], axis=1) * cx.f_area[m_fd]
        flux_qc = b_2[m_fd]
        face_flux_slope, _ = np.polyfit(flux_exact, flux_qc, 1)
        face_flux_r2 = float(np.corrcoef(flux_exact, flux_qc)[0, 1] ** 2)

        # 180-point polar orbit (r_orb * cos u, 0, r_orb * sin u) in xz-plane
        u_orb = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
        pts_orb = np.column_stack([r_orb * np.cos(u_orb), np.zeros_like(u_orb), r_orb * np.sin(u_orb)])
        b_orb = cx.reconstruct_vec_field(
            pts_orb, b_2, None, cx.f_nrm, cx.tree_f, h_k=1.8, k_n=60, scale=1.0 / cx.A_f
        )
        assert isinstance(b_orb, np.ndarray)
        r_hat_o = pts_orb / r_orb
        b_ex_o = (1.0 / (4.0 * np.pi * (r_orb**3))) * (3.0 * r_hat_o[:, 2:3] * r_hat_o - z_unit)

        orbit_r2_bz = 1.0 - float(
            np.sum((b_orb[:, 2] - b_ex_o[:, 2]) ** 2) / np.sum((b_ex_o[:, 2] - np.mean(b_ex_o[:, 2])) ** 2)
        )
        orbit_r2_bx = 1.0 - float(
            np.sum((b_orb[:, 0] - b_ex_o[:, 0]) ** 2) / np.sum((b_ex_o[:, 0] - np.mean(b_ex_o[:, 0])) ** 2)
        )
        orbit_corr_r2_bz = float(np.corrcoef(b_orb[:, 2], b_ex_o[:, 2])[0, 1] ** 2)
        orbit_corr_r2_bx = float(np.corrcoef(b_orb[:, 0], b_ex_o[:, 0])[0, 1] ** 2)

        metrics = {
            "r_orb": float(r_orb),
            "div_j1_max": div_j1_max,
            "div_B2_max": div_b2_max,
            "hodge1_pcg_iters": float(hodge1_iters),
            "face_flux_r2": face_flux_r2,
            "face_flux_slope": float(face_flux_slope),
            "orbit_r2_bz": float(orbit_r2_bz),
            "orbit_r2_bx": float(orbit_r2_bx),
            "orbit_corr_r2_bz": orbit_corr_r2_bz,
            "orbit_corr_r2_bx": orbit_corr_r2_bx,
            "Bz_pole_90deg": float(b_orb[45, 2]),
            "Bz_eq_0deg": float(b_orb[0, 2]),
        }
        profile = {
            "u_deg": np.degrees(u_orb),
            "Bz_qc": b_orb[:, 2],
            "Bx_qc": b_orb[:, 0],
            "Bz_exact": b_ex_o[:, 2],
            "Bx_exact": b_ex_o[:, 0],
        }
        return metrics, profile
