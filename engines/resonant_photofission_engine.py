r"""Live Autonomous Resonant Photofission Engine on Periodic AKN 3/2 3-Torus.

Strict isolation & scope notes:
- Imports ``PeriodicAKNEhrenfestEngine`` and ``PeriodicAKNRadiativeEhrenfestEngine``
  strictly read-only without modifying any tracked repo file or any existing lab module.
- Zero FFT libraries or FFT routines anywhere (AST-audited by the benchmark runner).
- Implements:
  1. Exact torus harmonic 1-forms ``h_alpha = dr_e . e_alpha`` (exact zero curl, exact
     zero divergence, exact M1 norm ``L_box^(3/2)``).
  2. True 3D zero-torque BFGS-relaxed bound dimer equilibrium (``alpha_C = 0``) with
     orthonormal bond axis ``e_par`` and orthogonal polarization axis ``e_perp``.
  3. Zero-DC external laser pulse ``a_ext(t)`` entering strictly gauge-covariantly via
     Peierls U(1) link variables ``A_tot = A_ind + a_ext(t) h_pol``.
  4. Exact Hodge-projected free propagating plane-wave initializer ``(E_pw(0), B_pw(0))``
     for strictly undriven (``E_ext == 0``) scattering audits.
  5. Phase-shifted (``H_M - E_1s M``) Crank-Nicolson + Strang-Verlet Ehrenfest integrator
     supporting both fast prescribed-field sweeps (``backaction=False``) and full live
     self-consistent Maxwell back-action (``backaction=True``) with exact midpoint Noether
     work-recoil ledger, Gauss law, and ``d2 B = 0`` tracking.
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
from scipy.optimize import minimize
from scipy.sparse import bmat, block_diag, csc_matrix, diags
from scipy.sparse.linalg import LinearOperator, gmres, splu

_REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "engines").is_dir() and (p / "core").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.akn_peierls_ehrenfest_core import (  # noqa: E402
    PeriodicAKNEhrenfestEngine,
    PeriodicAKNRadiativeEhrenfestEngine,
    _extract_s_frame_1s_pair,
)


def a_ext_pulse(t: float, E0: float, wL: float, Tp: float) -> float:
    """Evaluate zero-DC sin^2-envelope external vector potential ``a_ext(t)``."""
    if t <= 0.0 or t >= Tp or E0 == 0.0:
        return 0.0
    s = math.sin(math.pi * t / Tp)
    return -(E0 / wL) * (s * s) * math.cos(wL * t)


def E_ext_pulse(t: float, E0: float, wL: float, Tp: float) -> float:
    """Evaluate exact analytic electric field ``E_ext(t) = -da_ext/dt``."""
    if t <= 0.0 or t >= Tp or E0 == 0.0:
        return 0.0
    arg_e = math.pi * t / Tp
    s = math.sin(arg_e)
    return (
        (E0 / wL) * (math.pi / Tp) * math.sin(2.0 * arg_e) * math.cos(wL * t)
        - E0 * (s * s) * math.sin(wL * t)
    )


def pulse_dc_and_fluence(E0: float, wL: float, Tp: float, n_seg: int = 8, n_gl: int = 64) -> tuple[float, float]:
    """Compute exact DC integral ``int_0^{Tp} E_ext dt`` and fluence ``int_0^{Tp} E_ext^2 dt``."""
    if E0 == 0.0:
        return 0.0, 0.0
    xi, wi = np.polynomial.legendre.leggauss(n_gl)
    edges = np.linspace(0.0, float(Tp), n_seg + 1)
    dc_tot = 0.0
    fl_tot = 0.0
    for k in range(n_seg):
        lo, hi = float(edges[k]), float(edges[k + 1])
        ts = 0.5 * (hi - lo) * xi + 0.5 * (hi + lo)
        ws = 0.5 * (hi - lo) * wi
        arg_e = math.pi * ts / Tp
        s = np.sin(arg_e)
        ef = (
            (E0 / wL) * (math.pi / Tp) * np.sin(2.0 * arg_e) * np.cos(wL * ts)
            - E0 * (s * s) * np.sin(wL * ts)
        )
        dc_tot += float(np.dot(ws, ef))
        fl_tot += float(np.dot(ws, ef * ef))
    return dc_tot, fl_tot



class PeriodicAKNPhotofissionEngine:
    r"""Autonomous resonant photofission engine on the periodic ``AKN 3/2`` 3-torus."""

    def __init__(self, n_poles: int = 14, calib: dict[str, Any] | None = None) -> None:
        t0 = time.perf_counter()
        self.rad: PeriodicAKNRadiativeEhrenfestEngine = PeriodicAKNRadiativeEhrenfestEngine(
            n_poles=int(n_poles)
        )
        self.base: PeriodicAKNEhrenfestEngine = self.rad.base
        b = self.base
        akn = b.akn
        self.N0, self.N1, self.N2, self.N3 = b.N0, b.N1, b.N2, b.N3
        self.N_tot: int = b.N_tot
        self.L_box: float = b.L_box

        # Exact torus harmonic 1-forms h_alpha = dr_e . e_alpha
        self.dr_e: np.ndarray = np.ascontiguousarray(akn.b_par[:, akn.edges_ax].T, dtype=np.float64)
        self.h_forms: tuple[np.ndarray, np.ndarray, np.ndarray] = (
            self.dr_e[:, 0].copy(),
            self.dr_e[:, 1].copy(),
            self.dr_e[:, 2].copy(),
        )
        self._d0T = b.d0.T.tocsr()
        self._d1T = b.d1.T.tocsr()

        # Verify exact cohomology invariants of h_x, h_y, h_z
        self.harmonic_stats: dict[str, dict[str, float]] = {}
        target_norm = self.L_box ** 1.5
        for ax, name in enumerate(("x", "y", "z")):
            h = self.h_forms[ax]
            curl_err = float(np.max(np.abs(b.d1 @ h)))
            div_err = float(np.max(np.abs(self._d0T @ (b.M1_flat @ h))))
            nrm = math.sqrt(float(h @ (b.M1_flat @ h)))
            nrm_err = abs(nrm - target_norm)
            assert curl_err < 1e-14, f"h_{name} curl error {curl_err:.3e}"
            assert div_err < 1e-13, f"h_{name} divergence error {div_err:.3e}"
            assert nrm_err < 1e-12, f"h_{name} M1 norm error {nrm_err:.3e}"
            self.harmonic_stats[name] = {
                "curl_err": curl_err,
                "div_err": div_err,
                "norm_m1": nrm,
                "norm_err": nrm_err,
            }

        # Pinned scalar Hodge Laplacian for exact divergence-free plane-wave projection
        l0_mat = (self._d0T @ b.M1_flat @ b.d0).tolil()
        l0_mat[0, :] = 0.0
        l0_mat[:, 0] = 0.0
        l0_mat[0, 0] = 1.0
        self._lu_L0 = splu(l0_mat.tocsc(), permc_spec="COLAMD")

        # Cached zero blocks and diagonals for fast CSR Crank-Nicolson assembly
        self._Z02 = csc_matrix((self.N0, self.N2), dtype=np.complex128)
        self._Z03 = csc_matrix((self.N0, self.N3), dtype=np.complex128)
        self._Z13 = csc_matrix((self.N1, self.N3), dtype=np.complex128)
        self._Z20 = csc_matrix((self.N2, self.N0), dtype=np.complex128)
        self._Z30 = csc_matrix((self.N3, self.N0), dtype=np.complex128)
        self._Z31 = csc_matrix((self.N3, self.N1), dtype=np.complex128)
        self._s0_diag = diags(b.s0_flat, format="csr")
        self._s3_diag = diags(b.s3, format="csr")
        self._zeros_A = np.zeros(self.N1, dtype=np.float64)

        self.calib: dict[str, Any] = self.calibrate_dimer_and_dipole() if calib is None else calib
        self.build_s: float = float(time.perf_counter() - t0)

    def harmonic_form(self, pol_vec: tuple[float, float, float] | np.ndarray) -> np.ndarray:
        """Return exact torus harmonic 1-form along unit polarization vector ``pol_vec``."""
        pv = np.asarray(pol_vec, dtype=np.float64)
        pv = pv / float(np.linalg.norm(pv))
        return pv[0] * self.h_forms[0] + pv[1] * self.h_forms[1] + pv[2] * self.h_forms[2]

    def _resolve_pol_form(self, pol_mode: str) -> tuple[np.ndarray, int]:
        cal = self.calib
        mode = pol_mode.lower()
        if mode == "par":
            return cal["h_par"], 0
        if mode == "perp":
            return cal["h_perp"], 1
        if mode == "x":
            return self.h_forms[0], 0
        if mode == "y":
            return self.h_forms[1], 1
        if mode == "z":
            return self.h_forms[2], 2
        raise ValueError(f"Unknown pol_mode: {pol_mode!r}")

    def _hodge_project_div_free(self, e_in: np.ndarray) -> np.ndarray:
        rhs = self._d0T @ (self.base.M1_flat @ e_in)
        rhs[0] = 0.0
        phi = self._lu_L0.solve(rhs)
        return e_in - self.base.d0 @ phi

    def build_free_propagating_wave(
        self,
        target_E_em: float = 2.0,
        pol_vec: tuple[float, float, float] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Construct Hodge-projected divergence-free traveling plane wave ``(E_pw(0), B_pw(0))``."""
        b = self.base
        L = self.L_box
        kz = 2.0 * math.pi / L
        edge_z = b.pos_all[self.N0 : self.N0 + self.N1, 2]
        h_pol = self.h_forms[0] if pol_vec is None else self.harmonic_form(pol_vec)
        e_cos = self._hodge_project_div_free(np.cos(kz * edge_z) * h_pol)
        e_sin = self._hodge_project_div_free(np.sin(kz * edge_z) * h_pol)

        div_cos = float(np.max(np.abs(self._d0T @ (b.M1_flat @ e_cos))))
        div_sin = float(np.max(np.abs(self._d0T @ (b.M1_flat @ e_sin))))
        assert div_cos < 1e-14 and div_sin < 1e-14, f"PW div error: {div_cos:.2e}, {div_sin:.2e}"

        b_cos = b.d1 @ e_cos
        b_sin = b.d1 @ e_sin
        w_pw = math.sqrt(
            float(b_cos @ (b.M2_flat @ b_cos)) / float(e_cos @ (b.M1_flat @ e_cos))
        )
        b_unit = -(1.0 / w_pw) * b_sin
        e_em_unit = 0.5 * (
            float(e_cos @ (b.M1_flat @ e_cos)) + float(b_unit @ (b.M2_flat @ b_unit))
        )
        amp = math.sqrt(float(target_E_em) / e_em_unit)
        e_pw = amp * e_cos
        b_pw = amp * b_unit
        div_b = float(np.max(np.abs(b.d2 @ b_pw)))
        e_em = 0.5 * (float(e_pw @ (b.M1_flat @ e_pw)) + float(b_pw @ (b.M2_flat @ b_pw)))
        b_scale = max(float(np.max(np.abs(b_pw))), 1.0)
        assert div_b < 1e-15 and (div_b / b_scale) < 1e-15, f"PW div_B error: {div_b:.2e}"
        assert abs(e_em - float(target_E_em)) < 1e-12
        return {
            "E_pw": e_pw,
            "B_pw": b_pw,
            "kz": kz,
            "w_pw": w_pw,
            "E_em_0": e_em,
            "energy_density_0": e_em / (L ** 3),
            "div_E_cos": div_cos,
            "div_E_sin": div_sin,
            "div_B": div_b,
        }

    def calibrate_dimer_and_dipole(self) -> dict[str, Any]:
        """Relax bound 1-fermion dimer (``alpha_C=0``) in 3D to zero torque and extract dipole."""
        b = self.base
        r = self.rad
        L = self.L_box

        c_init = np.array(
            [
                [3.9467059, 2.7501684, 4.2021360],
                [3.2601234, 4.4566609, 3.0046933],
            ],
            dtype=np.float64,
        )

        def _fg(x: np.ndarray) -> tuple[float, np.ndarray]:
            c2 = x.reshape(2, 3)
            mc, dm = b.mass_and_grad(c2)
            ev, vec, _ = b.solve_positive_modes(mc, sigma=1.05, k_eig=8, tol=1e-11)
            ev1, v1, _ = b.select_1s_modes(ev, vec, 1)
            f_hf = b.hf_force(c2, v1, dm_dc=dm)
            vc, fc = b.core_potential_and_force(c2, alpha_c=0.0)
            return float(ev1[0]) + vc, -(f_hf + fc).ravel()

        res = minimize(
            _fg,
            c_init.ravel(),
            method="BFGS",
            jac=True,
            options={"gtol": 2e-4, "maxiter": 15},
        )
        c_eq = res.x.reshape(2, 3)
        grad_norm = float(np.linalg.norm(res.jac))
        r_vec = c_eq[1] - c_eq[0]
        d_eq = float(np.linalg.norm(r_vec))
        e_par = r_vec / d_eq
        ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        e_perp = ex - float(np.dot(ex, e_par)) * e_par
        e_perp /= float(np.linalg.norm(e_perp))

        h_par = self.harmonic_form(e_par)
        h_perp = self.harmonic_form(e_perp)

        mc_eq, _ = b.mass_and_grad(c_eq)
        ev2, v2 = _extract_s_frame_1s_pair(b, mc_eq, sigma=1.08)
        E_1s = float(ev2[0])
        E_1ss = float(ev2[1])
        w0 = E_1ss - E_1s

        pt_1s = r.to_tilde_zero(v2[:, 0], mc_eq)
        pt_1ss = r.to_tilde_zero(v2[:, 1], mc_eq)

        # Symmetric position-gauge dipole projected along bond axis e_par
        ctr = 0.5 * (c_eq[0] + c_eq[1])
        dr_par = b.min_image_vec(b.pos_all - ctr) @ e_par
        p0_s, p1_s = v2[:, 0], v2[:, 1]
        d01_sym = abs(
            0.5
            * float(
                p0_s @ (dr_par * (b.M_flat @ p1_s)) + (dr_par * p0_s) @ (b.M_flat @ p1_s)
            )
        )

        # Exact velocity-gauge Peierls dipoles along e_par and e_perp
        eps = 1e-6
        ops_pp = r.build_ops(eps * h_par, 1.0, mc_eq)
        ops_pm = r.build_ops(-eps * h_par, 1.0, mc_eq)
        vp_pt1 = (
            r._apply_S(ops_pp, r._apply_HM(ops_pp, r._apply_S(ops_pp, pt_1ss)))
            - r._apply_S(ops_pm, r._apply_HM(ops_pm, r._apply_S(ops_pm, pt_1ss)))
        ) / (2.0 * eps)
        v01_par = float(abs(np.vdot(pt_1s, vp_pt1)))
        d01_vel = v01_par / w0

        ops_qp = r.build_ops(eps * h_perp, 1.0, mc_eq)
        ops_qm = r.build_ops(-eps * h_perp, 1.0, mc_eq)
        vq_pt1 = (
            r._apply_S(ops_qp, r._apply_HM(ops_qp, r._apply_S(ops_qp, pt_1ss)))
            - r._apply_S(ops_qm, r._apply_HM(ops_qm, r._apply_S(ops_qm, pt_1ss)))
        ) / (2.0 * eps)
        v01_perp = float(abs(np.vdot(pt_1s, vq_pt1)))

        return {
            "d_eq": d_eq,
            "grad_norm": grad_norm,
            "c_eq": c_eq,
            "e_par": e_par,
            "e_perp": e_perp,
            "h_par": h_par,
            "h_perp": h_perp,
            "mc_eq": mc_eq,
            "E_1s": E_1s,
            "E_1ss": E_1ss,
            "w0": w0,
            "v_1s_s": v2[:, 0].copy(),
            "v_1ss_s": v2[:, 1].copy(),
            "pt_1s": pt_1s,
            "pt_1ss": pt_1ss,
            "d01_sym": d01_sym,
            "v01_par": v01_par,
            "d01_vel": d01_vel,
            "v01_perp": v01_perp,
            "L_box": L,
        }

    def E0_pi(self, Tp: float, q_drive: float = 1.0) -> float:
        """Return exact RWA pi-pulse field amplitude ``2 pi / (q_drive * d01_vel * Tp)``."""
        return 2.0 * math.pi / (float(q_drive) * float(self.calib["d01_vel"]) * float(Tp))

    def _cn_step_shifted(
        self,
        ops_m: tuple,
        psi_n: np.ndarray,
        dt: float,
        E_ref: float,
        rtol: float = 1e-12,
    ) -> np.ndarray:
        """Advance one phase-shifted Crank-Nicolson step ``(H_M - E_ref M)`` with CSR Jacobi GMRES."""
        b = self.base
        r = self.rad
        d0_a, d1_a, d2_a, m1_a, m2_a, m1m_a, m2m_a, _, _, m0_d, m3_d, _, _, iz = ops_m
        if iz:
            def _mv(x: np.ndarray) -> np.ndarray:
                mx = r._apply_M(ops_m, x)
                hx = r._apply_HM(ops_m, x) - E_ref * mx
                return mx + 0.5j * dt * hx

            mx_n = r._apply_M(ops_m, psi_n)
            rhs = mx_n - 0.5j * dt * (r._apply_HM(ops_m, psi_n) - E_ref * mx_n)
            op = LinearOperator((self.N_tot, self.N_tot), matvec=_mv, dtype=np.complex128)
            sol, info = gmres(op, rhs, x0=psi_n, M=b.M_pre, rtol=rtol, atol=0.0, restart=30)
            assert info == 0, f"GMRES (iz=True) failed: info={info}"
            return sol

        m_a = block_diag([self._s0_diag, m1_a, m2_a, self._s3_diag], format="csr")
        hm_a = bmat(
            [
                [diags(m0_d), -1j * (d0_a.conj().T @ m1_a), self._Z02, self._Z03],
                [1j * (m1_a @ d0_a), -m1m_a, -1j * (d1_a.conj().T @ m2_a), self._Z13],
                [self._Z20, 1j * (m2_a @ d1_a), m2m_a, -1j * (d2_a.conj().T @ self._s3_diag)],
                [self._Z30, self._Z31, 1j * (self._s3_diag @ d2_a), diags(-m3_d)],
            ],
            format="csr",
        )
        hm_sh = hm_a - E_ref * m_a
        a_cn = m_a + 0.5j * dt * hm_sh
        rhs = (m_a - 0.5j * dt * hm_sh) @ psi_n
        inv_d = 1.0 / a_cn.diagonal()
        m_jac = LinearOperator(a_cn.shape, matvec=lambda x, d=inv_d: d * x, dtype=np.complex128)
        sol, info = gmres(a_cn, rhs, x0=psi_n, M=m_jac, rtol=rtol, atol=0.0, restart=30)
        assert info == 0, f"GMRES (CSR Jacobi) failed: info={info}"
        return sol

    def _instantaneous_pops_tilde(self, mc: np.ndarray, pt: np.ndarray) -> tuple[float, float, float, float]:
        """Return ``(P_1s, P_1s_star, E_1s_inst, E_1s_star_inst)`` for tilde state ``pt``."""
        ev2, v2 = _extract_s_frame_1s_pair(self.base, mc, sigma=1.08)
        pt0 = self.rad.to_tilde_zero(v2[:, 0], mc)
        pt1 = self.rad.to_tilde_zero(v2[:, 1], mc)
        return (
            float(abs(np.vdot(pt0, pt)) ** 2),
            float(abs(np.vdot(pt1, pt)) ** 2),
            float(ev2[0]),
            float(ev2[1]),
        )

    def _instantaneous_pops_s_frame(self, mc: np.ndarray, psi_s: np.ndarray) -> tuple[float, float, float, float]:
        """Return ``(P_1s, P_1s_star, E_1s_inst, E_1s_star_inst)`` for S-frame state ``psi_s``."""
        ev2, v2 = _extract_s_frame_1s_pair(self.base, mc, sigma=1.08)
        m_psi = self.base.M_flat @ psi_s
        return (
            float(abs(np.vdot(v2[:, 0], m_psi)) ** 2),
            float(abs(np.vdot(v2[:, 1], m_psi)) ** 2),
            float(ev2[0]),
            float(ev2[1]),
        )

    def run_startup_audits(self, Tp_audit: float = 54.0) -> dict[str, float]:
        """Execute all mandatory startup invariants before Exp P1-P4."""
        b = self.base
        r = self.rad
        cal = self.calib
        w0 = float(cal["w0"])

        # 1. Harmonic 1-form worst residuals
        max_curl = max(s["curl_err"] for s in self.harmonic_stats.values())
        max_div = max(s["div_err"] for s in self.harmonic_stats.values())
        max_norm_err = max(s["norm_err"] for s in self.harmonic_stats.values())

        # 2. Zero-DC pulse integral & endpoint vector potential
        E0_t = self.E0_pi(Tp_audit, q_drive=1.0)
        dc_int, fl_t = pulse_dc_and_fluence(E0_t, w0, Tp_audit)
        a_end = abs(a_ext_pulse(Tp_audit, E0_t, w0, Tp_audit))
        assert abs(dc_int) < 1e-14, f"Zero-DC integral violated: {dc_int:.3e}"
        assert a_end < 1e-15, f"a_ext(Tp) non-zero: {a_end:.3e}"

        # 3. Gauge covariance, Noether continuity, and HF(A_ext != 0) FD check on relaxed c_eq
        rng = np.random.default_rng(19)
        c2 = cal["c_eq"].copy()
        mc2, dm2 = b.mass_and_grad(c2)
        a_ext_vec = 0.22 * cal["h_par"]
        chi = 0.45 * rng.standard_normal(self.N0)
        pt_t = rng.standard_normal(self.N_tot) + 1j * rng.standard_normal(self.N_tot)
        pt_t /= float(np.linalg.norm(pt_t))
        q_t = 1.0
        lam = np.exp(1j * q_t * chi[r.base_all])
        ops1 = r.build_ops(a_ext_vec, q_t, mc2)
        ops2 = r.build_ops(a_ext_vec + b.d0 @ chi, q_t, mc2)
        out1 = r._apply_S(ops1, r._apply_HM(ops1, r._apply_S(ops1, pt_t)))
        out2 = r._apply_S(ops2, r._apply_HM(ops2, r._apply_S(ops2, lam * pt_t)))
        gauge_cov_err = float(np.linalg.norm(np.conj(lam) * out2 - out1) / np.linalg.norm(out1))

        jd1 = r.exact_noether_current(ops1, a_ext_vec, q_t, pt_t)
        drho = np.zeros(self.N0, dtype=np.float64)
        np.add.at(drho, r.base_all, 2.0 * q_t * np.imag(np.conj(pt_t) * out1))
        cont_err = float(np.max(np.abs(drho - self._d0T @ jd1)))

        psi1 = r._apply_S(ops1, pt_t)
        f_ana = -np.einsum("c,ckd->kd", r.chirality_A(ops1, psi1), dm2)
        f_fd = np.zeros(3, dtype=np.float64)
        eps = 1e-6
        for ax in range(3):
            cp = c2.copy()
            cm = c2.copy()
            cp[0, ax] += eps
            cm[0, ax] -= eps
            op_p = r.build_ops(a_ext_vec, q_t, b.mass_and_grad(cp)[0])
            op_m = r.build_ops(a_ext_vec, q_t, b.mass_and_grad(cm)[0])
            ep = float(np.real(np.vdot(psi1, r._apply_HM(op_p, psi1))))
            em = float(np.real(np.vdot(psi1, r._apply_HM(op_m, psi1))))
            f_fd[ax] = -(ep - em) / (2.0 * eps)
        hf_A_fd_err = float(np.linalg.norm(f_ana[0] - f_fd) / np.linalg.norm(f_fd))
        assert gauge_cov_err < 1e-14
        assert cont_err < 1e-13
        assert hf_A_fd_err < 1e-6, f"HF(A!=0) FD err: {hf_A_fd_err:.3e}"

        # 4. Hodge-projected free plane wave check (target_E_em = 2.0)
        pw = self.build_free_propagating_wave(target_E_em=2.0)
        assert 0.85 <= pw["w_pw"] <= 0.94, f"Unexpected w_pw={pw['w_pw']:.4f}"

        # 5. Weak-field fixed-core 20-step Rabi verification vs exact 2-level integration
        area_r = 0.25 * math.pi
        Tp_r = Tp_audit
        E0_r = (area_r / math.pi) * self.E0_pi(Tp_r, q_drive=1.0)
        dt_r = 0.20
        n_r = 20
        c2l = np.array([1.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128)
        pt_r = cal["pt_1s"].copy()
        for st in range(n_r):
            tm = (st + 0.5) * dt_r
            am = a_ext_pulse(tm, E0_r, w0, Tp_r)
            ops_r = r.build_ops(am * cal["h_par"], 1.0, cal["mc_eq"])
            psi_n = r._apply_S(ops_r, pt_r)
            psi_np1 = self._cn_step_shifted(ops_r, psi_n, dt_r, float(cal["E_1s"]), rtol=1e-13)
            pt_r = r._apply_M_sqrt(ops_r, psi_np1)
            h2l = np.array(
                [[0.0, -am * float(cal["v01_par"])], [-am * float(cal["v01_par"]), w0]],
                dtype=np.complex128,
            )
            c2l = np.linalg.solve(
                np.eye(2) + 0.5j * dt_r * h2l,
                (np.eye(2) - 0.5j * dt_r * h2l) @ c2l,
            )
        p_akn_20 = float(abs(np.vdot(cal["pt_1ss"], pt_r)) ** 2)
        p_2l_20 = float(abs(c2l[1]) ** 2)
        rabi_20_rel_err = abs(p_akn_20 - p_2l_20) / max(p_2l_20, 1e-12)
        assert rabi_20_rel_err < 0.08, f"20-step Rabi mismatch: AKN={p_akn_20:.6f}, 2L={p_2l_20:.6f}"

        # 6. Silent zero-field relaxed dimer control (E0 = 0, t in [0, 20], M_core = 12.0)
        sil = self.run_photofission(
            label="startup_silent",
            E0=0.0,
            wL=w0,
            Tp=20.0,
            T_end=20.0,
            dt=0.16,
            M_core=12.0,
            pol_mode="par",
            backaction=False,
            record_every=10,
            pop_every=0,
        )
        sil_d_dev = float(max(abs(row["d_unw"] - float(cal["d_eq"])) for row in sil["rows"]))
        sil_tkin_max = float(sil["T_kin_max"])
        sil_rel_dE = float(sil["max_dE_ledger"] / max(abs(sil["E_ledger_0"]), 1e-12))
        assert sil_d_dev < 0.005, f"Silent dimer drifted: {sil_d_dev:.4e}"
        assert sil_tkin_max < 1e-5, f"Silent dimer spurious KE: {sil_tkin_max:.4e}"
        assert sil_rel_dE < 1e-6, f"Silent dimer energy drift: {sil_rel_dE:.4e}"

        return {
            "harmonic_max_curl": max_curl,
            "harmonic_max_div": max_div,
            "harmonic_max_norm_err": max_norm_err,
            "pulse_dc_integral": abs(dc_int),
            "pulse_a_end": a_end,
            "pulse_fluence_pi": fl_t,
            "gauge_cov_err": gauge_cov_err,
            "continuity_err": cont_err,
            "hf_A_fd_err": hf_A_fd_err,
            "pw_div_E": max(pw["div_E_cos"], pw["div_E_sin"]),
            "pw_div_B": pw["div_B"],
            "pw_w_pw": pw["w_pw"],
            "rabi_20_P_akn": p_akn_20,
            "rabi_20_P_2l": p_2l_20,
            "rabi_20_rel_err": rabi_20_rel_err,
            "silent_d_dev": sil_d_dev,
            "silent_Tkin_max": sil_tkin_max,
            "silent_rel_dE": sil_rel_dE,
        }

    def run_photofission(
        self,
        label: str,
        E0: float,
        wL: float,
        Tp: float,
        T_end: float,
        dt: float = 0.18,
        dt_post: float | None = None,
        M_core: float = 12.0,
        pol_mode: str = "par",
        q_drive: float = 1.0,
        backaction: bool = False,
        free_pw_energy: float = 0.0,
        record_every: int = 4,
        pop_every: int = 0,
        gmres_rtol: float = 1e-12,
    ) -> dict[str, Any]:
        """Run one autonomous photofission (or free plane-wave) Ehrenfest trajectory."""
        t0 = time.perf_counter()
        b = self.base
        r = self.rad
        cal = self.calib
        E_ref = float(cal["E_1s"])
        qf = float(q_drive)
        dt_f = float(dt)
        h_pol, pol_idx = self._resolve_pol_form(pol_mode)
        use_two_phase = (
            (Tp > 0.0)
            and (not backaction)
            and (dt_post is not None)
            and (T_end > Tp)
        )
        if use_two_phase:
            n_pulse = int(round(Tp / dt_f))
            step_Tp = n_pulse
            dt2 = float(dt_post)
            n_post = int(round((T_end - Tp) / dt2))
            n_steps = n_pulse + n_post
        else:
            n_pulse = int(round(Tp / dt_f)) if Tp > 0.0 else 0
            step_Tp = n_pulse
            dt2 = dt_f
            n_steps = int(round(T_end / dt_f))
        use_free_pw = free_pw_energy > 0.0

        c = cal["c_eq"].copy()
        v = np.zeros_like(c)
        pt = cal["pt_1s"].copy()

        a_ind = np.zeros(self.N1, dtype=np.float64)
        e_ind = np.zeros(self.N1, dtype=np.float64)
        b_ind = np.zeros(self.N2, dtype=np.float64)
        pw_info: dict[str, Any] | None = None
        if use_free_pw:
            assert backaction, "Free plane wave requires backaction=True"
            pw_info = self.build_free_propagating_wave(target_E_em=free_pw_energy)
            e_ind = pw_info["E_pw"].copy()
            b_ind = pw_info["B_pw"].copy()
            E0 = 0.0
            Tp = 0.0

        rho0 = np.zeros(self.N0, dtype=np.float64)
        np.add.at(rho0, r.base_all, qf * (np.abs(pt) ** 2))

        _, fluence = pulse_dc_and_fluence(E0, wL, Tp) if E0 != 0.0 else (0.0, 0.0)
        mc, dm = b.mass_and_grad(c)
        ops = r.build_ops(a_ind, qf, mc)
        psi = r._apply_S(ops, pt)
        f_hf = -np.einsum("c,ckd->kd", r.chirality_A(ops, psi), dm)
        f_hf -= f_hf.mean(axis=0, keepdims=True)
        v_core, f_core = b.core_potential_and_force(c, alpha_c=0.0)
        f_cur = f_hf + f_core
        e_kd = float(np.real(np.vdot(psi, r._apply_HM(ops, psi))))
        e_em0 = (
            0.5 * (float(e_ind @ (b.M1_flat @ e_ind)) + float(b_ind @ (b.M2_flat @ b_ind)))
            if backaction
            else 0.0
        )
        e_led0 = v_core + e_kd + e_em0

        W_laser = 0.0
        d_max = float(cal["d_eq"])
        p1ss_peak = 0.0
        p1s_Tp = 1.0
        p1ss_Tp = 0.0
        tkin_max = 0.0
        e_em_max = e_em0
        max_g = 0.0
        max_db = 0.0
        max_dn = 0.0
        max_dE = 0.0

        last_p1s, last_p1ss, last_e1s, last_e1ss = 1.0, 0.0, float(cal["E_1s"]), float(cal["E_1ss"])
        in_s_frame = False
        psi_s_cur: np.ndarray | None = None
        m1, m2, d1, d2 = b.M1_flat, b.M2_flat, b.d1, b.d2

        rows: list[dict[str, float]] = []

        def _maybe_record(st: int, t: float, is_pop_ckpt: bool) -> None:
            nonlocal d_max, p1ss_peak, p1s_Tp, p1ss_Tp, tkin_max, e_em_max
            nonlocal max_g, max_db, max_dn, max_dE, last_p1s, last_p1ss, last_e1s, last_e1ss
            t_kin = 0.5 * M_core * float(np.sum(v * v))
            e_el = 0.5 * float(e_ind @ (m1 @ e_ind)) if backaction else 0.0
            e_mg = 0.5 * float(b_ind @ (m2 @ b_ind)) if backaction else 0.0
            e_em = e_el + e_mg
            e_led = t_kin + v_core + e_kd + e_em - W_laser
            d_unw = float(np.linalg.norm(c[1] - c[0]))
            d_mi = float(np.linalg.norm(b.min_image_vec(c[1] - c[0])))
            d_max = max(d_max, d_unw)
            tkin_max = max(tkin_max, t_kin)
            e_em_max = max(e_em_max, e_em)
            dE_led = abs(e_led - e_led0)
            max_dE = max(max_dE, dE_led)

            if in_s_frame:
                assert psi_s_cur is not None
                dn = abs(float(np.real(np.vdot(psi_s_cur, b.M_flat @ psi_s_cur))) - 1.0)
                g_err = 0.0
                divb = 0.0
            else:
                dn = abs(float(np.real(np.vdot(pt, pt))) - 1.0)
                if backaction:
                    rho = np.zeros(self.N0, dtype=np.float64)
                    np.add.at(rho, r.base_all, qf * (np.abs(pt) ** 2))
                    g_err = float(np.max(np.abs(-(self._d0T @ (m1 @ e_ind)) - (rho - rho0))))
                    divb = float(np.max(np.abs(d2 @ b_ind)))
                else:
                    g_err = 0.0
                    divb = 0.0
            max_dn = max(max_dn, dn)
            max_g = max(max_g, g_err)
            max_db = max(max_db, divb)

            if is_pop_ckpt:
                if in_s_frame:
                    assert psi_s_cur is not None
                    last_p1s, last_p1ss, last_e1s, last_e1ss = self._instantaneous_pops_s_frame(
                        mc, psi_s_cur[:, 0]
                    )
                else:
                    last_p1s, last_p1ss, last_e1s, last_e1ss = self._instantaneous_pops_tilde(mc, pt)
                p1ss_peak = max(p1ss_peak, last_p1ss)
                if Tp > 0.0 and st == step_Tp:
                    p1s_Tp = last_p1s
                    p1ss_Tp = last_p1ss

            if st % record_every == 0 or st == n_steps or (Tp > 0.0 and st == step_Tp):
                rows.append(
                    {
                        "step": float(st),
                        "t": float(t),
                        "a_ext": float(a_ext_pulse(t, E0, wL, Tp)) if E0 != 0.0 else 0.0,
                        "E_ext": float(E_ext_pulse(t, E0, wL, Tp)) if E0 != 0.0 else 0.0,
                        "d_mi": d_mi,
                        "d_unw": d_unw,
                        "P_1s": last_p1s,
                        "P_1s_star": last_p1ss,
                        "E_1s_inst": last_e1s,
                        "E_1s_star_inst": last_e1ss,
                        "T_kin": t_kin,
                        "V_core": v_core,
                        "E_kd": e_kd,
                        "E_elec_ind": e_el,
                        "E_mag_ind": e_mg,
                        "E_em_ind": e_em,
                        "W_laser": W_laser,
                        "E_ledger": e_led,
                        "dE_ledger": e_led - e_led0,
                        "gauss_err": g_err,
                        "div_B_max": divb,
                        "norm_drift": dn,
                        "is_pop_ckpt": 1.0 if is_pop_ckpt else 0.0,
                    }
                )

        _maybe_record(0, 0.0, is_pop_ckpt=True)

        t_cur = 0.0
        for st in range(n_steps):
            if use_two_phase and st == n_pulse:
                t_cur = float(Tp)
            dt_step = dt2 if (use_two_phase and st >= n_pulse) else dt_f
            t_n = t_cur
            t_m = t_cur + 0.5 * dt_step
            t_np1 = t_cur + dt_step
            t_cur = t_np1
            a_m = a_ext_pulse(t_m, E0, wL, Tp) if E0 != 0.0 else 0.0
            a_n = a_ext_pulse(t_n, E0, wL, Tp) if E0 != 0.0 else 0.0
            a_np1 = a_ext_pulse(t_np1, E0, wL, Tp) if E0 != 0.0 else 0.0
            da = a_np1 - a_n

            # Switch to fast exact real-symmetric S-frame once pulse ends with backaction=False
            if (
                (not backaction)
                and (not in_s_frame)
                and (t_n >= Tp - 1e-12)
                and abs(a_n) < 1e-16
                and abs(a_m) < 1e-16
            ):
                ops0 = r.build_ops(self._zeros_A, qf, mc)
                psi_lab = r._apply_S(ops0, pt)
                psi_s_cur = (np.conj(b.S_phase) * psi_lab)[:, None]
                in_s_frame = True

            if in_s_frame:
                assert psi_s_cur is not None
                c, v, psi_s_cur, f_cur, v_core, e_kd, _ = b.step_ehrenfest(
                    c, v, psi_s_cur, f_cur, dt=dt_step, M_core=M_core, alpha_c=0.0, gmres_rtol=gmres_rtol
                )
            elif not backaction:
                vh = v + (0.5 * dt_step / M_core) * f_cur
                cm = c + 0.5 * dt_step * vh
                mc_m, _ = b.mass_and_grad(cm)
                ops_m = r.build_ops(a_m * h_pol, qf, mc_m)
                psi_n = r._apply_S(ops_m, pt)
                psi_np1 = self._cn_step_shifted(ops_m, psi_n, dt_step, E_ref, rtol=gmres_rtol)
                pt_np1 = r._apply_M_sqrt(ops_m, psi_np1)
                if abs(da) > 0.0:
                    jd = r.exact_noether_current(ops_m, a_m * h_pol, qf, 0.5 * (pt + pt_np1))
                    W_laser += float(np.dot(jd, h_pol)) * (-da)
                pt = pt_np1
                c = cm + 0.5 * dt_step * vh
                mc, dm = b.mass_and_grad(c)
                ops = r.build_ops(a_np1 * h_pol, qf, mc)
                psi = r._apply_S(ops, pt)
                f_hf = -np.einsum("c,ckd->kd", r.chirality_A(ops, psi), dm)
                f_hf -= f_hf.mean(axis=0, keepdims=True)
                v_core, f_core = b.core_potential_and_force(c, alpha_c=0.0)
                f_cur = f_hf + f_core
                e_kd = float(np.real(np.vdot(psi, r._apply_HM(ops, psi))))
                v = vh + (0.5 * dt_step / M_core) * f_cur
            else:
                vh = v + (0.5 * dt_step / M_core) * f_cur
                cm = c + 0.5 * dt_step * vh
                a_ind_m = a_ind - 0.5 * dt_step * e_ind
                b_m = b_ind - 0.5 * dt_step * (d1 @ e_ind)
                a_tot_m = a_ind_m + a_m * h_pol

                mc_m, _ = b.mass_and_grad(cm)
                ops_m = r.build_ops(a_tot_m, qf, mc_m)
                psi_n = r._apply_S(ops_m, pt)
                psi_np1 = self._cn_step_shifted(ops_m, psi_n, dt_step, E_ref, rtol=gmres_rtol)
                pt_np1 = r._apply_M_sqrt(ops_m, psi_np1)

                jd = r.exact_noether_current(ops_m, a_tot_m, qf, 0.5 * (pt + pt_np1))
                if abs(da) > 0.0:
                    W_laser += float(np.dot(jd, h_pol)) * (-da)
                e_ind = e_ind + dt_step * b._lu_M1.solve(self._d1T @ (m2 @ b_m) - jd)
                b_ind = b_m - 0.5 * dt_step * (d1 @ e_ind)
                a_ind = a_ind_m - 0.5 * dt_step * e_ind
                pt = pt_np1

                c = cm + 0.5 * dt_step * vh
                mc, dm = b.mass_and_grad(c)
                a_tot = a_ind + a_np1 * h_pol
                ops = r.build_ops(a_tot, qf, mc)
                psi = r._apply_S(ops, pt)
                f_hf = -np.einsum("c,ckd->kd", r.chirality_A(ops, psi), dm)
                f_hf -= f_hf.mean(axis=0, keepdims=True)
                v_core, f_core = b.core_potential_and_force(c, alpha_c=0.0)
                f_cur = f_hf + f_core
                e_kd = float(np.real(np.vdot(psi, r._apply_HM(ops, psi))))
                v = vh + (0.5 * dt_step / M_core) * f_cur

            nxt = st + 1
            is_pop = (
                (pop_every > 0 and nxt % pop_every == 0)
                or (nxt == n_steps)
                or (Tp > 0.0 and nxt == step_Tp)
            )
            _maybe_record(nxt, t_np1, is_pop_ckpt=is_pop)

        d_end = float(np.linalg.norm(c[1] - c[0]))
        tkin_end = 0.5 * M_core * float(np.sum(v * v))
        e_em_end = (
            0.5 * (float(e_ind @ (m1 @ e_ind)) + float(b_ind @ (m2 @ b_ind)))
            if backaction
            else 0.0
        )
        return {
            "label": label,
            "E0": float(E0),
            "wL": float(wL),
            "w_ratio": float(wL / float(cal["w0"])),
            "Tp": float(Tp),
            "T_end": float(T_end),
            "dt": dt_f,
            "M_core": float(M_core),
            "pol_mode": pol_mode,
            "pol_ax": pol_idx,
            "backaction": bool(backaction),
            "fluence": float(fluence),
            "E_em_0": float(e_em0),
            "E_em_end": float(e_em_end),
            "E_em_max": float(e_em_max),
            "E_ledger_0": float(e_led0),
            "d_max": float(d_max),
            "d_end": float(d_end),
            "fission": bool(d_max > 3.4),
            "P_1s_Tp": float(p1s_Tp),
            "P_1s_star_Tp": float(p1ss_Tp),
            "P_1s_star_peak": float(p1ss_peak),
            "W_laser": float(W_laser),
            "T_kin_end": float(tkin_end),
            "T_kin_max": float(tkin_max),
            "max_dE_ledger": float(max_dE),
            "max_gauss_err": float(max_g),
            "max_div_B": float(max_db),
            "max_norm_drift": float(max_dn),
            "pw_info": pw_info,
            "rows": rows,
            "elapsed_s": float(time.perf_counter() - t0),
        }


# Module-level multiprocessing worker hooks (Windows spawn safe)
_WORKER_ENG: PeriodicAKNPhotofissionEngine | None = None


def _worker_init(calib: dict[str, Any]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    global _WORKER_ENG
    _WORKER_ENG = PeriodicAKNPhotofissionEngine(n_poles=14, calib=calib)


def _worker_run(spec: dict[str, Any]) -> dict[str, Any]:
    assert _WORKER_ENG is not None
    return _WORKER_ENG.run_photofission(**spec)
