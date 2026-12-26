r"""Paper 3 (v1.2.0) Closure Probe GC2: Tidal-Disruption QED & GW EM Regime Engine.

Paper 3 live engine module:
- Read-only reuse of ``engines.preferred_frame_loop_akn``, ``engines.gw_tidal_fission_engine``,
  and ``engines.akn_peierls_ehrenfest_core``.
- Strictly zero FFT imports or calls anywhere (AST-audited by the benchmark runner).
- Implements on the boundary-free periodic ``AKN 3/2`` 3-torus (``N = (576, 1728, 1728, 576)``,
  ``L_box = 7.206829``, ``alpha_C = 0``, ``E_ext === 0``, ``gamma_rad = 0``):
  1. ``TidalQEDBridgeEngine`` combining the exact Ricci-flat vacuum Weyl tidal potential
     (``Laplacian Phi_tidal === 0``) with a live 4-fermion (``N_f = 4``, ``K = 4``)
     cell-anchored Peierls U(1) Maxwell-Ehrenfest integrator for heteronuclear polar
     ``2A + 2B`` and homonuclear symmetric ``4A`` magic tetrahedra.
  2. Exact fundamental transverse Maxwell cavity eigenmode solver (12 modes near ``k = 2*pi/L``).
  3. Curved-spacetime ``GW3`` electromagnetic regime auditor contrasting vibrational
     induction, electronic-gap, and propagating cavity-eigenmode GW driving.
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
from scipy.sparse import bmat, block_diag, csc_matrix, diags
from scipy.sparse.linalg import eigsh, gmres

_REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "engines").is_dir() and (p / "core").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.preferred_frame_loop_akn import PeriodicBlochWhitneyAKN  # noqa: F401,E402

from engines.akn_peierls_ehrenfest_core import (  # noqa: F401,E402
    PeriodicAKNRadiativeEhrenfestEngine,
    _hht_inv_sqrt_poles,
    _multishift_cg,
)
from engines.gw_tidal_fission_engine import (  # noqa: E402
    PeriodicAKNGWTidalEngine,
    _tet_rel_coords,
)

RADII_POLAR_2A2B: np.ndarray = np.array([1.16, 1.16, 1.00, 1.00], dtype=np.float64)
RADII_SYM_4A: np.ndarray = np.array([1.08, 1.08, 1.08, 1.08], dtype=np.float64)


class TidalQEDBridgeEngine:
    r"""4-fermion Weyl tidal Peierls U(1) QED & GW EM regime engine on periodic ``AKN 3/2``."""

    def __init__(
        self,
        n_poles: int = 18,
        calib: dict[str, Any] | None = None,
        w_pw: float | None = None,
        w_pw_12: np.ndarray | None = None,
    ) -> None:
        t0 = time.perf_counter()
        if calib is None:
            self.gw: PeriodicAKNGWTidalEngine = PeriodicAKNGWTidalEngine(
                n_poles=int(n_poles), calib={}
            )
            polar_cal = self.gw._calibrate_one_dimer(
                c_init=np.array([[2.5516, 3.6399, 4.1080], [4.6553, 3.5669, 3.0989]], dtype=np.float64),
                radii=np.array([1.24, 0.92], dtype=np.float64),
                n_breath=180,
                dt_breath=0.20,
                M_core=6.0,
            )
            self.gw.calib = {"polar": polar_cal}
        else:
            self.gw = PeriodicAKNGWTidalEngine(
                n_poles=int(n_poles), calib=calib
            )
        self.rad: PeriodicAKNRadiativeEhrenfestEngine = self.gw.rad
        self.base = self.gw.base
        self.L_box: float = float(self.base.L_box)
        self.N0: int = int(self.base.N0)
        self.N1: int = int(self.base.N1)
        self.N2: int = int(self.base.N2)
        self.N3: int = int(self.base.N3)
        self.N_tot: int = int(self.base.N_tot)
        self.pole_rel_err: float = float(self.gw.pole_rel_err)

        # Cached sparse blocks for shared CSR Crank-Nicolson assembly across all 4 fermions
        self._s0_csr = diags(self.base.s0_flat, format="csr")
        self._s3_csr = diags(self.base.s3, format="csr")
        self._Z02 = csc_matrix((self.N0, self.N2), dtype=np.complex128)
        self._Z03 = csc_matrix((self.N0, self.N3), dtype=np.complex128)
        self._Z13 = csc_matrix((self.N1, self.N3), dtype=np.complex128)
        self._Z20 = csc_matrix((self.N2, self.N0), dtype=np.complex128)
        self._Z30 = csc_matrix((self.N3, self.N0), dtype=np.complex128)
        self._Z31 = csc_matrix((self.N3, self.N1), dtype=np.complex128)

        if w_pw is None:
            self.w_pw_12: np.ndarray = self.compute_lowest_cavity_modes()
            self.w_pw: float = float(np.mean(self.w_pw_12))
        else:
            self.w_pw = float(w_pw)
            self.w_pw_12 = (
                np.asarray(w_pw_12, dtype=np.float64)
                if w_pw_12 is not None
                else np.full(12, self.w_pw, dtype=np.float64)
            )

        self.build_s: float = float(time.perf_counter() - t0)

    def compute_lowest_cavity_modes(self) -> np.ndarray:
        """Compute the 12 lowest non-zero transverse Maxwell cavity eigenfrequencies on ``AKN 3/2``."""
        b = self.base
        k_em = b.d1.T @ (b.M2_flat @ b.d1)
        ev, _ = eigsh(k_em, k=16, M=b.M1_flat, sigma=0.79, which="LM", tol=1e-12)
        nz = ev[ev > 1e-6]
        w_nz = np.sort(np.sqrt(nz))
        assert len(w_nz) >= 12, f"Expected >= 12 transverse cavity modes, got {len(w_nz)}"
        return np.ascontiguousarray(w_nz[:12], dtype=np.float64)

    def axial_dipole_pz(self, centers: np.ndarray, pt_cols: np.ndarray) -> float:
        """Gauge-invariant centered axial dipole ``sum |tilde_psi|^2 * (z - z_COM)``."""
        pts = np.asarray(pt_cols)
        if pts.ndim == 1:
            pts = pts[:, None]
        c_com = np.mean(np.asarray(centers, dtype=np.float64), axis=0)
        z_all = self.base.min_image_vec(self.base.pos_all - c_com)[:, 2]
        rho_all = np.sum(pts.real * pts.real + pts.imag * pts.imag, axis=1)
        return float(np.dot(rho_all, z_all))

    def _assemble_cn_mats(self, ops: tuple) -> tuple[Any, Any]:
        """Assemble Hermitian ``M_a`` and ``H_Ma`` once per step in CSR."""
        d0_a, d1_a, d2_a, m1_a, m2_a, m1m_a, m2m_a, _, _, m0_d, m3_d, *_ = ops
        m_a = block_diag([self._s0_csr, m1_a, m2_a, self._s3_csr], format="csr")
        h_ma = bmat(
            [
                [diags(m0_d), -1j * (d0_a.conj().T @ m1_a), self._Z02, self._Z03],
                [1j * (m1_a @ d0_a), -m1m_a, -1j * (d1_a.conj().T @ m2_a), self._Z13],
                [self._Z20, 1j * (m2_a @ d1_a), m2m_a, -1j * (d2_a.conj().T @ self._s3_csr)],
                [self._Z30, self._Z31, 1j * (self._s3_csr @ d2_a), diags(-m3_d)],
            ],
            format="csr",
        )
        return m_a, h_ma

    def _multi_hf_and_ekd(
        self,
        ops: tuple,
        pt: np.ndarray,
        dm_dc: np.ndarray,
        subtract_com: bool = True,
    ) -> tuple[np.ndarray, float]:
        n_f = pt.shape[1]
        sc_tot = np.zeros(self.N3, dtype=np.float64)
        e_kd = 0.0
        for a in range(n_f):
            pa = self.rad._apply_S(ops, pt[:, a])
            sc_tot += self.rad.chirality_A(ops, pa)
            e_kd += float(np.real(np.vdot(pa, self.rad._apply_HM(ops, pa))))
        f_hf = -np.einsum("c,ckd->kd", sc_tot, dm_dc)
        if subtract_com:
            f_hf -= f_hf.mean(axis=0, keepdims=True)
        return f_hf, e_kd

    def _total_rho(self, pt_cols: np.ndarray, qf: float) -> np.ndarray:
        rho = np.zeros(self.N0, dtype=np.float64)
        if qf != 0.0:
            rho_tot = np.sum(
                pt_cols.real * pt_cols.real + pt_cols.imag * pt_cols.imag, axis=1
            )
            np.add.at(rho, self.rad.base_all, qf * rho_tot)
        return rho

    def scan_tetrahedron_roche_radii(
        self,
        radii: np.ndarray | list[float],
        M_core: float = 6.0,
    ) -> dict[str, Any]:
        """Static vacuum Weyl Roche barrier scan for arbitrary 4-core radii."""
        b = self.base
        r = self.rad
        rads = np.asarray(radii, dtype=np.float64).copy()
        s_grid = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8], dtype=np.float64)
        e_kd = np.empty(len(s_grid), dtype=np.float64)
        v_st = np.empty(len(s_grid), dtype=np.float64)
        q_zz = np.empty(len(s_grid), dtype=np.float64)
        psi4_0: np.ndarray | None = None
        e4_0: np.ndarray | None = None
        pz_0 = 0.0
        tet_gap = 0.0

        for i, s in enumerate(s_grid):
            c4 = _tet_rel_coords(d0=2.20, s=float(s))
            _, _, qv, _ = self.gw.weyl_tidal_potential_and_force(c4, M_core=M_core, kappa=0.0)
            q_zz[i] = qv
            mc, _ = b.mass_and_grad(c4, radii=rads)
            ev, vec, _ = b.solve_positive_modes(mc, sigma=0.80, k_eig=10, tol=1e-11)
            e4, v4, _ = b.select_lowest_kd_modes(ev, vec, 4)
            e_kd[i] = float(np.sum(e4))
            v_st[i] = float(b.core_potential_and_force(c4, alpha_c=0.0)[0])
            if i == 0:
                psi4_0 = v4.copy()
                e4_0 = e4.copy()
                tet_gap = float(ev[4] - ev[3])
                pt0 = np.column_stack([r.to_tilde_zero(v4[:, a], mc) for a in range(4)])
                pz_0 = self.axial_dipole_pz(c4, pt0)

        assert psi4_0 is not None and e4_0 is not None
        e0 = e_kd + v_st
        mk_fine = np.linspace(0.0, 0.35, 351)
        bars_fine = np.array(
            [
                float(np.max((e0 - 0.5 * mk * q_zz)[1:] - np.min((e0 - 0.5 * mk * q_zz)[:2])))
                for mk in mk_fine
            ],
            dtype=np.float64,
        )
        idx_zero = int(np.where(bars_fine <= 0.0)[0][0])
        mk_roche = float(mk_fine[idx_zero])
        mk_list = [0.00, 0.08, 0.14, 0.18, 0.22, 0.28]
        curves = {
            float(mk): (e0 - 0.5 * mk * q_zz) - (e0[0] - 0.5 * mk * q_zz[0])
            for mk in mk_list
        }
        return {
            "radii": rads,
            "s_grid": s_grid,
            "Q_zz": q_zz,
            "E_kd_static": e_kd,
            "V_steric_static": v_st,
            "mk_list": mk_list,
            "curves": curves,
            "mk_fine": mk_fine,
            "bars_fine": bars_fine,
            "M_kappa_Roche": mk_roche,
            "tet_gap": tet_gap,
            "bar_0": float(bars_fine[0]),
            "psi4_0": psi4_0,
            "e4_0": e4_0,
            "c4_0": _tet_rel_coords(d0=2.20, s=0.0),
            "pz_0": pz_0,
        }

    def run_tidal_qed_fission(
        self,
        label: str,
        cluster: str,
        radii: np.ndarray | list[float],
        M_kappa_max: float,
        q_charge: float,
        psi4_0: np.ndarray,
        e_ref: float | None = None,
        T_ramp: float = 8.0,
        T_end: float = 19.2,
        dt: float = 0.12,
        M_core: float = 6.0,
        record_every: int = 2,
        gmres_rtol: float = 1e-14,
    ) -> dict[str, Any]:
        """Live 4-fermion Weyl tidal + Peierls U(1) Maxwell-Ehrenfest evolution (closed lossless torus)."""
        t0 = time.perf_counter()
        b = self.base
        r = self.rad
        rads = np.asarray(radii, dtype=np.float64).copy()
        Mc = float(M_core)
        qf = float(q_charge)
        dt_f = float(dt)
        n_steps = int(round(float(T_end) / dt_f))
        mk_max = float(M_kappa_max)
        c = _tet_rel_coords(d0=2.20, s=0.0)
        v = np.zeros_like(c)
        eye4 = np.eye(4, dtype=np.complex128)

        def _kappa(t: float) -> float:
            if mk_max == 0.0:
                return 0.0
            u = min(max(t / float(T_ramp), 0.0), 1.0)
            s = math.sin(0.5 * math.pi * u)
            return (mk_max / Mc) * (s * s)

        mc0, dm0 = b.mass_and_grad(c, radii=rads)
        v_core0, f_core0 = b.core_potential_and_force(c, alpha_c=0.0)
        v_tid0, _, qzz0, _ = self.gw.weyl_tidal_potential_and_force(c, Mc, _kappa(0.0))

        m1_flat = b.M1_flat
        m2_flat = b.M2_flat
        d0_t = r._d0T
        d1_t = r._d1T
        d1_op = b.d1
        d2_op = b.d2
        lu_m1 = b._lu_M1
        m_pre = b.M_pre

        rows: list[dict[str, float]] = []
        max_led = 0.0
        max_orth = 0.0
        max_gauss = 0.0
        max_div_b = 0.0
        max_em = 0.0
        max_mag = 0.0

        def _append_diag(
            st: int,
            t: float,
            kap_v: float,
            tk: float,
            vs: float,
            vt_v: float,
            ek: float,
            e_el: float,
            e_mg: float,
            w_tid: float,
            e0_ref: float,
            qzz_v: float,
            g_err: float,
            db_err: float,
            orth: float,
            pz: float,
        ) -> None:
            e_em = e_el + e_mg
            f_mag = (e_mg / e_em) if e_em > 1e-30 else 0.0
            e_led = tk + vs + vt_v + ek + e_em - w_tid
            d_led = e_led - e0_ref
            dp_vec = 0.5 * (c[0] + c[1]) - 0.5 * (c[2] + c[3])
            dp_unw = float(np.linalg.norm(dp_vec))
            dp_mi = float(np.linalg.norm(b.min_image_vec(dp_vec)))
            d01 = float(np.linalg.norm(c[0] - c[1]))
            d23 = float(np.linalg.norm(c[2] - c[3]))
            rows.append(
                {
                    "step": float(st),
                    "t": t,
                    "M_kappa": Mc * kap_v,
                    "d_pair_unw": dp_unw,
                    "d_pair_mi": dp_mi,
                    "d_01": d01,
                    "d_23": d23,
                    "Q_zz": qzz_v,
                    "p_z": pz,
                    "T_kin": tk,
                    "V_core": vs,
                    "V_tidal": vt_v,
                    "E_kd": ek,
                    "E_elec": e_el,
                    "E_mag": e_mg,
                    "E_em": e_em,
                    "f_mag": f_mag,
                    "W_tidal": w_tid,
                    "E_ledger": e_led,
                    "dE_ledger": d_led,
                    "gauss_err": g_err,
                    "div_B_max": db_err,
                    "orth_err": orth,
                }
            )

        if qf == 0.0:
            # Evolve directly in constant physical M_flat S-frame (matches GW4B bit-for-bit)
            psi = np.asarray(psi4_0, dtype=np.complex128).copy()
            h0_mat = b.build_H_real(mc0)
            e_kd = sum(float(np.real(np.vdot(psi[:, a], h0_mat @ psi[:, a]))) for a in range(4))
            E0 = e_kd + v_core0 + v_tid0
            W_tid = 0.0
            orth0 = float(np.max(np.abs(psi.conj().T @ (b.M_flat @ psi) - eye4)))
            pt0 = np.column_stack([r.to_tilde_zero(psi[:, a], mc0) for a in range(4)])
            pz0 = self.axial_dipole_pz(c, pt0)
            max_orth = max(max_orth, orth0)
            _append_diag(0, 0.0, _kappa(0.0), 0.0, v_core0, v_tid0, e_kd, 0.0, 0.0, 0.0, E0, qzz0, 0.0, 0.0, orth0, pz0)

            for st in range(n_steps):
                tn, tm, tn1 = st * dt_f, (st + 0.5) * dt_f, (st + 1) * dt_f
                kn, km, kn1 = _kappa(tn), _kappa(tm), _kappa(tn1)
                vt_n = self.gw.weyl_tidal_potential_and_force(c, Mc, kn)[0]
                vt_nm, ft_nm, _, _ = self.gw.weyl_tidal_potential_and_force(c, Mc, km)
                f0 = b.hf_force(c, psi, radii=rads) + b.core_potential_and_force(c, alpha_c=0.0)[1] + ft_nm
                vh = v + (0.5 * dt_f / Mc) * f0
                cm = c + 0.5 * dt_f * vh
                hm = b.build_H_real(b.mass_and_grad(cm, radii=rads)[0])
                aop = (b.M_flat + 0.5j * dt_f * hm).tocsr()
                bop = (b.M_flat - 0.5j * dt_f * hm).tocsr()
                psi_new = np.empty_like(psi)
                for a in range(4):
                    sol, info = gmres(
                        aop, bop @ psi[:, a], x0=psi[:, a], M=m_pre,
                        rtol=float(gmres_rtol), atol=0.0, restart=30,
                    )
                    assert info == 0, f"{label} q=0 4-fermion GMRES failed at step {st}: info={info}"
                    psi_new[:, a] = sol
                c = cm + 0.5 * dt_f * vh
                mc1, dm1 = b.mass_and_grad(c, radii=rads)
                vt_1m, ft_1m, _, _ = self.gw.weyl_tidal_potential_and_force(c, Mc, km)
                vt_n1, _, qzz_n1, _ = self.gw.weyl_tidal_potential_and_force(c, Mc, kn1)
                f1 = b.hf_force(c, psi_new, radii=rads, dm_dc=dm1) + b.core_potential_and_force(c, alpha_c=0.0)[1] + ft_1m
                v = vh + (0.5 * dt_f / Mc) * f1
                psi = psi_new
                W_tid += (vt_nm - vt_n) + (vt_n1 - vt_1m)

                h_cur = b.build_H_real(mc1)
                ek = sum(float(np.real(np.vdot(psi[:, a], h_cur @ psi[:, a]))) for a in range(4))
                vs = float(b.core_potential_and_force(c, alpha_c=0.0)[0])
                tk = 0.5 * Mc * float(np.sum(v * v))
                orth = float(np.max(np.abs(psi.conj().T @ (b.M_flat @ psi) - eye4)))
                d_led = (tk + vs + vt_n1 + ek - W_tid) - E0
                max_led = max(max_led, abs(d_led))
                max_orth = max(max_orth, orth)
                if ((st + 1) % record_every == 0) or (st + 1 == n_steps):
                    ops_r = r.build_ops(np.zeros(self.N1, dtype=np.float64), 0.0, mc1)
                    pt_r = np.column_stack([r._apply_M_sqrt(ops_r, psi[:, a]) for a in range(4)])
                    pz_r = self.axial_dipole_pz(c, pt_r)
                    _append_diag(st + 1, tn1, kn1, tk, vs, vt_n1, ek, 0.0, 0.0, W_tid, E0, qzz_n1, 0.0, 0.0, orth, pz_r)
        else:
            # Live coupled 4-fermion Peierls U(1) Maxwell-Ehrenfest evolution
            pt = np.column_stack([r.to_tilde_zero(psi4_0[:, a], mc0) for a in range(4)])
            if float(np.max(np.abs(pt.conj().T @ pt - eye4))) > 1e-13:
                pt, _ = np.linalg.qr(pt)
            a_vec = np.zeros(self.N1, dtype=np.float64)
            e_vec = np.zeros(self.N1, dtype=np.float64)
            b_vec = np.zeros(self.N2, dtype=np.float64)
            rho0 = self._total_rho(pt, qf)

            ops = r.build_ops(a_vec, qf, mc0)
            f_hf, e_kd = self._multi_hf_and_ekd(ops, pt, dm0, subtract_com=True)
            e_ref_v = float(e_kd / 4.0) if e_ref is None else float(e_ref)
            v_core = v_core0
            f_core = f_core0
            E0 = e_kd + v_core0 + v_tid0
            W_tid = 0.0

            orth0 = float(np.max(np.abs(pt.conj().T @ pt - eye4)))
            pz0 = self.axial_dipole_pz(c, pt)
            max_orth = max(max_orth, orth0)
            _append_diag(0, 0.0, _kappa(0.0), 0.0, v_core0, v_tid0, e_kd, 0.0, 0.0, 0.0, E0, qzz0, 0.0, 0.0, orth0, pz0)

            for st in range(n_steps):
                tn, tm, tn1 = st * dt_f, (st + 0.5) * dt_f, (st + 1) * dt_f
                kn, km, kn1 = _kappa(tn), _kappa(tm), _kappa(tn1)
                vt_n = self.gw.weyl_tidal_potential_and_force(c, Mc, kn)[0]
                vt_nm, ft_nm, _, _ = self.gw.weyl_tidal_potential_and_force(c, Mc, km)

                v_h = v + (0.5 * dt_f / Mc) * (f_hf + f_core + ft_nm)
                c_m = c + 0.5 * dt_f * v_h
                a_h = a_vec - 0.5 * dt_f * e_vec
                b_m = b_vec - 0.5 * dt_f * (d1_op @ e_vec)

                mc_m, _ = b.mass_and_grad(c_m, radii=rads)
                ops_m = r.build_ops(a_h, qf, mc_m)
                m_a, h_ma = self._assemble_cn_mats(ops_m)
                h_sh = h_ma - e_ref_v * m_a
                a_cn = m_a + 0.5j * dt_f * h_sh
                b_cn = m_a - 0.5j * dt_f * h_sh

                pt_new = np.empty_like(pt)
                j_tot = np.zeros(self.N1, dtype=np.float64)
                for a in range(4):
                    psi_n = r._apply_S(ops_m, pt[:, a])
                    sol, info = gmres(
                        a_cn, b_cn @ psi_n, x0=psi_n, M=m_pre,
                        rtol=float(gmres_rtol), atol=0.0, restart=40, maxiter=200,
                    )
                    assert info == 0, f"{label} GMRES failed at step {st}, f={a}: info={info}"
                    pt_new[:, a] = r._apply_M_sqrt(ops_m, sol)
                    j_tot += r.exact_noether_current(ops_m, a_h, qf, 0.5 * (pt[:, a] + pt_new[:, a]))

                e_vec = e_vec + dt_f * lu_m1.solve(d1_t @ (m2_flat @ b_m) - j_tot)
                b_vec = b_m - 0.5 * dt_f * (d1_op @ e_vec)
                a_vec = a_h - 0.5 * dt_f * e_vec

                pt = pt_new
                c = c_m + 0.5 * dt_f * v_h
                mc1, dm1 = b.mass_and_grad(c, radii=rads)
                ops1 = r.build_ops(a_vec, qf, mc1)
                f_hf, e_kd = self._multi_hf_and_ekd(ops1, pt, dm1, subtract_com=True)
                v_core, f_core = b.core_potential_and_force(c, alpha_c=0.0)
                vt_1m, ft_1m, _, _ = self.gw.weyl_tidal_potential_and_force(c, Mc, km)
                vt_n1, _, qzz_n1, _ = self.gw.weyl_tidal_potential_and_force(c, Mc, kn1)
                v = v_h + (0.5 * dt_f / Mc) * (f_hf + f_core + ft_1m)
                W_tid += (vt_nm - vt_n) + (vt_n1 - vt_1m)

                tk = 0.5 * Mc * float(np.sum(v * v))
                m1e = m1_flat @ e_vec
                m2b = m2_flat @ b_vec
                e_el = 0.5 * float(np.dot(e_vec, m1e))
                e_mg = 0.5 * float(np.dot(b_vec, m2b))
                e_em = e_el + e_mg
                d_led = (tk + v_core + vt_n1 + e_kd + e_em - W_tid) - E0
                g_err = float(np.max(np.abs(-(d0_t @ m1e) - (self._total_rho(pt, qf) - rho0))))
                db_err = float(np.max(np.abs(d2_op @ b_vec)))
                orth = float(np.max(np.abs(pt.conj().T @ pt - eye4)))

                max_led = max(max_led, abs(d_led))
                max_gauss = max(max_gauss, g_err)
                max_div_b = max(max_div_b, db_err)
                max_orth = max(max_orth, orth)
                max_em = max(max_em, e_em)
                max_mag = max(max_mag, e_mg)

                if ((st + 1) % record_every == 0) or (st + 1 == n_steps):
                    pz = self.axial_dipole_pz(c, pt)
                    _append_diag(st + 1, tn1, kn1, tk, v_core, vt_n1, e_kd, e_el, e_mg, W_tid, E0, qzz_n1, g_err, db_err, orth, pz)

        dp_end = float(rows[-1]["d_pair_unw"])
        d01_end = float(rows[-1]["d_01"])
        d23_end = float(rows[-1]["d_23"])
        pz_arr = np.array([rw["p_z"] for rw in rows], dtype=np.float64)
        e_em_arr = np.array([rw["E_em"] for rw in rows], dtype=np.float64)
        e_mg_arr = np.array([rw["E_mag"] for rw in rows], dtype=np.float64)
        f_mag_energy = float(np.sum(e_mg_arr) / max(float(np.sum(e_em_arr)), 1e-30))
        return {
            "label": label,
            "cluster": cluster,
            "M_kappa_max": mk_max,
            "q_charge": qf,
            "rows": rows,
            "dp_end": dp_end,
            "d01_end": d01_end,
            "d23_end": d23_end,
            "pz_0": float(pz_arr[0]),
            "pz_end": float(pz_arr[-1]),
            "dpz_swing": float(np.max(pz_arr) - np.min(pz_arr)),
            "E_em_max": float(max_em),
            "E_mag_max": float(max_mag),
            "E_em_end": float(rows[-1]["E_em"]),
            "f_mag_energy": f_mag_energy,
            "max_dE_ledger": float(max_led),
            "max_orth_err": float(max_orth),
            "max_gauss_err": float(max_gauss),
            "max_div_B": float(max_div_b),
            "elapsed_s": float(time.perf_counter() - t0),
        }

    def run_gw_em_regime_audit(
        self,
        label: str,
        band: str,
        w_gw: float,
        theta_deg: float,
        Tp: float,
        T_end: float,
        dt: float,
        h0: float = 0.10,
        q_charge: float = 1.50,
        M_core: float = 6.0,
        record_every: int = 3,
        gmres_rtol: float = 1e-14,
    ) -> dict[str, Any]:
        """Run one curved-spacetime polar-dimer GW3 trajectory with frequency-band diagnostics."""
        res = self.gw.run_gw_trajectory(
            label=label,
            dimer_key="polar",
            h0=float(h0),
            w_gw=float(w_gw),
            theta_deg=float(theta_deg),
            Tp=float(Tp),
            T_end=float(T_end),
            dt=float(dt),
            M_core=float(M_core),
            backaction=True,
            q_charge=float(q_charge),
            record_every=int(record_every),
            gmres_rtol=float(gmres_rtol),
        )
        k_lbox = float(w_gw) * self.L_box
        lam_over_l = (2.0 * math.pi) / max(k_lbox, 1e-30)
        rows_aug: list[dict[str, float]] = []
        for rw in res["rows"]:
            e_em = float(rw["E_em"])
            e_mg = float(rw["E_mag"])
            w_cum = float(rw["W_gw"])
            f_mag = (e_mg / e_em) if e_em > 1e-30 else 0.0
            ratio_w = (e_em / abs(w_cum)) if abs(w_cum) > 1e-12 else 0.0
            ra = dict(rw)
            ra["w_gw"] = float(w_gw)
            ra["k_Lbox"] = k_lbox
            ra["lam_over_Lbox"] = lam_over_l
            ra["f_mag"] = f_mag
            ra["E_em_over_W_gw"] = ratio_w
            rows_aug.append(ra)

        e_el_arr = np.array([rw["E_elec"] for rw in rows_aug], dtype=np.float64)
        e_mg_arr = np.array([rw["E_mag"] for rw in rows_aug], dtype=np.float64)
        e_em_arr = np.array([rw["E_em"] for rw in rows_aug], dtype=np.float64)
        t_arr = np.array([rw["t"] for rw in rows_aug], dtype=np.float64)
        e_em_max = float(np.max(e_em_arr))
        e_el_max = float(np.max(e_el_arr))
        e_mg_max = float(np.max(e_mg_arr))

        f_mag_energy = float(np.sum(e_mg_arr) / max(float(np.sum(e_em_arr)), 1e-30))
        act_mask = e_em_arr > (0.01 * max(e_em_max, 1e-30))
        f_mag_active = float(np.mean(e_mg_arr[act_mask] / e_em_arr[act_mask])) if np.any(act_mask) else 0.0
        post_mask = t_arr >= float(Tp)
        f_mag_post = (
            float(np.sum(e_mg_arr[post_mask]) / max(float(np.sum(e_em_arr[post_mask])), 1e-30))
            if np.any(post_mask)
            else 0.0
        )
        w_abs = max(abs(float(res["W_gw"])), 1e-30)
        res["band"] = band
        res["rows"] = rows_aug
        res["k_Lbox"] = k_lbox
        res["lam_over_Lbox"] = lam_over_l
        res["E_elec_max"] = e_el_max
        res["E_mag_max"] = e_mg_max
        res["E_em_max"] = e_em_max
        res["f_mag_energy"] = f_mag_energy
        res["f_mag_active_mean"] = f_mag_active
        res["f_mag_post"] = f_mag_post
        res["E_em_max_over_W_gw"] = float(e_em_max / w_abs)
        return res

    def run_startup_audits(
        self,
        roche_pol: dict[str, Any],
        roche_sym: dict[str, Any],
    ) -> dict[str, float]:
        """Execute all 4 hard GC2 startup self-checks before Exp GC2A-GC2B."""
        b = self.base
        r = self.rad
        c4 = roche_pol["c4_0"]
        rads_pol = roche_pol["radii"]
        mc_p, dm_p = b.mass_and_grad(c4, radii=rads_pol)
        pt4 = np.column_stack([r.to_tilde_zero(roche_pol["psi4_0"][:, a], mc_p) for a in range(4)])

        # 1. 4-fermion (2A+2B) Peierls gauge covariance < 1e-15 & 1-step CN continuity < 1e-14 at A != 0
        rng = np.random.default_rng(42)
        a_t = 0.18 * rng.standard_normal(self.N1)
        chi_g = 0.45 * rng.standard_normal(self.N0)
        q_t = 0.90
        lam = np.exp(1j * q_t * chi_g[r.base_all])
        ops1 = r.build_ops(a_t, q_t, mc_p)
        ops2 = r.build_ops(a_t + b.d0 @ chi_g, q_t, mc_p)

        g_errs: list[float] = []
        for a in range(4):
            o1 = r._apply_S(ops1, r._apply_HM(ops1, r._apply_S(ops1, pt4[:, a])))
            o2 = r._apply_S(ops2, r._apply_HM(ops2, r._apply_S(ops2, lam * pt4[:, a])))
            g_errs.append(float(np.linalg.norm(np.conj(lam) * o2 - o1) / np.linalg.norm(o1)))
        gauge_cov_4f = float(max(g_errs))

        dt_chk = 0.12
        e_ref_p = float(np.mean(roche_pol["e4_0"]))
        m_a, h_ma = self._assemble_cn_mats(ops1)
        h_sh = h_ma - e_ref_p * m_a
        a_cn = m_a + 0.5j * dt_chk * h_sh
        b_cn = m_a - 0.5j * dt_chk * h_sh
        pt4_np1 = np.empty_like(pt4)
        j_tot = np.zeros(self.N1, dtype=np.float64)
        for a in range(4):
            psi_n = r._apply_S(ops1, pt4[:, a])
            sol, info = gmres(
                a_cn, b_cn @ psi_n, x0=psi_n, M=b.M_pre,
                rtol=1e-14, atol=0.0, restart=40, maxiter=200,
            )
            assert info == 0, f"Startup CN continuity GMRES failed: info={info}"
            pt4_np1[:, a] = r._apply_M_sqrt(ops1, sol)
            j_tot += r.exact_noether_current(ops1, a_t, q_t, 0.5 * (pt4[:, a] + pt4_np1[:, a]))
        rho_n = self._total_rho(pt4, q_t)
        rho_np1 = self._total_rho(pt4_np1, q_t)
        cont_4f = float(np.max(np.abs((rho_np1 - rho_n) - dt_chk * (r._d0T @ j_tot))))
        assert gauge_cov_4f < 5e-15, f"4-fermion gauge cov failed: {gauge_cov_4f:.3e}"
        assert cont_4f < 1e-14, f"4-fermion 1-step CN continuity failed: {cont_4f:.3e}"

        # 2. 4-fermion (2A+2B) analytic HF force vs central FD at A != 0 (< 1e-6)
        f_ana_raw, _ = self._multi_hf_and_ekd(ops1, pt4, dm_p, subtract_com=False)
        psi4_phys = [r._apply_S(ops1, pt4[:, a]) for a in range(4)]
        eps = 1e-6
        f_fd = np.zeros(3, dtype=np.float64)
        for ax in range(3):
            cp = c4.copy()
            cm = c4.copy()
            cp[0, ax] += eps
            cm[0, ax] -= eps
            op_p = r.build_ops(a_t, q_t, b.mass_and_grad(cp, radii=rads_pol)[0])
            op_m = r.build_ops(a_t, q_t, b.mass_and_grad(cm, radii=rads_pol)[0])
            ep = sum(float(np.real(np.vdot(pa, r._apply_HM(op_p, pa)))) for pa in psi4_phys)
            em = sum(float(np.real(np.vdot(pa, r._apply_HM(op_m, pa)))) for pa in psi4_phys)
            f_fd[ax] = -(ep - em) / (2.0 * eps)
        hf_4f_fd_err = float(np.linalg.norm(f_ana_raw[0] - f_fd) / np.linalg.norm(f_fd))
        assert hf_4f_fd_err < 1e-6, f"4-fermion HF(A!=0) FD failed: {hf_4f_fd_err:.3e}"

        # 3. 2A+2B magic gap > 0.25, permanent dipole ratio > 10x, Ricci-flat Laplacian == 0
        _, _, qzz0, lap_phi = self.gw.weyl_tidal_potential_and_force(c4, M_core=6.0, kappa=0.05)
        tet_gap_pol = float(roche_pol["tet_gap"])
        dip_ratio = abs(float(roche_pol["pz_0"]) / max(abs(float(roche_sym["pz_0"])), 1e-12))
        assert tet_gap_pol > 0.25, f"2A+2B gap too small: {tet_gap_pol:.4f}"
        assert dip_ratio > 10.0, f"2A+2B/4A dipole ratio too small: {dip_ratio:.2f}"
        assert abs(qzz0) < 1e-14 and abs(lap_phi) < 1e-15

        # 4. Exact q=0 recovery matching GW4B + 20-step live q=1.50 check
        mk_sym = 1.40 * float(roche_sym["M_kappa_Roche"])
        r_ref = self.gw.run_weyl_tidal_tetrahedron(
            label="chk_gw4b_ref", M_kappa_max=mk_sym, psi4_0=roche_sym["psi4_0"],
            T_ramp=8.0, T_end=2.4, dt=0.12, M_core=6.0, fidelity_every=20,
        )
        r_q0 = self.run_tidal_qed_fission(
            label="chk_q0_rec", cluster="4A", radii=RADII_SYM_4A,
            M_kappa_max=mk_sym, q_charge=0.0, psi4_0=roche_sym["psi4_0"],
            T_ramp=8.0, T_end=2.4, dt=0.12, M_core=6.0, record_every=1, gmres_rtol=1e-14,
        )
        dp_ref = np.array([rw["d_pair_unw"] for rw in r_ref["rows"]], dtype=np.float64)
        ek_ref = np.array([rw["E_kd"] for rw in r_ref["rows"]], dtype=np.float64)
        dp_q0 = np.array([rw["d_pair_unw"] for rw in r_q0["rows"]], dtype=np.float64)
        ek_q0 = np.array([rw["E_kd"] for rw in r_q0["rows"]], dtype=np.float64)
        q0_rec_err = float(max(np.max(np.abs(dp_q0 - dp_ref)), np.max(np.abs(ek_q0 - ek_ref))))
        assert q0_rec_err < 1e-11, f"q=0 GW4B recovery mismatch: {q0_rec_err:.3e}"
        assert r_q0["E_em_max"] == 0.0 and r_q0["max_dE_ledger"] < 1e-4

        mk_pol = 1.40 * float(roche_pol["M_kappa_Roche"])
        r_20 = self.run_tidal_qed_fission(
            label="chk_20step_q15", cluster="2A+2B", radii=RADII_POLAR_2A2B,
            M_kappa_max=mk_pol, q_charge=1.50, psi4_0=roche_pol["psi4_0"],
            e_ref=e_ref_p, T_ramp=8.0, T_end=2.4, dt=0.12, M_core=6.0,
            record_every=5, gmres_rtol=1e-14,
        )
        assert r_20["max_gauss_err"] < 1e-13, f"20-step Gauss failed: {r_20['max_gauss_err']:.3e}"
        assert r_20["max_div_B"] < 1e-16, f"20-step divB failed: {r_20['max_div_B']:.3e}"
        assert r_20["max_orth_err"] < 1e-12, f"20-step orth failed: {r_20['max_orth_err']:.3e}"
        assert r_20["max_dE_ledger"] < 1e-4, f"20-step ledger failed: {r_20['max_dE_ledger']:.3e}"

        return {
            "pole_rel_err": self.pole_rel_err,
            "gauge_cov_4f": gauge_cov_4f,
            "cont_4f_cn": cont_4f,
            "hf_4f_A_fd_err": hf_4f_fd_err,
            "tet_gap_2A2B": tet_gap_pol,
            "tet_gap_4A": float(roche_sym["tet_gap"]),
            "pz_0_2A2B": float(roche_pol["pz_0"]),
            "pz_0_4A": float(roche_sym["pz_0"]),
            "dip_ratio_2A2B_4A": dip_ratio,
            "lap_phi_tidal": abs(lap_phi),
            "Q_zz_0": abs(qzz0),
            "q0_gw4b_recovery": q0_rec_err,
            "chk20_dE_ledger": r_20["max_dE_ledger"],
            "chk20_orth_err": r_20["max_orth_err"],
            "chk20_gauss_err": r_20["max_gauss_err"],
            "chk20_div_B": r_20["max_div_B"],
        }


_WORKER_GC2: TidalQEDBridgeEngine | None = None


def _worker_init_gc2(calib: dict[str, Any], w_pw: float, w_pw_12: np.ndarray) -> None:
    global _WORKER_GC2
    _WORKER_GC2 = TidalQEDBridgeEngine(n_poles=18, calib=calib, w_pw=w_pw, w_pw_12=w_pw_12)


def _worker_run_gc2(spec: dict[str, Any]) -> dict[str, Any]:
    assert _WORKER_GC2 is not None
    kind = spec["kind"]
    kwargs = {k: v for k, v in spec.items() if k != "kind"}
    if kind == "tidal_qed":
        return _WORKER_GC2.run_tidal_qed_fission(**kwargs)
    if kind == "gw_regime":
        return _WORKER_GC2.run_gw_em_regime_audit(**kwargs)
    raise ValueError(f"Unknown GC2 worker task kind: {kind!r}")
