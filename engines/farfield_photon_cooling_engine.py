r"""Live Far-Field Photon Emission & Radiatively Cooled Fusion Engines (Exp R1-R3).

Strict isolation & scope notes:
- Imports ``FrustratedMortarComplex``, ``CoupledMortarGapQED``, ``_V_PATH_LOC``,
  ``_hht_inv_sqrt_poles``, ``_multishift_cg``, and ``PeriodicAKNEhrenfestEngine`` strictly
  read-only.
- Zero FFT libraries or FFT routines anywhere (AST-audited by the benchmark runner).
- Implements:
  1. ``OpenBallFarFieldQEDEngine`` on ``PrunedWhitneyAKNComplex(R_phys=5.5)`` with exact
     cell-weighted SPD exterior absorbing Maxwell sponge (r > 4.3), optional spherical PEC
     cavity mirror (r_cav = 2.4), lossless-zone Gauss auditing, flat-ball c_AKN check,
     smooth radial crest tracking, and volume-weighted Hertzian sin^2(theta) fitting.
  2. Re-exports ``PeriodicAKNRadiativeEhrenfestEngine`` from ``engines.akn_peierls_ehrenfest_core`` extending ``PeriodicAKNEhrenfestEngine`` on the
     boundary-free periodic ``AKN 3/2`` 3-torus with exact Peierls U(1) gauge-covariant
     links, adjoint Noether current, gauge-covariant Hellmann-Feynman forces, and an exact
     div(B)-preserving, Gauss-preserving transverse magnetic radiation sink gamma_rad >= 0.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import eigh as sp_eigh
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh, gmres, splu

_REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "engines").is_dir() and (p / "core").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.coupled_semiclassical_akn import _REF_EDGE_PAIRS  # noqa: E402
from engines.preferred_frame_loop_akn import _element_whitney_mats  # noqa: E402
from engines.akn_peierls_ehrenfest_core import (  # noqa: E402
    CoupledMortarGapQED,
    FrustratedMortarComplex,
    PeriodicAKNEhrenfestEngine,
    PeriodicAKNRadiativeEhrenfestEngine,
    _V_PATH_LOC,
    _hht_inv_sqrt_poles,
    _multishift_cg,
)


def _orthonormal_perp_pair(u_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct two orthonormal unit vectors perpendicular to unit vector ``u_hat``."""
    u = np.asarray(u_hat, dtype=np.float64)
    u = u / np.linalg.norm(u)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(u, ref))) > 0.85:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = ref - float(np.dot(ref, u)) * u
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2


class OpenBallFarFieldQEDEngine:
    r"""Open-space / PEC-cavity Maxwell-Kahler-Dirac engine on a pruned ``R_phys=5.5`` AKN ball."""

    def __init__(
        self,
        R_phys: float = 5.5,
        M_bulk: float = 2.6,
        r_brick: float = 1.35,
        w: float = 0.28,
        r_sp: float = 4.3,
        sigma_max: float = 4.5,
        n_poles: int = 18,
    ) -> None:
        t0 = time.perf_counter()
        self.R_phys: float = float(R_phys)
        self.M_bulk: float = float(M_bulk)
        self.r_brick: float = float(r_brick)
        self.w: float = float(w)
        self.r_sp: float = float(r_sp)
        self.sigma_max: float = float(sigma_max)

        self.mortar: FrustratedMortarComplex = FrustratedMortarComplex(R_phys=self.R_phys)
        cx = self.mortar.cx
        gm = self.mortar.eng.geom
        self.cx = cx
        self.gm = gm
        self.r_edge: np.ndarray = np.linalg.norm(cx.edge_mid, axis=1)
        self.r_face: np.ndarray = np.linalg.norm(cx.f_ctr, axis=1)
        self.r_cells: np.ndarray = np.linalg.norm(cx.cell_ctr, axis=1)

        # Dual volume per face (1/6 of each incident cell's volume)
        face_vol = np.zeros(cx.N2, dtype=np.float64)
        np.add.at(face_vol, cx.cell_fn.ravel(), np.repeat(cx.cell_vols / 6.0, 6))
        self.face_vol: np.ndarray = face_vol

        # Smooth Gaussian kernel on radial grid for sub-cell wavefront amplitude tracking
        self.r_grid: np.ndarray = np.linspace(0.6, 4.6, 201, dtype=np.float64)
        self.K_rad: np.ndarray = np.exp(
            -0.5 * ((self.r_grid[:, None] - self.r_face[None, :]) / 0.25) ** 2
        )
        self.K_vol: np.ndarray = np.maximum(self.K_rad @ self.face_vol, 1e-30)

        # Cell-weighted SPD exterior absorbing Maxwell sponge strictly on r_c > r_sp
        sig_u = np.maximum(0.0, (self.r_cells - self.r_sp) / (self.R_phys - self.r_sp)) ** 2
        ii12, jj12 = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
        r12 = cx.cell_en[:, ii12].ravel()
        c12 = cx.cell_en[:, jj12].ravel()
        self.M1_sig_unit: csr_matrix = coo_matrix(
            ((sig_u[:, None, None] * gm.M1_cells).ravel(), (r12, c12)),
            shape=(cx.N1, cx.N1),
            dtype=np.float64,
        ).tocsr()
        d0_sig = (cx.d0T @ self.M1_sig_unit).tocsr()
        self.lossless_v: np.ndarray = np.diff(d0_sig.indptr) == 0
        self.n_sponge_cells: int = int(np.sum(sig_u > 0.0))
        self.n_lossless_v: int = int(np.sum(self.lossless_v))

        # Single frustrated brick mass & spectrum
        self.m_brick: np.ndarray = self.mortar.single_brick_mass(
            r_brick=self.r_brick, M_bulk=self.M_bulk, width=self.w
        )
        h_r = self.mortar.build_H_real(self.m_brick)
        lu = splu(h_r, permc_spec="COLAMD")
        ev, vr = eigsh(
            h_r,
            k=16,
            M=self.mortar.M_flat,
            sigma=0.0,
            which="LM",
            OPinv=LinearOperator(h_r.shape, matvec=lu.solve, dtype=np.float64),
            tol=1e-12,
        )
        order = np.argsort(np.abs(ev))
        self.evals: np.ndarray = ev[order]
        self.evecs_r: np.ndarray = vr[:, order]
        self.evecs_c: np.ndarray = self.mortar.S_phase[:, None] * self.evecs_r

        self.qed: CoupledMortarGapQED = CoupledMortarGapQED(
            self.mortar, self.m_brick, n_poles=n_poles
        )
        pt_all = [self.qed.to_tilde_zero(self.evecs_c[:, i]) for i in range(len(self.evals))]

        # Identify 1s(+), optical 2p(+), and high-frequency cross-gap 1p(-) dipole partner
        pos_1s = [
            i
            for i in range(len(self.evals))
            if float(self.evals[i]) > 0.0
            and self.mortar.mode_diagnostics(self.evecs_r[:, i])["f0"] > 0.35
        ]
        assert pos_1s, "Failed to locate ground 1s(+) mode."
        self.i_1s: int = pos_1s[0]
        pt_1s = pt_all[self.i_1s]
        e_1s = float(self.evals[self.i_1s])

        best_opt: tuple[float, int, np.ndarray] = (-1.0, -1, np.zeros(3))
        best_snap: tuple[float, int, np.ndarray] = (-1.0, -1, np.zeros(3))
        for i in range(len(self.evals)):
            if i == self.i_1s:
                continue
            ov_r = np.array(
                [np.vdot(pt_1s, self.mortar.pos_all[:, ax] * pt_all[i]) for ax in range(3)],
                dtype=np.complex128,
            )
            dm = float(np.linalg.norm(ov_r))
            ei = float(self.evals[i])
            if ei > e_1s + 0.15 and dm > best_opt[0]:
                best_opt = (dm, i, ov_r)
            if ei < 0.0 and dm > best_snap[0]:
                best_snap = (dm, i, ov_r)

        assert best_opt[1] >= 0 and best_snap[1] >= 0, "Failed to identify dipole partners."
        self.i_opt: int = best_opt[1]
        self.i_snap: int = best_snap[1]
        self.dw_opt: float = float(self.evals[self.i_opt] - e_1s)
        self.dw_snap: float = float(e_1s - self.evals[self.i_snap])

        def _real_dipole_axis(ov: np.ndarray) -> tuple[np.ndarray, float]:
            k_max = int(np.argmax(np.abs(ov)))
            rot = ov * np.exp(-1j * np.angle(ov[k_max]))
            imag_leak = float(np.linalg.norm(rot.imag))
            d_hat = rot.real / np.linalg.norm(rot.real)
            return d_hat, imag_leak

        self.d_hat_opt, _ = _real_dipole_axis(best_opt[2])
        self.d_hat_snap, self.snap_imag_leak = _real_dipole_axis(best_snap[2])
        self.e_perp1, self.e_perp2 = _orthonormal_perp_pair(self.d_hat_snap)
        self.build_s: float = float(time.perf_counter() - t0)

    def build_slow_nearfield_pair(
        self,
        d: float = 2.6,
        M_bulk: float = 1.6,
        r_brick: float = 1.05,
        width: float = 0.35,
    ) -> tuple[CoupledMortarGapQED, np.ndarray, np.ndarray, float]:
        """Build slow near-field 2-brick ``1s`` doublet (``dw ~ 0.21``, ``lambda >> R_phys``)."""
        m_2b, _, _ = self.mortar.two_brick_mass(
            d=d, M_bulk=M_bulk, r_brick=r_brick, width=width
        )
        hr2 = self.mortar.build_H_real(m_2b)
        lu2 = splu((hr2 - 1.05 * self.mortar.M_flat).tocsc(), permc_spec="COLAMD")
        ev2, vr2 = eigsh(
            hr2,
            k=16,
            M=self.mortar.M_flat,
            sigma=1.05,
            which="LM",
            OPinv=LinearOperator(hr2.shape, matvec=lu2.solve, dtype=np.float64),
            tol=1e-11,
        )
        pos2 = np.where((ev2 > 0.0) & (ev2 < float(M_bulk) - 0.05))[0]
        pos2 = pos2[np.argsort(ev2[pos2])]
        ev2 = ev2[pos2]
        vr2 = vr2[:, pos2]
        vc2 = self.mortar.S_phase[:, None] * vr2
        s2_idx = [
            i for i in range(len(ev2)) if self.mortar.mode_diagnostics(vr2[:, i])["f0"] > 0.35
        ]
        assert len(s2_idx) >= 2, "Failed to find 2-brick 1s doublet."
        qed2 = CoupledMortarGapQED(self.mortar, m_2b, n_poles=18)
        dw = float(ev2[s2_idx[1]] - ev2[s2_idx[0]])
        return qed2, vc2[:, s2_idx[0]], vc2[:, s2_idx[1]], dw

    def measure_flat_c_akn(self) -> float:
        """Verify flat-ball Maxwell pulse speed via leading ``r * sqrt(u_B)`` crest."""
        cx, gm = self.cx, self.gm
        e_dir = cx.pos0[gm.head] - cx.pos0[gm.tail]
        a_phi_vec = np.column_stack(
            [-cx.edge_mid[:, 1], cx.edge_mid[:, 0], np.zeros(cx.N1, dtype=np.float64)]
        )
        a_vec = np.sum(a_phi_vec * e_dir, axis=1) * np.exp(-0.5 * (self.r_edge / 0.55) ** 2)
        e_vec = np.zeros(cx.N1, dtype=np.float64)
        lu_m1 = splu(cx.M1.tocsc(), permc_spec="COLAMD")
        cc = (cx.d1T @ cx.M2 @ cx.d1).tocsr()
        dt_w = 0.04
        msk = (self.r_grid >= 1.2) & (self.r_grid <= 4.0)
        rg_sub = self.r_grid[msk]

        t_pts: list[float] = []
        r_pts: list[float] = []
        for st in range(1, 70):
            ah = a_vec - 0.5 * dt_w * e_vec
            e_vec = e_vec + dt_w * lu_m1.solve(cc @ ah)
            a_vec = ah - 0.5 * dt_w * e_vec
            t = st * dt_w
            if 1.0 <= t <= 2.6 and (st % 5 == 0):
                b2 = cx.d1 @ a_vec
                u_b = np.maximum(0.5 * b2 * (cx.M2 @ b2), 0.0)
                amp = self.r_grid * np.sqrt(np.maximum((self.K_rad @ u_b) / self.K_vol, 0.0))
                t_pts.append(float(t))
                r_pts.append(float(rg_sub[int(np.argmax(amp[msk]))]))

        c_akn = float(np.polyfit(np.asarray(t_pts), np.asarray(r_pts), 1)[0])
        assert 0.85 <= c_akn <= 1.20, f"Unexpected flat-ball c_AKN={c_akn:.4f}"
        return c_akn

    def run_startup_audits(self) -> dict[str, float]:
        """Run open-ball U(1) gauge, continuity, Noether FD, and flat-ball c_AKN checks."""
        qa = self.qed.audit_gauge_and_noether(q_test=0.65)
        c_akn = self.measure_flat_c_akn()
        return {
            "pole_rel_err": qa["pole_rel_err"],
            "gauge_cov_err": qa["gauge_cov_err"],
            "noether_fd_err": qa["noether_fd_err"],
            "continuity_err": qa["continuity_err"],
            "c_akn": c_akn,
            "snap_imag_leak": self.snap_imag_leak,
        }

    def evolve_coupled(
        self,
        psi0_complex: np.ndarray,
        q: float,
        T_end: float,
        dt: float = 0.08,
        boundary: str = "open",
        r_cav: float = 2.4,
        qed_override: CoupledMortarGapQED | None = None,
        sample_every: int = 2,
        d_hat: np.ndarray | None = None,
        t_hertz_start: float = 2.8,
        pt_high: np.ndarray | None = None,
        pt_low: np.ndarray | None = None,
        record_rt_map: bool = False,
        slice_time: float | None = None,
    ) -> dict[str, object]:
        """Run gauge-covariant coupled Maxwell-KD evolution with open/PEC/closed BC."""
        t0 = time.perf_counter()
        qed = self.qed if qed_override is None else qed_override
        cx = self.cx
        qf = float(q)
        dt_f = float(dt)
        n_steps = int(round(float(T_end) / dt_f))

        pt = qed.to_tilde_zero(psi0_complex)
        a_vec = np.zeros(cx.N1, dtype=np.float64)
        e_vec = np.zeros(cx.N1, dtype=np.float64)
        rho0 = qed.local_charge(pt, qf)

        int_e: np.ndarray | None = None
        m1_sig: csr_matrix | None = None
        m1_minus: csr_matrix | None = None
        if boundary == "open":
            m1_sig = (self.sigma_max * self.M1_sig_unit).tocsc()
            lu_d = splu((cx.M1 + 0.5 * dt_f * m1_sig).tocsc(), permc_spec="COLAMD")
            m1_minus = (cx.M1 - 0.5 * dt_f * m1_sig).tocsr()
            v_chk = self.lossless_v
        elif boundary == "pec_cavity":
            int_e = np.where(self.r_edge <= float(r_cav))[0]
            lu_d = splu(cx.M1.tocsc()[int_e][:, int_e].tocsc(), permc_spec="COLAMD")
            d0_ext = cx.d0T[:, self.r_edge > float(r_cav)].tocsr()
            v_chk = np.diff(d0_ext.indptr) == 0
        elif boundary == "closed_ball":
            lu_d = self.mortar.eng.lu_M1
            v_chk = np.ones(cx.N0, dtype=bool)
        else:
            raise ValueError(f"Unknown boundary mode: {boundary}")

        far_e = (self.r_edge > 2.4) & (self.r_edge < 4.3)
        far_f = (self.r_face > 2.4) & (self.r_face < 4.3)
        ang_f = (self.r_face > 2.6) & (self.r_face < 4.3)
        uB_ang_acc = np.zeros(int(np.sum(ang_f)), dtype=np.float64)

        e_abs = 0.0
        en0 = qed.energies(pt, a_vec, e_vec, qf)
        h0 = en0["E_tot"]

        rows: list[dict[str, float]] = []
        rt_times: list[float] = []
        rt_cols: list[np.ndarray] = []
        crest_t: list[float] = []
        crest_r: list[float] = []
        r_prev: float | None = None
        slice_snap: dict[str, np.ndarray] | None = None
        slice_step = int(round(float(slice_time) / dt_f)) if slice_time is not None else -1

        max_dn = 0.0
        max_divb = 0.0
        max_gauss = 0.0
        max_dE = 0.0
        max_e_em = 0.0

        def _measure_step(st: int) -> None:
            nonlocal max_dn, max_divb, max_gauss, max_dE, max_e_em, r_prev, slice_snap
            t = st * dt_f
            m1e = cx.M1 @ e_vec
            b2 = cx.d1 @ a_vec
            m2b = cx.M2 @ b2
            e_el = 0.5 * float(np.dot(e_vec, m1e))
            e_mg = 0.5 * float(np.dot(b2, m2b))
            e_em = e_el + e_mg
            max_e_em = max(max_e_em, e_em)

            e_el_far = 0.5 * float(np.sum((e_vec * m1e)[far_e]))
            e_mg_far = 0.5 * float(np.sum((b2 * m2b)[far_f]))
            f_mag_far = e_mg_far / max(e_el_far + e_mg_far, 1e-30)

            u_b = np.maximum(0.5 * b2 * m2b, 0.0)
            if st > 0 and t >= float(t_hertz_start):
                uB_ang_acc[:] = uB_ang_acc + u_b[ang_f] * dt_f

            # Radial amplitude profile r * sqrt(uB_dens)
            amp = None
            r_crest = 0.0
            if record_rt_map or (d_hat is not None) or (st % sample_every == 0) or (st == n_steps):
                amp = self.r_grid * np.sqrt(np.maximum((self.K_rad @ u_b) / self.K_vol, 0.0))
                if e_mg > 1e-14:
                    if 1.2 <= t <= 3.36:
                        if r_prev is None:
                            msk_c = (self.r_grid >= 1.2) & (self.r_grid <= 2.4)
                        else:
                            lo_c = max(1.2, r_prev - 0.15)
                            hi_c = min(4.3, r_prev + 0.65)
                            msk_c = (self.r_grid >= lo_c) & (self.r_grid <= hi_c)
                        rg_s = self.r_grid[msk_c]
                        r_crest = float(rg_s[int(np.argmax(amp[msk_c]))])
                        r_prev = r_crest
                        crest_t.append(float(t))
                        crest_r.append(r_crest)
                    else:
                        msk_c = (self.r_grid >= 1.2) & (self.r_grid <= 4.3)
                        rg_s = self.r_grid[msk_c]
                        r_crest = float(rg_s[int(np.argmax(amp[msk_c]))])

            if record_rt_map and amp is not None:
                rt_times.append(float(t))
                rt_cols.append(amp)

            if st == slice_step:
                z_coord = cx.f_ctr @ self.e_perp2
                msk_sl = np.abs(z_coord) <= 0.65
                slice_snap = {
                    "x_d": cx.f_ctr[msk_sl] @ self.d_hat_snap,
                    "y_p": cx.f_ctr[msk_sl] @ self.e_perp1,
                    "u_b": u_b[msk_sl] / np.maximum(self.face_vol[msk_sl], 1e-12),
                }

            w_far = u_b[self.r_face < 4.3]
            r_cent = float(
                np.sum(self.r_face[self.r_face < 4.3] * w_far) / max(float(np.sum(w_far)), 1e-30)
            )
            dn = abs(float(np.real(np.vdot(pt, pt))) - 1.0)
            divb = float(np.max(np.abs(cx.d2 @ b2)))
            g_vec = -(cx.d0T @ m1e) - (qed.local_charge(pt, qf) - rho0)
            g_err = float(np.max(np.abs(g_vec[v_chk])))
            max_dn = max(max_dn, dn)
            max_divb = max(max_divb, divb)
            max_gauss = max(max_gauss, g_err)

            if (st % sample_every == 0) or (st == n_steps):
                ops_c = qed.build_ops(a_vec, qf)
                psi_c = qed._apply_S(ops_c, pt)
                e_kd = float(np.real(np.vdot(psi_c, qed._apply_HM(ops_c, psi_c))))
                e_ledger = e_kd + e_em + e_abs
                max_dE = max(max_dE, abs(e_ledger - h0))
                p_hi = float(abs(np.vdot(pt_high, pt)) ** 2) if pt_high is not None else 0.0
                p_lo = float(abs(np.vdot(pt_low, pt)) ** 2) if pt_low is not None else 0.0
                rows.append(
                    {
                        "step": float(st),
                        "t": float(t),
                        "E_elec": e_el,
                        "E_mag": e_mg,
                        "E_em": e_em,
                        "E_elec_far": e_el_far,
                        "E_mag_far": e_mg_far,
                        "f_mag_far": f_mag_far,
                        "E_kd": e_kd,
                        "E_abs": e_abs,
                        "E_ledger": e_ledger,
                        "r_cent_B": r_cent,
                        "r_crest_B": r_crest,
                        "P_high": p_hi,
                        "P_low": p_lo,
                        "norm_drift": dn,
                        "div_B_max": divb,
                        "gauss_err": g_err,
                    }
                )

        # Accumulate uB_ang_acc at every step for smooth integration while sampling sparsely
        for st in range(n_steps + 1):
            if st == 0 or st == slice_step or (st % sample_every == 0) or (st == n_steps) or record_rt_map:
                _measure_step(st)
            else:
                t = st * dt_f
                if t >= float(t_hertz_start):
                    b2 = cx.d1 @ a_vec
                    u_b = np.maximum(0.5 * b2 * (cx.M2 @ b2), 0.0)
                    uB_ang_acc[:] = uB_ang_acc + u_b[ang_f] * dt_f
            if st == n_steps:
                break

            ah = a_vec - 0.5 * dt_f * e_vec
            ops = qed.build_ops(ah, qf)
            psi_n = qed._apply_S(ops, pt)
            rhs = qed._apply_M(ops, psi_n) - 0.5j * dt_f * qed._apply_HM(ops, psi_n)
            op = LinearOperator(
                (cx.N_tot, cx.N_tot),
                matvec=lambda v, o=ops: qed._apply_M(o, v) + 0.5j * dt_f * qed._apply_HM(o, v),
                dtype=np.complex128,
            )
            psi_np1, info = gmres(
                op, rhs, x0=psi_n, M=self.mortar.eng.M_pre, rtol=1e-14, atol=0.0, restart=30
            )
            assert info == 0, f"GMRES failed at step {st}: info={info}"
            pt_np1 = qed._apply_M_sqrt(ops, psi_np1)

            if qf != 0.0:
                j_dual = qed.exact_noether_current(ops, ah, qf, 0.5 * (pt + pt_np1))
                if boundary == "open":
                    assert m1_minus is not None and m1_sig is not None
                    e_new = lu_d.solve(m1_minus @ e_vec + dt_f * (qed.CC @ ah - j_dual))
                    e_mid = 0.5 * (e_vec + e_new)
                    e_abs += dt_f * float(e_mid @ (m1_sig @ e_mid))
                    e_vec = e_new
                elif boundary == "pec_cavity":
                    assert int_e is not None
                    rhs_i = (qed.CC @ ah - j_dual)[int_e]
                    e_vec[int_e] = e_vec[int_e] + dt_f * lu_d.solve(rhs_i)
                else:
                    e_vec = e_vec + dt_f * lu_d.solve(qed.CC @ ah - j_dual)
                a_vec = ah - 0.5 * dt_f * e_vec
            pt = pt_np1

        # Hertzian sin^2(theta) fit on volume-normalized far-field magnetic energy density
        ang_bins: list[dict[str, float]] = []
        r2_hertz = 0.0
        eq_pole_contrast = 0.0
        v_front = 0.0
        if d_hat is not None and float(np.sum(uB_ang_acc)) > 1e-15:
            dh = np.asarray(d_hat, dtype=np.float64)
            dh = dh / np.linalg.norm(dh)
            cos_th = np.clip((cx.f_ctr[ang_f] / self.r_face[ang_f, None]) @ dh, -1.0, 1.0)
            sin2_th = 1.0 - cos_th * cos_th
            absc = np.abs(cos_th)
            fv_ang = self.face_vol[ang_f]
            bins = np.linspace(0.0, 1.0, 9)
            bs_l: list[float] = []
            bi_l: list[float] = []
            for k in range(len(bins) - 1):
                hi_b = bins[k + 1] + (1e-9 if k == len(bins) - 2 else 0.0)
                msk = (absc >= bins[k]) & (absc < hi_b)
                if int(np.sum(msk)) >= 5:
                    s2_m = float(np.mean(sin2_th[msk]))
                    u_m = float(np.sum(uB_ang_acc[msk]) / np.sum(fv_ang[msk]))
                    th_deg = float(math.degrees(math.acos(np.clip(float(np.mean(absc[msk])), 0.0, 1.0))))
                    bs_l.append(s2_m)
                    bi_l.append(u_m)
                    ang_bins.append(
                        {"theta_deg": th_deg, "sin2_theta": s2_m, "uB_ang_dens": u_m}
                    )
            bs = np.asarray(bs_l, dtype=np.float64)
            bi = np.asarray(bi_l, dtype=np.float64)
            des = np.column_stack([bs, np.ones_like(bs)])
            coef, _, _, _ = np.linalg.lstsq(des, bi, rcond=None)
            pred = des @ coef
            r2_hertz = 1.0 - float(
                np.sum((bi - pred) ** 2) / max(float(np.sum((bi - np.mean(bi)) ** 2)), 1e-30)
            )
            eq_pole_contrast = float(bi[0] / max(bi[-1], 1e-30))
            for item in ang_bins:
                item["fit_A"] = float(coef[0])
                item["fit_B"] = float(coef[1])

        if len(crest_t) >= 3:
            v_front = float(np.polyfit(np.asarray(crest_t), np.asarray(crest_r), 1)[0])

        return {
            "rows": rows,
            "ang_bins": ang_bins,
            "r2_hertz": r2_hertz,
            "eq_pole_contrast": eq_pole_contrast,
            "v_front": v_front,
            "crest_t": np.asarray(crest_t, dtype=np.float64),
            "crest_r": np.asarray(crest_r, dtype=np.float64),
            "rt_times": np.asarray(rt_times, dtype=np.float64),
            "rt_map": np.column_stack(rt_cols) if rt_cols else np.zeros((len(self.r_grid), 1)),
            "slice_snap": slice_snap,
            "max_norm_drift": max_dn,
            "max_div_B": max_divb,
            "max_gauss_err": max_gauss,
            "max_dE_ledger": max_dE,
            "max_E_em": max_e_em,
            "elapsed_s": float(time.perf_counter() - t0),
        }
