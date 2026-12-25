r"""Hybrid-Whitney Engine: Dodecahedral C_20 Quantum Optics, Endohedral 1@C_20 & 4D G_u Jahn-Teller (Exp D1-D4).

Strict isolation & scope notes:
- Does NOT modify any tracked repository file or any existing Pillar 1-7 repository files.
- Reuses ``AKNHybridComplexWrapper``, ``MatchedCubicWhitneyBall``, ``PHI``,
  ``dodecahedron_20_vertices``, ``pentagon_5_vertices``, ``smooth_multicore_mass``,
  ``solve_0form_schrodinger``, ``solve_kd_multi``, ``FrustratedMortarComplex``, and
  ``CoupledMortarGapQED`` strictly read-only.
- Zero FFT libraries or FFT routines anywhere (AST-audited by the benchmark runner).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, diags
from scipy.sparse.linalg import LinearOperator, gmres, splu
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engines.akn_peierls_ehrenfest_core import (  # noqa: E402
    CoupledMortarGapQED,
    FrustratedMortarComplex,
)
from engines.icosahedral_shells_engine import (  # noqa: E402
    AKNHybridComplexWrapper,
    MatchedCubicWhitneyBall,
    PHI,
    dodecahedron_20_vertices,
    pentagon_5_vertices,
    smooth_multicore_mass,
    solve_0form_schrodinger,
    solve_kd_multi,
)

# Canonical I2B Full-KD C_20 parameters (verified neg=[7]*20 on AKN R=5.4)
C20_R_KD: float = 5.4
C20_R_CIRC_KD: float = 3.00
C20_R_CORE: float = 0.85
C20_M_BULK: float = 2.0
C20_WIDTH: float = 0.32
C20_SHELLS: list[list[int]] = [[0], [1, 2, 3], [4, 5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19]]


def cubic_pos_all(cu: MatchedCubicWhitneyBall) -> np.ndarray:
    """Construct exact ``(N_tot, 3)`` cochain centroid array for ``MatchedCubicWhitneyBall``."""
    d0c = cu.d0.tocoo()
    tail = np.empty(cu.N1, dtype=np.int32)
    head = np.empty(cu.N1, dtype=np.int32)
    tail[d0c.row[d0c.data < 0.0]] = d0c.col[d0c.data < 0.0]
    head[d0c.row[d0c.data > 0.0]] = d0c.col[d0c.data > 0.0]
    edge_mid = 0.5 * (cu.pos0[tail] + cu.pos0[head])

    d1c = cu.d1.tocoo()
    face_ctr = np.zeros((cu.N2, 3), dtype=np.float64)
    face_cnt = np.zeros(cu.N2, dtype=np.float64)
    np.add.at(face_ctr, d1c.row, edge_mid[d1c.col])
    np.add.at(face_cnt, d1c.row, 1.0)
    face_ctr /= face_cnt[:, None]
    return np.vstack([cu.pos0, edge_mid, face_ctr, cu.cell_ctr])


def compute_dipole_quadrupole_matrices(
    vecs_r: np.ndarray,
    M_flat: csc_matrix,
    pos_all: np.ndarray,
    shells: list[list[int]],
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Compute exact symmetrized ``M``-Hermitian shell dipole ``D_IJ`` and quadrupole ``Q_IJ``."""
    mv = M_flat @ vecs_r
    r_m = [pos_all[:, ax] for ax in range(3)]
    r2 = np.sum(pos_all ** 2, axis=1)
    d_ops = [
        0.5 * (vecs_r.T @ (r_m[ax][:, None] * mv) + mv.T @ (r_m[ax][:, None] * vecs_r))
        for ax in range(3)
    ]
    q_ops: list[np.ndarray] = []
    for a in range(3):
        for b in range(3):
            qab = r_m[a] * r_m[b] - ((1.0 / 3.0) * r2 if a == b else 0.0)
            q_ops.append(0.5 * (vecs_r.T @ (qab[:, None] * mv) + mv.T @ (qab[:, None] * vecs_r)))

    ns = len(shells)
    d_mat = np.zeros((ns, ns), dtype=np.float64)
    q_mat = np.zeros((ns, ns), dtype=np.float64)
    for ii, si in enumerate(shells):
        for jj, sj in enumerate(shells):
            d_mat[ii, jj] = sum(float(np.sum(d_ops[ax][np.ix_(si, sj)] ** 2)) for ax in range(3))
            q_mat[ii, jj] = sum(float(np.sum(q_ops[k][np.ix_(si, sj)] ** 2)) for k in range(9))
    return d_mat, q_mat, d_ops


def compute_inversion_parities(
    pos0: np.ndarray,
    s0: np.ndarray,
    vecs_r: np.ndarray,
    tol: float = 1e-6,
) -> tuple[np.ndarray, int]:
    """Compute exact 0-form spatial inversion parities on inversion-paired vertices."""
    tree = cKDTree(pos0)
    dists, inv_idx = tree.query(-pos0)
    inv_ok = dists < float(tol)
    n0 = len(pos0)
    cols = vecs_r[:n0]
    pars = np.empty(cols.shape[1], dtype=np.float64)
    for j in range(cols.shape[1]):
        v = cols[:, j]
        num = float(np.sum(s0[inv_ok] * v[inv_ok] * v[inv_idx[inv_ok]]))
        den = float(np.sum(s0[inv_ok] * (v[inv_ok] ** 2)))
        pars[j] = num / max(den, 1e-30)
    return pars, int(np.sum(inv_ok))


def deform_c20_d5d(v20: np.ndarray, eps: float) -> np.ndarray:
    """Apply exact volume-preserving 5-fold quadrupole strain (``I_h -> D_5d``) along ``u5``."""
    u5 = np.array([0.0, 1.0, PHI], dtype=np.float64) / math.sqrt(1.0 + PHI * PHI)
    ef = float(eps)
    v_par = (v20 @ u5)[:, None] * u5[None, :]
    v_perp = v20 - v_par
    return math.exp(2.0 * ef) * v_par + math.exp(-ef) * v_perp


class DodecahedralOpticsEndohedralEngine:
    r"""Unified engine for ``C_20`` quantum optics, endohedral ``1@C_20``, and ``4D G_u`` JT."""

    def __init__(self, r_sp: float = 4.3, sigma_max: float = 4.5, n_poles: int = 18) -> None:
        t0 = time.perf_counter()
        self.r_sp: float = float(r_sp)
        self.sigma_max: float = float(sigma_max)

        # Matched AKN & Cubic complexes for Full-KD (R=5.4) and 0-form (R=6.0)
        self.ak54: AKNHybridComplexWrapper = AKNHybridComplexWrapper(R_phys=C20_R_KD)
        self.cu54: MatchedCubicWhitneyBall = MatchedCubicWhitneyBall(
            R_phys=C20_R_KD, a_cub=self.ak54.a_equiv
        )
        self.ak60: AKNHybridComplexWrapper = AKNHybridComplexWrapper(R_phys=6.0)
        self.cu60: MatchedCubicWhitneyBall = MatchedCubicWhitneyBall(
            R_phys=6.0, a_cub=self.ak60.a_equiv
        )
        self.pos_all_ak54: np.ndarray = np.ascontiguousarray(self.ak54.eng.pos_all, dtype=np.float64)
        self.pos_all_cu54: np.ndarray = cubic_pos_all(self.cu54)
        self.r_all_ak54: np.ndarray = np.linalg.norm(self.pos_all_ak54, axis=1)

        # Canonical dodecahedron vertices & smooth empty cage union factor
        self.dod300: np.ndarray = dodecahedron_20_vertices(C20_R_CIRC_KD)
        self.dod320: np.ndarray = dodecahedron_20_vertices(3.20)
        self.u5: np.ndarray = np.array([0.0, 1.0, PHI], dtype=np.float64) / math.sqrt(1.0 + PHI * PHI)
        _, _, self.e1_p, self.e2_p = pentagon_5_vertices(1.0, 0.0)
        self.u3: np.ndarray = self.dod300[0] / float(np.linalg.norm(self.dod300[0]))

        self.mc_c20_ak54, self.neg_c20_ak54 = smooth_multicore_mass(
            self.ak54.cell_ctr, self.dod300, C20_R_CORE, C20_M_BULK, C20_WIDTH
        )
        self.mc_c20_cu54, self.neg_c20_cu54 = smooth_multicore_mass(
            self.cu54.cell_ctr, self.dod300, C20_R_CORE, C20_M_BULK, C20_WIDTH
        )
        om_cage = np.ones(self.ak54.N3, dtype=np.float64)
        for c in self.dod300:
            d = np.linalg.norm(self.ak54.cell_ctr - c[None, :], axis=1)
            om_cage *= 1.0 - 0.5 * (1.0 - np.tanh((d - C20_R_CORE) / C20_WIDTH))
        self._om_cage_ak54: np.ndarray = om_cage

        # Coupled Peierls U(1) Maxwell-KD engine + exterior SPD absorbing sponge (r > 4.3)
        self.mortar: FrustratedMortarComplex = FrustratedMortarComplex(R_phys=C20_R_KD)
        self.qed: CoupledMortarGapQED = CoupledMortarGapQED(
            self.mortar, self.mc_c20_ak54, n_poles=int(n_poles)
        )
        cx = self.mortar.cx
        gm = self.mortar.eng.geom
        r_cells = np.linalg.norm(cx.cell_ctr, axis=1)
        sig_u = np.maximum(0.0, (r_cells - self.r_sp) / (C20_R_KD - self.r_sp)) ** 2
        ii12, jj12 = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
        self.M1_sig: csc_matrix = (
            self.sigma_max
            * coo_matrix(
                (
                    (sig_u[:, None, None] * gm.M1_cells).ravel(),
                    (cx.cell_en[:, ii12].ravel(), cx.cell_en[:, jj12].ravel()),
                ),
                shape=(cx.N1, cx.N1),
                dtype=np.float64,
            )
        ).tocsc()
        d0_sig = (cx.d0T @ self.M1_sig).tocsr()
        self.lossless_v: np.ndarray = np.diff(d0_sig.indptr) == 0
        self.n_sponge_cells: int = int(np.sum(sig_u > 0.0))
        self.n_lossless_v: int = int(np.sum(self.lossless_v))

        # Cached empty AKN Full-KD C_20 spectrum for startup verification and D1B reuse
        self._c20_kd_ak_cache: tuple | None = None
        self.build_s: float = float(time.perf_counter() - t0)

    def solve_c20_kd_and_dipoles(
        self, mesh: str = "AKN"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
        """Solve empty Full-KD ``C_20`` (I2B params) and return 6x6 dipole/quadrupole matrices."""
        if mesh == "AKN":
            if self._c20_kd_ak_cache is not None:
                return self._c20_kd_ak_cache
            obj, mc, pall = self.ak54, self.mc_c20_ak54, self.pos_all_ak54
        elif mesh == "CUB":
            obj, mc, pall = self.cu54, self.mc_c20_cu54, self.pos_all_cu54
        else:
            raise ValueError(f"Unknown mesh: {mesh!r}")

        ev, vc, f0, f1, _, _ = solve_kd_multi(obj, mc, [1.08, 1.35, 1.60], [16, 28, 32])
        msk = (f0 > 0.25) & (f0 + f1 > 0.50)
        ev20 = ev[msk][:20]
        vc20 = vc[:, msk][:, :20]
        f0_20 = f0[msk][:20]
        assert len(ev20) == 20, f"Expected 20 C_20 KD modes on {mesh}, got {len(ev20)}"
        pars20, _ = compute_inversion_parities(obj.pos0, obj.s0, vc20)
        d_mat, q_mat, d_ops = compute_dipole_quadrupole_matrices(vc20, obj.M_flat, pall, C20_SHELLS)
        res = (ev20, vc20, f0_20, pars20, d_mat, q_mat, d_ops)
        if mesh == "AKN":
            self._c20_kd_ak_cache = res
        return res

    def solve_c20_0form_and_dipoles(
        self, mesh: str = "AKN"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Solve 0-form ``C_20`` (R=6.0, R_circ=3.20, V0=8.0, sig=0.72) and 6x6 dipole/quadrupole."""
        obj = self.ak60 if mesh == "AKN" else self.cu60
        pot = np.zeros(obj.N0, dtype=np.float64)
        inv_2s2 = 0.5 / (0.72 * 0.72)
        for c in self.dod320:
            pot -= 8.0 * np.exp(-inv_2s2 * np.sum((obj.pos0 - c[None, :]) ** 2, axis=1))
        ev, vc = solve_0form_schrodinger(obj, pot, k_eig=22)
        ev20 = ev[:20]
        vc20 = vc[:, :20]
        d_mat, q_mat, _ = compute_dipole_quadrupole_matrices(
            vc20, diags(obj.s0, format="csc"), obj.pos0, C20_SHELLS
        )
        return ev20, vc20, d_mat, q_mat

    def run_startup_audits(self) -> dict[str, float]:
        """Verify I2B reproduction, Peierls U(1) gauge, Noether continuity, poles, and det=1."""
        assert all(n == 7 for n in self.neg_c20_ak54), f"Expected neg=[7]*20, got {self.neg_c20_ak54}"
        ev20, vc20, _, _, _, _, _ = self.solve_c20_kd_and_dipoles("AKN")
        hg_sp = float(ev20[8] - ev20[4])
        gu_sp = float(ev20[12] - ev20[9])
        assert hg_sp < 0.006, f"I2B Hg spread mismatch: {hg_sp:.5f}"
        assert gu_sp < 0.005, f"I2B Gu spread mismatch: {gu_sp:.5f}"
        assert abs(float(ev20[0]) - 1.13648) < 1e-4

        # Verify lab-frame eigenvector transfer into CoupledMortarGapQED
        psi_ag_c = self.ak54.S_phase * vc20[:, 0]
        ops0 = self.qed.build_ops(np.zeros(self.mortar.N1, dtype=np.float64), 0.0)
        pt0 = self.qed.to_tilde_zero(psi_ag_c)
        psi_back = self.qed._apply_S(ops0, pt0)
        e_qed = float(np.real(np.vdot(psi_back, self.qed._apply_HM(ops0, psi_back))))
        transfer_err = abs(e_qed - float(ev20[0]))
        assert transfer_err < 1e-8, f"Lab-frame eigenstate transfer error: {transfer_err:.3e}"

        qa = self.qed.audit_gauge_and_noether(q_test=0.65)
        assert qa["gauge_cov_err"] < 1e-15, f"Gauge cov error: {qa['gauge_cov_err']:.3e}"
        assert qa["continuity_err"] < 1e-15, f"Continuity error: {qa['continuity_err']:.3e}"
        assert qa["pole_rel_err"] < 1e-13, f"Pole error: {qa['pole_rel_err']:.3e}"

        # Exact volume preservation of deform_c20_d5d
        eye_def = deform_c20_d5d(np.eye(3, dtype=np.float64), 0.075)
        det_err = abs(float(np.linalg.det(eye_def)) - 1.0)
        assert det_err < 1e-14, f"Strain det != 1: err={det_err:.3e}"

        return {
            "I2B_Ag_E": float(ev20[0]),
            "I2B_Hg_spread": hg_sp,
            "I2B_Gu_spread": gu_sp,
            "qed_transfer_err": float(transfer_err),
            "pole_rel_err": float(qa["pole_rel_err"]),
            "gauge_cov_err": float(qa["gauge_cov_err"]),
            "continuity_err": float(qa["continuity_err"]),
            "noether_fd_err": float(qa["noether_fd_err"]),
            "strain_det_err": float(det_err),
        }

    def run_c20_live_optics(
        self,
        psi0_complex: np.ndarray,
        q: float = 1.0,
        T_end: float = 12.0,
        dt: float = 0.10,
        sample_every: int = 2,
        pt_exc: np.ndarray | None = None,
    ) -> dict[str, object]:
        """Run self-consistent Peierls U(1) Maxwell-KD evolution with SPD exterior sponge."""
        t0 = time.perf_counter()
        cx = self.mortar.cx
        qed = self.qed
        qf = float(q)
        dt_f = float(dt)
        n_steps = int(round(float(T_end) / dt_f))

        lu_d = splu((cx.M1 + 0.5 * dt_f * self.M1_sig).tocsc(), permc_spec="COLAMD")
        m1_m = (cx.M1 - 0.5 * dt_f * self.M1_sig).tocsr()
        pt = qed.to_tilde_zero(psi0_complex)
        a_vec = np.zeros(cx.N1, dtype=np.float64)
        e_vec = np.zeros(cx.N1, dtype=np.float64)
        rho0 = qed.local_charge(pt, qf)
        p0_vec = np.array(
            [float(np.sum((np.abs(pt) ** 2) * self.pos_all_ak54[:, ax])) for ax in range(3)],
            dtype=np.float64,
        )
        e_abs = 0.0
        h0 = qed.energies(pt, a_vec, e_vec, qf)["E_tot"]

        rows: list[dict[str, float]] = []
        max_erad = max_emag = max_p = max_dp = max_g = max_db = max_dn = max_dE = 0.0

        for st in range(n_steps + 1):
            t = st * dt_f
            m1e = cx.M1 @ e_vec
            b2 = cx.d1 @ a_vec
            e_el = 0.5 * float(np.dot(e_vec, m1e))
            e_mg = 0.5 * float(np.dot(b2, cx.M2 @ b2))
            e_em = e_el + e_mg
            e_rad = e_em + e_abs
            p_vec = np.array(
                [float(np.sum((np.abs(pt) ** 2) * self.pos_all_ak54[:, ax])) for ax in range(3)],
                dtype=np.float64,
            )
            p_mag = float(np.linalg.norm(p_vec))
            dp_mag = float(np.linalg.norm(p_vec - p0_vec))
            g_vec = -(cx.d0T @ m1e) - (qed.local_charge(pt, qf) - rho0)
            g_err = float(np.max(np.abs(g_vec[self.lossless_v])))
            divb = float(np.max(np.abs(cx.d2 @ b2)))
            dn = abs(float(np.real(np.vdot(pt, pt))) - 1.0)

            max_erad = max(max_erad, e_rad)
            max_emag = max(max_emag, e_mg)
            max_p = max(max_p, p_mag)
            max_dp = max(max_dp, dp_mag)
            max_g = max(max_g, g_err)
            max_db = max(max_db, divb)
            max_dn = max(max_dn, dn)

            if (st % sample_every == 0) or (st == n_steps):
                ops_c = qed.build_ops(a_vec, qf)
                psi_c = qed._apply_S(ops_c, pt)
                e_kd = float(np.real(np.vdot(psi_c, qed._apply_HM(ops_c, psi_c))))
                e_led = e_kd + e_em + e_abs
                max_dE = max(max_dE, abs(e_led - h0))
                p_exc = float(abs(np.vdot(pt_exc, pt)) ** 2) if pt_exc is not None else 0.0
                rows.append(
                    {
                        "step": float(st),
                        "t": float(t),
                        "E_elec": e_el,
                        "E_mag": e_mg,
                        "E_em": e_em,
                        "E_abs": e_abs,
                        "E_rad": e_rad,
                        "E_kd": e_kd,
                        "E_ledger": e_led,
                        "p_mag": p_mag,
                        "dp_mag": dp_mag,
                        "P_exc": p_exc,
                        "norm_drift": dn,
                        "div_B_max": divb,
                        "gauss_err": g_err,
                    }
                )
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

            jd = qed.exact_noether_current(ops, ah, qf, 0.5 * (pt + pt_np1))
            e_new = lu_d.solve(m1_m @ e_vec + dt_f * (qed.CC @ ah - jd))
            e_mid = 0.5 * (e_vec + e_new)
            e_abs += dt_f * float(e_mid @ (self.M1_sig @ e_mid))
            e_vec = e_new
            a_vec = ah - 0.5 * dt_f * e_vec
            pt = pt_np1

        return {
            "rows": rows,
            "max_E_rad": max_erad,
            "max_E_mag": max_emag,
            "E_rad_end": float(rows[-1]["E_rad"]),
            "E_abs_end": float(rows[-1]["E_abs"]),
            "max_p": max_p,
            "max_dp": max_dp,
            "max_gauss_err": max_g,
            "max_div_B": max_db,
            "max_norm_drift": max_dn,
            "max_dE_ledger": max_dE,
            "elapsed_s": float(time.perf_counter() - t0),
        }

    def build_endohedral_m_and_steric(
        self,
        guest_center: np.ndarray | tuple[float, float, float],
        r_guest: float,
        A_rep: float = 0.06,
        lam_rep: float = 0.28,
    ) -> tuple[np.ndarray, float, float]:
        """Build 21-core smooth ``1@C_20`` mass field and pairwise guest-cage steric energy."""
        cg = np.asarray(guest_center, dtype=np.float64)
        rg = float(r_guest)
        if rg <= 0.0:
            return self.mc_c20_ak54.copy(), 0.0, float(np.min(np.linalg.norm(self.dod300 - cg[None, :], axis=1)))
        d_g = np.linalg.norm(self.ak54.cell_ctr - cg[None, :], axis=1)
        f_g = 0.5 * (1.0 - np.tanh((d_g - rg) / C20_WIDTH))
        m_c = C20_M_BULK * (2.0 * self._om_cage_ak54 * (1.0 - f_g) - 1.0)

        dists = np.linalg.norm(self.dod300 - cg[None, :], axis=1)
        d_rep = C20_R_CORE + rg
        v_steric = float(np.sum(float(A_rep) * np.exp(-(dists - d_rep) / float(lam_rep))))
        return m_c, v_steric, float(np.min(dists))

    def mode_core_cage_weights(self, evecs_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(W_core, W_cage)`` for ``r < 1.65`` and ``1.8 < r < 4.2``."""
        m_core = self.r_all_ak54 < 1.65
        m_cage = (self.r_all_ak54 > 1.8) & (self.r_all_ak54 < 4.2)
        mv = self.ak54.M_flat @ evecs_r
        dens = evecs_r * mv
        return np.sum(dens[m_core], axis=0), np.sum(dens[m_cage], axis=0)
