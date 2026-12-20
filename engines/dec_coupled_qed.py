r"""Phase 11A engine: Live coupled Maxwell-Kahler-Dirac QED on the AKN DEC complex."""

from __future__ import annotations

import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix, diags

from core.cochain_akn import AKNCochainComplex


def _jacobi_pcg(
    mat: csr_matrix,
    rhs: np.ndarray,
    tol: float = 1e-13,
    max_iter: int = 3000,
) -> tuple[np.ndarray, int]:
    """Solve real SPD linear system ``mat @ x = rhs`` via Jacobi-preconditioned CG."""
    n = rhs.shape[0]
    inv_diag = 1.0 / np.maximum(mat.diagonal(), 1e-30)
    x = np.zeros(n, dtype=np.float64)
    r = np.asarray(rhs, dtype=np.float64).copy()
    z = inv_diag * r
    p = z.copy()
    rz_old = float(np.dot(r, z))
    b_norm = max(float(np.linalg.norm(r)), 1e-30)
    tol_abs = float(tol) * b_norm
    for it in range(1, max_iter + 1):
        ap = mat.dot(p)
        denom = float(np.dot(p, ap))
        if denom <= 0.0:
            return x, it - 1
        alpha = rz_old / denom
        x += alpha * p
        r -= alpha * ap
        if float(np.linalg.norm(r)) <= tol_abs:
            return x, it
        z = inv_diag * r
        rz_new = float(np.dot(r, z))
        p = z + (rz_new / rz_old) * p
        rz_old = rz_new
    return x, max_iter


class CoupledMaxwellKDEngine:
    r"""Symplectic Maxwell-Kahler-Dirac classical QED engine on ``AKNCochainComplex``.

    Couples live 1-cochain Maxwell fields $(A_e(t), E_e(t))$ directly to one or
    more Kahler-Dirac spinors $\Psi_\alpha \in C^0 \oplus C^1 \oplus C^2 \oplus C^3$
    via the exact variational Noether current $J_{\mathrm{dual}, e} = -\partial H_f / \partial A_e$,
    with zero FFTs, zero divergence cleaning, and zero hardcoded pair forces.
    """

    def __init__(self, cx: AKNCochainComplex) -> None:
        self.cx: AKNCochainComplex = cx
        self.N0: int = cx.N0
        self.N1: int = cx.N1
        self.N2: int = cx.N2
        self.N3: int = cx.N3
        self.N_tot: int = self.N0 + self.N1 + self.N2 + self.N3

        self.s0h: np.ndarray = np.sqrt(cx.star0)
        self.s0ih: np.ndarray = 1.0 / self.s0h
        self.s1h: np.ndarray = np.sqrt(cx.star1)
        self.s1ih: np.ndarray = 1.0 / self.s1h
        self.s2h: np.ndarray = np.sqrt(cx.star2)
        self.s2ih: np.ndarray = 1.0 / self.s2h
        self.s3h: np.ndarray = np.sqrt(cx.star3)
        self.inv_s1: np.ndarray = 1.0 / cx.star1

        self.gamma: np.ndarray = np.ascontiguousarray(
            np.concatenate(
                [
                    np.ones(self.N0, dtype=np.float64),
                    -np.ones(self.N1, dtype=np.float64),
                    np.ones(self.N2, dtype=np.float64),
                    -np.ones(self.N3, dtype=np.float64),
                ]
            ),
            dtype=np.float64,
        )
        self.pos_all: np.ndarray = np.ascontiguousarray(
            np.vstack([cx.pos0, cx.edge_mid, cx.f_ctr, cx.cell_ctr]), dtype=np.float64
        )
        self._e_ar: np.ndarray = np.arange(self.N1, dtype=np.int32)
        self._f_ar: np.ndarray = np.arange(self.N2, dtype=np.int32)
        self._c_ar: np.ndarray = np.arange(self.N3, dtype=np.int32)

        # Scalar Hodge-normalized coboundary weights
        self.e_i: np.ndarray = cx.edges[:, 0]
        self.e_j: np.ndarray = cx.edges[:, 1]
        self.c0_i: np.ndarray = self.s1h * self.s0ih[self.e_i]
        self.c0_j: np.ndarray = self.s1h * self.s0ih[self.e_j]

        fe = cx.face_edges
        self.fe_va: np.ndarray = fe[:, 0]
        self.fe_ab: np.ndarray = fe[:, 1]
        self.fe_ba: np.ndarray = fe[:, 2]
        self.fe_vb: np.ndarray = fe[:, 3]
        self.c1_va: np.ndarray = self.s2h * self.s1ih[self.fe_va]
        self.c1_ab: np.ndarray = self.s2h * self.s1ih[self.fe_ab]
        self.c1_ba: np.ndarray = self.s2h * self.s1ih[self.fe_ba]
        self.c1_vb: np.ndarray = self.s2h * self.s1ih[self.fe_vb]

        cf = cx.cell_faces
        ca = cx.cell_anchor_edges
        sgn = cx.cell_orient
        self.cf: np.ndarray = cf
        self.ca: np.ndarray = ca
        self.sgn: np.ndarray = sgn
        self.c2_abc: np.ndarray = sgn * self.s3h * self.s2ih[cf[:, 0]]
        self.c2_vbc: np.ndarray = sgn * self.s3h * self.s2ih[cf[:, 1]]
        self.c2_bac: np.ndarray = sgn * self.s3h * self.s2ih[cf[:, 2]]
        self.c2_vac: np.ndarray = sgn * self.s3h * self.s2ih[cf[:, 3]]
        self.c2_cab: np.ndarray = sgn * self.s3h * self.s2ih[cf[:, 4]]
        self.c2_vab: np.ndarray = sgn * self.s3h * self.s2ih[cf[:, 5]]

        # Maxwell curl-curl & free 0-form Laplacian
        self.CC: csr_matrix = (cx.d1.T @ diags(cx.star2) @ cx.d1).tocsr()
        self.td0_free: csr_matrix = (diags(self.s1h) @ cx.d0 @ diags(self.s0ih)).tocsr()
        self.D0_free: csr_matrix = (self.td0_free.T @ self.td0_free).tocsr()

        # Interior Coulomb Poisson operator (r0 <= max(r0) - 1.0)
        r0 = np.linalg.norm(cx.pos0, axis=1)
        self.int0: np.ndarray = np.where(r0 <= float(np.max(r0)) - 1.0)[0]
        d0_int = cx.d0[:, self.int0].tocsr()
        self.L0_int: csr_matrix = (d0_int.T @ diags(cx.star1) @ d0_int).tocsr()

    def build_K_A(self, A_1: np.ndarray, q: float) -> csr_matrix:
        """Assemble Hermitian massless gauged Kahler-Dirac matrix ``K_A = i(td_A - td_A^H)``."""
        u_inv = np.exp(-1j * float(q) * np.asarray(A_1, dtype=np.float64))

        td0 = coo_matrix(
            (
                np.concatenate([-self.c0_i.astype(np.complex128), self.c0_j * u_inv]),
                (
                    np.concatenate([self._e_ar, self._e_ar]),
                    np.concatenate([self.e_i, self.e_j]),
                ),
            ),
            shape=(self.N1, self.N0),
        ).tocsr()

        td1 = coo_matrix(
            (
                np.concatenate(
                    [
                        self.c1_va.astype(np.complex128),
                        self.c1_ab * u_inv[self.fe_va],
                        -self.c1_ba * u_inv[self.fe_vb],
                        -self.c1_vb.astype(np.complex128),
                    ]
                ),
                (
                    np.concatenate([self._f_ar] * 4),
                    np.concatenate([self.fe_va, self.fe_ab, self.fe_ba, self.fe_vb]),
                ),
            ),
            shape=(self.N2, self.N1),
        ).tocsr()

        ca = self.ca
        cf = self.cf
        td2 = coo_matrix(
            (
                np.concatenate(
                    [
                        self.c2_abc * u_inv[ca[:, 0]],
                        -self.c2_vbc.astype(np.complex128),
                        -self.c2_bac * u_inv[ca[:, 1]],
                        self.c2_vac.astype(np.complex128),
                        self.c2_cab * u_inv[ca[:, 2]],
                        -self.c2_vab.astype(np.complex128),
                    ]
                ),
                (
                    np.concatenate([self._c_ar] * 6),
                    np.concatenate([cf[:, k] for k in range(6)]),
                ),
            ),
            shape=(self.N3, self.N2),
        ).tocsr()

        k_a = (
            1j
            * bmat(
                [
                    [None, -td0.conj().T, None, None],
                    [td0, None, -td1.conj().T, None],
                    [None, td1, None, -td2.conj().T],
                    [None, None, td2, None],
                ],
                format="csr",
            )
        ).tocsr()
        return k_a

    def local_charge(self, psi: np.ndarray, q: float) -> np.ndarray:
        """Compute basepoint-anchored local vertex charge density ``rho_v``."""
        rho = np.zeros(self.N0, dtype=np.float64)
        qf = float(q)
        if qf != 0.0:
            np.add.at(rho, self.cx.base_all, qf * (np.abs(psi) ** 2))
        return rho

    def noether_current_dual(self, psi: np.ndarray, A_1: np.ndarray, q: float) -> np.ndarray:
        """Compute exact variational Noether dual current ``J_dual = -dH_ferm / dA``."""
        qf = float(q)
        if qf == 0.0:
            return np.zeros(self.N1, dtype=np.float64)
        n0, n1, n2 = self.N0, self.N1, self.N2
        p0 = psi[:n0]
        p1 = psi[n0 : n0 + n1]
        p2 = psi[n0 + n1 : n0 + n1 + n2]
        p3 = psi[n0 + n1 + n2 :]

        acc = np.conj(p1) * (self.c0_j * p0[self.e_j])
        np.add.at(acc, self.fe_va, np.conj(p2) * (self.c1_ab * p1[self.fe_ab]))
        np.add.at(acc, self.fe_vb, -np.conj(p2) * (self.c1_ba * p1[self.fe_ba]))
        np.add.at(acc, self.ca[:, 0], np.conj(p3) * (self.c2_abc * p2[self.cf[:, 0]]))
        np.add.at(acc, self.ca[:, 1], -np.conj(p3) * (self.c2_bac * p2[self.cf[:, 2]]))
        np.add.at(acc, self.ca[:, 2], np.conj(p3) * (self.c2_cab * p2[self.cf[:, 4]]))

        u_inv = np.exp(-1j * qf * np.asarray(A_1, dtype=np.float64))
        return -2.0 * qf * np.real(u_inv * acc)

    def solve_coulomb_E(self, rho_0: np.ndarray, tol: float = 1e-13) -> np.ndarray:
        """Solve interior Poisson equation for initial electrostatic 1-form ``E_0``."""
        phi_int, _ = _jacobi_pcg(self.L0_int, rho_0[self.int0], tol=tol, max_iter=3000)
        phi = np.zeros(self.N0, dtype=np.float64)
        phi[self.int0] = phi_int
        return -self.cx.d0.dot(phi)

    def solve_midpoint_psi(
        self,
        psi_n: np.ndarray,
        K_A: csr_matrix,
        m_val: float,
        dt: float,
        tol: float = 1e-13,
        max_iter: int = 35,
    ) -> tuple[np.ndarray, int]:
        """Solve unitary implicit midpoint equation via normal-equation SPD CG."""
        dt_f = float(dt)
        h = 0.5 * dt_f
        h2 = h * h
        m_f = float(m_val)

        def apply_h(v: np.ndarray) -> np.ndarray:
            return K_A.dot(v) + m_f * (self.gamma * v)

        def apply_m(v: np.ndarray) -> np.ndarray:
            u = apply_h(v)
            return v + h2 * apply_h(u)

        hv = apply_h(psi_n)
        h2v = apply_h(hv)
        rhs = psi_n - 2j * h * hv - h2 * h2v
        x = psi_n - 1j * dt_f * hv

        r = rhs - apply_m(x)
        p = r.copy()
        rs_old = float(np.real(np.vdot(r, r)))
        rhs_n2 = max(float(np.real(np.vdot(rhs, rhs))), 1e-30)
        tol2 = (tol * tol) * rhs_n2
        it = 0
        while it < max_iter and rs_old > tol2:
            ap = apply_m(p)
            denom = float(np.real(np.vdot(p, ap)))
            if denom <= 0.0:
                break
            alpha = rs_old / denom
            x = x + alpha * p
            r = r - alpha * ap
            rs_new = float(np.real(np.vdot(r, r)))
            it += 1
            if rs_new <= tol2:
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new
        return x, it

    def step_multi(
        self,
        psis: list[np.ndarray],
        qs: list[float] | tuple[float, ...],
        ms: list[float] | tuple[float, ...],
        A: np.ndarray,
        E: np.ndarray,
        dt: float,
    ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, float]:
        """Advance multi-fermion + shared Maxwell state by one Strang-midpoint step."""
        dt_f = float(dt)
        a_half = A - 0.5 * dt_f * E
        j_tot = np.zeros(self.N1, dtype=np.float64)
        new_psis: list[np.ndarray] = []
        cg_tot = 0
        k_cache: dict[float, csr_matrix] = {}

        for psi, q, m in zip(psis, qs, ms):
            qf = float(q)
            if qf not in k_cache:
                k_cache[qf] = self.build_K_A(a_half, qf)
            psi_new, it = self.solve_midpoint_psi(psi, k_cache[qf], float(m), dt_f)
            cg_tot += it
            if qf != 0.0:
                psi_mid = 0.5 * (psi + psi_new)
                j_tot += self.noether_current_dual(psi_mid, a_half, qf)
            new_psis.append(psi_new)

        e_new = E + dt_f * self.inv_s1 * (self.CC.dot(a_half) - j_tot)
        a_new = a_half - 0.5 * dt_f * e_new
        mean_cg = float(cg_tot) / max(len(psis), 1)
        return new_psis, a_new, e_new, mean_cg

    def energies_multi(
        self,
        psis: list[np.ndarray],
        qs: list[float] | tuple[float, ...],
        ms: list[float] | tuple[float, ...],
        A: np.ndarray,
        E: np.ndarray,
    ) -> tuple[float, float, float, float]:
        """Compute electric, magnetic, fermion, and total coupled energy."""
        h_e = 0.5 * float(np.sum(self.cx.star1 * (E * E)))
        b_2 = self.cx.d1.dot(A)
        h_b = 0.5 * float(np.sum(self.cx.star2 * (b_2 * b_2)))
        h_f = 0.0
        k_cache: dict[float, csr_matrix] = {}
        for psi, q, m in zip(psis, qs, ms):
            qf = float(q)
            if qf not in k_cache:
                k_cache[qf] = self.build_K_A(A, qf)
            h_psi = k_cache[qf].dot(psi) + float(m) * (self.gamma * psi)
            h_f += float(np.real(np.vdot(psi, h_psi)))
        return h_e, h_b, h_f, h_e + h_b + h_f

    def make_packet(
        self,
        k_vec: list[float] | np.ndarray,
        m_val: float,
        x0: list[float] | np.ndarray,
        sigma: float = 1.4,
        n_dress: int = 3,
        pure_even: bool = False,
    ) -> np.ndarray:
        """Build localized Gaussian Kahler-Dirac packet (pure-even or positive-energy dressed)."""
        kv = np.asarray(k_vec, dtype=np.float64)
        ctr = np.asarray(x0, dtype=np.float64)
        dr = self.cx.pos0 - ctr[None, :]
        r2 = np.sum(dr * dr, axis=1)
        p0 = self.s0h * np.exp(-0.5 * r2 / (sigma * sigma)) * np.exp(1j * (dr @ kv))
        for _ in range(n_dress):
            p0 = p0 - 0.045 * self.D0_free.dot(p0)
        p0 /= float(np.linalg.norm(p0))

        psi = np.zeros(self.N_tot, dtype=np.complex128)
        psi[: self.N0] = p0
        if not pure_even:
            td0_p0 = self.td0_free.dot(p0)
            p_eff = float(np.linalg.norm(td0_p0))
            m_f = float(m_val)
            e_eff = float(np.sqrt(p_eff * p_eff + m_f * m_f))
            psi[self.N0 : self.N0 + self.N1] = 1j * td0_p0 / (e_eff + m_f)
            psi /= float(np.linalg.norm(psi))
        return psi

    def audit_invariants_and_reversibility(
        self,
        q_run: float = 2.0,
        m_run: float = 0.65,
        dt: float = 0.08,
        n_fwd: int = 80,
    ) -> dict[str, float]:
        """Exp 11A-1: verify Noether FD agreement, Gauss continuity, div(B)=0, & reversibility."""
        cx = self.cx
        rng = np.random.default_rng(111)
        a_test = 0.25 * rng.standard_normal(self.N1)
        psi_test = rng.standard_normal(self.N_tot) + 1j * rng.standard_normal(self.N_tot)
        psi_test /= float(np.linalg.norm(psi_test))

        j_an = self.noether_current_dual(psi_test, a_test, q_run)
        edges_chk = rng.choice(self.N1, size=12, replace=False)
        eps = 1e-6
        noether_fd_err = 0.0
        for e in edges_chk:
            a_p = a_test.copy()
            a_p[e] += eps
            a_m = a_test.copy()
            a_m[e] -= eps
            k_p = self.build_K_A(a_p, q_run)
            k_m = self.build_K_A(a_m, q_run)
            # m Gamma is A-independent; differencing <K_A> avoids mass-term cancellation
            h_p = float(np.real(np.vdot(psi_test, k_p.dot(psi_test))))
            h_m = float(np.real(np.vdot(psi_test, k_m.dot(psi_test))))
            j_fd = -(h_p - h_m) / (2.0 * eps)
            rel_err = abs(j_an[e] - j_fd) / max(abs(j_fd), 1e-12)
            noether_fd_err = max(noether_fd_err, rel_err)

        psi0 = self.make_packet([0.8, 0.0, 0.0], m_run, [0.0, 0.0, 0.0], sigma=1.4, n_dress=0, pure_even=True)
        rho0 = self.local_charge(psi0, q_run)
        e0 = self.solve_coulomb_E(rho0)
        a0 = np.zeros(self.N1, dtype=np.float64)
        g0_all = -cx.d0.T.dot(cx.star1 * e0) - rho0
        he0, _, hf0, htot0 = self.energies_multi([psi0], (q_run,), (m_run,), a0, e0)

        psi, a_cur, e_cur = psi0.copy(), a0.copy(), e0.copy()
        cg_counts: list[float] = []
        max_gauss_int = float(np.max(np.abs(g0_all[self.int0])))
        max_gauss_drift_all = 0.0
        max_div_b = 0.0
        max_dnorm = 0.0
        peak_hb = 0.0
        max_dhf = 0.0
        max_dhtot = 0.0

        for _ in range(n_fwd):
            [psi], a_cur, e_cur, cg = self.step_multi([psi], (q_run,), (m_run,), a_cur, e_cur, dt)
            cg_counts.append(cg)
            rho = self.local_charge(psi, q_run)
            g_all = -cx.d0.T.dot(cx.star1 * e_cur) - rho
            max_gauss_int = max(max_gauss_int, float(np.max(np.abs(g_all[self.int0]))))
            max_gauss_drift_all = max(max_gauss_drift_all, float(np.max(np.abs(g_all - g0_all))))
            max_div_b = max(max_div_b, float(np.max(np.abs(cx.d2.dot(cx.d1.dot(a_cur))))))
            max_dnorm = max(max_dnorm, abs(float(np.linalg.norm(psi) ** 2) - 1.0))
            _, hb, hf, htot = self.energies_multi([psi], (q_run,), (m_run,), a_cur, e_cur)
            peak_hb = max(peak_hb, hb)
            max_dhf = max(max_dhf, abs(hf - hf0))
            max_dhtot = max(max_dhtot, abs(htot - htot0))

        for _ in range(n_fwd):
            [psi], a_cur, e_cur, _ = self.step_multi([psi], (q_run,), (m_run,), a_cur, e_cur, -dt)

        return {
            "N0": float(self.N0),
            "N1": float(self.N1),
            "N2": float(self.N2),
            "N3": float(self.N3),
            "N_tot": float(self.N_tot),
            "noether_fd_err": float(noether_fd_err),
            "mean_cg_iters": float(np.mean(cg_counts)),
            "max_gauss_int": float(max_gauss_int),
            "max_gauss_drift_all": float(max_gauss_drift_all),
            "max_divB": float(max_div_b),
            "max_dNorm": float(max_dnorm),
            "HE0": float(he0),
            "peak_HB": float(peak_hb),
            "max_dHf": float(max_dhf),
            "max_dHtot": float(max_dhtot),
            "rel_dHtot": float(max_dhtot / max(abs(htot0), 1e-30)),
            "rev_psi": float(np.linalg.norm(psi - psi0)),
            "rev_A": float(np.linalg.norm(a_cur - a0)),
            "rev_E": float(np.linalg.norm(e_cur - e0)),
        }

    def audit_larmor_radiation(
        self,
        q_list: tuple[float, ...] = (0.25, 0.50, 1.00, 1.50, 2.00),
        m_rad: float = 0.85,
        dt: float = 0.08,
        n_steps: int = 65,
    ) -> dict[str, object]:
        """Exp 11A-2: measure live dipole radiation, energy balance, and Larmor q^2 scaling."""
        cx = self.cx
        psi_rad0 = self.make_packet([0.0, 0.0, 0.85], m_rad, [0.0, 0.0, 0.0], sigma=1.4, n_dress=3, pure_even=True)
        far_mask = (cx.r_f >= 3.8) & (cx.r_f <= 7.5)
        eq_mask = np.abs(cx.f_ctr[:, 2]) < 0.85

        rows_larmor: list[dict[str, float]] = []
        ts_q2: list[dict[str, float]] = []
        snap_q2: dict[str, np.ndarray | float] = {}
        hb_peaks: list[float] = []
        hb_fars: list[float] = []

        for qv in q_list:
            qf = float(qv)
            rho0 = self.local_charge(psi_rad0, qf)
            e_cur = self.solve_coulomb_E(rho0)
            a_cur = np.zeros(self.N1, dtype=np.float64)
            psi = psi_rad0.copy()
            he0, hb0, hf0, htot0 = self.energies_multi([psi], (qf,), (m_rad,), a_cur, e_cur)

            if abs(qf - 2.0) < 1e-12:
                ts_q2.append(
                    {
                        "t": 0.0,
                        "H_E": he0,
                        "H_B": hb0,
                        "H_ferm": hf0,
                        "H_tot": htot0,
                        "dH_E": 0.0,
                        "dH_B": 0.0,
                        "dH_ferm": 0.0,
                        "dH_tot": 0.0,
                    }
                )

            pk_hb = 0.0
            pk_far = 0.0
            max_dhtot = 0.0
            max_dhf = 0.0
            for step in range(1, n_steps + 1):
                [psi], a_cur, e_cur, _ = self.step_multi([psi], (qf,), (m_rad,), a_cur, e_cur, dt)
                he, hb, hf, htot = self.energies_multi([psi], (qf,), (m_rad,), a_cur, e_cur)
                b_2 = cx.d1.dot(a_cur)
                hb_far = 0.5 * float(np.sum(cx.star2[far_mask] * (b_2[far_mask] ** 2)))
                pk_hb = max(pk_hb, hb)
                pk_far = max(pk_far, hb_far)
                max_dhtot = max(max_dhtot, abs(htot - htot0))
                max_dhf = max(max_dhf, abs(hf - hf0))

                if abs(qf - 2.0) < 1e-12:
                    ts_q2.append(
                        {
                            "t": step * float(dt),
                            "H_E": he,
                            "H_B": hb,
                            "H_ferm": hf,
                            "H_tot": htot,
                            "dH_E": he - he0,
                            "dH_B": hb - hb0,
                            "dH_ferm": hf - hf0,
                            "dH_tot": htot - htot0,
                        }
                    )
                    if step == 60:
                        b_mag = np.abs(b_2[eq_mask]) / cx.A_f
                        snap_q2 = {
                            "fx": cx.f_ctr[eq_mask, 0].copy(),
                            "fy": cx.f_ctr[eq_mask, 1].copy(),
                            "B_mag": b_mag.copy(),
                            "t_snap": float(step * dt),
                        }

            hb_peaks.append(pk_hb)
            hb_fars.append(pk_far)
            rows_larmor.append(
                {
                    "q": qf,
                    "H_B_peak": pk_hb,
                    "H_B_peak_over_q2": pk_hb / (qf * qf),
                    "H_B_far": pk_far,
                    "H_B_far_over_q2": pk_far / (qf * qf),
                    "max_dHf": max_dhf,
                    "max_dHtot": max_dhtot,
                    "dHtot_over_dHf": max_dhtot / max(max_dhf, 1e-30),
                }
            )

        q_fit = np.asarray(q_list[:4], dtype=np.float64)
        p_larmor_peak = float(np.polyfit(np.log(q_fit), np.log(np.asarray(hb_peaks[:4])), 1)[0])
        p_larmor_far = float(np.polyfit(np.log(q_fit), np.log(np.asarray(hb_fars[:4])), 1)[0])

        q2_row = next(r for r in rows_larmor if abs(r["q"] - 2.0) < 1e-12)
        return {
            "rows_larmor": rows_larmor,
            "ts_q2": ts_q2,
            "snap_q2": snap_q2,
            "p_larmor_peak": p_larmor_peak,
            "p_larmor_far": p_larmor_far,
            "q2_HB_peak": float(q2_row["H_B_peak"]),
            "q2_HB_far": float(q2_row["H_B_far"]),
            "q2_dHf": float(q2_row["max_dHf"]),
            "q2_dHtot": float(q2_row["max_dHtot"]),
            "q2_dHtot_over_dHf": float(q2_row["dHtot_over_dHf"]),
        }

    def audit_two_fermion_coulomb(
        self,
        q_2b: float = 3.5,
        m_val: float = 0.80,
        dt: float = 0.08,
        n_steps: int = 70,
    ) -> dict[str, object]:
        """Exp 11A-3: live two-fermion Coulomb repulsion & attraction via shared (A, E)."""
        cx = self.cx
        p1_0 = self.make_packet([0.0, 0.0, 0.0], m_val, [-2.0, 0.0, 0.0], sigma=1.15, n_dress=3, pure_even=False)
        p2_0 = self.make_packet([0.0, 0.0, 0.0], m_val, [+2.0, 0.0, 0.0], sigma=1.15, n_dress=3, pure_even=False)
        x_all = self.pos_all[:, 0]

        configs: tuple[tuple[str, tuple[float, float]], ...] = (
            ("free_00", (0.0, 0.0)),
            ("repulsive_pp", (float(q_2b), float(q_2b))),
            ("attractive_pm", (float(q_2b), -float(q_2b))),
        )
        t_arr = np.arange(n_steps + 1, dtype=np.float64) * float(dt)
        sep_map: dict[str, np.ndarray] = {}
        stats: dict[str, dict[str, float]] = {}

        for name, qpair in configs:
            p1, p2 = p1_0.copy(), p2_0.copy()
            rho0 = self.local_charge(p1, qpair[0]) + self.local_charge(p2, qpair[1])
            e_cur = (
                self.solve_coulomb_E(rho0)
                if any(abs(q) > 0.0 for q in qpair)
                else np.zeros(self.N1, dtype=np.float64)
            )
            a_cur = np.zeros(self.N1, dtype=np.float64)
            he0, _, hf0, htot0 = self.energies_multi([p1, p2], qpair, (m_val, m_val), a_cur, e_cur)

            seps = np.empty(n_steps + 1, dtype=np.float64)
            seps[0] = float(np.sum((np.abs(p2) ** 2) * x_all) - np.sum((np.abs(p1) ** 2) * x_all))
            max_g_int = 0.0
            max_dhtot = 0.0
            he_fin, hb_fin, hf_fin = he0, 0.0, hf0

            for step in range(1, n_steps + 1):
                [p1, p2], a_cur, e_cur, _ = self.step_multi([p1, p2], qpair, (m_val, m_val), a_cur, e_cur, dt)
                seps[step] = float(np.sum((np.abs(p2) ** 2) * x_all) - np.sum((np.abs(p1) ** 2) * x_all))
                rho = self.local_charge(p1, qpair[0]) + self.local_charge(p2, qpair[1])
                g_all = -cx.d0.T.dot(cx.star1 * e_cur) - rho
                max_g_int = max(max_g_int, float(np.max(np.abs(g_all[self.int0]))))
                he_fin, hb_fin, hf_fin, htot = self.energies_multi([p1, p2], qpair, (m_val, m_val), a_cur, e_cur)
                max_dhtot = max(max_dhtot, abs(htot - htot0))

            sep_map[name] = seps
            stats[name] = {
                "sep_0": float(seps[0]),
                "sep_T": float(seps[-1]),
                "H_E0": float(he0),
                "H_ET": float(he_fin),
                "H_BT": float(hb_fin),
                "H_f0": float(hf0),
                "H_fT": float(hf_fin),
                "max_gauss_int": float(max_g_int),
                "max_dHtot": float(max_dhtot),
            }

        shift_rep = float(sep_map["repulsive_pp"][-1] - sep_map["free_00"][-1])
        shift_att = float(sep_map["attractive_pm"][-1] - sep_map["free_00"][-1])
        return {
            "t": t_arr,
            "sep_free": sep_map["free_00"],
            "sep_repulsive_pp": sep_map["repulsive_pp"],
            "sep_attractive_pm": sep_map["attractive_pm"],
            "shift_repulsive_arr": sep_map["repulsive_pp"] - sep_map["free_00"],
            "shift_attractive_arr": sep_map["attractive_pm"] - sep_map["free_00"],
            "shift_rep": shift_rep,
            "shift_att": shift_att,
            "stats": stats,
        }
