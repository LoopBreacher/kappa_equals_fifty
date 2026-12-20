r"""Phase 10 engine: Minimal U(1) gauge-fermion coupling (d_A) on the AKN DEC complex."""

from __future__ import annotations

import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import eigsh

from core.cochain_akn import AKNCochainComplex


def _r2_score(y: np.ndarray, y_exact: np.ndarray) -> float:
    """Compute coefficient of determination R^2."""
    ss_res = float(np.sum((y - y_exact) ** 2))
    ss_tot = float(np.sum((y_exact - np.mean(y_exact)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-30)


class DECU1GaugeFermionEngine:
    r"""Bare-metal minimal U(1) Peierls gauge-fermion coupling on ``AKNCochainComplex``.

    Couples 1-cochain U(1) gauge fields $A_e \in C^1$ to Kahler-Dirac spinors
    $\Psi \in C^0 \oplus C^1 \oplus C^2 \oplus C^3$ via basepoint-anchored link
    variables $U_e^{-1} = e^{-iq A_e}$ with zero FFTs and zero periodic grids.
    """

    def __init__(self, cx: AKNCochainComplex) -> None:
        self.cx: AKNCochainComplex = cx
        self.N0: int = cx.N0
        self.N1: int = cx.N1
        self.N2: int = cx.N2
        self.N3: int = cx.N3
        self.N_tot: int = self.N0 + self.N1 + self.N2 + self.N3

        self._s0h: np.ndarray = np.sqrt(cx.star0)
        self._s0ih: np.ndarray = 1.0 / self._s0h
        self._s1h: np.ndarray = np.sqrt(cx.star1)
        self._s1ih: np.ndarray = 1.0 / self._s1h
        self._s2h: np.ndarray = np.sqrt(cx.star2)
        self._s2ih: np.ndarray = 1.0 / self._s2h
        self._s3h: np.ndarray = np.sqrt(cx.star3)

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

    def build_gauged_operators(self, A_1: np.ndarray, q: float = 1.0) -> dict[str, object]:
        """Assemble exact basepoint-anchored gauged coboundaries, ``K_A``, and ``D0_A``."""
        cx = self.cx
        u_inv = np.exp(-1j * float(q) * np.asarray(A_1, dtype=np.float64))

        d0_a = coo_matrix(
            (
                np.concatenate([-np.ones(self.N1, dtype=np.complex128), u_inv]),
                (
                    np.concatenate([self._e_ar, self._e_ar]),
                    np.concatenate([cx.edges[:, 0], cx.edges[:, 1]]),
                ),
            ),
            shape=(self.N1, self.N0),
        ).tocsr()

        fe = cx.face_edges
        d1_a = coo_matrix(
            (
                np.concatenate(
                    [
                        np.ones(self.N2, dtype=np.complex128),
                        u_inv[fe[:, 0]],
                        -u_inv[fe[:, 3]],
                        -np.ones(self.N2, dtype=np.complex128),
                    ]
                ),
                (
                    np.concatenate([self._f_ar, self._f_ar, self._f_ar, self._f_ar]),
                    np.concatenate([fe[:, 0], fe[:, 1], fe[:, 2], fe[:, 3]]),
                ),
            ),
            shape=(self.N2, self.N1),
        ).tocsr()

        cf = cx.cell_faces
        ca = cx.cell_anchor_edges
        sgn = cx.cell_orient
        d2_a = coo_matrix(
            (
                np.concatenate(
                    [
                        sgn * u_inv[ca[:, 0]],
                        -sgn.astype(np.complex128),
                        -sgn * u_inv[ca[:, 1]],
                        sgn.astype(np.complex128),
                        sgn * u_inv[ca[:, 2]],
                        -sgn.astype(np.complex128),
                    ]
                ),
                (
                    np.concatenate([self._c_ar] * 6),
                    np.concatenate([cf[:, i] for i in range(6)]),
                ),
            ),
            shape=(self.N3, self.N2),
        ).tocsr()

        td0_a = (diags(self._s1h) @ d0_a @ diags(self._s0ih)).tocsr()
        td1_a = (diags(self._s2h) @ d1_a @ diags(self._s1ih)).tocsr()
        td2_a = (diags(self._s3h) @ d2_a @ diags(self._s2ih)).tocsr()
        td0_h = td0_a.conj().T.tocsr()
        td1_h = td1_a.conj().T.tocsr()
        td2_h = td2_a.conj().T.tocsr()

        k_a = (
            1j
            * bmat(
                [
                    [None, -td0_h, None, None],
                    [td0_a, None, -td1_h, None],
                    [None, td1_a, None, -td2_h],
                    [None, None, td2_a, None],
                ],
                format="csr",
            )
        ).tocsr()
        d0_lap = (td0_h @ td0_a).tocsr()
        return {
            "U_inv": u_inv,
            "d0_A": d0_a,
            "d1_A": d1_a,
            "d2_A": d2_a,
            "td0_A": td0_a,
            "K_A": k_a,
            "D0_A": d0_lap,
        }

    def apply_H(self, op: dict[str, object], m_val: float, v: np.ndarray) -> np.ndarray:
        """Apply gauged massive Kahler-Dirac Hamiltonian ``(K_A + m Gamma) v``."""
        k_a: csr_matrix = op["K_A"]  # type: ignore[assignment]
        return k_a.dot(v) + float(m_val) * (self.gamma * v)

    def taylor_step(
        self,
        op: dict[str, object],
        m_val: float,
        psi: np.ndarray,
        dt: float,
        order: int = 10,
    ) -> np.ndarray:
        """Advance one step via ``order``-term local Taylor expansion of ``exp(-i H_A dt)``."""
        out = psi.copy()
        term = psi.copy()
        for k in range(1, order + 1):
            term = (-1j * dt / float(k)) * self.apply_H(op, m_val, term)
            out = out + term
        return out

    def audit_gauge_covariance_and_curvature(
        self,
        m_chk: float = 0.7,
        dt: float = 0.08,
        n_steps: int = 80,
    ) -> dict[str, float]:
        """Exp 10A: verify pure-gauge nilpotency, Hermiticity, U(1) covariance, Cartan curvature, & reversibility."""
        cx = self.cx
        rng = np.random.default_rng(10)
        lam_g = rng.standard_normal(self.N0)
        q_val = 1.0

        op_pure = self.build_gauged_operators(cx.d0.dot(lam_g), q=q_val)
        n10 = op_pure["d1_A"] @ op_pure["d0_A"]  # type: ignore[operator]
        n21 = op_pure["d2_A"] @ op_pure["d1_A"]  # type: ignore[operator]
        nilp_10_pure = float(np.max(np.abs(n10.data))) if n10.nnz > 0 else 0.0
        nilp_21_pure = float(np.max(np.abs(n21.data))) if n21.nnz > 0 else 0.0

        a_arb = 0.35 * rng.standard_normal(self.N1)
        a_trf = a_arb + cx.d0.dot(lam_g)
        op_arb = self.build_gauged_operators(a_arb, q=q_val)
        op_trf = self.build_gauged_operators(a_trf, q=q_val)

        k_a: csr_matrix = op_arb["K_A"]  # type: ignore[assignment]
        herm_diff = k_a - k_a.conj().T
        herm_diff.eliminate_zeros()
        herm_err = float(np.max(np.abs(herm_diff.data))) if herm_diff.nnz > 0 else 0.0

        psi_r = rng.standard_normal(self.N_tot) + 1j * rng.standard_normal(self.N_tot)
        psi_r /= float(np.linalg.norm(psi_r))
        anti_err = float(np.linalg.norm(self.gamma * k_a.dot(psi_r) + k_a.dot(self.gamma * psi_r)))

        g_vec = np.exp(1j * q_val * lam_g[cx.base_all])
        lhs = self.apply_H(op_trf, m_chk, g_vec * psi_r)
        rhs = g_vec * self.apply_H(op_arb, m_chk, psi_r)
        gauge_cov_err = float(np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs))

        # Exact discrete Cartan curvature across all N2 faces
        f_test = rng.standard_normal(self.N0) + 1j * rng.standard_normal(self.N0)
        d0_a: csr_matrix = op_arb["d0_A"]  # type: ignore[assignment]
        d1_a: csr_matrix = op_arb["d1_A"]  # type: ignore[assignment]
        u_inv = np.asarray(op_arb["U_inv"], dtype=np.complex128)
        curv_lhs = d1_a.dot(d0_a.dot(f_test))
        b_arb = cx.d1.dot(a_arb)
        fe = cx.face_edges
        curv_rhs = (np.exp(-1j * q_val * b_arb) - 1.0) * u_inv[fe[:, 3]] * u_inv[fe[:, 2]] * f_test[cx.f_ab_corner]
        cartan_err = float(np.max(np.abs(curv_lhs - curv_rhs)))

        # 80-tick symplectic leapfrog + exact reversal in nonzero B_arb
        psi1 = self.taylor_step(op_arb, m_chk, psi_r, dt, order=10)
        n0_s = float(np.real(np.vdot(psi_r, psi1)))
        e0_s = float(np.real(np.vdot(psi_r, self.apply_H(op_arb, m_chk, psi1))))
        pp = psi_r.copy()
        pc = psi1.copy()
        max_dn = 0.0
        max_de = 0.0
        for _ in range(n_steps):
            pn = pp - 2j * dt * self.apply_H(op_arb, m_chk, pc)
            pp, pc = pc, pn
            max_dn = max(max_dn, abs(float(np.real(np.vdot(pp, pc))) - n0_s))
            max_de = max(max_de, abs(float(np.real(np.vdot(pp, self.apply_H(op_arb, m_chk, pc)))) - e0_s))

        rp = pc.copy()
        rc = pp.copy()
        for _ in range(n_steps):
            rn = rp + 2j * dt * self.apply_H(op_arb, m_chk, rc)
            rp, rc = rc, rn
        rev_err = float(np.linalg.norm(rc - psi_r))

        return {
            "nilp_10_pure": nilp_10_pure,
            "nilp_21_pure": nilp_21_pure,
            "herm_err": herm_err,
            "anti_err": anti_err,
            "gauge_cov_err": gauge_cov_err,
            "cartan_err": cartan_err,
            "max_dN_B": max_dn,
            "max_dE_B": max_de,
            "rev_err_B": rev_err,
        }

    def audit_lorentz_deflection(
        self,
        dt: float = 0.08,
        n_steps: int = 68,
    ) -> tuple[list[dict[str, float | str]], dict[str, np.ndarray]]:
        """Exp 10B: measure live relativistic Lorentz force and cyclotron arcs across (B0, m)."""
        cx = self.cx
        configs = (
            ("B0_m05", 0.00, 0.50),
            ("Bp08_m05", +0.08, 0.50),
            ("Bp16_m05", +0.16, 0.50),
            ("Bm16_m05", -0.16, 0.50),
            ("Bp16_m00", +0.16, 0.00),
            ("Bp16_m125", +0.16, 1.25),
        )
        x0 = np.array([-3.0, 0.0, 0.0], dtype=np.float64)
        dr = cx.pos0 - x0[None, :]
        r2 = np.sum(dr**2, axis=1)
        px_all = self.pos_all[:, 0]
        py_all = self.pos_all[:, 1]
        ts = np.arange(n_steps + 1, dtype=np.float64) * dt
        m_fit = (ts >= 0.3) & (ts <= 4.5)

        summary_rows: list[dict[str, float | str]] = []
        trajectories: dict[str, np.ndarray] = {"t": ts}

        for key, b0, mv in configs:
            a_1 = 0.5 * float(b0) * (cx.edge_mid[:, 0] * cx.edge_vec[:, 1] - cx.edge_mid[:, 1] * cx.edge_vec[:, 0])
            flux_err = float(np.max(np.abs(cx.d1.dot(a_1) - float(b0) * cx.f_nrm[:, 2] * cx.f_area)))
            op_b = self.build_gauged_operators(a_1, q=1.0)
            d0_lap: csr_matrix = op_b["D0_A"]  # type: ignore[assignment]
            td0_a: csr_matrix = op_b["td0_A"]  # type: ignore[assignment]

            k_canon = np.array([0.85 - 0.5 * float(b0) * x0[1], 0.5 * float(b0) * x0[0], 0.0], dtype=np.float64)
            p0 = self._s0h * np.exp(-0.5 * r2 / (2.4**2)) * np.exp(1j * (dr @ k_canon))
            for _ in range(5):
                p0 = p0 - 0.045 * d0_lap.dot(p0)
            p0 = p0 / float(np.linalg.norm(p0))

            td0_p0 = td0_a.dot(p0)
            p_eff = float(np.linalg.norm(td0_p0))
            e_eff = float(np.sqrt(p_eff * p_eff + float(mv) * float(mv)))
            psi0 = np.zeros(self.N_tot, dtype=np.complex128)
            psi0[: self.N0] = p0
            psi0[self.N0 : self.N0 + self.N1] = 1j * td0_p0 / (e_eff + float(mv))
            psi0 = psi0 / float(np.linalg.norm(psi0))

            psi1 = self.taylor_step(op_b, mv, psi0, dt, order=10)
            xs_tr = np.zeros(n_steps + 1, dtype=np.float64)
            ys_tr = np.zeros(n_steps + 1, dtype=np.float64)

            w0 = np.abs(psi0) ** 2
            xs_tr[0] = float(np.dot(w0, px_all) / np.sum(w0))
            ys_tr[0] = float(np.dot(w0, py_all) / np.sum(w0))
            w1 = np.abs(psi1) ** 2
            xs_tr[1] = float(np.dot(w1, px_all) / np.sum(w1))
            ys_tr[1] = float(np.dot(w1, py_all) / np.sum(w1))

            pp = psi0
            pc = psi1
            for s in range(2, n_steps + 1):
                pn = pp - 2j * dt * self.apply_H(op_b, mv, pc)
                pp, pc = pc, pn
                ws = np.abs(pc) ** 2
                xs_tr[s] = float(np.dot(ws, px_all) / np.sum(ws))
                ys_tr[s] = float(np.dot(ws, py_all) / np.sum(ws))

            vx_fit = float(np.polyfit(ts[m_fit], xs_tr[m_fit], 1)[0])
            c2_y = np.polyfit(ts[m_fit], ys_tr[m_fit], 2)
            ay_meas = float(2.0 * c2_y[0])
            ay_th = float(-vx_fit * float(b0) / e_eff)
            a_y_ratio = float(ay_meas / ay_th) if abs(ay_th) > 1e-12 else 1.0

            summary_rows.append(
                {
                    "key": key,
                    "B0": float(b0),
                    "m": float(mv),
                    "flux_err": flux_err,
                    "E_eff": e_eff,
                    "p_eff": p_eff,
                    "vx_0": vx_fit,
                    "dx_fin": float(xs_tr[-1] - xs_tr[0]),
                    "dy_fin": float(ys_tr[-1] - ys_tr[0]),
                    "a_y_meas": ay_meas,
                    "a_y_th": ay_th,
                    "a_y_ratio": a_y_ratio,
                }
            )
            trajectories[f"x_{key}"] = xs_tr
            trajectories[f"y_{key}"] = ys_tr

        return summary_rows, trajectories

    def _ring_betti_and_flat_a1(self) -> tuple[tuple[int, int, int, int], np.ndarray, float]:
        """Compute Betti numbers and flat zero-field unit-flux 1-cochain on the solid-torus ring."""
        cx = self.cx
        td0 = (diags(self._s1h) @ cx.d0 @ diags(self._s0ih)).tocsr()
        td1 = (diags(self._s2h) @ cx.d1 @ diags(self._s1ih)).tocsr()
        td2 = (diags(self._s3h) @ cx.d2 @ diags(self._s2ih)).tocsr()

        bettis: list[int] = []
        for dk in (td0.T @ td0, td0 @ td0.T + td1.T @ td1, td1 @ td1.T + td2.T @ td2, td2 @ td2.T):
            evs = eigsh(dk, k=4, sigma=-1e-4, which="LM", return_eigenvectors=False)
            bettis.append(int(np.sum(np.abs(evs) < 1e-8)))

        th_v = np.arctan2(cx.pos0[:, 1], cx.pos0[:, 0])
        dth = (th_v[cx.edges[:, 1]] - th_v[cx.edges[:, 0]] + np.pi) % (2.0 * np.pi) - np.pi
        a_unit = np.ascontiguousarray(dth / (2.0 * np.pi), dtype=np.float64)
        b_ring_max = float(np.max(np.abs(cx.d1.dot(a_unit))))
        return (bettis[0], bettis[1], bettis[2], bettis[3]), a_unit, b_ring_max

    def audit_aharonov_bohm_ring(
        self,
        dt: float = 0.08,
        n_steps: int = 200,
    ) -> tuple[dict[str, object], list[dict[str, float]], dict[str, np.ndarray]]:
        """Exp 10C: run zero-field Aharonov-Bohm flux sweep and measure topological parity switch."""
        cx = self.cx
        betti_ring, a_unit, b_ring_max = self._ring_betti_and_flat_a1()

        x_launch = np.array([-3.6, 0.0, 0.0], dtype=np.float64)
        alpha_r = np.arctan2(-cx.pos0[:, 1], -cx.pos0[:, 0])
        r2_l = np.sum((cx.pos0 - x_launch[None, :]) ** 2, axis=1)
        env0 = self._s0h * np.exp(-0.5 * r2_l / (1.05**2))

        m_far0 = (cx.pos0[:, 0] >= 2.2) & (np.abs(cx.pos0[:, 1]) <= 1.0)
        m_far1 = (cx.edge_mid[:, 0] >= 2.2) & (np.abs(cx.edge_mid[:, 1]) <= 1.0)

        fracs = np.linspace(0.0, 1.0, 17)
        p0_list: list[float] = []
        p1_list: list[float] = []
        p0_map_0: np.ndarray | None = None
        p0_map_05: np.ndarray | None = None

        for idx_f, fr in enumerate(fracs):
            frf = float(fr)
            op_f = self.build_gauged_operators(2.0 * np.pi * frf * a_unit, q=1.0)
            d0_lap: csr_matrix = op_f["D0_A"]  # type: ignore[assignment]
            p0 = env0 * np.exp(1j * frf * alpha_r)
            for _ in range(3):
                p0 = p0 - 0.045 * d0_lap.dot(p0)
            p0 = p0 / float(np.linalg.norm(p0))

            psi0 = np.zeros(self.N_tot, dtype=np.complex128)
            psi0[: self.N0] = p0
            psi1 = self.taylor_step(op_f, 0.0, psi0, dt, order=10)

            pp = psi0
            pc = psi1
            s0_acc = 0.0
            s1_acc = 0.0
            cnt = 0
            map_acc = np.zeros(self.N0, dtype=np.float64) if idx_f in (0, 8) else None

            for step in range(2, n_steps + 1):
                pn = pp - 2j * dt * self.apply_H(op_f, 0.0, pc)
                pp, pc = pc, pn
                t_now = step * dt
                if 8.0 - 1e-9 <= t_now <= 16.0 + 1e-9:
                    prob0 = np.abs(pc[: self.N0]) ** 2
                    prob1 = np.abs(pc[self.N0 : self.N0 + self.N1]) ** 2
                    s0_acc += float(np.sum(prob0[m_far0]))
                    s1_acc += float(np.sum(prob1[m_far1]))
                    cnt += 1
                    if map_acc is not None:
                        map_acc += prob0

            p0_list.append(s0_acc / float(cnt))
            p1_list.append(s1_acc / float(cnt))
            if idx_f == 0 and map_acc is not None:
                p0_map_0 = map_acc / float(cnt)
            elif idx_f == 8 and map_acc is not None:
                p0_map_05 = map_acc / float(cnt)

        p0_arr = np.asarray(p0_list, dtype=np.float64)
        p1_arr = np.asarray(p1_list, dtype=np.float64)
        ptot_arr = p0_arr + p1_arr
        gam_arr = (p0_arr - p1_arr) / ptot_arr

        v0 = float((np.max(p0_arr) - np.min(p0_arr)) / (np.max(p0_arr) + np.min(p0_arr)))
        v1 = float((np.max(p1_arr) - np.min(p1_arr)) / (np.max(p1_arr) + np.min(p1_arr)))
        c2 = np.cos(np.pi * fracs) ** 2
        s2 = np.sin(np.pi * fracs) ** 2
        p0_cos2_fit = np.polyval(np.polyfit(c2, p0_arr, 1), c2)
        p1_sin2_fit = np.polyval(np.polyfit(s2, p1_arr, 1), s2)
        r2_p0 = _r2_score(p0_arr, p0_cos2_fit)
        r2_p1 = _r2_score(p1_arr, p1_sin2_fit)
        per_err_ab = float(max(abs(p0_arr[-1] - p0_arr[0]), abs(p1_arr[-1] - p1_arr[0])))

        rows = [
            {
                "flux_frac": float(fracs[i]),
                "P0_far": float(p0_arr[i]),
                "P1_far": float(p1_arr[i]),
                "P_tot_far": float(ptot_arr[i]),
                "gamma_parity_far": float(gam_arr[i]),
                "P0_cos2_fit": float(p0_cos2_fit[i]),
            }
            for i in range(len(fracs))
        ]
        summary: dict[str, object] = {
            "ring_chi": cx.chi,
            "betti_ring": betti_ring,
            "B_ring_max": b_ring_max,
            "V0": v0,
            "V1": v1,
            "P0_contrast_x": float(np.max(p0_arr) / np.min(p0_arr)),
            "R2_cos2_P0": r2_p0,
            "R2_sin2_P1": r2_p1,
            "per_err_ab": per_err_ab,
            "gamma_far_0": float(gam_arr[0]),
            "gamma_far_05": float(gam_arr[8]),
        }
        assert p0_map_0 is not None and p0_map_05 is not None
        vis_ring = {
            "pos0_x": cx.pos0[:, 0],
            "pos0_y": cx.pos0[:, 1],
            "P0_diff_map": p0_map_0 - p0_map_05,
        }
        return summary, rows, vis_ring

    def audit_byers_yang_persistent_current(
        self,
        m_by: float = 0.25,
    ) -> tuple[dict[str, float], list[dict[str, float]]]:
        """Exp 10D: compute Byers-Yang flux-periodic fermion levels and persistent current."""
        _, a_unit, _ = self._ring_betti_and_flat_a1()
        fracs = np.linspace(0.0, 1.0, 21)
        e_by = np.zeros((len(fracs), 4), dtype=np.float64)
        lam0 = np.zeros(len(fracs), dtype=np.float64)

        for i, fr in enumerate(fracs):
            op_f = self.build_gauged_operators(2.0 * np.pi * float(fr) * a_unit, q=1.0)
            d0_lap: csr_matrix = op_f["D0_A"]  # type: ignore[assignment]
            evs = np.sort(
                np.maximum(eigsh(d0_lap, k=4, sigma=-1e-4, which="LM", return_eigenvectors=False), 0.0)
            )
            lam0[i] = float(evs[0])
            e_by[i] = np.sqrt(evs + float(m_by) ** 2)

        by_per_err = float(np.max(np.abs(e_by[-1] - e_by[0])))
        f_half = fracs[:11]
        inv_r2 = float(np.dot(f_half**2, lam0[:11]) / np.dot(f_half**2, f_half**2))
        r_eff = float(1.0 / np.sqrt(inv_r2))
        pred_l0 = (f_half / r_eff) ** 2
        r2_by = _r2_score(lam0[:11], pred_l0)

        i_pers = -np.gradient(e_by[:, 0], 2.0 * np.pi * fracs)
        rows = [
            {
                "flux_frac": float(fracs[i]),
                "E0": float(e_by[i, 0]),
                "E1": float(e_by[i, 1]),
                "E2": float(e_by[i, 2]),
                "E3": float(e_by[i, 3]),
                "I_pers": float(i_pers[i]),
            }
            for i in range(len(fracs))
        ]
        summary = {
            "by_per_err": by_per_err,
            "R_eff_by": r_eff,
            "R2_byers_yang": r2_by,
            "gap_half_flux": float(e_by[10, 1] - e_by[10, 0]),
            "I_pers_025": float(i_pers[5]),
            "I_pers_075": float(i_pers[15]),
        }
        return summary, rows
