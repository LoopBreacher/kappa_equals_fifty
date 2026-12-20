r"""Phase 11B engine: Relativistic Klein tunneling & Dirac-sea conversion on AKN DEC complex."""

from __future__ import annotations

import numpy as np
from scipy.sparse import bmat, csr_matrix, diags

from core.cochain_akn import AKNCochainComplex


class DECKleinTunnelingEngine:
    r"""Relativistic Kahler-Dirac waveguide tunneling engine on ``AKNCochainComplex``.

    Compares minimal-coupling vector barriers $V(x) I$, Lorentz-scalar mass barriers
    $(m + S(x)) \Gamma$, massless chiral transparency ($m = 0$), and non-relativistic
    $C^0$ Schrodinger controls on an aperiodic 3D cylindrical AKN quasicrystal
    waveguide with zero FFTs and zero periodic cubic grids.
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

        self.td0: csr_matrix = (diags(self.s1h) @ cx.d0 @ diags(self.s0ih)).tocsr()
        self.td1: csr_matrix = (diags(self.s2h) @ cx.d1 @ diags(self.s1ih)).tocsr()
        self.td2: csr_matrix = (diags(self.s3h) @ cx.d2 @ diags(self.s2ih)).tocsr()
        self.D0: csr_matrix = (self.td0.T @ self.td0).tocsr()

        self.A_kd: csr_matrix = bmat(
            [
                [None, -self.td0.T, None, None],
                [self.td0, None, -self.td1.T, None],
                [None, self.td1, None, -self.td2.T],
                [None, None, self.td2, None],
            ],
            format="csr",
        )

        self.gam: np.ndarray = np.ascontiguousarray(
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
        self.x_all: np.ndarray = np.ascontiguousarray(self.pos_all[:, 0], dtype=np.float64)
        self.x_0: np.ndarray = np.ascontiguousarray(cx.pos0[:, 0], dtype=np.float64)

    @staticmethod
    def barrier_profile(
        x_arr: np.ndarray,
        V0: float,
        xL: float = -1.5,
        xR: float = 1.5,
        w_edge: float = 0.25,
    ) -> np.ndarray:
        """Evaluate smooth tanh-regularized square barrier of height ``V0`` over ``[xL, xR]``."""
        return 0.5 * float(V0) * (
            np.tanh((x_arr - float(xL)) / float(w_edge))
            - np.tanh((x_arr - float(xR)) / float(w_edge))
        )

    @staticmethod
    def step_profile(
        x_arr: np.ndarray,
        V0: float,
        x0: float = 0.0,
        w_edge: float = 0.30,
    ) -> np.ndarray:
        """Evaluate smooth tanh potential step of asymptotic height ``V0`` for ``x >= x0``."""
        return 0.5 * float(V0) * (1.0 + np.tanh((x_arr - float(x0)) / float(w_edge)))

    @staticmethod
    def T_dirac_1d(E: float, m: float, V0: float, L: float) -> float:
        """Exact analytic 1D Dirac transmission probability through a rectangular barrier."""
        e_f = float(E)
        m_f = float(m)
        v_f = float(V0)
        l_f = float(L)
        p2 = e_f * e_f - m_f * m_f
        if p2 <= 0.0:
            return 0.0
        if m_f == 0.0 or v_f == 0.0:
            return 1.0
        ep = e_f - v_f
        d2 = ep * ep - m_f * m_f
        if abs(d2) < 1e-12:
            return float(1.0 / (1.0 + (m_f * m_f * v_f * v_f * l_f * l_f) / p2))
        if d2 > 0.0:
            q = float(np.sqrt(d2))
            return float(1.0 / (1.0 + (m_f * m_f * v_f * v_f / (p2 * d2)) * (np.sin(q * l_f) ** 2)))
        kap = float(np.sqrt(-d2))
        arg = min(kap * l_f, 100.0)
        return float(1.0 / (1.0 + (m_f * m_f * v_f * v_f / (p2 * (-d2))) * (np.sinh(arg) ** 2)))

    def make_waveguide_packet(
        self,
        k_x: float = 0.85,
        m_val: float = 0.55,
        x_init: float = -7.5,
        sig_x: float = 1.8,
        sig_perp: float = 2.6,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Build collimated positive-energy Kahler-Dirac waveguide packet and normalized ``C^0`` core."""
        dx = self.cx.pos0[:, 0] - float(x_init)
        rp2 = self.cx.pos0[:, 1] ** 2 + self.cx.pos0[:, 2] ** 2
        p0 = (
            self.s0h
            * np.exp(-0.5 * (dx / float(sig_x)) ** 2 - 0.5 * rp2 / (float(sig_perp) ** 2))
            * np.exp(1j * float(k_x) * dx)
        )
        for _ in range(4):
            p0 = p0 - 0.045 * self.D0.dot(p0)
        p0 /= float(np.linalg.norm(p0))

        td0_p0 = self.td0.dot(p0)
        p_eff = float(np.linalg.norm(td0_p0))
        m_f = float(m_val)
        e_eff = float(np.sqrt(p_eff * p_eff + m_f * m_f))

        psi = np.zeros(self.N_tot, dtype=np.complex128)
        psi[: self.N0] = p0
        psi[self.N0 : self.N0 + self.N1] = 1j * td0_p0 / (e_eff + m_f)
        psi /= float(np.linalg.norm(psi))
        return psi, p0, p_eff, e_eff

    def evolve_kd(
        self,
        psi0: np.ndarray,
        m_val: float,
        V_vec: np.ndarray | None = None,
        S_vec: np.ndarray | None = None,
        dt: float = 0.05,
        n_steps: int = 340,
        check_invariants: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, float, float, float]:
        """Propagate Kahler-Dirac spinor with 10th-order Taylor startup + symplectic leapfrog."""
        dt_f = float(dt)
        m_diag = (float(m_val) if S_vec is None else (float(m_val) + S_vec)) * self.gam

        def apply_h(v: np.ndarray) -> np.ndarray:
            out = 1j * self.A_kd.dot(v) + m_diag * v
            if V_vec is not None:
                out = out + V_vec * v
            return out

        psi1 = psi0.copy()
        term = psi0.copy()
        for k in range(1, 11):
            term = (-1j * dt_f / float(k)) * apply_h(term)
            psi1 = psi1 + term

        if check_invariants:
            n_s0 = float(np.real(np.vdot(psi0, psi1)))
            e_s0 = float(np.real(np.vdot(psi0, apply_h(psi1))))
            max_dn = 0.0
            max_de = 0.0

        pm, pc = psi0, psi1
        for _ in range(1, n_steps):
            pn = pm - 2j * dt_f * apply_h(pc)
            if check_invariants:
                max_dn = max(max_dn, abs(float(np.real(np.vdot(pc, pn))) - n_s0))
                max_de = max(max_de, abs(float(np.real(np.vdot(pc, apply_h(pn)))) - e_s0))
            pm, pc = pc, pn

        if check_invariants:
            rm, rc = pc, pm
            for _ in range(1, n_steps):
                rn = rm + 2j * dt_f * apply_h(rc)
                rm, rc = rc, rn
            rev_err = float(np.linalg.norm(rc - psi0))
            return pc, float(max_dn), float(max_de), rev_err

        return pc

    def evolve_schrodinger(
        self,
        p0_init: np.ndarray,
        m_sch: float,
        V_0_vec: np.ndarray,
        dt: float = 0.04,
        n_steps: int = 300,
    ) -> np.ndarray:
        """Propagate non-relativistic ``C^0`` Schrodinger packet matched to incident kinetic energy."""
        dt_f = float(dt)
        inv_2m = 0.5 / float(m_sch)

        def apply_h(v: np.ndarray) -> np.ndarray:
            return inv_2m * self.D0.dot(v) + V_0_vec * v

        p1 = p0_init.copy()
        term = p0_init.copy()
        for k in range(1, 11):
            term = (-1j * dt_f / float(k)) * apply_h(term)
            p1 = p1 + term

        pm, pc = p0_init, p1
        for _ in range(1, n_steps):
            pn = pm - 2j * dt_f * apply_h(pc)
            pm, pc = pc, pn
        return pc

    def audit_supercritical_invariants(
        self,
        V0: float = 2.35,
        dt: float = 0.05,
        n_steps: int = 100,
    ) -> dict[str, float]:
        """Exp 11B-0: verify symplectic norm/energy conservation & reversibility inside supercritical V0."""
        psi_m, _, p_eff, e_eff = self.make_waveguide_packet(k_x=0.85, m_val=0.55)
        v_vec = self.barrier_profile(self.x_all, V0)
        res = self.evolve_kd(psi_m, 0.55, V_vec=v_vec, dt=dt, n_steps=n_steps, check_invariants=True)
        _, max_dn, max_de, rev_err = res  # type: ignore[misc]
        return {
            "V0_chk": float(V0),
            "p_eff": float(p_eff),
            "E_eff": float(e_eff),
            "gamma_init": float(np.sum(self.gam * (np.abs(psi_m) ** 2))),
            "max_dN": float(max_dn),
            "max_dE": float(max_de),
            "rev_err": float(rev_err),
        }

    def audit_massive_barrier_sweep(
        self,
        m_bar: float = 0.55,
        k_bar: float = 0.85,
        L_bar: float = 3.0,
    ) -> dict[str, object]:
        """Exp 11B-1: compare vector Klein tunneling against scalar confinement & Schrodinger control."""
        psi_m, p0_m, p_eff, e_eff = self.make_waveguide_packet(k_x=k_bar, m_val=m_bar)
        m_sch = 0.5 * (e_eff + float(m_bar))
        v_list = (0.00, 0.30, 0.60, 0.90, 1.15, 1.40, 1.65, 1.90, 2.15, 2.40, 2.75, 3.10, 3.50)

        mask_tr = self.x_all > 1.8
        mask_tr0 = self.x_0 > 1.8
        edges = np.linspace(-11.0, 11.0, 45)
        x_mid = 0.5 * (edges[:-1] + edges[1:])

        tv_raw: list[float] = []
        ts_raw: list[float] = []
        tq_raw: list[float] = []
        t1d_list: list[float] = []
        regimes: list[str] = []

        rho_gap_115 = np.zeros_like(x_mid)
        rho_klein_240 = np.zeros_like(x_mid)
        rho_scalar_240 = np.zeros_like(x_mid)

        for v0 in v_list:
            vf = float(v0)
            v_vec = self.barrier_profile(self.x_all, vf)
            v0_c0 = self.barrier_profile(self.x_0, vf)

            pf_v = self.evolve_kd(psi_m, m_bar, V_vec=v_vec, dt=0.05, n_steps=340)
            pf_s = self.evolve_kd(psi_m, m_bar, S_vec=v_vec, dt=0.05, n_steps=340)
            pf_q = self.evolve_schrodinger(p0_m, m_sch, v0_c0, dt=0.04, n_steps=300)

            prob_v = np.abs(pf_v) ** 2  # type: ignore[arg-type]
            prob_s = np.abs(pf_s) ** 2  # type: ignore[arg-type]
            prob_q = np.abs(pf_q) ** 2

            tv_raw.append(float(np.sum(prob_v[mask_tr])))
            ts_raw.append(float(np.sum(prob_s[mask_tr])))
            tq_raw.append(float(np.sum(prob_q[mask_tr0])))
            t1d_list.append(self.T_dirac_1d(e_eff, m_bar, vf, L_bar))

            if vf < e_eff - float(m_bar):
                regimes.append("sub_barrier")
            elif vf <= e_eff + float(m_bar):
                regimes.append("mass_gap")
            elif vf <= 2.50:
                regimes.append("supercritical_klein")
            else:
                regimes.append("bragg_rolloff")

            if abs(vf - 1.15) < 1e-12:
                rho_gap_115, _ = np.histogram(self.x_all, bins=edges, weights=prob_v)
            elif abs(vf - 2.40) < 1e-12:
                rho_klein_240, _ = np.histogram(self.x_all, bins=edges, weights=prob_v)
                rho_scalar_240, _ = np.histogram(self.x_all, bins=edges, weights=prob_s)

        tv_n = np.asarray(tv_raw, dtype=np.float64) / tv_raw[0]
        ts_n = np.asarray(ts_raw, dtype=np.float64) / ts_raw[0]
        tq_n = np.asarray(tq_raw, dtype=np.float64) / tq_raw[0]
        v_arr = np.asarray(v_list, dtype=np.float64)

        rows: list[dict[str, float | str]] = []
        for idx, vf in enumerate(v_list):
            rows.append(
                {
                    "V0": float(vf),
                    "regime": regimes[idx],
                    "T_vec_raw": float(tv_raw[idx]),
                    "T_vec_norm": float(tv_n[idx]),
                    "T_scalar_raw": float(ts_raw[idx]),
                    "T_scalar_norm": float(ts_n[idx]),
                    "T_schrod_raw": float(tq_raw[idx]),
                    "T_schrod_norm": float(tq_n[idx]),
                    "T_dirac_1d_analytic": float(t1d_list[idx]),
                }
            )

        gap_idx = np.where((v_arr >= 1.15) & (v_arr <= 1.40))[0]
        klein_idx = np.where((v_arr >= 1.90) & (v_arr <= 2.40))[0]
        i_gap = int(gap_idx[np.argmin(tv_n[gap_idx])])
        i_klein = int(klein_idx[np.argmax(tv_n[klein_idx])])

        gap_min = float(tv_n[i_gap])
        klein_peak = float(tv_n[i_klein])
        return {
            "p_eff": float(p_eff),
            "E_eff": float(e_eff),
            "m_sch": float(m_sch),
            "rows": rows,
            "x_mid": x_mid,
            "rho_gap_115": rho_gap_115,
            "rho_klein_240": rho_klein_240,
            "rho_scalar_240": rho_scalar_240,
            "V_gap_min": float(v_arr[i_gap]),
            "T_gap_min_norm": gap_min,
            "V_klein_peak": float(v_arr[i_klein]),
            "T_klein_peak_norm": klein_peak,
            "rebound_x": float(klein_peak / max(gap_min, 1e-30)),
            "vs_schrod_x": float(klein_peak / max(float(tq_n[i_klein]), 1e-30)),
            "vs_scalar_x": float(klein_peak / max(float(ts_n[i_klein]), 1e-30)),
            "bragg_350_norm": float(tv_n[-1]),
        }

    def audit_massless_transparency(self, k_bar: float = 0.85) -> dict[str, object]:
        """Exp 11B-2: verify gapless chiral Klein transparency (m=0) and Bragg cutoff at high V0."""
        psi_0, _, p_eff0, e_eff0 = self.make_waveguide_packet(k_x=k_bar, m_val=0.0)
        v_list = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
        mask_tr = self.x_all > 1.8

        tm_raw: list[float] = []
        for v0 in v_list:
            pf0 = self.evolve_kd(psi_0, 0.0, V_vec=self.barrier_profile(self.x_all, v0), dt=0.05, n_steps=290)
            tm_raw.append(float(np.sum((np.abs(pf0) ** 2)[mask_tr])))  # type: ignore[arg-type]

        tm_n = np.asarray(tm_raw, dtype=np.float64) / tm_raw[0]
        rows = [
            {"V0": float(v0), "T_m0_raw": float(tm_raw[idx]), "T_m0_norm": float(tm_n[idx])}
            for idx, v0 in enumerate(v_list)
        ]
        return {
            "p_eff0": float(p_eff0),
            "E_eff0": float(e_eff0),
            "rows": rows,
            "T_m0_min_05_15": float(np.min(tm_n[1:4])),
            "T_m0_max": float(np.max(tm_n)),
            "T_m0_30": float(tm_n[-1]),
        }

    def audit_step_parity_inversion(
        self,
        m_bar: float = 0.55,
        k_bar: float = 0.85,
    ) -> dict[str, object]:
        """Exp 11B-3: verify supercritical step particle-to-antiparticle <Gamma> sign inversion."""
        psi_m, _, _, e_eff = self.make_waveguide_packet(k_x=k_bar, m_val=m_bar)
        v_steps = (1.80, 2.10, 2.40, 2.70)
        mask_refl = self.x_all < -1.2
        mask_trans = self.x_all > 1.5

        edges = np.linspace(-11.0, 11.0, 45)
        rows: list[dict[str, float]] = []
        rho_step_240 = np.zeros(len(edges) - 1, dtype=np.float64)
        gamma_step_240 = np.zeros(len(edges) - 1, dtype=np.float64)

        for vs in v_steps:
            vf = float(vs)
            pf_s = self.evolve_kd(psi_m, m_bar, V_vec=self.step_profile(self.x_all, vf), dt=0.05, n_steps=280)
            prob = np.abs(pf_s) ** 2  # type: ignore[arg-type]

            p_refl = float(np.sum(prob[mask_refl]))
            p_trans = float(np.sum(prob[mask_trans]))
            g_refl = float(np.sum(self.gam[mask_refl] * prob[mask_refl]) / max(p_refl, 1e-30))
            g_trans = float(np.sum(self.gam[mask_trans] * prob[mask_trans]) / max(p_trans, 1e-30))
            g_exact = -float(m_bar) / (vf - e_eff)
            g_err = abs(g_trans - g_exact)

            rows.append(
                {
                    "V0_step": vf,
                    "P_refl": p_refl,
                    "gamma_refl": g_refl,
                    "P_trans": p_trans,
                    "gamma_trans": g_trans,
                    "gamma_dirac_sea_exact": g_exact,
                    "gamma_err": g_err,
                }
            )

            if abs(vf - 2.40) < 1e-12:
                rho_b, _ = np.histogram(self.x_all, bins=edges, weights=prob)
                gam_b, _ = np.histogram(self.x_all, bins=edges, weights=self.gam * prob)
                rho_step_240 = rho_b
                gamma_step_240 = np.where(rho_b > 1e-4, gam_b / np.maximum(rho_b, 1e-30), 0.0)

        return {
            "E_eff": float(e_eff),
            "rows": rows,
            "rho_step_240": rho_step_240,
            "gamma_step_240": gamma_step_240,
            "max_gamma_err": float(max(r["gamma_err"] for r in rows)),
        }
