r"""Phase 9 (Option B) engine: Discrete Kahler-Dirac fermions on the AKN DEC complex."""

from __future__ import annotations

import numpy as np
from scipy.sparse import bmat, csr_matrix, diags
from scipy.sparse.linalg import eigsh

from core.cochain_akn import AKNCochainComplex


def _r2_score(y: np.ndarray, y_exact: np.ndarray) -> float:
    """Compute coefficient of determination R^2."""
    ss_res = float(np.sum((y - y_exact) ** 2))
    ss_tot = float(np.sum((y_exact - np.mean(y_exact)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-30)


class DECKahlerDiracEngine:
    r"""Discrete Kahler-Dirac Hamiltonian on $C^0 \oplus C^1 \oplus C^2 \oplus C^3$.

    Constructs orthonormalized DEC coboundaries ($\tilde{d}_0, \tilde{d}_1, \tilde{d}_2$),
    exact skew-symmetric generator ``A_kd``, parity grading ``gamma``, and explicit
    2-step symplectic leapfrog initialized by 10th-order local Taylor integration.
    Zero FFTs and zero periodic cubic grids.
    """

    def __init__(self, cx: AKNCochainComplex) -> None:
        self.cx: AKNCochainComplex = cx
        self.N0: int = cx.N0
        self.N1: int = cx.N1
        self.N2: int = cx.N2
        self.N3: int = cx.N3
        self.N_tot: int = self.N0 + self.N1 + self.N2 + self.N3

        s0h = np.sqrt(cx.star0)
        s0ih = 1.0 / s0h
        s1h = np.sqrt(cx.star1)
        s1ih = 1.0 / s1h
        s2h = np.sqrt(cx.star2)
        s2ih = 1.0 / s2h
        s3h = np.sqrt(cx.star3)

        self.td0: csr_matrix = (diags(s1h) @ cx.d0 @ diags(s0ih)).tocsr()
        self.td1: csr_matrix = (diags(s2h) @ cx.d1 @ diags(s1ih)).tocsr()
        self.td2: csr_matrix = (diags(s3h) @ cx.d2 @ diags(s2ih)).tocsr()
        self.td0T: csr_matrix = self.td0.T.tocsr()
        self.td1T: csr_matrix = self.td1.T.tocsr()
        self.td2T: csr_matrix = self.td2.T.tocsr()

        self.D0: csr_matrix = (self.td0T @ self.td0).tocsr()
        self.D1: csr_matrix = (self.td0 @ self.td0T + self.td1T @ self.td1).tocsr()
        self.D2: csr_matrix = (self.td1 @ self.td1T + self.td2T @ self.td2).tocsr()
        self.D3: csr_matrix = (self.td2 @ self.td2T).tocsr()

        self.A_kd: csr_matrix = bmat(
            [
                [None, -self.td0T, None, None],
                [self.td0, None, -self.td1T, None],
                [None, self.td1, None, -self.td2T],
                [None, None, self.td2, None],
            ],
            format="csr",
        )
        self.Delta_Hodge: csr_matrix = bmat(
            [
                [self.D0, None, None, None],
                [None, self.D1, None, None],
                [None, None, self.D2, None],
                [None, None, None, self.D3],
            ],
            format="csr",
        )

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
        self.odd_mask: np.ndarray = np.ascontiguousarray(self.gamma < 0.0, dtype=bool)
        self.pos_all: np.ndarray = np.ascontiguousarray(
            np.vstack([cx.pos0, cx.edge_mid, cx.f_ctr, cx.cell_ctr]), dtype=np.float64
        )

    def apply_H(self, m_val: float, v: np.ndarray) -> np.ndarray:
        """Apply massive discrete Kahler-Dirac Hamiltonian ``(i A_kd + m Gamma) v``."""
        return 1j * self.A_kd.dot(v) + float(m_val) * (self.gamma * v)

    def taylor_step(
        self,
        m_val: float,
        psi: np.ndarray,
        dt: float,
        order: int = 10,
    ) -> np.ndarray:
        """Advance one step via ``order``-term local Taylor expansion of ``exp(-i H dt)``."""
        out = psi.copy()
        term = psi.copy()
        for k in range(1, order + 1):
            term = (-1j * dt / float(k)) * self.apply_H(m_val, term)
            out = out + term
        return out

    def make_dressed_packet(
        self,
        k_vec: np.ndarray | list[float],
        m_val: float,
        x0: np.ndarray | list[float],
        sigma: float = 2.4,
        n_dress: int = 5,
        pure_even: bool = False,
    ) -> tuple[np.ndarray, float, float]:
        """Construct a smoothed acoustic-band (or pure-even) Gaussian Kahler-Dirac packet."""
        kv = np.asarray(k_vec, dtype=np.float64)
        ctr = np.asarray(x0, dtype=np.float64)
        dr = self.cx.pos0 - ctr[None, :]
        r2 = np.sum(dr**2, axis=1)
        p0 = np.sqrt(self.cx.star0) * np.exp(-0.5 * r2 / (sigma * sigma)) * np.exp(1j * (dr @ kv))
        for _ in range(n_dress):
            p0 = p0 - 0.045 * self.D0.dot(p0)
        p0 = p0 / float(np.linalg.norm(p0))

        td0_p0 = self.td0.dot(p0)
        p_eff = float(np.linalg.norm(td0_p0))
        e_eff = float(np.sqrt(p_eff * p_eff + float(m_val) * float(m_val)))

        psi = np.zeros(self.N_tot, dtype=np.complex128)
        psi[: self.N0] = p0
        if not pure_even:
            psi[self.N0 : self.N0 + self.N1] = 1j * td0_p0 / (e_eff + float(m_val))
            psi = psi / float(np.linalg.norm(psi))
        return psi, p_eff, e_eff

    def audit_algebra_index_and_reversibility(
        self,
        m_chk: float = 0.7,
        dt: float = 0.08,
        n_steps: int = 80,
    ) -> dict[str, float | int]:
        """Exp 9E: verify skew-symmetry, {Gamma, K}=0, H^2=Delta+m^2, Betti index, CFL, and reversibility."""
        sum_a = self.A_kd + self.A_kd.T
        sum_a.eliminate_zeros()
        skew_err = float(np.max(np.abs(sum_a.data))) if sum_a.nnz > 0 else 0.0

        rng = np.random.default_rng(42)
        v_rand = rng.standard_normal(self.N_tot) + 1j * rng.standard_normal(self.N_tot)
        v_rand /= float(np.linalg.norm(v_rand))

        kv = 1j * self.A_kd.dot(v_rand)
        k_gv = 1j * self.A_kd.dot(self.gamma * v_rand)
        anticomm_err = float(np.linalg.norm(self.gamma * kv + k_gv))

        hv = self.apply_H(m_chk, v_rand)
        h2v = self.apply_H(m_chk, hv)
        kgv = self.Delta_Hodge.dot(v_rand) + (float(m_chk) ** 2) * v_rand
        h2_err = float(np.linalg.norm(h2v - kgv) / np.linalg.norm(kgv))

        bettis: list[int] = []
        for dk in (self.D0, self.D1, self.D2, self.D3):
            ev = eigsh(dk, k=4, sigma=-1e-4, which="LM", return_eigenvectors=False)
            bettis.append(int(np.sum(np.abs(ev) < 1e-8)))
        index_kd = int((bettis[0] + bettis[2]) - (bettis[1] + bettis[3]))

        # Power iteration spectral bound on Delta_Hodge
        xp = rng.standard_normal(self.N_tot)
        xp /= float(np.linalg.norm(xp))
        norm_delta = 0.0
        for _ in range(50):
            yp = self.Delta_Hodge.dot(xp)
            norm_delta = float(np.linalg.norm(yp))
            xp = yp / norm_delta
        cfl_dt = float(1.0 / np.sqrt(norm_delta + float(m_chk) ** 2))
        assert dt < cfl_dt, f"Leapfrog step dt={dt} exceeds CFL limit {cfl_dt:.4f}"

        # Symplectic leapfrog + exact reversal
        psi0 = v_rand.copy()
        psi1 = self.taylor_step(m_chk, psi0, dt, order=10)
        n0_s = float(np.real(np.vdot(psi0, psi1)))
        e0_s = float(np.real(np.vdot(psi0, self.apply_H(m_chk, psi1))))

        pp = psi0.copy()
        pc = psi1.copy()
        max_dn = 0.0
        max_de = 0.0
        for _ in range(n_steps):
            pn = pp - 2j * dt * self.apply_H(m_chk, pc)
            pp, pc = pc, pn
            ns = float(np.real(np.vdot(pp, pc)))
            es = float(np.real(np.vdot(pp, self.apply_H(m_chk, pc))))
            max_dn = max(max_dn, abs(ns - n0_s))
            max_de = max(max_de, abs(es - e0_s))

        rp = pc.copy()
        rc = pp.copy()
        for _ in range(n_steps):
            rn = rp + 2j * dt * self.apply_H(m_chk, rc)
            rp, rc = rc, rn
        rev_err = float(np.linalg.norm(rc - psi0))

        return {
            "N_tot_ref": self.N_tot,
            "skew_err": skew_err,
            "anticomm_err": anticomm_err,
            "h2_err": h2_err,
            "b0": bettis[0],
            "b1": bettis[1],
            "b2": bettis[2],
            "b3": bettis[3],
            "index_kd": index_kd,
            "norm_delta_hodge": norm_delta,
            "cfl_dt": cfl_dt,
            "dt_ref": float(dt),
            "max_dN": max_dn,
            "max_dE": max_de,
            "rev_err": rev_err,
        }

    def _evolve_packet_vg(
        self,
        k_vec: np.ndarray,
        m_val: float,
        x0: np.ndarray,
        dt: float,
        n_steps: int,
        capture_slice: bool = False,
    ) -> dict[str, object]:
        """Launch a dressed packet and extract <H>, <Gamma>, and linear group velocity v_g."""
        u_dir = np.asarray(k_vec, dtype=np.float64)
        u_dir = u_dir / float(np.linalg.norm(u_dir))
        psi0, p_eff, _ = self.make_dressed_packet(k_vec, m_val, x0, sigma=2.4, n_dress=5, pure_even=False)
        e_ham = float(np.real(np.vdot(psi0, self.apply_H(m_val, psi0))))
        gam_p = float(np.real(np.vdot(psi0, self.gamma * psi0)))

        psi1 = self.taylor_step(m_val, psi0, dt, order=10)
        proj_all = self.pos_all @ u_dir
        ts = np.arange(n_steps + 1, dtype=np.float64) * dt
        centroids = np.zeros(n_steps + 1, dtype=np.float64)

        w0 = np.abs(psi0) ** 2
        centroids[0] = float(np.dot(w0, proj_all) / np.sum(w0))
        w1 = np.abs(psi1) ** 2
        centroids[1] = float(np.dot(w1, proj_all) / np.sum(w1))

        pp = psi0
        pc = psi1
        for s in range(2, n_steps + 1):
            pn = pp - 2j * dt * self.apply_H(m_val, pc)
            pp, pc = pc, pn
            ws = np.abs(pc) ** 2
            centroids[s] = float(np.dot(ws, proj_all) / np.sum(ws))

        vg = float(np.polyfit(ts, centroids, 1)[0])
        res: dict[str, object] = {
            "vg": vg,
            "E_ham": e_ham,
            "gamma_parity": gam_p,
            "p_eff": p_eff,
            "x_final": float(centroids[-1]),
        }
        if capture_slice:
            m_eq = np.abs(self.cx.pos0[:, 2]) < 0.75
            res["slice_x"] = self.cx.pos0[m_eq, 0]
            res["slice_y"] = self.cx.pos0[m_eq, 1]
            res["slice_prob0"] = np.abs(pc[: self.N0][m_eq]) ** 2
        return res

    def audit_relativistic_dispersion_and_isotropy(
        self,
        dt: float = 0.08,
        n_steps: int = 60,
    ) -> tuple[dict[str, float], list[dict[str, float]], dict[str, object]]:
        """Exp 9F: measure 3D group-velocity isotropy and massive E^2=p^2+m^2 dispersion."""
        dirs_iso = (
            ("+x", np.array([1.0, 0.0, 0.0], dtype=np.float64)),
            ("+y", np.array([0.0, 1.0, 0.0], dtype=np.float64)),
            ("37deg", np.array([np.cos(np.radians(37.0)), np.sin(np.radians(37.0)), 0.0], dtype=np.float64)),
            ("111", np.array([1.0, 1.0, 1.0], dtype=np.float64) / np.sqrt(3.0)),
        )
        vgs_iso: list[float] = []
        m0_x_res: dict[str, object] | None = None
        for lbl, ud in dirs_iso:
            r_iso = self._evolve_packet_vg(
                0.85 * ud, 0.0, -2.5 * ud, dt=dt, n_steps=n_steps, capture_slice=(lbl == "+x")
            )
            vgs_iso.append(float(r_iso["vg"]))
            if lbl == "+x":
                m0_x_res = r_iso

        assert m0_x_res is not None
        vg_m0 = float(np.mean(vgs_iso))
        cv_pct = float(np.std(vgs_iso) / vg_m0 * 100.0)

        masses = (0.0, 0.25, 0.50, 0.85, 1.25, 1.80)
        u_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x0_x = np.array([-2.5, 0.0, 0.0], dtype=np.float64)
        p_base = float(m0_x_res["p_eff"])

        rows: list[dict[str, float]] = []
        m125_res: dict[str, object] | None = None
        for mv in masses:
            if mv == 0.0:
                r_m = m0_x_res
            else:
                r_m = self._evolve_packet_vg(
                    0.85 * u_x, mv, x0_x, dt=dt, n_steps=n_steps, capture_slice=(abs(mv - 1.25) < 1e-9)
                )
            if abs(mv - 1.25) < 1e-9:
                m125_res = r_m

            e_exact = float(np.sqrt(p_base * p_base + mv * mv))
            vg_exact = float(vg_m0 * p_base / e_exact)
            inv_gam_exact = float(mv / e_exact)
            rows.append(
                {
                    "m": float(mv),
                    "p_base": p_base,
                    "E_ham": float(r_m["E_ham"]),
                    "E_exact": e_exact,
                    "v_g_meas": float(r_m["vg"]),
                    "v_g_rel_exact": vg_exact,
                    "gamma_parity_meas": float(r_m["gamma_parity"]),
                    "inv_gamma_exact": inv_gam_exact,
                }
            )

        assert m125_res is not None
        e_h_arr = np.array([r["E_ham"] for r in rows], dtype=np.float64)
        e_ex_arr = np.array([r["E_exact"] for r in rows], dtype=np.float64)
        vg_m_arr = np.array([r["v_g_meas"] for r in rows], dtype=np.float64)
        vg_ex_arr = np.array([r["v_g_rel_exact"] for r in rows], dtype=np.float64)
        gam_m_arr = np.array([r["gamma_parity_meas"] for r in rows], dtype=np.float64)
        gam_ex_arr = np.array([r["inv_gamma_exact"] for r in rows], dtype=np.float64)

        summary = {
            "vg_m0_mean": vg_m0,
            "isotropy_cv_pct": cv_pct,
            "R2_E2": _r2_score(e_h_arr**2, e_ex_arr**2),
            "R2_vg": _r2_score(vg_m_arr, vg_ex_arr),
            "R2_gamma": _r2_score(gam_m_arr, gam_ex_arr),
        }
        vis_data: dict[str, object] = {
            "slice_x": m0_x_res["slice_x"],
            "slice_y": m0_x_res["slice_y"],
            "prob_m0": m0_x_res["slice_prob0"],
            "prob_m125": m125_res["slice_prob0"],
            "x_final_m0": float(m0_x_res["x_final"]),
            "x_final_m125": float(m125_res["x_final"]),
            "x_init": -2.5,
        }
        return summary, rows, vis_data

    def audit_zitterbewegung_mono(
        self,
        m_val: float = 0.85,
        dt: float = 0.05,
        n_steps: int = 192,
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """Exp 9G-1: evolve pure-even excited eigenmode u_{0,5} against analytic Compton curve."""
        ev0, vec0 = eigsh(self.D0, k=8, sigma=-1e-4, which="LM")
        ord0 = np.argsort(ev0)
        lam5 = float(ev0[ord0[5]])
        u05 = vec0[:, ord0[5]]
        e_z = float(np.sqrt(lam5 + float(m_val) ** 2))

        psi0 = np.zeros(self.N_tot, dtype=np.complex128)
        psi0[: self.N0] = u05
        psi1 = self.taylor_step(m_val, psi0, dt, order=10)

        ts = np.arange(n_steps + 1, dtype=np.float64) * dt
        p_odd = np.zeros(n_steps + 1, dtype=np.float64)
        p_odd[1] = float(np.sum(np.abs(psi1[self.odd_mask]) ** 2))
        pp = psi0
        pc = psi1
        for s in range(2, n_steps + 1):
            pn = pp - 2j * dt * self.apply_H(m_val, pc)
            pp, pc = pc, pn
            p_odd[s] = float(np.sum(np.abs(pc[self.odd_mask]) ** 2))

        p_exact = (lam5 / (2.0 * e_z * e_z)) * (1.0 - np.cos(2.0 * e_z * ts))
        metrics = {
            "lam5": lam5,
            "E_mono": e_z,
            "R2_mono": _r2_score(p_odd, p_exact),
            "max_err_mono": float(np.max(np.abs(p_odd - p_exact))),
        }
        series = {
            "t_mono": ts,
            "P_odd_mono": p_odd,
            "P_odd_mono_exact": p_exact,
        }
        return metrics, series

    def audit_zitterbewegung_packet(
        self,
        k_mag: float = 0.80,
        m_val: float = 0.85,
        dt: float = 0.08,
        n_steps: int = 120,
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """Exp 9G-2: track localized pure-even packet Lock-1979 Zitterbewegung frequency & damping."""
        psi0, p_w, e_w = self.make_dressed_packet(
            np.array([float(k_mag), 0.0, 0.0], dtype=np.float64),
            m_val,
            np.array([-2.0, 0.0, 0.0], dtype=np.float64),
            sigma=2.5,
            n_dress=5,
            pure_even=True,
        )
        psi1 = self.taylor_step(m_val, psi0, dt, order=10)
        ts = np.arange(n_steps + 1, dtype=np.float64) * dt
        p_odd = np.zeros(n_steps + 1, dtype=np.float64)
        p_odd[1] = float(np.sum(np.abs(psi1[self.odd_mask]) ** 2))
        pp = psi0
        pc = psi1
        for s in range(2, n_steps + 1):
            pn = pp - 2j * dt * self.apply_H(m_val, pc)
            pp, pc = pc, pn
            p_odd[s] = float(np.sum(np.abs(pc[self.odd_mask]) ** 2))

        peaks_t: list[float] = []
        peaks_val: list[float] = []
        for s in range(2, n_steps - 1):
            if p_odd[s] > p_odd[s - 1] and p_odd[s] >= p_odd[s + 1] and p_odd[s] > 0.15:
                y1, y2, y3 = p_odd[s - 1], p_odd[s], p_odd[s + 1]
                denom = y1 - 2.0 * y2 + y3
                delta = 0.5 * (y1 - y3) / denom if abs(denom) > 1e-12 else 0.0
                peaks_t.append(float(ts[s] + delta * dt))
                peaks_val.append(float(y2 - 0.125 * ((y1 - y3) ** 2) / denom) if abs(denom) > 1e-12 else float(y2))

        assert len(peaks_t) >= 3, f"Expected >= 3 Zitterbewegung peaks, got {len(peaks_t)}"
        t_z = float(np.mean(np.diff(np.asarray(peaks_t[:3], dtype=np.float64))))
        omega_z_meas = float(2.0 * np.pi / t_z)
        omega_z_exact = float(2.0 * e_w)

        metrics = {
            "p_pkt": p_w,
            "E_pkt": e_w,
            "omega_z_meas": omega_z_meas,
            "omega_z_exact": omega_z_exact,
            "omega_z_err_pct": float((omega_z_meas / omega_z_exact - 1.0) * 100.0),
            "peak1_pkt": peaks_val[0],
            "peak2_pkt": peaks_val[1],
            "peak3_pkt": peaks_val[2],
        }
        series = {
            "t_pkt": ts,
            "P_odd_pkt": p_odd,
        }
        return metrics, series

    def audit_fermion_doubling_spectrum(
        self,
        l_cubic: int = 16,
    ) -> tuple[dict[str, float], list[dict[str, float]]]:
        """Exp 9H: compare AKN KD integrated state density vs. 2-flavor Weyl, cubic KD, and naive cubic."""
        ev_list: list[np.ndarray] = []
        e_safe = float(np.inf)
        for dk, nk in ((self.D0, 28), (self.D1, 68), (self.D2, 68), (self.D3, 28)):
            evs = np.maximum(eigsh(dk, k=nk, sigma=-1e-4, which="LM", return_eigenvectors=False), 0.0)
            sq = np.sqrt(evs)
            ev_list.append(sq)
            e_safe = min(e_safe, float(np.max(sq)))
        e_akn = np.concatenate(ev_list)
        v_akn = float(np.sum(self.cx.cell_vols))

        ks = 2.0 * np.pi * np.arange(l_cubic, dtype=np.float64) / float(l_cubic)
        kx, ky, kz = np.meshgrid(ks, ks, ks, indexing="ij")
        e_cub_kd = 2.0 * np.sqrt(np.sin(0.5 * kx) ** 2 + np.sin(0.5 * ky) ** 2 + np.sin(0.5 * kz) ** 2).ravel()
        e_naive = np.sqrt(np.sin(kx) ** 2 + np.sin(ky) ** 2 + np.sin(kz) ** 2).ravel()
        v_cub = float(l_cubic**3)

        e_cuts = np.linspace(0.35, min(0.95, e_safe - 0.01), 13)
        rows: list[dict[str, float]] = []
        for ec in e_cuts:
            ecf = float(ec)
            nw = float((8.0 / (6.0 * (np.pi**2))) * (ecf**3))
            na = float(np.sum(e_akn <= ecf)) / v_akn
            nc = 8.0 * float(np.sum(e_cub_kd <= ecf)) / v_cub
            nn = 8.0 * float(np.sum(e_naive <= ecf)) / v_cub
            rows.append(
                {
                    "E_cut": ecf,
                    "N_over_V_weyl": nw,
                    "N_over_V_akn_kd": na,
                    "N_over_V_cubic_kd": nc,
                    "N_over_V_naive_cubic": nn,
                    "akn_over_weyl": float(na / nw),
                    "naive_over_weyl": float(nn / nw),
                }
            )

        akn_hi = float(np.mean([r["akn_over_weyl"] for r in rows[-6:]]))
        naive_hi = float(np.mean([r["naive_over_weyl"] for r in rows[-6:]]))
        summary = {
            "e_safe": e_safe,
            "V_akn": v_akn,
            "akn_over_weyl_hi": akn_hi,
            "naive_over_weyl_hi": naive_hi,
            "doubler_suppression_x": float(naive_hi / akn_hi),
        }
        return summary, rows
