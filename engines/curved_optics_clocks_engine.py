r"""Paper 3 live engine for 3D kinematic time dilation and cell-vs-gap curved optics (Exp B1-B3).

Implements:
- ``zero_crossing_freq``: zero-FFT frequency extraction via zero crossings
- ``CellGapMaxwellEngine``: per-cell ``(eps_c, mu_inv_c)`` Whitney Maxwell leapfrog
- ``ConsistentWhitneyWaveguideEngine``: consistent-``M0`` 3D waveguide for ``L1``/``L2`` clocks
- ``CellGapGravityEngine``: EM self-gravitation coupling weight ``eta`` (kugelblitz & Birkhoff)

Reads existing repository modules read-only:
- ``engines.whitney_hodge_akn`` (``PrunedWhitneyAKNComplex``)
- ``engines.elastic_metric_strain_akn`` (``RiemannianWhitneyHelper``, ``_T1``, ``_M1_1D``,
  ``_ONES2``, ``_S_FACE_MAT``)
- ``engines.coupled_semiclassical_akn`` (``CoupledSemiclassicalAKNEngine``,
  ``BornInfeldWhitneyGravitySolver``, ``extract_cell_geometry``)

Strictly zero FFT libraries or FFT-based routines are used anywhere.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import bmat, block_diag, coo_matrix, csc_matrix, diags
from scipy.sparse.linalg import LinearOperator, gmres, splu

_REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "engines").is_dir() and (p / "core").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.coupled_semiclassical_akn import (  # noqa: E402
    BornInfeldWhitneyGravitySolver,
    CoupledSemiclassicalAKNEngine,
    extract_cell_geometry,
)
from engines.elastic_metric_strain_akn import (  # noqa: E402
    RiemannianWhitneyHelper,
    _M1_1D,
    _ONES2,
    _S_FACE_MAT,
    _T1,
)
from engines.whitney_hodge_akn import PrunedWhitneyAKNComplex  # noqa: E402

# 3-point Gauss-Legendre rule on [0, 1]
_GL3_X: np.ndarray = 0.5 + 0.5 * np.array([-math.sqrt(0.6), 0.0, math.sqrt(0.6)], dtype=np.float64)
_GL3_W: np.ndarray = 0.5 * np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0], dtype=np.float64)
# Keep referenced templates explicitly available for audits
_REF_TEMPLATES = (_T1, _M1_1D, _ONES2, _S_FACE_MAT)


def zero_crossing_freq(t_arr: np.ndarray, sig: np.ndarray, t_lo: float, t_hi: float) -> tuple[float, int]:
    """Extract angular frequency ``omega = pi / mean(half_period)`` via zero crossings (zero FFT)."""
    mask = (t_arr >= t_lo) & (t_arr <= t_hi)
    tw = t_arr[mask]
    yw = sig[mask] - float(np.mean(sig[mask]))
    zcs: list[float] = []
    for i in range(len(yw) - 1):
        y0, y1 = float(yw[i]), float(yw[i + 1])
        if y0 == 0.0:
            zcs.append(float(tw[i]))
        elif y0 * y1 < 0.0:
            frac = -y0 / (y1 - y0)
            zcs.append(float(tw[i] + frac * (tw[i + 1] - tw[i])))
    if len(zcs) < 2:
        return 0.0, len(zcs)
    return float(math.pi / float(np.mean(np.diff(zcs)))), len(zcs)


# ---------------------------------------------------------------------------
# 2.1 Shared Cell-Gap Maxwell Assembler & Symplectic (D, B) Integrator (Exp B2)
# ---------------------------------------------------------------------------
class CellGapMaxwellEngine:
    """Exact per-cell (eps_c, mu_inv_c) Whitney Maxwell engine with symplectic (D, B) leapfrog."""

    def __init__(self, cx: PrunedWhitneyAKNComplex) -> None:
        self.cx = cx
        self.helper = RiemannianWhitneyHelper(cx)
        self.M1_flat_c = np.ascontiguousarray([cx.loc_M1[abc] for abc in cx.cell_abc], dtype=np.float64)
        self.M2_flat_c = np.ascontiguousarray([cx.loc_M2[abc] for abc in cx.cell_abc], dtype=np.float64)

        d0_coo = cx.d0.tocoo()
        tail = np.empty(cx.N1, dtype=np.int32)
        tail[d0_coo.row[d0_coo.data < 0.0]] = d0_coo.col[d0_coo.data < 0.0]
        self.gl3_pts = cx.pos0[tail][:, None, :] + _GL3_X[None, :, None] * cx.edge_vec[:, None, :]
        self.lu_M1_flat = splu(cx.M1)
        L0_f = (cx.d0T @ cx.M1 @ cx.d0).tocsc()
        self.free_v = np.arange(1, cx.N0, dtype=np.int32)
        self.lu_L0_free = splu(L0_f[self.free_v][:, self.free_v].tocsc())

    def assemble_cell_gap_maxwell(
        self,
        eps_c: np.ndarray,
        mu_inv_c: np.ndarray,
        factorize: bool = True,
    ) -> dict[str, object]:
        """Assemble ``M_{1,eps}`` and ``M_{2,mu^{-1}}`` for per-cell ``eps_c > 0, mu_inv_c > 0``."""
        ec = np.asarray(eps_c, dtype=np.float64)
        mc = np.asarray(mu_inv_c, dtype=np.float64)
        if np.any(ec <= 0.0) or not np.all(np.isfinite(ec)):
            raise ValueError("Invalid non-positive or non-finite eps_c.")
        if np.any(mc <= 0.0) or not np.all(np.isfinite(mc)):
            raise ValueError("Invalid non-positive or non-finite mu_inv_c.")

        M1_c = ec[:, None, None] * self.M1_flat_c
        M2_c = mc[:, None, None] * self.M2_flat_c
        M1_eps = coo_matrix((M1_c.ravel(), (self.helper._r1, self.helper._c1)), shape=(self.cx.N1, self.cx.N1)).tocsc()
        M2_mu = coo_matrix((M2_c.ravel(), (self.helper._r2, self.helper._c2)), shape=(self.cx.N2, self.cx.N2)).tocsc()
        M1_eps = (0.5 * (M1_eps + M1_eps.T)).tocsc()
        M2_mu = (0.5 * (M2_mu + M2_mu.T)).tocsc()
        lu_M1 = splu(M1_eps) if factorize else None
        return {
            "M1_eps": M1_eps,
            "M2_muinv": M2_mu,
            "M1_c": M1_c,
            "M2_c": M2_c,
            "lu_M1": lu_M1,
        }

    def verify_uniform_constitutive(
        self,
        eps_val: float = 1.7,
        mu_inv_val: float = 0.6,
    ) -> dict[str, float]:
        """Verify uniform constitutive speed ``c = sqrt(mu^{-1}/eps)`` and impedance ``Z = sqrt(1/(eps*mu^{-1}))``."""
        ec = np.full(self.cx.N3, float(eps_val), dtype=np.float64)
        mc = np.full(self.cx.N3, float(mu_inv_val), dtype=np.float64)
        sys_m = self.assemble_cell_gap_maxwell(ec, mc, factorize=False)
        M1_eps: csc_matrix = sys_m["M1_eps"]  # type: ignore[assignment]
        M2_mu: csc_matrix = sys_m["M2_muinv"]  # type: ignore[assignment]
        v_test = np.array([0.7, -0.4, 0.5], dtype=np.float64)
        b_test = np.array([-0.3, 0.8, 0.6], dtype=np.float64)
        e_vec = self.cx.edge_vec @ v_test
        b_vec = (self.cx.f_nrm * self.cx.f_area[:, None]) @ b_test
        V0 = float(np.sum(self.helper.vol0))
        eps_eff = float(e_vec @ (M1_eps @ e_vec)) / (V0 * float(np.dot(v_test, v_test)))
        mu_inv_eff = float(b_vec @ (M2_mu @ b_vec)) / (V0 * float(np.dot(b_test, b_test)))
        c_num = math.sqrt(mu_inv_eff / eps_eff)
        z_num = math.sqrt(1.0 / (eps_eff * mu_inv_eff))
        c_ex = math.sqrt(mu_inv_val / eps_val)
        z_ex = math.sqrt(1.0 / (eps_val * mu_inv_val))
        return {
            "eps_eff": eps_eff,
            "mu_inv_eff": mu_inv_eff,
            "c_num": c_num,
            "c_exact": c_ex,
            "c_rel_err": abs(c_num - c_ex) / c_ex,
            "Z_num": z_num,
            "Z_exact": z_ex,
            "Z_rel_err": abs(z_num - z_ex) / z_ex,
        }

    def project_1form_gl3(self, field_fn) -> np.ndarray:
        vals = np.asarray(field_fn(self.gl3_pts.reshape(-1, 3)), dtype=np.float64).reshape(self.cx.N1, 3, 3)
        return np.sum(np.einsum("q,eqd->ed", _GL3_W, vals) * self.cx.edge_vec, axis=1)

    def make_right_moving_pulse(
        self,
        x0: tuple[float, float, float],
        k_x: float = 0.80,
        sig_par: float = 0.85,
        sig_perp: float = 1.80,
        pol_axis: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build strictly Gauss-free (``d0^T D0 = 0``, ``d2 B0 = 0``) right-moving pulse ``(D0, B0)``."""
        x0_arr = np.asarray(x0, dtype=np.float64)
        p_hat = np.zeros(3, dtype=np.float64)
        p_hat[pol_axis] = 1.0

        def _a_fn(pts: np.ndarray) -> np.ndarray:
            d = pts - x0_arr[None, :]
            g = np.exp(-0.5 * (d[:, 0] / sig_par) ** 2 - 0.5 * (d[:, 1] ** 2 + d[:, 2] ** 2) / (sig_perp * sig_perp))
            return (g * np.cos(k_x * d[:, 0]))[:, None] * p_hat[None, :]

        def _e_fn(pts: np.ndarray) -> np.ndarray:
            d = pts - x0_arr[None, :]
            g = np.exp(-0.5 * (d[:, 0] / sig_par) ** 2 - 0.5 * (d[:, 1] ** 2 + d[:, 2] ** 2) / (sig_perp * sig_perp))
            ap = (-(d[:, 0] / (sig_par * sig_par)) * np.cos(k_x * d[:, 0]) - k_x * np.sin(k_x * d[:, 0])) * g
            return ap[:, None] * p_hat[None, :]

        B0 = self.cx.d1 @ self.project_1form_gl3(_a_fn)
        Er = self.project_1form_gl3(_e_fn)
        phi = np.zeros(self.cx.N0, dtype=np.float64)
        phi[self.free_v] = self.lu_L0_free.solve((self.cx.d0T @ (self.cx.M1 @ Er))[self.free_v])
        E0 = Er - self.cx.d0 @ phi
        uE0 = float(E0 @ (self.cx.M1 @ E0))
        uB0 = float(B0 @ (self.cx.M2 @ B0))
        E0 *= math.sqrt(uB0 / max(uE0, 1e-30))
        D0 = self.cx.M1 @ E0
        return D0, B0

    def step_leapfrog_DB(
        self,
        sys_m: dict[str, object],
        D: np.ndarray,
        B: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance ``(D, B)`` by one symmetric symplectic Störmer-Verlet step."""
        lu1 = sys_m["lu_M1"]
        M2: csc_matrix = sys_m["M2_muinv"]  # type: ignore[assignment]
        B_h = B - (0.5 * dt) * (self.cx.d1 @ lu1.solve(D))  # type: ignore[union-attr]
        D_n = D + dt * (self.cx.d1T @ (M2 @ B_h))
        B_n = B_h - (0.5 * dt) * (self.cx.d1 @ lu1.solve(D_n))  # type: ignore[union-attr]
        return D_n, B_n

    def cell_energy_DB(
        self,
        sys_m: dict[str, object],
        D: np.ndarray,
        B: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        E = sys_m["lu_M1"].solve(D)  # type: ignore[union-attr]
        M1_c: np.ndarray = sys_m["M1_c"]  # type: ignore[assignment]
        M2_c: np.ndarray = sys_m["M2_c"]  # type: ignore[assignment]
        ec = E[self.cx.cell_en]
        bc = B[self.cx.cell_fn]
        u_c = 0.5 * (np.einsum("ci,cij,cj->c", ec, M1_c, ec) + np.einsum("ci,cij,cj->c", bc, M2_c, bc))
        return E, u_c, float(np.sum(u_c))

    def run_pulse(
        self,
        sys_m: dict[str, object],
        D0: np.ndarray,
        B0: np.ndarray,
        dt: float,
        n_steps: int,
        x_det: float = 2.4,
        det_sig: float = 0.6,
        x_back: float = -1.5,
        snap_steps: tuple[int, ...] = (),
        n_rev: int = 0,
    ) -> dict[str, object]:
        D = D0.copy()
        B = B0.copy()
        d_ref = max(float(np.linalg.norm(D0)), 1e-30)
        b_ref = max(float(np.linalg.norm(B0)), 1e-30)
        w_det = np.exp(-0.5 * ((self.cx.cell_ctr[:, 0] - x_det) / det_sig) ** 2)
        mask_back = self.cx.cell_ctr[:, 0] < x_back

        t_arr = np.arange(n_steps + 1, dtype=np.float64) * dt
        det_tr = np.zeros(n_steps + 1, dtype=np.float64)
        back_tr = np.zeros(n_steps + 1, dtype=np.float64)
        snaps: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        snap_set = set(snap_steps)

        E, u0, H0 = self.cell_energy_DB(sys_m, D, B)
        det_tr[0] = float(np.dot(w_det, u0)) / max(H0, 1e-30)
        back_tr[0] = float(np.sum(u0[mask_back])) / max(H0, 1e-30)
        if 0 in snap_set:
            snaps[0] = (E.copy(), B.copy())

        max_dH = 0.0
        max_gauss = float(np.max(np.abs(self.cx.d0T @ D))) / d_ref
        max_divb = float(np.max(np.abs(self.cx.d2 @ B))) / b_ref

        for s in range(1, n_steps + 1):
            D, B = self.step_leapfrog_DB(sys_m, D, B, dt)
            E, uc, Hs = self.cell_energy_DB(sys_m, D, B)
            det_tr[s] = float(np.dot(w_det, uc)) / max(H0, 1e-30)
            back_tr[s] = float(np.sum(uc[mask_back])) / max(H0, 1e-30)
            if s in snap_set:
                snaps[s] = (E.copy(), B.copy())
            max_dH = max(max_dH, abs(Hs - H0) / max(H0, 1e-30))
            max_gauss = max(max_gauss, float(np.max(np.abs(self.cx.d0T @ D))) / d_ref)
            max_divb = max(max_divb, float(np.max(np.abs(self.cx.d2 @ B))) / b_ref)

        ip = int(np.argmax(det_tr))
        if 0 < ip < len(det_tr) - 1:
            y0, y1, y2 = float(det_tr[ip - 1]), float(det_tr[ip]), float(det_tr[ip + 1])
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-30 else 0.0
        else:
            delta = 0.0
        t_peak = (ip + delta) * dt
        t_mean_det = float(np.dot(t_arr, det_tr) / max(float(np.sum(det_tr)), 1e-30))

        rev_err = 0.0
        if n_rev > 0:
            Dr, Br = D0.copy(), B0.copy()
            for _ in range(n_rev):
                Dr, Br = self.step_leapfrog_DB(sys_m, Dr, Br, dt)
            for _ in range(n_rev):
                Dr, Br = self.step_leapfrog_DB(sys_m, Dr, Br, -dt)
            rev_err = max(float(np.linalg.norm(Dr - D0)) / d_ref, float(np.linalg.norm(Br - B0)) / b_ref)

        return {
            "t": t_arr,
            "det_trace": det_tr,
            "back_frac": back_tr,
            "t_peak": float(t_peak),
            "t_mean_det": t_mean_det,
            "snaps": snaps,
            "H0": float(H0),
            "max_dH_rel": float(max_dH),
            "max_gauss_rel": float(max_gauss),
            "max_divb_rel": float(max_divb),
            "rev_err": float(rev_err),
        }

    def scattered_back_fraction(
        self,
        snap_model: tuple[np.ndarray, np.ndarray],
        snap_flat: tuple[np.ndarray, np.ndarray],
        H0_flat: float,
        x_back: float = -1.5,
    ) -> float:
        """Compute flat-norm energy of difference field ``(E-E_flat, B-B_flat)`` in ``x < x_back``."""
        dE = snap_model[0] - snap_flat[0]
        dB = snap_model[1] - snap_flat[1]
        ec = dE[self.cx.cell_en]
        bc = dB[self.cx.cell_fn]
        us = 0.5 * (
            np.einsum("ci,cij,cj->c", ec, self.M1_flat_c, ec) + np.einsum("ci,cij,cj->c", bc, self.M2_flat_c, bc)
        )
        return float(np.sum(us[self.cx.cell_ctr[:, 0] < x_back]) / max(H0_flat, 1e-30))


# ---------------------------------------------------------------------------
# 2.2 Consistent-M0 3D AKN Waveguide Engine (Exp B1: L1 vs L2 Time Dilation)
# ---------------------------------------------------------------------------
class ConsistentWhitneyWaveguideEngine:
    """Single-component 3D AKN waveguide using consistent M0 for clean passband clock dilation."""

    def __init__(self, x_max: float = 16.0, r_perp: float = 2.40) -> None:
        self.x_max = float(x_max)
        self.r_perp = float(r_perp)
        self.cx = PrunedWhitneyAKNComplex(
            R_phys=x_max + 0.5,
            domain_fn=lambda p: abs(p[0]) <= x_max and (p[1] ** 2 + p[2] ** 2 <= r_perp * r_perp),
        )
        self.geom = extract_cell_geometry(self.cx)
        assert self.geom.face_components == 1

        cx = self.cx
        N0, N1, N2, N3 = cx.N0, cx.N1, cx.N2, cx.N3
        self.M_cons = block_diag([cx.M0, cx.M1, cx.M2, cx.M3], format="csr")
        self.gam = np.concatenate([np.ones(N0), -np.ones(N1), np.ones(N2), -np.ones(N3)])
        self.D_csr = bmat(
            [
                [csc_matrix((N0, N0)), csc_matrix((N0, N1)), csc_matrix((N0, N2)), csc_matrix((N0, N3))],
                [cx.d0, csc_matrix((N1, N1)), csc_matrix((N1, N2)), csc_matrix((N1, N3))],
                [csc_matrix((N2, N0)), cx.d1, csc_matrix((N2, N2)), csc_matrix((N2, N3))],
                [csc_matrix((N3, N0)), csc_matrix((N3, N1)), cx.d2, csc_matrix((N3, N3))],
            ],
            format="csr",
        )
        self.D_T_csr = self.D_csr.T.tocsr()
        self.A_cons = (self.M_cons @ self.D_csr - self.D_T_csr @ self.M_cons).tocsr()
        self.M_gam = (self.M_cons @ diags(self.gam, format="csr")).tocsr()

        self.lu_M0 = splu(cx.M0, permc_spec="MMD_AT_PLUS_A")
        self.lu_M1 = splu(cx.M1, permc_spec="MMD_AT_PLUS_A")
        self.lu_M2 = splu(cx.M2, permc_spec="MMD_AT_PLUS_A")
        self.inv_s3 = 1.0 / cx.M3.diagonal()
        self.s0_row = np.asarray(cx.M0.sum(axis=1)).ravel()

        def _minv(v: np.ndarray) -> np.ndarray:
            s1 = N0 + N1
            s2 = s1 + N2
            out = np.empty_like(v)
            out[:N0] = self.lu_M0.solve(v[:N0].real) + 1j * self.lu_M0.solve(v[:N0].imag)
            out[N0:s1] = self.lu_M1.solve(v[N0:s1].real) + 1j * self.lu_M1.solve(v[N0:s1].imag)
            out[s1:s2] = self.lu_M2.solve(v[s1:s2].real) + 1j * self.lu_M2.solve(v[s1:s2].imag)
            out[s2:] = self.inv_s3 * v[s2:]
            return out

        self.M_pre = LinearOperator((cx.N_tot, cx.N_tot), matvec=_minv, dtype=np.complex128)

        # Exact (0,1)-form spectral basis for state preparation and lumped D0 UV-rollover reference
        L0_d = (cx.d0T @ cx.M1 @ cx.d0).toarray()
        M0_c = cx.M0.toarray()
        w0_c, V0_c = eigh(L0_d, M0_c)
        self.w0_cons = np.maximum(w0_c, 0.0)
        self.V0_cons = V0_c
        self.M0_cons_arr = M0_c
        L_bar = 2.0 * x_max
        self.c_akn = float(
            np.mean([math.sqrt(self.w0_cons[n]) / (n * math.pi / L_bar) for n in range(1, 5)])
        )

        D0_arr = cx.D0.toarray()
        w0_l, V0_l = eigh(L0_d, D0_arr)
        self.w0_lump = np.maximum(w0_l, 0.0)
        self.V0_lump = V0_l
        self.s0_lump = np.diag(D0_arr).copy()
        self.c_akn_lump = float(
            np.mean([math.sqrt(self.w0_lump[n]) / (n * math.pi / L_bar) for n in range(1, 5)])
        )

    def m_norm(self, psi: np.ndarray) -> float:
        return float(np.real(np.vdot(psi, self.M_cons @ psi)))

    def prepare_boosted_packets(
        self,
        kx: float,
        m1: float = 1.6,
        m2: float = 2.0,
        x0: float = -6.0,
        sig: float = 2.0,
    ) -> dict[str, np.ndarray]:
        """Prepare normalized exact positive-energy (m1, m2) packets and Zitterbewegung 0-form packet."""
        dx = self.cx.pos0[:, 0] - float(x0)
        p0 = np.exp(-0.5 * (dx / sig) ** 2) * np.exp(1j * float(kx) * dx)
        a = self.V0_cons.T @ (self.M0_cons_arr @ p0)
        al = a / max(float(np.linalg.norm(a)), 1e-30)

        def _make_pos(m_val: float) -> np.ndarray:
            Ej = np.sqrt(m_val * m_val + self.w0_cons)
            cj = np.sqrt(0.5 * (Ej + m_val) / Ej)
            p0_i = self.V0_cons @ (al * cj)
            p1_i = 1j * (self.cx.d0 @ (self.V0_cons @ (al * cj / (Ej + m_val))))
            psi = np.zeros(self.cx.N_tot, dtype=np.complex128)
            psi[: self.cx.N0] = p0_i
            psi[self.cx.N0 : self.cx.N0 + self.cx.N1] = p1_i
            return psi / math.sqrt(max(self.m_norm(psi), 1e-30))

        psi_zb = np.zeros(self.cx.N_tot, dtype=np.complex128)
        psi_zb[: self.cx.N0] = p0
        psi_zb /= math.sqrt(max(self.m_norm(psi_zb), 1e-30))
        return {"psi1": _make_pos(m1), "psi2": _make_pos(m2), "psi_zb": psi_zb}

    def evolve_midpoint_full3d(
        self,
        psi0: np.ndarray,
        m_val: float,
        dt: float = 0.05,
        n_steps: int = 90,
        store_states: bool = False,
    ) -> dict[str, object]:
        """Unitary implicit-midpoint evolution on full 5077-component consistent-M0 AKN waveguide."""
        H = (1j * self.A_cons + float(m_val) * self.M_gam).tocsr()
        LHS = (self.M_cons + (0.5j * dt) * H).tocsr()
        RHS = (self.M_cons - (0.5j * dt) * H).tocsr()
        psi = psi0.astype(np.complex128, copy=True)
        n0 = self.m_norm(psi)

        t_arr = np.arange(n_steps + 1, dtype=np.float64) * dt
        x0_tr = np.zeros(n_steps + 1, dtype=np.float64)
        gam_tr = np.zeros(n_steps + 1, dtype=np.float64)
        states: list[np.ndarray] | None = [psi.copy()] if store_states else None
        max_drift = 0.0
        N0 = self.cx.N0

        for s in range(n_steps + 1):
            Mp = self.M_cons @ psi
            ns = float(np.real(np.vdot(psi, Mp)))
            max_drift = max(max_drift, abs(ns - n0))
            w0 = (np.abs(psi[:N0]) ** 2) * self.s0_row
            x0_tr[s] = float(np.dot(w0, self.cx.pos0[:, 0]) / max(float(np.sum(w0)), 1e-30))
            gam_tr[s] = float(np.real(np.vdot(psi, self.gam * Mp)) / max(ns, 1e-30))
            if s < n_steps:
                psi, info = gmres(LHS, RHS @ psi, x0=psi, M=self.M_pre, rtol=1e-13, atol=1e-15, restart=40, maxiter=200)
                if info != 0:
                    raise RuntimeError(f"GMRES failed in waveguide evolution (info={info}).")
                if states is not None:
                    states.append(psi.copy())

        return {
            "t": t_arr,
            "x0_tr": x0_tr,
            "gam_tr": gam_tr,
            "max_norm_drift": float(max_drift),
            "states": states,
        }

    def eval_lumped_ref(
        self,
        kx: float,
        m1: float = 1.6,
        m2: float = 2.0,
        x0: float = -6.0,
        sig: float = 2.0,
        dt: float = 0.05,
        n_steps: int = 90,
    ) -> tuple[float, float]:
        """Exact spectral reference for lumped D0 (highlighting UV group-velocity rollover)."""
        dx = self.cx.pos0[:, 0] - float(x0)
        p0 = np.exp(-0.5 * (dx / sig) ** 2) * np.exp(1j * float(kx) * dx)
        a = self.V0_lump.T @ (self.s0_lump * p0)
        al = a / max(float(np.linalg.norm(a)), 1e-30)
        a2 = np.abs(al) ** 2
        E1 = np.sqrt(m1 * m1 + self.w0_lump)
        E2 = np.sqrt(m2 * m2 + self.w0_lump)
        c1 = np.sqrt(0.5 * (E1 + m1) / E1)
        ts = np.arange(n_steps + 1, dtype=np.float64) * dt
        xs = np.empty(n_steps + 1, dtype=np.float64)
        for s, t in enumerate(ts):
            pt = self.V0_lump @ (al * c1 * np.exp(-1j * E1 * t))
            wt = (np.abs(pt) ** 2) * self.s0_lump
            xs[s] = float(np.dot(wt, self.cx.pos0[:, 0]) / max(float(np.sum(wt)), 1e-30))
        v_grp = float(np.polyfit(ts[5:60], xs[5:60], 1)[0])
        ov = a2 @ np.exp(-1j * (E2 - E1)[:, None] * ts[None, :])
        w_clk = float(np.polyfit(ts[5:70], -np.unwrap(np.angle(ov))[5:70], 1)[0])
        return v_grp / self.c_akn_lump, w_clk


# ---------------------------------------------------------------------------
# 2.3 Cell-vs-Gap Coupled Gravity Helper (Exp B3: Kugelblitz & Birkhoff)
# ---------------------------------------------------------------------------
class CellGapGravityEngine:
    """Extends ``CoupledSemiclassicalAKNEngine`` with explicit EM-gap gravitation weight ``eta``."""

    def __init__(self, R_phys: float = 5.5) -> None:
        self.cx = PrunedWhitneyAKNComplex(R_phys=R_phys)
        self.eng = CoupledSemiclassicalAKNEngine(self.cx)
        self.bi = BornInfeldWhitneyGravitySolver(self.cx, self.eng.geom)

    def strang_step_eta(
        self,
        phi: np.ndarray,
        pi: np.ndarray,
        psi: np.ndarray,
        E: np.ndarray,
        B: np.ndarray,
        m_val: float,
        dt: float,
        kappa_G: float,
        g_max: float,
        eta: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cx = self.cx
        eng = self.eng
        gm = eng.geom
        int_v = cx.int_v

        u_c = eng.cell_lapse(phi)
        _, gU, _ = eng.grad_U_bi(phi, kappa_G, g_max)
        e_m = eng.cell_energies_kd(psi, m_val) + float(eta) * eng.cell_energies_em(E, B)
        gM = np.bincount(gm.cell_vn.ravel(), weights=np.repeat(0.125 * u_c * e_m, 8), minlength=cx.N0)
        pi_1 = pi - 0.5 * dt * (gU + gM)
        pi_1[~int_v] = 0.0
        phi_m = phi + 0.5 * dt * kappa_G * eng.inv_s0 * pi_1
        phi_m[~int_v] = 0.0

        u_m = eng.cell_lapse(phi_m)
        m0_u, m1_u, m2_u, m3_u = eng.build_Mu_blocks(u_m)

        if np.any(psi):
            rhs = eng.M_flat @ psi - 0.5j * dt * eng.apply_HM_blocks(m0_u, m1_u, m2_u, m3_u, m_val, psi)
            op = LinearOperator(
                (cx.N_tot, cx.N_tot),
                matvec=lambda v: eng.M_flat @ v + 0.5j * dt * eng.apply_HM_blocks(m0_u, m1_u, m2_u, m3_u, m_val, v),
                dtype=np.complex128,
            )
            psi_new, info = gmres(op, rhs, x0=psi, M=eng.M_pre, rtol=1e-14, atol=1e-16, restart=40, maxiter=200)
            if info != 0:
                raise RuntimeError(f"GMRES failed in strang_step_eta (info={info}).")
        else:
            psi_new = psi.copy()

        if np.any(E) or np.any(B):
            B_new = B - 0.5 * dt * (cx.d1 @ eng.lu_M1.solve(m1_u @ E))
            E_new = E + dt * eng.lu_M1.solve(cx.d1T @ (m2_u @ B_new))
            B_new = B_new - 0.5 * dt * (cx.d1 @ eng.lu_M1.solve(m1_u @ E_new))
        else:
            E_new = E.copy()
            B_new = B.copy()

        phi_new = phi_m + 0.5 * dt * kappa_G * eng.inv_s0 * pi_1
        phi_new[~int_v] = 0.0
        u_c2 = eng.cell_lapse(phi_new)
        _, gU2, _ = eng.grad_U_bi(phi_new, kappa_G, g_max)
        e_m2 = eng.cell_energies_kd(psi_new, m_val) + float(eta) * eng.cell_energies_em(E_new, B_new)
        gM2 = np.bincount(gm.cell_vn.ravel(), weights=np.repeat(0.125 * u_c2 * e_m2, 8), minlength=cx.N0)
        pi_new = pi_1 - 0.5 * dt * (gU2 + gM2)
        pi_new[~int_v] = 0.0
        return phi_new, pi_new, psi_new, E_new, B_new

    def make_central_em_template(self, sigma: float = 1.1) -> np.ndarray:
        """Build unit-energy, strictly divergence-free central magnetic 2-form ``B_src``."""
        r2_f = np.sum(self.cx.f_ctr ** 2, axis=1)
        psi2 = np.exp(-0.5 * r2_f / (sigma * sigma)) * (self.cx.f_nrm[:, 2] * self.cx.f_area)
        B_src = self.cx.d1 @ self.eng.lu_M1.solve(self.cx.d1T @ (self.cx.M2 @ psi2))
        e_b = float(np.sum(self.eng.cell_energies_em(np.zeros(self.cx.N1), B_src)))
        B_src /= math.sqrt(max(e_b, 1e-30))
        divb = float(np.max(np.abs(self.cx.d2 @ B_src)))
        assert divb < 1e-13, f"Central EM template divB={divb:.2e}"
        return B_src

    def solve_self_consistent_static_well(
        self,
        psi0: np.ndarray,
        m_val: float,
        kappa_G: float = 1.2,
        g_max: float = 1.0,
        n_fp: int = 12,
    ) -> np.ndarray:
        e_kd0 = self.eng.cell_energies_kd(psi0, m_val)
        phi = np.zeros(self.cx.N0, dtype=np.float64)
        for _ in range(n_fp):
            u_c = self.eng.cell_lapse(phi)
            rho_v = np.bincount(
                self.eng.geom.cell_vn.ravel(),
                weights=np.repeat(0.125 * u_c * e_kd0, 8),
                minlength=self.cx.N0,
            )
            phi = np.asarray(self.bi.solve_static_bi(rho_v, g_max=g_max, kappa_G=kappa_G)["phi"], dtype=np.float64)
        return phi

    def uncompile_energy_transfer(
        self,
        psi: np.ndarray,
        E: np.ndarray,
        B: np.ndarray,
        m_val: float,
        B_src: np.ndarray,
        f_prev: float,
        f_next: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Exact energy-conserving transfer from compiled KD ``psi`` into divergence-free gap ``B``."""
        if f_prev <= 1e-15:
            return psi, E, B, 0.0
        e_kd_bef = float(np.sum(self.eng.cell_energies_kd(psi, m_val)))
        e_em_bef = float(np.sum(self.eng.cell_energies_em(E, B)))
        scale = math.sqrt(max(f_next, 0.0) / f_prev)
        psi_new = psi * scale
        e_kd_aft = float(np.sum(self.eng.cell_energies_kd(psi_new, m_val)))
        dE = max(e_kd_bef - e_kd_aft, 0.0)
        if dE > 0.0:
            a_q = 0.5 * float(B_src @ (self.cx.M2 @ B_src))
            b_q = float(B @ (self.cx.M2 @ B_src))
            alpha = (-b_q + math.sqrt(max(b_q * b_q + 4.0 * a_q * dE, 0.0))) / (2.0 * a_q)
            B_new = B + alpha * B_src
        else:
            B_new = B.copy()
        e_em_aft = float(np.sum(self.eng.cell_energies_em(E, B_new)))
        err = abs((e_kd_aft + e_em_aft) - (e_kd_bef + e_em_bef))
        return psi_new, E, B_new, float(err)

    def verify_reversibility(self, eta: float = 1.0, n_rev: int = 40, dt: float = 0.04) -> float:
        psi0 = self.eng.make_positive_packet(np.zeros(3), m_val=1.8, sigma=1.1, n_occ=1.0)
        E0, B0 = self.eng.make_em_probe(np.zeros(3), k_x=1.4, sigma=1.0, amp=0.15)
        phi0 = self.solve_self_consistent_static_well(psi0, 1.8, kappa_G=1.2, g_max=1.0, n_fp=4)
        pi0 = np.zeros(self.cx.N0, dtype=np.float64)
        phi, pi, psi, E, B = phi0.copy(), pi0.copy(), psi0.copy(), E0.copy(), B0.copy()
        for _ in range(n_rev):
            phi, pi, psi, E, B = self.strang_step_eta(phi, pi, psi, E, B, 1.8, dt, 1.2, 1.0, eta)
        for _ in range(n_rev):
            phi, pi, psi, E, B = self.strang_step_eta(phi, pi, psi, E, B, 1.8, -dt, 1.2, 1.0, eta)

        errs = [
            float(np.linalg.norm(phi - phi0)) / max(float(np.linalg.norm(phi0)), 1e-30),
            float(np.linalg.norm(pi - pi0)) / max(float(np.linalg.norm(phi0)), 1e-30),
            float(np.linalg.norm(psi - psi0)) / max(float(np.linalg.norm(psi0)), 1e-30),
            float(np.linalg.norm(E - E0)) / max(float(np.linalg.norm(E0)), 1e-30),
            float(np.linalg.norm(B - B0)) / max(float(np.linalg.norm(B0)), 1e-30),
        ]
        return float(max(errs))


__all__ = [
    "CellGapGravityEngine",
    "CellGapMaxwellEngine",
    "ConsistentWhitneyWaveguideEngine",
    "zero_crossing_freq",
]
