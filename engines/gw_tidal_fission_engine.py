r"""Gravitational-Wave Resonance, Transduction & Weyl Tidal Fission Engine (Periodic AKN 3/2).

Paper 3 live engine module:
- Read-only reuse of ``engines.elastic_metric_strain_akn``, ``engines.preferred_frame_loop_akn``,
  and ``engines.akn_peierls_ehrenfest_core``.
- Zero FFT libraries or FFT routines anywhere (AST-audited by the benchmark runner).
- Implements on the boundary-free periodic ``AKN 3/2`` 3-torus (``N = (576, 1728, 1728, 576)``,
  ``L_box = 7.206829``, ``alpha_C = 0``, ``E_ext === 0``):
  1. Exact 20-type volume-preserving TT Riemannian Whitney mass assembler ``M1(g), M2(g)`` with
     ``det(g) === 1`` and strained-spectrum 18-pole Zolotarev square-root / inverse-square-root.
  2. Geodesic minimum-image multi-core mass field ``m_c(g, c)``, geodesic steric exclusion, and
     covariant canonical core dynamics ``p_k = M_core g(t) c_dot_k``.
  3. Exact midpoint-orthonormal unitary Kähler-Dirac propagator (zero Zolotarev calls inside
     GMRES) coupled to canonical curved-spacetime Peierls U(1) Maxwell fields ``(D1, B2, A1)``
     with exact adjoint Noether current, Gauss's law, ``d2 B2 = 0``, and closed midpoint-telescoping
     GW work-energy ledger.
  4. Exact vacuum Ricci-flat Weyl tidal potential (``Laplacian Phi_tidal === 0``) for the
     closed-shell 4-core magic tetrahedron (``4 -> 2 + 2`` spaghettification, zero kick, zero Coulomb).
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
from scipy.optimize import minimize, root
from scipy.sparse import bmat, block_diag, coo_matrix, csc_matrix, csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, cg, gmres

_REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "engines").is_dir() and (p / "core").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.elastic_metric_strain_akn import (  # noqa: E402
    _M1_1D,
    _ONES2,
    _S_FACE_MAT,
    _T1,
    traceless_expm_batch,
)
from engines.preferred_frame_loop_akn import PeriodicBlochWhitneyAKN  # noqa: E402
from engines.akn_peierls_ehrenfest_core import (  # noqa: E402
    PeriodicAKNEhrenfestEngine,
    PeriodicAKNRadiativeEhrenfestEngine,
    _hht_inv_sqrt_poles,
    _multishift_cg,
)


def h5_from_traceless_H(H: np.ndarray) -> np.ndarray:
    """Map a 3x3 symmetric traceless matrix ``H`` to the 5-component strain basis."""
    return np.array(
        [
            0.5 * (H[0, 0] - H[1, 1]),
            H[0, 1],
            H[0, 2],
            H[1, 2],
            0.5 * math.sqrt(3.0) * H[2, 2],
        ],
        dtype=np.float64,
    )


def orthonormal_triad(e1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(e1, e2, e3, E_plus, E_cross)`` for unit bond direction ``e1``."""
    u = np.asarray(e1, dtype=np.float64)
    u = u / float(np.linalg.norm(u))
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(u, ref))) >= 0.85:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e2 = ref - float(np.dot(ref, u)) * u
    e2 /= float(np.linalg.norm(e2))
    e3 = np.cross(u, e2)
    e3 /= float(np.linalg.norm(e3))
    E_plus = np.outer(u, u) - np.outer(e2, e2)
    E_cross = np.outer(u, e2) + np.outer(e2, u)
    return u, e2, e3, E_plus, E_cross


def tt_gw_metric(
    h_plus: float,
    h_cross: float,
    E_plus: np.ndarray,
    E_cross: np.ndarray,
) -> np.ndarray:
    """Return exact volume-preserving SPD metric ``g = exp(h_+ E_+ + h_x E_x)``."""
    if h_plus == 0.0 and h_cross == 0.0:
        return np.eye(3, dtype=np.float64)
    H = float(h_plus) * E_plus + float(h_cross) * E_cross
    return np.asarray(traceless_expm_batch(h5_from_traceless_H(H)), dtype=np.float64)


def gw_burst_envelope(t: float, h0: float, w_gw: float, Tp: float) -> float:
    """Smooth zero-boundary sin^2-windowed TT gravitational-wave burst strain."""
    if t <= 0.0 or t >= Tp or h0 == 0.0:
        return 0.0
    s = math.sin(math.pi * t / Tp)
    return float(h0) * (s * s) * math.sin(float(w_gw) * t)


def _parabolic_peak_x(y: np.ndarray, idx: int, dx: float) -> float:
    if 0 < idx < len(y) - 1:
        y0, y1, y2 = float(y[idx - 1]), float(y[idx]), float(y[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-30 else 0.0
    else:
        delta = 0.0
    return (idx + delta) * float(dx)


def _tet_rel_coords(d0: float = 2.20, s: float = 0.0) -> np.ndarray:
    """Regular/elongated tetrahedron relative coordinates: (0,1) at +z, (2,3) at -z."""
    a_h = 0.5 * float(d0)
    dz = float(d0) / (2.0 * math.sqrt(2.0)) + 0.5 * float(s)
    return np.array(
        [
            [-a_h, 0.0, +dz],
            [+a_h, 0.0, +dz],
            [0.0, -a_h, -dz],
            [0.0, +a_h, -dz],
        ],
        dtype=np.float64,
    )


class PeriodicAKNGWTidalEngine:
    r"""Curved-spacetime GW & vacuum Weyl tidal engine on the periodic ``AKN 3/2`` 3-torus."""

    def __init__(self, n_poles: int = 18, calib: dict[str, Any] | None = None) -> None:
        t0 = time.perf_counter()
        self.rad: PeriodicAKNRadiativeEhrenfestEngine = PeriodicAKNRadiativeEhrenfestEngine(
            n_poles=int(n_poles)
        )
        self.base: PeriodicAKNEhrenfestEngine = self.rad.base
        b = self.base
        akn: PeriodicBlochWhitneyAKN = b.akn
        self.akn: PeriodicBlochWhitneyAKN = akn
        self.N0: int = b.N0
        self.N1: int = b.N1
        self.N2: int = b.N2
        self.N3: int = b.N3
        self.N_tot: int = b.N_tot
        self.L_box: float = b.L_box

        # Precompute the 20 unique rhombohedral cell axis triples for fast Riemannian assembly
        types = sorted({tuple(int(x) for x in abc) for abc in akn.cell_abc})
        self._n_types: int = len(types)
        self._type_idx: np.ndarray = np.array(
            [types.index(tuple(int(x) for x in abc)) for abc in akn.cell_abc],
            dtype=np.int32,
        )
        self._E_types: np.ndarray = np.ascontiguousarray(
            [np.column_stack([akn.b_par[:, a], akn.b_par[:, bb], akn.b_par[:, c]]) for (a, bb, c) in types],
            dtype=np.float64,
        )
        self._vol_types: np.ndarray = np.abs(np.linalg.det(self._E_types))

        ii1, jj1 = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
        self._r1: np.ndarray = np.ascontiguousarray(akn.cell_en[:, ii1].ravel(), dtype=np.int32)
        self._c1: np.ndarray = np.ascontiguousarray(akn.cell_en[:, jj1].ravel(), dtype=np.int32)
        ii2, jj2 = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
        self._r2: np.ndarray = np.ascontiguousarray(akn.cell_fn[:, ii2].ravel(), dtype=np.int32)
        self._c2: np.ndarray = np.ascontiguousarray(akn.cell_fn[:, jj2].ravel(), dtype=np.int32)

        # Cached diagonals, zero blocks, and flat M1 preconditioner for PCG solves of M1(g)^{-1}
        self._s0_diag: csr_matrix = diags(b.s0_flat, format="csr")
        self._s3_diag: csr_matrix = diags(b.s3, format="csr")
        self._Z02: csc_matrix = csc_matrix((self.N0, self.N2), dtype=np.complex128)
        self._Z03: csc_matrix = csc_matrix((self.N0, self.N3), dtype=np.complex128)
        self._Z13: csc_matrix = csc_matrix((self.N1, self.N3), dtype=np.complex128)
        self._Z20: csc_matrix = csc_matrix((self.N2, self.N0), dtype=np.complex128)
        self._Z30: csc_matrix = csc_matrix((self.N3, self.N0), dtype=np.complex128)
        self._Z31: csc_matrix = csc_matrix((self.N3, self.N1), dtype=np.complex128)
        self._M1_pre: LinearOperator = LinearOperator(
            (self.N1, self.N1), matvec=b._lu_M1.solve, dtype=np.float64
        )
        self._dr_e: np.ndarray = np.ascontiguousarray(akn.b_par[:, akn.edges_ax].T, dtype=np.float64)
        self._M1_flat_csr: csr_matrix = b.M1_flat.tocsr()
        self._M2_flat_csr: csr_matrix = b.M2_flat.tocsr()
        self._M1_flat_c: csr_matrix = self._M1_flat_csr.astype(np.complex128)
        self._M2_flat_c: csr_matrix = self._M2_flat_csr.astype(np.complex128)
        self._M_flat_csr: csr_matrix = b.M_flat.tocsr()
        self._d0T: csr_matrix = b.d0.T.tocsr()
        self._d1T: csr_matrix = b.d1.T.tocsr()

        # Strained-spectrum 18-pole Zolotarev approximation for M(g, A)^{+-1/2}
        lo0 = min(float(self.rad._w1_0[0]), float(self.rad._w2_0[0]))
        hi0 = max(float(self.rad._w1_0[-1]), float(self.rad._w2_0[-1]))
        self.sigmas, self.weights = _hht_inv_sqrt_poles(0.35 * lo0, 3.0 * hi0, n_poles=int(n_poles))
        xs = np.geomspace(0.45 * lo0, 2.5 * hi0, 500)
        approx = np.sum(self.weights[:, None] / (xs[None, :] + self.sigmas[:, None]), axis=0)
        exact = 1.0 / np.sqrt(xs)
        self.pole_rel_err: float = float(np.max(np.abs(approx - exact) / exact))
        assert self.pole_rel_err < 1e-14, f"Strained Zolotarev error {self.pole_rel_err:.3e}"

        self.calib: dict[str, Any] = self.calibrate_dimers() if calib is None else calib
        self.build_s: float = float(time.perf_counter() - t0)

    def _cell_M_riem(
        self, g_mat: np.ndarray
    ) -> tuple[csr_matrix, csr_matrix, np.ndarray, np.ndarray, bool]:
        if np.allclose(g_mat, np.eye(3, dtype=np.float64), atol=1e-15):
            return self._M1_flat_csr, self._M2_flat_csr, self.rad.M1_cells, self.rad.M2_cells, True
        G_t = np.einsum("tia,ij,tjb->tab", self._E_types, g_mat, self._E_types)
        Gi_t = np.linalg.inv(G_t)
        M1_t = self._vol_types[:, None, None] * np.einsum("tab,abij->tij", Gi_t, _T1)
        M2_t = np.zeros((self._n_types, 6, 6), dtype=np.float64)
        fac = G_t / self._vol_types[:, None, None]
        for k in range(3):
            for l in range(3):
                blk = _M1_1D if k == l else _ONES2
                M2_t[:, 2 * k : 2 * k + 2, 2 * l : 2 * l + 2] = (
                    fac[:, k, l][:, None, None] * blk[None, :, :]
                )
        M2_t *= _S_FACE_MAT[None, :, :]
        M1c = M1_t[self._type_idx]
        M2c = M2_t[self._type_idx]
        M1_g = coo_matrix((M1c.ravel(), (self._r1, self._c1)), shape=(self.N1, self.N1)).tocsr()
        M2_g = coo_matrix((M2c.ravel(), (self._r2, self._c2)), shape=(self.N2, self.N2)).tocsr()
        return M1_g, M2_g, M1c, M2c, False

    def assemble_M_riem(
        self, g_mat: np.ndarray, u_c: np.ndarray | None = None
    ) -> tuple[np.ndarray, csr_matrix, csr_matrix, np.ndarray]:
        """Assemble volume-preserving TT Riemannian Whitney mass blocks ``(M0, M1, M2, M3)``."""
        b = self.base
        M1_g, M2_g, M1c, M2c, _ = self._cell_M_riem(g_mat)
        if u_c is None:
            return b.s0_flat.copy(), M1_g, M2_g, b.s3.copy()
        u = np.asarray(u_c, dtype=np.float64)
        m0_u = b.M0_S @ u
        m1_u = coo_matrix(
            ((u[:, None, None] * M1c).ravel(), (self._r1, self._c1)), shape=(self.N1, self.N1)
        ).tocsr()
        m2_u = coo_matrix(
            ((u[:, None, None] * M2c).ravel(), (self._r2, self._c2)), shape=(self.N2, self.N2)
        ).tocsr()
        m3_u = b.s3 * u
        return m0_u, m1_u, m2_u, m3_u

    def _apply_M_inv_sqrt(
        self, M1_a: csr_matrix, M2_a: csr_matrix, v: np.ndarray, is_flat_zero: bool = False
    ) -> np.ndarray:
        n0, n1, n2 = self.N0, self.N1, self.N2
        r = self.rad
        if is_flat_zero:
            o1 = r._V1_0 @ ((1.0 / np.sqrt(r._w1_0)) * (r._V1_0.T @ v[n0 : n0 + n1]))
            o2 = r._V2_0 @ ((1.0 / np.sqrt(r._w2_0)) * (r._V2_0.T @ v[n0 + n1 : n0 + n1 + n2]))
        else:
            x1, it1 = _multishift_cg(M1_a, v[n0 : n0 + n1], self.sigmas, tol=1e-14, maxiter=300)
            x2, it2 = _multishift_cg(M2_a, v[n0 + n1 : n0 + n1 + n2], self.sigmas, tol=1e-14, maxiter=300)
            assert it1 < 300 and it2 < 300, f"Multishift CG did not converge: it1={it1}, it2={it2}"
            o1 = self.weights @ x1
            o2 = self.weights @ x2
        return np.concatenate([r._inv_sqrt_s0 * v[:n0], o1, o2, r._inv_sqrt_s3 * v[n0 + n1 + n2 :]])

    def _apply_M_sqrt(
        self, M1_a: csr_matrix, M2_a: csr_matrix, v: np.ndarray, is_flat_zero: bool = False
    ) -> np.ndarray:
        n0, n1, n2 = self.N0, self.N1, self.N2
        r = self.rad
        if is_flat_zero:
            o1 = r._V1_0 @ (np.sqrt(r._w1_0) * (r._V1_0.T @ v[n0 : n0 + n1]))
            o2 = r._V2_0 @ (np.sqrt(r._w2_0) * (r._V2_0.T @ v[n0 + n1 : n0 + n1 + n2]))
        else:
            x1, it1 = _multishift_cg(M1_a, v[n0 : n0 + n1], self.sigmas, tol=1e-14, maxiter=300)
            x2, it2 = _multishift_cg(M2_a, v[n0 + n1 : n0 + n1 + n2], self.sigmas, tol=1e-14, maxiter=300)
            assert it1 < 300 and it2 < 300, f"Multishift CG did not converge: it1={it1}, it2={it2}"
            o1 = M1_a @ (self.weights @ x1)
            o2 = M2_a @ (self.weights @ x2)
        return np.concatenate([r._sqrt_s0 * v[:n0], o1, o2, r._sqrt_s3 * v[n0 + n1 + n2 :]])

    def _solve_M1_inv(self, M1_g: csr_matrix, rhs: np.ndarray, is_flat_g: bool) -> np.ndarray:
        if is_flat_g:
            return self.base._lu_M1.solve(rhs)
        sol, info = cg(M1_g, rhs, M=self._M1_pre, rtol=1e-15, atol=0.0, maxiter=200)
        assert info == 0, f"PCG M1(g)^-1 failed: info={info}"
        return sol

    def geodesic_field_and_grad(
        self,
        centers: np.ndarray,
        radii: np.ndarray,
        g_mat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact geodesic multi-core mass field ``m_c(g, c)`` and ``dm_c/dc_k``."""
        b = self.base
        ctrs = np.asarray(centers, dtype=np.float64)
        rads = np.asarray(radii, dtype=np.float64)
        dr = b.min_image_vec(b.cell_ctr[:, None, :] - ctrs[None, :, :])
        g_dr = np.einsum("ij,ckj->cki", g_mat, dr)
        dist = np.sqrt(np.maximum(np.sum(dr * g_dr, axis=2), 1e-24))
        arg = (dist - rads[None, :]) / b.w
        th = np.tanh(arg)
        omf = 0.5 * (1.0 + th)
        m_c = b.M_bulk * (2.0 * np.prod(omf, axis=1) - 1.0)
        sech2 = 1.0 - th * th
        k_cnt = len(ctrs)
        dm_dc = np.empty((self.N3, k_cnt, 3), dtype=np.float64)
        for k in range(k_cnt):
            po = np.ones(self.N3, dtype=np.float64)
            for j in range(k_cnt):
                if j != k:
                    po *= omf[:, j]
            coef = -(b.M_bulk / b.w) * po * sech2[:, k] / np.maximum(dist[:, k], 1e-12)
            dm_dc[:, k, :] = coef[:, None] * g_dr[:, k, :]
        return m_c, dm_dc

    def geodesic_steric_and_force(
        self,
        centers: np.ndarray,
        g_mat: np.ndarray,
    ) -> tuple[float, np.ndarray, float, float]:
        """Compute exact geodesic steric exclusion (``alpha_C = 0``) and proper dimer separations."""
        b = self.base
        c = np.asarray(centers, dtype=np.float64)
        k_cnt = len(c)
        v_tot = 0.0
        f_tot = np.zeros_like(c)
        d01_mi = 0.0
        d01_unw = 0.0
        for i in range(k_cnt):
            for j in range(i + 1, k_cnt):
                dr_m = b.min_image_vec(c[i] - c[j])
                gdr = g_mat @ dr_m
                d_mi = math.sqrt(max(float(np.dot(dr_m, gdr)), 1e-24))
                vs = b.A_rep * math.exp(-(d_mi - b.d_rep) / b.lam_rep)
                f_vec = (vs / b.lam_rep) * (gdr / d_mi)
                v_tot += vs
                f_tot[i] += f_vec
                f_tot[j] -= f_vec
                if i == 0 and j == 1:
                    d01_mi = d_mi
                    dr_u = c[0] - c[1]
                    d01_unw = math.sqrt(max(float(np.dot(dr_u, g_mat @ dr_u)), 1e-24))
        return v_tot, f_tot, d01_mi, d01_unw

    def build_curved_peierls_ops(
        self,
        A: np.ndarray,
        q: float,
        m_c: np.ndarray,
        M1_cells_g: np.ndarray,
        M2_cells_g: np.ndarray,
        is_flat_g: bool = False,
    ) -> tuple:
        """Assemble exact curved-spacetime Peierls U(1) operators at ``(g, A, q, m_c)``."""
        b = self.base
        r = self.rad
        m0_d = b.M0_S @ m_c
        m3_d = b.s3 * m_c
        m1m_c = m_c[:, None, None] * M1_cells_g
        m2m_c = m_c[:, None, None] * M2_cells_g
        qf = float(q)
        no_a = (qf == 0.0) or (float(np.max(np.abs(A))) < 1e-16)
        if no_a:
            if is_flat_g:
                m1_a = self._M1_flat_c
                m2_a = self._M2_flat_c
                m1m = b.M1_tpl.copy()
                m1m.data = b.S1_map @ m_c
                m2m = b.M2_tpl.copy()
                m2m.data = b.S2_map @ m_c
                m1m_a = m1m.astype(np.complex128)
                m2m_a = m2m.astype(np.complex128)
            else:
                m1_a = coo_matrix((M1_cells_g.ravel(), (self._r1, self._c1)), shape=(self.N1, self.N1)).tocsr().astype(np.complex128)
                m2_a = coo_matrix((M2_cells_g.ravel(), (self._r2, self._c2)), shape=(self.N2, self.N2)).tocsr().astype(np.complex128)
                m1m_a = coo_matrix((m1m_c.ravel(), (self._r1, self._c1)), shape=(self.N1, self.N1)).tocsr().astype(np.complex128)
                m2m_a = coo_matrix((m2m_c.ravel(), (self._r2, self._c2)), shape=(self.N2, self.N2)).tocsr().astype(np.complex128)
            return (
                r._d0_0c, r._d1_0c, r._d2_0c, m1_a, m2_a, m1m_a, m2m_a,
                r._ones_P1, r._ones_P2, m0_d, m3_d, M1_cells_g, M2_cells_g,
                m1m_c, m2m_c, bool(is_flat_g),
            )

        u_e = np.exp(-1j * qf * np.asarray(A, dtype=np.float64))
        d0_a = coo_matrix(
            (np.concatenate([-np.ones(self.N1, dtype=np.complex128), u_e]), (r._d0_rows, r._d0_cols)),
            shape=(self.N1, self.N0),
            dtype=np.complex128,
        ).tocsr()
        d1_a = coo_matrix(
            (r.d1_sgn * np.where(r.d1_te >= 0, u_e[np.maximum(r.d1_te, 0)], 1.0 + 0.0j), (r.d1_r, r.d1_c)),
            shape=(self.N2, self.N1),
            dtype=np.complex128,
        ).tocsr()
        d2_a = coo_matrix(
            (r.d2_sgn * np.where(r.d2_te >= 0, u_e[np.maximum(r.d2_te, 0)], 1.0 + 0.0j), (r.d2_r, r.d2_c)),
            shape=(self.N3, self.N2),
            dtype=np.complex128,
        ).tocsr()
        p1 = (
            np.where(r.p1_edges[:, :, 0] >= 0, u_e[np.maximum(r.p1_edges[:, :, 0], 0)], 1.0 + 0.0j)
            * np.where(r.p1_edges[:, :, 1] >= 0, u_e[np.maximum(r.p1_edges[:, :, 1], 0)], 1.0 + 0.0j)
        )
        p2 = np.where(r.p2_edge >= 0, u_e[np.maximum(r.p2_edge, 0)], 1.0 + 0.0j)
        m1_a = coo_matrix(
            ((np.conj(p1)[:, :, None] * M1_cells_g * p1[:, None, :]).ravel(), (self._r1, self._c1)),
            shape=(self.N1, self.N1),
            dtype=np.complex128,
        ).tocsr()
        m1m_a = coo_matrix(
            ((np.conj(p1)[:, :, None] * m1m_c * p1[:, None, :]).ravel(), (self._r1, self._c1)),
            shape=(self.N1, self.N1),
            dtype=np.complex128,
        ).tocsr()
        m2_a = coo_matrix(
            ((np.conj(p2)[:, :, None] * M2_cells_g * p2[:, None, :]).ravel(), (self._r2, self._c2)),
            shape=(self.N2, self.N2),
            dtype=np.complex128,
        ).tocsr()
        m2m_a = coo_matrix(
            ((np.conj(p2)[:, :, None] * m2m_c * p2[:, None, :]).ravel(), (self._r2, self._c2)),
            shape=(self.N2, self.N2),
            dtype=np.complex128,
        ).tocsr()
        return (
            d0_a, d1_a, d2_a, m1_a, m2_a, m1m_a, m2m_a,
            p1, p2, m0_d, m3_d, M1_cells_g, M2_cells_g,
            m1m_c, m2m_c, False,
        )

    def _apply_HM_g(self, ops: tuple, psi: np.ndarray) -> np.ndarray:
        d0_a, d1_a, d2_a, m1_a, m2_a, m1m_a, m2m_a, _, _, m0_d, m3_d, *_ = ops
        n0, n1, n2 = self.N0, self.N1, self.N2
        p0, p1, p2, p3 = psi[:n0], psi[n0 : n0 + n1], psi[n0 + n1 : n0 + n1 + n2], psi[n0 + n1 + n2 :]
        h0 = -1j * (d0_a.conj().T @ (m1_a @ p1)) + m0_d * p0
        h1 = 1j * (m1_a @ (d0_a @ p0) - d1_a.conj().T @ (m2_a @ p2)) - (m1m_a @ p1)
        h2 = 1j * (m2_a @ (d1_a @ p1) - d2_a.conj().T @ (self.base.s3 * p3)) + (m2m_a @ p2)
        h3 = 1j * (self.base.s3 * (d2_a @ p2)) - m3_d * p3
        return np.concatenate([h0, h1, h2, h3])

    def _apply_Hr(
        self,
        M_blk: csr_matrix,
        M1c: np.ndarray,
        M2c: np.ndarray,
        mc: np.ndarray,
        psi: np.ndarray,
    ) -> np.ndarray:
        b = self.base
        n0, n1, n2 = self.N0, self.N1, self.N2
        p0, p1, p2, p3 = psi[:n0], psi[n0 : n0 + n1], psi[n0 + n1 : n0 + n1 + n2], psi[n0 + n1 + n2 :]
        m1m = coo_matrix(((mc[:, None, None] * M1c).ravel(), (self._r1, self._c1)), shape=(n1, n1)).tocsr()
        m2m = coo_matrix(((mc[:, None, None] * M2c).ravel(), (self._r2, self._c2)), shape=(n2, n2)).tocsr()
        kd = M_blk @ (b.D_csr @ psi) + b.D_T_csr @ (M_blk @ psi)
        mm = np.concatenate([(b.M0_S @ mc) * p0, -(m1m @ p1), m2m @ p2, -(b.s3 * mc) * p3])
        return kd + mm

    def curved_chirality_real(
        self, psi: np.ndarray, M1_cells_g: np.ndarray, M2_cells_g: np.ndarray
    ) -> np.ndarray:
        """Cell-wise chirality ``s_c`` in the real-symmetric ``S`` frame (``A = 0``)."""
        b = self.base
        akn = self.akn
        n0, n1, n2 = self.N0, self.N1, self.N2
        p0, p1, p2, p3 = psi[:n0], psi[n0 : n0 + n1], psi[n0 + n1 : n0 + n1 + n2], psi[n0 + n1 + n2 :]
        sc = b.M0_S.T @ (p0.real * p0.real + p0.imag * p0.imag)
        u1 = p1[akn.cell_en]
        sc -= np.real(np.einsum("ci,cij,cj->c", np.conj(u1), M1_cells_g, u1))
        u2 = p2[akn.cell_fn]
        sc += np.real(np.einsum("ci,cij,cj->c", np.conj(u2), M2_cells_g, u2))
        sc -= b.s3 * (p3.real * p3.real + p3.imag * p3.imag)
        return sc

    def curved_chirality_A(self, ops: tuple, psi: np.ndarray) -> np.ndarray:
        """Exact gauge-covariant curved-metric cell chirality ``s_c(Psi, A, g)``."""
        p1_ph, p2_ph, M1c, M2c = ops[7], ops[8], ops[11], ops[12]
        b = self.base
        akn = self.akn
        n0, n1, n2 = self.N0, self.N1, self.N2
        p0, p1, p2, p3 = psi[:n0], psi[n0 : n0 + n1], psi[n0 + n1 : n0 + n1 + n2], psi[n0 + n1 + n2 :]
        sc = b.M0_S.T @ (p0.real * p0.real + p0.imag * p0.imag)
        u1 = p1_ph * p1[akn.cell_en]
        sc -= np.real(np.einsum("ci,cij,cj->c", np.conj(u1), M1c, u1))
        u2 = p2_ph * p2[akn.cell_fn]
        sc += np.real(np.einsum("ci,cij,cj->c", np.conj(u2), M2c, u2))
        sc -= b.s3 * (p3.real * p3.real + p3.imag * p3.imag)
        return sc

    def curved_noether_current(self, ops: tuple, A: np.ndarray, q: float, chi: np.ndarray) -> np.ndarray:
        """Exact adjoint Noether current ``J1 = -d<chi, H_tilde(g, A, m) chi>/dA``."""
        qf = float(q)
        if qf == 0.0:
            return np.zeros(self.N1, dtype=np.float64)
        d0_a, d1_a, d2_a, m1_a, m2_a, _, _, p1_ph, p2_ph, _, _, M1c, M2c, m1mc, m2mc, iz = ops
        r = self.rad
        akn = self.akn
        n0, n1, n2 = self.N0, self.N1, self.N2

        p0 = r._inv_sqrt_s0 * chi[:n0]
        if iz:
            q1_s = ((r._V1_0.T @ chi[n0 : n0 + n1])[None, :] / (r._w1_0[None, :] + self.sigmas[:, None])) @ r._V1_0.T
            q2_s = ((r._V2_0.T @ chi[n0 + n1 : n0 + n1 + n2])[None, :] / (r._w2_0[None, :] + self.sigmas[:, None])) @ r._V2_0.T
        else:
            q1_s, i1 = _multishift_cg(m1_a, chi[n0 : n0 + n1], self.sigmas, tol=1e-14, maxiter=300)
            q2_s, i2 = _multishift_cg(m2_a, chi[n0 + n1 : n0 + n1 + n2], self.sigmas, tol=1e-14, maxiter=300)
            assert i1 < 300 and i2 < 300, f"Multishift CG (q) did not converge: i1={i1}, i2={i2}"
        p1 = self.weights @ q1_s
        p2 = self.weights @ q2_s
        p3 = r._inv_sqrt_s3 * chi[n0 + n1 + n2 :]

        w_vec = self._apply_HM_g(ops, np.concatenate([p0, p1, p2, p3]))
        if iz:
            r1_s = ((r._V1_0.T @ w_vec[n0 : n0 + n1])[None, :] / (r._w1_0[None, :] + self.sigmas[:, None])) @ r._V1_0.T
            r2_s = ((r._V2_0.T @ w_vec[n0 + n1 : n0 + n1 + n2])[None, :] / (r._w2_0[None, :] + self.sigmas[:, None])) @ r._V2_0.T
        else:
            r1_s, j1 = _multishift_cg(m1_a, w_vec[n0 : n0 + n1], self.sigmas, tol=1e-14, maxiter=300)
            r2_s, j2 = _multishift_cg(m2_a, w_vec[n0 + n1 : n0 + n1 + n2], self.sigmas, tol=1e-14, maxiter=300)
            assert j1 < 300 and j2 < 300, f"Multishift CG (r) did not converge: j1={j1}, j2={j2}"

        u_e = np.exp(-1j * qf * np.asarray(A, dtype=np.float64))
        dE = np.zeros(self.N1, dtype=np.float64)
        z1, z2, z3 = m1_a @ p1, m2_a @ p2, self.base.s3 * p3
        dE += 2.0 * qf * np.real(np.conj(z1) * u_e * p0[r.head])
        md1 = r.d1_te >= 0
        np.add.at(
            dE, r.d1_te[md1],
            2.0 * qf * np.real(np.conj(z2[r.d1_r[md1]]) * r.d1_sgn[md1] * u_e[r.d1_te[md1]] * p1[r.d1_c[md1]]),
        )
        md2 = r.d2_te >= 0
        np.add.at(
            dE, r.d2_te[md2],
            2.0 * qf * np.real(np.conj(z3[r.d2_r[md2]]) * r.d2_sgn[md2] * u_e[r.d2_te[md2]] * p2[r.d2_c[md2]]),
        )

        def _acc1(um: np.ndarray, vm: np.ndarray, bc: np.ndarray, sc: float) -> None:
            if um.ndim == 1:
                uc = p1_ph * um[akn.cell_en]
                vc = p1_ph * vm[akn.cell_en]
                sd = sc * qf * np.imag(
                    np.conj(np.einsum("cij,cj->ci", bc, uc)) * vc
                    - np.conj(uc) * np.einsum("cij,cj->ci", bc, vc)
                )
            else:
                uc = p1_ph[None] * um[:, akn.cell_en]
                vc = p1_ph[None] * vm[:, akn.cell_en]
                sd = sc * qf * np.sum(
                    np.imag(
                        np.conj(np.einsum("cij,scj->sci", bc, uc)) * vc
                        - np.conj(uc) * np.einsum("cij,scj->sci", bc, vc)
                    ),
                    axis=0,
                )
            for s_i in (0, 1):
                es = r.p1_edges[:, :, s_i]
                msk = es >= 0
                np.add.at(dE, es[msk], sd[msk])

        def _acc2(um: np.ndarray, vm: np.ndarray, bc: np.ndarray, sc: float) -> None:
            if um.ndim == 1:
                uc = p2_ph * um[akn.cell_fn]
                vc = p2_ph * vm[akn.cell_fn]
                sd = sc * qf * np.imag(
                    np.conj(np.einsum("cij,cj->ci", bc, uc)) * vc
                    - np.conj(uc) * np.einsum("cij,cj->ci", bc, vc)
                )
            else:
                uc = p2_ph[None] * um[:, akn.cell_fn]
                vc = p2_ph[None] * vm[:, akn.cell_fn]
                sd = sc * qf * np.sum(
                    np.imag(
                        np.conj(np.einsum("cij,scj->sci", bc, uc)) * vc
                        - np.conj(uc) * np.einsum("cij,scj->sci", bc, vc)
                    ),
                    axis=0,
                )
            msk = r.p2_edge >= 0
            np.add.at(dE, r.p2_edge[msk], sd[msk])

        _acc1(p1, 1j * (d0_a @ p0), M1c, 2.0)
        _acc2(p2, 1j * (d1_a @ p1), M2c, 2.0)
        _acc1(p1, p1, m1mc, -1.0)
        _acc2(p2, p2, m2mc, +1.0)
        _acc1(self.weights[:, None] * r1_s, q1_s, M1c, -2.0)
        _acc2(self.weights[:, None] * r2_s, q2_s, M2c, -2.0)
        return -dE

    def _calibrate_one_dimer(
        self, c_init: np.ndarray, radii: np.ndarray, n_breath: int, dt_breath: float = 0.20, M_core: float = 6.0
    ) -> dict[str, Any]:
        b = self.base
        r = self.rad
        rads = np.asarray(radii, dtype=np.float64)

        def _fg(x: np.ndarray) -> tuple[float, np.ndarray]:
            c2 = x.reshape(2, 3)
            mc, dm = b.mass_and_grad(c2, radii=rads)
            ev, vec, _ = b.solve_positive_modes(mc, sigma=1.05, k_eig=8, tol=1e-12)
            ev1, v1, _ = b.select_1s_modes(ev, vec, 1)
            f_hf = b.hf_force(c2, v1, radii=rads, dm_dc=dm)
            vc, fc = b.core_potential_and_force(c2, alpha_c=0.0)
            return float(ev1[0]) + vc, -(f_hf + fc).ravel()

        res = minimize(
            _fg,
            np.asarray(c_init, dtype=np.float64).ravel(),
            method="BFGS",
            jac=True,
            options={"gtol": 1e-6, "maxiter": 15},
        )
        c_eq = res.x.reshape(2, 3)
        com = c_eq.mean(axis=0)

        def _f_rel(dr_v: np.ndarray) -> np.ndarray:
            c2 = np.vstack([com - 0.5 * dr_v, com + 0.5 * dr_v])
            mc, dm = b.mass_and_grad(c2, radii=rads)
            ev, vec, _ = b.solve_positive_modes(mc, sigma=1.05, k_eig=8, tol=1e-14)
            _, v1, _ = b.select_1s_modes(ev, vec, 1)
            f = b.hf_force(c2, v1, radii=rads, dm_dc=dm) + b.core_potential_and_force(c2, alpha_c=0.0)[1]
            return f[1] - f[0]

        sol_r = root(_f_rel, c_eq[1] - c_eq[0], method="hybr", tol=1e-13)
        c_eq = np.vstack([com - 0.5 * sol_r.x, com + 0.5 * sol_r.x])
        grad_norm = float(np.linalg.norm(_f_rel(sol_r.x)))
        dv = c_eq[1] - c_eq[0]
        d_eq = float(np.linalg.norm(dv))
        e1, e2, e3, E_plus, E_cross = orthonormal_triad(dv / d_eq)

        mc0, _ = b.mass_and_grad(c_eq, radii=rads)
        ev, vec, _ = b.solve_positive_modes(mc0, sigma=1.05, k_eig=10, tol=1e-14)
        ev2, v2, _ = b.select_1s_modes(ev, vec, 2)
        E_1s = float(ev2[0])
        E_1ss = float(ev2[1])
        w0 = E_1ss - E_1s

        ctr = 0.5 * (c_eq[0] + c_eq[1])
        dr_par = b.min_image_vec(b.pos_all - ctr) @ e1
        p0_s = v2[:, 0]
        dens = np.real(np.conj(p0_s) * (b.M_flat @ p0_s))
        dip_e1 = float(np.dot(dr_par, dens))

        chi_1s_real = self._apply_M_sqrt(
            self._M1_flat_csr, self._M2_flat_csr, p0_s.astype(np.complex128), is_flat_zero=True
        )
        chi_1s_tilde = r.to_tilde_zero(p0_s, mc0)

        # Measure live small-amplitude free-breathing period T_vib at M_core = 6.0
        c_pert = c_eq + np.array([-0.03 * e1, +0.03 * e1], dtype=np.float64)
        ev_p, vec_p, _ = b.solve_positive_modes(
            b.mass_and_grad(c_pert, radii=rads)[0], sigma=1.05, k_eig=8, tol=1e-12
        )
        _, v1_p, _ = b.select_1s_modes(ev_p, vec_p, 1)
        rb = b.run_ehrenfest(
            c_pert, np.zeros((2, 3), dtype=np.float64), v1_p,
            n_steps=int(n_breath), dt=float(dt_breath), M_core=float(M_core),
            alpha_c=0.0, fidelity_every=0, gmres_rtol=1e-13, radii=rads,
        )
        d_t = np.array([dm[(0, 1)] for dm in rb["d_mi"]], dtype=np.float64)
        pks = [i for i in range(30, len(d_t) - 1) if d_t[i] > d_t[i - 1] and d_t[i] > d_t[i + 1]]
        assert len(pks) >= 1, f"Failed to detect free-breathing peak in {n_breath} steps."
        t_pk0 = _parabolic_peak_x(d_t, pks[0], dt_breath)
        if len(pks) >= 2:
            t_pk_last = _parabolic_peak_x(d_t, pks[-1], dt_breath)
            T_vib = (t_pk_last - t_pk0) / float(len(pks) - 1)
        else:
            T_vib = t_pk0
        w_vib = 2.0 * math.pi / T_vib

        return {
            "c_eq": c_eq,
            "radii": rads,
            "d_eq": d_eq,
            "grad_norm": grad_norm,
            "e1": e1,
            "e2": e2,
            "e3": e3,
            "E_plus": E_plus,
            "E_cross": E_cross,
            "E_1s": E_1s,
            "E_1ss": E_1ss,
            "w0": w0,
            "dip_e1": dip_e1,
            "v_1s_s": p0_s.copy(),
            "chi_1s_real": chi_1s_real,
            "chi_1s_tilde": chi_1s_tilde,
            "T_vib": float(T_vib),
            "w_vib": float(w_vib),
        }

    def calibrate_dimers(self) -> dict[str, Any]:
        """Relax symmetric and polar heteronuclear dimers tightly and measure live ``w_vib``."""
        sym = self._calibrate_one_dimer(
            c_init=np.array(
                [[3.9467059, 2.7501684, 4.2021360], [3.2601234, 4.4566609, 3.0046933]],
                dtype=np.float64,
            ),
            radii=np.array([1.08, 1.08], dtype=np.float64),
            n_breath=120,
            dt_breath=0.20,
            M_core=6.0,
        )
        polar = self._calibrate_one_dimer(
            c_init=np.array(
                [[2.5516, 3.6399, 4.1080], [4.6553, 3.5669, 3.0989]],
                dtype=np.float64,
            ),
            radii=np.array([1.24, 0.92], dtype=np.float64),
            n_breath=180,
            dt_breath=0.20,
            M_core=6.0,
        )
        return {"sym": sym, "polar": polar}

    def weyl_tidal_potential_and_force(
        self,
        centers: np.ndarray,
        M_core: float,
        kappa: float,
    ) -> tuple[float, np.ndarray, float, float]:
        """Exact vacuum Ricci-flat Weyl tidal potential (``Laplacian Phi_tidal === 0``)."""
        c = np.asarray(centers, dtype=np.float64)
        r = c - c.mean(axis=0, keepdims=True)
        q_zz = float(np.sum(r[:, 2] ** 2 - 0.5 * r[:, 0] ** 2 - 0.5 * r[:, 1] ** 2))
        mk = float(M_core) * float(kappa)
        v_tid = -0.5 * mk * q_zz
        f_tid = mk * np.column_stack([-0.5 * r[:, 0], -0.5 * r[:, 1], r[:, 2]])
        lap_phi = (-0.5 - 0.5 + 1.0) * float(kappa)
        return v_tid, f_tid, q_zz, lap_phi

    def run_gw_trajectory(
        self,
        label: str,
        dimer_key: str,
        h0: float,
        w_gw: float,
        theta_deg: float,
        Tp: float,
        T_end: float,
        dt: float = 0.24,
        M_core: float = 6.0,
        backaction: bool = False,
        q_charge: float = 0.0,
        record_every: int = 4,
        gmres_rtol: float = 1e-13,
    ) -> dict[str, Any]:
        """Run one exact midpoint-orthonormal curved-spacetime GW trajectory (``alpha_C = 0``)."""
        t0 = time.perf_counter()
        b = self.base
        r = self.rad
        dcal = self.calib[dimer_key]
        rads = dcal["radii"]
        Ep, Ex = dcal["E_plus"], dcal["E_cross"]
        E_ref = float(dcal["E_1s"])
        Mc = float(M_core)
        dt_f = float(dt)
        qf = float(q_charge) if backaction else 0.0
        n_steps = int(round(float(T_end) / dt_f))
        c2t = math.cos(2.0 * math.radians(float(theta_deg)))
        s2t = math.sin(2.0 * math.radians(float(theta_deg)))

        def _strain_at(t: float) -> tuple[float, float, np.ndarray]:
            f = gw_burst_envelope(t, h0, w_gw, Tp)
            hp, hx = f * c2t, f * s2t
            return hp, hx, tt_gw_metric(hp, hx, Ep, Ex)

        c = dcal["c_eq"].copy()
        p = np.zeros_like(c)
        chi = dcal["chi_1s_tilde"].copy() if backaction else dcal["chi_1s_real"].copy()
        A1 = np.zeros(self.N1, dtype=np.float64)
        D1 = np.zeros(self.N1, dtype=np.float64)
        B2 = np.zeros(self.N2, dtype=np.float64)
        rho0 = np.zeros(self.N0, dtype=np.float64)
        if backaction and qf != 0.0:
            np.add.at(rho0, r.base_all, qf * (np.abs(chi) ** 2))

        vs_init, _, dmi_init, dunw_init = self.geodesic_steric_and_force(c, np.eye(3, dtype=np.float64))
        E0 = E_ref + vs_init
        E_minus = E0
        W_cum = 0.0
        max_led = 0.0
        max_dn = 0.0
        max_g = 0.0
        max_db = 0.0
        max_dmi = dmi_init
        max_dunw = dunw_init
        max_tk_post = 0.0
        max_em = 0.0
        rows: list[dict[str, float]] = []

        for st in range(n_steps):
            t_n = st * dt_f
            t_m = (st + 0.5) * dt_f
            hp_m, hx_m, g_m = _strain_at(t_m)
            gmi = np.linalg.inv(g_m)
            M1_m, M2_m, M1c_m, M2c_m, is_flat_g = self._cell_M_riem(g_m)
            mc0, dm0 = self.geodesic_field_and_grad(c, rads, g_m)
            vs0, fs0, dmi0, dunw0 = self.geodesic_steric_and_force(c, g_m)
            tk0 = (0.5 / Mc) * float(np.sum(p * (p @ gmi)))

            if backaction:
                E1_0 = self._solve_M1_inv(M1_m, D1, is_flat_g)
                e_el0 = 0.5 * float(np.dot(D1, E1_0))
                e_mg0 = 0.5 * float(np.dot(B2, M2_m @ B2))
                e_em0 = e_el0 + e_mg0
                ops0 = self.build_curved_peierls_ops(A1, qf, mc0, M1c_m, M2c_m, is_flat_g=is_flat_g)
                psi_n0 = self._apply_M_inv_sqrt(ops0[3], ops0[4], chi, is_flat_zero=ops0[15])
                ekd0 = float(np.real(np.vdot(psi_n0, self._apply_HM_g(ops0, psi_n0))))
                E_plus = tk0 + vs0 + ekd0 + e_em0
                f0_hf = -np.einsum("c,ckd->kd", self.curved_chirality_A(ops0, psi_n0), dm0)
            else:
                M_blkm = self._M_flat_csr if is_flat_g else block_diag([self._s0_diag, M1_m, M2_m, self._s3_diag], format="csr")
                psi_n0 = self._apply_M_inv_sqrt(M1_m, M2_m, chi, is_flat_zero=is_flat_g)
                ekd0 = float(np.real(np.vdot(psi_n0, self._apply_Hr(M_blkm, M1c_m, M2c_m, mc0, psi_n0))))
                E_plus = tk0 + vs0 + ekd0
                e_el0 = e_mg0 = e_em0 = 0.0
                f0_hf = -np.einsum("c,ckd->kd", self.curved_chirality_real(psi_n0, M1c_m, M2c_m), dm0)
            f0_hf -= f0_hf.mean(axis=0, keepdims=True)

            # Record symmetric midpoint state at t_n (zero extra Zolotarev solves)
            if st == 0:
                hp_r, hx_r = 0.0, 0.0
                w_rec = 0.0
                e_led_rec = E0
                d_led_rec = 0.0
                e_el_rec = e_mg_rec = e_em_rec = 0.0
                tk_rec, vs_rec, ekd_rec = 0.0, vs_init, E_ref
                dmi_rec, dunw_rec = dmi_init, dunw_init
            else:
                hp_r, hx_r, _ = _strain_at(t_n)
                w_rec = W_cum + 0.5 * (E_plus - E_minus)
                e_led_rec = 0.5 * (E_minus + E_plus) - w_rec
                d_led_rec = e_led_rec - E0
                e_el_rec, e_mg_rec, e_em_rec = e_el0, e_mg0, e_em0
                tk_rec, vs_rec, ekd_rec = tk0, vs0, ekd0
                dmi_rec, dunw_rec = dmi0, dunw0

            dn_cur = abs(float(np.linalg.norm(chi)) - 1.0)
            if backaction:
                rho = np.zeros(self.N0, dtype=np.float64)
                if qf != 0.0:
                    np.add.at(rho, r.base_all, qf * (np.abs(chi) ** 2))
                g_err_cur = float(np.max(np.abs(-(self._d0T @ D1) - (rho - rho0))))
                db_cur = float(np.max(np.abs(b.d2 @ B2)))
            else:
                g_err_cur = 0.0
                db_cur = 0.0

            max_led = max(max_led, abs(d_led_rec))
            max_dn = max(max_dn, dn_cur)
            max_g = max(max_g, g_err_cur)
            max_db = max(max_db, db_cur)
            max_dmi = max(max_dmi, dmi_rec)
            max_dunw = max(max_dunw, dunw_rec)
            max_em = max(max_em, e_em_rec)
            if t_n >= float(Tp):
                max_tk_post = max(max_tk_post, tk_rec)

            if (st % record_every == 0):
                rows.append(
                    {
                        "step": float(st), "t": t_n, "h_plus": hp_r, "h_cross": hx_r,
                        "d_phys_mi": dmi_rec, "d_phys_unw": dunw_rec,
                        "T_kin": tk_rec, "V_steric": vs_rec, "E_kd": ekd_rec,
                        "E_elec": e_el_rec, "E_mag": e_mg_rec, "E_em": e_em_rec,
                        "W_gw": w_rec, "E_ledger": e_led_rec, "dE_ledger": d_led_rec,
                        "gauss_err": g_err_cur, "div_B_max": db_cur, "norm_drift": dn_cur,
                    }
                )

            # Accumulate exact metric jump at midpoint into cumulative GW work
            W_cum += (E_plus - E_minus)

            # Symplectic-unitary step at frozen midpoint metric g_m
            p_h = p + 0.5 * dt_f * (f0_hf + fs0)
            c_m = c + (0.5 * dt_f / Mc) * (p_h @ gmi)
            mc_m, _ = self.geodesic_field_and_grad(c_m, rads, g_m)

            if backaction:
                A_m = A1 - 0.5 * dt_f * E1_0
                B_m = B2 - 0.5 * dt_f * (b.d1 @ E1_0)
                ops_m = self.build_curved_peierls_ops(A_m, qf, mc_m, M1c_m, M2c_m, is_flat_g=is_flat_g)
                psi_nm = self._apply_M_inv_sqrt(ops_m[3], ops_m[4], chi, is_flat_zero=ops_m[15])
                d0a, d1a, d2a, m1a, m2a, m1ma, m2ma, _, _, m0d, m3d, *_ = ops_m
                ma = block_diag([self._s0_diag, m1a, m2a, self._s3_diag], format="csr")
                hma = bmat(
                    [
                        [diags(m0d), -1j * (d0a.conj().T @ m1a), self._Z02, self._Z03],
                        [1j * (m1a @ d0a), -m1ma, -1j * (d1a.conj().T @ m2a), self._Z13],
                        [self._Z20, 1j * (m2a @ d1a), m2ma, -1j * (d2a.conj().T @ self._s3_diag)],
                        [self._Z30, self._Z31, 1j * (self._s3_diag @ d2a), diags(-m3d)],
                    ],
                    format="csr",
                )
                hsh = hma - E_ref * ma
                a_cn = ma + 0.5j * dt_f * hsh
                rhs = (ma - 0.5j * dt_f * hsh) @ psi_nm
                psi_np1, info = gmres(
                    a_cn, rhs, x0=psi_nm, M=b.M_pre, rtol=float(gmres_rtol), atol=0.0, restart=30
                )
                assert info == 0, f"{label} GMRES failed at step {st}: info={info}"
                chi_np1 = self._apply_M_sqrt(ops_m[3], ops_m[4], psi_np1, is_flat_zero=ops_m[15])

                J1 = self.curved_noether_current(ops_m, A_m, qf, 0.5 * (chi + chi_np1))
                D1 = D1 + dt_f * (self._d1T @ (M2_m @ B_m) - J1)
                E1_1 = self._solve_M1_inv(M1_m, D1, is_flat_g)
                B2 = B_m - 0.5 * dt_f * (b.d1 @ E1_1)
                A1 = A_m - 0.5 * dt_f * E1_1
                chi = chi_np1
            else:
                m1mm = coo_matrix(((mc_m[:, None, None] * M1c_m).ravel(), (self._r1, self._c1)), shape=(self.N1, self.N1)).tocsr()
                m2mm = coo_matrix(((mc_m[:, None, None] * M2c_m).ravel(), (self._r2, self._c2)), shape=(self.N2, self.N2)).tocsr()
                m0d = b.M0_S @ mc_m
                m3d = b.s3 * mc_m
                n0, n1, n2 = self.N0, self.N1, self.N2

                def _mv_cn(x: np.ndarray, mb=M_blkm, mm1=m1mm, mm2=m2mm, d0=m0d, d3=m3d) -> np.ndarray:
                    mx = mb @ x
                    kd = mb @ (b.D_csr @ x) + b.D_T_csr @ mx
                    mm = np.concatenate([d0 * x[:n0], -(mm1 @ x[n0 : n0 + n1]), mm2 @ x[n0 + n1 : n0 + n1 + n2], -d3 * x[n0 + n1 + n2 :]])
                    return mx + 0.5j * dt_f * (kd + mm - E_ref * mx)

                mx_n = M_blkm @ psi_n0
                kd_n = M_blkm @ (b.D_csr @ psi_n0) + b.D_T_csr @ mx_n
                mm_n = np.concatenate([m0d * psi_n0[:n0], -(m1mm @ psi_n0[n0 : n0 + n1]), m2mm @ psi_n0[n0 + n1 : n0 + n1 + n2], -m3d * psi_n0[n0 + n1 + n2 :]])
                rhs = mx_n - 0.5j * dt_f * (kd_n + mm_n - E_ref * mx_n)
                op = LinearOperator((self.N_tot, self.N_tot), matvec=_mv_cn, dtype=np.complex128)
                psi_np1, info = gmres(
                    op, rhs, x0=psi_n0, M=b.M_pre, rtol=float(gmres_rtol), atol=0.0, restart=30
                )
                assert info == 0, f"{label} GMRES failed at step {st}: info={info}"
                chi = self._apply_M_sqrt(M1_m, M2_m, psi_np1, is_flat_zero=is_flat_g)

            c = c_m + (0.5 * dt_f / Mc) * (p_h @ gmi)
            mc1, dm1 = self.geodesic_field_and_grad(c, rads, g_m)
            vs1, fs1, dmi1, dunw1 = self.geodesic_steric_and_force(c, g_m)
            if backaction:
                ops1 = self.build_curved_peierls_ops(A1, qf, mc1, M1c_m, M2c_m, is_flat_g=is_flat_g)
                psi1 = self._apply_M_inv_sqrt(ops1[3], ops1[4], chi, is_flat_zero=ops1[15])
                f1_hf = -np.einsum("c,ckd->kd", self.curved_chirality_A(ops1, psi1), dm1)
                ekd1 = float(np.real(np.vdot(psi1, self._apply_HM_g(ops1, psi1))))
                e_em1 = 0.5 * float(np.dot(D1, E1_1)) + 0.5 * float(np.dot(B2, M2_m @ B2))
            else:
                f1_hf = -np.einsum("c,ckd->kd", self.curved_chirality_real(psi_np1, M1c_m, M2c_m), dm1)
                ekd1 = float(np.real(np.vdot(psi_np1, self._apply_Hr(M_blkm, M1c_m, M2c_m, mc1, psi_np1))))
                e_em1 = 0.0
            f1_hf -= f1_hf.mean(axis=0, keepdims=True)
            p = p_h + 0.5 * dt_f * (f1_hf + fs1)
            tk1 = (0.5 / Mc) * float(np.sum(p * (p @ gmi)))
            E_minus = tk1 + vs1 + ekd1 + e_em1

        # Final endpoint record at t = T_end
        t_end = n_steps * dt_f
        hp_e, hx_e, g_e = _strain_at(t_end)
        gi_e = np.linalg.inv(g_e)
        M1_e, M2_e, M1c_e, M2c_e, is_flat_e = self._cell_M_riem(g_e)
        mc_e, _ = self.geodesic_field_and_grad(c, rads, g_e)
        vs_e, _, dmi_e, dunw_e = self.geodesic_steric_and_force(c, g_e)
        tk_e = (0.5 / Mc) * float(np.sum(p * (p @ gi_e)))
        if backaction:
            E1_e = self._solve_M1_inv(M1_e, D1, is_flat_e)
            e_el_e = 0.5 * float(np.dot(D1, E1_e))
            e_mg_e = 0.5 * float(np.dot(B2, M2_e @ B2))
            e_em_e = e_el_e + e_mg_e
            ops_e = self.build_curved_peierls_ops(A1, qf, mc_e, M1c_e, M2c_e, is_flat_g=is_flat_e)
            psi_e = self._apply_M_inv_sqrt(ops_e[3], ops_e[4], chi, is_flat_zero=ops_e[15])
            ekd_e = float(np.real(np.vdot(psi_e, self._apply_HM_g(ops_e, psi_e))))
            rho = np.zeros(self.N0, dtype=np.float64)
            if qf != 0.0:
                np.add.at(rho, r.base_all, qf * (np.abs(chi) ** 2))
            g_err_e = float(np.max(np.abs(-(self._d0T @ D1) - (rho - rho0))))
            db_e = float(np.max(np.abs(b.d2 @ B2)))
        else:
            M_blke = self._M_flat_csr if is_flat_e else block_diag([self._s0_diag, M1_e, M2_e, self._s3_diag], format="csr")
            psi_e = self._apply_M_inv_sqrt(M1_e, M2_e, chi, is_flat_zero=is_flat_e)
            ekd_e = float(np.real(np.vdot(psi_e, self._apply_Hr(M_blke, M1c_e, M2c_e, mc_e, psi_e))))
            e_el_e = e_mg_e = e_em_e = 0.0
            g_err_e = db_e = 0.0
        E_end = tk_e + vs_e + ekd_e + e_em_e
        W_cum += (E_end - E_minus)
        d_led_e = (E_end - W_cum) - E0
        dn_e = abs(float(np.linalg.norm(chi)) - 1.0)
        max_led = max(max_led, abs(d_led_e))
        max_dn = max(max_dn, dn_e)
        max_g = max(max_g, g_err_e)
        max_db = max(max_db, db_e)
        max_dmi = max(max_dmi, dmi_e)
        max_dunw = max(max_dunw, dunw_e)
        max_em = max(max_em, e_em_e)
        if t_end >= float(Tp):
            max_tk_post = max(max_tk_post, tk_e)
        rows.append(
            {
                "step": float(n_steps), "t": t_end, "h_plus": hp_e, "h_cross": hx_e,
                "d_phys_mi": dmi_e, "d_phys_unw": dunw_e,
                "T_kin": tk_e, "V_steric": vs_e, "E_kd": ekd_e,
                "E_elec": e_el_e, "E_mag": e_mg_e, "E_em": e_em_e,
                "W_gw": W_cum, "E_ledger": E_end - W_cum, "dE_ledger": d_led_e,
                "gauss_err": g_err_e, "div_B_max": db_e, "norm_drift": dn_e,
            }
        )

        return {
            "label": label,
            "dimer": dimer_key,
            "h0": float(h0),
            "w_gw": float(w_gw),
            "theta_deg": float(theta_deg),
            "Tp": float(Tp),
            "T_end": float(T_end),
            "backaction": bool(backaction),
            "q_charge": qf,
            "rows": rows,
            "d_phys_mi_max": float(max_dmi),
            "d_phys_unw_max": float(max_dunw),
            "T_kin_post": float(max_tk_post),
            "W_gw": float(W_cum),
            "E_em_max": float(max_em),
            "max_dE_ledger": float(max_led),
            "max_norm_drift": float(max_dn),
            "max_gauss_err": float(max_g),
            "max_div_B": float(max_db),
            "fission": bool(max_dunw > 3.6),
            "elapsed_s": float(time.perf_counter() - t0),
        }

    def scan_tetrahedron_roche(self, M_core: float = 6.0) -> dict[str, Any]:
        """Exp GW4A: Static vacuum Weyl Roche barrier scan on the origin-centered tetrahedron."""
        b = self.base
        s_grid = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8], dtype=np.float64)
        e_kd = np.empty(len(s_grid), dtype=np.float64)
        v_st = np.empty(len(s_grid), dtype=np.float64)
        q_zz = np.empty(len(s_grid), dtype=np.float64)
        psi4_0: np.ndarray | None = None
        tet_gap = 0.0
        for i, s in enumerate(s_grid):
            c4 = _tet_rel_coords(d0=2.20, s=float(s))
            _, _, qv, _ = self.weyl_tidal_potential_and_force(c4, M_core=M_core, kappa=0.0)
            q_zz[i] = qv
            ev, vec, _ = b.solve_positive_modes(b.mass_and_grad(c4)[0], sigma=0.80, k_eig=10, tol=1e-11)
            e4, v4, _ = b.select_lowest_kd_modes(ev, vec, 4)
            e_kd[i] = float(np.sum(e4))
            v_st[i] = float(b.core_potential_and_force(c4, alpha_c=0.0)[0])
            if i == 0:
                psi4_0 = v4.copy()
                tet_gap = float(ev[4] - ev[3])
        assert psi4_0 is not None
        e0 = e_kd + v_st
        mk_fine = np.linspace(0.0, 0.35, 351)
        bars_fine = np.array(
            [float(np.max((e0 - 0.5 * mk * q_zz)[1:] - np.min((e0 - 0.5 * mk * q_zz)[:2]))) for mk in mk_fine],
            dtype=np.float64,
        )
        idx_zero = int(np.where(bars_fine <= 0.0)[0][0])
        mk_roche = float(mk_fine[idx_zero])
        mk_list = [0.00, 0.08, 0.14, 0.18, 0.22, 0.28]
        curves = {float(mk): (e0 - 0.5 * mk * q_zz) - (e0[0] - 0.5 * mk * q_zz[0]) for mk in mk_list}
        return {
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
            "c4_0": _tet_rel_coords(d0=2.20, s=0.0),
        }

    def run_weyl_tidal_tetrahedron(
        self,
        label: str,
        M_kappa_max: float,
        psi4_0: np.ndarray,
        T_ramp: float = 8.0,
        T_end: float = 19.2,
        dt: float = 0.12,
        M_core: float = 6.0,
        fidelity_every: int = 20,
    ) -> dict[str, Any]:
        """Exp GW4B: Live 4-fermion Ehrenfest vacuum Weyl tidal spaghettification (zero kick, zero Coulomb)."""
        t0 = time.perf_counter()
        b = self.base
        Mc = float(M_core)
        dt_f = float(dt)
        n_steps = int(round(float(T_end) / dt_f))
        c = _tet_rel_coords(d0=2.20, s=0.0)
        v = np.zeros_like(c)
        psi = np.asarray(psi4_0, dtype=np.complex128).copy()
        eye4 = np.eye(4, dtype=np.complex128)

        def _kappa(t: float) -> float:
            u = min(max(t / float(T_ramp), 0.0), 1.0)
            s = math.sin(0.5 * math.pi * u)
            return (float(M_kappa_max) / Mc) * (s * s)

        mc0, _ = b.mass_and_grad(c)
        h0_mat = b.build_H_real(mc0)
        e_kd0 = sum(float(np.real(np.vdot(psi[:, a], h0_mat @ psi[:, a]))) for a in range(4))
        v_st0 = float(b.core_potential_and_force(c, alpha_c=0.0)[0])
        v_tid0, _, qzz0, _ = self.weyl_tidal_potential_and_force(c, Mc, _kappa(0.0))
        E0 = e_kd0 + v_st0 + v_tid0
        W_tid = 0.0
        max_led = 0.0
        max_orth = 0.0
        rows: list[dict[str, float]] = []
        fid_steps: list[int] = []
        fid_vals: list[float] = []

        def _diag(st: int, t: float, kap_v: float, mc_v: np.ndarray, vt_v: float, qzz_v: float) -> None:
            nonlocal max_led, max_orth
            h_cur = b.build_H_real(mc_v)
            ek = sum(float(np.real(np.vdot(psi[:, a], h_cur @ psi[:, a]))) for a in range(4))
            vs = float(b.core_potential_and_force(c, alpha_c=0.0)[0])
            tk = 0.5 * Mc * float(np.sum(v * v))
            e_led = tk + vs + vt_v + ek - W_tid
            d_led = e_led - E0
            orth = float(np.max(np.abs(psi.conj().T @ (b.M_flat @ psi) - eye4)))
            max_led = max(max_led, abs(d_led))
            max_orth = max(max_orth, orth)
            dp_vec = 0.5 * (c[0] + c[1]) - 0.5 * (c[2] + c[3])
            dp_unw = float(np.linalg.norm(dp_vec))
            dp_mi = float(np.linalg.norm(b.min_image_vec(dp_vec)))
            d01 = float(np.linalg.norm(c[0] - c[1]))
            d23 = float(np.linalg.norm(c[2] - c[3]))
            is_ckpt = 0
            if fidelity_every > 0 and (st % fidelity_every == 0 or st == n_steps):
                fid = b._instantaneous_fidelity(c, psi, sector="kd")
                fid_steps.append(st)
                fid_vals.append(fid)
                is_ckpt = 1
            rows.append(
                {
                    "step": float(st), "t": t, "M_kappa": Mc * kap_v,
                    "d_pair_unw": dp_unw, "d_pair_mi": dp_mi, "d_01": d01, "d_23": d23,
                    "Q_zz": qzz_v, "T_kin": tk, "V_core": vs, "V_tidal": vt_v,
                    "E_kd": ek, "W_tidal": W_tid, "E_ledger": e_led, "dE_ledger": d_led,
                    "orth_err": orth, "is_fid_ckpt": float(is_ckpt),
                    "c0x": float(c[0, 0]), "c0y": float(c[0, 1]), "c0z": float(c[0, 2]),
                    "c1x": float(c[1, 0]), "c1y": float(c[1, 1]), "c1z": float(c[1, 2]),
                    "c2x": float(c[2, 0]), "c2y": float(c[2, 1]), "c2z": float(c[2, 2]),
                    "c3x": float(c[3, 0]), "c3y": float(c[3, 1]), "c3z": float(c[3, 2]),
                }
            )

        _diag(0, 0.0, _kappa(0.0), mc0, v_tid0, qzz0)
        for st in range(n_steps):
            tn, tm, tn1 = st * dt_f, (st + 0.5) * dt_f, (st + 1) * dt_f
            kn, km, kn1 = _kappa(tn), _kappa(tm), _kappa(tn1)
            vt_n = self.weyl_tidal_potential_and_force(c, Mc, kn)[0]
            vt_nm, ft_nm, _, _ = self.weyl_tidal_potential_and_force(c, Mc, km)
            f0 = b.hf_force(c, psi) + b.core_potential_and_force(c, alpha_c=0.0)[1] + ft_nm
            vh = v + (0.5 * dt_f / Mc) * f0
            cm = c + 0.5 * dt_f * vh
            hm = b.build_H_real(b.mass_and_grad(cm)[0])
            aop = (b.M_flat + 0.5j * dt_f * hm).tocsr()
            bop = (b.M_flat - 0.5j * dt_f * hm).tocsr()
            psi_new = np.empty_like(psi)
            for a in range(4):
                sol, info = gmres(aop, bop @ psi[:, a], x0=psi[:, a], M=b.M_pre, rtol=1e-13, atol=0.0, restart=30)
                assert info == 0, f"{label} 4-fermion GMRES failed: info={info}"
                psi_new[:, a] = sol
            c = cm + 0.5 * dt_f * vh
            mc1, dm1 = b.mass_and_grad(c)
            vt_1m, ft_1m, _, _ = self.weyl_tidal_potential_and_force(c, Mc, km)
            vt_n1, _, qzz_n1, _ = self.weyl_tidal_potential_and_force(c, Mc, kn1)
            f1 = b.hf_force(c, psi_new, dm_dc=dm1) + b.core_potential_and_force(c, alpha_c=0.0)[1] + ft_1m
            v = vh + (0.5 * dt_f / Mc) * f1
            psi = psi_new
            W_tid += (vt_nm - vt_n) + (vt_n1 - vt_1m)
            _diag(st + 1, tn1, kn1, mc1, vt_n1, qzz_n1)

        steps_all = np.arange(n_steps + 1, dtype=np.float64)
        fid_interp = np.interp(steps_all, np.asarray(fid_steps, dtype=np.float64), np.asarray(fid_vals, dtype=np.float64))
        for i, row in enumerate(rows):
            row["adiabatic_fidelity"] = float(fid_interp[i])

        return {
            "label": label,
            "M_kappa_max": float(M_kappa_max),
            "rows": rows,
            "dp_end": float(rows[-1]["d_pair_unw"]),
            "d01_end": float(rows[-1]["d_01"]),
            "d23_end": float(rows[-1]["d_23"]),
            "fid_min": float(np.min(fid_vals)),
            "max_orth_err": float(max_orth),
            "max_dE_ledger": float(max_led),
            "elapsed_s": float(time.perf_counter() - t0),
        }

    def run_startup_audits(self) -> dict[str, float]:
        """Run all 6 mandatory curved-spacetime startup self-checks before Exp GW1-GW4."""
        b = self.base
        r = self.rad
        sym = self.calib["sym"]
        pol = self.calib["polar"]

        # 1. Riemannian Whitney constant-field patch test at (h_+ = 0.15, h_x = -0.08)
        g_p = np.asarray(traceless_expm_batch(np.array([0.15, -0.08, 0.0, 0.0, 0.0])), dtype=np.float64)
        g_p_inv = np.linalg.inv(g_p)
        M1_p, _, _, _, _ = self._cell_M_riem(g_p)
        G_patch = (self._dr_e.T @ (M1_p @ self._dr_e)) / (self.L_box ** 3)
        patch_err = float(np.max(np.abs(G_patch - g_p_inv)))
        det_err = abs(float(np.linalg.det(g_p)) - 1.0)
        assert patch_err < 1e-13 and det_err < 1e-14 and self.pole_rel_err < 1e-14

        # 2. Curved Peierls gauge covariance & Noether continuity at (h_+ = 0.12, h_x = -0.07)
        g_t = np.asarray(traceless_expm_batch(np.array([0.12, -0.07, 0.0, 0.0, 0.0])), dtype=np.float64)
        _, _, M1c_t, M2c_t, _ = self._cell_M_riem(g_t)
        rng = np.random.default_rng(13)
        A_t = 0.18 * rng.standard_normal(self.N1)
        chi_g = 0.40 * rng.standard_normal(self.N0)
        pt_t = rng.standard_normal(self.N_tot) + 1j * rng.standard_normal(self.N_tot)
        pt_t /= float(np.linalg.norm(pt_t))
        q_t = 0.90
        mc_t, dm_t = self.geodesic_field_and_grad(sym["c_eq"], sym["radii"], g_t)
        ops1 = self.build_curved_peierls_ops(A_t, q_t, mc_t, M1c_t, M2c_t, is_flat_g=False)
        ops2 = self.build_curved_peierls_ops(A_t + b.d0 @ chi_g, q_t, mc_t, M1c_t, M2c_t, is_flat_g=False)
        lam = np.exp(1j * q_t * chi_g[r.base_all])
        out1 = self._apply_M_inv_sqrt(ops1[3], ops1[4], self._apply_HM_g(ops1, self._apply_M_inv_sqrt(ops1[3], ops1[4], pt_t)))
        out2 = self._apply_M_inv_sqrt(ops2[3], ops2[4], self._apply_HM_g(ops2, self._apply_M_inv_sqrt(ops2[3], ops2[4], lam * pt_t)))
        gauge_cov_err = float(np.linalg.norm(np.conj(lam) * out2 - out1) / np.linalg.norm(out1))
        J1 = self.curved_noether_current(ops1, A_t, q_t, pt_t)
        drho = np.zeros(self.N0, dtype=np.float64)
        np.add.at(drho, r.base_all, 2.0 * q_t * np.imag(np.conj(pt_t) * out1))
        cont_err = float(np.max(np.abs(drho - self._d0T @ J1)))
        assert gauge_cov_err < 1e-15 and cont_err < 1e-14

        # 3. Curved HF core force & steric force FD check at h_+ = 0.12
        g_h = np.asarray(traceless_expm_batch(np.array([0.12, 0.0, 0.0, 0.0, 0.0])), dtype=np.float64)
        M1_h, M2_h, M1c_h, M2c_h, _ = self._cell_M_riem(g_h)
        M_blkh = block_diag([self._s0_diag, M1_h, M2_h, self._s3_diag], format="csr")
        mc_h, dm_h = self.geodesic_field_and_grad(sym["c_eq"], sym["radii"], g_h)
        psi_h = self._apply_M_inv_sqrt(M1_h, M2_h, sym["chi_1s_real"])
        f_hf_ana = -np.einsum("c,ckd->kd", self.curved_chirality_real(psi_h, M1c_h, M2c_h), dm_h)
        _, f_st_ana, _, _ = self.geodesic_steric_and_force(sym["c_eq"], g_h)
        eps = 1e-5
        f_hf_fd = np.zeros(3, dtype=np.float64)
        f_st_fd = np.zeros(3, dtype=np.float64)
        for ax in range(3):
            cp = sym["c_eq"].copy()
            cm = sym["c_eq"].copy()
            cp[0, ax] += eps
            cm[0, ax] -= eps
            ep = float(np.real(np.vdot(psi_h, self._apply_Hr(M_blkh, M1c_h, M2c_h, self.geodesic_field_and_grad(cp, sym["radii"], g_h)[0], psi_h))))
            em = float(np.real(np.vdot(psi_h, self._apply_Hr(M_blkh, M1c_h, M2c_h, self.geodesic_field_and_grad(cm, sym["radii"], g_h)[0], psi_h))))
            f_hf_fd[ax] = -(ep - em) / (2.0 * eps)
            vp = self.geodesic_steric_and_force(cp, g_h)[0]
            vm = self.geodesic_steric_and_force(cm, g_h)[0]
            f_st_fd[ax] = -(vp - vm) / (2.0 * eps)
        hf_fd_err = float(np.linalg.norm(f_hf_ana[0] - f_hf_fd) / np.linalg.norm(f_hf_fd))
        st_fd_err = float(np.linalg.norm(f_st_ana[0] - f_st_fd) / np.linalg.norm(f_st_fd))
        assert hf_fd_err < 1e-6 and st_fd_err < 1e-7

        # 4. 20-step strong curved-metric (h0 = 0.25) unitary + Maxwell evolution check
        chk20 = self.run_gw_trajectory(
            label="startup_20step_qed", dimer_key="sym", h0=0.25, w_gw=float(sym["w_vib"]),
            theta_deg=0.0, Tp=10.0, T_end=4.0, dt=0.20, M_core=6.0,
            backaction=True, q_charge=1.0, record_every=5, gmres_rtol=1e-14,
        )
        assert chk20["max_norm_drift"] < 1e-13, f"20-step norm drift {chk20['max_norm_drift']:.3e}"
        assert chk20["max_dE_ledger"] < 1e-5, f"20-step ledger err {chk20['max_dE_ledger']:.3e}"
        assert chk20["max_gauss_err"] < 1e-13, f"20-step gauss err {chk20['max_gauss_err']:.3e}"
        assert chk20["max_div_B"] < 1e-16, f"20-step divB err {chk20['max_div_B']:.3e}"

        # 5. Vacuum Weyl tidal Laplacian == 0 & regular tetrahedron Q_zz(0) == 0
        _, _, qzz0, lap_phi = self.weyl_tidal_potential_and_force(_tet_rel_coords(2.20, 0.0), M_core=6.0, kappa=0.05)
        assert abs(lap_phi) < 1e-15 and abs(qzz0) < 1e-14

        # 6. Equilibrium tightness & polar/symmetric permanent dipole enhancement
        dip_ratio = abs(float(pol["dip_e1"]) / max(abs(float(sym["dip_e1"])), 1e-12))
        assert sym["grad_norm"] < 5e-4 and pol["grad_norm"] < 5e-4
        assert dip_ratio > 15.0 and sym["w_vib"] > 0.0 and pol["w_vib"] > 0.0

        return {
            "pole_rel_err": self.pole_rel_err,
            "patch_err": patch_err,
            "det_err": det_err,
            "gauge_cov_err": gauge_cov_err,
            "continuity_err": cont_err,
            "hf_curved_fd_err": hf_fd_err,
            "steric_curved_fd_err": st_fd_err,
            "chk20_norm_drift": chk20["max_norm_drift"],
            "chk20_dE_ledger": chk20["max_dE_ledger"],
            "chk20_gauss_err": chk20["max_gauss_err"],
            "chk20_div_B": chk20["max_div_B"],
            "lap_phi_tidal": abs(lap_phi),
            "Q_zz_0": abs(qzz0),
            "dip_ratio": dip_ratio,
        }


_WORKER_ENG: PeriodicAKNGWTidalEngine | None = None


def _worker_init_gw(calib: dict[str, Any]) -> None:
    global _WORKER_ENG
    _WORKER_ENG = PeriodicAKNGWTidalEngine(n_poles=18, calib=calib)


def _worker_run_gw(spec: dict[str, Any]) -> dict[str, Any]:
    assert _WORKER_ENG is not None
    kind = spec["kind"]
    kwargs = {k: v for k, v in spec.items() if k != "kind"}
    if kind == "gw":
        return _WORKER_ENG.run_gw_trajectory(**kwargs)
    if kind == "tidal":
        return _WORKER_ENG.run_weyl_tidal_tetrahedron(**kwargs)
    raise ValueError(f"Unknown worker task kind: {kind!r}")
