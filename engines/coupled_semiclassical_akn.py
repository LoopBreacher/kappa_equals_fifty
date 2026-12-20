r"""Pillar 2 Engine: Unified Live Semiclassical Born-Infeld Gravity, Hybrid-Whitney Matter & ADM Kerr Clocks.

Strict isolation & scope notes:
- Hybrid-Whitney module importing ``engines.whitney_hodge_akn``
  and ``core.quasicrystal_6d3d`` read-only without modifying any ``v1.0`` or Pillar 1 files.
- Zero FFT libraries or FFT routines are used anywhere.
- Couples retarded cell-wise rotationally invariant Born-Infeld gravity (Phi, Pi)
  bidirectionally to exact sparse M-Hermitian Hybrid-Whitney Kahler-Dirac fermions (Psi)
  and symplectic Whitney Maxwell fields (E, B) via reversible Strang-Midpoint stepping,
  and implements 3D skew-symmetric ADM shift-vector river clocks for Kerr spacetimes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import bmat, block_diag, coo_matrix, csc_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, gmres, spilu, splu, spsolve

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.quasicrystal_6d3d import _build_projection_matrices  # noqa: E402
from engines.whitney_hodge_akn import PrunedWhitneyAKNComplex  # noqa: E402

# Reference edge-to-vertex incidence (12x8) for vs_lex=(v,vc,vb,vbc,va,vac,vab,vabc)
_REF_EDGE_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 4),
    (2, 6),
    (1, 5),
    (3, 7),
    (0, 2),
    (4, 6),
    (1, 3),
    (5, 7),
    (0, 1),
    (4, 5),
    (2, 3),
    (6, 7),
)


@dataclass
class CellGeometry:
    """Exact precomputed cell incidence and local Whitney element arrays."""

    tail: np.ndarray
    head: np.ndarray
    cell_vn: np.ndarray
    d0_ref: np.ndarray
    M1_cells: np.ndarray
    M2_cells: np.ndarray
    K_cells: np.ndarray
    r8: np.ndarray
    c8: np.ndarray
    face_components: int


def extract_cell_geometry(cx: PrunedWhitneyAKNComplex) -> CellGeometry:
    """Extract cell vertex tables, local Whitney matrices, and assert 1 connected face component."""
    if not (
        np.all(cx.D0.diagonal() > 0.0)
        and np.all(cx.D1.diagonal() > 0.0)
        and np.all(cx.D2.diagonal() > 0.0)
        and np.all(cx.M3.diagonal() > 0.0)
    ):
        raise RuntimeError("Found post-prune orphan cell in PrunedWhitneyAKNComplex.")

    d2_abs = np.abs(cx.d2)
    n_comp, _ = connected_components(d2_abs @ d2_abs.T, directed=False)
    assert int(n_comp) == 1, f"Expected face_components == 1, got {n_comp}"

    d0_coo = cx.d0.tocoo()
    tail = np.empty(cx.N1, dtype=np.int32)
    head = np.empty(cx.N1, dtype=np.int32)
    neg = d0_coo.data < 0.0
    pos = d0_coo.data > 0.0
    tail[d0_coo.row[neg]] = d0_coo.col[neg]
    head[d0_coo.row[pos]] = d0_coo.col[pos]

    e0, e1, e2, e3 = cx.cell_en[:, 0], cx.cell_en[:, 1], cx.cell_en[:, 2], cx.cell_en[:, 3]
    cell_vn = np.ascontiguousarray(
        np.column_stack([tail[e0], tail[e2], tail[e1], tail[e3], head[e0], head[e2], head[e1], head[e3]]),
        dtype=np.int32,
    )
    ctr_err = float(np.max(np.abs(np.mean(cx.pos0[cell_vn], axis=1) - cx.cell_ctr)))
    assert ctr_err < 1e-12, f"Cell vertex centroid reconstruction error {ctr_err:.2e}"

    d0_ref = np.zeros((12, 8), dtype=np.float64)
    for ie, (i0, i1) in enumerate(_REF_EDGE_PAIRS):
        d0_ref[ie, i0] = -1.0
        d0_ref[ie, i1] = 1.0

    M1_cells = np.ascontiguousarray([cx.loc_M1[abc] for abc in cx.cell_abc], dtype=np.float64)
    M2_cells = np.ascontiguousarray([cx.loc_M2[abc] for abc in cx.cell_abc], dtype=np.float64)
    K_cells = np.ascontiguousarray(np.einsum("ea,cef,fb->cab", d0_ref, M1_cells, d0_ref), dtype=np.float64)

    ii8, jj8 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    r8 = np.ascontiguousarray(cell_vn[:, ii8].ravel(), dtype=np.int32)
    c8 = np.ascontiguousarray(cell_vn[:, jj8].ravel(), dtype=np.int32)

    return CellGeometry(
        tail=tail,
        head=head,
        cell_vn=cell_vn,
        d0_ref=d0_ref,
        M1_cells=M1_cells,
        M2_cells=M2_cells,
        K_cells=K_cells,
        r8=r8,
        c8=c8,
        face_components=int(n_comp),
    )


def _build_sparse_cell_map(
    n_dim: int,
    cell_idx: np.ndarray,
    loc_mats: np.ndarray,
) -> tuple[csr_matrix, csr_matrix]:
    """Precompute fixed CSR sparsity template and cell-to-nnz weights for O(nnz) M_u updates."""
    n3, k = cell_idx.shape
    ii, jj = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    rows = cell_idx[:, ii].ravel()
    cols = cell_idx[:, jj].ravel()
    c_ids = np.repeat(np.arange(n3, dtype=np.int32), k * k)

    template = coo_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_dim, n_dim)).tocsr()
    indptr = template.indptr
    indices = template.indices
    pos = np.empty(len(rows), dtype=np.int32)
    for idx_entry in range(len(rows)):
        r, c = int(rows[idx_entry]), int(cols[idx_entry])
        lo, hi = int(indptr[r]), int(indptr[r + 1])
        pos[idx_entry] = lo + int(np.searchsorted(indices[lo:hi], c))

    s_map = coo_matrix((loc_mats.ravel(), (pos, c_ids)), shape=(template.nnz, n3)).tocsr()
    return template, s_map


class BornInfeldWhitneyGravitySolver:
    """Static cell-wise rotationally invariant convex Born-Infeld elliptic solver."""

    def __init__(self, cx: PrunedWhitneyAKNComplex, geom: CellGeometry | None = None) -> None:
        self.cx = cx
        self.geom = geom if geom is not None else extract_cell_geometry(cx)
        L0_lin = (cx.d0T @ cx.M1 @ cx.d0).tocsc()
        self.L0_lin_ii = L0_lin[cx.int_v][:, cx.int_v].tocsc()

    def cell_gradient_norm2(self, phi: np.ndarray) -> np.ndarray:
        """Compute cell-wise rotationally invariant ||grad Phi||_c^2 = (d0 Phi)_c^T M1^(c) (d0 Phi)_c / V_c."""
        pc = phi[self.geom.cell_vn]
        return np.einsum("ci,cij,cj->c", pc, self.geom.K_cells, pc) / self.cx.cell_vols

    def solve_static_linear(self, rho_dual: np.ndarray, kappa_G: float = 1.0) -> dict[str, object]:
        """Solve linear Whitney Poisson (1/kappa_G) d0^T M1 d0 Phi = -rho_dual."""
        phi = np.zeros(self.cx.N0, dtype=np.float64)
        phi[self.cx.int_v] = spsolve(self.L0_lin_ii, -kappa_G * rho_dual[self.cx.int_v])
        g_cell = np.sqrt(np.maximum(self.cell_gradient_norm2(phi), 0.0))
        return {
            "phi": phi,
            "g_cell": g_cell,
            "max_g": float(np.max(g_cell)),
        }

    def solve_static_bi(
        self,
        rho_dual: np.ndarray,
        g_max: float = 1.0,
        kappa_G: float = 1.0,
        max_newton: int = 80,
        tol: float = 1e-13,
    ) -> dict[str, object]:
        """Solve convex cell-wise Whitney Born-Infeld gravity via damped Newton-PCG."""
        cx = self.cx
        gm = self.geom
        int_v = cx.int_v
        g2 = g_max * g_max
        phi = np.zeros(cx.N0, dtype=np.float64)
        denom_ref = max(float(np.linalg.norm(rho_dual[int_v])), 1.0)

        rel_res = 1.0
        u_c = np.zeros(cx.N3, dtype=np.float64)
        n_iter = 0
        for it in range(max_newton):
            pc = phi[gm.cell_vn]
            kc_p = np.einsum("cij,cj->ci", gm.K_cells, pc)
            u_c = np.einsum("ci,ci->c", pc, kc_p) / cx.cell_vols
            w_c = 1.0 / np.sqrt(1.0 - u_c / g2)
            grad = np.bincount(gm.cell_vn.ravel(), weights=(w_c[:, None] * kc_p).ravel(), minlength=cx.N0) / kappa_G
            res = grad + rho_dual
            res[~int_v] = 0.0
            rel_res = float(np.linalg.norm(res) / denom_ref)
            n_iter = it
            if rel_res < tol:
                break

            coeff = (w_c ** 3) / (cx.cell_vols * g2)
            H_loc = (
                w_c[:, None, None] * gm.K_cells + coeff[:, None, None] * (kc_p[:, :, None] * kc_p[:, None, :])
            ) / kappa_G
            H_mat = coo_matrix((H_loc.ravel(), (gm.r8, gm.c8)), shape=(cx.N0, cx.N0)).tocsc()
            H_ii = H_mat[int_v][:, int_v].tocsc()
            ilu = spilu(H_ii, drop_tol=1e-4, fill_factor=12)
            pre = LinearOperator(H_ii.shape, matvec=ilu.solve, dtype=np.float64)
            dp_i, info = cg(H_ii, -res[int_v], M=pre, rtol=1e-13, maxiter=300)
            if info != 0:
                dp_i = spsolve(H_ii, -res[int_v])
            dp = np.zeros(cx.N0, dtype=np.float64)
            dp[int_v] = dp_i

            U_old = float(
                np.sum(cx.cell_vols * g2 * (1.0 - np.sqrt(1.0 - u_c / g2))) / kappa_G + np.dot(rho_dual, phi)
            )
            alpha = 1.0
            accepted = False
            for _ in range(40):
                p_try = phi + alpha * dp
                pc_t = p_try[gm.cell_vn]
                u_t = np.einsum("ci,cij,cj->c", pc_t, gm.K_cells, pc_t) / cx.cell_vols
                if np.max(u_t) < 0.9999999 * g2:
                    U_new = float(
                        np.sum(cx.cell_vols * g2 * (1.0 - np.sqrt(1.0 - u_t / g2))) / kappa_G + np.dot(rho_dual, p_try)
                    )
                    if U_new <= U_old + 1e-12:
                        phi = p_try
                        accepted = True
                        break
                alpha *= 0.5
            if not accepted:
                raise RuntimeError(f"Line search failed in solve_static_bi at iter {it}.")

        pc_f = phi[gm.cell_vn]
        u_f = np.maximum(np.einsum("ci,cij,cj->c", pc_f, gm.K_cells, pc_f) / cx.cell_vols, 0.0)
        g_cell = np.sqrt(u_f)
        U_final = float(np.sum(cx.cell_vols * g2 * (1.0 - np.sqrt(1.0 - u_f / g2))) / kappa_G)
        return {
            "phi": phi,
            "n_iter": int(n_iter),
            "rel_res": rel_res,
            "g_cell": g_cell,
            "max_g": float(np.max(g_cell)),
            "u_energy": U_final,
        }

    def solve_static_edge_bi_v1(
        self,
        rho_dual: np.ndarray,
        g_max: float = 1.0,
        kappa_G: float = 1.0,
        max_newton: int = 80,
        tol: float = 1e-13,
    ) -> dict[str, object]:
        """Solve v1 edge-wise diagonal BI control for rotational isotropy and 3D norm comparison."""
        cx = self.cx
        int_v = cx.int_v
        g2 = g_max * g_max
        s1 = cx.D1.diagonal()
        phi = np.zeros(cx.N0, dtype=np.float64)
        denom_ref = max(float(np.linalg.norm(rho_dual[int_v])), 1.0)
        rel_res = 1.0
        n_iter = 0

        for it in range(max_newton):
            g = cx.d0 @ phi
            w = 1.0 / np.sqrt(1.0 - (g * g) / g2)
            res = (cx.d0T @ (s1 * w * g)) / kappa_G + rho_dual
            res[~int_v] = 0.0
            rel_res = float(np.linalg.norm(res) / denom_ref)
            n_iter = it
            if rel_res < tol:
                break

            hw = s1 * (w ** 3) / kappa_G
            H_ii = (cx.d0T @ diags(hw, format="csc") @ cx.d0).tocsc()[int_v][:, int_v].tocsc()
            dp = np.zeros(cx.N0, dtype=np.float64)
            dp[int_v] = spsolve(H_ii, -res[int_v])

            U_old = float(np.sum(s1 * g2 * (1.0 - np.sqrt(1.0 - (g * g) / g2))) / kappa_G + np.dot(rho_dual, phi))
            alpha = 1.0
            for _ in range(40):
                p_try = phi + alpha * dp
                gt = cx.d0 @ p_try
                if np.max(gt * gt) < 0.9999999 * g2:
                    U_new = float(
                        np.sum(s1 * g2 * (1.0 - np.sqrt(1.0 - (gt * gt) / g2))) / kappa_G + np.dot(rho_dual, p_try)
                    )
                    if U_new <= U_old + 1e-12:
                        phi = p_try
                        break
                alpha *= 0.5

        g_cell = np.sqrt(np.maximum(self.cell_gradient_norm2(phi), 0.0))
        return {
            "phi": phi,
            "n_iter": int(n_iter),
            "rel_res": rel_res,
            "g_edge": np.abs(cx.d0 @ phi),
            "g_cell": g_cell,
            "max_g_cell": float(np.max(g_cell)),
        }


class CoupledSemiclassicalAKNEngine:
    """Bidirectional live retarded BI gravity + Hybrid-Whitney Kahler-Dirac + Maxwell engine."""

    def __init__(self, cx: PrunedWhitneyAKNComplex, geom: CellGeometry | None = None) -> None:
        self.cx = cx
        self.geom = geom if geom is not None else extract_cell_geometry(cx)

        N0, N1, N2, N3, Ntot = cx.N0, cx.N1, cx.N2, cx.N3, cx.N_tot
        self.s0 = cx.D0.diagonal().copy()
        self.inv_s0 = 1.0 / self.s0
        self.s3 = cx.M3.diagonal().copy()
        self.inv_s3 = 1.0 / self.s3
        self.gam = np.concatenate([np.ones(N0), -np.ones(N1), np.ones(N2), -np.ones(N3)])
        self.pos_all = np.vstack([cx.pos0, cx.edge_mid, cx.f_ctr, cx.cell_ctr])

        # Exact sparse block mass and coboundary operators
        self.M_flat = block_diag([cx.D0, cx.M1, cx.M2, cx.M3], format="csr")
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

        # Precompute fast sparse cell-to-CSR assembly maps for dynamic M_u(Phi)
        self.M0_S = coo_matrix(
            (np.repeat(0.125 * cx.cell_vols, 8), (self.geom.cell_vn.ravel(), np.repeat(np.arange(N3), 8))),
            shape=(N0, N3),
        ).tocsr()
        self.M1_tpl, self.S1_map = _build_sparse_cell_map(N1, cx.cell_en, self.geom.M1_cells)
        self.M2_tpl, self.S2_map = _build_sparse_cell_map(N2, cx.cell_fn, self.geom.M2_cells)

        # Pre-factor real SPD mass matrices and Coulomb Hodge projector ONCE
        self.lu_M1 = splu(cx.M1, permc_spec="MMD_AT_PLUS_A")
        self.lu_M2 = splu(cx.M2, permc_spec="MMD_AT_PLUS_A")
        L0_mat = (cx.d0T @ cx.M1 @ cx.d0).tocsc()
        self.lu_L0ii = splu(L0_mat[cx.int_v][:, cx.int_v].tocsc(), permc_spec="MMD_AT_PLUS_A")

        def _apply_Minv(v: np.ndarray) -> np.ndarray:
            p1 = v[N0 : N0 + N1]
            p2 = v[N0 + N1 : N0 + N1 + N2]
            o0 = self.inv_s0 * v[:N0]
            o1 = self.lu_M1.solve(p1.real) + 1j * self.lu_M1.solve(p1.imag)
            o2 = self.lu_M2.solve(p2.real) + 1j * self.lu_M2.solve(p2.imag)
            o3 = self.inv_s3 * v[N0 + N1 + N2 :]
            return np.concatenate([o0, o1, o2, o3])

        self.M_pre = LinearOperator((Ntot, Ntot), matvec=_apply_Minv, dtype=np.complex128)

    def cell_lapse(self, phi: np.ndarray) -> np.ndarray:
        """Compute cell-averaged lapse u_c(Phi) = exp(mean_{v in c} Phi_v) > 0."""
        return np.exp(np.mean(phi[self.geom.cell_vn], axis=1))

    def build_Mu_blocks(self, u_c: np.ndarray) -> tuple[np.ndarray, csr_matrix, csr_matrix, np.ndarray]:
        """Assemble weighted sparse mass blocks (m0_diag, M1_u, M2_u, m3_diag) in O(nnz)."""
        m0_u = self.M0_S @ u_c
        m1_u = self.M1_tpl.copy()
        m1_u.data = self.S1_map @ u_c
        m2_u = self.M2_tpl.copy()
        m2_u.data = self.S2_map @ u_c
        m3_u = u_c * self.s3
        return m0_u, m1_u, m2_u, m3_u

    def apply_Mu_blocks(
        self,
        m0_u: np.ndarray,
        m1_u: csr_matrix,
        m2_u: csr_matrix,
        m3_u: np.ndarray,
        vec: np.ndarray,
    ) -> np.ndarray:
        """Apply curved-lapse mass matrix M_u(Phi) to real or complex cochain vector."""
        N0, N1, N2 = self.cx.N0, self.cx.N1, self.cx.N2
        return np.concatenate(
            [
                m0_u * vec[:N0],
                m1_u @ vec[N0 : N0 + N1],
                m2_u @ vec[N0 + N1 : N0 + N1 + N2],
                m3_u * vec[N0 + N1 + N2 :],
            ]
        )

    def apply_HM_blocks(
        self,
        m0_u: np.ndarray,
        m1_u: csr_matrix,
        m2_u: csr_matrix,
        m3_u: np.ndarray,
        m_val: float,
        vec: np.ndarray,
    ) -> np.ndarray:
        """Apply exact Hermitian curved-lapse Kahler-Dirac operator H_M(Phi)."""
        mv = self.apply_Mu_blocks(m0_u, m1_u, m2_u, m3_u, vec)
        mdv = self.apply_Mu_blocks(m0_u, m1_u, m2_u, m3_u, self.D_csr @ vec)
        return 1j * (mdv - self.D_T_csr @ mv) + m_val * (self.gam * mv)

    def build_HM_sparse(self, u_c: np.ndarray, m_val: float) -> csr_matrix:
        """Construct explicit sparse H_M(Phi) matrix (used for Hermiticity audit)."""
        m0_u, m1_u, m2_u, m3_u = self.build_Mu_blocks(u_c)
        Mu = block_diag(
            [diags(m0_u, format="csr"), m1_u, m2_u, diags(m3_u, format="csr")],
            format="csr",
        )
        return (1j * (Mu @ self.D_csr - self.D_T_csr @ Mu) + m_val * (diags(self.gam, format="csr") @ Mu)).tocsr()

    def fermion_norm(self, psi: np.ndarray) -> float:
        """Return exact Whitney M-norm <psi, M_flat psi>."""
        return float(np.real(np.vdot(psi, self.M_flat @ psi)))

    def apply_Mu_expectation(self, u_c: np.ndarray, psi: np.ndarray) -> float:
        """Return unnormalized lapse expectation Re<psi, M_u(Phi) psi>."""
        m0_u, m1_u, m2_u, m3_u = self.build_Mu_blocks(u_c)
        return float(np.real(np.vdot(psi, self.apply_Mu_blocks(m0_u, m1_u, m2_u, m3_u, psi))))

    def cell_energies_kd(self, psi: np.ndarray, m_val: float) -> np.ndarray:
        """Return exact local per-cell KD energy eps_KD,c(Psi) summing with u_c to <Psi, H_M Psi>."""
        cx = self.cx
        gm = self.geom
        N0, N1, N2 = cx.N0, cx.N1, cx.N2
        p0 = psi[:N0]
        p1 = psi[N0 : N0 + N1]
        p2 = psi[N0 + N1 : N0 + N1 + N2]
        p3 = psi[N0 + N1 + N2 :]

        dp0 = cx.d0 @ p0
        dp1 = cx.d1 @ p1
        dp2 = cx.d2 @ p2

        p1c = p1[cx.cell_en]
        dp0c = dp0[cx.cell_en]
        p2c = p2[cx.cell_fn]
        dp1c = dp1[cx.cell_fn]

        k1 = -2.0 * np.imag(np.einsum("ci,cij,cj->c", np.conj(p1c), gm.M1_cells, dp0c))
        k2 = -2.0 * np.imag(np.einsum("ci,cij,cj->c", np.conj(p2c), gm.M2_cells, dp1c))
        k3 = -2.0 * np.imag(np.conj(p3) * self.s3 * dp2)

        m0_e = m_val * (0.125 * cx.cell_vols) * np.sum(np.abs(p0[gm.cell_vn]) ** 2, axis=1)
        m1_e = -m_val * np.real(np.einsum("ci,cij,cj->c", np.conj(p1c), gm.M1_cells, p1c))
        m2_e = +m_val * np.real(np.einsum("ci,cij,cj->c", np.conj(p2c), gm.M2_cells, p2c))
        m3_e = -m_val * self.s3 * (np.abs(p3) ** 2)
        return k1 + k2 + k3 + m0_e + m1_e + m2_e + m3_e

    def cell_energies_em(self, E: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Return exact per-cell electromagnetic energy 0.5*(E^T M1_c E + B^T M2_c B)."""
        gm = self.geom
        Ec = E[self.cx.cell_en]
        Bc = B[self.cx.cell_fn]
        return 0.5 * np.einsum("ci,cij,cj->c", Ec, gm.M1_cells, Ec) + 0.5 * np.einsum(
            "ci,cij,cj->c", Bc, gm.M2_cells, Bc
        )

    def grad_U_bi(self, phi: np.ndarray, kappa_G: float, g_max: float) -> tuple[float, np.ndarray, float]:
        """Compute BI gravitational potential U_BI, gradient dU/dPhi, and max_c ||grad Phi||_c."""
        if kappa_G <= 0.0:
            return 0.0, np.zeros_like(phi), 0.0
        gm = self.geom
        pc = phi[gm.cell_vn]
        kc_p = np.einsum("cij,cj->ci", gm.K_cells, pc)
        u_grad = np.maximum(np.einsum("ci,ci->c", pc, kc_p) / self.cx.cell_vols, 0.0)
        if np.isfinite(g_max):
            g2 = g_max * g_max
            rad = np.sqrt(np.maximum(1.0 - u_grad / g2, 1e-12))
            w_c = 1.0 / rad
            U = float(np.sum(self.cx.cell_vols * g2 * (1.0 - rad)) / kappa_G)
        else:
            w_c = np.ones(self.cx.N3, dtype=np.float64)
            U = float(0.5 * np.sum(self.cx.cell_vols * u_grad) / kappa_G)
        gU = np.bincount(gm.cell_vn.ravel(), weights=(w_c[:, None] * kc_p).ravel(), minlength=self.cx.N0) / kappa_G
        return U, gU, float(np.sqrt(np.max(u_grad)))

    def total_energy(
        self,
        phi: np.ndarray,
        pi: np.ndarray,
        psi: np.ndarray,
        E: np.ndarray,
        B: np.ndarray,
        m_val: float,
        kappa_G: float,
        g_max: float,
    ) -> tuple[float, float, float, float]:
        """Return (H_tot, H_grav, H_kd, H_em)."""
        U_bi, _, _ = self.grad_U_bi(phi, kappa_G, g_max)
        K_grav = 0.5 * kappa_G * float(np.sum(self.inv_s0 * pi * pi)) if kappa_G > 0.0 else 0.0
        H_grav = K_grav + U_bi
        u_c = self.cell_lapse(phi)
        H_kd = float(np.sum(u_c * self.cell_energies_kd(psi, m_val)))
        H_em = float(np.sum(u_c * self.cell_energies_em(E, B)))
        return H_grav + H_kd + H_em, H_grav, H_kd, H_em

    def strang_step(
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
        evolve_em: bool = True,
        sponge_0: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]:
        """Advance coupled (Phi, Pi, Psi, E, B) by one reversible Strang-Midpoint tick dt."""
        cx = self.cx
        gm = self.geom
        int_v = cx.int_v

        if kappa_G > 0.0:
            u_c = self.cell_lapse(phi)
            _, gU, gpk = self.grad_U_bi(phi, kappa_G, g_max)
            e_m = self.cell_energies_kd(psi, m_val) + self.cell_energies_em(E, B)
            gM = np.bincount(gm.cell_vn.ravel(), weights=np.repeat(0.125 * u_c * e_m, 8), minlength=cx.N0)
            pi_1 = pi - 0.5 * dt * (gU + gM)
            if sponge_0 is not None:
                pi_1 = pi_1 * sponge_0
            pi_1[~int_v] = 0.0
            phi_m = phi + 0.5 * dt * kappa_G * self.inv_s0 * pi_1
            if sponge_0 is not None:
                phi_m = phi_m * sponge_0
            phi_m[~int_v] = 0.0
        else:
            pi_1 = pi
            phi_m = phi
            gpk = 0.0

        u_m = self.cell_lapse(phi_m)
        m0_u, m1_u, m2_u, m3_u = self.build_Mu_blocks(u_m)

        rhs = self.M_flat @ psi - 0.5j * dt * self.apply_HM_blocks(m0_u, m1_u, m2_u, m3_u, m_val, psi)
        op = LinearOperator(
            (cx.N_tot, cx.N_tot),
            matvec=lambda v: self.M_flat @ v + 0.5j * dt * self.apply_HM_blocks(m0_u, m1_u, m2_u, m3_u, m_val, v),
            dtype=np.complex128,
        )
        n_gmres = [0]
        psi_new, info = gmres(
            op,
            rhs,
            x0=psi,
            M=self.M_pre,
            rtol=1e-13,
            atol=1e-15,
            callback=lambda _: n_gmres.__setitem__(0, n_gmres[0] + 1),
            callback_type="legacy",
        )
        assert info == 0, f"GMRES did not converge in strang_step: info={info}"

        if evolve_em and (np.any(E) or np.any(B)):
            B_new = B - 0.5 * dt * (cx.d1 @ self.lu_M1.solve(m1_u @ E))
            E_new = E + dt * self.lu_M1.solve(cx.d1T @ (m2_u @ B_new))
            B_new = B_new - 0.5 * dt * (cx.d1 @ self.lu_M1.solve(m1_u @ E_new))
        else:
            E_new = E
            B_new = B

        if kappa_G > 0.0:
            phi_new = phi_m + 0.5 * dt * kappa_G * self.inv_s0 * pi_1
            if sponge_0 is not None:
                phi_new = phi_new * sponge_0
            phi_new[~int_v] = 0.0

            u_c2 = self.cell_lapse(phi_new)
            _, gU2, gpk2 = self.grad_U_bi(phi_new, kappa_G, g_max)
            gpk = max(gpk, gpk2)
            e_m2 = self.cell_energies_kd(psi_new, m_val) + self.cell_energies_em(E_new, B_new)
            gM2 = np.bincount(gm.cell_vn.ravel(), weights=np.repeat(0.125 * u_c2 * e_m2, 8), minlength=cx.N0)
            pi_new = pi_1 - 0.5 * dt * (gU2 + gM2)
            if sponge_0 is not None:
                pi_new = pi_new * sponge_0
            pi_new[~int_v] = 0.0
        else:
            phi_new = phi_m
            pi_new = pi_1

        return phi_new, pi_new, psi_new, E_new, B_new, gpk, n_gmres[0]

    def make_even_packet(self, x_ctr: np.ndarray, sigma: float, n_occ: float = 1.0) -> np.ndarray:
        """Create normalized pure 0-form even-parity KD packet with M-norm ``n_occ``."""
        r2 = np.sum((self.cx.pos0 - np.asarray(x_ctr, dtype=np.float64)) ** 2, axis=1)
        p0 = np.exp(-0.5 * r2 / (sigma * sigma))
        psi = np.zeros(self.cx.N_tot, dtype=np.complex128)
        psi[: self.cx.N0] = p0
        return psi * np.sqrt(n_occ / self.fermion_norm(psi))

    def make_positive_packet(
        self,
        x_ctr: np.ndarray,
        m_val: float,
        sigma: float,
        n_occ: float = 1.0,
    ) -> np.ndarray:
        """Create positive-energy dressed (0+1)-form KD packet suppressing Zitterbewegung spread."""
        r2 = np.sum((self.cx.pos0 - np.asarray(x_ctr, dtype=np.float64)) ** 2, axis=1)
        p0 = np.exp(-0.5 * r2 / (sigma * sigma))
        dp0 = self.cx.d0 @ p0
        e_eff = float(
            np.sqrt(m_val * m_val + np.real(np.vdot(dp0, self.cx.M1 @ dp0)) / np.real(np.vdot(p0, self.cx.D0 @ p0)))
        )
        psi = np.zeros(self.cx.N_tot, dtype=np.complex128)
        psi[: self.cx.N0] = p0
        psi[self.cx.N0 : self.cx.N0 + self.cx.N1] = (1j / (m_val + e_eff)) * dp0
        return psi * np.sqrt(n_occ / self.fermion_norm(psi))

    def make_em_probe(
        self,
        x_ctr: np.ndarray,
        k_x: float = 1.6,
        sigma: float = 0.85,
        amp: float = 1e-3,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Create divergence-free (d2 B = 0, d0^T M1 E = 0) +x Maxwell pulse."""
        d_em = self.cx.edge_mid - np.asarray(x_ctr, dtype=np.float64)
        env = np.exp(-0.5 * np.sum(d_em ** 2, axis=1) / (sigma * sigma))
        A_em = self.cx.edge_vec[:, 2] * env * np.sin(k_x * d_em[:, 0]) * amp
        B = self.cx.d1 @ A_em

        dAdx = env * (k_x * np.cos(k_x * d_em[:, 0]) - (d_em[:, 0] / (sigma * sigma)) * np.sin(k_x * d_em[:, 0])) * amp
        E_raw = self.cx.edge_vec[:, 2] * dAdx
        chi = np.zeros(self.cx.N0, dtype=np.float64)
        chi[self.cx.int_v] = self.lu_L0ii.solve((self.cx.d0T @ (self.cx.M1 @ E_raw))[self.cx.int_v])
        E = E_raw - self.cx.d0 @ chi
        return E, B


class ADMKerrClockEngine:
    """3D convective ADM shift-vector river wave solver on pruned Whitney AKN complex."""

    def __init__(
        self,
        cx: PrunedWhitneyAKNComplex,
        geom: CellGeometry | None = None,
        r_sponge: float = 8.4,
        gamma_sponge: float = 0.40,
        dt: float = 0.08,
    ) -> None:
        self.cx = cx
        self.geom = geom if geom is not None else extract_cell_geometry(cx)
        self.dt = float(dt)

        N0 = cx.N0
        self.s0 = cx.D0.diagonal().copy()
        self.inv_s0 = 1.0 / self.s0
        self.L0 = (cx.d0T @ cx.M1 @ cx.d0).tocsc()
        self.lu_M0 = splu(cx.M0, permc_spec="MMD_AT_PLUS_A")

        # 8-point Gauss-Legendre trilinear Whitney advection matrix A_x
        s3 = 0.5 / np.sqrt(3.0)
        nodes = (0.5 - s3, 0.5 + s3)
        n_q: list[np.ndarray] = []
        dn_q: list[np.ndarray] = []
        for x in nodes:
            px, dpx = (1.0 - x, x), (-1.0, 1.0)
            for y in nodes:
                py, dpy = (1.0 - y, y), (-1.0, 1.0)
                for z in nodes:
                    pz, dpz = (1.0 - z, z), (-1.0, 1.0)
                    nv = np.zeros(8, dtype=np.float64)
                    dnv = np.zeros((8, 3), dtype=np.float64)
                    idx = 0
                    for ix in (0, 1):
                        for iy in (0, 1):
                            for iz in (0, 1):
                                nv[idx] = px[ix] * py[iy] * pz[iz]
                                dnv[idx, 0] = dpx[ix] * py[iy] * pz[iz]
                                dnv[idx, 1] = px[ix] * dpy[iy] * pz[iz]
                                dnv[idx, 2] = px[ix] * py[iy] * dpz[iz]
                                idx += 1
                    n_q.append(nv)
                    dn_q.append(dnv)

        b_par, _, _, _ = _build_projection_matrices()
        loc_Ax: dict[tuple[int, int, int], np.ndarray] = {}
        for abc in set(cx.cell_abc):
            a, b, c = abc
            E = np.column_stack([b_par[:, a], b_par[:, b], b_par[:, c]])
            vol = abs(float(np.linalg.det(E)))
            ex_row = np.linalg.inv(E)[:, 0]
            A_raw = sum((0.125 * vol) * np.outer(nv, dnv @ ex_row) for nv, dnv in zip(n_q, dn_q))
            loc_Ax[abc] = 0.5 * (A_raw - A_raw.T)

        vals_Ax = np.concatenate([loc_Ax[abc].ravel() for abc in cx.cell_abc])
        self.Ax = coo_matrix((vals_Ax, (self.geom.r8, self.geom.c8)), shape=(N0, N0)).tocsc()
        skew_sum = self.Ax + self.Ax.T
        skew_sum.eliminate_zeros()
        self.skew_err = float(np.max(np.abs(skew_sum.data))) if skew_sum.nnz else 0.0
        self.dx_lin_err = float(np.max(np.abs((self.inv_s0 * (self.Ax @ cx.pos0[:, 0]) - 1.0)[cx.int_v])))
        assert self.skew_err < 1e-14, f"Ax skew-symmetry violated: {self.skew_err}"
        assert self.dx_lin_err < 1e-13, f"Ax interior x-derivative error: {self.dx_lin_err}"

        r0 = np.linalg.norm(cx.pos0, axis=1)
        span = max(cx.R_phys - r_sponge, 1e-6)
        self.sponge = gamma_sponge * np.maximum(0.0, (r0 - r_sponge) / span) ** 2

    def _run_wave_traces(
        self,
        alpha_adm: float,
        v_flow_sim: float,
        T_end: float,
        x_emit: np.ndarray,
        probes: dict[str, tuple[float, float]],
        sig_src: float = 1.45,
        sig_read: float = 0.85,
    ) -> dict[str, np.ndarray]:
        """Evolve (d_t + v_flow d_x)^2 phi = alpha^2 Delta_Whitney phi via RK4."""
        cx = self.cx
        dt = self.dt
        n_steps = int(round(T_end / dt))
        int_v = cx.int_v
        x_emit_arr = np.asarray(x_emit, dtype=np.float64)

        src0 = np.exp(-0.5 * np.sum((cx.pos0 - x_emit_arr) ** 2, axis=1) / (sig_src * sig_src))
        phi = np.zeros(cx.N0, dtype=np.float64)
        pi = src0.copy()
        alp2 = alpha_adm * alpha_adm

        def rhs(ph: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            adv_ph = v_flow_sim * self.lu_M0.solve(self.Ax @ ph) if v_flow_sim != 0.0 else 0.0
            adv_p = v_flow_sim * self.lu_M0.solve(self.Ax @ p) if v_flow_sim != 0.0 else 0.0
            dph = p - adv_ph - self.sponge * ph
            dp = -adv_p - alp2 * (self.inv_s0 * (self.L0 @ ph)) - self.sponge * p
            dph[~int_v] = 0.0
            dp[~int_v] = 0.0
            return dph, dp

        traces = {k: np.zeros(n_steps + 1, dtype=np.float64) for k in probes}
        for n in range(1, n_steps + 1):
            k1p, k1v = rhs(phi, pi)
            k2p, k2v = rhs(phi + 0.5 * dt * k1p, pi + 0.5 * dt * k1v)
            k3p, k3v = rhs(phi + 0.5 * dt * k2p, pi + 0.5 * dt * k2v)
            k4p, k4v = rhs(phi + dt * k3p, pi + dt * k3v)
            phi = phi + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
            pi = pi + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
            t = n * dt
            for k, (v_obs_sim, L_arm) in probes.items():
                pt = np.array([x_emit_arr[0] + v_obs_sim * t, L_arm, 0.0], dtype=np.float64)
                w = np.exp(-0.5 * np.sum((cx.pos0 - pt) ** 2, axis=1) / (sig_read * sig_read)) * self.s0
                r_com = float(np.sqrt(((v_obs_sim - v_flow_sim) * t) ** 2 + L_arm * L_arm))
                traces[k][n] = r_com * float(np.dot(w, phi) / np.sum(w))
        return traces

    def _peak_time(self, trace: np.ndarray, min_idx: int = 10) -> float:
        """Sub-tick parabolic peak refinement on positive Huygens trace."""
        i = int(np.argmax(trace[min_idx : len(trace) - 1])) + min_idx
        y0, y1, y2 = float(trace[i - 1]), float(trace[i]), float(trace[i + 1])
        denom = y0 - 2.0 * y1 + y2
        shift = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-15 else 0.0
        shift = float(np.clip(shift, -0.5, 0.5))
        return (i + shift) * self.dt

    def calibrate_flat(
        self,
        L_arms: tuple[float, ...] = (2.6, 3.2, 4.2, 5.0),
        T_end: float = 6.5,
    ) -> dict[str, object]:
        """Calibrate flat vacuum wave speed c0 and turn-on delay t_del."""
        probes = {f"L{L:.1f}": (0.0, float(L)) for L in L_arms}
        tr = self._run_wave_traces(1.0, 0.0, T_end, np.zeros(3), probes)
        ts = np.array([self._peak_time(tr[f"L{L:.1f}"]) for L in L_arms], dtype=np.float64)
        slope, t_del = np.polyfit(np.asarray(L_arms, dtype=np.float64), ts, 1)
        return {
            "c0": float(1.0 / slope),
            "t_del": float(t_del),
            "L_arms": list(L_arms),
            "t_pks": ts.tolist(),
        }

    @staticmethod
    def kerr_equatorial_params(r_kerr: float, a_kerr: float) -> tuple[float, float]:
        """Return exact Kerr equatorial ADM (alpha_ADM, v_flow) in geometric units (M=1)."""
        g_pp = r_kerr ** 2 + a_kerr ** 2 + 2.0 * (a_kerr ** 2) / r_kerr
        v_flow = (2.0 * a_kerr / r_kerr) / float(np.sqrt(g_pp))
        alpha_adm = float(np.sqrt(1.0 - 2.0 / r_kerr + v_flow ** 2))
        return alpha_adm, v_flow

    def run_kerr_clocks(
        self,
        r_kerr: float,
        a_kerr: float,
        L_arm: float,
        x_emit: float,
        observers: dict[str, float],
        T_end: float,
        c0: float,
        t_del: float,
    ) -> list[dict[str, object]]:
        """Measure live 3D Kerr equatorial ADM clock rates for observer speeds v_obs."""
        alpha_adm, v_flow = self.kerr_equatorial_params(r_kerr, a_kerr)
        probes = {name: (float(v_obs) * c0, L_arm) for name, v_obs in observers.items()}
        tr = self._run_wave_traces(alpha_adm, v_flow * c0, T_end, np.array([x_emit, 0.0, 0.0]), probes)

        rows: list[dict[str, object]] = []
        for name, v_obs in observers.items():
            t_pk = self._peak_time(tr[name])
            t_eff = t_pk - t_del / alpha_adm
            rate_adm = float((L_arm / c0) / t_eff)
            arg_gr = alpha_adm * alpha_adm - (v_obs - v_flow) ** 2
            rate_gr = float(np.sqrt(max(arg_gr, 0.0)))
            arg_v1 = 1.0 - 2.0 / r_kerr - v_flow * v_flow - v_obs * v_obs
            rate_v1 = float(np.sqrt(max(arg_v1, 0.0)))
            rel_err = abs(rate_adm - rate_gr) / max(rate_gr, 1e-12) * 100.0
            rows.append(
                {
                    "r_kerr": float(r_kerr),
                    "a_kerr": float(a_kerr),
                    "alpha_adm": alpha_adm,
                    "v_flow": v_flow,
                    "observer": name,
                    "v_obs": float(v_obs),
                    "L_arm": float(L_arm),
                    "t_pk": t_pk,
                    "t_eff": t_eff,
                    "rate_adm": rate_adm,
                    "rate_gr": rate_gr,
                    "rel_err_pct": rel_err,
                    "rate_v1_phase13a": rate_v1,
                }
            )
        return rows
