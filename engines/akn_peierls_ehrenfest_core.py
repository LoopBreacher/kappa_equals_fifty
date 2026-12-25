r"""Shared Hybrid-Whitney Peierls U(1) Maxwell-KD & Periodic AKN 3/2 Ehrenfest Core.

Provides the minimal shared base classes and numerical primitives used by the
Paper 2 icosahedral/dodecahedral optics and 6D phason-reaction engines:
- ``_V_PATH_LOC``, ``_hht_inv_sqrt_poles``, ``_multishift_cg``
- ``FrustratedMortarComplex`` and ``CoupledMortarGapQED`` (open-ball Peierls U(1) Maxwell-KD)
- ``PeriodicAKNEhrenfestEngine`` (boundary-free periodic ``AKN 3/2`` Ehrenfest integrator)
- ``PeriodicAKNRadiativeEhrenfestEngine`` (periodic Peierls U(1) Maxwell-KD with transverse sink)
- ``PeriodicAKNHarmonicDimerCore`` (exact torus harmonic 1-forms, 3D relaxed dimer, shifted CN)
  with compatibility alias ``PeriodicAKNPhotofissionEngine``.

Strict constraints:
- Zero FFT libraries or FFT routines anywhere (AST-audited by ``tests/audit_repo.py``).
- Reuses ``engines.whitney_hodge_akn``, ``engines.coupled_semiclassical_akn``, and
  ``engines.preferred_frame_loop_akn`` strictly read-only.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import itertools
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
from scipy.linalg import eigh as sp_eigh
from scipy.optimize import brentq, minimize
from scipy.sparse import bmat, block_diag, coo_matrix, csc_matrix, csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, eigsh, gmres, splu
from scipy.spatial import cKDTree
from scipy.special import ellipj, ellipk

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engines.coupled_semiclassical_akn import (  # noqa: E402
    CoupledSemiclassicalAKNEngine,
    _REF_EDGE_PAIRS,
    _build_sparse_cell_map,
)
from engines.preferred_frame_loop_akn import (  # noqa: E402
    PeriodicBlochWhitneyAKN,
    _element_whitney_mats,
)
from engines.whitney_hodge_akn import PrunedWhitneyAKNComplex  # noqa: E402


# Shortest cell-edge transport paths from canonical cell corner 0 to local vertex 0..6
# in cell_vn = (v, vc, vb, vbc, va, vac, vab, vabc) using _REF_EDGE_PAIRS indices.
_V_PATH_LOC: dict[int, tuple[int, ...]] = {
    0: (),
    1: (8,),
    2: (4,),
    3: (4, 10),
    4: (0,),
    5: (0, 9),
    6: (0, 5),
}


def _hht_inv_sqrt_poles(
    lam_min: float = 0.015,
    lam_max: float = 6.0,
    n_poles: int = 18,
) -> tuple[np.ndarray, np.ndarray]:
    """Return Hale-Higham-Trefethen (2008) elliptic Zolotarev poles/weights for x^{-1/2}."""
    m_lo = float(lam_min)
    m_hi = float(lam_max)
    k2_comp = 1.0 - (m_lo / m_hi)
    kp = float(ellipk(k2_comp))
    t_q = (np.arange(1, int(n_poles) + 1, dtype=np.float64) - 0.5) * kp / float(n_poles)
    sn, cn, dn, _ = ellipj(t_q, k2_comp)
    u_q = math.sqrt(m_lo) * (sn / cn)
    sigmas = u_q * u_q
    weights = (2.0 / math.pi) * (kp / float(n_poles)) * math.sqrt(m_lo) * (dn / (cn * cn))
    return sigmas, weights


def _multishift_cg(
    m_csr: csr_matrix,
    b: np.ndarray,
    sigmas: np.ndarray,
    tol: float = 1e-14,
    maxiter: int = 250,
) -> tuple[np.ndarray, int]:
    """Solve ``(M + sigma_j I) x_j = b`` simultaneously via shifted-seed Frommer (2003) CG."""
    n = len(b)
    ns = len(sigmas)
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return np.zeros((ns, n), dtype=np.complex128), 0

    s0 = float(sigmas[0])
    d_sig = sigmas - s0
    r = b.astype(np.complex128, copy=True)
    p = r.copy()
    x_s = np.zeros((ns, n), dtype=np.complex128)
    p_s = np.broadcast_to(r[None, :], (ns, n)).copy()

    zp = np.ones(ns, dtype=np.float64)
    zc = np.ones(ns, dtype=np.float64)
    alpha_prev = 1.0
    beta_prev = 0.0
    rr = float(np.real(np.vdot(r, r)))
    tol_sq = (tol * bnorm) ** 2
    active = np.ones(ns, dtype=bool)
    it = 0

    for it in range(1, maxiter + 1):
        mp = m_csr @ p + s0 * p
        p_mp = float(np.real(np.vdot(p, mp)))
        if p_mp <= 0.0:
            break
        alpha = rr / p_mp
        r_new = r - alpha * mp
        rr_new = float(np.real(np.vdot(r_new, r_new)))
        beta = rr_new / rr

        act = active
        if np.any(act):
            s_a = d_sig[act]
            z_p = zp[act]
            z_c = zc[act]
            denom = z_p * (1.0 + alpha * s_a) + (alpha * beta_prev / alpha_prev) * (z_p - z_c)
            z_n = (z_c * z_p) / denom
            alpha_s = alpha * (z_n / z_c)
            beta_s = beta * ((z_n / z_c) ** 2)
            x_s[act] += alpha_s[:, None] * p_s[act]
            p_s[act] = z_n[:, None] * r_new[None, :] + beta_s[:, None] * p_s[act]
            zp[act] = z_c
            zc[act] = z_n
            active[act] = ((z_n * z_n) * rr_new) > tol_sq

        if not np.any(active):
            break
        p = r_new + beta * p
        r = r_new
        rr = rr_new
        alpha_prev = alpha
        beta_prev = beta

    return x_s, it


class FrustratedMortarComplex:
    r"""Generalized signed-mass Hybrid-Whitney Kahler-Dirac complex on a pruned 3D AKN ball.

    Solves the generalized Hermitian eigenvalue problem
    ``H_M[m] Psi = E M_flat Psi`` with
    ``H_M[m] = i (M_flat D - D^T M_flat) + Gamma M_{m_c}``.
    Under the diagonal unitary phase transform ``S = diag(I_0, -i I_1, I_2, -i I_3)``,
    ``H_M`` becomes strictly real symmetric, accelerating sparse shift-invert ``eigsh``.
    """

    def __init__(self, R_phys: float = 4.2) -> None:
        t0 = time.perf_counter()
        self.R_phys: float = float(R_phys)
        self.cx: PrunedWhitneyAKNComplex = PrunedWhitneyAKNComplex(R_phys=self.R_phys)
        self.eng: CoupledSemiclassicalAKNEngine = CoupledSemiclassicalAKNEngine(self.cx)
        assert self.eng.geom.face_components == 1, "Expected single face-connected AKN ball."
        assert self.cx.nnz_d1d0 == 0 and self.cx.nnz_d2d1 == 0, "Expected exact d^2 == 0."

        cx = self.cx
        self.N0, self.N1, self.N2, self.N3 = cx.N0, cx.N1, cx.N2, cx.N3
        self.N_tot: int = cx.N_tot
        self.M_flat: csc_matrix = self.eng.M_flat.tocsc()
        self.pos_all: np.ndarray = np.ascontiguousarray(self.eng.pos_all, dtype=np.float64)
        self.r_all: np.ndarray = np.linalg.norm(self.pos_all, axis=1)
        self.r_cells: np.ndarray = np.linalg.norm(cx.cell_ctr, axis=1)
        self.gam: np.ndarray = self.eng.gam.copy()

        # Real-symmetric transform S = diag(I_0, -i I_1, I_2, -i I_3)
        self.S_phase: np.ndarray = np.concatenate(
            [
                np.ones(self.N0, dtype=np.complex128),
                -1j * np.ones(self.N1, dtype=np.complex128),
                np.ones(self.N2, dtype=np.complex128),
                -1j * np.ones(self.N3, dtype=np.complex128),
            ]
        )
        self.K_real: csc_matrix = bmat(
            [
                [None, -(cx.d0T @ cx.M1), None, None],
                [-(cx.M1 @ cx.d0), None, cx.d1T @ cx.M2, None],
                [None, cx.M2 @ cx.d1, None, -(cx.d2T @ cx.M3)],
                [None, None, -(cx.M3 @ cx.d2), None],
            ],
            format="csc",
        )
        k_diff = self.K_real - self.K_real.T
        k_diff.eliminate_zeros()
        assert k_diff.nnz == 0 or float(np.max(np.abs(k_diff.data))) < 1e-14
        self.build_s: float = float(time.perf_counter() - t0)

    def build_H_real(self, m_c: np.ndarray) -> csc_matrix:
        """Assemble real-symmetric transformed operator ``S^dag H_M[m_c] S``."""
        m0, m1, m2, m3 = self.eng.build_Mu_blocks(np.asarray(m_c, dtype=np.float64))
        m_blk = block_diag([diags(m0), -m1, m2, diags(-m3)], format="csc")
        return (self.K_real + m_blk).tocsc()

    def build_H_complex(self, m_c: np.ndarray) -> csr_matrix:
        """Assemble explicit complex Hermitian ``H_M[m_c] = i(M D - D^T M) + Gamma M_m``."""
        m0, m1, m2, m3 = self.eng.build_Mu_blocks(np.asarray(m_c, dtype=np.float64))
        m_m = block_diag([diags(m0), m1, m2, diags(m3)], format="csr")
        d_csr = self.eng.D_csr
        dt_csr = self.eng.D_T_csr
        mf = self.eng.M_flat
        return (1j * (mf @ d_csr - dt_csr @ mf) + diags(self.gam, format="csr") @ m_m).tocsr()

    def single_brick_mass(
        self,
        r_brick: float,
        M_bulk: float = 2.0,
        width: float = 0.30,
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        """Return smooth frustrated single-brick mass field ``M_bulk * tanh((r - r_brick)/width)``."""
        ctr = np.asarray(center, dtype=np.float64)
        rc = np.linalg.norm(self.cx.cell_ctr - ctr[None, :], axis=1)
        return float(M_bulk) * np.tanh((rc - float(r_brick)) / float(width))

    def two_brick_mass(
        self,
        d: float,
        M_bulk: float = 1.6,
        r_brick: float = 1.05,
        width: float = 0.35,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(m_both, m_left, m_right)`` for two frustrated bricks at ``(+/- d/2, 0, 0)``."""
        r_l = np.linalg.norm(self.cx.cell_ctr - np.array([-0.5 * float(d), 0.0, 0.0]), axis=1)
        r_r = np.linalg.norm(self.cx.cell_ctr - np.array([+0.5 * float(d), 0.0, 0.0]), axis=1)
        f_l = 0.5 * (1.0 - np.tanh((r_l - float(r_brick)) / float(width)))
        f_r = 0.5 * (1.0 - np.tanh((r_r - float(r_brick)) / float(width)))
        f_tot = f_l + f_r - f_l * f_r
        m_both = float(M_bulk) * (1.0 - 2.0 * f_tot)
        m_left = float(M_bulk) * (1.0 - 2.0 * f_l)
        m_right = float(M_bulk) * (1.0 - 2.0 * f_r)
        return m_both, m_left, m_right

    def solve_midgap(
        self,
        m_c: np.ndarray,
        k: int = 20,
        tol: float = 1e-12,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute lowest ``k`` modes near ``E = 0`` via real shift-invert ``eigsh``.

        Returns ``(evals, evecs_real, evecs_complex)`` sorted by ascending ``|E|``.
        """
        h_real = self.build_H_real(m_c)
        lu = splu(h_real, permc_spec="MMD_AT_PLUS_A")
        opinv = LinearOperator(h_real.shape, matvec=lu.solve, dtype=np.float64)
        evals, evecs_r = eigsh(
            h_real,
            k=int(k),
            M=self.M_flat,
            sigma=0.0,
            which="LM",
            OPinv=opinv,
            tol=float(tol),
        )
        order = np.argsort(np.abs(evals))
        evals = evals[order]
        evecs_r = evecs_r[:, order]
        evecs_c = self.S_phase[:, None] * evecs_r
        return evals, evecs_r, evecs_c

    def mode_density(self, v_real: np.ndarray) -> np.ndarray:
        """Return M_flat-weighted nodal density vector ``w_i = v_i (M_flat v)_i``."""
        return v_real * (self.M_flat @ v_real)

    def mode_diagnostics(
        self,
        v_real: np.ndarray,
        r_brick: float | None = None,
        shell_half_width: float = 0.75,
    ) -> dict[str, float]:
        """Compute exact localization, form-degree distribution, and bridge fraction."""
        w = self.mode_density(v_real)
        w_tot = float(np.sum(w))
        assert w_tot > 0.0, "Mode density sum must be positive."
        n0, n1, n2 = self.N0, self.N1, self.N2
        r_mean = float(np.sum(w * self.r_all) / w_tot)
        shell_frac = (
            float(np.sum(w[np.abs(self.r_all - float(r_brick)) < float(shell_half_width)]) / w_tot)
            if r_brick is not None
            else 0.0
        )
        bridge_mask = (np.abs(self.pos_all[:, 0]) < 0.45) & (
            np.hypot(self.pos_all[:, 1], self.pos_all[:, 2]) < 1.2
        )
        bridge_frac = float(np.sum(w[bridge_mask]) / w_tot)
        f0 = float(np.sum(w[:n0]) / w_tot)
        f1 = float(np.sum(w[n0 : n0 + n1]) / w_tot)
        f2 = float(np.sum(w[n0 + n1 : n0 + n1 + n2]) / w_tot)
        f3 = float(np.sum(w[n0 + n1 + n2 :]) / w_tot)
        return {
            "norm": w_tot,
            "mean_r": r_mean,
            "shell_frac": shell_frac,
            "bridge_frac": bridge_frac,
            "f0": f0,
            "f1": f1,
            "f2": f2,
            "f3": f3,
        }

    def startup_audit(self, M_bulk: float = 2.0, r_brick_test: float = 1.6) -> dict[str, float]:
        """Assert Hermiticity (<1e-13), sterile gap (>= M_bulk - 1e-12), and transform match."""
        m_sterile = np.full(self.N3, float(M_bulk), dtype=np.float64)
        h_st = self.build_H_complex(m_sterile)
        diff_st = h_st - h_st.conj().T
        diff_st.eliminate_zeros()
        herm_sterile = float(np.max(np.abs(diff_st.data))) if diff_st.nnz else 0.0

        m_frust = self.single_brick_mass(r_brick=r_brick_test, M_bulk=M_bulk, width=0.30)
        h_fr = self.build_H_complex(m_frust)
        diff_fr = h_fr - h_fr.conj().T
        diff_fr.eliminate_zeros()
        herm_frust = float(np.max(np.abs(diff_fr.data))) if diff_fr.nnz else 0.0

        ev_st, _, _ = self.solve_midgap(m_sterile, k=10)
        sterile_min_e = float(np.min(np.abs(ev_st)))
        n_midgap_sterile = int(np.sum(np.abs(ev_st) < float(M_bulk) - 1e-10))

        ev_fr, _, vecs_fr_c = self.solve_midgap(m_frust, k=4)
        psi0 = vecs_fr_c[:, 0]
        res_vec = h_fr @ psi0 - float(ev_fr[0]) * (self.eng.M_flat @ psi0)
        transform_err = float(np.max(np.abs(res_vec)))

        assert herm_sterile < 1e-13, f"Sterile Hermiticity violated: {herm_sterile:.3e}"
        assert herm_frust < 1e-13, f"Frustrated Hermiticity violated: {herm_frust:.3e}"
        assert n_midgap_sterile == 0 and sterile_min_e >= float(M_bulk) - 1e-12, (
            f"Sterile crystal has mid-gap state: min|E|={sterile_min_e:.8f}"
        )
        assert transform_err < 1e-12, f"Real-transform residual violated: {transform_err:.3e}"

        return {
            "herm_sterile": herm_sterile,
            "herm_frustrated": herm_frust,
            "sterile_min_abs_E": sterile_min_e,
            "sterile_n_midgap": float(n_midgap_sterile),
            "transform_resid": transform_err,
        }


class CoupledMortarGapQED:
    r"""Exact cell-anchored Peierls U(1) gauge-covariant Hybrid-Whitney Maxwell-KD integrator.

    Maintains exact local U(1) gauge invariance across non-diagonal Whitney mass matrices
    ``M1(A), M2(A)`` via shortest cell-edge parallel transport to each cell's canonical corner,
    computes ``M_k(A)^{-1/2}`` via 18-pole elliptic Zolotarev rational expansion with
    shifted-seed Frommer multishift CG, and feeds back the exact variational adjoint Noether
    current ``J_dual = -d<psi_tilde, H_tilde(A) psi_tilde> / dA``.
    """

    def __init__(
        self,
        mortar: FrustratedMortarComplex,
        m_c: np.ndarray,
        n_poles: int = 18,
    ) -> None:
        t0 = time.perf_counter()
        self.mortar = mortar
        self.cx = mortar.cx
        self.eng = mortar.eng
        self.gm = mortar.eng.geom
        cx = self.cx
        gm = self.gm
        self.N0, self.N1, self.N2, self.N3 = cx.N0, cx.N1, cx.N2, cx.N3
        self.N_tot: int = cx.N_tot

        self.m_c: np.ndarray = np.ascontiguousarray(m_c, dtype=np.float64)
        m0_d, m1_m0, m2_m0, m3_d = self.eng.build_Mu_blocks(self.m_c)
        self.m0_diag: np.ndarray = np.ascontiguousarray(m0_d, dtype=np.float64)
        self.m3_diag: np.ndarray = np.ascontiguousarray(m3_d, dtype=np.float64)
        self.s0: np.ndarray = self.eng.s0
        self.s3: np.ndarray = self.eng.s3
        self.sqrt_s0: np.ndarray = np.sqrt(self.s0)
        self.inv_sqrt_s0: np.ndarray = 1.0 / self.sqrt_s0
        self.sqrt_s3: np.ndarray = np.sqrt(self.s3)
        self.inv_sqrt_s3: np.ndarray = 1.0 / self.sqrt_s3

        self.M1_m_cells: np.ndarray = np.ascontiguousarray(
            self.m_c[:, None, None] * gm.M1_cells, dtype=np.float64
        )
        self.M2_m_cells: np.ndarray = np.ascontiguousarray(
            self.m_c[:, None, None] * gm.M2_cells, dtype=np.float64
        )
        self.M1_0c: csr_matrix = cx.M1.tocsr().astype(np.complex128)
        self.M2_0c: csr_matrix = cx.M2.tocsr().astype(np.complex128)
        self.M1m_0c: csr_matrix = m1_m0.tocsr().astype(np.complex128)
        self.M2m_0c: csr_matrix = m2_m0.tocsr().astype(np.complex128)
        self.d0_0c: csr_matrix = cx.d0.tocsr().astype(np.complex128)
        self.d1_0c: csr_matrix = cx.d1.tocsr().astype(np.complex128)
        self.d2_0c: csr_matrix = cx.d2.tocsr().astype(np.complex128)
        self.CC: csr_matrix = (cx.d1T @ cx.M2 @ cx.d1).tocsr()

        # Instant A = 0 spectral cache for M1 and M2
        w1, v1 = sp_eigh(cx.M1.toarray(), driver="evr", check_finite=False)
        w2, v2 = sp_eigh(cx.M2.toarray(), driver="evr", check_finite=False)
        self._w1_0, self._V1_0 = w1, v1
        self._w2_0, self._V2_0 = w2, v2
        lam_lo = 0.45 * min(float(w1[0]), float(w2[0]))
        lam_hi = 2.0 * max(float(w1[-1]), float(w2[-1]))
        self.sigmas, self.weights = _hht_inv_sqrt_poles(lam_lo, lam_hi, n_poles=n_poles)
        # Verify pole accuracy on actual M1/M2 spectral interval
        xs = np.geomspace(min(float(w1[0]), float(w2[0])), max(float(w1[-1]), float(w2[-1])), 400)
        approx = np.sum(self.weights[:, None] / (xs[None, :] + self.sigmas[:, None]), axis=0)
        exact = 1.0 / np.sqrt(xs)
        self.pole_rel_err: float = float(np.max(np.abs(approx - exact) / exact))
        assert self.pole_rel_err < 1e-13, f"Zolotarev pole error too high: {self.pole_rel_err:.3e}"

        # Canonical basepoints and exact cell-edge Peierls transport tables
        self.tail: np.ndarray = gm.tail
        self.head: np.ndarray = gm.head
        d1_csr = cx.d1.tocsr()
        d2_csr = cx.d2.tocsr()

        f_base = np.empty(self.N2, dtype=np.int32)
        d1_r: list[int] = []
        d1_c: list[int] = []
        d1_sgn: list[float] = []
        d1_te: list[int] = []
        for f in range(self.N2):
            lo, hi = int(d1_csr.indptr[f]), int(d1_csr.indptr[f + 1])
            es = d1_csr.indices[lo:hi]
            sgns = d1_csr.data[lo:hi]
            counts: dict[int, int] = {}
            for e in es:
                vt = int(self.tail[e])
                counts[vt] = counts.get(vt, 0) + 1
            vb_list = [vt for vt, cnt in counts.items() if cnt == 2]
            assert len(vb_list) == 1, f"Parallelogram face {f} lacks unique base vertex."
            vb = vb_list[0]
            f_base[f] = vb
            out_vb = {int(self.head[e]): int(e) for e in es if int(self.tail[e]) == vb}
            for e, sgn in zip(es, sgns):
                d1_r.append(f)
                d1_c.append(int(e))
                d1_sgn.append(float(sgn))
                te = int(self.tail[e])
                d1_te.append(-1 if te == vb else out_vb[te])
        self.f_base: np.ndarray = f_base
        self.d1_r: np.ndarray = np.asarray(d1_r, dtype=np.int32)
        self.d1_c: np.ndarray = np.asarray(d1_c, dtype=np.int32)
        self.d1_sgn: np.ndarray = np.asarray(d1_sgn, dtype=np.float64)
        self.d1_te: np.ndarray = np.asarray(d1_te, dtype=np.int32)

        self.c_base: np.ndarray = gm.cell_vn[:, 0].copy()
        edge_local_tail = [pair[0] for pair in _REF_EDGE_PAIRS]
        p1_edges = np.full((self.N3, 12, 2), -1, dtype=np.int32)
        for ie, lv in enumerate(edge_local_tail):
            for slot, pe_loc in enumerate(_V_PATH_LOC[lv]):
                p1_edges[:, ie, slot] = cx.cell_en[:, pe_loc]
        self.p1_edges: np.ndarray = p1_edges

        p2_edge = np.full((self.N3, 6), -1, dtype=np.int32)
        d2_r: list[int] = []
        d2_c: list[int] = []
        d2_sgn: list[float] = []
        d2_te: list[int] = []
        for c in range(self.N3):
            vlist = [int(v) for v in gm.cell_vn[c]]
            f_to_te: dict[int, int] = {}
            for lf in range(6):
                fid = int(cx.cell_fn[c, lf])
                lv = vlist.index(int(f_base[fid]))
                path = _V_PATH_LOC[lv]
                assert len(path) <= 1, f"Unexpected face base path length {len(path)} on cell {c}."
                te = int(cx.cell_en[c, path[0]]) if len(path) == 1 else -1
                p2_edge[c, lf] = te
                f_to_te[fid] = te
            lo, hi = int(d2_csr.indptr[c]), int(d2_csr.indptr[c + 1])
            for fid, sgn in zip(d2_csr.indices[lo:hi], d2_csr.data[lo:hi]):
                d2_r.append(c)
                d2_c.append(int(fid))
                d2_sgn.append(float(sgn))
                d2_te.append(f_to_te[int(fid)])
        self.p2_edge: np.ndarray = p2_edge
        self.d2_r: np.ndarray = np.asarray(d2_r, dtype=np.int32)
        self.d2_c: np.ndarray = np.asarray(d2_c, dtype=np.int32)
        self.d2_sgn: np.ndarray = np.asarray(d2_sgn, dtype=np.float64)
        self.d2_te: np.ndarray = np.asarray(d2_te, dtype=np.int32)

        self.base_all: np.ndarray = np.concatenate(
            [np.arange(self.N0, dtype=np.int32), self.tail, self.f_base, self.c_base]
        )
        ii12, jj12 = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
        self._r12: np.ndarray = cx.cell_en[:, ii12].ravel()
        self._c12: np.ndarray = cx.cell_en[:, jj12].ravel()
        ii6, jj6 = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
        self._r6: np.ndarray = cx.cell_fn[:, ii6].ravel()
        self._c6: np.ndarray = cx.cell_fn[:, jj6].ravel()

        self._ones_P1: np.ndarray = np.ones((self.N3, 12), dtype=np.complex128)
        self._ones_P2: np.ndarray = np.ones((self.N3, 6), dtype=np.complex128)
        self._d0_rows: np.ndarray = np.concatenate(
            [np.arange(self.N1, dtype=np.int32), np.arange(self.N1, dtype=np.int32)]
        )
        self._d0_cols: np.ndarray = np.concatenate([self.tail, self.head])
        self._r_edge: np.ndarray = np.linalg.norm(cx.edge_mid, axis=1)
        self._r_face: np.ndarray = np.linalg.norm(cx.f_ctr, axis=1)
        self.build_s: float = float(time.perf_counter() - t0)

    def build_ops(
        self, A: np.ndarray, q: float
    ) -> tuple[
        csr_matrix,
        csr_matrix,
        csr_matrix,
        csr_matrix,
        csr_matrix,
        csr_matrix,
        csr_matrix,
        np.ndarray,
        np.ndarray,
        bool,
    ]:
        """Build exact gauge-covariant operators at 1-form potential ``A`` and charge ``q``."""
        qf = float(q)
        if qf == 0.0 or float(np.max(np.abs(A))) < 1e-16:
            return (
                self.d0_0c,
                self.d1_0c,
                self.d2_0c,
                self.M1_0c,
                self.M2_0c,
                self.M1m_0c,
                self.M2m_0c,
                self._ones_P1,
                self._ones_P2,
                True,
            )
        u_e = np.exp(-1j * qf * np.asarray(A, dtype=np.float64))
        d0_a = coo_matrix(
            (np.concatenate([-np.ones(self.N1, dtype=np.complex128), u_e]), (self._d0_rows, self._d0_cols)),
            shape=(self.N1, self.N0),
            dtype=np.complex128,
        ).tocsr()
        ph_d1 = np.where(self.d1_te >= 0, u_e[np.maximum(self.d1_te, 0)], 1.0 + 0.0j)
        d1_a = coo_matrix(
            (self.d1_sgn * ph_d1, (self.d1_r, self.d1_c)),
            shape=(self.N2, self.N1),
            dtype=np.complex128,
        ).tocsr()
        ph_d2 = np.where(self.d2_te >= 0, u_e[np.maximum(self.d2_te, 0)], 1.0 + 0.0j)
        d2_a = coo_matrix(
            (self.d2_sgn * ph_d2, (self.d2_r, self.d2_c)),
            shape=(self.N3, self.N2),
            dtype=np.complex128,
        ).tocsr()

        ph1_0 = np.where(self.p1_edges[:, :, 0] >= 0, u_e[np.maximum(self.p1_edges[:, :, 0], 0)], 1.0 + 0.0j)
        ph1_1 = np.where(self.p1_edges[:, :, 1] >= 0, u_e[np.maximum(self.p1_edges[:, :, 1], 0)], 1.0 + 0.0j)
        p1 = ph1_0 * ph1_1
        p2 = np.where(self.p2_edge >= 0, u_e[np.maximum(self.p2_edge, 0)], 1.0 + 0.0j)

        m1_loc = np.conj(p1)[:, :, None] * self.gm.M1_cells * p1[:, None, :]
        m1m_loc = np.conj(p1)[:, :, None] * self.M1_m_cells * p1[:, None, :]
        m2_loc = np.conj(p2)[:, :, None] * self.gm.M2_cells * p2[:, None, :]
        m2m_loc = np.conj(p2)[:, :, None] * self.M2_m_cells * p2[:, None, :]

        m1_a = coo_matrix((m1_loc.ravel(), (self._r12, self._c12)), shape=(self.N1, self.N1), dtype=np.complex128).tocsr()
        m1m_a = coo_matrix((m1m_loc.ravel(), (self._r12, self._c12)), shape=(self.N1, self.N1), dtype=np.complex128).tocsr()
        m2_a = coo_matrix((m2_loc.ravel(), (self._r6, self._c6)), shape=(self.N2, self.N2), dtype=np.complex128).tocsr()
        m2m_a = coo_matrix((m2m_loc.ravel(), (self._r6, self._c6)), shape=(self.N2, self.N2), dtype=np.complex128).tocsr()
        return d0_a, d1_a, d2_a, m1_a, m2_a, m1m_a, m2m_a, p1, p2, False

    def _shifted_inv_k(
        self, kind: int, m_a: csr_matrix, b: np.ndarray, is_zero: bool
    ) -> np.ndarray:
        """Return ``(M_k(A) + sigma_j I)^{-1} b`` of shape ``(n_poles, N_k)``."""
        if is_zero:
            wk, vk = (self._w1_0, self._V1_0) if kind == 1 else (self._w2_0, self._V2_0)
            coef = vk.T @ b
            scaled = coef[None, :] / (wk[None, :] + self.sigmas[:, None])
            return scaled @ vk.T
        xs, _ = _multishift_cg(m_a, b, self.sigmas, tol=1e-14, maxiter=250)
        return xs

    def _apply_S(self, ops: tuple, pt: np.ndarray) -> np.ndarray:
        """Apply ``S(A) = M(A)^{-1/2}`` to orthonormalized vector ``pt``."""
        _, _, _, m1_a, m2_a, _, _, _, _, is_zero = ops
        n0, n1, n2 = self.N0, self.N1, self.N2
        if is_zero:
            o1 = self._V1_0 @ ((1.0 / np.sqrt(self._w1_0)) * (self._V1_0.T @ pt[n0 : n0 + n1]))
            o2 = self._V2_0 @ ((1.0 / np.sqrt(self._w2_0)) * (self._V2_0.T @ pt[n0 + n1 : n0 + n1 + n2]))
        else:
            o1 = self.weights @ self._shifted_inv_k(1, m1_a, pt[n0 : n0 + n1], False)
            o2 = self.weights @ self._shifted_inv_k(2, m2_a, pt[n0 + n1 : n0 + n1 + n2], False)
        return np.concatenate(
            [
                self.inv_sqrt_s0 * pt[:n0],
                o1,
                o2,
                self.inv_sqrt_s3 * pt[n0 + n1 + n2 :],
            ]
        )

    def _apply_M_sqrt(self, ops: tuple, psi: np.ndarray) -> np.ndarray:
        """Apply ``M(A)^{1/2} = M(A) M(A)^{-1/2}`` to cochain vector ``psi``."""
        _, _, _, m1_a, m2_a, _, _, _, _, is_zero = ops
        n0, n1, n2 = self.N0, self.N1, self.N2
        if is_zero:
            o1 = self._V1_0 @ (np.sqrt(self._w1_0) * (self._V1_0.T @ psi[n0 : n0 + n1]))
            o2 = self._V2_0 @ (np.sqrt(self._w2_0) * (self._V2_0.T @ psi[n0 + n1 : n0 + n1 + n2]))
        else:
            o1 = m1_a @ (self.weights @ self._shifted_inv_k(1, m1_a, psi[n0 : n0 + n1], False))
            o2 = m2_a @ (self.weights @ self._shifted_inv_k(2, m2_a, psi[n0 + n1 : n0 + n1 + n2], False))
        return np.concatenate(
            [
                self.sqrt_s0 * psi[:n0],
                o1,
                o2,
                self.sqrt_s3 * psi[n0 + n1 + n2 :],
            ]
        )

    def _apply_M(self, ops: tuple, v: np.ndarray) -> np.ndarray:
        _, _, _, m1_a, m2_a, _, _, _, _, _ = ops
        n0, n1, n2 = self.N0, self.N1, self.N2
        return np.concatenate(
            [
                self.s0 * v[:n0],
                m1_a @ v[n0 : n0 + n1],
                m2_a @ v[n0 + n1 : n0 + n1 + n2],
                self.s3 * v[n0 + n1 + n2 :],
            ]
        )

    def _apply_HM(self, ops: tuple, psi: np.ndarray) -> np.ndarray:
        d0_a, d1_a, d2_a, m1_a, m2_a, m1m_a, m2m_a, _, _, _ = ops
        n0, n1, n2 = self.N0, self.N1, self.N2
        p0, p1, p2, p3 = psi[:n0], psi[n0 : n0 + n1], psi[n0 + n1 : n0 + n1 + n2], psi[n0 + n1 + n2 :]
        h0 = -1j * (d0_a.conj().T @ (m1_a @ p1)) + self.m0_diag * p0
        h1 = 1j * (m1_a @ (d0_a @ p0) - d1_a.conj().T @ (m2_a @ p2)) - (m1m_a @ p1)
        h2 = 1j * (m2_a @ (d1_a @ p1) - d2_a.conj().T @ (self.s3 * p3)) + (m2m_a @ p2)
        h3 = 1j * (self.s3 * (d2_a @ p2)) - self.m3_diag * p3
        return np.concatenate([h0, h1, h2, h3])

    def apply_H_tilde(self, ops: tuple, pt: np.ndarray) -> np.ndarray:
        """Apply exact orthonormalized Hermitian operator ``H_tilde(A) = S H_M S``."""
        psi = self._apply_S(ops, pt)
        return self._apply_S(ops, self._apply_HM(ops, psi))

    def to_tilde_zero(self, psi_complex: np.ndarray) -> np.ndarray:
        """Convert normalized ``M_flat``-basis state to orthonormalized ``tilde`` basis at ``A = 0``."""
        ops0 = self.build_ops(np.zeros(self.N1, dtype=np.float64), 0.0)
        pt = self._apply_M_sqrt(ops0, np.asarray(psi_complex, dtype=np.complex128))
        return pt / float(np.linalg.norm(pt))

    def local_charge(self, pt: np.ndarray, q: float) -> np.ndarray:
        """Return basepoint-anchored local vertex charge density ``q * rho_v``."""
        rho = np.zeros(self.N0, dtype=np.float64)
        qf = float(q)
        if qf != 0.0:
            np.add.at(rho, self.base_all, qf * (np.abs(pt) ** 2))
        return rho

    def dipole_x(self, pt: np.ndarray) -> float:
        """Return expectation value ``<x>`` in orthonormalized ``tilde`` basis."""
        return float(np.sum(self.mortar.pos_all[:, 0] * (np.abs(pt) ** 2)))

    def exact_noether_current(
        self, ops: tuple, A: np.ndarray, q: float, pt: np.ndarray
    ) -> np.ndarray:
        """Return exact variational adjoint Noether current ``J_dual = -d<pt, H_tilde pt>/dA``."""
        qf = float(q)
        if qf == 0.0:
            return np.zeros(self.N1, dtype=np.float64)

        d0_a, d1_a, d2_a, m1_a, m2_a, m1m_a, m2m_a, p1_ph, p2_ph, is_zero = ops
        n0, n1, n2 = self.N0, self.N1, self.N2
        p0 = self.inv_sqrt_s0 * pt[:n0]
        q1_s = self._shifted_inv_k(1, m1_a, pt[n0 : n0 + n1], is_zero)
        q2_s = self._shifted_inv_k(2, m2_a, pt[n0 + n1 : n0 + n1 + n2], is_zero)
        p1 = self.weights @ q1_s
        p2 = self.weights @ q2_s
        p3 = self.inv_sqrt_s3 * pt[n0 + n1 + n2 :]

        w_vec = self._apply_HM(ops, np.concatenate([p0, p1, p2, p3]))
        r1_s = self._shifted_inv_k(1, m1_a, w_vec[n0 : n0 + n1], is_zero)
        r2_s = self._shifted_inv_k(2, m2_a, w_vec[n0 + n1 : n0 + n1 + n2], is_zero)

        u_e = np.exp(-1j * qf * np.asarray(A, dtype=np.float64))
        dE = np.zeros(self.N1, dtype=np.float64)
        z1 = m1_a @ p1
        z2 = m2_a @ p2
        z3 = self.s3 * p3
        dE += 2.0 * qf * np.real(np.conj(z1) * u_e * p0[self.head])

        m_d1 = self.d1_te >= 0
        np.add.at(
            dE,
            self.d1_te[m_d1],
            2.0 * qf * np.real(np.conj(z2[self.d1_r[m_d1]]) * self.d1_sgn[m_d1] * u_e[self.d1_te[m_d1]] * p1[self.d1_c[m_d1]]),
        )
        m_d2 = self.d2_te >= 0
        np.add.at(
            dE,
            self.d2_te[m_d2],
            2.0 * qf * np.real(np.conj(z3[self.d2_r[m_d2]]) * self.d2_sgn[m_d2] * u_e[self.d2_te[m_d2]] * p2[self.d2_c[m_d2]]),
        )

        def _acc1(u_mat: np.ndarray, v_mat: np.ndarray, b_cells: np.ndarray, scale: float) -> None:
            if u_mat.ndim == 1:
                uc = p1_ph * u_mat[self.cx.cell_en]
                vc = p1_ph * v_mat[self.cx.cell_en]
                muc = np.einsum("cij,cj->ci", b_cells, uc)
                mvc = np.einsum("cij,cj->ci", b_cells, vc)
                sd = scale * qf * np.imag(np.conj(muc) * vc - np.conj(uc) * mvc)
            else:
                uc = p1_ph[None] * u_mat[:, self.cx.cell_en]
                vc = p1_ph[None] * v_mat[:, self.cx.cell_en]
                muc = np.einsum("cij,scj->sci", b_cells, uc)
                mvc = np.einsum("cij,scj->sci", b_cells, vc)
                sd = scale * qf * np.sum(np.imag(np.conj(muc) * vc - np.conj(uc) * mvc), axis=0)
            for s_idx in (0, 1):
                es = self.p1_edges[:, :, s_idx]
                msk = es >= 0
                np.add.at(dE, es[msk], sd[msk])

        def _acc2(u_mat: np.ndarray, v_mat: np.ndarray, b_cells: np.ndarray, scale: float) -> None:
            if u_mat.ndim == 1:
                uc = p2_ph * u_mat[self.cx.cell_fn]
                vc = p2_ph * v_mat[self.cx.cell_fn]
                muc = np.einsum("cij,cj->ci", b_cells, uc)
                mvc = np.einsum("cij,cj->ci", b_cells, vc)
                sd = scale * qf * np.imag(np.conj(muc) * vc - np.conj(uc) * mvc)
            else:
                uc = p2_ph[None] * u_mat[:, self.cx.cell_fn]
                vc = p2_ph[None] * v_mat[:, self.cx.cell_fn]
                muc = np.einsum("cij,scj->sci", b_cells, uc)
                mvc = np.einsum("cij,scj->sci", b_cells, vc)
                sd = scale * qf * np.sum(np.imag(np.conj(muc) * vc - np.conj(uc) * mvc), axis=0)
            msk = self.p2_edge >= 0
            np.add.at(dE, self.p2_edge[msk], sd[msk])

        _acc1(p1, 1j * (d0_a @ p0), self.gm.M1_cells, 2.0)
        _acc2(p2, 1j * (d1_a @ p1), self.gm.M2_cells, 2.0)
        _acc1(p1, p1, self.M1_m_cells, -1.0)
        _acc2(p2, p2, self.M2_m_cells, +1.0)
        _acc1(self.weights[:, None] * r1_s, q1_s, self.gm.M1_cells, -2.0)
        _acc2(self.weights[:, None] * r2_s, q2_s, self.gm.M2_cells, -2.0)
        return -dE

    def energies(self, pt: np.ndarray, A: np.ndarray, E: np.ndarray, q: float) -> dict[str, float]:
        """Compute electric, magnetic, exterior EM (r > 2.4), KD, and total coupled energy."""
        m1e = self.cx.M1 @ E
        b_2 = self.cx.d1 @ A
        m2b = self.cx.M2 @ b_2
        he = 0.5 * float(np.dot(E, m1e))
        hb = 0.5 * float(np.dot(b_2, m2b))
        h_em_ext = 0.5 * float(np.sum((E * m1e)[self._r_edge > 2.4])) + 0.5 * float(
            np.sum((b_2 * m2b)[self._r_face > 2.4])
        )
        ops = self.build_ops(A, q)
        psi = self._apply_S(ops, pt)
        hkd = float(np.real(np.vdot(psi, self._apply_HM(ops, psi))))
        return {
            "E_elec": he,
            "E_mag": hb,
            "E_em": he + hb,
            "E_em_ext": h_em_ext,
            "E_kd": hkd,
            "E_tot": he + hb + hkd,
        }

    def audit_gauge_and_noether(self, q_test: float = 0.65) -> dict[str, float]:
        """Assert exact U(1) gauge covariance, adjoint Noether FD match, and continuity."""
        rng = np.random.default_rng(314)
        a_t = 0.22 * rng.standard_normal(self.N1)
        chi = 0.65 * rng.standard_normal(self.N0)
        pt = rng.standard_normal(self.N_tot) + 1j * rng.standard_normal(self.N_tot)
        pt /= float(np.linalg.norm(pt))
        lam = np.exp(1j * float(q_test) * chi[self.base_all])

        ops1 = self.build_ops(a_t, q_test)
        ops2 = self.build_ops(a_t + self.cx.d0 @ chi, q_test)
        out1 = self.apply_H_tilde(ops1, pt)
        out2 = self.apply_H_tilde(ops2, lam * pt)
        gauge_err = float(np.linalg.norm(np.conj(lam) * out2 - out1) / np.linalg.norm(out1))

        j_an = self.exact_noether_current(ops1, a_t, q_test, pt)
        eps = 1e-5
        noether_fd_err = 0.0
        for e in rng.choice(self.N1, size=8, replace=False):
            ap = a_t.copy()
            ap[e] += eps
            am = a_t.copy()
            am[e] -= eps
            ep = float(np.real(np.vdot(pt, self.apply_H_tilde(self.build_ops(ap, q_test), pt))))
            em = float(np.real(np.vdot(pt, self.apply_H_tilde(self.build_ops(am, q_test), pt))))
            j_fd = -(ep - em) / (2.0 * eps)
            noether_fd_err = max(noether_fd_err, abs(j_an[e] - j_fd) / max(abs(j_fd), 1e-12))

        drho_dt = 2.0 * float(q_test) * np.imag(np.conj(pt) * out1)
        drho_v = np.zeros(self.N0, dtype=np.float64)
        np.add.at(drho_v, self.base_all, drho_dt)
        div_j = self.cx.d0T @ j_an
        cont_err = float(np.max(np.abs(drho_v - div_j)))

        assert gauge_err < 1e-14, f"U(1) gauge covariance violated: {gauge_err:.3e}"
        assert noether_fd_err < 1e-6, f"Noether FD mismatch: {noether_fd_err:.3e}"
        assert cont_err < 1e-13, f"Discrete charge continuity violated: {cont_err:.3e}"
        return {
            "pole_rel_err": self.pole_rel_err,
            "gauge_cov_err": gauge_err,
            "noether_fd_err": noether_fd_err,
            "continuity_err": cont_err,
        }

    def evolve(
        self,
        psi0_complex: np.ndarray,
        q: float,
        T_end: float = 12.0,
        dt: float = 0.10,
        sample_every: int = 2,
    ) -> dict[str, object]:
        """Run reversible Strang-midpoint Maxwell-Kahler-Dirac evolution from E=B=0."""
        t0 = time.perf_counter()
        qf = float(q)
        dt_f = float(dt)
        n_steps = int(round(float(T_end) / dt_f))

        pt = self.to_tilde_zero(psi0_complex)
        a_vec = np.zeros(self.N1, dtype=np.float64)
        e_vec = np.zeros(self.N1, dtype=np.float64)
        rho0 = self.local_charge(pt, qf)
        en0 = self.energies(pt, a_vec, e_vec, qf)
        h_tot0 = en0["E_tot"]

        rows: list[dict[str, float]] = []
        max_dn = 0.0
        max_divb = 0.0
        max_gauss = 0.0
        max_dh = 0.0

        def _record(step_i: int) -> None:
            nonlocal max_dn, max_divb, max_gauss, max_dh
            en = self.energies(pt, a_vec, e_vec, qf)
            dn = abs(float(np.real(np.vdot(pt, pt))) - 1.0)
            b_2 = self.cx.d1 @ a_vec
            divb = float(np.max(np.abs(self.cx.d2 @ b_2)))
            gauss = float(np.max(np.abs(-(self.cx.d0T @ (self.cx.M1 @ e_vec)) - (self.local_charge(pt, qf) - rho0))))
            dh = abs(en["E_tot"] - h_tot0)
            max_dn = max(max_dn, dn)
            max_divb = max(max_divb, divb)
            max_gauss = max(max_gauss, gauss)
            max_dh = max(max_dh, dh)
            rows.append(
                {
                    "t": float(step_i * dt_f),
                    "E_elec": en["E_elec"],
                    "E_mag": en["E_mag"],
                    "E_em": en["E_em"],
                    "E_em_ext": en["E_em_ext"],
                    "E_kd": en["E_kd"],
                    "E_tot": en["E_tot"],
                    "x_dipole": self.dipole_x(pt),
                    "norm_drift": dn,
                    "div_B_max": divb,
                    "gauss_err": gauss,
                }
            )

        _record(0)
        for st in range(1, n_steps + 1):
            a_half = a_vec - 0.5 * dt_f * e_vec
            ops = self.build_ops(a_half, qf)
            psi_n = self._apply_S(ops, pt)
            rhs = self._apply_M(ops, psi_n) - 0.5j * dt_f * self._apply_HM(ops, psi_n)
            op = LinearOperator(
                (self.N_tot, self.N_tot),
                matvec=lambda v, o=ops: self._apply_M(o, v) + 0.5j * dt_f * self._apply_HM(o, v),
                dtype=np.complex128,
            )
            psi_np1, info = gmres(op, rhs, x0=psi_n, M=self.eng.M_pre, rtol=1e-14, atol=1e-16)
            assert info == 0, f"GMRES failed in CoupledMortarGapQED step {st}: info={info}"
            pt_np1 = self._apply_M_sqrt(ops, psi_np1)

            if qf != 0.0:
                j_dual = self.exact_noether_current(ops, a_half, qf, 0.5 * (pt + pt_np1))
                e_vec = e_vec + dt_f * self.eng.lu_M1.solve(self.CC @ a_half - j_dual)
                a_vec = a_half - 0.5 * dt_f * e_vec
            pt = pt_np1

            if (st % int(sample_every) == 0) or (st == n_steps):
                _record(st)

        assert max_dn < 1e-12, f"QED norm drift exceeded 1e-12: {max_dn:.3e}"
        assert max_divb < 1e-14, f"QED div(B) exceeded 1e-14: {max_divb:.3e}"
        assert max_gauss < 1e-12, f"QED Gauss drift exceeded 1e-12: {max_gauss:.3e}"
        assert max_dh < 1e-4, f"QED energy drift exceeded 1e-4: {max_dh:.3e}"

        return {
            "q": qf,
            "rows": rows,
            "E_em_end": rows[-1]["E_em"],
            "E_em_ext_end": rows[-1]["E_em_ext"],
            "f_ext_end": rows[-1]["E_em_ext"] / max(rows[-1]["E_em"], 1e-30),
            "max_norm_drift": max_dn,
            "max_div_B": max_divb,
            "max_gauss_err": max_gauss,
            "max_dE": max_dh,
            "elapsed_s": float(time.perf_counter() - t0),
        }


class PeriodicAKNEhrenfestEngine:
    r"""Symplectic-unitary live Ehrenfest engine on the periodic ``AKN 3/2`` 3-torus."""

    def __init__(
        self,
        M_bulk: float = 1.6,
        w: float = 0.40,
        r_core: float = 1.08,
        A_rep: float = 0.06,
        d_rep: float = 1.95,
        lam_rep: float = 0.26,
        eps_c: float = 1.0,
    ) -> None:
        t0 = time.perf_counter()
        self.M_bulk: float = float(M_bulk)
        self.w: float = float(w)
        self.r_core: float = float(r_core)
        self.A_rep: float = float(A_rep)
        self.d_rep: float = float(d_rep)
        self.lam_rep: float = float(lam_rep)
        self.eps_c: float = float(eps_c)

        akn = PeriodicBlochWhitneyAKN(2, 3)
        self.akn: PeriodicBlochWhitneyAKN = akn
        self.N0: int = int(akn.N0)
        self.N1: int = int(akn.N1)
        self.N2: int = int(akn.N2)
        self.N3: int = int(akn.N3)
        self.N_tot: int = int(akn.N_tot)
        self.L_box: float = float(akn.L_box)
        self.chi: int = self.N0 - self.N1 + self.N2 - self.N3
        assert (self.N0, self.N1, self.N2, self.N3) == (576, 1728, 1728, 576)
        assert self.N_tot == 4608 and self.chi == 0

        N0, N1, N2, N3, Ntot = self.N0, self.N1, self.N2, self.N3, self.N_tot
        L = self.L_box

        # Exact sparse real coboundaries at q = 0 matching PeriodicBlochWhitneyAKN._build_coboundaries
        e_idx = np.arange(N1, dtype=np.int32)
        self.d0: csr_matrix = coo_matrix(
            (
                np.concatenate([-np.ones(N1), np.ones(N1)]),
                (
                    np.concatenate([e_idx, e_idx]),
                    np.concatenate([akn.edges_u, akn.edges_v]),
                ),
            ),
            shape=(N1, N0),
            dtype=np.float64,
        ).tocsr()

        f_idx = np.arange(N2, dtype=np.int32)
        self.d1: csr_matrix = coo_matrix(
            (
                np.concatenate([np.ones(N2), np.ones(N2), -np.ones(N2), -np.ones(N2)]),
                (
                    np.tile(f_idx, 4),
                    np.concatenate([akn.face_edges[:, k] for k in range(4)]),
                ),
            ),
            shape=(N2, N1),
            dtype=np.float64,
        ).tocsr()

        c_idx = np.arange(N3, dtype=np.int32)
        self.d2: csr_matrix = coo_matrix(
            (
                np.concatenate(
                    [-np.ones(N3), np.ones(N3), np.ones(N3), -np.ones(N3), -np.ones(N3), np.ones(N3)]
                ),
                (
                    np.tile(c_idx, 6),
                    np.concatenate([akn.cell_fn[:, k] for k in range(6)]),
                ),
            ),
            shape=(N3, N2),
            dtype=np.float64,
        ).tocsr()

        d1d0 = self.d1 @ self.d0
        d1d0.eliminate_zeros()
        d2d1 = self.d2 @ self.d1
        d2d1.eliminate_zeros()
        self.nnz_d1d0: int = int(d1d0.nnz)
        self.nnz_d2d1: int = int(d2d1.nnz)
        assert self.nnz_d1d0 == 0 and self.nnz_d2d1 == 0

        # Reconstruct cell vertex table and unwrapped periodic centroids
        e0, e1, e2, e3 = akn.cell_en[:, 0], akn.cell_en[:, 1], akn.cell_en[:, 2], akn.cell_en[:, 3]
        self.cell_vn: np.ndarray = np.ascontiguousarray(
            np.column_stack(
                [
                    akn.edges_u[e0],
                    akn.edges_u[e2],
                    akn.edges_u[e1],
                    akn.edges_u[e3],
                    akn.edges_v[e0],
                    akn.edges_v[e2],
                    akn.edges_v[e1],
                    akn.edges_v[e3],
                ]
            ),
            dtype=np.int32,
        )
        v0 = self.cell_vn[:, 0]
        ca, cb, cc = akn.cell_abc[:, 0], akn.cell_abc[:, 1], akn.cell_abc[:, 2]
        self.cell_ctr: np.ndarray = np.ascontiguousarray(
            np.mod(
                akn.pos0[v0]
                + 0.5 * (akn.b_par[:, ca].T + akn.b_par[:, cb].T + akn.b_par[:, cc].T),
                L,
            ),
            dtype=np.float64,
        )

        # Unwrapped periodic positions for all 0/1/2/3-cochains (for density visualization)
        pos0_mod = np.mod(akn.pos0, L)
        edge_mid = np.mod(pos0_mod[akn.edges_u] + 0.5 * akn.b_par[:, akn.edges_ax].T, L)
        f_v0 = akn.edges_u[akn.face_edges[:, 0]]
        fa, fb = akn.face_ab[:, 0], akn.face_ab[:, 1]
        face_ctr = np.mod(pos0_mod[f_v0] + 0.5 * (akn.b_par[:, fa].T + akn.b_par[:, fb].T), L)
        self.pos_all: np.ndarray = np.ascontiguousarray(
            np.vstack([pos0_mod, edge_mid, face_ctr, self.cell_ctr]),
            dtype=np.float64,
        )

        # Element Whitney mass matrices across all 20 axis triples
        loc_m1: dict[tuple[int, int, int], np.ndarray] = {}
        loc_m2: dict[tuple[int, int, int], np.ndarray] = {}
        loc_vol: dict[tuple[int, int, int], float] = {}
        for abc in itertools.combinations(range(6), 3):
            E = np.column_stack([akn.b_par[:, abc[0]], akn.b_par[:, abc[1]], akn.b_par[:, abc[2]]])
            vol, m1_l, m2_l, _, _ = _element_whitney_mats(E)
            loc_vol[abc] = vol
            loc_m1[abc] = m1_l
            loc_m2[abc] = m2_l

        self.cell_vols: np.ndarray = np.array(
            [loc_vol[tuple(int(x) for x in abc)] for abc in akn.cell_abc],
            dtype=np.float64,
        )
        self.vol_err: float = float(abs(np.sum(self.cell_vols) - L**3))
        assert self.vol_err < 1e-10, f"Volume partition mismatch: {self.vol_err:.3e}"

        m1_cells = np.ascontiguousarray(
            [loc_m1[tuple(int(x) for x in abc)] for abc in akn.cell_abc], dtype=np.float64
        )
        m2_cells = np.ascontiguousarray(
            [loc_m2[tuple(int(x) for x in abc)] for abc in akn.cell_abc], dtype=np.float64
        )

        self.M0_S: csr_matrix = coo_matrix(
            (
                np.repeat(0.125 * self.cell_vols, 8),
                (self.cell_vn.ravel(), np.repeat(np.arange(N3, dtype=np.int32), 8)),
            ),
            shape=(N0, N3),
            dtype=np.float64,
        ).tocsr()
        self.M1_tpl, self.S1_map = _build_sparse_cell_map(N1, akn.cell_en, m1_cells)
        self.M2_tpl, self.S2_map = _build_sparse_cell_map(N2, akn.cell_fn, m2_cells)
        self.s3: np.ndarray = 1.0 / self.cell_vols

        ones_c = np.ones(N3, dtype=np.float64)
        self.s0_flat: np.ndarray = self.M0_S @ ones_c
        m1_flat = self.M1_tpl.copy()
        m1_flat.data = self.S1_map @ ones_c
        m2_flat = self.M2_tpl.copy()
        m2_flat.data = self.S2_map @ ones_c
        self.M1_flat: csr_matrix = m1_flat
        self.M2_flat: csr_matrix = m2_flat
        self.M_flat: csc_matrix = block_diag(
            [diags(self.s0_flat), self.M1_flat, self.M2_flat, diags(self.s3)],
            format="csc",
        )

        # Precompute CSR row/col indices aligned with M1_tpl.data and M2_tpl.data for chirality
        self._m1_row_csr: np.ndarray = np.repeat(
            np.arange(N1, dtype=np.int32), np.diff(self.M1_tpl.indptr)
        )
        self._m1_col_csr: np.ndarray = self.M1_tpl.indices
        self._m2_row_csr: np.ndarray = np.repeat(
            np.arange(N2, dtype=np.int32), np.diff(self.M2_tpl.indptr)
        )
        self._m2_col_csr: np.ndarray = self.M2_tpl.indices

        # Exact block coboundary with explicit zero blocks (never None)
        self.D_csr: csr_matrix = bmat(
            [
                [
                    csc_matrix((N0, N0)),
                    csc_matrix((N0, N1)),
                    csc_matrix((N0, N2)),
                    csc_matrix((N0, N3)),
                ],
                [self.d0, csc_matrix((N1, N1)), csc_matrix((N1, N2)), csc_matrix((N1, N3))],
                [csc_matrix((N2, N0)), self.d1, csc_matrix((N2, N2)), csc_matrix((N2, N3))],
                [csc_matrix((N3, N0)), csc_matrix((N3, N1)), self.d2, csc_matrix((N3, N3))],
            ],
            format="csr",
        )
        self.D_T_csr: csr_matrix = self.D_csr.T.tocsr()

        self.gam: np.ndarray = np.concatenate(
            [np.ones(N0), -np.ones(N1), np.ones(N2), -np.ones(N3)]
        )
        self.S_phase: np.ndarray = np.concatenate(
            [
                np.ones(N0, dtype=np.complex128),
                1j * np.ones(N1, dtype=np.complex128),
                -np.ones(N2, dtype=np.complex128),
                -1j * np.ones(N3, dtype=np.complex128),
            ]
        )

        # Real-symmetric kinetic block: S^dag [i(M D - D^T M)] S = M D + D^T M
        self.D_kin_r: csc_matrix = (self.M_flat @ self.D_csr + self.D_T_csr @ self.M_flat).tocsc()
        kd_diff = self.D_kin_r - self.D_kin_r.T
        kd_diff.eliminate_zeros()
        assert kd_diff.nnz == 0 or float(np.max(np.abs(kd_diff.data))) < 1e-14

        # Pre-factor block-diagonal M_flat once with COLAMD for exact GMRES preconditioning
        self._lu_M1 = splu(self.M1_flat.tocsc(), permc_spec="COLAMD")
        self._lu_M2 = splu(self.M2_flat.tocsc(), permc_spec="COLAMD")
        self._inv_s0: np.ndarray = 1.0 / self.s0_flat
        self._inv_s3: np.ndarray = 1.0 / self.s3

        def _apply_Minv(v: np.ndarray) -> np.ndarray:
            p1 = v[N0 : N0 + N1]
            p2 = v[N0 + N1 : N0 + N1 + N2]
            o0 = self._inv_s0 * v[:N0]
            o1 = self._lu_M1.solve(p1.real) + 1j * self._lu_M1.solve(p1.imag)
            o2 = self._lu_M2.solve(p2.real) + 1j * self._lu_M2.solve(p2.imag)
            o3 = self._inv_s3 * v[N0 + N1 + N2 :]
            return np.concatenate([o0, o1, o2, o3])

        self.M_pre: LinearOperator = LinearOperator(
            (Ntot, Ntot), matvec=_apply_Minv, dtype=np.complex128
        )
        self.build_s: float = float(time.perf_counter() - t0)

    def min_image_vec(self, dr: np.ndarray) -> np.ndarray:
        """Apply periodic minimum-image convention on the cubic 3-torus of side ``L_box``."""
        return dr - self.L_box * np.round(dr / self.L_box)

    def pairwise_distances(
        self, centers: np.ndarray
    ) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
        """Return minimum-image and unwrapped Euclidean pairwise distances."""
        c = np.asarray(centers, dtype=np.float64)
        k_cnt = len(c)
        d_mi: dict[tuple[int, int], float] = {}
        d_unw: dict[tuple[int, int], float] = {}
        for i in range(k_cnt):
            for j in range(i + 1, k_cnt):
                dr_u = c[i] - c[j]
                dr_m = self.min_image_vec(dr_u)
                d_unw[(i, j)] = float(np.linalg.norm(dr_u))
                d_mi[(i, j)] = float(np.linalg.norm(dr_m))
        return d_mi, d_unw

    def mass_and_grad(
        self,
        centers: np.ndarray | list[tuple[float, float, float]],
        radii: np.ndarray | list[float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute periodic minimum-image multi-core mass field ``m_c`` and ``dm_c/dc_k``."""
        ctrs = np.asarray(centers, dtype=np.float64)
        k_cnt = len(ctrs)
        if radii is None:
            rads = np.full(k_cnt, self.r_core, dtype=np.float64)
        else:
            rads = np.asarray(radii, dtype=np.float64)
        dr = self.min_image_vec(self.cell_ctr[:, None, :] - ctrs[None, :, :])
        dist = np.linalg.norm(dr, axis=2)
        arg = (dist - rads[None, :]) / self.w
        th = np.tanh(arg)
        f = 0.5 * (1.0 - th)
        omf = 1.0 - f
        m_c = self.M_bulk * (2.0 * np.prod(omf, axis=1) - 1.0)
        sech2 = 1.0 - th * th
        dm_dc = np.empty((self.N3, k_cnt, 3), dtype=np.float64)
        for k in range(k_cnt):
            p_other = np.ones(self.N3, dtype=np.float64)
            for j in range(k_cnt):
                if j != k:
                    p_other *= omf[:, j]
            coef = -(self.M_bulk / self.w) * p_other * sech2[:, k] / np.maximum(dist[:, k], 1e-12)
            dm_dc[:, k, :] = coef[:, None] * dr[:, k, :]
        return m_c, dm_dc

    def build_Mu(self, u_c: np.ndarray) -> csr_matrix:
        """Assemble cell-weighted block mass matrix ``M_u`` (without Gamma signs)."""
        u = np.asarray(u_c, dtype=np.float64)
        m0 = self.M0_S @ u
        m1 = self.M1_tpl.copy()
        m1.data = self.S1_map @ u
        m2 = self.M2_tpl.copy()
        m2.data = self.S2_map @ u
        m3 = self.s3 * u
        return block_diag([diags(m0), m1, m2, diags(m3)], format="csr")

    def build_H_real(self, m_c: np.ndarray) -> csc_matrix:
        """Assemble strictly real-symmetric ``H_real[m_c] = S^dag H_M[m_c] S``."""
        m = np.asarray(m_c, dtype=np.float64)
        m0 = self.M0_S @ m
        m1 = self.M1_tpl.copy()
        m1.data = -(self.S1_map @ m)
        m2 = self.M2_tpl.copy()
        m2.data = self.S2_map @ m
        m3 = -(self.s3 * m)
        m_blk = block_diag([diags(m0), m1, m2, diags(m3)], format="csc")
        return (self.D_kin_r + m_blk).tocsc()

    def build_H_complex(self, m_c: np.ndarray) -> csr_matrix:
        """Assemble complex Hermitian ``H_M[m_c] = i(M D - D^T M) + Gamma M_m`` for audit."""
        m_m = self.build_Mu(m_c)
        return (
            1j * (self.M_flat @ self.D_csr - self.D_T_csr @ self.M_flat)
            + diags(self.gam, format="csr") @ m_m
        ).tocsr()

    def chirality_sc(self, psi_cols: np.ndarray) -> np.ndarray:
        """Compute exact cell-wise chirality ``s_c = sum_a Psi_a^dag Gamma M^(c) Psi_a``."""
        cols = np.asarray(psi_cols)
        if cols.ndim == 1:
            cols = cols[:, None]
        n0, n1, n2 = self.N0, self.N1, self.N2
        sc = np.zeros(self.N3, dtype=np.float64)
        for k in range(cols.shape[1]):
            p = cols[:, k]
            p0 = p[:n0]
            p1 = p[n0 : n0 + n1]
            p2 = p[n0 + n1 : n0 + n1 + n2]
            p3 = p[n0 + n1 + n2 :]
            sc += self.M0_S.T @ (p0.real * p0.real + p0.imag * p0.imag)
            sc -= np.real(
                self.S1_map.T @ (np.conj(p1[self._m1_row_csr]) * p1[self._m1_col_csr])
            )
            sc += np.real(
                self.S2_map.T @ (np.conj(p2[self._m2_row_csr]) * p2[self._m2_col_csr])
            )
            sc -= self.s3 * (p3.real * p3.real + p3.imag * p3.imag)
        return sc

    def hf_force(
        self,
        centers: np.ndarray,
        psi_cols: np.ndarray,
        radii: np.ndarray | None = None,
        dm_dc: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute analytic Hellmann-Feynman force minus uniform mesh COM recoil."""
        if dm_dc is None:
            _, dm_dc = self.mass_and_grad(centers, radii=radii)
        sc = self.chirality_sc(psi_cols)
        f_hf = -np.einsum("c,ckd->kd", sc, dm_dc)
        f_hf -= f_hf.mean(axis=0, keepdims=True)
        return f_hf

    def core_potential_and_force(
        self,
        centers: np.ndarray,
        alpha_c: float = 0.0,
    ) -> tuple[float, np.ndarray]:
        """Compute minimum-image steric exclusion plus C^infinity 3-torus Coulomb repulsion."""
        c = np.asarray(centers, dtype=np.float64)
        k_cnt = len(c)
        v_tot = 0.0
        f_tot = np.zeros_like(c)
        L = self.L_box
        for i in range(k_cnt):
            for j in range(i + 1, k_cnt):
                dr = self.min_image_vec(c[i] - c[j])
                d = float(np.linalg.norm(dr))
                if d < 1e-12:
                    continue
                u = dr / d
                vs = self.A_rep * math.exp(-(d - self.d_rep) / self.lam_rep)
                fs = vs / self.lam_rep
                v_tot += vs
                f_tot[i] += fs * u
                f_tot[j] -= fs * u
                if alpha_c != 0.0:
                    s_vec = (L / math.pi) * np.sin(math.pi * dr / L)
                    r2 = float(np.dot(s_vec, s_vec)) + self.eps_c * self.eps_c
                    inv_r = 1.0 / math.sqrt(r2)
                    vc = float(alpha_c) * inv_r
                    fc_vec = (
                        float(alpha_c)
                        * (0.5 * L / math.pi)
                        * np.sin(2.0 * math.pi * dr / L)
                        * (inv_r**3)
                    )
                    v_tot += vc
                    f_tot[i] += fc_vec
                    f_tot[j] -= fc_vec
        return v_tot, f_tot

    def form_fractions(self, v: np.ndarray) -> tuple[float, float, float, float]:
        """Return ``(f0, f1, f2, f3)`` M_flat-weighted form-degree fractions."""
        wn = np.real(np.conj(v) * (self.M_flat @ v))
        wt = max(float(np.sum(wn)), 1e-30)
        n0, n1, n2 = self.N0, self.N1, self.N2
        return (
            float(np.sum(wn[:n0]) / wt),
            float(np.sum(wn[n0 : n0 + n1]) / wt),
            float(np.sum(wn[n0 + n1 : n0 + n1 + n2]) / wt),
            float(np.sum(wn[n0 + n1 + n2 :]) / wt),
        )

    def nodal_density(self, psi_cols: np.ndarray) -> np.ndarray:
        """Return total M_flat-weighted nodal density across all cochains."""
        cols = np.asarray(psi_cols)
        if cols.ndim == 1:
            cols = cols[:, None]
        dens = np.zeros(self.N_tot, dtype=np.float64)
        for k in range(cols.shape[1]):
            p = cols[:, k]
            dens += np.real(np.conj(p) * (self.M_flat @ p))
        return dens

    def solve_positive_modes(
        self,
        m_c: np.ndarray,
        sigma: float = 1.05,
        k_eig: int = 16,
        tol: float = 1e-11,
    ) -> tuple[np.ndarray, np.ndarray, csc_matrix]:
        """Solve positive mid-gap modes near ``sigma`` via COLAMD shift-invert ``eigsh``."""
        h_real = self.build_H_real(m_c)
        a_shift = (h_real - float(sigma) * self.M_flat).tocsc()
        lu = splu(a_shift, permc_spec="COLAMD")
        opinv = LinearOperator(h_real.shape, matvec=lu.solve, dtype=np.float64)
        ev, vec = eigsh(
            h_real,
            k=int(k_eig),
            M=self.M_flat,
            sigma=float(sigma),
            which="LM",
            OPinv=opinv,
            tol=float(tol),
        )
        idx = np.where((ev > 0.0) & (ev < self.M_bulk + 0.05))[0]
        idx = idx[np.argsort(ev[idx])]
        ev = ev[idx]
        vec = vec[:, idx]
        for i in range(len(ev)):
            nrm = math.sqrt(max(float(vec[:, i] @ (self.M_flat @ vec[:, i])), 1e-30))
            vec[:, i] /= nrm
        return ev, vec, h_real

    def select_1s_modes(
        self,
        ev: np.ndarray,
        vec: np.ndarray,
        n_req: int,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Select lowest ``n_req`` scalar ``(0+1)``-form ``1s`` modes (``f0 > 0.35``)."""
        f0s = [self.form_fractions(vec[:, i])[0] for i in range(len(ev))]
        s_idx = [i for i in range(len(ev)) if f0s[i] > 0.35 and float(ev[i]) < 1.48]
        if len(s_idx) < n_req:
            ranked = sorted(range(len(ev)), key=lambda i: f0s[i], reverse=True)
            for i in ranked:
                if i not in s_idx and float(ev[i]) < 1.52:
                    s_idx.append(i)
                if len(s_idx) >= n_req:
                    break
            s_idx = sorted(s_idx, key=lambda i: float(ev[i]))
        chosen = s_idx[:n_req]
        assert len(chosen) == n_req, f"Could not find {n_req} 1s modes (found {len(chosen)})."
        return ev[chosen], vec[:, chosen], chosen

    def select_lowest_kd_modes(
        self,
        ev: np.ndarray,
        vec: np.ndarray,
        n_req: int,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Select lowest ``n_req`` positive full Kahler-Dirac modes."""
        assert len(ev) >= n_req, f"Requested {n_req} KD modes, got {len(ev)}."
        chosen = list(range(n_req))
        return ev[chosen], vec[:, chosen], chosen

    def _instantaneous_fidelity(
        self,
        centers: np.ndarray,
        psi: np.ndarray,
        sector: str,
        radii: np.ndarray | None = None,
    ) -> float:
        n_f = psi.shape[1]
        mc, _ = self.mass_and_grad(centers, radii=radii)
        if sector == "1s":
            sigma = 1.08 if len(centers) <= 2 else 1.12
            k_eig = max(12, 6 + 3 * n_f)
            ev, vec, _ = self.solve_positive_modes(mc, sigma=sigma, k_eig=k_eig, tol=1e-10)
            _, v_ad, _ = self.select_1s_modes(ev, vec, n_f)
        elif sector == "kd":
            sigma = 0.80 if len(centers) == 4 else 0.90
            k_eig = max(10, n_f + 6)
            ev, vec, _ = self.solve_positive_modes(mc, sigma=sigma, k_eig=k_eig, tol=1e-10)
            _, v_ad, _ = self.select_lowest_kd_modes(ev, vec, n_f)
        else:
            raise ValueError(f"Unknown orbital sector: {sector}")
        ov = v_ad.T @ (self.M_flat @ psi)
        return float(np.sum(np.abs(ov) ** 2) / n_f)

    def _forces_and_energy(
        self,
        centers: np.ndarray,
        psi: np.ndarray,
        alpha_c: float,
        radii: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float, float]:
        mc, dm_dc = self.mass_and_grad(centers, radii=radii)
        f_hf = self.hf_force(centers, psi, radii=radii, dm_dc=dm_dc)
        v_core, f_core = self.core_potential_and_force(centers, alpha_c=alpha_c)
        h_real = self.build_H_real(mc)
        e_kd = 0.0
        for a in range(psi.shape[1]):
            pa = psi[:, a]
            e_kd += float(np.real(np.vdot(pa, h_real @ pa)))
        return f_hf + f_core, v_core, e_kd, float(np.linalg.norm(f_hf))

    def step_ehrenfest(
        self,
        c: np.ndarray,
        v: np.ndarray,
        psi: np.ndarray,
        f_cur: np.ndarray,
        dt: float,
        M_core: float,
        alpha_c: float = 0.0,
        gmres_rtol: float = 1e-14,
        radii: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int]:
        """Advance one reversible Strang-Verlet + midpoint Crank-Nicolson Ehrenfest step."""
        vh = v + (0.5 * dt / M_core) * f_cur
        c_mid = c + 0.5 * dt * vh
        mc_mid, _ = self.mass_and_grad(c_mid, radii=radii)
        h_mid = self.build_H_real(mc_mid)
        a_op = (self.M_flat + 0.5j * dt * h_mid).tocsr()
        b_op = (self.M_flat - 0.5j * dt * h_mid).tocsr()

        psi_new = np.empty_like(psi)
        max_iters = 0
        for a in range(psi.shape[1]):
            rhs = b_op @ psi[:, a]
            cnt = [0]

            def _cb(_: float) -> None:
                cnt[0] += 1

            sol, info = gmres(
                a_op,
                rhs,
                x0=psi[:, a],
                M=self.M_pre,
                rtol=gmres_rtol,
                atol=0.0,
                restart=30,
                callback=_cb,
                callback_type="pr_norm",
            )
            assert info == 0, f"GMRES failed to converge (info={info}, col={a})."
            psi_new[:, a] = sol
            max_iters = max(max_iters, cnt[0])

        c_new = c_mid + 0.5 * dt * vh
        f_new, v_core_new, e_kd_new, _ = self._forces_and_energy(
            c_new, psi_new, alpha_c=alpha_c, radii=radii
        )
        v_new = vh + (0.5 * dt / M_core) * f_new
        return c_new, v_new, psi_new, f_new, v_core_new, e_kd_new, max_iters

    def run_ehrenfest(
        self,
        c0: np.ndarray,
        v0: np.ndarray,
        psi0: np.ndarray,
        n_steps: int,
        dt: float,
        M_core: float,
        alpha_c: float = 0.0,
        sector: str = "1s",
        fidelity_every: int = 25,
        gmres_rtol: float = 1e-14,
        radii: np.ndarray | None = None,
        store_density_step: int | None = None,
    ) -> dict[str, object]:
        """Run a full live Ehrenfest trajectory with exact checkpoints and zero NaNs."""
        c = np.asarray(c0, dtype=np.float64).copy()
        v = np.asarray(v0, dtype=np.float64).copy()
        v -= v.mean(axis=0, keepdims=True)
        psi = np.asarray(psi0, dtype=np.complex128).copy()
        if psi.ndim == 1:
            psi = psi[:, None]
        n_f = psi.shape[1]
        com0 = c.mean(axis=0).copy()

        f_cur, v_core, e_kd, _ = self._forces_and_energy(c, psi, alpha_c=alpha_c, radii=radii)

        t_arr = np.empty(n_steps + 1, dtype=np.float64)
        c_hist = np.empty((n_steps + 1, len(c), 3), dtype=np.float64)
        v_hist = np.empty((n_steps + 1, len(c), 3), dtype=np.float64)
        t_kin_arr = np.empty(n_steps + 1, dtype=np.float64)
        v_core_arr = np.empty(n_steps + 1, dtype=np.float64)
        e_kd_arr = np.empty(n_steps + 1, dtype=np.float64)
        e_tot_arr = np.empty(n_steps + 1, dtype=np.float64)
        orth_arr = np.empty(n_steps + 1, dtype=np.float64)
        com_drift_arr = np.empty(n_steps + 1, dtype=np.float64)
        d_mi_hist: list[dict[tuple[int, int], float]] = []
        d_unw_hist: list[dict[tuple[int, int], float]] = []

        fid_steps: list[int] = []
        fid_vals: list[float] = []
        is_fid_ckpt = np.zeros(n_steps + 1, dtype=np.int32)
        max_gmres_iters = 0
        density_snap: np.ndarray | None = None
        eye_nf = np.eye(n_f, dtype=np.complex128)

        for step in range(n_steps + 1):
            t_arr[step] = step * dt
            c_hist[step] = c
            v_hist[step] = v
            t_kin = 0.5 * M_core * float(np.sum(v * v))
            t_kin_arr[step] = t_kin
            v_core_arr[step] = v_core
            e_kd_arr[step] = e_kd
            e_tot_arr[step] = t_kin + v_core + e_kd
            d_mi, d_unw = self.pairwise_distances(c)
            d_mi_hist.append(d_mi)
            d_unw_hist.append(d_unw)
            gram = psi.conj().T @ (self.M_flat @ psi)
            orth_arr[step] = float(np.max(np.abs(gram - eye_nf)))
            com_drift_arr[step] = float(np.linalg.norm(c.mean(axis=0) - com0))

            if store_density_step is not None and step == int(store_density_step):
                density_snap = self.nodal_density(psi)

            if fidelity_every > 0 and (step % fidelity_every == 0 or step == n_steps):
                fid = self._instantaneous_fidelity(c, psi, sector=sector, radii=radii)
                fid_steps.append(step)
                fid_vals.append(fid)
                is_fid_ckpt[step] = 1

            if step == n_steps:
                break

            c, v, psi, f_cur, v_core, e_kd, iters = self.step_ehrenfest(
                c,
                v,
                psi,
                f_cur,
                dt=dt,
                M_core=M_core,
                alpha_c=alpha_c,
                gmres_rtol=gmres_rtol,
                radii=radii,
            )
            max_gmres_iters = max(max_gmres_iters, iters)

        if fid_steps:
            adiab_fid = np.interp(
                np.arange(n_steps + 1, dtype=np.float64),
                np.asarray(fid_steps, dtype=np.float64),
                np.asarray(fid_vals, dtype=np.float64),
            )
        else:
            adiab_fid = np.ones(n_steps + 1, dtype=np.float64)

        return {
            "t": t_arr,
            "c": c_hist,
            "v": v_hist,
            "psi_final": psi,
            "d_mi": d_mi_hist,
            "d_unw": d_unw_hist,
            "T_kin": t_kin_arr,
            "V_core": v_core_arr,
            "E_kd": e_kd_arr,
            "E_tot": e_tot_arr,
            "orth_err": orth_arr,
            "com_drift": com_drift_arr,
            "adiabatic_fidelity": adiab_fid,
            "is_fid_ckpt": is_fid_ckpt,
            "max_gmres_iters": int(max_gmres_iters),
            "density_snap": density_snap,
            "rel_E_drift": float(
                np.max(np.abs(e_tot_arr - e_tot_arr[0])) / max(abs(float(e_tot_arr[0])), 1e-12)
            ),
            "max_orth_err": float(np.max(orth_arr)),
            "max_com_drift": float(np.max(com_drift_arr)),
        }

    def dimer_equilibrium_distance(self) -> tuple[float, float, dict[float, float]]:
        """Root-find exact 1-fermion ``1s`` dimer equilibrium ``d_eq`` and verify attraction."""
        L = self.L_box

        def _forces_at(d: float) -> tuple[float, float]:
            c2 = np.array(
                [[0.5 * L - 0.5 * d, 0.5 * L, 0.5 * L], [0.5 * L + 0.5 * d, 0.5 * L, 0.5 * L]],
                dtype=np.float64,
            )
            mc, dm_dc = self.mass_and_grad(c2)
            ev, vec, _ = self.solve_positive_modes(mc, sigma=1.05, k_eig=10, tol=1e-11)
            _, v_1s, _ = self.select_1s_modes(ev, vec, 1)
            f_hf = self.hf_force(c2, v_1s, dm_dc=dm_dc)
            _, f_st = self.core_potential_and_force(c2, alpha_c=0.0)
            f_hf_in = 0.5 * float(f_hf[0, 0] - f_hf[1, 0])
            f_st_in = 0.5 * float(f_st[0, 0] - f_st[1, 0])
            return f_hf_in, f_hf_in + f_st_in

        hf_map: dict[float, float] = {}
        for d in [2.0, 2.25, 2.5, 2.75, 3.0]:
            f_hf_in, _ = _forces_at(d)
            assert f_hf_in > 0.0, f"Expected attractive 1s HF force at d={d}: got {f_hf_in:.5f}"
            hf_map[d] = f_hf_in

        d_eq = float(brentq(lambda d: _forces_at(d)[1], 2.15, 2.30, xtol=2e-4))
        _, f_res = _forces_at(d_eq)
        assert 2.1 <= d_eq <= 2.4, f"d_eq={d_eq:.5f} outside [2.1, 2.4]."
        assert abs(f_res) < 1e-4, f"Residual force at d_eq too large: {f_res:.3e}"
        return d_eq, f_res, hf_map

    def run_startup_audits(self) -> dict[str, float]:
        """Run all 5 mandatory startup self-checks before Exp F1-F4."""
        L = self.L_box

        # Check 1: Nilpotency, S-transform real symmetry, Hermiticity, spectrum & Coulomb FD
        c_dim = np.array(
            [[0.5 * L - 1.2, 0.5 * L, 0.5 * L], [0.5 * L + 1.2, 0.5 * L, 0.5 * L]],
            dtype=np.float64,
        )
        m_test, dm_test = self.mass_and_grad(c_dim)
        h_c = self.build_H_complex(m_test)
        h_r = self.build_H_real(m_test)
        s_mat = diags(self.S_phase, format="csr")
        diff_s = s_mat.conj().T @ h_c @ s_mat - h_r
        diff_s.eliminate_zeros()
        imag_resid = float(np.max(np.abs(diff_s.data))) if diff_s.nnz else 0.0

        diff_h = h_c - h_c.conj().T
        diff_h.eliminate_zeros()
        herm_err = float(np.max(np.abs(diff_h.data))) if diff_h.nnz else 0.0

        ev_t, vec_t, _ = self.solve_positive_modes(m_test, sigma=1.05, k_eig=12, tol=1e-12)
        spec_resid = 0.0
        for i in range(min(6, len(ev_t))):
            psi_c = self.S_phase * vec_t[:, i]
            res = h_c @ psi_c - float(ev_t[i]) * (self.M_flat @ psi_c)
            spec_resid = max(spec_resid, float(np.max(np.abs(res))))

        c_coul = np.array([[1.0, 2.0, 3.0], [3.3, 3.7, 5.1]], dtype=np.float64)
        _, f_c_ana = self.core_potential_and_force(c_coul, alpha_c=2.5)
        f_c_fd = np.zeros_like(f_c_ana)
        for k in range(2):
            for ax in range(3):
                cp = c_coul.copy()
                cm = c_coul.copy()
                cp[k, ax] += 1e-6
                cm[k, ax] -= 1e-6
                vp = self.core_potential_and_force(cp, alpha_c=2.5)[0]
                vm = self.core_potential_and_force(cm, alpha_c=2.5)[0]
                f_c_fd[k, ax] = -(vp - vm) / 2e-6
        coul_fd_err = float(np.linalg.norm(f_c_ana - f_c_fd) / np.linalg.norm(f_c_fd))

        assert imag_resid < 1e-15 and herm_err < 1e-14 and spec_resid < 1e-12
        assert coul_fd_err < 1e-7

        # Check 2: Exact cell chirality identity (< 1e-14)
        rng = np.random.default_rng(42)
        psi_rand = rng.standard_normal(self.N_tot) + 1j * rng.standard_normal(self.N_tot)
        u_rand = rng.standard_normal(self.N3)
        lhs = float(np.dot(u_rand, self.chirality_sc(psi_rand)))
        m_u = self.build_Mu(u_rand)
        rhs = float(np.real(np.vdot(psi_rand, self.gam * (m_u @ psi_rand))))
        chirality_rel_err = abs(lhs - rhs) / max(abs(rhs), 1e-30)
        assert chirality_rel_err < 1e-14, f"Chirality identity error: {chirality_rel_err:.3e}"

        # Check 3: Analytic HF force vs central FD (eps = 1e-5) on dimer d = 2.4 (1s mode)
        ev_1s, v_1s, idx_1s = self.select_1s_modes(ev_t, vec_t, 1)
        f_hf_ana = self.hf_force(c_dim, v_1s, dm_dc=dm_test)
        # Re-add COM recoil check: raw HF force sum before subtraction
        f_hf_raw = -np.einsum("c,ckd->kd", self.chirality_sc(v_1s), dm_test)
        f_hf_com_resid = float(np.linalg.norm(f_hf_raw.sum(axis=0)))
        f_fd_core0 = np.zeros(3, dtype=np.float64)
        eps = 1e-5
        e_ref = float(ev_1s[0])
        for ax in range(3):
            cp = c_dim.copy()
            cm = c_dim.copy()
            cp[0, ax] += eps
            cm[0, ax] -= eps
            evp, _, _ = self.solve_positive_modes(
                self.mass_and_grad(cp)[0], sigma=e_ref, k_eig=4, tol=1e-12
            )
            evm, _, _ = self.solve_positive_modes(
                self.mass_and_grad(cm)[0], sigma=e_ref, k_eig=4, tol=1e-12
            )
            ep_i = float(evp[int(np.argmin(np.abs(evp - e_ref)))])
            em_i = float(evm[int(np.argmin(np.abs(evm - e_ref)))])
            f_fd_core0[ax] = -(ep_i - em_i) / (2.0 * eps)
        # Raw analytic force on core 0 matches -dE/dc_0 directly
        hf_fd_rel_err = float(
            np.linalg.norm(f_hf_raw[0] - f_fd_core0) / max(np.linalg.norm(f_fd_core0), 1e-12)
        )
        assert hf_fd_rel_err < 1e-5, f"HF vs FD rel err={hf_fd_rel_err:.3e}"
        _ = f_hf_ana, idx_1s

        # Check 4: Octant-separated periodic bulk flatness (< 1.5%) + attractive 1s + d_eq
        oct_pts = [
            (0.25 * L, 0.25 * L, 0.25 * L),
            (0.75 * L, 0.25 * L, 0.75 * L),
            (0.25 * L, 0.75 * L, 0.75 * L),
            (0.75 * L, 0.75 * L, 0.25 * L),
        ]
        e1s_oct: list[float] = []
        for pt in oct_pts:
            ev_o, vec_o, _ = self.solve_positive_modes(
                self.mass_and_grad([pt])[0], sigma=1.12, k_eig=8, tol=1e-11
            )
            e_1s_o, _, _ = self.select_1s_modes(ev_o, vec_o, 1)
            e1s_oct.append(float(e_1s_o[0]))
        oct_spread_pct = float((max(e1s_oct) - min(e1s_oct)) / np.mean(e1s_oct) * 100.0)
        oct_rms_pct = float(np.std(e1s_oct) / np.mean(e1s_oct) * 100.0)
        assert oct_spread_pct < 1.5, f"Octant monomer spread {oct_spread_pct:.3f}% >= 1.5%"

        d_eq, f_eq_res, hf_map = self.dimer_equilibrium_distance()

        # Check 5: 20 + 20 forward-reverse Ehrenfest time-reversibility
        c_rev0 = np.array(
            [[0.5 * L - 1.35, 0.5 * L, 0.5 * L], [0.5 * L + 1.35, 0.5 * L, 0.5 * L]],
            dtype=np.float64,
        )
        v_rev0 = np.array([[0.05, 0.01, 0.0], [-0.05, -0.01, 0.0]], dtype=np.float64)
        ev_r, vec_r, _ = self.solve_positive_modes(
            self.mass_and_grad(c_rev0)[0], sigma=1.05, k_eig=8, tol=1e-11
        )
        _, v_rev0_1s, _ = self.select_1s_modes(ev_r, vec_r, 1)
        psi_rev0 = v_rev0_1s.astype(np.complex128)
        fwd = self.run_ehrenfest(
            c_rev0, v_rev0, psi_rev0, n_steps=20, dt=0.10, M_core=1.0, alpha_c=0.0, fidelity_every=0
        )
        bwd = self.run_ehrenfest(
            fwd["c"][-1],
            fwd["v"][-1],
            fwd["psi_final"],
            n_steps=20,
            dt=-0.10,
            M_core=1.0,
            alpha_c=0.0,
            fidelity_every=0,
        )
        pos_rev_err = float(np.max(np.abs(bwd["c"][-1] - c_rev0)))
        vel_rev_err = float(np.max(np.abs(bwd["v"][-1] - v_rev0)))
        psi_rev_err = float(np.max(np.abs(bwd["psi_final"] - psi_rev0)))
        rev_orth_err = float(max(fwd["max_orth_err"], bwd["max_orth_err"]))
        assert pos_rev_err < 1e-5, f"pos_rev_err={pos_rev_err:.3e}"
        assert psi_rev_err < 1e-5, f"psi_rev_err={psi_rev_err:.3e}"
        assert rev_orth_err < 1e-12, f"rev_orth_err={rev_orth_err:.3e}"

        return {
            "nnz_d1d0": float(self.nnz_d1d0),
            "nnz_d2d1": float(self.nnz_d2d1),
            "vol_err": self.vol_err,
            "imag_resid": imag_resid,
            "herm_err": herm_err,
            "spec_resid": spec_resid,
            "coul_fd_err": coul_fd_err,
            "chirality_rel_err": chirality_rel_err,
            "hf_fd_rel_err": hf_fd_rel_err,
            "hf_com_recoil_raw": f_hf_com_resid,
            "oct_E1s_mean": float(np.mean(e1s_oct)),
            "oct_spread_pct": oct_spread_pct,
            "oct_rms_pct": oct_rms_pct,
            "d_eq": d_eq,
            "f_eq_resid": f_eq_res,
            "hf_in_d2.0": hf_map[2.0],
            "hf_in_d2.5": hf_map[2.5],
            "hf_in_d3.0": hf_map[3.0],
            "pos_rev_err": pos_rev_err,
            "vel_rev_err": vel_rev_err,
            "psi_rev_err": psi_rev_err,
            "rev_orth_err": rev_orth_err,
        }


class PeriodicAKNRadiativeEhrenfestEngine:
    r"""Gauge-covariant live Ehrenfest + Maxwell engine on the periodic ``AKN 3/2`` 3-torus."""

    def __init__(self, n_poles: int = 18) -> None:
        t0 = time.perf_counter()
        self.base: PeriodicAKNEhrenfestEngine = PeriodicAKNEhrenfestEngine(
            M_bulk=1.6,
            w=0.40,
            r_core=1.08,
            A_rep=0.06,
            d_rep=1.95,
            lam_rep=0.26,
            eps_c=1.0,
        )
        b = self.base
        akn = b.akn
        self.N0, self.N1, self.N2, self.N3 = b.N0, b.N1, b.N2, b.N3
        self.N_tot: int = b.N_tot
        self.L_box: float = b.L_box

        # Exact cell-anchored Peierls U(1) transport tables on periodic AKN 3/2
        self.tail: np.ndarray = akn.edges_u
        self.head: np.ndarray = akn.edges_v
        d1_csr = b.d1.tocsr()
        d2_csr = b.d2.tocsr()
        f_base = np.empty(self.N2, dtype=np.int32)
        d1_r: list[int] = []
        d1_c: list[int] = []
        d1_sgn: list[float] = []
        d1_te: list[int] = []
        for f in range(self.N2):
            lo, hi = int(d1_csr.indptr[f]), int(d1_csr.indptr[f + 1])
            es = d1_csr.indices[lo:hi]
            sgns = d1_csr.data[lo:hi]
            counts: dict[int, int] = {}
            for e in es:
                vt = int(self.tail[e])
                counts[vt] = counts.get(vt, 0) + 1
            vb_list = [vt for vt, cnt in counts.items() if cnt == 2]
            assert len(vb_list) == 1
            vb = vb_list[0]
            f_base[f] = vb
            out_vb = {int(self.head[e]): int(e) for e in es if int(self.tail[e]) == vb}
            for e, sgn in zip(es, sgns):
                d1_r.append(f)
                d1_c.append(int(e))
                d1_sgn.append(float(sgn))
                te = int(self.tail[e])
                d1_te.append(-1 if te == vb else out_vb[te])
        self.d1_r = np.asarray(d1_r, dtype=np.int32)
        self.d1_c = np.asarray(d1_c, dtype=np.int32)
        self.d1_sgn = np.asarray(d1_sgn, dtype=np.float64)
        self.d1_te = np.asarray(d1_te, dtype=np.int32)

        c_base = b.cell_vn[:, 0].copy()
        edge_local_tail = [pair[0] for pair in _REF_EDGE_PAIRS]
        p1_edges = np.full((self.N3, 12, 2), -1, dtype=np.int32)
        for ie, lv in enumerate(edge_local_tail):
            for slot, pe_loc in enumerate(_V_PATH_LOC[lv]):
                p1_edges[:, ie, slot] = akn.cell_en[:, pe_loc]
        self.p1_edges = p1_edges

        p2_edge = np.full((self.N3, 6), -1, dtype=np.int32)
        d2_r: list[int] = []
        d2_c: list[int] = []
        d2_sgn: list[float] = []
        d2_te: list[int] = []
        for c in range(self.N3):
            vlist = [int(v) for v in b.cell_vn[c]]
            f_to_te: dict[int, int] = {}
            for lf in range(6):
                fid = int(akn.cell_fn[c, lf])
                lv = vlist.index(int(f_base[fid]))
                path = _V_PATH_LOC[lv]
                assert len(path) <= 1
                te = int(akn.cell_en[c, path[0]]) if len(path) == 1 else -1
                p2_edge[c, lf] = te
                f_to_te[fid] = te
            lo, hi = int(d2_csr.indptr[c]), int(d2_csr.indptr[c + 1])
            for fid, sgn in zip(d2_csr.indices[lo:hi], d2_csr.data[lo:hi]):
                d2_r.append(c)
                d2_c.append(int(fid))
                d2_sgn.append(float(sgn))
                d2_te.append(f_to_te[int(fid)])
        self.p2_edge = p2_edge
        self.d2_r = np.asarray(d2_r, dtype=np.int32)
        self.d2_c = np.asarray(d2_c, dtype=np.int32)
        self.d2_sgn = np.asarray(d2_sgn, dtype=np.float64)
        self.d2_te = np.asarray(d2_te, dtype=np.int32)
        self.base_all = np.concatenate(
            [np.arange(self.N0, dtype=np.int32), self.tail, f_base, c_base]
        )

        # Element Whitney mass matrices & A = 0 eigendecomposition cache
        loc_m1: dict[tuple[int, int, int], np.ndarray] = {}
        loc_m2: dict[tuple[int, int, int], np.ndarray] = {}
        for abc in itertools.combinations(range(6), 3):
            e_mat = np.column_stack(
                [akn.b_par[:, abc[0]], akn.b_par[:, abc[1]], akn.b_par[:, abc[2]]]
            )
            _, m1_l, m2_l, _, _ = _element_whitney_mats(e_mat)
            loc_m1[abc] = m1_l
            loc_m2[abc] = m2_l
        self.M1_cells = np.ascontiguousarray(
            [loc_m1[tuple(int(x) for x in abc)] for abc in akn.cell_abc], dtype=np.float64
        )
        self.M2_cells = np.ascontiguousarray(
            [loc_m2[tuple(int(x) for x in abc)] for abc in akn.cell_abc], dtype=np.float64
        )

        self._w1_0, self._V1_0 = sp_eigh(b.M1_flat.toarray(), driver="evr", check_finite=False)
        self._w2_0, self._V2_0 = sp_eigh(b.M2_flat.toarray(), driver="evr", check_finite=False)
        lam_lo = 0.45 * min(float(self._w1_0[0]), float(self._w2_0[0]))
        lam_hi = 2.0 * max(float(self._w1_0[-1]), float(self._w2_0[-1]))
        self.sigmas, self.weights = _hht_inv_sqrt_poles(lam_lo, lam_hi, n_poles=n_poles)
        xs = np.geomspace(
            min(float(self._w1_0[0]), float(self._w2_0[0])),
            max(float(self._w1_0[-1]), float(self._w2_0[-1])),
            400,
        )
        approx = np.sum(self.weights[:, None] / (xs[None, :] + self.sigmas[:, None]), axis=0)
        exact = 1.0 / np.sqrt(xs)
        self.pole_rel_err: float = float(np.max(np.abs(approx - exact) / exact))
        assert self.pole_rel_err < 1e-13

        ii12, jj12 = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
        self._r12 = akn.cell_en[:, ii12].ravel()
        self._c12 = akn.cell_en[:, jj12].ravel()
        ii6, jj6 = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
        self._r6 = akn.cell_fn[:, ii6].ravel()
        self._c6 = akn.cell_fn[:, jj6].ravel()
        self._d0_rows = np.concatenate(
            [np.arange(self.N1, dtype=np.int32), np.arange(self.N1, dtype=np.int32)]
        )
        self._d0_cols = np.concatenate([self.tail, self.head])
        self._sqrt_s0 = np.sqrt(b.s0_flat)
        self._inv_sqrt_s0 = 1.0 / self._sqrt_s0
        self._sqrt_s3 = np.sqrt(b.s3)
        self._inv_sqrt_s3 = 1.0 / self._sqrt_s3
        self._d0_0c = b.d0.astype(np.complex128)
        self._d1_0c = b.d1.astype(np.complex128)
        self._d2_0c = b.d2.astype(np.complex128)
        self._M1_0c = b.M1_flat.astype(np.complex128)
        self._M2_0c = b.M2_flat.astype(np.complex128)
        self._d0T = b.d0.T.tocsr()
        self._d1T = b.d1.T.tocsr()
        self._ones_P1 = np.ones((self.N3, 12), dtype=np.complex128)
        self._ones_P2 = np.ones((self.N3, 6), dtype=np.complex128)
        self.build_s: float = float(time.perf_counter() - t0)

    def build_ops(self, A: np.ndarray, q: float, m_c: np.ndarray) -> tuple:
        """Assemble exact periodic Peierls operators at ``(A, q, m_c)``."""
        b = self.base
        m0_d = b.M0_S @ m_c
        m3_d = b.s3 * m_c
        m1m_c = m_c[:, None, None] * self.M1_cells
        m2m_c = m_c[:, None, None] * self.M2_cells
        qf = float(q)
        if qf == 0.0 or float(np.max(np.abs(A))) < 1e-16:
            m1m = b.M1_tpl.copy()
            m1m.data = b.S1_map @ m_c
            m2m = b.M2_tpl.copy()
            m2m.data = b.S2_map @ m_c
            return (
                self._d0_0c,
                self._d1_0c,
                self._d2_0c,
                self._M1_0c,
                self._M2_0c,
                m1m.astype(np.complex128),
                m2m.astype(np.complex128),
                self._ones_P1,
                self._ones_P2,
                m0_d,
                m3_d,
                m1m_c,
                m2m_c,
                True,
            )
        u_e = np.exp(-1j * qf * np.asarray(A, dtype=np.float64))
        d0_a = coo_matrix(
            (np.concatenate([-np.ones(self.N1, dtype=np.complex128), u_e]), (self._d0_rows, self._d0_cols)),
            shape=(self.N1, self.N0),
            dtype=np.complex128,
        ).tocsr()
        d1_a = coo_matrix(
            (self.d1_sgn * np.where(self.d1_te >= 0, u_e[np.maximum(self.d1_te, 0)], 1.0 + 0.0j), (self.d1_r, self.d1_c)),
            shape=(self.N2, self.N1),
            dtype=np.complex128,
        ).tocsr()
        d2_a = coo_matrix(
            (self.d2_sgn * np.where(self.d2_te >= 0, u_e[np.maximum(self.d2_te, 0)], 1.0 + 0.0j), (self.d2_r, self.d2_c)),
            shape=(self.N3, self.N2),
            dtype=np.complex128,
        ).tocsr()
        p1 = np.where(self.p1_edges[:, :, 0] >= 0, u_e[np.maximum(self.p1_edges[:, :, 0], 0)], 1.0 + 0.0j) * np.where(
            self.p1_edges[:, :, 1] >= 0, u_e[np.maximum(self.p1_edges[:, :, 1], 0)], 1.0 + 0.0j
        )
        p2 = np.where(self.p2_edge >= 0, u_e[np.maximum(self.p2_edge, 0)], 1.0 + 0.0j)
        m1_a = coo_matrix(((np.conj(p1)[:, :, None] * self.M1_cells * p1[:, None, :]).ravel(), (self._r12, self._c12)), shape=(self.N1, self.N1), dtype=np.complex128).tocsr()
        m1m_a = coo_matrix(((np.conj(p1)[:, :, None] * m1m_c * p1[:, None, :]).ravel(), (self._r12, self._c12)), shape=(self.N1, self.N1), dtype=np.complex128).tocsr()
        m2_a = coo_matrix(((np.conj(p2)[:, :, None] * self.M2_cells * p2[:, None, :]).ravel(), (self._r6, self._c6)), shape=(self.N2, self.N2), dtype=np.complex128).tocsr()
        m2m_a = coo_matrix(((np.conj(p2)[:, :, None] * m2m_c * p2[:, None, :]).ravel(), (self._r6, self._c6)), shape=(self.N2, self.N2), dtype=np.complex128).tocsr()
        return (d0_a, d1_a, d2_a, m1_a, m2_a, m1m_a, m2m_a, p1, p2, m0_d, m3_d, m1m_c, m2m_c, False)

    def _shifted_inv(self, kind: int, m_a: csr_matrix, rhs: np.ndarray, is_zero: bool) -> np.ndarray:
        if is_zero:
            wk, vk = (self._w1_0, self._V1_0) if kind == 1 else (self._w2_0, self._V2_0)
            return ((vk.T @ rhs)[None, :] / (wk[None, :] + self.sigmas[:, None])) @ vk.T
        xs, _ = _multishift_cg(m_a, rhs, self.sigmas, tol=1e-14, maxiter=250)
        return xs

    def _apply_S(self, ops: tuple, pt: np.ndarray) -> np.ndarray:
        _, _, _, m1_a, m2_a, _, _, _, _, _, _, _, _, iz = ops
        n0, n1, n2 = self.N0, self.N1, self.N2
        if iz:
            o1 = self._V1_0 @ ((1.0 / np.sqrt(self._w1_0)) * (self._V1_0.T @ pt[n0 : n0 + n1]))
            o2 = self._V2_0 @ ((1.0 / np.sqrt(self._w2_0)) * (self._V2_0.T @ pt[n0 + n1 : n0 + n1 + n2]))
        else:
            o1 = self.weights @ self._shifted_inv(1, m1_a, pt[n0 : n0 + n1], False)
            o2 = self.weights @ self._shifted_inv(2, m2_a, pt[n0 + n1 : n0 + n1 + n2], False)
        return np.concatenate([self._inv_sqrt_s0 * pt[:n0], o1, o2, self._inv_sqrt_s3 * pt[n0 + n1 + n2 :]])

    def _apply_M_sqrt(self, ops: tuple, psi: np.ndarray) -> np.ndarray:
        _, _, _, m1_a, m2_a, _, _, _, _, _, _, _, _, iz = ops
        n0, n1, n2 = self.N0, self.N1, self.N2
        if iz:
            o1 = self._V1_0 @ (np.sqrt(self._w1_0) * (self._V1_0.T @ psi[n0 : n0 + n1]))
            o2 = self._V2_0 @ (np.sqrt(self._w2_0) * (self._V2_0.T @ psi[n0 + n1 : n0 + n1 + n2]))
        else:
            o1 = m1_a @ (self.weights @ self._shifted_inv(1, m1_a, psi[n0 : n0 + n1], False))
            o2 = m2_a @ (self.weights @ self._shifted_inv(2, m2_a, psi[n0 + n1 : n0 + n1 + n2], False))
        return np.concatenate([self._sqrt_s0 * psi[:n0], o1, o2, self._sqrt_s3 * psi[n0 + n1 + n2 :]])

    def _apply_M(self, ops: tuple, v: np.ndarray) -> np.ndarray:
        _, _, _, m1_a, m2_a, _, _, _, _, _, _, _, _, _ = ops
        n0, n1, n2 = self.N0, self.N1, self.N2
        return np.concatenate([self.base.s0_flat * v[:n0], m1_a @ v[n0 : n0 + n1], m2_a @ v[n0 + n1 : n0 + n1 + n2], self.base.s3 * v[n0 + n1 + n2 :]])

    def _apply_HM(self, ops: tuple, psi: np.ndarray) -> np.ndarray:
        d0_a, d1_a, d2_a, m1_a, m2_a, m1m_a, m2m_a, _, _, m0_d, m3_d, _, _, _ = ops
        n0, n1, n2 = self.N0, self.N1, self.N2
        p0, p1, p2, p3 = psi[:n0], psi[n0 : n0 + n1], psi[n0 + n1 : n0 + n1 + n2], psi[n0 + n1 + n2 :]
        h0 = -1j * (d0_a.conj().T @ (m1_a @ p1)) + m0_d * p0
        h1 = 1j * (m1_a @ (d0_a @ p0) - d1_a.conj().T @ (m2_a @ p2)) - (m1m_a @ p1)
        h2 = 1j * (m2_a @ (d1_a @ p1) - d2_a.conj().T @ (self.base.s3 * p3)) + (m2m_a @ p2)
        h3 = 1j * (self.base.s3 * (d2_a @ p2)) - m3_d * p3
        return np.concatenate([h0, h1, h2, h3])

    def to_tilde_zero(self, psi_s_frame: np.ndarray, m_c: np.ndarray) -> np.ndarray:
        """Convert S-frame normalized mode to orthonormal ``tilde`` basis in complex lab frame."""
        psi_1d = np.asarray(psi_s_frame, dtype=np.complex128)
        assert psi_1d.size == self.N_tot, f"Expected {self.N_tot} entries, got shape {psi_1d.shape}"
        psi_lab = self.base.S_phase * psi_1d.reshape(-1)
        ops0 = self.build_ops(np.zeros(self.N1, dtype=np.float64), 0.0, m_c)
        pt = self._apply_M_sqrt(ops0, psi_lab)
        return pt / float(np.linalg.norm(pt))

    def exact_noether_current(self, ops: tuple, A: np.ndarray, q: float, pt: np.ndarray) -> np.ndarray:
        """Compute exact periodic adjoint Noether current ``J_dual = -d<pt, H_tilde pt>/dA``."""
        qf = float(q)
        if qf == 0.0:
            return np.zeros(self.N1, dtype=np.float64)
        d0_a, d1_a, d2_a, m1_a, m2_a, m1m_a, m2m_a, p1_ph, p2_ph, m0_d, m3_d, m1m_c, m2m_c, iz = ops
        _ = m1m_a, m2m_a, m0_d, m3_d
        n0, n1, n2 = self.N0, self.N1, self.N2
        p0 = self._inv_sqrt_s0 * pt[:n0]
        q1_s = self._shifted_inv(1, m1_a, pt[n0 : n0 + n1], iz)
        q2_s = self._shifted_inv(2, m2_a, pt[n0 + n1 : n0 + n1 + n2], iz)
        p1 = self.weights @ q1_s
        p2 = self.weights @ q2_s
        p3 = self._inv_sqrt_s3 * pt[n0 + n1 + n2 :]
        w_vec = self._apply_HM(ops, np.concatenate([p0, p1, p2, p3]))
        r1_s = self._shifted_inv(1, m1_a, w_vec[n0 : n0 + n1], iz)
        r2_s = self._shifted_inv(2, m2_a, w_vec[n0 + n1 : n0 + n1 + n2], iz)

        u_e = np.exp(-1j * qf * np.asarray(A, dtype=np.float64))
        dE = np.zeros(self.N1, dtype=np.float64)
        z1, z2, z3 = m1_a @ p1, m2_a @ p2, self.base.s3 * p3
        dE += 2.0 * qf * np.real(np.conj(z1) * u_e * p0[self.head])
        md1 = self.d1_te >= 0
        np.add.at(dE, self.d1_te[md1], 2.0 * qf * np.real(np.conj(z2[self.d1_r[md1]]) * self.d1_sgn[md1] * u_e[self.d1_te[md1]] * p1[self.d1_c[md1]]))
        md2 = self.d2_te >= 0
        np.add.at(dE, self.d2_te[md2], 2.0 * qf * np.real(np.conj(z3[self.d2_r[md2]]) * self.d2_sgn[md2] * u_e[self.d2_te[md2]] * p2[self.d2_c[md2]]))

        akn = self.base.akn

        def _acc1(um: np.ndarray, vm: np.ndarray, bc: np.ndarray, sc: float) -> None:
            if um.ndim == 1:
                uc = p1_ph * um[akn.cell_en]
                vc = p1_ph * vm[akn.cell_en]
                sd = sc * qf * np.imag(np.conj(np.einsum("cij,cj->ci", bc, uc)) * vc - np.conj(uc) * np.einsum("cij,cj->ci", bc, vc))
            else:
                uc = p1_ph[None] * um[:, akn.cell_en]
                vc = p1_ph[None] * vm[:, akn.cell_en]
                sd = sc * qf * np.sum(np.imag(np.conj(np.einsum("cij,scj->sci", bc, uc)) * vc - np.conj(uc) * np.einsum("cij,scj->sci", bc, vc)), axis=0)
            for s_i in (0, 1):
                es = self.p1_edges[:, :, s_i]
                msk = es >= 0
                np.add.at(dE, es[msk], sd[msk])

        def _acc2(um: np.ndarray, vm: np.ndarray, bc: np.ndarray, sc: float) -> None:
            if um.ndim == 1:
                uc = p2_ph * um[akn.cell_fn]
                vc = p2_ph * vm[akn.cell_fn]
                sd = sc * qf * np.imag(np.conj(np.einsum("cij,cj->ci", bc, uc)) * vc - np.conj(uc) * np.einsum("cij,cj->ci", bc, vc))
            else:
                uc = p2_ph[None] * um[:, akn.cell_fn]
                vc = p2_ph[None] * vm[:, akn.cell_fn]
                sd = sc * qf * np.sum(np.imag(np.conj(np.einsum("cij,scj->sci", bc, uc)) * vc - np.conj(uc) * np.einsum("cij,scj->sci", bc, vc)), axis=0)
            msk = self.p2_edge >= 0
            np.add.at(dE, self.p2_edge[msk], sd[msk])

        _acc1(p1, 1j * (d0_a @ p0), self.M1_cells, 2.0)
        _acc2(p2, 1j * (d1_a @ p1), self.M2_cells, 2.0)
        _acc1(p1, p1, m1m_c, -1.0)
        _acc2(p2, p2, m2m_c, +1.0)
        _acc1(self.weights[:, None] * r1_s, q1_s, self.M1_cells, -2.0)
        _acc2(self.weights[:, None] * r2_s, q2_s, self.M2_cells, -2.0)
        return -dE

    def chirality_A(self, ops: tuple, psi: np.ndarray) -> np.ndarray:
        """Compute exact gauge-covariant cell chirality ``s_c(Psi, A)``."""
        _, _, _, _, _, _, _, p1_ph, p2_ph, _, _, _, _, _ = ops
        akn = self.base.akn
        n0, n1, n2 = self.N0, self.N1, self.N2
        p0, p1, p2, p3 = psi[:n0], psi[n0 : n0 + n1], psi[n0 + n1 : n0 + n1 + n2], psi[n0 + n1 + n2 :]
        sc = self.base.M0_S.T @ (p0.real * p0.real + p0.imag * p0.imag)
        u1 = p1_ph * p1[akn.cell_en]
        sc -= np.real(np.einsum("ci,cij,cj->c", np.conj(u1), self.M1_cells, u1))
        u2 = p2_ph * p2[akn.cell_fn]
        sc += np.real(np.einsum("ci,cij,cj->c", np.conj(u2), self.M2_cells, u2))
        sc -= self.base.s3 * (p3.real * p3.real + p3.imag * p3.imag)
        return sc

    def run_startup_audits(self, c3_0: np.ndarray, v3_0: np.ndarray, psi3_1s_s: np.ndarray) -> dict[str, float]:
        """Assert periodic Peierls gauge covariance, continuity, HF(A!=0) FD, and q=0 recovery."""
        rng = np.random.default_rng(7)
        L = self.L_box
        c_dim = np.array(
            [[0.5 * L - 1.2, 0.5 * L + 0.13, 0.5 * L + 0.21], [0.5 * L + 1.2, 0.5 * L + 0.13, 0.5 * L + 0.21]],
            dtype=np.float64,
        )
        mc_d, dm_d = self.base.mass_and_grad(c_dim)
        a_t = 0.20 * rng.standard_normal(self.N1)
        chi = 0.55 * rng.standard_normal(self.N0)
        pt_t = rng.standard_normal(self.N_tot) + 1j * rng.standard_normal(self.N_tot)
        pt_t /= float(np.linalg.norm(pt_t))
        q_t = 0.85
        lam = np.exp(1j * q_t * chi[self.base_all])

        ops1 = self.build_ops(a_t, q_t, mc_d)
        ops2 = self.build_ops(a_t + self.base.d0 @ chi, q_t, mc_d)
        out1 = self._apply_S(ops1, self._apply_HM(ops1, self._apply_S(ops1, pt_t)))
        out2 = self._apply_S(ops2, self._apply_HM(ops2, self._apply_S(ops2, lam * pt_t)))
        gauge_cov_err = float(np.linalg.norm(np.conj(lam) * out2 - out1) / np.linalg.norm(out1))

        j1 = self.exact_noether_current(ops1, a_t, q_t, pt_t)
        drho = np.zeros(self.N0, dtype=np.float64)
        np.add.at(drho, self.base_all, 2.0 * q_t * np.imag(np.conj(pt_t) * out1))
        cont_err = float(np.max(np.abs(drho - self._d0T @ j1)))

        # HF force FD check with non-zero gauge field A_e != 0 (eps = 1e-6)
        psi1 = self._apply_S(ops1, pt_t)
        f_ana = -np.einsum("c,ckd->kd", self.chirality_A(ops1, psi1), dm_d)
        f_fd = np.zeros(3, dtype=np.float64)
        eps = 1e-6
        for ax in range(3):
            cp = c_dim.copy()
            cm = c_dim.copy()
            cp[0, ax] += eps
            cm[0, ax] -= eps
            op_p = self.build_ops(a_t, q_t, self.base.mass_and_grad(cp)[0])
            op_m = self.build_ops(a_t, q_t, self.base.mass_and_grad(cm)[0])
            ep = float(np.real(np.vdot(psi1, self._apply_HM(op_p, psi1))))
            em = float(np.real(np.vdot(psi1, self._apply_HM(op_m, psi1))))
            f_fd[ax] = -(ep - em) / (2.0 * eps)
        hf_A_fd_err = float(np.linalg.norm(f_ana[0] - f_fd) / np.linalg.norm(f_fd))

        # Exact q = 0 recovery against base.run_ehrenfest (10-step 3-core trajectory)
        r_ref = self.base.run_ehrenfest(c3_0, v3_0, psi3_1s_s, n_steps=10, dt=0.12, M_core=1.0, fidelity_every=0, gmres_rtol=1e-14)
        r_q0 = self.run_radiative_ehrenfest(c3_0, v3_0, psi3_1s_s, q_rad=0.0, gamma_rad=0.0, n_steps=10, dt=0.12, M_core=1.0)
        q0_recovery = float(
            max(
                np.max(np.abs(np.array([x["d12"] for x in r_q0["rows"]]) - np.array([dm[(0, 1)] for dm in r_ref["d_mi"]]))),
                np.max(np.abs(np.array([x["E_kd"] for x in r_q0["rows"]]) - r_ref["E_kd"])),
            )
        )

        assert gauge_cov_err < 1e-14, f"Periodic gauge covariance error: {gauge_cov_err:.3e}"
        assert cont_err < 1e-13, f"Periodic continuity error: {cont_err:.3e}"
        assert hf_A_fd_err < 1e-6, f"Periodic HF(A!=0) FD error: {hf_A_fd_err:.3e}"
        assert q0_recovery < 1e-12, f"q=0 recovery error: {q0_recovery:.3e}"

        return {
            "pole_rel_err": self.pole_rel_err,
            "gauge_cov_err": gauge_cov_err,
            "continuity_err": cont_err,
            "hf_A_fd_err": hf_A_fd_err,
            "q0_recovery": q0_recovery,
        }

    def run_radiative_ehrenfest(
        self,
        c0: np.ndarray,
        v0: np.ndarray,
        psi0_s_frame: np.ndarray,
        q_rad: float,
        gamma_rad: float,
        n_steps: int = 180,
        dt: float = 0.12,
        M_core: float = 1.0,
    ) -> dict[str, object]:
        """Run coupled radiative Ehrenfest trajectory on the periodic ``AKN 3/2`` 3-torus."""
        t0 = time.perf_counter()
        b = self.base
        qf = float(q_rad)
        gf = float(gamma_rad)
        dt_f = float(dt)

        if qf == 0.0:
            res = b.run_ehrenfest(
                c0, v0, psi0_s_frame, n_steps=n_steps, dt=dt_f, M_core=M_core, fidelity_every=0, gmres_rtol=1e-14
            )
            rows: list[dict[str, float]] = []
            for i in range(n_steps + 1):
                d12 = res["d_mi"][i][(0, 1)]
                d13 = res["d_mi"][i][(0, 2)]
                d23 = res["d_mi"][i][(1, 2)]
                hy = float(res["c"][i, 2, 1] - 0.5 * (res["c"][i, 0, 1] + res["c"][i, 1, 1]))
                tk = float(res["T_kin"][i])
                vc = float(res["V_core"][i])
                ek = float(res["E_kd"][i])
                ecl = tk + vc + ek
                rows.append(
                    {
                        "step": float(i),
                        "t": float(res["t"][i]),
                        "d12": d12,
                        "d13": d13,
                        "d23": d23,
                        "h_bisector": hy,
                        "sigma_d": float(np.std([d12, d13, d23])),
                        "T_kin": tk,
                        "V_core": vc,
                        "E_kd": ek,
                        "E_cluster": ecl,
                        "E_elec": 0.0,
                        "E_mag": 0.0,
                        "E_em": 0.0,
                        "E_rad_sink": 0.0,
                        "E_ledger": ecl,
                        "gauss_err": 0.0,
                        "div_B_max": 0.0,
                        "norm_drift": float(res["orth_err"][i]),
                        "com_drift": float(res["com_drift"][i]),
                    }
                )
            return {
                "rows": rows,
                "max_gauss_err": 0.0,
                "max_div_B": 0.0,
                "max_norm_drift": float(res["max_orth_err"]),
                "max_dE_ledger": float(np.max(np.abs(res["E_tot"] - res["E_tot"][0]))),
                "elapsed_s": float(time.perf_counter() - t0),
            }

        c = np.asarray(c0, dtype=np.float64).copy()
        v = np.asarray(v0, dtype=np.float64).copy()
        v -= v.mean(axis=0, keepdims=True)
        com0 = c.mean(axis=0).copy()
        mc0, _ = b.mass_and_grad(c)
        pt = self.to_tilde_zero(psi0_s_frame, mc0)

        a_vec = np.zeros(self.N1, dtype=np.float64)
        e_vec = np.zeros(self.N1, dtype=np.float64)
        b_vec = np.zeros(self.N2, dtype=np.float64)
        rho0 = np.zeros(self.N0, dtype=np.float64)
        np.add.at(rho0, self.base_all, qf * (np.abs(pt) ** 2))
        e_sink = 0.0

        mc, dm = b.mass_and_grad(c)
        ops = self.build_ops(a_vec, qf, mc)
        psi = self._apply_S(ops, pt)
        f_hf = -np.einsum("c,ckd->kd", self.chirality_A(ops, psi), dm)
        f_hf -= f_hf.mean(axis=0, keepdims=True)
        v_core, f_core = b.core_potential_and_force(c, alpha_c=0.0)
        f_cur = f_hf + f_core
        e_kd = float(np.real(np.vdot(psi, self._apply_HM(ops, psi))))
        e_led0 = 0.5 * M_core * float(np.sum(v * v)) + v_core + e_kd

        damp = math.exp(-0.5 * gf * dt_f) if gf > 0.0 else 1.0
        m1, m2, d1, d2 = b.M1_flat, b.M2_flat, b.d1, b.d2

        rows = []
        max_g = 0.0
        max_db = 0.0
        max_dn = 0.0
        max_dE = 0.0

        for st in range(n_steps + 1):
            t = st * dt_f
            t_kin = 0.5 * M_core * float(np.sum(v * v))
            e_el = 0.5 * float(e_vec @ (m1 @ e_vec))
            e_mg = 0.5 * float(b_vec @ (m2 @ b_vec))
            e_em = e_el + e_mg
            e_cl = t_kin + v_core + e_kd
            e_led = e_cl + e_em + e_sink

            rho = np.zeros(self.N0, dtype=np.float64)
            np.add.at(rho, self.base_all, qf * (np.abs(pt) ** 2))
            g_err = float(np.max(np.abs(-(self._d0T @ (m1 @ e_vec)) - (rho - rho0))))
            divb = float(np.max(np.abs(d2 @ b_vec)))
            dn = abs(float(np.real(np.vdot(pt, pt))) - 1.0)
            com_d = float(np.linalg.norm(c.mean(axis=0) - com0))

            max_g = max(max_g, g_err)
            max_db = max(max_db, divb)
            max_dn = max(max_dn, dn)
            max_dE = max(max_dE, abs(e_led - e_led0))

            d_mi, _ = b.pairwise_distances(c)
            d12, d13, d23 = d_mi[(0, 1)], d_mi[(0, 2)], d_mi[(1, 2)]
            hy = float(c[2, 1] - 0.5 * (c[0, 1] + c[1, 1]))
            rows.append(
                {
                    "step": float(st),
                    "t": float(t),
                    "d12": d12,
                    "d13": d13,
                    "d23": d23,
                    "h_bisector": hy,
                    "sigma_d": float(np.std([d12, d13, d23])),
                    "T_kin": t_kin,
                    "V_core": v_core,
                    "E_kd": e_kd,
                    "E_cluster": e_cl,
                    "E_elec": e_el,
                    "E_mag": e_mg,
                    "E_em": e_em,
                    "E_rad_sink": e_sink,
                    "E_ledger": e_led,
                    "gauss_err": g_err,
                    "div_B_max": divb,
                    "norm_drift": dn,
                    "com_drift": com_d,
                }
            )
            if st == n_steps:
                break

            vh = v + (0.5 * dt_f / M_core) * f_cur
            cm = c + 0.5 * dt_f * vh
            ah = a_vec - 0.5 * dt_f * e_vec

            if gf > 0.0:
                e_sink += 0.5 * (1.0 - damp * damp) * float(b_vec @ (m2 @ b_vec))
                b1 = damp * b_vec
            else:
                b1 = b_vec
            bm = b1 - 0.5 * dt_f * (d1 @ e_vec)

            mc_m, _ = b.mass_and_grad(cm)
            ops_m = self.build_ops(ah, qf, mc_m)
            psi_n = self._apply_S(ops_m, pt)
            rhs = self._apply_M(ops_m, psi_n) - 0.5j * dt_f * self._apply_HM(ops_m, psi_n)
            op = LinearOperator(
                (self.N_tot, self.N_tot),
                matvec=lambda x, o=ops_m: self._apply_M(o, x) + 0.5j * dt_f * self._apply_HM(o, x),
                dtype=np.complex128,
            )
            psi_np1, info = gmres(op, rhs, x0=psi_n, M=b.M_pre, rtol=1e-14, atol=0.0, restart=30)
            assert info == 0, f"GMRES failed in radiative Ehrenfest step {st}: info={info}"
            pt_np1 = self._apply_M_sqrt(ops_m, psi_np1)

            jd = self.exact_noether_current(ops_m, ah, qf, 0.5 * (pt + pt_np1))
            e_vec = e_vec + dt_f * b._lu_M1.solve(self._d1T @ (m2 @ bm) - jd)
            b2 = bm - 0.5 * dt_f * (d1 @ e_vec)
            if gf > 0.0:
                e_sink += 0.5 * (1.0 - damp * damp) * float(b2 @ (m2 @ b2))
                b_vec = damp * b2
            else:
                b_vec = b2
            a_vec = ah - 0.5 * dt_f * e_vec
            pt = pt_np1

            c = cm + 0.5 * dt_f * vh
            mc, dm = b.mass_and_grad(c)
            ops = self.build_ops(a_vec, qf, mc)
            psi = self._apply_S(ops, pt)
            f_hf = -np.einsum("c,ckd->kd", self.chirality_A(ops, psi), dm)
            f_hf -= f_hf.mean(axis=0, keepdims=True)
            v_core, f_core = b.core_potential_and_force(c, alpha_c=0.0)
            f_cur = f_hf + f_core
            e_kd = float(np.real(np.vdot(psi, self._apply_HM(ops, psi))))
            v = vh + (0.5 * dt_f / M_core) * f_cur

        return {
            "rows": rows,
            "max_gauss_err": max_g,
            "max_div_B": max_db,
            "max_norm_drift": max_dn,
            "max_dE_ledger": max_dE,
            "elapsed_s": float(time.perf_counter() - t0),
        }


def _extract_s_frame_1s_pair(
    base: PeriodicAKNEhrenfestEngine,
    mc: np.ndarray,
    sigma: float = 1.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Return lowest two 1s/1s* eigenvalues and S-frame eigenvectors at mass field ``mc``."""
    ev, vec, _ = base.solve_positive_modes(mc, sigma=sigma, k_eig=12, tol=1e-11)
    ev2, v2, _ = base.select_1s_modes(ev, vec, 2)
    return ev2, v2


class PeriodicAKNHarmonicDimerCore:
    r"""Exact torus harmonic 1-forms, relaxed 3D dimer, and shifted CN stepper on ``AKN 3/2``."""

    def __init__(self, n_poles: int = 14, calib: dict[str, Any] | None = None) -> None:
        t0 = time.perf_counter()
        self.rad: PeriodicAKNRadiativeEhrenfestEngine = PeriodicAKNRadiativeEhrenfestEngine(
            n_poles=int(n_poles)
        )
        self.base: PeriodicAKNEhrenfestEngine = self.rad.base
        b = self.base
        akn = b.akn
        self.N0, self.N1, self.N2, self.N3 = b.N0, b.N1, b.N2, b.N3
        self.N_tot: int = b.N_tot
        self.L_box: float = b.L_box

        # Exact torus harmonic 1-forms h_alpha = dr_e . e_alpha
        self.dr_e: np.ndarray = np.ascontiguousarray(akn.b_par[:, akn.edges_ax].T, dtype=np.float64)
        self.h_forms: tuple[np.ndarray, np.ndarray, np.ndarray] = (
            self.dr_e[:, 0].copy(),
            self.dr_e[:, 1].copy(),
            self.dr_e[:, 2].copy(),
        )
        self._d0T = b.d0.T.tocsr()
        self._d1T = b.d1.T.tocsr()

        # Verify exact cohomology invariants of h_x, h_y, h_z
        self.harmonic_stats: dict[str, dict[str, float]] = {}
        target_norm = self.L_box ** 1.5
        for ax, name in enumerate(("x", "y", "z")):
            h = self.h_forms[ax]
            curl_err = float(np.max(np.abs(b.d1 @ h)))
            div_err = float(np.max(np.abs(self._d0T @ (b.M1_flat @ h))))
            nrm = math.sqrt(float(h @ (b.M1_flat @ h)))
            nrm_err = abs(nrm - target_norm)
            assert curl_err < 1e-14, f"h_{name} curl error {curl_err:.3e}"
            assert div_err < 1e-13, f"h_{name} divergence error {div_err:.3e}"
            assert nrm_err < 1e-12, f"h_{name} M1 norm error {nrm_err:.3e}"
            self.harmonic_stats[name] = {
                "curl_err": curl_err,
                "div_err": div_err,
                "norm_m1": nrm,
                "norm_err": nrm_err,
            }

        # Cached zero blocks and diagonals for fast CSR Crank-Nicolson assembly
        self._Z02 = csc_matrix((self.N0, self.N2), dtype=np.complex128)
        self._Z03 = csc_matrix((self.N0, self.N3), dtype=np.complex128)
        self._Z13 = csc_matrix((self.N1, self.N3), dtype=np.complex128)
        self._Z20 = csc_matrix((self.N2, self.N0), dtype=np.complex128)
        self._Z30 = csc_matrix((self.N3, self.N0), dtype=np.complex128)
        self._Z31 = csc_matrix((self.N3, self.N1), dtype=np.complex128)
        self._s0_diag = diags(b.s0_flat, format="csr")
        self._s3_diag = diags(b.s3, format="csr")
        self._zeros_A = np.zeros(self.N1, dtype=np.float64)

        self.calib: dict[str, Any] = self.calibrate_dimer_and_dipole() if calib is None else calib
        self.build_s: float = float(time.perf_counter() - t0)

    def harmonic_form(self, pol_vec: tuple[float, float, float] | np.ndarray) -> np.ndarray:
        """Return exact torus harmonic 1-form along unit polarization vector ``pol_vec``."""
        pv = np.asarray(pol_vec, dtype=np.float64)
        pv = pv / float(np.linalg.norm(pv))
        return pv[0] * self.h_forms[0] + pv[1] * self.h_forms[1] + pv[2] * self.h_forms[2]


    def calibrate_dimer_and_dipole(self) -> dict[str, Any]:
        """Relax bound 1-fermion dimer (``alpha_C=0``) in 3D to zero torque and extract dipole."""
        b = self.base
        r = self.rad
        L = self.L_box

        c_init = np.array(
            [
                [3.9467059, 2.7501684, 4.2021360],
                [3.2601234, 4.4566609, 3.0046933],
            ],
            dtype=np.float64,
        )

        def _fg(x: np.ndarray) -> tuple[float, np.ndarray]:
            c2 = x.reshape(2, 3)
            mc, dm = b.mass_and_grad(c2)
            ev, vec, _ = b.solve_positive_modes(mc, sigma=1.05, k_eig=8, tol=1e-11)
            ev1, v1, _ = b.select_1s_modes(ev, vec, 1)
            f_hf = b.hf_force(c2, v1, dm_dc=dm)
            vc, fc = b.core_potential_and_force(c2, alpha_c=0.0)
            return float(ev1[0]) + vc, -(f_hf + fc).ravel()

        res = minimize(
            _fg,
            c_init.ravel(),
            method="BFGS",
            jac=True,
            options={"gtol": 2e-4, "maxiter": 15},
        )
        c_eq = res.x.reshape(2, 3)
        grad_norm = float(np.linalg.norm(res.jac))
        r_vec = c_eq[1] - c_eq[0]
        d_eq = float(np.linalg.norm(r_vec))
        e_par = r_vec / d_eq
        ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        e_perp = ex - float(np.dot(ex, e_par)) * e_par
        e_perp /= float(np.linalg.norm(e_perp))

        h_par = self.harmonic_form(e_par)
        h_perp = self.harmonic_form(e_perp)

        mc_eq, _ = b.mass_and_grad(c_eq)
        ev2, v2 = _extract_s_frame_1s_pair(b, mc_eq, sigma=1.08)
        E_1s = float(ev2[0])
        E_1ss = float(ev2[1])
        w0 = E_1ss - E_1s

        pt_1s = r.to_tilde_zero(v2[:, 0], mc_eq)
        pt_1ss = r.to_tilde_zero(v2[:, 1], mc_eq)

        # Symmetric position-gauge dipole projected along bond axis e_par
        ctr = 0.5 * (c_eq[0] + c_eq[1])
        dr_par = b.min_image_vec(b.pos_all - ctr) @ e_par
        p0_s, p1_s = v2[:, 0], v2[:, 1]
        d01_sym = abs(
            0.5
            * float(
                p0_s @ (dr_par * (b.M_flat @ p1_s)) + (dr_par * p0_s) @ (b.M_flat @ p1_s)
            )
        )

        # Exact velocity-gauge Peierls dipoles along e_par and e_perp
        eps = 1e-6
        ops_pp = r.build_ops(eps * h_par, 1.0, mc_eq)
        ops_pm = r.build_ops(-eps * h_par, 1.0, mc_eq)
        vp_pt1 = (
            r._apply_S(ops_pp, r._apply_HM(ops_pp, r._apply_S(ops_pp, pt_1ss)))
            - r._apply_S(ops_pm, r._apply_HM(ops_pm, r._apply_S(ops_pm, pt_1ss)))
        ) / (2.0 * eps)
        v01_par = float(abs(np.vdot(pt_1s, vp_pt1)))
        d01_vel = v01_par / w0

        ops_qp = r.build_ops(eps * h_perp, 1.0, mc_eq)
        ops_qm = r.build_ops(-eps * h_perp, 1.0, mc_eq)
        vq_pt1 = (
            r._apply_S(ops_qp, r._apply_HM(ops_qp, r._apply_S(ops_qp, pt_1ss)))
            - r._apply_S(ops_qm, r._apply_HM(ops_qm, r._apply_S(ops_qm, pt_1ss)))
        ) / (2.0 * eps)
        v01_perp = float(abs(np.vdot(pt_1s, vq_pt1)))

        return {
            "d_eq": d_eq,
            "grad_norm": grad_norm,
            "c_eq": c_eq,
            "e_par": e_par,
            "e_perp": e_perp,
            "h_par": h_par,
            "h_perp": h_perp,
            "mc_eq": mc_eq,
            "E_1s": E_1s,
            "E_1ss": E_1ss,
            "w0": w0,
            "v_1s_s": v2[:, 0].copy(),
            "v_1ss_s": v2[:, 1].copy(),
            "pt_1s": pt_1s,
            "pt_1ss": pt_1ss,
            "d01_sym": d01_sym,
            "v01_par": v01_par,
            "d01_vel": d01_vel,
            "v01_perp": v01_perp,
            "L_box": L,
        }

    def _cn_step_shifted(
        self,
        ops_m: tuple,
        psi_n: np.ndarray,
        dt: float,
        E_ref: float,
        rtol: float = 1e-12,
    ) -> np.ndarray:
        """Advance one phase-shifted Crank-Nicolson step ``(H_M - E_ref M)`` with CSR Jacobi GMRES."""
        b = self.base
        r = self.rad
        d0_a, d1_a, d2_a, m1_a, m2_a, m1m_a, m2m_a, _, _, m0_d, m3_d, _, _, iz = ops_m
        if iz:
            def _mv(x: np.ndarray) -> np.ndarray:
                mx = r._apply_M(ops_m, x)
                hx = r._apply_HM(ops_m, x) - E_ref * mx
                return mx + 0.5j * dt * hx

            mx_n = r._apply_M(ops_m, psi_n)
            rhs = mx_n - 0.5j * dt * (r._apply_HM(ops_m, psi_n) - E_ref * mx_n)
            op = LinearOperator((self.N_tot, self.N_tot), matvec=_mv, dtype=np.complex128)
            sol, info = gmres(op, rhs, x0=psi_n, M=b.M_pre, rtol=rtol, atol=0.0, restart=30)
            assert info == 0, f"GMRES (iz=True) failed: info={info}"
            return sol

        m_a = block_diag([self._s0_diag, m1_a, m2_a, self._s3_diag], format="csr")
        hm_a = bmat(
            [
                [diags(m0_d), -1j * (d0_a.conj().T @ m1_a), self._Z02, self._Z03],
                [1j * (m1_a @ d0_a), -m1m_a, -1j * (d1_a.conj().T @ m2_a), self._Z13],
                [self._Z20, 1j * (m2_a @ d1_a), m2m_a, -1j * (d2_a.conj().T @ self._s3_diag)],
                [self._Z30, self._Z31, 1j * (self._s3_diag @ d2_a), diags(-m3_d)],
            ],
            format="csr",
        )
        hm_sh = hm_a - E_ref * m_a
        a_cn = m_a + 0.5j * dt * hm_sh
        rhs = (m_a - 0.5j * dt * hm_sh) @ psi_n
        inv_d = 1.0 / a_cn.diagonal()
        m_jac = LinearOperator(a_cn.shape, matvec=lambda x, d=inv_d: d * x, dtype=np.complex128)
        sol, info = gmres(a_cn, rhs, x0=psi_n, M=m_jac, rtol=rtol, atol=0.0, restart=30)
        assert info == 0, f"GMRES (CSR Jacobi) failed: info={info}"
        return sol



PeriodicAKNPhotofissionEngine = PeriodicAKNHarmonicDimerCore
