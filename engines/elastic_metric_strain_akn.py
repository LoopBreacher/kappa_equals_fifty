r"""Pure-3D Riemannian Whitney metric-strain waves, LIGO optics & live BI collapse Hawking engine.

Strict isolation & scope notes:
- Hybrid-Whitney module importing ``core.quasicrystal_6d3d``,
  ``engines.whitney_hodge_akn``, ``engines.periodic_akn_approximant``,
  ``engines.coupled_semiclassical_akn``, and
  ``engines.whitney_hawking_dirac_sea`` read-only without modifying any
  ``v1.0`` or Pillar 1--5 files.
- Strictly zero FFT imports or FFT-based routines anywhere.
- Models pure-3D traceless symmetric elastic-metric strain waves coupled into
  Riemannian Whitney optical/Maxwell dynamics (zero graviton particles, zero 4th
  geometric dimension) and fuses retarded cell-wise Born--Infeld collapse directly
  into the exact unitary Hybrid-Whitney Dirac-sea backward detector probe.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import cho_solve, eigh, expm, solve_triangular
from scipy.optimize import curve_fit
from scipy.sparse import bmat, coo_matrix, csc_matrix, csr_matrix
from scipy.sparse.linalg import LinearOperator, cg, spilu, splu, spsolve
from scipy.spatial import cKDTree

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.quasicrystal_6d3d import _build_projection_matrices  # noqa: E402
from engines.coupled_semiclassical_akn import (  # noqa: E402
    _REF_EDGE_PAIRS,
    _build_sparse_cell_map,
)
from engines.periodic_akn_approximant import (  # noqa: E402
    build_periodic_akn_approximant,
)
from engines.whitney_hawking_dirac_sea import (  # noqa: E402
    ChiralSVDHawkingEngine,
    FastPrunedAKNBar,
    _fermi_dirac,
    _r2_score,
)
from engines.whitney_hodge_akn import (  # noqa: E402
    PrunedWhitneyAKNComplex,
    _gl_w1_weights,
)

# Precomputed reference element tensor bases on [0, 1]^3
_W1_Q: np.ndarray = np.asarray(_gl_w1_weights(), dtype=np.float64)  # (8, 12, 3)
_T1: np.ndarray = 0.125 * np.einsum("qia,qjb->abij", _W1_Q, _W1_Q)  # (3, 3, 12, 12)
_M1_1D: np.ndarray = np.array([[1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0]], dtype=np.float64)
_ONES2: np.ndarray = np.full((2, 2), 0.25, dtype=np.float64)
_S_FACE: np.ndarray = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float64)
_S_FACE_MAT: np.ndarray = np.outer(_S_FACE, _S_FACE)
_D0_REF: np.ndarray = np.zeros((12, 8), dtype=np.float64)
for _ie, (_i0, _i1) in enumerate(_REF_EDGE_PAIRS):
    _D0_REF[_ie, _i0] = -1.0
    _D0_REF[_ie, _i1] = 1.0
_S_K: np.ndarray = np.einsum("ei,abef,fj->abij", _D0_REF, _T1, _D0_REF)  # (3, 3, 8, 8)
_B_PAR: np.ndarray = np.ascontiguousarray(_build_projection_matrices()[0], dtype=np.float64)


def traceless_strain_matrix(h_5: np.ndarray) -> np.ndarray:
    """Map 5-component traceless strain ``(h_+, h_x, h_xz, h_yz, h_0)`` to ``(..., 3, 3)``."""
    arr = np.asarray(h_5, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    n = arr.shape[0]
    s3 = 1.0 / math.sqrt(3.0)
    H = np.zeros((n, 3, 3), dtype=np.float64)
    H[:, 0, 0] = arr[:, 0] - s3 * arr[:, 4]
    H[:, 1, 1] = -arr[:, 0] - s3 * arr[:, 4]
    H[:, 2, 2] = 2.0 * s3 * arr[:, 4]
    H[:, 0, 1] = H[:, 1, 0] = arr[:, 1]
    H[:, 0, 2] = H[:, 2, 0] = arr[:, 2]
    H[:, 1, 2] = H[:, 2, 1] = arr[:, 3]
    return H[0] if single else H


def traceless_expm_batch(h_5: np.ndarray) -> np.ndarray:
    """Compute exact SPD metric batch ``g_c = expm(H_c)`` via vectorized symmetric ``eigh``."""
    H = traceless_strain_matrix(h_5)
    single = H.ndim == 2
    if single:
        H = H[None, :, :]
    w, V = np.linalg.eigh(H)
    g = np.einsum("nij,nj,nkj->nik", V, np.exp(w), V)
    return g[0] if single else g


def tt_project(h_mat: np.ndarray, n_hat: np.ndarray) -> np.ndarray:
    """Apply exact GR Transverse-Traceless projector ``Lambda(n_hat) h`` to 3x3 symmetric ``h``."""
    n = np.asarray(n_hat, dtype=np.float64)
    n = n / float(np.linalg.norm(n))
    P = np.eye(3, dtype=np.float64) - np.outer(n, n)
    PhP = P @ h_mat @ P
    return PhP - 0.5 * float(np.trace(PhP)) * P


def _gaussian_readout_weights(pos: np.ndarray, pt: np.ndarray, sig: float = 0.55) -> np.ndarray:
    d2 = np.sum((pos - pt[None, :]) ** 2, axis=1)
    w = np.exp(-0.5 * d2 / (sig * sig))
    return w / float(np.sum(w))


def _parabolic_peak_time(trace: np.ndarray, dt: float, max_idx: int | None = None) -> float:
    hi = len(trace) - 1 if max_idx is None else min(len(trace) - 1, max_idx)
    ip = int(np.argmax(trace[:hi]))
    if 0 < ip < len(trace) - 1:
        y0, y1, y2 = float(trace[ip - 1]), float(trace[ip]), float(trace[ip + 1])
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-30 else 0.0
    else:
        delta = 0.0
    return (ip + delta) * dt


class RiemannianWhitneyHelper:
    """Exact Riemannian-metric Whitney mass assembler & matrix-free stiffness evaluator."""

    def __init__(self, cx: PrunedWhitneyAKNComplex, c0_rad: float = 0.99) -> None:
        self.cx: PrunedWhitneyAKNComplex = cx
        self.E_cells: np.ndarray = np.ascontiguousarray(
            [np.column_stack([_B_PAR[:, a], _B_PAR[:, b], _B_PAR[:, c]]) for (a, b, c) in cx.cell_abc],
            dtype=np.float64,
        )
        self.vol0: np.ndarray = np.abs(np.linalg.det(self.E_cells))
        ii1, jj1 = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
        self._r1: np.ndarray = np.ascontiguousarray(cx.cell_en[:, ii1].ravel(), dtype=np.int32)
        self._c1: np.ndarray = np.ascontiguousarray(cx.cell_en[:, jj1].ravel(), dtype=np.int32)
        ii2, jj2 = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
        self._r2: np.ndarray = np.ascontiguousarray(cx.cell_fn[:, ii2].ravel(), dtype=np.int32)
        self._c2: np.ndarray = np.ascontiguousarray(cx.cell_fn[:, jj2].ravel(), dtype=np.int32)

        d0_coo = cx.d0.tocoo()
        tail = np.empty(cx.N1, dtype=np.int32)
        head = np.empty(cx.N1, dtype=np.int32)
        tail[d0_coo.row[d0_coo.data < 0.0]] = d0_coo.col[d0_coo.data < 0.0]
        head[d0_coo.row[d0_coo.data > 0.0]] = d0_coo.col[d0_coo.data > 0.0]
        e0, e1, e2, e3 = cx.cell_en[:, 0], cx.cell_en[:, 1], cx.cell_en[:, 2], cx.cell_en[:, 3]
        self.cell_vn: np.ndarray = np.ascontiguousarray(
            np.column_stack([tail[e0], tail[e2], tail[e1], tail[e3], head[e0], head[e2], head[e1], head[e3]]),
            dtype=np.int32,
        )

        self.s0: np.ndarray = cx.D0.diagonal().copy()
        self.inv_s0: np.ndarray = 1.0 / self.s0
        self.K_flat: csr_matrix = (cx.d0T @ cx.M1 @ cx.d0).tocsr()
        self.r_v: np.ndarray = np.linalg.norm(cx.pos0, axis=1)

        # Radial-projected weak-form Robin--Sommerfeld spherical radiation boundary
        f_inc = np.bincount(cx.cell_fn.ravel(), minlength=cx.N2)
        r_f = np.linalg.norm(cx.f_ctr, axis=1)
        r_f_hat = cx.f_ctr / np.maximum(r_f[:, None], 1e-12)
        proj_area_f = cx.f_area * np.abs(np.sum(cx.f_nrm * r_f_hat, axis=1)) * (f_inc == 1)
        self.area_v: np.ndarray = (
            np.asarray(np.abs(cx.d0).T @ (np.abs(cx.d1).T @ proj_area_f)).ravel() / 8.0
        )
        self.C_rad: np.ndarray = self.area_v / float(c0_rad)
        self.K_rad: np.ndarray = self.area_v / np.maximum(self.r_v, 1.0)

    def assemble_riemannian_whitney(
        self, g_cells: np.ndarray
    ) -> tuple[csc_matrix, csc_matrix, np.ndarray]:
        """Assemble exact Riemannian ``(M1(g), M2(g), vol_g)`` for cell SPD metrics ``g_cells``."""
        det_g = np.linalg.det(g_cells)
        vol_g = self.vol0 * np.sqrt(det_g)
        G_c = np.einsum("cia,cij,cjb->cab", self.E_cells, g_cells, self.E_cells)
        G_inv = np.linalg.inv(G_c)
        M1_c = vol_g[:, None, None] * np.einsum("cab,abij->cij", G_inv, _T1)

        M2_c = np.zeros((self.cx.N3, 6, 6), dtype=np.float64)
        fac = G_c / vol_g[:, None, None]
        for k in range(3):
            for l in range(3):
                blk = _M1_1D if k == l else _ONES2
                M2_c[:, 2 * k : 2 * k + 2, 2 * l : 2 * l + 2] = fac[:, k, l][:, None, None] * blk[None, :, :]
        M2_c *= _S_FACE_MAT[None, :, :]

        M1 = coo_matrix((M1_c.ravel(), (self._r1, self._c1)), shape=(self.cx.N1, self.cx.N1)).tocsc()
        M2 = coo_matrix((M2_c.ravel(), (self._r2, self._c2)), shape=(self.cx.N2, self.cx.N2)).tocsc()
        return M1, M2, vol_g

    def apply_Kg(self, g_cells: np.ndarray, phi_vec: np.ndarray) -> np.ndarray:
        """Apply exact matrix-free ``(d0^T M1(g) d0) @ phi_vec``."""
        det_g = np.linalg.det(g_cells)
        vol_g = self.vol0 * np.sqrt(det_g)
        G_c = np.einsum("cia,cij,cjb->cab", self.E_cells, g_cells, self.E_cells)
        G_inv = np.linalg.inv(G_c)
        K_c = vol_g[:, None, None] * np.einsum("cab,abij->cij", G_inv, _S_K)
        f_c = np.einsum("cij,cj->ci", K_c, phi_vec[self.cell_vn])
        return np.bincount(self.cell_vn.ravel(), weights=f_c.ravel(), minlength=self.cx.N0)


def run_riemannian_patch_and_harmonic_audit(R_phys: float = 6.5) -> dict[str, object]:
    """Exp P6-1A: Exact Riemannian Whitney patch test & harmonic homogenization on pruned ball."""
    t0 = time.perf_counter()
    cx = PrunedWhitneyAKNComplex(R_phys=R_phys)
    helper = RiemannianWhitneyHelper(cx)
    v_test = np.array([0.7, -0.4, 0.5], dtype=np.float64)
    b_test = np.array([-0.3, 0.8, 0.6], dtype=np.float64)
    a_const = cx.edge_vec @ v_test
    b_const = (cx.f_nrm * cx.f_area[:, None]) @ b_test

    strains = [
        ("h_plus_0.25", np.array([[0.25, 0.0, 0.0], [0.0, -0.25, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)),
        ("h_cross_0.25", np.array([[0.0, 0.25, 0.0], [0.25, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)),
        (
            "h_general_tilted",
            np.array([[0.15, 0.12, -0.08], [0.12, -0.05, 0.14], [-0.08, 0.14, -0.10]], dtype=np.float64),
        ),
    ]
    k_dirs = [
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
        np.array([1.0, 1.0, 0.0], dtype=np.float64) / math.sqrt(2.0),
    ]

    int_v = cx.int_v
    bdy_v = ~int_v
    rows: list[dict[str, float | str]] = []
    for name, h_mat in strains:
        assert abs(float(np.trace(h_mat))) < 1e-15
        g_mat = expm(h_mat)
        det_g = float(np.linalg.det(g_mat))
        det_err = abs(det_g - 1.0)
        g_inv = np.linalg.inv(g_mat)
        M1_g, M2_g, vol_g = helper.assemble_riemannian_whitney(np.broadcast_to(g_mat, (cx.N3, 3, 3)))
        V_g = float(np.sum(vol_g))

        e1_ex = V_g * float(v_test @ g_inv @ v_test)
        e1_err = abs(float(a_const @ (M1_g @ a_const)) - e1_ex) / e1_ex
        e2_ex = (float(np.sum(helper.vol0)) / math.sqrt(det_g)) * float(b_test @ g_mat @ b_test)
        e2_err = abs(float(b_const @ (M2_g @ b_const)) - e2_ex) / e2_ex

        L_g = (cx.d0T @ M1_g @ cx.d0).tocsc()
        max_phi_err = 0.0
        max_eps_err = 0.0
        for kh in k_dirs:
            phi_ex = cx.pos0 @ kh
            rhs = -(L_g[int_v][:, bdy_v] @ phi_ex[bdy_v])
            phi_sol = phi_ex.copy()
            phi_sol[int_v] = spsolve(L_g[int_v][:, int_v], rhs)
            max_phi_err = max(max_phi_err, float(np.max(np.abs(phi_sol[int_v] - phi_ex[int_v]))))
            eps_num = float(phi_sol @ (L_g @ phi_sol)) / V_g
            eps_ex = float(kh @ g_inv @ kh)
            max_eps_err = max(max_eps_err, abs(eps_num - eps_ex))

        rows.append(
            {
                "strain": name,
                "det_err": det_err,
                "e1_rel_err": e1_err,
                "e2_rel_err": e2_err,
                "phi_inf_err": max_phi_err,
                "eps_eff_err": max_eps_err,
            }
        )

    return {
        "N_counts": (cx.N0, cx.N1, cx.N2, cx.N3),
        "orphans": cx.orphans,
        "rows": rows,
        "max_det_err": max(float(r["det_err"]) for r in rows),
        "max_e1_err": max(float(r["e1_rel_err"]) for r in rows),
        "max_e2_err": max(float(r["e2_rel_err"]) for r in rows),
        "max_phi_err": max(float(r["phi_inf_err"]) for r in rows),
        "max_eps_err": max(float(r["eps_eff_err"]) for r in rows),
        "runtime_s": float(time.perf_counter() - t0),
    }


def _christoffel_speeds(C4: np.ndarray, n_hat: np.ndarray) -> tuple[float, float, float]:
    n = n_hat / float(np.linalg.norm(n_hat))
    Gamma = np.einsum("ijkl,j,l->ik", C4, n, n)
    w = np.sort(np.linalg.eigvalsh(0.5 * (Gamma + Gamma.T)))
    sp = np.sqrt(np.maximum(w, 0.0))
    return float(sp[0]), float(sp[1]), float(sp[2])


def _affine_C4(b_vecs: np.ndarray, ks_l2: np.ndarray, V_tot: float) -> np.ndarray:
    return np.einsum("e,ei,ej,ek,el->ijkl", ks_l2, b_vecs, b_vecs, b_vecs, b_vecs) / float(V_tot)


def run_born_huang_elasticity_audit() -> dict[str, object]:
    """Exp P6-1B: Born--Huang Rank-4 affine stiffness & AKN 2/1 non-affine relaxation."""
    t0 = time.perf_counter()
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    dirs = [
        ("(1,0,0)", np.array([1.0, 0.0, 0.0], dtype=np.float64)),
        ("(1,1,0)", np.array([1.0, 1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)),
        ("(1,1,1)", np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)),
        ("(0,1,phi)", np.array([0.0, 1.0, phi], dtype=np.float64) / math.hypot(1.0, phi)),
    ]

    # Cubic NN and Cubic NN+NNN (equal bond weight k*l^2 = 1)
    C_cub_nn = _affine_C4(np.eye(3, dtype=np.float64), np.ones(3, dtype=np.float64), 1.0)
    b_nnn = np.vstack(
        [
            np.eye(3, dtype=np.float64),
            np.array(
                [[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]], dtype=np.float64
            )
            / math.sqrt(2.0),
        ]
    )
    C_cub_nnn = _affine_C4(b_nnn, np.ones(9, dtype=np.float64), 1.0)

    def _akn_bonds(p: int, q: int) -> tuple[float, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
        akn = build_periodic_akn_approximant(p, q)
        L_box = float(akn["L_box"])
        pos0 = np.asarray(akn["pos0"], dtype=np.float64)
        N0 = int(akn["N0"])
        pos_mod = np.mod(pos0, L_box)
        tree = cKDTree(pos_mod, boxsize=L_box)
        eu: list[int] = []
        ev: list[int] = []
        eax: list[int] = []
        nbr_pos = np.full((N0, 6), -1, dtype=np.int32)
        for a in range(6):
            dists, idxs = tree.query(np.mod(pos_mod + _B_PAR[:, a][None, :], L_box), k=1)
            for v in range(N0):
                if dists[v] < 1e-8:
                    nbr_pos[v, a] = int(idxs[v])
                    eu.append(v)
                    ev.append(int(idxs[v]))
                    eax.append(a)
        eax_a = np.asarray(eax, dtype=np.int32)
        ax_cnt = [int(np.sum(eax_a == a)) for a in range(6)]
        return L_box, N0, np.asarray(eu, dtype=np.int32), np.asarray(ev, dtype=np.int32), eax_a, nbr_pos, ax_cnt

    L21, N0_21, eu21, ev21, eax21, nbr21, ax21 = _akn_bonds(1, 2)
    L32, N0_32, eu32, ev32, eax32, _, ax32 = _akn_bonds(2, 3)
    b21 = _B_PAR[:, eax21].T
    b32 = _B_PAR[:, eax32].T
    C_akn21 = _affine_C4(b21, np.ones(len(eu21), dtype=np.float64), L21**3)
    C_akn32 = _affine_C4(b32, np.ones(len(eu32), dtype=np.float64), L32**3)

    lattices = [
        ("Cubic_NN", C_cub_nn, 6.0),
        ("Cubic_NN+NNN", C_cub_nnn, 18.0),
        ("AKN_2/1", C_akn21, 2.0 * len(eu21) / N0_21),
        ("AKN_3/2", C_akn32, 2.0 * len(eu32) / N0_32),
    ]

    summary: dict[str, dict[str, float]] = {}
    dir_rows: list[dict[str, float | str]] = []
    for name, C4, z_coord in lattices:
        denom = float(C4[0, 0, 0, 0] - C4[0, 0, 1, 1])
        zener_A = 2.0 * float(C4[0, 1, 0, 1]) / denom if abs(denom) > 1e-15 else 0.0
        split_110 = 0.0
        max_split = 0.0
        for d_lbl, nh in dirs:
            c_t1, c_t2, c_l = _christoffel_speeds(C4, nh)
            sp_pct = 100.0 * (c_t2 - c_t1) / max(c_t2, 1e-15)
            max_split = max(max_split, sp_pct)
            if d_lbl == "(1,1,0)":
                split_110 = sp_pct
            dir_rows.append(
                {
                    "lattice": name,
                    "direction": d_lbl,
                    "zener_A": zener_A,
                    "c_T1": c_t1,
                    "c_T2": c_t2,
                    "c_L": c_l,
                    "shear_split_pct": sp_pct,
                }
            )
        summary[name] = {
            "z_coord": float(z_coord),
            "zener_A": zener_A,
            "split_110_pct": split_110,
            "max_split_pct": max_split,
        }

    # Exact non-affine internal vertex relaxation on AKN 2/1 with golden-rhombus face diagonals
    bu_f: list[int] = []
    bv_f: list[int] = []
    bvec_f: list[np.ndarray] = []
    blen_f: list[float] = []
    for v in range(N0_21):
        for a in range(6):
            va = int(nbr21[v, a])
            if va < 0:
                continue
            for b in range(a + 1, 6):
                vb = int(nbr21[v, b])
                vab = int(nbr21[va, b]) if vb >= 0 else -1
                if vab < 0:
                    continue
                d1 = _B_PAR[:, a] + _B_PAR[:, b]
                l1 = float(np.linalg.norm(d1))
                d2 = _B_PAR[:, b] - _B_PAR[:, a]
                l2 = float(np.linalg.norm(d2))
                bu_f.append(v)
                bv_f.append(vab)
                bvec_f.append(d1 / l1)
                blen_f.append(l1)
                bu_f.append(va)
                bv_f.append(vb)
                bvec_f.append(d2 / l2)
                blen_f.append(l2)

    all_u = np.concatenate([eu21, np.asarray(bu_f, dtype=np.int32)])
    all_v = np.concatenate([ev21, np.asarray(bv_f, dtype=np.int32)])
    all_n = np.vstack([b21, np.asarray(bvec_f, dtype=np.float64)])
    all_l = np.concatenate([np.ones(len(eu21), dtype=np.float64), np.asarray(blen_f, dtype=np.float64)])
    voigt = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    V21 = L21**3

    relax_rows: list[dict[str, float]] = []
    for kb in (0.0, 0.05, 0.20, 0.50):
        all_k = np.concatenate([np.ones(len(eu21), dtype=np.float64), np.full(len(bu_f), kb, dtype=np.float64)])
        C_a = _affine_C4(all_n, all_k * (all_l**2), V21)
        H = np.zeros((3 * N0_21, 3 * N0_21), dtype=np.float64)
        Xi = np.zeros((3 * N0_21, 6), dtype=np.float64)
        for idx_e in range(len(all_u)):
            ke = float(all_k[idx_e])
            if ke == 0.0:
                continue
            u, v = int(all_u[idx_e]), int(all_v[idx_e])
            n = all_n[idx_e]
            le = float(all_l[idx_e])
            K_e = ke * np.outer(n, n)
            H[3 * u : 3 * u + 3, 3 * u : 3 * u + 3] += K_e
            H[3 * v : 3 * v + 3, 3 * v : 3 * v + 3] += K_e
            H[3 * u : 3 * u + 3, 3 * v : 3 * v + 3] -= K_e
            H[3 * v : 3 * v + 3, 3 * u : 3 * u + 3] -= K_e
            for vi, (a_i, b_i) in enumerate(voigt):
                fv = ke * le * n[a_i] * n[b_i] * n
                Xi[3 * v : 3 * v + 3, vi] += fv
                Xi[3 * u : 3 * u + 3, vi] -= fv
        w_h, v_h = eigh(0.5 * (H + H.T))
        n_floppy = int(np.sum(w_h < 1e-10)) - 3
        nz = w_h > 1e-10
        H_pinv_Xi = (v_h[:, nz] / w_h[nz][None, :]) @ (v_h[:, nz].T @ Xi)
        C_aff_v = np.array([[C_a[a, b, c, d] for (c, d) in voigt] for (a, b) in voigt], dtype=np.float64)
        C_rel_v = C_aff_v - (Xi.T @ H_pinv_Xi) / V21
        c44_aff = float(np.mean([C_aff_v[3, 3], C_aff_v[4, 4], C_aff_v[5, 5]]))
        c44_rel = float(np.mean([C_rel_v[3, 3], C_rel_v[4, 4], C_rel_v[5, 5]]))
        c11_rel = float(np.mean([C_rel_v[0, 0], C_rel_v[1, 1], C_rel_v[2, 2]]))
        c12_rel = float(np.mean([C_rel_v[0, 1], C_rel_v[0, 2], C_rel_v[1, 2]]))
        A_aff = 2.0 * C_aff_v[3, 3] / (C_aff_v[0, 0] - C_aff_v[0, 1])
        A_rel = 2.0 * c44_rel / max(c11_rel - c12_rel, 1e-12)
        relax_rows.append(
            {
                "kb": float(kb),
                "n_floppy": float(n_floppy),
                "C44_aff": c44_aff,
                "C44_rel": c44_rel,
                "A_aff": float(A_aff),
                "A_rel": float(A_rel),
            }
        )

    return {
        "summary": summary,
        "dir_rows": dir_rows,
        "relax_rows": relax_rows,
        "ax_counts_21": ax21,
        "ax_counts_32": ax32,
        "runtime_s": float(time.perf_counter() - t0),
    }


def _measure_scalar_arrivals(
    helper: RiemannianWhitneyHelper,
    K_op: csr_matrix,
    pts: list[np.ndarray],
    dt: float = 0.03,
    n_steps: int = 260,
    sig_src: float = 0.65,
    sig_read: float = 0.55,
) -> list[float]:
    cx = helper.cx
    phi = np.zeros(cx.N0, dtype=np.float64)
    vel = np.exp(-0.5 * (helper.r_v**2) / (sig_src * sig_src))
    ws = [_gaussian_readout_weights(cx.pos0, pt, sig=sig_read) for pt in pts]
    traces = np.zeros((len(pts), n_steps), dtype=np.float64)
    inv_s0 = helper.inv_s0
    c_rad = helper.C_rad
    k_rad = helper.K_rad
    for st in range(n_steps):
        for i in range(len(pts)):
            traces[i, st] = float(np.dot(ws[i], phi))
        acc = -inv_s0 * ((K_op @ phi) + k_rad * phi)
        vel = (vel + dt * acc) / (1.0 + dt * c_rad * inv_s0)
        phi = phi + dt * vel
    return [_parabolic_peak_time(traces[i], dt) for i in range(len(pts))]


def run_strain_wave_and_ligo_audit(
    R_phys: float = 8.5,
    L_arm: float = 4.5,
) -> dict[str, object]:
    """Exp P6-2: Strain wave isotropy, 4-arm LIGO quadrupole optics & Riemannian Maxwell."""
    t0 = time.perf_counter()
    cx = PrunedWhitneyAKNComplex(R_phys=R_phys)
    helper = RiemannianWhitneyHelper(cx)
    s0 = helper.s0
    inv_s0 = helper.inv_s0
    K_flat = helper.K_flat
    r_v = helper.r_v
    C_rad = helper.C_rad
    K_rad = helper.K_rad
    cell_vn = helper.cell_vn

    # --- P6-2A: Strain wave speed & polarization/directional isotropy ---
    cal_L = [2.5, 3.5, 4.5, 5.5]
    phi_gr = 0.5 * (1.0 + math.sqrt(5.0))
    z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ico_hat = np.array([0.0, 1.0, phi_gr], dtype=np.float64) / math.hypot(1.0, phi_gr)
    pts_z = [L * z_hat for L in cal_L]
    pts_ico = [L * ico_hat for L in cal_L]
    pts_x = [np.array([L, 0.0, 0.0], dtype=np.float64) for L in cal_L]
    # Use centroid-corrected probe radius r_eff = <||x||>_w in P6-2A passband to remove discrete sampling bias
    rz_eff = [float(np.dot(_gaussian_readout_weights(cx.pos0, pt, sig=0.70), r_v)) for pt in pts_z]
    ri_eff = [float(np.dot(_gaussian_readout_weights(cx.pos0, pt, sig=0.70), r_v)) for pt in pts_ico]
    rx_eff = [float(np.dot(_gaussian_readout_weights(cx.pos0, pt, sig=0.70), r_v)) for pt in pts_x]
    t_z = _measure_scalar_arrivals(helper, K_flat, pts_z, sig_src=0.95, sig_read=0.70)
    t_ico = _measure_scalar_arrivals(helper, K_flat, pts_ico, sig_src=0.95, sig_read=0.70)
    t_x_cal = _measure_scalar_arrivals(helper, K_flat, pts_x, sig_src=0.95, sig_read=0.70)
    sl_z, _ = np.polyfit(rz_eff, t_z, 1)
    sl_ico, _ = np.polyfit(ri_eff, t_ico, 1)
    sl_x, _ = np.polyfit(rx_eff, t_x_cal, 1)
    # Calibrate t_delay matching P6-2B LIGO probe widths (sig_src=0.65, sig_read=0.55)
    t_x_ligo = _measure_scalar_arrivals(helper, K_flat, pts_x, sig_src=0.65, sig_read=0.55)
    _, t_delay = np.polyfit(cal_L, t_x_ligo, 1)
    c_gw_plus_z = 1.0 / float(sl_z)
    c_gw_cross_z = c_gw_plus_z  # identical M0, K_flat operators for all 5 traceless components
    c_gw_ico = 1.0 / float(sl_ico)
    c_gw_x = 1.0 / float(sl_x)
    dir_iso_pct = 100.0 * abs(c_gw_plus_z - c_gw_ico) / (0.5 * (c_gw_plus_z + c_gw_ico))

    # --- P6-2B: 4-Arm LIGO Quadrupole Timing (Static & Live Propagating + and x) ---
    thetas = [0.0, 45.0, 90.0, 135.0]
    arm_pts = [
        np.array([L_arm * math.cos(math.radians(th)), L_arm * math.sin(math.radians(th)), 0.0], dtype=np.float64)
        for th in thetas
    ]
    t_flat = _measure_scalar_arrivals(helper, K_flat, arm_pts)

    # Check matrix-free apply_Kg exactness once
    g_chk = traceless_expm_batch(np.array([0.20, 0.0, 0.0, 0.0, 0.0]))
    M1_chk, _, _ = helper.assemble_riemannian_whitney(np.broadcast_to(g_chk, (cx.N3, 3, 3)))
    v_chk = np.random.default_rng(17).standard_normal(cx.N0)
    kg_err = float(
        np.max(
            np.abs(helper.apply_Kg(np.broadcast_to(g_chk, (cx.N3, 3, 3)), v_chk) - (cx.d0T @ M1_chk @ cx.d0) @ v_chk)
        )
    )
    assert kg_err < 1e-12

    ligo_rows: list[dict[str, float | str]] = []
    static_errs: list[float] = []
    for mode_lbl, h5_const in (
        ("static_plus", np.array([0.20, 0.0, 0.0, 0.0, 0.0])),
        ("static_cross", np.array([0.0, 0.20, 0.0, 0.0, 0.0])),
    ):
        g0 = traceless_expm_batch(h5_const)
        M1_g, _, _ = helper.assemble_riemannian_whitney(np.broadcast_to(g0, (cx.N3, 3, 3)))
        K_g = (cx.d0T @ M1_g @ cx.d0).tocsr()
        t_g = _measure_scalar_arrivals(helper, K_g, arm_pts)
        for th, tf, tg in zip(thetas, t_flat, t_g):
            nh = np.array([math.cos(math.radians(th)), math.sin(math.radians(th)), 0.0], dtype=np.float64)
            meas_rel = (tg - tf) / (tf - float(t_delay))
            exact_rel = math.sqrt(float(nh @ g0 @ nh)) - 1.0
            static_errs.append(meas_rel - exact_rel)
            ligo_rows.append(
                {
                    "mode": mode_lbl,
                    "theta_deg": th,
                    "t_flat": tf,
                    "t_strained": tg,
                    "dt_over_t0_meas": meas_rel,
                    "dt_over_t0_gr": exact_rel,
                    "h_avg": 0.20,
                }
            )
    static_rmse = math.sqrt(float(np.mean(np.square(static_errs))))

    # Live propagating + and x strain wave moving in +z through z=0 interferometer plane
    def _run_live_gw(mode: str, h_amp: float = 0.20, dt: float = 0.04, n_st: int = 175) -> tuple[list[float], float]:
        z_v = cx.pos0[:, 2]
        z0 = -2.4
        sig_gw = 3.2
        h_c = h_amp * np.exp(-0.5 * ((z_v - z0) ** 2) / (sig_gw * sig_gw))
        h_p = h_amp * np.exp(-0.5 * ((z_v - z0 + dt) ** 2) / (sig_gw * sig_gw))
        denom_rb = s0 + 0.5 * dt * C_rad
        coef_prev = s0 - 0.5 * dt * C_rad
        phi = np.zeros(cx.N0, dtype=np.float64)
        vel = np.exp(-0.5 * (r_v**2) / (0.65 * 0.65))
        ws = [_gaussian_readout_weights(cx.pos0, pt, sig=0.55) for pt in arm_pts]
        w_ctr = _gaussian_readout_weights(cx.pos0, np.zeros(3, dtype=np.float64), sig=1.0)
        tr = np.zeros((4, n_st), dtype=np.float64)
        h_ctr_hist = np.zeros(n_st, dtype=np.float64)
        I3 = np.broadcast_to(np.eye(3, dtype=np.float64), (cx.N3, 3, 3)).copy()
        for st in range(n_st):
            for ai in range(4):
                tr[ai, st] = float(np.dot(ws[ai], phi))
            h_ctr_hist[st] = float(np.dot(w_ctr, h_c))
            if mode == "flat":
                Kf = K_flat @ phi
            else:
                hc_cell = np.mean(h_c[cell_vn], axis=1)
                g_cells = I3.copy()
                if mode == "live_plus":
                    g_cells[:, 0, 0] = np.exp(hc_cell)
                    g_cells[:, 1, 1] = np.exp(-hc_cell)
                else:
                    ch = np.cosh(hc_cell)
                    sh = np.sinh(hc_cell)
                    g_cells[:, 0, 0] = ch
                    g_cells[:, 1, 1] = ch
                    g_cells[:, 0, 1] = sh
                    g_cells[:, 1, 0] = sh
                Kf = helper.apply_Kg(g_cells, phi)
            acc = -inv_s0 * (Kf + K_rad * phi)
            vel = (vel + dt * acc) / (1.0 + dt * C_rad * inv_s0)
            phi = phi + dt * vel
            if mode != "flat":
                h_n = (2.0 * s0 * h_c - coef_prev * h_p - (dt * dt) * ((K_flat @ h_c) + K_rad * h_c)) / denom_rb
                h_p, h_c = h_c, h_n
        arrs = [_parabolic_peak_time(tr[ai], dt) for ai in range(4)]
        return arrs, float(np.mean(h_ctr_hist[:125]))

    t_flat_live, _ = _run_live_gw("flat")
    live_errs: list[float] = []
    live_h_avgs: dict[str, float] = {}
    for mode_lbl in ("live_plus", "live_cross"):
        t_g, h_avg = _run_live_gw(mode_lbl)
        live_h_avgs[mode_lbl] = h_avg
        h5_eff = np.array([h_avg, 0.0, 0.0, 0.0, 0.0]) if mode_lbl == "live_plus" else np.array([0.0, h_avg, 0.0, 0.0, 0.0])
        g_eff = traceless_expm_batch(h5_eff)
        for th, tf, tg in zip(thetas, t_flat_live, t_g):
            nh = np.array([math.cos(math.radians(th)), math.sin(math.radians(th)), 0.0], dtype=np.float64)
            meas_rel = (tg - tf) / (tf - float(t_delay))
            exact_rel = math.sqrt(float(nh @ g_eff @ nh)) - 1.0
            live_errs.append(meas_rel - exact_rel)
            ligo_rows.append(
                {
                    "mode": mode_lbl,
                    "theta_deg": th,
                    "t_flat": tf,
                    "t_strained": tg,
                    "dt_over_t0_meas": meas_rel,
                    "dt_over_t0_gr": exact_rel,
                    "h_avg": h_avg,
                }
            )
    live_rmse = math.sqrt(float(np.mean(np.square(live_errs))))

    # --- P6-2B #4A: Planar 3D Riemannian Maxwell zero-EM-birefringence on R=8.5 ball ---
    g_em = expm(np.diag([0.20, -0.20, 0.0]))
    M1_em, M2_em, _ = helper.assemble_riemannian_whitney(np.broadcast_to(g_em, (cx.N3, 3, 3)))
    lu_M1_em = splu(M1_em, permc_spec="MMD_AT_PLUS_A")
    lu_M1_fl = splu(cx.M1, permc_spec="MMD_AT_PLUS_A")
    emid = cx.edge_mid
    evec = cx.edge_vec
    c_em_exact = math.exp(-0.10)
    em_results: dict[str, dict[str, float]] = {}

    for g_lbl, M1_u, M2_u, lu_u, c_ex in (
        ("Flat", cx.M1, cx.M2, lu_M1_fl, 1.0),
        ("h_plus_0.20", M1_em, M2_em, lu_M1_em, c_em_exact),
    ):
        for pol_lbl, pv in (("Ey", np.array([0.0, 1.0, 0.0])), ("Ez", np.array([0.0, 0.0, 1.0]))):
            E = (evec @ pv) * np.exp(-0.5 * ((emid[:, 0] + 3.0) ** 2) / (1.55 * 1.55))
            D = M1_u @ E
            divD0 = cx.d0T @ D
            B = np.zeros(cx.N2, dtype=np.float64)

            def _ep(x_t: float) -> np.ndarray:
                w = np.exp(-0.5 * ((emid[:, 0] - x_t) ** 2 + emid[:, 1] ** 2 + emid[:, 2] ** 2) / (0.70 * 0.70)) * (
                    evec @ pv
                )
                return w / max(float(np.sum(w * (evec @ pv))), 1e-12)

            w1, w2 = _ep(-0.5), _ep(+3.0)
            dt_m = 0.04
            n_m = 185
            tr1 = np.zeros(n_m, dtype=np.float64)
            tr2 = np.zeros(n_m, dtype=np.float64)
            max_g = 0.0
            max_db = 0.0
            for st in range(n_m):
                tr1[st] = float(np.dot(w1, E))
                tr2[st] = float(np.dot(w2, E))
                B -= dt_m * (cx.d1 @ E)
                D += dt_m * (cx.d1T @ (M2_u @ B))
                E = lu_u.solve(D)
                if st % 25 == 0:
                    max_g = max(max_g, float(np.max(np.abs(cx.d0T @ D - divD0))))
                    max_db = max(max_db, float(np.max(np.abs(cx.d2 @ B))))
            t1 = _parabolic_peak_time(tr1, dt_m, int(4.0 / dt_m))
            t2 = _parabolic_peak_time(tr2, dt_m, int(7.1 / dt_m))
            c_m = 3.5 / (t2 - t1)
            em_results[f"{g_lbl}_{pol_lbl}"] = {
                "c_meas": c_m,
                "c_exact": c_ex,
                "rel_err_pct": 100.0 * abs(c_m - c_ex) / c_ex,
                "gauss_err": max_g,
                "divB_err": max_db,
            }

    # --- P6-2B #4B: Live time-varying metric D = M1(g(t)) E PCG conservation on bar ---
    bar12 = PrunedWhitneyAKNComplex(
        R_phys=13.0,
        domain_fn=lambda p: abs(p[0]) <= 12.0 and (p[1] ** 2 + p[2] ** 2) <= 2.40**2,
    )
    hb12 = RiemannianWhitneyHelper(bar12)
    d2_abs = np.abs(bar12.d2)
    from scipy.sparse.csgraph import connected_components

    n_fc12, _ = connected_components(d2_abs @ d2_abs.T, directed=False)
    assert int(n_fc12) == 1

    A0 = np.exp(-0.5 * (bar12.edge_mid[:, 0] / 1.5) ** 2) * bar12.edge_vec[:, 1]
    B_live = bar12.d1 @ A0
    D_live = np.zeros(bar12.N1, dtype=np.float64)
    E_live = np.zeros(bar12.N1, dtype=np.float64)
    divD0_live = bar12.d0T @ D_live
    ilu_base = spilu(bar12.M1, drop_tol=1e-4, fill_factor=10)
    pre_base = LinearOperator((bar12.N1, bar12.N1), matvec=ilu_base.solve, dtype=np.float64)
    max_g_live = 0.0
    max_db_live = 0.0
    cg_iters: list[int] = []
    dt_l = 0.04
    for st in range(80):
        hp_t = 0.20 * math.sin(0.8 * (st + 0.5) * dt_l)
        g_t = expm(np.diag([hp_t, -hp_t, 0.0]))
        M1_t, M2_t, _ = hb12.assemble_riemannian_whitney(np.broadcast_to(g_t, (bar12.N3, 3, 3)))
        B_live -= dt_l * (bar12.d1 @ E_live)
        D_live += dt_l * (bar12.d1T @ (M2_t @ B_live))
        cnt = [0]
        E_live, info = cg(
            M1_t,
            D_live,
            x0=E_live,
            M=pre_base,
            rtol=1e-14,
            maxiter=120,
            callback=lambda _: cnt.__setitem__(0, cnt[0] + 1),
        )
        assert info == 0, f"Live metric CG failed with info={info}"
        cg_iters.append(cnt[0])
        max_g_live = max(max_g_live, float(np.max(np.abs(bar12.d0T @ D_live - divD0_live))))
        max_db_live = max(max_db_live, float(np.max(np.abs(bar12.d2 @ B_live))))

    return {
        "c_gw_plus_z": c_gw_plus_z,
        "c_gw_cross_z": c_gw_cross_z,
        "c_gw_ico": c_gw_ico,
        "c_gw_x": c_gw_x,
        "dir_iso_pct": dir_iso_pct,
        "t_delay": float(t_delay),
        "kg_matrix_free_err": kg_err,
        "ligo_rows": ligo_rows,
        "static_rmse": static_rmse,
        "live_rmse": live_rmse,
        "live_h_avgs": live_h_avgs,
        "em_results": em_results,
        "em_strained_split_pct": 100.0
        * abs(em_results["h_plus_0.20_Ey"]["c_meas"] - em_results["h_plus_0.20_Ez"]["c_meas"])
        / (0.5 * (em_results["h_plus_0.20_Ey"]["c_meas"] + em_results["h_plus_0.20_Ez"]["c_meas"])),
        "live_maxwell_gauss": max_g_live,
        "live_maxwell_divB": max_db_live,
        "live_maxwell_mean_cg": float(np.mean(cg_iters)),
        "bar12_face_components": int(n_fc12),
        "helper_85": helper,
        "runtime_s": float(time.perf_counter() - t0),
    }


def run_orbiting_quadrupole_radiation_audit(
    helper: RiemannianWhitneyHelper,
    Omega_orb: float = 0.45,
    dt: float = 0.04,
    T_tot: float = 28.0,
) -> dict[str, object]:
    """Exp P6-3: Live orbiting-source quadrupole metric-strain radiation on R=8.5 AKN ball."""
    t0 = time.perf_counter()
    cx = helper.cx
    s0 = helper.s0
    K_flat = helper.K_flat
    C_rad = helper.C_rad
    K_rad = helper.K_rad
    omega_gw_th = 2.0 * float(Omega_orb)

    src_env = np.exp(-0.5 * (helper.r_v**2) / (0.85 * 0.85))
    src_env /= float(np.dot(s0, src_env))
    n_st = int(round(T_tot / dt))
    ts = np.arange(n_st, dtype=np.float64) * dt
    denom_rb = s0 + 0.5 * dt * C_rad
    coef_prev = s0 - 0.5 * dt * C_rad

    r_probes = [3.0, 3.8, 4.6, 5.4, 6.2]
    w_z = [_gaussian_readout_weights(cx.pos0, np.array([0.0, 0.0, rp]), sig=0.45) for rp in r_probes]
    w_eq = _gaussian_readout_weights(cx.pos0, np.array([4.6, 0.0, 0.0]), sig=0.45)

    hp_tr = np.zeros((len(r_probes), n_st), dtype=np.float64)
    hx_tr = np.zeros((len(r_probes), n_st), dtype=np.float64)
    hp_eq = np.zeros(n_st, dtype=np.float64)
    hx_eq = np.zeros(n_st, dtype=np.float64)

    hp_p = np.zeros(cx.N0, dtype=np.float64)
    hp_c = np.zeros(cx.N0, dtype=np.float64)
    hx_p = np.zeros(cx.N0, dtype=np.float64)
    hx_c = np.zeros(cx.N0, dtype=np.float64)

    for st in range(n_st):
        t_now = float(ts[st])
        for ri in range(len(r_probes)):
            hp_tr[ri, st] = float(np.dot(w_z[ri], hp_c))
            hx_tr[ri, st] = float(np.dot(w_z[ri], hx_c))
        hp_eq[st] = float(np.dot(w_eq, hp_c))
        hx_eq[st] = float(np.dot(w_eq, hx_c))

        ramp = min(1.0, 0.5 * (1.0 - math.cos(math.pi * min(t_now / 3.0, 1.0))))
        sp = ramp * math.cos(omega_gw_th * t_now) * src_env
        sx = ramp * math.sin(omega_gw_th * t_now) * src_env
        hp_n = (2.0 * s0 * hp_c - coef_prev * hp_p + (dt * dt) * (sp - (K_flat @ hp_c) - K_rad * hp_c)) / denom_rb
        hx_n = (2.0 * s0 * hx_c - coef_prev * hx_p + (dt * dt) * (sx - (K_flat @ hx_c) - K_rad * hx_c)) / denom_rb
        hp_p, hp_c = hp_c, hp_n
        hx_p, hx_c = hx_c, hx_n

    T_per = 2.0 * math.pi / omega_gw_th
    win = (ts >= T_tot - 2.0 * T_per) & (ts <= T_tot)
    hp_mid = hp_tr[2, win]
    hx_mid = hx_tr[2, win]
    t_win = ts[win]
    zcs = [
        float(t_win[i]) + (-float(hp_mid[i]) / (float(hp_mid[i + 1]) - float(hp_mid[i]))) * dt
        for i in range(len(hp_mid) - 1)
        if hp_mid[i] * hp_mid[i + 1] <= 0.0 and hp_mid[i] != hp_mid[i + 1]
    ]
    w_meas = math.pi / float(np.mean(np.diff(zcs)))
    corr_px = float(np.dot(hp_mid, hx_mid) / (np.linalg.norm(hp_mid) * np.linalg.norm(hx_mid)))
    phase_deg = math.degrees(math.acos(np.clip(corr_px, -1.0, 1.0)))

    amps = np.array([math.sqrt(2.0 * float(np.mean(hp_tr[ri, win] ** 2))) for ri in range(len(r_probes))])
    slope_1r, _ = np.polyfit(np.log(r_probes), np.log(amps), 1)

    # Exact GR TT projection at pole (0, 0, 4.6) vs equator (4.6, 0, 0)
    z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_hat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    hp_eq_w = hp_eq[win]
    hx_eq_w = hx_eq[win]
    tt_pole_sq: list[float] = []
    tt_eq_sq: list[float] = []
    eq_cross_max = 0.0
    for k in range(len(t_win)):
        hp_p_k, hx_p_k = float(hp_mid[k]), float(hx_mid[k])
        hp_e_k, hx_e_k = float(hp_eq_w[k]), float(hx_eq_w[k])
        h_pole_m = np.array([[hp_p_k, hx_p_k, 0.0], [hx_p_k, -hp_p_k, 0.0], [0.0, 0.0, 0.0]])
        h_eq_m = np.array([[hp_e_k, hx_e_k, 0.0], [hx_e_k, -hp_e_k, 0.0], [0.0, 0.0, 0.0]])
        tp = tt_project(h_pole_m, z_hat)
        te = tt_project(h_eq_m, x_hat)
        tt_pole_sq.append(float(np.sum(tp * tp)))
        tt_eq_sq.append(float(np.sum(te * te)))
        eq_cross_max = max(eq_cross_max, abs(float(te[1, 2])))
    tt_pole_rms = math.sqrt(float(np.mean(tt_pole_sq)))
    tt_eq_rms = math.sqrt(float(np.mean(tt_eq_sq)))
    tt_ratio = tt_pole_rms / max(tt_eq_rms, 1e-18)

    return {
        "Omega_orb": float(Omega_orb),
        "omega_gw_th": omega_gw_th,
        "omega_gw_meas": w_meas,
        "freq_ratio": w_meas / float(Omega_orb),
        "n_zero_crossings": len(zcs),
        "phase_deg": phase_deg,
        "corr_px": corr_px,
        "slope_1_over_r": float(slope_1r),
        "r_probes": r_probes,
        "amps": [float(a) for a in amps],
        "r_times_amp": [float(r * a) for r, a in zip(r_probes, amps)],
        "tt_pole_rms": tt_pole_rms,
        "tt_eq_rms": tt_eq_rms,
        "tt_polar_eq_ratio": tt_ratio,
        "tt_ratio_gr_exact": 2.0 * math.sqrt(2.0),
        "eq_h_cross_tt_max": eq_cross_max,
        "ts": ts,
        "hp_r46": hp_tr[2],
        "hx_r46": hx_tr[2],
        "runtime_s": float(time.perf_counter() - t0),
    }


def run_dynamical_collapse_hawking_audit(
    L_half: float = 16.0,
    r_perp: float = 2.40,
    g_max: float = 0.85,
    mu_scr: float = 0.72,
    damp_grav: float = 0.70,
    T_tot: float = 15.0,
    dt_rk: float = 0.025,
) -> dict[str, object]:
    """Exp P6-4: Unified retarded cell-wise BI collapse & live unitary Dirac-sea Hawking turn-on."""
    t0 = time.perf_counter()
    bar = FastPrunedAKNBar(L_half=L_half, r_perp=r_perp)
    assert bar.face_components == 1, f"Expected face_components == 1, got {bar.face_components}"
    assert bar.nnz_d1d0 == 0 and bar.nnz_d2d1 == 0
    hawk = ChiralSVDHawkingEngine(bar, mode="whitney_lumped_m0", m0=1e-3)

    N0, N1, N2, N3 = bar.N0, bar.N1, bar.N2, bar.N3
    L0, L1, L2, L3 = hawk.L_blocks
    M1_inv = np.ascontiguousarray(cho_solve((L1, True), np.eye(N1, dtype=np.float64)), dtype=np.float64)
    M2_inv = np.ascontiguousarray(cho_solve((L2, True), np.eye(N2, dtype=np.float64)), dtype=np.float64)

    # Build element matrices & sparse assembly maps strictly from `bar` (identical ordering!)
    E_cells = np.ascontiguousarray(
        [np.column_stack([_B_PAR[:, a], _B_PAR[:, b], _B_PAR[:, c]]) for (a, b, c) in bar.cabc],
        dtype=np.float64,
    )
    vols = np.abs(np.linalg.det(E_cells))
    assert float(np.max(np.abs(vols - bar.cell_vols))) < 1e-13
    G_c = np.einsum("cia,cib->cab", E_cells, E_cells)
    G_inv = np.linalg.inv(G_c)
    M1_c = vols[:, None, None] * np.einsum("cab,abij->cij", G_inv, _T1)
    M1_cells = 0.5 * (M1_c + np.swapaxes(M1_c, 1, 2))
    M2_cells = np.zeros((N3, 6, 6), dtype=np.float64)
    fac = G_c / vols[:, None, None]
    for k in range(3):
        for l in range(3):
            blk = _M1_1D if k == l else _ONES2
            M2_cells[:, 2 * k : 2 * k + 2, 2 * l : 2 * l + 2] = fac[:, k, l][:, None, None] * blk[None, :, :]
    M2_cells = 0.5 * (M2_cells * _S_FACE_MAT[None, :, :] + np.swapaxes(M2_cells * _S_FACE_MAT[None, :, :], 1, 2))

    cell_vn = bar.cvn
    assert float(np.max(np.abs(np.mean(bar.pos0[cell_vn], axis=1) - bar.cell_ctr))) < 1e-12
    K_cells = np.ascontiguousarray(np.einsum("ea,cef,fb->cab", _D0_REF, M1_cells, _D0_REF), dtype=np.float64)

    M1_tpl, S1_map = _build_sparse_cell_map(N1, bar.cen, M1_cells)
    M2_tpl, S2_map = _build_sparse_cell_map(N2, bar.cfn, M2_cells)
    ones_c = np.ones(N3, dtype=np.float64)
    m1_chk = M1_tpl.copy()
    m1_chk.data = S1_map @ ones_c
    m2_chk = M2_tpl.copy()
    m2_chk.data = S2_map @ ones_c
    align_m1 = float(np.max(np.abs(m1_chk.toarray() - L1 @ L1.T)))
    align_m2 = float(np.max(np.abs(m2_chk.toarray() - L2 @ L2.T)))
    assert align_m1 < 1e-13 and align_m2 < 1e-13, f"Mass alignment mismatch: {align_m1:.2e}, {align_m2:.2e}"

    s0 = bar.s0.copy()
    inv_s0 = 1.0 / s0
    s3 = bar.s3.copy()
    inv_s3 = 1.0 / s3
    gam = np.concatenate([np.ones(N0), -np.ones(N1), np.ones(N2), -np.ones(N3)])
    d0_csr = bar.d0.tocsr()
    d0T_csr = bar.d0T.tocsr()
    d1_csr = bar.d1.tocsr()
    d1T_csr = bar.d1T.tocsr()
    d2_csr = bar.d2.tocsr()
    d2T_csr = bar.d2T.tocsr()
    m1_buf = M1_tpl.copy()
    m2_buf = M2_tpl.copy()

    probes = hawk.prepare_backward_probes(x1=5.0, x2=13.5, taper=1.0, e_min=0.06, e_max=1.35, max_probes=75)
    ew: np.ndarray = probes["ew"]  # type: ignore[assignment]
    norm2: np.ndarray = probes["norm2"]  # type: ignore[assignment]

    def _ortho_to_raw(phi_e: np.ndarray, phi_o: np.ndarray) -> np.ndarray:
        m = phi_e.shape[1]

        def _st(Lk: np.ndarray, Z: np.ndarray) -> np.ndarray:
            sol = solve_triangular(Lk, np.hstack([Z.real, Z.imag]), lower=True, trans="T")
            return sol[:, :m] + 1j * sol[:, m:]

        return np.vstack(
            [_st(L0, phi_e[:N0]), _st(L1, phi_o[:N1]), _st(L2, phi_e[N0:]), _st(L3, phi_o[N1:])]
        )

    def _raw_to_ortho(psi_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.vstack([L0.T @ psi_raw[:N0], L2.T @ psi_raw[N0 + N1 : N0 + N1 + N2]]),
            np.vstack([L1.T @ psi_raw[N0 : N0 + N1], L3.T @ psi_raw[N0 + N1 + N2 :]]),
        )

    psi_raw_0 = _ortho_to_raw(probes["phi_e"], probes["phi_o"])  # type: ignore[arg-type]
    m_col = int(psi_raw_0.shape[1])
    m0 = hawk.m0
    X0 = np.ascontiguousarray(np.hstack([psi_raw_0.real, psi_raw_0.imag]), dtype=np.float64)

    def _rhs_fast(u_c: np.ndarray, X: np.ndarray) -> np.ndarray:
        m1_buf.data = S1_map @ u_c
        m2_buf.data = S2_map @ u_c
        m3_u = u_c * s3
        x0_b = X[:N0]
        x1_b = X[N0 : N0 + N1]
        x2_b = X[N0 + N1 : N0 + N1 + N2]
        x3_b = X[N0 + N1 + N2 :]
        y0 = d0T_csr @ (m1_buf @ x1_b)
        y1 = d1T_csr @ (m2_buf @ x2_b) - m1_buf @ (d0_csr @ x0_b)
        y2 = d2T_csr @ (m3_u[:, None] * x3_b) - m2_buf @ (d1_csr @ x1_b)
        y3 = -(m3_u[:, None] * (d2_csr @ x2_b))
        dX = np.empty_like(X)
        dX[:N0] = inv_s0[:, None] * y0
        dX[N0 : N0 + N1] = M1_inv @ y1
        dX[N0 + N1 : N0 + N1 + N2] = M2_inv @ y2
        dX[N0 + N1 + N2 :] = inv_s3[:, None] * y3
        gm = (m0 * gam)[:, None]
        dX[:, :m_col] -= gm * X[:, m_col:]
        dX[:, m_col:] += gm * X[:, :m_col]
        return dX

    x0_v = bar.pos0[:, 0]
    end_mask = np.abs(x0_v) <= (L_half - 1.2)
    x_cell = bar.cell_ctr[:, 0]

    def _u_from_phi_c(phi_c: np.ndarray, alpha0: float = 1.0) -> np.ndarray:
        return np.tanh(alpha0 * (phi_c + 1.0)) / math.tanh(alpha0)

    def _evolve_gravity(
        kappa_G: float,
        tau_coll: float = 5.0,
        sigma_0: float = 4.0,
        sigma_f: float = 1.2,
    ) -> dict[str, object]:
        g2 = g_max * g_max
        mu2 = mu_scr * mu_scr
        phi = np.zeros(N0, dtype=np.float64)
        pi_v = np.zeros(N0, dtype=np.float64)
        n_st = int(round(T_tot / dt_rk))
        ts = np.linspace(0.0, T_tot, n_st + 1)
        u_hist = np.empty((n_st + 1, N3), dtype=np.float64)
        pmin_h = np.empty(n_st + 1, dtype=np.float64)
        umin_h = np.empty(n_st + 1, dtype=np.float64)
        mg_h = np.empty(n_st + 1, dtype=np.float64)
        keff_h = np.empty(n_st + 1, dtype=np.float64)
        xh_h = np.empty(n_st + 1, dtype=np.float64)

        def _rho_at(t: float) -> np.ndarray:
            s_r = min(1.0, 0.5 * (1.0 - math.cos(math.pi * min(t / tau_coll, 1.0))))
            sig = sigma_0 + (sigma_f - sigma_0) * s_r
            m_r = min(1.0, 0.5 * (1.0 - math.cos(math.pi * min(t / 2.0, 1.0))))
            w = np.exp(-0.5 * (x0_v**2) / (sig * sig)) * s0
            return (m_r / float(np.sum(w))) * w

        def _bi_grad(p_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            pc = p_vec[cell_vn]
            kc_p = np.einsum("cij,cj->ci", K_cells, pc)
            u2_c = np.maximum(np.einsum("ci,ci->c", pc, kc_p) / vols, 0.0)
            assert float(np.max(u2_c)) < 0.9999 * g2, f"BI cap breached: {math.sqrt(float(np.max(u2_c))):.4f}"
            w_c = 1.0 / np.sqrt(1.0 - u2_c / g2)
            grad = np.bincount(cell_vn.ravel(), weights=(w_c[:, None] * kc_p).ravel(), minlength=N0) + mu2 * s0 * p_vec
            return grad, np.sqrt(u2_c)

        def _rec(idx: int, p_vec: np.ndarray, g_cell: np.ndarray) -> None:
            phi_c = np.mean(p_vec[cell_vn], axis=1)
            uc = _u_from_phi_c(phi_c)
            u_hist[idx] = uc
            pmin_h[idx] = float(np.min(p_vec))
            umin_h[idx] = float(np.min(uc))
            mg_h[idx] = float(np.max(g_cell))
            if float(np.min(uc)) < 0.0:
                near = (x_cell > 0.0) & (np.abs(uc) < 0.35)
                if int(np.sum(near)) >= 4:
                    sl, ic = np.polyfit(x_cell[near], uc[near], 1)
                    keff_h[idx] = abs(float(sl))
                    xh_h[idx] = float(-ic / sl)
                else:
                    keff_h[idx] = 0.0
                    xh_h[idx] = 0.0
            else:
                keff_h[idx] = 0.0
                xh_h[idx] = 0.0

        _, gc = _bi_grad(phi)
        _rec(0, phi, gc)
        sub = 10
        h_sub = dt_rk / sub
        for i in range(n_st):
            t_cur = i * dt_rk
            if kappa_G > 0.0:
                for sb in range(sub):
                    rho_t = _rho_at(t_cur + (sb + 0.5) * h_sub)
                    grad, gc = _bi_grad(phi)
                    pi_v += 0.5 * h_sub * (-(grad + kappa_G * rho_t) - damp_grav * pi_v)
                    pi_v[~end_mask] = 0.0
                    phi += h_sub * (inv_s0 * pi_v)
                    phi[~end_mask] = 0.0
                    grad, gc = _bi_grad(phi)
                    pi_v += 0.5 * h_sub * (-(grad + kappa_G * rho_t) - damp_grav * pi_v)
                    pi_v[~end_mask] = 0.0
            _rec(i + 1, phi, gc)

        return {
            "ts": ts,
            "u_hist": u_hist,
            "phi_min": pmin_h,
            "u_min": umin_h,
            "max_g": mg_h,
            "kappa_eff": keff_h,
            "x_H": xh_h,
            "u_det_min": float(np.min(u_hist[-1][x_cell >= 5.0])),
        }

    # Quick BI-saturation sweep (gravity-only, zero hardcoded metric!)
    bi_sweep_rows: list[dict[str, float]] = []
    for kG_sw in (14.0, 28.0, 42.0, 56.0, 70.0):
        gr = _evolve_gravity(kG_sw)
        bi_sweep_rows.append(
            {
                "kappa_G": kG_sw,
                "phi_min_end": float(gr["phi_min"][-1]),  # type: ignore[index]
                "u_min_end": float(gr["u_min"][-1]),  # type: ignore[index]
                "max_g_peak": float(np.max(gr["max_g"])),  # type: ignore[arg-type]
                "max_g_ratio": float(np.max(gr["max_g"])) / g_max,  # type: ignore[arg-type]
                "x_H_end": float(gr["x_H"][-1]),  # type: ignore[index]
                "kappa_eff_end": float(gr["kappa_eff"][-1]),  # type: ignore[index]
            }
        )

    def _run_probe_rk4(u_hist: np.ndarray, n_steps_override: int | None = None) -> tuple[np.ndarray, float]:
        X = X0.copy()
        n_rk = (u_hist.shape[0] - 1) if n_steps_override is None else int(n_steps_override)
        for i in range(n_rk - 1, -1, -1):
            u_hi = u_hist[i + 1]
            u_lo = u_hist[i]
            u_mid = 0.5 * (u_hi + u_lo)
            k1 = _rhs_fast(u_hi, X)
            k2 = _rhs_fast(u_mid, X + 0.5 * dt_rk * k1)
            k3 = _rhs_fast(u_mid, X + 0.5 * dt_rk * k2)
            k4 = _rhs_fast(u_lo, X + dt_rk * k3)
            X += (dt_rk / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        psi_0 = X[:, :m_col] + 1j * X[:, m_col:]
        pe_0, po_0 = _raw_to_ortho(psi_0)
        nrm_init = np.sqrt(norm2)
        nrm_fin = np.sqrt(np.sum(np.abs(pe_0) ** 2, axis=0) + np.sum(np.abs(po_0) ** 2, axis=0))
        unit_err = float(np.max(np.abs(nrm_fin - nrm_init)))
        dn = np.maximum(hawk.proj_neg_norm2(pe_0, po_0), 0.0) / norm2
        return dn, unit_err

    regimes: dict[str, dict[str, object]] = {}
    for lbl, kG in (("Flat", 0.0), ("SubCrit", 14.0), ("SuperCrit", 42.0)):
        gr = _evolve_gravity(kG)
        u_hist: np.ndarray = gr["u_hist"]  # type: ignore[assignment]
        if lbl == "Flat":
            # Exact full-T unitary flat propagation + 20-step RK4 consistency check
            be, bo = hawk.apply_prop_eo(hawk.pack0, probes["phi_e"], probes["phi_o"], T_tot, sign=1.0)  # type: ignore[arg-type]
            dn_ex = np.maximum(hawk.proj_neg_norm2(be, bo), 0.0) / norm2
            dn_rk, unit_err = _run_probe_rk4(u_hist, n_steps_override=20)
            dn = dn_ex
            assert float(np.max(np.abs(dn_rk))) < 1e-12
        else:
            dn, unit_err = _run_probe_rk4(u_hist)

        N_out = float(np.sum(dn))
        E_out = float(np.sum(ew * dn))
        keff_end = float(gr["kappa_eff"][-1])  # type: ignore[index]
        fit_info: dict[str, float] = {
            "T_free": 0.0,
            "A_free": 0.0,
            "R2_free": 0.0,
            "T_chiral": 0.0,
            "R2_chiral": 0.0,
            "T_H_eff": keff_end / (2.0 * math.pi),
        }
        if keff_end > 0.05:
            pf, _ = curve_fit(
                _fermi_dirac, ew, dn, p0=[0.5, keff_end / (2.0 * math.pi)], bounds=([0.01, 1e-3], [3.0, 5.0])
            )
            fit_info["A_free"] = float(pf[0])
            fit_info["T_free"] = float(pf[1])
            fit_info["R2_free"] = _r2_score(dn, _fermi_dirac(ew, pf[0], pf[1]))
            pc, _ = curve_fit(
                lambda e_v, T_v: _fermi_dirac(e_v, 0.5, T_v),
                ew,
                dn,
                p0=[keff_end / (2.0 * math.pi)],
                bounds=(1e-3, 5.0),
            )
            fit_info["T_chiral"] = float(pc[0])
            fit_info["R2_chiral"] = _r2_score(dn, _fermi_dirac(ew, 0.5, pc[0]))

        regimes[lbl] = {
            "kappa_G": kG,
            "ts": gr["ts"],
            "phi_min": gr["phi_min"],
            "u_min": gr["u_min"],
            "max_g": gr["max_g"],
            "kappa_eff": gr["kappa_eff"],
            "x_H_end": float(gr["x_H"][-1]),  # type: ignore[index]
            "u_det_min": float(gr["u_det_min"]),
            "unit_err": unit_err,
            "dn": dn,
            "N_out": N_out,
            "E_out": E_out,
            **fit_info,
        }

    return {
        "N_counts": (N0, N1, N2, N3),
        "face_components": int(bar.face_components),
        "align_m1_err": align_m1,
        "align_m2_err": align_m2,
        "n_probes": int(m_col),
        "ew": ew,
        "g_max": float(g_max),
        "mu_scr": float(mu_scr),
        "regimes": regimes,
        "bi_sweep_rows": bi_sweep_rows,
        "turnon_ratio_N": float(regimes["SuperCrit"]["N_out"]) / max(float(regimes["SubCrit"]["N_out"]), 1e-18),
        "turnon_ratio_E": float(regimes["SuperCrit"]["E_out"]) / max(float(regimes["SubCrit"]["E_out"]), 1e-18),
        "runtime_s": float(time.perf_counter() - t0),
    }
