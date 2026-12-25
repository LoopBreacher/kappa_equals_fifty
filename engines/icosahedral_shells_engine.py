r"""Hybrid-Whitney Engine: 3D AKN Quasicrystal vs. Matched Cubic Hybrid-Whitney Polyhedral Shells (Exp I1-I4).

Strict isolation & scope notes:
- Does NOT modify any tracked repository file or any existing Pillar 1-7 repository files.
- Imports ``PrunedWhitneyAKNComplex``, ``_gl_w1_weights``, ``CoupledSemiclassicalAKNEngine``,
  and ``_build_sparse_cell_map`` strictly read-only.
- Zero FFT libraries or FFT routines anywhere (AST-audited by the benchmark runner).
- Implements:
  1. ``MatchedCubicWhitneyBall``: exact volume-matched, vertex-centered 3D Cubic 4-form
     Hybrid-Whitney complex with exact nilpotent coboundaries, exact trilinear Whitney
     mass matrices, and real-symmetric S-frame Kahler-Dirac operator.
  2. ``AKNHybridComplexWrapper``: unified wrapper around ``PrunedWhitneyAKNComplex`` and
     ``CoupledSemiclassicalAKNEngine`` with native polyhedral shell verification.
  3. Exact polyhedral & Mackay-transformation cluster generators:
     regular 20-core dodecahedron, 1-parameter Mackay path (icosahedron <-> cuboctahedron),
     13-core centered Mackay vs. FCC cluster, and 5-core pentagon around native u5.
  4. Shell-wise SVD orthogonalized spherical-harmonic l-classifier (l = 0, 1, 2, 3),
     0-form Hybrid-Whitney Schrodinger solver, and multi-window M-Gram-Schmidt
     shift-invert real-symmetric Kahler-Dirac eigensolver.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import bmat, block_diag, coo_matrix, csc_matrix, csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, eigsh, splu

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engines.coupled_semiclassical_akn import (  # noqa: E402
    CoupledSemiclassicalAKNEngine,
    _build_sparse_cell_map,
)
from engines.whitney_hodge_akn import (  # noqa: E402
    PrunedWhitneyAKNComplex,
    _gl_w1_weights,
)

PHI: float = 0.5 * (1.0 + math.sqrt(5.0))


def dodecahedron_20_vertices(R_circ: float) -> np.ndarray:
    """Return the 20 vertices of the regular dodecahedron aligned with AKN's native shell.

    Vertices are the 8 cube corners ``(+-1, +-1, +-1)`` followed by the 12 cyclic
    golden permutations ``(0, +-phi, +-1/phi)``, ``(+-1/phi, 0, +-phi)``,
    ``(+-phi, +-1/phi, 0)``, scaled to circumradius ``R_circ``
    (edge length ``2 * R_circ / (sqrt(3) * phi)``).
    """
    pts: list[list[float]] = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                pts.append([sx, sy, sz])
    inv_phi = 1.0 / PHI
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            pts.append([0.0, s1 * PHI, s2 * inv_phi])
            pts.append([s2 * inv_phi, 0.0, s1 * PHI])
            pts.append([s1 * PHI, s2 * inv_phi, 0.0])
    arr = np.asarray(pts, dtype=np.float64)
    arr *= float(R_circ) / float(np.linalg.norm(arr[0]))
    return arr


def mackay_12_vertices(tau: float, R_circ: float) -> np.ndarray:
    """Return 12 vertices along the 1-parameter Mackay path ``tau in [0, 1]``.

    Sets ``s(tau) = phi - tau * (phi - 1)`` and takes cyclic permutations
    ``(0, +-1, +-s)``, ``(+-s, 0, +-1)``, ``(+-1, +-s, 0)``, normalized to ``R_circ``:
    - ``tau = 0.0`` -> regular icosahedron (``I_h``, 30 edges, aligned with ``B_par``)
    - ``tau = 1.0`` -> regular cuboctahedron (``O_h``, 24 edges)
    """
    s = PHI - float(tau) * (PHI - 1.0)
    pts: list[list[float]] = []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            pts.append([0.0, s1, s2 * s])
            pts.append([s2 * s, 0.0, s1])
            pts.append([s1, s2 * s, 0.0])
    arr = np.asarray(pts, dtype=np.float64)
    arr *= float(R_circ) / float(np.linalg.norm(arr[0]))
    return arr


def mackay_13_vertices(tau: float, R_circ: float) -> np.ndarray:
    """Return centered 13-core cluster: origin + ``mackay_12_vertices(tau, R_circ)``."""
    return np.vstack([np.zeros((1, 3), dtype=np.float64), mackay_12_vertices(tau, R_circ)])


def pentagon_5_vertices(
    R_pent: float,
    rot_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return regular pentagon in the plane perpendicular to native 5-fold axis ``u5``."""
    u5 = np.array([0.0, 1.0, PHI], dtype=np.float64) / math.sqrt(1.0 + PHI * PHI)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e1 = ref - float(np.dot(ref, u5)) * u5
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(u5, e1)
    e2 /= float(np.linalg.norm(e2))
    ang = math.radians(float(rot_deg)) + np.arange(5, dtype=np.float64) * (2.0 * math.pi / 5.0)
    centers = float(R_pent) * (np.cos(ang)[:, None] * e1[None, :] + np.sin(ang)[:, None] * e2[None, :])
    return centers, u5, e1, e2


def count_shortest_edges(pts: np.ndarray, rtol: float = 1e-3) -> tuple[int, float]:
    """Return ``(n_edges, d_edge)`` counting pairs at the shortest non-zero distance."""
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    nz = dmat[dmat > 1e-9]
    d_edge = float(np.min(nz))
    n_edges = int(np.sum(np.abs(dmat - d_edge) <= rtol * d_edge)) // 2
    return n_edges, d_edge


def smooth_multicore_mass(
    cell_ctr: np.ndarray,
    centers: np.ndarray | list[tuple[float, float, float]],
    r_core: float,
    M_bulk: float,
    w: float,
) -> tuple[np.ndarray, list[int]]:
    """Construct smooth multi-core defect mass ``m_c = M_bulk * (2 * prod(1 - f_k) - 1)``."""
    ctrs = np.asarray(centers, dtype=np.float64)
    om = np.ones(len(cell_ctr), dtype=np.float64)
    neg_counts: list[int] = []
    rf = float(r_core)
    wf = float(w)
    for k in range(len(ctrs)):
        d = np.linalg.norm(cell_ctr - ctrs[k][None, :], axis=1)
        fk = 0.5 * (1.0 - np.tanh((d - rf) / wf))
        neg_counts.append(int(np.sum(fk > 0.5)))
        om *= 1.0 - fk
    m_c = float(M_bulk) * (2.0 * om - 1.0)
    return m_c, neg_counts


class MatchedCubicWhitneyBall:
    r"""Volume-matched, vertex-centered 3D Cubic 4-form Hybrid-Whitney ball complex.

    Shares central vertex ``(0, 0, 0)``, exact ``O_h`` point symmetry, exact nilpotent
    coboundaries (``d1 d0 = 0``, ``d2 d1 = 0``), Euler characteristic ``chi = 1``,
    exact trilinear Whitney ``M1`` / ``M2`` mass matrices, and the exact real-symmetric
    ``S = diag(I_0, i I_1, -I_2, -i I_3)`` Kahler-Dirac defect operator.
    """

    def __init__(self, R_phys: float, a_cub: float) -> None:
        t0 = time.perf_counter()
        self.R_phys: float = float(R_phys)
        self.a: float = float(a_cub)
        a = self.a
        vol = a ** 3

        m = int(math.ceil(self.R_phys / a)) + 1
        cells: list[tuple[int, int, int]] = []
        for ix in range(-m, m):
            cx_v = (ix + 0.5) * a
            for iy in range(-m, m):
                cy_v = (iy + 0.5) * a
                for iz in range(-m, m):
                    cz_v = (iz + 0.5) * a
                    if cx_v * cx_v + cy_v * cy_v + cz_v * cz_v <= self.R_phys * self.R_phys:
                        cells.append((ix, iy, iz))

        vmap: dict[tuple[int, int, int], int] = {}
        emap: dict[tuple[int, int, int, int], int] = {}
        fmap: dict[tuple[int, int, int, int], int] = {}
        for ix, iy, iz in cells:
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        vmap.setdefault((ix + dx, iy + dy, iz + dz), len(vmap))
            for dy in (0, 1):
                for dz in (0, 1):
                    emap.setdefault((0, ix, iy + dy, iz + dz), len(emap))
            for dx in (0, 1):
                for dz in (0, 1):
                    emap.setdefault((1, ix + dx, iy, iz + dz), len(emap))
            for dx in (0, 1):
                for dy in (0, 1):
                    emap.setdefault((2, ix + dx, iy + dy, iz), len(emap))
            for dx in (0, 1):
                fmap.setdefault((0, ix + dx, iy, iz), len(fmap))
            for dy in (0, 1):
                fmap.setdefault((1, ix, iy + dy, iz), len(fmap))
            for dz in (0, 1):
                fmap.setdefault((2, ix, iy, iz + dz), len(fmap))

        self.N0: int = len(vmap)
        self.N1: int = len(emap)
        self.N2: int = len(fmap)
        self.N3: int = len(cells)
        self.N_tot: int = self.N0 + self.N1 + self.N2 + self.N3

        pos0 = np.zeros((self.N0, 3), dtype=np.float64)
        for (ix, iy, iz), idx in vmap.items():
            pos0[idx] = (ix * a, iy * a, iz * a)
        self.pos0: np.ndarray = pos0
        self.cell_ctr: np.ndarray = (
            np.asarray([[ix + 0.5, iy + 0.5, iz + 0.5] for ix, iy, iz in cells], dtype=np.float64) * a
        )
        self.cell_vols: np.ndarray = np.full(self.N3, vol, dtype=np.float64)
        self.V_tot: float = float(self.N3 * vol)

        # d0 and unit-scaled edge vectors for constant-field M1 identity
        r0: list[int] = []
        c0: list[int] = []
        v0: list[float] = []
        self.evec_const: np.ndarray = np.zeros((self.N1, 3), dtype=np.float64)
        for (ax, ix, iy, iz), eid in emap.items():
            u = vmap[(ix, iy, iz)]
            v = vmap[(ix + (ax == 0), iy + (ax == 1), iz + (ax == 2))]
            r0.extend((eid, eid))
            c0.extend((u, v))
            v0.extend((-1.0, 1.0))
            self.evec_const[eid, ax] = a
        self.d0: csc_matrix = coo_matrix((v0, (r0, c0)), shape=(self.N1, self.N0)).tocsc()

        # d1 with face orientations matching AKN convention:
        # ax=0 (yz, axes 1<2, normal +x), ax=1 (xz, axes 0<2, normal -y), ax=2 (xy, axes 0<1, normal +z)
        r1: list[int] = []
        c1: list[int] = []
        v1: list[float] = []
        self.fvec_const: np.ndarray = np.zeros((self.N2, 3), dtype=np.float64)
        for (ax, ix, iy, iz), fid in fmap.items():
            if ax == 0:
                es = (
                    emap[(1, ix, iy, iz)],
                    emap[(2, ix, iy + 1, iz)],
                    emap[(1, ix, iy, iz + 1)],
                    emap[(2, ix, iy, iz)],
                )
                self.fvec_const[fid, 0] = a * a
            elif ax == 1:
                es = (
                    emap[(0, ix, iy, iz)],
                    emap[(2, ix + 1, iy, iz)],
                    emap[(0, ix, iy, iz + 1)],
                    emap[(2, ix, iy, iz)],
                )
                self.fvec_const[fid, 1] = -a * a
            else:
                es = (
                    emap[(0, ix, iy, iz)],
                    emap[(1, ix + 1, iy, iz)],
                    emap[(0, ix, iy + 1, iz)],
                    emap[(1, ix, iy, iz)],
                )
                self.fvec_const[fid, 2] = a * a
            r1.extend((fid, fid, fid, fid))
            c1.extend(es)
            v1.extend((1.0, 1.0, -1.0, -1.0))
        self.d1: csc_matrix = coo_matrix((v1, (r1, c1)), shape=(self.N2, self.N1)).tocsc()

        # d2 matching face normals (+x, -y, +z) -> outward signs [-1, +1, +1, -1, -1, +1]
        r2: list[int] = []
        c2: list[int] = []
        v2: list[float] = []
        cell_vn = np.empty((self.N3, 8), dtype=np.int32)
        cell_en = np.empty((self.N3, 12), dtype=np.int32)
        cell_fn = np.empty((self.N3, 6), dtype=np.int32)
        for ic, (ix, iy, iz) in enumerate(cells):
            cell_vn[ic] = [
                vmap[(ix + dx, iy + dy, iz + dz)]
                for dx in (0, 1)
                for dy in (0, 1)
                for dz in (0, 1)
            ]
            cell_en[ic] = [
                emap[(0, ix, iy, iz)],
                emap[(0, ix, iy + 1, iz)],
                emap[(0, ix, iy, iz + 1)],
                emap[(0, ix, iy + 1, iz + 1)],
                emap[(1, ix, iy, iz)],
                emap[(1, ix + 1, iy, iz)],
                emap[(1, ix, iy, iz + 1)],
                emap[(1, ix + 1, iy, iz + 1)],
                emap[(2, ix, iy, iz)],
                emap[(2, ix + 1, iy, iz)],
                emap[(2, ix, iy + 1, iz)],
                emap[(2, ix + 1, iy + 1, iz)],
            ]
            fs = (
                fmap[(0, ix, iy, iz)],
                fmap[(0, ix + 1, iy, iz)],
                fmap[(1, ix, iy, iz)],
                fmap[(1, ix, iy + 1, iz)],
                fmap[(2, ix, iy, iz)],
                fmap[(2, ix, iy, iz + 1)],
            )
            cell_fn[ic] = fs
            r2.extend((ic, ic, ic, ic, ic, ic))
            c2.extend(fs)
            v2.extend((-1.0, 1.0, 1.0, -1.0, -1.0, 1.0))
        self.d2: csc_matrix = coo_matrix((v2, (r2, c2)), shape=(self.N3, self.N2)).tocsc()
        self.cell_vn: np.ndarray = cell_vn
        self.cell_en: np.ndarray = cell_en
        self.cell_fn: np.ndarray = cell_fn

        # Exact trilinear Whitney mass matrices on cubes of side a
        loc_m1 = np.zeros((12, 12), dtype=np.float64)
        g_inv = np.eye(3, dtype=np.float64) / (a * a)
        for W in _gl_w1_weights():
            loc_m1 += (0.125 * vol) * (W @ g_inv @ W.T)
        loc_m1 = 0.5 * (loc_m1 + loc_m1.T)

        m1d = np.array([[1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0]], dtype=np.float64)
        s_face = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float64)
        loc_m2 = np.zeros((6, 6), dtype=np.float64)
        for k in range(3):
            loc_m2[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] = (a * a / vol) * m1d
        loc_m2 = loc_m2 * np.outer(s_face, s_face)
        loc_m2 = 0.5 * (loc_m2 + loc_m2.T)

        self.M0_S: csr_matrix = coo_matrix(
            (
                np.full(8 * self.N3, 0.125 * vol, dtype=np.float64),
                (cell_vn.ravel(), np.repeat(np.arange(self.N3, dtype=np.int32), 8)),
            ),
            shape=(self.N0, self.N3),
        ).tocsr()
        self.s0: np.ndarray = np.asarray(self.M0_S @ np.ones(self.N3, dtype=np.float64)).ravel()
        self.s3: np.ndarray = np.full(self.N3, 1.0 / vol, dtype=np.float64)

        self.M1_tpl, self.S1_map = _build_sparse_cell_map(
            self.N1, cell_en, np.broadcast_to(loc_m1, (self.N3, 12, 12)).copy()
        )
        self.M2_tpl, self.S2_map = _build_sparse_cell_map(
            self.N2, cell_fn, np.broadcast_to(loc_m2, (self.N3, 6, 6)).copy()
        )
        m1 = self.M1_tpl.copy()
        m1.data = self.S1_map @ np.ones(self.N3, dtype=np.float64)
        self.M1: csc_matrix = m1.tocsc()
        m2 = self.M2_tpl.copy()
        m2.data = self.S2_map @ np.ones(self.N3, dtype=np.float64)
        self.M2: csc_matrix = m2.tocsc()

        self.L0: csc_matrix = (self.d0.T @ self.M1 @ self.d0).tocsc()
        self.D_csr: csr_matrix = bmat(
            [
                [csc_matrix((self.N0, self.N0)), None, None, None],
                [self.d0, None, None, None],
                [None, self.d1, None, None],
                [None, None, self.d2, csc_matrix((self.N3, self.N3))],
            ],
            format="csr",
        )
        self.M_flat: csc_matrix = block_diag(
            [diags(self.s0), self.M1, self.M2, diags(self.s3)], format="csc"
        )
        self.D_kin_r: csc_matrix = (self.M_flat @ self.D_csr + self.D_csr.T @ self.M_flat).tocsc()
        self.S_phase: np.ndarray = np.concatenate(
            [
                np.ones(self.N0, dtype=np.complex128),
                1j * np.ones(self.N1, dtype=np.complex128),
                -np.ones(self.N2, dtype=np.complex128),
                -1j * np.ones(self.N3, dtype=np.complex128),
            ]
        )
        self.build_s: float = float(time.perf_counter() - t0)

    def build_H_real(self, m_c: np.ndarray) -> csc_matrix:
        """Assemble real-symmetric transformed Kahler-Dirac operator ``S^dag H_M[m_c] S``."""
        m = np.asarray(m_c, dtype=np.float64)
        m0 = self.M0_S @ m
        m1 = self.M1_tpl.copy()
        m1.data = -(self.S1_map @ m)
        m2 = self.M2_tpl.copy()
        m2.data = self.S2_map @ m
        m3 = -(self.s3 * m)
        m_blk = block_diag([diags(m0), m1, m2, diags(m3)], format="csc")
        return (self.D_kin_r + m_blk).tocsc()

    def audit_invariants(self) -> dict[str, float]:
        """Assert exact nilpotency, Euler chi=1, Whitney constant fields, and S-transform."""
        d1d0 = self.d1 @ self.d0
        d1d0.eliminate_zeros()
        d2d1 = self.d2 @ self.d1
        d2d1.eliminate_zeros()
        chi = self.N0 - self.N1 + self.N2 - self.N3
        m1_err = max(
            abs(float(self.evec_const[:, k] @ (self.M1 @ self.evec_const[:, k])) - self.V_tot) / self.V_tot
            for k in range(3)
        )
        m2_err = max(
            abs(float(self.fvec_const[:, k] @ (self.M2 @ self.fvec_const[:, k])) - self.V_tot) / self.V_tot
            for k in range(3)
        )
        h_c0 = 1j * (self.M_flat @ self.D_csr - self.D_csr.T @ self.M_flat)
        s_mat = diags(self.S_phase, format="csr")
        diff_s = s_mat.conj().T @ h_c0 @ s_mat - self.D_kin_r
        diff_s.eliminate_zeros()
        s_err = float(np.max(np.abs(diff_s.data))) if diff_s.nnz else 0.0
        has_origin = float(np.min(np.linalg.norm(self.pos0, axis=1)) < 1e-12)

        assert int(d1d0.nnz) == 0, f"Cubic d1@d0 nnz={d1d0.nnz}"
        assert int(d2d1.nnz) == 0, f"Cubic d2@d1 nnz={d2d1.nnz}"
        assert chi == 1, f"Cubic chi={chi}"
        assert m1_err < 1e-13, f"Cubic M1 const-field err={m1_err:.3e}"
        assert m2_err < 1e-13, f"Cubic M2 const-field err={m2_err:.3e}"
        assert s_err < 1e-15, f"Cubic S-transform err={s_err:.3e}"
        assert has_origin == 1.0, "Cubic ball missing central vertex (0,0,0)."

        return {
            "nnz_d1d0": float(d1d0.nnz),
            "nnz_d2d1": float(d2d1.nnz),
            "chi": float(chi),
            "M1_const_err": float(m1_err),
            "M2_const_err": float(m2_err),
            "S_transform_err": float(s_err),
            "has_origin": has_origin,
        }


class AKNHybridComplexWrapper:
    """Unified wrapper over ``PrunedWhitneyAKNComplex`` and ``CoupledSemiclassicalAKNEngine``."""

    def __init__(self, R_phys: float) -> None:
        t0 = time.perf_counter()
        self.R_phys: float = float(R_phys)
        self.cx: PrunedWhitneyAKNComplex = PrunedWhitneyAKNComplex(R_phys=self.R_phys)
        self.eng: CoupledSemiclassicalAKNEngine = CoupledSemiclassicalAKNEngine(self.cx)
        assert self.eng.geom.face_components == 1, "Expected single face-connected AKN ball."

        cx = self.cx
        self.N0, self.N1, self.N2, self.N3 = cx.N0, cx.N1, cx.N2, cx.N3
        self.N_tot: int = cx.N_tot
        self.pos0: np.ndarray = cx.pos0
        self.cell_ctr: np.ndarray = cx.cell_ctr
        self.cell_vols: np.ndarray = cx.cell_vols
        self.V_tot: float = cx.V_tot
        self.s0: np.ndarray = cx.D0.diagonal().copy()
        self.s3: np.ndarray = cx.M3.diagonal().copy()
        self.M1: csc_matrix = cx.M1
        self.M2: csc_matrix = cx.M2
        self.L0: csc_matrix = (cx.d0T @ cx.M1 @ cx.d0).tocsc()
        self.M_flat: csc_matrix = self.eng.M_flat.tocsc()
        self.D_kin_r: csc_matrix = (
            self.eng.M_flat @ self.eng.D_csr + self.eng.D_T_csr @ self.eng.M_flat
        ).tocsc()
        self.S_phase: np.ndarray = np.concatenate(
            [
                np.ones(self.N0, dtype=np.complex128),
                1j * np.ones(self.N1, dtype=np.complex128),
                -np.ones(self.N2, dtype=np.complex128),
                -1j * np.ones(self.N3, dtype=np.complex128),
            ]
        )
        self.mean_cell_vol: float = float(np.mean(1.0 / self.s3))
        self.a_equiv: float = float(self.mean_cell_vol ** (1.0 / 3.0))
        self.build_s: float = float(time.perf_counter() - t0)

    def build_H_real(self, m_c: np.ndarray) -> csc_matrix:
        """Assemble real-symmetric transformed Kahler-Dirac operator ``S^dag H_M[m_c] S``."""
        m0, m1, m2, m3 = self.eng.build_Mu_blocks(np.asarray(m_c, dtype=np.float64))
        m_blk = block_diag([diags(m0), -m1, m2, diags(-m3)], format="csc")
        return (self.D_kin_r + m_blk).tocsc()

    def audit_invariants(self) -> dict[str, float]:
        """Assert exact nilpotency, Euler chi=1, Whitney constant fields, and S-transform."""
        chi = self.N0 - self.N1 + self.N2 - self.N3
        e_const = self.cx.edge_vec
        f_const = self.cx.f_nrm * self.cx.f_area[:, None]
        m1_err = max(
            abs(float(e_const[:, k] @ (self.M1 @ e_const[:, k])) - self.V_tot) / self.V_tot
            for k in range(3)
        )
        m2_err = max(
            abs(float(f_const[:, k] @ (self.M2 @ f_const[:, k])) - self.V_tot) / self.V_tot
            for k in range(3)
        )
        h_c0 = 1j * (self.eng.M_flat @ self.eng.D_csr - self.eng.D_T_csr @ self.eng.M_flat)
        s_mat = diags(self.S_phase, format="csr")
        diff_s = s_mat.conj().T @ h_c0 @ s_mat - self.D_kin_r
        diff_s.eliminate_zeros()
        s_err = float(np.max(np.abs(diff_s.data))) if diff_s.nnz else 0.0
        has_origin = float(np.min(np.linalg.norm(self.pos0, axis=1)) < 1e-12)

        assert self.cx.nnz_d1d0 == 0 and self.cx.nnz_d2d1 == 0
        assert chi == 1, f"AKN chi={chi}"
        assert m1_err < 1e-13, f"AKN M1 const-field err={m1_err:.3e}"
        assert m2_err < 1e-13, f"AKN M2 const-field err={m2_err:.3e}"
        assert s_err < 1e-15, f"AKN S-transform err={s_err:.3e}"
        assert has_origin == 1.0, "AKN ball missing central vertex (0,0,0)."

        return {
            "nnz_d1d0": float(self.cx.nnz_d1d0),
            "nnz_d2d1": float(self.cx.nnz_d2d1),
            "chi": float(chi),
            "M1_const_err": float(m1_err),
            "M2_const_err": float(m2_err),
            "S_transform_err": float(s_err),
            "has_origin": has_origin,
        }

    def verify_native_shells(self) -> dict[str, float]:
        """Verify native AKN 12-vertex icosahedron (r=1) and 20-vertex dodecahedron (r=2.383963)."""
        r = np.linalg.norm(self.pos0, axis=1)
        p12 = self.pos0[np.abs(r - 1.0) < 1e-4]
        p20 = self.pos0[np.abs(r - 2.383963) < 1e-3]
        assert len(p12) == 12, f"Expected 12 native inner vertices, got {len(p12)}"
        assert len(p20) == 20, f"Expected 20 native dodecahedral vertices, got {len(p20)}"

        ico_ref = mackay_12_vertices(0.0, 1.0)
        dod_ref = dodecahedron_20_vertices(1.0)
        u12 = p12 / np.linalg.norm(p12, axis=1, keepdims=True)
        u20 = p20 / np.linalg.norm(p20, axis=1, keepdims=True)

        ico_err = float(np.max(1.0 - np.max(np.abs(u12 @ ico_ref.T), axis=1)))
        dod_err = float(np.max(1.0 - np.max(np.abs(u20 @ dod_ref.T), axis=1)))
        n_ico_e, d_ico = count_shortest_edges(p12)
        n_dod_e, d_dod = count_shortest_edges(p20)

        assert ico_err < 1e-12 and n_ico_e == 30
        assert dod_err < 1e-12 and n_dod_e == 30
        assert abs(d_dod - 2.383963 * 2.0 / (math.sqrt(3.0) * PHI)) < 1e-4
        return {
            "n_ico_verts": float(len(p12)),
            "n_ico_edges": float(n_ico_e),
            "ico_edge_len": d_ico,
            "ico_align_err": ico_err,
            "n_dod_verts": float(len(p20)),
            "n_dod_edges": float(n_dod_e),
            "dod_edge_len": d_dod,
            "dod_align_err": dod_err,
        }


def _real_spherical_harmonics(pos: np.ndarray) -> dict[int, np.ndarray]:
    """Return unnormalized real spherical harmonics for ``l in {0, 1, 2, 3}``."""
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    r = np.maximum(np.linalg.norm(pos, axis=1), 1e-12)
    ux, uy, uz = x / r, y / r, z / r
    return {
        0: np.column_stack([np.ones_like(r)]),
        1: np.column_stack([ux, uy, uz]),
        2: np.column_stack([ux * uy, uy * uz, uz * ux, ux * ux - uy * uy, 3.0 * uz * uz - 1.0]),
        3: np.column_stack(
            [
                uz * (5.0 * uz * uz - 3.0),
                ux * (5.0 * uz * uz - 1.0),
                uy * (5.0 * uz * uz - 1.0),
                uz * (ux * ux - uy * uy),
                ux * uy * uz,
                ux * (ux * ux - 3.0 * uy * uy),
                uy * (3.0 * ux * ux - uy * uy),
            ]
        ),
    }


def classify_spherical_harmonics(
    pos0: np.ndarray,
    s0: np.ndarray,
    vecs: np.ndarray,
    round_dec: int = 4,
) -> tuple[list[int], np.ndarray]:
    """Classify eigenvectors by shell-wise SVD-orthogonalized ``M0``-weighted ``Y_{lm}``."""
    r_rnd = np.round(np.linalg.norm(pos0, axis=1), int(round_dec))
    uniq_r = np.unique(r_rnd)
    sh = _real_spherical_harmonics(pos0)
    sw = np.sqrt(s0)

    proj: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {l: [] for l in (0, 1, 2, 3)}
    for ru in uniq_r:
        msk = r_rnd == ru
        cnt = int(np.sum(msk))
        if cnt == 1:
            proj[0].append((msk, np.ones((1, 1), dtype=np.float64)))
            continue
        q_prev = np.zeros((cnt, 0), dtype=np.float64)
        for l in (0, 1, 2, 3):
            b_mat = sh[l][msk] * sw[msk, None]
            if q_prev.shape[1] > 0:
                b_mat = b_mat - q_prev @ (q_prev.T @ b_mat)
            u_mat, s_vals, _ = np.linalg.svd(b_mat, full_matrices=False)
            keep = s_vals > 1e-9
            if np.any(keep):
                ql = u_mat[:, keep]
                proj[l].append((msk, ql))
                q_prev = np.hstack([q_prev, ql])

    cols = vecs[:, None] if vecs.ndim == 1 else vecs
    labels: list[int] = []
    weights = np.zeros((cols.shape[1], 4), dtype=np.float64)
    for j in range(cols.shape[1]):
        v = cols[:, j] * sw
        nrm = float(np.linalg.norm(v))
        if nrm < 1e-15:
            labels.append(-1)
            continue
        v /= nrm
        for l in (0, 1, 2, 3):
            wl = 0.0
            for msk, ql in proj[l]:
                coef = ql.T @ v[msk]
                wl += float(np.dot(coef, coef))
            weights[j, l] = wl
        labels.append(int(np.argmax(weights[j])))
    return labels, weights


def solve_0form_schrodinger(
    obj: AKNHybridComplexWrapper | MatchedCubicWhitneyBall,
    V_vert: np.ndarray,
    k_eig: int = 24,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve 0-form Hybrid-Whitney Schrodinger problem ``(0.5 L0 + diag(s0 V)) psi = E diag(s0) psi``."""
    h_mat = (0.5 * obj.L0 + diags(obj.s0 * np.asarray(V_vert, dtype=np.float64), format="csc")).tocsc()
    m_mat = diags(obj.s0, format="csc")
    ev, vc = eigsh(h_mat, k=int(k_eig), M=m_mat, which="SA", tol=float(tol))
    order = np.argsort(ev)
    ev = ev[order]
    vc = vc[:, order]
    for i in range(vc.shape[1]):
        nrm = math.sqrt(max(float(np.sum(obj.s0 * (vc[:, i] ** 2))), 1e-30))
        vc[:, i] /= nrm
    return ev, vc


def solve_kd_multi(
    obj: AKNHybridComplexWrapper | MatchedCubicWhitneyBall,
    m_c: np.ndarray,
    sigmas: list[float],
    ks: list[int],
    tol: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve positive real-symmetric Kahler-Dirac modes across shift-invert windows.

    Merges windows using exact ``M``-Gram-Schmidt subspace orthogonalization against
    previously kept modes within ``|E - E_j| < 3e-3`` so degenerate ``O_h`` / ``I_h``
    multiplets are never duplicated across overlapping shifts.
    """
    h_real = obj.build_H_real(m_c)
    m_flat = obj.M_flat
    n0, n1, n2 = obj.N0, obj.N1, obj.N2

    kept_e: list[float] = []
    kept_v: list[np.ndarray] = []
    kept_mv: list[np.ndarray] = []
    for sig, k_req in zip(sigmas, ks):
        lu = splu((h_real - float(sig) * m_flat).tocsc(), permc_spec="COLAMD")
        opinv = LinearOperator(h_real.shape, matvec=lu.solve, dtype=np.float64)
        ev, vc = eigsh(
            h_real,
            k=int(k_req),
            M=m_flat,
            sigma=float(sig),
            which="LM",
            OPinv=opinv,
            tol=float(tol),
        )
        for i in range(len(ev)):
            ei = float(ev[i])
            if ei <= 0.0:
                continue
            v = vc[:, i].copy()
            mv = m_flat @ v
            n0_v = math.sqrt(max(float(np.dot(v, mv)), 1e-30))
            v /= n0_v
            mv /= n0_v
            for ej, vj, mvj in zip(kept_e, kept_v, kept_mv):
                if abs(ei - ej) < 3e-3:
                    ov = float(np.dot(v, mvj))
                    v -= ov * vj
                    mv -= ov * mvj
            n_rem = math.sqrt(max(float(np.dot(v, mv)), 0.0))
            if n_rem < 0.25:
                continue
            v /= n_rem
            mv /= n_rem
            kept_e.append(ei)
            kept_v.append(v)
            kept_mv.append(mv)

    order = np.argsort(kept_e)
    ev_out = np.asarray([kept_e[i] for i in order], dtype=np.float64)
    vc_out = np.column_stack([kept_v[i] for i in order])
    f0 = np.empty(len(ev_out), dtype=np.float64)
    f1 = np.empty(len(ev_out), dtype=np.float64)
    f2 = np.empty(len(ev_out), dtype=np.float64)
    f3 = np.empty(len(ev_out), dtype=np.float64)
    for j, idx in enumerate(order):
        v = kept_v[idx]
        mv = kept_mv[idx]
        f0[j] = float(np.dot(v[:n0], mv[:n0]))
        f1[j] = float(np.dot(v[n0 : n0 + n1], mv[n0 : n0 + n1]))
        f2[j] = float(np.dot(v[n0 + n1 : n0 + n1 + n2], mv[n0 + n1 : n0 + n1 + n2]))
        f3[j] = float(np.dot(v[n0 + n1 + n2 :], mv[n0 + n1 + n2 :]))
    return ev_out, vc_out, f0, f1, f2, f3


def analyze_multiplet_spread(evals: np.ndarray, ref_e0: float) -> dict[str, float]:
    """Compute exact absolute and fractional multiplet spread relative to ``ref_e0``."""
    arr = np.asarray(evals, dtype=np.float64)
    e_min = float(np.min(arr))
    e_max = float(np.max(arr))
    e_mean = float(np.mean(arr))
    abs_sp = e_max - e_min
    denom = max(abs(e_mean - float(ref_e0)), 1e-30)
    return {
        "e_min": e_min,
        "e_max": e_max,
        "e_mean": e_mean,
        "abs_spread": abs_sp,
        "frac_spread": abs_sp / denom,
    }
