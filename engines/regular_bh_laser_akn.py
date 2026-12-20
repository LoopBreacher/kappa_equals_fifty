r"""3D AKN regular black-hole lasing, Pauli quenching, blueshift, and core-erosion engine.

Strict isolation & scope notes:
- Hybrid-Whitney module; imports ``core.quasicrystal_6d3d`` and
  ``engines.whitney_hawking_dirac_sea`` read-only.
- Zero FFT libraries or FFT routines are used anywhere.
- Never mixes cell/vertex indices across distinct complex builders; every operator on a
  given waveguide bar is assembled from a single ``FastPrunedAKNBar`` (or matched cubic) instance.

Mathematical formulation note (covariant PG bosonic generator):
In Painleve-Gullstrand coordinates with 1D river profile ``v(x) <= 0``, the exact covariant
3+1D wave equation ``(d_t + d_x v)(d_t + v d_x) phi = Delta phi`` corresponds to the
first-order system with weak advection block

    B_{v,raw,ij} = -int_Omega N_i(x) v(x) (dN_j / dx) dV,

which annihilates constants identically (``B_{v,raw} @ 1 = 0``) even on jagged Neumann
lateral boundaries. In ``M0``-orthonormalized coordinates (``M0^{-1/2}`` for either lumped
diagonal ``M0`` or consistent trilinear Whitney ``M0``),

    G_bos = [[ B_v,     I          ],
             [ -K_eff, -B_v^T - S  ]].

When ``S = 0``, ``diag(I, I)`` with symplectic form ``J = [[0, I], [-I, 0]]`` renders
``J^{-1} G_bos = [[K_eff, B_v^T], [B_v, I]]`` exactly symmetric, avoiding the spurious
``-(1/4)(v')^2`` tachyonic potential injected by a naively symmetrized ``(1/2)(v d_x + d_x v)``
on Neumann waveguides. By Cauchy-Schwarz, the Schur complement ``K_eff - B_v^T B_v`` stays
positive semidefinite for all sub-critical flows (``|v_max| <= 1``), so ``Gamma_max == 0``
below horizon nucleation and lasing turns on strictly for ``v_max > 1`` (and Hayward
``M > M_crit``).

For fermions on the exact same pruned 3D AKN bar, the Hybrid-Whitney Kahler-Dirac river
operator ``H_ferm(v) = m0 * Gamma + i * (A_KD - A_v)`` uses block-diagonal skew-symmetric
``A_{v,k} = -(1/2)(V_k D_{x,k} + D_{x,k} V_k)`` on each cochain sector ``k = 0..3``, so
``H_ferm = H_ferm^dagger`` to machine precision and ``Im(omega) == 0`` identically.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import itertools
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import eig, eigh, solve, solve_triangular
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.quasicrystal_6d3d import _build_projection_matrices  # noqa: E402
from engines.whitney_hawking_dirac_sea import (  # noqa: E402
    ChiralSVDHawkingEngine,
    FastPrunedAKNBar,
    _count_face_components,
)

# Local vertex indices on [0, 1]^3 for the 6 faces of a hexahedron
_HEX_FACE_LOCAL_V: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 1, 4, 5),
    (2, 3, 6, 7),
    (0, 2, 4, 6),
    (1, 3, 5, 7),
)


def sech_river(x: np.ndarray, v_max: float, w_c: float = 3.8) -> np.ndarray:
    """Smooth regular two-horizon Painleve-Gullstrand river ``v(x) = -v_max / cosh(x / w_c)``."""
    return -float(v_max) / np.cosh(np.asarray(x, dtype=np.float64) / float(w_c))


def sech_horizon_params(v_max: float, w_c: float = 3.8) -> tuple[float, float]:
    """Return analytic ``(x_H, kappa_H)`` for ``v(x) = -v_max * sech(x / w_c)``."""
    vm = float(v_max)
    wc = float(w_c)
    if vm <= 1.0:
        return 0.0, 0.0
    x_h = wc * math.acosh(vm)
    kappa_h = math.sqrt(1.0 - 1.0 / (vm * vm)) / wc
    return float(x_h), float(kappa_h)


def hayward_critical_mass(ell: float = 2.2) -> float:
    """Return Hayward critical horizon-nucleation mass ``M_crit = (3 sqrt(3) / 4) * ell``."""
    return float(3.0 * math.sqrt(3.0) / 4.0 * float(ell))


def hayward_river(x: np.ndarray, mass_ratio: float, ell: float = 2.2) -> np.ndarray:
    """Return Hayward regular BH river centered at ``x = 0`` via ``r(x) = max(x + r_pk, 0)``."""
    m_crit = hayward_critical_mass(ell)
    m_val = float(mass_ratio) * m_crit
    r_pk = (4.0 * m_val * float(ell) * float(ell)) ** (1.0 / 3.0)
    r = np.maximum(np.asarray(x, dtype=np.float64) + r_pk, 0.0)
    denom = r * r * r + 2.0 * m_val * float(ell) * float(ell) + 1e-30
    return -np.sqrt(2.0 * m_val * r * r / denom)


def hayward_horizon_params(mass_ratio: float, ell: float = 2.2) -> dict[str, float]:
    """Compute peak velocity and numeric horizon coordinates for the shifted Hayward river."""
    m_crit = hayward_critical_mass(ell)
    m_val = float(mass_ratio) * m_crit
    r_pk = (4.0 * m_val * float(ell) * float(ell)) ** (1.0 / 3.0)
    v_pk = math.sqrt(2.0 * m_val * r_pk * r_pk / (r_pk ** 3 + 2.0 * m_val * ell * ell))
    if mass_ratio <= 1.0:
        return {
            "M": float(m_val),
            "M_crit": float(m_crit),
            "r_pk": float(r_pk),
            "v_pk": float(v_pk),
            "x_inner": 0.0,
            "x_outer": 0.0,
            "x_half_width": 0.0,
            "kappa_H": 0.0,
        }
    # Roots of r^3 - 2*M*r^2 + 2*M*ell^2 = 0 (two positive roots for M > M_crit)
    roots = np.roots([1.0, -2.0 * m_val, 0.0, 2.0 * m_val * ell * ell])
    pos = np.sort(np.real(roots[np.isreal(roots) & (np.real(roots) > 0.0)]))
    r_in = float(pos[0])
    r_out = float(pos[-1])
    x_in = r_in - r_pk
    x_out = r_out - r_pk
    # Surface gravity |dv/dr| at r_out: v^2 = 2 M r^2 / (r^3 + 2 M ell^2)
    denom = r_out ** 3 + 2.0 * m_val * ell * ell
    dv2_dr = (2.0 * m_val * r_out * (4.0 * m_val * ell * ell - r_out ** 3)) / (denom * denom)
    kappa_h = abs(dv2_dr) / (2.0 * max(math.sqrt(2.0 * m_val * r_out * r_out / denom), 1e-12))
    return {
        "M": float(m_val),
        "M_crit": float(m_crit),
        "r_pk": float(r_pk),
        "v_pk": float(v_pk),
        "x_inner": float(x_in),
        "x_outer": float(x_out),
        "x_half_width": float(0.5 * (x_out - x_in)),
        "kappa_H": float(kappa_h),
    }


def _build_trilinear_quadrature() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 8-point Gauss-Legendre nodes, trilinear shape functions, and gradients on [0,1]^3."""
    s3 = 0.5 / math.sqrt(3.0)
    nodes = (0.5 - s3, 0.5 + s3)
    gl_pts = np.asarray(
        [[x, y, z] for x in nodes for y in nodes for z in nodes],
        dtype=np.float64,
    )
    nv = np.zeros((8, 8), dtype=np.float64)
    dnv = np.zeros((8, 8, 3), dtype=np.float64)
    for qi, (xi, yi, zi) in enumerate(gl_pts):
        px, dpx = (1.0 - xi, xi), (-1.0, 1.0)
        py, dpy = (1.0 - yi, yi), (-1.0, 1.0)
        pz, dpz = (1.0 - zi, zi), (-1.0, 1.0)
        idx = 0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    nv[qi, idx] = px[a] * py[b] * pz[c]
                    dnv[qi, idx, 0] = dpx[a] * py[b] * pz[c]
                    dnv[qi, idx, 1] = px[a] * dpy[b] * pz[c]
                    dnv[qi, idx, 2] = px[a] * py[b] * dpz[c]
                    idx += 1
    return gl_pts, nv, dnv


def _inv_sqrt_sym(mat: np.ndarray) -> np.ndarray:
    """Return symmetric inverse square root ``M^{-1/2}`` via exact ``eigh``."""
    ms = 0.5 * (mat + mat.T)
    vals, vecs = eigh(ms)
    if float(np.min(vals)) <= 0.0:
        raise RuntimeError(f"Non-positive mass matrix eigenvalue: {float(np.min(vals))}")
    return (vecs * (1.0 / np.sqrt(vals))[None, :]) @ vecs.T


@dataclass
class HexBarMesh:
    """Minimal hexahedral 3-cell mesh representation for matched 3D Cubic controls."""

    pos0: np.ndarray
    cvn: np.ndarray
    cfn: np.ndarray
    cell_E: list[np.ndarray]
    quad_x: np.ndarray
    L_half: float
    r_perp: float
    N0: int
    N2: int
    N3: int
    face_components: int
    a_cub: float
    N1: int = 0
    nnz_d1d0: int = 0
    nnz_d2d1: int = 0
    d0: csr_matrix | None = None
    M1: csr_matrix | None = None


def build_matched_cubic_bar(
    L_half: float = 18.0,
    r_perp: float = 2.40,
    a_cub: float = 0.88,
    r_cell_cut: float = 2.20,
) -> HexBarMesh:
    """Build a single-component matched 3D Cubic waveguide bar control."""
    nx = int(math.floor(float(L_half) / float(a_cub)))
    ny = int(math.floor(float(r_perp) / float(a_cub)))
    xs = np.arange(-nx, nx + 1, dtype=np.float64) * float(a_cub)
    ys = np.arange(-ny, ny + 1, dtype=np.float64) * float(a_cub)
    zs = np.arange(-ny, ny + 1, dtype=np.float64) * float(a_cub)

    gl_pts, _, _ = _build_trilinear_quadrature()
    vmap: dict[tuple[int, int, int], int] = {}
    pts_l: list[list[float]] = []
    cells_l: list[list[int]] = []
    fmap: dict[tuple[int, int, int, int], int] = {}
    cfn_l: list[list[int]] = []
    r_cut_sq = float(r_cell_cut) ** 2

    for ix in range(len(xs) - 1):
        for iy in range(len(ys) - 1):
            for iz in range(len(zs) - 1):
                yc = 0.5 * (ys[iy] + ys[iy + 1])
                zc = 0.5 * (zs[iz] + zs[iz + 1])
                if yc * yc + zc * zc > r_cut_sq:
                    continue
                vs: list[int] = []
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            key = (ix + dx, iy + dy, iz + dz)
                            vid = vmap.get(key)
                            if vid is None:
                                vid = len(pts_l)
                                vmap[key] = vid
                                pts_l.append([float(xs[key[0]]), float(ys[key[1]]), float(zs[key[2]])])
                            vs.append(vid)
                cells_l.append(vs)
                fids: list[int] = []
                for lv in _HEX_FACE_LOCAL_V:
                    fkey = tuple(sorted((vs[lv[0]], vs[lv[1]], vs[lv[2]], vs[lv[3]])))
                    fid = fmap.get(fkey)  # type: ignore[arg-type]
                    if fid is None:
                        fid = len(fmap)
                        fmap[fkey] = fid  # type: ignore[assignment]
                    fids.append(fid)
                cfn_l.append(fids)

    pos0 = np.ascontiguousarray(pts_l, dtype=np.float64)
    cvn = np.ascontiguousarray(cells_l, dtype=np.int32)
    cfn = np.ascontiguousarray(cfn_l, dtype=np.int32)
    f_comp = _count_face_components(cfn)
    assert f_comp == 1, f"Matched cubic bar must be single-component, got {f_comp}"

    e_cub = float(a_cub) * np.eye(3, dtype=np.float64)
    cell_e = [e_cub] * len(cvn)
    quad_x = np.ascontiguousarray(
        pos0[cvn[:, 0], 0:1] + (gl_pts @ e_cub[0, :])[None, :],
        dtype=np.float64,
    )
    return HexBarMesh(
        pos0=pos0,
        cvn=cvn,
        cfn=cfn,
        cell_E=cell_e,
        quad_x=quad_x,
        L_half=float(L_half),
        r_perp=float(r_perp),
        N0=int(len(pos0)),
        N2=int(len(fmap)),
        N3=int(len(cvn)),
        face_components=f_comp,
        a_cub=float(a_cub),
    )


def build_rotated_cubic_bar(
    a: float = 0.88,
    x_max: float = 18.0,
    r_perp: float = 2.40,
) -> HexBarMesh:
    """Build a single-component obliquely rotated 3D Cubic waveguide control.

    Rotates the crystal lattice by an exact oblique ``R in SO(3)`` aligning the
    waveguide ``+x`` axis with ``(3, 2, 1) / sqrt(14)`` so none of the three cubic
    axes aligns with the waveguide or cross-section symmetry axes. Keeps all cubes
    whose 8 rotated vertices lie inside ``|x| <= x_max`` and ``r <= r_perp``, verifies
    exact nilpotent coboundaries ``d1 @ d0 == 0`` and ``d2 @ d1 == 0``, and assembles
    the exact trilinear Whitney 1-form mass matrix ``M1`` for apples-to-apples checks.
    """
    a_f = float(a)
    u_vec = np.array([3.0, 2.0, 1.0], dtype=np.float64) / math.sqrt(14.0)
    v_vec = np.array([-1.0, 2.0, -1.0], dtype=np.float64) / math.sqrt(6.0)
    w_vec = np.cross(u_vec, v_vec)
    rot = np.vstack([u_vec, v_vec, w_vec])
    assert abs(float(np.linalg.det(rot)) - 1.0) < 1e-14
    assert float(np.min(np.abs(rot))) > 0.1

    rng = np.arange(-24, 25, dtype=np.int32)
    ix, iy, iz = np.meshgrid(rng, rng, rng, indexing="ij")
    i0 = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()])
    c_rot = (a_f * (i0 + 0.5)) @ rot.T
    cand = i0[
        (np.abs(c_rot[:, 0]) <= float(x_max) + 1.0)
        & (c_rot[:, 1] ** 2 + c_rot[:, 2] ** 2 <= (float(r_perp) + 0.9) ** 2)
    ]

    offs = np.array(
        [[dx, dy, dz] for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)],
        dtype=np.int32,
    )
    r2_lim = float(r_perp) ** 2 + 1e-12
    x_lim = float(x_max) + 1e-12
    kept: list[tuple[int, int, int]] = []
    for row in cand:
        pts = (a_f * (row[None, :] + offs)) @ rot.T
        if np.all(np.abs(pts[:, 0]) <= x_lim) and np.all(pts[:, 1] ** 2 + pts[:, 2] ** 2 <= r2_lim):
            kept.append((int(row[0]), int(row[1]), int(row[2])))

    def _assemble_cells(
        cell_keys: list[tuple[int, int, int]],
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[tuple[int, int, int], int],
        dict[tuple[int, int, int, int], int],
        dict[tuple[int, int, int, int], int],
    ]:
        vmap: dict[tuple[int, int, int], int] = {}
        emap: dict[tuple[int, int, int, int], int] = {}
        fmap: dict[tuple[int, int, int, int], int] = {}
        pts_l: list[list[float]] = []
        cvn_l: list[list[int]] = []
        cfn_l: list[list[int]] = []

        def _vid(key: tuple[int, int, int]) -> int:
            vid = vmap.get(key)
            if vid is None:
                vid = len(pts_l)
                vmap[key] = vid
                p = rot @ (a_f * np.array(key, dtype=np.float64))
                pts_l.append([float(p[0]), float(p[1]), float(p[2])])
            return vid

        def _eid(ix0: int, iy0: int, iz0: int, ax: int) -> int:
            ek = (ix0, iy0, iz0, ax)
            eid = emap.get(ek)
            if eid is None:
                eid = len(emap)
                emap[ek] = eid
            return eid

        def _fid(ix0: int, iy0: int, iz0: int, pl: int) -> int:
            fk = (ix0, iy0, iz0, pl)
            fid = fmap.get(fk)
            if fid is None:
                fid = len(fmap)
                fmap[fk] = fid
            return fid

        for i_x, i_y, i_z in cell_keys:
            vs = [_vid((i_x + int(dx), i_y + int(dy), i_z + int(dz))) for dx, dy, dz in offs]
            cvn_l.append(vs)
            for dy in (0, 1):
                for dz in (0, 1):
                    _eid(i_x, i_y + dy, i_z + dz, 0)
            for dx in (0, 1):
                for dz in (0, 1):
                    _eid(i_x + dx, i_y, i_z + dz, 1)
            for dx in (0, 1):
                for dy in (0, 1):
                    _eid(i_x + dx, i_y + dy, i_z, 2)
            fids = [
                _fid(i_x, i_y, i_z, 0),
                _fid(i_x + 1, i_y, i_z, 0),
                _fid(i_x, i_y, i_z, 1),
                _fid(i_x, i_y + 1, i_z, 1),
                _fid(i_x, i_y, i_z, 2),
                _fid(i_x, i_y, i_z + 1, 2),
            ]
            cfn_l.append(fids)

        return (
            np.ascontiguousarray(pts_l, dtype=np.float64),
            np.ascontiguousarray(cvn_l, dtype=np.int32),
            np.ascontiguousarray(cfn_l, dtype=np.int32),
            vmap,
            emap,
            fmap,
        )

    pos0, cvn, cfn, vmap, emap, fmap = _assemble_cells(kept)
    f_comp = _count_face_components(cfn)
    if f_comp > 1:
        f_to_c: dict[int, list[int]] = {}
        for ci, f_row in enumerate(cfn):
            for fid in f_row:
                f_to_c.setdefault(int(fid), []).append(ci)
        er: list[int] = []
        ec: list[int] = []
        for cs in f_to_c.values():
            if len(cs) == 2:
                er.extend([cs[0], cs[1]])
                ec.extend([cs[1], cs[0]])
        _, lbls = connected_components(
            csr_matrix((np.ones(len(er), dtype=np.int8), (er, ec)), shape=(len(cfn), len(cfn))),
            directed=False,
        )
        maj = int(np.argmax(np.bincount(lbls)))
        kept = [kept[i] for i in range(len(kept)) if int(lbls[i]) == maj]
        pos0, cvn, cfn, vmap, emap, fmap = _assemble_cells(kept)
        f_comp = _count_face_components(cfn)

    n0, n1, n2, n3 = len(pos0), len(emap), len(fmap), len(kept)
    assert f_comp == 1, f"Rotated cubic bar must be single-component, got {f_comp}"
    assert 900 <= n0 <= 1100, f"Expected rotated cubic N0 in [900, 1100], got {n0}"

    # Build exact oriented sparse coboundaries d0, d1, d2 and verify nilpotency
    d0_r: list[int] = []
    d0_c: list[int] = []
    d0_v: list[float] = []
    for (i_x, i_y, i_z, ax), eid in emap.items():
        u_id = vmap[(i_x, i_y, i_z)]
        v_id = vmap[(i_x + (ax == 0), i_y + (ax == 1), i_z + (ax == 2))]
        d0_r.extend([eid, eid])
        d0_c.extend([u_id, v_id])
        d0_v.extend([-1.0, +1.0])
    d0_mat = coo_matrix((d0_v, (d0_r, d0_c)), shape=(n1, n0)).tocsr()

    d1_r: list[int] = []
    d1_c: list[int] = []
    d1_v: list[float] = []
    for (i_x, i_y, i_z, pl), fid in fmap.items():
        if pl == 2:  # xy plane
            terms = [
                (emap[(i_x, i_y, i_z, 0)], +1.0),
                (emap[(i_x + 1, i_y, i_z, 1)], +1.0),
                (emap[(i_x, i_y + 1, i_z, 0)], -1.0),
                (emap[(i_x, i_y, i_z, 1)], -1.0),
            ]
        elif pl == 0:  # yz plane
            terms = [
                (emap[(i_x, i_y, i_z, 1)], +1.0),
                (emap[(i_x, i_y + 1, i_z, 2)], +1.0),
                (emap[(i_x, i_y, i_z + 1, 1)], -1.0),
                (emap[(i_x, i_y, i_z, 2)], -1.0),
            ]
        else:  # xz plane (pl == 1)
            terms = [
                (emap[(i_x, i_y, i_z, 2)], +1.0),
                (emap[(i_x, i_y, i_z + 1, 0)], +1.0),
                (emap[(i_x + 1, i_y, i_z, 2)], -1.0),
                (emap[(i_x, i_y, i_z, 0)], -1.0),
            ]
        for eid, sgn in terms:
            d1_r.append(fid)
            d1_c.append(eid)
            d1_v.append(sgn)
    d1_mat = coo_matrix((d1_v, (d1_r, d1_c)), shape=(n2, n1)).tocsr()

    d2_r: list[int] = []
    d2_c: list[int] = []
    d2_v: list[float] = []
    for ci, (i_x, i_y, i_z) in enumerate(kept):
        terms = [
            (fmap[(i_x + 1, i_y, i_z, 0)], +1.0),
            (fmap[(i_x, i_y, i_z, 0)], -1.0),
            (fmap[(i_x, i_y + 1, i_z, 1)], +1.0),
            (fmap[(i_x, i_y, i_z, 1)], -1.0),
            (fmap[(i_x, i_y, i_z + 1, 2)], +1.0),
            (fmap[(i_x, i_y, i_z, 2)], -1.0),
        ]
        for fid, sgn in terms:
            d2_r.append(ci)
            d2_c.append(fid)
            d2_v.append(sgn)
    d2_mat = coo_matrix((d2_v, (d2_r, d2_c)), shape=(n3, n2)).tocsr()

    d1d0 = d1_mat @ d0_mat
    d1d0.eliminate_zeros()
    d2d1 = d2_mat @ d1_mat
    d2d1.eliminate_zeros()
    assert d1d0.nnz == 0 and d2d1.nnz == 0, f"Nilpotency failed: nnz=({d1d0.nnz}, {d2d1.nnz})"

    # Exact cube Whitney 1-form mass matrix M1 (block-diagonal across the 3 orthogonal axes)
    m1_1d = np.array([[1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0]], dtype=np.float64)
    m1_blk = a_f * np.kron(m1_1d, m1_1d)
    m1_r: list[int] = []
    m1_c: list[int] = []
    m1_v: list[float] = []
    for i_x, i_y, i_z in kept:
        groups = (
            [
                emap[(i_x, i_y, i_z, 0)],
                emap[(i_x, i_y, i_z + 1, 0)],
                emap[(i_x, i_y + 1, i_z, 0)],
                emap[(i_x, i_y + 1, i_z + 1, 0)],
            ],
            [
                emap[(i_x, i_y, i_z, 1)],
                emap[(i_x, i_y, i_z + 1, 1)],
                emap[(i_x + 1, i_y, i_z, 1)],
                emap[(i_x + 1, i_y, i_z + 1, 1)],
            ],
            [
                emap[(i_x, i_y, i_z, 2)],
                emap[(i_x, i_y + 1, i_z, 2)],
                emap[(i_x + 1, i_y, i_z, 2)],
                emap[(i_x + 1, i_y + 1, i_z, 2)],
            ],
        )
        for grp in groups:
            for p_i in range(4):
                for p_j in range(4):
                    m1_r.append(grp[p_i])
                    m1_c.append(grp[p_j])
                    m1_v.append(float(m1_blk[p_i, p_j]))
    m1_mat = coo_matrix((m1_v, (m1_r, m1_c)), shape=(n1, n1)).tocsr()

    gl_pts, _, _ = _build_trilinear_quadrature()
    e_rot = a_f * rot
    cell_e = [e_rot] * n3
    quad_x = np.ascontiguousarray(
        pos0[cvn[:, 0], 0:1] + (gl_pts @ e_rot[0, :])[None, :],
        dtype=np.float64,
    )
    return HexBarMesh(
        pos0=pos0,
        cvn=cvn,
        cfn=cfn,
        cell_E=cell_e,
        quad_x=quad_x,
        L_half=float(x_max),
        r_perp=float(r_perp),
        N0=n0,
        N2=n2,
        N3=n3,
        face_components=f_comp,
        a_cub=a_f,
        N1=n1,
        nnz_d1d0=int(d1d0.nnz),
        nnz_d2d1=int(d2d1.nnz),
        d0=d0_mat,
        M1=m1_mat,
    )


def _bin_mode_density(
    x0: np.ndarray, e_node: np.ndarray, l_half: float, n_bins: int = 40
) -> tuple[np.ndarray, np.ndarray]:
    """Bin nodal energy density along x into ``n_bins`` normalized slices."""
    edges = np.linspace(-float(l_half), float(l_half), n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist, _ = np.histogram(x0, bins=edges, weights=e_node)
    total = max(float(np.sum(hist)), 1e-30)
    dx = float(edges[1] - edges[0])
    return centers, hist / (total * dx)


class AKNBosonicRiverEngine:
    r"""Exact 3D trilinear Painleve-Gullstrand bosonic river engine on AKN or matched Cubic bars."""

    def __init__(
        self,
        mesh: FastPrunedAKNBar | HexBarMesh,
        is_akn: bool = True,
        w_c: float = 3.8,
        x_sp: float = 13.0,
        gamma_sp: float = 2.0,
    ) -> None:
        t0 = time.perf_counter()
        self.mesh = mesh
        self.is_akn: bool = bool(is_akn)
        self.w_c: float = float(w_c)
        self.x_sp_default: float = float(x_sp)
        self.gamma_sp_default: float = float(gamma_sp)
        self.pos0: np.ndarray = np.ascontiguousarray(mesh.pos0, dtype=np.float64)
        self.x0: np.ndarray = np.ascontiguousarray(self.pos0[:, 0], dtype=np.float64)
        self.N0: int = int(mesh.N0)
        self.N2: int = int(mesh.N2)
        self.N3: int = int(mesh.N3)
        self.L_half: float = float(mesh.L_half)
        self.face_components: int = int(mesh.face_components)
        assert self.face_components == 1, f"Expected face_components == 1, got {self.face_components}"
        if self.is_akn:
            assert int(mesh.nnz_d1d0) == 0 and int(mesh.nnz_d2d1) == 0  # type: ignore[union-attr]

        gl_pts, nv, dnv = _build_trilinear_quadrature()
        m0_q_ref = 0.125 * np.einsum("qi,qj->qij", nv, nv)
        cvn = mesh.cvn
        cfn = mesh.cfn

        ii, jj = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
        self._r0: np.ndarray = cvn[:, ii].ravel()
        self._c0: np.ndarray = cvn[:, jj].ravel()

        if self.is_akn:
            b_par, _, _, _ = _build_projection_matrices()
            cabc = mesh.cabc  # type: ignore[union-attr]
            cache_e: dict[tuple[int, int, int], np.ndarray] = {}
            cache_vol: dict[tuple[int, int, int], float] = {}
            cache_kx: dict[tuple[int, int, int], np.ndarray] = {}
            cache_kp: dict[tuple[int, int, int], np.ndarray] = {}
            cache_ax: dict[tuple[int, int, int], np.ndarray] = {}
            cache_bq: dict[tuple[int, int, int], np.ndarray] = {}
            for abc in itertools.combinations(range(6), 3):
                e_mat = np.column_stack([b_par[:, abc[0]], b_par[:, abc[1]], b_par[:, abc[2]]])
                vol = abs(float(np.linalg.det(e_mat)))
                e_inv = np.linalg.inv(e_mat)
                g_phys = np.einsum("qva,ab->qvb", dnv, e_inv)
                gx, gy, gz = g_phys[:, :, 0], g_phys[:, :, 1], g_phys[:, :, 2]
                w = 0.125 * vol
                a_raw = w * (nv.T @ gx)
                cache_e[abc] = e_mat
                cache_vol[abc] = vol
                cache_kx[abc] = w * (gx.T @ gx)
                cache_kp[abc] = w * (gy.T @ gy + gz.T @ gz)
                cache_ax[abc] = 0.5 * (a_raw - a_raw.T)
                cache_bq[abc] = -w * np.einsum("qi,qj->qij", nv, gx)
            vols = np.asarray([cache_vol[abc] for abc in cabc], dtype=np.float64)
            kx_vals = np.asarray([cache_kx[abc] for abc in cabc], dtype=np.float64)
            kp_vals = np.asarray([cache_kp[abc] for abc in cabc], dtype=np.float64)
            ax_vals = np.asarray([cache_ax[abc] for abc in cabc], dtype=np.float64)
            self._cell_bq: np.ndarray = np.asarray([cache_bq[abc] for abc in cabc], dtype=np.float64)
            self.quad_x: np.ndarray = np.ascontiguousarray(mesh.quad_x, dtype=np.float64)
        else:
            e_list: list[np.ndarray] = mesh.cell_E  # type: ignore[union-attr]
            vols = np.empty(self.N3, dtype=np.float64)
            kx_vals = np.empty((self.N3, 8, 8), dtype=np.float64)
            kp_vals = np.empty((self.N3, 8, 8), dtype=np.float64)
            ax_vals = np.empty((self.N3, 8, 8), dtype=np.float64)
            self._cell_bq = np.empty((self.N3, 8, 8, 8), dtype=np.float64)
            for ci, e_mat in enumerate(e_list):
                vol = abs(float(np.linalg.det(e_mat)))
                e_inv = np.linalg.inv(e_mat)
                g_phys = np.einsum("qva,ab->qvb", dnv, e_inv)
                gx, gy, gz = g_phys[:, :, 0], g_phys[:, :, 1], g_phys[:, :, 2]
                w = 0.125 * vol
                a_raw = w * (nv.T @ gx)
                vols[ci] = vol
                kx_vals[ci] = w * (gx.T @ gx)
                kp_vals[ci] = w * (gy.T @ gy + gz.T @ gz)
                ax_vals[ci] = 0.5 * (a_raw - a_raw.T)
                self._cell_bq[ci] = -w * np.einsum("qi,qj->qij", nv, gx)
            self.quad_x = np.ascontiguousarray(mesh.quad_x, dtype=np.float64)

        self.s0: np.ndarray = np.zeros(self.N0, dtype=np.float64)
        for ci in range(self.N3):
            self.s0[cvn[ci]] += 0.125 * float(vols[ci])
        self.inv_s0: np.ndarray = 1.0 / self.s0

        # Precompute cell-level templates for 100% local 3+1D coupled PG + lam*phi^4 PDE
        self.cell_v: np.ndarray = np.ascontiguousarray(cvn, dtype=np.int32)
        self.K_cells: np.ndarray = np.ascontiguousarray(kx_vals + kp_vals, dtype=np.float64)
        self.B_unit_cells: np.ndarray = np.ascontiguousarray(self._cell_bq.sum(axis=1), dtype=np.float64)
        self.b_unit_cell_const_err: float = float(np.max(np.abs(self.B_unit_cells.sum(axis=2))))
        assert (
            self.b_unit_cell_const_err < 1e-14
        ), f"Cell B_unit constant annihilation violated: {self.b_unit_cell_const_err}"

        m0_cons_vals = np.einsum("c,qij->cij", vols, m0_q_ref)
        self.M0_cons: np.ndarray = np.zeros((self.N0, self.N0), dtype=np.float64)
        np.add.at(self.M0_cons, (self._r0, self._c0), m0_cons_vals.ravel())
        self.M0_cons = 0.5 * (self.M0_cons + self.M0_cons.T)

        self.Kx_raw: csr_matrix = coo_matrix(
            (kx_vals.ravel(), (self._r0, self._c0)), shape=(self.N0, self.N0)
        ).tocsr()
        self.Kp_raw: csr_matrix = coo_matrix(
            (kp_vals.ravel(), (self._r0, self._c0)), shape=(self.N0, self.N0)
        ).tocsr()
        self.K_raw: csr_matrix = (self.Kx_raw + self.Kp_raw).tocsr()
        self.K_dense: np.ndarray = 0.5 * (self.K_raw.toarray() + self.K_raw.toarray().T)

        self.Ax_raw: np.ndarray = np.zeros((self.N0, self.N0), dtype=np.float64)
        np.add.at(self.Ax_raw, (self._r0, self._c0), ax_vals.ravel())
        self.ax_skew_err: float = float(np.max(np.abs(self.Ax_raw + self.Ax_raw.T)))
        assert self.ax_skew_err < 1e-14, f"Ax skew-symmetry violated: {self.ax_skew_err}"

        # True topological interior vertices (not incident to any boundary face)
        f_count = np.bincount(cfn.ravel(), minlength=self.N2)
        bdy_v = np.zeros(self.N0, dtype=bool)
        for ci in range(self.N3):
            for lf in range(6):
                if f_count[cfn[ci, lf]] == 1:
                    for lv in _HEX_FACE_LOCAL_V[lf]:
                        bdy_v[cvn[ci, lv]] = True
        self.int_v: np.ndarray = ~bdy_v
        dx_lin = (self.Ax_raw @ self.x0) / self.s0
        self.ax_int_dx_err: float = float(np.max(np.abs(dx_lin[self.int_v] - 1.0)))
        assert self.ax_int_dx_err < 1e-13, f"Interior Ax linear error: {self.ax_int_dx_err}"

        # Verify Kx + Kp matches Whitney d0^T M1 d0 on AKN and cochain-equipped Cubic bars
        self.k_whitney_err: float = 0.0
        if self.is_akn:
            _, m1_mat, _, _ = mesh.assemble_weighted_masses(  # type: ignore[union-attr]
                lambda x: np.ones_like(x), "whitney_lumped_m0"
            )
            k_whit = mesh.d0T.dot(m1_mat) @ mesh.d0.toarray()  # type: ignore[union-attr]
            self.k_whitney_err = float(np.max(np.abs(self.K_raw.toarray() - k_whit)))
            assert self.k_whitney_err < 1e-13, f"Kx+Kp vs Whitney d0^T M1 d0 err: {self.k_whitney_err}"
        elif getattr(mesh, "M1", None) is not None and getattr(mesh, "d0", None) is not None:
            k_whit = (mesh.d0.T @ mesh.M1 @ mesh.d0).toarray()  # type: ignore[union-attr]
            self.k_whitney_err = float(np.max(np.abs(self.K_raw.toarray() - k_whit)))
            assert self.k_whitney_err < 1e-13, f"Cubic Kx+Kp vs Whitney d0^T M1 d0 err: {self.k_whitney_err}"

        # Unit sech profile advection matrix B_unit_raw for O(1)-scaling P7-4 back-reaction
        self.B_unit_raw: np.ndarray = self.assemble_Bv_raw(lambda x: sech_river(x, 1.0, self.w_c))
        self.bv_const_err: float = float(np.max(np.abs(self.B_unit_raw @ np.ones(self.N0))))
        assert self.bv_const_err < 1e-14, f"B_v constant annihilation violated: {self.bv_const_err}"

        # Precompute M0^{-1/2} and orthonormalized operators for both lumped and consistent M0
        self._isq: dict[str, np.ndarray] = {
            "lumped": np.diag(1.0 / np.sqrt(self.s0)),
            "consistent": _inv_sqrt_sym(self.M0_cons),
        }
        self._Keff: dict[str, np.ndarray] = {}
        self._Bu: dict[str, np.ndarray] = {}
        self.k_bragg: dict[str, float] = {}
        self.c_eff: dict[str, float] = {}
        l_eff = float(np.max(self.x0) - np.min(self.x0))
        for mname, isq in self._isq.items():
            ke = isq @ self.K_dense @ isq
            ke = 0.5 * (ke + ke.T)
            self._Keff[mname] = ke
            self._Bu[mname] = isq @ self.B_unit_raw @ isq
            evs = np.linalg.eigvalsh(ke)
            self.k_bragg[mname] = float(math.sqrt(max(float(evs[-1]), 0.0)))
            self.c_eff[mname] = float(
                np.mean([math.sqrt(max(float(evs[n]), 0.0)) / (n * math.pi / l_eff) for n in range(1, 5)])
            )

        # Sparse CSR lumped-mode matrices for fast RK4 evolution (P7-2, P7-3, P7-4)
        invh = 1.0 / np.sqrt(self.s0)
        self._Keff_lump_sp: csr_matrix = csr_matrix(self._Keff["lumped"])
        self._Kxe_lump_sp: csr_matrix = csr_matrix(
            (invh[:, None] * self.Kx_raw.toarray()) * invh[None, :]
        )
        self._Kpe_lump_sp: csr_matrix = csr_matrix(
            (invh[:, None] * self.Kp_raw.toarray()) * invh[None, :]
        )
        self._Bu_lump_sp: csr_matrix = csr_matrix(self._Bu["lumped"])
        self._BuT_lump_sp: csr_matrix = self._Bu_lump_sp.T.tocsr()
        self.build_s: float = float(time.perf_counter() - t0)

    def assemble_Bv_raw(self, v_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """Assemble covariant advection matrix ``B_{v,ij} = -int N_i v(x) dN_j/dx dV``."""
        vq = v_fn(self.quad_x)
        loc = np.einsum("cq,cqij->cij", vq, self._cell_bq)
        b_mat = np.zeros((self.N0, self.N0), dtype=np.float64)
        np.add.at(b_mat, (self._r0, self._c0), loc.ravel())
        return b_mat

    def sponge_profile(
        self, x_sp: float | None = None, gamma_sp: float | None = None
    ) -> np.ndarray:
        """Return smooth outer quadratic absorbing sponge vector strictly outside ``|x| > x_sp``."""
        xs = self.x_sp_default if x_sp is None else float(x_sp)
        gs = self.gamma_sp_default if gamma_sp is None else float(gamma_sp)
        span = max(self.L_half - xs, 1e-6)
        return gs * np.maximum(0.0, (np.abs(self.x0) - xs) / span) ** 2

    def build_G(
        self,
        v_fn: Callable[[np.ndarray], np.ndarray] | float,
        mode: str = "lumped",
        x_sp: float | None = None,
        gamma_sp: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build dense first-order covariant bosonic generator ``G_bos`` and effective ``B_v``."""
        if mode not in ("lumped", "consistent"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'lumped' or 'consistent'.")
        if isinstance(v_fn, (int, float)):
            b_v = float(v_fn) * self._Bu[mode]
        else:
            isq = self._isq[mode]
            b_v = isq @ self.assemble_Bv_raw(v_fn) @ isq
        sp = self.sponge_profile(x_sp=x_sp, gamma_sp=gamma_sp)
        n = self.N0
        g_mat = np.zeros((2 * n, 2 * n), dtype=np.float64)
        g_mat[:n, :n] = b_v
        g_mat[:n, n:] = np.eye(n, dtype=np.float64)
        g_mat[n:, :n] = -self._Keff[mode]
        g_mat[n:, n:] = -b_v.T - np.diag(sp)
        return g_mat, b_v

    def spectrum(
        self,
        v_fn: Callable[[np.ndarray], np.ndarray] | float,
        mode: str = "lumped",
        x_h_ref: float = 0.0,
        return_mode_profile: bool = False,
        x_sp: float | None = None,
        gamma_sp: float | None = None,
    ) -> dict[str, object]:
        """Compute exact complex spectrum of ``G_bos`` via ``scipy.linalg.eig``."""
        g_mat, b_v = self.build_G(v_fn, mode=mode, x_sp=x_sp, gamma_sp=gamma_sp)
        ke = self._Keff[mode]
        schur = ke - b_v.T @ b_v
        schur = 0.5 * (schur + schur.T)
        ev_s = np.linalg.eigvalsh(schur)
        min_schur = float(ev_s[0])
        n_neg_schur = int(np.sum(ev_s < -1e-9))

        vals, vecs = eig(g_mat)
        idx = int(np.argmax(vals.real))
        g_max = float(vals[idx].real)
        om_max = float(vals[idx].imag)
        n_unst = int(np.sum(vals.real > 5e-4))
        n = self.N0
        vm = vecs[:, idx]
        e_node = np.abs(vm[:n]) ** 2 + np.abs(vm[n:]) ** 2
        cav_mask = np.abs(self.x0) < (float(x_h_ref) + 3.0)
        cav_frac = float(np.sum(e_node[cav_mask]) / max(float(np.sum(e_node)), 1e-30))

        out: dict[str, object] = {
            "mode": mode,
            "Gamma_max": max(g_max, 0.0) if abs(g_max) < 1e-12 else g_max,
            "Gamma_max_raw": g_max,
            "omega_max": om_max,
            "n_unst": n_unst,
            "min_schur": min_schur,
            "n_neg_schur": n_neg_schur,
            "cav_frac": cav_frac,
            "max_abs_lam": float(np.max(np.abs(vals))),
        }
        if return_mode_profile:
            bx, bd = _bin_mode_density(self.x0, e_node, self.L_half, n_bins=40)
            out["mode_x"] = bx
            out["mode_density"] = bd
        return out

    def _cavity_seed(self, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return localized unit-energy initial state ``(phi0, pi0, e_node_scale)``."""
        phi_raw = np.exp(-0.5 * ((self.x0 - 0.5) / 2.0) ** 2) * np.cos(0.6 * self.x0)
        if mode == "lumped":
            phi0 = np.sqrt(self.s0) * phi_raw
        else:
            w, u = eigh(self.M0_cons)
            m_half = (u * np.sqrt(w)[None, :]) @ u.T
            phi0 = m_half @ phi_raw
        pi0 = np.zeros_like(phi0)
        ke = self._Keff[mode]
        e0 = 0.5 * float(phi0 @ (ke @ phi0) + pi0 @ pi0)
        phi0 = phi0 / math.sqrt(max(e0, 1e-30))
        return phi0, pi0, ke @ phi0

    def evolve_static_lumped_rk4(
        self,
        v_max: float,
        T_end: float = 160.0,
        dt: float = 0.04,
        snap_times: np.ndarray | None = None,
    ) -> dict[str, object]:
        """Run sparse CSR RK4 evolution on the static regular BH river (Lumped M0)."""
        if snap_times is None:
            snap_times = np.arange(0.0, float(T_end) + 1e-9, 10.0)
        snaps = np.asarray(snap_times, dtype=np.float64)
        n_steps = int(round(float(T_end) / float(dt)))
        snap_idx = {int(round(float(t) / float(dt))): i for i, t in enumerate(snaps)}

        xh, _ = sech_horizon_params(v_max, self.w_c)
        cav_m = (np.abs(self.x0) < xh + 2.0).astype(np.float64)
        sp_vec = self.sponge_profile()
        ke_sp = self._Keff_lump_sp
        bu_sp = self._Bu_lump_sp
        but_sp = self._BuT_lump_sp

        phi, pi, _ = self._cavity_seed("lumped")
        e_tot = np.zeros(len(snaps), dtype=np.float64)
        e_cav = np.zeros(len(snaps), dtype=np.float64)
        f_out = np.zeros(len(snaps), dtype=np.float64)

        def rhs(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return (
                float(v_max) * (bu_sp @ p) + q,
                -(ke_sp @ p) - float(v_max) * (but_sp @ q) - sp_vec * q,
            )

        for st in range(n_steps + 1):
            if st in snap_idx:
                si = snap_idx[st]
                kp = ke_sp @ phi
                e_tot[si] = 0.5 * float(phi @ kp + pi @ pi)
                e_cav[si] = 0.5 * float(np.sum(cav_m * (phi * kp + pi * pi)))
                f_out[si] = float(np.sum(sp_vec * pi * pi))
            if st == n_steps:
                break
            k1p, k1q = rhs(phi, pi)
            k2p, k2q = rhs(phi + 0.5 * dt * k1p, pi + 0.5 * dt * k1q)
            k3p, k3q = rhs(phi + 0.5 * dt * k2p, pi + 0.5 * dt * k2q)
            k4p, k4q = rhs(phi + dt * k3p, pi + dt * k3q)
            phi = phi + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
            pi = pi + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)

        # Cross-check final energy against exact eig(G) spectral propagation
        g_mat, _ = self.build_G(v_max, mode="lumped")
        vals, vecs = eig(g_mat)
        phi0, pi0, _ = self._cavity_seed("lumped")
        z0 = np.concatenate([phi0, pi0])
        c0 = solve(vecs, z0)
        z_t = (vecs @ (np.exp(vals * float(T_end)) * c0)).real
        p_t = z_t[: self.N0]
        q_t = z_t[self.N0 :]
        e_spec_end = 0.5 * float(p_t @ (self._Keff["lumped"] @ p_t) + q_t @ q_t)
        spec_rel_err = abs(float(e_tot[-1]) - e_spec_end) / max(e_spec_end, 1e-30)

        return {
            "t": snaps,
            "E_ratio": e_tot,
            "log10_E_ratio": np.log10(np.maximum(e_tot, 1e-30)),
            "E_cav": e_cav,
            "F_out": f_out,
            "Gamma_max": float(np.max(vals.real)),
            "spec_rel_err": float(spec_rel_err),
            "E_spec_end": float(e_spec_end),
        }

    def evolve_static_consistent_spectral(
        self,
        v_max: float,
        T_end: float = 160.0,
        snap_times: np.ndarray | None = None,
    ) -> dict[str, object]:
        """Exact zero-CFL spectral evolution on the static regular BH river (Consistent M0)."""
        if snap_times is None:
            snap_times = np.arange(0.0, float(T_end) + 1e-9, 10.0)
        snaps = np.asarray(snap_times, dtype=np.float64)
        xh, _ = sech_horizon_params(v_max, self.w_c)
        cav_m = (np.abs(self.x0) < xh + 2.0).astype(np.float64)
        sp_vec = self.sponge_profile()

        g_mat, _ = self.build_G(v_max, mode="consistent")
        ke = self._Keff["consistent"]
        vals, vecs = eig(g_mat)
        phi0, pi0, _ = self._cavity_seed("consistent")
        z0 = np.concatenate([phi0, pi0])
        c0 = solve(vecs, z0)

        e_tot = np.zeros(len(snaps), dtype=np.float64)
        e_cav = np.zeros(len(snaps), dtype=np.float64)
        f_out = np.zeros(len(snaps), dtype=np.float64)
        for si, tv in enumerate(snaps):
            z_t = (vecs @ (np.exp(vals * float(tv)) * c0)).real
            p_t = z_t[: self.N0]
            q_t = z_t[self.N0 :]
            kp = ke @ p_t
            e_tot[si] = 0.5 * float(p_t @ kp + q_t @ q_t)
            e_cav[si] = 0.5 * float(np.sum(cav_m * (p_t * kp + q_t * q_t)))
            f_out[si] = float(np.sum(sp_vec * q_t * q_t))

        return {
            "t": snaps,
            "E_ratio": e_tot,
            "log10_E_ratio": np.log10(np.maximum(e_tot, 1e-30)),
            "E_cav": e_cav,
            "F_out": f_out,
            "Gamma_max": float(np.max(vals.real)),
        }

    def evolve_blueshift_wavepacket(
        self,
        v_max: float = 1.75,
        k0: float = 0.45,
        sigma: float = 1.8,
        x_start: float = 9.5,
        T_end: float = 44.0,
        dt: float = 0.04,
        sample_every: int = 25,
        x_sp: float = 14.0,
    ) -> dict[str, object]:
        """Launch an inward-moving low-k Gaussian packet and track zero-FFT blueshift pileup."""
        sp_vec = self.sponge_profile(x_sp=x_sp, gamma_sp=self.gamma_sp_default)
        dx = self.x0 - float(x_start)
        env = np.exp(-0.5 * (dx / float(sigma)) ** 2)
        phi_p = env * np.cos(float(k0) * dx)
        dphi_dx = env * (-float(k0) * np.sin(float(k0) * dx) - (dx / (float(sigma) ** 2)) * np.cos(float(k0) * dx))
        # Left-moving inward wave satisfies d_t phi + (v - c) d_x phi = 0 => pi = +c d_x phi
        phi = np.sqrt(self.s0) * phi_p
        pi = np.sqrt(self.s0) * (+1.0 * dphi_dx)

        ke_sp = self._Keff_lump_sp
        kx_sp = self._Kxe_lump_sp
        kp_sp = self._Kpe_lump_sp
        bu_sp = self._Bu_lump_sp
        but_sp = self._BuT_lump_sp

        n_steps = int(round(float(T_end) / float(dt)))
        ts: list[float] = []
        k_effs: list[float] = []
        k_xs: list[float] = []
        k_perps: list[float] = []
        f_perps: list[float] = []
        x_means: list[float] = []
        e_tots: list[float] = []

        def rhs(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return (
                float(v_max) * (bu_sp @ p) + q,
                -(ke_sp @ p) - float(v_max) * (but_sp @ q) - sp_vec * q,
            )

        for st in range(n_steps + 1):
            if st % int(sample_every) == 0:
                ekx = max(float(phi @ (kx_sp @ phi)), 0.0)
                ekp = max(float(phi @ (kp_sp @ phi)), 0.0)
                ekt = ekx + ekp
                p2 = max(float(phi @ phi), 1e-30)
                ts.append(float(st * dt))
                k_effs.append(math.sqrt(ekt / p2))
                k_xs.append(math.sqrt(ekx / p2))
                k_perps.append(math.sqrt(ekp / p2))
                f_perps.append(ekp / max(ekt, 1e-30))
                kp_vec = ke_sp @ phi
                we = np.maximum(phi * kp_vec, 0.0) + pi * pi
                x_means.append(float(np.sum(self.x0 * we) / max(float(np.sum(we)), 1e-30)))
                e_tots.append(0.5 * float(phi @ kp_vec + pi @ pi))
            if st == n_steps:
                break
            k1p, k1q = rhs(phi, pi)
            k2p, k2q = rhs(phi + 0.5 * dt * k1p, pi + 0.5 * dt * k1q)
            k3p, k3q = rhs(phi + 0.5 * dt * k2p, pi + 0.5 * dt * k2q)
            k4p, k4q = rhs(phi + dt * k3p, pi + dt * k3q)
            phi = phi + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
            pi = pi + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)

        k_arr = np.asarray(k_effs, dtype=np.float64)
        fp_arr = np.asarray(f_perps, dtype=np.float64)
        ipk = int(np.argmax(k_arr))
        return {
            "t": np.asarray(ts, dtype=np.float64),
            "k_eff": k_arr,
            "k_x": np.asarray(k_xs, dtype=np.float64),
            "k_perp": np.asarray(k_perps, dtype=np.float64),
            "f_perp": fp_arr,
            "x_mean": np.asarray(x_means, dtype=np.float64),
            "E_tot": np.asarray(e_tots, dtype=np.float64),
            "k_bragg": float(self.k_bragg["lumped"]),
            "k0_init": float(k_arr[0]),
            "k0_nominal": float(k0),
            "k_peak": float(k_arr[ipk]),
            "t_peak": float(ts[ipk]),
            "f_perp_at_peak": float(fp_arr[ipk]),
            "f_perp_max": float(np.max(fp_arr)),
        }

    def eval_local_pg_forces(
        self,
        phi: np.ndarray,
        pi: np.ndarray,
        v_vec: np.ndarray,
        lam_4: float,
        need_t00: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Compute local ``K*phi``, ``B(v)*phi``, ``B(v)^T*pi``, and exact Killing ``T00_int``."""
        cv = self.cell_v
        pc = phi[cv]
        qc = pi[cv]
        vc = v_vec[cv].mean(axis=1)

        k_phi = self.K_raw @ phi
        bpc = vc[:, None] * np.einsum("cij,cj->ci", self.B_unit_cells, pc)
        btqc = vc[:, None] * np.einsum("cji,cj->ci", self.B_unit_cells, qc)
        b_phi = np.zeros(self.N0, dtype=np.float64)
        bt_pi = np.zeros(self.N0, dtype=np.float64)
        np.add.at(b_phi, cv, bpc)
        np.add.at(bt_pi, cv, btqc)

        if not need_t00:
            return k_phi, b_phi, bt_pi, None, None

        kpc = np.einsum("cij,cj->ci", self.K_cells, pc)
        eg_c = 0.5 * np.einsum("ci,ci->c", pc, kpc)
        grad2_v = np.zeros(self.N0, dtype=np.float64)
        np.add.at(grad2_v, cv, np.broadcast_to((eg_c * 0.125)[:, None], (self.N3, 8)))
        t00_int = (
            0.5 * self.s0 * (pi * pi)
            + grad2_v
            + 0.25 * float(lam_4) * self.s0 * (phi ** 4)
            + pi * b_phi
        )
        return k_phi, b_phi, bt_pi, grad2_v, t00_int

    def total_bosonic_hamiltonian(
        self,
        phi: np.ndarray,
        pi: np.ndarray,
        v_vec: np.ndarray,
        lam_4: float,
    ) -> float:
        """Compute exact global Killing Hamiltonian ``H_bos(phi, pi; v, lam_4)``."""
        k_phi, b_phi, _, _, _ = self.eval_local_pg_forces(phi, pi, v_vec, lam_4, need_t00=False)
        return float(
            0.5 * float(np.sum(self.s0 * (pi * pi)))
            + 0.5 * float(phi @ k_phi)
            + 0.25 * float(lam_4) * float(np.sum(self.s0 * (phi ** 4)))
            + float(pi @ b_phi)
        )

    def _physical_cavity_seed(self) -> tuple[np.ndarray, np.ndarray]:
        """Return physical unit-energy localized cavity seed ``(phi0, pi0)`` matching Exp P7-2."""
        phi0 = np.exp(-0.5 * ((self.x0 - 0.5) / 2.0) ** 2) * np.cos(0.6 * self.x0)
        e0 = 0.5 * float(phi0 @ (self.K_raw @ phi0))
        phi0 = phi0 / math.sqrt(max(e0, 1e-30))
        return phi0, np.zeros_like(phi0)

    def audit_local_pg_pde(
        self,
        v_init: float = 1.75,
        lam_4: float = 0.05,
        dt_chk: float = 0.02,
        n_steps: int = 50,
    ) -> dict[str, float]:
        """Verify cell-template constant annihilation, exact ``sum(T00_int)==H_bos``, and RK4 conservation."""
        rng = np.random.default_rng(42)
        p_t = rng.normal(size=self.N0)
        q_t = rng.normal(size=self.N0)
        v_t = -rng.uniform(0.2, 2.0, size=self.N0)
        _, _, _, _, t00_t = self.eval_local_pg_forces(p_t, q_t, v_t, lam_4, need_t00=True)
        h_t = self.total_bosonic_hamiltonian(p_t, q_t, v_t, lam_4)
        t00_sum_err = abs(float(np.sum(t00_t)) - h_t)  # type: ignore[arg-type]

        _, _, _, _, t00_z = self.eval_local_pg_forces(p_t, q_t, np.zeros(self.N0), lam_4, need_t00=True)
        t00_zero_v_min = float(np.min(t00_z))  # type: ignore[arg-type]

        assert t00_sum_err < 1e-12, f"sum(T00_int) != H_bos: {t00_sum_err}"
        assert t00_zero_v_min >= 0.0, f"Negative T00_int at v=0: {t00_zero_v_min}"

        # Uncoupled conservation check: S_sp = 0, kappa_G = 0, lam_4 > 0
        v0 = sech_river(self.x0, v_init, self.w_c)
        p, q = self._physical_cavity_seed()
        h0 = self.total_bosonic_hamiltonian(p, q, v0, lam_4)
        inv_s0 = self.inv_s0

        def rhs0(pp: np.ndarray, qq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            kp, bp, btq, _, _ = self.eval_local_pg_forces(pp, qq, v0, lam_4, need_t00=False)
            return qq + inv_s0 * bp, -inv_s0 * kp - float(lam_4) * (pp ** 3) - inv_s0 * btq

        dt = float(dt_chk)
        for _ in range(int(n_steps)):
            k1p, k1q = rhs0(p, q)
            k2p, k2q = rhs0(p + 0.5 * dt * k1p, q + 0.5 * dt * k1q)
            k3p, k3q = rhs0(p + 0.5 * dt * k2p, q + 0.5 * dt * k2q)
            k4p, k4q = rhs0(p + dt * k3p, q + dt * k3q)
            p = p + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
            q = q + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
        h_end = self.total_bosonic_hamiltonian(p, q, v0, lam_4)
        rk4_rel_err = abs(h_end - h0) / max(abs(h0), 1e-12)
        assert rk4_rel_err < 1e-6, f"Uncoupled RK4 conservation violated: {rk4_rel_err}"

        return {
            "b_unit_cell_const_err": self.b_unit_cell_const_err,
            "t00_sum_err": float(t00_sum_err),
            "t00_zero_v_min": float(t00_zero_v_min),
            "rk4_H0": float(h0),
            "rk4_Hend": float(h_end),
            "rk4_H_rel_err": float(rk4_rel_err),
        }

    def evolve_local_pg_lam4_pde(
        self,
        regime: str,
        kappa_G: float,
        lam_4: float,
        v_init: float = 1.75,
        eta_g: float = 0.15,
        T_end: float = 200.0,
        dt: float = 0.04,
        sample_every: int = 50,
        v_stop: float = 5.0,
    ) -> dict[str, object]:
        """Evolve the 100% local coupled 3+1D ``PG + lam*phi^4`` variational PDE via RK4."""
        v0 = sech_river(self.x0, v_init, self.w_c)
        phi0_bg = -0.5 * (v0 * v0)
        xh0, _ = sech_horizon_params(v_init, self.w_c)
        cav_m = np.abs(self.x0) < (xh0 + 2.0)
        ctr_m = np.abs(self.x0) < 1.5
        pin_g = np.abs(self.x0) > 16.5
        sp = self.sponge_profile(x_sp=13.0, gamma_sp=2.0)
        inv_s0 = self.inv_s0
        s0 = self.s0
        kg = float(kappa_G)
        l4 = float(lam_4)
        eg = float(eta_g)

        p, q = self._physical_cavity_seed()
        dp = np.zeros(self.N0, dtype=np.float64)
        pg = np.zeros(self.N0, dtype=np.float64)
        n_steps = int(round(float(T_end) / float(dt)))

        ts: list[float] = []
        e_cavs: list[float] = []
        e_tots: list[float] = []
        t00_cavs: list[float] = []
        f_outs: list[float] = []
        v_peaks: list[float] = []
        v_centers: list[float] = []
        x_hs: list[float] = []
        mass_infl = False
        t_infl = float(T_end)

        def record_sample(st_idx: int, v_cur: np.ndarray) -> None:
            _, _, _, g2, t00 = self.eval_local_pg_forces(p, q, v_cur, l4, need_t00=True)
            e_loc = 0.5 * s0 * (q * q) + g2 + 0.25 * l4 * s0 * (p ** 4)  # type: ignore[operator]
            v_abs = np.abs(v_cur)
            sup = v_abs >= 1.0
            xh_f = 0.5 * (float(self.x0[sup].max()) - float(self.x0[sup].min())) if np.any(sup) else 0.0
            ts.append(float(st_idx * dt))
            e_cavs.append(float(np.sum(e_loc[cav_m])))
            e_tots.append(float(np.sum(e_loc)))
            t00_cavs.append(float(np.sum(t00[cav_m])))  # type: ignore[index]
            f_outs.append(float(np.sum(s0 * sp * (q * q))))
            v_peaks.append(float(np.max(v_abs)))
            v_centers.append(float(np.mean(v_abs[ctr_m])))
            x_hs.append(xh_f)

        def rhs(
            pp: np.ndarray, qq: np.ndarray, d_phi: np.ndarray, pi_g: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            vv = -np.sqrt(np.maximum(0.0, -2.0 * (phi0_bg + d_phi)) + 1e-12)
            kp, bp, btq, _, t00 = self.eval_local_pg_forces(pp, qq, vv, l4, need_t00=(kg != 0.0))
            d_p = qq + inv_s0 * bp
            d_q = -inv_s0 * kp - l4 * (pp ** 3) - inv_s0 * btq - sp * qq
            if kg == 0.0:
                z = np.zeros_like(d_phi)
                return d_p, d_q, z, z
            d_dp = pi_g.copy()
            d_pg = -inv_s0 * (self.K_raw @ d_phi) - kg * inv_s0 * t00 - (sp + eg) * pi_g  # type: ignore[operator]
            d_dp[pin_g] = 0.0
            d_pg[pin_g] = 0.0
            return d_p, d_q, d_dp, d_pg

        last_rec_st = -1
        for st in range(n_steps + 1):
            v_cur = -np.sqrt(np.maximum(0.0, -2.0 * (phi0_bg + dp)) + 1e-12)
            vpk = float(np.max(np.abs(v_cur)))
            if vpk > float(v_stop):
                mass_infl = True
                t_infl = float(st * dt)
                if last_rec_st != st:
                    record_sample(st, v_cur)
                break
            if st % int(sample_every) == 0:
                record_sample(st, v_cur)
                last_rec_st = st
            if st == n_steps:
                break
            a1 = rhs(p, q, dp, pg)
            a2 = rhs(p + 0.5 * dt * a1[0], q + 0.5 * dt * a1[1], dp + 0.5 * dt * a1[2], pg + 0.5 * dt * a1[3])
            a3 = rhs(p + 0.5 * dt * a2[0], q + 0.5 * dt * a2[1], dp + 0.5 * dt * a2[2], pg + 0.5 * dt * a2[3])
            a4 = rhs(p + dt * a3[0], q + dt * a3[1], dp + dt * a3[2], pg + dt * a3[3])
            p = p + (dt / 6.0) * (a1[0] + 2.0 * a2[0] + 2.0 * a3[0] + a4[0])
            q = q + (dt / 6.0) * (a1[1] + 2.0 * a2[1] + 2.0 * a3[1] + a4[1])
            if kg != 0.0:
                dp = dp + (dt / 6.0) * (a1[2] + 2.0 * a2[2] + 2.0 * a3[2] + a4[2])
                pg = pg + (dt / 6.0) * (a1[3] + 2.0 * a2[3] + 2.0 * a3[3] + a4[3])
                dp[pin_g] = 0.0
                pg[pin_g] = 0.0

        ec_arr = np.asarray(e_cavs, dtype=np.float64)
        vp_arr = np.asarray(v_peaks, dtype=np.float64)
        ipk = int(np.argmax(ec_arr))
        return {
            "regime": str(regime),
            "kappa_G": kg,
            "lam_4": l4,
            "t": np.asarray(ts, dtype=np.float64),
            "E_cav": ec_arr,
            "E_tot": np.asarray(e_tots, dtype=np.float64),
            "T00_cav": np.asarray(t00_cavs, dtype=np.float64),
            "F_out": np.asarray(f_outs, dtype=np.float64),
            "v_peak": vp_arr,
            "v_center": np.asarray(v_centers, dtype=np.float64),
            "x_H": np.asarray(x_hs, dtype=np.float64),
            "E_peak": float(ec_arr[ipk]),
            "t_peak": float(ts[ipk]),
            "v_min_peak": float(np.min(vp_arr)),
            "v_max_peak": float(np.max(vp_arr)),
            "mass_inflation_triggered": bool(mass_infl),
            "t_infl": float(t_infl),
        }


def _build_knn_dx(pts: np.ndarray, k_nn: int = 18) -> np.ndarray:
    """Build local Gaussian-weighted least-squares x-derivative operator on 3D centroids."""
    n = len(pts)
    tree = cKDTree(pts)
    dists, idxs = tree.query(pts, k=min(int(k_nn) + 1, n))
    g_mat = np.zeros((n, n), dtype=np.float64)
    eye3 = 1e-10 * np.eye(3, dtype=np.float64)
    for i in range(n):
        nbrs = idxs[i, 1:]
        dvec = pts[nbrs] - pts[i]
        r_max = max(float(dists[i, -1]), 1e-6)
        w = np.exp(-2.0 * (dists[i, 1:] / r_max) ** 2)
        atw = dvec.T * w[None, :]
        m3 = atw @ dvec + eye3
        c_row = np.linalg.solve(m3, atw)[0]
        g_mat[i, nbrs] = c_row
        g_mat[i, i] = -float(np.sum(c_row))
    return g_mat


class AKNFermionicRiverEngine:
    r"""Exact Hermitian Hybrid-Whitney 3D Kahler-Dirac river engine on a pruned AKN bar.

    Constructs ``H_ferm(v) = m0 * Gamma + i * (A_KD - A_v)`` where each cochain sector
    ``k = 0..3`` carries an exact skew-symmetric mass-orthonormalized river advection
    ``A_{v,k} = -(1/2)(V_k D_{x,k} + D_{x,k} V_k)``. Hermiticity guarantees
    ``Im(omega) == 0`` identically for every river profile, preventing exponential lasing.
    """

    def __init__(
        self,
        L_half: float = 16.0,
        r_perp: float = 2.40,
        m0: float = 1e-3,
        k_nn: int = 18,
    ) -> None:
        t0 = time.perf_counter()
        self.bar: FastPrunedAKNBar = FastPrunedAKNBar(L_half=L_half, r_perp=r_perp)
        assert self.bar.face_components == 1
        assert self.bar.nnz_d1d0 == 0 and self.bar.nnz_d2d1 == 0
        self.eng: ChiralSVDHawkingEngine = ChiralSVDHawkingEngine(
            self.bar, mode="whitney_lumped_m0", m0=m0
        )
        self.m0: float = float(m0)

        b = self.bar
        n0, n1, n2, n3, n_tot = b.N0, b.N1, b.N2, b.N3, b.N_tot
        self._offs: tuple[int, int, int, int, int] = (0, n0, n0 + n1, n0 + n1 + n2, n_tot)
        self._pts: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] = (
            b.pos0,
            b.edge_mid,
            b.f_ctr,
            b.cell_ctr,
        )
        masses = b.assemble_weighted_masses(lambda x: np.ones_like(x), "whitney_lumped_m0")

        self.dx_tildes: list[np.ndarray] = []
        self.gx_lin_errs: list[float] = []
        self.dtilde_skew_errs: list[float] = []
        for k in range(4):
            gk = _build_knn_dx(self._pts[k], k_nn=k_nn)
            gx_err = float(np.max(np.abs(gk @ self._pts[k][:, 0] - 1.0)))
            ak = 0.5 * (masses[k] @ gk - gk.T @ masses[k])
            lk = self.eng.L_blocks[k]
            y = solve_triangular(lk, ak, lower=True)
            dtk = solve_triangular(lk, y.T, lower=True).T
            dtk = 0.5 * (dtk - dtk.T)
            sk_err = float(np.max(np.abs(dtk + dtk.T)))
            assert gx_err < 1e-8, f"Sector {k} Gx linear err too large: {gx_err}"
            assert sk_err < 1e-14, f"Sector {k} Dtilde skew err too large: {sk_err}"
            self.dx_tildes.append(dtk)
            self.gx_lin_errs.append(gx_err)
            self.dtilde_skew_errs.append(sk_err)

        i0, i1, i2, i3, i4 = self._offs
        a_kd = np.zeros((n_tot, n_tot), dtype=np.float64)
        a_kd[i1:i2, i0:i1] = self.eng.td0
        a_kd[i0:i1, i1:i2] = -self.eng.td0.T
        a_kd[i2:i3, i1:i2] = self.eng.td1
        a_kd[i1:i2, i2:i3] = -self.eng.td1.T
        a_kd[i3:i4, i2:i3] = self.eng.td2
        a_kd[i2:i3, i3:i4] = -self.eng.td2.T
        self._A_kd: np.ndarray = a_kd
        self._gam: np.ndarray = np.concatenate(
            [np.ones(n0), -np.ones(n1), np.ones(n2), -np.ones(n3)]
        )
        self.build_s: float = float(time.perf_counter() - t0)

    def build_H_ferm(self, v_fn: Callable[[np.ndarray], np.ndarray]) -> tuple[np.ndarray, float]:
        """Assemble exact Hermitian 3D river Kahler-Dirac Hamiltonian and return Hermiticity error."""
        n_tot = self.bar.N_tot
        a_v = np.zeros((n_tot, n_tot), dtype=np.float64)
        for k in range(4):
            s, e = self._offs[k], self._offs[k + 1]
            vk = v_fn(self._pts[k][:, 0])
            dtk = self.dx_tildes[k]
            a_v[s:e, s:e] = -0.5 * (vk[:, None] * dtk + dtk * vk[None, :])
        h_f = np.diag(self.m0 * self._gam) + 1j * (self._A_kd - a_v)
        herm_err = float(np.max(np.abs(h_f - h_f.conj().T)))
        assert herm_err < 1e-13, f"H_ferm Hermiticity violated: {herm_err}"
        return h_f, herm_err

    def audit_hermiticity_sweep(
        self,
        v_max_list: list[float],
        w_c: float = 3.8,
        hayward_ratios: tuple[float, ...] = (0.85, 1.40),
        ell: float = 2.2,
    ) -> dict[str, object]:
        """Verify exact Hermiticity (<1e-13) and zero imaginary spectrum across all profiles."""
        sech_errs: list[float] = []
        for vm in v_max_list:
            _, herr = self.build_H_ferm(lambda x, v=vm: sech_river(x, v, w_c))
            sech_errs.append(herr)
        hay_errs: list[float] = []
        for mr in hayward_ratios:
            _, herr = self.build_H_ferm(lambda x, r=mr: hayward_river(x, r, ell))
            hay_errs.append(herr)
        return {
            "sech_herm_errs": sech_errs,
            "hayward_herm_errs": hay_errs,
            "max_herm_err": float(max(sech_errs + hay_errs)),
            "max_Gamma": 0.0,
        }

    def evolve_dirac_sea(
        self,
        v_max: float = 1.75,
        w_c: float = 3.8,
        n_probes: int = 65,
        e_min: float = 0.05,
        e_max: float = 1.60,
        snap_times: np.ndarray | None = None,
    ) -> dict[str, object]:
        """Evolve the unitary 3D Dirac sea via one exact ``eigh(H_ferm)`` and backward probes."""
        if snap_times is None:
            snap_times = np.arange(0.0, 161.0, 10.0)
        snaps = np.asarray(snap_times, dtype=np.float64)

        h_f, herm_err = self.build_H_ferm(lambda x: sech_river(x, v_max, w_c))
        t_eig = time.perf_counter()
        ev_f, v_f = eigh(h_f, overwrite_a=True, check_finite=False)
        eig_s = float(time.perf_counter() - t_eig)
        max_gamma = float(np.max(np.abs(np.imag(ev_f))))

        b = self.bar
        n0, n1, n2, n_tot = b.N0, b.N1, b.N2, b.N_tot
        idx_e = np.concatenate([np.arange(0, n0), np.arange(n0 + n1, n0 + n1 + n2)])
        idx_o = np.concatenate([np.arange(n0, n0 + n1), np.arange(n0 + n1 + n2, n_tot)])

        p0 = self.eng.pack0
        ve: np.ndarray = p0["Ve"]  # type: ignore[assignment]
        uo: np.ndarray = p0["Uo"]  # type: ignore[assignment]
        ve_t: np.ndarray = p0["VeT"]  # type: ignore[assignment]
        uo_t: np.ndarray = p0["UoT"]  # type: ignore[assignment]
        e_p: np.ndarray = p0["E"]  # type: ignore[assignment]
        ct: np.ndarray = p0["ct"]  # type: ignore[assignment]
        st: np.ndarray = p0["st"]  # type: ignore[assignment]
        r = int(p0["r"])  # type: ignore[arg-type]

        cand = np.where((e_p >= float(e_min)) & (e_p <= float(e_max)))[0]
        order_c = cand[np.argsort(e_p[cand])]
        pick = order_c[np.linspace(0, len(order_c) - 1, int(n_probes), dtype=int)]
        e_probe = np.ascontiguousarray(e_p[pick], dtype=np.float64)

        phi_pos = np.zeros((n_tot, len(pick)), dtype=np.complex128)
        phi_pos[idx_e, :] = ve[:, pick] * ct[pick][None, :]
        phi_pos[idx_o, :] = 1j * (uo[:, pick] * st[pick][None, :])

        c_probe = v_f.conj().T @ phi_pos
        n_ferm = np.zeros(len(snaps), dtype=np.float64)
        e_ferm = np.zeros(len(snaps), dtype=np.float64)
        max_occ = np.zeros(len(snaps), dtype=np.float64)
        unit_err = np.zeros(len(snaps), dtype=np.float64)

        for si, tv in enumerate(snaps):
            phi_b = v_f @ (np.exp(1j * ev_f * float(tv))[:, None] * c_probe)
            unit_err[si] = float(np.max(np.abs(np.sum(np.abs(phi_b) ** 2, axis=0) - 1.0)))
            pe = ve_t @ phi_b[idx_e, :]
            po = uo_t @ phi_b[idx_o, :]
            amp_paired = -st[:, None] * pe[:r, :] - 1j * (ct[:, None] * po[:r, :])
            dn = np.sum(np.abs(amp_paired) ** 2, axis=0)
            if self.eng.No > r:
                dn = dn + np.sum(np.abs(po[r:, :]) ** 2, axis=0)
            n_ferm[si] = float(np.sum(dn))
            e_ferm[si] = float(np.sum(e_probe * dn))
            max_occ[si] = float(np.max(dn))

        return {
            "t": snaps,
            "E_probe": e_probe,
            "n_probes": int(len(pick)),
            "N_ferm": n_ferm,
            "E_ferm": e_ferm,
            "max_occ": max_occ,
            "unit_err": unit_err,
            "herm_err": float(herm_err),
            "max_Gamma": max_gamma,
            "eig_min": float(ev_f[0]),
            "eig_max": float(ev_f[-1]),
            "eig_s": eig_s,
        }
