r"""Phason-Driven Geometric Reactions Engine on Periodic AKN 3/2 3-Torus.

Strict isolation & scope notes:
- Read-only reuse of ``core.quasicrystal_6d3d``, ``engines.coupled_semiclassical_akn``,
  ``engines.preferred_frame_loop_akn``, and existing sandbox engines without altering
  any tracked repository file or any existing repository module.
- Zero FFT libraries or FFT routines anywhere (AST-audited by the benchmark runner).
- Implements:
  1. Exact rational 6D -> 3D perpendicular-space BFS coordinate reconstruction on periodic
     ``AKN 3/2`` (loop-closure error < 1e-14 across all 576 vertices) and exact discrete
     re-tiling snapshots preserving ``(N0, N1, N2, N3) = (576, 1728, 1728, 576)``, ``chi = 0``.
  2. Volume-matched periodic ``8 x 8 x 8`` cubic 3-torus null control
     (``MatchedPeriodicCubicDimer``) with exact zero perpendicular space ``x_perp == 0``.
  3. Zero-mean 5-fold perpendicular-space phason mass drive (``E_ext === 0``, ``alpha_C = 0``),
     exact Strang-midpoint phason work-energy ledger, preconditioned Shifted Davidson 2D
     phason-loop Berry holonomy solver, and full self-consistent Peierls U(1) Maxwell
     transduction (``gmres_rtol = 1e-14``).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from collections import deque
import itertools
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.linalg import eigh as sp_eigh
from scipy.optimize import brentq, linear_sum_assignment, minimize
from scipy.sparse import bmat, block_diag, coo_matrix, csc_matrix, csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, eigsh, gmres, splu
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.quasicrystal_6d3d import _build_projection_matrices  # noqa: E402
from engines.coupled_semiclassical_akn import (  # noqa: E402
    _REF_EDGE_PAIRS,
    _build_sparse_cell_map,
)
from engines.preferred_frame_loop_akn import (  # noqa: E402
    PeriodicBlochWhitneyAKN,
    _element_whitney_mats,
)
from engines.akn_peierls_ehrenfest_core import (  # noqa: E402
    PeriodicAKNRadiativeEhrenfestEngine,
)
from engines.akn_peierls_ehrenfest_core import (  # noqa: E402
    _V_PATH_LOC,
    _hht_inv_sqrt_poles,
    _multishift_cg,
)
from engines.akn_peierls_ehrenfest_core import (  # noqa: E402
    PeriodicAKNEhrenfestEngine,
)
from engines.akn_peierls_ehrenfest_core import (  # noqa: E402
    PeriodicAKNPhotofissionEngine,
)

PHI: float = 0.5 * (1.0 + math.sqrt(5.0))
D_HOP_EXACT: float = 2.0 / (PHI * math.sqrt(1.0 + PHI * PHI))
W0_DEFAULT: np.ndarray = np.array([0.013, 0.017, 0.019], dtype=np.float64)
DW_X_FUND: np.ndarray = np.array([2.0 / math.sqrt(13.0), 0.0, 0.0], dtype=np.float64)


def build_rational_perp_basis(p: int = 2, q: int = 3) -> dict[str, Any]:
    """Construct rational perpendicular projection ``B_perp_r`` and 15-facet window."""
    pf, qf = float(p), float(q)
    raw_perp_r = np.asarray(
        [
            [0.0, qf, -pf],
            [0.0, -qf, -pf],
            [qf, -pf, 0.0],
            [-qf, -pf, 0.0],
            [-pf, 0.0, qf],
            [-pf, 0.0, -qf],
        ],
        dtype=np.float64,
    ).T
    b_perp_r = raw_perp_r / np.linalg.norm(raw_perp_r, axis=0, keepdims=True)
    t_mat = np.asarray(
        [
            [0, 0, p, -p, q, q],
            [p, -p, q, q, 0, 0],
            [q, q, 0, 0, p, -p],
        ],
        dtype=np.int64,
    )
    perp_orth_err = float(np.max(np.abs(b_perp_r @ t_mat.T)))
    assert perp_orth_err < 1e-13, f"B_perp_r orthogonality failed: {perp_orth_err:.3e}"

    normals: list[np.ndarray] = []
    bounds: list[float] = []
    for i, j in itertools.combinations(range(6), 2):
        cr = np.cross(b_perp_r[:, i], b_perp_r[:, j])
        nrm = float(np.linalg.norm(cr))
        if nrm < 1e-12:
            continue
        unit_n = cr / nrm
        normals.append(unit_n)
        bounds.append(0.5 * float(np.sum(np.abs(unit_n @ b_perp_r))))
    n_rt = np.asarray(normals, dtype=np.float64)
    h_rt = np.asarray(bounds, dtype=np.float64)
    assert n_rt.shape == (15, 3) and h_rt.shape == (15,)
    return {
        "b_perp_r": b_perp_r,
        "t_mat": t_mat,
        "perp_orth_err": perp_orth_err,
        "n_rt": n_rt,
        "h_rt": h_rt,
        "h_rt_mean": float(np.mean(h_rt)),
    }


def reconstruct_perp_coords(
    akn: PeriodicBlochWhitneyAKN,
    b_perp_r: np.ndarray,
    cell_vn: np.ndarray,
    n_rt: np.ndarray,
    h_rt: np.ndarray,
    shift_vec: np.ndarray = W0_DEFAULT,
) -> dict[str, Any]:
    """Reconstruct exact 6D perpendicular-space vertex & cell coordinates via BFS."""
    adj: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(akn.N0)]
    for e in range(akn.N1):
        u = int(akn.edges_u[e])
        v = int(akn.edges_v[e])
        ax = int(akn.edges_ax[e])
        dv = b_perp_r[:, ax]
        adj[u].append((v, dv))
        adj[v].append((u, -dv))

    x_perp_v = np.full((akn.N0, 3), np.nan, dtype=np.float64)
    x_perp_v[0] = 0.0
    dq: deque[int] = deque([0])
    while dq:
        u = dq.popleft()
        for v, dv in adj[u]:
            if np.isnan(x_perp_v[v, 0]):
                x_perp_v[v] = x_perp_v[u] + dv
                dq.append(v)

    assert not np.any(np.isnan(x_perp_v)), "BFS did not reach all vertices."
    loop_err = 0.0
    for e in range(akn.N1):
        u = int(akn.edges_u[e])
        v = int(akn.edges_v[e])
        ax = int(akn.edges_ax[e])
        loop_err = max(loop_err, float(np.linalg.norm((x_perp_v[v] - x_perp_v[u]) - b_perp_r[:, ax])))
    assert loop_err < 1e-14, f"BFS perpendicular loop closure failed: {loop_err:.3e}"

    v0 = cell_vn[:, 0]
    ca, cb, cc = akn.cell_abc[:, 0], akn.cell_abc[:, 1], akn.cell_abc[:, 2]
    x_perp_c = (
        x_perp_v[v0]
        + 0.5 * (b_perp_r[:, ca].T + b_perp_r[:, cb].T + b_perp_r[:, cc].T)
    )
    sh = np.asarray(shift_vec, dtype=np.float64)
    min_margin = float(np.min(h_rt[:, None] - np.abs(n_rt @ (x_perp_v.T + sh[:, None]))))
    assert min_margin > 0.0, f"Vertex outside acceptance window: margin={min_margin:.3e}"
    return {
        "x_perp_v": np.ascontiguousarray(x_perp_v, dtype=np.float64),
        "x_perp_c": np.ascontiguousarray(x_perp_c, dtype=np.float64),
        "loop_err": loop_err,
        "min_margin": min_margin,
    }


def build_shifted_akn_snapshot(
    shift_vec: tuple[float, float, float] | np.ndarray,
    expected_L: float | None = None,
) -> PeriodicBlochWhitneyAKN:
    """Build shifted periodic ``AKN 3/2`` snapshot and verify invariants."""
    sh = (float(shift_vec[0]), float(shift_vec[1]), float(shift_vec[2]))
    akn = PeriodicBlochWhitneyAKN(2, 3, shift=sh)
    chi = akn.N0 - akn.N1 + akn.N2 - akn.N3
    assert (akn.N0, akn.N1, akn.N2, akn.N3) == (576, 1728, 1728, 576), (
        f"Unexpected counts at shift={sh}: {(akn.N0, akn.N1, akn.N2, akn.N3)}"
    )
    assert chi == 0, f"Expected chi=0, got {chi}"
    if expected_L is not None:
        assert abs(akn.L_box - expected_L) < 1e-12
    return akn


def _match_shifted_positions_err(
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    delta: np.ndarray,
    L_box: float,
) -> float:
    """Return max periodic nearest-neighbor error between ``pos_a + delta`` and ``pos_b``."""
    pa = np.mod(pos_a + delta[None, :], L_box)
    pb = np.mod(pos_b, L_box)
    d, _ = cKDTree(pb, boxsize=L_box).query(pa, k=1)
    return float(np.max(d))


def _cell_transition_vector(
    b_M0_S: csr_matrix,
    b_S1_map: csr_matrix,
    b_S2_map: csr_matrix,
    b_s3: np.ndarray,
    m1_row: np.ndarray,
    m1_col: np.ndarray,
    m2_row: np.ndarray,
    m2_col: np.ndarray,
    N0: int,
    N1: int,
    N2: int,
    p0: np.ndarray,
    p1: np.ndarray,
) -> np.ndarray:
    """Compute exact real cell-wise transition matrix element ``<p0 | dH/dm_c | p1>``."""
    return (
        b_M0_S.T @ (p0[:N0] * p1[:N0])
        - b_S1_map.T @ (p0[N0 : N0 + N1][m1_row] * p1[N0 : N0 + N1][m1_col])
        + b_S2_map.T @ (p0[N0 + N1 : N0 + N1 + N2][m2_row] * p1[N0 + N1 : N0 + N1 + N2][m2_col])
        - b_s3 * (p0[N0 + N1 + N2 :] * p1[N0 + N1 + N2 :])
    )


def _phason_pulse_angle(t: float, phi0: float, A_ph: float, w_ph: float, Tp: float) -> float:
    """Evaluate zero-DC sin^2-envelope internal phason phase ``phi_ph(t)``."""
    if t <= 0.0 or t >= Tp or A_ph == 0.0:
        return phi0
    s = math.sin(math.pi * t / Tp)
    return phi0 + A_ph * (s * s) * math.sin(w_ph * t)


def _davidson_target(
    Hk: csc_matrix,
    M_a: csc_matrix,
    apply_Preal,
    v_init: np.ndarray,
    tol: float = 1e-12,
    max_sub: int = 32,
) -> tuple[np.ndarray, float, float, int]:
    """Preconditioned shifted Davidson targeting eigenstate of maximum overlap with ``v_init``."""
    v = v_init / math.sqrt(max(float(np.real(np.vdot(v_init, M_a @ v_init))), 1e-30))
    V = [v]
    MV = [M_a @ v]
    HV = [Hk @ v]
    u = v
    lam = float(np.real(np.vdot(v, HV[0])))
    rn = float(np.linalg.norm(HV[0] - lam * MV[0]))
    if rn < tol:
        return u, lam, rn, 0

    for it in range(max_sub):
        k = len(V)
        h_sub = np.empty((k, k), dtype=np.complex128)
        for i in range(k):
            for j in range(i, k):
                val = np.vdot(V[i], HV[j])
                h_sub[i, j] = val
                h_sub[j, i] = np.conj(val)
        evals, evecs = sp_eigh(h_sub)
        idx = int(np.argmax(np.abs(evecs[0, :])))
        lam = float(evals[idx])
        c = evecs[:, idx]
        u = sum(c[i] * V[i] for i in range(k))
        hu = sum(c[i] * HV[i] for i in range(k))
        mu = sum(c[i] * MV[i] for i in range(k))
        res = hu - lam * mu
        rn = float(np.linalg.norm(res))
        if rn < tol:
            u = u / math.sqrt(max(float(np.real(np.vdot(u, M_a @ u))), 1e-30))
            return u, lam, rn, it + 1
        t_vec = apply_Preal(res)
        for _ in range(2):
            for i in range(k):
                t_vec = t_vec - np.vdot(MV[i], t_vec) * V[i]
        mt = M_a @ t_vec
        nrm = math.sqrt(max(float(np.real(np.vdot(t_vec, mt))), 1e-30))
        t_vec = t_vec / nrm
        mt = mt / nrm
        V.append(t_vec)
        MV.append(mt)
        HV.append(Hk @ t_vec)

    u = u / math.sqrt(max(float(np.real(np.vdot(u, M_a @ u))), 1e-30))
    return u, lam, rn, max_sub


def solve_ph1b_snapshot(args: tuple[float, float, float]) -> dict[str, float]:
    """Solve fixed-dimer ``1s/1s*`` orbitals on one discrete re-tiled ``AKN 3/2`` snapshot."""
    s_k, L_box, d_fixed = args
    b_par, _, _, _ = _build_projection_matrices()
    akn = build_shifted_akn_snapshot(W0_DEFAULT + float(s_k) * DW_X_FUND, expected_L=L_box)
    N0, N1, N2, N3 = akn.N0, akn.N1, akn.N2, akn.N3
    L = akn.L_box

    ei = np.arange(N1, dtype=np.int32)
    fi = np.arange(N2, dtype=np.int32)
    ci = np.arange(N3, dtype=np.int32)
    d0 = coo_matrix(
        (np.concatenate([-np.ones(N1), np.ones(N1)]), (np.concatenate([ei, ei]), np.concatenate([akn.edges_u, akn.edges_v]))),
        shape=(N1, N0),
        dtype=np.float64,
    ).tocsr()
    d1 = coo_matrix(
        (np.concatenate([np.ones(N2), np.ones(N2), -np.ones(N2), -np.ones(N2)]), (np.tile(fi, 4), np.concatenate([akn.face_edges[:, j] for j in range(4)]))),
        shape=(N2, N1),
        dtype=np.float64,
    ).tocsr()
    d2 = coo_matrix(
        (np.concatenate([-np.ones(N3), np.ones(N3), np.ones(N3), -np.ones(N3), -np.ones(N3), np.ones(N3)]), (np.tile(ci, 6), np.concatenate([akn.cell_fn[:, j] for j in range(6)]))),
        shape=(N3, N2),
        dtype=np.float64,
    ).tocsr()

    e0, e1, e2, e3 = akn.cell_en[:, 0], akn.cell_en[:, 1], akn.cell_en[:, 2], akn.cell_en[:, 3]
    cell_vn = np.column_stack(
        [
            akn.edges_u[e0], akn.edges_u[e2], akn.edges_u[e1], akn.edges_u[e3],
            akn.edges_v[e0], akn.edges_v[e2], akn.edges_v[e1], akn.edges_v[e3],
        ]
    ).astype(np.int32)
    v0 = cell_vn[:, 0]
    ca, cb, cc = akn.cell_abc[:, 0], akn.cell_abc[:, 1], akn.cell_abc[:, 2]
    c_ctr = np.mod(akn.pos0[v0] + 0.5 * (b_par[:, ca].T + b_par[:, cb].T + b_par[:, cc].T), L)
    p0m = np.mod(akn.pos0, L)
    emid = np.mod(p0m[akn.edges_u] + 0.5 * b_par[:, akn.edges_ax].T, L)
    fctr = np.mod(p0m[akn.edges_u[akn.face_edges[:, 0]]] + 0.5 * (b_par[:, akn.face_ab[:, 0]].T + b_par[:, akn.face_ab[:, 1]].T), L)
    pos_all = np.vstack([p0m, emid, fctr, c_ctr])

    loc_m1: dict[tuple[int, int, int], np.ndarray] = {}
    loc_m2: dict[tuple[int, int, int], np.ndarray] = {}
    loc_vol: dict[tuple[int, int, int], float] = {}
    for abc in itertools.combinations(range(6), 3):
        E = np.column_stack([b_par[:, abc[0]], b_par[:, abc[1]], b_par[:, abc[2]]])
        vol, m1_l, m2_l, _, _ = _element_whitney_mats(E)
        loc_vol[abc], loc_m1[abc], loc_m2[abc] = vol, m1_l, m2_l

    cvols = np.array([loc_vol[tuple(int(x) for x in abc)] for abc in akn.cell_abc], dtype=np.float64)
    m1c = np.ascontiguousarray([loc_m1[tuple(int(x) for x in abc)] for abc in akn.cell_abc], dtype=np.float64)
    m2c = np.ascontiguousarray([loc_m2[tuple(int(x) for x in abc)] for abc in akn.cell_abc], dtype=np.float64)
    M0_S = coo_matrix((np.repeat(0.125 * cvols, 8), (cell_vn.ravel(), np.repeat(ci, 8))), shape=(N0, N3)).tocsr()
    M1_tpl, S1_map = _build_sparse_cell_map(N1, akn.cell_en, m1c)
    M2_tpl, S2_map = _build_sparse_cell_map(N2, akn.cell_fn, m2c)
    s3 = 1.0 / cvols
    ones_c = np.ones(N3, dtype=np.float64)
    s0f = M0_S @ ones_c
    M1f = M1_tpl.copy()
    M1f.data = S1_map @ ones_c
    M2f = M2_tpl.copy()
    M2f.data = S2_map @ ones_c
    Mf = block_diag([diags(s0f), M1f, M2f, diags(s3)], format="csc")
    D = bmat(
        [
            [csc_matrix((N0, N0)), csc_matrix((N0, N1)), csc_matrix((N0, N2)), csc_matrix((N0, N3))],
            [d0, csc_matrix((N1, N1)), csc_matrix((N1, N2)), csc_matrix((N1, N3))],
            [csc_matrix((N2, N0)), d1, csc_matrix((N2, N2)), csc_matrix((N2, N3))],
            [csc_matrix((N3, N0)), csc_matrix((N3, N1)), d2, csc_matrix((N3, N3))],
        ],
        format="csr",
    )

    c_fix = np.array(
        [[0.5 * L - 0.5 * d_fixed, 0.5 * L, 0.5 * L], [0.5 * L + 0.5 * d_fixed, 0.5 * L, 0.5 * L]],
        dtype=np.float64,
    )
    dr = c_ctr[:, None, :] - c_fix[None, :, :]
    dr -= L * np.round(dr / L)
    mc = 1.6 * np.prod(np.tanh((np.linalg.norm(dr, axis=2) - 1.08) / 0.40), axis=1)
    m1m = M1_tpl.copy()
    m1m.data = S1_map @ mc
    m2m = M2_tpl.copy()
    m2m.data = S2_map @ mc
    hr = (Mf @ D + D.T @ Mf + block_diag([diags(M0_S @ mc), -m1m, m2m, diags(-s3 * mc)], format="csc")).tocsc()
    lu = splu((hr - 1.08 * Mf).tocsc(), permc_spec="COLAMD")
    ev, vec = eigsh(
        hr,
        k=12,
        M=Mf,
        sigma=1.08,
        which="LM",
        OPinv=LinearOperator(hr.shape, matvec=lu.solve, dtype=np.float64),
        tol=1e-11,
    )
    idx = np.where((ev > 0.5) & (ev < 1.55))[0]
    idx = idx[np.argsort(ev[idx])]
    s_modes: list[tuple[float, np.ndarray]] = []
    for ii in idx:
        v = vec[:, ii]
        v = v / math.sqrt(max(float(v @ (Mf @ v)), 1e-30))
        if float(np.sum((v[:N0] ** 2) * s0f)) > 0.35:
            s_modes.append((float(ev[ii]), v))
    assert len(s_modes) >= 2, f"Ph1B failed to find 1s/1s* pair at s={s_k}"
    e_1s, v_1s = s_modes[0]
    e_1ss, _ = s_modes[1]
    rho = v_1s * (Mf @ v_1s)
    dr0 = pos_all - c_fix[0]
    dr0 -= L * np.round(dr0 / L)
    dr1 = pos_all - c_fix[1]
    dr1 -= L * np.round(dr1 / L)
    w0_mask = np.linalg.norm(dr0, axis=1) < np.linalg.norm(dr1, axis=1)
    dq_flip = float(np.sum(rho[w0_mask]) - np.sum(rho[~w0_mask]))
    return {
        "s": float(s_k),
        "N0": float(N0),
        "N1": float(N1),
        "N2": float(N2),
        "N3": float(N3),
        "chi": float(N0 - N1 + N2 - N3),
        "E_1s": e_1s,
        "E_1s_star": e_1ss,
        "gap": e_1ss - e_1s,
        "dQ_flip": dq_flip,
    }


class MatchedPeriodicCubicDimer:
    r"""Volume-matched ``8 x 8 x 8`` periodic cubic 3-torus null control (``x_perp === 0``)."""

    def __init__(
        self,
        L_box: float,
        n: int = 8,
        M_bulk: float = 1.6,
        w: float = 0.40,
        r_core: float = 1.08,
        A_rep: float = 0.06,
        d_rep: float = 1.95,
        lam_rep: float = 0.26,
        n_poles: int = 14,
    ) -> None:
        t0 = time.perf_counter()
        self.L_box: float = float(L_box)
        self.n: int = int(n)
        self.a_cub: float = self.L_box / float(self.n)
        self.M_bulk: float = float(M_bulk)
        self.w: float = float(w)
        self.r_core: float = float(r_core)
        self.A_rep: float = float(A_rep)
        self.d_rep: float = float(d_rep)
        self.lam_rep: float = float(lam_rep)

        def vid(ix: int, iy: int, iz: int) -> int:
            return (ix % n) * n * n + (iy % n) * n + (iz % n)

        a = self.a_cub
        pos0 = np.array(
            [[ix * a, iy * a, iz * a] for ix in range(n) for iy in range(n) for iz in range(n)],
            dtype=np.float64,
        )
        eu, ev, eax = [], [], []
        e_map: dict[tuple[int, int], int] = {}
        for ix in range(n):
            for iy in range(n):
                for iz in range(n):
                    v = vid(ix, iy, iz)
                    for ax, (dx, dy, dz) in enumerate([(1, 0, 0), (0, 1, 0), (0, 0, 1)]):
                        u = vid(ix + dx, iy + dy, iz + dz)
                        e_map[(v, ax)] = len(eu)
                        eu.append(v)
                        ev.append(u)
                        eax.append(ax)
        self.edges_u = np.asarray(eu, dtype=np.int32)
        self.edges_v = np.asarray(ev, dtype=np.int32)
        self.edges_ax = np.asarray(eax, dtype=np.int32)
        self.N0, self.N1 = n**3, len(eu)

        f_map: dict[tuple[int, int, int], int] = {}
        fe, fab = [], []
        for ix in range(n):
            for iy in range(n):
                for iz in range(n):
                    v = vid(ix, iy, iz)
                    nbr = [vid(ix + 1, iy, iz), vid(ix, iy + 1, iz), vid(ix, iy, iz + 1)]
                    for a1, a2 in [(0, 1), (0, 2), (1, 2)]:
                        f_map[(v, a1, a2)] = len(fe)
                        fe.append((e_map[(v, a1)], e_map[(nbr[a1], a2)], e_map[(nbr[a2], a1)], e_map[(v, a2)]))
                        fab.append((a1, a2))
        self.face_edges = np.asarray(fe, dtype=np.int32)
        self.face_ab = np.asarray(fab, dtype=np.int32)
        self.N2 = len(fe)

        cell_vn, cell_en, cell_fn, cell_ctr = [], [], [], []
        for ix in range(n):
            for iy in range(n):
                for iz in range(n):
                    v = vid(ix, iy, iz)
                    va, vb, vc = vid(ix + 1, iy, iz), vid(ix, iy + 1, iz), vid(ix, iy, iz + 1)
                    vab, vac, vbc, vabc = vid(ix + 1, iy + 1, iz), vid(ix + 1, iy, iz + 1), vid(ix, iy + 1, iz + 1), vid(ix + 1, iy + 1, iz + 1)
                    cell_vn.append((v, vc, vb, vbc, va, vac, vab, vabc))
                    cell_en.append(
                        (
                            e_map[(v, 0)], e_map[(vb, 0)], e_map[(vc, 0)], e_map[(vbc, 0)],
                            e_map[(v, 1)], e_map[(va, 1)], e_map[(vc, 1)], e_map[(vac, 1)],
                            e_map[(v, 2)], e_map[(va, 2)], e_map[(vb, 2)], e_map[(vab, 2)],
                        )
                    )
                    cell_fn.append(
                        (
                            f_map[(v, 1, 2)], f_map[(va, 1, 2)],
                            f_map[(v, 0, 2)], f_map[(vb, 0, 2)],
                            f_map[(v, 0, 1)], f_map[(vc, 0, 1)],
                        )
                    )
                    cell_ctr.append([(ix + 0.5) * a, (iy + 0.5) * a, (iz + 0.5) * a])

        self.cell_vn = np.asarray(cell_vn, dtype=np.int32)
        self.cell_en = np.asarray(cell_en, dtype=np.int32)
        self.cell_fn = np.asarray(cell_fn, dtype=np.int32)
        self.cell_ctr = np.asarray(cell_ctr, dtype=np.float64)
        self.N3 = len(cell_vn)
        self.N_tot = self.N0 + self.N1 + self.N2 + self.N3
        self.chi = self.N0 - self.N1 + self.N2 - self.N3
        assert (self.N0, self.N1, self.N2, self.N3) == (512, 1536, 1536, 512)
        assert self.chi == 0

        # Exact zero perpendicular space for every cubic cell
        self.x_perp_c = np.zeros((self.N3, 3), dtype=np.float64)

        b_eye = a * np.eye(3, dtype=np.float64)
        edge_mid = np.mod(pos0[self.edges_u] + 0.5 * b_eye[:, self.edges_ax].T, self.L_box)
        f_v0 = self.edges_u[self.face_edges[:, 0]]
        face_ctr = np.mod(pos0[f_v0] + 0.5 * (b_eye[:, self.face_ab[:, 0]].T + b_eye[:, self.face_ab[:, 1]].T), self.L_box)
        self.pos0 = pos0
        self.pos_all = np.vstack([pos0, edge_mid, face_ctr, self.cell_ctr])

        N0, N1, N2, N3, Ntot = self.N0, self.N1, self.N2, self.N3, self.N_tot
        ei, fi, ci = np.arange(N1, dtype=np.int32), np.arange(N2, dtype=np.int32), np.arange(N3, dtype=np.int32)
        self.d0 = coo_matrix(
            (np.concatenate([-np.ones(N1), np.ones(N1)]), (np.concatenate([ei, ei]), np.concatenate([self.edges_u, self.edges_v]))),
            shape=(N1, N0),
            dtype=np.float64,
        ).tocsr()
        self.d1 = coo_matrix(
            (np.concatenate([np.ones(N2), np.ones(N2), -np.ones(N2), -np.ones(N2)]), (np.tile(fi, 4), np.concatenate([self.face_edges[:, k] for k in range(4)]))),
            shape=(N2, N1),
            dtype=np.float64,
        ).tocsr()
        self.d2 = coo_matrix(
            (np.concatenate([-np.ones(N3), np.ones(N3), np.ones(N3), -np.ones(N3), -np.ones(N3), np.ones(N3)]), (np.tile(ci, 6), np.concatenate([self.cell_fn[:, k] for k in range(6)]))),
            shape=(N3, N2),
            dtype=np.float64,
        ).tocsr()
        self._d0T = self.d0.T.tocsr()
        self._d1T = self.d1.T.tocsr()
        d1d0 = self.d1 @ self.d0
        d1d0.eliminate_zeros()
        d2d1 = self.d2 @ self.d1
        d2d1.eliminate_zeros()
        assert d1d0.nnz == 0 and d2d1.nnz == 0

        vol, m1_l, m2_l, _, _ = _element_whitney_mats(b_eye)
        self.cell_vols = np.full(N3, vol, dtype=np.float64)
        self.V_tot = float(np.sum(self.cell_vols))
        self.M1_cells = np.ascontiguousarray(np.broadcast_to(m1_l, (N3, 12, 12)).copy(), dtype=np.float64)
        self.M2_cells = np.ascontiguousarray(np.broadcast_to(m2_l, (N3, 6, 6)).copy(), dtype=np.float64)
        self.M0_S = coo_matrix((np.full(8 * N3, 0.125 * vol), (self.cell_vn.ravel(), np.repeat(ci, 8))), shape=(N0, N3)).tocsr()
        self.M1_tpl, self.S1_map = _build_sparse_cell_map(N1, self.cell_en, self.M1_cells)
        self.M2_tpl, self.S2_map = _build_sparse_cell_map(N2, self.cell_fn, self.M2_cells)
        self.s3 = np.full(N3, 1.0 / vol, dtype=np.float64)
        ones_c = np.ones(N3, dtype=np.float64)
        self.s0_flat = self.M0_S @ ones_c
        self.M1_flat = self.M1_tpl.copy()
        self.M1_flat.data = self.S1_map @ ones_c
        self.M2_flat = self.M2_tpl.copy()
        self.M2_flat.data = self.S2_map @ ones_c
        self.M_flat = block_diag([diags(self.s0_flat), self.M1_flat, self.M2_flat, diags(self.s3)], format="csc")

        self._m1_row_csr = np.repeat(np.arange(N1, dtype=np.int32), np.diff(self.M1_tpl.indptr))
        self._m1_col_csr = self.M1_tpl.indices
        self._m2_row_csr = np.repeat(np.arange(N2, dtype=np.int32), np.diff(self.M2_tpl.indptr))
        self._m2_col_csr = self.M2_tpl.indices

        D_csr = bmat(
            [
                [csc_matrix((N0, N0)), csc_matrix((N0, N1)), csc_matrix((N0, N2)), csc_matrix((N0, N3))],
                [self.d0, csc_matrix((N1, N1)), csc_matrix((N1, N2)), csc_matrix((N1, N3))],
                [csc_matrix((N2, N0)), self.d1, csc_matrix((N2, N2)), csc_matrix((N2, N3))],
                [csc_matrix((N3, N0)), csc_matrix((N3, N1)), self.d2, csc_matrix((N3, N3))],
            ],
            format="csr",
        )
        self.D_kin_r = (self.M_flat @ D_csr + D_csr.T @ self.M_flat).tocsc()
        self.S_phase = np.concatenate(
            [
                np.ones(N0, dtype=np.complex128),
                1j * np.ones(N1, dtype=np.complex128),
                -np.ones(N2, dtype=np.complex128),
                -1j * np.ones(N3, dtype=np.complex128),
            ]
        )

        self._lu_M1 = splu(self.M1_flat.tocsc(), permc_spec="COLAMD")
        self._lu_M2 = splu(self.M2_flat.tocsc(), permc_spec="COLAMD")
        self._inv_s0 = 1.0 / self.s0_flat
        self._inv_s3 = 1.0 / self.s3

        def _apply_Minv(v: np.ndarray) -> np.ndarray:
            p1 = v[N0 : N0 + N1]
            p2 = v[N0 + N1 : N0 + N1 + N2]
            return np.concatenate(
                [
                    self._inv_s0 * v[:N0],
                    self._lu_M1.solve(p1.real) + 1j * self._lu_M1.solve(p1.imag),
                    self._lu_M2.solve(p2.real) + 1j * self._lu_M2.solve(p2.imag),
                    self._inv_s3 * v[N0 + N1 + N2 :],
                ]
            )

        self.M_pre = LinearOperator((Ntot, Ntot), matvec=_apply_Minv, dtype=np.complex128)
        self.h_x = a * (self.edges_ax == 0).astype(np.float64)
        assert float(np.max(np.abs(self.d1 @ self.h_x))) < 1e-14
        assert float(np.max(np.abs(self._d0T @ (self.M1_flat @ self.h_x)))) < 1e-14

        # Peierls U(1) transport tables for Exp Ph4D live coupled Maxwell null audit
        self._init_peierls_tables(n_poles=n_poles)
        self.calib = self._calibrate_dimer()
        self.build_s = float(time.perf_counter() - t0)

    def _init_peierls_tables(self, n_poles: int = 14) -> None:
        self.tail = self.edges_u
        self.head = self.edges_v
        d1_csr = self.d1.tocsr()
        d2_csr = self.d2.tocsr()
        f_base = np.empty(self.N2, dtype=np.int32)
        d1_r, d1_c, d1_sgn, d1_te = [], [], [], []
        for f in range(self.N2):
            lo, hi = int(d1_csr.indptr[f]), int(d1_csr.indptr[f + 1])
            es = d1_csr.indices[lo:hi]
            sgns = d1_csr.data[lo:hi]
            counts: dict[int, int] = {}
            for e in es:
                vt = int(self.tail[e])
                counts[vt] = counts.get(vt, 0) + 1
            vb = [vt for vt, cnt in counts.items() if cnt == 2][0]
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

        c_base = self.cell_vn[:, 0].copy()
        edge_local_tail = [pair[0] for pair in _REF_EDGE_PAIRS]
        p1_edges = np.full((self.N3, 12, 2), -1, dtype=np.int32)
        for ie, lv in enumerate(edge_local_tail):
            for slot, pe_loc in enumerate(_V_PATH_LOC[lv]):
                p1_edges[:, ie, slot] = self.cell_en[:, pe_loc]
        self.p1_edges = p1_edges

        p2_edge = np.full((self.N3, 6), -1, dtype=np.int32)
        d2_r, d2_c, d2_sgn, d2_te = [], [], [], []
        for c in range(self.N3):
            vlist = [int(v) for v in self.cell_vn[c]]
            f_to_te: dict[int, int] = {}
            for lf in range(6):
                fid = int(self.cell_fn[c, lf])
                lv = vlist.index(int(f_base[fid]))
                path = _V_PATH_LOC[lv]
                te = int(self.cell_en[c, path[0]]) if len(path) == 1 else -1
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
        self.base_all = np.concatenate([np.arange(self.N0, dtype=np.int32), self.tail, f_base, c_base])

        self._w1_0, self._V1_0 = sp_eigh(self.M1_flat.toarray(), driver="evr", check_finite=False)
        self._w2_0, self._V2_0 = sp_eigh(self.M2_flat.toarray(), driver="evr", check_finite=False)
        lam_lo = 0.45 * min(float(self._w1_0[0]), float(self._w2_0[0]))
        lam_hi = 2.0 * max(float(self._w1_0[-1]), float(self._w2_0[-1]))
        self.sigmas, self.weights = _hht_inv_sqrt_poles(lam_lo, lam_hi, n_poles=n_poles)
        ii12, jj12 = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
        self._r12, self._c12 = self.cell_en[:, ii12].ravel(), self.cell_en[:, jj12].ravel()
        ii6, jj6 = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
        self._r6, self._c6 = self.cell_fn[:, ii6].ravel(), self.cell_fn[:, jj6].ravel()
        self._d0_rows = np.concatenate([np.arange(self.N1, dtype=np.int32), np.arange(self.N1, dtype=np.int32)])
        self._d0_cols = np.concatenate([self.tail, self.head])
        self._sqrt_s0, self._inv_sqrt_s0 = np.sqrt(self.s0_flat), 1.0 / np.sqrt(self.s0_flat)
        self._sqrt_s3, self._inv_sqrt_s3 = np.sqrt(self.s3), 1.0 / np.sqrt(self.s3)
        self._d0_0c, self._d1_0c, self._d2_0c = self.d0.astype(np.complex128), self.d1.astype(np.complex128), self.d2.astype(np.complex128)
        self._M1_0c, self._M2_0c = self.M1_flat.astype(np.complex128), self.M2_flat.astype(np.complex128)
        self._ones_P1 = np.ones((self.N3, 12), dtype=np.complex128)
        self._ones_P2 = np.ones((self.N3, 6), dtype=np.complex128)
        self._Z02 = csc_matrix((self.N0, self.N2), dtype=np.complex128)
        self._Z03 = csc_matrix((self.N0, self.N3), dtype=np.complex128)
        self._Z13 = csc_matrix((self.N1, self.N3), dtype=np.complex128)
        self._s0_diag = diags(self.s0_flat, format="csr")
        self._s3_diag = diags(self.s3, format="csr")

    def min_image_vec(self, dr: np.ndarray) -> np.ndarray:
        return dr - self.L_box * np.round(dr / self.L_box)

    def mass_and_grad(self, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ctrs = np.asarray(centers, dtype=np.float64)
        dr = self.min_image_vec(self.cell_ctr[:, None, :] - ctrs[None, :, :])
        dist = np.linalg.norm(dr, axis=2)
        arg = (dist - self.r_core) / self.w
        th = np.tanh(arg)
        mc = self.M_bulk * np.prod(th, axis=1)
        safe_d = np.where(dist > 1e-12, dist, 1.0)
        unit = np.where(dist[:, :, None] > 1e-12, dr / safe_d[:, :, None], 0.0)
        safe_th = np.where(np.abs(th) > 1e-12, th, 1.0)
        sech2 = 1.0 - th * th
        dm_dd = np.empty_like(dist)
        for k in range(ctrs.shape[0]):
            if np.all(np.abs(th[:, k]) > 1e-12):
                dm_dd[:, k] = (mc / safe_th[:, k]) * (sech2[:, k] / self.w)
            else:
                other = np.prod(np.delete(th, k, axis=1), axis=1)
                dm_dd[:, k] = self.M_bulk * other * (sech2[:, k] / self.w)
        dm_dc = -dm_dd[:, :, None] * unit
        return mc, dm_dc

    def core_potential_and_force(self, centers: np.ndarray) -> tuple[float, np.ndarray]:
        c = np.asarray(centers, dtype=np.float64)
        dr = self.min_image_vec(c[0] - c[1])
        d = float(np.linalg.norm(dr))
        u = dr / d
        vs = self.A_rep * math.exp(-(d - self.d_rep) / self.lam_rep)
        fs = vs / self.lam_rep
        f = np.zeros_like(c)
        f[0] = fs * u
        f[1] = -fs * u
        return vs, f

    def build_H_real(self, m_c: np.ndarray) -> csc_matrix:
        m1m = self.M1_tpl.copy()
        m1m.data = self.S1_map @ m_c
        m2m = self.M2_tpl.copy()
        m2m.data = self.S2_map @ m_c
        return (self.D_kin_r + block_diag([diags(self.M0_S @ m_c), -m1m, m2m, diags(-self.s3 * m_c)], format="csc")).tocsc()

    def chirality_sc(self, psi: np.ndarray) -> np.ndarray:
        n0, n1, n2 = self.N0, self.N1, self.N2
        p0, p1, p2, p3 = psi[:n0], psi[n0 : n0 + n1], psi[n0 + n1 : n0 + n1 + n2], psi[n0 + n1 + n2 :]
        sc = self.M0_S.T @ (p0.real * p0.real + p0.imag * p0.imag)
        sc -= np.real(self.S1_map.T @ (np.conj(p1[self._m1_row_csr]) * p1[self._m1_col_csr]))
        sc += np.real(self.S2_map.T @ (np.conj(p2[self._m2_row_csr]) * p2[self._m2_col_csr]))
        sc -= self.s3 * (p3.real * p3.real + p3.imag * p3.imag)
        return sc

    def solve_1s_pair(self, m_c: np.ndarray, sigma: float = 1.05, tol: float = 1e-11) -> tuple[np.ndarray, np.ndarray]:
        hr = self.build_H_real(m_c)
        lu = splu((hr - sigma * self.M_flat).tocsc(), permc_spec="COLAMD")
        ev, vec = eigsh(
            hr,
            k=12,
            M=self.M_flat,
            sigma=sigma,
            which="LM",
            OPinv=LinearOperator(hr.shape, matvec=lu.solve, dtype=np.float64),
            tol=tol,
        )
        idx = np.where((ev > 0.5) & (ev < 1.55))[0]
        idx = idx[np.argsort(ev[idx])]
        sel_e, sel_v = [], []
        for i in idx:
            v = vec[:, i]
            v = v / math.sqrt(max(float(v @ (self.M_flat @ v)), 1e-30))
            if float(np.sum((v[: self.N0] ** 2) * self.s0_flat)) > 0.35:
                sel_e.append(float(ev[i]))
                sel_v.append(v)
        assert len(sel_e) >= 2, "Cubic dimer failed to find 1s/1s* pair"
        return np.array(sel_e[:2]), np.column_stack(sel_v[:2])

    def phason_dm(self, phi: float, lam_ph: float, g_vec: np.ndarray, phi0: float) -> np.ndarray:
        raw = np.sin(self.x_perp_c @ g_vec - phi) - np.sin(self.x_perp_c @ g_vec - phi0)
        raw = raw - float(np.dot(self.cell_vols, raw)) / self.V_tot
        return lam_ph * raw

    def _calibrate_dimer(self) -> dict[str, Any]:
        L = self.L_box

        def _f_cub(d: float) -> float:
            c2 = np.array([[0.5 * L - 0.5 * d, 0.5 * L, 0.5 * L], [0.5 * L + 0.5 * d, 0.5 * L, 0.5 * L]])
            mc, dm = self.mass_and_grad(c2)
            _, v2c = self.solve_1s_pair(mc, tol=1e-13)
            f_hf = -np.einsum("c,ckd->kd", self.chirality_sc(v2c[:, 0]), dm)
            f_hf -= f_hf.mean(axis=0, keepdims=True)
            _, fc = self.core_potential_and_force(c2)
            ft = f_hf + fc
            return float(ft[1, 0] - ft[0, 0])

        d_eq = float(brentq(_f_cub, 2.20, 2.26, xtol=1e-13))
        c_eq = np.array([[0.5 * L - 0.5 * d_eq, 0.5 * L, 0.5 * L], [0.5 * L + 0.5 * d_eq, 0.5 * L, 0.5 * L]])
        mc_eq, _ = self.mass_and_grad(c_eq)
        ev2, v2 = self.solve_1s_pair(mc_eq, tol=1e-13)
        return {
            "d_eq": d_eq,
            "c_eq": c_eq,
            "mc_eq": mc_eq,
            "E_1s": float(ev2[0]),
            "E_1ss": float(ev2[1]),
            "w0": float(ev2[1] - ev2[0]),
            "v_1s_s": v2[:, 0].copy(),
            "v_1ss_s": v2[:, 1].copy(),
            "e_par": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        }

    def build_ops(self, A: np.ndarray, q: float, m_c: np.ndarray) -> tuple:
        m0_d = self.M0_S @ m_c
        m3_d = self.s3 * m_c
        m1m_c = m_c[:, None, None] * self.M1_cells
        m2m_c = m_c[:, None, None] * self.M2_cells
        qf = float(q)
        if qf == 0.0 or float(np.max(np.abs(A))) < 1e-16:
            m1m = self.M1_tpl.copy()
            m1m.data = self.S1_map @ m_c
            m2m = self.M2_tpl.copy()
            m2m.data = self.S2_map @ m_c
            return (
                self._d0_0c, self._d1_0c, self._d2_0c, self._M1_0c, self._M2_0c,
                m1m.astype(np.complex128), m2m.astype(np.complex128),
                self._ones_P1, self._ones_P2, m0_d, m3_d, m1m_c, m2m_c, True,
            )
        u_e = np.exp(-1j * qf * np.asarray(A, dtype=np.float64))
        d0_a = coo_matrix((np.concatenate([-np.ones(self.N1, dtype=np.complex128), u_e]), (self._d0_rows, self._d0_cols)), shape=(self.N1, self.N0), dtype=np.complex128).tocsr()
        d1_a = coo_matrix((self.d1_sgn * np.where(self.d1_te >= 0, u_e[np.maximum(self.d1_te, 0)], 1.0 + 0.0j), (self.d1_r, self.d1_c)), shape=(self.N2, self.N1), dtype=np.complex128).tocsr()
        d2_a = coo_matrix((self.d2_sgn * np.where(self.d2_te >= 0, u_e[np.maximum(self.d2_te, 0)], 1.0 + 0.0j), (self.d2_r, self.d2_c)), shape=(self.N3, self.N2), dtype=np.complex128).tocsr()
        p1 = np.where(self.p1_edges[:, :, 0] >= 0, u_e[np.maximum(self.p1_edges[:, :, 0], 0)], 1.0 + 0.0j) * np.where(self.p1_edges[:, :, 1] >= 0, u_e[np.maximum(self.p1_edges[:, :, 1], 0)], 1.0 + 0.0j)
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
        return np.concatenate([self.s0_flat * v[:n0], m1_a @ v[n0 : n0 + n1], m2_a @ v[n0 + n1 : n0 + n1 + n2], self.s3 * v[n0 + n1 + n2 :]])

    def _apply_HM(self, ops: tuple, psi: np.ndarray) -> np.ndarray:
        d0_a, d1_a, d2_a, m1_a, m2_a, m1m_a, m2m_a, _, _, m0_d, m3_d, _, _, _ = ops
        n0, n1, n2 = self.N0, self.N1, self.N2
        p0, p1, p2, p3 = psi[:n0], psi[n0 : n0 + n1], psi[n0 + n1 : n0 + n1 + n2], psi[n0 + n1 + n2 :]
        h0 = -1j * (d0_a.conj().T @ (m1_a @ p1)) + m0_d * p0
        h1 = 1j * (m1_a @ (d0_a @ p0) - d1_a.conj().T @ (m2_a @ p2)) - (m1m_a @ p1)
        h2 = 1j * (m2_a @ (d1_a @ p1) - d2_a.conj().T @ (self.s3 * p3)) + (m2m_a @ p2)
        h3 = 1j * (self.s3 * (d2_a @ p2)) - m3_d * p3
        return np.concatenate([h0, h1, h2, h3])

    def to_tilde_zero(self, psi_s_frame: np.ndarray, m_c: np.ndarray) -> np.ndarray:
        psi_lab = self.S_phase * np.asarray(psi_s_frame, dtype=np.complex128).reshape(-1)
        ops0 = self.build_ops(np.zeros(self.N1, dtype=np.float64), 0.0, m_c)
        pt = self._apply_M_sqrt(ops0, psi_lab)
        return pt / float(np.linalg.norm(pt))

    def chirality_A(self, ops: tuple, psi: np.ndarray) -> np.ndarray:
        _, _, _, _, _, _, _, p1_ph, p2_ph, _, _, _, _, _ = ops
        n0, n1, n2 = self.N0, self.N1, self.N2
        p0, p1, p2, p3 = psi[:n0], psi[n0 : n0 + n1], psi[n0 + n1 : n0 + n1 + n2], psi[n0 + n1 + n2 :]
        sc = self.M0_S.T @ (p0.real * p0.real + p0.imag * p0.imag)
        u1 = p1_ph * p1[self.cell_en]
        sc -= np.real(np.einsum("ci,cij,cj->c", np.conj(u1), self.M1_cells, u1))
        u2 = p2_ph * p2[self.cell_fn]
        sc += np.real(np.einsum("ci,cij,cj->c", np.conj(u2), self.M2_cells, u2))
        sc -= self.s3 * (p3.real * p3.real + p3.imag * p3.imag)
        return sc

    def exact_noether_current(self, ops: tuple, A: np.ndarray, q: float, pt: np.ndarray) -> np.ndarray:
        qf = float(q)
        if qf == 0.0:
            return np.zeros(self.N1, dtype=np.float64)
        d0_a, d1_a, d2_a, m1_a, m2_a, _, _, p1_ph, p2_ph, _, _, m1m_c, m2m_c, iz = ops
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
        z1, z2, z3 = m1_a @ p1, m2_a @ p2, self.s3 * p3
        dE += 2.0 * qf * np.real(np.conj(z1) * u_e * p0[self.head])
        md1 = self.d1_te >= 0
        np.add.at(dE, self.d1_te[md1], 2.0 * qf * np.real(np.conj(z2[self.d1_r[md1]]) * self.d1_sgn[md1] * u_e[self.d1_te[md1]] * p1[self.d1_c[md1]]))
        md2 = self.d2_te >= 0
        np.add.at(dE, self.d2_te[md2], 2.0 * qf * np.real(np.conj(z3[self.d2_r[md2]]) * self.d2_sgn[md2] * u_e[self.d2_te[md2]] * p2[self.d2_c[md2]]))

        def _acc1(um: np.ndarray, vm: np.ndarray, bc: np.ndarray, sc: float) -> None:
            if um.ndim == 1:
                uc = p1_ph * um[self.cell_en]
                vc = p1_ph * vm[self.cell_en]
                sd = sc * qf * np.imag(np.conj(np.einsum("cij,cj->ci", bc, uc)) * vc - np.conj(uc) * np.einsum("cij,cj->ci", bc, vc))
            else:
                uc = p1_ph[None] * um[:, self.cell_en]
                vc = p1_ph[None] * vm[:, self.cell_en]
                sd = sc * qf * np.sum(np.imag(np.conj(np.einsum("cij,scj->sci", bc, uc)) * vc - np.conj(uc) * np.einsum("cij,scj->sci", bc, vc)), axis=0)
            for s_i in (0, 1):
                es = self.p1_edges[:, :, s_i]
                msk = es >= 0
                np.add.at(dE, es[msk], sd[msk])

        def _acc2(um: np.ndarray, vm: np.ndarray, bc: np.ndarray, sc: float) -> None:
            if um.ndim == 1:
                uc = p2_ph * um[self.cell_fn]
                vc = p2_ph * vm[self.cell_fn]
                sd = sc * qf * np.imag(np.conj(np.einsum("cij,cj->ci", bc, uc)) * vc - np.conj(uc) * np.einsum("cij,cj->ci", bc, vc))
            else:
                uc = p2_ph[None] * um[:, self.cell_fn]
                vc = p2_ph[None] * vm[:, self.cell_fn]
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

    def run_ph2a_adiabatic(self, n_steps: int, lam_ph: float, g_vec: np.ndarray, phi0: float) -> list[dict[str, float]]:
        cal = self.calib
        c_eq = cal["c_eq"]
        d0 = np.linalg.norm(self.min_image_vec(self.pos_all - c_eq[0]), axis=1)
        d1 = np.linalg.norm(self.min_image_vec(self.pos_all - c_eq[1]), axis=1)
        # Symmetric Mulliken Voronoi sign: +1 closer to core 0, -1 closer to core 1, 0 on exact bisector/wrap ties
        sgn_v = np.where(np.abs(d0 - d1) < 1e-12, 0.0, np.where(d0 < d1, 1.0, -1.0))
        ctr = 0.5 * (c_eq[0] + c_eq[1])
        r_par = self.min_image_vec(self.pos_all - ctr) @ cal["e_par"]
        r_par = np.where(np.abs(np.abs(r_par) - 0.5 * self.L_box) < 1e-12, 0.0, r_par)
        rows: list[dict[str, float]] = []
        for idx, phi in enumerate(np.linspace(0.0, 2.0 * math.pi, n_steps)):
            dm = self.phason_dm(float(phi), lam_ph, g_vec, phi0)
            ev2, v2 = self.solve_1s_pair(cal["mc_eq"] + dm, tol=1e-13)
            rho0 = v2[:, 0] * (self.M_flat @ v2[:, 0])
            rho1 = v2[:, 1] * (self.M_flat @ v2[:, 1])
            rows.append(
                {
                    "idx": float(idx),
                    "param": float(phi),
                    "E_1s": float(ev2[0]),
                    "E_1s_star": float(ev2[1]),
                    "dQ_0": float(np.sum(rho0 * sgn_v)),
                    "dQ_1": float(np.sum(rho1 * sgn_v)),
                    "p_x": float(np.sum(rho0 * r_par)),
                }
            )
        return rows

    def run_ph2b_berry_loop(
        self,
        R_w: float,
        n_pts: int,
        phi_bias: float,
        lam_2d: float,
        g1: np.ndarray,
        g2: np.ndarray,
        e1p: np.ndarray,
        e2p: np.ndarray,
    ) -> dict[str, float]:
        cal = self.calib
        a_bias = float(phi_bias) * self.h_x
        ops0 = self.build_ops(a_bias, 1.0, cal["mc_eq"])
        d0a, d1a, d2a, m1a, m2a, m1ma, m2ma, _, _, m0d, m3d, _, _, _ = ops0
        m_a = block_diag([self._s0_diag, m1a, m2a, self._s3_diag], format="csc")
        h_kin = bmat(
            [
                [csc_matrix((self.N0, self.N0)), -1j * (d0a.conj().T @ m1a), self._Z02, self._Z03],
                [1j * (m1a @ d0a), csc_matrix((self.N1, self.N1)), -1j * (d1a.conj().T @ m2a), self._Z13],
                [self._Z02.T, 1j * (m2a @ d1a), csc_matrix((self.N2, self.N2)), -1j * (d2a.conj().T @ self._s3_diag)],
                [self._Z03.T, self._Z13.T, 1j * (self._s3_diag @ d2a), csc_matrix((self.N3, self.N3))],
            ],
            format="csc",
        )
        lu_r = splu((self.build_H_real(cal["mc_eq"]) - (float(cal["E_1s"]) - 0.015) * self.M_flat).tocsc(), permc_spec="COLAMD")
        sp, sp_c = self.S_phase, np.conj(self.S_phase)

        def _pre(v: np.ndarray) -> np.ndarray:
            w = sp_c * v
            return sp * (lu_r.solve(w.real) + 1j * lu_r.solve(w.imag))

        states: list[np.ndarray] = []
        vp = sp * cal["v_1s_s"]
        max_rn = 0.0
        for k in range(n_pts):
            th = 2.0 * math.pi * k / n_pts
            wv = R_w * (math.cos(th) * e1p + math.sin(th) * e2p)
            dm = lam_2d * (np.cos((self.x_perp_c - wv) @ g1) + np.cos((self.x_perp_c - wv) @ g2) - np.cos(self.x_perp_c @ g1) - np.cos(self.x_perp_c @ g2))
            dm -= float(np.dot(self.cell_vols, dm)) / self.V_tot
            opk = self.build_ops(a_bias, 1.0, cal["mc_eq"] + dm)
            hk = (h_kin + block_diag([diags(opk[9]), -opk[5], opk[6], diags(-opk[10])], format="csc")).tocsc()
            vk, _, rn, _ = _davidson_target(hk, m_a, _pre, vp, tol=1e-12, max_sub=32)
            assert rn < 1e-10, f"Cubic Berry Davidson residual {rn:.2e}"
            max_rn = max(max_rn, rn)
            states.append(vk)
            vp = vk
        prod = 1.0 + 0.0j
        for k in range(n_pts):
            prod *= np.vdot(states[k], m_a @ states[(k + 1) % n_pts])
        gb = float(-np.angle(prod))
        return {"R_w": float(R_w), "phi_bias": float(phi_bias), "gamma_Berry": gb, "gamma_over_Rw2": gb / (R_w * R_w), "max_eig_res": max_rn}

    def run_ph3_ehrenfest(
        self,
        label: str,
        w_ratio: float,
        A_ph: float,
        Tp: float,
        T_end: float,
        dt: float,
        M_core: float,
        lam_ph: float,
        g_vec: np.ndarray,
        phi0: float,
        record_every: int = 8,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        cal = self.calib
        w_ph = float(w_ratio) * float(cal["w0"])
        E_ref = float(cal["E_1s"])
        c = cal["c_eq"].copy()
        v = np.zeros_like(c)
        psi = cal["v_1s_s"][:, None].astype(np.complex128)
        mc, dm_dc = self.mass_and_grad(c)
        f_hf = -np.einsum("c,ckd->kd", self.chirality_sc(psi[:, 0]), dm_dc)
        f_hf -= f_hf.mean(axis=0, keepdims=True)
        v_core, f_core = self.core_potential_and_force(c)
        f_cur = f_hf + f_core
        e_kd = float(cal["E_1s"])
        E0 = v_core + e_kd
        W_ph = 0.0
        d_max = float(cal["d_eq"])
        tkin_max = 0.0
        max_dE = 0.0
        max_dn = 0.0
        n_steps = int(round(T_end / dt))
        step_Tp = int(round(Tp / dt))
        p0_tp, p1_tp = 1.0, 0.0
        rows: list[dict[str, float]] = []

        def _rec(st: int, t: float, phi_v: float, is_ck: bool) -> None:
            nonlocal p0_tp, p1_tp, d_max, tkin_max, max_dE, max_dn
            tk = 0.5 * M_core * float(np.sum(v * v))
            d_u = float(np.linalg.norm(c[1] - c[0]))
            d_mi = float(np.linalg.norm(self.min_image_vec(c[1] - c[0])))
            d_max = max(d_max, d_u)
            tkin_max = max(tkin_max, tk)
            e_led = tk + v_core + e_kd - W_ph
            max_dE = max(max_dE, abs(e_led - E0))
            dn = abs(float(np.real(np.vdot(psi[:, 0], self.M_flat @ psi[:, 0]))) - 1.0)
            max_dn = max(max_dn, dn)
            p0_c, p1_c = (p0_tp, p1_tp)
            if is_ck:
                _, v2 = self.solve_1s_pair(mc + self.phason_dm(phi_v, lam_ph, g_vec, phi0))
                mp = self.M_flat @ psi[:, 0]
                p0_c = float(abs(np.vdot(v2[:, 0], mp)) ** 2)
                p1_c = float(abs(np.vdot(v2[:, 1], mp)) ** 2)
                if st == step_Tp:
                    p0_tp, p1_tp = p0_c, p1_c
            if st % record_every == 0 or st == n_steps or st == step_Tp:
                rows.append(
                    {
                        "step": float(st), "t": float(t), "phi_ph": float(phi_v),
                        "d_mi": d_mi, "d_unw": d_u, "P_1s": p0_c, "P_1s_star": p1_c,
                        "T_kin": tk, "V_core": v_core, "E_kd": e_kd,
                        "E_elec_ind": 0.0, "E_mag_ind": 0.0, "E_em_ind": 0.0,
                        "W_phason": W_ph, "E_ledger": e_led, "dE_ledger": e_led - E0,
                        "gauss_err": 0.0, "div_B_max": 0.0, "norm_drift": dn,
                        "is_pop_ckpt": 1.0 if is_ck else 0.0,
                    }
                )

        _rec(0, 0.0, phi0, True)
        for st in range(n_steps):
            tn, tm, tn1 = st * dt, (st + 0.5) * dt, (st + 1) * dt
            vh = v + (0.5 * dt / M_core) * f_cur
            cm = c + 0.5 * dt * vh
            mc_m, _ = self.mass_and_grad(cm)
            dph_n = self.phason_dm(_phason_pulse_angle(tn, phi0, A_ph, w_ph, Tp), lam_ph, g_vec, phi0)
            dph_m = self.phason_dm(_phason_pulse_angle(tm, phi0, A_ph, w_ph, Tp), lam_ph, g_vec, phi0)
            dph_n1 = self.phason_dm(_phason_pulse_angle(tn1, phi0, A_ph, w_ph, Tp), lam_ph, g_vec, phi0)
            hm = self.build_H_real(mc_m + dph_m)
            hsh = hm - E_ref * self.M_flat
            p_new, info = gmres(self.M_flat + 0.5j * dt * hsh, (self.M_flat - 0.5j * dt * hsh) @ psi[:, 0], x0=psi[:, 0], M=self.M_pre, rtol=1e-12, atol=0.0, restart=30)
            assert info == 0
            W_ph += float(np.dot(self.chirality_sc(psi[:, 0]), dph_m - dph_n)) + float(np.dot(self.chirality_sc(p_new), dph_n1 - dph_m))
            psi = p_new[:, None]
            c = cm + 0.5 * dt * vh
            mc, dm_dc = self.mass_and_grad(c)
            f_hf = -np.einsum("c,ckd->kd", self.chirality_sc(psi[:, 0]), dm_dc)
            f_hf -= f_hf.mean(axis=0, keepdims=True)
            v_core, f_core = self.core_potential_and_force(c)
            f_cur = f_hf + f_core
            v = vh + (0.5 * dt / M_core) * f_cur
            e_kd = float(np.real(np.vdot(psi[:, 0], self.build_H_real(mc + dph_n1) @ psi[:, 0])))
            nxt = st + 1
            _rec(nxt, tn1, _phason_pulse_angle(tn1, phi0, A_ph, w_ph, Tp), nxt == step_Tp or nxt == n_steps)

        return {
            "label": label, "system": "Cubic_8x8x8", "w_ratio": float(w_ratio), "area_mult": 0.90,
            "q_charge": 0.0, "backaction": False, "d_max": d_max, "d_end": float(np.linalg.norm(c[1] - c[0])),
            "fission": bool(d_max > 3.4), "P_1s_Tp": p0_tp, "P_1s_star_Tp": p1_tp,
            "W_phason": W_ph, "T_kin_max": tkin_max, "E_em_max": 0.0, "E_elec_max": 0.0, "E_mag_max": 0.0,
            "max_dE_ledger": max_dE, "max_gauss_err": 0.0, "max_div_B": 0.0, "max_norm_drift": max_dn,
            "rows": rows, "elapsed_s": float(time.perf_counter() - t0),
        }

    def run_ph4_coupled_maxwell(
        self,
        label: str,
        q_charge: float,
        w_ratio: float,
        A_ph: float,
        Tp: float,
        T_end: float,
        dt: float,
        M_core: float,
        lam_ph: float,
        g_vec: np.ndarray,
        phi0: float,
        record_every: int = 4,
        gmres_rtol: float = 1e-14,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        cal = self.calib
        qf = float(q_charge)
        w_ph = float(w_ratio) * float(cal["w0"])
        E_ref = float(cal["E_1s"])
        c = cal["c_eq"].copy()
        v = np.zeros_like(c)
        mc, dm_dc = self.mass_and_grad(c)
        pt = self.to_tilde_zero(cal["v_1s_s"], mc)
        a_ind = np.zeros(self.N1, dtype=np.float64)
        e_ind = np.zeros(self.N1, dtype=np.float64)
        b_ind = np.zeros(self.N2, dtype=np.float64)
        rho0 = np.zeros(self.N0, dtype=np.float64)
        np.add.at(rho0, self.base_all, qf * (np.abs(pt) ** 2))
        ops = self.build_ops(a_ind, qf, mc)
        psi = self._apply_S(ops, pt)
        f_hf = -np.einsum("c,ckd->kd", self.chirality_A(ops, psi), dm_dc)
        f_hf -= f_hf.mean(axis=0, keepdims=True)
        v_core, f_core = self.core_potential_and_force(c)
        f_cur = f_hf + f_core
        e_kd = float(np.real(np.vdot(psi, self._apply_HM(ops, psi))))
        E0 = v_core + e_kd
        W_ph = 0.0
        d_max = float(cal["d_eq"])
        tkin_max = 0.0
        e_em_max = 0.0
        e_el_max = 0.0
        e_mg_max = 0.0
        max_dE = 0.0
        max_g = 0.0
        max_db = 0.0
        max_dn = 0.0
        n_steps = int(round(T_end / dt))
        step_Tp = int(round(Tp / dt))
        p0_tp, p1_tp = 1.0, 0.0
        rows: list[dict[str, float]] = []

        def _cn_cub(ops_m: tuple, psi_n: np.ndarray) -> np.ndarray:
            d0_a, d1_a, d2_a, m1_a, m2_a, m1m_a, m2m_a, _, _, m0_d, m3_d, _, _, iz = ops_m
            if iz:
                def _mv(x: np.ndarray) -> np.ndarray:
                    mx = self._apply_M(ops_m, x)
                    hx = self._apply_HM(ops_m, x) - E_ref * mx
                    return mx + 0.5j * dt * hx

                mx_n = self._apply_M(ops_m, psi_n)
                rhs = mx_n - 0.5j * dt * (self._apply_HM(ops_m, psi_n) - E_ref * mx_n)
                sol, info = gmres(LinearOperator((self.N_tot, self.N_tot), matvec=_mv, dtype=np.complex128), rhs, x0=psi_n, M=self.M_pre, rtol=gmres_rtol, atol=0.0, restart=30)
                assert info == 0
                return sol
            m_a = block_diag([self._s0_diag, m1_a, m2_a, self._s3_diag], format="csr")
            hm_a = bmat(
                [
                    [diags(m0_d), -1j * (d0_a.conj().T @ m1_a), self._Z02, self._Z03],
                    [1j * (m1_a @ d0_a), -m1m_a, -1j * (d1_a.conj().T @ m2_a), self._Z13],
                    [self._Z02.T, 1j * (m2_a @ d1_a), m2m_a, -1j * (d2_a.conj().T @ self._s3_diag)],
                    [self._Z03.T, self._Z13.T, 1j * (self._s3_diag @ d2_a), diags(-m3_d)],
                ],
                format="csr",
            )
            hm_sh = hm_a - E_ref * m_a
            a_cn = m_a + 0.5j * dt * hm_sh
            rhs = (m_a - 0.5j * dt * hm_sh) @ psi_n
            inv_d = 1.0 / a_cn.diagonal()
            sol, info = gmres(a_cn, rhs, x0=psi_n, M=LinearOperator(a_cn.shape, matvec=lambda x, d=inv_d: d * x, dtype=np.complex128), rtol=gmres_rtol, atol=0.0, restart=30)
            assert info == 0
            return sol

        def _rec(st: int, t: float, phi_v: float, is_ck: bool) -> None:
            nonlocal p0_tp, p1_tp, d_max, tkin_max, e_em_max, e_el_max, e_mg_max, max_dE, max_g, max_db, max_dn
            tk = 0.5 * M_core * float(np.sum(v * v))
            e_el = 0.5 * float(e_ind @ (self.M1_flat @ e_ind))
            e_mg = 0.5 * float(b_ind @ (self.M2_flat @ b_ind))
            e_em = e_el + e_mg
            e_led = tk + v_core + e_kd + e_em - W_ph
            d_u = float(np.linalg.norm(c[1] - c[0]))
            d_mi = float(np.linalg.norm(self.min_image_vec(c[1] - c[0])))
            d_max = max(d_max, d_u)
            tkin_max = max(tkin_max, tk)
            e_el_max, e_mg_max, e_em_max = max(e_el_max, e_el), max(e_mg_max, e_mg), max(e_em_max, e_em)
            max_dE = max(max_dE, abs(e_led - E0))
            rho = np.zeros(self.N0, dtype=np.float64)
            np.add.at(rho, self.base_all, qf * (np.abs(pt) ** 2))
            g_err = float(np.max(np.abs(-(self._d0T @ (self.M1_flat @ e_ind)) - (rho - rho0))))
            divb = float(np.max(np.abs(self.d2 @ b_ind)))
            dn = abs(float(np.real(np.vdot(pt, pt))) - 1.0)
            max_g, max_db, max_dn = max(max_g, g_err), max(max_db, divb), max(max_dn, dn)
            p0_c, p1_c = (p0_tp, p1_tp)
            if is_ck:
                mc_tot = mc + self.phason_dm(phi_v, lam_ph, g_vec, phi0)
                _, v2 = self.solve_1s_pair(mc_tot)
                p0_c = float(abs(np.vdot(self.to_tilde_zero(v2[:, 0], mc_tot), pt)) ** 2)
                p1_c = float(abs(np.vdot(self.to_tilde_zero(v2[:, 1], mc_tot), pt)) ** 2)
                if st == step_Tp:
                    p0_tp, p1_tp = p0_c, p1_c
            if st % record_every == 0 or st == n_steps or st == step_Tp:
                rows.append(
                    {
                        "step": float(st), "t": float(t), "phi_ph": float(phi_v),
                        "d_mi": d_mi, "d_unw": d_u, "P_1s": p0_c, "P_1s_star": p1_c,
                        "T_kin": tk, "V_core": v_core, "E_kd": e_kd,
                        "E_elec_ind": e_el, "E_mag_ind": e_mg, "E_em_ind": e_em,
                        "W_phason": W_ph, "E_ledger": e_led, "dE_ledger": e_led - E0,
                        "gauss_err": g_err, "div_B_max": divb, "norm_drift": dn,
                        "is_pop_ckpt": 1.0 if is_ck else 0.0,
                    }
                )

        _rec(0, 0.0, phi0, True)
        for st in range(n_steps):
            tn, tm, tn1 = st * dt, (st + 0.5) * dt, (st + 1) * dt
            vh = v + (0.5 * dt / M_core) * f_cur
            cm = c + 0.5 * dt * vh
            a_m = a_ind - 0.5 * dt * e_ind
            b_m = b_ind - 0.5 * dt * (self.d1 @ e_ind)
            mc_m, _ = self.mass_and_grad(cm)
            dph_n = self.phason_dm(_phason_pulse_angle(tn, phi0, A_ph, w_ph, Tp), lam_ph, g_vec, phi0)
            dph_m = self.phason_dm(_phason_pulse_angle(tm, phi0, A_ph, w_ph, Tp), lam_ph, g_vec, phi0)
            dph_n1 = self.phason_dm(_phason_pulse_angle(tn1, phi0, A_ph, w_ph, Tp), lam_ph, g_vec, phi0)
            ops_m = self.build_ops(a_m, qf, mc_m + dph_m)
            psi_n = self._apply_S(ops_m, pt)
            psi_np1 = _cn_cub(ops_m, psi_n)
            pt_np1 = self._apply_M_sqrt(ops_m, psi_np1)
            jd = self.exact_noether_current(ops_m, a_m, qf, 0.5 * (pt + pt_np1))
            W_ph += float(np.dot(self.chirality_A(ops_m, psi_n), dph_m - dph_n)) + float(np.dot(self.chirality_A(ops_m, psi_np1), dph_n1 - dph_m))
            e_ind = e_ind + dt * self._lu_M1.solve(self._d1T @ (self.M2_flat @ b_m) - jd)
            b_ind = b_m - 0.5 * dt * (self.d1 @ e_ind)
            a_ind = a_m - 0.5 * dt * e_ind
            pt = pt_np1
            c = cm + 0.5 * dt * vh
            mc, dm_dc = self.mass_and_grad(c)
            ops = self.build_ops(a_ind, qf, mc + dph_n1)
            psi = self._apply_S(ops, pt)
            f_hf = -np.einsum("c,ckd->kd", self.chirality_A(ops, psi), dm_dc)
            f_hf -= f_hf.mean(axis=0, keepdims=True)
            v_core, f_core = self.core_potential_and_force(c)
            f_cur = f_hf + f_core
            e_kd = float(np.real(np.vdot(psi, self._apply_HM(ops, psi))))
            v = vh + (0.5 * dt / M_core) * f_cur
            nxt = st + 1
            _rec(nxt, tn1, _phason_pulse_angle(tn1, phi0, A_ph, w_ph, Tp), nxt == step_Tp or nxt == n_steps)

        return {
            "label": label, "system": "Cubic_8x8x8", "w_ratio": float(w_ratio), "area_mult": 0.40,
            "q_charge": qf, "backaction": True, "d_max": d_max, "d_end": float(np.linalg.norm(c[1] - c[0])),
            "fission": bool(d_max > 3.4), "P_1s_Tp": p0_tp, "P_1s_star_Tp": p1_tp,
            "W_phason": W_ph, "T_kin_max": tkin_max, "E_em_max": e_em_max, "E_elec_max": e_el_max, "E_mag_max": e_mg_max,
            "max_dE_ledger": max_dE, "max_gauss_err": max_g, "max_div_B": max_db, "max_norm_drift": max_dn,
            "rows": rows, "elapsed_s": float(time.perf_counter() - t0),
        }


class PeriodicAKNPhasonEngine:
    r"""Phason-driven geometric reactions engine on the periodic ``AKN 3/2`` 3-torus."""

    def __init__(self, n_poles: int = 14, calib: dict[str, Any] | None = None) -> None:
        t0 = time.perf_counter()
        self.pf: PeriodicAKNPhotofissionEngine = PeriodicAKNPhotofissionEngine(n_poles=int(n_poles), calib=calib)
        self.rad: PeriodicAKNRadiativeEhrenfestEngine = self.pf.rad
        self.base: PeriodicAKNEhrenfestEngine = self.pf.base
        self.calib: dict[str, Any] = self.pf.calib
        if calib is None:
            self._refine_equilibrium_tight()
        b = self.base
        self.N0, self.N1, self.N2, self.N3 = b.N0, b.N1, b.N2, b.N3
        self.N_tot: int = b.N_tot
        self.L_box: float = b.L_box
        self.V_tot: float = float(np.sum(b.cell_vols))

        basis = build_rational_perp_basis(p=2, q=3)
        self.b_perp_r: np.ndarray = basis["b_perp_r"]
        self.t_mat: np.ndarray = basis["t_mat"]
        self.perp_orth_err: float = float(basis["perp_orth_err"])
        self.n_rt: np.ndarray = basis["n_rt"]
        self.h_rt: np.ndarray = basis["h_rt"]
        self.h_rt_mean: float = float(basis["h_rt_mean"])

        perp = reconstruct_perp_coords(b.akn, self.b_perp_r, b.cell_vn, self.n_rt, self.h_rt, W0_DEFAULT)
        self.x_perp_v: np.ndarray = perp["x_perp_v"]
        self.x_perp_c: np.ndarray = perp["x_perp_c"]
        self.bfs_loop_err: float = float(perp["loop_err"])
        self.min_window_margin: float = float(perp["min_margin"])

        # Exact cell-wise 1s <-> 1s* transition chirality vector <1s | dH/dm_c | 1s*>
        self.t_c: np.ndarray = _cell_transition_vector(
            b.M0_S, b.S1_map, b.S2_map, b.s3,
            b._m1_row_csr, b._m1_col_csr, b._m2_row_csr, b._m2_col_csr,
            b.N0, b.N1, b.N2,
            self.calib["v_1s_s"], self.calib["v_1ss_s"],
        )

        # Optimize fundamental 5-fold axis (diagnostics) and 3rd-harmonic axis (Ph2-Ph4)
        self.a_fund, self.g_fund, self.phi0_fund, self.v01_fund_unit = self._pick_best_axis(mult=1.0)
        self.a_dyn, self.g_dyn, self.phi0_dyn, self.v01_dyn_unit = self._pick_best_axis(mult=3.0)

        # Orthogonal 2D perpendicular-space frame anchored on a_dyn for Ph2B Berry holonomy loops
        self.e1_perp: np.ndarray = self.b_perp_r[:, self.a_dyn].copy()
        self.e1_perp /= float(np.linalg.norm(self.e1_perp))
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(self.e1_perp[0])) > 0.8:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        e2p = ref - float(np.dot(ref, self.e1_perp)) * self.e1_perp
        self.e2_perp: np.ndarray = e2p / float(np.linalg.norm(e2p))
        self.g1_2d: np.ndarray = (math.pi / self.h_rt_mean) * self.e1_perp
        self.g2_2d: np.ndarray = (math.pi / self.h_rt_mean) * self.e2_perp

        self._lu_r_berry: Any = None
        self.build_s: float = float(time.perf_counter() - t0)

    def _refine_equilibrium_tight(self) -> None:
        """Tighten 3D zero-torque dimer equilibrium to ``|g| ~ 1e-10`` for quiet Maxwell null."""
        b = self.base
        r = self.rad
        cal = self.calib

        def _fg(x: np.ndarray) -> tuple[float, np.ndarray]:
            c2 = x.reshape(2, 3)
            mc, dm = b.mass_and_grad(c2)
            ev, vec, _ = b.solve_positive_modes(mc, sigma=1.05, k_eig=8, tol=1e-13)
            ev1, v1, _ = b.select_1s_modes(ev, vec, 1)
            f_hf = b.hf_force(c2, v1, dm_dc=dm)
            vc, fc = b.core_potential_and_force(c2, alpha_c=0.0)
            return float(ev1[0]) + vc, -(f_hf + fc).ravel()

        res = minimize(_fg, cal["c_eq"].ravel(), method="BFGS", jac=True, options={"gtol": 1e-10, "maxiter": 25})
        c_eq = res.x.reshape(2, 3)
        r_vec = c_eq[1] - c_eq[0]
        d_eq = float(np.linalg.norm(r_vec))
        e_par = r_vec / d_eq
        ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        e_perp = ex - float(np.dot(ex, e_par)) * e_par
        e_perp /= float(np.linalg.norm(e_perp))
        h_par = self.pf.harmonic_form(e_par)
        h_perp = self.pf.harmonic_form(e_perp)
        mc_eq, _ = b.mass_and_grad(c_eq)
        ev, vec, _ = b.solve_positive_modes(mc_eq, sigma=1.08, k_eig=12, tol=1e-13)
        ev2, v2, _ = b.select_1s_modes(ev, vec, 2)
        cal.update(
            {
                "c_eq": c_eq,
                "mc_eq": mc_eq,
                "d_eq": d_eq,
                "grad_norm": float(np.linalg.norm(res.jac)),
                "e_par": e_par,
                "e_perp": e_perp,
                "h_par": h_par,
                "h_perp": h_perp,
                "E_1s": float(ev2[0]),
                "E_1ss": float(ev2[1]),
                "w0": float(ev2[1] - ev2[0]),
                "v_1s_s": v2[:, 0].copy(),
                "v_1ss_s": v2[:, 1].copy(),
                "pt_1s": r.to_tilde_zero(v2[:, 0], mc_eq),
                "pt_1ss": r.to_tilde_zero(v2[:, 1], mc_eq),
            }
        )

    def _pick_best_axis(self, mult: float) -> tuple[int, np.ndarray, float, float]:
        best: tuple[float, int, np.ndarray, float] = (-1.0, -1, np.zeros(3), 0.0)
        vols = self.base.cell_vols
        for a in range(6):
            g = float(mult) * (math.pi / self.h_rt_mean) * self.b_perp_r[:, a]
            ph = self.x_perp_c @ g
            c_v = np.cos(ph)
            s_v = np.sin(ph)
            c_v = c_v - float(np.dot(vols, c_v)) / self.V_tot
            s_v = s_v - float(np.dot(vols, s_v)) / self.V_tot
            mc_c = float(self.t_c @ (-c_v))
            mc_s = float(self.t_c @ (-s_v))
            amp = math.hypot(mc_c, mc_s)
            if amp > best[0]:
                best = (amp, a, g, math.atan2(mc_s, mc_c))
        return best[1], best[2], best[3], best[0]

    def phason_mass_and_deriv(
        self,
        phi: float,
        phidot: float = 0.0,
        lam_ph: float = 1.0,
        g_vec: np.ndarray | None = None,
        phi0: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return zero-mean phason cell-mass perturbation ``(dm_ph, dm_ph_dot)``."""
        g = self.g_dyn if g_vec is None else g_vec
        p_ref = self.phi0_dyn if phi0 is None else float(phi0)
        ph_x = self.x_perp_c @ g
        raw = np.sin(ph_x - float(phi)) - np.sin(ph_x - p_ref)
        raw = raw - float(np.dot(self.base.cell_vols, raw)) / self.V_tot
        if phidot == 0.0:
            return float(lam_ph) * raw, np.zeros(self.N3, dtype=np.float64)
        raw_d = -np.cos(ph_x - float(phi)) * float(phidot)
        raw_d = raw_d - float(np.dot(self.base.cell_vols, raw_d)) / self.V_tot
        return float(lam_ph) * raw, float(lam_ph) * raw_d

    def A_ph_pi(self, Tp: float, lam_ph: float = 1.0) -> float:
        """Return exact RWA phason pi-pulse amplitude ``2 pi / (V_ph01 * Tp)``."""
        return 2.0 * math.pi / (float(lam_ph) * self.v01_dyn_unit * float(Tp))

    def run_startup_audits(self) -> dict[str, float]:
        """Execute all mandatory startup audits before Exp Ph1-Ph4."""
        b = self.base
        cal = self.calib
        L = self.L_box

        # 1. Exact 3D Phason Pumping Theorems 1 & 2
        akn_p1 = build_shifted_akn_snapshot(W0_DEFAULT + DW_X_FUND, expected_L=L)
        thm1_err = _match_shifted_positions_err(
            b.akn.pos0, akn_p1.pos0, np.array([-L / (PHI * PHI), 0.0, 0.0], dtype=np.float64), L
        )
        akn_p2 = build_shifted_akn_snapshot(W0_DEFAULT + self.b_perp_r[:, 0], expected_L=L)
        thm2_err = _match_shifted_positions_err(b.akn.pos0, akn_p2.pos0, -b.akn.b_par[:, 0], L)
        assert thm1_err < 1e-13, f"Pumping Thm 1 err {thm1_err:.3e}"
        assert thm2_err < 1e-13, f"Pumping Thm 2 err {thm2_err:.3e}"

        # 2. Exact HF core force vs central FD at phi_ph != phi0 & exact phason power identity
        phi_test = self.phi0_dyn + 0.65
        dph_t, dph_dphi = self.phason_mass_and_deriv(phi_test, phidot=1.0, lam_ph=1.0)
        rng = np.random.default_rng(29)
        psi_t = rng.standard_normal(self.N_tot) + 1j * rng.standard_normal(self.N_tot)
        psi_t /= math.sqrt(float(np.real(np.vdot(psi_t, b.M_flat @ psi_t))))
        c2 = cal["c_eq"].copy()
        mc2, dm_dc = b.mass_and_grad(c2)
        sc_t = b.chirality_sc(psi_t)
        f_ana = -np.einsum("c,ckd->kd", sc_t, dm_dc)
        f_fd = np.zeros(3, dtype=np.float64)
        eps = 1e-6
        for ax in range(3):
            cp, cm = c2.copy(), c2.copy()
            cp[0, ax] += eps
            cm[0, ax] -= eps
            ep = float(np.real(np.vdot(psi_t, b.build_H_real(b.mass_and_grad(cp)[0] + dph_t) @ psi_t)))
            em = float(np.real(np.vdot(psi_t, b.build_H_real(b.mass_and_grad(cm)[0] + dph_t) @ psi_t)))
            f_fd[ax] = -(ep - em) / (2.0 * eps)
        hf_fd_err = float(np.linalg.norm(f_ana[0] - f_fd) / np.linalg.norm(f_fd))
        assert hf_fd_err < 1e-6, f"HF(phi!=phi0) FD err: {hf_fd_err:.3e}"

        p_lhs = float(np.dot(sc_t, dph_dphi))
        p_rhs = float(np.real(np.vdot(psi_t, (b.build_H_real(dph_dphi) - b.D_kin_r) @ psi_t)))
        power_id_err = abs(p_lhs - p_rhs)
        assert power_id_err < 1e-14, f"Phason power identity err: {power_id_err:.3e}"

        # 3. Fixed-core 20-step phason Rabi verification vs exact 2-level TDSE
        Tp_r = 120.0
        dt_r = 0.20
        A_r = 0.25 * self.A_ph_pi(Tp_r, lam_ph=1.0)
        w0 = float(cal["w0"])
        E_ref = float(cal["E_1s"])
        p0_s, p1_s = cal["v_1s_s"], cal["v_1ss_s"]
        psi_r = p0_s.astype(np.complex128)
        c2l = np.array([1.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128)
        for st in range(20):
            tm = (st + 0.5) * dt_r
            phi_m = _phason_pulse_angle(tm, self.phi0_dyn, A_r, w0, Tp_r)
            dph_m, _ = self.phason_mass_and_deriv(phi_m, 0.0, lam_ph=1.0)
            hm = b.build_H_real(cal["mc_eq"] + dph_m)
            hsh = hm - E_ref * b.M_flat
            psi_r, info = gmres(b.M_flat + 0.5j * dt_r * hsh, (b.M_flat - 0.5j * dt_r * hsh) @ psi_r, x0=psi_r, M=b.M_pre, rtol=1e-13, atol=0.0, restart=30)
            assert info == 0
            hd = b.build_H_real(dph_m) - b.D_kin_r
            h2l = np.array(
                [[float(p0_s @ (hd @ p0_s)), float(p0_s @ (hd @ p1_s))], [float(p1_s @ (hd @ p0_s)), w0 + float(p1_s @ (hd @ p1_s))]],
                dtype=np.complex128,
            )
            c2l = np.linalg.solve(np.eye(2) + 0.5j * dt_r * h2l, (np.eye(2) - 0.5j * dt_r * h2l) @ c2l)
        p_akn_r = float(abs(np.vdot(p1_s, b.M_flat @ psi_r)) ** 2)
        p_2l_r = float(abs(c2l[1]) ** 2)
        rabi_rel_err = abs(p_akn_r - p_2l_r) / max(p_2l_r, 1e-12)
        assert rabi_rel_err < 1e-3, f"Phason 20-step Rabi mismatch: {rabi_rel_err:.4%}"

        # 4. Silent zero-phason control (A_ph=0, E_ext=0, backaction=True, q=1.5)
        sil = self.run_phason_dynamics(
            label="startup_silent",
            w_ratio=1.0,
            area_mult=0.0,
            Tp=18.0,
            T_end=18.0,
            dt=0.18,
            M_core=12.0,
            lam_ph=1.0,
            backaction=True,
            q_charge=1.5,
            record_every=10,
            gmres_rtol=1e-14,
        )
        sil_d_dev = float(max(abs(row["d_unw"] - float(cal["d_eq"])) for row in sil["rows"]))
        sil_rel_dE = float(sil["max_dE_ledger"] / max(abs(sil["E_ledger_0"]), 1e-12))
        assert sil_d_dev < 0.005, f"Silent dimer drift: {sil_d_dev:.3e}"
        assert sil_rel_dE < 1e-8, f"Silent rel dE/E: {sil_rel_dE:.3e}"
        assert sil["E_em_max"] < 1e-18, f"Silent EM noise: {sil['E_em_max']:.3e}"

        return {
            "perp_orth_err": self.perp_orth_err,
            "bfs_loop_err": self.bfs_loop_err,
            "min_window_margin": self.min_window_margin,
            "pump_thm1_err": thm1_err,
            "pump_thm2_err": thm2_err,
            "hf_fd_err": hf_fd_err,
            "power_id_err": power_id_err,
            "rabi_20_P_akn": p_akn_r,
            "rabi_20_P_2l": p_2l_r,
            "rabi_20_rel_err": rabi_rel_err,
            "silent_d_dev": sil_d_dev,
            "silent_rel_dE": sil_rel_dE,
            "silent_E_em_max": float(sil["E_em_max"]),
        }

    def run_ph1a_retiling_cascade(self, n_steps: int = 25) -> list[dict[str, float]]:
        """Run fundamental phason-period discrete 6D->3D re-tiling cascade (Exp Ph1A)."""
        L = self.L_box
        s_grid = np.linspace(0.0, 1.0, n_steps)
        prev_p: np.ndarray | None = None
        cum_flips = 0
        raw_phases: list[float] = []
        rows: list[dict[str, float]] = []
        exact_dx = -L / (PHI * PHI)

        for st, sk in enumerate(s_grid):
            akn = build_shifted_akn_snapshot(W0_DEFAULT + float(sk) * DW_X_FUND, expected_L=L)
            cur_p = np.mod(akn.pos0, L)
            raw_phases.append(float(np.angle(np.mean(np.exp(4j * math.pi * cur_p[:, 0] / L)))))
            step_flips = 0
            max_hop_err = 0.0
            if prev_p is not None:
                dc, _ = cKDTree(cur_p, boxsize=L).query(prev_p, k=1)
                dp, _ = cKDTree(prev_p, boxsize=L).query(cur_p, k=1)
                old_i = np.where(dc > 1e-6)[0]
                new_i = np.where(dp > 1e-6)[0]
                assert len(old_i) == len(new_i), "Flip vertex count mismatch"
                step_flips = int(len(old_i))
                cum_flips += step_flips
                if step_flips > 0:
                    dr = cur_p[new_i][None, :, :] - prev_p[old_i][:, None, :]
                    dr -= L * np.round(dr / L)
                    dmat = np.linalg.norm(dr, axis=2)
                    ri, ci = linear_sum_assignment(np.abs(dmat - D_HOP_EXACT))
                    max_hop_err = float(np.max(np.abs(dmat[ri, ci] - D_HOP_EXACT)))
                    assert max_hop_err < 1e-12, f"Non-universal flip hop err={max_hop_err:.3e}"
            prev_p = cur_p
            rows.append(
                {
                    "step": float(st),
                    "s": float(sk),
                    "N0": float(akn.N0),
                    "N1": float(akn.N1),
                    "N2": float(akn.N2),
                    "N3": float(akn.N3),
                    "chi": float(akn.N0 - akn.N1 + akn.N2 - akn.N3),
                    "step_flips": float(step_flips),
                    "cum_flips": float(cum_flips),
                    "max_hop_err": max_hop_err,
                    "dx_pump": 0.0,
                    "exact_dx_target": exact_dx,
                }
            )

        ph_unw = np.unwrap(np.asarray(raw_phases, dtype=np.float64))
        dx_pump = (ph_unw - ph_unw[0]) * L / (4.0 * math.pi)
        for row, dx in zip(rows, dx_pump):
            row["dx_pump"] = float(dx)
        assert abs(float(dx_pump[-1]) - exact_dx) < 1e-12, f"Pump err: {dx_pump[-1] - exact_dx:.3e}"
        return rows

    def run_ph2a_adiabatic_pump(self, n_steps: int = 25, lam_ph: float = 0.45) -> list[dict[str, float]]:
        """Sweep 1D global 5-fold phason phase ``phi in [0, 2pi]`` at zero E-field (Exp Ph2A)."""
        b = self.base
        cal = self.calib
        c_eq = cal["c_eq"]
        d0 = np.linalg.norm(b.min_image_vec(b.pos_all - c_eq[0]), axis=1)
        d1 = np.linalg.norm(b.min_image_vec(b.pos_all - c_eq[1]), axis=1)
        sgn_v = np.where(np.abs(d0 - d1) < 1e-12, 0.0, np.where(d0 < d1, 1.0, -1.0))
        ctr = 0.5 * (c_eq[0] + c_eq[1])
        r_par = b.min_image_vec(b.pos_all - ctr) @ cal["e_par"]
        r_par = np.where(np.abs(np.abs(r_par) - 0.5 * self.L_box) < 1e-12, 0.0, r_par)
        rows: list[dict[str, float]] = []
        for idx, phi in enumerate(np.linspace(0.0, 2.0 * math.pi, n_steps)):
            dph, _ = self.phason_mass_and_deriv(float(phi), 0.0, lam_ph=lam_ph, g_vec=self.g_dyn, phi0=self.phi0_dyn)
            ev, vec, _ = b.solve_positive_modes(cal["mc_eq"] + dph, sigma=1.08, k_eig=12, tol=1e-11)
            ev2, v2, _ = b.select_1s_modes(ev, vec, 2)
            rho0 = b.nodal_density(v2[:, 0])
            rho1 = b.nodal_density(v2[:, 1])
            rows.append(
                {
                    "idx": float(idx),
                    "param": float(phi),
                    "E_1s": float(ev2[0]),
                    "E_1s_star": float(ev2[1]),
                    "dQ_0": float(np.sum(rho0 * sgn_v)),
                    "dQ_1": float(np.sum(rho1 * sgn_v)),
                    "p_x": float(np.sum(rho0 * r_par)),
                }
            )
        return rows

    def run_ph2b_berry_loop(
        self,
        R_w: float,
        n_pts: int = 48,
        phi_bias: float = 0.08,
        lam_2d: float = 0.45,
    ) -> dict[str, float]:
        """Compute gauge-invariant Pancharatnam-Berry phase around 2D perpendicular-space loop."""
        b = self.base
        r = self.rad
        cal = self.calib
        if self._lu_r_berry is None:
            sigma_lu = float(cal["E_1s"]) - 0.015
            self._lu_r_berry = splu((b.build_H_real(cal["mc_eq"]) - sigma_lu * b.M_flat).tocsc(), permc_spec="COLAMD")
        lu_r = self._lu_r_berry
        sp, sp_c = b.S_phase, np.conj(b.S_phase)

        def _pre(v: np.ndarray) -> np.ndarray:
            w = sp_c * v
            return sp * (lu_r.solve(w.real) + 1j * lu_r.solve(w.imag))

        a_bias = float(phi_bias) * cal["h_par"]
        ops0 = r.build_ops(a_bias, 1.0, cal["mc_eq"])
        d0a, d1a, d2a, m1a, m2a, _, _, _, _, _, _, _, _, _ = ops0
        m_a = block_diag([self.pf._s0_diag, m1a, m2a, self.pf._s3_diag], format="csc")
        h_kin = bmat(
            [
                [csc_matrix((b.N0, b.N0)), -1j * (d0a.conj().T @ m1a), self.pf._Z02, self.pf._Z03],
                [1j * (m1a @ d0a), csc_matrix((b.N1, b.N1)), -1j * (d1a.conj().T @ m2a), self.pf._Z13],
                [self.pf._Z20, 1j * (m2a @ d1a), csc_matrix((b.N2, b.N2)), -1j * (d2a.conj().T @ self.pf._s3_diag)],
                [self.pf._Z30, self.pf._Z31, 1j * (self.pf._s3_diag @ d2a), csc_matrix((b.N3, b.N3))],
            ],
            format="csc",
        )
        c1_0 = np.cos(self.x_perp_c @ self.g1_2d)
        c2_0 = np.cos(self.x_perp_c @ self.g2_2d)
        states: list[np.ndarray] = []
        vp = sp * cal["v_1s_s"]
        max_rn = 0.0
        for k in range(n_pts):
            th = 2.0 * math.pi * k / n_pts
            wv = float(R_w) * (math.cos(th) * self.e1_perp + math.sin(th) * self.e2_perp)
            dm = float(lam_2d) * (np.cos((self.x_perp_c - wv) @ self.g1_2d) + np.cos((self.x_perp_c - wv) @ self.g2_2d) - c1_0 - c2_0)
            dm -= float(np.dot(b.cell_vols, dm)) / self.V_tot
            opk = r.build_ops(a_bias, 1.0, cal["mc_eq"] + dm)
            hk = (h_kin + block_diag([diags(opk[9]), -opk[5], opk[6], diags(-opk[10])], format="csc")).tocsc()
            vk, _, rn, _ = _davidson_target(hk, m_a, _pre, vp, tol=1e-12, max_sub=32)
            assert rn < 1e-10, f"AKN Berry Davidson residual {rn:.2e} at R_w={R_w}, k={k}"
            max_rn = max(max_rn, rn)
            states.append(vk)
            vp = vk
        prod = 1.0 + 0.0j
        for k in range(n_pts):
            prod *= np.vdot(states[k], m_a @ states[(k + 1) % n_pts])
        gb = float(-np.angle(prod))
        return {"R_w": float(R_w), "phi_bias": float(phi_bias), "gamma_Berry": gb, "gamma_over_Rw2": gb / (float(R_w) ** 2), "max_eig_res": max_rn}

    def run_phason_dynamics(
        self,
        label: str,
        w_ratio: float,
        area_mult: float,
        Tp: float,
        T_end: float,
        dt: float = 0.18,
        M_core: float = 12.0,
        lam_ph: float = 1.0,
        backaction: bool = False,
        q_charge: float = 0.0,
        record_every: int = 4,
        gmres_rtol: float = 1e-12,
    ) -> dict[str, Any]:
        """Run one zero-E-field phason-driven Ehrenfest or coupled Maxwell-Ehrenfest trajectory."""
        t0 = time.perf_counter()
        b = self.base
        r = self.rad
        cal = self.calib
        dt_f = float(dt)
        qf = float(q_charge)
        E_ref = float(cal["E_1s"])
        w_ph = float(w_ratio) * float(cal["w0"])
        A_ph = float(area_mult) * self.A_ph_pi(Tp, lam_ph=lam_ph) if area_mult != 0.0 else 0.0
        n_steps = int(round(T_end / dt_f))
        step_Tp = int(round(Tp / dt_f))
        m1, m2, d1, d2 = b.M1_flat, b.M2_flat, b.d1, b.d2

        c = cal["c_eq"].copy()
        v = np.zeros_like(c)
        W_ph = 0.0
        d_max = float(cal["d_eq"])
        tkin_max = 0.0
        e_el_max = 0.0
        e_mg_max = 0.0
        e_em_max = 0.0
        max_dE = 0.0
        max_g = 0.0
        max_db = 0.0
        max_dn = 0.0
        p0_tp, p1_tp = 1.0, 0.0
        rows: list[dict[str, float]] = []

        if not backaction:
            psi = cal["v_1s_s"][:, None].astype(np.complex128)
            mc, dm_dc = b.mass_and_grad(c)
            f_cur = b.hf_force(c, psi, dm_dc=dm_dc) + b.core_potential_and_force(c, alpha_c=0.0)[1]
            v_core, _ = b.core_potential_and_force(c, alpha_c=0.0)
            e_kd = float(cal["E_1s"])
            e_led0 = v_core + e_kd

            def _rec_s(st: int, t: float, phi_v: float, is_ck: bool) -> None:
                nonlocal p0_tp, p1_tp, d_max, tkin_max, max_dE, max_dn
                tk = 0.5 * M_core * float(np.sum(v * v))
                e_led = tk + v_core + e_kd - W_ph
                d_u = float(np.linalg.norm(c[1] - c[0]))
                d_mi = float(np.linalg.norm(b.min_image_vec(c[1] - c[0])))
                d_max = max(d_max, d_u)
                tkin_max = max(tkin_max, tk)
                max_dE = max(max_dE, abs(e_led - e_led0))
                dn = abs(float(np.real(np.vdot(psi[:, 0], b.M_flat @ psi[:, 0]))) - 1.0)
                max_dn = max(max_dn, dn)
                p0_c, p1_c = (p0_tp, p1_tp)
                if is_ck:
                    dph_v, _ = self.phason_mass_and_deriv(phi_v, 0.0, lam_ph=lam_ph)
                    ev, vec, _ = b.solve_positive_modes(mc + dph_v, sigma=1.08, k_eig=12, tol=1e-11)
                    _, v2, _ = b.select_1s_modes(ev, vec, 2)
                    mp = b.M_flat @ psi[:, 0]
                    p0_c = float(abs(np.vdot(v2[:, 0], mp)) ** 2)
                    p1_c = float(abs(np.vdot(v2[:, 1], mp)) ** 2)
                    if st == step_Tp:
                        p0_tp, p1_tp = p0_c, p1_c
                if st % record_every == 0 or st == n_steps or st == step_Tp:
                    rows.append(
                        {
                            "step": float(st), "t": float(t), "phi_ph": float(phi_v),
                            "d_mi": d_mi, "d_unw": d_u, "P_1s": p0_c, "P_1s_star": p1_c,
                            "T_kin": tk, "V_core": v_core, "E_kd": e_kd,
                            "E_elec_ind": 0.0, "E_mag_ind": 0.0, "E_em_ind": 0.0,
                            "W_phason": W_ph, "E_ledger": e_led, "dE_ledger": e_led - e_led0,
                            "gauss_err": 0.0, "div_B_max": 0.0, "norm_drift": dn,
                            "is_pop_ckpt": 1.0 if is_ck else 0.0,
                        }
                    )

            _rec_s(0, 0.0, self.phi0_dyn, True)
            for st in range(n_steps):
                tn, tm, tn1 = st * dt_f, (st + 0.5) * dt_f, (st + 1) * dt_f
                vh = v + (0.5 * dt_f / M_core) * f_cur
                cm = c + 0.5 * dt_f * vh
                mc_m, _ = b.mass_and_grad(cm)
                dph_n, _ = self.phason_mass_and_deriv(_phason_pulse_angle(tn, self.phi0_dyn, A_ph, w_ph, Tp), 0.0, lam_ph=lam_ph)
                dph_m, _ = self.phason_mass_and_deriv(_phason_pulse_angle(tm, self.phi0_dyn, A_ph, w_ph, Tp), 0.0, lam_ph=lam_ph)
                dph_n1, _ = self.phason_mass_and_deriv(_phason_pulse_angle(tn1, self.phi0_dyn, A_ph, w_ph, Tp), 0.0, lam_ph=lam_ph)
                hm = b.build_H_real(mc_m + dph_m)
                hsh = hm - E_ref * b.M_flat
                p_new, info = gmres(b.M_flat + 0.5j * dt_f * hsh, (b.M_flat - 0.5j * dt_f * hsh) @ psi[:, 0], x0=psi[:, 0], M=b.M_pre, rtol=gmres_rtol, atol=0.0, restart=30)
                assert info == 0
                W_ph += float(np.dot(b.chirality_sc(psi[:, 0]), dph_m - dph_n)) + float(np.dot(b.chirality_sc(p_new), dph_n1 - dph_m))
                psi = p_new[:, None]
                c = cm + 0.5 * dt_f * vh
                mc, dm_dc = b.mass_and_grad(c)
                f_cur = b.hf_force(c, psi, dm_dc=dm_dc) + b.core_potential_and_force(c, alpha_c=0.0)[1]
                v_core, _ = b.core_potential_and_force(c, alpha_c=0.0)
                v = vh + (0.5 * dt_f / M_core) * f_cur
                e_kd = float(np.real(np.vdot(psi[:, 0], b.build_H_real(mc + dph_n1) @ psi[:, 0])))
                nxt = st + 1
                _rec_s(nxt, tn1, _phason_pulse_angle(tn1, self.phi0_dyn, A_ph, w_ph, Tp), nxt == step_Tp or nxt == n_steps)
        else:
            pt = cal["pt_1s"].copy()
            a_ind = np.zeros(self.N1, dtype=np.float64)
            e_ind = np.zeros(self.N1, dtype=np.float64)
            b_ind = np.zeros(self.N2, dtype=np.float64)
            rho0 = np.zeros(self.N0, dtype=np.float64)
            np.add.at(rho0, r.base_all, qf * (np.abs(pt) ** 2))
            mc, dm_dc = b.mass_and_grad(c)
            ops = r.build_ops(a_ind, qf, mc)
            psi_l = r._apply_S(ops, pt)
            f_hf = -np.einsum("c,ckd->kd", r.chirality_A(ops, psi_l), dm_dc)
            f_hf -= f_hf.mean(axis=0, keepdims=True)
            v_core, f_core = b.core_potential_and_force(c, alpha_c=0.0)
            f_cur = f_hf + f_core
            e_kd = float(np.real(np.vdot(psi_l, r._apply_HM(ops, psi_l))))
            e_led0 = v_core + e_kd

            def _rec_m(st: int, t: float, phi_v: float, is_ck: bool) -> None:
                nonlocal p0_tp, p1_tp, d_max, tkin_max, e_el_max, e_mg_max, e_em_max, max_dE, max_g, max_db, max_dn
                tk = 0.5 * M_core * float(np.sum(v * v))
                e_el = 0.5 * float(e_ind @ (m1 @ e_ind))
                e_mg = 0.5 * float(b_ind @ (m2 @ b_ind))
                e_em = e_el + e_mg
                e_led = tk + v_core + e_kd + e_em - W_ph
                d_u = float(np.linalg.norm(c[1] - c[0]))
                d_mi = float(np.linalg.norm(b.min_image_vec(c[1] - c[0])))
                d_max = max(d_max, d_u)
                tkin_max = max(tkin_max, tk)
                e_el_max, e_mg_max, e_em_max = max(e_el_max, e_el), max(e_mg_max, e_mg), max(e_em_max, e_em)
                max_dE = max(max_dE, abs(e_led - e_led0))
                rho = np.zeros(self.N0, dtype=np.float64)
                np.add.at(rho, r.base_all, qf * (np.abs(pt) ** 2))
                g_err = float(np.max(np.abs(-(self.pf._d0T @ (m1 @ e_ind)) - (rho - rho0))))
                divb = float(np.max(np.abs(d2 @ b_ind)))
                dn = abs(float(np.real(np.vdot(pt, pt))) - 1.0)
                max_g, max_db, max_dn = max(max_g, g_err), max(max_db, divb), max(max_dn, dn)
                p0_c, p1_c = (p0_tp, p1_tp)
                if is_ck:
                    dph_v, _ = self.phason_mass_and_deriv(phi_v, 0.0, lam_ph=lam_ph)
                    mc_tot = mc + dph_v
                    ev, vec, _ = b.solve_positive_modes(mc_tot, sigma=1.08, k_eig=12, tol=1e-11)
                    _, v2, _ = b.select_1s_modes(ev, vec, 2)
                    p0_c = float(abs(np.vdot(r.to_tilde_zero(v2[:, 0], mc_tot), pt)) ** 2)
                    p1_c = float(abs(np.vdot(r.to_tilde_zero(v2[:, 1], mc_tot), pt)) ** 2)
                    if st == step_Tp:
                        p0_tp, p1_tp = p0_c, p1_c
                if st % record_every == 0 or st == n_steps or st == step_Tp:
                    rows.append(
                        {
                            "step": float(st), "t": float(t), "phi_ph": float(phi_v),
                            "d_mi": d_mi, "d_unw": d_u, "P_1s": p0_c, "P_1s_star": p1_c,
                            "T_kin": tk, "V_core": v_core, "E_kd": e_kd,
                            "E_elec_ind": e_el, "E_mag_ind": e_mg, "E_em_ind": e_em,
                            "W_phason": W_ph, "E_ledger": e_led, "dE_ledger": e_led - e_led0,
                            "gauss_err": g_err, "div_B_max": divb, "norm_drift": dn,
                            "is_pop_ckpt": 1.0 if is_ck else 0.0,
                        }
                    )

            _rec_m(0, 0.0, self.phi0_dyn, True)
            for st in range(n_steps):
                tn, tm, tn1 = st * dt_f, (st + 0.5) * dt_f, (st + 1) * dt_f
                vh = v + (0.5 * dt_f / M_core) * f_cur
                cm = c + 0.5 * dt_f * vh
                a_m = a_ind - 0.5 * dt_f * e_ind
                b_m = b_ind - 0.5 * dt_f * (d1 @ e_ind)
                mc_m, _ = b.mass_and_grad(cm)
                dph_n, _ = self.phason_mass_and_deriv(_phason_pulse_angle(tn, self.phi0_dyn, A_ph, w_ph, Tp), 0.0, lam_ph=lam_ph)
                dph_m, _ = self.phason_mass_and_deriv(_phason_pulse_angle(tm, self.phi0_dyn, A_ph, w_ph, Tp), 0.0, lam_ph=lam_ph)
                dph_n1, _ = self.phason_mass_and_deriv(_phason_pulse_angle(tn1, self.phi0_dyn, A_ph, w_ph, Tp), 0.0, lam_ph=lam_ph)
                ops_m = r.build_ops(a_m, qf, mc_m + dph_m)
                psi_n = r._apply_S(ops_m, pt)
                psi_np1 = self.pf._cn_step_shifted(ops_m, psi_n, dt_f, E_ref, rtol=gmres_rtol)
                pt_np1 = r._apply_M_sqrt(ops_m, psi_np1)
                jd = r.exact_noether_current(ops_m, a_m, qf, 0.5 * (pt + pt_np1))
                W_ph += float(np.dot(r.chirality_A(ops_m, psi_n), dph_m - dph_n)) + float(np.dot(r.chirality_A(ops_m, psi_np1), dph_n1 - dph_m))
                e_ind = e_ind + dt_f * b._lu_M1.solve(self.pf._d1T @ (m2 @ b_m) - jd)
                b_ind = b_m - 0.5 * dt_f * (d1 @ e_ind)
                a_ind = a_m - 0.5 * dt_f * e_ind
                pt = pt_np1
                c = cm + 0.5 * dt_f * vh
                mc, dm_dc = b.mass_and_grad(c)
                ops = r.build_ops(a_ind, qf, mc + dph_n1)
                psi_l = r._apply_S(ops, pt)
                f_hf = -np.einsum("c,ckd->kd", r.chirality_A(ops, psi_l), dm_dc)
                f_hf -= f_hf.mean(axis=0, keepdims=True)
                v_core, f_core = b.core_potential_and_force(c, alpha_c=0.0)
                f_cur = f_hf + f_core
                e_kd = float(np.real(np.vdot(psi_l, r._apply_HM(ops, psi_l))))
                v = vh + (0.5 * dt_f / M_core) * f_cur
                nxt = st + 1
                _rec_m(nxt, tn1, _phason_pulse_angle(tn1, self.phi0_dyn, A_ph, w_ph, Tp), nxt == step_Tp or nxt == n_steps)

        return {
            "label": label, "system": "AKN_3/2", "w_ratio": float(w_ratio), "area_mult": float(area_mult),
            "q_charge": qf, "backaction": bool(backaction), "A_ph": float(A_ph), "E_ledger_0": float(e_led0),
            "d_max": float(d_max), "d_end": float(np.linalg.norm(c[1] - c[0])), "fission": bool(d_max > 3.4),
            "P_1s_Tp": float(p0_tp), "P_1s_star_Tp": float(p1_tp), "W_phason": float(W_ph),
            "T_kin_max": float(tkin_max), "E_elec_max": float(e_el_max), "E_mag_max": float(e_mg_max),
            "E_em_max": float(e_em_max), "max_dE_ledger": float(max_dE), "max_gauss_err": float(max_g),
            "max_div_B": float(max_db), "max_norm_drift": float(max_dn), "rows": rows,
            "elapsed_s": float(time.perf_counter() - t0),
        }


# Module-level multiprocessing worker hooks (Windows spawn safe)
_WORKER_PH: PeriodicAKNPhasonEngine | None = None


def _worker_init_ph(calib: dict[str, Any]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    global _WORKER_PH
    _WORKER_PH = PeriodicAKNPhasonEngine(n_poles=14, calib=calib)


def _worker_run_ph(spec: dict[str, Any]) -> dict[str, Any]:
    assert _WORKER_PH is not None
    return _WORKER_PH.run_phason_dynamics(**spec)
