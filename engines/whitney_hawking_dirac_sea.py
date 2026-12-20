r"""Metric-consistent Whitney curved-lapse Kähler–Dirac Hawking engine on pruned AKN bars.

Strict isolation & scope notes:
- Hybrid-Whitney module; imports ``core.quasicrystal_6d3d`` and
  ``engines.whitney_hodge_akn`` read-only.
- Zero FFT libraries or FFT routines are used anywhere.
- Supports three modes on the exact same orphan-free pruned AKN bar:
  1. ``"diag"``: pruned v1 diagonal barycentric Hodge stars (D0, D1, D2, D3).
  2. ``"whitney"``: full non-diagonal trilinear Whitney/Nedelec/RT mass matrices (M0..M3).
  3. ``"whitney_lumped_m0"``: lumped diagonal 0-form mass D0 paired with non-diagonal
     Whitney (M1, M2, M3), isolating M0-induced superluminal UV dispersion and cross-horizon
     tunneling on skewed aperiodic rhombohedra.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import itertools
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import cholesky, eigh, solve, solve_triangular, svd
from scipy.optimize import curve_fit
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.quasicrystal_6d3d import (  # noqa: E402
    _build_projection_matrices,
    _build_rt_acceptance_window,
)
from engines.whitney_hodge_akn import (  # noqa: E402
    PrunedWhitneyAKNComplex,
    _gl_w1_weights,
)

MODES: tuple[str, ...] = ("diag", "whitney", "whitney_lumped_m0")
_F_ORIENT_SIGNS: np.ndarray = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float64)


def _fermi_dirac(energy: np.ndarray, amp: float | np.ndarray, temp: float | np.ndarray) -> np.ndarray:
    """Overflow-safe Fermi-Dirac spectrum ``amp / (exp(energy / temp) + 1)``."""
    arg = np.clip(energy / temp, -500.0, 500.0)
    return amp / (np.exp(arg) + 1.0)


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute coefficient of determination R^2."""
    denom = max(float(np.sum((y_true - np.mean(y_true)) ** 2)), 1e-30)
    return float(1.0 - float(np.sum((y_true - y_pred) ** 2)) / denom)


def _smooth_window(x: np.ndarray, x1: float, x2: float, taper: float = 1.0) -> np.ndarray:
    """Cosine-tapered indicator function on [x1, x2] with roll-off width ``taper``."""
    w = np.zeros_like(x, dtype=np.float64)
    w[(x >= x1) & (x <= x2)] = 1.0
    if taper > 0.0:
        left = (x >= x1 - taper) & (x < x1)
        right = (x > x2) & (x <= x2 + taper)
        w[left] = 0.5 * (1.0 - np.cos(np.pi * (x[left] - (x1 - taper)) / taper))
        w[right] = 0.5 * (1.0 - np.cos(np.pi * ((x2 + taper) - x[right]) / taper))
    return w


def _build_reference_quadrature() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 8-point Gauss-Legendre quadrature nodes and reference shape products on [0,1]^3."""
    s3 = 0.5 / np.sqrt(3.0)
    nodes = (0.5 - s3, 0.5 + s3)
    gl_pts = np.asarray(
        [[x, y, z] for x in nodes for y in nodes for z in nodes], dtype=np.float64
    )
    n0_q = np.asarray(
        [
            [
                px * py * pz
                for px in (1.0 - x, x)
                for py in (1.0 - y, y)
                for pz in (1.0 - z, z)
            ]
            for x, y, z in gl_pts
        ],
        dtype=np.float64,
    )
    m0_q_ref = 0.125 * np.einsum("qi,qj->qij", n0_q, n0_q)
    w1_q = np.asarray(_gl_w1_weights(), dtype=np.float64)

    w2_q = np.zeros((8, 6, 3), dtype=np.float64)
    for qi, (x, y, z) in enumerate(gl_pts):
        w2_q[qi, 0, 0] = (1.0 - x) * _F_ORIENT_SIGNS[0]
        w2_q[qi, 1, 0] = x * _F_ORIENT_SIGNS[1]
        w2_q[qi, 2, 1] = (1.0 - y) * _F_ORIENT_SIGNS[2]
        w2_q[qi, 3, 1] = y * _F_ORIENT_SIGNS[3]
        w2_q[qi, 4, 2] = (1.0 - z) * _F_ORIENT_SIGNS[4]
        w2_q[qi, 5, 2] = z * _F_ORIENT_SIGNS[5]

    return gl_pts, m0_q_ref, w1_q, w2_q


def _count_face_components(cfn: np.ndarray) -> int:
    """Count face-adjacent connected components of 3-cells."""
    n3 = len(cfn)
    if n3 == 0:
        return 0
    f2c: dict[int, list[int]] = {}
    for ci in range(n3):
        for fid in cfn[ci]:
            f2c.setdefault(int(fid), []).append(ci)
    adj: list[list[int]] = [[] for _ in range(n3)]
    for pair in f2c.values():
        if len(pair) == 2:
            c0, c1 = pair
            adj[c0].append(c1)
            adj[c1].append(c0)
    seen = np.zeros(n3, dtype=bool)
    comps = 0
    for start in range(n3):
        if seen[start]:
            continue
        comps += 1
        stack = [start]
        seen[start] = True
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if not seen[nxt]:
                    seen[nxt] = True
                    stack.append(nxt)
    return comps


class FastPrunedAKNBar:
    r"""Fast padded-BFS builder for orphan-free pruned 3D AKN cylindrical waveguides.

    Filters the 6D -> 3D cut-and-project BFS directly inside a padded bounding
    cylinder ``|x| <= L_half + 1.5``, ``y^2 + z^2 <= (r_perp + 1.5)^2`` using the
    canonical ``W_RT`` acceptance window and shift ``(0.013, 0.017, 0.019)``,
    avoiding full ``R_phys = L + 1`` spherical generation while remaining bit-for-bit
    identical to ``PrunedWhitneyAKNComplex(..., domain_fn=...)``.
    """

    def __init__(
        self,
        L_half: float = 24.0,
        r_perp: float = 1.65,
        shift: tuple[float, float, float] | np.ndarray = (0.013, 0.017, 0.019),
    ) -> None:
        t0 = time.perf_counter()
        self.L_half: float = float(L_half)
        self.r_perp: float = float(r_perp)

        b_par, b_perp, _, _ = _build_projection_matrices()
        n_rt, h_rt = _build_rt_acceptance_window(b_perp)
        shift_arr = np.asarray(shift, dtype=np.float64)
        hops = np.vstack([np.eye(6, dtype=np.int32), -np.eye(6, dtype=np.int32)])

        l_pad = self.L_half + 1.5
        r_pad_sq = (self.r_perp + 1.5) ** 2
        r_cut_sq = self.r_perp ** 2

        start = (0, 0, 0, 0, 0, 0)
        visited = {start}
        q = deque([start])
        pts6_pad: list[tuple[int, int, int, int, int, int]] = []
        h_bound = float(h_rt[0]) - 1e-12

        while q:
            s = q.popleft()
            sv = np.asarray(s, dtype=np.float64)
            p_par = b_par @ sv
            if abs(float(p_par[0])) > l_pad or (float(p_par[1]) ** 2 + float(p_par[2]) ** 2) > r_pad_sq:
                continue
            p_perp = b_perp @ sv + shift_arr
            if float(np.max(np.abs(n_rt @ p_perp))) >= h_bound:
                continue
            pts6_pad.append(s)
            for h in hops:
                ns = (
                    s[0] + int(h[0]),
                    s[1] + int(h[1]),
                    s[2] + int(h[2]),
                    s[3] + int(h[3]),
                    s[4] + int(h[4]),
                    s[5] + int(h[5]),
                )
                if ns not in visited:
                    visited.add(ns)
                    q.append(ns)

        keep6: list[tuple[int, int, int, int, int, int]] = []
        pos_list: list[np.ndarray] = []
        for s in pts6_pad:
            p = b_par @ np.asarray(s, dtype=np.float64)
            if abs(float(p[0])) <= self.L_half and (float(p[1]) ** 2 + float(p[2]) ** 2) <= r_cut_sq:
                keep6.append(s)
                pos_list.append(p)

        pos_raw = np.asarray(pos_list, dtype=np.float64)
        s2i = {s: idx for idx, s in enumerate(keep6)}
        n0_r = len(keep6)

        nbr_pos = np.full((n0_r, 6), -1, dtype=np.int32)
        e_map_raw: dict[tuple[int, int], int] = {}
        ev_l: list[int] = []
        eu_l: list[int] = []
        for v, s in enumerate(keep6):
            for a in range(6):
                ns_list = list(s)
                ns_list[a] += 1
                u = s2i.get(tuple(ns_list), -1)  # type: ignore[arg-type]
                if u >= 0:
                    nbr_pos[v, a] = u
                    e_map_raw[(v, a)] = len(ev_l)
                    ev_l.append(v)
                    eu_l.append(u)

        pair_area = {
            (a, b): float(np.linalg.norm(np.cross(b_par[:, a], b_par[:, b])))
            for a, b in itertools.combinations(range(6), 2)
        }
        f_map_raw: dict[tuple[int, int, int], int] = {}
        f_es: list[tuple[int, int, int, int]] = []
        f_area_r: list[float] = []
        for v in range(n0_r):
            for a in range(6):
                va = int(nbr_pos[v, a])
                if va < 0:
                    continue
                for b in range(a + 1, 6):
                    vb = int(nbr_pos[v, b])
                    vab = int(nbr_pos[va, b]) if vb >= 0 else -1
                    if vab < 0:
                        continue
                    f_map_raw[(v, a, b)] = len(f_es)
                    f_es.append((e_map_raw[(v, a)], e_map_raw[(va, b)], e_map_raw[(vb, a)], e_map_raw[(v, b)]))
                    f_area_r.append(pair_area[(a, b)])

        used_v = np.zeros(n0_r, dtype=bool)
        used_e = np.zeros(len(ev_l), dtype=bool)
        used_f = np.zeros(len(f_es), dtype=bool)
        cells: list[tuple[tuple[int, int, int], tuple[int, ...], tuple[int, ...], tuple[int, ...], np.ndarray]] = []

        for v in range(n0_r):
            for a in range(6):
                va = int(nbr_pos[v, a])
                if va < 0:
                    continue
                for b in range(a + 1, 6):
                    vb = int(nbr_pos[v, b])
                    vab = int(nbr_pos[va, b]) if vb >= 0 else -1
                    if vab < 0:
                        continue
                    for c in range(b + 1, 6):
                        vc = int(nbr_pos[v, c])
                        vac = int(nbr_pos[va, c])
                        vbc = int(nbr_pos[vb, c])
                        vabc = int(nbr_pos[vab, c])
                        if vc < 0 or vac < 0 or vbc < 0 or vabc < 0:
                            continue
                        ctr = pos_raw[v] + 0.5 * (b_par[:, a] + b_par[:, b] + b_par[:, c])
                        vs = (v, vc, vb, vbc, va, vac, vab, vabc)
                        es = (
                            e_map_raw[(v, a)],
                            e_map_raw[(vb, a)],
                            e_map_raw[(vc, a)],
                            e_map_raw[(vbc, a)],
                            e_map_raw[(v, b)],
                            e_map_raw[(va, b)],
                            e_map_raw[(vc, b)],
                            e_map_raw[(vac, b)],
                            e_map_raw[(v, c)],
                            e_map_raw[(va, c)],
                            e_map_raw[(vb, c)],
                            e_map_raw[(vab, c)],
                        )
                        fs = (
                            f_map_raw[(v, b, c)],
                            f_map_raw[(va, b, c)],
                            f_map_raw[(v, a, c)],
                            f_map_raw[(vb, a, c)],
                            f_map_raw[(v, a, b)],
                            f_map_raw[(vc, a, b)],
                        )
                        used_v[list(vs)] = True
                        used_e[list(es)] = True
                        used_f[list(fs)] = True
                        cells.append(((a, b, c), vs, es, fs, ctr))

        self.orphans: tuple[int, int, int] = (
            int(np.sum(~used_v)),
            int(np.sum(~used_e)),
            int(np.sum(~used_f)),
        )
        self.raw_counts: tuple[int, int, int] = (n0_r, len(ev_l), len(f_es))

        v2n = np.full(n0_r, -1, dtype=np.int32)
        e2n = np.full(len(ev_l), -1, dtype=np.int32)
        f2n = np.full(len(f_es), -1, dtype=np.int32)
        self.N0: int = int(np.sum(used_v))
        self.N1: int = int(np.sum(used_e))
        self.N2: int = int(np.sum(used_f))
        self.N3: int = len(cells)
        self.N_tot: int = self.N0 + self.N1 + self.N2 + self.N3
        self.chi: int = self.N0 - self.N1 + self.N2 - self.N3

        v2n[used_v] = np.arange(self.N0, dtype=np.int32)
        e2n[used_e] = np.arange(self.N1, dtype=np.int32)
        f2n[used_f] = np.arange(self.N2, dtype=np.int32)

        self.pos0: np.ndarray = np.ascontiguousarray(pos_raw[used_v], dtype=np.float64)
        ev_arr = v2n[np.asarray(ev_l, dtype=np.int32)[used_e]]
        eu_arr = v2n[np.asarray(eu_l, dtype=np.int32)[used_e]]
        self.edges: np.ndarray = np.ascontiguousarray(np.column_stack([ev_arr, eu_arr]), dtype=np.int32)
        self.edge_mid: np.ndarray = np.ascontiguousarray(0.5 * (self.pos0[ev_arr] + self.pos0[eu_arr]), dtype=np.float64)

        f_es_n = np.asarray(
            [tuple(int(e2n[idx]) for idx in f_es[i]) for i in range(len(f_es)) if used_f[i]],
            dtype=np.int32,
        )
        self.f_area: np.ndarray = np.ascontiguousarray(
            [f_area_r[i] for i in range(len(f_es)) if used_f[i]], dtype=np.float64
        )
        self.f_ctr: np.ndarray = np.ascontiguousarray(
            0.5 * (self.edge_mid[f_es_n[:, 0]] + self.edge_mid[f_es_n[:, 2]]), dtype=np.float64
        )
        self.cell_ctr: np.ndarray = np.ascontiguousarray([c[4] for c in cells], dtype=np.float64)
        self.x_all: np.ndarray = np.ascontiguousarray(
            np.concatenate([self.pos0[:, 0], self.edge_mid[:, 0], self.f_ctr[:, 0], self.cell_ctr[:, 0]]),
            dtype=np.float64,
        )

        self.d0: csc_matrix = coo_matrix(
            (
                np.concatenate([-np.ones(self.N1), np.ones(self.N1)]),
                (
                    np.concatenate([np.arange(self.N1), np.arange(self.N1)]),
                    np.concatenate([ev_arr, eu_arr]),
                ),
            ),
            shape=(self.N1, self.N0),
        ).tocsc()
        self.d1: csc_matrix = coo_matrix(
            (np.tile([1.0, 1.0, -1.0, -1.0], self.N2), (np.repeat(np.arange(self.N2), 4), f_es_n.ravel())),
            shape=(self.N2, self.N1),
        ).tocsc()
        self.cfn: np.ndarray = np.ascontiguousarray([f2n[np.asarray(c[3], dtype=np.int32)] for c in cells], dtype=np.int32)
        self.d2: csc_matrix = coo_matrix(
            (
                np.tile([-1.0, 1.0, 1.0, -1.0, -1.0, 1.0], self.N3),
                (np.repeat(np.arange(self.N3), 6), self.cfn.ravel()),
            ),
            shape=(self.N3, self.N2),
        ).tocsc()
        self.d0T: csc_matrix = self.d0.T.tocsc()
        self.d1T: csc_matrix = self.d1.T.tocsc()
        self.d2T: csc_matrix = self.d2.T.tocsc()

        d1d0 = self.d1 @ self.d0
        d1d0.eliminate_zeros()
        d2d1 = self.d2 @ self.d1
        d2d1.eliminate_zeros()
        self.nnz_d1d0: int = int(d1d0.nnz)
        self.nnz_d2d1: int = int(d2d1.nnz)
        assert self.nnz_d1d0 == 0 and self.nnz_d2d1 == 0

        self.cvn: np.ndarray = np.ascontiguousarray([v2n[np.asarray(c[1], dtype=np.int32)] for c in cells], dtype=np.int32)
        self.cen: np.ndarray = np.ascontiguousarray([e2n[np.asarray(c[2], dtype=np.int32)] for c in cells], dtype=np.int32)
        self.cabc: list[tuple[int, int, int]] = [c[0] for c in cells]
        self.face_components: int = _count_face_components(self.cfn)

        # Quadrature geometry & precomputed local shape tensors for vectorized Galerkin assembly
        gl_pts, m0_q_ref, w1_q, w2_q = _build_reference_quadrature()
        self._m0_q_ref: np.ndarray = m0_q_ref

        e_mats: dict[tuple[int, int, int], np.ndarray] = {}
        loc_v: dict[tuple[int, int, int], float] = {}
        loc_m1_q: dict[tuple[int, int, int], np.ndarray] = {}
        loc_m2_q: dict[tuple[int, int, int], np.ndarray] = {}
        for abc in itertools.combinations(range(6), 3):
            e_mat = np.column_stack([b_par[:, abc[0]], b_par[:, abc[1]], b_par[:, abc[2]]])
            vol = abs(float(np.linalg.det(e_mat)))
            g_mat = e_mat.T @ e_mat
            g_inv = np.linalg.inv(g_mat)
            e_mats[abc] = e_mat
            loc_v[abc] = vol
            loc_m1_q[abc] = (0.125 * vol) * np.einsum("qia,ab,qjb->qij", w1_q, g_inv, w1_q)
            loc_m2_q[abc] = (0.125 / vol) * np.einsum("qia,ab,qjb->qij", w2_q, g_mat, w2_q)

        self.cell_vols: np.ndarray = np.ascontiguousarray([loc_v[abc] for abc in self.cabc], dtype=np.float64)
        self.V_tot: float = float(np.sum(self.cell_vols))
        self.quad_x: np.ndarray = np.ascontiguousarray(
            [
                self.pos0[self.cvn[c, 0], 0] + gl_pts @ e_mats[abc][0, :]
                for c, abc in enumerate(self.cabc)
            ],
            dtype=np.float64,
        )
        self._cell_m1_q: np.ndarray = np.ascontiguousarray([loc_m1_q[abc] for abc in self.cabc], dtype=np.float64)
        self._cell_m2_q: np.ndarray = np.ascontiguousarray([loc_m2_q[abc] for abc in self.cabc], dtype=np.float64)

        ii0, jj0 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
        ii1, jj1 = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
        ii2, jj2 = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
        self._r0 = self.cvn[:, ii0].ravel()
        self._c0 = self.cvn[:, jj0].ravel()
        self._r1 = self.cen[:, ii1].ravel()
        self._c1 = self.cen[:, jj1].ravel()
        self._r2 = self.cfn[:, ii2].ravel()
        self._c2 = self.cfn[:, jj2].ravel()

        # Precompute pruned v1 diagonal barycentric Hodge weights
        s0 = np.zeros(self.N0, dtype=np.float64)
        s1 = np.zeros(self.N1, dtype=np.float64)
        s2_vol = np.zeros(self.N2, dtype=np.float64)
        for ci in range(self.N3):
            vol = float(self.cell_vols[ci])
            s0[self.cvn[ci]] += 0.125 * vol
            s1[self.cen[ci]] += 0.25 * vol
            s2_vol[self.cfn[ci]] += 0.5 * vol
        self.s0: np.ndarray = s0
        self.s1: np.ndarray = s1
        self.s2: np.ndarray = s2_vol / (self.f_area ** 2)
        self.s3: np.ndarray = 1.0 / self.cell_vols
        self.build_s: float = float(time.perf_counter() - t0)

    def assemble_weighted_masses(
        self, f_fn: Callable[[np.ndarray], np.ndarray], mode: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Assemble weighted (M0, M1, M2, M3) blocks for ``diag``, ``whitney``, or ``whitney_lumped_m0``."""
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}.")

        if mode == "diag":
            m0 = np.diag(self.s0 * f_fn(self.pos0[:, 0]))
            m1 = np.diag(self.s1 * f_fn(self.edge_mid[:, 0]))
            m2 = np.diag(self.s2 * f_fn(self.f_ctr[:, 0]))
            m3 = np.diag(self.s3 * f_fn(self.cell_ctr[:, 0]))
            return m0, m1, m2, m3

        fq = f_fn(self.quad_x)
        if mode == "whitney":
            m0 = np.zeros((self.N0, self.N0), dtype=np.float64)
            loc0 = np.einsum("cq,qij->cij", fq * self.cell_vols[:, None], self._m0_q_ref)
            np.add.at(m0, (self._r0, self._c0), loc0.ravel())
        else:
            m0 = np.diag(self.s0 * f_fn(self.pos0[:, 0]))

        m1 = np.zeros((self.N1, self.N1), dtype=np.float64)
        loc1 = np.einsum("cq,cqij->cij", fq, self._cell_m1_q)
        np.add.at(m1, (self._r1, self._c1), loc1.ravel())

        m2 = np.zeros((self.N2, self.N2), dtype=np.float64)
        loc2 = np.einsum("cq,cqij->cij", fq, self._cell_m2_q)
        np.add.at(m2, (self._r2, self._c2), loc2.ravel())

        m3 = np.diag(np.mean(fq, axis=1) / self.cell_vols)
        return m0, m1, m2, m3

    @staticmethod
    def verify_matches_pruned_complex(L_half: float = 6.0, r_perp: float = 1.65) -> dict[str, float | int]:
        """Assert bit-for-bit cochain and mass-matrix equivalence against ``PrunedWhitneyAKNComplex``."""
        fast = FastPrunedAKNBar(L_half=L_half, r_perp=r_perp)
        ref = PrunedWhitneyAKNComplex(
            R_phys=L_half + 2.5,
            domain_fn=lambda p: abs(float(p[0])) <= L_half and (float(p[1]) ** 2 + float(p[2]) ** 2 <= r_perp ** 2),
        )
        assert (fast.N0, fast.N1, fast.N2, fast.N3) == (ref.N0, ref.N1, ref.N2, ref.N3), (
            f"Counts mismatch: {(fast.N0, fast.N1, fast.N2, fast.N3)} vs {(ref.N0, ref.N1, ref.N2, ref.N3)}"
        )
        m0_f, m1_f, m2_f, m3_f = fast.assemble_weighted_masses(lambda x: np.ones_like(x), "whitney")
        ev0_diff = float(np.max(np.abs(np.linalg.eigvalsh(m0_f) - np.linalg.eigvalsh(ref.M0.toarray()))))
        ev1_diff = float(np.max(np.abs(np.linalg.eigvalsh(m1_f) - np.linalg.eigvalsh(ref.M1.toarray()))))
        ev2_diff = float(np.max(np.abs(np.linalg.eigvalsh(m2_f) - np.linalg.eigvalsh(ref.M2.toarray()))))
        ev3_diff = float(np.max(np.abs(np.linalg.eigvalsh(m3_f) - np.linalg.eigvalsh(ref.M3.toarray()))))
        assert max(ev0_diff, ev1_diff, ev2_diff, ev3_diff) < 1e-13
        return {
            "N_tot": fast.N_tot,
            "ev0_diff": ev0_diff,
            "ev1_diff": ev1_diff,
            "ev2_diff": ev2_diff,
            "ev3_diff": ev3_diff,
            "fast_s": fast.build_s,
            "ref_s": ref.build_time_s,
        }


class WhitneyHawkingDiracSeaEngine:
    r"""Orthonormalized Whitney curved-lapse Kahler-Dirac Dirac-sea correlation engine."""

    def __init__(self, bar: FastPrunedAKNBar, mode: str = "whitney", m0: float = 1e-3) -> None:
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}.")
        self.bar: FastPrunedAKNBar = bar
        self.mode: str = mode
        self.m0: float = float(m0)

        m0_mat, m1_mat, m2_mat, m3_mat = bar.assemble_weighted_masses(lambda x: np.ones_like(x), mode)
        self.L_blocks: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] = (
            cholesky(m0_mat, lower=True),
            cholesky(m1_mat, lower=True),
            cholesky(m2_mat, lower=True),
            cholesky(m3_mat, lower=True),
        )
        self.cond_M0: float = float(np.linalg.cond(m0_mat))
        self.cond_M1: float = float(np.linalg.cond(m1_mat))

        # Exact Cholesky-orthonormalized coboundaries: td_k = L_{k+1}^T d_k L_k^{-T}
        self.td0: np.ndarray = solve_triangular(self.L_blocks[0], bar.d0T @ self.L_blocks[1], lower=True).T
        self.td1: np.ndarray = solve_triangular(self.L_blocks[1], bar.d1T @ self.L_blocks[2], lower=True).T
        self.td2: np.ndarray = solve_triangular(self.L_blocks[2], bar.d2T @ self.L_blocks[3], lower=True).T

        n0, n1, n2, n3, ntot = bar.N0, bar.N1, bar.N2, bar.N3, bar.N_tot
        o0, o1, o2, o3, o4 = 0, n0, n0 + n1, n0 + n1 + n2, ntot
        self._offsets: tuple[int, int, int, int] = (o0, o1, o2, o3)

        a_kd = np.zeros((ntot, ntot), dtype=np.float64)
        a_kd[o1:o2, o0:o1] = self.td0
        a_kd[o0:o1, o1:o2] = -self.td0.T
        a_kd[o2:o3, o1:o2] = self.td1
        a_kd[o1:o2, o2:o3] = -self.td1.T
        a_kd[o3:o4, o2:o3] = self.td2
        a_kd[o2:o3, o3:o4] = -self.td2.T

        self.A_kd: np.ndarray = a_kd
        self.K: np.ndarray = 1j * a_kd
        self.gam: np.ndarray = np.concatenate(
            [np.ones(n0), -np.ones(n1), np.ones(n2), -np.ones(n3)]
        )
        self.H0: np.ndarray = self.K + np.diag(self.m0 * self.gam)

        ev0, v0 = eigh(self.H0)
        self.ev0: np.ndarray = ev0
        self.v0: np.ndarray = v0
        self.psi0: np.ndarray = np.ascontiguousarray(v0[:, ev0 < 0.0], dtype=np.complex128)
        self.vp: np.ndarray = np.ascontiguousarray(v0[:, ev0 > 0.0], dtype=np.complex128)
        self.evp: np.ndarray = np.ascontiguousarray(ev0[ev0 > 0.0], dtype=np.float64)
        self.max_E0: float = float(np.max(self.evp))
        self.P_minus: np.ndarray = np.ascontiguousarray(self.psi0 @ self.psi0.conj().T, dtype=np.complex128)
        self.P_plus: np.ndarray = np.ascontiguousarray(np.eye(ntot, dtype=np.complex128) - self.P_minus, dtype=np.complex128)

        # Calibrate longitudinal waveguide light speed from lowest 4 acoustic eigenvalues of td0^T td0
        ev_d0 = np.linalg.eigvalsh(self.td0.T @ self.td0)
        l_eff = float(np.max(bar.pos0[:, 0]) - np.min(bar.pos0[:, 0]))
        self.L_eff: float = l_eff
        self.c_AKN: float = float(
            np.mean([math.sqrt(max(float(ev_d0[n]), 0.0)) / (n * math.pi / l_eff) for n in range(1, 5)])
        )
        self._eye_n: np.ndarray = np.eye(ntot, dtype=np.complex128)

    def orthonormalize_scalar_operator(self, f_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """Assemble Galerkin weighted mass matrix F_k and map to L_k^{-1} F_k L_k^{-T}."""
        f_blocks = self.bar.assemble_weighted_masses(f_fn, self.mode)
        out = np.zeros((self.bar.N_tot, self.bar.N_tot), dtype=np.float64)
        for off, lk, fk in zip(self._offsets, self.L_blocks, f_blocks):
            y = solve_triangular(lk, fk, lower=True)
            f_tilde = solve_triangular(lk, y.T, lower=True).T
            nk = len(lk)
            out[off : off + nk, off : off + nk] = 0.5 * (f_tilde + f_tilde.T)
        return out

    def build_curved_hamiltonian(
        self, u_fn: Callable[[np.ndarray], np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build Hermitian curved-lapse Hamiltonian ``H_u = 0.5*(U_tilde K + K U_tilde) + m0 Gamma``."""
        u_tilde = self.orthonormalize_scalar_operator(u_fn)
        h_u = 0.5 * (u_tilde @ self.K + self.K @ u_tilde) + np.diag(self.m0 * self.gam)
        return u_tilde, h_u

    def audit_exact_algebra(self, kappa_test: float = 0.40) -> dict[str, float]:
        """Verify exact nilpotency, Hermiticity, chiral anticommutation, constant lapse, and projector invariants."""
        nilp_10 = float(np.max(np.abs(self.td1 @ self.td0)))
        nilp_21 = float(np.max(np.abs(self.td2 @ self.td1)))
        u_tanh, h_u = self.build_curved_hamiltonian(lambda x: np.tanh(kappa_test * x))
        herm_err = float(np.max(np.abs(h_u - h_u.conj().T)))
        k_u = 0.5 * (u_tanh @ self.K + self.K @ u_tanh)
        anticomm = self.gam[:, None] * k_u + k_u * self.gam[None, :]
        anticomm_err = float(np.max(np.abs(anticomm)))
        u_const = self.orthonormalize_scalar_operator(lambda x: np.full_like(x, 3.7))
        const_lapse_err = float(np.max(np.abs(u_const - 3.7 * np.eye(self.bar.N_tot))))
        pm_herm_err = float(np.max(np.abs(self.P_minus - self.P_minus.conj().T)))
        pm_idem_err = float(np.max(np.abs(self.P_minus @ self.P_minus - self.P_minus)))
        return {
            "nilp_10": nilp_10,
            "nilp_21": nilp_21,
            "herm_err": herm_err,
            "anticomm_err": anticomm_err,
            "const_lapse_err": const_lapse_err,
            "pm_herm_err": pm_herm_err,
            "pm_idem_err": pm_idem_err,
        }

    def calibrate_static_rindler(
        self, a_rin: float = 0.25, e_min: float = 0.03, e_max: float = 0.60
    ) -> dict[str, float]:
        """Calibrate static Rindler Unruh temperature T_Unruh = alpha_H * a_rin * c_AKN / (2*pi)."""
        u_full = self.orthonormalize_scalar_operator(lambda x: a_rin * np.maximum(x, 0.0))
        idx_r = np.flatnonzero(self.bar.x_all > 0.0)
        u_r = u_full[np.ix_(idx_r, idx_r)]
        k_r = self.K[np.ix_(idx_r, idx_r)]
        g_r = self.gam[idx_r]
        h_rin = 0.5 * (u_r @ k_r + k_r @ u_r) + 0.5 * self.m0 * (
            u_r * g_r[None, :] + g_r[:, None] * u_r
        )
        ev_r, v_r = eigh(h_rin)
        occ_r = np.real(np.einsum("ik,ij,jk->k", v_r.conj(), self.P_minus[np.ix_(idx_r, idx_r)], v_r))
        mask = (ev_r >= e_min) & (ev_r <= e_max)
        er_f = ev_r[mask]
        nr_f = occ_r[mask]
        t_th = float(a_rin * self.c_AKN / (2.0 * math.pi))
        popt, _ = curve_fit(
            lambda e_v, t_v: _fermi_dirac(e_v, 1.0, t_v),
            er_f,
            nr_f,
            p0=[t_th],
            bounds=(1e-3, 5.0),
        )
        t_unruh = float(popt[0])
        r2 = _r2_score(nr_f, _fermi_dirac(er_f, 1.0, t_unruh))
        return {
            "c_AKN": self.c_AKN,
            "a_rin": float(a_rin),
            "n_fit": int(np.sum(mask)),
            "T_unruh": t_unruh,
            "T_unruh_theory": t_th,
            "alpha_H": float(t_unruh / t_th),
            "R2_unruh": r2,
        }

    def prepare_detector(
        self, x1: float, x2: float, taper: float = 1.0, e_min: float = 0.08, e_max: float = 1.35
    ) -> dict[str, object]:
        """Prepare strictly non-negative positive-band Galerkin detector in [x1, x2]."""
        w_tilde = self.orthonormalize_scalar_operator(lambda x: _smooth_window(x, x1, x2, taper))
        w_pp = np.ascontiguousarray(self.vp.conj().T @ (w_tilde @ self.vp), dtype=np.complex128)
        den = np.sum(np.abs(w_pp) ** 2, axis=0)
        mf = (self.evp >= e_min) & (self.evp <= e_max) & (den > 0.05)
        m_valid = den > 0.05
        return {
            "x1": float(x1),
            "x2": float(x2),
            "W_tilde": w_tilde,
            "W_pp": w_pp,
            "den": den,
            "mf": mf,
            "ew": self.evp[mf],
            "m_valid": m_valid,
        }

    def precompute_curved_eigen(self, kappa_h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Precompute H_u, eigenvalues, and eigenvectors for ``u(x) = tanh(kappa_H * x)``."""
        _, h_u = self.build_curved_hamiltonian(lambda x: np.tanh(float(kappa_h) * x))
        ev_u, v_u = eigh(h_u)
        return h_u, ev_u, v_u

    def evolve_and_measure(
        self,
        kappa_h: float,
        detector: dict[str, object],
        t_obs: float = 22.0,
        tau_c: float = 0.0,
        n_cayley: int = 0,
        cached_eig: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        compute_spacetime: bool = False,
    ) -> dict[str, object]:
        """Evolve Dirac sea via optional Cayley ramp + spectral coast and fit exterior radiation."""
        if cached_eig is None:
            h_u, ev_u, v_u = self.precompute_curved_eigen(kappa_h)
        else:
            h_u, ev_u, v_u = cached_eig

        psi = self.psi0.copy()
        if tau_c > 0.0 and n_cayley > 0:
            dt_c = float(tau_c) / float(n_cayley)
            for k in range(n_cayley):
                s_mid = 0.5 * (1.0 - math.cos(math.pi * (float(k) + 0.5) / float(n_cayley)))
                h_mid = (1.0 - s_mid) * self.H0 + s_mid * h_u
                psi = solve(
                    self._eye_n + 0.5j * dt_c * h_mid,
                    (self._eye_n - 0.5j * dt_c * h_mid) @ psi,
                )

        t_coast = max(float(t_obs) - float(tau_c), 0.0)
        proj = v_u.conj().T @ psi
        psi_f = v_u @ (np.exp(-1j * ev_u * t_coast)[:, None] * proj)

        c_mat = psi_f @ psi_f.conj().T
        idem_err = float(np.max(np.abs(c_mat @ c_mat - c_mat)))
        tr_err = abs(float(np.real(np.trace(c_mat - self.P_minus))))

        w_pp: np.ndarray = detector["W_pp"]  # type: ignore[assignment]
        den: np.ndarray = detector["den"]  # type: ignore[assignment]
        mf: np.ndarray = detector["mf"]  # type: ignore[assignment]
        ew: np.ndarray = detector["ew"]  # type: ignore[assignment]
        m_valid: np.ndarray = detector["m_valid"]  # type: ignore[assignment]

        dn_all = np.sum(np.abs(w_pp.conj().T @ (self.vp.conj().T @ psi_f)) ** 2, axis=1) / np.maximum(den, 1e-12)
        yw = np.ascontiguousarray(dn_all[mf], dtype=np.float64)
        n_out = float(np.sum(dn_all[m_valid]))
        e_out = float(np.sum(self.evp[m_valid] * dn_all[m_valid]))
        mean_e = float(e_out / max(n_out, 1e-12))

        t_cont = float(kappa_h) / (2.0 * math.pi)
        t_guess = min(max(t_cont, 0.02), 0.35)
        pf, _ = curve_fit(
            _fermi_dirac,
            ew,
            yw,
            p0=[0.5, t_guess],
            bounds=([0.05, 1e-3], [3.0, 5.0]),
        )
        t_free = float(pf[1])
        a_free = float(pf[0])
        r2_free = _r2_score(yw, _fermi_dirac(ew, a_free, t_free))

        pc, _ = curve_fit(
            lambda e_v, t_v: _fermi_dirac(e_v, 0.5, t_v),
            ew,
            yw,
            p0=[t_guess],
            bounds=(1e-3, 5.0),
        )
        t_chiral = float(pc[0])
        r2_chiral = _r2_score(yw, _fermi_dirac(ew, 0.5, t_chiral))

        out: dict[str, object] = {
            "kappa_H": float(kappa_h),
            "tau_c": float(tau_c),
            "t_obs": float(t_obs),
            "n_fit": int(np.sum(mf)),
            "T_cont": t_cont,
            "T_free": t_free,
            "A_free": a_free,
            "R2_free": r2_free,
            "T_chiral": t_chiral,
            "R2_chiral": r2_chiral,
            "T_free_ratio": float(t_free / t_cont),
            "T_chiral_ratio": float(t_chiral / t_cont),
            "E_out": e_out,
            "N_out": n_out,
            "mean_E": mean_e,
            "idem_err": idem_err,
            "tr_err": tr_err,
        }

        if compute_spacetime:
            x_bins = np.linspace(-self.bar.L_half, self.bar.L_half, 49)
            x_mid = 0.5 * (x_bins[:-1] + x_bins[1:])
            t_slices = np.linspace(0.0, float(t_obs), 33)
            st_grid = np.zeros((len(t_slices), len(x_mid)), dtype=np.float64)
            proj0 = v_u.conj().T @ self.psi0
            x_all = self.bar.x_all
            bin_masks = [
                (x_all >= x_bins[bi]) & (x_all < x_bins[bi + 1] + (1e-9 if bi == len(x_mid) - 1 else 0.0))
                for bi in range(len(x_mid))
            ]
            for ti, t_val in enumerate(t_slices):
                psi_t = v_u @ (np.exp(-1j * ev_u * float(t_val))[:, None] * proj0)
                p_exc = self.P_plus @ psi_t
                n_site = np.sum(np.abs(p_exc) ** 2, axis=1)
                for bi, b_mask in enumerate(bin_masks):
                    st_grid[ti, bi] = float(np.sum(n_site[b_mask]))

            dc_all = c_mat - self.P_minus
            m_l = x_all < -2.0
            m_r = x_all > 2.0
            cross_blk = np.abs(dc_all[np.ix_(m_l, m_r)]) ** 2
            out["spacetime_t"] = t_slices
            out["spacetime_x"] = x_mid
            out["spacetime_n_exc"] = st_grid
            out["cross_corr_max"] = float(np.max(cross_blk))

        return out


def _rmatmul(a_real: np.ndarray, z_c: np.ndarray) -> np.ndarray:
    """Multiply a real float64 matrix by a complex128 matrix via a single float64 DGEMM."""
    m = int(z_c.shape[1])
    if m == 0:
        return np.zeros((a_real.shape[0], 0), dtype=np.complex128)
    buf = np.empty((z_c.shape[0], 2 * m), dtype=np.float64)
    buf[:, :m] = z_c.real
    buf[:, m:] = z_c.imag
    res = a_real @ buf
    return res[:, :m] + 1j * res[:, m:]


class ChiralSVDHawkingEngine:
    r"""Fast exact Real Chiral SVD + Backward Detector Probe engine for thick pruned AKN bars.

    Exploits the block chiral structure of the massless Kahler-Dirac generator in
    (Even = C0+C2, Odd = C1+C3) ordering, replacing O(N_tot^3) complex128 eigensolves
    and dense N_tot x N_tot density matrices with real float64 SVD + pure DGEMM probes.
    """

    def __init__(self, bar: FastPrunedAKNBar, mode: str = "whitney_lumped_m0", m0: float = 1e-3) -> None:
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}.")
        self.bar: FastPrunedAKNBar = bar
        self.mode: str = mode
        self.m0: float = float(m0)

        m0_mat, m1_mat, m2_mat, m3_mat = bar.assemble_weighted_masses(lambda x: np.ones_like(x), mode)
        self.L_blocks: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] = (
            cholesky(m0_mat, lower=True),
            cholesky(m1_mat, lower=True),
            cholesky(m2_mat, lower=True),
            cholesky(m3_mat, lower=True),
        )
        self.cond_M0: float = float(np.linalg.cond(m0_mat))
        self.cond_M1: float = float(np.linalg.cond(m1_mat))

        self.td0: np.ndarray = solve_triangular(self.L_blocks[0], bar.d0T @ self.L_blocks[1], lower=True).T
        self.td1: np.ndarray = solve_triangular(self.L_blocks[1], bar.d1T @ self.L_blocks[2], lower=True).T
        self.td2: np.ndarray = solve_triangular(self.L_blocks[2], bar.d2T @ self.L_blocks[3], lower=True).T

        self.Ne: int = bar.N0 + bar.N2
        self.No: int = bar.N1 + bar.N3
        self.B0: np.ndarray = np.zeros((self.No, self.Ne), dtype=np.float64)
        self.B0[: bar.N1, : bar.N0] = self.td0
        self.B0[: bar.N1, bar.N0 :] = -self.td1.T
        self.B0[bar.N1 :, bar.N0 :] = self.td2

        self.pack0: dict[str, object] = self.chiral_svd(self.B0)

        ev_d0 = np.linalg.eigvalsh(self.td0.T @ self.td0)
        l_eff = float(np.max(bar.pos0[:, 0]) - np.min(bar.pos0[:, 0]))
        self.L_eff: float = l_eff
        self.c_AKN: float = float(
            np.mean([math.sqrt(max(float(ev_d0[n]), 0.0)) / (n * math.pi / l_eff) for n in range(1, 5)])
        )
        self.max_E0: float = float(np.max(self.pack0["E"]))  # type: ignore[arg-type]

        # Even/odd longitudinal coordinates matching Even=(C0, C2) and Odd=(C1, C3)
        self.x_e: np.ndarray = np.ascontiguousarray(
            np.concatenate([bar.pos0[:, 0], bar.f_ctr[:, 0]]), dtype=np.float64
        )
        self.x_o: np.ndarray = np.ascontiguousarray(
            np.concatenate([bar.edge_mid[:, 0], bar.cell_ctr[:, 0]]), dtype=np.float64
        )

    def build_u_blocks(
        self, f_fn: Callable[[np.ndarray], np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return symmetric orthonormalized blocks ``L_k^{-1} F_k L_k^{-T}``."""
        f_blocks = self.bar.assemble_weighted_masses(f_fn, self.mode)
        outs: list[np.ndarray] = []
        for lk, fk in zip(self.L_blocks, f_blocks):
            y = solve_triangular(lk, fk, lower=True)
            ft = solve_triangular(lk, y.T, lower=True).T
            outs.append(np.ascontiguousarray(0.5 * (ft + ft.T), dtype=np.float64))
        return outs[0], outs[1], outs[2], outs[3]

    def build_B_u(
        self, u0: np.ndarray, u1: np.ndarray, u2: np.ndarray, u3: np.ndarray
    ) -> np.ndarray:
        """Assemble real off-diagonal curved-lapse block B_u in (Even, Odd) coordinates."""
        n0, n1 = self.bar.N0, self.bar.N1
        bu = np.zeros((self.No, self.Ne), dtype=np.float64)
        bu[:n1, :n0] = 0.5 * (u1 @ self.td0 + self.td0 @ u0)
        bu[:n1, n0:] = -0.5 * (u1 @ self.td1.T + self.td1.T @ u2)
        bu[n1:, n0:] = 0.5 * (u3 @ self.td2 + self.td2 @ u2)
        return bu

    def chiral_svd(self, b_mat: np.ndarray) -> dict[str, object]:
        """Factor real matrix B via full SVD and build analytic chiral eigenpair arrays."""
        t_s = time.perf_counter()
        uo, s_vals, vt = svd(b_mat, full_matrices=True, overwrite_a=False, check_finite=False)
        ve = np.ascontiguousarray(vt.T, dtype=np.float64)
        uo_c = np.ascontiguousarray(uo, dtype=np.float64)
        r = len(s_vals)
        e_vals = np.sqrt(s_vals * s_vals + self.m0 * self.m0)
        ct = np.sqrt(0.5 * (1.0 + self.m0 / e_vals))
        st = np.sqrt(0.5 * (1.0 - self.m0 / e_vals))
        return {
            "Uo": uo_c,
            "Ve": ve,
            "UoT": np.ascontiguousarray(uo_c.T, dtype=np.float64),
            "VeT": np.ascontiguousarray(ve.T, dtype=np.float64),
            "s": s_vals,
            "r": r,
            "E": e_vals,
            "ct": ct,
            "st": st,
            "svd_s": float(time.perf_counter() - t_s),
        }

    def precompute_curved_svd(self, kappa_h: float) -> tuple[np.ndarray, dict[str, object]]:
        """Assemble B_u and compute its exact real chiral SVD for ``u(x) = tanh(kappa_H * x)``."""
        u0, u1, u2, u3 = self.build_u_blocks(lambda x: np.tanh(float(kappa_h) * x))
        b_u = self.build_B_u(u0, u1, u2, u3)
        return b_u, self.chiral_svd(b_u)

    def audit_chiral_svd_accuracy(self, kappa_test: float = 0.40) -> dict[str, float]:
        """Verify nilpotency, SVD orthogonality, and exact +/- eigenpair residuals."""
        nilp_10 = float(np.max(np.abs(self.td1 @ self.td0)))
        nilp_21 = float(np.max(np.abs(self.td2 @ self.td1)))
        b_u, pu = self.precompute_curved_svd(kappa_test)
        max_orth = 0.0
        max_eig_res = 0.0
        for b_mat, pack in ((self.B0, self.pack0), (b_u, pu)):
            uo: np.ndarray = pack["Uo"]  # type: ignore[assignment]
            ve: np.ndarray = pack["Ve"]  # type: ignore[assignment]
            r = int(pack["r"])  # type: ignore[arg-type]
            e_vals: np.ndarray = pack["E"]  # type: ignore[assignment]
            ct: np.ndarray = pack["ct"]  # type: ignore[assignment]
            st: np.ndarray = pack["st"]  # type: ignore[assignment]

            orth_o = float(np.max(np.abs(uo.T @ uo - np.eye(uo.shape[1]))))
            orth_e = float(np.max(np.abs(ve.T @ ve - np.eye(ve.shape[1]))))
            max_orth = max(max_orth, orth_o, orth_e)

            sample_k = np.linspace(0, r - 1, min(12, r), dtype=int)
            for k in sample_k:
                vk = ve[:, k]
                uk = uo[:, k]
                ek = float(e_vals[k])
                # Positive eigenpair (+E_k)
                pe_p = ct[k] * vk
                po_p = 1j * st[k] * uk
                he_p = self.m0 * pe_p - 1j * (b_mat.T @ po_p)
                ho_p = 1j * (b_mat @ pe_p) - self.m0 * po_p
                res_p = math.hypot(float(np.linalg.norm(he_p - ek * pe_p)), float(np.linalg.norm(ho_p - ek * po_p)))
                # Negative eigenpair (-E_k)
                pe_m = -st[k] * vk
                po_m = 1j * ct[k] * uk
                he_m = self.m0 * pe_m - 1j * (b_mat.T @ po_m)
                ho_m = 1j * (b_mat @ pe_m) - self.m0 * po_m
                res_m = math.hypot(float(np.linalg.norm(he_m + ek * pe_m)), float(np.linalg.norm(ho_m + ek * po_m)))
                max_eig_res = max(max_eig_res, res_p, res_m)

        return {
            "nilp_10": nilp_10,
            "nilp_21": nilp_21,
            "orth_err": max_orth,
            "eig_res": max_eig_res,
        }

    def apply_prop_eo(
        self, pack: dict[str, object], phi_e: np.ndarray, phi_o: np.ndarray, t_val: float, sign: float = 1.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply exact unitary propagator exp(sign * i * H * t_val) without N x N eigenvectors."""
        uo: np.ndarray = pack["Uo"]  # type: ignore[assignment]
        ve: np.ndarray = pack["Ve"]  # type: ignore[assignment]
        uot: np.ndarray = pack["UoT"]  # type: ignore[assignment]
        vet: np.ndarray = pack["VeT"]  # type: ignore[assignment]
        s_vals: np.ndarray = pack["s"]  # type: ignore[assignment]
        r = int(pack["r"])  # type: ignore[arg-type]
        e_vals: np.ndarray = pack["E"]  # type: ignore[assignment]

        ae = _rmatmul(vet, phi_e)
        ao = _rmatmul(uot, phi_o)
        c_ang = np.cos(e_vals * float(t_val))[:, None]
        s_ang = np.sin(e_vals * float(t_val))[:, None]
        me = (self.m0 / e_vals)[:, None]
        se = (s_vals / e_vals)[:, None]

        ae_r = ae[:r]
        ao_r = ao[:r]
        ae_new = np.empty_like(ae, dtype=np.complex128)
        ao_new = np.empty_like(ao, dtype=np.complex128)
        ae_new[:r] = (c_ang + (sign * 1j) * me * s_ang) * ae_r + (sign * se * s_ang) * ao_r
        ao_new[:r] = (-sign * se * s_ang) * ae_r + (c_ang - (sign * 1j) * me * s_ang) * ao_r
        if ae.shape[0] > r:
            ae_new[r:] = np.exp(sign * 1j * self.m0 * float(t_val)) * ae[r:]
        if ao.shape[0] > r:
            ao_new[r:] = np.exp(-sign * 1j * self.m0 * float(t_val)) * ao[r:]
        return _rmatmul(ve, ae_new), _rmatmul(uo, ao_new)

    def proj_neg_norm2(self, phi_e: np.ndarray, phi_o: np.ndarray) -> np.ndarray:
        """Return squared norm ||V_-^(0)^dagger phi||^2 per column of (phi_e, phi_o)."""
        r = int(self.pack0["r"])  # type: ignore[arg-type]
        ct: np.ndarray = self.pack0["ct"]  # type: ignore[assignment]
        st: np.ndarray = self.pack0["st"]  # type: ignore[assignment]
        vet: np.ndarray = self.pack0["VeT"]  # type: ignore[assignment]
        uot: np.ndarray = self.pack0["UoT"]  # type: ignore[assignment]

        ae = _rmatmul(vet, phi_e)
        ao = _rmatmul(uot, phi_o)
        c_neg = -st[:, None] * ae[:r] - 1j * ct[:, None] * ao[:r]
        out = np.sum(c_neg.real ** 2 + c_neg.imag ** 2, axis=0)
        if ao.shape[0] > r:
            out = out + np.sum(ao[r:].real ** 2 + ao[r:].imag ** 2, axis=0)
        return out

    def proj_pos_eo(self, phi_e: np.ndarray, phi_o: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (phi_e, phi_o) strictly onto the positive-energy flat subspace P_+^(0)."""
        r = int(self.pack0["r"])  # type: ignore[arg-type]
        ct: np.ndarray = self.pack0["ct"]  # type: ignore[assignment]
        st: np.ndarray = self.pack0["st"]  # type: ignore[assignment]
        ve: np.ndarray = self.pack0["Ve"]  # type: ignore[assignment]
        uo: np.ndarray = self.pack0["Uo"]  # type: ignore[assignment]
        vet: np.ndarray = self.pack0["VeT"]  # type: ignore[assignment]
        uot: np.ndarray = self.pack0["UoT"]  # type: ignore[assignment]

        ae = _rmatmul(vet, phi_e)
        ao = _rmatmul(uot, phi_o)
        c_pos = ct[:, None] * ae[:r] - 1j * st[:, None] * ao[:r]
        pe = np.zeros_like(ae, dtype=np.complex128)
        po = np.zeros_like(ao, dtype=np.complex128)
        pe[:r] = ct[:, None] * c_pos
        po[:r] = 1j * st[:, None] * c_pos
        if ae.shape[0] > r:
            pe[r:] = ae[r:]
        return _rmatmul(ve, pe), _rmatmul(uo, po)

    def calibrate_static_rindler(
        self, a_rin: float = 1.0, e_min: float = 0.05, e_max: float = 1.20
    ) -> dict[str, float]:
        """Calibrate static Rindler Unruh temperature T_Unruh on x > 0 half-bar via chiral SVD."""
        ie_r = np.flatnonzero(self.x_e > 0.0)
        io_r = np.flatnonzero(self.x_o > 0.0)
        u0r, u1r, u2r, u3r = self.build_u_blocks(lambda x: float(a_rin) * np.maximum(x, 0.0))
        b_r = self.build_B_u(u0r, u1r, u2r, u3r)[np.ix_(io_r, ie_r)]
        pr = self.chiral_svd(b_r)
        er: np.ndarray = pr["E"]  # type: ignore[assignment]
        mask = (er >= e_min) & (er <= e_max)
        idx_m = np.flatnonzero(mask)

        ve_r: np.ndarray = pr["Ve"]  # type: ignore[assignment]
        uo_r: np.ndarray = pr["Uo"]  # type: ignore[assignment]
        ct_r: np.ndarray = pr["ct"]  # type: ignore[assignment]
        st_r: np.ndarray = pr["st"]  # type: ignore[assignment]

        pe_r = np.zeros((self.Ne, len(idx_m)), dtype=np.complex128)
        po_r = np.zeros((self.No, len(idx_m)), dtype=np.complex128)
        pe_r[ie_r, :] = ve_r[:, idx_m] * ct_r[idx_m][None, :]
        po_r[io_r, :] = 1j * (uo_r[:, idx_m] * st_r[idx_m][None, :])

        occ_r = self.proj_neg_norm2(pe_r, po_r)
        er_f = er[idx_m]
        t_th = float(a_rin * self.c_AKN / (2.0 * math.pi))
        popt, _ = curve_fit(
            lambda e_v, t_v: _fermi_dirac(e_v, 1.0, t_v),
            er_f,
            occ_r,
            p0=[t_th],
            bounds=(1e-3, 5.0),
        )
        t_unruh = float(popt[0])
        r2 = _r2_score(occ_r, _fermi_dirac(er_f, 1.0, t_unruh))
        return {
            "c_AKN": self.c_AKN,
            "a_rin": float(a_rin),
            "n_fit": int(len(idx_m)),
            "n_tot_half": int(len(ie_r) + len(io_r)),
            "T_unruh": t_unruh,
            "T_unruh_theory": t_th,
            "alpha_H": float(t_unruh / t_th),
            "R2_unruh": r2,
            "svd_s": float(pr["svd_s"]),  # type: ignore[arg-type]
        }

    def prepare_backward_probes(
        self,
        x1: float = 4.0,
        x2: float = 14.5,
        taper: float = 1.0,
        e_min: float = 0.08,
        e_max: float = 1.35,
        max_probes: int = 180,
    ) -> dict[str, object]:
        """Construct strictly non-negative positive-band detector probes Phi^+ = P_+^(0) W_det |psi_E>."""
        w0, w1, w2, w3 = self.build_u_blocks(lambda x: _smooth_window(x, x1, x2, taper))
        e_vals: np.ndarray = self.pack0["E"]  # type: ignore[assignment]
        ve: np.ndarray = self.pack0["Ve"]  # type: ignore[assignment]
        uo: np.ndarray = self.pack0["Uo"]  # type: ignore[assignment]
        ct: np.ndarray = self.pack0["ct"]  # type: ignore[assignment]
        st: np.ndarray = self.pack0["st"]  # type: ignore[assignment]

        kp = np.flatnonzero((e_vals >= e_min) & (e_vals <= e_max))
        if len(kp) > max_probes:
            sel = np.linspace(0, len(kp) - 1, max_probes, dtype=int)
            kp = kp[sel]

        n0, n1 = self.bar.N0, self.bar.N1
        ve_p = (ve[:, kp] * ct[kp][None, :]).astype(np.complex128)
        vo_p = 1j * (uo[:, kp] * st[kp][None, :]).astype(np.complex128)

        phi_e_raw = np.ascontiguousarray(
            np.vstack([_rmatmul(w0, ve_p[:n0, :]), _rmatmul(w2, ve_p[n0:, :])]),
            dtype=np.complex128,
        )
        phi_o_raw = np.ascontiguousarray(
            np.vstack([_rmatmul(w1, vo_p[:n1, :]), _rmatmul(w3, vo_p[n1:, :])]),
            dtype=np.complex128,
        )
        phi_e_pos, phi_o_pos = self.proj_pos_eo(phi_e_raw, phi_o_raw)
        norm2 = np.sum(phi_e_pos.real ** 2 + phi_e_pos.imag ** 2, axis=0) + np.sum(
            phi_o_pos.real ** 2 + phi_o_pos.imag ** 2, axis=0
        )
        valid = norm2 > 0.05
        return {
            "x1": float(x1),
            "x2": float(x2),
            "ew": np.ascontiguousarray(e_vals[kp[valid]], dtype=np.float64),
            "phi_e": np.ascontiguousarray(phi_e_pos[:, valid], dtype=np.complex128),
            "phi_o": np.ascontiguousarray(phi_o_pos[:, valid], dtype=np.complex128),
            "norm2": np.ascontiguousarray(norm2[valid], dtype=np.float64),
            "n_total": int(len(kp)),
            "n_valid": int(np.sum(valid)),
        }

    def _fit_probe_spectrum(
        self, kappa_h: float, ew: np.ndarray, pe_0: np.ndarray, po_0: np.ndarray, norm2: np.ndarray, unit_err: float, dt_s: float
    ) -> dict[str, float]:
        """Extract detector occupation numbers and fit Fermi-Dirac temperatures."""
        dn = np.maximum(self.proj_neg_norm2(pe_0, po_0), 0.0) / norm2
        n_out = float(np.sum(dn))
        e_out = float(np.sum(ew * dn))
        mean_e = float(e_out / max(n_out, 1e-12))

        t_cont = float(kappa_h) / (2.0 * math.pi)
        t_cont_cakn = self.c_AKN * t_cont
        t_guess = min(max(t_cont, 0.02), 0.35)

        pf, _ = curve_fit(
            _fermi_dirac,
            ew,
            dn,
            p0=[0.5, t_guess],
            bounds=([0.05, 1e-3], [3.0, 5.0]),
        )
        t_free = float(pf[1])
        a_free = float(pf[0])
        r2_free = _r2_score(dn, _fermi_dirac(ew, a_free, t_free))

        pc, _ = curve_fit(
            lambda e_v, t_v: _fermi_dirac(e_v, 0.5, t_v),
            ew,
            dn,
            p0=[t_guess],
            bounds=(1e-3, 5.0),
        )
        t_chiral = float(pc[0])
        r2_chiral = _r2_score(dn, _fermi_dirac(ew, 0.5, t_chiral))

        return {
            "kappa_H": float(kappa_h),
            "T_cont": t_cont,
            "T_cont_cAKN": t_cont_cakn,
            "T_free": t_free,
            "A_free": a_free,
            "R2_free": r2_free,
            "T_chiral": t_chiral,
            "R2_chiral": r2_chiral,
            "T_free_ratio": float(t_free / t_cont),
            "T_free_ratio_cAKN": float(t_free / t_cont_cakn),
            "T_chiral_ratio": float(t_chiral / t_cont),
            "T_chiral_ratio_cAKN": float(t_chiral / t_cont_cakn),
            "E_out": e_out,
            "N_out": n_out,
            "mean_E": mean_e,
            "min_dn": float(np.min(dn)),
            "probe_unit_err": float(unit_err),
            "elapsed_s": float(dt_s),
        }

    def evolve_quench_probe(
        self,
        kappa_h: float,
        probes: dict[str, object],
        t_obs: float = 16.0,
        cached_svd: tuple[np.ndarray, dict[str, object]] | None = None,
    ) -> dict[str, float]:
        """Exact backward sudden-quench probe propagation at time ``t_obs``."""
        t0 = time.perf_counter()
        if cached_svd is None:
            _, pu = self.precompute_curved_svd(kappa_h)
        else:
            _, pu = cached_svd

        ew: np.ndarray = probes["ew"]  # type: ignore[assignment]
        phi_e: np.ndarray = probes["phi_e"]  # type: ignore[assignment]
        phi_o: np.ndarray = probes["phi_o"]  # type: ignore[assignment]
        norm2: np.ndarray = probes["norm2"]  # type: ignore[assignment]

        be, bo = self.apply_prop_eo(pu, phi_e, phi_o, t_obs, sign=1.0)
        nrm_init = np.sqrt(norm2)
        nrm_fin = np.sqrt(
            np.sum(be.real ** 2 + be.imag ** 2, axis=0) + np.sum(bo.real ** 2 + bo.imag ** 2, axis=0)
        )
        unit_err = float(np.max(np.abs(nrm_fin - nrm_init)))
        out = self._fit_probe_spectrum(kappa_h, ew, be, bo, norm2, unit_err, time.perf_counter() - t0)
        out["tau_c"] = 0.0
        out["t_obs"] = float(t_obs)
        return out

    def evolve_ramp_probe_rk4(
        self,
        kappa_h: float,
        probes: dict[str, object],
        tau_c: float,
        t_obs: float,
        cached_svd: tuple[np.ndarray, dict[str, object]],
        dt_target: float | None = None,
    ) -> dict[str, float]:
        """Backward spectral coast followed by pure-float64 DGEMM/CSR RK4 adiabatic ramp."""
        t0 = time.perf_counter()
        b_u, pu = cached_svd
        ew: np.ndarray = probes["ew"]  # type: ignore[assignment]
        phi_e: np.ndarray = probes["phi_e"]  # type: ignore[assignment]
        phi_o: np.ndarray = probes["phi_o"]  # type: ignore[assignment]
        norm2: np.ndarray = probes["norm2"]  # type: ignore[assignment]

        if tau_c <= 0.0:
            res = self.evolve_quench_probe(kappa_h, probes, t_obs=t_obs, cached_svd=cached_svd)
            return res

        t_coast = max(float(t_obs) - float(tau_c), 0.0)
        pe_c, po_c = self.apply_prop_eo(pu, phi_e, phi_o, t_coast, sign=1.0)

        m = int(pe_c.shape[1])
        pe = np.ascontiguousarray(np.hstack([pe_c.real, pe_c.imag]), dtype=np.float64)
        po = np.ascontiguousarray(np.hstack([po_c.real, po_c.imag]), dtype=np.float64)
        h_target = dt_target if dt_target is not None else (0.025 if self.mode == "diag" else 0.014)
        n_steps = max(1, int(math.ceil(float(tau_c) / float(h_target))))
        h = float(tau_c) / float(n_steps)
        m0 = self.m0

        if self.mode == "diag":
            b0_sp = csr_matrix(self.B0)
            b0t_sp = csr_matrix(self.B0.T)
            db_sp = csr_matrix(b_u - self.B0)
            dbt_sp = csr_matrix((b_u - self.B0).T)

            def _rhs_sparse(t_phys: float, xe: np.ndarray, xo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                s_val = 0.5 * (1.0 - math.cos(math.pi * t_phys / float(tau_c)))
                de = (b0t_sp @ xo) + s_val * (dbt_sp @ xo)
                de[:, :m] -= m0 * xe[:, m:]
                de[:, m:] += m0 * xe[:, :m]
                do = -(b0_sp @ xe) - s_val * (db_sp @ xe)
                do[:, :m] += m0 * xo[:, m:]
                do[:, m:] -= m0 * xo[:, :m]
                return de, do

            t_cur = float(tau_c)
            for _ in range(n_steps):
                k1e, k1o = _rhs_sparse(t_cur, pe, po)
                k2e, k2o = _rhs_sparse(t_cur - 0.5 * h, pe + 0.5 * h * k1e, po + 0.5 * h * k1o)
                k3e, k3o = _rhs_sparse(t_cur - 0.5 * h, pe + 0.5 * h * k2e, po + 0.5 * h * k2o)
                k4e, k4o = _rhs_sparse(t_cur - h, pe + h * k3e, po + h * k3o)
                pe += (h / 6.0) * (k1e + 2.0 * k2e + 2.0 * k3e + k4e)
                po += (h / 6.0) * (k1o + 2.0 * k2o + 2.0 * k3o + k4o)
                t_cur -= h
        else:
            b0_c = np.ascontiguousarray(self.B0, dtype=np.float64)
            db_c = np.ascontiguousarray(b_u - self.B0, dtype=np.float64)
            bt_end = np.empty_like(b0_c)
            bt_mid = np.empty_like(b0_c)
            xe_tmp = np.empty_like(pe)
            xo_tmp = np.empty_like(po)

            def _apply_rhs(b_mat: np.ndarray, xe: np.ndarray, xo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                de = b_mat.T @ xo
                de[:, :m] -= m0 * xe[:, m:]
                de[:, m:] += m0 * xe[:, :m]
                do = -(b_mat @ xe)
                do[:, :m] += m0 * xo[:, m:]
                do[:, m:] -= m0 * xo[:, :m]
                return de, do

            # Initialize bt_end at t_cur = tau_c (s = 1.0 -> b_u); next steps reuse bt_end (FSAL)!
            np.copyto(bt_end, b_u)
            t_cur = float(tau_c)
            for _ in range(n_steps):
                k1e, k1o = _apply_rhs(bt_end, pe, po)

                s_mid = 0.5 * (1.0 - math.cos(math.pi * (t_cur - 0.5 * h) / float(tau_c)))
                np.multiply(db_c, s_mid, out=bt_mid)
                bt_mid += b0_c

                np.multiply(k1e, 0.5 * h, out=xe_tmp)
                xe_tmp += pe
                np.multiply(k1o, 0.5 * h, out=xo_tmp)
                xo_tmp += po
                k2e, k2o = _apply_rhs(bt_mid, xe_tmp, xo_tmp)

                np.multiply(k2e, 0.5 * h, out=xe_tmp)
                xe_tmp += pe
                np.multiply(k2o, 0.5 * h, out=xo_tmp)
                xo_tmp += po
                k3e, k3o = _apply_rhs(bt_mid, xe_tmp, xo_tmp)

                t_nxt = max(t_cur - h, 0.0)
                s_end = 0.5 * (1.0 - math.cos(math.pi * t_nxt / float(tau_c)))
                np.multiply(db_c, s_end, out=bt_end)
                bt_end += b0_c

                np.multiply(k3e, h, out=xe_tmp)
                xe_tmp += pe
                np.multiply(k3o, h, out=xo_tmp)
                xo_tmp += po
                k4e, k4o = _apply_rhs(bt_end, xe_tmp, xo_tmp)

                pe += (h / 6.0) * (k1e + 2.0 * k2e + 2.0 * k3e + k4e)
                po += (h / 6.0) * (k1o + 2.0 * k2o + 2.0 * k3o + k4o)
                t_cur = t_nxt

        pe_0 = pe[:, :m] + 1j * pe[:, m:]
        po_0 = po[:, :m] + 1j * po[:, m:]
        nrm_init = np.sqrt(norm2)
        nrm_fin = np.sqrt(
            np.sum(pe_0.real ** 2 + pe_0.imag ** 2, axis=0)
            + np.sum(po_0.real ** 2 + po_0.imag ** 2, axis=0)
        )
        unit_err = float(np.max(np.abs(nrm_fin - nrm_init)))
        out = self._fit_probe_spectrum(kappa_h, ew, pe_0, po_0, norm2, unit_err, time.perf_counter() - t0)
        out["tau_c"] = float(tau_c)
        out["t_obs"] = float(t_obs)
        return out

    def compute_pair_creation_cone(
        self,
        cached_svd: tuple[np.ndarray, dict[str, object]],
        t_max: float = 16.0,
        n_slices: int = 17,
        n_bins: int = 36,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Matrix-free Dirac-sea spacetime cone n_exc(x, t) = sum_j |(P_+^(0) U(t) V_-^(0))_{ij}|^2."""
        _, pu = cached_svd
        ve0: np.ndarray = self.pack0["Ve"]  # type: ignore[assignment]
        uo0: np.ndarray = self.pack0["Uo"]  # type: ignore[assignment]
        r0 = int(self.pack0["r"])  # type: ignore[arg-type]
        ct0: np.ndarray = self.pack0["ct"]  # type: ignore[assignment]
        st0: np.ndarray = self.pack0["st"]  # type: ignore[assignment]

        ve_u: np.ndarray = pu["Ve"]  # type: ignore[assignment]
        uo_u: np.ndarray = pu["Uo"]  # type: ignore[assignment]
        s_u: np.ndarray = pu["s"]  # type: ignore[assignment]
        r_u = int(pu["r"])  # type: ignore[arg-type]
        e_u: np.ndarray = pu["E"]  # type: ignore[assignment]

        qe = np.ascontiguousarray(ve_u.T @ ve0, dtype=np.float64)
        qo = np.ascontiguousarray(uo_u.T @ uo0, dtype=np.float64)
        qe_t = np.ascontiguousarray(qe.T, dtype=np.float64)
        qo_t = np.ascontiguousarray(qo.T, dtype=np.float64)

        n_neg = r0 + max(self.No - r0, 0)
        ae_init = np.zeros((self.Ne, n_neg), dtype=np.complex128)
        ao_init = np.zeros((self.No, n_neg), dtype=np.complex128)
        ae_init[:, :r0] = -qe[:, :r0] * st0[None, :]
        ao_init[:, :r0] = 1j * (qo[:, :r0] * ct0[None, :])
        if self.No > r0:
            ao_init[:, r0:] = qo[:, r0:]

        x_bins = np.linspace(-self.bar.L_half, self.bar.L_half, n_bins + 1)
        x_mid = 0.5 * (x_bins[:-1] + x_bins[1:])
        t_slices = np.linspace(0.0, float(t_max), n_slices)
        st_grid = np.zeros((len(t_slices), len(x_mid)), dtype=np.float64)

        e_masks = [
            (self.x_e >= x_bins[bi]) & (self.x_e < x_bins[bi + 1] + (1e-9 if bi == len(x_mid) - 1 else 0.0))
            for bi in range(len(x_mid))
        ]
        o_masks = [
            (self.x_o >= x_bins[bi]) & (self.x_o < x_bins[bi + 1] + (1e-9 if bi == len(x_mid) - 1 else 0.0))
            for bi in range(len(x_mid))
        ]

        me = (self.m0 / e_u)[:, None]
        se = (s_u / e_u)[:, None]
        ae_r = ae_init[:r_u]
        ao_r = ao_init[:r_u]

        for ti, t_val in enumerate(t_slices):
            # Exact forward evolution U(t) = exp(-i H_u t) in H_u's SVD basis (sign = -1.0)
            c_ang = np.cos(e_u * float(t_val))[:, None]
            s_ang = np.sin(e_u * float(t_val))[:, None]
            ae_t = np.empty_like(ae_init, dtype=np.complex128)
            ao_t = np.empty_like(ao_init, dtype=np.complex128)
            ae_t[:r_u] = (c_ang - 1j * me * s_ang) * ae_r - (se * s_ang) * ao_r
            ao_t[:r_u] = (se * s_ang) * ae_r + (c_ang + 1j * me * s_ang) * ao_r
            if self.Ne > r_u:
                ae_t[r_u:] = np.exp(-1j * self.m0 * float(t_val)) * ae_init[r_u:]
            if self.No > r_u:
                ao_t[r_u:] = np.exp(+1j * self.m0 * float(t_val)) * ao_init[r_u:]

            # Map to flat SVD basis and project onto positive-energy subspace P_+^(0)
            ae0 = _rmatmul(qe_t, ae_t)
            ao0 = _rmatmul(qo_t, ao_t)
            c_pos = ct0[:, None] * ae0[:r0] - 1j * st0[:, None] * ao0[:r0]
            pe0 = np.zeros_like(ae0, dtype=np.complex128)
            po0 = np.zeros_like(ao0, dtype=np.complex128)
            pe0[:r0] = ct0[:, None] * c_pos
            po0[:r0] = 1j * st0[:, None] * c_pos
            if self.Ne > r0:
                pe0[r0:] = ae0[r0:]

            site_e = _rmatmul(ve0, pe0)
            site_o = _rmatmul(uo0, po0)
            dens_e = np.sum(site_e.real ** 2 + site_e.imag ** 2, axis=1)
            dens_o = np.sum(site_o.real ** 2 + site_o.imag ** 2, axis=1)
            for bi in range(len(x_mid)):
                st_grid[ti, bi] = float(np.sum(dens_e[e_masks[bi]]) + np.sum(dens_o[o_masks[bi]]))

        return t_slices, x_mid, st_grid

