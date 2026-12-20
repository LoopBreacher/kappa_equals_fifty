r"""Periodic Fibonacci AKN rational approximant (0% boundary faces) & Yang-Mills MC engine.

Strict isolation & scope notes:
- Hybrid-Whitney module importing ``core.cochain_akn``,
  ``core.quasicrystal_6d3d``, and ``engines.dec_istar_freezeout_ym`` read-only without
  altering any ``v1.0`` files.
- Zero FFT libraries or FFT routines are used anywhere.
- Eliminates open-ball boundary faces (19.98% on R=6.5) via exact rational projection
  B_{perp,r} and orthogonal 6D period vectors T_x, T_y, T_z preserving undistorted
  golden rhombohedral geometry in R^3_parallel while normalizing <w_f> == 1.000000.
"""

from __future__ import annotations

from collections import deque
import itertools
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.cochain_akn import AKNCochainComplex  # noqa: E402
from core.quasicrystal_6d3d import _build_projection_matrices  # noqa: E402
from engines.dec_istar_freezeout_ym import (  # noqa: E402
    I_STAR_Q,
    _ColoredYangMillsLattice,
    qconj,
    qmul,
    sample_istar_heatbath,
    sample_su2_heatbath,
)

_HOPS_6D: np.ndarray = np.vstack([np.eye(6, dtype=np.int32), -np.eye(6, dtype=np.int32)])


def _greedy_edge_coloring(n1: int, face_edges: np.ndarray) -> tuple[np.ndarray, int]:
    """Color 1-edges greedily sorted by descending conflict degree (zero face conflicts)."""
    e_adj: list[set[int]] = [set() for _ in range(n1)]
    for e0, e1, e2, e3 in face_edges:
        tup = (int(e0), int(e1), int(e2), int(e3))
        for i in range(4):
            ei = tup[i]
            for j in range(4):
                if i != j:
                    e_adj[ei].add(tup[j])

    order = sorted(range(n1), key=lambda e: len(e_adj[e]), reverse=True)
    colors = np.full(n1, -1, dtype=np.int32)
    for e in order:
        used = {int(colors[nb]) for nb in e_adj[e] if colors[nb] >= 0}
        c = 0
        while c in used:
            c += 1
        colors[e] = c
    return colors, int(np.max(colors)) + 1


def _label_bulk_species(w_hodge: np.ndarray, mask_bulk: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Identify the 3 bulk golden-rhombohedral face species (oo, op, pp)."""
    ref = w_hodge if mask_bulk is None else w_hodge[mask_bulk]
    uniq = np.sort(np.unique(np.round(ref, 5)))
    if len(uniq) != 3:
        raise RuntimeError(f"Expected 3 bulk Hodge weight levels, found {uniq}.")
    labels = ("oo", "op", "pp")
    masks: dict[str, np.ndarray] = {}
    weights: dict[str, float] = {}
    for lbl, uval in zip(labels, uniq):
        m = np.abs(w_hodge - float(uval)) < 1e-4
        if mask_bulk is not None:
            m = m & mask_bulk
        masks[lbl] = m
        weights[lbl] = float(np.mean(w_hodge[m]))
    return masks, weights


def build_periodic_akn_approximant(
    p: int,
    q: int,
    shift: tuple[float, float, float] | np.ndarray = (0.013, 0.017, 0.019),
) -> dict[str, object]:
    """Build exact periodic Fibonacci rational AKN 3-torus with 0% boundary faces."""
    t0 = time.perf_counter()
    b_par, _, _, _ = _build_projection_matrices()

    qf, pf = float(q), float(p)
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
    perp_err = float(np.max(np.abs(b_perp_r @ t_mat.T)))
    par_t = b_par @ t_mat.T
    l_box = float(par_t[0, 0])
    box_err = float(np.max(np.abs(par_t - l_box * np.eye(3))))
    assert perp_err < 1e-13 and box_err < 1e-13, (
        f"Periodicity condition failed: perp_err={perp_err}, box_err={box_err}"
    )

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
    shift_arr = np.asarray(shift, dtype=np.float64)

    def _wrap(s: tuple[int, ...] | list[int]) -> tuple[int, int, int, int, int, int]:
        sv = np.asarray(s, dtype=np.int64)
        k = np.floor((b_par @ sv.astype(np.float64)) / l_box + 1e-12).astype(np.int64)
        sw = sv - k @ t_mat
        return (int(sw[0]), int(sw[1]), int(sw[2]), int(sw[3]), int(sw[4]), int(sw[5]))

    def _in_window(s: tuple[int, ...]) -> bool:
        p_perp = b_perp_r @ np.asarray(s, dtype=np.float64) + shift_arr
        return bool(np.all(np.abs(n_rt @ p_perp) < h_rt - 1e-12))

    seed = _wrap((0, 0, 0, 0, 0, 0))
    assert _in_window(seed), "Wrapped origin must fall inside rational acceptance window."

    visited = {seed}
    dq = deque([seed])
    verts6: list[tuple[int, int, int, int, int, int]] = []
    while dq:
        s = dq.popleft()
        verts6.append(s)
        for h in _HOPS_6D:
            ns = _wrap(
                (
                    s[0] + int(h[0]),
                    s[1] + int(h[1]),
                    s[2] + int(h[2]),
                    s[3] + int(h[3]),
                    s[4] + int(h[4]),
                    s[5] + int(h[5]),
                )
            )
            if ns not in visited and _in_window(ns):
                visited.add(ns)
                dq.append(ns)

    s2i = {s: idx for idx, s in enumerate(verts6)}
    n0 = len(verts6)
    pos0 = np.asarray([b_par @ np.asarray(s, dtype=np.float64) for s in verts6], dtype=np.float64)

    nbr_pos = np.full((n0, 6), -1, dtype=np.int32)
    e_map: dict[tuple[int, int], int] = {}
    ev_l: list[int] = []
    eu_l: list[int] = []
    for v, s in enumerate(verts6):
        for a in range(6):
            ns = list(s)
            ns[a] += 1
            u = s2i.get(_wrap(ns), -1)
            if u >= 0:
                nbr_pos[v, a] = u
                e_map[(v, a)] = len(ev_l)
                ev_l.append(v)
                eu_l.append(u)
    n1 = len(ev_l)
    edges = np.column_stack([ev_l, eu_l]).astype(np.int32)

    pair_area = {
        (a, b): float(np.linalg.norm(np.cross(b_par[:, a], b_par[:, b])))
        for a, b in itertools.combinations(range(6), 2)
    }
    f_map: dict[tuple[int, int, int], int] = {}
    f_edges: list[tuple[int, int, int, int]] = []
    f_area: list[float] = []
    for v in range(n0):
        for a in range(6):
            va = int(nbr_pos[v, a])
            if va < 0:
                continue
            for b in range(a + 1, 6):
                vb = int(nbr_pos[v, b])
                vab = int(nbr_pos[va, b]) if vb >= 0 else -1
                if vab < 0:
                    continue
                f_map[(v, a, b)] = len(f_edges)
                f_edges.append((e_map[(v, a)], e_map[(va, b)], e_map[(vb, a)], e_map[(v, b)]))
                f_area.append(pair_area[(a, b)])
    n2 = len(f_edges)
    face_edges = np.asarray(f_edges, dtype=np.int32)
    f_area_arr = np.asarray(f_area, dtype=np.float64)

    cell_vol_tbl = {
        (a, b, c): abs(float(np.linalg.det(np.column_stack([b_par[:, a], b_par[:, b], b_par[:, c]]))))
        for a, b, c in itertools.combinations(range(6), 3)
    }
    cell_faces: list[tuple[int, int, int, int, int, int]] = []
    cell_vols: list[float] = []
    f_inc = np.zeros(n2, dtype=np.int32)
    f_cell_vols: list[list[float]] = [[] for _ in range(n2)]
    used_v = np.zeros(n0, dtype=bool)
    used_e = np.zeros(n1, dtype=bool)
    used_f = np.zeros(n2, dtype=bool)

    for v in range(n0):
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
                    fs = (
                        f_map[(v, b, c)],
                        f_map[(va, b, c)],
                        f_map[(v, a, c)],
                        f_map[(vb, a, c)],
                        f_map[(v, a, b)],
                        f_map[(vc, a, b)],
                    )
                    es = (
                        e_map[(v, a)], e_map[(vb, a)], e_map[(vc, a)], e_map[(vbc, a)],
                        e_map[(v, b)], e_map[(va, b)], e_map[(vc, b)], e_map[(vac, b)],
                        e_map[(v, c)], e_map[(va, c)], e_map[(vb, c)], e_map[(vab, c)],
                    )
                    vs = (v, vc, vb, vbc, va, vac, vab, vabc)
                    used_v[list(vs)] = True
                    used_e[list(es)] = True
                    used_f[list(fs)] = True
                    vol = cell_vol_tbl[(a, b, c)]
                    cell_faces.append(fs)
                    cell_vols.append(vol)
                    for fid in fs:
                        f_inc[fid] += 1
                        f_cell_vols[fid].append(vol)

    n3 = len(cell_faces)
    cell_vols_arr = np.asarray(cell_vols, dtype=np.float64)
    vol_err = abs(float(np.sum(cell_vols_arr)) - l_box**3) / (l_box**3)
    chi = n0 - n1 + n2 - n3
    n_bdy_faces = int(np.sum(f_inc != 2))
    n_orphans = int(np.sum(~used_v) + np.sum(~used_e) + np.sum(~used_f))

    d0 = coo_matrix(
        (
            np.concatenate([-np.ones(n1), np.ones(n1)]),
            (np.concatenate([np.arange(n1), np.arange(n1)]), np.concatenate([edges[:, 0], edges[:, 1]])),
        ),
        shape=(n1, n0),
    ).tocsc()
    d1 = coo_matrix(
        (np.tile([1.0, 1.0, -1.0, -1.0], n2), (np.repeat(np.arange(n2), 4), face_edges.ravel())),
        shape=(n2, n1),
    ).tocsc()
    d2 = coo_matrix(
        (
            np.tile([-1.0, 1.0, 1.0, -1.0, -1.0, 1.0], n3),
            (np.repeat(np.arange(n3), 6), np.asarray(cell_faces, dtype=np.int32).ravel()),
        ),
        shape=(n3, n2),
    ).tocsc()
    d1d0 = d1 @ d0
    d1d0.eliminate_zeros()
    d2d1 = d2 @ d1
    d2d1.eliminate_zeros()

    assert chi == 0, f"Periodic 3-torus expected chi=0, got {chi}"
    assert vol_err < 1e-13, f"Volume tiling mismatch: {vol_err}"
    assert n_bdy_faces == 0, f"Expected 0 boundary faces, got {n_bdy_faces}"
    assert n_orphans == 0, f"Expected 0 orphan cells, got {n_orphans}"
    assert d1d0.nnz == 0 and d2d1.nnz == 0, "Coboundary nilpotency failed!"

    star2 = np.asarray(
        [0.5 * sum(vs) / (f_area_arr[i] ** 2) for i, vs in enumerate(f_cell_vols)],
        dtype=np.float64,
    )
    w_hodge = np.ascontiguousarray(star2 / float(np.mean(star2)), dtype=np.float64)
    assert abs(float(np.mean(w_hodge)) - 1.0) < 1e-14
    w_uniform = np.ones(n2, dtype=np.float64)

    species_masks, species_weights = _label_bulk_species(w_hodge)
    link_f_deg = np.bincount(face_edges.ravel(), minlength=n1)
    deg_hist = {int(d): int(np.sum(link_f_deg == d)) for d in sorted(np.unique(link_f_deg))}
    colors, n_colors = _greedy_edge_coloring(n1, face_edges)

    lat_hodge = _ColoredYangMillsLattice(n0, n1, n2, face_edges, colors, w_hodge)
    lat_uniform = _ColoredYangMillsLattice(n0, n1, n2, face_edges, colors, w_uniform)

    return {
        "name": f"AKN_{q}/{p}",
        "p": int(p),
        "q": int(q),
        "L_box": l_box,
        "N0": n0,
        "N1": n1,
        "N2": n2,
        "N3": n3,
        "chi": chi,
        "vol_err": vol_err,
        "n_bdy_faces": n_bdy_faces,
        "bdy_pct": 0.0,
        "n_orphans": n_orphans,
        "nnz_d1d0": int(d1d0.nnz),
        "nnz_d2d1": int(d2d1.nnz),
        "n_colors": n_colors,
        "pos0": pos0,
        "face_edges": face_edges,
        "colors": colors,
        "star2": star2,
        "w_hodge": w_hodge,
        "w_uniform": w_uniform,
        "species_masks": species_masks,
        "species_weights": species_weights,
        "deg_face_counts": deg_hist,
        "lat_hodge": lat_hodge,
        "lat_uniform": lat_uniform,
        "build_s": float(time.perf_counter() - t0),
    }


def build_periodic_cubic_torus(L: int) -> dict[str, object]:
    """Build exact 3D periodic cubic 3-torus of side L (chi=0, 0% boundary faces, 6 colors)."""
    t0 = time.perf_counter()
    l_box = int(L)
    n0 = l_box**3
    n1 = 3 * n0
    n2 = 3 * n0
    n3 = n0

    def vid(x: int, y: int, z: int) -> int:
        return ((x % l_box) * l_box + (y % l_box)) * l_box + (z % l_box)

    def eid(x: int, y: int, z: int, ax: int) -> int:
        return 3 * vid(x, y, z) + ax

    fe_list: list[tuple[int, int, int, int]] = []
    for x in range(l_box):
        for y in range(l_box):
            for z in range(l_box):
                fe_list.append((eid(x, y, z, 0), eid(x + 1, y, z, 1), eid(x, y + 1, z, 0), eid(x, y, z, 1)))
                fe_list.append((eid(x, y, z, 0), eid(x + 1, y, z, 2), eid(x, y, z + 1, 0), eid(x, y, z, 2)))
                fe_list.append((eid(x, y, z, 1), eid(x, y + 1, z, 2), eid(x, y, z + 1, 1), eid(x, y, z, 2)))

    face_edges = np.asarray(fe_list, dtype=np.int32)
    if l_box % 2 == 0:
        colors = np.empty(n1, dtype=np.int32)
        for x in range(l_box):
            for y in range(l_box):
                for z in range(l_box):
                    par = (x + y + z) & 1
                    for ax in range(3):
                        colors[eid(x, y, z, ax)] = 2 * ax + par
        n_colors = 6
    else:
        # Odd-L periodic torus is non-bipartite; use conflict-free greedy edge coloring.
        colors, n_colors = _greedy_edge_coloring(n1, face_edges)
    w_uniform = np.ones(n2, dtype=np.float64)
    lat = _ColoredYangMillsLattice(n0, n1, n2, face_edges, colors, w_uniform)

    return {
        "name": f"Cubic_{L}^3",
        "L": l_box,
        "N0": n0,
        "N1": n1,
        "N2": n2,
        "N3": n3,
        "chi": 0,
        "n_bdy_faces": 0,
        "bdy_pct": 0.0,
        "n_colors": n_colors,
        "face_edges": face_edges,
        "colors": colors,
        "w_uniform": w_uniform,
        "lat_uniform": lat,
        "build_s": float(time.perf_counter() - t0),
    }


def build_open_akn_ball(R_phys: float = 6.5) -> dict[str, object]:
    """Wrap v1.0 open spherical AKN ball (AKNCochainComplex) read-only for confound isolation."""
    t0 = time.perf_counter()
    cx = AKNCochainComplex(R_phys=R_phys)

    b_par = cx.qc.B_par
    e_ax = np.argmax(np.abs(cx.edge_vec @ b_par), axis=1).astype(np.int32)
    adj: list[list[int]] = [[] for _ in range(cx.N0)]
    for iv, jv in cx.edges:
        i0, j0 = int(iv), int(jv)
        adj[i0].append(j0)
        adj[j0].append(i0)

    v_par = np.full(cx.N0, -1, dtype=np.int32)
    for start in range(cx.N0):
        if v_par[start] >= 0:
            continue
        v_par[start] = 0
        dq: deque[int] = deque([start])
        while dq:
            u = dq.popleft()
            for w in adj[u]:
                if v_par[w] < 0:
                    v_par[w] = 1 - v_par[u]
                    dq.append(w)
    assert np.all(v_par[cx.edges[:, 0]] != v_par[cx.edges[:, 1]])
    colors = (2 * e_ax + v_par[cx.edges[:, 0]]).astype(np.int32)

    f_inc = np.zeros(cx.N2, dtype=np.int32)
    for cf in cx.cell_faces:
        f_inc[cf] += 1

    int_mask = f_inc == 2
    bdy_mask = f_inc == 1
    orphan_mask = f_inc == 0

    w_hodge = np.ascontiguousarray(cx.star2 / float(np.mean(cx.star2)), dtype=np.float64)
    species_masks, species_weights = _label_bulk_species(w_hodge, mask_bulk=int_mask)

    lat_hodge = _ColoredYangMillsLattice(cx.N0, cx.N1, cx.N2, cx.face_edges, colors, w_hodge)
    lat_uniform = _ColoredYangMillsLattice(
        cx.N0, cx.N1, cx.N2, cx.face_edges, colors, np.ones(cx.N2, dtype=np.float64)
    )

    return {
        "name": f"OpenBall_R{R_phys}",
        "N0": cx.N0,
        "N1": cx.N1,
        "N2": cx.N2,
        "N3": cx.N3,
        "chi": cx.chi,
        "n_int_faces": int(np.sum(int_mask)),
        "n_bdy_faces": int(np.sum(bdy_mask)),
        "n_orphan_faces": int(np.sum(orphan_mask)),
        "bdy_pct": 100.0 * float(np.sum(bdy_mask | orphan_mask)) / float(cx.N2),
        "int_mask": int_mask,
        "bdy_mask": bdy_mask,
        "orphan_mask": orphan_mask,
        "species_masks": species_masks,
        "species_weights": species_weights,
        "w_hodge": w_hodge,
        "w_star2_raw": np.ascontiguousarray(cx.star2, dtype=np.float64),
        "lat_hodge": lat_hodge,
        "lat_uniform": lat_uniform,
        "build_s": float(time.perf_counter() - t0),
    }


class PeriodicAKNYangMillsRunner:
    """Vectorized multi-color Monte Carlo runner with 10-block jackknife errors."""

    @staticmethod
    def verify_staple_identity(
        lat: _ColoredYangMillsLattice, seed: int = 300, color: int = 0
    ) -> float:
        """Verify exact staple identity |dS_exact - dS_staple| across a full color update."""
        rng = np.random.default_rng(seed)
        q_a = rng.standard_normal((lat.N1, 4))
        q_a /= np.linalg.norm(q_a, axis=1, keepdims=True)
        v_st = lat.compute_staples_for_color(q_a, color)

        ce = lat.color_edges[color]
        q_b = q_a.copy()
        q_new = rng.standard_normal((len(ce), 4))
        q_new /= np.linalg.norm(q_new, axis=1, keepdims=True)
        q_b[ce] = q_new

        ds_exact = float(np.dot(lat.weights, lat.plaquette_s(q_b) - lat.plaquette_s(q_a)))
        ds_staple = -float(np.sum((q_new - q_a[ce]) * v_st))
        return abs(ds_exact - ds_staple)

    @staticmethod
    def _jackknife_stats(
        beta: float, n2: int, samples: np.ndarray, n_blocks: int = 10
    ) -> tuple[float, float, float, float]:
        """Compute mean, jackknife s_err, Cv, and jackknife Cv_err."""
        s_mean = float(np.mean(samples))
        cv_full = float((beta ** 2) * n2 * np.var(samples, ddof=1))

        n = len(samples)
        nb = min(n_blocks, max(2, n // 5))
        b_size = n // nb
        if b_size < 1 or nb < 2:
            return s_mean, float(np.std(samples, ddof=1) / np.sqrt(max(n, 1))), cv_full, 0.0

        usable = samples[: nb * b_size].reshape(nb, b_size)
        tot_sum = float(np.sum(usable))
        tot_sq = float(np.sum(usable * usable))
        m_tot = nb * b_size

        jk_s = np.empty(nb, dtype=np.float64)
        jk_cv = np.empty(nb, dtype=np.float64)
        m_sub = m_tot - b_size
        for b in range(nb):
            bs = float(np.sum(usable[b]))
            bsq = float(np.sum(usable[b] * usable[b]))
            rem_s = tot_sum - bs
            rem_sq = tot_sq - bsq
            mu = rem_s / m_sub
            var_unb = max((rem_sq - m_sub * mu * mu) / (m_sub - 1), 0.0)
            jk_s[b] = mu
            jk_cv[b] = (beta ** 2) * n2 * var_unb

        fac = float(nb - 1) / float(nb)
        s_err = float(np.sqrt(fac * np.sum((jk_s - np.mean(jk_s)) ** 2)))
        cv_err = float(np.sqrt(fac * np.sum((jk_cv - np.mean(jk_cv)) ** 2)))
        return s_mean, s_err, cv_full, cv_err

    def run_beta_point(
        self,
        lat: _ColoredYangMillsLattice,
        beta: float,
        mode: str = "istar",
        init_state: str = "hot",
        n_therm: int = 120,
        n_meas: int = 250,
        seed: int = 300,
        sub_masks: dict[str, np.ndarray] | None = None,
    ) -> dict[str, float]:
        """Run one independent-seed Monte Carlo trajectory at coupling ``beta``."""
        rng = np.random.default_rng(seed)
        if init_state == "cold":
            q = np.zeros((lat.N1, 4), dtype=np.float64)
            q[:, 0] = 1.0
        elif mode == "su2":
            q = rng.standard_normal((lat.N1, 4))
            q /= np.linalg.norm(q, axis=1, keepdims=True)
        else:
            q = I_STAR_Q[rng.integers(0, len(I_STAR_Q), size=lat.N1)].copy()

        for _ in range(n_therm):
            lat.sweep(rng, q, beta, mode=mode)

        s_w = np.empty(n_meas, dtype=np.float64)
        s_unw = np.empty(n_meas, dtype=np.float64)
        sub_vals: dict[str, np.ndarray] = (
            {k: np.empty(n_meas, dtype=np.float64) for k in sub_masks}
            if sub_masks
            else {}
        )
        inv_n2 = 1.0 / float(lat.N2)

        for i in range(n_meas):
            lat.sweep(rng, q, beta, mode=mode)
            sf = lat.plaquette_s(q)
            s_w[i] = float(np.dot(lat.weights, sf)) * inv_n2
            s_unw[i] = float(np.mean(sf))
            if sub_masks:
                for k, mask in sub_masks.items():
                    sub_vals[k][i] = float(np.mean(sf[mask]))

        s_mean, s_err, cv_val, cv_err = self._jackknife_stats(beta, lat.N2, s_w)
        out: dict[str, float] = {
            "beta": float(beta),
            "s_mean": s_mean,
            "s_err": s_err,
            "s_unw_mean": float(np.mean(s_unw)),
            "Cv": cv_val,
            "Cv_err": cv_err,
        }
        if sub_masks:
            for k in sub_masks:
                out[f"s_{k}"] = float(np.mean(sub_vals[k]))
        return out

    def run_beta_sweep(
        self,
        ensemble_name: str,
        lat: _ColoredYangMillsLattice,
        betas: tuple[float, ...] | list[float],
        mode: str = "istar",
        n_reps: int = 1,
        n_therm_out: int = 40,
        n_meas_out: int = 80,
        n_therm_tr: int = 150,
        n_meas_tr: int = 280,
        tr_window: tuple[float, float] = (9.0, 10.25),
        seed_base: int = 1000,
        cold_betas: tuple[float, ...] | list[float] | None = None,
        n_reps_cold: int = 1,
        n_therm_cold: int = 50,
        n_meas_cold: int = 100,
        sub_masks: dict[str, np.ndarray] | None = None,
    ) -> list[dict[str, object]]:
        """Run multi-replica upward annealing (hot->cold) plus optional downward cold branch."""
        beta_list = sorted(float(b) for b in betas)
        sub_keys = list(sub_masks.keys()) if sub_masks else []
        inv_n2 = 1.0 / float(lat.N2)

        acc: dict[float, dict[str, list[object]]] = {
            bf: {
                "s_mean": [],
                "s_jk": [],
                "s_unw": [],
                "Cv": [],
                "Cv_jk": [],
                "s_w_all": [],
                "subs": {k: [] for k in sub_keys},
            }
            for bf in beta_list
        }

        for r in range(int(n_reps)):
            rng = np.random.default_rng(seed_base + r * 97)
            if mode == "su2":
                q = rng.standard_normal((lat.N1, 4))
                q /= np.linalg.norm(q, axis=1, keepdims=True)
            else:
                q = I_STAR_Q[rng.integers(0, len(I_STAR_Q), size=lat.N1)].copy()

            for bf in beta_list:
                in_tr = (tr_window[0] - 1e-12) <= bf <= (tr_window[1] + 1e-12)
                nth = int(n_therm_tr if in_tr else n_therm_out)
                nm = int(n_meas_tr if in_tr else n_meas_out)

                for _ in range(nth):
                    lat.sweep(rng, q, bf, mode=mode)

                s_w = np.empty(nm, dtype=np.float64)
                s_unw = np.empty(nm, dtype=np.float64)
                sub_arrs = {k: np.empty(nm, dtype=np.float64) for k in sub_keys}

                for i in range(nm):
                    lat.sweep(rng, q, bf, mode=mode)
                    sf = lat.plaquette_s(q)
                    s_w[i] = float(np.dot(lat.weights, sf)) * inv_n2
                    s_unw[i] = float(np.mean(sf))
                    if sub_masks:
                        for k in sub_keys:
                            sub_arrs[k][i] = float(np.mean(sf[sub_masks[k]]))

                sm_r, sjk_r, cv_r, cvjk_r = self._jackknife_stats(bf, lat.N2, s_w)
                bucket = acc[bf]
                bucket["s_mean"].append(sm_r)
                bucket["s_jk"].append(sjk_r)
                bucket["s_unw"].append(float(np.mean(s_unw)))
                bucket["Cv"].append(cv_r)
                bucket["Cv_jk"].append(cvjk_r)
                bucket["s_w_all"].append(s_w)
                for k in sub_keys:
                    bucket["subs"][k].append(float(np.mean(sub_arrs[k])))

        cold_data: dict[float, dict[str, float]] = {}
        if cold_betas:
            cold_desc = sorted({float(b) for b in cold_betas}, reverse=True)
            max_cold = cold_desc[0]
            cold_acc: dict[float, dict[str, list[float]]] = {
                bf: {"s_cold": [], "s_unw_cold": [], **{k: [] for k in sub_keys}}
                for bf in cold_desc
            }
            for rc in range(int(n_reps_cold)):
                rng_c = np.random.default_rng(seed_base + 5000 + rc * 131)
                q_c = np.zeros((lat.N1, 4), dtype=np.float64)
                q_c[:, 0] = 1.0
                for bf in cold_desc:
                    is_top = abs(bf - max_cold) < 1e-12
                    nth_c = max(80, int(n_therm_cold)) if is_top else int(n_therm_cold)
                    nm_c = max(160, int(n_meas_cold)) if is_top else int(n_meas_cold)

                    for _ in range(nth_c):
                        lat.sweep(rng_c, q_c, bf, mode=mode)

                    s_wc = np.empty(nm_c, dtype=np.float64)
                    s_unwc = np.empty(nm_c, dtype=np.float64)
                    sub_c = {k: np.empty(nm_c, dtype=np.float64) for k in sub_keys}

                    for i in range(nm_c):
                        lat.sweep(rng_c, q_c, bf, mode=mode)
                        sf = lat.plaquette_s(q_c)
                        s_wc[i] = float(np.dot(lat.weights, sf)) * inv_n2
                        s_unwc[i] = float(np.mean(sf))
                        if sub_masks:
                            for k in sub_keys:
                                sub_c[k][i] = float(np.mean(sf[sub_masks[k]]))

                    cold_acc[bf]["s_cold"].append(float(np.mean(s_wc)))
                    cold_acc[bf]["s_unw_cold"].append(float(np.mean(s_unwc)))
                    for k in sub_keys:
                        cold_acc[bf][k].append(float(np.mean(sub_c[k])))

            for bf in cold_desc:
                entry: dict[str, float] = {
                    "s_cold": float(np.mean(cold_acc[bf]["s_cold"])),
                    "s_unw_cold": float(np.mean(cold_acc[bf]["s_unw_cold"])),
                }
                for k in sub_keys:
                    entry[f"s_{k}_cold"] = float(np.mean(cold_acc[bf][k]))
                cold_data[bf] = entry

        rows: list[dict[str, object]] = []
        for bf in beta_list:
            bucket = acc[bf]
            s_arr = np.asarray(bucket["s_mean"], dtype=np.float64)
            s_jk_arr = np.asarray(bucket["s_jk"], dtype=np.float64)
            cv_arr = np.asarray(bucket["Cv"], dtype=np.float64)
            cv_jk_arr = np.asarray(bucket["Cv_jk"], dtype=np.float64)
            pooled = np.concatenate(bucket["s_w_all"])

            s_mean = float(np.mean(s_arr))
            s_unw_mean = float(np.mean(bucket["s_unw"]))
            cv_mean = float(np.mean(cv_arr))
            cv_pooled = float((bf ** 2) * lat.N2 * np.var(pooled, ddof=1))

            if len(s_arr) >= 2:
                nr = float(len(s_arr))
                var_rep_s = float(np.var(s_arr, ddof=1))
                var_rep_cv = float(np.var(cv_arr, ddof=1))
                s_err = float(np.sqrt(var_rep_s / nr + float(np.mean(s_jk_arr ** 2)) / nr))
                cv_err = float(np.sqrt(var_rep_cv / nr + float(np.mean(cv_jk_arr ** 2)) / nr))
            else:
                s_err = float(s_jk_arr[0])
                cv_err = float(cv_jk_arr[0])

            sub_hot = {k: float(np.mean(bucket["subs"][k])) for k in sub_keys}
            if bf in cold_data:
                cd = cold_data[bf]
                s_cold = cd["s_cold"]
                s_unw_cold = cd["s_unw_cold"]
                hyst = abs(s_mean - s_cold)
                s_oo_c = float(cd.get("s_oo_cold", 0.0))
                s_op_c = float(cd.get("s_op_cold", 0.0))
                s_pp_c = float(cd.get("s_pp_cold", 0.0))
                s_int_c = float(cd.get("s_int_cold", s_unw_cold))
                s_bdy_c = float(cd.get("s_bdy_cold", 0.0))
            else:
                s_cold = s_mean
                s_unw_cold = s_unw_mean
                hyst = 0.0
                s_oo_c = float(sub_hot.get("oo", 0.0))
                s_op_c = float(sub_hot.get("op", 0.0))
                s_pp_c = float(sub_hot.get("pp", 0.0))
                s_int_c = float(sub_hot.get("int", s_unw_mean))
                s_bdy_c = float(sub_hot.get("bdy", 0.0))

            row: dict[str, object] = {
                "ensemble": ensemble_name,
                "mode": mode,
                "N2": int(lat.N2),
                "beta": bf,
                "s_mean": s_mean,
                "s_err": s_err,
                "s_unw_mean": s_unw_mean,
                "s_cold": s_cold,
                "s_unw_cold": s_unw_cold,
                "hysteresis": hyst,
                "Cv": cv_mean,
                "Cv_pooled": cv_pooled,
                "Cv_err": cv_err,
                "s_oo": float(sub_hot.get("oo", 0.0)),
                "s_op": float(sub_hot.get("op", 0.0)),
                "s_pp": float(sub_hot.get("pp", 0.0)),
                "s_int": float(sub_hot.get("int", s_unw_mean)),
                "s_bdy": float(sub_hot.get("bdy", 0.0)),
                "s_oo_cold": s_oo_c,
                "s_op_cold": s_op_c,
                "s_pp_cold": s_pp_c,
                "s_int_cold": s_int_c,
                "s_bdy_cold": s_bdy_c,
            }
            rows.append(row)
        return rows
