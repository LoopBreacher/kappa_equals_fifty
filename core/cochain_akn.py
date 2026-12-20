r"""Ammann-Kramer-Neri (AKN) golden rhombohedral DEC cochain complex on 6D -> 3D quasicrystal."""

from __future__ import annotations

from collections.abc import Callable
import itertools

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial import cKDTree

from core.constants import PHI
from core.quasicrystal_6d3d import IcosahedralQuasicrystal6D3D


class AKNCochainComplex:
    r"""Reusable DEC cochain complex ($C^0 \to C^1 \to C^2 \to C^3$) on the AKN quasicrystal.

    Constructs oriented 0-vertices, unit 1-edges, golden rhombic 2-faces ($A_f = 2/\sqrt{5}$),
    and oblate/prolate golden rhombohedral 3-cells with exact nilpotent coboundaries
    ($d_1 d_0 \equiv 0$, $d_2 d_1 \equiv 0$) and parameter-free barycentric Hodge stars.
    """

    def __init__(
        self,
        R_phys: float = 10.5,
        shift: tuple[float, float, float] | np.ndarray = (0.013, 0.017, 0.019),
        domain_fn: Callable[[np.ndarray], bool] | None = None,
    ) -> None:
        self.R_phys: float = float(R_phys)
        self.shift: np.ndarray = np.ascontiguousarray(shift, dtype=np.float64)
        self.domain_fn = domain_fn
        self.qc: IcosahedralQuasicrystal6D3D = IcosahedralQuasicrystal6D3D(
            R_phys=self.R_phys, shift=self.shift
        )

        b_par = np.ascontiguousarray(self.qc.B_par, dtype=np.float64)
        if domain_fn is None:
            self.pos0: np.ndarray = np.ascontiguousarray(self.qc.pos_3d, dtype=np.float64)
            self.r0: np.ndarray = np.ascontiguousarray(self.qc.r_3d, dtype=np.float64)
            nbr_pos = self.qc.nbr[:, :6]
        else:
            keep = np.array([bool(domain_fn(p)) for p in self.qc.pos_3d], dtype=bool)
            old_to_new = np.full(self.qc.N_sites, -1, dtype=np.int32)
            old_to_new[keep] = np.arange(int(np.sum(keep)), dtype=np.int32)
            self.pos0 = np.ascontiguousarray(self.qc.pos_3d[keep], dtype=np.float64)
            self.r0 = np.ascontiguousarray(np.linalg.norm(self.pos0, axis=1), dtype=np.float64)
            raw_nbr = self.qc.nbr[keep, :6]
            nbr_pos = np.where(raw_nbr >= 0, old_to_new[np.maximum(raw_nbr, 0)], -1).astype(np.int32)

        self.N0: int = int(len(self.pos0))

        # 1-cells: (v, a) along +a for a in 0..5 (exact unit length)
        e_map: dict[tuple[int, int], int] = {}
        edges_v: list[int] = []
        edges_u: list[int] = []
        edges_a: list[int] = []
        for v in range(self.N0):
            for a in range(6):
                u = int(nbr_pos[v, a])
                if u >= 0:
                    e_map[(v, a)] = len(edges_v)
                    edges_v.append(v)
                    edges_u.append(u)
                    edges_a.append(a)

        self.N1: int = len(edges_v)
        self.edges: np.ndarray = np.column_stack([edges_v, edges_u]).astype(np.int32)
        edges_a_arr = np.asarray(edges_a, dtype=np.int32)
        self.edge_vec: np.ndarray = np.ascontiguousarray(b_par[:, edges_a_arr].T, dtype=np.float64)
        self.edge_mid: np.ndarray = np.ascontiguousarray(
            0.5 * (self.pos0[self.edges[:, 0]] + self.pos0[self.edges[:, 1]]), dtype=np.float64
        )
        self.r_e: np.ndarray = np.ascontiguousarray(np.linalg.norm(self.edge_mid, axis=1), dtype=np.float64)

        e_arange = np.arange(self.N1, dtype=np.int32)
        self.d0: csr_matrix = coo_matrix(
            (
                np.concatenate(
                    [-np.ones(self.N1, dtype=np.float64), np.ones(self.N1, dtype=np.float64)]
                ),
                (
                    np.concatenate([e_arange, e_arange]),
                    np.concatenate([self.edges[:, 0], self.edges[:, 1]]),
                ),
            ),
            shape=(self.N1, self.N0),
        ).tocsr()

        # 2-cells: oriented golden rhombic faces (v, a, b), 0 <= a < b <= 5
        pair_area: dict[tuple[int, int], float] = {}
        pair_nrm: dict[tuple[int, int], np.ndarray] = {}
        for a, b in itertools.combinations(range(6), 2):
            cr = np.cross(b_par[:, a], b_par[:, b])
            area = float(np.linalg.norm(cr))
            pair_area[(a, b)] = area
            pair_nrm[(a, b)] = cr / area

        f_map: dict[tuple[int, int, int], int] = {}
        d1_rows: list[int] = []
        d1_cols: list[int] = []
        d1_vals: list[float] = []
        f_ctr_list: list[np.ndarray] = []
        f_nrm_list: list[np.ndarray] = []
        f_area_list: list[float] = []
        face_edges_list: list[tuple[int, int, int, int]] = []
        f_base_list: list[int] = []
        f_ab_corner_list: list[int] = []

        for v in range(self.N0):
            for a in range(6):
                va = int(nbr_pos[v, a])
                if va < 0:
                    continue
                for b in range(a + 1, 6):
                    vb = int(nbr_pos[v, b])
                    if vb < 0:
                        continue
                    vab = int(nbr_pos[va, b])
                    if vab < 0:
                        continue
                    fid = len(f_ctr_list)
                    f_map[(v, a, b)] = fid
                    e_va = e_map[(v, a)]
                    e_ab = e_map[(va, b)]
                    e_ba = e_map[(vb, a)]
                    e_vb = e_map[(v, b)]
                    face_edges_list.append((e_va, e_ab, e_ba, e_vb))
                    f_base_list.append(v)
                    f_ab_corner_list.append(vab)
                    d1_rows.extend((fid, fid, fid, fid))
                    d1_cols.extend((e_va, e_ab, e_ba, e_vb))
                    d1_vals.extend((1.0, 1.0, -1.0, -1.0))
                    f_ctr_list.append(0.25 * (self.pos0[v] + self.pos0[va] + self.pos0[vb] + self.pos0[vab]))
                    f_nrm_list.append(pair_nrm[(a, b)])
                    f_area_list.append(pair_area[(a, b)])

        self.N2: int = len(f_ctr_list)
        self.d1: csr_matrix = coo_matrix((d1_vals, (d1_rows, d1_cols)), shape=(self.N2, self.N1)).tocsr()
        self.f_ctr: np.ndarray = np.ascontiguousarray(f_ctr_list, dtype=np.float64)
        self.f_nrm: np.ndarray = np.ascontiguousarray(f_nrm_list, dtype=np.float64)
        self.f_area: np.ndarray = np.ascontiguousarray(f_area_list, dtype=np.float64)
        self.r_f: np.ndarray = np.ascontiguousarray(np.linalg.norm(self.f_ctr, axis=1), dtype=np.float64)
        self.A_f: float = float(self.f_area[0])
        self.face_edges: np.ndarray = np.ascontiguousarray(face_edges_list, dtype=np.int32)
        self.f_ab_corner: np.ndarray = np.ascontiguousarray(f_ab_corner_list, dtype=np.int32)

        # 3-cells: oriented golden rhombohedra (v, a, b, c), 0 <= a < b < c <= 5
        triple_det: dict[tuple[int, int, int], float] = {
            (a, b, c): float(np.dot(b_par[:, a], np.cross(b_par[:, b], b_par[:, c])))
            for a, b, c in itertools.combinations(range(6), 3)
        }
        d2_rows: list[int] = []
        d2_cols: list[int] = []
        d2_vals: list[float] = []
        cell_vols_list: list[float] = []
        cell_ctr_list: list[np.ndarray] = []
        cell_faces_list: list[tuple[int, int, int, int, int, int]] = []
        cell_anchor_list: list[tuple[int, int, int]] = []
        cell_orient_list: list[float] = []
        c_base_list: list[int] = []
        star0 = np.zeros(self.N0, dtype=np.float64)
        star1 = np.zeros(self.N1, dtype=np.float64)
        star2_vol = np.zeros(self.N2, dtype=np.float64)
        cid = 0

        for v in range(self.N0):
            for a in range(6):
                va = int(nbr_pos[v, a])
                if va < 0:
                    continue
                for b in range(a + 1, 6):
                    vb = int(nbr_pos[v, b])
                    if vb < 0:
                        continue
                    vab = int(nbr_pos[va, b])
                    if vab < 0:
                        continue
                    for c in range(b + 1, 6):
                        vc = int(nbr_pos[v, c])
                        if vc < 0:
                            continue
                        vac = int(nbr_pos[va, c])
                        if vac < 0:
                            continue
                        vbc = int(nbr_pos[vb, c])
                        if vbc < 0:
                            continue
                        vabc = int(nbr_pos[vab, c])
                        if vabc < 0:
                            continue

                        det_val = triple_det[(a, b, c)]
                        sgn = 1.0 if det_val > 0.0 else -1.0
                        vol = abs(det_val)
                        cell_vols_list.append(vol)
                        cell_ctr_list.append(
                            self.pos0[v] + 0.5 * (b_par[:, a] + b_par[:, b] + b_par[:, c])
                        )

                        f_bc0 = f_map[(v, b, c)]
                        f_bc1 = f_map[(va, b, c)]
                        f_ac0 = f_map[(v, a, c)]
                        f_ac1 = f_map[(vb, a, c)]
                        f_ab0 = f_map[(v, a, b)]
                        f_ab1 = f_map[(vc, a, b)]

                        d2_rows.extend((cid, cid, cid, cid, cid, cid))
                        d2_cols.extend((f_bc1, f_bc0, f_ac1, f_ac0, f_ab1, f_ab0))
                        d2_vals.extend((sgn, -sgn, -sgn, sgn, sgn, -sgn))
                        cell_faces_list.append((f_bc1, f_bc0, f_ac1, f_ac0, f_ab1, f_ab0))
                        cell_anchor_list.append((e_map[(v, a)], e_map[(v, b)], e_map[(v, c)]))
                        cell_orient_list.append(sgn)
                        c_base_list.append(v)

                        for vv in (v, va, vb, vc, vab, vac, vbc, vabc):
                            star0[vv] += 0.125 * vol
                        for ee in (
                            e_map[(v, a)],
                            e_map[(vb, a)],
                            e_map[(vc, a)],
                            e_map[(vbc, a)],
                            e_map[(v, b)],
                            e_map[(va, b)],
                            e_map[(vc, b)],
                            e_map[(vac, b)],
                            e_map[(v, c)],
                            e_map[(va, c)],
                            e_map[(vb, c)],
                            e_map[(vab, c)],
                        ):
                            star1[ee] += 0.25 * vol
                        for ff in (f_bc0, f_bc1, f_ac0, f_ac1, f_ab0, f_ab1):
                            star2_vol[ff] += 0.5 * vol
                        cid += 1

        self.N3: int = cid
        self.d2: csr_matrix = coo_matrix((d2_vals, (d2_rows, d2_cols)), shape=(self.N3, self.N2)).tocsr()
        self.cell_vols: np.ndarray = np.ascontiguousarray(cell_vols_list, dtype=np.float64)
        self.cell_ctr: np.ndarray = np.ascontiguousarray(cell_ctr_list, dtype=np.float64)
        self.cell_faces: np.ndarray = np.ascontiguousarray(cell_faces_list, dtype=np.int32)
        self.cell_anchor_edges: np.ndarray = np.ascontiguousarray(cell_anchor_list, dtype=np.int32)
        self.cell_orient: np.ndarray = np.ascontiguousarray(cell_orient_list, dtype=np.float64)
        self.base_all: np.ndarray = np.ascontiguousarray(
            np.concatenate(
                [
                    np.arange(self.N0, dtype=np.int32),
                    self.edges[:, 0],
                    np.asarray(f_base_list, dtype=np.int32),
                    np.asarray(c_base_list, dtype=np.int32),
                ]
            ),
            dtype=np.int32,
        )

        star2 = star2_vol / (self.f_area ** 2)
        star3 = 1.0 / self.cell_vols
        for arr in (star0, star1, star2):
            m_pos = arr > 0.0
            if not np.all(m_pos):
                arr[~m_pos] = float(np.median(arr[m_pos]))

        self.star0: np.ndarray = np.ascontiguousarray(star0, dtype=np.float64)
        self.star1: np.ndarray = np.ascontiguousarray(star1, dtype=np.float64)
        self.star2: np.ndarray = np.ascontiguousarray(star2, dtype=np.float64)
        self.star3: np.ndarray = np.ascontiguousarray(star3, dtype=np.float64)
        self.inv_star0: np.ndarray = np.ascontiguousarray(1.0 / self.star0, dtype=np.float64)
        self.inv_star1: np.ndarray = np.ascontiguousarray(1.0 / self.star1, dtype=np.float64)
        self.inv_star2: np.ndarray = np.ascontiguousarray(1.0 / self.star2, dtype=np.float64)

        self.d0T: csr_matrix = self.d0.T.tocsr()
        self.d1T: csr_matrix = self.d1.T.tocsr()
        self.d2T: csr_matrix = self.d2.T.tocsr()
        self.tree_e: cKDTree = cKDTree(self.edge_mid)
        self.tree_f: cKDTree = cKDTree(self.f_ctr)

        # Verify exact cochain topology & nilpotency
        d1d0 = self.d1 @ self.d0
        d1d0.eliminate_zeros()
        d2d1 = self.d2 @ self.d1
        d2d1.eliminate_zeros()
        self.nnz_d1d0: int = int(d1d0.nnz)
        self.nnz_d2d1: int = int(d2d1.nnz)
        self.chi: int = int(self.N0 - self.N1 + self.N2 - self.N3)

        if domain_fn is None:
            assert self.chi == 1, f"Expected closed 3-ball Euler characteristic chi=1, got {self.chi}"
        assert self.nnz_d1d0 == 0, f"Expected exact d1 @ d0 == 0, got nnz={self.nnz_d1d0}"
        assert self.nnz_d2d1 == 0, f"Expected exact d2 @ d1 == 0, got nnz={self.nnz_d2d1}"

    def topological_audit(self) -> dict[str, float | int]:
        """Return topological, geometric, and cochain audit metrics."""
        faces_per_edge = np.asarray(np.abs(self.d1).sum(axis=0)).ravel()
        m_int_e = self.r_e <= (self.R_phys - 1.5)
        mean_int_fpe = float(np.mean(faces_per_edge[m_int_e]))
        vol_oblate = float(np.min(self.cell_vols))
        vol_prolate = float(np.max(self.cell_vols))
        vol_ratio = float(vol_prolate / vol_oblate)
        assert abs(vol_ratio - PHI) < 1e-10, f"Expected golden volume ratio PHI, got {vol_ratio}"
        return {
            "R_phys": float(self.R_phys),
            "N0": self.N0,
            "N1": self.N1,
            "N2": self.N2,
            "N3": self.N3,
            "chi": self.chi,
            "nnz_d1d0": self.nnz_d1d0,
            "nnz_d2d1": self.nnz_d2d1,
            "face_area_min": float(np.min(self.f_area)),
            "face_area_max": float(np.max(self.f_area)),
            "vol_oblate": vol_oblate,
            "vol_prolate": vol_prolate,
            "vol_ratio": vol_ratio,
            "mean_int_faces_per_edge": mean_int_fpe,
        }

    @staticmethod
    def reconstruct_vec_field(
        pts: np.ndarray,
        c_re: np.ndarray,
        c_im: np.ndarray | None,
        dirs: np.ndarray,
        tree: cKDTree,
        h_k: float = 1.8,
        k_n: int = 60,
        scale: float = 1.0,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Reconstruct 3D vectors at ``pts`` via Wendland C^2 weighted least squares."""
        q_pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        dists, nbrs = tree.query(q_pts, k=k_n)
        dists = np.atleast_2d(dists)
        nbrs = np.atleast_2d(nbrs)

        q = np.clip(dists / h_k, 0.0, 1.0)
        w = ((1.0 - q) ** 4) * (4.0 * q + 1.0)

        n_q = len(q_pts)
        out_re = np.zeros((n_q, 3), dtype=np.float64)
        out_im = np.zeros((n_q, 3), dtype=np.float64) if c_im is not None else None
        reg = 1e-12 * np.eye(3, dtype=np.float64)

        for i in range(n_q):
            idx = nbrs[i]
            d_loc = dirs[idx]
            wd = d_loc * w[i][:, None]
            mat = d_loc.T @ wd + reg
            out_re[i] = np.linalg.solve(mat, wd.T @ (scale * c_re[idx]))
            if out_im is not None and c_im is not None:
                out_im[i] = np.linalg.solve(mat, wd.T @ (scale * c_im[idx]))

        if out_im is not None:
            return out_re, out_im
        return out_re
