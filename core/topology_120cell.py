"""Exact 4D 120-cell (simply connected S^3 universal cover of S^3 / I*) geometry, adjacency, port maps, and isotropy verification."""

from __future__ import annotations

from collections import deque
import itertools

import numpy as np

from core.constants import (
    N_ANTIPODAL_AXES,
    N_CELLS,
    N_EDGES_PER_FACE,
    N_FACES_PER_CELL,
    N_SHARED_FACES,
    PHI,
)


def _rank2_rank4_isotropy_errors(normals: np.ndarray) -> tuple[float, float]:
    """Return max absolute Rank-2 and Rank-4 rotational isotropy tensor errors."""
    n_vecs = normals.shape[0]
    eye3 = np.eye(3, dtype=np.float64)

    t2 = np.einsum("ni,nj->ij", normals, normals)
    t2_iso = (n_vecs / 3.0) * eye3
    rank2_err = float(np.max(np.abs(t2 - t2_iso)))

    t4 = np.einsum("ni,nj,nk,nl->ijkl", normals, normals, normals, normals)
    t4_iso = (n_vecs / 15.0) * (
        np.einsum("ij,kl->ijkl", eye3, eye3)
        + np.einsum("ik,jl->ijkl", eye3, eye3)
        + np.einsum("il,jk->ijkl", eye3, eye3)
    )
    rank4_err = float(np.max(np.abs(t4 - t4_iso)))
    return rank2_err, rank4_err


def verify_dodecahedral_isotropy() -> dict[str, float | int]:
    """Compare Rank-2 and Rank-4 tensor isotropy of 12-face dodecahedron vs. 6-face cube."""
    dodec_raw: list[list[float]] = []
    for s1, s2 in itertools.product((1.0, -1.0), repeat=2):
        dodec_raw.append([0.0, s1, s2 * PHI])
        dodec_raw.append([s1, s2 * PHI, 0.0])
        dodec_raw.append([s2 * PHI, 0.0, s1])
    e_dodec = np.asarray(dodec_raw, dtype=np.float64)
    e_dodec /= np.linalg.norm(e_dodec, axis=1, keepdims=True)
    assert e_dodec.shape == (N_FACES_PER_CELL, 3)

    e_cubic = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )

    dodec_r2, dodec_r4 = _rank2_rank4_isotropy_errors(e_dodec)
    cubic_r2, cubic_r4 = _rank2_rank4_isotropy_errors(e_cubic)

    assert dodec_r2 < 1e-14, f"Dodecahedral Rank-2 error too large: {dodec_r2}"
    assert dodec_r4 < 1e-14, f"Dodecahedral Rank-4 error too large: {dodec_r4}"
    assert cubic_r2 < 1e-14, f"Cubic Rank-2 error too large: {cubic_r2}"
    assert abs(cubic_r4 - 0.8) < 1e-12, f"Unexpected cubic Rank-4 error: {cubic_r4}"

    return {
        "dodec_n_faces": int(e_dodec.shape[0]),
        "cubic_n_faces": int(e_cubic.shape[0]),
        "dodec_rank2_err": dodec_r2,
        "dodec_rank4_err": dodec_r4,
        "cubic_rank2_err": cubic_r2,
        "cubic_rank4_err": cubic_r4,
    }


def _generate_120_cell_centers() -> np.ndarray:
    """Explicitly construct the 120 unit quaternion centers of S^3 / I* (dual 600-cell)."""
    verts: list[list[float]] = []

    # 8 axis vertices: coordinate permutations of (+-1, 0, 0, 0), starting at [1, 0, 0, 0]
    for idx in range(4):
        for sign in (1.0, -1.0):
            v = [0.0, 0.0, 0.0, 0.0]
            v[idx] = sign
            verts.append(v)

    # 16 half-integer vertices: (+-1/2, +-1/2, +-1/2, +-1/2)
    for signs in itertools.product((0.5, -0.5), repeat=4):
        verts.append(list(signs))

    # 96 golden-ratio vertices: even permutations of (0, +-1/2, +-phi/2, +-1/(2*phi))
    even_perms = [
        p
        for p in itertools.permutations(range(4))
        if sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j]) % 2 == 0
    ]
    assert len(even_perms) == 12
    base_mag = (0.0, 0.5, PHI / 2.0, 1.0 / (2.0 * PHI))
    for perm in even_perms:
        for s1, s2, s3 in itertools.product((1.0, -1.0), repeat=3):
            vals = (0.0, s1 * base_mag[1], s2 * base_mag[2], s3 * base_mag[3])
            verts.append([vals[perm[k]] for k in range(4)])

    raw = np.asarray(verts, dtype=np.float64)
    _, unique_idx = np.unique(np.round(raw, 10), axis=0, return_index=True)
    centers = raw[np.sort(unique_idx)]

    assert centers.shape == (N_CELLS, 4), f"Expected 120 centers, got {centers.shape}"
    norms = np.linalg.norm(centers, axis=1)
    assert np.max(np.abs(norms - 1.0)) < 1e-12, "Cell centers are not unit quaternions"
    return centers


class Topology120Cell:
    """Exact 4D closed 120-cell topology, geodesic port mappings, and spectral checks."""

    def __init__(self) -> None:
        self.V: np.ndarray = _generate_120_cell_centers()
        self.cos36: float = PHI / 2.0

        dots = self.V @ self.V.T
        self.adj: np.ndarray = np.abs(dots - self.cos36) < 1e-6

        degrees = self.adj.sum(axis=1)
        assert np.all(degrees == N_FACES_PER_CELL), "Every 120-cell must have degree 12"
        assert int(self.adj.sum()) // 2 == N_SHARED_FACES, "Expected 720 shared faces"

        adj_i, adj_j = np.where(np.triu(self.adj, k=1))
        adj_angles = np.degrees(np.arccos(np.clip(dots[adj_i, adj_j], -1.0, 1.0)))
        assert np.max(np.abs(adj_angles - 36.0)) < 1e-6, "Adjacent cell angle must be 36.0 deg"
        self.geodesic_edge_angle_deg: float = float(np.mean(adj_angles))

        self.nbr: np.ndarray = np.asarray(
            [np.where(self.adj[c])[0] for c in range(N_CELLS)], dtype=np.int32
        )

        # Port lookup tables
        self.rev_face: np.ndarray = np.empty((N_CELLS, N_FACES_PER_CELL), dtype=np.int32)
        self.opp_face: np.ndarray = np.empty((N_CELLS, N_FACES_PER_CELL), dtype=np.int32)
        self.pairs: np.ndarray = np.empty((N_CELLS, N_ANTIPODAL_AXES, 2), dtype=np.int32)
        self.pent_ring: np.ndarray = np.empty(
            (N_CELLS, N_FACES_PER_CELL, N_EDGES_PER_FACE), dtype=np.int32
        )

        pent_dot = 1.0 / np.sqrt(5.0)
        for c in range(N_CELLS):
            t_all = self.V[self.nbr[c]] - self.cos36 * self.V[c]
            t_all /= np.linalg.norm(t_all, axis=1, keepdims=True)
            gram = t_all @ t_all.T

            used_faces: set[int] = set()
            pair_idx = 0
            for f in range(N_FACES_PER_CELL):
                nc = int(self.nbr[c, f])
                rf = np.where(self.nbr[nc] == c)[0]
                assert rf.size == 1, f"Missing reverse port from {nc} to {c}"
                self.rev_face[c, f] = int(rf[0])

                opp = int(np.argmin(gram[f]))
                assert abs(gram[f, opp] + 1.0) < 1e-10, "Antipodal tangent dot must be -1"
                self.opp_face[c, f] = opp

                if f not in used_faces:
                    self.pairs[c, pair_idx, 0] = f
                    self.pairs[c, pair_idx, 1] = opp
                    used_faces.add(f)
                    used_faces.add(opp)
                    pair_idx += 1

                ring = np.where(np.abs(gram[f] - pent_dot) < 1e-6)[0]
                assert ring.size == N_EDGES_PER_FACE, "Each dodecahedral face needs 5 neighbors"
                self.pent_ring[c, f] = ring

            assert pair_idx == N_ANTIPODAL_AXES
            assert len(used_faces) == N_FACES_PER_CELL

        c_grid = np.arange(N_CELLS, dtype=np.int32)[:, None]
        f_grid = np.arange(N_FACES_PER_CELL, dtype=np.int32)[None, :]
        assert np.all(self.nbr[self.nbr, self.rev_face] == c_grid)
        assert np.all(self.opp_face[c_grid, self.opp_face] == f_grid)

        # Straight-through geodesic streaming bijection
        self.dst_c: np.ndarray = self.nbr.copy()
        self.dst_f: np.ndarray = self.opp_face[self.dst_c, self.rev_face]
        bijection_set = set(zip(self.dst_c.ravel().tolist(), self.dst_f.ravel().tolist()))
        assert len(bijection_set) == N_CELLS * N_FACES_PER_CELL, (
            "Geodesic streaming map must be a strict bijection over all 1,440 half-edges"
        )

        # Geodesic shells via BFS from Node 0
        self.shell_dist: np.ndarray = np.full(N_CELLS, -1, dtype=np.int32)
        self.shell_dist[0] = 0
        queue: deque[int] = deque([0])
        while queue:
            u = queue.popleft()
            for w in self.nbr[u]:
                w_int = int(w)
                if self.shell_dist[w_int] == -1:
                    self.shell_dist[w_int] = self.shell_dist[u] + 1
                    queue.append(w_int)

        assert np.all(self.shell_dist >= 0)
        assert int(self.shell_dist.max()) == 5
        self.shell_counts: tuple[int, ...] = tuple(
            int(np.sum(self.shell_dist == s)) for s in range(6)
        )
        assert self.shell_counts == (1, 12, 32, 42, 32, 1), (
            f"Unexpected shell counts: {self.shell_counts}"
        )

        self.geodesic_angles_from_origin: np.ndarray = np.degrees(
            np.arccos(np.clip(self.V @ self.V[0], -1.0, 1.0))
        )
        antipode_mask = self.shell_dist == 5
        assert abs(float(self.geodesic_angles_from_origin[antipode_mask][0]) - 180.0) < 1e-6

        # Verify all 1,440 directed half-edges close in exactly 10 hops (360 deg)
        periods = {len(self.trace_geodesic(c, f)) for c in range(N_CELLS) for f in range(N_FACES_PER_CELL)}
        assert periods == {10}, f"Expected all geodesic periods == 10, got {periods}"
        self.geodesic_period: int = 10

        # Exact Graph Laplacian spectrum: L = 12*I - A
        laplacian = float(N_FACES_PER_CELL) * np.eye(N_CELLS, dtype=np.float64) - self.adj.astype(
            np.float64
        )
        evals = np.linalg.eigvalsh(laplacian)
        rounded_evals = np.round(evals, 6)
        rounded_evals[np.abs(rounded_evals) < 1e-6] = 0.0
        unique_evals, unique_mults = np.unique(rounded_evals, return_counts=True)
        self.laplacian_eigenvalues: np.ndarray = unique_evals
        self.laplacian_multiplicities: np.ndarray = unique_mults.astype(np.int32)
        assert self.laplacian_multiplicities.tolist() == [1, 4, 9, 16, 25, 36, 9, 16, 4], (
            f"Unexpected Laplacian multiplicities: {self.laplacian_multiplicities.tolist()}"
        )

    def trace_geodesic(self, start_c: int, start_f: int) -> list[tuple[int, int]]:
        """Trace a straight-through geodesic circuit via (dst_c, dst_f) until closure."""
        circuit: list[tuple[int, int]] = []
        c = int(start_c)
        f = int(start_f)
        for _ in range(N_CELLS * N_FACES_PER_CELL + 1):
            circuit.append((c, f))
            c, f = int(self.dst_c[c, f]), int(self.dst_f[c, f])
            if c == start_c and f == start_f:
                return circuit
        raise RuntimeError(f"Geodesic from ({start_c}, {start_f}) failed to close")

    @staticmethod
    def verify_dodecahedral_isotropy() -> dict[str, float | int]:
        """Run Rank-2 and Rank-4 rotational isotropy verification."""
        return verify_dodecahedral_isotropy()
