"""Canonical 6D -> 3D icosahedral (Ammann-Kramer-Neri) 12-face dodecahedral quasicrystal."""

from __future__ import annotations

from collections import deque
import itertools

import numpy as np

from core.constants import (
    FRUSTRATION_WEDGE_DEG,
    GAMMA_GEOM,
    N_FACES_PER_CELL,
    PHI,
    THETA_DODECA_DEG,
)
from core.local_stencils import compute_rank2_rank4_isotropy


def _build_projection_matrices() -> tuple[np.ndarray, np.ndarray, float, float]:
    """Construct exact orthogonal 6D -> 3D Galois-conjugate matrices and verify isotropy."""
    raw_par = np.asarray(
        [
            [0.0, 1.0, PHI],
            [0.0, -1.0, PHI],
            [1.0, PHI, 0.0],
            [-1.0, PHI, 0.0],
            [PHI, 0.0, 1.0],
            [PHI, 0.0, -1.0],
        ],
        dtype=np.float64,
    ).T
    inv_phi = -1.0 / PHI
    raw_perp = np.asarray(
        [
            [0.0, 1.0, inv_phi],
            [0.0, -1.0, inv_phi],
            [1.0, inv_phi, 0.0],
            [-1.0, inv_phi, 0.0],
            [inv_phi, 0.0, 1.0],
            [inv_phi, 0.0, -1.0],
        ],
        dtype=np.float64,
    ).T

    b_par = raw_par / np.linalg.norm(raw_par, axis=0, keepdims=True)
    b_perp = raw_perp / np.linalg.norm(raw_perp, axis=0, keepdims=True)

    orth_err = float(np.max(np.abs(b_par @ b_perp.T)))
    par_iso_err = float(np.max(np.abs(b_par @ b_par.T - 2.0 * np.eye(3))))
    perp_iso_err = float(np.max(np.abs(b_perp @ b_perp.T - 2.0 * np.eye(3))))
    assert orth_err < 1e-14, f"B_par and B_perp not orthogonal: {orth_err}"
    assert par_iso_err < 1e-14, f"B_par isotropy failed: {par_iso_err}"
    assert perp_iso_err < 1e-14, f"B_perp isotropy failed: {perp_iso_err}"

    dirs_12 = np.vstack([b_par.T, -b_par.T])
    iso = compute_rank2_rank4_isotropy(dirs_12)
    assert iso["err2"] < 1e-14 and iso["err4"] < 1e-14, (
        f"12-face Rank-4 isotropy failed: {iso}"
    )
    return b_par, b_perp, orth_err, float(iso["err4"])


def _build_rt_acceptance_window(b_perp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 15 antipodal facet normals and zonotope bounds of W_RT in R^3_phason."""
    normals: list[np.ndarray] = []
    bounds: list[float] = []
    for i, j in itertools.combinations(range(6), 2):
        cross = np.cross(b_perp[:, i], b_perp[:, j])
        unit_n = cross / np.linalg.norm(cross)
        h_val = 0.5 * float(np.sum(np.abs(unit_n @ b_perp)))
        normals.append(unit_n)
        bounds.append(h_val)

    n_rt = np.asarray(normals, dtype=np.float64)
    h_rt = np.asarray(bounds, dtype=np.float64)
    assert n_rt.shape == (15, 3) and h_rt.shape == (15,)
    assert float(np.max(np.abs(h_rt - h_rt[0]))) < 1e-12
    assert abs(float(h_rt[0]) - 1.3763819204711734) < 1e-10
    return n_rt, h_rt


class IcosahedralQuasicrystal6D3D:
    """Cut-and-project 12-face regular dodecahedral quasicrystal from Z^6."""

    HOPS_6D: np.ndarray = np.vstack(
        [np.eye(6, dtype=np.int32), -np.eye(6, dtype=np.int32)]
    )
    OPP_12: np.ndarray = np.asarray(
        [(f + 6) % N_FACES_PER_CELL for f in range(N_FACES_PER_CELL)], dtype=np.int32
    )

    def __init__(
        self, R_phys: float = 8.5, shift: np.ndarray | None = None
    ) -> None:
        self.R_phys: float = float(R_phys)
        self.shift: np.ndarray = (
            np.asarray([0.013, 0.017, 0.019], dtype=np.float64)
            if shift is None
            else np.asarray(shift, dtype=np.float64).copy()
        )
        if self.shift.shape != (3,):
            raise ValueError(f"shift must have shape (3,), got {self.shift.shape}")

        self.B_par, self.B_perp, self.orth_err, self.rank4_err = (
            _build_projection_matrices()
        )
        self.DIRS_12: np.ndarray = np.vstack([self.B_par.T, -self.B_par.T])
        self.N_RT, self.h_RT = _build_rt_acceptance_window(self.B_perp)

        # BFS traversal of Z^6 accepted by W_RT and the physical radius ball
        origin = (0, 0, 0, 0, 0, 0)
        visited: dict[tuple[int, ...], int] = {origin: 0}
        sites: list[tuple[int, ...]] = [origin]
        pos3_list: list[np.ndarray] = [np.zeros(3, dtype=np.float64)]
        posp_list: list[np.ndarray] = [np.zeros(3, dtype=np.float64)]

        hop_tuples = tuple(tuple(int(x) for x in row) for row in self.HOPS_6D)
        queue: deque[int] = deque([0])

        while queue:
            idx = queue.popleft()
            s = sites[idx]
            for hop in hop_tuples:
                ns = (
                    s[0] + hop[0],
                    s[1] + hop[1],
                    s[2] + hop[2],
                    s[3] + hop[3],
                    s[4] + hop[4],
                    s[5] + hop[5],
                )
                if ns in visited:
                    continue
                v = np.asarray(ns, dtype=np.float64)
                p3 = self.B_par @ v
                if float(np.linalg.norm(p3)) > self.R_phys:
                    continue
                pp = self.B_perp @ v
                if np.all(np.abs(self.N_RT @ (pp - self.shift)) <= self.h_RT + 1e-12):
                    visited[ns] = len(sites)
                    sites.append(ns)
                    pos3_list.append(p3)
                    posp_list.append(pp)
                    queue.append(len(sites) - 1)

        n_sites = len(sites)
        self.N_sites: int = n_sites
        self.visited_map: dict[tuple[int, ...], int] = visited
        self.sites_6d: np.ndarray = np.asarray(sites, dtype=np.int32)
        self.pos_3d: np.ndarray = np.asarray(pos3_list, dtype=np.float64)
        self.pos_perp: np.ndarray = np.asarray(posp_list, dtype=np.float64)
        self.r_3d: np.ndarray = np.linalg.norm(self.pos_3d, axis=1)

        nbr = np.full((n_sites, N_FACES_PER_CELL), -1, dtype=np.int32)
        edges: list[tuple[int, int]] = []
        for i, s in enumerate(sites):
            for f, hop in enumerate(hop_tuples):
                ns = (
                    s[0] + hop[0],
                    s[1] + hop[1],
                    s[2] + hop[2],
                    s[3] + hop[3],
                    s[4] + hop[4],
                    s[5] + hop[5],
                )
                j = visited.get(ns, -1)
                if j >= 0:
                    nbr[i, f] = j
                    if i < j:
                        edges.append((i, j))

        self.nbr: np.ndarray = nbr
        self.edges: np.ndarray = np.asarray(edges, dtype=np.int32)

        # Exact frustrated bounce-back streaming bijection across all 12*N_sites directed ports
        site_grid = np.arange(n_sites, dtype=np.int32)[:, None]
        face_grid = np.arange(N_FACES_PER_CELL, dtype=np.int32)[None, :]
        self.dst_s: np.ndarray = np.where(nbr >= 0, nbr, site_grid).astype(np.int32)
        self.dst_f: np.ndarray = np.where(
            nbr >= 0, face_grid, self.OPP_12[None, :]
        ).astype(np.int32)
        n_unique = int(len(np.unique(self.dst_s * N_FACES_PER_CELL + self.dst_f)))
        self.bijection_ok: bool = n_unique == n_sites * N_FACES_PER_CELL
        assert self.bijection_ok, (
            f"Bounce-back streaming map must be bijective: {n_unique} != {n_sites * 12}"
        )

    @classmethod
    def build_patch(
        cls, R_phys: float = 8.5, shift: np.ndarray | None = None
    ) -> IcosahedralQuasicrystal6D3D:
        """Construct a cut-and-project quasicrystal patch of physical radius R_phys."""
        return cls(R_phys=R_phys, shift=shift)

    @staticmethod
    def dihedral_frustration_audit() -> dict[str, float]:
        """Return exact dihedral angle and geometric frustration wedge invariants."""
        dual_defl = 2.0 * FRUSTRATION_WEDGE_DEG / 3.0
        return {
            "theta_dodeca_deg": THETA_DODECA_DEG,
            "frustration_wedge_deg": FRUSTRATION_WEDGE_DEG,
            "dual_face_deflection_deg": dual_defl,
            "gamma_geom": GAMMA_GEOM,
        }

    def worm_segment_lengths(
        self, axis: int = 0, interior_margin: float = 1.5
    ) -> np.ndarray:
        """Measure connected 1D chain lengths along (+axis, -axis) strictly inside interior."""
        if not 0 <= axis < 6:
            raise ValueError(f"axis must be in 0..5, got {axis}")
        pos_f = axis
        neg_f = int(self.OPP_12[axis])
        int_mask = self.r_3d <= (self.R_phys - interior_margin)

        visited_chain: set[int] = set()
        lengths: list[int] = []
        for idx in np.where(int_mask)[0]:
            cur = int(idx)
            if cur in visited_chain:
                continue
            while self.nbr[cur, neg_f] >= 0:
                cur = int(self.nbr[cur, neg_f])
            chain = [cur]
            while self.nbr[cur, pos_f] >= 0:
                cur = int(self.nbr[cur, pos_f])
                chain.append(cur)
            for node in chain:
                visited_chain.add(node)
            if all(bool(int_mask[node]) for node in chain):
                lengths.append(len(chain))

        return np.asarray(lengths, dtype=np.int32)

    def phason_shift_audit(
        self,
        R_phys: float | None = None,
        delta_shift: np.ndarray | None = None,
        interior_margin: float = 1.5,
    ) -> dict[str, float | int]:
        """Quantify phason-window site flips and interior coordination invariance."""
        r_target = self.R_phys if R_phys is None else float(R_phys)
        d_shift = (
            np.asarray([0.15, 0.0, 0.0], dtype=np.float64)
            if delta_shift is None
            else np.asarray(delta_shift, dtype=np.float64)
        )
        base = (
            self
            if abs(r_target - self.R_phys) < 1e-12
            else self.build_patch(R_phys=r_target, shift=self.shift)
        )
        shifted = self.build_patch(R_phys=r_target, shift=self.shift + d_shift)

        common = len(set(base.visited_map.keys()) & set(shifted.visited_map.keys()))
        flipped_frac = 1.0 - float(common) / float(base.N_sites)

        deg_orig = np.sum(base.nbr >= 0, axis=1)
        deg_sh = np.sum(shifted.nbr >= 0, axis=1)
        int_orig = base.r_3d <= (r_target - interior_margin)
        int_sh = shifted.r_3d <= (r_target - interior_margin)

        return {
            "n_orig": int(base.N_sites),
            "n_shifted": int(shifted.N_sites),
            "n_common": int(common),
            "flipped_frac": float(flipped_frac),
            "mean_int_deg_orig": float(np.mean(deg_orig[int_orig])),
            "mean_int_deg_shifted": float(np.mean(deg_sh[int_sh])),
        }
