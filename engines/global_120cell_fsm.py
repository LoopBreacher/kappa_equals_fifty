"""Pure-integer, bit-reversible kappa = 50 finite state machine on the closed 120-cell."""

from __future__ import annotations

import time

import numpy as np

from core.constants import (
    N_ANTIPODAL_AXES,
    N_CELLS,
    N_FACES_PER_CELL,
    N_INTERNAL_PAIRS,
    N_INTERNAL_SLOTS,
)
from core.topology_120cell import Topology120Cell

VALID_RULES: tuple[str, ...] = (
    "pure_13th_vector",
    "zero_momentum_pair_trap",
    "full_kappa50_equipartition",
)


class Global120CellFSM:
    """Deterministic, strictly integer (np.int8) reversible automaton on S^3 / I*."""

    def __init__(self, topo: Topology120Cell) -> None:
        self.topo = topo
        self._dst_c: np.ndarray = topo.dst_c.astype(np.intp, copy=True)
        self._dst_f: np.ndarray = topo.dst_f.astype(np.intp, copy=True)
        self._opp_face: np.ndarray = topo.opp_face.astype(np.intp, copy=True)
        self._pairs: np.ndarray = topo.pairs.astype(np.intp, copy=True)
        self._c_idx: np.ndarray = np.arange(N_CELLS, dtype=np.intp)
        self._shell_masks: tuple[np.ndarray, ...] = tuple(
            topo.shell_dist == s for s in range(6)
        )

    def stream_forward(self, dir_state: np.ndarray) -> np.ndarray:
        """Advect all 1,440 directional face channels one geodesic step along dst_c, dst_f."""
        nxt = np.empty_like(dir_state)
        nxt[self._dst_c, self._dst_f] = dir_state
        return nxt

    def flip_velocities(self, dir_state: np.ndarray) -> np.ndarray:
        """Invert directional velocities locally via antipodal face involution opp_face."""
        rev = np.empty_like(dir_state)
        rev[self._c_idx[:, None], self._opp_face] = dir_state
        return rev

    def _swap_full_empty_pairs(
        self,
        arr_a: np.ndarray,
        a0: np.ndarray | int,
        a1: np.ndarray | int,
        arr_b: np.ndarray,
        b0: np.ndarray | int,
        b1: np.ndarray | int,
    ) -> int:
        """Swap disjoint antipodal/internal bit pairs when one is (1,1) and the other is (0,0)."""
        c_idx = self._c_idx
        va0 = arr_a[c_idx, a0]
        va1 = arr_a[c_idx, a1]
        vb0 = arr_b[c_idx, b0]
        vb1 = arr_b[c_idx, b1]

        mask = ((va0 == 1) & (va1 == 1) & (vb0 == 0) & (vb1 == 0)) | (
            (va0 == 0) & (va1 == 0) & (vb0 == 1) & (vb1 == 1)
        )
        swaps = int(np.count_nonzero(mask))
        if swaps == 0:
            return 0

        cm = c_idx[mask]
        ia0 = a0[mask] if isinstance(a0, np.ndarray) else a0
        ia1 = a1[mask] if isinstance(a1, np.ndarray) else a1
        ib0 = b0[mask] if isinstance(b0, np.ndarray) else b0
        ib1 = b1[mask] if isinstance(b1, np.ndarray) else b1

        new_a0 = vb0[mask]
        new_a1 = vb1[mask]
        new_b0 = va0[mask]
        new_b1 = va1[mask]

        arr_a[cm, ia0] = new_a0
        arr_a[cm, ia1] = new_a1
        arr_b[cm, ib0] = new_b0
        arr_b[cm, ib1] = new_b1
        return swaps

    def _collide_face_to_face(self, d: np.ndarray, t: int) -> int:
        """Rule 1 collision: self-inverse swaps between alternating antipodal axis doublets."""
        doublets = ((0, 1), (2, 3), (4, 5)) if (t & 1) == 0 else ((1, 2), (3, 4), (5, 0))
        swaps = 0
        for a, b in doublets:
            swaps += self._swap_full_empty_pairs(
                d,
                self._pairs[:, a, 0],
                self._pairs[:, a, 1],
                d,
                self._pairs[:, b, 0],
                self._pairs[:, b, 1],
            )
        return swaps

    def _collide_pair_trap(self, d: np.ndarray, r: np.ndarray, t: int) -> int:
        """Rule 2 substep B: self-inverse 2-packet swap between directional axes and internal pairs."""
        swaps = 0
        for a in range(N_ANTIPODAL_AXES):
            k = (a + N_ANTIPODAL_AXES * t) % N_INTERNAL_PAIRS
            swaps += self._swap_full_empty_pairs(
                d,
                self._pairs[:, a, 0],
                self._pairs[:, a, 1],
                r,
                2 * k,
                2 * k + 1,
            )
        return swaps

    def _collide_full_equipartition(
        self,
        d: np.ndarray,
        r: np.ndarray,
        t: int,
        reversed_frame: bool = False,
    ) -> int:
        """Rule 3 collision: reversible 1-to-1 swap across all 12 directional and 38 internal slots."""
        f = t % N_FACES_PER_CELL
        k = (7 * t) % N_INTERNAL_SLOTS
        if reversed_frame:
            ff = self._opp_face[:, f]
            old_d = d[self._c_idx, ff].copy()
            old_r = r[:, k]
            swaps = int(np.count_nonzero(old_d != old_r))
            d[self._c_idx, ff] = old_r
            r[:, k] = old_d
            return swaps

        old_d = d[:, f].copy()
        old_r = r[:, k]
        swaps = int(np.count_nonzero(old_d != old_r))
        d[:, f] = old_r
        r[:, k] = old_d
        return swaps

    def step_forward(
        self,
        dir_state: np.ndarray,
        int_state: np.ndarray,
        t: int,
        rule: str,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Advance one discrete tick forward (collide -> stream) using pure np.int8 operations."""
        d = dir_state.copy()
        r = int_state.copy()

        if rule == "pure_13th_vector":
            swaps = self._collide_face_to_face(d, t)
        elif rule == "zero_momentum_pair_trap":
            swaps = self._collide_face_to_face(d, t)
            swaps += self._collide_pair_trap(d, r, t)
        elif rule == "full_kappa50_equipartition":
            swaps = self._collide_full_equipartition(d, r, t, reversed_frame=False)
        else:
            raise ValueError(f"Unknown rule {rule!r}; expected one of {VALID_RULES}")

        d = self.stream_forward(d)
        return d, r, swaps

    def step_backward_reversed(
        self,
        dir_rev: np.ndarray,
        int_rev: np.ndarray,
        t: int,
        rule: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance one tick backward in the velocity-flipped frame (stream -> inverse collide)."""
        d_rev = self.stream_forward(dir_rev)
        r_rev = int_rev.copy()

        if rule == "pure_13th_vector":
            self._collide_face_to_face(d_rev, t)
        elif rule == "zero_momentum_pair_trap":
            self._collide_pair_trap(d_rev, r_rev, t)
            self._collide_face_to_face(d_rev, t)
        elif rule == "full_kappa50_equipartition":
            self._collide_full_equipartition(d_rev, r_rev, t, reversed_frame=True)
        else:
            raise ValueError(f"Unknown rule {rule!r}; expected one of {VALID_RULES}")

        return d_rev, r_rev

    @staticmethod
    def _validate_state(dir0: np.ndarray, int0: np.ndarray, rule: str) -> None:
        if rule not in VALID_RULES:
            raise ValueError(f"Unknown rule {rule!r}; expected one of {VALID_RULES}")
        if dir0.shape != (N_CELLS, N_FACES_PER_CELL):
            raise ValueError(f"dir0 must have shape (120, 12), got {dir0.shape}")
        if int0.shape != (N_CELLS, N_INTERNAL_SLOTS):
            raise ValueError(f"int0 must have shape (120, 38), got {int0.shape}")
        if dir0.dtype != np.int8 or int0.dtype != np.int8:
            raise TypeError(
                f"States must have dtype np.int8, got dir0={dir0.dtype}, int0={int0.dtype}"
            )
        if not np.all((dir0 == 0) | (dir0 == 1)) or not np.all((int0 == 0) | (int0 == 1)):
            raise ValueError("All state slots must be strictly binary in {0, 1}")

    def run_simulation(
        self,
        dir0: np.ndarray,
        int0: np.ndarray,
        n_ticks: int,
        rule: str,
    ) -> dict[str, object]:
        """Run forward evolution for n_ticks, then exact time-reversal back to t = 0."""
        self._validate_state(dir0, int0, rule)
        if n_ticks <= 0:
            raise ValueError(f"n_ticks must be positive, got {n_ticks}")

        d = dir0.copy()
        r = int0.copy()
        n_packets = int(d.sum(dtype=np.int32) + r.sum(dtype=np.int32))

        ticks = np.arange(n_ticks, dtype=np.int32)
        shell_occ = np.zeros((n_ticks, 6), dtype=np.float64)
        f_dir = np.zeros(n_ticks, dtype=np.float64)
        shell_var = np.zeros(n_ticks, dtype=np.float64)
        s_spatial = np.zeros(n_ticks, dtype=np.float64)
        cum_swaps = np.zeros(n_ticks, dtype=np.int64)

        total_swaps = 0
        max_cons_err = 0

        t_start = time.perf_counter()
        for t in range(n_ticks):
            cell_occ = d.sum(axis=1, dtype=np.int32) + r.sum(axis=1, dtype=np.int32)
            for s, mask_s in enumerate(self._shell_masks):
                shell_occ[t, s] = float(cell_occ[mask_s].mean())

            shell_var[t] = float(np.var(shell_occ[t]))
            if n_packets > 0:
                f_dir[t] = float(d.sum(dtype=np.int32)) / float(n_packets)
                probs = cell_occ[cell_occ > 0] / float(n_packets)
                s_spatial[t] = float(-np.sum(probs * np.log(probs)))

            d, r, swaps = self.step_forward(d, r, t, rule)
            total_swaps += swaps
            cum_swaps[t] = total_swaps

            tick_packets = int(d.sum(dtype=np.int32) + r.sum(dtype=np.int32))
            max_cons_err = max(max_cons_err, abs(tick_packets - n_packets))

        # Automated exact time-reversal verification
        d_rev = self.flip_velocities(d)
        r_rev = r.copy()
        for t in range(n_ticks - 1, -1, -1):
            d_rev, r_rev = self.step_backward_reversed(d_rev, r_rev, t, rule)
        d_back = self.flip_velocities(d_rev)
        r_back = r_rev
        runtime_s = float(time.perf_counter() - t_start)

        bit_errors_dir = int(np.count_nonzero(d_back != dir0))
        bit_errors_int = int(np.count_nonzero(r_back != int0))
        bit_errors_total = bit_errors_dir + bit_errors_int

        return {
            "rule": rule,
            "n_ticks": int(n_ticks),
            "N_packets": n_packets,
            "total_swaps": int(total_swaps),
            "runtime_s": runtime_s,
            "ticks": ticks,
            "shell_occ": shell_occ,
            "f_dir": f_dir,
            "shell_var": shell_var,
            "S_spatial": s_spatial,
            "cum_swaps": cum_swaps,
            "bit_errors_dir": bit_errors_dir,
            "bit_errors_int": bit_errors_int,
            "bit_errors_total": bit_errors_total,
            "packet_conservation_error": int(max_cons_err),
            "final_dir": d,
            "final_int": r,
        }
