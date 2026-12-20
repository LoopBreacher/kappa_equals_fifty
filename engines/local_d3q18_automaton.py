"""Local 3D FCHC D3Q18 + 32-slot (kappa = 50) bit-reversible gas and Zero-FFT port solver."""

from __future__ import annotations

import time

import numpy as np

from core.constants import (
    BURKERT_PC_OVER_PCAP,
    N_D3Q18_ANTIPODAL_AXES,
    N_D3Q18_INTERNAL_SLOTS,
    N_D3Q18_PORTS,
)
from core.local_stencils import get_stencil

VALID_LOCAL_GAS_RULES: tuple[str, ...] = (
    "fchc_elastic_only",
    "local_kappa50_equipartition",
)


class LocalKappa50LatticeGas:
    """Pure-integer (np.int8), bit-reversible 3D D3Q18 + 32-slot (kappa = 50) lattice gas."""

    _DOUBLETS: tuple[tuple[tuple[int, int], ...], ...] = (
        ((0, 3), (1, 5), (2, 7)),
        ((0, 4), (1, 6), (2, 8)),
        ((3, 5), (4, 7), (6, 8)),
    )

    def __init__(self, grid_n: int = 16) -> None:
        if grid_n < 4:
            raise ValueError(f"grid_n must be >= 4, got {grid_n}")
        self.grid_n: int = int(grid_n)

        dirs, _, _, _, _ = get_stencil("fchc_d3q18")
        self._dirs: np.ndarray = dirs.astype(np.int32, copy=True)
        self._shifts: tuple[tuple[int, int, int], ...] = tuple(
            (int(v[0]), int(v[1]), int(v[2])) for v in self._dirs
        )
        self._opp: np.ndarray = np.asarray(
            [2 * i + 1 if k == 0 else 2 * i for i in range(N_D3Q18_ANTIPODAL_AXES) for k in (0, 1)],
            dtype=np.intp,
        )
        self._pairs: np.ndarray = np.asarray(
            [[2 * i, 2 * i + 1] for i in range(N_D3Q18_ANTIPODAL_AXES)], dtype=np.intp
        )
        assert np.all(self._dirs[self._opp] == -self._dirs)

        # Periodic radial shells around the box center for spatial thermalization diagnostics
        coords = np.arange(self.grid_n, dtype=np.float64)
        gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
        center = (self.grid_n - 1) / 2.0
        half = self.grid_n / 2.0
        dx = ((gx - center + half) % self.grid_n) - half
        dy = ((gy - center + half) % self.grid_n) - half
        dz = ((gz - center + half) % self.grid_n) - half
        radius = np.sqrt(dx * dx + dy * dy + dz * dz)
        shell_idx = np.clip(np.floor(radius).astype(np.int32), 0, 7)
        self._shell_masks: tuple[np.ndarray, ...] = tuple(shell_idx == s for s in range(8))

    def stream_forward(self, dir_state: np.ndarray) -> np.ndarray:
        """Bijectively advect all 18 directional channels one lattice vector +d_a."""
        nxt = np.empty_like(dir_state)
        for a, sh in enumerate(self._shifts):
            nxt[..., a] = np.roll(dir_state[..., a], shift=sh, axis=(0, 1, 2))
        return nxt

    def flip_velocities(self, dir_state: np.ndarray) -> np.ndarray:
        """Locally reverse all 18 velocity channels via antipodal involution d_a -> -d_a."""
        return dir_state[..., self._opp].copy()

    def _collide_elastic(self, d: np.ndarray, t: int) -> int:
        """Self-inverse 3D zero-momentum pair swaps across rotating FCHC axis doublets."""
        swaps = 0
        for p, q in self._DOUBLETS[t % 3]:
            p0, p1 = int(self._pairs[p, 0]), int(self._pairs[p, 1])
            q0, q1 = int(self._pairs[q, 0]), int(self._pairs[q, 1])
            vp0, vp1 = d[..., p0], d[..., p1]
            vq0, vq1 = d[..., q0], d[..., q1]

            mask = ((vp0 == 1) & (vp1 == 1) & (vq0 == 0) & (vq1 == 0)) | (
                (vp0 == 0) & (vp1 == 0) & (vq0 == 1) & (vq1 == 1)
            )
            count = int(np.count_nonzero(mask))
            if count == 0:
                continue
            swaps += count

            new_p0 = vq0[mask]
            new_p1 = vq1[mask]
            new_q0 = vp0[mask]
            new_q1 = vp1[mask]
            d[..., p0][mask] = new_p0
            d[..., p1][mask] = new_p1
            d[..., q0][mask] = new_q0
            d[..., q1][mask] = new_q1
        return swaps

    def _collide_channel_internal_swap(
        self, d: np.ndarray, r: np.ndarray, t: int, reversed_frame: bool = False
    ) -> int:
        """Reversible 1-to-1 swap between directional port f = t%18 and internal slot (7t)%32."""
        f = t % N_D3Q18_PORTS
        k = (7 * t) % N_D3Q18_INTERNAL_SLOTS
        ff = int(self._opp[f]) if reversed_frame else f
        old_d = d[..., ff].copy()
        old_r = r[..., k]
        swaps = int(np.count_nonzero(old_d != old_r))
        d[..., ff] = old_r
        r[..., k] = old_d
        return swaps

    def step_forward(
        self,
        dir_state: np.ndarray,
        int_state: np.ndarray,
        t: int,
        rule: str,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Advance one discrete tick forward (collide -> stream) using pure np.int8 state."""
        d = dir_state.copy()
        r = int_state.copy()

        if rule == "fchc_elastic_only":
            swaps = self._collide_elastic(d, t)
        elif rule == "local_kappa50_equipartition":
            swaps = self._collide_elastic(d, t)
            swaps += self._collide_channel_internal_swap(d, r, t, reversed_frame=False)
        else:
            raise ValueError(f"Unknown rule {rule!r}; expected one of {VALID_LOCAL_GAS_RULES}")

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

        if rule == "fchc_elastic_only":
            self._collide_elastic(d_rev, t)
        elif rule == "local_kappa50_equipartition":
            self._collide_channel_internal_swap(d_rev, r_rev, t, reversed_frame=True)
            self._collide_elastic(d_rev, t)
        else:
            raise ValueError(f"Unknown rule {rule!r}; expected one of {VALID_LOCAL_GAS_RULES}")

        return d_rev, r_rev

    def _validate_state(self, dir0: np.ndarray, int0: np.ndarray, rule: str) -> None:
        n = self.grid_n
        if rule not in VALID_LOCAL_GAS_RULES:
            raise ValueError(f"Unknown rule {rule!r}; expected one of {VALID_LOCAL_GAS_RULES}")
        if dir0.shape != (n, n, n, N_D3Q18_PORTS):
            raise ValueError(f"dir0 must have shape {(n, n, n, N_D3Q18_PORTS)}, got {dir0.shape}")
        if int0.shape != (n, n, n, N_D3Q18_INTERNAL_SLOTS):
            raise ValueError(
                f"int0 must have shape {(n, n, n, N_D3Q18_INTERNAL_SLOTS)}, got {int0.shape}"
            )
        if dir0.dtype != np.int8 or int0.dtype != np.int8:
            raise TypeError(
                f"States must have dtype np.int8, got dir0={dir0.dtype}, int0={int0.dtype}"
            )
        if not np.all((dir0 == 0) | (dir0 == 1)) or not np.all((int0 == 0) | (int0 == 1)):
            raise ValueError("All state bits must be strictly binary in {0, 1}")

    def run_simulation(
        self,
        dir0: np.ndarray,
        int0: np.ndarray,
        n_ticks: int,
        rule: str,
    ) -> dict[str, object]:
        """Run n_ticks forward, verify exact momentum/packet invariants, then reverse to t = 0."""
        self._validate_state(dir0, int0, rule)
        if n_ticks <= 0:
            raise ValueError(f"n_ticks must be positive, got {n_ticks}")

        d = dir0.copy()
        r = int0.copy()
        n_packets = int(d.sum(dtype=np.int32) + r.sum(dtype=np.int32))
        p0 = np.einsum("xyza,ai->i", d.astype(np.int64), self._dirs.astype(np.int64))

        ticks = np.arange(n_ticks, dtype=np.int32)
        f_dir = np.zeros(n_ticks, dtype=np.float64)
        shell_var = np.zeros(n_ticks, dtype=np.float64)
        s_spatial = np.zeros(n_ticks, dtype=np.float64)
        cum_swaps = np.zeros(n_ticks, dtype=np.int64)

        total_swaps = 0
        max_cons_err = 0
        max_mom_err = 0

        t_start = time.perf_counter()
        for t in range(n_ticks):
            cell_occ = d.sum(axis=-1, dtype=np.int32) + r.sum(axis=-1, dtype=np.int32)
            shell_means = np.asarray(
                [float(cell_occ[m].mean()) for m in self._shell_masks], dtype=np.float64
            )
            shell_var[t] = float(np.var(shell_means))
            if n_packets > 0:
                f_dir[t] = float(d.sum(dtype=np.int32)) / float(n_packets)
                occ_pos = cell_occ[cell_occ > 0]
                probs = occ_pos / float(n_packets)
                s_spatial[t] = float(-np.sum(probs * np.log(probs)))

            d, r, swaps = self.step_forward(d, r, t, rule)
            total_swaps += swaps
            cum_swaps[t] = total_swaps

            tick_packets = int(d.sum(dtype=np.int32) + r.sum(dtype=np.int32))
            max_cons_err = max(max_cons_err, abs(tick_packets - n_packets))
            p_now = np.einsum("xyza,ai->i", d.astype(np.int64), self._dirs.astype(np.int64))
            max_mom_err = max(max_mom_err, int(np.max(np.abs(p_now - p0))))

        # Automated exact time reversal back to t = 0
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
            "total_slots": int(self.grid_n ** 3 * (N_D3Q18_PORTS + N_D3Q18_INTERNAL_SLOTS)),
            "N_packets": n_packets,
            "total_swaps": int(total_swaps),
            "runtime_s": runtime_s,
            "ticks": ticks,
            "f_dir": f_dir,
            "shell_var": shell_var,
            "S_spatial": s_spatial,
            "cum_swaps": cum_swaps,
            "bit_errors_dir": bit_errors_dir,
            "bit_errors_int": bit_errors_int,
            "bit_errors_total": bit_errors_total,
            "packet_conservation_error": int(max_cons_err),
            "P0": p0.tolist(),
            "max_momentum_err": int(max_mom_err),
            "final_dir": d,
            "final_int": r,
        }


class ZeroFFTLocalPortSolver:
    """Zero-FFT neighbor-only local stencil solver with exact Born-Infeld port saturation."""

    def __init__(self, box_l: float, grid_n: int, stencil_kind: str = "fchc_d3q18") -> None:
        self.box_l: float = float(box_l)
        self.grid_n: int = int(grid_n)
        self.stencil_kind: str = stencil_kind
        self.dx: float = self.box_l / float(self.grid_n)
        self.dV: float = self.dx ** 3

        dirs, weights, c_l, w_tot, _ = get_stencil(stencil_kind)
        self.dirs: np.ndarray = dirs
        self.weights: np.ndarray = weights
        self.c_L: float = c_l
        self.W_tot: float = w_tot
        self._shifts: tuple[tuple[int, int, int], ...] = tuple(
            (-int(ox), -int(oy), -int(oz)) for ox, oy, oz in self.dirs
        )
        self._is_fchc: bool = stencil_kind == "fchc_d3q18"

    @staticmethod
    def _fchc_axis_diff(p: np.ndarray, n: int, axis: int) -> np.ndarray:
        """Compute axial+diagonal weighted central difference along one axis from a 1-cell wrap pad."""
        s = slice(1, n + 1)
        m = slice(0, n)
        u = slice(2, n + 2)
        if axis == 0:
            out = p[u, s, s] - p[m, s, s]
            out *= 2.0
            out += p[u, u, s]
            out += p[u, m, s]
            out += p[u, s, u]
            out += p[u, s, m]
            out -= p[m, u, s]
            out -= p[m, m, s]
            out -= p[m, s, u]
            out -= p[m, s, m]
            return out
        if axis == 1:
            out = p[s, u, s] - p[s, m, s]
            out *= 2.0
            out += p[u, u, s]
            out += p[m, u, s]
            out += p[s, u, u]
            out += p[s, u, m]
            out -= p[u, m, s]
            out -= p[m, m, s]
            out -= p[s, m, u]
            out -= p[s, m, m]
            return out
        out = p[s, s, u] - p[s, s, m]
        out *= 2.0
        out += p[u, s, u]
        out += p[m, s, u]
        out += p[s, u, u]
        out += p[s, m, u]
        out -= p[u, s, m]
        out -= p[m, s, m]
        out -= p[s, u, m]
        out -= p[s, m, m]
        return out

    def stencil_laplacian(self, arr: np.ndarray) -> np.ndarray:
        """Compute local discrete stencil Laplacian sum_a w_a (arr(x+d_a) - arr(x))."""
        if self._is_fchc:
            n = arr.shape[0]
            p = np.pad(arr, 1, mode="wrap")
            s = slice(1, n + 1)
            m = slice(0, n)
            u = slice(2, n + 2)
            out = p[u, s, s].copy()
            out += p[m, s, s]
            out += p[s, u, s]
            out += p[s, m, s]
            out += p[s, s, u]
            out += p[s, s, m]
            out *= 2.0
            out += p[u, u, s]
            out += p[u, m, s]
            out += p[m, u, s]
            out += p[m, m, s]
            out += p[u, s, u]
            out += p[u, s, m]
            out += p[m, s, u]
            out += p[m, s, m]
            out += p[s, u, u]
            out += p[s, u, m]
            out += p[s, m, u]
            out += p[s, m, m]
            out -= 24.0 * arr
            return out

        out = -self.W_tot * arr
        for sh, w in zip(self._shifts, self.weights):
            out += w * np.roll(arr, sh, axis=(0, 1, 2))
        return out

    def stencil_neg_grad(self, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute local negative gradient -nabla_h phi via neighbor shifts."""
        inv = -1.0 / (self.c_L * self.dx)
        if self._is_fchc:
            n = phi.shape[0]
            p = np.pad(phi, 1, mode="wrap")
            gx = self._fchc_axis_diff(p, n, 0)
            gx *= inv
            gy = self._fchc_axis_diff(p, n, 1)
            gy *= inv
            gz = self._fchc_axis_diff(p, n, 2)
            gz *= inv
            return gx, gy, gz

        gx = np.zeros_like(phi)
        gy = np.zeros_like(phi)
        gz = np.zeros_like(phi)
        for (ox, oy, oz), sh, w in zip(self.dirs, self._shifts, self.weights):
            shifted = np.roll(phi, sh, axis=(0, 1, 2))
            if ox != 0:
                gx += (w * float(ox) * inv) * shifted
            if oy != 0:
                gy += (w * float(oy) * inv) * shifted
            if oz != 0:
                gz += (w * float(oz) * inv) * shifted
        return gx, gy, gz

    def stencil_div(
        self, fx: np.ndarray, fy: np.ndarray, fz: np.ndarray
    ) -> np.ndarray:
        """Compute skew-adjoint discrete divergence nabla_h . F via neighbor shifts."""
        inv = 1.0 / (self.c_L * self.dx)
        if self._is_fchc:
            n = fx.shape[0]
            out = self._fchc_axis_diff(np.pad(fx, 1, mode="wrap"), n, 0)
            out += self._fchc_axis_diff(np.pad(fy, 1, mode="wrap"), n, 1)
            out += self._fchc_axis_diff(np.pad(fz, 1, mode="wrap"), n, 2)
            out *= inv
            return out

        div = np.zeros_like(fx)
        for (ox, oy, oz), sh, w in zip(self.dirs, self._shifts, self.weights):
            if ox != 0:
                div += (w * float(ox) * inv) * np.roll(fx, sh, axis=(0, 1, 2))
            if oy != 0:
                div += (w * float(oy) * inv) * np.roll(fy, sh, axis=(0, 1, 2))
            if oz != 0:
                div += (w * float(oz) * inv) * np.roll(fz, sh, axis=(0, 1, 2))
        return div

    @staticmethod
    def prolong_1d(arr: np.ndarray, axis: int) -> np.ndarray:
        """Cell-centered linear prolongation along one periodic axis (0.75/0.25 weights)."""
        pad_w = [(0, 0)] * 3
        pad_w[axis] = (1, 1)
        p = np.pad(arr, pad_w, mode="wrap")
        m = arr.shape[axis]

        sl_m = [slice(None)] * 3
        sl_m[axis] = slice(0, m)
        sl_c = [slice(None)] * 3
        sl_c[axis] = slice(1, m + 1)
        sl_u = [slice(None)] * 3
        sl_u[axis] = slice(2, m + 2)

        out_shape = list(arr.shape)
        out_shape[axis] = 2 * m
        out = np.empty(out_shape, dtype=arr.dtype)

        sl_e = [slice(None)] * 3
        sl_e[axis] = slice(0, 2 * m, 2)
        sl_o = [slice(None)] * 3
        sl_o[axis] = slice(1, 2 * m, 2)

        pc = 0.75 * p[tuple(sl_c)]
        out[tuple(sl_e)] = pc + 0.25 * p[tuple(sl_m)]
        out[tuple(sl_o)] = pc + 0.25 * p[tuple(sl_u)]
        return out

    @staticmethod
    def restrict_1d(arr: np.ndarray, axis: int) -> np.ndarray:
        """Exact adjoint cell-centered restriction (0.5 * P_1D^T) along one periodic axis."""
        pad_w = [(0, 0)] * 3
        pad_w[axis] = (1, 1)
        p = np.pad(arr, pad_w, mode="wrap")
        n = arr.shape[axis]

        sl0 = [slice(None)] * 3
        sl0[axis] = slice(0, n, 2)
        sl1 = [slice(None)] * 3
        sl1[axis] = slice(1, n + 1, 2)
        sl2 = [slice(None)] * 3
        sl2[axis] = slice(2, n + 2, 2)
        sl3 = [slice(None)] * 3
        sl3[axis] = slice(3, n + 3, 2)

        return 0.125 * (p[tuple(sl0)] + p[tuple(sl3)]) + 0.375 * (
            p[tuple(sl1)] + p[tuple(sl2)]
        )

    @classmethod
    def prolong_tri(cls, arr: np.ndarray) -> np.ndarray:
        """3D cell-centered trilinear prolongation across axes (0, 1, 2)."""
        return cls.prolong_1d(cls.prolong_1d(cls.prolong_1d(arr, 0), 1), 2)

    @classmethod
    def restrict_tri(cls, arr: np.ndarray) -> np.ndarray:
        """Exact adjoint 3D cell-centered trilinear restriction across axes (2, 1, 0)."""
        return cls.restrict_1d(cls.restrict_1d(cls.restrict_1d(arr, 2), 1), 0)

    def v_cycle_spd(self, rhs: np.ndarray, min_n: int = 3) -> np.ndarray:
        """Symmetric positive definite local multigrid V-cycle solving L_h(e) = rhs."""
        n = rhs.shape[0]
        if n <= min_n or (n % 2 != 0):
            e = np.zeros_like(rhs)
            step = 0.75 / self.W_tot
            for _ in range(20):
                e += step * (self.stencil_laplacian(e) - rhs)
                e -= e.mean()
            return e

        e = (-0.80 / self.W_tot) * rhs
        res_f = rhs - self.stencil_laplacian(e)
        rhs_c = 4.0 * self.restrict_tri(res_f)
        rhs_c -= rhs_c.mean()
        e += self.prolong_tri(self.v_cycle_spd(rhs_c, min_n=min_n))
        e += (0.80 / self.W_tot) * (self.stencil_laplacian(e) - rhs)
        e -= e.mean()
        return e

    def solve_local_mg_pcg(
        self,
        rhs: np.ndarray,
        phi_guess: np.ndarray,
        tol: float = 1e-9,
        max_iter: int = 15,
    ) -> tuple[np.ndarray, float, int]:
        """Solve SPD (-L_h)(phi) = -rhs_zm strictly via local Zero-FFT MG-PCG."""
        b = -(rhs - rhs.mean())
        bnorm = float(np.sqrt(np.vdot(b, b)))
        phi = phi_guess - phi_guess.mean()
        if bnorm < 1e-30:
            return phi, 0.0, 0

        r = b + self.stencil_laplacian(phi)
        rel_res = float(np.sqrt(np.vdot(r, r))) / bnorm
        if rel_res <= tol:
            return phi, rel_res, 0

        z = self.v_cycle_spd(-r)
        p = z.copy()
        rz = float(np.vdot(r, z))
        iters = 0

        for it in range(1, max_iter + 1):
            iters = it
            ap = -self.stencil_laplacian(p)
            p_ap = float(np.vdot(p, ap))
            if p_ap <= 1e-30:
                break
            alpha_cg = rz / p_ap
            phi += alpha_cg * p
            r -= alpha_cg * ap
            rel_res = float(np.sqrt(np.vdot(r, r))) / bnorm
            if rel_res <= tol:
                break
            z = self.v_cycle_spd(-r)
            rz_new = float(np.vdot(r, z))
            p *= rz_new / max(rz, 1e-30)
            p += z
            rz = rz_new

        phi -= phi.mean()
        return phi, rel_res, iters

    def verify_operator_identities(self, test_n: int = 24) -> dict[str, float]:
        """Verify skew-adjointness of grad/div, adjointness of P_tri/R_tri, and SPD V-cycle."""
        rng = np.random.default_rng(50)
        a_field = rng.standard_normal((test_n, test_n, test_n))
        fx, fy, fz = rng.standard_normal((3, test_n, test_n, test_n))

        lhs_sd = float(np.vdot(a_field, self.stencil_div(fx, fy, fz)))
        gx, gy, gz = self.stencil_neg_grad(a_field)
        rhs_sd = float(np.vdot(gx, fx) + np.vdot(gy, fy) + np.vdot(gz, fz))
        skew_err = abs(lhs_sd - rhs_sd) / max(abs(lhs_sd), 1e-30)
        assert skew_err < 1e-13, f"Skew-adjointness violated: {skew_err}"

        half_n = test_n // 2
        e_c = rng.standard_normal((half_n, half_n, half_n))
        r_f = rng.standard_normal((test_n, test_n, test_n))
        lhs_pr = float(np.vdot(self.prolong_tri(e_c), r_f))
        rhs_pr = 8.0 * float(np.vdot(e_c, self.restrict_tri(r_f)))
        pr_err = abs(lhs_pr - rhs_pr) / max(abs(lhs_pr), 1e-30)
        assert pr_err < 1e-14, f"Trilinear prolongation/restriction adjointness violated: {pr_err}"

        u1 = rng.standard_normal((test_n, test_n, test_n))
        u1 -= u1.mean()
        u2 = rng.standard_normal((test_n, test_n, test_n))
        u2 -= u2.mean()
        v1 = self.v_cycle_spd(-u1)
        v2 = self.v_cycle_spd(-u2)
        s12 = float(np.vdot(u1, v2))
        s21 = float(np.vdot(u2, v1))
        pos_val = float(np.vdot(u1, v1))
        sym_err = abs(s12 - s21) / max(abs(s12), 1e-30)
        assert sym_err < 1e-14, f"V-cycle SPD symmetry violated: {sym_err}"
        assert pos_val > 0.0, f"V-cycle failed positive definiteness: {pos_val}"

        return {
            "skew_adjoint_rel_err": skew_err,
            "prolong_restrict_rel_err": pr_err,
            "v_cycle_spd_sym_rel_err": sym_err,
            "v_cycle_spd_pos_val": pos_val,
        }

    def local_solve_rhs(
        self,
        rhs: np.ndarray,
        phi_guess: np.ndarray,
        n_sweeps: int,
        omega_mom: float = 0.85,
        dirichlet_mask: np.ndarray | None = None,
        dirichlet_values: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """Solve L_h(phi) = rhs purely via neighbor-only heavy-ball message passing."""
        phi = phi_guess.copy()
        vel = np.zeros_like(phi)
        inv_w = 1.0 / self.W_tot

        for _ in range(n_sweeps):
            res = self.stencil_laplacian(phi) - rhs
            if dirichlet_mask is not None:
                res[dirichlet_mask] = 0.0
            vel = omega_mom * vel + inv_w * res
            phi += vel
            if dirichlet_mask is not None and dirichlet_values is not None:
                phi[dirichlet_mask] = dirichlet_values[dirichlet_mask]
            else:
                phi -= phi.mean()

        final_res = self.stencil_laplacian(phi) - rhs
        if dirichlet_mask is not None:
            interior = ~dirichlet_mask
            rhs_norm = float(np.linalg.norm(rhs[interior]))
            res_norm = float(np.linalg.norm(final_res[interior]))
        else:
            rhs_norm = float(np.linalg.norm(rhs))
            res_norm = float(np.linalg.norm(final_res))
        rel_res = res_norm / max(rhs_norm, 1e-30)
        return phi, rel_res

    def _cic_indices_and_weights(
        self, pos: np.ndarray
    ) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
        n = self.grid_n
        u = (pos / self.dx) % n
        i0 = np.floor(u).astype(np.int32)
        frac = u - i0
        i1 = (i0 + 1) % n
        return (
            (i0[:, 0], i1[:, 0], i0[:, 1], i1[:, 1], i0[:, 2], i1[:, 2]),
            (
                1.0 - frac[:, 0],
                frac[:, 0],
                1.0 - frac[:, 1],
                frac[:, 1],
                1.0 - frac[:, 2],
                frac[:, 2],
            ),
        )

    def deposit_cic(self, pos: np.ndarray, m_part: float) -> np.ndarray:
        """Deposit particle masses onto the 3D grid via Cloud-In-Cell interpolation."""
        n = self.grid_n
        (ix0, ix1, iy0, iy1, iz0, iz1), (wx0, wx1, wy0, wy1, wz0, wz1) = (
            self._cic_indices_and_weights(pos)
        )
        flat = np.zeros(n * n * n, dtype=np.float64)
        for ix, wx in ((ix0, wx0), (ix1, wx1)):
            for iy, wy in ((iy0, wy0), (iy1, wy1)):
                wxy = wx * wy
                base = (ix * n + iy) * n
                for iz, wz in ((iz0, wz0), (iz1, wz1)):
                    flat += np.bincount(base + iz, weights=wxy * wz, minlength=n * n * n)
        return (flat.reshape(n, n, n) * m_part) / self.dV

    def interpolate_cic(
        self, pos: np.ndarray, gx: np.ndarray, gy: np.ndarray, gz: np.ndarray
    ) -> np.ndarray:
        """Interpolate vector field components back to particle coordinates via CIC."""
        (ix0, ix1, iy0, iy1, iz0, iz1), (wx0, wx1, wy0, wy1, wz0, wz1) = (
            self._cic_indices_and_weights(pos)
        )
        acc = np.zeros_like(pos)
        for ix, wx in ((ix0, wx0), (ix1, wx1)):
            for iy, wy in ((iy0, wy0), (iy1, wy1)):
                wxy = wx * wy
                for iz, wz in ((iz0, wz0), (iz1, wz1)):
                    w = wxy * wz
                    acc[:, 0] += w * gx[ix, iy, iz]
                    acc[:, 1] += w * gy[ix, iy, iz]
                    acc[:, 2] += w * gz[ix, iy, iz]
        return acc

    def solve_field(
        self,
        pos: np.ndarray,
        m_part: float,
        phi_N_prev: np.ndarray,
        phi_T_prev: np.ndarray,
        alpha: float = BURKERT_PC_OVER_PCAP,
        mg_tol: float = 1e-9,
        max_iter: int = 15,
    ) -> dict[str, object]:
        """Evaluate Zero-FFT local Poisson + port-saturated Born-Infeld accelerations via MG-PCG."""
        rho = self.deposit_cic(pos, m_part)
        rhs_n = 0.5 * self.c_L * (self.dx ** 2) * (4.0 * np.pi * rho)
        rhs_n -= rhs_n.mean()

        phi_n, res_n, iters_n = self.solve_local_mg_pcg(
            rhs_n, phi_N_prev, tol=mg_tol, max_iter=max_iter
        )
        gx, gy, gz = self.stencil_neg_grad(phi_n)
        g2 = gx * gx + gy * gy + gz * gz
        gmag = np.sqrt(g2)
        u_g = g2 / (8.0 * np.pi)
        over = gmag > 1.0
        n_over = int(np.count_nonzero(over))
        ug_max_ratio = float(np.max(g2))

        if alpha == 0.0 or n_over == 0:
            w_tot = float(-self.dV * np.sum(u_g))
            acc = self.interpolate_cic(pos, gx, gy, gz)
            return {
                "acc": acc,
                "phi_N": phi_n,
                "phi_T": phi_n.copy(),
                "W_tot": w_tot,
                "ug_max_over_3Pdelta": ug_max_ratio,
                "N_over": n_over,
                "rel_res_N": res_n,
                "rel_res_T": 0.0,
                "mean_rel_res": res_n,
                "mg_iters_N": int(iters_n),
                "mg_iters_T": 0,
                "mean_mg_iters": float(iters_n),
            }

        excess = np.where(over, gmag - 1.0, 0.0)
        w_tot = float(self.dV * np.sum(-u_g + alpha * (excess * excess) / (8.0 * np.pi)))
        fac = np.where(over, 1.0 - alpha * (1.0 - 1.0 / np.maximum(gmag, 1e-30)), 1.0)
        div_f = self.stencil_div(fac * gx, fac * gy, fac * gz)
        rhs_t = -0.5 * self.c_L * (self.dx ** 2) * div_f
        rhs_t -= rhs_t.mean()

        phi_t, res_t, iters_t = self.solve_local_mg_pcg(
            rhs_t, phi_T_prev, tol=mg_tol, max_iter=max_iter
        )
        tx, ty, tz = self.stencil_neg_grad(phi_t)
        acc = self.interpolate_cic(pos, tx, ty, tz)
        return {
            "acc": acc,
            "phi_N": phi_n,
            "phi_T": phi_t,
            "W_tot": w_tot,
            "ug_max_over_3Pdelta": ug_max_ratio,
            "N_over": n_over,
            "rel_res_N": res_n,
            "rel_res_T": res_t,
            "mean_rel_res": 0.5 * (res_n + res_t),
            "mg_iters_N": int(iters_n),
            "mg_iters_T": int(iters_t),
            "mean_mg_iters": 0.5 * float(iters_n + iters_t),
        }
