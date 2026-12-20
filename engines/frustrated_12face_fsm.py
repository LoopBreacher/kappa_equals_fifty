"""Bit-reversible kappa = 50 frustrated 12-face FSM & zero-grid per-edge Born-Infeld solver."""

from __future__ import annotations

import time

import numpy as np

from core.constants import (
    BURKERT_PC_OVER_PCAP,
    KAPPA,
    N_ANTIPODAL_AXES,
    N_FACES_PER_CELL,
    N_INTERNAL_SLOTS,
)
from core.quasicrystal_6d3d import IcosahedralQuasicrystal6D3D

VALID_FRUSTRATED_RULES: tuple[str, ...] = (
    "pure_1d_bounce_localization",
    "frustration_chiral_reroute",
    "full_kappa50_frustrated_equipartition",
)


class Frustrated12FaceFSM:
    """Pure-integer (np.int8) kappa = 50 automaton on the frustrated 6D -> 3D quasicrystal."""

    def __init__(self, qc: IcosahedralQuasicrystal6D3D) -> None:
        self.qc = qc
        self.n_sites: int = qc.N_sites
        self._dst_s: np.ndarray = qc.dst_s.astype(np.intp, copy=True)
        self._dst_f: np.ndarray = qc.dst_f.astype(np.intp, copy=True)
        self._opp_12: np.ndarray = qc.OPP_12.astype(np.intp, copy=True)
        self._frust_axis: np.ndarray = (qc.nbr[:, :6] < 0) | (qc.nbr[:, 6:] < 0)

        shell_edges = np.linspace(0.0, max(9.0, qc.R_phys + 0.1), 7)
        masks: list[np.ndarray] = []
        for k in range(len(shell_edges) - 1):
            m = (qc.r_3d >= shell_edges[k]) & (qc.r_3d < shell_edges[k + 1])
            if np.any(m):
                masks.append(m)
        self._shell_masks: tuple[np.ndarray, ...] = tuple(masks)

    def stream_forward(self, dir_state: np.ndarray) -> np.ndarray:
        """Bijectively stream open edges and bounce-back frustrated ports."""
        nxt = np.empty_like(dir_state)
        nxt[self._dst_s, self._dst_f] = dir_state
        return nxt

    def flip_velocities(self, dir_state: np.ndarray) -> np.ndarray:
        """Locally reverse all 12 dodecahedral face velocities."""
        return dir_state[:, self._opp_12].copy()

    def chiral_frust_reroute(self, d: np.ndarray, t: int) -> int:
        """Self-inverse chiral swap between axis pairs triggered solely by geometric frustration."""
        doublets = ((0, 1), (2, 3), (4, 5)) if (t & 1) == 0 else ((1, 2), (3, 4), (5, 0))
        swaps = 0
        for a, b in doublets:
            mask = self._frust_axis[:, a] | self._frust_axis[:, b]
            if not np.any(mask):
                continue
            ta = d[mask, a].copy()
            tb = d[mask, b]
            ta_opp = d[mask, a + N_ANTIPODAL_AXES].copy()
            tb_opp = d[mask, b + N_ANTIPODAL_AXES]
            swaps += int(np.count_nonzero(ta != tb) + np.count_nonzero(ta_opp != tb_opp))
            d[mask, a] = tb
            d[mask, b] = ta
            d[mask, a + N_ANTIPODAL_AXES] = tb_opp
            d[mask, b + N_ANTIPODAL_AXES] = ta_opp
        return swaps

    def _swap_channel_internal(
        self, d: np.ndarray, r: np.ndarray, t: int, reversed_frame: bool = False
    ) -> int:
        """Reversible 1-to-1 swap between directional port f = t%12 and internal slot (7t)%38."""
        f = t % N_FACES_PER_CELL
        k = (7 * t) % N_INTERNAL_SLOTS
        ff = int(self._opp_12[f]) if reversed_frame else f
        old_d = d[:, ff].copy()
        old_r = r[:, k]
        swaps = int(np.count_nonzero(old_d != old_r))
        d[:, ff] = old_r
        r[:, k] = old_d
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

        if rule == "pure_1d_bounce_localization":
            swaps = 0
        elif rule == "frustration_chiral_reroute":
            swaps = self.chiral_frust_reroute(d, t)
        elif rule == "full_kappa50_frustrated_equipartition":
            swaps = self.chiral_frust_reroute(d, t)
            swaps += self._swap_channel_internal(d, r, t, reversed_frame=False)
        else:
            raise ValueError(
                f"Unknown rule {rule!r}; expected one of {VALID_FRUSTRATED_RULES}"
            )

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

        if rule == "pure_1d_bounce_localization":
            pass
        elif rule == "frustration_chiral_reroute":
            self.chiral_frust_reroute(d_rev, t)
        elif rule == "full_kappa50_frustrated_equipartition":
            self._swap_channel_internal(d_rev, r_rev, t, reversed_frame=True)
            self.chiral_frust_reroute(d_rev, t)
        else:
            raise ValueError(
                f"Unknown rule {rule!r}; expected one of {VALID_FRUSTRATED_RULES}"
            )

        return d_rev, r_rev

    def _validate_state(self, dir0: np.ndarray, int0: np.ndarray, rule: str) -> None:
        if rule not in VALID_FRUSTRATED_RULES:
            raise ValueError(
                f"Unknown rule {rule!r}; expected one of {VALID_FRUSTRATED_RULES}"
            )
        if dir0.shape != (self.n_sites, N_FACES_PER_CELL):
            raise ValueError(
                f"dir0 must have shape {(self.n_sites, N_FACES_PER_CELL)}, got {dir0.shape}"
            )
        if int0.shape != (self.n_sites, N_INTERNAL_SLOTS):
            raise ValueError(
                f"int0 must have shape {(self.n_sites, N_INTERNAL_SLOTS)}, got {int0.shape}"
            )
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
        """Run n_ticks forward on the quasicrystal, then exact time-reversal back to t = 0."""
        self._validate_state(dir0, int0, rule)
        if n_ticks <= 0:
            raise ValueError(f"n_ticks must be positive, got {n_ticks}")

        d = dir0.copy()
        r = int0.copy()
        n_packets = int(d.sum(dtype=np.int32) + r.sum(dtype=np.int32))

        ticks = np.arange(n_ticks, dtype=np.int32)
        f_dir = np.zeros(n_ticks, dtype=np.float64)
        shell_var = np.zeros(n_ticks, dtype=np.float64)
        s_spatial = np.zeros(n_ticks, dtype=np.float64)
        cum_swaps = np.zeros(n_ticks, dtype=np.int64)

        total_swaps = 0
        max_cons_err = 0

        t_start = time.perf_counter()
        for t in range(n_ticks):
            cell_occ = d.sum(axis=1, dtype=np.int32) + r.sum(axis=1, dtype=np.int32)
            shell_means = np.asarray(
                [float(cell_occ[m].mean()) for m in self._shell_masks], dtype=np.float64
            )
            shell_var[t] = float(np.var(shell_means))
            if n_packets > 0:
                f_dir[t] = float(d.sum(dtype=np.int32)) / float(n_packets)
                probs = cell_occ[cell_occ > 0] / float(n_packets)
                s_spatial[t] = float(-np.sum(probs * np.log(probs)))

            d, r, swaps = self.step_forward(d, r, t, rule)
            total_swaps += swaps
            cum_swaps[t] = total_swaps

            tick_packets = int(d.sum(dtype=np.int32) + r.sum(dtype=np.int32))
            max_cons_err = max(max_cons_err, abs(tick_packets - n_packets))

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
            "N_sites": self.n_sites,
            "total_slots": int(self.n_sites * KAPPA),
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
            "final_dir": d,
            "final_int": r,
        }


class QuasicrystalGraphBornInfeldSolver:
    """Zero-grid, zero-FFT per-edge variational Born-Infeld solver on the quasicrystal graph."""

    def __init__(self, qc: IcosahedralQuasicrystal6D3D, bdy_margin: float = 1.0) -> None:
        self.qc = qc
        self.n_sites: int = qc.N_sites
        self.bdy_mask: np.ndarray = qc.r_3d > (qc.R_phys - float(bdy_margin))
        self.int_mask: np.ndarray = ~self.bdy_mask

        self._ei: np.ndarray = qc.edges[:, 0].astype(np.intp, copy=True)
        self._ej: np.ndarray = qc.edges[:, 1].astype(np.intp, copy=True)
        int_edge_mask = self.int_mask[self._ei] & self.int_mask[self._ej]
        self._ie_i: np.ndarray = self._ei[int_edge_mask]
        self._ie_j: np.ndarray = self._ej[int_edge_mask]

    def _edge_divergence(self, edge_flux: np.ndarray) -> np.ndarray:
        """Assemble vertex divergence (sum_{j~i} flux_{ij}) with outer Dirichlet zeroing."""
        out = np.zeros(self.n_sites, dtype=np.float64)
        np.add.at(out, self._ei, edge_flux)
        np.add.at(out, self._ej, -edge_flux)
        out[self.bdy_mask] = 0.0
        return out

    def graph_lap_apply(self, v: np.ndarray) -> np.ndarray:
        """Compute local graph Laplacian (L_G v)_i = sum_{j~i} (v_i - v_j) on interior sites."""
        return self._edge_divergence(v[self._ei] - v[self._ej])

    def solve_graph_cg(
        self,
        rhs: np.ndarray,
        x0: np.ndarray | None = None,
        tol: float = 1e-12,
        max_iter: int = 400,
    ) -> tuple[np.ndarray, float, int]:
        """Solve SPD L_G x = rhs on interior sites purely via neighbor edge accumulations."""
        b = rhs.copy()
        b[self.bdy_mask] = 0.0
        bnorm = float(np.sqrt(np.vdot(b, b)))

        x = np.zeros(self.n_sites, dtype=np.float64) if x0 is None else x0.copy()
        x[self.bdy_mask] = 0.0
        if bnorm < 1e-30:
            return x, 0.0, 0

        res = b - self.graph_lap_apply(x)
        rr = float(np.vdot(res, res))
        rel_res = float(np.sqrt(rr)) / bnorm
        if rel_res <= tol:
            return x, rel_res, 0

        p = res.copy()
        iters = 0
        for it in range(1, max_iter + 1):
            iters = it
            ap = self.graph_lap_apply(p)
            p_ap = float(np.vdot(p, ap))
            if p_ap <= 1e-30:
                break
            alpha_cg = rr / p_ap
            x += alpha_cg * p
            res -= alpha_cg * ap
            rr_new = float(np.vdot(res, res))
            rel_res = float(np.sqrt(rr_new)) / bnorm
            if rel_res <= tol:
                break
            p *= rr_new / max(rr, 1e-30)
            p += res
            rr = rr_new

        return x, rel_res, iters

    def solve_born_infeld(
        self,
        rho: np.ndarray,
        j_cap: float,
        alpha: float = BURKERT_PC_OVER_PCAP,
        pN_prev: np.ndarray | None = None,
        pT_prev: np.ndarray | None = None,
        tol: float = 1e-12,
        max_iter: int = 400,
    ) -> dict[str, object]:
        """Solve linear L_G Phi_N = -rho plus exact per-edge Born-Infeld variational potentials."""
        phi_n, rel_n, iters_n = self.solve_graph_cg(
            -rho, x0=pN_prev, tol=tol, max_iter=max_iter
        )
        dphi = phi_n[self._ej] - phi_n[self._ei]
        adp = np.abs(dphi)
        over = adp > j_cap
        n_over = int(np.count_nonzero(over))
        max_dphi = float(np.max(adp)) if adp.size > 0 else 0.0

        excess = np.where(over, adp - j_cap, 0.0)
        w_g = float(np.sum(-0.5 * dphi * dphi + 0.5 * alpha * excess * excess))
        v_exc = float(np.sum(0.5 * alpha * excess * excess))

        if n_over == 0 or alpha == 0.0:
            phi_exc = np.zeros(self.n_sites, dtype=np.float64)
            return {
                "Phi_N": phi_n,
                "Phi_tot": phi_n.copy(),
                "Phi_exc": phi_exc,
                "W_G": w_g,
                "V_exc": v_exc,
                "N_over_edges": n_over,
                "max_dPhi": max_dphi,
                "rel_res_N": rel_n,
                "rel_res_T": 0.0,
                "rel_res_E": 0.0,
                "cg_iters_N": int(iters_n),
            }

        j_exc = np.where(over, -alpha * np.sign(dphi) * excess, 0.0)
        j_eff = dphi + j_exc
        q_tot = self._edge_divergence(j_eff)
        q_exc = self._edge_divergence(j_exc)

        phi_tot, rel_t, _ = self.solve_graph_cg(
            -q_tot, x0=pT_prev, tol=tol, max_iter=max_iter
        )
        phi_exc, rel_e, _ = self.solve_graph_cg(
            -q_exc, x0=None, tol=tol, max_iter=max_iter
        )
        return {
            "Phi_N": phi_n,
            "Phi_tot": phi_tot,
            "Phi_exc": phi_exc,
            "W_G": w_g,
            "V_exc": v_exc,
            "N_over_edges": n_over,
            "max_dPhi": max_dphi,
            "rel_res_N": rel_n,
            "rel_res_T": rel_t,
            "rel_res_E": rel_e,
            "cg_iters_N": int(iters_n),
        }

    def relax_cusp_to_core(
        self,
        rho0: np.ndarray,
        j_cap: float,
        alpha: float = BURKERT_PC_OVER_PCAP,
        max_steps: int = 160,
        tol: float = 1e-12,
    ) -> dict[str, object]:
        """Mass-conserving upwind gradient-flow relaxation along quasicrystal edges."""
        rho = rho0.copy()
        rho[self.bdy_mask] = 0.0
        m0 = float(np.sum(rho))
        core_mask = self.qc.r_3d < 1.0

        history: list[dict[str, float | int]] = []
        pn_prev: np.ndarray | None = None
        converged = False
        max_mass_err = 0.0

        for step in range(max_steps + 1):
            res = self.solve_born_infeld(
                rho, j_cap, alpha=alpha, pN_prev=pn_prev, tol=tol
            )
            pn_prev = np.asarray(res["Phi_N"])
            n_over = int(res["N_over_edges"])
            max_dphi = float(res["max_dPhi"])
            mass_err = abs(float(np.sum(rho)) - m0)
            max_mass_err = max(max_mass_err, mass_err)

            history.append(
                {
                    "step": step,
                    "N_over_edges": n_over,
                    "max_dPhi_over_jcap": max_dphi / j_cap,
                    "W_G": float(res["W_G"]),
                    "V_exc": float(res["V_exc"]),
                    "mass_err": mass_err,
                    "rho_core_mean": float(np.mean(rho[core_mask])),
                }
            )
            if n_over == 0:
                converged = True
                break
            if step == max_steps:
                break

            phi_exc = np.asarray(res["Phi_exc"])
            diff_e = phi_exc[self._ie_i] - phi_exc[self._ie_j]

            out_rate = np.zeros(self.n_sites, dtype=np.float64)
            np.add.at(out_rate, self._ie_i, np.maximum(diff_e, 0.0))
            np.add.at(out_rate, self._ie_j, np.maximum(-diff_e, 0.0))
            dt = 0.15 / max(float(np.max(out_rate)), 1e-30)

            flux = np.where(diff_e >= 0.0, rho[self._ie_i] * diff_e, rho[self._ie_j] * diff_e)
            drho = np.zeros(self.n_sites, dtype=np.float64)
            np.add.at(drho, self._ie_i, -dt * flux)
            np.add.at(drho, self._ie_j, dt * flux)
            rho += drho

        return {
            "rho_final": rho,
            "Phi_N_final": pn_prev,
            "history": history,
            "converged": converged,
            "n_steps": len(history) - 1,
            "mass_err_max": max_mass_err,
        }
