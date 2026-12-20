r"""Pure-integer, bit-reversible, exact int64-energy-conserving kappa = 50 gravity FSM."""

from __future__ import annotations

import time

import numpy as np

from core.constants import KAPPA
from core.quasicrystal_6d3d import IcosahedralQuasicrystal6D3D
from core.topology_120cell import Topology120Cell


class PureIntegerGravityFSM:
    """Exact int8/int64 local-demon Born-Infeld self-gravitating kappa = 50 automaton.

    Operates identically on any discrete undirected graph (e.g. an aperiodic
    ``IcosahedralQuasicrystal6D3D`` patch with Dirichlet rim or closed
    ``Topology120Cell`` manifold ``S^3 / I*``). Inside ``run_evolution`` and its
    reverse-time pass, all dynamic arrays and arithmetic are strictly integer
    (``np.int8`` bit register, ``np.int64`` Green's tensor, potentials, and
    edge energy demons ``D_edge``), guaranteeing ``max_dE_int == 0``,
    ``packet_cons_err == 0``, ``bit_errors == 0``, and ``demon_errors == 0``.
    """

    def __init__(
        self,
        n_sites: int,
        ei: np.ndarray,
        ej: np.ndarray,
        ae_u: np.ndarray,
        ae_v: np.ndarray,
        G_Q: np.ndarray,
        r_sites: np.ndarray,
        greens_1_over_r_R2: float | None = None,
        graph_name: str = "graph",
    ) -> None:
        self.n_sites: int = int(n_sites)
        self.ei: np.ndarray = np.ascontiguousarray(ei, dtype=np.int32)
        self.ej: np.ndarray = np.ascontiguousarray(ej, dtype=np.int32)
        self.n_edges: int = int(len(self.ei))
        self.ae_u: np.ndarray = np.ascontiguousarray(ae_u, dtype=np.int32)
        self.ae_v: np.ndarray = np.ascontiguousarray(ae_v, dtype=np.int32)
        self.n_active_edges: int = int(len(self.ae_u))
        self.G_Q: np.ndarray = np.ascontiguousarray(G_Q, dtype=np.int64)
        self.r_sites: np.ndarray = np.asarray(r_sites, dtype=np.float64)
        self.greens_1_over_r_R2: float | None = greens_1_over_r_R2
        self.graph_name: str = str(graph_name)

        if self.G_Q.shape != (self.n_sites, self.n_sites):
            raise ValueError(
                f"G_Q must have shape {(self.n_sites, self.n_sites)}, got {self.G_Q.shape}"
            )
        if not np.array_equal(self.G_Q, self.G_Q.T):
            raise ValueError("Quantized Green's matrix G_Q must be exactly symmetric")

    @classmethod
    def from_quasicrystal(
        cls,
        qc: IcosahedralQuasicrystal6D3D,
        bdy_margin: float = 1.0,
        q_scale: int = 4096,
    ) -> PureIntegerGravityFSM:
        """Build pure-integer gravity FSM on an aperiodic 6D -> 3D quasicrystal patch."""
        int_mask = qc.r_3d <= (qc.R_phys - float(bdy_margin))
        int_idx = np.flatnonzero(int_mask)
        ei = np.ascontiguousarray(qc.edges[:, 0], dtype=np.int32)
        ej = np.ascontiguousarray(qc.edges[:, 1], dtype=np.int32)
        act_mask = int_mask[ei] & int_mask[ej]
        ae_u = np.ascontiguousarray(ei[act_mask], dtype=np.int32)
        ae_v = np.ascontiguousarray(ej[act_mask], dtype=np.int32)

        l_full = np.zeros((qc.N_sites, qc.N_sites), dtype=np.float64)
        np.add.at(l_full, (ei, ei), 1.0)
        np.add.at(l_full, (ej, ej), 1.0)
        l_full[ei, ej] = -1.0
        l_full[ej, ei] = -1.0

        g_int = np.linalg.inv(l_full[np.ix_(int_idx, int_idx)])
        g_full = np.zeros((qc.N_sites, qc.N_sites), dtype=np.float64)
        g_full[np.ix_(int_idx, int_idx)] = g_int

        g_q = np.rint(float(int(q_scale)) * g_full).astype(np.int64)
        g_q = np.ascontiguousarray((g_q + g_q.T) // 2, dtype=np.int64)

        fit_mask = (qc.r_3d >= 2.0) & (qc.r_3d <= 5.5)
        r_fit = qc.r_3d[fit_mask]
        y_fit = -g_q[fit_mask, 0].astype(np.float64)
        design = np.column_stack([1.0 / r_fit, np.ones_like(r_fit)])
        coef, _, _, _ = np.linalg.lstsq(design, y_fit, rcond=None)
        pred = design @ coef
        ss_res = float(np.sum((y_fit - pred) ** 2))
        ss_tot = float(np.sum((y_fit - np.mean(y_fit)) ** 2))
        r2_fit = 1.0 - ss_res / max(ss_tot, 1e-30)

        return cls(
            n_sites=qc.N_sites,
            ei=ei,
            ej=ej,
            ae_u=ae_u,
            ae_v=ae_v,
            G_Q=g_q,
            r_sites=qc.r_3d,
            greens_1_over_r_R2=r2_fit,
            graph_name=f"quasicrystal_R{qc.R_phys:.1f}",
        )

    @classmethod
    def from_120cell(
        cls, topo: Topology120Cell, q_scale: int = 65536
    ) -> PureIntegerGravityFSM:
        """Build pure-integer gravity FSM on the closed 120-cell (S^3 universal cover of S^3 / I*, zero boundary)."""
        adj_f = topo.adj.astype(np.float64)
        e120 = np.argwhere(np.triu(topo.adj, k=1)).astype(np.int32)
        ei = np.ascontiguousarray(e120[:, 0], dtype=np.int32)
        ej = np.ascontiguousarray(e120[:, 1], dtype=np.int32)

        l120 = 12.0 * np.eye(topo.V.shape[0], dtype=np.float64) - adj_f
        g120 = np.linalg.pinv(l120)
        g_q = np.rint(float(int(q_scale)) * g120).astype(np.int64)
        g_q = np.ascontiguousarray((g_q + g_q.T) // 2, dtype=np.int64)

        return cls(
            n_sites=int(topo.V.shape[0]),
            ei=ei,
            ej=ej,
            ae_u=ei,
            ae_v=ej,
            G_Q=g_q,
            r_sites=topo.shell_dist.astype(np.float64),
            greens_1_over_r_R2=None,
            graph_name="120cell_S3_Istar",
        )

    def compute_W_int(
        self, phi_int: np.ndarray, j_cap_int: int, alpha_int: int
    ) -> tuple[int, int, int]:
        """Compute exact int64 Born-Infeld field energy W_int, max edge strain, and N_over."""
        dphi = phi_int[self.ej] - phi_int[self.ei]
        w_lin = -int(np.dot(dphi, dphi))
        abs_d = np.abs(dphi)
        max_d = int(abs_d.max())
        j_cap = int(j_cap_int)
        over = abs_d > j_cap
        n_over = int(np.count_nonzero(over))
        alpha = int(alpha_int)
        if alpha > 0 and n_over > 0:
            ex = abs_d[over] - j_cap
            w_tot = w_lin + alpha * int(np.dot(ex, ex))
        else:
            w_tot = w_lin
        return w_tot, max_d, n_over

    def _validate_state(
        self, bits0: np.ndarray, D_edge0: np.ndarray
    ) -> None:
        if bits0.shape != (self.n_sites, KAPPA):
            raise ValueError(
                f"bits0 must have shape {(self.n_sites, KAPPA)}, got {bits0.shape}"
            )
        if bits0.dtype != np.int8:
            raise TypeError(f"bits0 must have dtype np.int8, got {bits0.dtype}")
        if not np.all((bits0 == 0) | (bits0 == 1)):
            raise ValueError("All bits0 entries must be strictly binary in {0, 1}")
        if D_edge0.shape != (self.n_active_edges,):
            raise ValueError(
                f"D_edge0 must have shape {(self.n_active_edges,)}, got {D_edge0.shape}"
            )
        if D_edge0.dtype != np.int64:
            raise TypeError(f"D_edge0 must have dtype np.int64, got {D_edge0.dtype}")
        if int(D_edge0.min()) < 0:
            raise ValueError("Initial edge demons D_edge0 must be non-negative")

    def run_evolution(
        self,
        bits: np.ndarray,
        D_edge: np.ndarray,
        j_cap_int: int,
        alpha_int: int,
        sched_e: list[int],
        sched_s: list[int],
        snap_steps: list[int] | None = None,
        reverse: bool = False,
        phi: np.ndarray | None = None,
        occ: np.ndarray | None = None,
        W_cur: int | None = None,
        md_cur: int | None = None,
        nov_cur: int | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        list[tuple[int, int, int, int, int, int, np.ndarray]],
    ]:
        """Pure-integer forward or time-reversed local-demon evolution loop (zero floats/RNG)."""
        j_cap = int(j_cap_int)
        alpha = int(alpha_int)
        n_steps = len(sched_e)
        g_q = self.G_Q
        u_arr = self.ae_u.tolist()
        v_arr = self.ae_v.tolist()

        if occ is None:
            occ = bits.sum(axis=1, dtype=np.int64)
        if phi is None:
            phi = -(g_q @ occ)
        if W_cur is None or md_cur is None or nov_cur is None:
            W_cur, md_cur, nov_cur = self.compute_W_int(phi, j_cap, alpha)

        k_demon = int(D_edge.sum())
        e0_int = int(W_cur) + k_demon
        max_de_int = 0
        n_diff = 0
        n_acc = 0

        raw_snaps: list[tuple[int, int, int, int, int, int, np.ndarray]] = []
        next_snap_idx = 0
        n_snaps = 0 if snap_steps is None else len(snap_steps)
        if snap_steps is not None and n_snaps > 0 and snap_steps[0] == 0:
            raw_snaps.append(
                (0, int(md_cur), int(nov_cur), int(W_cur), k_demon, 0, occ.copy())
            )
            next_snap_idx = 1

        step_iter = range(n_steps - 1, -1, -1) if reverse else range(n_steps)
        done = 0

        for step in step_iter:
            e = sched_e[step]
            s = sched_s[step]
            u = u_arr[e]
            v = v_arr[e]
            bu = bits[u, s]
            bv = bits[v, s]

            if bu != bv:
                n_diff += 1
                if bu == 1:
                    phi_try = phi + (g_q[u] - g_q[v])
                else:
                    phi_try = phi + (g_q[v] - g_q[u])
                w_try, md_try, nov_try = self.compute_W_int(phi_try, j_cap, alpha)
                dw = w_try - int(W_cur)
                if int(D_edge[e]) - dw >= 0:
                    bits[u, s] = bv
                    bits[v, s] = bu
                    if bu == 1:
                        occ[u] -= 1
                        occ[v] += 1
                    else:
                        occ[v] -= 1
                        occ[u] += 1
                    phi = phi_try
                    W_cur = w_try
                    md_cur = md_try
                    nov_cur = nov_try
                    D_edge[e] -= dw
                    k_demon -= dw
                    n_acc += 1
                    cur_err = abs((int(W_cur) + k_demon) - e0_int)
                    if cur_err > max_de_int:
                        max_de_int = cur_err

            done += 1
            if snap_steps is not None and next_snap_idx < n_snaps:
                if done == snap_steps[next_snap_idx]:
                    cur_err = abs((int(W_cur) + k_demon) - e0_int)
                    raw_snaps.append(
                        (
                            done,
                            int(md_cur),
                            int(nov_cur),
                            int(W_cur),
                            k_demon,
                            cur_err,
                            occ.copy(),
                        )
                    )
                    next_snap_idx += 1

        return (
            bits,
            D_edge,
            phi,
            occ,
            int(W_cur),
            int(md_cur),
            int(nov_cur),
            e0_int,
            max_de_int,
            n_diff,
            n_acc,
            raw_snaps,
        )

    def run_and_reverse(
        self,
        bits0: np.ndarray,
        D_edge0: np.ndarray,
        j_cap_int: int,
        alpha_int: int,
        n_steps: int,
        edge_stride: int,
        slot_stride: int = 17,
        n_snapshots: int = 40,
        core_radius: float = 2.0,
    ) -> tuple[dict[str, object], dict[str, np.ndarray], np.ndarray]:
        """Run forward integer gravity evolution and exact reverse-time bit-reversal audit."""
        self._validate_state(bits0, D_edge0)
        if n_steps <= 0:
            raise ValueError(f"n_steps must be positive, got {n_steps}")

        sched_e = (
            (np.arange(n_steps, dtype=np.int64) * int(edge_stride)) % self.n_active_edges
        ).tolist()
        sched_s = (
            (np.arange(n_steps, dtype=np.int64) * int(slot_stride)) % KAPPA
        ).tolist()
        snap_steps = [
            int(x)
            for x in np.unique(np.linspace(0, n_steps, int(n_snapshots) + 1, dtype=np.int64))
        ]

        bits = bits0.copy()
        d_edge = D_edge0.copy()
        occ0 = bits0.sum(axis=1, dtype=np.int64)

        t0 = time.perf_counter()
        (
            bits,
            d_edge,
            phi,
            occ,
            w_cur,
            md_final,
            nov_final,
            e0_int,
            max_de_fwd,
            n_diff,
            n_acc,
            raw_snaps,
        ) = self.run_evolution(
            bits,
            d_edge,
            j_cap_int=j_cap_int,
            alpha_int=alpha_int,
            sched_e=sched_e,
            sched_s=sched_s,
            snap_steps=snap_steps,
            reverse=False,
        )
        t_fwd = float(time.perf_counter() - t0)

        occ_final = occ.copy()
        k_demon_final = int(d_edge.sum())
        w_final_int = int(w_cur)
        packet_cons_err = abs(int(occ_final.sum()) - int(occ0.sum()))

        # Exact time-reversed replay
        t_rev0 = time.perf_counter()
        bits_b, d_edge_b, _, _, _, _, _, _, max_de_rev, _, _, _ = self.run_evolution(
            bits,
            d_edge,
            j_cap_int=j_cap_int,
            alpha_int=alpha_int,
            sched_e=sched_e,
            sched_s=sched_s,
            snap_steps=None,
            reverse=True,
            phi=phi,
            occ=occ,
            W_cur=w_cur,
            md_cur=md_final,
            nov_cur=nov_final,
        )
        t_rev = float(time.perf_counter() - t_rev0)

        bit_errors = int(np.count_nonzero(bits_b != bits0))
        demon_errors = int(np.count_nonzero(d_edge_b != D_edge0))
        max_de_int = max(max_de_fwd, max_de_rev)

        # Post-loop floating diagnostics computed strictly outside integer evolution
        core_mask = self.r_sites < float(core_radius)
        n_snap_actual = len(raw_snaps)
        step_arr = np.zeros(n_snap_actual, dtype=np.int64)
        md_ratio_arr = np.zeros(n_snap_actual, dtype=np.float64)
        nov_arr = np.zeros(n_snap_actual, dtype=np.int32)
        w_arr = np.zeros(n_snap_actual, dtype=np.int64)
        k_arr = np.zeros(n_snap_actual, dtype=np.int64)
        e_err_arr = np.zeros(n_snap_actual, dtype=np.int64)
        max_occ_arr = np.zeros(n_snap_actual, dtype=np.int32)
        occ_var_arr = np.zeros(n_snap_actual, dtype=np.float64)
        core_arr = np.zeros(n_snap_actual, dtype=np.int64)
        r_half_arr = np.zeros(n_snap_actual, dtype=np.float64)

        inv_jcap = 1.0 / float(max(int(j_cap_int), 1))
        for idx, (st, md_v, nov_v, w_v, k_v, err_v, occ_s) in enumerate(raw_snaps):
            step_arr[idx] = st
            md_ratio_arr[idx] = float(md_v) * inv_jcap
            nov_arr[idx] = nov_v
            w_arr[idx] = w_v
            k_arr[idx] = k_v
            e_err_arr[idx] = err_v
            max_occ_arr[idx] = int(occ_s.max())
            occ_var_arr[idx] = float(np.var(occ_s))
            core_arr[idx] = int(occ_s[core_mask].sum())
            r_half_arr[idx] = float(np.median(np.repeat(self.r_sites, occ_s)))

        summary: dict[str, object] = {
            "graph": self.graph_name,
            "alpha_int": int(alpha_int),
            "j_cap_int": int(j_cap_int),
            "N_sites": self.n_sites,
            "total_slots": int(self.n_sites * KAPPA),
            "N_active_edges": self.n_active_edges,
            "N_packets": int(occ0.sum()),
            "n_steps_fwd": int(n_steps),
            "n_total_steps": int(2 * n_steps),
            "n_diff_slots": int(n_diff),
            "n_accepted_swaps": int(n_acc),
            "init_max_dPhi_over_jcap": float(md_ratio_arr[0]),
            "final_max_dPhi_over_jcap": float(md_ratio_arr[-1]),
            "init_N_over_edges": int(nov_arr[0]),
            "final_N_over_edges": int(nov_final),
            "E0_int": int(e0_int),
            "W_final_int": int(w_final_int),
            "K_demon_final": int(k_demon_final),
            "max_dE_int": int(max_de_int),
            "max_occ_init": int(occ0.max()),
            "max_occ_final": int(occ_final.max()),
            "occ_var_init": float(np.var(occ0)),
            "occ_var_final": float(np.var(occ_final)),
            "core_packets_init": int(core_arr[0]),
            "core_packets_final": int(core_arr[-1]),
            "core_ratio": float(core_arr[-1]) / float(max(int(core_arr[0]), 1)),
            "r_half_init": float(r_half_arr[0]),
            "r_half_final": float(r_half_arr[-1]),
            "packet_cons_err": int(packet_cons_err),
            "bit_errors": int(bit_errors),
            "demon_errors": int(demon_errors),
            "runtime_fwd_s": t_fwd,
            "runtime_rev_s": t_rev,
            "runtime_total_s": t_fwd + t_rev,
        }
        ts: dict[str, np.ndarray] = {
            "step": step_arr,
            "max_dPhi_over_jcap": md_ratio_arr,
            "N_over_edges": nov_arr,
            "W_int": w_arr,
            "K_demon": k_arr,
            "E_err_int": e_err_arr,
            "max_occ": max_occ_arr,
            "occ_var": occ_var_arr,
            "core_packets": core_arr,
            "r_half": r_half_arr,
        }
        return summary, ts, occ_final
