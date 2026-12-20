r"""Phase 7 quantum interference & Bell-architecture audit on the frustrated 12-face quasicrystal.

Scientific scope note:
- ``QuasicrystalInterferenceEngine`` (Experiment 7A) is an **emergent physical test**
  of signed complex wave coherence, Young's two-slit constructive/destructive interference,
  and bond-scale Bragg decoherence on the aperiodic 6D -> 3D quasicrystal graph (strictly
  via nearest-neighbor CSR graph Laplacian evolution, zero FFTs, zero periodic grids).
- ``BackendAdjacencyBellAuditor`` (Experiments 7B-7C) is an **architectural consistency
  audit** verifying that a 1-tick shared-state pointer record (``d_top = 1`` across
  spacelike-separated spatial quasicrystal nodes ``d_UI >= 25`` hops apart) satisfies Bell/CHSH
  violation (``2*sqrt(2)``), strict no-signaling, commit-order invariance, and entanglement
  swapping, contrasted against a strictly local 50-bit hidden-variable control stalled at
  ``S <= 2.0``.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial import cKDTree

from core.quasicrystal_6d3d import IcosahedralQuasicrystal6D3D


def _build_full_graph_laplacian(qc: IcosahedralQuasicrystal6D3D) -> csr_matrix:
    """Assemble full unweighted CSR graph Laplacian L_G = D - A from quasicrystal edges."""
    n_s = int(qc.N_sites)
    ei = np.ascontiguousarray(qc.edges[:, 0], dtype=np.int32)
    ej = np.ascontiguousarray(qc.edges[:, 1], dtype=np.int32)
    n_e = len(ei)
    e_idx = np.arange(n_e, dtype=np.int32)
    rows_b = np.concatenate([ei, ej])
    cols_b = np.concatenate([e_idx, e_idx])
    vals_b = np.concatenate(
        [np.ones(n_e, dtype=np.float64), -np.ones(n_e, dtype=np.float64)]
    )
    b_inc = coo_matrix((vals_b, (rows_b, cols_b)), shape=(n_s, n_e)).tocsr()
    return (b_inc @ b_inc.T).tocsr()


class QuasicrystalInterferenceEngine:
    r"""Emergent causal wave interference & Bragg coherence engine on ``IcosahedralQuasicrystal6D3D``.

    Evolves signed nearest-neighbor wave amplitudes and positive-only Markov diffusion
    strictly along the aperiodic 12-face quasicrystal CSR graph Laplacian ``L_G`` with a
    smooth radial absorbing sponge (zero FFTs, zero periodic background grids).
    """

    def __init__(
        self,
        qc: IcosahedralQuasicrystal6D3D,
        r_sponge_start: float = 10.5,
        gamma_sponge: float = 0.06,
        dt: float = 0.25,
    ) -> None:
        self.qc = qc
        self.n_sites: int = int(qc.N_sites)
        self.n_edges: int = int(len(qc.edges))
        self.dt: float = float(dt)
        self.pos_sites: np.ndarray = np.ascontiguousarray(qc.pos_3d, dtype=np.float64)

        self.L_G: csr_matrix = _build_full_graph_laplacian(qc)
        self.site_tree: cKDTree = cKDTree(self.pos_sites)

        r_sp = np.maximum(0.0, qc.r_3d - float(r_sponge_start))
        gamma = float(gamma_sponge) * (r_sp * r_sp)
        self.damp: np.ndarray = 1.0 / (1.0 + 0.5 * self.dt * gamma)
        self.damp_m: np.ndarray = 1.0 - 0.5 * self.dt * gamma
        self.sink: np.ndarray = np.exp(-0.12 * (r_sp * r_sp))

    def run_causal_wave(
        self, src: np.ndarray, omega: float, n_steps: int = 64
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evolve real & imaginary nearest-neighbor wave components in causal sponge window."""
        dt = self.dt
        dt2 = dt * dt
        om = float(omega)
        l_g = self.L_G
        damp = self.damp
        damp_m = self.damp_m

        pr_re = np.zeros(self.n_sites, dtype=np.float64)
        pc_re = np.zeros(self.n_sites, dtype=np.float64)
        pr_im = np.zeros(self.n_sites, dtype=np.float64)
        pc_im = np.zeros(self.n_sites, dtype=np.float64)

        for step in range(1, int(n_steps) + 1):
            t = float(step) * dt
            env = min(1.0, 0.5 * (1.0 - float(np.cos(np.pi * min(t / 2.0, 1.0)))))
            s_re = (env * float(np.cos(om * t))) * src
            s_im = (env * float(np.sin(om * t))) * src
            pn_re = damp * (2.0 * pc_re - damp_m * pr_re - dt2 * (l_g.dot(pc_re) - s_re))
            pn_im = damp * (2.0 * pc_im - damp_m * pr_im - dt2 * (l_g.dot(pc_im) - s_im))
            pr_re, pc_re = pc_re, pn_re
            pr_im, pc_im = pc_im, pn_im

        intensity = 0.5 * (pc_re * pc_re + pc_im * pc_im)
        psi = pc_re + 1j * pc_im
        return intensity, psi

    def run_classical_packets(
        self, src: np.ndarray, n_steps: int = 64, alpha_diff: float = 0.06
    ) -> np.ndarray:
        """Evolve non-negative linear Markov diffusion packets on the exact same graph."""
        p = np.zeros(self.n_sites, dtype=np.float64)
        a_diff = float(alpha_diff)
        sink = self.sink
        l_g = self.L_G
        for _ in range(int(n_steps)):
            p = sink * (p - a_diff * l_g.dot(p) + src)
        return p

    def wendland_interpolate(
        self,
        pts: np.ndarray,
        vals: np.ndarray,
        h_kern: float = 1.75,
        k_neigh: int = 48,
    ) -> np.ndarray:
        """Evaluate smooth C^2 Wendland Partition-of-Unity weights at arbitrary 3D points."""
        pts_arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        dists, nbr_idx = self.site_tree.query(pts_arr, k=int(k_neigh))
        q = dists / float(h_kern)
        mask = q < 1.0
        q_c = np.where(mask, q, 1.0)
        omq = 1.0 - q_c
        psi = np.where(mask, (omq**4) * (1.0 + 4.0 * q_c), 0.0)
        s_p = np.sum(psi, axis=1, keepdims=True)
        if not np.all(s_p > 0.0):
            raise ValueError("Detector point outside quasicrystal kernel support (S_p <= 0)")
        w = psi / s_p
        return np.sum(w * vals[nbr_idx], axis=1)

    def _make_gaussian_source(self, center: np.ndarray, sigma: float = 1.0, r_cut: float = 3.0) -> np.ndarray:
        """Deposit normalized Gaussian source centered near an interior quasicrystal region."""
        r_dist = np.linalg.norm(self.pos_sites - center[None, :], axis=1)
        src = np.where(r_dist <= float(r_cut), np.exp(-0.5 * (r_dist / float(sigma)) ** 2), 0.0)
        src /= float(np.sum(src))
        return src

    def audit_dispersion_and_coherence(
        self,
        omegas: tuple[float, ...] = (0.65, 0.80, 0.95, 1.15, 1.45, 1.80),
        n_steps: int = 56,
    ) -> list[dict[str, float]]:
        """Measure quasicrystal dispersion, phase speed, and 3D spherical phase coherence."""
        src_orig = self._make_gaussian_source(np.zeros(3, dtype=np.float64), sigma=1.0, r_cut=3.0)
        r_bins = np.linspace(3.0, 9.0, 16)
        r_mids = 0.5 * (r_bins[:-1] + r_bins[1:])
        b_masks = [(self.qc.r_3d >= r_bins[k]) & (self.qc.r_3d < r_bins[k + 1]) for k in range(15)]
        assert all(int(np.count_nonzero(m)) > 0 for m in b_masks), "Empty dispersion shell bin"
        shell_mask = (self.qc.r_3d >= 6.8) & (self.qc.r_3d <= 7.2)

        rows: list[dict[str, float]] = []
        for om in omegas:
            _, psi = self.run_causal_wave(src_orig, float(om), n_steps=int(n_steps))
            ph_bins = np.array([float(np.angle(np.mean(psi[m]))) for m in b_masks], dtype=np.float64)
            ph_unw = np.unwrap(ph_bins)
            k_meas = float(-np.polyfit(r_mids, ph_unw, 1)[0])
            lam_meas = float(2.0 * np.pi / k_meas)
            c_phase = float(om) / k_meas
            psi_shell = psi[shell_mask]
            coh_3d = float(np.abs(np.mean(psi_shell / np.maximum(np.abs(psi_shell), 1e-30))))
            rows.append(
                {
                    "omega": float(om),
                    "k_meas": k_meas,
                    "lambda_meas": lam_meas,
                    "c_phase": c_phase,
                    "coherence_3d": coh_3d,
                }
            )
        return rows

    def audit_double_slit(
        self,
        d_slit: float = 7.0,
        r_arc: float = 7.5,
        x_slits: float = -2.5,
        omegas: tuple[float, ...] = (0.80, 0.95, 1.15),
        n_steps: int = 64,
        n_clicks: int = 3500,
        disp_rows: list[dict[str, float]] | None = None,
        seed: int = 70,
    ) -> tuple[
        list[dict[str, float]],
        dict[str, np.ndarray],
        np.ndarray,
        dict[str, np.ndarray],
    ]:
        """Run Young's two-slit interference, classical packet control, and single-click audit."""
        if disp_rows is None:
            disp_rows = self.audit_dispersion_and_coherence()
        disp_by_om = {round(r["omega"], 6): r for r in disp_rows}

        s_a = np.array([float(x_slits), +0.5 * float(d_slit), 0.0], dtype=np.float64)
        s_b = np.array([float(x_slits), -0.5 * float(d_slit), 0.0], dtype=np.float64)
        src_a = self._make_gaussian_source(s_a, sigma=1.0, r_cut=3.0)
        src_b = self._make_gaussian_source(s_b, sigma=1.0, r_cut=3.0)

        th_deg = np.linspace(-70.0, 70.0, 141)
        th_rad = np.radians(th_deg)
        arc_pts = np.column_stack(
            [
                float(x_slits) + float(r_arc) * np.cos(th_rad),
                float(r_arc) * np.sin(th_rad),
                np.zeros_like(th_rad),
            ]
        )
        dr_arc = np.linalg.norm(arc_pts - s_a, axis=1) - np.linalg.norm(arc_pts - s_b, axis=1)

        # Positive-only classical Markov control
        p_a_s = self.run_classical_packets(src_a, n_steps=n_steps)
        p_b_s = self.run_classical_packets(src_b, n_steps=n_steps)
        p_ab_s = self.run_classical_packets(src_a + src_b, n_steps=n_steps)
        p_a = self.wendland_interpolate(arc_pts, p_a_s)
        p_b = self.wendland_interpolate(arc_pts, p_b_s)
        p_ab = self.wendland_interpolate(arc_pts, p_ab_s)
        classical_add_err = float(np.max(np.abs(p_ab - (p_a + p_b))) / np.max(p_ab))

        summary_rows: list[dict[str, float]] = []
        primary_profile: dict[str, np.ndarray] = {}
        click_angles_deg = np.empty(0, dtype=np.float64)
        eq_slice: dict[str, np.ndarray] = {}

        c_idx = 70  # exact theta = 0.0 deg
        pos_mask = (th_deg >= 10.0) & (th_deg <= 45.0)
        neg_mask = (th_deg <= -10.0) & (th_deg >= -45.0)
        pos_idx_all = np.flatnonzero(pos_mask)
        neg_idx_all = np.flatnonzero(neg_mask)

        for om in omegas:
            _, psi_a_s = self.run_causal_wave(src_a, float(om), n_steps=n_steps)
            _, psi_b_s = self.run_causal_wave(src_b, float(om), n_steps=n_steps)
            i_ab_s, psi_ab_s = self.run_causal_wave(src_a + src_b, float(om), n_steps=n_steps)

            sup_err = float(np.linalg.norm(psi_ab_s - (psi_a_s + psi_b_s)) / np.max(np.abs(psi_ab_s)))
            psi_a = self.wendland_interpolate(arc_pts, psi_a_s)
            psi_b = self.wendland_interpolate(arc_pts, psi_b_s)
            psi_ab = self.wendland_interpolate(arc_pts, psi_ab_s)

            i_a = 0.5 * (np.abs(psi_a) ** 2)
            i_b = 0.5 * (np.abs(psi_b) ** 2)
            i_ab = 0.5 * (np.abs(psi_ab) ** 2)
            i_sum = i_a + i_b
            fringe = i_ab / i_sum

            d_info = disp_by_om[round(float(om), 6)]
            k0 = float(d_info["k_meas"])
            dphi0 = float(np.angle(psi_b[c_idx] * np.conj(psi_a[c_idx])))
            i_young = i_sum + 2.0 * np.sqrt(i_a * i_b) * np.cos(k0 * dr_arc + dphi0)
            r2_young = 1.0 - float(
                np.sum((i_ab - i_young) ** 2) / np.sum((i_ab - np.mean(i_ab)) ** 2)
            )

            idx_dp = int(pos_idx_all[int(np.argmin(fringe[pos_mask]))])
            idx_dn = int(neg_idx_all[int(np.argmin(fringe[neg_mask]))])
            dark_over_sum = 0.5 * float(fringe[idx_dp] + fringe[idx_dn])
            dark_over_min = 0.5 * float(
                i_ab[idx_dp] / min(i_a[idx_dp], i_b[idx_dp])
                + i_ab[idx_dn] / min(i_a[idx_dn], i_b[idx_dn])
            )

            i_c = float(i_ab[c_idx])
            i_d = 0.5 * float(i_ab[idx_dp] + i_ab[idx_dn])
            v_central = (i_c - i_d) / (i_c + i_d)
            i_side = 0.5 * float(
                np.max(i_ab[th_deg > th_deg[idx_dp]]) + np.max(i_ab[th_deg < th_deg[idx_dn]])
            )
            v_side = (i_side - i_d) / (i_side + i_d)

            summary_rows.append(
                {
                    "omega": float(om),
                    "lambda_meas": float(d_info["lambda_meas"]),
                    "coherence_3d": float(d_info["coherence_3d"]),
                    "V_central": float(v_central),
                    "V_side": float(v_side),
                    "central_boost": float(fringe[c_idx]),
                    "dark_over_sum": dark_over_sum,
                    "dark_over_min_single": dark_over_min,
                    "R2_young": r2_young,
                    "dark_theta_pos": float(th_deg[idx_dp]),
                    "dark_theta_neg": float(th_deg[idx_dn]),
                    "sup_err": sup_err,
                    "classical_add_err": classical_add_err,
                }
            )

            if round(float(om), 6) == 0.95:
                primary_profile = {
                    "theta_deg": th_deg,
                    "dr_arc": dr_arc,
                    "I_A": i_a,
                    "I_B": i_b,
                    "I_AB": i_ab,
                    "I_sum": i_sum,
                    "I_young": i_young,
                    "fringe_ratio_AB_over_sum": fringe,
                    "P_A": p_a,
                    "P_B": p_b,
                    "P_AB": p_ab,
                }
                # Sample discrete single-click detector commits continuously via inverse CDF
                rng = np.random.default_rng(int(seed))
                trap = 0.5 * (i_ab[:-1] + i_ab[1:]) * np.diff(th_deg)
                cdf = np.zeros_like(th_deg)
                cdf[1:] = np.cumsum(trap)
                cdf /= float(cdf[-1])
                click_angles_deg = np.interp(rng.random(int(n_clicks)), cdf, th_deg)

                eq_mask = np.abs(self.pos_sites[:, 2]) < 0.75
                eq_slice = {
                    "x_eq": self.pos_sites[eq_mask, 0],
                    "y_eq": self.pos_sites[eq_mask, 1],
                    "I_AB_eq": i_ab_s[eq_mask],
                    "slit_A_xy": s_a[:2],
                    "slit_B_xy": s_b[:2],
                    "arc_xy": arc_pts[:, :2],
                }

        return summary_rows, primary_profile, click_angles_deg, eq_slice


class BackendAdjacencyBellAuditor:
    r"""Architectural audit of spatial-hop separation ``d_UI`` vs. nonlocal shared-state pointer ``d_top = 1``.

    Audits Bell/CHSH correlations, strict no-signaling, commit-order invariance, and
    entanglement swapping between spacelike-separated spatial quasicrystal nodes connected
    by a 1-tick shared-state pointer record, contrasted against a strictly local
    50-bit hidden-variable control stalled at ``S <= 2.0``.
    """

    CHSH_ANGLES_DEG: tuple[tuple[float, float], ...] = (
        (0.0, 22.5),
        (0.0, 67.5),
        (45.0, 22.5),
        (45.0, 67.5),
    )

    def __init__(self, qc: IcosahedralQuasicrystal6D3D) -> None:
        self.qc = qc
        self.n_sites: int = int(qc.N_sites)
        self.L_G: csr_matrix = _build_full_graph_laplacian(qc)

    def measure_ui_hop_distance(
        self,
        pos_a: tuple[float, float, float] = (-8.0, -8.0, 0.0),
        pos_b: tuple[float, float, float] = (8.0, 8.0, 0.0),
    ) -> tuple[int, int, int]:
        """Find nearest spatial quasicrystal nodes to (pos_a, pos_b) and exact BFS hop distance."""
        pa = np.asarray(pos_a, dtype=np.float64)
        pb = np.asarray(pos_b, dtype=np.float64)
        node_a = int(np.argmin(np.linalg.norm(self.qc.pos_3d - pa[None, :], axis=1)))
        node_b = int(np.argmin(np.linalg.norm(self.qc.pos_3d - pb[None, :], axis=1)))

        dist = np.full(self.n_sites, -1, dtype=np.int32)
        dist[node_a] = 0
        queue: deque[int] = deque([node_a])
        indptr = self.L_G.indptr
        indices = self.L_G.indices

        while queue:
            u = queue.popleft()
            if u == node_b:
                break
            d_nxt = dist[u] + 1
            for k in range(indptr[u], indptr[u + 1]):
                v = int(indices[k])
                if dist[v] < 0:
                    dist[v] = d_nxt
                    queue.append(v)

        d_ui = int(dist[node_b])
        assert d_ui > 0, "Nodes disconnected in quasicrystal graph"
        return node_a, node_b, d_ui

    @staticmethod
    def _chsh_score(e_vals: list[float]) -> float:
        """Compute exact CHSH Bell witness across all 4 valid sign permutations."""
        e0, e1, e2, e3 = e_vals
        return float(
            max(
                abs(e0 - e1 + e2 + e3),
                abs(e0 - e1 - e2 - e3),
                abs(e0 + e1 - e2 + e3),
                abs(-e0 + e1 + e2 + e3),
            )
        )

    @staticmethod
    def _nosig_margins(
        p_a_map: dict[tuple[float, float], float],
        p_b_map: dict[tuple[float, float], float],
    ) -> tuple[float, float]:
        """Compute max marginal no-signaling deviations across CHSH angle settings."""
        ns_a = max(
            abs(p_a_map[(0.0, 22.5)] - p_a_map[(0.0, 67.5)]),
            abs(p_a_map[(45.0, 22.5)] - p_a_map[(45.0, 67.5)]),
        )
        ns_b = max(
            abs(p_b_map[(0.0, 22.5)] - p_b_map[(45.0, 22.5)]),
            abs(p_b_map[(0.0, 67.5)] - p_b_map[(45.0, 67.5)]),
        )
        return float(ns_a), float(ns_b)

    def _build_audit_row(
        self,
        experiment: str,
        model: str,
        d_ui_hops: int,
        d_top_hops: int,
        e_vals: list[float],
        p_a_map: dict[tuple[float, float], float],
        p_b_map: dict[tuple[float, float], float],
    ) -> dict[str, object]:
        ns_a, ns_b = self._nosig_margins(p_a_map, p_b_map)
        return {
            "experiment": experiment,
            "model": model,
            "d_UI_hops": int(d_ui_hops),
            "d_top_hops": int(d_top_hops),
            "S_chsh": self._chsh_score(e_vals),
            "E0": float(e_vals[0]),
            "E1": float(e_vals[1]),
            "E2": float(e_vals[2]),
            "E3": float(e_vals[3]),
            "max_nosig_A": ns_a,
            "max_nosig_B": ns_b,
        }

    def audit_bell_chsh(
        self,
        d_ui_hops: int,
        n_trials: int = 100000,
        seed: int = 77,
    ) -> list[dict[str, object]]:
        """Compare 50-bit local HV control against 1-tick shared-state pointer records (d_top = 1)."""
        rng = np.random.default_rng(int(seed))
        n = int(n_trials)
        rows: list[dict[str, object]] = []

        # Control: strictly local 50-bit hidden variable stored in cell register
        e_lhv: list[float] = []
        pa_lhv: dict[tuple[float, float], float] = {}
        pb_lhv: dict[tuple[float, float], float] = {}
        for a_d, b_d in self.CHSH_ANGLES_DEG:
            a_r, b_r = float(np.radians(a_d)), float(np.radians(b_d))
            reg50 = rng.integers(0, 1 << 50, size=n, dtype=np.int64)
            lam = np.pi * (reg50.astype(np.float64) / float(1 << 50))
            out_a = np.where(np.cos(2.0 * (a_r - lam)) >= 0.0, 1, -1)
            out_b = np.where(np.cos(2.0 * (b_r - lam)) >= 0.0, 1, -1)
            e_lhv.append(float(np.mean(out_a * out_b)))
            pa_lhv[(a_d, b_d)] = float(np.mean(out_a == 1))
            pb_lhv[(a_d, b_d)] = float(np.mean(out_b == 1))
        rows.append(
            self._build_audit_row("7B_bell", "local_50bit_hv", d_ui_hops, d_ui_hops, e_lhv, pa_lhv, pb_lhv)
        )

        # Shared-state pointer record (d_top = 1): test commit-order invariance across all 3 orders
        for order_name in ("backend_A_first", "backend_B_first", "backend_random_order"):
            e_vals: list[float] = []
            pa_map: dict[tuple[float, float], float] = {}
            pb_map: dict[tuple[float, float], float] = {}
            for a_d, b_d in self.CHSH_ANGLES_DEG:
                a_r, b_r = float(np.radians(a_d)), float(np.radians(b_d))
                if order_name == "backend_A_first":
                    a_first = np.ones(n, dtype=bool)
                elif order_name == "backend_B_first":
                    a_first = np.zeros(n, dtype=bool)
                else:
                    a_first = rng.random(n) < 0.5

                out_a = np.empty(n, dtype=np.int8)
                out_b = np.empty(n, dtype=np.int8)
                na = int(np.count_nonzero(a_first))
                if na > 0:
                    oa = np.where(rng.random(na) < 0.5, 1, -1)
                    th_c = np.where(oa == 1, a_r, a_r + 0.5 * np.pi)
                    ob = np.where(rng.random(na) < (np.cos(b_r - th_c) ** 2), 1, -1)
                    out_a[a_first] = oa
                    out_b[a_first] = ob
                nb = n - na
                if nb > 0:
                    ob = np.where(rng.random(nb) < 0.5, 1, -1)
                    th_c = np.where(ob == 1, b_r, b_r + 0.5 * np.pi)
                    oa = np.where(rng.random(nb) < (np.cos(a_r - th_c) ** 2), 1, -1)
                    out_a[~a_first] = oa
                    out_b[~a_first] = ob

                e_vals.append(float(np.mean(out_a * out_b)))
                pa_map[(a_d, b_d)] = float(np.mean(out_a == 1))
                pb_map[(a_d, b_d)] = float(np.mean(out_b == 1))

            rows.append(
                self._build_audit_row("7B_bell", order_name, d_ui_hops, 1, e_vals, pa_map, pb_map)
            )
        return rows

    def audit_entanglement_swapping(
        self,
        d_ui_hops: int,
        n_trials: int = 160000,
        seed: int = 78,
    ) -> list[dict[str, object]]:
        """Audit unconditioned no-signaling & 4-outcome conditioned CHSH under pointer merge."""
        rng = np.random.default_rng(int(seed))
        n = int(n_trials)
        states = ("Phi+", "Phi-", "Psi+", "Psi-")

        e_uncond: list[float] = []
        pa_uncond: dict[tuple[float, float], float] = {}
        pb_uncond: dict[tuple[float, float], float] = {}

        e_by_k: dict[str, list[float]] = {st: [] for st in states}
        pa_by_k: dict[str, dict[tuple[float, float], float]] = {st: {} for st in states}
        pb_by_k: dict[str, dict[tuple[float, float], float]] = {st: {} for st in states}

        for a_d, d_d in self.CHSH_ANGLES_DEG:
            a_r, d_r = float(np.radians(a_d)), float(np.radians(d_d))
            bell_k = rng.integers(0, 4, size=n)
            out_a = np.where(rng.random(n) < 0.5, 1, -1)
            out_d = np.empty(n, dtype=np.int8)

            for k_i, st in enumerate(states):
                m = bell_k == k_i
                nk = int(np.count_nonzero(m))
                if st == "Phi+":
                    e_th = float(np.cos(2.0 * (a_r - d_r)))
                elif st == "Phi-":
                    e_th = float(np.cos(2.0 * (a_r + d_r)))
                elif st == "Psi+":
                    e_th = -float(np.cos(2.0 * (a_r + d_r)))
                else:
                    e_th = -float(np.cos(2.0 * (a_r - d_r)))

                p_same = 0.5 * (1.0 + e_th)
                same = rng.random(nk) < p_same
                out_d[m] = np.where(same, out_a[m], -out_a[m])

                e_by_k[st].append(float(np.mean(out_a[m] * out_d[m])))
                pa_by_k[st][(a_d, d_d)] = float(np.mean(out_a[m] == 1))
                pb_by_k[st][(a_d, d_d)] = float(np.mean(out_d[m] == 1))

            e_uncond.append(float(np.mean(out_a * out_d)))
            pa_uncond[(a_d, d_d)] = float(np.mean(out_a == 1))
            pb_uncond[(a_d, d_d)] = float(np.mean(out_d == 1))

        rows = [
            self._build_audit_row(
                "7C_swapping", "swapping_unconditioned", d_ui_hops, 1, e_uncond, pa_uncond, pb_uncond
            )
        ]
        for st in states:
            rows.append(
                self._build_audit_row(
                    "7C_swapping",
                    f"swapping_{st}",
                    d_ui_hops,
                    1,
                    e_by_k[st],
                    pa_by_k[st],
                    pb_by_k[st],
                )
            )
        return rows
