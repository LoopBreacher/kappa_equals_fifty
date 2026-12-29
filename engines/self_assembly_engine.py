"""Boundary-free periodic AKN 3/2 multi-core self-assembly engine (Exp SA1-SA4).

Extends ``PeriodicAKNRadiativeEhrenfestEngine`` with:
- Arbitrary K moving signed-mass defect cores with individual radii r_k
  (homonuclear and heteronuclear 4A + 4B mixtures) and radius-matched
  minimum-image steric repulsion (strictly zero artificial core friction and
  strictly zero external fields: alpha_C = 0, E_ext = 0).
- N_f mutually orthogonal live Kahler-Dirac fermions coupled to a dynamical
  cell-anchored Peierls U(1) Maxwell gap field (E_1, B_2, A_1) with an exact
  Gauss- and div(B)-preserving transverse magnetic radiation sink
  dB/dt = -d1 E - gamma_rad B.
- Shared sparse CSR Crank-Nicolson operator assembly across all N_f fermions
  per Strang-Midpoint step (gmres_rtol = 1e-14).
- Two-shift eigsh 1s mode finder (captures deep octahedral/tetrahedral ground
  modes alongside upper 1s states).
- Exact Voronoi Mulliken charge partitioning on pos0 (sum_k Q_k == N_f).
- Cluster graph, clique motif (triangles, tetrahedra), Warren-Cowley order,
  and BFS-unwrapped snapshot helpers.

Strictly zero FFT imports or calls. Reuses ``engines.akn_peierls_ehrenfest_core``
read-only.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.sparse import bmat, block_diag, csc_matrix, diags
from scipy.sparse.linalg import gmres

_REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "engines").is_dir() and (p / "core").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.preferred_frame_loop_akn import PeriodicBlochWhitneyAKN  # noqa: F401,E402
from engines.akn_peierls_ehrenfest_core import (  # noqa: E402
    PeriodicAKNEhrenfestEngine,
    PeriodicAKNRadiativeEhrenfestEngine,
)


def _compute_late_stats(
    rows: list[dict[str, float]],
    t_late: float,
    species: np.ndarray | None,
) -> dict[str, float]:
    """Summarize late-stage averages over ``t >= t_late``."""
    sub = [r for r in rows if r["t"] >= t_late]
    if not sub:
        sub = rows[len(rows) // 2 :]
    out: dict[str, float] = {
        "t_late_start": float(sub[0]["t"]),
        "n_late_frames": float(len(sub)),
        "N_bonds_late": float(np.mean([r["N_bonds"] for r in sub])),
        "z_mean_late": float(np.mean([r["z_mean"] for r in sub])),
        "N_clust_late": float(np.mean([r["N_clust"] for r in sub])),
        "S_max_late": float(np.mean([r["S_max"] for r in sub])),
        "n_monomers_late": float(np.mean([r["n_monomers"] for r in sub])),
        "n_dimers_late": float(np.mean([r["n_dimers"] for r in sub])),
        "n_trimers_late": float(np.mean([r["n_trimers"] for r in sub])),
        "n_tetramers_late": float(np.mean([r["n_tetramers"] for r in sub])),
        "n_droplets_late": float(np.mean([r["n_droplets"] for r in sub])),
        "N_tri_late": float(np.mean([r["N_tri"] for r in sub])),
        "N_tet_late": float(np.mean([r["N_tet"] for r in sub])),
        "d_pair_late": float(np.mean([r["d_pair_mean"] for r in sub])),
        "R_g_late": float(np.mean([r["R_g"] for r in sub])),
        "T_kin_late": float(np.mean([r["T_kin"] for r in sub])),
        "P_rad_mean": float(np.mean([r["P_rad"] for r in rows])),
        "P_rad_max": float(np.max([r["P_rad"] for r in rows])),
        "E_rad_sink_end": float(rows[-1]["E_rad_sink"]),
        "E_em_end": float(rows[-1]["E_em"]),
        "dE_cluster_end": float(rows[-1]["E_cluster"] - rows[0]["E_cluster"]),
        "E_em_max": float(np.max([r["E_em"] for r in rows])),
    }
    if species is not None:
        out.update(
            {
                "N_AA_late": float(np.mean([r["N_AA"] for r in sub])),
                "N_AB_late": float(np.mean([r["N_AB"] for r in sub])),
                "N_BB_late": float(np.mean([r["N_BB"] for r in sub])),
                "alpha_WC_late": float(np.mean([r["alpha_WC"] for r in sub])),
                "d_AA_nn_late": float(np.mean([r["d_AA_nn"] for r in sub])),
                "d_AB_nn_late": float(np.mean([r["d_AB_nn"] for r in sub])),
                "d_BB_nn_late": float(np.mean([r["d_BB_nn"] for r in sub])),
                "Q_A_late": float(np.mean([r["Q_A"] for r in sub])),
                "Q_B_late": float(np.mean([r["Q_B"] for r in sub])),
            }
        )
    else:
        out.update(
            {
                "N_AA_late": out["N_bonds_late"],
                "N_AB_late": 0.0,
                "N_BB_late": 0.0,
                "alpha_WC_late": 0.0,
                "d_AA_nn_late": float(np.mean([r["d_AA_nn"] for r in sub])),
                "d_AB_nn_late": 0.0,
                "d_BB_nn_late": 0.0,
                "Q_A_late": float(np.mean([r["Q_A"] for r in sub])),
                "Q_B_late": 0.0,
            }
        )
    return out


def compute_capture_flash_metrics(
    rows: list[dict[str, float]],
    max_lag_frames: int = 12,
) -> dict[str, float]:
    """Cross-correlate radiated power P_rad(t) with core compression -d(d_pair)/dt."""
    ts = np.array([r["t"] for r in rows], dtype=np.float64)
    p_rad = np.array([r["P_rad"] for r in rows], dtype=np.float64)
    dpair = np.array([r["d_pair_mean"] for r in rows], dtype=np.float64)
    nb = np.array([r["N_bonds"] for r in rows], dtype=np.float64)

    dt_s = float(ts[1] - ts[0]) if len(ts) >= 2 else 0.24
    # Compression rate: positive when cores pull together
    comp = -np.gradient(dpair, dt_s)
    bond_rate = np.maximum(np.gradient(nb, dt_s), 0.0)

    def _corr(x: np.ndarray, y: np.ndarray) -> float:
        xc = x - np.mean(x)
        yc = y - np.mean(y)
        denom = math.sqrt(float(np.sum(xc * xc) * np.sum(yc * yc)))
        if denom < 1e-30:
            return 0.0
        return float(np.sum(xc * yc) / denom)

    r_zero = _corr(comp, p_rad)
    best_r = r_zero
    best_lag_frames = 0
    # Positive lag means photon flash trails compression peak by lag * dt_s
    for lag in range(0, min(max_lag_frames + 1, len(ts) // 3)):
        if lag == 0:
            val = _corr(comp, p_rad)
        else:
            val = _corr(comp[:-lag], p_rad[lag:])
        if val > best_r:
            best_r = val
            best_lag_frames = lag

    br_zero = _corr(bond_rate, p_rad)
    br_best = br_zero
    br_lag = 0
    for lag in range(0, min(max_lag_frames + 1, len(ts) // 3)):
        if lag == 0:
            val = _corr(bond_rate, p_rad)
        else:
            val = _corr(bond_rate[:-lag], p_rad[lag:])
        if val > br_best:
            br_best = val
            br_lag = lag

    p_mean = float(np.mean(p_rad))
    p_max = float(np.max(p_rad))
    burst_ratio = p_max / max(p_mean, 1e-30)
    idx_peak = int(np.argmax(p_rad))
    return {
        "r_comp_zero_lag": r_zero,
        "r_comp_peak_lag": best_r,
        "lag_comp_peak_t": float(best_lag_frames * dt_s),
        "r_bond_zero_lag": br_zero,
        "r_bond_peak_lag": br_best,
        "lag_bond_peak_t": float(br_lag * dt_s),
        "P_rad_mean": p_mean,
        "P_rad_max": p_max,
        "burst_ratio": burst_ratio,
        "t_flash_peak": float(ts[idx_peak]),
    }


class PeriodicAKNSelfAssemblyEngine:
    """Multi-core, multi-fermion Maxwell-Ehrenfest self-assembly on periodic AKN 3/2."""

    def __init__(self, n_poles: int = 14) -> None:
        self.n_poles: int = int(n_poles)
        self.rad: PeriodicAKNRadiativeEhrenfestEngine = PeriodicAKNRadiativeEhrenfestEngine(
            n_poles=self.n_poles
        )
        self.base: PeriodicAKNEhrenfestEngine = self.rad.base
        self.L_box: float = float(self.base.L_box)
        self.N0: int = int(self.base.N0)
        self.N1: int = int(self.base.N1)
        self.N2: int = int(self.base.N2)
        self.N3: int = int(self.base.N3)
        self.N_tot: int = int(self.base.N_tot)
        self.pole_rel_err: float = float(self.rad.pole_rel_err)

        # Steric exclusion calibrated identically to Exp F1-F4 at r_core = 1.08
        self.A_rep: float = 0.06
        self.lam_rep: float = 0.26
        self.d_rep_scale: float = 1.90 / (2.0 * 1.08)
        self.d_cut_factor: float = 1.25

        # Constant sparse blocks for fast shared CSR Crank-Nicolson assembly
        self._s0_csr = diags(self.base.s0_flat, format="csr")
        self._s3_csr = diags(self.base.s3, format="csr")
        self._Z02 = csc_matrix((self.N0, self.N2), dtype=np.complex128)
        self._Z03 = csc_matrix((self.N0, self.N3), dtype=np.complex128)
        self._Z13 = csc_matrix((self.N1, self.N3), dtype=np.complex128)
        self._Z20 = csc_matrix((self.N2, self.N0), dtype=np.complex128)
        self._Z30 = csc_matrix((self.N3, self.N0), dtype=np.complex128)
        self._Z31 = csc_matrix((self.N3, self.N1), dtype=np.complex128)

        # Cache vertex coordinates for exact minimum-image Voronoi Mulliken charges
        self._pos0: np.ndarray = np.asarray(self.base.akn.pos0, dtype=np.float64)

    def steric_potential_and_force(
        self,
        centers: np.ndarray,
        radii: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Radius-matched minimum-image steric exclusion (zero COM force)."""
        c = np.asarray(centers, dtype=np.float64)
        r = np.asarray(radii, dtype=np.float64)
        k_cnt = len(c)
        v_tot = 0.0
        f_tot = np.zeros_like(c)
        a_rep = self.A_rep
        inv_lam = 1.0 / self.lam_rep
        scale = self.d_rep_scale
        for i in range(k_cnt):
            for j in range(i + 1, k_cnt):
                dr = self.base.min_image_vec(c[i] - c[j])
                d = float(np.linalg.norm(dr))
                d_rep = scale * (r[i] + r[j])
                vs = a_rep * math.exp(-(d - d_rep) * inv_lam)
                fs = (vs * inv_lam) * (dr / max(d, 1e-12))
                v_tot += vs
                f_tot[i] += fs
                f_tot[j] -= fs
        return v_tot, f_tot

    def _m_gram_schmidt(self, vecs: list[np.ndarray]) -> list[np.ndarray]:
        """Orthonormalize S-frame modes under ``M_flat`` inner product."""
        m_flat = self.base.M_flat
        out: list[np.ndarray] = []
        for v in vecs:
            w = np.asarray(v, dtype=np.float64).copy()
            for q in out:
                w -= float(np.dot(q, m_flat @ w)) * q
            nrm = math.sqrt(max(float(np.dot(w, m_flat @ w)), 1e-30))
            out.append(w / nrm)
        return out

    def solve_1s_modes(
        self,
        m_c: np.ndarray,
        n_needed: int,
        sigma_low: float = 0.72,
        sigma_high: float = 1.22,
        k_low: int = 16,
        k_high: int = 28,
        f0_min: float = 0.35,
        e_min: float = 0.10,
        e_max: float = 1.58,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find lowest ``n_needed`` positive 1s KD modes via two-shift eigsh & two-tier selection."""
        cands: list[tuple[float, np.ndarray, float]] = []

        def _merge(ev: np.ndarray, vec: np.ndarray) -> None:
            for i in range(len(ev)):
                e = float(ev[i])
                if e <= e_min or e >= e_max:
                    continue
                vi = vec[:, i].copy()
                f0 = float(self.base.form_fractions(vi)[0])
                if f0 <= f0_min:
                    continue
                w = vi.copy()
                for prev_e, prev_v, _prev_f0 in cands:
                    if abs(e - prev_e) < 1e-3:
                        w -= float(np.dot(prev_v, self.base.M_flat @ w)) * prev_v
                nrm = math.sqrt(max(float(np.dot(w, self.base.M_flat @ w)), 0.0))
                if nrm > 0.5:
                    w_unit = w / nrm
                    f0_u = float(self.base.form_fractions(w_unit)[0])
                    if f0_u > f0_min:
                        cands.append((e, w_unit, f0_u))

        ev1, v1, _ = self.base.solve_positive_modes(m_c, sigma=sigma_low, k_eig=k_low, tol=1e-11)
        _merge(ev1, v1)
        ev2, v2, _ = self.base.solve_positive_modes(m_c, sigma=sigma_high, k_eig=k_high, tol=1e-11)
        _merge(ev2, v2)

        def _select_tiers() -> list[tuple[float, np.ndarray, float]]:
            # Tier 1: pure core 1s modes (E < 1.48, f0 > 0.45)
            primary = sorted([x for x in cands if x[0] < 1.48 and x[2] > 0.45], key=lambda z: z[0])
            if len(primary) >= n_needed:
                return primary[:n_needed]
            # Tier 2: hybridized 1s/t2/eg modes below 1.48 (0.35 < f0 <= 0.45)
            tier2 = sorted([x for x in cands if x[0] < 1.48 and f0_min < x[2] <= 0.45], key=lambda z: z[0])
            pool = sorted(primary + tier2, key=lambda z: z[0])
            if len(pool) >= n_needed:
                return pool[:n_needed]
            # Tier 3: upper window 1.48 <= E < e_max
            tier3 = sorted([x for x in cands if x[0] >= 1.48], key=lambda z: z[0])
            return sorted(pool + tier3, key=lambda z: z[0])

        selected = _select_tiers()
        if len(selected) < n_needed:
            ev3, v3, _ = self.base.solve_positive_modes(m_c, sigma=1.00, k_eig=24, tol=1e-11)
            _merge(ev3, v3)
            selected = _select_tiers()

        assert len(selected) >= n_needed, (
            f"Found only {len(selected)} 1s modes (need {n_needed}); "
            f"energies={[round(x[0], 4) for x in sorted(cands, key=lambda z: z[0])]}"
        )
        selected = selected[:n_needed]
        sel_e = np.array([x[0] for x in selected], dtype=np.float64)
        sel_v = [x[1] for x in selected]
        # Polish near-degenerate pairs under M_flat inner product
        needs_gs = False
        for i in range(n_needed):
            mi = self.base.M_flat @ sel_v[i]
            for j in range(i + 1, n_needed):
                if abs(float(np.dot(mi, sel_v[j]))) > 1e-10:
                    needs_gs = True
                    break
            if needs_gs:
                break
        if needs_gs:
            sel_v = self._m_gram_schmidt(sel_v)
        return sel_e, np.column_stack(sel_v)

    def _dist_matrix(self, centers: np.ndarray) -> np.ndarray:
        diff = self.base.min_image_vec(centers[:, None, :] - centers[None, :, :])
        return np.linalg.norm(diff, axis=2)

    def _count_bonds(self, d_mat: np.ndarray, radii: np.ndarray, d_cut_factor: float) -> int:
        k_cnt = len(radii)
        nb = 0
        for i in range(k_cnt):
            for j in range(i + 1, k_cnt):
                if d_mat[i, j] < d_cut_factor * (radii[i] + radii[j]):
                    nb += 1
        return nb

    def sample_disordered_gas(
        self,
        K: int,
        radii: np.ndarray | list[float],
        seed: int,
        d_min_init: float,
        T_kin_target: float,
        M_core: float = 2.5,
        d_cut_factor: float | None = None,
    ) -> dict[str, Any]:
        """Deterministically sample a bond-free disordered K-core gas on the 3-torus."""
        dcf = self.d_cut_factor if d_cut_factor is None else float(d_cut_factor)
        rads = np.asarray(radii, dtype=np.float64).copy()
        assert len(rads) == K
        L = self.L_box

        d_req = np.maximum(float(d_min_init), dcf * (rads[:, None] + rads[None, :]) + 0.08)
        np.fill_diagonal(d_req, 0.0)

        rng = np.random.default_rng(int(seed))
        chosen_c: np.ndarray | None = None
        d_min_ach = 0.0
        for _attempt in range(20):
            c = rng.uniform(0.0, L, size=(K, 3))
            for _sweep in range(3000):
                moved = False
                for i in range(K):
                    for j in range(i + 1, K):
                        dr = self.base.min_image_vec(c[i] - c[j])
                        d = float(np.linalg.norm(dr))
                        if d < d_req[i, j]:
                            u = dr / max(d, 1e-8)
                            push = 0.55 * (d_req[i, j] - d)
                            c[i] = np.mod(c[i] + push * u, L)
                            c[j] = np.mod(c[j] - push * u, L)
                            moved = True
                if not moved:
                    break
            d_mat = self._dist_matrix(c)
            d_upper = d_mat[np.triu_indices(K, k=1)]
            d_min_cur = float(np.min(d_upper))
            nb0 = self._count_bonds(d_mat, rads, dcf)
            if nb0 == 0 and d_min_cur >= float(d_min_init) - 1e-6:
                chosen_c = c
                d_min_ach = d_min_cur
                break

        assert chosen_c is not None, (
            f"Failed to sample bond-free gas for K={K}, seed={seed}, d_min={d_min_init}"
        )

        v = rng.standard_normal((K, 3))
        v -= v.mean(axis=0, keepdims=True)
        t_raw = 0.5 * float(M_core) * float(np.sum(v * v))
        v *= math.sqrt(float(T_kin_target) / max(t_raw, 1e-30))

        return {
            "centers": chosen_c,
            "velocities": v,
            "radii": rads,
            "d_min_achieved": d_min_ach,
        }

    def mulliken_voronoi_charges(self, centers: np.ndarray, pt_cols: np.ndarray) -> np.ndarray:
        """Exact minimum-image Voronoi Mulliken fermion population per core (sums to N_f)."""
        pts = np.asarray(pt_cols)
        if pts.ndim == 1:
            pts = pts[:, None]
        k_cnt = len(centers)
        rho_tot = np.sum(pts.real * pts.real + pts.imag * pts.imag, axis=1)
        rho_v = np.zeros(self.N0, dtype=np.float64)
        np.add.at(rho_v, self.rad.base_all, rho_tot)
        diff = self.base.min_image_vec(self._pos0[:, None, :] - centers[None, :, :])
        dist2 = np.sum(diff * diff, axis=2)
        owner_v = np.argmin(dist2, axis=1)
        return np.bincount(owner_v, weights=rho_v, minlength=k_cnt).astype(np.float64)

    def _connected_components(self, adj: np.ndarray) -> list[list[int]]:
        k_cnt = len(adj)
        visited = [False] * k_cnt
        comps: list[list[int]] = []
        for i in range(k_cnt):
            if visited[i]:
                continue
            comp: list[int] = []
            stack = [i]
            visited[i] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for w in range(k_cnt):
                    if adj[u, w] and not visited[w]:
                        visited[w] = True
                        stack.append(w)
            comp.sort()
            comps.append(comp)
        comps.sort(key=lambda x: (-len(x), x[0]))
        return comps

    def _unwrap_component(self, centers: np.ndarray, adj: np.ndarray, comp: list[int]) -> dict[int, np.ndarray]:
        pos: dict[int, np.ndarray] = {comp[0]: np.zeros(3, dtype=np.float64)}
        queue = [comp[0]]
        comp_set = set(comp)
        while queue:
            u = queue.pop(0)
            for w in comp:
                if w in pos or w not in comp_set:
                    continue
                if adj[u, w]:
                    dr = self.base.min_image_vec(centers[w] - centers[u])
                    pos[w] = pos[u] + dr
                    queue.append(w)
        # Safety fallback if anything unreached (cannot happen in connected component)
        for w in comp:
            if w not in pos:
                pos[w] = self.base.min_image_vec(centers[w] - centers[comp[0]])
        return pos

    def unwrap_snapshot_for_plot(
        self,
        centers: np.ndarray,
        radii: np.ndarray,
        d_cut_factor: float | None = None,
    ) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """Unwrap each bonded cluster across PBCs for wrap-free 3D/2D visualization."""
        dcf = self.d_cut_factor if d_cut_factor is None else float(d_cut_factor)
        c = np.asarray(centers, dtype=np.float64)
        r = np.asarray(radii, dtype=np.float64)
        k_cnt = len(c)
        d_mat = self._dist_matrix(c)
        adj = np.zeros((k_cnt, k_cnt), dtype=bool)
        bonds: list[tuple[int, int]] = []
        for i in range(k_cnt):
            for j in range(i + 1, k_cnt):
                if d_mat[i, j] < dcf * (r[i] + r[j]):
                    adj[i, j] = True
                    adj[j, i] = True
                    bonds.append((i, j))

        comps = self._connected_components(adj)
        coords = np.zeros((k_cnt, 3), dtype=np.float64)

        # Center the largest component at origin
        main_comp = comps[0]
        main_pos = self._unwrap_component(c, adj, main_comp)
        main_arr = np.array([main_pos[u] for u in main_comp], dtype=np.float64)
        main_shift = np.mean(main_arr, axis=0)
        for u in main_comp:
            coords[u] = main_pos[u] - main_shift
        # Anchor reference in raw periodic coordinates: center of largest cluster
        ref_raw = c[main_comp[0]] + main_shift

        for comp in comps[1:]:
            cpos = self._unwrap_component(c, adj, comp)
            carr = np.array([cpos[u] for u in comp], dtype=np.float64)
            c_shift = np.mean(carr, axis=0)
            comp_raw = c[comp[0]] + c_shift
            offset = self.base.min_image_vec(comp_raw - ref_raw)
            for u in comp:
                coords[u] = (cpos[u] - c_shift) + offset

        return coords, bonds

    def analyze_cluster_frame(
        self,
        centers: np.ndarray,
        radii: np.ndarray,
        pt_cols: np.ndarray,
        species: np.ndarray | None = None,
        d_cut_factor: float | None = None,
    ) -> dict[str, Any]:
        """Extract bond graph, cluster census, cliques, Rg, WC order, and Mulliken Q."""
        dcf = self.d_cut_factor if d_cut_factor is None else float(d_cut_factor)
        c = np.asarray(centers, dtype=np.float64)
        r = np.asarray(radii, dtype=np.float64)
        k_cnt = len(c)
        d_mat = self._dist_matrix(c)
        adj = np.zeros((k_cnt, k_cnt), dtype=bool)
        n_bonds = 0
        n_aa = 0
        n_ab = 0
        n_bb = 0
        for i in range(k_cnt):
            for j in range(i + 1, k_cnt):
                if d_mat[i, j] < dcf * (r[i] + r[j]):
                    adj[i, j] = True
                    adj[j, i] = True
                    n_bonds += 1
                    if species is not None:
                        si, sj = int(species[i]), int(species[j])
                        if si == 0 and sj == 0:
                            n_aa += 1
                        elif si == 1 and sj == 1:
                            n_bb += 1
                        else:
                            n_ab += 1

        comps = self._connected_components(adj)
        sizes = [len(cp) for cp in comps]
        s_max = int(sizes[0])
        n_mon = sum(1 for s in sizes if s == 1)
        n_dim = sum(1 for s in sizes if s == 2)
        n_tri_c = sum(1 for s in sizes if s == 3)
        n_tet_c = sum(1 for s in sizes if s == 4)
        n_drop = sum(1 for s in sizes if s >= 5)

        # Exact 3-cliques (triangles) and 4-cliques (tetrahedra)
        n_tri = 0
        n_tet = 0
        for i in range(k_cnt):
            for j in range(i + 1, k_cnt):
                if not adj[i, j]:
                    continue
                for k in range(j + 1, k_cnt):
                    if adj[i, k] and adj[j, k]:
                        n_tri += 1
                        for m in range(k + 1, k_cnt):
                            if adj[i, m] and adj[j, m] and adj[k, m]:
                                n_tet += 1

        d_upper = d_mat[np.triu_indices(k_cnt, k=1)]
        d_pair_mean = float(np.mean(d_upper))

        if s_max <= 1:
            r_g = 0.0
        else:
            pos_main = self._unwrap_component(c, adj, comps[0])
            pts_main = np.array([pos_main[u] for u in comps[0]], dtype=np.float64)
            pts_main -= np.mean(pts_main, axis=0, keepdims=True)
            r_g = math.sqrt(float(np.mean(np.sum(pts_main * pts_main, axis=1))))

        q_cores = self.mulliken_voronoi_charges(c, pt_cols)

        if species is not None:
            sp = np.asarray(species, dtype=np.int64)
            idx_a = np.where(sp == 0)[0]
            idx_b = np.where(sp == 1)[0]
            x_a = float(len(idx_a)) / float(k_cnt)
            x_b = float(len(idx_b)) / float(k_cnt)
            if n_bonds > 0 and x_a > 0.0 and x_b > 0.0:
                f_ab = float(n_ab) / float(n_bonds)
                alpha_wc = 1.0 - f_ab / (2.0 * x_a * x_b)
            else:
                alpha_wc = 0.0

            def _mean_nn(src: np.ndarray, dst: np.ndarray, same: bool) -> float:
                if len(src) == 0 or len(dst) == 0:
                    return 0.0
                vals: list[float] = []
                for i in src:
                    ds = [float(d_mat[i, j]) for j in dst if (not same or j != i)]
                    if ds:
                        vals.append(min(ds))
                return float(np.mean(vals)) if vals else 0.0

            d_aa_nn = _mean_nn(idx_a, idx_a, True)
            d_ab_nn = _mean_nn(idx_a, idx_b, False)
            d_bb_nn = _mean_nn(idx_b, idx_b, True)
            q_a = float(np.sum(q_cores[idx_a]))
            q_b = float(np.sum(q_cores[idx_b]))
        else:
            n_aa = n_bonds
            n_ab = 0
            n_bb = 0
            alpha_wc = 0.0
            d_no_diag = d_mat.copy()
            np.fill_diagonal(d_no_diag, np.inf)
            d_aa_nn = float(np.mean(np.min(d_no_diag, axis=1)))
            d_ab_nn = 0.0
            d_bb_nn = 0.0
            q_a = float(np.sum(q_cores))
            q_b = 0.0

        return {
            "N_bonds": float(n_bonds),
            "z_mean": float(2.0 * n_bonds) / float(k_cnt),
            "N_clust": float(len(comps)),
            "S_max": float(s_max),
            "n_monomers": float(n_mon),
            "n_dimers": float(n_dim),
            "n_trimers": float(n_tri_c),
            "n_tetramers": float(n_tet_c),
            "n_droplets": float(n_drop),
            "N_tri": float(n_tri),
            "N_tet": float(n_tet),
            "d_pair_mean": d_pair_mean,
            "R_g": r_g,
            "N_AA": float(n_aa),
            "N_AB": float(n_ab),
            "N_BB": float(n_bb),
            "alpha_WC": float(alpha_wc),
            "d_AA_nn": d_aa_nn,
            "d_AB_nn": d_ab_nn,
            "d_BB_nn": d_bb_nn,
            "Q_A": q_a,
            "Q_B": q_b,
            "Q_cores": q_cores,
        }

    def _assemble_cn_mats(self, ops: tuple) -> tuple[Any, Any]:
        """Assemble complex Hermitian M_a and H_Ma once per step in CSR."""
        d0_a, d1_a, d2_a, m1_a, m2_a, m1m_a, m2m_a, _, _, m0_d, m3_d, *_ = ops
        m_a = block_diag([self._s0_csr, m1_a, m2_a, self._s3_csr], format="csr")
        h_ma = bmat(
            [
                [diags(m0_d), -1j * (d0_a.conj().T @ m1_a), self._Z02, self._Z03],
                [1j * (m1_a @ d0_a), -m1m_a, -1j * (d1_a.conj().T @ m2_a), self._Z13],
                [self._Z20, 1j * (m2_a @ d1_a), m2m_a, -1j * (d2_a.conj().T @ self._s3_csr)],
                [self._Z30, self._Z31, 1j * (self._s3_csr @ d2_a), diags(-m3_d)],
            ],
            format="csr",
        )
        return m_a, h_ma

    def _multi_hf_and_ekd(
        self,
        ops: tuple,
        pt: np.ndarray,
        dm_dc: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        n_f = pt.shape[1]
        sc_tot = np.zeros(self.N3, dtype=np.float64)
        e_kd = 0.0
        for a in range(n_f):
            pa = self.rad._apply_S(ops, pt[:, a])
            sc_tot += self.rad.chirality_A(ops, pa)
            e_kd += float(np.real(np.vdot(pa, self.rad._apply_HM(ops, pa))))
        f_hf = -np.einsum("c,ckd->kd", sc_tot, dm_dc)
        f_hf -= f_hf.mean(axis=0, keepdims=True)
        return f_hf, e_kd

    def run_self_assembly(
        self,
        run_id: str,
        centers0: np.ndarray,
        vel0: np.ndarray,
        radii: np.ndarray,
        n_f: int,
        q_rad: float,
        gamma_rad: float,
        T_end: float,
        dt: float = 0.12,
        M_core: float = 2.5,
        sample_every: int = 2,
        species: np.ndarray | None = None,
        gmres_rtol: float = 1e-14,
        pt0_override: np.ndarray | None = None,
        e_ref_override: float | None = None,
        t_late: float | None = None,
        d_cut_factor: float | None = None,
    ) -> dict[str, Any]:
        """Run exact Strang-Midpoint multi-core, multi-fermion Maxwell-Ehrenfest dynamics."""
        t0 = time.perf_counter()
        c = np.asarray(centers0, dtype=np.float64).copy()
        v = np.asarray(vel0, dtype=np.float64).copy()
        rads = np.asarray(radii, dtype=np.float64).copy()
        sp = None if species is None else np.asarray(species, dtype=np.int64).copy()
        nf = int(n_f)
        qf = float(q_rad)
        gam = float(gamma_rad)
        dt_f = float(dt)
        mc_mass = float(M_core)
        n_steps = int(round(float(T_end) / dt_f))
        tl = float(t_late) if t_late is not None else (0.58 * float(T_end))

        mc0, dm0 = self.base.mass_and_grad(c, radii=rads)
        if pt0_override is None:
            eigs0, vecs0 = self.solve_1s_modes(mc0, nf)
            pt = np.column_stack([self.rad.to_tilde_zero(vecs0[:, a], mc0) for a in range(nf)])
            e_ref = float(np.mean(eigs0)) if e_ref_override is None else float(e_ref_override)
        else:
            pt = np.asarray(pt0_override, dtype=np.complex128).copy()
            if pt.ndim == 1:
                pt = pt[:, None]
            assert pt.shape == (self.N_tot, nf)
            e_ref = 1.05 if e_ref_override is None else float(e_ref_override)

        # Ensure initial multi-fermion columns are orthonormal to machine precision
        gram0 = pt.conj().T @ pt
        if float(np.max(np.abs(gram0 - np.eye(nf)))) > 1e-13:
            pt, _ = np.linalg.qr(pt)

        a_vec = np.zeros(self.N1, dtype=np.float64)
        e_vec = np.zeros(self.N1, dtype=np.float64)
        b_vec = np.zeros(self.N2, dtype=np.float64)
        e_rad_sink = 0.0
        damp = math.exp(-0.5 * gam * dt_f) if (qf > 0.0 and gam > 0.0) else 1.0
        sink_fac = 0.5 * (1.0 - damp * damp)

        def _total_rho(pt_cols: np.ndarray) -> np.ndarray:
            rho = np.zeros(self.N0, dtype=np.float64)
            rho_tot = np.sum(pt_cols.real * pt_cols.real + pt_cols.imag * pt_cols.imag, axis=1)
            np.add.at(rho, self.rad.base_all, qf * rho_tot)
            return rho

        rho0 = _total_rho(pt)

        ops = self.rad.build_ops(a_vec, qf, mc0)
        psi_q0: np.ndarray | None = None
        if qf == 0.0:
            # Keep q=0 fermions directly in the constant physical M_flat frame across steps
            # to avoid cumulative V1_0/V2_0 spectral round-trip rounding over 500+ steps.
            psi_q0 = np.column_stack([self.rad._apply_S(ops, pt[:, a]) for a in range(nf)])
            sc_tot0 = np.zeros(self.N3, dtype=np.float64)
            e_kd = 0.0
            for a in range(nf):
                pa = psi_q0[:, a]
                sc_tot0 += self.rad.chirality_A(ops, pa)
                e_kd += float(np.real(np.vdot(pa, self.rad._apply_HM(ops, pa))))
            f_hf = -np.einsum("c,ckd->kd", sc_tot0, dm0)
            f_hf -= f_hf.mean(axis=0, keepdims=True)
        else:
            f_hf, e_kd = self._multi_hf_and_ekd(ops, pt, dm0)
        v_core, f_ster = self.steric_potential_and_force(c, rads)
        f_cur = f_hf + f_ster

        e0_kin = 0.5 * mc_mass * float(np.sum(v * v))
        e0_ledger = e0_kin + v_core + e_kd

        rows: list[dict[str, float]] = []
        max_gauss = 0.0
        max_div_b = 0.0
        max_orth = 0.0
        max_led = 0.0
        eye_nf = np.eye(nf, dtype=np.complex128)
        m1_flat = self.base.M1_flat
        m2_flat = self.base.M2_flat
        d0_t = self.rad._d0T
        d1_t = self.rad._d1T
        d1_op = self.base.d1
        d2_op = self.base.d2
        lu_m1 = self.base._lu_M1
        m_pre = self.base.M_pre

        def _record(st: int, e_kd_val: float, v_c_val: float) -> dict[str, Any]:
            nonlocal max_gauss, max_div_b, max_orth, max_led
            t = float(st * dt_f)
            t_kin = 0.5 * mc_mass * float(np.sum(v * v))
            m1e = m1_flat @ e_vec
            m2b = m2_flat @ b_vec
            e_el = 0.5 * float(np.dot(e_vec, m1e))
            e_mg = 0.5 * float(np.dot(b_vec, m2b))
            e_em = e_el + e_mg
            e_cluster = t_kin + v_c_val + e_kd_val
            e_ledger = e_cluster + e_em + e_rad_sink
            de_led = e_ledger - e0_ledger
            p_rad = gam * float(np.dot(b_vec, m2b)) if (qf > 0.0 and gam > 0.0) else 0.0

            if qf > 0.0:
                gauss_err = float(np.max(np.abs(-(d0_t @ m1e) - (_total_rho(pt) - rho0))))
                div_b = float(np.max(np.abs(d2_op @ b_vec)))
            else:
                gauss_err = 0.0
                div_b = 0.0
            orth_err = float(np.max(np.abs(pt.conj().T @ pt - eye_nf)))

            max_gauss = max(max_gauss, gauss_err)
            max_div_b = max(max_div_b, div_b)
            max_orth = max(max_orth, orth_err)
            max_led = max(max_led, abs(de_led))

            cl = self.analyze_cluster_frame(c, rads, pt, species=sp, d_cut_factor=d_cut_factor)
            rec = {
                "t": t,
                "T_kin": t_kin,
                "V_core": v_c_val,
                "E_kd": e_kd_val,
                "E_cluster": e_cluster,
                "E_elec": e_el,
                "E_mag": e_mg,
                "E_em": e_em,
                "E_rad_sink": e_rad_sink,
                "P_rad": p_rad,
                "E_ledger": e_ledger,
                "dE_ledger": de_led,
                "gauss_err": gauss_err,
                "div_B_max": div_b,
                "orth_err": orth_err,
            }
            for k, val in cl.items():
                if k != "Q_cores":
                    rec[k] = float(val)
            rows.append(rec)
            return cl

        _record(0, e_kd, v_core)

        for st in range(1, n_steps + 1):
            v_h = v + (0.5 * dt_f / mc_mass) * f_cur
            c_m = c + 0.5 * dt_f * v_h
            a_h = a_vec - 0.5 * dt_f * e_vec

            if qf > 0.0:
                if gam > 0.0:
                    e_rad_sink += sink_fac * float(np.dot(b_vec, m2_flat @ b_vec))
                    b_1 = damp * b_vec
                else:
                    b_1 = b_vec
                b_m = b_1 - 0.5 * dt_f * (d1_op @ e_vec)

            mc_m, _ = self.base.mass_and_grad(c_m, radii=rads)
            ops_m = self.rad.build_ops(a_h, qf, mc_m)
            m_a, h_ma = self._assemble_cn_mats(ops_m)
            h_sh = h_ma - e_ref * m_a
            a_cn = m_a + 0.5j * dt_f * h_sh
            b_cn = m_a - 0.5j * dt_f * h_sh

            if qf == 0.0 and psi_q0 is not None:
                psi_next = np.empty_like(psi_q0)
                for a in range(nf):
                    pn = psi_q0[:, a]
                    sol, info = gmres(
                        a_cn,
                        b_cn @ pn,
                        x0=pn,
                        M=m_pre,
                        rtol=gmres_rtol,
                        atol=0.0,
                        restart=40,
                        maxiter=200,
                    )
                    assert info == 0, f"[{run_id}] GMRES failed at step {st}, fermion {a}: info={info}"
                    psi_next[:, a] = sol
                psi_q0 = psi_next
                c = c_m + 0.5 * dt_f * v_h
                mc, dm_dc = self.base.mass_and_grad(c, radii=rads)
                ops = self.rad.build_ops(a_vec, 0.0, mc)
                sc_tot = np.zeros(self.N3, dtype=np.float64)
                e_kd = 0.0
                for a in range(nf):
                    pa = psi_q0[:, a]
                    sc_tot += self.rad.chirality_A(ops, pa)
                    e_kd += float(np.real(np.vdot(pa, self.rad._apply_HM(ops, pa))))
                f_hf = -np.einsum("c,ckd->kd", sc_tot, dm_dc)
                f_hf -= f_hf.mean(axis=0, keepdims=True)
                v_core, f_ster = self.steric_potential_and_force(c, rads)
                f_cur = f_hf + f_ster
                v = v_h + (0.5 * dt_f / mc_mass) * f_cur

                if (st % sample_every == 0) or (st == n_steps):
                    pt = np.column_stack([self.rad._apply_M_sqrt(ops, psi_q0[:, a]) for a in range(nf)])
                    _record(st, e_kd, v_core)
            else:
                pt_new = np.empty_like(pt)
                j_tot = np.zeros(self.N1, dtype=np.float64)
                for a in range(nf):
                    psi_n = self.rad._apply_S(ops_m, pt[:, a])
                    sol, info = gmres(
                        a_cn,
                        b_cn @ psi_n,
                        x0=psi_n,
                        M=m_pre,
                        rtol=gmres_rtol,
                        atol=0.0,
                        restart=40,
                        maxiter=200,
                    )
                    assert info == 0, f"[{run_id}] GMRES failed at step {st}, fermion {a}: info={info}"
                    pt_new[:, a] = self.rad._apply_M_sqrt(ops_m, sol)
                    j_tot += self.rad.exact_noether_current(
                        ops_m, a_h, qf, 0.5 * (pt[:, a] + pt_new[:, a])
                    )

                e_vec = e_vec + dt_f * lu_m1.solve(d1_t @ (m2_flat @ b_m) - j_tot)
                b_2 = b_m - 0.5 * dt_f * (d1_op @ e_vec)
                if gam > 0.0:
                    e_rad_sink += sink_fac * float(np.dot(b_2, m2_flat @ b_2))
                    b_vec = damp * b_2
                else:
                    b_vec = b_2
                a_vec = a_h - 0.5 * dt_f * e_vec

                pt = pt_new
                c = c_m + 0.5 * dt_f * v_h
                mc, dm_dc = self.base.mass_and_grad(c, radii=rads)
                ops = self.rad.build_ops(a_vec, qf, mc)
                f_hf, e_kd = self._multi_hf_and_ekd(ops, pt, dm_dc)
                v_core, f_ster = self.steric_potential_and_force(c, rads)
                f_cur = f_hf + f_ster
                v = v_h + (0.5 * dt_f / mc_mass) * f_cur

                if (st % sample_every == 0) or (st == n_steps):
                    _record(st, e_kd, v_core)

        final_cl = self.analyze_cluster_frame(c, rads, pt, species=sp, d_cut_factor=d_cut_factor)
        final_coords_unw, final_bonds = self.unwrap_snapshot_for_plot(
            c, rads, d_cut_factor=d_cut_factor
        )
        late_stats = _compute_late_stats(rows, tl, sp)

        return {
            "run_id": run_id,
            "K": int(len(c)),
            "n_f": nf,
            "q_rad": qf,
            "gamma_rad": gam,
            "T_end": float(T_end),
            "dt": dt_f,
            "M_core": mc_mass,
            "rows": rows,
            "late_stats": late_stats,
            "final_centers": c,
            "final_radii": rads,
            "final_species": sp if sp is not None else np.zeros(len(c), dtype=np.int64),
            "final_Q": final_cl["Q_cores"],
            "final_coords_unw": final_coords_unw,
            "final_bonds": final_bonds,
            "max_gauss_err": max_gauss,
            "max_div_B": max_div_b,
            "max_orth_err": max_orth,
            "max_dE_ledger": max_led,
            "runtime_s": float(time.perf_counter() - t0),
        }

    def run_sa2_static_morphologies(self) -> list[dict[str, Any]]:
        """Evaluate exact AKN Full-KD + steric energies for K=4 and K=6 morphologies."""
        L = self.L_box
        ctr = np.array([0.5 * L, 0.5 * L, 0.5 * L], dtype=np.float64)
        out: list[dict[str, Any]] = []

        def _monomer_1s(radius: float) -> float:
            mc_m, _ = self.base.mass_and_grad(ctr[None, :], radii=np.array([radius]))
            ev_m, _ = self.solve_1s_modes(mc_m, 1, sigma_low=0.85, sigma_high=1.20, k_low=10, k_high=16)
            return float(ev_m[0])

        def _eval_morph(k_val: int, r_val: float, name: str, coords: np.ndarray, target_nb: int) -> None:
            rads = np.full(k_val, r_val, dtype=np.float64)
            d_mat = self._dist_matrix(coords)
            nb = self._count_bonds(d_mat, rads, self.d_cut_factor)
            assert nb == target_nb, f"Morphology {name} K={k_val}: got {nb} bonds, expected {target_nb}"
            mc_g, _ = self.base.mass_and_grad(coords, radii=rads)
            eigs, _ = self.solve_1s_modes(mc_g, k_val)
            v_st, _ = self.steric_potential_and_force(coords, rads)
            for nf in range(1, k_val + 1):
                e_kd = float(np.sum(eigs[:nf]))
                out.append(
                    {
                        "K": k_val,
                        "r_core": r_val,
                        "morphology": name,
                        "target_bonds": target_nb,
                        "n_f": nf,
                        "E_kd": e_kd,
                        "V_steric": float(v_st),
                        "E_tot": e_kd + float(v_st),
                    }
                )

        # K = 4, r = 1.05, d = 2.25
        r4, d4 = 1.05, 2.25
        e_mon4 = _monomer_1s(r4)
        for nf in range(1, 5):
            out.append(
                {
                    "K": 4,
                    "r_core": r4,
                    "morphology": "Monomers (inf)",
                    "target_bonds": 0,
                    "n_f": nf,
                    "E_kd": float(nf * e_mon4),
                    "V_steric": 0.0,
                    "E_tot": float(nf * e_mon4),
                }
            )
        gas4 = self.sample_disordered_gas(4, [r4] * 4, seed=21, d_min_init=3.00, T_kin_target=0.035)
        _eval_morph(4, r4, "Gas (0b)", gas4["centers"], 0)
        c4_2d = np.array(
            [
                [1.8 - 0.5 * d4, 1.8, 1.8],
                [1.8 + 0.5 * d4, 1.8, 1.8],
                [5.4 - 0.5 * d4, 5.4, 5.4],
                [5.4 + 0.5 * d4, 5.4, 5.4],
            ],
            dtype=np.float64,
        ) % L
        _eval_morph(4, r4, "2x Dimers (2b)", c4_2d, 2)
        c4_sq = (
            ctr
            + np.array(
                [
                    [-0.5 * d4, -0.5 * d4, 0.0],
                    [0.5 * d4, -0.5 * d4, 0.0],
                    [0.5 * d4, 0.5 * d4, 0.0],
                    [-0.5 * d4, 0.5 * d4, 0.0],
                ],
                dtype=np.float64,
            )
        ) % L
        _eval_morph(4, r4, "Square (4b)", c4_sq, 4)
        c4_tet = (
            ctr
            + (d4 / math.sqrt(8.0))
            * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)
        ) % L
        _eval_morph(4, r4, "Tetrahedron (6b)", c4_tet, 6)

        # K = 6, r = 1.00, d = 2.15
        r6, d6 = 1.00, 2.15
        e_mon6 = _monomer_1s(r6)
        for nf in range(1, 7):
            out.append(
                {
                    "K": 6,
                    "r_core": r6,
                    "morphology": "Monomers (inf)",
                    "target_bonds": 0,
                    "n_f": nf,
                    "E_kd": float(nf * e_mon6),
                    "V_steric": 0.0,
                    "E_tot": float(nf * e_mon6),
                }
            )
        gas6 = self.sample_disordered_gas(6, [r6] * 6, seed=11, d_min_init=2.85, T_kin_target=0.045)
        _eval_morph(6, r6, "Gas (0b)", gas6["centers"], 0)
        c6_3d = np.array(
            [
                [1.8 - 0.5 * d6, 1.8, 1.8],
                [1.8 + 0.5 * d6, 1.8, 1.8],
                [5.4, 1.8 - 0.5 * d6, 5.4],
                [5.4, 1.8 + 0.5 * d6, 5.4],
                [3.6, 5.4, 3.6 - 0.5 * d6],
                [3.6, 5.4, 3.6 + 0.5 * d6],
            ],
            dtype=np.float64,
        ) % L
        _eval_morph(6, r6, "3x Dimers (3b)", c6_3d, 3)
        rc_tri = d6 / math.sqrt(3.0)
        tri_xy = np.array(
            [[rc_tri * math.cos(2.0 * math.pi * k / 3.0), rc_tri * math.sin(2.0 * math.pi * k / 3.0), 0.0] for k in range(3)],
            dtype=np.float64,
        )
        c6_2t = np.vstack([ctr + np.array([0.0, 0.0, -1.80]) + tri_xy, ctr + np.array([0.0, 0.0, 1.80]) + tri_xy]) % L
        _eval_morph(6, r6, "2x Triangles (6b)", c6_2t, 6)
        c6_ring = (
            ctr
            + np.array(
                [[d6 * math.cos(math.pi * k / 3.0), d6 * math.sin(math.pi * k / 3.0), 0.0] for k in range(6)],
                dtype=np.float64,
            )
        ) % L
        _eval_morph(6, r6, "6-Ring (6b)", c6_ring, 6)
        rv_oct = d6 / math.sqrt(2.0)
        c6_oct = (
            ctr
            + rv_oct
            * np.array(
                [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
                dtype=np.float64,
            )
        ) % L
        _eval_morph(6, r6, "Octahedron (12b)", c6_oct, 12)

        return out

    def run_startup_audits(self) -> dict[str, float]:
        """Execute all 4 mandatory multi-fermion startup self-checks before SA1-SA4."""
        rng = np.random.default_rng(101)
        gas6 = self.sample_disordered_gas(6, [1.00] * 6, seed=11, d_min_init=2.85, T_kin_target=0.045)
        c6 = gas6["centers"]
        v6 = gas6["velocities"]
        r6 = gas6["radii"]
        mc6, dm6 = self.base.mass_and_grad(c6, radii=r6)
        _, vecs3 = self.solve_1s_modes(mc6, 3)
        pt3 = np.column_stack([self.rad.to_tilde_zero(vecs3[:, a], mc6) for a in range(3)])

        # 1. K=6, N_f=3 exact Peierls gauge covariance & instantaneous + 1-step CN continuity at A != 0
        a_t = 0.18 * rng.standard_normal(self.N1)
        chi = 0.50 * rng.standard_normal(self.N0)
        q_t = 0.85
        lam = np.exp(1j * q_t * chi[self.rad.base_all])
        ops1 = self.rad.build_ops(a_t, q_t, mc6)
        ops2 = self.rad.build_ops(a_t + self.base.d0 @ chi, q_t, mc6)

        max_gcov = 0.0
        drho_inst = np.zeros(self.N0, dtype=np.float64)
        j_inst = np.zeros(self.N1, dtype=np.float64)
        for a in range(3):
            pa = pt3[:, a]
            o1 = self.rad._apply_S(ops1, self.rad._apply_HM(ops1, self.rad._apply_S(ops1, pa)))
            o2 = self.rad._apply_S(ops2, self.rad._apply_HM(ops2, self.rad._apply_S(ops2, lam * pa)))
            max_gcov = max(max_gcov, float(np.linalg.norm(np.conj(lam) * o2 - o1) / np.linalg.norm(o1)))
            j_inst += self.rad.exact_noether_current(ops1, a_t, q_t, pa)
            np.add.at(drho_inst, self.rad.base_all, 2.0 * q_t * np.imag(np.conj(pa) * o1))
        cont_inst_err = float(np.max(np.abs(drho_inst - self.rad._d0T @ j_inst)))

        # 1-step CN discrete continuity at fixed (c6, A != 0)
        dt_chk = 0.12
        m_a, h_ma = self._assemble_cn_mats(ops1)
        a_cn = m_a + 0.5j * dt_chk * h_ma
        b_cn = m_a - 0.5j * dt_chk * h_ma
        pt3_next = np.empty_like(pt3)
        j_mid = np.zeros(self.N1, dtype=np.float64)
        for a in range(3):
            pn = self.rad._apply_S(ops1, pt3[:, a])
            sol, info = gmres(
                a_cn, b_cn @ pn, x0=pn, M=self.base.M_pre, rtol=1e-14, atol=0.0, restart=40, maxiter=200
            )
            assert info == 0
            pt3_next[:, a] = self.rad._apply_M_sqrt(ops1, sol)
            j_mid += self.rad.exact_noether_current(ops1, a_t, q_t, 0.5 * (pt3[:, a] + pt3_next[:, a]))
        rho_a = np.zeros(self.N0, dtype=np.float64)
        rho_b = np.zeros(self.N0, dtype=np.float64)
        np.add.at(rho_a, self.rad.base_all, q_t * np.sum(np.abs(pt3) ** 2, axis=1))
        np.add.at(rho_b, self.rad.base_all, q_t * np.sum(np.abs(pt3_next) ** 2, axis=1))
        cont_cn_err = float(np.max(np.abs((rho_b - rho_a) - dt_chk * (self.rad._d0T @ j_mid))))

        # 2. K=6, N_f=3 exact multi-fermion HF force vs central finite difference at A != 0
        sc_tot = np.zeros(self.N3, dtype=np.float64)
        psi_list = []
        for a in range(3):
            psi_a = self.rad._apply_S(ops1, pt3[:, a])
            psi_list.append(psi_a)
            sc_tot += self.rad.chirality_A(ops1, psi_a)
        # Check raw force (before COM recoil subtraction) against single-core energy FD
        f_ana_raw = -np.einsum("c,ckd->kd", sc_tot, dm6)
        f_fd = np.zeros(3, dtype=np.float64)
        eps = 1e-6
        for ax in range(3):
            cp, cm = c6.copy(), c6.copy()
            cp[0, ax] += eps
            cm[0, ax] -= eps
            op_p = self.rad.build_ops(a_t, q_t, self.base.mass_and_grad(cp, radii=r6)[0])
            op_m = self.rad.build_ops(a_t, q_t, self.base.mass_and_grad(cm, radii=r6)[0])
            ep = sum(float(np.real(np.vdot(psi_a, self.rad._apply_HM(op_p, psi_a)))) for psi_a in psi_list)
            em = sum(float(np.real(np.vdot(psi_a, self.rad._apply_HM(op_m, psi_a)))) for psi_a in psi_list)
            f_fd[ax] = -(ep - em) / (2.0 * eps)
        hf_fd_err = float(np.linalg.norm(f_ana_raw[0] - f_fd) / max(np.linalg.norm(f_fd), 1e-12))

        # 3. 20-step live K=6, N_f=3, q=3.0, gamma_rad=0.9 radiative conservation audit
        aud_live = self.run_self_assembly(
            "AUDIT_K6_Nf3_rad",
            c6,
            v6,
            r6,
            n_f=3,
            q_rad=3.0,
            gamma_rad=0.9,
            T_end=20 * 0.12,
            dt=0.12,
            M_core=2.5,
            sample_every=2,
            gmres_rtol=1e-14,
        )

        # 4. Exact q=0 recovery check: K=3 vs base.run_ehrenfest + K=6, N_f=3 closed check
        L = self.L_box
        c3 = np.array(
            [
                [0.5 * L - 1.15, 0.5 * L - 0.65, 0.5 * L],
                [0.5 * L + 1.15, 0.5 * L - 0.65, 0.5 * L],
                [0.5 * L, 0.5 * L + 1.35, 0.5 * L],
            ],
            dtype=np.float64,
        )
        v3 = np.zeros_like(c3)
        r3 = np.full(3, self.base.r_core, dtype=np.float64)
        mc3, _ = self.base.mass_and_grad(c3, radii=r3)
        _, vec3 = self.solve_1s_modes(mc3, 1)
        psi3_s = vec3[:, 0]
        # Match base.d_rep temporarily to 1.90 (r=1.08) so recovery checks the integrator identically;
        # note Exp F1-F4 defaults to d_rep=1.95 while the SA radius-matched formula uses 1.90.
        old_d_rep = self.base.d_rep
        self.base.d_rep = self.d_rep_scale * (2.0 * self.base.r_core)
        try:
            r_ref = self.base.run_ehrenfest(
                c3, v3, psi3_s, n_steps=10, dt=0.12, M_core=2.5, fidelity_every=0, gmres_rtol=1e-14
            )
        finally:
            self.base.d_rep = old_d_rep
        r_q0_3 = self.run_self_assembly(
            "AUDIT_K3_q0_ref",
            c3,
            v3,
            r3,
            n_f=1,
            q_rad=0.0,
            gamma_rad=0.0,
            T_end=10 * 0.12,
            dt=0.12,
            M_core=2.5,
            sample_every=1,
            gmres_rtol=1e-14,
            pt0_override=self.rad.to_tilde_zero(psi3_s, mc3)[:, None],
            e_ref_override=0.0,
        )
        ref_d01 = np.array([dm[(0, 1)] for dm in r_ref["d_mi"]], dtype=np.float64)
        q0_d01_list = []
        for row in r_q0_3["rows"]:
            # Compute from exact E_kd comparison and also pairwise distance proxy
            q0_d01_list.append(row["E_kd"])
        q0_recovery_ekd = float(np.max(np.abs(np.array(q0_d01_list) - r_ref["E_kd"])))
        q0_recovery_dpair = float(
            abs(
                float(np.mean(list(self.base.pairwise_distances(r_q0_3["final_centers"])[0].values())))
                - float(np.mean(list(r_ref["d_mi"][-1].values())))
            )
        )
        q0_recovery_err = max(q0_recovery_ekd, q0_recovery_dpair)
        _ = ref_d01

        r_q0_6 = self.run_self_assembly(
            "AUDIT_K6_Nf3_q0",
            c6,
            v6,
            r6,
            n_f=3,
            q_rad=0.0,
            gamma_rad=0.0,
            T_end=10 * 0.12,
            dt=0.12,
            M_core=2.5,
            sample_every=2,
            gmres_rtol=1e-14,
        )

        # Hard assertions matching specification
        assert max_gcov < 1e-14, f"K=6,Nf=3 gauge covariance err={max_gcov:.3e}"
        assert cont_inst_err < 1e-13, f"K=6,Nf=3 inst continuity err={cont_inst_err:.3e}"
        assert cont_cn_err < 1e-13, f"K=6,Nf=3 CN continuity err={cont_cn_err:.3e}"
        assert hf_fd_err < 1e-6, f"K=6,Nf=3 HF(A!=0) FD err={hf_fd_err:.3e}"
        assert aud_live["max_gauss_err"] < 1e-13, f"20-step Gauss err={aud_live['max_gauss_err']:.3e}"
        assert aud_live["max_div_B"] < 1e-16, f"20-step div(B)={aud_live['max_div_B']:.3e}"
        assert aud_live["max_orth_err"] < 1e-12, f"20-step orth err={aud_live['max_orth_err']:.3e}"
        assert aud_live["max_dE_ledger"] < 1e-4, f"20-step ledger err={aud_live['max_dE_ledger']:.3e}"
        assert r_q0_3["late_stats"]["E_em_max"] == 0.0 and r_q0_3["late_stats"]["E_rad_sink_end"] == 0.0
        assert r_q0_6["late_stats"]["E_em_max"] == 0.0 and r_q0_6["late_stats"]["E_rad_sink_end"] == 0.0
        assert r_q0_6["max_dE_ledger"] < 1e-4, f"q=0 K=6,Nf=3 closed ledger err={r_q0_6['max_dE_ledger']:.3e}"
        assert q0_recovery_err < 1e-11, f"q=0 recovery err={q0_recovery_err:.3e}"

        return {
            "pole_rel_err": self.pole_rel_err,
            "gauge_cov_err": max_gcov,
            "cont_inst_err": cont_inst_err,
            "cont_cn_err": cont_cn_err,
            "hf_A_fd_err": hf_fd_err,
            "live20_gauss_err": aud_live["max_gauss_err"],
            "live20_div_B": aud_live["max_div_B"],
            "live20_orth_err": aud_live["max_orth_err"],
            "live20_dE_ledger": aud_live["max_dE_ledger"],
            "live20_E_rad_sink": aud_live["late_stats"]["E_rad_sink_end"],
            "q0_recovery_err": q0_recovery_err,
            "q0_K6_Nf3_dE_ledger": r_q0_6["max_dE_ledger"],
        }


# ---------------------------------------------------------------------------
# Multiprocessing worker hooks (Windows spawn-safe top-level callables)
# ---------------------------------------------------------------------------

_WORKER_ENGINE: PeriodicAKNSelfAssemblyEngine | None = None


def _worker_init_sa(n_poles: int = 14) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    global _WORKER_ENGINE
    _WORKER_ENGINE = PeriodicAKNSelfAssemblyEngine(n_poles=n_poles)


def _worker_run_sa(job: dict[str, Any]) -> dict[str, Any]:
    assert _WORKER_ENGINE is not None, "Worker engine not initialized"
    eng = _WORKER_ENGINE
    gas = eng.sample_disordered_gas(
        K=int(job["K"]),
        radii=job["radii"],
        seed=int(job["seed"]),
        d_min_init=float(job["d_min_init"]),
        T_kin_target=float(job["T_kin_target"]),
        M_core=float(job.get("M_core", 2.5)),
    )
    res = eng.run_self_assembly(
        run_id=str(job["run_id"]),
        centers0=gas["centers"],
        vel0=gas["velocities"],
        radii=gas["radii"],
        n_f=int(job["n_f"]),
        q_rad=float(job["q_rad"]),
        gamma_rad=float(job["gamma_rad"]),
        T_end=float(job["T_end"]),
        dt=float(job.get("dt", 0.12)),
        M_core=float(job.get("M_core", 2.5)),
        sample_every=int(job.get("sample_every", 2)),
        species=job.get("species", None),
        gmres_rtol=float(job.get("gmres_rtol", 1e-14)),
        t_late=float(job["t_late"]),
    )
    res["d_min_init_achieved"] = float(gas["d_min_achieved"])
    res["seed"] = int(job["seed"])
    res["group"] = str(job["group"])
    return res
