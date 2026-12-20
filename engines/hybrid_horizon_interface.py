r"""Pillar 4 Engine: Hybrid Quantum Horizon Interface (3D AKN Shell + 12-Face Scrambler).

Strict isolation note:
Hybrid-Whitney module importing ``core.cochain_akn`` and
``engines.whitney_hodge_akn`` read-only.
Zero FFT libraries are imported or used anywhere.

Implements:
  - ``CarvedAKNHorizonShell``: Orphan-free carved 3D AKN spherical horizon shell
    (:math:`r_H \le \|\mathbf{x}_c\| \le R_{\mathrm{out}}`) with lumped ``M0``, exact
    non-diagonal Whitney ``M1``, ``K_bulk = d0^T M1 d0``, outer Dirichlet pinning,
    and 12 dodecahedral face-normal stretched-horizon ports.
  - ``build_cubic_cavity_port_weights``: Equal-radius 3D cubic cavity control for
    raw stretched-horizon port-weight comparison.
  - ``IcosahedralHorizonScrambler``: Matrix-free 12-qubit interacting icosahedral
    horizon scrambler (:math:`\dim = 4096`, 30 frustrated edges) with exact
    ``eigsh`` ground state and reversible ``Taylor-14`` unitary propagation.
  - ``HybridBulkHorizonEngine``: Exact bidirectional Strang-split Ehrenfest
    integrator connecting the 3D Hybrid-Whitney AKN bulk wave to the 12-qubit
    quantum horizon, plus the 12-qubit Page curve and 14-qubit antipodal
    Hayden--Preskill circuit runners.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigsh

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.cochain_akn import AKNCochainComplex  # noqa: E402
from engines.whitney_hodge_akn import PrunedWhitneyAKNComplex  # noqa: E402


# ---------------------------------------------------------------------------
# Quantum Information & Exact Sub-Hamiltonian Circuit Utilities
# ---------------------------------------------------------------------------
def vne_bits(psi: np.ndarray, subsystem: list[int] | tuple[int, ...], n_qubits: int) -> float:
    """Compute exact von Neumann entanglement entropy S(A) in bits via SVD.

    Basis index bit ``q`` maps to tensor axis ``n_qubits - 1 - q`` because
    linear indices encode ``sum_q b_q * 2^q``.
    """
    sub = sorted(set(int(q) for q in subsystem))
    if not sub or len(sub) == n_qubits:
        return 0.0
    comp = [q for q in range(n_qubits) if q not in sub]
    axes_sub = [n_qubits - 1 - q for q in sub]
    axes_comp = [n_qubits - 1 - q for q in comp]
    if len(axes_sub) > len(axes_comp):
        axes_sub, axes_comp = axes_comp, axes_sub
    psi_t = psi.reshape((2,) * n_qubits)
    mat = np.transpose(psi_t, axes_sub + axes_comp).reshape(
        1 << len(axes_sub), 1 << len(axes_comp)
    )
    sv = np.linalg.svd(mat, compute_uv=False)
    p = sv * sv
    p = p[p > 1e-15]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log2(p)))


def tripartite_i3_bits(
    psi: np.ndarray,
    p_a: list[int],
    p_b: list[int],
    p_c: list[int],
    n_qubits: int = 12,
) -> float:
    """Compute exact tripartite mutual information I_3(A:B:C) in bits."""
    return float(
        vne_bits(psi, p_a, n_qubits)
        + vne_bits(psi, p_b, n_qubits)
        + vne_bits(psi, p_c, n_qubits)
        - vne_bits(psi, p_a + p_b, n_qubits)
        - vne_bits(psi, p_a + p_c, n_qubits)
        - vne_bits(psi, p_b + p_c, n_qubits)
        + vne_bits(psi, p_a + p_b + p_c, n_qubits)
    )


def page_exact_bits(k: int, n_tot: int = 12) -> float:
    """Don Page (1993) exact Haar-random average subsystem entropy in bits."""
    m = 1 << min(k, n_tot - k)
    n = 1 << max(k, n_tot - k)
    if m == 1:
        return 0.0
    harmonic = float(np.sum(1.0 / np.arange(n + 1, m * n + 1, dtype=np.float64)))
    return float((harmonic - (m - 1) / (2.0 * n)) / math.log(2.0))


def apply_partial_swap(
    psi: np.ndarray,
    q1: int,
    q2: int,
    theta: float,
    n_qubits: int,
) -> np.ndarray:
    """Apply exact two-qubit unitary exp(-i * theta * SWAP) on qubits (q1, q2)."""
    dim = 1 << n_qubits
    idx = np.arange(dim, dtype=np.int32)
    mask = (1 << q1) | (1 << q2)
    same = ((idx >> q1) & 1) == ((idx >> q2) & 1)
    diff = ~same
    out = np.empty_like(psi)
    out[same] = np.exp(-1j * theta) * psi[same]
    c = math.cos(theta)
    s = -1j * math.sin(theta)
    out[diff] = c * psi[diff] + s * psi[idx[diff] ^ mask]
    return out


def evolve_sub_hamiltonian(
    psi: np.ndarray,
    active_qs: list[int],
    active_edges: list[tuple[int, int]],
    J_val: float,
    eta_map: dict[int, float],
    t_tot: float,
    dt: float,
    n_qubits: int,
    Delta_zz: float = 0.80,
    h_z: float = 1.25,
    h_x: float = 0.30,
) -> np.ndarray:
    """Exact matrix-free Taylor-14 unitary evolution of weighted H_ico on a qubit subset."""
    if len(active_qs) == 0 or t_tot <= 0.0:
        return psi
    dim = 1 << n_qubits
    idx = np.arange(dim, dtype=np.int32)
    H_diag = np.zeros(dim, dtype=np.float64)
    flips: list[tuple[float, np.ndarray]] = []
    for q in active_qs:
        w_q = float(eta_map[q])
        zs = np.where((idx >> q) & 1, -1.0, 1.0)
        H_diag += (h_z * w_q) * zs
        flips.append((h_x * w_q, idx ^ (1 << q)))

    swaps: list[tuple[float, np.ndarray, np.ndarray]] = []
    if J_val != 0.0:
        for u, v in active_edges:
            w_uv = math.sqrt(float(eta_map[u]) * float(eta_map[v]))
            zu = np.where((idx >> u) & 1, -1.0, 1.0)
            zv = np.where((idx >> v) & 1, -1.0, 1.0)
            H_diag += (J_val * Delta_zz * w_uv) * (zu * zv)
            diff = idx[((idx >> u) & 1) != ((idx >> v) & 1)]
            swaps.append((2.0 * J_val * w_uv, diff, diff ^ ((1 << u) | (1 << v))))

    n_steps = max(1, int(round(t_tot / dt)))
    dt_eff = t_tot / n_steps
    cur = psi.copy()
    for _ in range(n_steps):
        res = cur.copy()
        term = cur
        fac = -1j * dt_eff
        for k in range(1, 15):
            out = H_diag * term
            for c2, diff, sw in swaps:
                out[diff] += c2 * term[sw]
            for hxq, fl in flips:
                out += hxq * term[fl]
            term = (fac / k) * out
            res += term
        cur = res
    return cur


def find_antipodal_7port_subgraph(
    edges30: list[tuple[int, int]],
    eq_n: list[int],
    eq_s: list[int],
) -> tuple[list[int], list[tuple[int, int]], int]:
    """Select the maximally connected 7-port subgraph linking Port 0 (N) and Port 6 (S)."""
    best_ports: list[int] = []
    best_edges: list[tuple[int, int]] = []
    best_key = (-1, -1)
    for cn in itertools.combinations(eq_n, 3):
        for cs in itertools.combinations(eq_s, 2):
            pts = [0] + list(cn) + list(cs) + [6]
            pset = set(pts)
            es = [(u, v) for (u, v) in edges30 if u in pset and v in pset]
            degs = [sum(1 for (u, v) in es if u == p or v == p) for p in pts]
            key = (len(es), min(degs))
            if key > best_key:
                best_key = key
                best_ports = pts
                best_edges = es

    # Verify BFS graph distance(0, 6) == 3
    adj: dict[int, list[int]] = {p: [] for p in best_ports}
    for u, v in best_edges:
        adj[u].append(v)
        adj[v].append(u)
    dist = {0: 0}
    queue = [0]
    for cur in queue:
        for nb in adj[cur]:
            if nb not in dist:
                dist[nb] = dist[cur] + 1
                queue.append(nb)
    if len(dist) != 7 or dist.get(6, -1) != 3:
        raise RuntimeError(f"Antipodal 7-port subgraph connectivity unexpected: dist={dist}")
    return best_ports, best_edges, dist[6]


# ---------------------------------------------------------------------------
# Carved 3D AKN Shell + 12 Ports + Cubic Comparison Control
# ---------------------------------------------------------------------------
class CarvedAKNHorizonShell:
    """Carved orphan-free 3D Hybrid-Whitney AKN spherical shell with 12 dodecahedral ports.

    Keeps all 3-cells with centroid radius ``||x_c|| >= r_H`` inside the ``R_out``
    AKN complex, prunes to incident faces/edges/vertices, pins the outer wall
    ``r > outer_pin_r`` (Dirichlet), and leaves the inner stretched horizon skin
    ``r ~ r_H`` free to couple to the 12-qubit icosahedral scrambler.
    """

    def __init__(
        self,
        R_out: float = 6.5,
        r_H: float = 2.0,
        outer_pin_r: float = 6.0,
        sig_r: float = 0.65,
        kappa_ang: float = 6.0,
        r_port_cut: float = 3.6,
        shift: tuple[float, float, float] = (0.013, 0.017, 0.019),
    ) -> None:
        t0 = time.perf_counter()
        self.R_out = float(R_out)
        self.r_H = float(r_H)
        self.outer_pin_r = float(outer_pin_r)
        self.sig_r = float(sig_r)
        self.kappa_ang = float(kappa_ang)
        self.r_port_cut = float(r_port_cut)

        full = PrunedWhitneyAKNComplex(R_phys=R_out, shift=shift)
        cx = AKNCochainComplex(R_phys=R_out, shift=shift)
        if cx.N3 != full.N3:
            raise RuntimeError("Mismatched 3-cell count between raw and pruned AKN complex.")
        b_par = np.ascontiguousarray(cx.qc.B_par, dtype=np.float64)

        r_c = np.linalg.norm(full.cell_ctr, axis=1)
        keep_c = r_c >= r_H
        kept_idx = np.flatnonzero(keep_c)

        d2_sub = full.d2[keep_c, :]
        used_f = np.asarray(np.abs(d2_sub).sum(axis=0)).ravel() > 0
        d1_sub = full.d1[used_f, :]
        used_e = np.asarray(np.abs(d1_sub).sum(axis=0)).ravel() > 0
        d0_sub = full.d0[used_e, :]
        used_v = np.asarray(np.abs(d0_sub).sum(axis=0)).ravel() > 0

        self.N0 = int(np.sum(used_v))
        self.N1 = int(np.sum(used_e))
        self.N2 = int(np.sum(used_f))
        self.N3 = int(np.sum(keep_c))
        self.N3_full = int(full.N3)
        self.N_removed_core = int(np.sum(~keep_c))

        if abs(R_out - 6.5) < 1e-12 and abs(r_H - 2.0) < 1e-12:
            assert (self.N0, self.N1, self.N2, self.N3) == (1677, 4530, 4059, 1204), (
                f"Expected (1677, 4530, 4059, 1204), got {(self.N0, self.N1, self.N2, self.N3)}"
            )

        v2n = np.full(full.N0, -1, dtype=np.int32)
        e2n = np.full(full.N1, -1, dtype=np.int32)
        v2n[used_v] = np.arange(self.N0, dtype=np.int32)
        e2n[used_e] = np.arange(self.N1, dtype=np.int32)

        self.d0: csc_matrix = full.d0[used_e, :][:, used_v].tocsc()
        self.d1: csc_matrix = full.d1[used_f, :][:, used_e].tocsc()
        self.d2: csc_matrix = full.d2[keep_c, :][:, used_f].tocsc()
        self.d0.eliminate_zeros()
        self.d1.eliminate_zeros()
        self.d2.eliminate_zeros()

        # Verify 0 post-prune orphans
        deg_f_inc = np.asarray(np.abs(self.d2).sum(axis=0)).ravel()
        deg_e_inc = np.asarray(np.abs(self.d1).sum(axis=0)).ravel()
        deg_v_inc = np.asarray(np.abs(self.d0).sum(axis=0)).ravel()
        self.post_orphans = (
            int(np.sum(deg_v_inc == 0)),
            int(np.sum(deg_e_inc == 0)),
            int(np.sum(deg_f_inc == 0)),
        )
        assert self.post_orphans == (0, 0, 0), f"Found orphans in carved shell: {self.post_orphans}"

        # Verify face-connectedness == 1
        adj_c = np.abs(self.d2) @ np.abs(self.d2).T
        adj_c.setdiag(0)
        adj_c.eliminate_zeros()
        self.face_components, _ = connected_components(adj_c, directed=False)
        assert self.face_components == 1, f"Carved shell disconnected: {self.face_components}"

        # Verify exact nilpotency
        d1d0 = self.d1 @ self.d0
        d1d0.eliminate_zeros()
        d2d1 = self.d2 @ self.d1
        d2d1.eliminate_zeros()
        self.nnz_d1d0 = int(d1d0.nnz)
        self.nnz_d2d1 = int(d2d1.nnz)
        assert self.nnz_d1d0 == 0 and self.nnz_d2d1 == 0

        # Assemble M0 (lumped) and M1 (exact Whitney) strictly over kept 3-cells
        self.pos0 = np.ascontiguousarray(full.pos0[used_v], dtype=np.float64)
        self.r0 = np.linalg.norm(self.pos0, axis=1)
        self.rhat = self.pos0 / np.maximum(self.r0[:, None], 1e-12)
        self.outer_mask = self.r0 > self.outer_pin_r
        self.free_mask = ~self.outer_mask
        self.n_outer_pinned = int(np.sum(self.outer_mask))

        d0_full_csr = full.d0.tocsr()
        s0 = np.zeros(self.N0, dtype=np.float64)
        r1_l: list[np.ndarray] = []
        c1_l: list[np.ndarray] = []
        v1_l: list[np.ndarray] = []
        ii1, jj1 = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
        for cid in kept_idx:
            es_old = full.cell_en[int(cid)]
            vs_old = np.unique(d0_full_csr[es_old].indices)
            if len(vs_old) != 8:
                raise RuntimeError("Expected 8 vertices per golden rhombohedron.")
            vn = v2n[vs_old]
            en = e2n[es_old]
            vol = float(full.cell_vols[int(cid)])
            s0[vn] += 0.125 * vol
            loc = full.loc_M1[full.cell_abc[int(cid)]]
            r1_l.append(en[ii1].ravel())
            c1_l.append(en[jj1].ravel())
            v1_l.append(loc.ravel())

        assert np.all(s0 > 0.0)
        self.s0 = s0
        self.inv_s0 = 1.0 / s0
        self.V_tot = float(np.sum(s0))
        self.M1 = coo_matrix(
            (np.concatenate(v1_l), (np.concatenate(r1_l), np.concatenate(c1_l))),
            shape=(self.N1, self.N1),
        ).tocsc()
        self.K_bulk: csr_matrix = (self.d0.T @ self.M1 @ self.d0).tocsr()

        # 12 dodecahedral face-normal ports & 30 icosahedral edges
        self.normals = np.ascontiguousarray(np.vstack([b_par.T, -b_par.T]), dtype=np.float64)
        antipodal_dots = np.sum(self.normals[:6] * self.normals[6:], axis=1)
        assert np.allclose(antipodal_dots, -1.0, atol=1e-12)

        gram = self.normals @ self.normals.T
        edges30: list[tuple[int, int]] = []
        target_dot = 1.0 / math.sqrt(5.0)
        for i in range(12):
            for j in range(i + 1, 12):
                if abs(float(gram[i, j]) - target_dot) < 1e-10:
                    edges30.append((i, j))
        assert len(edges30) == 30, f"Expected 30 icosahedral edges, got {len(edges30)}"
        self.edges30 = edges30

        # Verify 5-regularity, diameter == 3, and dist(0, 6) == 3
        adj: list[list[int]] = [[] for _ in range(12)]
        for i, j in edges30:
            adj[i].append(j)
            adj[j].append(i)
        assert all(len(nbrs) == 5 for nbrs in adj)
        diam = 0
        dist06 = -1
        for src in range(12):
            dist = [-1] * 12
            dist[src] = 0
            q = [src]
            for cur in q:
                for nb in adj[cur]:
                    if dist[nb] < 0:
                        dist[nb] = dist[cur] + 1
                        q.append(nb)
            diam = max(diam, max(dist))
            if src == 0:
                dist06 = dist[6]
        assert diam == 3 and dist06 == 3
        self.ico_diameter = diam
        self.dist_0_6 = dist06

        # Build 12 localized stretched-horizon port kernels w_a with ||w_a||_{M0^{-1}} = 1
        rad = np.exp(-0.5 * ((self.r0 - self.r_H) / self.sig_r) ** 2) * (self.r0 <= self.r_port_cut)
        self.W_raw = np.zeros(12, dtype=np.float64)
        self.W_port = np.zeros((12, self.N0), dtype=np.float64)
        for a in range(12):
            wt = rad * np.exp(self.kappa_ang * (self.rhat @ self.normals[a] - 1.0))
            wt[self.outer_mask] = 0.0
            nrm = math.sqrt(float(np.sum(self.s0 * wt * wt)))
            if nrm <= 0.0:
                raise RuntimeError(f"Zero norm on stretched horizon port {a}.")
            self.W_raw[a] = nrm
            self.W_port[a] = (self.s0 * wt) / nrm

        diag_check = np.sum((self.W_port ** 2) * self.inv_s0[None, :], axis=1)
        self.port_dual_norm_err = float(np.max(np.abs(diag_check - 1.0)))
        assert self.port_dual_norm_err < 1e-13
        self.port_w_cv = float(np.std(self.W_raw) / np.mean(self.W_raw))

        # Hemisphere partitions & bulk diagnostic cones
        self.A6 = [a for a in range(12) if float(self.normals[a] @ self.normals[0]) > 0.0]
        self.B6 = [a for a in range(12) if float(self.normals[a] @ self.normals[0]) < 0.0]
        assert len(self.A6) == 6 and len(self.B6) == 6 and 0 in self.A6 and 6 in self.B6
        self.eq_n = [a for a in self.A6 if a != 0]
        self.eq_s = [a for a in self.B6 if a != 6]
        self.eq_all = self.eq_n + self.eq_s
        self.I3_parts = ([0, self.eq_n[0]], [self.eq_n[1], self.eq_n[2]], [6, self.eq_s[0]])

        self.north_cone = (self.rhat @ self.normals[0] > 0.7) & (self.r0 >= 2.2) & (self.r0 <= 5.8)
        self.south_cone = (self.rhat @ self.normals[6] > 0.7) & (self.r0 >= 2.2) & (self.r0 <= 5.8)
        self.build_time_s = time.perf_counter() - t0

    def make_infalling_wavepacket(
        self,
        A_in: float,
        kappa_in: float = 2.0,
        r0_pkt: float = 4.2,
        sig_pkt: float = 0.85,
        north_taper: float = 0.35,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Construct an inward-traveling 3D spherical-cap wavepacket aimed at North Pole Port 0."""
        mu = self.rhat @ self.normals[0]
        ang = np.where(
            mu > 0.0,
            np.exp(kappa_in * (mu - 1.0))
            * 0.5
            * (1.0 - np.cos(math.pi * np.clip(mu / north_taper, 0.0, 1.0))),
            0.0,
        )
        f_r = A_in * np.exp(-0.5 * ((self.r0 - r0_pkt) / sig_pkt) ** 2)
        fp_r = -((self.r0 - r0_pkt) / (sig_pkt ** 2)) * f_r
        phi0 = (r0_pkt / np.maximum(self.r0, 1e-12)) * f_r * ang
        pi0 = self.s0 * (r0_pkt / np.maximum(self.r0, 1e-12)) * fp_r * ang
        phi0[self.outer_mask] = 0.0
        pi0[self.outer_mask] = 0.0
        return phi0, pi0

    def cone_radiation_energy(
        self,
        phi_c: np.ndarray,
        pi_c: np.ndarray,
        phi_p: np.ndarray,
        pi_p: np.ndarray,
        cone_mask: np.ndarray,
    ) -> float:
        """Compute positive-definite re-radiated energy delta_phi = phi_c - phi_p in cone_mask."""
        dp = phi_c - phi_p
        dpi = pi_c - pi_p
        dpm = dp * cone_mask
        e_kin = 0.5 * float(np.sum(self.inv_s0[cone_mask] * (dpi[cone_mask] ** 2)))
        e_pot = 0.5 * float(dpm @ (self.K_bulk @ dpm))
        return e_kin + e_pot


def build_cubic_cavity_port_weights(
    normals: np.ndarray,
    r_H: float = 2.0,
    R_out: float = 6.5,
    h: float = 1.0,
    shift: tuple[float, float, float] = (0.013, 0.017, 0.019),
    sig_r: float = 0.65,
    kappa_ang: float = 6.0,
    r_port_cut: float = 3.6,
) -> dict[str, object]:
    """Build equal-radius 3D cubic shell and evaluate raw 12-port coupling weights."""
    n_rng = int(math.ceil(R_out / h)) + 2
    grid_1d = np.arange(-n_rng, n_rng + 1, dtype=np.int32)
    n_g = len(grid_1d)
    gx, gy, gz = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    pts = np.column_stack(
        [
            gx.ravel() * h + shift[0],
            gy.ravel() * h + shift[1],
            gz.ravel() * h + shift[2],
        ]
    )
    in_ball = np.linalg.norm(pts, axis=1) <= R_out
    vmap = np.full(len(pts), -1, dtype=np.int32)
    vmap[in_ball] = np.arange(int(np.sum(in_ball)), dtype=np.int32)
    pos_ball = pts[in_ball]

    s0_all = np.zeros(len(pos_ball), dtype=np.float64)
    used_v = np.zeros(len(pos_ball), dtype=bool)
    n_cells = 0
    cell_vol = h ** 3
    for ix in range(n_g - 1):
        for iy in range(n_g - 1):
            for iz in range(n_g - 1):
                corners: list[int] = []
                valid = True
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            vid = int(vmap[((ix + dx) * n_g + (iy + dy)) * n_g + (iz + dz)])
                            if vid < 0:
                                valid = False
                                break
                            corners.append(vid)
                        if not valid:
                            break
                    if not valid:
                        break
                if not valid:
                    continue
                if float(np.linalg.norm(pos_ball[corners].mean(axis=0))) >= r_H:
                    n_cells += 1
                    for vid in corners:
                        used_v[vid] = True
                        s0_all[vid] += 0.125 * cell_vol

    pos_c = pos_ball[used_v]
    s0_c = s0_all[used_v]
    rc = np.linalg.norm(pos_c, axis=1)
    rhat_c = pos_c / np.maximum(rc[:, None], 1e-12)
    rad = np.exp(-0.5 * ((rc - r_H) / sig_r) ** 2) * (rc <= r_port_cut)

    W_raw_canon = np.array(
        [
            math.sqrt(float(np.sum(s0_c * (rad * np.exp(kappa_ang * (rhat_c @ n - 1.0))) ** 2)))
            for n in normals
        ],
        dtype=np.float64,
    )

    # Rotate Port 0 -> +z to test generic non-lattice-aligned orientation
    z_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v_cr = np.cross(normals[0], z_ax)
    s_cr = float(np.linalg.norm(v_cr))
    c_cr = float(normals[0] @ z_ax)
    k_mat = np.array(
        [
            [0.0, -v_cr[2], v_cr[1]],
            [v_cr[2], 0.0, -v_cr[0]],
            [-v_cr[1], v_cr[0], 0.0],
        ],
        dtype=np.float64,
    )
    rot = np.eye(3, dtype=np.float64) + k_mat + (k_mat @ k_mat) * ((1.0 - c_cr) / max(s_cr ** 2, 1e-30))
    normals_z = normals @ rot.T
    assert np.allclose(normals_z[0], z_ax, atol=1e-12)

    W_raw_z = np.array(
        [
            math.sqrt(float(np.sum(s0_c * (rad * np.exp(kappa_ang * (rhat_c @ n - 1.0))) ** 2)))
            for n in normals_z
        ],
        dtype=np.float64,
    )

    return {
        "N0_cub": int(len(pos_c)),
        "N3_cub": int(n_cells),
        "W_raw_canon": W_raw_canon,
        "W_raw_z": W_raw_z,
        "cv_canon": float(np.std(W_raw_canon) / np.mean(W_raw_canon)),
        "cv_z": float(np.std(W_raw_z) / np.mean(W_raw_z)),
    }


# ---------------------------------------------------------------------------
# Matrix-Free 12-Qubit Icosahedral Horizon Scrambler
# ---------------------------------------------------------------------------
class IcosahedralHorizonScrambler:
    """Matrix-free 12-qubit icosahedral horizon Hamiltonian (dim = 4,096) & Taylor-14 unitary."""

    def __init__(
        self,
        edges30: list[tuple[int, int]],
        J_ico: float = -0.45,
        Delta_zz: float = 0.80,
        h_z: float = 1.25,
        h_x: float = 0.30,
    ) -> None:
        self.edges30 = list(edges30)
        self.J_ico = float(J_ico)
        self.Delta_zz = float(Delta_zz)
        self.h_z = float(h_z)
        self.h_x = float(h_x)

        self.N_q = 12
        self.dim = 1 << self.N_q
        idx_all = np.arange(self.dim, dtype=np.int32)
        self.flip_idx = [idx_all ^ (1 << q) for q in range(self.N_q)]
        self.z_sign = [np.where((idx_all >> q) & 1, -1.0, 1.0) for q in range(self.N_q)]
        self.edge_swaps: list[tuple[np.ndarray, np.ndarray]] = []
        for i, j in self.edges30:
            diff = idx_all[((idx_all >> i) & 1) != ((idx_all >> j) & 1)]
            self.edge_swaps.append((diff, diff ^ ((1 << i) | (1 << j))))

        H_diag = np.zeros(self.dim, dtype=np.float64)
        for a in range(self.N_q):
            H_diag += self.h_z * self.z_sign[a]
        if self.J_ico != 0.0:
            j_zz = self.J_ico * self.Delta_zz
            for i, j in self.edges30:
                H_diag += j_zz * (self.z_sign[i] * self.z_sign[j])
        self.H_diag = H_diag

        linop = LinearOperator(
            (self.dim, self.dim),
            matvec=lambda v: self.apply_H_eff(v, drive_x=None, shift_E=0.0),
            dtype=np.float64,
        )
        evals, evecs = eigsh(linop, k=2, which="SA", tol=1e-12)
        order = np.argsort(evals)
        self.E_GS = float(evals[order[0]])
        self.E_1 = float(evals[order[1]])
        self.gap = self.E_1 - self.E_GS
        assert self.gap > 0.10, f"Scrambler GS gap too small: {self.gap}"

        psi_gs = evecs[:, order[0]].astype(np.complex128)
        psi_gs /= np.linalg.norm(psi_gs)
        # Deterministic global phase convention (largest-magnitude component real positive)
        k_pk = int(np.argmax(np.abs(psi_gs)))
        if psi_gs[k_pk].real < 0.0:
            psi_gs = -psi_gs
        self.psi_GS = psi_gs

        evals_max = eigsh(linop, k=1, which="LA", tol=1e-6)[0]
        self.E_max = float(evals_max[0])
        self.E_mid = 0.5 * (self.E_GS + self.E_max)

        self.sx_GS = self.expect_sx(self.psi_GS)
        self.sz_GS = self.expect_sz(self.psi_GS)
        self.sx_gs_std = float(np.std(self.sx_GS))
        assert self.sx_gs_std < 1e-8, f"Ground state broke icosahedral symmetry: {self.sx_gs_std}"

    def apply_H_eff(
        self,
        psi: np.ndarray,
        drive_x: np.ndarray | None = None,
        shift_E: float = 0.0,
    ) -> np.ndarray:
        """Apply matrix-free (H_ico + sum_a drive_x[a] X_a - shift_E) to state vector psi."""
        out = (self.H_diag - shift_E) * psi
        if self.J_ico != 0.0:
            c2 = 2.0 * self.J_ico
            for diff, sw in self.edge_swaps:
                out[diff] += c2 * psi[sw]
        if drive_x is None:
            hx = self.h_x
            for q in range(self.N_q):
                out += hx * psi[self.flip_idx[q]]
        else:
            hx = self.h_x
            for q in range(self.N_q):
                out += (hx + float(drive_x[q])) * psi[self.flip_idx[q]]
        return out

    def expect_sx(self, psi: np.ndarray) -> np.ndarray:
        """Return <sigma_x^(a)> for all 12 ports."""
        return np.array(
            [float(np.vdot(psi, psi[self.flip_idx[q]]).real) for q in range(self.N_q)],
            dtype=np.float64,
        )

    def expect_sz(self, psi: np.ndarray) -> np.ndarray:
        """Return <sigma_z^(a)> for all 12 ports."""
        p2 = np.real(psi.conj() * psi)
        return np.array(
            [float(np.sum(p2 * self.z_sign[q])) for q in range(self.N_q)],
            dtype=np.float64,
        )

    def horizon_energy(self, psi: np.ndarray) -> float:
        """Return excitation energy <Psi|H_ico|Psi> - E_GS >= 0."""
        return float(np.vdot(psi, self.apply_H_eff(psi, drive_x=None, shift_E=self.E_GS)).real)

    def taylor14_step(
        self,
        psi: np.ndarray,
        drive_x: np.ndarray | None,
        dt: float,
    ) -> np.ndarray:
        """Exact unitary Taylor-14 step at frozen drive_x; symmetric under dt -> -dt."""
        if drive_x is None or float(np.max(np.abs(drive_x))) == 0.0:
            res = psi.copy()
            term = psi
            fac = -1j * dt
            for k in range(1, 15):
                term = (fac / k) * self.apply_H_eff(term, drive_x=None, shift_E=self.E_GS)
                res += term
            return res

        # Centered shift E_mid minimizes ||(H - shift) dt||; symmetric substepping keeps ||psi||-1 < 1e-13
        n_sub = max(1, int(math.ceil(float(np.sum(np.abs(drive_x))) / 10.0)))
        dt_sub = dt / n_sub
        cur = psi
        for _ in range(n_sub):
            res = cur.copy()
            term = cur
            fac = -1j * dt_sub
            for k in range(1, 15):
                term = (fac / k) * self.apply_H_eff(term, drive_x=drive_x, shift_E=self.E_mid)
                res += term
            cur = res
        return cur


# ---------------------------------------------------------------------------
# Bidirectional Hybrid Bulk-Horizon Engine & Experiment Runners
# ---------------------------------------------------------------------------
class HybridBulkHorizonEngine:
    """Reversible Strang-split Ehrenfest engine bridging 3D Whitney AKN bulk to 12-qubit horizon."""

    def __init__(self, shell: CarvedAKNHorizonShell, scrambler: IcosahedralHorizonScrambler) -> None:
        self.shell = shell
        self.scrambler = scrambler

    def energies(
        self,
        phi: np.ndarray,
        pi: np.ndarray,
        psi: np.ndarray,
        g_int: float,
        scram: IcosahedralHorizonScrambler | None = None,
    ) -> tuple[float, float, float, float]:
        """Return (H_bulk, H_hor, H_int, H_tot)."""
        sc = self.scrambler if scram is None else scram
        sh = self.shell
        h_bulk = 0.5 * float(np.sum(sh.inv_s0 * (pi ** 2))) + 0.5 * float(phi @ (sh.K_bulk @ phi))
        h_hor = sc.horizon_energy(psi)
        if g_int == 0.0:
            h_int = 0.0
        else:
            phi_p = sh.W_port @ phi
            dsx = sc.expect_sx(psi) - sc.sx_GS
            h_int = float(g_int * float(phi_p @ dsx))
        return h_bulk, h_hor, h_int, h_bulk + h_hor + h_int

    def strang_step(
        self,
        phi: np.ndarray,
        pi: np.ndarray,
        psi: np.ndarray,
        g_int: float,
        dt: float,
        scram: IcosahedralHorizonScrambler | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance (phi, pi, psi) by dt using exact symmetric 5-substep Strang splitting."""
        sc = self.scrambler if scram is None else scram
        sh = self.shell
        half_dt = 0.5 * dt

        force = sh.K_bulk @ phi
        if g_int != 0.0:
            dsx = sc.expect_sx(psi) - sc.sx_GS
            force = force + g_int * (sh.W_port.T @ dsx)
        pi_new = pi - half_dt * force
        pi_new[sh.outer_mask] = 0.0

        phi_new = phi + half_dt * (sh.inv_s0 * pi_new)
        phi_new[sh.outer_mask] = 0.0

        if g_int != 0.0:
            drive_x = g_int * (sh.W_port @ phi_new)
            psi_new = sc.taylor14_step(psi, drive_x, dt)
        else:
            psi_new = psi

        phi_new = phi_new + half_dt * (sh.inv_s0 * pi_new)
        phi_new[sh.outer_mask] = 0.0

        force2 = sh.K_bulk @ phi_new
        if g_int != 0.0:
            dsx2 = sc.expect_sx(psi_new) - sc.sx_GS
            force2 = force2 + g_int * (sh.W_port.T @ dsx2)
        pi_new = pi_new - half_dt * force2
        pi_new[sh.outer_mask] = 0.0

        return phi_new, pi_new, psi_new

    def run_trajectory(
        self,
        phi0: np.ndarray,
        pi0: np.ndarray,
        g_int: float,
        n_steps: int = 400,
        dt: float = 0.025,
        sample_every: int = 4,
        scram: IcosahedralHorizonScrambler | None = None,
        store_fields: bool = False,
    ) -> dict[str, object]:
        """Integrate the coupled 3D bulk + 12-qubit horizon system deterministically."""
        sc = self.scrambler if scram is None else scram
        sh = self.shell
        phi = phi0.copy()
        pi = pi0.copy()
        psi = sc.psi_GS.copy()

        hb0, hh0, hi0, ht0 = self.energies(phi, pi, psi, g_int, scram=sc)
        ts: list[float] = []
        hbs: list[float] = []
        hhs: list[float] = []
        his: list[float] = []
        hts: list[float] = []
        Ss: list[float] = []
        I3s: list[float] = []
        dZ0s: list[float] = []
        dZeqs: list[float] = []
        dZ6s: list[float] = []
        phis: list[np.ndarray] = []
        pis: list[np.ndarray] = []

        max_dn = 0.0
        max_dh_rel = 0.0

        for k in range(n_steps + 1):
            if k % sample_every == 0:
                hb, hh, hi, ht = self.energies(phi, pi, psi, g_int, scram=sc)
                dn = abs(float(np.linalg.norm(psi)) - 1.0)
                max_dn = max(max_dn, dn)
                if abs(ht0) > 1e-12:
                    max_dh_rel = max(max_dh_rel, abs(ht - ht0) / abs(ht0))
                sz = sc.expect_sz(psi) - sc.sz_GS
                ts.append(k * dt)
                hbs.append(hb)
                hhs.append(hh)
                his.append(hi)
                hts.append(ht)
                Ss.append(vne_bits(psi, sh.A6, 12))
                I3s.append(tripartite_i3_bits(psi, *sh.I3_parts, n_qubits=12))
                dZ0s.append(float(sz[0]))
                dZeqs.append(float(np.mean(sz[sh.eq_all])))
                dZ6s.append(float(sz[6]))
                if store_fields:
                    phis.append(phi.copy())
                    pis.append(pi.copy())
            if k < n_steps:
                phi, pi, psi = self.strang_step(phi, pi, psi, g_int, dt, scram=sc)

        return {
            "t": np.asarray(ts, dtype=np.float64),
            "H_bulk": np.asarray(hbs, dtype=np.float64),
            "H_hor": np.asarray(hhs, dtype=np.float64),
            "H_int": np.asarray(his, dtype=np.float64),
            "H_tot": np.asarray(hts, dtype=np.float64),
            "S_vN": np.asarray(Ss, dtype=np.float64),
            "I3": np.asarray(I3s, dtype=np.float64),
            "dZ0": np.asarray(dZ0s, dtype=np.float64),
            "dZ_eq": np.asarray(dZeqs, dtype=np.float64),
            "dZ6": np.asarray(dZ6s, dtype=np.float64),
            "phis": phis,
            "pis": pis,
            "H0": float(ht0),
            "S_GS": float(Ss[0]),
            "max_dNorm": float(max_dn),
            "max_dH_rel": float(max_dh_rel),
        }

    def run_exp_p4_1_reversibility(
        self,
        g_int: float = 0.55,
        A_in: float = 1.5,
        kappa_in: float = 2.0,
        dt: float = 0.025,
        n_vac: int = 40,
        n_rev: int = 60,
    ) -> dict[str, float]:
        """Exp P4-1: Vacuum fixed-point audit + exact 60+60 forward-reverse reversibility."""
        sh = self.shell
        sc = self.scrambler

        # 1. Exact static vacuum fixed point (phi = pi = 0, |Psi_GS>)
        phi_v = np.zeros(sh.N0, dtype=np.float64)
        pi_v = np.zeros(sh.N0, dtype=np.float64)
        psi_v = sc.psi_GS.copy()
        max_vac_drift = 0.0
        for _ in range(n_vac):
            phi_v, pi_v, psi_v = self.strang_step(phi_v, pi_v, psi_v, g_int, dt)
            # Strip global GS phase when measuring vector drift relative to |Psi_GS>
            ov = np.vdot(sc.psi_GS, psi_v)
            phase = ov / max(abs(ov), 1e-30)
            psi_drift = float(np.linalg.norm(psi_v - phase * sc.psi_GS))
            bulk_drift = float(np.linalg.norm(phi_v) + np.linalg.norm(pi_v))
            _, _, _, ht_v = self.energies(phi_v, pi_v, psi_v, g_int)
            max_vac_drift = max(max_vac_drift, psi_drift, bulk_drift, abs(ht_v))

        # 2. Live 60 forward + 60 reversed steps with A_in=1.5 packet aimed at Port 0
        phi0, pi0 = sh.make_infalling_wavepacket(A_in=A_in, kappa_in=kappa_in)
        psi0 = sc.psi_GS.copy()
        _, _, _, ht0 = self.energies(phi0, pi0, psi0, g_int)

        phi, pi, psi = phi0.copy(), pi0.copy(), psi0.copy()
        max_dn = 0.0
        max_dh_rel = 0.0
        for _ in range(n_rev):
            phi, pi, psi = self.strang_step(phi, pi, psi, g_int, dt)
            max_dn = max(max_dn, abs(float(np.linalg.norm(psi)) - 1.0))
            _, _, _, ht = self.energies(phi, pi, psi, g_int)
            max_dh_rel = max(max_dh_rel, abs(ht - ht0) / abs(ht0))

        for _ in range(n_rev):
            phi, pi, psi = self.strang_step(phi, pi, psi, g_int, -dt)
            max_dn = max(max_dn, abs(float(np.linalg.norm(psi)) - 1.0))

        rev_phi = float(np.linalg.norm(phi - phi0) / np.linalg.norm(phi0))
        rev_pi = float(np.linalg.norm(pi - pi0) / np.linalg.norm(pi0))
        rev_psi = float(np.linalg.norm(psi - psi0))
        return {
            "vac_fixed_point_drift": max_vac_drift,
            "max_dNorm_60_60": max_dn,
            "max_dH_rel_60_60": max_dh_rel,
            "rev_phi": rev_phi,
            "rev_pi": rev_pi,
            "rev_psi": rev_psi,
            "rev_err_max": max(rev_phi, rev_pi, rev_psi),
        }

    def run_exp_p4_2_live_antipodal(
        self,
        g_int: float = 0.65,
        A_in: float = 3.5,
        kappa_in: float = 4.0,
        dt: float = 0.025,
        n_steps: int = 400,
        sample_every: int = 4,
        t_causal_cut: float = 2.5,
    ) -> dict[str, object]:
        """Exp P4-2: Live wave absorption, scrambling & antipodal South-Pole re-radiation."""
        sh = self.shell
        scram_unc = IcosahedralHorizonScrambler(
            sh.edges30,
            J_ico=0.0,
            Delta_zz=self.scrambler.Delta_zz,
            h_z=self.scrambler.h_z,
            h_x=self.scrambler.h_x,
        )
        phi0, pi0 = sh.make_infalling_wavepacket(A_in=A_in, kappa_in=kappa_in)

        h_scr = self.run_trajectory(
            phi0, pi0, g_int=g_int, n_steps=n_steps, dt=dt, sample_every=sample_every,
            scram=self.scrambler, store_fields=True,
        )
        h_unc = self.run_trajectory(
            phi0, pi0, g_int=g_int, n_steps=n_steps, dt=dt, sample_every=sample_every,
            scram=scram_unc, store_fields=True,
        )
        h_pas = self.run_trajectory(
            phi0, pi0, g_int=0.0, n_steps=n_steps, dt=dt, sample_every=sample_every,
            scram=scram_unc, store_fields=True,
        )

        n_s = len(h_scr["t"])
        for h_run in (h_scr, h_unc, h_pas):
            e_n = np.empty(n_s, dtype=np.float64)
            e_s = np.empty(n_s, dtype=np.float64)
            for idx in range(n_s):
                e_n[idx] = sh.cone_radiation_energy(
                    h_run["phis"][idx], h_run["pis"][idx],
                    h_pas["phis"][idx], h_pas["pis"][idx], sh.north_cone,
                )
                e_s[idx] = sh.cone_radiation_energy(
                    h_run["phis"][idx], h_run["pis"][idx],
                    h_pas["phis"][idx], h_pas["pis"][idx], sh.south_cone,
                )
            h_run["E_rad_north"] = e_n
            h_run["E_rad_south"] = e_s

        ts = h_scr["t"]
        early = ts <= t_causal_cut
        int_south_scr_early = float(np.trapezoid(h_scr["E_rad_south"][early], ts[early]))
        int_south_unc_early = float(np.trapezoid(h_unc["E_rad_south"][early], ts[early]))
        max_south_scr_early = float(np.max(h_scr["E_rad_south"][early]))
        max_south_unc_early = float(np.max(h_unc["E_rad_south"][early]))
        int_south_scr_full = float(np.trapezoid(h_scr["E_rad_south"], ts))
        int_south_unc_full = float(np.trapezoid(h_unc["E_rad_south"], ts))

        dz6_scr_early = float(np.max(np.abs(h_scr["dZ6"][early])))
        dz6_unc_early = float(np.max(np.abs(h_unc["dZ6"][early])))

        h_peak_scr = float(np.max(h_scr["H_hor"]))
        h0 = float(h_scr["H0"])
        return {
            "Scrambling": h_scr,
            "Uncoupled": h_unc,
            "Passive": h_pas,
            "t_causal_cut": float(t_causal_cut),
            "peak_absorbed_E": h_peak_scr,
            "peak_absorbed_frac": h_peak_scr / h0,
            "S_max_scr": float(np.max(h_scr["S_vN"])),
            "I3_min_scr": float(np.min(h_scr["I3"])),
            "S_max_unc": float(np.max(h_unc["S_vN"])),
            "south_early_max_scr": max_south_scr_early,
            "south_early_max_unc": max_south_unc_early,
            "south_early_max_ratio": max_south_scr_early / max(max_south_unc_early, 1e-30),
            "south_early_int_scr": int_south_scr_early,
            "south_early_int_unc": int_south_unc_early,
            "south_early_int_ratio": int_south_scr_early / max(int_south_unc_early, 1e-30),
            "south_full_int_scr": int_south_scr_full,
            "south_full_int_unc": int_south_unc_full,
            "south_full_int_ratio": int_south_scr_full / max(int_south_unc_full, 1e-30),
            "dZ6_early_max_scr": dz6_scr_early,
            "dZ6_early_max_unc": dz6_unc_early,
            "dZ6_early_ratio": dz6_scr_early / max(dz6_unc_early, 1e-30),
        }

    def run_exp_p4_3_page_and_hp(
        self,
        W_raw_cub: np.ndarray,
        t_pre_page: float = 3.0,
        t_step_page: float = 1.5,
        dt_page: float = 0.05,
        t_scr_hp: float = 4.0,
        dt_hp: float = 0.025,
    ) -> dict[str, object]:
        """Exp P4-3: Geometry-weighted 12-qubit Page curve & 14-qubit antipodal HP decoding."""
        sh = self.shell
        sc = self.scrambler
        eta_akn = sh.W_raw / np.max(sh.W_raw)
        eta_cub = W_raw_cub / np.max(W_raw_cub)

        # 1. Exact 12-qubit Page Curve (dim = 4,096)
        psi0_12 = np.zeros(1 << 12, dtype=np.complex128)
        psi0_12[int("010101010101", 2)] = 1.0
        emit_12 = [6] + sh.eq_s + sh.eq_n + [0]
        page_ref = np.array([page_exact_bits(k, 12) for k in range(13)], dtype=np.float64)

        page_curves: dict[str, np.ndarray] = {}
        page_rmse: dict[str, float] = {}
        page_norm_err = 0.0
        for label, Jv, eta in (
            ("AKN", sc.J_ico, eta_akn),
            ("Cubic", sc.J_ico, eta_cub),
            ("Uncoupled", 0.0, eta_akn),
        ):
            eta_map = {q: float(eta[q]) for q in range(12)}
            active = list(range(12))
            radiation: list[int] = []
            psi = evolve_sub_hamiltonian(
                psi0_12.copy(), active, sh.edges30, Jv, eta_map,
                t_tot=t_pre_page, dt=dt_page, n_qubits=12,
                Delta_zz=sc.Delta_zz, h_z=sc.h_z, h_x=sc.h_x,
            )
            page_norm_err = max(page_norm_err, abs(float(np.linalg.norm(psi)) - 1.0))
            Ss = [0.0]
            for q_em in emit_12:
                active.remove(q_em)
                radiation.append(q_em)
                act_set = set(active)
                act_e = [e for e in sh.edges30 if e[0] in act_set and e[1] in act_set]
                if len(active) > 1:
                    psi = evolve_sub_hamiltonian(
                        psi, active, act_e, Jv, eta_map,
                        t_tot=t_step_page * eta_map[q_em], dt=dt_page, n_qubits=12,
                        Delta_zz=sc.Delta_zz, h_z=sc.h_z, h_x=sc.h_x,
                    )
                    page_norm_err = max(page_norm_err, abs(float(np.linalg.norm(psi)) - 1.0))
                Ss.append(vne_bits(psi, radiation, 12))
            arr = np.asarray(Ss, dtype=np.float64)
            page_curves[label] = arr
            page_rmse[label] = float(np.sqrt(np.mean((arr - page_ref) ** 2)))

        # 2. Exact 14-qubit Antipodal Hayden-Preskill Circuit (dim = 16,384)
        hp_ports, hp_edges_p, hp_dist06 = find_antipodal_7port_subgraph(
            sh.edges30, sh.eq_n, sh.eq_s
        )
        # Register: 0 = R (Bell partner of q=1 at North Port 0); 1,8..13 = 7 horizon qubits
        # Early radiation qubits: 2..7 entangled with 8..13. South Pole Port 6 = qubit 13.
        hp_qs = [1, 8, 9, 10, 11, 12, 13]
        p2q = dict(zip(hp_ports, hp_qs))
        hp_edges = [(p2q[u], p2q[v]) for (u, v) in hp_edges_p]
        adj_hp: dict[int, list[int]] = {q: [] for q in hp_qs}
        for u, v in hp_edges:
            adj_hp[u].append(v)
            adj_hp[v].append(u)

        psi0_14 = np.zeros(1 << 14, dtype=np.complex128)
        bell_pairs = [(0, 1), (2, 8), (3, 9), (4, 10), (5, 11), (6, 12), (7, 13)]
        amp = 2.0 ** -3.5
        for mask in range(1 << 7):
            iv = 0
            for b, (p, q) in enumerate(bell_pairs):
                if (mask >> b) & 1:
                    iv |= (1 << p) | (1 << q)
            psi0_14[iv] = amp

        # Emit strictly from opposite hemisphere outward: South Pole Port 6 (q=13), S neighbors, N neighbors
        emit_south = [p2q[p] for p in reversed(hp_ports) if p != 0]

        hp_i_el: dict[str, np.ndarray] = {}
        hp_i_brem: dict[str, np.ndarray] = {}
        hp_comp_err = 0.0
        hp_norm_err = 0.0
        for label, Jv, eta in (
            ("AKN", sc.J_ico, eta_akn),
            ("Cubic", sc.J_ico, eta_cub),
            ("Uncoupled", 0.0, eta_akn),
        ):
            eta_map_14 = {p2q[p]: float(eta[p]) for p in hp_ports}
            psi = evolve_sub_hamiltonian(
                psi0_14.copy(), hp_qs, hp_edges, Jv, eta_map_14,
                t_tot=t_scr_hp, dt=dt_hp, n_qubits=14,
                Delta_zz=sc.Delta_zz, h_z=sc.h_z, h_x=sc.h_x,
            )
            hp_norm_err = max(hp_norm_err, abs(float(np.linalg.norm(psi)) - 1.0))

            b_rem = list(hp_qs)
            i_el_list: list[float] = []
            i_br_list: list[float] = []
            for k_late in range(7):
                if k_late > 0:
                    q_em = emit_south[k_late - 1]
                    b_rem.remove(q_em)
                    # Geometry-weighted partial reflection back into remaining scrambler (for interacting horizons)
                    if Jv != 0.0 and len(b_rem) > 0 and (1.0 - eta_map_14[q_em]) > 1e-12:
                        nbrs = [nb for nb in adj_hp[q_em] if nb in b_rem]
                        nb = nbrs[0] if nbrs else b_rem[0]
                        theta = 0.5 * math.pi * (1.0 - eta_map_14[q_em])
                        psi = apply_partial_swap(psi, q_em, nb, theta, 14)

                s_r = vne_bits(psi, [0], 14)
                s_b = vne_bits(psi, b_rem, 14)
                s_rb = vne_bits(psi, [0] + b_rem, 14)
                i_el = s_r + s_rb - s_b
                i_b = s_r + s_b - s_rb
                hp_comp_err = max(hp_comp_err, abs(i_el + i_b - 2.0))
                i_el_list.append(i_el)
                i_br_list.append(i_b)

            hp_i_el[label] = np.asarray(i_el_list, dtype=np.float64)
            hp_i_brem[label] = np.asarray(i_br_list, dtype=np.float64)

        return {
            "hp_ports": hp_ports,
            "hp_dist06": hp_dist06,
            "hp_n_edges": len(hp_edges),
            "page_ref": page_ref,
            "page_curves": page_curves,
            "page_rmse": page_rmse,
            "page_norm_err": page_norm_err,
            "hp_i_el": hp_i_el,
            "hp_i_brem": hp_i_brem,
            "hp_comp_err": hp_comp_err,
            "hp_norm_err": hp_norm_err,
        }

    def run_exp_p4_4_thermo_sweep(
        self,
        amplitudes: tuple[float, ...] = (0.6, 1.0, 1.5, 2.2, 3.0, 4.0),
        g_int: float = 0.65,
        kappa_in: float = 2.0,
        dt: float = 0.025,
        n_steps: int = 360,
        t_win: tuple[float, float] = (4.5, 8.5),
    ) -> dict[str, object]:
        """Exp P4-4: Emergent discrete horizon heating curve Delta S_hor vs Delta E_hor."""
        sh = self.shell
        rows: list[dict[str, float]] = []
        for A_in in amplitudes:
            phi0, pi0 = sh.make_infalling_wavepacket(A_in=float(A_in), kappa_in=kappa_in)
            h_res = self.run_trajectory(
                phi0, pi0, g_int=g_int, n_steps=n_steps, dt=dt, sample_every=4,
                scram=self.scrambler, store_fields=False,
            )
            ts = h_res["t"]
            win = (ts >= t_win[0]) & (ts <= t_win[1])
            dE_hor = float(np.mean(h_res["H_hor"][win]))
            S_late = float(np.mean(h_res["S_vN"][win]))
            dS_hor = S_late - float(h_res["S_GS"])
            rows.append(
                {
                    "A_in": float(A_in),
                    "H0_init": float(h_res["H0"]),
                    "dE_hor": dE_hor,
                    "S_hor_abs": S_late,
                    "dS_hor": dS_hor,
                    "S_max": float(np.max(h_res["S_vN"])),
                    "I3_min": float(np.min(h_res["I3"])),
                    "max_dNorm": float(h_res["max_dNorm"]),
                    "max_dH_rel": float(h_res["max_dH_rel"]),
                }
            )

        dE_arr = np.array([r["dE_hor"] for r in rows], dtype=np.float64)
        dS_arr = np.array([r["dS_hor"] for r in rows], dtype=np.float64)
        A_arr = np.array([r["A_in"] for r in rows], dtype=np.float64)

        # Effective inverse temperature fits: full sweep & inelastic branch (A_in >= 1.0)
        slope_full, intercept_full = np.polyfit(dE_arr, dS_arr, 1)
        ss_tot_full = float(np.sum((dS_arr - np.mean(dS_arr)) ** 2))
        ss_res_full = float(np.sum((dS_arr - (slope_full * dE_arr + intercept_full)) ** 2))
        r2_full = 1.0 - ss_res_full / max(ss_tot_full, 1e-30)

        inel = A_arr >= 1.0
        slope_in, intercept_in = np.polyfit(dE_arr[inel], dS_arr[inel], 1)
        ss_tot_in = float(np.sum((dS_arr[inel] - np.mean(dS_arr[inel])) ** 2))
        ss_res_in = float(np.sum((dS_arr[inel] - (slope_in * dE_arr[inel] + intercept_in)) ** 2))
        r2_in = 1.0 - ss_res_in / max(ss_tot_in, 1e-30)

        return {
            "rows": rows,
            "beta_eff_full": float(slope_full),
            "intercept_full": float(intercept_full),
            "r2_full": float(r2_full),
            "beta_eff_inelastic": float(slope_in),
            "intercept_inelastic": float(intercept_in),
            "r2_inelastic": float(r2_in),
            "page_ceiling_6q": page_exact_bits(6, 12),
            "max_dNorm_all": max(r["max_dNorm"] for r in rows),
            "strictly_monotone_dS": all(dS_arr[i + 1] > dS_arr[i] for i in range(len(dS_arr) - 1)),
            "strictly_monotone_dE_inelastic": all(
                dE_arr[inel][i + 1] > dE_arr[inel][i] for i in range(int(np.sum(inel)) - 1)
            ),
        }
