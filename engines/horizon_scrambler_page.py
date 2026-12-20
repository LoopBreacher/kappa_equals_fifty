r"""Phase 15 Engine: Interacting 12-Face Horizon Scrambler, Page Curve,
Hayden–Preskill Mirror, Fast OTOC & kappa = 50 Remnant Capacity Audit.

Implements exact, matrix-free many-body unitary quantum evolution via
tensor-axis 1-qubit and 2-qubit contractions (``np.tensordot`` / ``np.moveaxis``)
and symmetric 2nd-order Suzuki–Trotter sweeps strictly along nearest-neighbor
edges of each finite horizon topology — zero dense 2^N x 2^N Hamiltonians,
zero all-to-all couplings, and zero FFTs.

Experiments:
  - Exp 15A: Exact 12-face (icosahedral dual) Page curve & Born–Infeld remnant
             compatibility (N = 12, dim = 4,096) vs. exact Page (1993) and
             slow-scrambling 1D ring control, plus exact time-reversal unitarity.
  - Exp 15B: Exact 14-qubit Hayden–Preskill "information mirror" decoding
             (dim = 16,384) comparing non-interacting, 1D chain, and frustrated
             icosahedral cap horizons, plus scrambling-speed sweep at k_late = 3.
  - Exp 15C: Exact antipodal OTOC butterfly growth & negative tripartite mutual
             information I_3(A:B:C) < 0 (N = 12) across Icosahedron (30 edges),
             Hexagonal/Cubic Prism (18 edges), and 1D Ring (12 edges) under
             BOTH bare_hardware (J = 1) and equal_energy (J_eff = 12 / E) modes.
  - Exp 15D: Platonic kappa = |G*| E_f / F = 2 E_f^2 maximality (kappa_max = 50)
             and hard kappa = 50 "no bag-of-gold" remnant bit ceiling vs.
             Phase 13E-3 AKN horizon skin entropy S_BH(R_0).

Scientific Scope:
  - Exp 15C explicitly reports both bare_hardware (J = 1 per physical bond,
    capturing 5-regular connectivity and diameter-3 speedup) and equal_energy
    (J_eff = 12 / N_edges, normalizing total bond coupling budget) so hardware
    connectivity vs. bond-dilution effects are completely transparent.
"""

from __future__ import annotations

from collections import deque
import math
import time

import numpy as np

from core.cochain_akn import AKNCochainComplex
from core.constants import KAPPA

# Exact Platonic cell symmetry constants: kappa = |G*| * E_f / F = 2 * E_f^2
PLATONIC_CELLS: tuple[tuple[str, int, int, int], ...] = (
    ("Tetrahedron", 24, 4, 3),
    ("Octahedron", 48, 8, 3),
    ("Icosahedron", 120, 20, 3),
    ("Cube", 48, 6, 4),
    ("Dodecahedron", 120, 12, 5),
)


# ---------------------------------------------------------------------------
# Exact Matrix-Free Many-Body Tensor-Contraction Primitives
# ---------------------------------------------------------------------------
def u1_gate(hx: float, hz: float, dt_half: float) -> np.ndarray:
    """Exact 1-qubit unitary exp(-i * dt_half * (hx * X + hz * Z)).

    Uses ``abs(w) < 1e-15`` so negative ``dt_half`` during exact backward
    time-reversal and OTOC Heisenberg propagation is never truncated to identity.
    """
    w = float(math.hypot(hx, hz) * dt_half)
    if abs(w) < 1e-15:
        return np.eye(2, dtype=np.complex128)
    s = math.sin(w) / w
    c = math.cos(w)
    ax = hx * dt_half * s
    az = hz * dt_half * s
    return np.array(
        [[c - 1j * az, -1j * ax], [-1j * ax, c + 1j * az]],
        dtype=np.complex128,
    )


def u2_xxz(J_eff: float, Delta: float, dt: float) -> np.ndarray:
    """Exact 2-qubit XXZ bond unitary exp(-i * dt * J_eff * (XX + YY + Delta*ZZ))."""
    e_p = np.exp(-1j * J_eff * Delta * dt)
    e_m = np.exp(+1j * J_eff * Delta * dt)
    c = math.cos(2.0 * J_eff * dt)
    s = math.sin(2.0 * J_eff * dt)
    U = np.zeros((4, 4), dtype=np.complex128)
    U[0, 0] = e_p
    U[3, 3] = e_p
    U[1, 1] = e_m * c
    U[2, 2] = e_m * c
    U[1, 2] = -1j * e_m * s
    U[2, 1] = -1j * e_m * s
    return U.reshape(2, 2, 2, 2)


def apply_1q(psi: np.ndarray, U: np.ndarray, q: int) -> np.ndarray:
    """Apply a 2x2 unitary gate to qubit axis ``q`` via exact tensor contraction."""
    out = np.tensordot(U, psi, axes=([1], [q]))
    return np.moveaxis(out, 0, q)


def apply_2q(psi: np.ndarray, U2: np.ndarray, u: int, v: int) -> np.ndarray:
    """Apply a (2,2,2,2) unitary gate to symmetric XXZ pair ``(u, v)``."""
    if u > v:
        u, v = v, u
    out = np.tensordot(U2, psi, axes=([2, 3], [u, v]))
    return np.moveaxis(out, [0, 1], [u, v])


def apply_z(psi: np.ndarray, q: int) -> np.ndarray:
    """Apply exact Pauli-Z operator on qubit axis ``q``."""
    out = psi.copy()
    slc = [slice(None)] * psi.ndim
    slc[q] = 1
    out[tuple(slc)] *= -1.0
    return out


def trotter_step(
    psi: np.ndarray,
    U1_map: dict[int, np.ndarray] | list[np.ndarray],
    U2: np.ndarray,
    edges: list[tuple[int, int]],
    active: list[int],
    reverse: bool = False,
) -> np.ndarray:
    """Symmetric 2nd-order Suzuki–Trotter sweep on active sites and nearest-neighbor edges."""
    for q in active:
        psi = apply_1q(psi, U1_map[q], q)
    bond_seq = reversed(edges) if reverse else edges
    for u, v in bond_seq:
        psi = apply_2q(psi, U2, u, v)
    for q in active:
        psi = apply_1q(psi, U1_map[q], q)
    return psi


def color_edges_disjoint(
    edges: list[tuple[int, int]],
) -> tuple[list[list[tuple[int, int]]], list[tuple[int, int]]]:
    """Deterministically partition edges into vertex-disjoint matchings.

    Grouping edges into commuting parallel layers prevents ascending-index
    sequential cascade bias across a single Trotter sweep.
    """
    colors: list[list[tuple[int, int]]] = []
    for u, v in edges:
        edge = (min(u, v), max(u, v))
        placed = False
        for layer in colors:
            used = {x for ab in layer for x in ab}
            if edge[0] not in used and edge[1] not in used:
                layer.append(edge)
                placed = True
                break
        if not placed:
            colors.append([edge])
    flat = [e for layer in colors for e in layer]
    return colors, flat


def vne_bits(psi: np.ndarray, subsystem: list[int] | tuple[int, ...]) -> float:
    """Exact von Neumann entanglement entropy S(A) in bits via SVD on smaller bipartition."""
    n_tot = psi.ndim
    sub = list(subsystem)
    comp = [q for q in range(n_tot) if q not in sub]
    if not sub or not comp:
        return 0.0
    if len(sub) > len(comp):
        sub, comp = comp, sub
    mat = np.transpose(psi, sub + comp).reshape(1 << len(sub), 1 << len(comp))
    sv = np.linalg.svd(mat, compute_uv=False)
    p = sv * sv
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log2(p)))


def tripartite_i3_bits(psi: np.ndarray) -> float:
    """Exact tripartite mutual information I_3(A:B:C) on disjoint 3-qubit blocks."""
    A = [0, 1, 2]
    B = [3, 4, 5]
    C = [6, 7, 8]
    return (
        vne_bits(psi, A)
        + vne_bits(psi, B)
        + vne_bits(psi, C)
        - vne_bits(psi, A + B)
        - vne_bits(psi, A + C)
        - vne_bits(psi, B + C)
        + vne_bits(psi, A + B + C)
    )


def page_exact_bits(k: int, n_tot: int = 12) -> float:
    """Don Page (1993) exact Haar-random average subsystem entropy in bits."""
    m = 1 << min(k, n_tot - k)
    n = 1 << max(k, n_tot - k)
    if m == 1:
        return 0.0
    harmonic_sum = float(np.sum(1.0 / np.arange(n + 1, m * n + 1, dtype=np.float64)))
    return float((harmonic_sum - (m - 1) / (2.0 * n)) / math.log(2.0))


def make_disordered_fields(
    n_sites: int,
    seed: int,
    hx0: float = 0.81,
    hz0: float = 0.47,
    rel_sigma: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 15% site-specific Gaussian field disorder breaking symmetry degeneracies."""
    rng = np.random.default_rng(seed)
    hx = hx0 * (1.0 + rel_sigma * rng.normal(size=n_sites))
    hz = hz0 * (1.0 + rel_sigma * rng.normal(size=n_sites))
    return hx, hz


# ---------------------------------------------------------------------------
# Horizon Graph Builders & Topological Audits
# ---------------------------------------------------------------------------
def graph_stats(n_nodes: int, edges: list[tuple[int, int]]) -> tuple[int, int, int, int]:
    """Return (n_edges, deg_min, deg_max, diameter) using exact all-pairs BFS."""
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    degs = [len(nbrs) for nbrs in adj]
    diam = 0
    for src in range(n_nodes):
        dist = [-1] * n_nodes
        dist[src] = 0
        q: deque[int] = deque([src])
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                if dist[nb] < 0:
                    dist[nb] = dist[cur] + 1
                    q.append(nb)
        if min(dist) < 0:
            raise ValueError("Graph is disconnected")
        diam = max(diam, max(dist))
    return len(edges), min(degs), max(degs), diam


def build_icosahedron_12() -> tuple[list[tuple[int, int]], int, dict[str, int]]:
    """Exact 12-vertex icosahedron (dual of 12-face dodecahedron): 30 edges, deg 5, diam 3."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    verts: list[list[float]] = []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            verts.append([0.0, s1, s2 * phi])
            verts.append([s1, s2 * phi, 0.0])
            verts.append([s2 * phi, 0.0, s1])
    V = np.asarray(verts, dtype=np.float64)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    dots = V @ V.T
    raw_edges = [
        (i, j)
        for i in range(12)
        for j in range(i + 1, 12)
        if abs(dots[i, j] - 1.0 / math.sqrt(5.0)) < 1e-6
    ]
    anti_0 = int(np.argmin(dots[0]))
    colors, edges_col = color_edges_disjoint(raw_edges)
    n_e, dmin, dmax, diam = graph_stats(12, edges_col)
    meta = {
        "n_edges": n_e,
        "deg_min": dmin,
        "deg_max": dmax,
        "diameter": diam,
        "n_colors": len(colors),
    }
    return edges_col, anti_0, meta


def build_hex_prism_12() -> tuple[list[tuple[int, int]], int, dict[str, int]]:
    """Exact 12-vertex 3-regular Hexagonal/Cubic Prism: 18 edges, deg 3, diam 4."""
    raw_edges = (
        [(2 * i, 2 * ((i + 1) % 6)) for i in range(6)]
        + [(2 * i + 1, 2 * ((i + 1) % 6) + 1) for i in range(6)]
        + [(2 * i, 2 * i + 1) for i in range(6)]
    )
    raw_edges = sorted((min(u, v), max(u, v)) for u, v in raw_edges)
    colors, edges_col = color_edges_disjoint(raw_edges)
    n_e, dmin, dmax, diam = graph_stats(12, edges_col)
    meta = {
        "n_edges": n_e,
        "deg_min": dmin,
        "deg_max": dmax,
        "diameter": diam,
        "n_colors": len(colors),
    }
    return edges_col, 7, meta


def build_ring_12() -> tuple[list[tuple[int, int]], int, dict[str, int]]:
    """Exact 12-vertex periodic 1D ring: 12 edges, deg 2, diam 6."""
    raw_edges = sorted((min(i, (i + 1) % 12), max(i, (i + 1) % 12)) for i in range(12))
    colors, edges_col = color_edges_disjoint(raw_edges)
    n_e, dmin, dmax, diam = graph_stats(12, edges_col)
    meta = {
        "n_edges": n_e,
        "deg_min": dmin,
        "deg_max": dmax,
        "diameter": diam,
        "n_colors": len(colors),
    }
    return edges_col, 6, meta


def build_ico_cap_7() -> tuple[list[tuple[int, int]], dict[str, int]]:
    """7-qubit frustrated pentagonal bipyramid / icosahedral cap on qubits 1..7 (15 edges)."""
    raw_edges = (
        [(1, q) for q in range(2, 7)]
        + [(2, 3), (3, 4), (4, 5), (5, 6), (2, 6)]
        + [(2, 7), (3, 7), (4, 7), (5, 7), (6, 7)]
    )
    raw_edges = sorted((min(u, v), max(u, v)) for u, v in raw_edges)
    colors, edges_col = color_edges_disjoint(raw_edges)
    return edges_col, {"n_edges": len(edges_col), "n_colors": len(colors)}


def build_chain_7() -> tuple[list[tuple[int, int]], dict[str, int]]:
    """7-qubit unfrustrated 1D chain on qubits 1..7 (6 edges)."""
    raw_edges = [(q, q + 1) for q in range(1, 7)]
    colors, edges_col = color_edges_disjoint(raw_edges)
    return edges_col, {"n_edges": len(edges_col), "n_colors": len(colors)}


# ---------------------------------------------------------------------------
# Phase 15 Engine
# ---------------------------------------------------------------------------
class Phase15HorizonScramblerEngine:
    """Exact matrix-free many-body quantum scrambler engine for Phase 15."""

    def run_exp15a_page_curve(
        self,
        dt: float = 0.28,
        seed: int = 120,
        J: float = 1.0,
        Delta: float = 0.73,
    ) -> dict[str, object]:
        """Exp 15A: Exact 12-face Page curve, BI remnant freeze & time-reversal audit."""
        t0 = time.perf_counter()
        ico_edges, _, ico_meta = build_icosahedron_12()
        ring_edges, _, ring_meta = build_ring_12()

        hx, hz = make_disordered_fields(12, seed=seed)
        U1_fwd = [u1_gate(float(hx[q]), float(hz[q]), +0.5 * dt) for q in range(12)]
        U1_bwd = [u1_gate(float(hx[q]), float(hz[q]), -0.5 * dt) for q in range(12)]
        U2_fwd = u2_xxz(J, Delta, +dt)
        U2_bwd = u2_xxz(J, Delta, -dt)

        # Initial pure collapsed-star product state |010101010101>
        psi0 = np.zeros(1 << 12, dtype=np.complex128)
        psi0[int("010101010101", 2)] = 1.0
        psi0 = psi0.reshape((2,) * 12)

        # Exact 6-step forward + 6-step reversed unitary time-reversal audit on Ico
        psi_rev = psi0.copy()
        full_act = list(range(12))
        for _ in range(6):
            psi_rev = trotter_step(psi_rev, U1_fwd, U2_fwd, ico_edges, full_act, reverse=False)
        for _ in range(6):
            psi_rev = trotter_step(psi_rev, U1_bwd, U2_bwd, ico_edges, full_act, reverse=True)
        rev_err = float(np.linalg.norm(psi_rev - psi0))

        def _evolve_curve(
            edges: list[tuple[int, int]],
            n_pre: int,
            n_between: int,
            rem_freeze: int,
        ) -> tuple[list[float], float]:
            psi = psi0.copy()
            active = list(range(12))
            radiation: list[int] = []
            max_norm = abs(float(np.vdot(psi, psi).real) - 1.0)
            for _ in range(n_pre):
                psi = trotter_step(psi, U1_fwd, U2_fwd, edges, active, reverse=False)
                max_norm = max(max_norm, abs(float(np.vdot(psi, psi).real) - 1.0))

            entropies = [vne_bits(psi, radiation)]
            for _ in range(1, 13):
                if len(active) > rem_freeze:
                    q_emit = active.pop(0)
                    radiation.append(q_emit)
                    active_set = set(active)
                    act_edges = [e for e in edges if e[0] in active_set and e[1] in active_set]
                    for _ in range(n_between):
                        psi = trotter_step(psi, U1_fwd, U2_fwd, act_edges, active, reverse=False)
                    max_norm = max(max_norm, abs(float(np.vdot(psi, psi).real) - 1.0))
                entropies.append(vne_bits(psi, radiation))
            return entropies, max_norm

        s_ico_full, err_full = _evolve_curve(ico_edges, n_pre=6, n_between=4, rem_freeze=0)
        s_ico_rem2, err_r2 = _evolve_curve(ico_edges, n_pre=6, n_between=4, rem_freeze=2)
        s_ico_rem3, err_r3 = _evolve_curve(ico_edges, n_pre=6, n_between=4, rem_freeze=3)
        s_ring_slow, err_rs = _evolve_curve(ring_edges, n_pre=2, n_between=1, rem_freeze=0)

        page_ref = [page_exact_bits(k, 12) for k in range(13)]
        max_norm_err = max(err_full, err_r2, err_r3, err_rs)

        rows: list[dict[str, float | int]] = []
        abs_errs: list[float] = []
        for k in range(13):
            abs_err = abs(s_ico_full[k] - page_ref[k])
            abs_errs.append(abs_err)
            rows.append(
                {
                    "k_emitted": k,
                    "S_page_exact": page_ref[k],
                    "S_ico_full": s_ico_full[k],
                    "S_ico_bi_rem2": s_ico_rem2[k],
                    "S_ico_bi_rem3": s_ico_rem3[k],
                    "S_ring_slow": s_ring_slow[k],
                    "abs_err_ico_page": abs_err,
                }
            )

        ico_rmse = float(math.sqrt(sum(e * e for e in abs_errs) / len(abs_errs)))
        return {
            "rows": rows,
            "ico_meta": ico_meta,
            "ring_meta": ring_meta,
            "max_norm_err": max_norm_err,
            "rev_err": rev_err,
            "ico_rmse": ico_rmse,
            "S_ico_peak": float(max(s_ico_full)),
            "S_ico_end": float(s_ico_full[-1]),
            "S_rem2_peak": float(max(s_ico_rem2)),
            "S_rem2_end": float(s_ico_rem2[-1]),
            "S_rem3_end": float(s_ico_rem3[-1]),
            "S_ring_peak": float(max(s_ring_slow)),
            "runtime_s": time.perf_counter() - t0,
        }

    def run_exp15b_hayden_preskill(
        self,
        dt_decode: float = 0.30,
        dt_sweep: float = 0.25,
        seed: int = 77,
        J: float = 1.0,
        Delta: float = 0.73,
    ) -> dict[str, object]:
        """Exp 15B: Exact 14-qubit Hayden–Preskill mirror decoding & scrambling-time sweep."""
        t0 = time.perf_counter()
        ico_cap_edges, ico_cap_meta = build_ico_cap_7()
        chain_edges, chain_meta = build_chain_7()

        # 7 pure Bell pairs: (0,1), (2,8), (3,9), (4,10), (5,11), (6,12), (7,13)
        psi0 = np.zeros((2,) * 14, dtype=np.complex128)
        bell_pairs = [(0, 1), (2, 8), (3, 9), (4, 10), (5, 11), (6, 12), (7, 13)]
        amp = 2.0 ** -3.5
        for mask in range(1 << 7):
            idx = [0] * 14
            for b, (p, q) in enumerate(bell_pairs):
                bit = (mask >> b) & 1
                idx[p] = bit
                idx[q] = bit
            psi0[tuple(idx)] = amp

        hx, hz = make_disordered_fields(7, seed=seed)
        horizon_nodes = [1, 2, 3, 4, 5, 6, 7]
        emit_order = [7, 2, 3, 4, 5, 6, 1]

        U1_dec = {1 + i: u1_gate(float(hx[i]), float(hz[i]), +0.5 * dt_decode) for i in range(7)}
        U2_dec = u2_xxz(J, Delta, +dt_decode)

        U1_swp = {1 + i: u1_gate(float(hx[i]), float(hz[i]), +0.5 * dt_sweep) for i in range(7)}
        U2_swp = u2_xxz(J, Delta, +dt_sweep)

        def _mutual_infos(psi: np.ndarray, b_rem: list[int]) -> tuple[float, float, float]:
            s0 = vne_bits(psi, [0])
            sb = vne_bits(psi, b_rem)
            s0b = vne_bits(psi, [0] + b_rem)
            i_r_el = float(s0 + s0b - sb)
            i_r_brem = float(s0 + sb - s0b)
            err = abs(i_r_el + i_r_brem - 2.0)
            return i_r_el, i_r_brem, err

        rows: list[dict[str, float | int | str]] = []
        max_cons_err = 0.0
        decode_curves: dict[str, list[float]] = {}

        # Part 15B-1: Decoding curve vs late emitted qubits k_late = 0..7
        configs_15b1 = (
            ("Ico_Cap", ico_cap_edges, 8),
            ("Ico_Cap_Early", ico_cap_edges, 2),
            ("Chain_1D", chain_edges, 8),
            ("Non_Interacting", [], 0),
        )
        for gname, edges, n_scr in configs_15b1:
            psi = psi0.copy()
            for _ in range(n_scr):
                psi = trotter_step(psi, U1_dec, U2_dec, edges, horizon_nodes, reverse=False)
            b_rem = list(horizon_nodes)
            curve: list[float] = []
            t_scr = n_scr * dt_decode
            for k_late in range(8):
                if k_late > 0:
                    b_rem.remove(emit_order[k_late - 1])
                i_el, i_b, cons_err = _mutual_infos(psi, b_rem)
                max_cons_err = max(max_cons_err, cons_err)
                curve.append(i_el)
                rows.append(
                    {
                        "section": "15B1_decode_curve",
                        "graph": gname,
                        "step_or_k": k_late,
                        "t_scr": float(t_scr),
                        "I_R_EL": i_el,
                        "I_R_Brem": i_b,
                        "info_sum_err": cons_err,
                    }
                )
            decode_curves[gname] = curve

        # Part 15B-2: Scrambling-time sweep at fixed k_late = 3 (B_rem = [1, 4, 5, 6])
        b_rem_k3 = [q for q in horizon_nodes if q not in emit_order[:3]]
        sweep_curves: dict[str, tuple[list[float], list[float]]] = {}
        t90_map: dict[str, float] = {}
        for gname, edges in (("Ico_Cap", ico_cap_edges), ("Chain_1D", chain_edges)):
            psi = psi0.copy()
            ts_sw: list[float] = []
            vals_sw: list[float] = []
            t_90 = float("nan")
            for step in range(15):
                if step > 0:
                    psi = trotter_step(psi, U1_swp, U2_swp, edges, horizon_nodes, reverse=False)
                t_val = step * dt_sweep
                i_el, i_b, cons_err = _mutual_infos(psi, b_rem_k3)
                max_cons_err = max(max_cons_err, cons_err)
                ts_sw.append(t_val)
                vals_sw.append(i_el)
                if math.isnan(t_90) and i_el >= 1.80:
                    if step == 0:
                        t_90 = 0.0
                    else:
                        t_90 = ts_sw[-2] + (1.80 - vals_sw[-2]) / (i_el - vals_sw[-2]) * (
                            t_val - ts_sw[-2]
                        )
                rows.append(
                    {
                        "section": "15B2_scrambling_speed_k3",
                        "graph": gname,
                        "step_or_k": step,
                        "t_scr": float(t_val),
                        "I_R_EL": i_el,
                        "I_R_Brem": i_b,
                        "info_sum_err": cons_err,
                    }
                )
            sweep_curves[gname] = (ts_sw, vals_sw)
            t90_map[gname] = t_90

        non_int_max_k_le_6 = float(max(abs(v) for v in decode_curves["Non_Interacting"][:7]))
        return {
            "rows": rows,
            "ico_cap_meta": ico_cap_meta,
            "chain_meta": chain_meta,
            "decode_curves": decode_curves,
            "sweep_curves": sweep_curves,
            "t90_ico": float(t90_map["Ico_Cap"]),
            "t90_chain": float(t90_map["Chain_1D"]),
            "I_ico_k2": float(decode_curves["Ico_Cap"][2]),
            "I_ico_k3": float(decode_curves["Ico_Cap"][3]),
            "I_chain_k3": float(decode_curves["Chain_1D"][3]),
            "non_int_max_k_le_6": non_int_max_k_le_6,
            "max_cons_err": float(max_cons_err),
            "runtime_s": time.perf_counter() - t0,
        }

    def run_exp15c_otoc_and_i3(
        self,
        dt: float = 0.18,
        n_steps: int = 28,
        sample_every: int = 2,
        seed_state: int = 314,
        seed_field: int = 99,
        J: float = 1.0,
        Delta: float = 0.73,
    ) -> dict[str, object]:
        """Exp 15C: Antipodal OTOC butterfly growth & tripartite scrambling I_3 < 0.

        Evaluates BOTH bare_hardware (J = 1 per bond) and equal_energy (J_eff = 12 / E).
        """
        t0 = time.perf_counter()
        ico_edges, ico_anti, ico_meta = build_icosahedron_12()
        prism_edges, prism_anti, prism_meta = build_hex_prism_12()
        ring_edges, ring_anti, ring_meta = build_ring_12()

        rng0 = np.random.default_rng(seed_state)
        thetas = rng0.uniform(0.3, math.pi - 0.3, size=12)
        phis = rng0.uniform(0.0, 2.0 * math.pi, size=12)
        psi0 = np.array([1.0], dtype=np.complex128)
        for th, ph in zip(thetas, phis):
            q_state = np.array(
                [math.cos(0.5 * th), np.exp(1j * ph) * math.sin(0.5 * th)],
                dtype=np.complex128,
            )
            psi0 = np.kron(psi0, q_state)
        psi0 = psi0.reshape((2,) * 12)

        hx, hz = make_disordered_fields(12, seed=seed_field)
        active = list(range(12))
        U1_fwd = [u1_gate(float(hx[q]), float(hz[q]), +0.5 * dt) for q in range(12)]
        U1_bwd = [u1_gate(float(hx[q]), float(hz[q]), -0.5 * dt) for q in range(12)]

        topos = (
            ("Icosahedron", ico_edges, ico_anti, ico_meta),
            ("Cubic_Prism", prism_edges, prism_anti, prism_meta),
            ("Ring_1D", ring_edges, ring_anti, ring_meta),
        )

        rows: list[dict[str, float | int | str]] = []
        series: dict[tuple[str, str], dict[str, object]] = {}

        for mode in ("bare_hardware", "equal_energy"):
            for gname, edges, anti, meta in topos:
                j_eff = J if mode == "bare_hardware" else J * (12.0 / len(edges))
                U2_fwd = u2_xxz(j_eff, Delta, +dt)
                U2_bwd = u2_xxz(j_eff, Delta, -dt)

                psi_f = psi0.copy()
                psi_w = apply_z(psi0, anti)
                ts: list[float] = []
                cs: list[float] = []
                i3s: list[float] = []
                t_50 = float("nan")

                for step in range(0, n_steps + 1, sample_every):
                    if step > 0:
                        for _ in range(sample_every):
                            psi_f = trotter_step(psi_f, U1_fwd, U2_fwd, edges, active, reverse=False)
                            psi_w = trotter_step(psi_w, U1_fwd, U2_fwd, edges, active, reverse=False)

                    # Exact Heisenberg backward propagation for Z_0(t) = U^dagger Z_0 U
                    v1 = apply_z(psi_f, 0)
                    v2 = apply_z(psi_w, 0)
                    for _ in range(step):
                        v1 = trotter_step(v1, U1_bwd, U2_bwd, edges, active, reverse=True)
                        v2 = trotter_step(v2, U1_bwd, U2_bwd, edges, active, reverse=True)

                    comm_vec = v2 - apply_z(v1, anti)
                    c_val = 0.5 * float(np.vdot(comm_vec, comm_vec).real)
                    i3_val = tripartite_i3_bits(psi_f)
                    t_val = step * dt

                    ts.append(t_val)
                    cs.append(c_val)
                    i3s.append(i3_val)
                    if math.isnan(t_50) and c_val >= 0.50 and len(cs) >= 2:
                        t_50 = ts[-2] + (0.50 - cs[-2]) / (c_val - cs[-2]) * (t_val - ts[-2])

                    rows.append(
                        {
                            "mode": mode,
                            "graph": gname,
                            "n_edges": len(edges),
                            "J_eff": float(j_eff),
                            "step": step,
                            "t": float(t_val),
                            "C_anti": float(c_val),
                            "I3_ABC": float(i3_val),
                        }
                    )

                series[(mode, gname)] = {
                    "t": np.asarray(ts, dtype=np.float64),
                    "C": np.asarray(cs, dtype=np.float64),
                    "I3": np.asarray(i3s, dtype=np.float64),
                    "t50": float(t_50),
                    "min_I3": float(min(i3s)),
                    "J_eff": float(j_eff),
                    "meta": meta,
                }

        return {
            "rows": rows,
            "series": series,
            "ico_meta": ico_meta,
            "prism_meta": prism_meta,
            "ring_meta": ring_meta,
            "t50_bare_ico": float(series[("bare_hardware", "Icosahedron")]["t50"]),
            "t50_bare_prism": float(series[("bare_hardware", "Cubic_Prism")]["t50"]),
            "t50_bare_ring": float(series[("bare_hardware", "Ring_1D")]["t50"]),
            "t50_eq_ico": float(series[("equal_energy", "Icosahedron")]["t50"]),
            "t50_eq_prism": float(series[("equal_energy", "Cubic_Prism")]["t50"]),
            "t50_eq_ring": float(series[("equal_energy", "Ring_1D")]["t50"]),
            "min_I3_bare_ico": float(series[("bare_hardware", "Icosahedron")]["min_I3"]),
            "min_I3_bare_prism": float(series[("bare_hardware", "Cubic_Prism")]["min_I3"]),
            "min_I3_bare_ring": float(series[("bare_hardware", "Ring_1D")]["min_I3"]),
            "runtime_s": time.perf_counter() - t0,
        }

    def run_exp15d_remnant_capacity_platonic(
        self,
        s_area_density: float = 45.157,
    ) -> dict[str, object]:
        """Exp 15D: Platonic kappa = 2*E_f^2 maximality & kappa = 50 no-bag-of-gold ceiling."""
        t0 = time.perf_counter()
        cx = AKNCochainComplex(R_phys=4.0)
        r0 = np.linalg.norm(cx.pos0, axis=1)
        n_sites_1p5 = int(np.sum(r0 <= 1.5))
        n_sites_2p5 = int(np.sum(r0 <= 2.5))
        c_rem_1p5 = int(KAPPA * n_sites_1p5)
        c_rem_2p5 = int(KAPPA * n_sites_2p5)

        r0_cross_1p5 = float(math.sqrt(c_rem_1p5 / (s_area_density * 4.0 * math.pi)))
        r0_cross_2p5 = float(math.sqrt(c_rem_2p5 / (s_area_density * 4.0 * math.pi)))

        rows: list[dict[str, float | int | str]] = []
        platonic_records: list[dict[str, int | str]] = []
        for name, g_ord, f_cnt, e_f in PLATONIC_CELLS:
            kap_formula = (g_ord * e_f) // f_cnt
            kap_sq = 2 * e_f * e_f
            assert kap_formula == kap_sq
            rec = {
                "name": name,
                "order_G_star": g_ord,
                "faces_F": f_cnt,
                "edges_per_face_Ef": e_f,
                "kappa_exact": kap_formula,
            }
            platonic_records.append(rec)
            rows.append(
                {
                    "section": "15D1_platonic",
                    "label": name,
                    "order_G_star": g_ord,
                    "faces_F": f_cnt,
                    "edges_per_face_Ef": e_f,
                    "kappa_exact": kap_formula,
                    "R0_bonds": 0.0,
                    "S_BH_bits": 0.0,
                    "C_rem_1p5_bits": c_rem_1p5,
                    "ratio_S_over_C1p5": 0.0,
                    "C_rem_2p5_bits": c_rem_2p5,
                    "ratio_S_over_C2p5": 0.0,
                    "forced_turnover_1p5": 0,
                    "forced_turnover_2p5": 0,
                }
            )

        r0_sweep = [
            1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0,
            5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0,
        ]
        for r_init in r0_sweep:
            s_bh = float(s_area_density * 4.0 * math.pi * (r_init ** 2))
            rat_1p5 = s_bh / float(c_rem_1p5)
            rat_2p5 = s_bh / float(c_rem_2p5)
            rows.append(
                {
                    "section": "15D2_remnant_ceiling",
                    "label": f"R0_{r_init:.2f}",
                    "order_G_star": 120,
                    "faces_F": 12,
                    "edges_per_face_Ef": 5,
                    "kappa_exact": int(KAPPA),
                    "R0_bonds": float(r_init),
                    "S_BH_bits": s_bh,
                    "C_rem_1p5_bits": c_rem_1p5,
                    "ratio_S_over_C1p5": rat_1p5,
                    "C_rem_2p5_bits": c_rem_2p5,
                    "ratio_S_over_C2p5": rat_2p5,
                    "forced_turnover_1p5": int(s_bh > c_rem_1p5),
                    "forced_turnover_2p5": int(s_bh > c_rem_2p5),
                }
            )

        return {
            "rows": rows,
            "platonic": platonic_records,
            "kappa_max": int(max(int(r["kappa_exact"]) for r in platonic_records)),
            "n_sites_1p5": n_sites_1p5,
            "n_sites_2p5": n_sites_2p5,
            "C_rem_1p5": c_rem_1p5,
            "C_rem_2p5": c_rem_2p5,
            "R0_cross_1p5": r0_cross_1p5,
            "R0_cross_2p5": r0_cross_2p5,
            "runtime_s": time.perf_counter() - t0,
        }
