r"""Phase 12 engine: I* subset SU(2) discrete-subgroup freezing transition, Hodge softening & quantized transport.

Scope note: This benchmark measures the finite-subgroup freezing transition
(\beta_f) of the 120-element binary icosahedral group I* \subset SU(2)
(cf. Petcher & Weingarten 1980; Alexandru et al. 2019; Urbach 2022;
Gustafson et al. 2024), NOT the continuum Yang-Mills mass gap.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from core.cochain_akn import AKNCochainComplex
from core.constants import PHI
from engines.dec_su2_istar_gauge import (
    NonAbelianSU2KDEngine,
    build_binary_icosahedral_group,
    quat_to_su2,
    spin_expect,
)

I_STAR_Q: np.ndarray = build_binary_icosahedral_group()
_I_STAR_QT: np.ndarray = np.ascontiguousarray(I_STAR_Q.T, dtype=np.float64)


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply unit quaternion arrays ``a`` and ``b`` of shape ``(N, 4)``."""
    out = np.empty_like(a)
    a0, a1, a2, a3 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    b0, b1, b2, b3 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    out[:, 0] = a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3
    out[:, 1] = a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2
    out[:, 2] = a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1
    out[:, 3] = a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0
    return out


def qconj(a: np.ndarray) -> np.ndarray:
    """Return quaternion conjugate ``(a0, -a1, -a2, -a3)`` for shape ``(N, 4)``."""
    out = a.copy()
    out[:, 1:] = -out[:, 1:]
    return out


def sample_su2_heatbath(
    rng: np.random.Generator,
    beta: float,
    V: np.ndarray,
) -> np.ndarray:
    """Sample exact continuous ``SU(2)`` Gibbs updates via Kennedy-Pendleton heat-bath."""
    n = V.shape[0]
    k = np.linalg.norm(V, axis=1)
    alpha = float(beta) * k
    safe_k = np.where(k > 1e-14, k, 1.0)
    v_hat = np.where((k > 1e-14)[:, None], V / safe_k[:, None], np.array([[1.0, 0.0, 0.0, 0.0]]))
    x0 = np.empty(n, dtype=np.float64)

    small = alpha < 0.25
    idx_s = np.where(small)[0]
    while len(idx_s) > 0:
        u = rng.standard_normal((len(idx_s), 4))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        u0 = u[:, 0]
        acc = rng.random(len(idx_s)) <= np.exp(alpha[idx_s] * (u0 - 1.0))
        x0[idx_s[acc]] = u0[acc]
        idx_s = idx_s[~acc]

    idx_l = np.where(~small)[0]
    while len(idx_l) > 0:
        m = len(idx_l)
        r1 = np.maximum(rng.random(m), 1e-300)
        r2 = rng.random(m)
        r3 = np.maximum(rng.random(m), 1e-300)
        r4 = rng.random(m)
        lam2 = -(np.log(r1) + (np.cos(2.0 * np.pi * r2) ** 2) * np.log(r3)) / (2.0 * alpha[idx_l])
        acc = (r4 * r4) <= (1.0 - lam2)
        x0[idx_l[acc]] = 1.0 - 2.0 * lam2[acc]
        idx_l = idx_l[~acc]

    vec = rng.standard_normal((n, 3))
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    rad = np.sqrt(np.maximum(1.0 - x0 * x0, 0.0))
    q_rel = np.empty((n, 4), dtype=np.float64)
    q_rel[:, 0] = x0
    q_rel[:, 1:] = rad[:, None] * vec
    q = qmul(q_rel, v_hat)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q


def sample_istar_heatbath(
    rng: np.random.Generator,
    beta: float,
    V: np.ndarray,
) -> np.ndarray:
    """Sample exact 120-state discrete ``I*`` Gibbs updates over binary icosahedral quaternions."""
    logits = float(beta) * (V @ _I_STAR_QT)
    logits -= np.max(logits, axis=1, keepdims=True)
    np.exp(logits, out=logits)
    np.cumsum(logits, axis=1, out=logits)
    u = rng.random((V.shape[0], 1)) * logits[:, -1:]
    idx = np.argmax(u <= logits, axis=1)
    return I_STAR_Q[idx]


class _ColoredYangMillsLattice:
    """Vectorized CSR-staple multi-color heat-bath Yang-Mills lattice."""

    def __init__(
        self,
        N0: int,
        N1: int,
        N2: int,
        face_edges: np.ndarray,
        colors: np.ndarray,
        weights: np.ndarray,
    ) -> None:
        self.N0: int = int(N0)
        self.N1: int = int(N1)
        self.N2: int = int(N2)
        self.fe: np.ndarray = np.ascontiguousarray(face_edges, dtype=np.int32)
        self.colors: np.ndarray = np.ascontiguousarray(colors, dtype=np.int32)
        self.n_colors: int = int(np.max(self.colors)) + 1
        self.weights: np.ndarray = np.ascontiguousarray(weights, dtype=np.float64)

        fc = self.colors[self.fe]
        conflicts = 0
        for k1 in range(4):
            for k2 in range(k1 + 1, 4):
                conflicts += int(np.sum(fc[:, k1] == fc[:, k2]))
        self.face_color_conflicts: int = conflicts
        if conflicts != 0:
            raise ValueError(f"Detected {conflicts} face color conflicts")

        self.color_edges: list[np.ndarray] = []
        self.color_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, csr_matrix]] = []

        for c in range(self.n_colors):
            ce = np.where(self.colors == c)[0].astype(np.int32)
            self.color_edges.append(ce)
            inv = np.full(self.N1, -1, dtype=np.int32)
            inv[ce] = np.arange(len(ce), dtype=np.int32)

            ea_l: list[np.ndarray] = []
            eb_l: list[np.ndarray] = []
            ec_l: list[np.ndarray] = []
            ca_l: list[np.ndarray] = []
            cc_l: list[np.ndarray] = []
            row_l: list[np.ndarray] = []
            w_l: list[np.ndarray] = []

            for pos in range(4):
                f_idx = np.where(fc[:, pos] == c)[0].astype(np.int32)
                if len(f_idx) == 0:
                    continue
                e0, e1, e2, e3 = self.fe[f_idx, 0], self.fe[f_idx, 1], self.fe[f_idx, 2], self.fe[f_idx, 3]
                row_l.append(inv[self.fe[f_idx, pos]])
                w_l.append(self.weights[f_idx])
                nf = len(f_idx)
                if pos == 0:
                    ea_l.append(e3)
                    eb_l.append(e2)
                    ec_l.append(e1)
                    ca_l.append(np.ones(nf, dtype=np.float64))
                    cc_l.append(-np.ones(nf, dtype=np.float64))
                elif pos == 1:
                    ea_l.append(e0)
                    eb_l.append(e3)
                    ec_l.append(e2)
                    ca_l.append(-np.ones(nf, dtype=np.float64))
                    cc_l.append(np.ones(nf, dtype=np.float64))
                elif pos == 2:
                    ea_l.append(e3)
                    eb_l.append(e0)
                    ec_l.append(e1)
                    ca_l.append(-np.ones(nf, dtype=np.float64))
                    cc_l.append(np.ones(nf, dtype=np.float64))
                else:
                    ea_l.append(e0)
                    eb_l.append(e1)
                    ec_l.append(e2)
                    ca_l.append(np.ones(nf, dtype=np.float64))
                    cc_l.append(-np.ones(nf, dtype=np.float64))

            ea = np.concatenate(ea_l)
            eb = np.concatenate(eb_l)
            ec = np.concatenate(ec_l)
            ca = np.concatenate(ca_l)[:, None]
            cc = np.concatenate(cc_l)[:, None]
            rows = np.concatenate(row_l)
            ws = np.concatenate(w_l)
            s_csr = coo_matrix(
                (ws, (rows, np.arange(len(rows), dtype=np.int32))),
                shape=(len(ce), len(rows)),
            ).tocsr()
            self.color_data.append((ea, eb, ec, ca, cc, s_csr))

    def plaquette_s(self, q: np.ndarray) -> np.ndarray:
        """Compute unweighted plaquette action ``1 - 0.5 Re Tr(W_f)`` per 2-face."""
        fe = self.fe
        w = qmul(qmul(q[fe[:, 0]], q[fe[:, 1]]), qmul(qconj(q[fe[:, 2]]), qconj(q[fe[:, 3]])))
        return 1.0 - w[:, 0]

    def mean_s(self, q: np.ndarray) -> float:
        """Compute weighted lattice mean plaquette action."""
        return float(np.dot(self.weights, self.plaquette_s(q))) / float(self.N2)

    def compute_staples_for_color(self, q: np.ndarray, c: int) -> np.ndarray:
        """Accumulate weighted quaternion staples ``V`` for independent edge color ``c``."""
        ea, eb, ec, ca, cc, s_csr = self.color_data[c]
        qa = q[ea].copy()
        qa[:, 1:] *= ca
        qc = q[ec].copy()
        qc[:, 1:] *= cc
        st = qmul(qmul(qa, q[eb]), qc)
        return s_csr.dot(st)

    def sweep(
        self,
        rng: np.random.Generator,
        q: np.ndarray,
        beta: float,
        mode: str = "su2",
    ) -> None:
        """Perform one full colored heat-bath sweep over all edge colors."""
        for c in range(self.n_colors):
            v_st = self.compute_staples_for_color(q, c)
            ce = self.color_edges[c]
            q[ce] = (
                sample_su2_heatbath(rng, beta, v_st)
                if mode == "su2"
                else sample_istar_heatbath(rng, beta, v_st)
            )


class AKNYangMillsEngine:
    r"""Discrete ``I* subset SU(2)`` vs. continuous ``SU(2)`` freezing-transition & quantized-transport engine.

    Runs exact 12-color heat-bath Monte Carlo on Hodge-weighted and uniform AKN
    quasicrystals plus a 6-color ``10^3`` periodic cubic control, extracts multi-plaquette
    AKN Wilson loops, and audits quantized ``I*`` fermion spin transport.
    """

    def __init__(self, R_phys: float = 6.5, cubic_L: int = 10) -> None:
        self.R_phys: float = float(R_phys)
        self.cubic_L: int = int(cubic_L)
        self.cx: AKNCochainComplex = AKNCochainComplex(R_phys=self.R_phys)
        cx = self.cx

        # Derive 6D edge axes and exact BFS bipartite parity coloring (12 independent colors)
        b_par = cx.qc.B_par
        self.edge_axis: np.ndarray = np.argmax(np.abs(cx.edge_vec @ b_par), axis=1).astype(np.int32)
        adj: list[list[int]] = [[] for _ in range(cx.N0)]
        for i_v, j_v in cx.edges:
            iv, jv = int(i_v), int(j_v)
            adj[iv].append(jv)
            adj[jv].append(iv)

        v_par = np.full(cx.N0, -1, dtype=np.int32)
        for s in range(cx.N0):
            if v_par[s] >= 0:
                continue
            v_par[s] = 0
            dq: deque[int] = deque([s])
            while dq:
                u = dq.popleft()
                for w in adj[u]:
                    if v_par[w] < 0:
                        v_par[w] = 1 - v_par[u]
                        dq.append(w)

        if not np.all(v_par[cx.edges[:, 0]] != v_par[cx.edges[:, 1]]):
            raise RuntimeError("AKN graph failed bipartite parity check")

        akn_colors = (2 * self.edge_axis + v_par[cx.edges[:, 0]]).astype(np.int32)
        self.w_hodge: np.ndarray = np.ascontiguousarray(cx.star2 / float(np.mean(cx.star2)), dtype=np.float64)

        self.ym_akn_hodge: _ColoredYangMillsLattice = _ColoredYangMillsLattice(
            cx.N0, cx.N1, cx.N2, cx.face_edges, akn_colors, self.w_hodge
        )
        self.ym_akn_unif: _ColoredYangMillsLattice = _ColoredYangMillsLattice(
            cx.N0, cx.N1, cx.N2, cx.face_edges, akn_colors, np.ones(cx.N2, dtype=np.float64)
        )

        # Build periodic 3D cubic control lattice (L^3 sites, 3*L^3 edges, 6 colors)
        l_box = self.cubic_L
        def vid(x: int, y: int, z: int) -> int:
            return ((x % l_box) * l_box + (y % l_box)) * l_box + (z % l_box)

        def eid(x: int, y: int, z: int, d: int) -> int:
            return 3 * vid(x, y, z) + d

        cub_fe: list[tuple[int, int, int, int]] = []
        cub_col = np.empty(3 * (l_box**3), dtype=np.int32)
        for x in range(l_box):
            for y in range(l_box):
                for z in range(l_box):
                    p = (x + y + z) & 1
                    for d in range(3):
                        cub_col[eid(x, y, z, d)] = 2 * d + p
                    cub_fe.append((eid(x, y, z, 0), eid(x + 1, y, z, 1), eid(x, y + 1, z, 0), eid(x, y, z, 1)))
                    cub_fe.append((eid(x, y, z, 0), eid(x + 1, y, z, 2), eid(x, y, z + 1, 0), eid(x, y, z, 2)))
                    cub_fe.append((eid(x, y, z, 1), eid(x, y + 1, z, 2), eid(x, y, z + 1, 1), eid(x, y, z, 2)))

        n_cub_v = l_box**3
        n_cub_e = 3 * n_cub_v
        self.ym_cubic: _ColoredYangMillsLattice = _ColoredYangMillsLattice(
            n_cub_v,
            n_cub_e,
            n_cub_e,
            np.asarray(cub_fe, dtype=np.int32),
            cub_col,
            np.ones(n_cub_e, dtype=np.float64),
        )

        # Extract planar 2x1 double-rhombus loops (W2) and 3-cell Petrie loops (W3) on AKN
        e_map: dict[tuple[int, int], int] = {}
        nbr_pos = np.full((cx.N0, 6), -1, dtype=np.int32)
        for idx_e, (v_i, u_i) in enumerate(cx.edges):
            vi, ui = int(v_i), int(u_i)
            ax = int(self.edge_axis[idx_e])
            e_map[(vi, ax)] = idx_e
            nbr_pos[vi, ax] = ui

        w2_list: list[tuple[int, int, int, int, int, int]] = []
        w3_list: list[tuple[int, int, int, int, int, int]] = []
        for v in range(cx.N0):
            for a in range(6):
                va = int(nbr_pos[v, a])
                if va < 0:
                    continue
                for b in range(a + 1, 6):
                    vb = int(nbr_pos[v, b])
                    if vb < 0:
                        continue
                    vab = int(nbr_pos[va, b])
                    if vab < 0:
                        continue
                    vaa = int(nbr_pos[va, a])
                    if vaa >= 0:
                        vaab = int(nbr_pos[vaa, b])
                        if vaab >= 0 and int(nbr_pos[vab, a]) == vaab:
                            w2_list.append(
                                (e_map[(v, a)], e_map[(va, a)], e_map[(vaa, b)], e_map[(vab, a)], e_map[(vb, a)], e_map[(v, b)])
                            )
                    vbb = int(nbr_pos[vb, b])
                    if vbb >= 0:
                        vabb = int(nbr_pos[vab, b])
                        if vabb >= 0 and int(nbr_pos[vbb, a]) == vabb:
                            w2_list.append(
                                (e_map[(v, a)], e_map[(va, b)], e_map[(vab, b)], e_map[(vbb, a)], e_map[(vb, b)], e_map[(v, b)])
                            )
                    for c in range(b + 1, 6):
                        vc = int(nbr_pos[v, c])
                        if vc < 0:
                            continue
                        vac = int(nbr_pos[va, c])
                        vbc = int(nbr_pos[vb, c])
                        vabc = int(nbr_pos[vab, c])
                        if vac < 0 or vbc < 0 or vabc < 0:
                            continue
                        w3_list.append(
                            (e_map[(va, b)], e_map[(vb, a)], e_map[(vb, c)], e_map[(vc, b)], e_map[(vc, a)], e_map[(va, c)])
                        )

        self.w2_loops: np.ndarray = np.ascontiguousarray(w2_list, dtype=np.int32)
        self.w3_loops: np.ndarray = np.ascontiguousarray(w3_list, dtype=np.int32)

    def verify_staple_identity(self, seed: int = 120, color: int = 3) -> float:
        """Verify exact staple variation ``|dS_exact - dS_staple|`` on color ``color``."""
        rng = np.random.default_rng(seed)
        ym = self.ym_akn_hodge
        q_t = rng.standard_normal((ym.N1, 4))
        q_t /= np.linalg.norm(q_t, axis=1, keepdims=True)
        v_c = ym.compute_staples_for_color(q_t, color)

        q_t2 = q_t.copy()
        ce = ym.color_edges[color]
        q_new = rng.standard_normal((len(ce), 4))
        q_new /= np.linalg.norm(q_new, axis=1, keepdims=True)
        q_t2[ce] = q_new

        ds_exact = float(np.dot(ym.weights, ym.plaquette_s(q_t2) - ym.plaquette_s(q_t)))
        ds_staple = -float(np.sum((q_new - q_t[ce]) * v_c))
        return abs(ds_exact - ds_staple)

    def eval_wilson_loops(self, q: np.ndarray) -> tuple[float, float, float]:
        """Measure unweighted mean ``(W1, W2_2x1, W3_petrie)`` traces on AKN link state ``q``."""
        w1 = float(np.mean(1.0 - self.ym_akn_hodge.plaquette_s(q)))
        w2_l = self.w2_loops
        p2 = qmul(
            qmul(qmul(q[w2_l[:, 0]], q[w2_l[:, 1]]), q[w2_l[:, 2]]),
            qmul(qmul(qconj(q[w2_l[:, 3]]), qconj(q[w2_l[:, 4]])), qconj(q[w2_l[:, 5]])),
        )
        w3_l = self.w3_loops
        p3 = qmul(
            qmul(qmul(q[w3_l[:, 0]], qconj(q[w3_l[:, 1]])), q[w3_l[:, 2]]),
            qmul(qmul(qconj(q[w3_l[:, 3]]), q[w3_l[:, 4]]), qconj(q[w3_l[:, 5]])),
        )
        return w1, float(np.mean(p2[:, 0])), float(np.mean(p3[:, 0]))

    def _run_beta_ensemble(
        self,
        ym: _ColoredYangMillsLattice,
        betas: tuple[float, ...],
        mode: str,
        start: str,
        n_therm: int,
        n_meas: int,
        n_skip: int,
        seed: int,
    ) -> tuple[list[float], list[float]]:
        """Run colored heat-bath Markov chain over ``betas`` returning ``(s_mean, C_V)``."""
        rng = np.random.default_rng(seed)
        if start == "cold":
            q = np.zeros((ym.N1, 4), dtype=np.float64)
            q[:, 0] = 1.0
            b_iter = tuple(reversed(betas))
        else:
            if mode == "istar":
                q = I_STAR_Q[rng.integers(0, len(I_STAR_Q), size=ym.N1)].copy()
            else:
                q = rng.standard_normal((ym.N1, 4))
                q /= np.linalg.norm(q, axis=1, keepdims=True)
            b_iter = betas

        res: dict[float, tuple[float, float]] = {}
        for b in b_iter:
            bf = float(b)
            for _ in range(n_therm):
                ym.sweep(rng, q, bf, mode=mode)
            ms = np.empty(n_meas, dtype=np.float64)
            for k in range(n_meas):
                for _ in range(n_skip):
                    ym.sweep(rng, q, bf, mode=mode)
                ms[k] = ym.mean_s(q)
            res[bf] = (float(np.mean(ms)), float(bf * bf * ym.N2 * np.var(ms)))

        return [res[float(b)][0] for b in betas], [res[float(b)][1] for b in betas]

    def audit_ym_freezeout_phase_diagram(
        self,
        seed: int = 120,
        n_therm: int = 45,
        n_meas: int = 50,
        n_skip: int = 2,
    ) -> dict[str, object]:
        """Exp 12A: compare the discrete-subgroup freezing transition and Hodge softening across 6 ensembles."""
        betas = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 11.0, 12.0, 14.0)

        s_as, cv_as = self._run_beta_ensemble(self.ym_akn_hodge, betas, "su2", "hot", n_therm, n_meas, n_skip, seed)
        s_aih, cv_aih = self._run_beta_ensemble(
            self.ym_akn_hodge, betas, "istar", "hot", n_therm, n_meas, n_skip, seed + 1
        )
        s_aic, cv_aic = self._run_beta_ensemble(
            self.ym_akn_hodge, betas, "istar", "cold", n_therm, n_meas, n_skip, seed + 2
        )
        s_aiu, cv_aiu = self._run_beta_ensemble(
            self.ym_akn_unif, betas, "istar", "hot", n_therm, n_meas, n_skip, seed + 3
        )
        s_cs, _ = self._run_beta_ensemble(self.ym_cubic, betas, "su2", "hot", n_therm, n_meas, n_skip, seed + 4)
        s_ci, cv_ci = self._run_beta_ensemble(
            self.ym_cubic, betas, "istar", "hot", n_therm, n_meas, n_skip, seed + 5
        )

        rows: list[dict[str, float]] = []
        rel_diffs_pct: list[float] = []
        hyst_gaps: list[float] = []
        for idx, b in enumerate(betas):
            rd_pct = 100.0 * (s_aih[idx] - s_as[idx]) / s_as[idx]
            rel_diffs_pct.append(rd_pct)
            hyst_gaps.append(abs(s_aih[idx] - s_aic[idx]))
            rows.append(
                {
                    "beta": float(b),
                    "s_akn_su2": s_as[idx],
                    "s_akn_istar_hot": s_aih[idx],
                    "s_akn_istar_cold": s_aic[idx],
                    "s_akn_istar_unif": s_aiu[idx],
                    "s_cubic_su2": s_cs[idx],
                    "s_cubic_istar": s_ci[idx],
                    "rel_diff_akn_pct": rd_pct,
                    "Cv_akn_su2": cv_as[idx],
                    "Cv_akn_istar_hot": cv_aih[idx],
                    "Cv_akn_istar_unif": cv_aiu[idx],
                    "Cv_cubic_istar": cv_ci[idx],
                }
            )

        i_pk_akn = int(np.argmax(cv_aih))
        i_pk_unif = int(np.argmax(cv_aiu))
        i_pk_cub = int(np.argmax(cv_ci))
        max_rel_mimicry = float(max(abs(rel_diffs_pct[i]) for i, b in enumerate(betas) if b <= 5.0))

        return {
            "rows": rows,
            "max_rel_diff_mimicry_pct": max_rel_mimicry,
            "max_hysteresis_gap": float(max(hyst_gaps)),
            "beta_peak_akn_hodge": float(betas[i_pk_akn]),
            "max_Cv_akn_hodge": float(cv_aih[i_pk_akn]),
            "beta_peak_akn_unif": float(betas[i_pk_unif]),
            "max_Cv_akn_unif": float(cv_aiu[i_pk_unif]),
            "beta_peak_cubic": float(betas[i_pk_cub]),
            "max_Cv_cubic": float(cv_ci[i_pk_cub]),
            "Cv_softening_ratio": float(cv_ci[i_pk_cub] / max(cv_aih[i_pk_akn], 1e-12)),
            "s14_akn_su2": float(s_as[-1]),
            "s14_akn_istar_hot": float(s_aih[-1]),
            "s14_akn_istar_unif": float(s_aiu[-1]),
            "s14_cubic_istar": float(s_ci[-1]),
            "s_akn_hodge_over_su2_14": float(s_aih[-1] / s_as[-1]),
            "s_akn_hodge_over_cubic_14": float(s_aih[-1] / max(s_ci[-1], 1e-12)),
            "s_akn_unif_over_cubic_14": float(s_aiu[-1] / max(s_ci[-1], 1e-12)),
            "s_akn_hodge_over_unif_14": float(s_aih[-1] / max(s_aiu[-1], 1e-12)),
        }

    def audit_wilson_loops(
        self,
        betas_w: tuple[float, ...] = (2.0, 4.0, 6.0, 8.0, 12.0),
        n_therm: int = 70,
        n_meas: int = 60,
        seed: int = 200,
    ) -> dict[str, object]:
        """Exp 12B: compare ``SU(2)`` vs ``I*`` multi-plaquette Wilson loops across the discrete-subgroup freezing transition."""
        ym = self.ym_akn_hodge
        rows: list[dict[str, float]] = []

        for idx_b, b in enumerate(betas_w):
            bf = float(b)
            means: dict[str, np.ndarray] = {}
            for offset, mode in ((0, "su2"), (1, "istar")):
                rng = np.random.default_rng(seed + 10 * idx_b + offset)
                if mode == "istar":
                    q = I_STAR_Q[rng.integers(0, len(I_STAR_Q), size=ym.N1)].copy()
                else:
                    q = rng.standard_normal((ym.N1, 4))
                    q /= np.linalg.norm(q, axis=1, keepdims=True)
                for _ in range(n_therm):
                    ym.sweep(rng, q, bf, mode=mode)
                samples = np.empty((n_meas, 3), dtype=np.float64)
                for k in range(n_meas):
                    ym.sweep(rng, q, bf, mode=mode)
                    samples[k] = self.eval_wilson_loops(q)
                means[mode] = np.mean(samples, axis=0)

            su, ist = means["su2"], means["istar"]
            rows.append(
                {
                    "beta": bf,
                    "W1_su2": float(su[0]),
                    "W1_istar": float(ist[0]),
                    "W2_2x1_su2": float(su[1]),
                    "W2_2x1_istar": float(ist[1]),
                    "W3_petrie_su2": float(su[2]),
                    "W3_petrie_istar": float(ist[2]),
                }
            )

        return {
            "n_W1": int(self.cx.N2),
            "n_W2": int(len(self.w2_loops)),
            "n_W3": int(len(self.w3_loops)),
            "rows": rows,
        }

    def audit_quantized_istar_transport(
        self,
        R_phys: float = 8.0,
        omegas: tuple[float, ...] = (0.20, 0.40, 0.58, 0.68, 1.00, 1.35, 1.48, 1.75),
        m_val: float = 0.50,
        k_val: float = 0.85,
        dt: float = 0.08,
        n_steps: int = 56,
        seed: int = 1200,
    ) -> dict[str, object]:
        """Exp 12C: measure deterministic I* dual-threshold staircase vs stochastic I* dithering."""
        cx8 = AKNCochainComplex(R_phys=R_phys)
        eng8 = NonAbelianSU2KDEngine(cx8)
        u_move = np.ascontiguousarray(cx8.qc.B_par[:, 4], dtype=np.float64)

        cand_g = I_STAR_Q[np.isclose(I_STAR_Q[:, 0], 0.5 * PHI, atol=1e-5)][0]
        n_gen = cand_g[1:] / float(np.linalg.norm(cand_g[1:]))
        tmp = np.array([1.0, 0.0, 0.0]) if abs(n_gen[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(n_gen, tmp)
        e1 /= float(np.linalg.norm(e1))
        # e2 = e1 x n_gen aligns positive omega_s with positive phase rate d(phi)/d(dx) > 0
        e2 = np.cross(e1, n_gen)

        sig_e1 = np.array(
            [[e1[2], e1[0] - 1j * e1[1]], [e1[0] + 1j * e1[1], -e1[2]]],
            dtype=np.complex128,
        )
        evals, evecs = np.linalg.eigh(sig_e1)
        spin_init = evecs[:, int(np.argmax(evals))]

        u_id = np.broadcast_to(np.eye(2, dtype=np.complex128), (cx8.N1, 2, 2)).copy()
        psi0, _, _ = eng8.make_covariant_packet(
            u_id,
            k_vec=float(k_val) * u_move,
            m_val=float(m_val),
            x0=-3.0 * u_move,
            sigma=1.4,
            spinor=spin_init,
            n_dress=4,
        )

        proj_pos = eng8.pos_all @ u_move
        proj_edge = cx8.edge_vec @ u_move
        step_72 = 2.0 * np.pi / 5.0
        dt_f = float(dt)

        def evolve_links(u_links: np.ndarray) -> tuple[float, float]:
            p1 = eng8.taylor_step(u_links, float(m_val), psi0, dt_f, order=10)
            pm, pc = psi0, p1
            dxs = np.empty(n_steps + 1, dtype=np.float64)
            s1s = np.empty(n_steps + 1, dtype=np.float64)
            s2s = np.empty(n_steps + 1, dtype=np.float64)

            def rec(step: int, state: np.ndarray) -> None:
                dxs[step] = float(np.dot(np.sum(np.abs(state) ** 2, axis=1), proj_pos))
                sp = np.asarray(spin_expect(state), dtype=np.float64)
                s1s[step] = float(np.dot(sp, e1))
                s2s[step] = float(np.dot(sp, e2))

            rec(0, psi0)
            rec(1, p1)
            for step in range(2, n_steps + 1):
                pn = pm - 2j * dt_f * eng8.apply_H(u_links, float(m_val), pc)
                pm, pc = pc, pn
                rec(step, pc)

            dx = dxs - dxs[0]
            phi = np.unwrap(np.arctan2(s2s, s1s))
            rate = float(np.polyfit(dx, phi, 1)[0])
            spin_len = float(np.linalg.norm(np.asarray(spin_expect(pc), dtype=np.float64)))
            return rate, spin_len

        rng_d = np.random.default_rng(seed)
        rows: list[dict[str, float]] = []
        for om in omegas:
            omf = float(om)
            th_e = omf * proj_edge
            q_c = np.column_stack([np.cos(0.5 * th_e), np.sin(0.5 * th_e)[:, None] * n_gen[None, :]])
            r_su2, s_su2 = evolve_links(quat_to_su2(q_c))

            idx_det = np.argmax(q_c @ _I_STAR_QT, axis=1)
            q_det = I_STAR_Q[idx_det]
            act_frac = float(np.mean(q_det[:, 0] < 0.999999))
            r_det, s_det = evolve_links(quat_to_su2(q_det))

            u_e = th_e / step_72
            k_lo = np.floor(u_e).astype(np.int32)
            p_hi = u_e - k_lo
            k_draw = k_lo + (rng_d.random(cx8.N1) < p_hi).astype(np.int32)
            th_dith = k_draw * step_72
            q_dith = np.column_stack([np.cos(0.5 * th_dith), np.sin(0.5 * th_dith)[:, None] * n_gen[None, :]])
            r_dith, s_dith = evolve_links(quat_to_su2(q_dith))

            rows.append(
                {
                    "omega_s": omf,
                    "rate_su2": r_su2,
                    "spin_len_su2": s_su2,
                    "rate_istar_det": r_det,
                    "spin_len_istar_det": s_det,
                    "active_frac_det": act_frac,
                    "rate_istar_dith": r_dith,
                    "spin_len_istar_dith": s_dith,
                }
            )

        return {
            "R_phys_transport": float(R_phys),
            "N_tot_transport": int(eng8.N_tot),
            "th_step1": float(np.pi / 5.0),
            "th_step2": float(np.pi / np.sqrt(5.0)),
            "rows": rows,
        }
