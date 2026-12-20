r"""Bare-metal 3D preferred-frame 1-loop renormalization & birefringence engine.

Strict isolation & scope notes:
- Hybrid-Whitney module importing ``core.quasicrystal_6d3d`` and
  ``engines.periodic_akn_approximant`` read-only without altering any
  ``v1.0`` or Pillar 1--4 files.
- Strictly zero FFT imports or FFT-based routines anywhere.
- Reuses exact Pillar 1 affine-rhombohedron 8-point Gauss--Legendre Whitney
  element mass matrices (M0 lumped, M1, M2, M3) with Bloch-twisted local phase
  congruence, symmetric square-root orthonormalization via Hermitian ``eigh``,
  exact analytical Daleckii--Krein momentum derivatives, and deflated chiral
  SVD for exact mass-independent 1-loop polarization evaluation.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import eigh, svd
from scipy.optimize import brentq
from scipy.spatial import cKDTree

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.quasicrystal_6d3d import _build_projection_matrices  # noqa: E402
from engines.periodic_akn_approximant import (  # noqa: E402
    build_periodic_akn_approximant,
)

# Exact continuum Collins et al. (PRL 2004) limits & physical QED coupling
EXACT_COLLINS_YUK: float = 1.0 / (24.0 * math.pi**2)
EXACT_COLLINS_QED: float = 1.0 / (30.0 * math.pi**2)
ALPHA_QED: float = 1.0 / 137.035999084
E2_QED: float = 4.0 * math.pi * ALPHA_QED

# Local reference centroids of the 12 Whitney 1-edges and 6 Whitney 2-faces on [0, 1]^3
_XI_E: np.ndarray = np.array(
    [
        [0.5, 0.0, 0.0],
        [0.5, 1.0, 0.0],
        [0.5, 0.0, 1.0],
        [0.5, 1.0, 1.0],
        [0.0, 0.5, 0.0],
        [1.0, 0.5, 0.0],
        [0.0, 0.5, 1.0],
        [1.0, 0.5, 1.0],
        [0.0, 0.0, 0.5],
        [1.0, 0.0, 0.5],
        [0.0, 1.0, 0.5],
        [1.0, 1.0, 0.5],
    ],
    dtype=np.float64,
)

_XI_F: np.ndarray = np.array(
    [
        [0.0, 0.5, 0.5],
        [1.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 1.0, 0.5],
        [0.5, 0.5, 0.0],
        [0.5, 0.5, 1.0],
    ],
    dtype=np.float64,
)


def _gl_w1_weights() -> list[np.ndarray]:
    """Return 8-point (2x2x2) Gauss--Legendre trilinear Nedelec 1-form weight blocks."""
    s3 = 0.5 / math.sqrt(3.0)
    nodes = (0.5 - s3, 0.5 + s3)
    blocks: list[np.ndarray] = []
    for x in nodes:
        px = (1.0 - x, x)
        for y in nodes:
            py = (1.0 - y, y)
            for z in nodes:
                pz = (1.0 - z, z)
                w = np.zeros((12, 3), dtype=np.float64)
                w[0, 0] = py[0] * pz[0]
                w[1, 0] = py[1] * pz[0]
                w[2, 0] = py[0] * pz[1]
                w[3, 0] = py[1] * pz[1]
                w[4, 1] = px[0] * pz[0]
                w[5, 1] = px[1] * pz[0]
                w[6, 1] = px[0] * pz[1]
                w[7, 1] = px[1] * pz[1]
                w[8, 2] = px[0] * py[0]
                w[9, 2] = px[1] * py[0]
                w[10, 2] = px[0] * py[1]
                w[11, 2] = px[1] * py[1]
                blocks.append(w)
    return blocks


def _element_whitney_mats(
    E: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact Pillar 1 Whitney M1/M2 element matrices and local centroids."""
    m1_1d = np.array([[1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0]], dtype=np.float64)
    ones2 = np.full((2, 2), 0.25, dtype=np.float64)
    s_face = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    s_face_mat = np.outer(s_face, s_face)

    vol = abs(float(np.linalg.det(E)))
    G = E.T @ E
    G_inv = np.linalg.inv(G)

    m1_loc = np.zeros((12, 12), dtype=np.float64)
    for W in _gl_w1_weights():
        m1_loc += (0.125 * vol) * (W @ G_inv @ W.T)
    m1_loc = 0.5 * (m1_loc + m1_loc.T)

    m2_cyc = np.zeros((6, 6), dtype=np.float64)
    for k in range(3):
        for l in range(3):
            block = (G[k, l] / vol) * (m1_1d if k == l else ones2)
            m2_cyc[2 * k : 2 * k + 2, 2 * l : 2 * l + 2] = block
    m2_loc = m2_cyc * s_face_mat
    m2_loc = 0.5 * (m2_loc + m2_loc.T)

    x_e_loc = _XI_E @ E.T
    x_f_loc = _XI_F @ E.T
    return vol, m1_loc, m2_loc, x_e_loc, x_f_loc


def continuum_1loop_shifts(
    lam_over_m: float,
    eta: float | None = None,
    n_k: int = 128,
    n_k4: int = 128,
) -> tuple[float, float]:
    """Compute exact continuum 1-loop (delta c^2_Yuk / g^2, delta c^2_QED / e^2).

    Evaluates the sharp 3D spatial cutoff ``|k| <= Lambda`` with either exact
    continuous time (``eta=None``, ``Omega_t = inf``) or finite tick bandwidth
    ``|k_4| <= Omega_t = eta * Lambda`` via ``sinh``-mapped Gauss--Legendre
    quadrature (Collins et al., PRL 93, 191301, 2004).
    """
    lam = float(lam_over_m)
    u_max = math.asinh(lam)
    xi_k, wi_k = np.polynomial.legendre.leggauss(n_k)
    u_k = 0.5 * u_max * (xi_k + 1.0)
    du_k = 0.5 * u_max * wi_k
    r = np.sinh(u_k)
    dr = np.cosh(u_k) * du_k
    w_r = (r**2 * dr) / (2.0 * math.pi**2)

    if eta is None:
        e_r = np.sqrt(r**2 + 1.0)
        dc2_yuk = float(np.sum(w_r * (4.0 * 5.0 * r**2 / (48.0 * e_r**7))))
        dc2_qed = float(np.sum(w_r * (4.0 * (2.0 + (4.0 / 3.0) * r**2) / (32.0 * e_r**7))))
        return dc2_yuk, dc2_qed

    omega_t = float(eta) * lam
    v_max = math.asinh(omega_t)
    xi_4, wi_4 = np.polynomial.legendre.leggauss(n_k4)
    v_4 = 0.5 * v_max * (xi_4 + 1.0)
    dv_4 = 0.5 * v_max * wi_4
    k4 = np.sinh(v_4)
    dk4 = np.cosh(v_4) * dv_4
    w_4 = dk4 / math.pi

    R = r[:, None]
    K4 = k4[None, :]
    K2 = R**2 + K4**2
    D = K2 + 1.0

    f_yuk = 4.0 * (K2 - 1.0) * (K4**2 - R**2 / 3.0) / (D**4)
    f_qed = (
        4.0
        * (
            (K2 + 1.0) * (K4**2 - R**2 / 3.0)
            - (2.0 / 3.0) * (K4**2) * (R**2)
            + (2.0 / 15.0) * (R**4)
        )
        / (D**4)
    )
    dc2_yuk = float(w_r @ (f_yuk @ w_4))
    dc2_qed = float(w_r @ (f_qed @ w_4))
    return dc2_yuk, dc2_qed


def run_continuum_collins_audit(
    lam_list: tuple[float, ...] = (5.0, 10.0, 25.0, 80.0),
    lam_tick: float = 40.0,
    eta_grid: tuple[float, ...] = (
        0.50,
        0.60,
        0.70,
        0.75,
        0.80,
        0.85,
        0.90,
        1.00,
        1.25,
        1.50,
        2.00,
    ),
) -> dict[str, object]:
    """Run Exp P5-1: continuum Collins et al. non-decoupling & finite-tick roots."""
    lam_rows: list[dict[str, float]] = []
    for lam in lam_list:
        yuk, qed = continuum_1loop_shifts(lam, eta=None)
        lam_rows.append(
            {
                "lam_over_m": float(lam),
                "dc2_yuk": yuk,
                "dc2_qed": qed,
                "err_yuk": yuk - EXACT_COLLINS_YUK,
                "err_qed": qed - EXACT_COLLINS_QED,
            }
        )

    eta_rows: list[dict[str, float]] = []
    for eta in eta_grid:
        yuk, qed = continuum_1loop_shifts(lam_tick, eta=eta)
        eta_rows.append({"eta": float(eta), "lam_over_m": float(lam_tick), "dc2_yuk": yuk, "dc2_qed": qed})

    eta_star_yuk = float(
        brentq(lambda x: continuum_1loop_shifts(lam_tick, eta=x)[0], 0.50, 1.50, xtol=1e-12)
    )
    eta_star_qed = float(
        brentq(lambda x: continuum_1loop_shifts(lam_tick, eta=x)[1], 0.50, 1.50, xtol=1e-12)
    )
    yuk_at_eta_qed, qed_at_eta_qed = continuum_1loop_shifts(lam_tick, eta=eta_star_qed)
    yuk_at_eta_yuk, qed_at_eta_yuk = continuum_1loop_shifts(lam_tick, eta=eta_star_yuk)

    return {
        "lam_rows": lam_rows,
        "eta_rows": eta_rows,
        "lam_tick": float(lam_tick),
        "exact_yuk": EXACT_COLLINS_YUK,
        "exact_qed": EXACT_COLLINS_QED,
        "eta_star_yuk": eta_star_yuk,
        "eta_star_qed": eta_star_qed,
        "yuk_at_eta_qed": yuk_at_eta_qed,
        "qed_at_eta_qed": qed_at_eta_qed,
        "yuk_at_eta_yuk": yuk_at_eta_yuk,
        "qed_at_eta_yuk": qed_at_eta_yuk,
    }


def get_six_qed_geometries() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Return the 6 canonical transverse ``(label, q_hat, eps_hat)`` QED geometries."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    q_110 = np.array([1.0, 1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
    q_111 = np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)
    e_1m10 = np.array([1.0, -1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
    q_ico = np.array([0.0, 1.0, phi], dtype=np.float64)
    q_ico /= float(np.linalg.norm(q_ico))
    e_ico1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e_ico2 = np.cross(q_ico, e_ico1)
    e_ico2 /= float(np.linalg.norm(e_ico2))

    geoms = [
        ("q001_E100", np.array([0.0, 0.0, 1.0], dtype=np.float64), np.array([1.0, 0.0, 0.0], dtype=np.float64)),
        ("q110_E001", q_110, np.array([0.0, 0.0, 1.0], dtype=np.float64)),
        ("q110_E1m10", q_110, e_1m10),
        ("q111_E1m10", q_111, e_1m10),
        ("qico_E1", q_ico, e_ico1),
        ("qico_E2", q_ico, e_ico2),
    ]
    for label, qh, eh in geoms:
        assert abs(float(np.dot(qh, eh))) < 1e-15, f"Non-transverse geometry {label}"
        assert abs(float(np.linalg.norm(qh)) - 1.0) < 1e-15
        assert abs(float(np.linalg.norm(eh)) - 1.0) < 1e-15
    return geoms


class PeriodicBlochWhitneyAKN:
    """Exact Bloch-twisted Hybrid-Whitney cochain engine on a periodic Fibonacci AKN 3-torus."""

    def __init__(self, p: int, q: int, shift: tuple[float, float, float] = (0.013, 0.017, 0.019)) -> None:
        t0 = time.perf_counter()
        akn = build_periodic_akn_approximant(p, q, shift=shift)
        self.p: int = int(p)
        self.q: int = int(q)
        self.name: str = f"AKN_{q}/{p}"
        self.L_box: float = float(akn["L_box"])
        self.V_tot: float = self.L_box**3
        self.pos0: np.ndarray = np.ascontiguousarray(akn["pos0"], dtype=np.float64)
        self.N0: int = int(akn["N0"])

        b_par, _, _, _ = _build_projection_matrices()
        self.b_par: np.ndarray = np.ascontiguousarray(b_par, dtype=np.float64)

        # Reconstruct exact periodic neighbor table via boxsize-wrapped cKDTree
        pos_mod = np.mod(self.pos0, self.L_box)
        tree = cKDTree(pos_mod, boxsize=self.L_box)
        nbr_pos = np.full((self.N0, 6), -1, dtype=np.int32)
        for a in range(6):
            target = np.mod(pos_mod + self.b_par[:, a][None, :], self.L_box)
            dists, idxs = tree.query(target, k=1)
            for v in range(self.N0):
                if dists[v] < 1e-8:
                    nbr_pos[v, a] = int(idxs[v])

        e_map: dict[tuple[int, int], int] = {}
        eu: list[int] = []
        ev: list[int] = []
        eax: list[int] = []
        for v in range(self.N0):
            for a in range(6):
                u = int(nbr_pos[v, a])
                if u >= 0:
                    e_map[(v, a)] = len(eu)
                    eu.append(v)
                    ev.append(u)
                    eax.append(a)
        self.N1: int = len(eu)
        self.edges_u: np.ndarray = np.asarray(eu, dtype=np.int32)
        self.edges_v: np.ndarray = np.asarray(ev, dtype=np.int32)
        self.edges_ax: np.ndarray = np.asarray(eax, dtype=np.int32)

        f_map: dict[tuple[int, int, int], int] = {}
        fe: list[tuple[int, int, int, int]] = []
        fab: list[tuple[int, int]] = []
        for v in range(self.N0):
            for a in range(6):
                va = int(nbr_pos[v, a])
                if va < 0:
                    continue
                for b in range(a + 1, 6):
                    vb = int(nbr_pos[v, b])
                    vab = int(nbr_pos[va, b]) if vb >= 0 else -1
                    if vab < 0:
                        continue
                    f_map[(v, a, b)] = len(fe)
                    fe.append((e_map[(v, a)], e_map[(va, b)], e_map[(vb, a)], e_map[(v, b)]))
                    fab.append((a, b))
        self.N2: int = len(fe)
        self.face_edges: np.ndarray = np.asarray(fe, dtype=np.int32)
        self.face_ab: np.ndarray = np.asarray(fab, dtype=np.int32)

        cell_vs: list[tuple[int, ...]] = []
        cell_en: list[tuple[int, ...]] = []
        cell_fn: list[tuple[int, ...]] = []
        cell_abc: list[tuple[int, int, int]] = []
        for v in range(self.N0):
            for a in range(6):
                va = int(nbr_pos[v, a])
                if va < 0:
                    continue
                for b in range(a + 1, 6):
                    vb = int(nbr_pos[v, b])
                    vab = int(nbr_pos[va, b]) if vb >= 0 else -1
                    if vab < 0:
                        continue
                    for c in range(b + 1, 6):
                        vc = int(nbr_pos[v, c])
                        vac = int(nbr_pos[va, c])
                        vbc = int(nbr_pos[vb, c])
                        vabc = int(nbr_pos[vab, c])
                        if vc < 0 or vac < 0 or vbc < 0 or vabc < 0:
                            continue
                        cell_vs.append((v, vc, vb, vbc, va, vac, vab, vabc))
                        cell_en.append(
                            (
                                e_map[(v, a)],
                                e_map[(vb, a)],
                                e_map[(vc, a)],
                                e_map[(vbc, a)],
                                e_map[(v, b)],
                                e_map[(va, b)],
                                e_map[(vc, b)],
                                e_map[(vac, b)],
                                e_map[(v, c)],
                                e_map[(va, c)],
                                e_map[(vb, c)],
                                e_map[(vab, c)],
                            )
                        )
                        cell_fn.append(
                            (
                                f_map[(v, b, c)],
                                f_map[(va, b, c)],
                                f_map[(v, a, c)],
                                f_map[(vb, a, c)],
                                f_map[(v, a, b)],
                                f_map[(vc, a, b)],
                            )
                        )
                        cell_abc.append((a, b, c))

        self.N3: int = len(cell_abc)
        self.N_tot: int = self.N0 + self.N1 + self.N2 + self.N3
        self.cell_en: np.ndarray = np.asarray(cell_en, dtype=np.int32)
        self.cell_fn: np.ndarray = np.asarray(cell_fn, dtype=np.int32)
        self.cell_abc: np.ndarray = np.asarray(cell_abc, dtype=np.int32)

        assert self.N0 == int(akn["N0"]), f"N0 mismatch: {self.N0} vs {akn['N0']}"
        assert self.N1 == int(akn["N1"]), f"N1 mismatch: {self.N1} vs {akn['N1']}"
        assert self.N2 == int(akn["N2"]), f"N2 mismatch: {self.N2} vs {akn['N2']}"
        assert self.N3 == int(akn["N3"]), f"N3 mismatch: {self.N3} vs {akn['N3']}"
        assert np.array_equal(self.face_edges, np.asarray(akn["face_edges"], dtype=np.int32)), (
            "Reconstructed face_edges mismatch against build_periodic_akn_approximant"
        )

        # Precompute reference element Whitney mass matrices for all 20 axis triples
        loc_m1: dict[tuple[int, int, int], np.ndarray] = {}
        loc_m2: dict[tuple[int, int, int], np.ndarray] = {}
        loc_xe: dict[tuple[int, int, int], np.ndarray] = {}
        loc_xf: dict[tuple[int, int, int], np.ndarray] = {}
        loc_vol: dict[tuple[int, int, int], float] = {}
        for abc in itertools.combinations(range(6), 3):
            E = np.column_stack([self.b_par[:, abc[0]], self.b_par[:, abc[1]], self.b_par[:, abc[2]]])
            vol, m1_l, m2_l, xe_l, xf_l = _element_whitney_mats(E)
            loc_vol[abc] = vol
            loc_m1[abc] = m1_l
            loc_m2[abc] = m2_l
            loc_xe[abc] = xe_l
            loc_xf[abc] = xf_l

        s0 = np.zeros(self.N0, dtype=np.float64)
        vols = np.empty(self.N3, dtype=np.float64)
        abc_groups: dict[tuple[int, int, int], list[int]] = {}
        for cid, (vs, abc) in enumerate(zip(cell_vs, cell_abc)):
            vol = loc_vol[abc]
            vols[cid] = vol
            for vi in vs:
                s0[vi] += 0.125 * vol
            abc_groups.setdefault(abc, []).append(cid)

        # Precompute flat bincount scatter indices for fast M1(q), M2(q), and dM/dq assembly
        f1_idx: list[np.ndarray] = []
        f1_dx: list[np.ndarray] = []
        f1_val: list[np.ndarray] = []
        f2_idx: list[np.ndarray] = []
        f2_dx: list[np.ndarray] = []
        f2_val: list[np.ndarray] = []
        for abc, ids in abc_groups.items():
            cids = np.asarray(ids, dtype=np.int32)
            en = self.cell_en[cids]
            xe = loc_xe[abc]
            dx_e = xe[:, None, :] - xe[None, :, :]
            m1_l = loc_m1[abc]
            ii, jj = np.nonzero(np.abs(m1_l) > 1e-15)
            f1_idx.append((en[:, ii].ravel().astype(np.int64) * self.N1) + en[:, jj].ravel().astype(np.int64))
            f1_dx.append(np.tile(dx_e[ii, jj], (len(cids), 1)))
            f1_val.append(np.tile(m1_l[ii, jj], len(cids)))

            fn = self.cell_fn[cids]
            xf = loc_xf[abc]
            dx_f = xf[:, None, :] - xf[None, :, :]
            m2_l = loc_m2[abc]
            ii2, jj2 = np.nonzero(np.abs(m2_l) > 1e-15)
            f2_idx.append((fn[:, ii2].ravel().astype(np.int64) * self.N2) + fn[:, jj2].ravel().astype(np.int64))
            f2_dx.append(np.tile(dx_f[ii2, jj2], (len(cids), 1)))
            f2_val.append(np.tile(m2_l[ii2, jj2], len(cids)))

        self._m1_fidx: np.ndarray = np.ascontiguousarray(np.concatenate(f1_idx), dtype=np.int64)
        self._m1_dx: np.ndarray = np.ascontiguousarray(np.vstack(f1_dx), dtype=np.float64)
        self._m1_val: np.ndarray = np.ascontiguousarray(np.concatenate(f1_val), dtype=np.float64)
        self._m2_fidx: np.ndarray = np.ascontiguousarray(np.concatenate(f2_idx), dtype=np.int64)
        self._m2_dx: np.ndarray = np.ascontiguousarray(np.vstack(f2_dx), dtype=np.float64)
        self._m2_val: np.ndarray = np.ascontiguousarray(np.concatenate(f2_val), dtype=np.float64)

        self._s0_mh: np.ndarray = 1.0 / np.sqrt(s0)
        self._s3_ph: np.ndarray = 1.0 / np.sqrt(vols)
        self._e_idx: np.ndarray = np.arange(self.N1, dtype=np.int32)
        self._f_idx: np.ndarray = np.arange(self.N2, dtype=np.int32)
        self._c_idx: np.ndarray = np.arange(self.N3, dtype=np.int32)
        self._fa: np.ndarray = self.face_ab[:, 0]
        self._fb: np.ndarray = self.face_ab[:, 1]
        self._ca: np.ndarray = self.cell_abc[:, 0]
        self._cb: np.ndarray = self.cell_abc[:, 1]
        self._cc: np.ndarray = self.cell_abc[:, 2]
        self.build_s: float = float(time.perf_counter() - t0)

    def _assemble_mass(
        self,
        fidx: np.ndarray,
        dx: np.ndarray,
        val: np.ndarray,
        n_dim: int,
        q_vec: np.ndarray,
        with_grad: bool = False,
    ) -> tuple[np.ndarray, list[np.ndarray] | None]:
        ph = dx @ q_vec
        cph = val * np.cos(ph)
        sph = val * np.sin(ph)
        mat = (
            np.bincount(fidx, weights=cph, minlength=n_dim * n_dim)
            + 1j * np.bincount(fidx, weights=sph, minlength=n_dim * n_dim)
        ).reshape(n_dim, n_dim)
        mat = 0.5 * (mat + mat.conj().T)
        if not with_grad:
            return mat, None
        d_mats: list[np.ndarray] = []
        for mu in range(3):
            dm_re = np.bincount(fidx, weights=-dx[:, mu] * sph, minlength=n_dim * n_dim)
            dm_im = np.bincount(fidx, weights=+dx[:, mu] * cph, minlength=n_dim * n_dim)
            dm = (dm_re + 1j * dm_im).reshape(n_dim, n_dim)
            d_mats.append(0.5 * (dm + dm.conj().T))
        return mat, d_mats

    def _build_coboundaries(
        self, ep: np.ndarray, em: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d0 = np.zeros((self.N1, self.N0), dtype=np.complex128)
        d0[self._e_idx, self.edges_u] = -ep[self.edges_ax]
        d0[self._e_idx, self.edges_v] = +em[self.edges_ax]

        d1 = np.zeros((self.N2, self.N1), dtype=np.complex128)
        d1[self._f_idx, self.face_edges[:, 0]] = +ep[self._fb]
        d1[self._f_idx, self.face_edges[:, 1]] = +em[self._fa]
        d1[self._f_idx, self.face_edges[:, 2]] = -em[self._fb]
        d1[self._f_idx, self.face_edges[:, 3]] = -ep[self._fa]

        d2 = np.zeros((self.N3, self.N2), dtype=np.complex128)
        d2[self._c_idx, self.cell_fn[:, 0]] = -ep[self._ca]
        d2[self._c_idx, self.cell_fn[:, 1]] = +em[self._ca]
        d2[self._c_idx, self.cell_fn[:, 2]] = +ep[self._cb]
        d2[self._c_idx, self.cell_fn[:, 3]] = -em[self._cb]
        d2[self._c_idx, self.cell_fn[:, 4]] = -ep[self._cc]
        d2[self._c_idx, self.cell_fn[:, 5]] = +em[self._cc]
        return d0, d1, d2

    def build_raw_cochain_matrices(
        self, q_vec: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(d0, d1, d2, td0, td1, td2, M1, M2)`` at Bloch momentum ``q_vec``."""
        qv = np.asarray(q_vec, dtype=np.float64)
        qa = qv @ self.b_par
        ep = np.exp(+0.5j * qa)
        em = np.exp(-0.5j * qa)
        d0, d1, d2 = self._build_coboundaries(ep, em)

        M1, _ = self._assemble_mass(self._m1_fidx, self._m1_dx, self._m1_val, self.N1, qv, with_grad=False)
        w1, v1 = eigh(M1)
        sw1 = np.sqrt(w1)
        M1p = (v1 * sw1) @ v1.conj().T
        M1m = (v1 / sw1) @ v1.conj().T

        M2, _ = self._assemble_mass(self._m2_fidx, self._m2_dx, self._m2_val, self.N2, qv, with_grad=False)
        w2, v2 = eigh(M2)
        sw2 = np.sqrt(w2)
        M2p = (v2 * sw2) @ v2.conj().T
        M2m = (v2 / sw2) @ v2.conj().T

        td0 = (M1p @ d0) * self._s0_mh[None, :]
        td1 = M2p @ d1 @ M1m
        td2 = (self._s3_ph[:, None] * d2) @ M2m
        return d0, d1, d2, td0, td1, td2, M1, M2

    def build_B_and_grad(
        self, q_vec: np.ndarray, with_grad: bool = False
    ) -> tuple[np.ndarray, list[np.ndarray] | None]:
        """Build chiral block ``B(q)`` and optional exact Daleckii--Krein ``[dBx, dBy, dBz]``."""
        qv = np.asarray(q_vec, dtype=np.float64)
        qa = qv @ self.b_par
        ep = np.exp(+0.5j * qa)
        em = np.exp(-0.5j * qa)
        d0, d1, d2 = self._build_coboundaries(ep, em)

        M1, dM1 = self._assemble_mass(self._m1_fidx, self._m1_dx, self._m1_val, self.N1, qv, with_grad=with_grad)
        w1, v1 = eigh(M1)
        sw1 = np.sqrt(w1)
        M1p = (v1 * sw1) @ v1.conj().T
        M1m = (v1 / sw1) @ v1.conj().T

        M2, dM2 = self._assemble_mass(self._m2_fidx, self._m2_dx, self._m2_val, self.N2, qv, with_grad=with_grad)
        w2, v2 = eigh(M2)
        sw2 = np.sqrt(w2)
        M2p = (v2 * sw2) @ v2.conj().T
        M2m = (v2 / sw2) @ v2.conj().T

        td0 = (M1p @ d0) * self._s0_mh[None, :]
        td1 = M2p @ d1 @ M1m
        td2 = (self._s3_ph[:, None] * d2) @ M2m

        B = np.zeros((self.N1 + self.N3, self.N0 + self.N2), dtype=np.complex128)
        B[: self.N1, : self.N0] = td0
        B[: self.N1, self.N0 :] = -td1.conj().T
        B[self.N1 :, self.N0 :] = td2
        if not with_grad:
            return B, None

        assert dM1 is not None and dM2 is not None
        K1p = 1.0 / (sw1[:, None] + sw1[None, :])
        K1m = -K1p / (sw1[:, None] * sw1[None, :])
        K2p = 1.0 / (sw2[:, None] + sw2[None, :])
        K2m = -K2p / (sw2[:, None] * sw2[None, :])

        dB_list: list[np.ndarray] = []
        for mu in range(3):
            ba = self.b_par[mu, :]
            dep = (+0.5j * ba) * ep
            dem = (-0.5j * ba) * em
            dd0, dd1, dd2 = self._build_coboundaries(dep, dem)

            dm1_e = v1.conj().T @ dM1[mu] @ v1
            dM1p = v1 @ (dm1_e * K1p) @ v1.conj().T
            dM1m = v1 @ (dm1_e * K1m) @ v1.conj().T
            dm2_e = v2.conj().T @ dM2[mu] @ v2
            dM2p = v2 @ (dm2_e * K2p) @ v2.conj().T
            dM2m = v2 @ (dm2_e * K2m) @ v2.conj().T

            dtd0 = (dM1p @ d0 + M1p @ dd0) * self._s0_mh[None, :]
            dtd1 = dM2p @ d1 @ M1m + M2p @ dd1 @ M1m + M2p @ d1 @ dM1m
            dtd2 = (self._s3_ph[:, None] * dd2) @ M2m + (self._s3_ph[:, None] * d2) @ dM2m

            dB = np.zeros((self.N1 + self.N3, self.N0 + self.N2), dtype=np.complex128)
            dB[: self.N1, : self.N0] = dtd0
            dB[: self.N1, self.N0 :] = -dtd1.conj().T
            dB[self.N1 :, self.N0 :] = dtd2
            dB_list.append(dB)
        return B, dB_list

    def build_d2B_axis(self, q_vec: np.ndarray, axis: int = 0, h2: float = 1e-4) -> np.ndarray:
        """Compute central second derivative ``d^2 B / dq_axis^2`` for Ward tadpole."""
        e = np.zeros(3, dtype=np.float64)
        e[axis] = 1.0
        qv = np.asarray(q_vec, dtype=np.float64)
        B0, _ = self.build_B_and_grad(qv, with_grad=False)
        Bp, _ = self.build_B_and_grad(qv + h2 * e, with_grad=False)
        Bm, _ = self.build_B_and_grad(qv - h2 * e, with_grad=False)
        return (Bp - 2.0 * B0 + Bm) / (h2**2)


class PeriodicBlochCubic:
    """Exact Bloch-twisted Hybrid-Whitney (or Diagonal) cochain engine on a cubic 3-torus."""

    def __init__(self, L: int, whitney: bool = True) -> None:
        t0 = time.perf_counter()
        self.L: int = int(L)
        self.whitney: bool = bool(whitney)
        self.name: str = f"Cubic_{self.L}^3_{'Whitney' if self.whitney else 'Diag'}"
        self.L_box: float = float(self.L)
        self.V_tot: float = self.L_box**3
        self.N0: int = self.L**3
        self.N1: int = 3 * self.N0
        self.N2: int = 3 * self.N0
        self.N3: int = self.N0
        self.N_tot: int = 8 * self.N0

        l_box = self.L

        def vid(x: int, y: int, z: int) -> int:
            return ((x % l_box) * l_box + (y % l_box)) * l_box + (z % l_box)

        self._idx0: np.ndarray = np.arange(self.N0, dtype=np.int32)
        self._px: np.ndarray = np.array(
            [vid(x + 1, y, z) for x in range(l_box) for y in range(l_box) for z in range(l_box)], dtype=np.int32
        )
        self._py: np.ndarray = np.array(
            [vid(x, y + 1, z) for x in range(l_box) for y in range(l_box) for z in range(l_box)], dtype=np.int32
        )
        self._pz: np.ndarray = np.array(
            [vid(x, y, z + 1) for x in range(l_box) for y in range(l_box) for z in range(l_box)], dtype=np.int32
        )
        self._mx: np.ndarray = np.array(
            [vid(x - 1, y, z) for x in range(l_box) for y in range(l_box) for z in range(l_box)], dtype=np.int32
        )
        self._my: np.ndarray = np.array(
            [vid(x, y - 1, z) for x in range(l_box) for y in range(l_box) for z in range(l_box)], dtype=np.int32
        )
        self._mz: np.ndarray = np.array(
            [vid(x, y, z - 1) for x in range(l_box) for y in range(l_box) for z in range(l_box)], dtype=np.int32
        )
        self.build_s: float = float(time.perf_counter() - t0)

    def _shift_op(self, p_idx: np.ndarray, q_a: float) -> tuple[np.ndarray, np.ndarray]:
        ep = np.exp(+0.5j * q_a)
        em = np.exp(-0.5j * q_a)
        S = -ep * np.eye(self.N0, dtype=np.complex128)
        S[self._idx0, p_idx] += em
        dS = (-0.5j * ep) * np.eye(self.N0, dtype=np.complex128)
        dS[self._idx0, p_idx] += -0.5j * em
        return S, dS

    def _mass_1d(self, p_idx: np.ndarray, m_idx: np.ndarray, q_a: float) -> tuple[np.ndarray, np.ndarray]:
        M = (2.0 / 3.0) * np.eye(self.N0, dtype=np.complex128)
        M[self._idx0, p_idx] += (1.0 / 6.0) * np.exp(-1j * q_a)
        M[self._idx0, m_idx] += (1.0 / 6.0) * np.exp(+1j * q_a)
        dM = np.zeros((self.N0, self.N0), dtype=np.complex128)
        dM[self._idx0, p_idx] += (-1j / 6.0) * np.exp(-1j * q_a)
        dM[self._idx0, m_idx] += (+1j / 6.0) * np.exp(+1j * q_a)
        return M, dM

    @staticmethod
    def _sqrt_1d(
        M: np.ndarray, dM: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        w, v = eigh(M)
        sw = np.sqrt(w)
        Mp = (v * sw) @ v.conj().T
        Mm = (v / sw) @ v.conj().T
        if dM is None:
            return Mp, Mm, None, None
        Kp = 1.0 / (sw[:, None] + sw[None, :])
        Km = -Kp / (sw[:, None] * sw[None, :])
        dme = v.conj().T @ dM @ v
        dMp = v @ (dme * Kp) @ v.conj().T
        dMm = v @ (dme * Km) @ v.conj().T
        return Mp, Mm, dMp, dMm

    def build_raw_cochain_matrices(
        self, q_vec: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(d0, d1, d2, td0, td1, td2, M1, M2)`` at Bloch momentum ``q_vec``."""
        qx, qy, qz = float(q_vec[0]), float(q_vec[1]), float(q_vec[2])
        n0 = self.N0
        Sx, _ = self._shift_op(self._px, qx)
        Sy, _ = self._shift_op(self._py, qy)
        Sz, _ = self._shift_op(self._pz, qz)

        d0 = np.zeros((3 * n0, n0), dtype=np.complex128)
        d0[0:n0, :] = Sx
        d0[n0 : 2 * n0, :] = Sy
        d0[2 * n0 : 3 * n0, :] = Sz

        d1 = np.zeros((3 * n0, 3 * n0), dtype=np.complex128)
        d1[0:n0, 0:n0] = -Sy
        d1[0:n0, n0 : 2 * n0] = +Sx
        d1[n0 : 2 * n0, 0:n0] = -Sz
        d1[n0 : 2 * n0, 2 * n0 : 3 * n0] = +Sx
        d1[2 * n0 : 3 * n0, n0 : 2 * n0] = -Sz
        d1[2 * n0 : 3 * n0, 2 * n0 : 3 * n0] = +Sy

        d2 = np.zeros((n0, 3 * n0), dtype=np.complex128)
        d2[:, 0:n0] = +Sz
        d2[:, n0 : 2 * n0] = -Sy
        d2[:, 2 * n0 : 3 * n0] = +Sx

        if self.whitney:
            Mx, _ = self._mass_1d(self._px, self._mx, qx)
            My, _ = self._mass_1d(self._py, self._my, qy)
            Mz, _ = self._mass_1d(self._pz, self._mz, qz)
            Mxp, Mxm, _, _ = self._sqrt_1d(Mx, None)
            Myp, Mym, _, _ = self._sqrt_1d(My, None)
            Mzp, Mzm, _, _ = self._sqrt_1d(Mz, None)
            M1 = np.zeros((3 * n0, 3 * n0), dtype=np.complex128)
            M1[0:n0, 0:n0] = My @ Mz
            M1[n0 : 2 * n0, n0 : 2 * n0] = Mx @ Mz
            M1[2 * n0 : 3 * n0, 2 * n0 : 3 * n0] = Mx @ My
            M2 = np.zeros((3 * n0, 3 * n0), dtype=np.complex128)
            M2[0:n0, 0:n0] = Mz
            M2[n0 : 2 * n0, n0 : 2 * n0] = My
            M2[2 * n0 : 3 * n0, 2 * n0 : 3 * n0] = Mx
            M1p = np.zeros((3 * n0, 3 * n0), dtype=np.complex128)
            M1m = np.zeros((3 * n0, 3 * n0), dtype=np.complex128)
            M2p = np.zeros((3 * n0, 3 * n0), dtype=np.complex128)
            M2m = np.zeros((3 * n0, 3 * n0), dtype=np.complex128)
            M1p[0:n0, 0:n0] = Myp @ Mzp
            M1p[n0 : 2 * n0, n0 : 2 * n0] = Mxp @ Mzp
            M1p[2 * n0 : 3 * n0, 2 * n0 : 3 * n0] = Mxp @ Myp
            M1m[0:n0, 0:n0] = Mym @ Mzm
            M1m[n0 : 2 * n0, n0 : 2 * n0] = Mxm @ Mzm
            M1m[2 * n0 : 3 * n0, 2 * n0 : 3 * n0] = Mxm @ Mym
            M2p[0:n0, 0:n0] = Mzp
            M2p[n0 : 2 * n0, n0 : 2 * n0] = Myp
            M2p[2 * n0 : 3 * n0, 2 * n0 : 3 * n0] = Mxp
            M2m[0:n0, 0:n0] = Mzm
            M2m[n0 : 2 * n0, n0 : 2 * n0] = Mym
            M2m[2 * n0 : 3 * n0, 2 * n0 : 3 * n0] = Mxm
            td0 = M1p @ d0
            td1 = M2p @ d1 @ M1m
            td2 = d2 @ M2m
        else:
            M1 = np.eye(3 * n0, dtype=np.complex128)
            M2 = np.eye(3 * n0, dtype=np.complex128)
            td0, td1, td2 = d0.copy(), d1.copy(), d2.copy()

        return d0, d1, d2, td0, td1, td2, M1, M2

    def build_B_and_grad(
        self, q_vec: np.ndarray, with_grad: bool = False
    ) -> tuple[np.ndarray, list[np.ndarray] | None]:
        """Build chiral block ``B(q)`` and optional exact commuting-Whitney ``[dBx, dBy, dBz]``."""
        qx, qy, qz = float(q_vec[0]), float(q_vec[1]), float(q_vec[2])
        n0 = self.N0
        Sx, dSx = self._shift_op(self._px, qx)
        Sy, dSy = self._shift_op(self._py, qy)
        Sz, dSz = self._shift_op(self._pz, qz)

        if self.whitney:
            Mx, dMx = self._mass_1d(self._px, self._mx, qx)
            My, dMy = self._mass_1d(self._py, self._my, qy)
            Mz, dMz = self._mass_1d(self._pz, self._mz, qz)
            Mxp, Mxm, dMxp, dMxm = self._sqrt_1d(Mx, dMx if with_grad else None)
            Myp, Mym, dMyp, dMym = self._sqrt_1d(My, dMy if with_grad else None)
            Mzp, Mzm, dMzp, dMzm = self._sqrt_1d(Mz, dMz if with_grad else None)
            M1xp, M1xm = Myp @ Mzp, Mym @ Mzm
            M1yp, M1ym = Mxp @ Mzp, Mxm @ Mzm
            M1zp, M1zm = Mxp @ Myp, Mxm @ Mym
            M20p, M20m = Mzp, Mzm
            M21p, M21m = Myp, Mym
            M22p, M22m = Mxp, Mxm
        else:
            I0 = np.eye(n0, dtype=np.complex128)
            Z0 = np.zeros((n0, n0), dtype=np.complex128)
            Mxp = Mxm = Myp = Mym = Mzp = Mzm = I0
            M1xp = M1xm = M1yp = M1ym = M1zp = M1zm = I0
            M20p = M20m = M21p = M21m = M22p = M22m = I0
            dMxp = dMxm = dMyp = dMym = dMzp = dMzm = Z0

        B = np.zeros((4 * n0, 4 * n0), dtype=np.complex128)
        B[0:n0, 0:n0] = M1xp @ Sx
        B[n0 : 2 * n0, 0:n0] = M1yp @ Sy
        B[2 * n0 : 3 * n0, 0:n0] = M1zp @ Sz

        td1_00 = -M20p @ Sy @ M1xm
        td1_01 = +M20p @ Sx @ M1ym
        td1_10 = -M21p @ Sz @ M1xm
        td1_12 = +M21p @ Sx @ M1zm
        td1_21 = -M22p @ Sz @ M1ym
        td1_22 = +M22p @ Sy @ M1zm

        B[0:n0, n0 : 2 * n0] = -td1_00.conj().T
        B[0:n0, 2 * n0 : 3 * n0] = -td1_10.conj().T
        B[n0 : 2 * n0, n0 : 2 * n0] = -td1_01.conj().T
        B[n0 : 2 * n0, 3 * n0 : 4 * n0] = -td1_21.conj().T
        B[2 * n0 : 3 * n0, 2 * n0 : 3 * n0] = -td1_12.conj().T
        B[2 * n0 : 3 * n0, 3 * n0 : 4 * n0] = -td1_22.conj().T

        B[3 * n0 : 4 * n0, n0 : 2 * n0] = Sz @ M20m
        B[3 * n0 : 4 * n0, 2 * n0 : 3 * n0] = -Sy @ M21m
        B[3 * n0 : 4 * n0, 3 * n0 : 4 * n0] = Sx @ M22m

        if not with_grad:
            return B, None

        assert dMxp is not None and dMxm is not None
        assert dMyp is not None and dMym is not None
        assert dMzp is not None and dMzm is not None
        dB_list: list[np.ndarray] = []
        for mu in range(3):
            dB = np.zeros((4 * n0, 4 * n0), dtype=np.complex128)
            if mu == 0:
                dB[0:n0, 0:n0] = M1xp @ dSx
                dB[n0 : 2 * n0, 0:n0] = (dMxp @ Mzp) @ Sy
                dB[2 * n0 : 3 * n0, 0:n0] = (dMxp @ Myp) @ Sz
                dt01 = dSx @ Mxm + Sx @ dMxm
                dB[n0 : 2 * n0, n0 : 2 * n0] = -dt01.conj().T
                dB[2 * n0 : 3 * n0, 2 * n0 : 3 * n0] = -dt01.conj().T
                dB[3 * n0 : 4 * n0, 3 * n0 : 4 * n0] = dt01
            elif mu == 1:
                dB[0:n0, 0:n0] = (dMyp @ Mzp) @ Sx
                dB[n0 : 2 * n0, 0:n0] = M1yp @ dSy
                dB[2 * n0 : 3 * n0, 0:n0] = (Mxp @ dMyp) @ Sz
                dt00 = -(dSy @ Mym + Sy @ dMym)
                dB[0:n0, n0 : 2 * n0] = -dt00.conj().T
                dB[2 * n0 : 3 * n0, 3 * n0 : 4 * n0] = +dt00.conj().T
                dB[3 * n0 : 4 * n0, 2 * n0 : 3 * n0] = dt00
            else:
                dB[0:n0, 0:n0] = (Myp @ dMzp) @ Sx
                dB[n0 : 2 * n0, 0:n0] = (Mxp @ dMzp) @ Sy
                dB[2 * n0 : 3 * n0, 0:n0] = M1zp @ dSz
                dt10 = -(dSz @ Mzm + Sz @ dMzm)
                dB[0:n0, 2 * n0 : 3 * n0] = -dt10.conj().T
                dB[n0 : 2 * n0, 3 * n0 : 4 * n0] = -dt10.conj().T
                dB[3 * n0 : 4 * n0, n0 : 2 * n0] = -dt10
            dB_list.append(dB)
        return B, dB_list

    def build_d2B_axis(self, q_vec: np.ndarray, axis: int = 0, h2: float = 1e-4) -> np.ndarray:
        """Compute central second derivative ``d^2 B / dq_axis^2`` for Ward tadpole."""
        e = np.zeros(3, dtype=np.float64)
        e[axis] = 1.0
        qv = np.asarray(q_vec, dtype=np.float64)
        B0, _ = self.build_B_and_grad(qv, with_grad=False)
        Bp, _ = self.build_B_and_grad(qv + h2 * e, with_grad=False)
        Bm, _ = self.build_B_and_grad(qv - h2 * e, with_grad=False)
        return (Bp - 2.0 * B0 + Bm) / (h2**2)


def deflated_chiral_svd(B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact SVD ``B = U diag(s) V^H`` via Gram ``eigh`` with tiny-mode deflation."""
    gram = B.conj().T @ B
    gram = 0.5 * (gram + gram.conj().T)
    s2, Ve = eigh(gram)
    r_small = int(np.sum(s2 < 1e-4))
    if r_small == 0:
        s = np.sqrt(s2)
        return (B @ Ve) / s[None, :], s, Ve

    s_big = np.sqrt(s2[r_small:])
    Ve_big = Ve[:, r_small:]
    Uo_big = (B @ Ve_big) / s_big[None, :]

    n_dim = B.shape[0]
    rng = np.random.default_rng(12345)
    Ve_sm = Ve[:, :r_small]
    cand = rng.standard_normal((n_dim, r_small + 4)) + 1j * rng.standard_normal((n_dim, r_small + 4))
    cand[:, :r_small] += B @ Ve_sm
    # Double classical Gram--Schmidt for machine-precision orthogonality
    cand -= Uo_big @ (Uo_big.conj().T @ cand)
    cand -= Uo_big @ (Uo_big.conj().T @ cand)
    Q_left, _, _ = svd(cand, full_matrices=False)
    Q_left = Q_left[:, :r_small]

    B_tiny = Q_left.conj().T @ (B @ Ve_sm)
    u_t, s_sm, vh_t = svd(B_tiny, full_matrices=True)
    Uo_sm = Q_left @ u_t
    Ve_sm_rot = Ve_sm @ vh_t.conj().T
    return (
        np.hstack([Uo_sm, Uo_big]),
        np.concatenate([s_sm, s_big]),
        np.hstack([Ve_sm_rot, Ve_big]),
    )


def _chiral_coeffs(s: np.ndarray, m_val: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e_val = np.sqrt(s**2 + m_val**2)
    c_val = np.sqrt(0.5 * (e_val + m_val) / e_val)
    sn_val = np.sqrt(0.5 * (e_val - m_val) / e_val)
    return e_val, c_val, sn_val


def eval_qed_bubble_cont(
    Um: np.ndarray,
    sm: np.ndarray,
    Vme: np.ndarray,
    Up: np.ndarray,
    sp: np.ndarray,
    Vpe: np.ndarray,
    dB: np.ndarray,
    m_val: float,
    omega: float,
    V_tot: float,
) -> float:
    """Evaluate exact continuous-time 1-loop QED polarization bubble (``N_flav = 2``)."""
    A = Um.conj().T @ (dB @ Vpe)
    C = Vme.conj().T @ (dB.conj().T @ Up)
    Em, cm, snm = _chiral_coeffs(sm, m_val)
    Ep, cp, snp = _chiral_coeffs(sp, m_val)
    M_np = (cm[:, None] * cp[None, :]) * A - (snm[:, None] * snp[None, :]) * C
    M_pn = (cm[:, None] * cp[None, :]) * C - (snm[:, None] * snp[None, :]) * A
    S = Em[:, None] + Ep[None, :]
    val = np.sum((np.real(M_np.conj() * M_np) + np.real(M_pn.conj() * M_pn)) * S / (S**2 - omega**2))
    return -float(val) / (2.0 * V_tot)


def eval_yuk_bubble_cont(
    Um: np.ndarray,
    sm: np.ndarray,
    Vme: np.ndarray,
    Up: np.ndarray,
    sp: np.ndarray,
    Vpe: np.ndarray,
    m_val: float,
    omega: float,
    V_tot: float,
) -> float:
    """Evaluate exact continuous-time 1-loop Yukawa polarization bubble (``N_flav = 2``)."""
    Ae = Vme.conj().T @ Vpe
    Ao = Um.conj().T @ Up
    Em, cm, snm = _chiral_coeffs(sm, m_val)
    Ep, cp, snp = _chiral_coeffs(sp, m_val)
    Y_np = -(snm[:, None] * cp[None, :]) * Ae - (cm[:, None] * snp[None, :]) * Ao
    Y_pn = -(cm[:, None] * snp[None, :]) * Ae - (snm[:, None] * cp[None, :]) * Ao
    S = Em[:, None] + Ep[None, :]
    val = np.sum((np.real(Y_np.conj() * Y_np) + np.real(Y_pn.conj() * Y_pn)) * S / (S**2 - omega**2))
    return -float(val) / (2.0 * V_tot)


def eval_ward_single_twist(
    U0: np.ndarray,
    s0: np.ndarray,
    V0e: np.ndarray,
    dB_ax: np.ndarray,
    d2B_ax: np.ndarray,
    m_val: float,
    V_tot: float,
) -> float:
    """Evaluate single-twist Ward photon mass squared ``m_gamma^2 = Pi_para(0,0) + Dia``."""
    para0 = eval_qed_bubble_cont(U0, s0, V0e, U0, s0, V0e, dB_ax, m_val, 0.0, V_tot)
    _, c0, sn0 = _chiral_coeffs(s0, m_val)
    diag_udv = np.real(np.sum(np.conj(U0) * (d2B_ax @ V0e), axis=0))
    dia0 = -float(np.sum(c0 * sn0 * diag_udv)) / V_tot
    return para0 + dia0


def chiral_qed_blocks_sq(
    Um: np.ndarray,
    sm: np.ndarray,
    Vme: np.ndarray,
    Up: np.ndarray,
    sp: np.ndarray,
    Vpe: np.ndarray,
    dB: np.ndarray,
    m_val: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return squared 4-block QED vertex elements ``(W_mm, W_mp, W_pm, W_pp)``."""
    A = Um.conj().T @ (dB @ Vpe)
    C = Vme.conj().T @ (dB.conj().T @ Up)
    _, cm, snm = _chiral_coeffs(sm, m_val)
    _, cp, snp = _chiral_coeffs(sp, m_val)
    J_mm = -(snm[:, None] * cp[None, :]) * C - (cm[:, None] * snp[None, :]) * A
    J_mp = +(cm[:, None] * cp[None, :]) * A - (snm[:, None] * snp[None, :]) * C
    J_pm = +(cm[:, None] * cp[None, :]) * C - (snm[:, None] * snp[None, :]) * A
    J_pp = +(cm[:, None] * snp[None, :]) * C + (snm[:, None] * cp[None, :]) * A
    return (
        np.real(J_mm.conj() * J_mm),
        np.real(J_mp.conj() * J_mp),
        np.real(J_pm.conj() * J_pm),
        np.real(J_pp.conj() * J_pp),
    )


def chiral_yuk_blocks_sq(
    Um: np.ndarray,
    sm: np.ndarray,
    Vme: np.ndarray,
    Up: np.ndarray,
    sp: np.ndarray,
    Vpe: np.ndarray,
    m_val: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return squared 4-block Yukawa vertex elements ``(W_mm, W_mp, W_pm, W_pp)``."""
    Ae = Vme.conj().T @ Vpe
    Ao = Um.conj().T @ Up
    _, cm, snm = _chiral_coeffs(sm, m_val)
    _, cp, snp = _chiral_coeffs(sp, m_val)
    Y_mm = +(snm[:, None] * snp[None, :]) * Ae - (cm[:, None] * cp[None, :]) * Ao
    Y_mp = -(snm[:, None] * cp[None, :]) * Ae - (cm[:, None] * snp[None, :]) * Ao
    Y_pm = -(cm[:, None] * snp[None, :]) * Ae - (snm[:, None] * cp[None, :]) * Ao
    Y_pp = +(cm[:, None] * cp[None, :]) * Ae - (snm[:, None] * snp[None, :]) * Ao
    return (
        np.real(Y_mm.conj() * Y_mm),
        np.real(Y_mp.conj() * Y_mp),
        np.real(Y_pm.conj() * Y_pm),
        np.real(Y_pp.conj() * Y_pp),
    )


def eval_eucl_from_sq_blocks(
    E0: np.ndarray,
    E1: np.ndarray,
    blocks_list: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    p4: float,
    omega_t: float,
    m_scale: float,
    V_tot: float,
    n_gl: int = 64,
) -> list[float]:
    """Evaluate Euclidean finite-tick bubble ``|k4| <= omega_t`` reusing ``I_rs`` across operators."""
    t_max = math.asinh(float(omega_t) / float(m_scale))
    xi, wi = np.polynomial.legendre.leggauss(n_gl)
    tk = t_max * xi
    k4 = m_scale * np.sinh(tk)
    wk4 = m_scale * np.cosh(tk) * (t_max * wi) / (2.0 * math.pi)

    z1 = 1j * (k4[:, None] - 0.5 * p4)
    z2 = 1j * (k4[:, None] + 0.5 * p4)
    im0 = 1.0 / (z1 + E0[None, :])
    ip0 = 1.0 / (z1 - E0[None, :])
    im1 = 1.0 / (z2 + E1[None, :])
    ip1 = 1.0 / (z2 - E1[None, :])

    im0w = im0.T * wk4[None, :]
    ip0w = ip0.T * wk4[None, :]
    I_mm = im0w @ im1
    I_mp = im0w @ ip1
    I_pm = ip0w @ im1
    I_pp = ip0w @ ip1

    out: list[float] = []
    inv_norm = 1.0 / (2.0 * V_tot)
    for w_mm, w_mp, w_pm, w_pp in blocks_list:
        val = (
            np.sum(w_mm * I_mm)
            + np.sum(w_mp * I_mp)
            + np.sum(w_pm * I_pm)
            + np.sum(w_pp * I_pp)
        )
        out.append(float(np.real(val)) * inv_norm)
    return out


def _eval_cont_dc2_qed(
    U0: np.ndarray,
    s0: np.ndarray,
    V0e: np.ndarray,
    Um: np.ndarray,
    sm: np.ndarray,
    Vme: np.ndarray,
    Up: np.ndarray,
    sp: np.ndarray,
    Vpe: np.ndarray,
    dB_dir: np.ndarray,
    m_val: float,
    V_tot: float,
    dq: float = 1e-3,
    dw: float = 1e-3,
) -> float:
    p0 = eval_qed_bubble_cont(U0, s0, V0e, U0, s0, V0e, dB_dir, m_val, 0.0, V_tot)
    pw = eval_qed_bubble_cont(U0, s0, V0e, U0, s0, V0e, dB_dir, m_val, dw, V_tot)
    pqp = eval_qed_bubble_cont(Um, sm, Vme, Up, sp, Vpe, dB_dir, m_val, 0.0, V_tot)
    pqm = eval_qed_bubble_cont(Up, sp, Vpe, Um, sm, Vme, dB_dir, m_val, 0.0, V_tot)
    return (pqp + pqm - 2.0 * p0) / (2.0 * dq**2) + (pw - p0) / (dw**2)


def _eval_cont_dc2_yuk(
    U0: np.ndarray,
    s0: np.ndarray,
    V0e: np.ndarray,
    Um: np.ndarray,
    sm: np.ndarray,
    Vme: np.ndarray,
    Up: np.ndarray,
    sp: np.ndarray,
    Vpe: np.ndarray,
    m_val: float,
    V_tot: float,
    dq: float = 1e-3,
    dw: float = 1e-3,
) -> float:
    p0 = eval_yuk_bubble_cont(U0, s0, V0e, U0, s0, V0e, m_val, 0.0, V_tot)
    pw = eval_yuk_bubble_cont(U0, s0, V0e, U0, s0, V0e, m_val, dw, V_tot)
    pqp = eval_yuk_bubble_cont(Um, sm, Vme, Up, sp, Vpe, m_val, 0.0, V_tot)
    pqm = eval_yuk_bubble_cont(Up, sp, Vpe, Um, sm, Vme, m_val, 0.0, V_tot)
    return (pqp + pqm - 2.0 * p0) / (2.0 * dq**2) + (pw - p0) / (dw**2)


def verify_bloch_invariants(
    cx: PeriodicBlochWhitneyAKN | PeriodicBlochCubic,
    m_chk: float = 0.60,
    dq: float = 1e-3,
    dw: float = 1e-3,
) -> dict[str, float]:
    """Verify nilpotency, Bloch periodicity, Daleckii--Krein grad, inversion, & Euclidean match."""
    q_test = np.array([0.17, -0.23, 0.31], dtype=np.float64)
    d0, d1, d2, td0, td1, td2, _, _ = cx.build_raw_cochain_matrices(q_test)
    nilp_d1d0 = float(np.max(np.abs(d1 @ d0)))
    nilp_d2d1 = float(np.max(np.abs(d2 @ d1)))
    ortho_td1d0 = float(np.max(np.abs(td1 @ td0)))
    ortho_td2d1 = float(np.max(np.abs(td2 @ td1)))

    # Exact Bloch periodicity under reciprocal lattice vector G_x = (2*pi/L_box, 0, 0)
    B_0, _ = cx.build_B_and_grad(np.zeros(3, dtype=np.float64), with_grad=False)
    B_Gx, _ = cx.build_B_and_grad(np.array([2.0 * math.pi / cx.L_box, 0.0, 0.0], dtype=np.float64), with_grad=False)
    _, s_0, _ = deflated_chiral_svd(B_0)
    _, s_Gx, _ = deflated_chiral_svd(B_Gx)
    bloch_err = float(np.max(np.abs(np.sort(s_Gx) - np.sort(s_0))))

    # Exact Daleckii--Krein derivative vs central FD (h = 1e-5)
    _, dB_an = cx.build_B_and_grad(q_test, with_grad=True)
    assert dB_an is not None
    h_fd = 1e-5
    dk_err = 0.0
    for mu in range(3):
        e = np.zeros(3, dtype=np.float64)
        e[mu] = 1.0
        Bp, _ = cx.build_B_and_grad(q_test + h_fd * e, with_grad=False)
        Bm, _ = cx.build_B_and_grad(q_test - h_fd * e, with_grad=False)
        dk_err = max(dk_err, float(np.max(np.abs(dB_an[mu] - (Bp - Bm) / (2.0 * h_fd)))))

    # Exact inversion symmetry dc2(+kb) == dc2(-kb) on oblique twist along (q_ico, E_1)
    _, q_ico, e_ico1 = get_six_qed_geometries()[4]
    kb_inv = (2.0 * math.pi / (3.0 * cx.L_box)) * np.array([1.0, -1.0, 1.0], dtype=np.float64)
    inv_vals: list[float] = []
    for sgn in (+1.0, -1.0):
        kb = sgn * kb_inv
        Bk, dBk = cx.build_B_and_grad(kb, with_grad=True)
        assert dBk is not None
        Uk, sk, Vk = deflated_chiral_svd(Bk)
        Bpk, _ = cx.build_B_and_grad(kb + 0.5 * dq * q_ico, with_grad=False)
        Bmk, _ = cx.build_B_and_grad(kb - 0.5 * dq * q_ico, with_grad=False)
        Upk, spk, Vpk = deflated_chiral_svd(Bpk)
        Umk, smk, Vmk = deflated_chiral_svd(Bmk)
        dB_e = e_ico1[0] * dBk[0] + e_ico1[1] * dBk[1] + e_ico1[2] * dBk[2]
        inv_vals.append(_eval_cont_dc2_qed(Uk, sk, Vk, Umk, smk, Vmk, Upk, spk, Vpk, dB_e, m_chk, cx.V_tot, dq, dw))
    inv_err = abs(inv_vals[0] - inv_vals[1])

    # Exact Euclidean (Omega_t = 1e4) vs continuous-time (Omega_t = inf) check
    kb_ec = (2.0 * math.pi / (3.0 * cx.L_box)) * np.array([1.0, 0.0, 0.0], dtype=np.float64)
    q001 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    B0, dB0 = cx.build_B_and_grad(kb_ec, with_grad=True)
    assert dB0 is not None
    U0, s0, V0e = deflated_chiral_svd(B0)
    Bp, _ = cx.build_B_and_grad(kb_ec + 0.5 * dq * q001, with_grad=False)
    Bm, _ = cx.build_B_and_grad(kb_ec - 0.5 * dq * q001, with_grad=False)
    Up, sp, Vpe = deflated_chiral_svd(Bp)
    Um, sm, Vme = deflated_chiral_svd(Bm)

    qed_cont = _eval_cont_dc2_qed(U0, s0, V0e, Um, sm, Vme, Up, sp, Vpe, dB0[0], m_chk, cx.V_tot, dq, dw)
    yuk_cont = _eval_cont_dc2_yuk(U0, s0, V0e, Um, sm, Vme, Up, sp, Vpe, m_chk, cx.V_tot, dq, dw)

    E0, _, _ = _chiral_coeffs(s0, m_chk)
    Em, _, _ = _chiral_coeffs(sm, m_chk)
    Ep, _, _ = _chiral_coeffs(sp, m_chk)
    q00 = chiral_qed_blocks_sq(U0, s0, V0e, U0, s0, V0e, dB0[0], m_chk)
    y00 = chiral_yuk_blocks_sq(U0, s0, V0e, U0, s0, V0e, m_chk)
    qmp = chiral_qed_blocks_sq(Um, sm, Vme, Up, sp, Vpe, dB0[0], m_chk)
    ymp = chiral_yuk_blocks_sq(Um, sm, Vme, Up, sp, Vpe, m_chk)
    qpm = chiral_qed_blocks_sq(Up, sp, Vpe, Um, sm, Vme, dB0[0], m_chk)
    ypm = chiral_yuk_blocks_sq(Up, sp, Vpe, Um, sm, Vme, m_chk)

    p0_q, p0_y = eval_eucl_from_sq_blocks(E0, E0, [q00, y00], 0.0, 1e4, m_chk, cx.V_tot, n_gl=64)
    pw_q, pw_y = eval_eucl_from_sq_blocks(E0, E0, [q00, y00], dw, 1e4, m_chk, cx.V_tot, n_gl=64)
    pqp_q, pqp_y = eval_eucl_from_sq_blocks(Em, Ep, [qmp, ymp], 0.0, 1e4, m_chk, cx.V_tot, n_gl=64)
    pqm_q, pqm_y = eval_eucl_from_sq_blocks(Ep, Em, [qpm, ypm], 0.0, 1e4, m_chk, cx.V_tot, n_gl=64)
    qed_eucl = (pqp_q + pqm_q - 2.0 * p0_q) / (2.0 * dq**2) - (pw_q - p0_q) / (dw**2)
    yuk_eucl = (pqp_y + pqm_y - 2.0 * p0_y) / (2.0 * dq**2) - (pw_y - p0_y) / (dw**2)

    return {
        "nilp_d1d0": nilp_d1d0,
        "nilp_d2d1": nilp_d2d1,
        "ortho_td1d0": ortho_td1d0,
        "ortho_td2d1": ortho_td2d1,
        "bloch_err": bloch_err,
        "dk_grad_err": dk_err,
        "inv_sym_err": inv_err,
        "eucl_qed_diff": abs(qed_eucl - qed_cont),
        "eucl_yuk_diff": abs(yuk_eucl - yuk_cont),
    }


def _unique_mp3_twists() -> list[tuple[tuple[int, int, int], float]]:
    """Return the 14 unique inversion-paired twists of the 3x3x3 Monkhorst--Pack mesh."""
    unique: list[tuple[tuple[int, int, int], float]] = []
    seen: set[tuple[int, int, int]] = set()
    for nx in (-1, 0, 1):
        for ny in (-1, 0, 1):
            for nz in (-1, 0, 1):
                t = (nx, ny, nz)
                if t in seen:
                    continue
                nt = (-nx, -ny, -nz)
                seen.add(t)
                seen.add(nt)
                unique.append((t, 1.0 if t == nt else 2.0))
    assert len(unique) == 14
    assert sum(w for _, w in unique) == 27.0
    return unique


def _eval_eucl_cached_dc2(
    cache: list[dict[str, object]],
    sector: str,
    omega_t: float,
    m_ref: float,
    V_tot: float,
    dq: float,
    dw: float,
    n_gl: int = 64,
) -> float:
    """Evaluate 3x3x3 supercell Euclidean ``delta c^2`` from cached twist blocks."""
    acc = 0.0
    k0 = "q00" if sector == "qed" else "y00"
    kmp = "qmp" if sector == "qed" else "ymp"
    kpm = "qpm" if sector == "qed" else "ypm"
    for item in cache:
        wt = float(item["wt"])
        E0 = item["E0"]
        Em = item["Em"]
        Ep = item["Ep"]
        b00 = item[k0]
        bmp = item[kmp]
        bpm = item[kpm]
        p0 = eval_eucl_from_sq_blocks(E0, E0, [b00], 0.0, omega_t, m_ref, V_tot, n_gl=n_gl)[0]
        pw = eval_eucl_from_sq_blocks(E0, E0, [b00], dw, omega_t, m_ref, V_tot, n_gl=n_gl)[0]
        pqp = eval_eucl_from_sq_blocks(Em, Ep, [bmp], 0.0, omega_t, m_ref, V_tot, n_gl=n_gl)[0]
        pqm = eval_eucl_from_sq_blocks(Ep, Em, [bpm], 0.0, omega_t, m_ref, V_tot, n_gl=n_gl)[0]
        acc += wt * ((pqp + pqm - 2.0 * p0) / (2.0 * dq**2) - (pw - p0) / (dw**2)) / 27.0
    return acc


def run_supercell_3x3x3_audit(
    cx: PeriodicBlochWhitneyAKN | PeriodicBlochCubic,
    m_ref: float = 0.60,
    masses: tuple[float, ...] = (0.30, 0.45, 0.60, 0.85, 1.20),
    omega_t_grid: tuple[float, ...] = (1.5, 2.2, 3.0, 4.0, 5.5, 8.0, 14.0),
    dq: float = 1e-3,
    dw: float = 1e-3,
) -> dict[str, object]:
    """Single-pass 3x3x3 supercell audit for Exps P5-2, P5-3, and P5-4."""
    t0 = time.perf_counter()
    geoms = get_six_qed_geometries()
    q_unique: list[np.ndarray] = [
        geoms[0][1],  # 0: q001
        geoms[1][1],  # 1: q110
        geoms[3][1],  # 2: q111
        geoms[4][1],  # 3: qico
    ]
    geom_q_idx = [0, 1, 1, 2, 3, 3]
    geom_labels = [g[0] for g in geoms]
    m_high = 1.20
    assert m_high in masses

    ward_1x1x1 = 0.0
    ward_3x3x3 = 0.0
    geom_dc2: dict[str, float] = {lbl: 0.0 for lbl in geom_labels}
    geom_dc2_m120: dict[str, float] = {"q001_E100": 0.0, "q110_E001": 0.0, "q110_E1m10": 0.0}
    mass_yuk: dict[float, float] = {float(m): 0.0 for m in masses}
    mass_qed: dict[float, float] = {float(m): 0.0 for m in masses}
    tick_yuk: list[float] = [0.0 for _ in omega_t_grid]
    tick_qed: list[float] = [0.0 for _ in omega_t_grid]

    twists = _unique_mp3_twists()
    tick_cache: list[dict[str, object]] = []
    V_tot = cx.V_tot

    for t, wt in twists:
        kb = (2.0 * math.pi / (3.0 * cx.L_box)) * np.array(t, dtype=np.float64)
        B0, dB = cx.build_B_and_grad(kb, with_grad=True)
        assert dB is not None
        U0, s0, V0e = deflated_chiral_svd(B0)

        # Ward photon mass squared (m_ref, axis 0)
        d2Bx = cx.build_d2B_axis(kb, axis=0, h2=1e-4)
        w_val = eval_ward_single_twist(U0, s0, V0e, dB[0], d2Bx, m_ref, V_tot)
        if t == (0, 0, 0):
            ward_1x1x1 = w_val
        ward_3x3x3 += (wt / 27.0) * w_val

        # Exact SVDs at ±0.5*dq for all 4 unique propagation directions
        q_pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for qh in q_unique:
            Bp, _ = cx.build_B_and_grad(kb + 0.5 * dq * qh, with_grad=False)
            Bm, _ = cx.build_B_and_grad(kb - 0.5 * dq * qh, with_grad=False)
            Up, sp, Vpe = deflated_chiral_svd(Bp)
            Um, sm, Vme = deflated_chiral_svd(Bm)
            q_pairs.append((Um, sm, Vme, Up, sp, Vpe))

        # Exp P5-2: all 6 geometries at m_ref + key 3 geometries at m = 1.20
        for gi, (lbl, _, eh) in enumerate(geoms):
            Um, sm, Vme, Up, sp, Vpe = q_pairs[geom_q_idx[gi]]
            dB_e = eh[0] * dB[0] + eh[1] * dB[1] + eh[2] * dB[2]
            geom_dc2[lbl] += (wt / 27.0) * _eval_cont_dc2_qed(
                U0, s0, V0e, Um, sm, Vme, Up, sp, Vpe, dB_e, m_ref, V_tot, dq, dw
            )
            if lbl in geom_dc2_m120:
                geom_dc2_m120[lbl] += (wt / 27.0) * _eval_cont_dc2_qed(
                    U0, s0, V0e, Um, sm, Vme, Up, sp, Vpe, dB_e, m_high, V_tot, dq, dw
                )

        # Exp P5-3: exact mass-independent sweep along q001 (Yukawa & QED)
        Um0, sm0, Vm0, Up0, sp0, Vp0 = q_pairs[0]
        # Precompute q001 overlaps ONCE for all 5 masses!
        A00 = U0.conj().T @ (dB[0] @ V0e)
        C00 = V0e.conj().T @ (dB[0].conj().T @ U0)
        Amp = Um0.conj().T @ (dB[0] @ Vp0)
        Cmp = Vm0.conj().T @ (dB[0].conj().T @ Up0)
        Apm = Up0.conj().T @ (dB[0] @ Vm0)
        Cpm = Vp0.conj().T @ (dB[0].conj().T @ Um0)
        Ae_mp = Vm0.conj().T @ Vp0
        Ao_mp = Um0.conj().T @ Up0
        Ae_pm = Ae_mp.conj().T
        Ao_pm = Ao_mp.conj().T

        for m_val in masses:
            mf = float(m_val)
            E0, c0, sn0 = _chiral_coeffs(s0, mf)
            Em, cm, snm = _chiral_coeffs(sm0, mf)
            Ep, cp, snp = _chiral_coeffs(sp0, mf)

            # QED
            S0 = E0[:, None] + E0[None, :]
            Smp = Em[:, None] + Ep[None, :]
            Spm = Ep[:, None] + Em[None, :]
            M0_np = (c0[:, None] * c0[None, :]) * A00 - (sn0[:, None] * sn0[None, :]) * C00
            M0_pn = (c0[:, None] * c0[None, :]) * C00 - (sn0[:, None] * sn0[None, :]) * A00
            w0_q = np.real(M0_np.conj() * M0_np) + np.real(M0_pn.conj() * M0_pn)
            p0_q = -float(np.sum(w0_q / S0)) / (2.0 * V_tot)
            pw_q = -float(np.sum(w0_q * S0 / (S0**2 - dw**2))) / (2.0 * V_tot)

            Mmp_np = (cm[:, None] * cp[None, :]) * Amp - (snm[:, None] * snp[None, :]) * Cmp
            Mmp_pn = (cm[:, None] * cp[None, :]) * Cmp - (snm[:, None] * snp[None, :]) * Amp
            pqp_q = -float(np.sum((np.real(Mmp_np.conj() * Mmp_np) + np.real(Mmp_pn.conj() * Mmp_pn)) / Smp)) / (
                2.0 * V_tot
            )
            Mpm_np = (cp[:, None] * cm[None, :]) * Apm - (snp[:, None] * snm[None, :]) * Cpm
            Mpm_pn = (cp[:, None] * cm[None, :]) * Cpm - (snp[:, None] * snm[None, :]) * Apm
            pqm_q = -float(np.sum((np.real(Mpm_np.conj() * Mpm_np) + np.real(Mpm_pn.conj() * Mpm_pn)) / Spm)) / (
                2.0 * V_tot
            )
            mass_qed[mf] += (wt / 27.0) * ((pqp_q + pqm_q - 2.0 * p0_q) / (2.0 * dq**2) + (pw_q - p0_q) / (dw**2))

            # Yukawa (at q=0, Ae=Ao=I so Y_np = Y_pn = -2*c0*sn0*I)
            y0_diag = 2.0 * (2.0 * c0 * sn0) ** 2
            p0_y = -float(np.sum(y0_diag / (2.0 * E0))) / (2.0 * V_tot)
            pw_y = -float(np.sum(y0_diag * (2.0 * E0) / ((2.0 * E0) ** 2 - dw**2))) / (2.0 * V_tot)

            Ymp_np = -(snm[:, None] * cp[None, :]) * Ae_mp - (cm[:, None] * snp[None, :]) * Ao_mp
            Ymp_pn = -(cm[:, None] * snp[None, :]) * Ae_mp - (snm[:, None] * cp[None, :]) * Ao_mp
            pqp_y = -float(np.sum((np.real(Ymp_np.conj() * Ymp_np) + np.real(Ymp_pn.conj() * Ymp_pn)) / Smp)) / (
                2.0 * V_tot
            )
            Ypm_np = -(snp[:, None] * cm[None, :]) * Ae_pm - (cp[:, None] * snm[None, :]) * Ao_pm
            Ypm_pn = -(cp[:, None] * snm[None, :]) * Ae_pm - (snp[:, None] * cm[None, :]) * Ao_pm
            pqm_y = -float(np.sum((np.real(Ypm_np.conj() * Ypm_np) + np.real(Ypm_pn.conj() * Ypm_pn)) / Spm)) / (
                2.0 * V_tot
            )
            mass_yuk[mf] += (wt / 27.0) * ((pqp_y + pqm_y - 2.0 * p0_y) / (2.0 * dq**2) + (pw_y - p0_y) / (dw**2))

        # Exp P5-4: Euclidean finite-tick sweeps at m_ref (reusing I_rs across Yukawa & QED!)
        E0r, _, _ = _chiral_coeffs(s0, m_ref)
        Emr, _, _ = _chiral_coeffs(sm0, m_ref)
        Epr, _, _ = _chiral_coeffs(sp0, m_ref)
        q00 = chiral_qed_blocks_sq(U0, s0, V0e, U0, s0, V0e, dB[0], m_ref)
        y00 = chiral_yuk_blocks_sq(U0, s0, V0e, U0, s0, V0e, m_ref)
        qmp = chiral_qed_blocks_sq(Um0, sm0, Vm0, Up0, sp0, Vp0, dB[0], m_ref)
        ymp = chiral_yuk_blocks_sq(Um0, sm0, Vm0, Up0, sp0, Vp0, m_ref)
        qpm = chiral_qed_blocks_sq(Up0, sp0, Vp0, Um0, sm0, Vm0, dB[0], m_ref)
        ypm = chiral_yuk_blocks_sq(Up0, sp0, Vp0, Um0, sm0, Vm0, m_ref)

        for oi, om in enumerate(omega_t_grid):
            p0_q, p0_y = eval_eucl_from_sq_blocks(E0r, E0r, [q00, y00], 0.0, om, m_ref, V_tot, n_gl=64)
            pw_q, pw_y = eval_eucl_from_sq_blocks(E0r, E0r, [q00, y00], dw, om, m_ref, V_tot, n_gl=64)
            pqp_q, pqp_y = eval_eucl_from_sq_blocks(Emr, Epr, [qmp, ymp], 0.0, om, m_ref, V_tot, n_gl=64)
            pqm_q, pqm_y = eval_eucl_from_sq_blocks(Epr, Emr, [qpm, ypm], 0.0, om, m_ref, V_tot, n_gl=64)
            tick_qed[oi] += (wt / 27.0) * ((pqp_q + pqm_q - 2.0 * p0_q) / (2.0 * dq**2) - (pw_q - p0_q) / (dw**2))
            tick_yuk[oi] += (wt / 27.0) * ((pqp_y + pqm_y - 2.0 * p0_y) / (2.0 * dq**2) - (pw_y - p0_y) / (dw**2))

        tick_cache.append(
            {
                "wt": wt,
                "E0": E0r,
                "Em": Emr,
                "Ep": Epr,
                "q00": q00,
                "y00": y00,
                "qmp": qmp,
                "ymp": ymp,
                "qpm": qpm,
                "ypm": ypm,
            }
        )

    # Locate exact bare-metal finite-tick zero-crossings via brentq wherever a sign change occurs
    tick_roots: dict[str, dict[str, object]] = {}
    for sector, arr in (("yuk", tick_yuk), ("qed", tick_qed)):
        found = False
        om_star = -1.0
        res_star = 0.0
        for oi in range(len(omega_t_grid) - 1):
            if arr[oi] * arr[oi + 1] <= 0.0:
                lo, hi = float(omega_t_grid[oi]), float(omega_t_grid[oi + 1])
                om_star = float(
                    brentq(
                        lambda x, sec=sector: _eval_eucl_cached_dc2(
                            tick_cache, sec, x, m_ref, V_tot, dq, dw, n_gl=64
                        ),
                        lo,
                        hi,
                        xtol=1e-8,
                    )
                )
                res_star = _eval_eucl_cached_dc2(tick_cache, sector, om_star, m_ref, V_tot, dq, dw, n_gl=64)
                found = True
                break
        tick_roots[sector] = {"root_found": found, "omega_star": om_star, "residual": res_star}

    # Drop large cached matrices immediately after root-finding
    tick_cache.clear()

    biref_110 = abs(geom_dc2["q110_E1m10"] - geom_dc2["q110_E001"])
    mean_abs_6g = float(np.mean([abs(geom_dc2[lbl]) for lbl in geom_labels]))
    gvals = [geom_dc2[lbl] for lbl in geom_labels]
    spread_6g = float(max(gvals) - min(gvals))
    cv_6g_pct = 100.0 * float(np.std(gvals)) / max(mean_abs_6g, 1e-18)
    biref_110_m120 = abs(geom_dc2_m120["q110_E1m10"] - geom_dc2_m120["q110_E001"])

    return {
        "name": cx.name,
        "L_box": cx.L_box,
        "L_eff": 3.0 * cx.L_box,
        "N_tot": cx.N_tot,
        "m_ref": float(m_ref),
        "ward_1x1x1": ward_1x1x1,
        "ward_3x3x3": ward_3x3x3,
        "ward_decay_ratio": abs(ward_1x1x1) / max(abs(ward_3x3x3), 1e-30),
        "geom_dc2": geom_dc2,
        "geom_dc2_m120": geom_dc2_m120,
        "biref_110": biref_110,
        "biref_110_pct": 100.0 * biref_110 / max(mean_abs_6g, 1e-18),
        "biref_110_m120": biref_110_m120,
        "biref_110_m120_pct": 100.0 * biref_110_m120 / max(abs(geom_dc2_m120["q001_E100"]), 1e-18),
        "spread_6g": spread_6g,
        "cv_6g_pct": cv_6g_pct,
        "mass_yuk": mass_yuk,
        "mass_qed": mass_qed,
        "kappa_tr_m030": 0.5 * E2_QED * abs(mass_qed[0.30]),
        "kappa_tr_m060": 0.5 * E2_QED * abs(mass_qed[0.60]),
        "kappa_tr_m120": 0.5 * E2_QED * abs(mass_qed[1.20]),
        "omega_t_grid": [float(x) for x in omega_t_grid],
        "tick_yuk": tick_yuk,
        "tick_qed": tick_qed,
        "tick_roots": tick_roots,
        "runtime_s": float(time.perf_counter() - t0),
    }


def run_kb0_large_audit(
    cx: PeriodicBlochWhitneyAKN | PeriodicBlochCubic,
    m_ref: float = 0.60,
    dq: float = 1e-3,
    dw: float = 1e-3,
) -> dict[str, object]:
    """Run ``k_b = 0`` 3-geometry audit on large complexes (``AKN 3/2`` / ``Cubic 8^3``)."""
    t0 = time.perf_counter()
    geoms = get_six_qed_geometries()[:3]  # q001_E100, q110_E001, q110_E1m10
    q001 = geoms[0][1]
    q110 = geoms[1][1]

    B0, dB = cx.build_B_and_grad(np.zeros(3, dtype=np.float64), with_grad=True)
    assert dB is not None
    U0, s0, V0e = deflated_chiral_svd(B0)

    Bp1, _ = cx.build_B_and_grad(+0.5 * dq * q001, with_grad=False)
    Bm1, _ = cx.build_B_and_grad(-0.5 * dq * q001, with_grad=False)
    Up1, sp1, Vp1 = deflated_chiral_svd(Bp1)
    Um1, sm1, Vm1 = deflated_chiral_svd(Bm1)

    Bp2, _ = cx.build_B_and_grad(+0.5 * dq * q110, with_grad=False)
    Bm2, _ = cx.build_B_and_grad(-0.5 * dq * q110, with_grad=False)
    Up2, sp2, Vp2 = deflated_chiral_svd(Bp2)
    Um2, sm2, Vm2 = deflated_chiral_svd(Bm2)

    dB_1m10 = (dB[0] - dB[1]) / math.sqrt(2.0)
    geom_dc2: dict[str, float] = {}
    for lbl, pair, dB_e in (
        ("q001_E100", (Um1, sm1, Vm1, Up1, sp1, Vp1), dB[0]),
        ("q110_E001", (Um2, sm2, Vm2, Up2, sp2, Vp2), dB[2]),
        ("q110_E1m10", (Um2, sm2, Vm2, Up2, sp2, Vp2), dB_1m10),
    ):
        Um, sm, Vme, Up, sp, Vpe = pair
        geom_dc2[lbl] = _eval_cont_dc2_qed(U0, s0, V0e, Um, sm, Vme, Up, sp, Vpe, dB_e, m_ref, cx.V_tot, dq, dw)

    biref_110 = abs(geom_dc2["q110_E1m10"] - geom_dc2["q110_E001"])
    return {
        "name": cx.name,
        "L_box": cx.L_box,
        "N_tot": cx.N_tot,
        "m_ref": float(m_ref),
        "geom_dc2": geom_dc2,
        "biref_110": biref_110,
        "biref_110_pct": 100.0 * biref_110 / max(abs(geom_dc2["q001_E100"]), 1e-18),
        "runtime_s": float(time.perf_counter() - t0),
    }
