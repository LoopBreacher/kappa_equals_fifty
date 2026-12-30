r"""Quenched spatial cell-bandwidth disorder 1-loop QED engine on Periodic ``AKN 2/1``.

Standalone extraction of ``Exp B4`` (distinct from temporal jitter ``D1B``), measuring
tree-level frosted-glass slowdown ``c_tree_F2`` and 6-geometry Bloch-twisted 1-loop QED
shifts under zero-mean log-normal spatial cell-bandwidth disorder ``u_c``. Imports
``engines.preferred_frame_loop_akn`` read-only. Strictly zero FFT imports or calls.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import eigh

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.preferred_frame_loop_akn import (  # noqa: E402
    E2_QED,
    PeriodicBlochWhitneyAKN,
    _element_whitney_mats,
    _unique_mp3_twists,
    get_six_qed_geometries,
)


class DynamicBandwidthAKN21Builder:
    """Builds zero-mean quenched cell-bandwidth-modulated Bloch Hamiltonians on ``AKN 2/1``."""

    def __init__(self, m_ref: float = 0.60, dq: float = 1e-3, h_j: float = 1e-5) -> None:
        self.cx = PeriodicBlochWhitneyAKN(1, 2)
        self.m_ref = float(m_ref)
        self.dq = float(dq)
        self.h_j = float(h_j)
        cx = self.cx

        loc_m1: dict[tuple[int, int, int], np.ndarray] = {}
        loc_m2: dict[tuple[int, int, int], np.ndarray] = {}
        loc_xe: dict[tuple[int, int, int], np.ndarray] = {}
        loc_xf: dict[tuple[int, int, int], np.ndarray] = {}
        for abc in itertools.combinations(range(6), 3):
            E = np.column_stack([cx.b_par[:, abc[0]], cx.b_par[:, abc[1]], cx.b_par[:, abc[2]]])
            _, m1_l, m2_l, xe_l, xf_l = _element_whitney_mats(E)
            loc_m1[abc] = m1_l
            loc_m2[abc] = m2_l
            loc_xe[abc] = xe_l
            loc_xf[abc] = xf_l

        self.vols = 1.0 / (cx._s3_ph ** 2)
        e0, e1, e2, e3 = cx.cell_en[:, 0], cx.cell_en[:, 1], cx.cell_en[:, 2], cx.cell_en[:, 3]
        self.cell_vn = np.ascontiguousarray(
            np.column_stack(
                [
                    cx.edges_u[e0],
                    cx.edges_u[e2],
                    cx.edges_u[e1],
                    cx.edges_u[e3],
                    cx.edges_v[e0],
                    cx.edges_v[e2],
                    cx.edges_v[e1],
                    cx.edges_v[e3],
                ]
            ),
            dtype=np.int32,
        )
        s0_chk = np.bincount(self.cell_vn.ravel(), weights=np.repeat(0.125 * self.vols, 8), minlength=cx.N0)
        assert float(np.max(np.abs(1.0 / np.sqrt(s0_chk) - cx._s0_mh))) < 1e-14

        f1_idx: list[np.ndarray] = []
        f1_dx: list[np.ndarray] = []
        f1_val: list[np.ndarray] = []
        f1_cid: list[np.ndarray] = []
        f2_idx: list[np.ndarray] = []
        f2_dx: list[np.ndarray] = []
        f2_val: list[np.ndarray] = []
        f2_cid: list[np.ndarray] = []
        for cid in range(cx.N3):
            abc = (int(cx.cell_abc[cid, 0]), int(cx.cell_abc[cid, 1]), int(cx.cell_abc[cid, 2]))
            en = cx.cell_en[cid]
            xe = loc_xe[abc]
            m1_l = loc_m1[abc]
            dx_e = xe[:, None, :] - xe[None, :, :]
            ii, jj = np.nonzero(np.abs(m1_l) > 1e-15)
            f1_idx.append(en[ii].astype(np.int64) * cx.N1 + en[jj].astype(np.int64))
            f1_dx.append(dx_e[ii, jj])
            f1_val.append(m1_l[ii, jj])
            f1_cid.append(np.full(len(ii), cid, dtype=np.int32))

            fn = cx.cell_fn[cid]
            xf = loc_xf[abc]
            m2_l = loc_m2[abc]
            dx_f = xf[:, None, :] - xf[None, :, :]
            ii2, jj2 = np.nonzero(np.abs(m2_l) > 1e-15)
            f2_idx.append(fn[ii2].astype(np.int64) * cx.N2 + fn[jj2].astype(np.int64))
            f2_dx.append(dx_f[ii2, jj2])
            f2_val.append(m2_l[ii2, jj2])
            f2_cid.append(np.full(len(ii2), cid, dtype=np.int32))

        self.f1_idx = np.ascontiguousarray(np.concatenate(f1_idx), dtype=np.int64)
        self.f1_dx = np.ascontiguousarray(np.vstack(f1_dx), dtype=np.float64)
        self.f1_val = np.ascontiguousarray(np.concatenate(f1_val), dtype=np.float64)
        self.f1_cid = np.ascontiguousarray(np.concatenate(f1_cid), dtype=np.int32)
        self.f2_idx = np.ascontiguousarray(np.concatenate(f2_idx), dtype=np.int64)
        self.f2_dx = np.ascontiguousarray(np.vstack(f2_dx), dtype=np.float64)
        self.f2_val = np.ascontiguousarray(np.concatenate(f2_val), dtype=np.float64)
        self.f2_cid = np.ascontiguousarray(np.concatenate(f2_cid), dtype=np.int32)

        self.geoms = get_six_qed_geometries()
        self.q_unique = [self.geoms[0][1], self.geoms[1][1], self.geoms[3][1], self.geoms[4][1]]
        self.geom_q_idx = [0, 1, 1, 2, 3, 3]
        self.twists = _unique_mp3_twists()

        self._cache_0 = self._make_q_entry(np.zeros(3, dtype=np.float64))
        self._cache_Gx = self._make_q_entry(np.array([2.0 * math.pi / cx.L_box, 0.0, 0.0], dtype=np.float64))
        self._cache_tree = [self._make_q_entry(0.05 * np.eye(3, dtype=np.float64)[mu]) for mu in range(3)]
        self._cache_twists: list[dict[str, object]] = []
        eye3 = np.eye(3, dtype=np.float64)
        for t, wt in self.twists:
            kb = (2.0 * math.pi / (3.0 * cx.L_box)) * np.array(t, dtype=np.float64)
            e0_entry = self._make_q_entry(kb)
            ej_p = [self._make_q_entry(kb + self.h_j * eye3[mu]) for mu in range(3)]
            ej_m = [self._make_q_entry(kb - self.h_j * eye3[mu]) for mu in range(3)]
            eq_p = [self._make_q_entry(kb + 0.5 * self.dq * qh) for qh in self.q_unique]
            eq_m = [self._make_q_entry(kb - 0.5 * self.dq * qh) for qh in self.q_unique]
            self._cache_twists.append(
                {"wt": wt, "e0": e0_entry, "ej_p": ej_p, "ej_m": ej_m, "eq_p": eq_p, "eq_m": eq_m}
            )

    def _make_q_entry(self, q_vec: np.ndarray) -> dict[str, np.ndarray]:
        cx = self.cx
        qv = np.asarray(q_vec, dtype=np.float64)
        qa = qv @ cx.b_par
        d0, d1, d2 = cx._build_coboundaries(np.exp(+0.5j * qa), np.exp(-0.5j * qa))
        ph1 = self.f1_dx @ qv
        ph2 = self.f2_dx @ qv
        c1, s1 = np.cos(ph1), np.sin(ph1)
        c2, s2 = np.cos(ph2), np.sin(ph2)
        M1 = (
            np.bincount(self.f1_idx, weights=self.f1_val * c1, minlength=cx.N1 * cx.N1)
            + 1j * np.bincount(self.f1_idx, weights=self.f1_val * s1, minlength=cx.N1 * cx.N1)
        ).reshape(cx.N1, cx.N1)
        M1 = 0.5 * (M1 + M1.conj().T)
        w1, v1 = eigh(M1, check_finite=False)
        M1m = (v1 / np.sqrt(w1)) @ v1.conj().T

        M2 = (
            np.bincount(self.f2_idx, weights=self.f2_val * c2, minlength=cx.N2 * cx.N2)
            + 1j * np.bincount(self.f2_idx, weights=self.f2_val * s2, minlength=cx.N2 * cx.N2)
        ).reshape(cx.N2, cx.N2)
        M2 = 0.5 * (M2 + M2.conj().T)
        w2, v2 = eigh(M2, check_finite=False)
        M2m = (v2 / np.sqrt(w2)) @ v2.conj().T
        return {
            "d0": d0, "d1": d1, "d2": d2,
            "M1m": M1m, "M2m": M2m,
            "c1": self.f1_val * c1, "s1": self.f1_val * s1,
            "c2": self.f2_val * c2, "s2": self.f2_val * s2,
        }

    def sample_zero_mean_bandwidth(self, sigma_u: float, seed: int) -> np.ndarray:
        if sigma_u == 0.0:
            return np.ones(self.cx.N3, dtype=np.float64)
        xi = np.random.default_rng(seed).standard_normal(self.cx.N3)
        xi -= float(np.sum(self.vols * xi) / np.sum(self.vols))
        u_c = np.exp(float(sigma_u) * xi)
        assert abs(float(np.sum(self.vols * np.log(u_c)))) < 1e-13
        return u_c

    def build_H_u_from_cache(
        self,
        entry: dict[str, np.ndarray],
        u_c: np.ndarray,
        m_val: float,
    ) -> tuple[np.ndarray, float]:
        cx = self.cx
        N0, N1, N2, N3 = cx.N0, cx.N1, cx.N2, cx.N3
        ne = N0 + N2
        no = N1 + N3
        uc1 = u_c[self.f1_cid]
        uc2 = u_c[self.f2_cid]

        M1u = (
            np.bincount(self.f1_idx, weights=entry["c1"] * uc1, minlength=N1 * N1)
            + 1j * np.bincount(self.f1_idx, weights=entry["s1"] * uc1, minlength=N1 * N1)
        ).reshape(N1, N1)
        M1u = 0.5 * (M1u + M1u.conj().T)
        M2u = (
            np.bincount(self.f2_idx, weights=entry["c2"] * uc2, minlength=N2 * N2)
            + 1j * np.bincount(self.f2_idx, weights=entry["s2"] * uc2, minlength=N2 * N2)
        ).reshape(N2, N2)
        M2u = 0.5 * (M2u + M2u.conj().T)

        M1m = entry["M1m"]
        M2m = entry["M2m"]
        s0_u = np.bincount(self.cell_vn.ravel(), weights=np.repeat(0.125 * self.vols * u_c, 8), minlength=N0)
        s0_mh = cx._s0_mh
        s3_ph = cx._s3_ph

        H = np.zeros((ne + no, ne + no), dtype=np.complex128)
        H[:N0, :N0] = np.diag(m_val * s0_u * (s0_mh ** 2))
        H[N0:ne, N0:ne] = m_val * (M2m @ M2u @ M2m)
        H[ne : ne + N1, ne : ne + N1] = -m_val * (M1m @ M1u @ M1m)
        H[ne + N1 :, ne + N1 :] = np.diag(-m_val * u_c)

        Bu = np.zeros((no, ne), dtype=np.complex128)
        Bu[:N1, :N0] = (M1m @ M1u @ entry["d0"]) * s0_mh[None, :]
        Bu[:N1, N0:] = -(M1m @ entry["d1"].conj().T @ M2u @ M2m)
        Bu[N1:, N0:] = ((u_c * s3_ph)[:, None] * entry["d2"]) @ M2m
        H[ne:, :ne] = +1j * Bu
        H[:ne, ne:] = -1j * Bu.conj().T

        raw_herm = float(np.max(np.abs(H - H.conj().T)) / max(float(np.max(np.abs(H))), 1e-30))
        H = 0.5 * (H + H.conj().T)
        return H, raw_herm

    def eval_realization_6geoms(
        self,
        u_c: np.ndarray,
        m_val: float | None = None,
    ) -> dict[str, object]:
        """Evaluate exact 6-geometry 1-loop QED shift via 1 ``eigh``/twist + 2nd-order SW/Sylvester."""
        mv = self.m_ref if m_val is None else float(m_val)
        cx = self.cx
        dq = self.dq
        h_j = self.h_j
        V_tot = cx.V_tot

        H_0, h_err0 = self.build_H_u_from_cache(self._cache_0, u_c, mv)
        H_Gx, h_errG = self.build_H_u_from_cache(self._cache_Gx, u_c, mv)
        e0_g = eigh(H_0, eigvals_only=True, check_finite=False)
        eG_g = eigh(H_Gx, eigvals_only=True, check_finite=False)
        bloch_err = float(np.max(np.abs(eG_g - e0_g)))
        max_herm = max(h_err0, h_errG)
        e_min_0 = float(np.min(np.abs(e0_g)))

        c2_tree_dirs: list[float] = []
        for tr_ent in self._cache_tree:
            Ht, ht_err = self.build_H_u_from_cache(tr_ent, u_c, mv)
            max_herm = max(max_herm, ht_err)
            et = eigh(Ht, eigvals_only=True, check_finite=False)
            c2_tree_dirs.append((float(np.min(np.abs(et))) ** 2 - e_min_0 ** 2) / (0.05 * 0.05))
        c_tree_F2 = float(np.mean(c2_tree_dirs))

        geom_labels = [g[0] for g in self.geoms]
        geom_dc2 = {lbl: 0.0 for lbl in geom_labels}
        min_gap_E = e_min_0

        for tw in self._cache_twists:
            wt = float(tw["wt"])
            w_fac = wt / 27.0
            H0, h0_e = self.build_H_u_from_cache(tw["e0"], u_c, mv)  # type: ignore[arg-type]
            max_herm = max(max_herm, h0_e)
            E0, V0 = eigh(H0, check_finite=False)
            neg = E0 < 0.0
            pos = E0 > 0.0
            if int(np.sum(neg)) != int(np.sum(pos)):
                raise RuntimeError("Dirac gap closed or asymmetric under disorder.")
            En0 = E0[neg]
            Ep0 = E0[pos]
            min_gap_E = min(min_gap_E, float(np.min(np.abs(E0))))
            Vn0 = V0[:, neg]
            Vp0 = V0[:, pos]
            inv_S0 = 1.0 / (Ep0[None, :] - En0[:, None])
            inv_d = -inv_S0

            J_nn_ax: list[np.ndarray] = []
            J_np_ax: list[np.ndarray] = []
            J_pp_ax: list[np.ndarray] = []
            ej_p = tw["ej_p"]
            ej_m = tw["ej_m"]
            for mu in range(3):
                Hp_j, hp_e = self.build_H_u_from_cache(ej_p[mu], u_c, mv)  # type: ignore[index]
                Hm_j, hm_e = self.build_H_u_from_cache(ej_m[mu], u_c, mv)  # type: ignore[index]
                max_herm = max(max_herm, hp_e, hm_e)
                Jf = (Hp_j - Hm_j) / (2.0 * h_j)
                J_nn_ax.append(Vn0.conj().T @ (Jf @ Vn0))
                J_np_ax.append(Vn0.conj().T @ (Jf @ Vp0))
                J_pp_ax.append(Vp0.conj().T @ (Jf @ Vp0))

            sw_pairs: list[tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]] = []
            eq_p = tw["eq_p"]
            eq_m = tw["eq_m"]
            for qi in range(len(self.q_unique)):
                Hp_q, hp_q = self.build_H_u_from_cache(eq_p[qi], u_c, mv)  # type: ignore[index]
                Hm_q, hm_q = self.build_H_u_from_cache(eq_m[qi], u_c, mv)  # type: ignore[index]
                max_herm = max(max_herm, hp_q, hm_q)

                def _sw(dH: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                    W_nn = Vn0.conj().T @ (dH @ Vn0)
                    W_np = Vn0.conj().T @ (dH @ Vp0)
                    W_pp = Vp0.conj().T @ (dH @ Vp0)
                    S1 = W_np * inv_d
                    S2 = (S1 @ W_pp - W_nn @ S1) * inv_d
                    St = S1 + S2
                    Dn = W_nn + 0.5 * (S1 @ W_np.conj().T + W_np @ S1.conj().T)
                    Dp = W_pp - 0.5 * (S1.conj().T @ W_np + W_np.conj().T @ S1)
                    return 0.5 * (Dn + Dn.conj().T), 0.5 * (Dp + Dp.conj().T), S1, St

                sw_pairs.append((_sw(Hm_q - H0), _sw(Hp_q - H0)))

            for gi, (lbl, _, eh) in enumerate(self.geoms):
                J_nn = eh[0] * J_nn_ax[0] + eh[1] * J_nn_ax[1] + eh[2] * J_nn_ax[2]
                J_np = eh[0] * J_np_ax[0] + eh[1] * J_np_ax[1] + eh[2] * J_np_ax[2]
                J_pp = eh[0] * J_pp_ax[0] + eh[1] * J_pp_ax[1] + eh[2] * J_pp_ax[2]

                J_np_sq = np.real(J_np.conj() * J_np)
                p0 = -float(np.sum(J_np_sq * inv_S0)) / V_tot
                time_term = -float(np.sum(J_np_sq * (inv_S0 ** 3))) / V_tot

                (Dn_a, Dp_a, S1_a, St_a), (Dn_b, Dp_b, S1_b, St_b) = sw_pairs[self.geom_q_idx[gi]]
                S1a_H = S1_a.conj().T
                S1b_H = S1_b.conj().T
                Jnp_H = J_np.conj().T
                Q_np = (
                    J_np - J_nn @ St_b + St_a @ J_pp
                    - 0.5 * (S1_a @ (S1a_H @ J_np))
                    - 0.5 * (J_np @ (S1b_H @ S1_b))
                    - St_a @ (Jnp_H @ St_b)
                )
                Q_pn_H = (
                    J_np - J_nn @ St_a + St_b @ J_pp
                    - 0.5 * (S1_b @ (S1b_H @ J_np))
                    - 0.5 * (J_np @ (S1a_H @ S1_a))
                    - St_b @ (Jnp_H @ St_a)
                )
                Y0 = Q_np * inv_S0
                Y1 = (Dn_a @ Y0 - Y0 @ Dp_b) * inv_S0
                Y2 = (Dn_a @ Y1 - Y1 @ Dp_b) * inv_S0
                Z0 = Q_pn_H * inv_S0
                Z1 = (Dn_b @ Z0 - Z0 @ Dp_a) * inv_S0
                Z2 = (Dn_b @ Z1 - Z1 @ Dp_a) * inv_S0
                t1 = float(np.real(np.sum(np.conj(Q_np) * (Y0 + Y1 + Y2))))
                t2 = float(np.real(np.sum(np.conj(Q_pn_H) * (Z0 + Z1 + Z2))))
                pqp = -(t1 + t2) / (2.0 * V_tot)
                geom_dc2[lbl] += w_fac * ((pqp - p0) / (dq * dq) + time_term)

        dc2_iso = float(np.mean([geom_dc2[lbl] for lbl in geom_labels]))
        biref_110 = abs(geom_dc2["q110_E1m10"] - geom_dc2["q110_E001"])
        kappa_tr = 0.5 * E2_QED * abs(dc2_iso)
        kappa_tr_q001 = 0.5 * E2_QED * abs(geom_dc2["q001_E100"])
        v_sum = float(np.sum(self.vols))
        return {
            "geom_dc2": geom_dc2,
            "dc2_iso": dc2_iso,
            "kappa_tr": kappa_tr,
            "kappa_tr_q001": kappa_tr_q001,
            "biref_110": biref_110,
            "c_tree_F2": c_tree_F2,
            "u_mean_V": float(np.sum(self.vols * u_c) / v_sum),
            "u_harm_V": float(v_sum / np.sum(self.vols / u_c)),
            "herm_err": max_herm,
            "bloch_err": bloch_err,
            "min_gap_E": min_gap_E,
        }


QuenchedBandwidthAKN21Builder = DynamicBandwidthAKN21Builder

_WORKER_BUILDER: DynamicBandwidthAKN21Builder | None = None


def _b4_worker_init(m_ref: float, dq: float, h_j: float) -> None:
    global _WORKER_BUILDER
    _WORKER_BUILDER = DynamicBandwidthAKN21Builder(m_ref=m_ref, dq=dq, h_j=h_j)


def _b4_worker_realization(task: tuple[float, int]) -> dict[str, object]:
    sigma_u, seed = task
    assert _WORKER_BUILDER is not None
    t0 = time.perf_counter()
    u_c = _WORKER_BUILDER.sample_zero_mean_bandwidth(sigma_u, seed)
    res = _WORKER_BUILDER.eval_realization_6geoms(u_c)
    res["sigma_u"] = float(sigma_u)
    res["seed"] = int(seed)
    res["runtime_s"] = float(time.perf_counter() - t0)
    return res


def build_bandwidth_modulated_akn21(
    m_ref: float = 0.60, dq: float = 1e-3, h_j: float = 1e-5
) -> DynamicBandwidthAKN21Builder:
    """Factory helper returning a cached ``DynamicBandwidthAKN21Builder``."""
    return DynamicBandwidthAKN21Builder(m_ref=m_ref, dq=dq, h_j=h_j)


__all__ = [
    "DynamicBandwidthAKN21Builder",
    "E2_QED",
    "QuenchedBandwidthAKN21Builder",
    "_b4_worker_init",
    "_b4_worker_realization",
    "build_bandwidth_modulated_akn21",
]
