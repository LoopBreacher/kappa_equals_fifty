r"""Hybrid-Whitney Engine: 6D Phason Parity Dial on Full-KD C_20 & Finite-Size Bridge (Exp PD1-PD4).

Strict isolation & scope notes:
- Does NOT modify any tracked repository file or any existing Pillar 1-7 repository files.
- Reuses ``_build_projection_matrices`` (``core.quasicrystal_6d3d``),
  ``AKNHybridComplexWrapper``, ``MatchedCubicWhitneyBall``, ``smooth_multicore_mass``,
  ``solve_0form_schrodinger``, ``solve_kd_multi`` (``icosahedral_shells_engine``), and
  ``DodecahedralOpticsEndohedralEngine``, ``compute_dipole_quadrupole_matrices``,
  ``compute_inversion_parities`` (``dodecahedral_optics_endohedral_engine``) read-only.
- Zero FFT libraries or FFT routines anywhere (AST-audited by the benchmark runner).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from collections import deque
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import LinearOperator, gmres, splu
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.quasicrystal_6d3d import _build_projection_matrices  # noqa: E402
from engines.dodecahedral_optics_endohedral_engine import (  # noqa: E402
    C20_R_KD,
    C20_SHELLS,
    DodecahedralOpticsEndohedralEngine,
    compute_dipole_quadrupole_matrices,
    compute_inversion_parities,
)
from engines.icosahedral_shells_engine import (  # noqa: E402
    smooth_multicore_mass,
    solve_0form_schrodinger,
    solve_kd_multi,
)

SH13: list[list[int]] = [[0], [1, 2, 3], [4, 5, 6, 7, 8], [9, 10, 11, 12]]
KD_SHIFTS_4: list[float] = [1.13, 1.22, 1.34, 1.43]
KD_KS_4: list[int] = [8, 16, 28, 38]


def reconstruct_open_ball_perp(cx: Any) -> dict[str, Any]:
    """Reconstruct exact 6D perpendicular coordinates on an open pruned AKN ball via BFS."""
    b_par, b_perp, *_ = _build_projection_matrices()
    d0c = cx.d0.tocoo()
    tail = np.empty(cx.N1, dtype=np.int32)
    head = np.empty(cx.N1, dtype=np.int32)
    tail[d0c.row[d0c.data < 0.0]] = d0c.col[d0c.data < 0.0]
    head[d0c.row[d0c.data > 0.0]] = d0c.col[d0c.data > 0.0]

    # Map every physical edge vector to its exact signed Z^6 basis axis
    dirs_par = np.hstack([b_par, -b_par])  # (3, 12)
    dirs_perp = np.hstack([b_perp, -b_perp])  # (3, 12)
    dots = cx.edge_vec @ dirs_par
    best_idx = np.argmax(dots, axis=1)
    max_edge_err = float(np.max(np.linalg.norm(cx.edge_vec - dirs_par[:, best_idx].T, axis=1)))
    assert max_edge_err < 1e-13, f"Open-ball edge basis match failed: {max_edge_err:.3e}"
    edge_dperp = dirs_perp[:, best_idx].T  # (N1, 3)

    adj: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(cx.N0)]
    for e in range(cx.N1):
        u = int(tail[e])
        v = int(head[e])
        dv = edge_dperp[e]
        adj[u].append((v, dv))
        adj[v].append((u, -dv))

    rn = np.linalg.norm(cx.pos0, axis=1)
    origin_v = int(np.argmin(rn))
    origin_norm = float(rn[origin_v])
    assert origin_norm < 1e-12, f"Open ball missing origin vertex: min|r|={origin_norm:.3e}"

    perp_v = np.full((cx.N0, 3), np.nan, dtype=np.float64)
    perp_v[origin_v] = 0.0
    dq: deque[int] = deque([origin_v])
    while dq:
        u = dq.popleft()
        for v, dv in adj[u]:
            if np.isnan(perp_v[v, 0]):
                perp_v[v] = perp_v[u] + dv
                dq.append(v)

    n_visited = int(np.sum(~np.isnan(perp_v[:, 0])))
    assert n_visited == cx.N0, f"BFS visited {n_visited}/{cx.N0} vertices"
    loop_err = float(np.max(np.linalg.norm((perp_v[head] - perp_v[tail]) - edge_dperp, axis=1)))
    assert loop_err < 1e-14, f"Open-ball perp BFS loop error: {loop_err:.3e}"

    # Reconstruct 8 vertex indices per cell directly from cx.cell_en
    cell_verts = np.array(
        [
            sorted(set(tail[cx.cell_en[c]].tolist() + head[cx.cell_en[c]].tolist()))
            for c in range(cx.N3)
        ],
        dtype=np.int32,
    )
    assert cell_verts.shape == (cx.N3, 8)
    ctr_rec = np.mean(cx.pos0[cell_verts], axis=1)
    ctr_err = float(np.max(np.linalg.norm(ctr_rec - cx.cell_ctr, axis=1)))
    assert ctr_err < 1e-13, f"Cell centroid reconstruction error: {ctr_err:.3e}"
    perp_c = np.mean(perp_v[cell_verts], axis=1)

    # Verify inversion oddness of perpendicular coordinates on paired vertices & cells
    tv = cKDTree(cx.pos0)
    dv_inv, iv_inv = tv.query(-cx.pos0)
    inv_v_ok = dv_inv < 1e-6
    v_odd_err = float(np.max(np.linalg.norm(perp_v[inv_v_ok] + perp_v[iv_inv[inv_v_ok]], axis=1)))
    assert v_odd_err < 1e-14, f"perp_v inversion oddness error: {v_odd_err:.3e}"

    tc = cKDTree(cx.cell_ctr)
    dc_inv, ic_inv = tc.query(-cx.cell_ctr)
    inv_c_ok = dc_inv < 1e-6
    c_odd_err = float(np.max(np.linalg.norm(perp_c[inv_c_ok] + perp_c[ic_inv[inv_c_ok]], axis=1)))
    assert c_odd_err < 1e-14, f"perp_c inversion oddness error: {c_odd_err:.3e}"

    return {
        "perp_v": np.ascontiguousarray(perp_v, dtype=np.float64),
        "perp_c": np.ascontiguousarray(perp_c, dtype=np.float64),
        "cell_verts": cell_verts,
        "origin_norm": origin_norm,
        "max_edge_err": max_edge_err,
        "n_visited": n_visited,
        "loop_err": loop_err,
        "ctr_err": ctr_err,
        "inv_v_ok": inv_v_ok,
        "inv_v_idx": iv_inv,
        "n_inv_v": int(np.sum(inv_v_ok)),
        "v_odd_err": v_odd_err,
        "inv_c_ok": inv_c_ok,
        "inv_c_idx": ic_inv,
        "n_inv_c": int(np.sum(inv_c_ok)),
        "c_odd_err": c_odd_err,
    }


def build_phason_dial_field(
    perp_pts: np.ndarray,
    b0_hat: np.ndarray,
    phi_deg: float,
) -> np.ndarray:
    """Build parity-exact 6D perpendicular-space phason dial field ``delta_ph(phi)``.

    Zero-means only the even ``cos(theta)`` component so that ``phi = 0 deg`` is strictly
    even with zero global mean, ``phi = 90 deg`` is strictly odd on every inversion-paired
    vertex/cell (without global-mean contamination on unpaired outer shells), and
    ``MatchedCubicWhitneyBall`` (``perp_pts === 0``) evaluates identically to zero.
    """
    pts = np.asarray(perp_pts, dtype=np.float64)
    if len(pts) == 0 or float(np.max(np.abs(pts))) < 1e-14:
        return np.zeros(len(pts), dtype=np.float64)
    bh = np.asarray(b0_hat, dtype=np.float64)
    bh = bh / float(np.linalg.norm(bh))
    u = pts @ bh
    u_max = float(np.max(np.abs(u)))
    if u_max < 1e-14:
        return np.zeros(len(pts), dtype=np.float64)
    k_perp = math.pi / u_max
    theta = k_perp * u
    c_part = np.cos(theta) - float(np.mean(np.cos(theta)))
    s_part = np.sin(theta)
    phi = math.radians(float(phi_deg))
    return math.cos(phi) * c_part + math.sin(phi) * s_part


def _greedy_track_13_shells(
    ev: np.ndarray,
    vc: np.ndarray,
    mv_ref13: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, list[float]]:
    """Assign 13 unused eigenvectors to ``SH13`` by maximizing subspace overlap."""
    n_cand = vc.shape[1]
    assert n_cand >= 13, f"Need >= 13 candidate modes for SH13 tracking, got {n_cand}"
    proj_all = mv_ref13.T @ vc  # (13, n_cand)
    used: set[int] = set()
    assigned_idx: list[int] = []
    shell_ov_means: list[float] = []

    for sh in SH13:
        sub_ov = np.sum(proj_all[sh, :] ** 2, axis=0)
        order = np.argsort(-sub_ov)
        picked: list[int] = []
        for idx in order:
            ii = int(idx)
            if ii not in used:
                used.add(ii)
                picked.append(ii)
                if len(picked) == len(sh):
                    break
        assert len(picked) == len(sh), f"Failed to fill shell {sh}"
        shell_ov_means.append(float(np.mean(sub_ov[picked])))
        picked.sort(key=lambda ii: float(ev[ii]))
        assigned_idx.extend(picked)

    idx_arr = np.asarray(assigned_idx, dtype=np.int32)
    return ev[idx_arr], vc[:, idx_arr], float(np.min(shell_ov_means)), shell_ov_means


class PhasonC20BridgeEngine:
    r"""Unified engine for 6D phason parity dialing and live gated optics on ``C_20``."""

    def __init__(self, n_poles: int = 18) -> None:
        t0 = time.perf_counter()
        self.base: DodecahedralOpticsEndohedralEngine = DodecahedralOpticsEndohedralEngine(
            r_sp=4.3, sigma_max=4.5, n_poles=int(n_poles)
        )
        self.b_par, self.b_perp, *_ = _build_projection_matrices()
        self.b0_hat: np.ndarray = self.b_perp[:, 0] / float(np.linalg.norm(self.b_perp[:, 0]))

        self.perp_ak54: dict[str, Any] = reconstruct_open_ball_perp(self.base.ak54.cx)
        self.perp_ak60: dict[str, Any] = reconstruct_open_ball_perp(self.base.ak60.cx)
        self.perp_cu54_zero: np.ndarray = np.zeros((self.base.cu54.N3, 3), dtype=np.float64)
        self.perp_cu60_zero: np.ndarray = np.zeros((self.base.cu60.N0, 3), dtype=np.float64)

        # Baseline Full-KD C_20 references for overlap tracking
        ev_ak0, vc_ak0, _, par_ak0, d_ak0, q_ak0, dops_ak0 = self.base.solve_c20_kd_and_dipoles("AKN")
        self.ev0_ak20 = ev_ak0
        self.vc0_ak20 = vc_ak0
        self.par0_ak20 = par_ak0
        self.d0_ak6 = d_ak0
        self.q0_ak6 = q_ak0
        self.dops0_ak = dops_ak0
        self.mv0_ak13: np.ndarray = self.base.ak54.M_flat @ vc_ak0[:, :13]

        ev_cu0, vc_cu0, _, _, _, _, _ = self.base.solve_c20_kd_and_dipoles("CUB")
        self.ev0_cu20 = ev_cu0
        self.vc0_cu20 = vc_cu0
        self.mv0_cu13: np.ndarray = self.base.cu54.M_flat @ vc_cu0[:, :13]

        # Cached unit-mass delta fields on AKN
        self._dph_c54_cache: dict[float, np.ndarray] = {}
        self._dph_v60_cache: dict[float, np.ndarray] = {}
        self.build_s: float = float(time.perf_counter() - t0)

    def delta_ph_c54(self, phi_deg: float) -> np.ndarray:
        """Return cached unit-amplitude phason dial field on ``AKN R=5.4`` cell centers."""
        key = round(float(phi_deg), 8)
        if key not in self._dph_c54_cache:
            self._dph_c54_cache[key] = build_phason_dial_field(
                self.perp_ak54["perp_c"], self.b0_hat, key
            )
        return self._dph_c54_cache[key]

    def delta_ph_v60(self, phi_deg: float) -> np.ndarray:
        """Return cached unit-amplitude phason dial field on ``AKN R=6.0`` vertices."""
        key = round(float(phi_deg), 8)
        if key not in self._dph_v60_cache:
            self._dph_v60_cache[key] = build_phason_dial_field(
                self.perp_ak60["perp_v"], self.b0_hat, key
            )
        return self._dph_v60_cache[key]

    def build_kd_mass_phason(self, lam_ph: float, phi_deg: float) -> np.ndarray:
        """Build ``AKN R=5.4`` Full-KD ``C_20`` mass field perturbed by phason dial."""
        if float(lam_ph) == 0.0:
            return self.base.mc_c20_ak54.copy()
        return self.base.mc_c20_ak54 + float(lam_ph) * self.delta_ph_c54(phi_deg)

    def solve_c20_kd_phason_tracked(
        self,
        lam_ph: float,
        phi_deg: float,
        mesh: str = "AKN",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], float, list[float]]:
        """Solve 4-shell overlap-tracked Full-KD ``C_20`` under the 6D phason parity dial."""
        if mesh == "AKN":
            obj = self.base.ak54
            pall = self.base.pos_all_ak54
            m_c = self.build_kd_mass_phason(lam_ph, phi_deg)
            mv_ref = self.mv0_ak13
            shifts, ks = KD_SHIFTS_4, KD_KS_4
        elif mesh == "CUB":
            obj = self.base.cu54
            pall = self.base.pos_all_cu54
            # Cubic lattice has zero perpendicular space -> exact null phason perturbation
            m_c = self.base.mc_c20_cu54 + float(lam_ph) * build_phason_dial_field(
                self.perp_cu54_zero, self.b0_hat, phi_deg
            )
            mv_ref = self.mv0_cu13
            shifts, ks = [1.08, 1.35, 1.60], [16, 28, 32]
        else:
            raise ValueError(f"Unknown mesh: {mesh!r}")

        ev, vc, _, _, _, _ = solve_kd_multi(obj, m_c, shifts, ks)
        ev13, vc13, min_ov, sh_ov = _greedy_track_13_shells(ev, vc, mv_ref)
        par13, _ = compute_inversion_parities(obj.pos0, obj.s0, vc13)
        d_mat4, q_mat4, d_ops = compute_dipole_quadrupole_matrices(vc13, obj.M_flat, pall, SH13)
        return ev13, vc13, par13, d_mat4, q_mat4, d_ops, min_ov, sh_ov

    def solve_c20_0form_phason(
        self,
        lam_ph: float,
        phi_deg: float,
        mesh: str = "AKN",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Solve 0-form ``C_20`` (``R=6.0``) under the 6D phason parity dial."""
        if mesh == "AKN":
            obj = self.base.ak60
            dph = float(lam_ph) * self.delta_ph_v60(phi_deg)
        elif mesh == "CUB":
            obj = self.base.cu60
            dph = float(lam_ph) * build_phason_dial_field(self.perp_cu60_zero, self.b0_hat, phi_deg)
        else:
            raise ValueError(f"Unknown mesh: {mesh!r}")

        pot = np.zeros(obj.N0, dtype=np.float64)
        inv_2s2 = 0.5 / (0.72 * 0.72)
        for c in self.base.dod320:
            pot -= 8.0 * np.exp(-inv_2s2 * np.sum((obj.pos0 - c[None, :]) ** 2, axis=1))
        pot += dph
        ev, vc = solve_0form_schrodinger(obj, pot, k_eig=22)
        ev20, vc20 = ev[:20], vc[:, :20]
        par20, _ = compute_inversion_parities(obj.pos0, obj.s0, vc20)
        d_mat, q_mat, _ = compute_dipole_quadrupole_matrices(
            vc20, diags(obj.s0, format="csc"), obj.pos0, C20_SHELLS
        )
        return ev20, vc20, par20, d_mat, q_mat

    def update_qed_mass(self, m_c: np.ndarray) -> None:
        """Update cell-wise mass ``m_c`` and cached mass blocks inside ``self.base.qed``."""
        qed = self.base.qed
        gm = qed.gm
        mc = np.ascontiguousarray(m_c, dtype=np.float64)
        m0_d, m1_m0, m2_m0, m3_d = qed.eng.build_Mu_blocks(mc)
        qed.m_c = mc
        qed.m0_diag = np.ascontiguousarray(m0_d, dtype=np.float64)
        qed.m3_diag = np.ascontiguousarray(m3_d, dtype=np.float64)
        qed.M1_m_cells = np.ascontiguousarray(mc[:, None, None] * gm.M1_cells, dtype=np.float64)
        qed.M2_m_cells = np.ascontiguousarray(mc[:, None, None] * gm.M2_cells, dtype=np.float64)
        qed.M1m_0c = m1_m0.tocsr().astype(np.complex128)
        qed.M2m_0c = m2_m0.tocsr().astype(np.complex128)

    def chirality_sc_open_ball(self, ops: tuple, psi: np.ndarray) -> float:
        """Return exact grade-parity chirality ``<psi, M(A) Gamma psi>`` on the open ball."""
        qed = self.base.qed
        _, _, _, m1_a, m2_a, _, _, _, _, _ = ops
        n0, n1, n2 = qed.N0, qed.N1, qed.N2
        p0, p1, p2, p3 = psi[:n0], psi[n0 : n0 + n1], psi[n0 + n1 : n0 + n1 + n2], psi[n0 + n1 + n2 :]
        c0 = float(np.sum(qed.s0 * (np.abs(p0) ** 2)))
        c1 = float(np.real(np.vdot(p1, m1_a @ p1)))
        c2 = float(np.real(np.vdot(p2, m2_a @ p2)))
        c3 = float(np.sum(qed.s3 * (np.abs(p3) ** 2)))
        return c0 - c1 + c2 - c3

    def dM_expect(self, ops: tuple, psi: np.ndarray, dm_c: np.ndarray) -> float:
        """Evaluate exact ``<psi, Gamma dM(A; dm_c) psi>`` at arbitrary Peierls field ``A``."""
        qed = self.base.qed
        _, _, _, _, _, _, _, p1_ph, p2_ph, _ = ops
        n0, n1, n2 = qed.N0, qed.N1, qed.N2
        dm = np.asarray(dm_c, dtype=np.float64)
        p0, p1, p2, p3 = psi[:n0], psi[n0 : n0 + n1], psi[n0 + n1 : n0 + n1 + n2], psi[n0 + n1 + n2 :]
        dm0 = qed.eng.M0_S @ dm
        dm3 = qed.eng.s3 * dm
        t0 = float(np.sum(dm0 * (np.abs(p0) ** 2)))
        t3 = float(np.sum(dm3 * (np.abs(p3) ** 2)))
        u1 = p1_ph * p1[qed.cx.cell_en]
        t1_c = np.real(np.einsum("ci,cij,cj->c", np.conj(u1), qed.gm.M1_cells, u1))
        t1 = float(np.dot(dm, t1_c))
        u2 = p2_ph * p2[qed.cx.cell_fn]
        t2_c = np.real(np.einsum("ci,cij,cj->c", np.conj(u2), qed.gm.M2_cells, u2))
        t2 = float(np.dot(dm, t2_c))
        return t0 - t1 + t2 - t3

    def run_startup_audits(self) -> dict[str, float]:
        """Run all PD engine invariants: perp BFS, parity dial, I2B/D1, QED & phason power."""
        base_aud = self.base.run_startup_audits()

        # Parity-exact phason dial checks on both open balls & Cubic null
        d54_0 = self.delta_ph_c54(0.0)
        d54_90 = self.delta_ph_c54(90.0)
        ic_ok = self.perp_ak54["inv_c_ok"]
        ic_idx = self.perp_ak54["inv_c_idx"]
        even_res_0 = float(np.max(np.abs(d54_0[ic_ok] - d54_0[ic_idx[ic_ok]])))
        odd_res_90 = float(np.max(np.abs(d54_90[ic_ok] + d54_90[ic_idx[ic_ok]])))
        mean_0 = abs(float(np.mean(d54_0)))
        cub_max = float(np.max(np.abs(build_phason_dial_field(self.perp_cu54_zero, self.b0_hat, 90.0))))

        assert even_res_0 < 1e-14, f"delta_ph(0 deg) not even: {even_res_0:.3e}"
        assert odd_res_90 < 1e-14, f"delta_ph(90 deg) not odd: {odd_res_90:.3e}"
        assert mean_0 < 1e-14, f"delta_ph(0 deg) non-zero mean: {mean_0:.3e}"
        assert cub_max == 0.0, f"Cubic delta_ph non-zero: {cub_max:.3e}"

        # Also check 0-form vertex parity dial on R=6.0
        d60_0 = self.delta_ph_v60(0.0)
        d60_90 = self.delta_ph_v60(90.0)
        iv_ok = self.perp_ak60["inv_v_ok"]
        iv_idx = self.perp_ak60["inv_v_idx"]
        v_even_res_0 = float(np.max(np.abs(d60_0[iv_ok] - d60_0[iv_idx[iv_ok]])))
        v_odd_res_90 = float(np.max(np.abs(d60_90[iv_ok] + d60_90[iv_idx[iv_ok]])))
        assert v_even_res_0 < 1e-14 and v_odd_res_90 < 1e-14

        # Reproduce I2B/D1 baseline ratios
        d_ratio = float(self.d0_ak6[1, 0] / max(self.d0_ak6[2, 0], 1e-30))
        assert abs(d_ratio - 3630.8) < 2.0, f"D1A ratio drift: {d_ratio:.2f}"

        # Exact phason power identity & chirality check at A != 0
        qed = self.base.qed
        rng = np.random.default_rng(20261224)
        a_test = 0.08 * rng.standard_normal(qed.N1)
        pt_test = rng.standard_normal(qed.N_tot) + 1j * rng.standard_normal(qed.N_tot)
        pt_test /= float(np.linalg.norm(pt_test))
        dm_test = self.delta_ph_c54(90.0)
        m0_ref = self.base.mc_c20_ak54
        eps = 1.0
        try:
            self.update_qed_mass(m0_ref)
            ops_a = qed.build_ops(a_test, 0.75)
            psi_a = qed._apply_S(ops_a, pt_test)
            p_ana = self.dM_expect(ops_a, psi_a, dm_test)
            chi_m = self.chirality_sc_open_ball(ops_a, psi_a)
            n0, n1, n2 = qed.N0, qed.N1, qed.N2
            chi_t = float(
                np.sum(np.abs(pt_test[:n0]) ** 2)
                - np.sum(np.abs(pt_test[n0 : n0 + n1]) ** 2)
                + np.sum(np.abs(pt_test[n0 + n1 : n0 + n1 + n2]) ** 2)
                - np.sum(np.abs(pt_test[n0 + n1 + n2 :]) ** 2)
            )
            chi_err = abs(chi_m - chi_t)

            self.update_qed_mass(m0_ref + eps * dm_test)
            ops_p = qed.build_ops(a_test, 0.75)
            e_p = float(np.real(np.vdot(psi_a, qed._apply_HM(ops_p, psi_a))))
            self.update_qed_mass(m0_ref - eps * dm_test)
            ops_m = qed.build_ops(a_test, 0.75)
            e_m = float(np.real(np.vdot(psi_a, qed._apply_HM(ops_m, psi_a))))
            p_fd = (e_p - e_m) / (2.0 * eps)
            power_err = abs(p_ana - p_fd) / max(abs(p_fd), 1e-12)
        finally:
            self.update_qed_mass(m0_ref)

        assert power_err < 1e-14, f"Phason power identity err at A!=0: {power_err:.3e}"
        assert chi_err < 1e-12, f"Open-ball chirality mismatch: {chi_err:.3e}"

        return {
            **base_aud,
            "ak54_origin_norm": float(self.perp_ak54["origin_norm"]),
            "ak54_edge_err": float(self.perp_ak54["max_edge_err"]),
            "ak54_loop_err": float(self.perp_ak54["loop_err"]),
            "ak54_ctr_err": float(self.perp_ak54["ctr_err"]),
            "ak54_n_inv_v": float(self.perp_ak54["n_inv_v"]),
            "ak54_n_inv_c": float(self.perp_ak54["n_inv_c"]),
            "ak54_v_odd_err": float(self.perp_ak54["v_odd_err"]),
            "ak54_c_odd_err": float(self.perp_ak54["c_odd_err"]),
            "ak60_loop_err": float(self.perp_ak60["loop_err"]),
            "dph_even_res_0": even_res_0,
            "dph_odd_res_90": odd_res_90,
            "dph_mean_0": mean_0,
            "dph_v60_even_0": v_even_res_0,
            "dph_v60_odd_90": v_odd_res_90,
            "dph_cubic_max": cub_max,
            "D1A_ratio_baseline": d_ratio,
            "phason_power_id_err": float(power_err),
            "chirality_match_err": float(chi_err),
        }

    def run_phason_gated_live_optics(
        self,
        psi0_complex: np.ndarray,
        m_fn: Callable[[float], tuple[np.ndarray, float]],
        q: float = 1.0,
        T_end: float = 12.0,
        dt: float = 0.08,
        sample_every: int = 2,
        pt_exc: np.ndarray | None = None,
        pt_ag: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Run Peierls U(1) Maxwell-KD evolution with dynamic mass ``m_fn(t)`` & exact work ledger."""
        t0 = time.perf_counter()
        base = self.base
        cx = base.mortar.cx
        qed = base.qed
        qf = float(q)
        dt_f = float(dt)
        n_steps = int(round(float(T_end) / dt_f))

        lu_d = splu((cx.M1 + 0.5 * dt_f * base.M1_sig).tocsc(), permc_spec="COLAMD")
        m1_m = (cx.M1 - 0.5 * dt_f * base.M1_sig).tocsr()
        m_ref0 = base.mc_c20_ak54.copy()

        rows: list[dict[str, float]] = []
        max_erad = max_emag = max_p = max_dp = 0.0
        max_g = max_db = max_dn = max_dE = 0.0

        try:
            m_cur, lam_cur = m_fn(0.0)
            self.update_qed_mass(m_cur)
            pt = qed.to_tilde_zero(psi0_complex)
            a_vec = np.zeros(cx.N1, dtype=np.float64)
            e_vec = np.zeros(cx.N1, dtype=np.float64)
            rho0 = qed.local_charge(pt, qf)
            p0_vec = np.array(
                [float(np.sum((np.abs(pt) ** 2) * base.pos_all_ak54[:, ax])) for ax in range(3)],
                dtype=np.float64,
            )
            e_abs = 0.0
            w_phason = 0.0
            h0 = qed.energies(pt, a_vec, e_vec, qf)["E_tot"]

            for st in range(n_steps + 1):
                t = st * dt_f
                m1e = cx.M1 @ e_vec
                b2 = cx.d1 @ a_vec
                e_el = 0.5 * float(np.dot(e_vec, m1e))
                e_mg = 0.5 * float(np.dot(b2, cx.M2 @ b2))
                e_em = e_el + e_mg
                e_rad = e_em + e_abs
                p_vec = np.array(
                    [float(np.sum((np.abs(pt) ** 2) * base.pos_all_ak54[:, ax])) for ax in range(3)],
                    dtype=np.float64,
                )
                p_mag = float(np.linalg.norm(p_vec))
                dp_mag = float(np.linalg.norm(p_vec - p0_vec))
                g_vec = -(cx.d0T @ m1e) - (qed.local_charge(pt, qf) - rho0)
                g_err = float(np.max(np.abs(g_vec[base.lossless_v])))
                divb = float(np.max(np.abs(cx.d2 @ b2)))
                dn = abs(float(np.real(np.vdot(pt, pt))) - 1.0)

                max_erad = max(max_erad, e_rad)
                max_emag = max(max_emag, e_mg)
                max_p = max(max_p, p_mag)
                max_dp = max(max_dp, dp_mag)
                max_g = max(max_g, g_err)
                max_db = max(max_db, divb)
                max_dn = max(max_dn, dn)

                if (st % sample_every == 0) or (st == n_steps):
                    self.update_qed_mass(m_cur)
                    ops_c = qed.build_ops(a_vec, qf)
                    psi_c = qed._apply_S(ops_c, pt)
                    e_kd = float(np.real(np.vdot(psi_c, qed._apply_HM(ops_c, psi_c))))
                    chi_v = self.chirality_sc_open_ball(ops_c, psi_c)
                    e_led = e_kd + e_em + e_abs - w_phason
                    max_dE = max(max_dE, abs(e_led - h0))
                    p_exc = float(abs(np.vdot(pt_exc, pt)) ** 2) if pt_exc is not None else 0.0
                    p_ag = float(abs(np.vdot(pt_ag, pt)) ** 2) if pt_ag is not None else 0.0
                    rows.append(
                        {
                            "step": float(st),
                            "t": float(t),
                            "lam_t": float(lam_cur),
                            "E_elec": e_el,
                            "E_mag": e_mg,
                            "E_em": e_em,
                            "E_abs": e_abs,
                            "E_rad": e_rad,
                            "E_kd": e_kd,
                            "W_phason": w_phason,
                            "E_ledger": e_led,
                            "p_mag": p_mag,
                            "dp_mag": dp_mag,
                            "P_exc": p_exc,
                            "P_ag": p_ag,
                            "chirality": chi_v,
                            "norm_drift": dn,
                            "div_B_max": divb,
                            "gauss_err": g_err,
                        }
                    )
                if st == n_steps:
                    break

                ah = a_vec - 0.5 * dt_f * e_vec
                m_next, lam_next = m_fn((st + 1) * dt_f)
                dm = m_next - m_cur
                has_dm = float(np.max(np.abs(dm))) > 0.0
                if has_dm:
                    self.update_qed_mass(0.5 * (m_cur + m_next))

                ops = qed.build_ops(ah, qf)
                psi_n = qed._apply_S(ops, pt)
                rhs = qed._apply_M(ops, psi_n) - 0.5j * dt_f * qed._apply_HM(ops, psi_n)
                op = LinearOperator(
                    (cx.N_tot, cx.N_tot),
                    matvec=lambda v, o=ops: qed._apply_M(o, v) + 0.5j * dt_f * qed._apply_HM(o, v),
                    dtype=np.complex128,
                )
                psi_np1, info = gmres(
                    op, rhs, x0=psi_n, M=base.mortar.eng.M_pre, rtol=1e-14, atol=0.0, restart=30
                )
                assert info == 0, f"GMRES failed at step {st}: info={info}"
                pt_np1 = qed._apply_M_sqrt(ops, psi_np1)

                # Exact telescoping midpoint phason work identity (linear-in-m H_M)
                if has_dm:
                    w_phason += 0.5 * (self.dM_expect(ops, psi_n, dm) + self.dM_expect(ops, psi_np1, dm))

                jd = qed.exact_noether_current(ops, ah, qf, 0.5 * (pt + pt_np1))
                e_new = lu_d.solve(m1_m @ e_vec + dt_f * (qed.CC @ ah - jd))
                e_mid = 0.5 * (e_vec + e_new)
                e_abs += dt_f * float(e_mid @ (base.M1_sig @ e_mid))
                e_vec = e_new
                a_vec = ah - 0.5 * dt_f * e_vec
                pt = pt_np1
                m_cur = m_next
                lam_cur = lam_next
        finally:
            self.update_qed_mass(m_ref0)

        return {
            "rows": rows,
            "max_E_rad": max_erad,
            "max_E_mag": max_emag,
            "E_rad_end": float(rows[-1]["E_rad"]),
            "E_abs_end": float(rows[-1]["E_abs"]),
            "W_phason_end": float(rows[-1]["W_phason"]),
            "max_p": max_p,
            "max_dp": max_dp,
            "max_gauss_err": max_g,
            "max_div_B": max_db,
            "max_norm_drift": max_dn,
            "max_dE_ledger": max_dE,
            "elapsed_s": float(time.perf_counter() - t0),
        }


def run_pd4_pair(R_phys: float, run_kd: bool = True) -> dict[str, Any]:
    """Run finite-size convergence (I1A, I1B, and optionally I2A/I2B) at radius ``R_phys``."""
    from engines.icosahedral_shells_engine import (
        AKNHybridComplexWrapper,
        MatchedCubicWhitneyBall,
        analyze_multiplet_spread,
        classify_spherical_harmonics,
        dodecahedron_20_vertices,
    )

    t0 = time.perf_counter()
    ak = AKNHybridComplexWrapper(R_phys=float(R_phys))
    cu = MatchedCubicWhitneyBall(R_phys=float(R_phys), a_cub=ak.a_equiv)
    aa = ak.audit_invariants()
    ac = cu.audit_invariants()

    out: dict[str, Any] = {
        "R_phys": float(R_phys),
        "a_equiv": float(ak.a_equiv),
        "AKN_N0": int(ak.N0),
        "AKN_N1": int(ak.N1),
        "AKN_N2": int(ak.N2),
        "AKN_N3": int(ak.N3),
        "CUB_N0": int(cu.N0),
        "CUB_N1": int(cu.N1),
        "CUB_N2": int(cu.N2),
        "CUB_N3": int(cu.N3),
        "AKN_chi": int(aa["chi"]),
        "CUB_chi": int(ac["chi"]),
    }

    # I1A: Gaussian 0-form d-shell (V0=24, sig=2.0) and (V0=40, sig=1.8)
    r_ak = np.linalg.norm(ak.pos0, axis=1)
    r_cu = np.linalg.norm(cu.pos0, axis=1)
    i1a_res: list[dict[str, float]] = []
    for V0, sig in [(24.0, 2.0), (40.0, 1.8)]:
        va = -V0 * np.exp(-0.5 * (r_ak / sig) ** 2)
        vc = -V0 * np.exp(-0.5 * (r_cu / sig) ** 2)
        ea, veca = solve_0form_schrodinger(ak, va, k_eig=20)
        ec, vecc = solve_0form_schrodinger(cu, vc, k_eig=20)
        la, _ = classify_spherical_harmonics(ak.pos0, ak.s0, veca)
        lc, _ = classify_spherical_harmonics(cu.pos0, cu.s0, vecc)
        ia_s = [i for i, l in enumerate(la) if l == 0][0]
        ia_d = [i for i, l in enumerate(la) if l == 2][:5]
        ic_s = [i for i, l in enumerate(lc) if l == 0][0]
        ic_d = [i for i, l in enumerate(lc) if l == 2][:5]
        sp_a = analyze_multiplet_spread(ea[ia_d], float(ea[ia_s]))
        sp_c = analyze_multiplet_spread(ec[ic_d], float(ec[ic_s]))
        i1a_res.append(
            {
                "V0": V0,
                "sig": sig,
                "akn_frac": float(sp_a["frac_spread"]),
                "cub_frac": float(sp_c["frac_spread"]),
                "P_1d": float(sp_c["frac_spread"] / max(sp_a["frac_spread"], 1e-30)),
            }
        )
    out["I1A"] = i1a_res

    # I1B: Radial ring 0-form f-shell (4+3 vs 1+3+3)
    eaf, vecaf = solve_0form_schrodinger(ak, 2.5 * (r_ak - 2.6) ** 2, k_eig=26)
    ecf, veccf = solve_0form_schrodinger(cu, 2.5 * (r_cu - 2.6) ** 2, k_eig=26)
    laf, _ = classify_spherical_harmonics(ak.pos0, ak.s0, vecaf)
    lcf, _ = classify_spherical_harmonics(cu.pos0, cu.s0, veccf)
    fa = np.sort(eaf[[i for i, l in enumerate(laf) if l == 3][:7]])
    fc = np.sort(ecf[[i for i, l in enumerate(lcf) if l == 3][:7]])
    gu_sp = float(fa[3] - fa[0])
    t2u_sp = float(fa[6] - fa[4])
    f_gap = float(fa[4] - fa[3])
    cub_133 = float(max(abs(fc[3] - fc[1]), abs(fc[6] - fc[4])))
    out["I1B"] = {
        "akn_gu_sp": gu_sp,
        "akn_t2u_sp": t2u_sp,
        "akn_gap": f_gap,
        "akn_ratio": float(f_gap / max(gu_sp, 1e-30)),
        "cub_133_err": cub_133,
    }

    # I2A: 0-form C_20 cage (R_circ=3.20, V0=8.0, sig=0.72)
    dod320 = dodecahedron_20_vertices(3.20)
    inv_2s2 = 0.5 / (0.72 * 0.72)
    va_c = np.zeros(ak.N0, dtype=np.float64)
    vc_c = np.zeros(cu.N0, dtype=np.float64)
    for c in dod320:
        va_c -= 8.0 * np.exp(-inv_2s2 * np.sum((ak.pos0 - c[None, :]) ** 2, axis=1))
        vc_c -= 8.0 * np.exp(-inv_2s2 * np.sum((cu.pos0 - c[None, :]) ** 2, axis=1))
    ea_c, _ = solve_0form_schrodinger(ak, va_c, k_eig=22)
    ec_c, _ = solve_0form_schrodinger(cu, vc_c, k_eig=22)
    hg_a0 = float(ea_c[8] - ea_c[4])
    gu_a0 = float(ea_c[12] - ea_c[9])
    hg_c0 = float(ec_c[8] - ec_c[4])
    gu_c0 = float(ec_c[12] - ec_c[9])
    out["I2A"] = {
        "akn_hg_sp": hg_a0,
        "akn_gu_sp": gu_a0,
        "cub_hg_sp": hg_c0,
        "cub_gu_sp": gu_c0,
        "hg_shatter": float(hg_c0 / max(hg_a0, 1e-30)),
        "gu_shatter": float(gu_c0 / max(gu_a0, 1e-30)),
    }

    if run_kd:
        from engines.dodecahedral_optics_endohedral_engine import (
            C20_M_BULK,
            C20_R_CIRC_KD,
            C20_R_CORE,
            C20_WIDTH,
            cubic_pos_all,
        )

        dod300 = dodecahedron_20_vertices(C20_R_CIRC_KD)
        mc_ak, neg_ak = smooth_multicore_mass(ak.cell_ctr, dod300, C20_R_CORE, C20_M_BULK, C20_WIDTH)
        mc_cu, neg_cu = smooth_multicore_mass(cu.cell_ctr, dod300, C20_R_CORE, C20_M_BULK, C20_WIDTH)
        assert all(n == 7 for n in neg_ak), f"R={R_phys} AKN neg_c20={neg_ak}"

        ev_ak, vc_ak, f0_ak, f1_ak, _, _ = solve_kd_multi(ak, mc_ak, KD_SHIFTS_4, KD_KS_4)
        ev_cu, vc_cu, f0_cu, f1_cu, _, _ = solve_kd_multi(cu, mc_cu, [1.08, 1.35, 1.60], [16, 28, 32])
        mk_ak = (f0_ak > 0.25) & (f0_ak + f1_ak > 0.50)
        mk_cu = (f0_cu > 0.25) & (f0_cu + f1_cu > 0.50)
        eva, vca = ev_ak[mk_ak][:13], vc_ak[:, mk_ak][:, :13]
        evc, vcc = ev_cu[mk_cu][:13], vc_cu[:, mk_cu][:, :13]
        f0c_13 = f0_cu[mk_cu][:13]
        assert len(eva) == 13 and len(evc) == 13, f"R={R_phys} KD modes: AKN={len(eva)}, CUB={len(evc)}"

        d_ak, q_ak, _ = compute_dipole_quadrupole_matrices(
            vca, ak.M_flat, np.ascontiguousarray(ak.eng.pos_all, dtype=np.float64), SH13
        )
        d_cu, q_cu, _ = compute_dipole_quadrupole_matrices(vcc, cu.M_flat, cubic_pos_all(cu), SH13)
        hg_ak = float(eva[8] - eva[4])
        gu_ak = float(eva[12] - eva[9])
        hg_cu = float(evc[8] - evc[4])
        gu_cu = float(evc[12] - evc[9])
        if R_phys >= 5.39:
            assert float(f0c_13[0]) > 0.80, f"CUB R={R_phys} f0_wt[0]={f0c_13[0]:.4f}"
        if abs(R_phys - 5.4) < 1e-6:
            assert abs(float(evc[0]) - 1.004921) < 1e-4, f"CUB E[0]={evc[0]:.6f}"
            assert abs(hg_cu - 0.029172) < 1e-4, f"CUB Hg={hg_cu:.6f}"
            assert abs(gu_cu - 0.044693) < 1e-4, f"CUB Gu={gu_cu:.6f}"
            assert abs((hg_cu / hg_ak) - 6.071884) < 1e-3, f"Hg ratio={hg_cu/hg_ak:.5f}"
            assert abs((gu_cu / gu_ak) - 13.817185) < 1e-3, f"Gu ratio={gu_cu/gu_ak:.5f}"
        out["I2B"] = {
            "akn_ag_E": float(eva[0]),
            "cub_ag_E": float(evc[0]),
            "akn_hg_sp": hg_ak,
            "akn_gu_sp": gu_ak,
            "cub_hg_sp": hg_cu,
            "cub_gu_sp": gu_cu,
            "hg_ratio": float(hg_cu / max(hg_ak, 1e-30)),
            "gu_ratio": float(gu_cu / max(gu_ak, 1e-30)),
            "akn_D_ratio": float(d_ak[1, 0] / max(d_ak[2, 0], 1e-30)),
            "cub_D_ratio": float(d_cu[1, 0] / max(d_cu[2, 0], 1e-30)),
            "akn_Q_HgAg": float(q_ak[2, 0]),
            "cub_Q_HgAg": float(q_cu[2, 0]),
            "akn_neg_min": int(min(neg_ak)),
            "akn_neg_max": int(max(neg_ak)),
            "cub_neg_min": int(min(neg_cu)),
            "cub_neg_max": int(max(neg_cu)),
        }

    out["elapsed_s"] = float(time.perf_counter() - t0)
    return out
