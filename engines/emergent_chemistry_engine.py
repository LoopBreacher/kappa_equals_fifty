r"""Live Multi-Core Emergent Chemistry Engine on Pruned 3D Hybrid-Whitney AKN Complex.

Strict isolation & scope notes:
- Does NOT modify any tracked repository file or any existing M1-M4 engine/output.
- Imports ``PrunedWhitneyAKNComplex`` and ``CoupledSemiclassicalAKNEngine`` strictly read-only.
- Zero FFT libraries or FFT routines anywhere (AST-audited by the benchmark runner).
- Implements exact real-symmetric unitary transform ``S = diag(I_0, i I_1, -I_2, -i I_3)`` so
  ``H_real[m] = S^dag H_M[m] S = (M_flat D + D^T M_flat) + Gamma M_{m_c}`` is strictly real
  symmetric, solved via ``COLAMD``-ordered sparse shift-invert ``eigsh`` with exact
  position-matched monomer/dimer baselines and tie-split Voronoi charge partitioning.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import block_diag, csc_matrix, csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, eigsh, splu

_REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "engines").is_dir() and (p / "core").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.coupled_semiclassical_akn import CoupledSemiclassicalAKNEngine  # noqa: E402
from engines.whitney_hodge_akn import PrunedWhitneyAKNComplex  # noqa: E402


class EmergentChemistryEngine:
    r"""Multi-core frustrated defect chemistry engine on ``PrunedWhitneyAKNComplex``.

    Solves the generalized real-symmetric eigenvalue problem
    ``H_real[m] v = E M_flat v`` where ``H_real[m] = S^dag H_M[m] S`` with
    ``S = diag(I_0, i I_1, -I_2, -i I_3)``.
    """

    def __init__(
        self,
        R_phys: float = 4.8,
        M_bulk: float = 1.6,
        w: float = 0.35,
    ) -> None:
        t0 = time.perf_counter()
        self.R_phys: float = float(R_phys)
        self.M_bulk: float = float(M_bulk)
        self.w: float = float(w)

        self.cx: PrunedWhitneyAKNComplex = PrunedWhitneyAKNComplex(R_phys=self.R_phys)
        self.eng: CoupledSemiclassicalAKNEngine = CoupledSemiclassicalAKNEngine(self.cx)
        assert self.eng.geom.face_components == 1, "Expected single face-connected AKN ball."
        assert self.cx.nnz_d1d0 == 0 and self.cx.nnz_d2d1 == 0, "Expected exact d^2 == 0."

        cx = self.cx
        self.N0, self.N1, self.N2, self.N3 = cx.N0, cx.N1, cx.N2, cx.N3
        self.N_tot: int = cx.N_tot
        self.M_flat: csc_matrix = self.eng.M_flat.tocsc()
        self.pos_all: np.ndarray = np.ascontiguousarray(self.eng.pos_all, dtype=np.float64)
        self.cell_ctr: np.ndarray = np.ascontiguousarray(cx.cell_ctr, dtype=np.float64)
        self.gam: np.ndarray = self.eng.gam.copy()

        # Real-symmetric transform S = diag(I_0, i I_1, -I_2, -i I_3)
        self.S_phase: np.ndarray = np.concatenate(
            [
                np.ones(self.N0, dtype=np.complex128),
                1j * np.ones(self.N1, dtype=np.complex128),
                -np.ones(self.N2, dtype=np.complex128),
                -1j * np.ones(self.N3, dtype=np.complex128),
            ]
        )
        self.D_kin_real: csc_matrix = (
            self.eng.M_flat @ self.eng.D_csr + self.eng.D_T_csr @ self.eng.M_flat
        ).tocsc()
        k_diff = self.D_kin_real - self.D_kin_real.T
        k_diff.eliminate_zeros()
        assert k_diff.nnz == 0 or float(np.max(np.abs(k_diff.data))) < 1e-14

        self._mono_cache: dict[tuple[float, float, float, float], dict[str, object]] = {}
        self._dimer_cache: dict[tuple[tuple[float, float, float, float], ...], dict[str, object]] = {}
        self.build_s: float = float(time.perf_counter() - t0)

    def cluster_mass_field(
        self,
        centers: np.ndarray | list[tuple[float, float, float]] | list[np.ndarray],
        radii: list[float] | np.ndarray,
        min_neg_cells: int = 4,
    ) -> tuple[np.ndarray, list[int]]:
        """Construct smooth multi-core defect field ``m_c = M_bulk * (1 - 2 * f_tot)``."""
        ctrs = np.asarray(centers, dtype=np.float64)
        rads = np.asarray(radii, dtype=np.float64)
        assert ctrs.ndim == 2 and ctrs.shape[1] == 3
        assert len(rads) == len(ctrs)

        one_minus = np.ones(self.N3, dtype=np.float64)
        neg_counts: list[int] = []
        for k in range(len(ctrs)):
            dist = np.linalg.norm(self.cell_ctr - ctrs[k][None, :], axis=1)
            fk = 0.5 * (1.0 - np.tanh((dist - float(rads[k])) / self.w))
            n_neg = int(np.sum(fk > 0.5))
            neg_counts.append(n_neg)
            one_minus *= 1.0 - fk

        min_nc = min(neg_counts)
        assert min_nc >= int(min_neg_cells), (
            f"Core resolved with only {min_nc} negative-mass cells (< {min_neg_cells}): counts={neg_counts}"
        )
        f_tot = 1.0 - one_minus
        m_c = self.M_bulk * (1.0 - 2.0 * f_tot)
        return m_c, neg_counts

    def build_H_real(self, m_c: np.ndarray) -> csc_matrix:
        """Assemble real-symmetric transformed operator ``H_real[m_c] = S^dag H_M[m_c] S``."""
        m0, m1, m2, m3 = self.eng.build_Mu_blocks(np.asarray(m_c, dtype=np.float64))
        m_blk = block_diag([diags(m0), -m1, m2, diags(-m3)], format="csc")
        return (self.D_kin_real + m_blk).tocsc()

    def build_H_complex(self, m_c: np.ndarray) -> csr_matrix:
        """Assemble explicit complex Hermitian ``H_M[m_c] = i(M D - D^T M) + Gamma M_m``."""
        m0, m1, m2, m3 = self.eng.build_Mu_blocks(np.asarray(m_c, dtype=np.float64))
        m_m = block_diag([diags(m0), m1, m2, diags(m3)], format="csr")
        mf = self.eng.M_flat
        return (
            1j * (mf @ self.eng.D_csr - self.eng.D_T_csr @ mf)
            + diags(self.gam, format="csr") @ m_m
        ).tocsr()

    def solve_near(
        self,
        m_c: np.ndarray,
        sigma: float = 1.08,
        k_eig: int = 18,
        tol: float = 1e-11,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve positive mid-gap modes near ``sigma`` via COLAMD shift-invert ``eigsh``."""
        h_real = self.build_H_real(m_c)
        a_shift = (h_real - float(sigma) * self.M_flat).tocsc()
        lu = splu(a_shift, permc_spec="COLAMD")
        opinv = LinearOperator(h_real.shape, matvec=lu.solve, dtype=np.float64)
        ev, vec = eigsh(
            h_real,
            k=int(k_eig),
            M=self.M_flat,
            sigma=float(sigma),
            which="LM",
            OPinv=opinv,
            tol=float(tol),
        )
        pos = np.where((ev > 0.0) & (ev < self.M_bulk + 0.05))[0]
        pos = pos[np.argsort(ev[pos])]
        ev = ev[pos]
        vec = vec[:, pos]
        # Ensure exact M_flat unit normalization
        for i in range(vec.shape[1]):
            nrm = float(np.sqrt(max(float(vec[:, i] @ (self.M_flat @ vec[:, i])), 1e-30)))
            vec[:, i] /= nrm
        return ev, vec

    def startup_audit(self) -> dict[str, float]:
        """Verify real-symmetric transform (<1e-15), Hermiticity (<1e-13), and spectrum (<1e-12)."""
        centers = [(-1.20, 0.0, 0.0), (+1.20, 0.0, 0.0)]
        m_test, neg_c = self.cluster_mass_field(centers, [1.12, 1.12], min_neg_cells=4)
        h_c = self.build_H_complex(m_test)
        h_r = self.build_H_real(m_test)

        s_mat = diags(self.S_phase, format="csr")
        diff_s = s_mat.conj().T @ h_c @ s_mat - h_r
        diff_s.eliminate_zeros()
        imag_resid = float(np.max(np.abs(diff_s.data))) if diff_s.nnz else 0.0

        diff_h = h_c - h_c.conj().T
        diff_h.eliminate_zeros()
        herm_err = float(np.max(np.abs(diff_h.data))) if diff_h.nnz else 0.0

        ev_r, vec_r = self.solve_near(m_test, sigma=0.95, k_eig=12, tol=1e-12)
        n_chk = min(6, len(ev_r))
        spec_resid = 0.0
        for i in range(n_chk):
            psi_c = self.S_phase * vec_r[:, i]
            res = h_c @ psi_c - float(ev_r[i]) * (self.eng.M_flat @ psi_c)
            spec_resid = max(spec_resid, float(np.max(np.abs(res))))

        assert imag_resid < 1e-15, f"S-transform residual exceeded 1e-15: {imag_resid:.3e}"
        assert herm_err < 1e-13, f"Hermiticity residual exceeded 1e-13: {herm_err:.3e}"
        assert spec_resid < 1e-12, f"Complex vs real spectrum residual exceeded 1e-12: {spec_resid:.3e}"
        return {
            "imag_resid": imag_resid,
            "herm_err": herm_err,
            "spec_resid": spec_resid,
            "test_neg_min": float(min(neg_c)),
        }

    def mode_density(self, v_real: np.ndarray) -> np.ndarray:
        """Return M_flat-weighted nodal density ``w_i = v_i (M_flat v)_i``."""
        return v_real * (self.M_flat @ v_real)

    def form_fractions(self, v_real: np.ndarray) -> tuple[float, float, float, float]:
        """Return ``(f0, f1, f2, f3)`` form-degree weights summing to 1."""
        w = self.mode_density(v_real)
        n0, n1, n2 = self.N0, self.N1, self.N2
        wt = max(float(np.sum(w)), 1e-30)
        return (
            float(np.sum(w[:n0]) / wt),
            float(np.sum(w[n0 : n0 + n1]) / wt),
            float(np.sum(w[n0 + n1 : n0 + n1 + n2]) / wt),
            float(np.sum(w[n0 + n1 + n2 :]) / wt),
        )

    def solve_monomer_cached(
        self,
        center: np.ndarray | tuple[float, float, float],
        radius: float,
        min_neg_cells: int = 4,
    ) -> dict[str, object]:
        """Solve and cache isolated monomer lowest full-KD mode and scalar (0+1) ``1s`` mode."""
        c_arr = np.asarray(center, dtype=np.float64)
        r_f = float(radius)
        key = (round(float(c_arr[0]), 4), round(float(c_arr[1]), 4), round(float(c_arr[2]), 4), round(r_f, 4))
        if key in self._mono_cache:
            return self._mono_cache[key]

        m_c, neg_c = self.cluster_mass_field([c_arr], [r_f], min_neg_cells=min_neg_cells)
        sig_est = float(np.clip(1.10 + 0.85 * (1.12 - r_f), 0.75, 1.42))
        ev, vec = self.solve_near(m_c, sigma=sig_est, k_eig=12)

        # Ensure true lowest full-KD positive mode is captured (shift lower if needed)
        ev_lo, vec_lo = self.solve_near(m_c, sigma=max(0.65, sig_est - 0.16), k_eig=8)
        if len(ev_lo) > 0 and (len(ev) == 0 or float(ev_lo[0]) < float(ev[0]) - 1e-6):
            e_all0 = float(ev_lo[0])
            v_all0 = vec_lo[:, 0]
        else:
            e_all0 = float(ev[0])
            v_all0 = vec[:, 0]

        # Robust 1s orbital selection: lowest f0 > 0.25 below 1.48, highest f0 within +0.15
        cands: list[tuple[float, np.ndarray, float]] = []
        for i in range(len(ev)):
            f0 = self.form_fractions(vec[:, i])[0]
            if f0 > 0.25 and float(ev[i]) < 1.48:
                cands.append((float(ev[i]), vec[:, i], f0))
        if cands:
            cands.sort(key=lambda x: x[0])
            e_floor = cands[0][0]
            near = [x for x in cands if x[0] <= e_floor + 0.15]
            e_1s, v_1s, f0_1s = max(near, key=lambda x: x[2])
        else:
            f0s = [self.form_fractions(vec[:, i])[0] for i in range(len(ev))]
            bi = int(np.argmax(f0s))
            e_1s, v_1s, f0_1s = float(ev[bi]), vec[:, bi], f0s[bi]

        out: dict[str, object] = {
            "E_1s": float(e_1s),
            "v_1s": v_1s,
            "f0_1s": float(f0_1s),
            "E_all0": float(e_all0),
            "v_all0": v_all0,
            "neg_cells": int(neg_c[0]),
        }
        self._mono_cache[key] = out
        return out

    def _orthonormal_subspace(self, vecs: list[np.ndarray]) -> np.ndarray:
        """Return ``M_flat``-orthonormal basis ``Q`` spanning ``vecs``."""
        v_mat = np.column_stack(vecs)
        g_mat = v_mat.T @ (self.M_flat @ v_mat)
        g_mat = 0.5 * (g_mat + g_mat.T)
        gw, gu = np.linalg.eigh(g_mat)
        return v_mat @ (gu * (1.0 / np.sqrt(np.maximum(gw, 1e-12)))[None, :])

    def solve_cluster_and_baselines(
        self,
        centers: np.ndarray | list[tuple[float, float, float]] | list[np.ndarray],
        radii: list[float] | np.ndarray,
        k_eig: int = 22,
        sigma: float = 1.08,
        sigma_full: float | None = None,
        min_neg_cells: int = 4,
    ) -> dict[str, object]:
        """Solve multi-core cluster with exact position-matched monomer baselines.

        Returns both full positive KD orbitals (``E_all``) and projected single-flavor
        ``1s`` molecular orbitals (``E_1s``, ``vecs_1s``, ``proj_1s``).
        """
        ctrs = np.asarray(centers, dtype=np.float64)
        rads = np.asarray(radii, dtype=np.float64)
        k_cores = len(ctrs)

        isos = [self.solve_monomer_cached(ctrs[k], float(rads[k]), min_neg_cells=min_neg_cells) for k in range(k_cores)]
        e_iso_1s = np.array([float(x["E_1s"]) for x in isos], dtype=np.float64)
        e_iso_all = np.array([float(x["E_all0"]) for x in isos], dtype=np.float64)
        v_iso_1s = [x["v_1s"] for x in isos]

        m_c, neg_counts = self.cluster_mass_field(ctrs, rads, min_neg_cells=min_neg_cells)
        ev, vec = self.solve_near(m_c, sigma=sigma, k_eig=k_eig)

        # Optional lower shift pass for full-KD ground shells (e.g., 4-core isomers)
        if sigma_full is not None:
            ev_full, vec_full = self.solve_near(m_c, sigma=sigma_full, k_eig=max(16, k_eig))
        else:
            ev_full, vec_full = ev, vec

        # Project onto M_flat-orthonormalized monomer 1s subspace
        q_mat = self._orthonormal_subspace(v_iso_1s)  # type: ignore[arg-type]
        mq = self.M_flat @ q_mat
        proj = np.sum((vec.T @ mq) ** 2, axis=1)
        top_idx = np.sort(np.argsort(proj)[-k_cores:])

        e_1s = ev[top_idx]
        vecs_1s = vec[:, top_idx]
        proj_1s = proj[top_idx]

        # Compute exact position-matched binding energies for Nf = 1..K
        e_bar_1s = float(np.mean(e_iso_1s))
        e_bar_all = float(np.mean(e_iso_all))
        e_iso_1s_sorted = np.sort(e_iso_1s)
        dE_1s = {nf: float(np.sum(e_1s[:nf]) - nf * e_bar_1s) for nf in range(1, k_cores + 1)}
        dE_1s_low = {nf: float(np.sum(e_1s[:nf]) - np.sum(e_iso_1s_sorted[:nf])) for nf in range(1, k_cores + 1)}
        dE_all = {
            nf: float(np.sum(ev_full[:nf]) - nf * e_bar_all)
            for nf in range(1, min(k_cores, len(ev_full)) + 1)
        }

        return {
            "m_c": m_c,
            "neg_counts": neg_counts,
            "neg_min": int(min(neg_counts)),
            "E_iso_1s": e_iso_1s,
            "E_iso_all": e_iso_all,
            "v_iso_1s": v_iso_1s,
            "E_1s": e_1s,
            "vecs_1s": vecs_1s,
            "proj_1s": proj_1s,
            "dE_1s": dE_1s,
            "dE_1s_low": dE_1s_low,
            "E_all": ev_full,
            "vecs_all": vec_full,
            "dE_all": dE_all,
        }

    def solve_dimer_cached(
        self,
        c0: np.ndarray,
        c1: np.ndarray,
        r0: float,
        r1: float,
        k_eig: int = 18,
        sigma: float = 1.08,
    ) -> dict[str, object]:
        """Solve and cache a 2-core dimer at exact 3D AKN coordinates."""
        key = (
            (round(float(c0[0]), 4), round(float(c0[1]), 4), round(float(c0[2]), 4), round(float(r0), 4)),
            (round(float(c1[0]), 4), round(float(c1[1]), 4), round(float(c1[2]), 4), round(float(r1), 4)),
        )
        if key in self._dimer_cache:
            return self._dimer_cache[key]
        res = self.solve_cluster_and_baselines([c0, c1], [r0, r1], k_eig=k_eig, sigma=sigma)
        self._dimer_cache[key] = res
        return res

    def solve_hetero_dimer_adaptive(
        self,
        c_a: np.ndarray,
        c_b: np.ndarray,
        r_a: float,
        r_b: float,
    ) -> dict[str, object]:
        """Solve heteronuclear dimer using dual-window shift targeting for bond & antibond."""
        iso_a = self.solve_monomer_cached(c_a, r_a, min_neg_cells=4)
        iso_b = self.solve_monomer_cached(c_b, r_b, min_neg_cells=4)
        e_a, v_a = float(iso_a["E_1s"]), iso_a["v_1s"]  # type: ignore[assignment]
        e_b, v_b = float(iso_b["E_1s"]), iso_b["v_1s"]  # type: ignore[assignment]
        m_c, neg_c = self.cluster_mass_field([c_a, c_b], [r_a, r_b], min_neg_cells=4)

        mv_a = self.M_flat @ v_a
        mv_b = self.M_flat @ v_b
        ev_lo, vec_lo = self.solve_near(m_c, sigma=min(e_a, e_b) - 0.04, k_eig=10)
        ov_lo = (vec_lo.T @ mv_a) ** 2 + (vec_lo.T @ mv_b) ** 2
        i0 = int(np.argmax(ov_lo))
        e0 = float(ev_lo[i0])
        v0 = vec_lo[:, i0]

        # Antibonding: project higher monomer orthogonal to bonding orbital
        v_hi_ref = v_b if e_b >= e_a else v_a
        mv_hi = self.M_flat @ v_hi_ref
        v_perp = v_hi_ref - float(v0 @ mv_hi) * v0
        v_perp /= math.sqrt(max(float(v_perp @ (self.M_flat @ v_perp)), 1e-30))
        mv_perp = self.M_flat @ v_perp

        ev_hi, vec_hi = self.solve_near(m_c, sigma=max(e_a, e_b) + 0.06, k_eig=12)
        ov_hi = (vec_hi.T @ mv_perp) ** 2
        i1 = int(np.argmax(ov_hi))
        e1 = float(ev_hi[i1])
        v1 = vec_hi[:, i1]

        return {
            "m_c": m_c,
            "neg_min": int(min(neg_c)),
            "E_iso_A": e_a,
            "E_iso_B": e_b,
            "E0": e0,
            "E1": e1,
            "v0": v0,
            "v1": v1,
            "ov_bond": float(ov_lo[i0]),
            "ov_anti": float(ov_hi[i1]),
            "dE_cov": e0 - min(e_a, e_b),
        }

    def mulliken_charges(
        self,
        v_real: np.ndarray,
        centers: np.ndarray | list[tuple[float, float, float]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute tie-split Voronoi Mulliken charges ``P_k``, dipole ``<r>``, and ``P_k_01``."""
        ctrs = np.asarray(centers, dtype=np.float64)
        k_cores = len(ctrs)
        w = self.mode_density(v_real)
        w_tot = max(float(np.sum(w)), 1e-30)
        dists = np.linalg.norm(self.pos_all[:, None, :] - ctrs[None, :, :], axis=2)
        d_min = np.min(dists, axis=1, keepdims=True)
        ties = (dists <= d_min + 1e-9).astype(np.float64)
        assign = ties / np.sum(ties, axis=1, keepdims=True)

        p_k = (w @ assign) / w_tot
        n01 = self.N0 + self.N1
        w01_tot = max(float(np.sum(w[:n01])), 1e-30)
        p_k_01 = (w[:n01] @ assign[:n01]) / w01_tot
        dipole_r = (w @ self.pos_all) / w_tot
        return p_k, dipole_r, p_k_01

    def midplane_density_slice(
        self,
        v_real: np.ndarray,
        m_c: np.ndarray,
        z_plane: float = 0.0,
        n_grid: int = 96,
        lim: float = 3.4,
        z_cut: float = 0.72,
        sigma_xy: float = 0.28,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute Gaussian-smoothed 2D density map and ``m_c`` contour field at ``z = z_plane``."""
        xs = np.linspace(-float(lim), float(lim), int(n_grid))
        ys = np.linspace(-float(lim), float(lim), int(n_grid))
        xg, yg = np.meshgrid(xs, ys)

        w = np.maximum(self.mode_density(v_real), 0.0)
        dz = self.pos_all[:, 2] - float(z_plane)
        mask = np.abs(dz) < float(z_cut)
        px, py = self.pos_all[mask, 0], self.pos_all[mask, 1]
        wz = w[mask] * np.exp(-0.5 * (dz[mask] / 0.42) ** 2)
        dx2 = (xg[:, :, None] - px[None, None, :]) ** 2 + (yg[:, :, None] - py[None, None, :]) ** 2
        ker = np.exp(-0.5 * dx2 / (float(sigma_xy) ** 2))
        d_map = np.einsum("ijk,k->ij", ker, wz)
        d_map /= max(float(np.max(d_map)), 1e-30)

        dzc = self.cell_ctr[:, 2] - float(z_plane)
        mc_mask = np.abs(dzc) < 0.95
        cx_p, cy_p = self.cell_ctr[mc_mask, 0], self.cell_ctr[mc_mask, 1]
        dxc2 = (xg[:, :, None] - cx_p[None, None, :]) ** 2 + (yg[:, :, None] - cy_p[None, None, :]) ** 2
        kc = np.exp(-0.5 * dxc2 / (0.42 * 0.42))
        m_map = np.einsum("ijk,k->ij", kc, m_c[mc_mask]) / np.maximum(np.sum(kc, axis=2), 1e-30)
        return xs, ys, d_map, m_map
