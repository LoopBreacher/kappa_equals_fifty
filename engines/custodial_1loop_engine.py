r"""Custodial boson-fermion pairing, cochain SUSY, Pauli-Villars, and theta-tuning engine.

Evaluates 1-loop Lorentz-violating speed shifts on periodic ``AKN 2/1``, ``Cubic 5^3``,
and continuum sharp-3D-cutoff reference integrals (``C1-C4``), importing
``engines.preferred_frame_loop_akn`` read-only. Strictly zero FFT imports or calls.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.preferred_frame_loop_akn import (  # noqa: E402
    E2_QED,
    EXACT_COLLINS_QED,
    EXACT_COLLINS_YUK,
    PeriodicBlochCubic,
    PeriodicBlochWhitneyAKN,
    _element_whitney_mats,
    _eval_cont_dc2_qed,
    _eval_cont_dc2_yuk,
    _unique_mp3_twists,
    continuum_1loop_shifts,
    deflated_chiral_svd,
    eval_qed_bubble_cont,
    eval_yuk_bubble_cont,
    get_six_qed_geometries,
)

EXACT_SQED: float = 1.0 / (240.0 * math.pi ** 2)
EXACT_N1_SQED: float = 1.0 / (24.0 * math.pi ** 2)
EXACT_WZ_MAJ: float = 1.0 / (48.0 * math.pi ** 2)
EXACT_YM_FEYN: float = 7.0 / (480.0 * math.pi ** 2)
_REF_FUNCS = (_element_whitney_mats, eval_qed_bubble_cont, eval_yuk_bubble_cont)


# ---------------------------------------------------------------------------
# Exact Continuum Sharp 3D Spatial Cutoff References (Exp C1 & C4)
# ---------------------------------------------------------------------------
def _radial_gl_grid(lam_over_m: float, n_k: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u_max = math.asinh(float(lam_over_m))
    xi, wi = np.polynomial.legendre.leggauss(n_k)
    u = 0.5 * u_max * (xi + 1.0)
    du = 0.5 * u_max * wi
    r = np.sinh(u)
    dr = np.cosh(u) * du
    w_r = (r * r * dr) / (2.0 * math.pi ** 2)
    E = np.sqrt(r * r + 1.0)
    return r, w_r, E


def continuum_sqed_and_ym_shifts(
    lam_over_m: float = 80.0,
    n_k: int = 200,
    n_mu: int = 16,
    dp: float = 1e-4,
) -> dict[str, float]:
    """Compute sharp 3D spatial cutoff 1-loop shifts for Spinor QED, Scalar QED, SQED, and YM."""
    dc2_yuk, dc2_qed = continuum_1loop_shifts(lam_over_m, eta=None, n_k=n_k)
    r, w_r, E = _radial_gl_grid(lam_over_m, n_k=n_k)
    dc2_sqed_an = float(np.sum(w_r * (r * r / (24.0 * E ** 7))))

    xm, wm = np.polynomial.legendre.leggauss(n_mu)
    R = r[:, None]
    MU = xm[None, :]
    kz = R * MU
    kx2 = 0.5 * (R * R) * (1.0 - MU * MU)

    def _ym_and_sqed_pi(p4: float, pz: float) -> tuple[float, float]:
        Ep = np.sqrt(R * R + kz * pz + 0.25 * pz * pz + 1.0)
        Em = np.sqrt(R * R - kz * pz + 0.25 * pz * pz + 1.0)
        I0 = (Ep + Em) / (2.0 * Ep * Em * ((Ep + Em) ** 2 + p4 * p4))
        I2 = 0.25 * (1.0 / Ep + 1.0 / Em) - (0.5 * (Ep * Ep + Em * Em) + 0.25 * p4 * p4) * I0
        # Feynman-gauge YM (C_A = 1, IR regulator m = 1): gluon + complex ghost
        v_ym = -(I2 + (R * R + 2.25 * (p4 * p4 + pz * pz) + 5.0 * kx2) * I0) + 1.0 * kx2 * I0
        v_sq = -4.0 * kx2 * I0
        pi_ym = float(np.sum(w_r * (0.5 * (v_ym @ wm))))
        pi_sq = float(np.sum(w_r * (0.5 * (v_sq @ wm))))
        return pi_ym, pi_sq

    y0, s0 = _ym_and_sqed_pi(0.0, 0.0)
    yp, sp = _ym_and_sqed_pi(dp, 0.0)
    ym_, sm_ = _ym_and_sqed_pi(-dp, 0.0)
    yqp, sqp = _ym_and_sqed_pi(0.0, dp)
    yqm, sqm = _ym_and_sqed_pi(0.0, -dp)

    Z4_ym = (yp + ym_ - 2.0 * y0) / (2.0 * dp * dp)
    Zq_ym = (yqp + yqm - 2.0 * y0) / (2.0 * dp * dp)
    Z4_sq = (sp + sm_ - 2.0 * s0) / (2.0 * dp * dp)
    Zq_sq = (sqp + sqm - 2.0 * s0) / (2.0 * dp * dp)

    dc2_sqed_num = Zq_sq - Z4_sq
    dc2_ym = Zq_ym - Z4_ym
    dc2_n1_sqed = dc2_qed + 2.0 * dc2_sqed_an

    return {
        "lam_over_m": float(lam_over_m),
        "dc2_spinor_qed": float(dc2_qed),
        "err_spinor_qed": abs(float(dc2_qed) - EXACT_COLLINS_QED),
        "dc2_scalar_qed": dc2_sqed_an,
        "dc2_scalar_qed_num": dc2_sqed_num,
        "err_scalar_qed": abs(float(dc2_sqed_an) - EXACT_SQED),
        "dc2_n1_sqed": float(dc2_n1_sqed),
        "err_n1_sqed": abs(float(dc2_n1_sqed) - EXACT_N1_SQED),
        "dc2_yukawa_scalar": float(dc2_yuk),
        "err_yukawa_scalar": abs(float(dc2_yuk) - EXACT_COLLINS_YUK),
        "dc2_wz_majorana": 0.5 * float(dc2_yuk),
        "Z4_ym": float(Z4_ym),
        "Zq_ym": float(Zq_ym),
        "dc2_ym": float(dc2_ym),
        "Z4_ym_over_Z4_sqed": float(Z4_ym / Z4_sq),
    }


def eval_continuum_fermion_shift(
    alpha: float,
    m_bos: float = 1.0,
    lam_over_m: float = 80.0,
    n_k: int = 200,
    n_mu: int = 16,
    dp: float = 1e-4,
) -> dict[str, float]:
    """Evaluate routing-dependent sharp 3D cutoff 1-loop fermion speed shift (Yukawa & 2x QED)."""
    r, w_r, E = _radial_gl_grid(lam_over_m, n_k=n_k)
    Eb = np.sqrt(r * r + m_bos * m_bos)
    sigma_4 = float(np.sum(w_r * (1.0 / (2.0 * Eb * (E + Eb) ** 2))))

    xm, wm = np.polynomial.legendre.leggauss(n_mu)
    R = r[:, None]
    MU = xm[None, :]
    kz = R * MU

    def _iz(pz: float) -> float:
        k1z = kz + alpha * pz
        E1 = np.sqrt(R * R + 2.0 * alpha * kz * pz + (alpha * pz) ** 2 + 1.0)
        E2 = np.sqrt(R * R - 2.0 * (1.0 - alpha) * kz * pz + ((1.0 - alpha) * pz) ** 2 + m_bos * m_bos)
        val = k1z / (2.0 * E1 * E2 * (E1 + E2))
        return float(np.sum(w_r * (0.5 * (val @ wm))))

    sigma_q = (_iz(dp) - _iz(-dp)) / (2.0 * dp)
    dc2_f_yuk = 2.0 * (sigma_q - sigma_4)
    return {
        "alpha": float(alpha),
        "sigma_4": sigma_4,
        "sigma_q": sigma_q,
        "dc2_f_yukawa": float(dc2_f_yuk),
        "dc2_f_qed_feyn": float(2.0 * dc2_f_yuk),
    }


def continuum_multisector_table(lam_over_m: float = 80.0) -> tuple[list[dict[str, object]], dict[str, float]]:
    """Build unified Exp C4 continuum sharp 3D cutoff multi-sector speed-shift table."""
    cs = continuum_sqed_and_ym_shifts(lam_over_m=lam_over_m)
    f0 = eval_continuum_fermion_shift(0.0, m_bos=1.0, lam_over_m=lam_over_m)
    f05 = eval_continuum_fermion_shift(0.5, m_bos=1.0, lam_over_m=lam_over_m)
    f1 = eval_continuum_fermion_shift(1.0, m_bos=1.0, lam_over_m=lam_over_m)

    rows: list[dict[str, object]] = [
        {"sector": "photon", "model": "Dirac_QED", "routing_alpha": 0.5, "Z4_or_S4": 0.0, "Zq_or_Sq": 0.0, "dc2_over_g2": cs["dc2_spinor_qed"], "exact_limit": EXACT_COLLINS_QED, "mismatch_vs_sym_fermion": cs["dc2_spinor_qed"]},
        {"sector": "photon", "model": "Scalar_QED_1c", "routing_alpha": 0.5, "Z4_or_S4": 0.0, "Zq_or_Sq": 0.0, "dc2_over_g2": cs["dc2_scalar_qed"], "exact_limit": EXACT_SQED, "mismatch_vs_sym_fermion": cs["dc2_scalar_qed"]},
        {"sector": "photon", "model": "N1_SQED_1D_2S", "routing_alpha": 0.5, "Z4_or_S4": 0.0, "Zq_or_Sq": 0.0, "dc2_over_g2": cs["dc2_n1_sqed"], "exact_limit": EXACT_N1_SQED, "mismatch_vs_sym_fermion": cs["dc2_n1_sqed"]},
        {"sector": "gluon", "model": "YM_Feynman_CA1", "routing_alpha": 0.5, "Z4_or_S4": cs["Z4_ym"], "Zq_or_Sq": cs["Zq_ym"], "dc2_over_g2": cs["dc2_ym"], "exact_limit": EXACT_YM_FEYN, "mismatch_vs_sym_fermion": cs["dc2_ym"]},
        {"sector": "scalar", "model": "Dirac_Yukawa", "routing_alpha": 0.5, "Z4_or_S4": 0.0, "Zq_or_Sq": 0.0, "dc2_over_g2": cs["dc2_yukawa_scalar"], "exact_limit": EXACT_COLLINS_YUK, "mismatch_vs_sym_fermion": cs["dc2_yukawa_scalar"] - f05["dc2_f_yukawa"]},
        {"sector": "scalar", "model": "Wess_Zumino_Maj", "routing_alpha": 0.5, "Z4_or_S4": 0.0, "Zq_or_Sq": 0.0, "dc2_over_g2": cs["dc2_wz_majorana"], "exact_limit": EXACT_WZ_MAJ, "mismatch_vs_sym_fermion": cs["dc2_wz_majorana"] - f05["dc2_f_yukawa"]},
        {"sector": "fermion", "model": "Yukawa_Fermion", "routing_alpha": 0.0, "Z4_or_S4": f0["sigma_4"], "Zq_or_Sq": f0["sigma_q"], "dc2_over_g2": f0["dc2_f_yukawa"], "exact_limit": -EXACT_N1_SQED, "mismatch_vs_sym_fermion": cs["dc2_yukawa_scalar"] - f0["dc2_f_yukawa"]},
        {"sector": "fermion", "model": "Yukawa_Fermion", "routing_alpha": 0.5, "Z4_or_S4": f05["sigma_4"], "Zq_or_Sq": f05["sigma_q"], "dc2_over_g2": f05["dc2_f_yukawa"], "exact_limit": 0.0, "mismatch_vs_sym_fermion": cs["dc2_yukawa_scalar"] - f05["dc2_f_yukawa"]},
        {"sector": "fermion", "model": "Yukawa_Fermion", "routing_alpha": 1.0, "Z4_or_S4": f1["sigma_4"], "Zq_or_Sq": f1["sigma_q"], "dc2_over_g2": f1["dc2_f_yukawa"], "exact_limit": EXACT_N1_SQED, "mismatch_vs_sym_fermion": cs["dc2_yukawa_scalar"] - f1["dc2_f_yukawa"]},
        {"sector": "fermion", "model": "QED_Feynman_Ferm", "routing_alpha": 0.0, "Z4_or_S4": 2.0 * f0["sigma_4"], "Zq_or_Sq": 2.0 * f0["sigma_q"], "dc2_over_g2": f0["dc2_f_qed_feyn"], "exact_limit": -2.0 * EXACT_N1_SQED, "mismatch_vs_sym_fermion": cs["dc2_spinor_qed"] - f0["dc2_f_qed_feyn"]},
        {"sector": "fermion", "model": "QED_Feynman_Ferm", "routing_alpha": 0.5, "Z4_or_S4": 2.0 * f05["sigma_4"], "Zq_or_Sq": 2.0 * f05["sigma_q"], "dc2_over_g2": f05["dc2_f_qed_feyn"], "exact_limit": 0.0, "mismatch_vs_sym_fermion": cs["dc2_spinor_qed"] - f05["dc2_f_qed_feyn"]},
        {"sector": "fermion", "model": "QED_Feynman_Ferm", "routing_alpha": 1.0, "Z4_or_S4": 2.0 * f1["sigma_4"], "Zq_or_Sq": 2.0 * f1["sigma_q"], "dc2_over_g2": f1["dc2_f_qed_feyn"], "exact_limit": 2.0 * EXACT_N1_SQED, "mismatch_vs_sym_fermion": cs["dc2_spinor_qed"] - f1["dc2_f_qed_feyn"]},
    ]
    return rows, cs


# ---------------------------------------------------------------------------
# Cached theta-Interpolated Bloch Engine (AKN 2/1 & Cubic 5^3)
# ---------------------------------------------------------------------------
_XI_V: np.ndarray = np.array(
    [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]],
    dtype=np.float64,
)
_M1_1D: np.ndarray = np.array([[1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0]], dtype=np.float64)
_M0_REF: np.ndarray = np.kron(np.kron(_M1_1D, _M1_1D), _M1_1D)


class ThetaBlochLattice:
    """Unified theta-interpolated Bloch-twisted cochain lattice for ``AKN 2/1`` and ``Cubic 5^3``."""

    def __init__(
        self,
        lattice: str,
        geoms: tuple[str, ...] = ("q001_E100",),
        dq: float = 1e-3,
        dw: float = 1e-3,
        h_j: float = 1e-5,
    ) -> None:
        self.lattice = lattice
        self.dq = float(dq)
        self.dw = float(dw)
        self.h_j = float(h_j)
        self.twists = _unique_mp3_twists()

        all_geoms = {g[0]: (g[1], g[2]) for g in get_six_qed_geometries()}
        self.geoms = {name: all_geoms[name] for name in geoms}

        if lattice == "akn21":
            self.cx: PeriodicBlochWhitneyAKN | PeriodicBlochCubic = PeriodicBlochWhitneyAKN(1, 2)
            cx = self.cx
            vols = 1.0 / (cx._s3_ph ** 2)
            e0, e1, e2, e3 = cx.cell_en[:, 0], cx.cell_en[:, 1], cx.cell_en[:, 2], cx.cell_en[:, 3]
            cell_vn = np.column_stack(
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
            )
            self._s0_diag = np.bincount(cell_vn.ravel(), weights=np.repeat(0.125 * vols, 8), minlength=cx.N0)
            self._D0 = np.diag(self._s0_diag).astype(np.complex128)
            ii, jj = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
            f0_idx, f0_dx, f0_val = [], [], []
            for cid in range(cx.N3):
                a, b, c = int(cx.cell_abc[cid, 0]), int(cx.cell_abc[cid, 1]), int(cx.cell_abc[cid, 2])
                E = np.column_stack([cx.b_par[:, a], cx.b_par[:, b], cx.b_par[:, c]])
                xv = _XI_V @ E.T
                dx_v = xv[:, None, :] - xv[None, :, :]
                vn = cell_vn[cid]
                f0_idx.append(vn[ii].ravel().astype(np.int64) * cx.N0 + vn[jj].ravel().astype(np.int64))
                f0_dx.append(dx_v[ii, jj].reshape(-1, 3))
                f0_val.append((vols[cid] * _M0_REF).ravel())
            self._f0_idx = np.ascontiguousarray(np.concatenate(f0_idx), dtype=np.int64)
            self._f0_dx = np.ascontiguousarray(np.vstack(f0_dx), dtype=np.float64)
            self._f0_val = np.ascontiguousarray(np.concatenate(f0_val), dtype=np.float64)
        elif lattice == "cubic5":
            self.cx = PeriodicBlochCubic(5, whitney=True)
            self._s0_diag = np.ones(self.cx.N0, dtype=np.float64)
            self._D0 = np.eye(self.cx.N0, dtype=np.complex128)
            self._f0_idx = np.empty(0, dtype=np.int64)
            self._f0_dx = np.empty((0, 3), dtype=np.float64)
            self._f0_val = np.empty(0, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported lattice: {lattice!r}")

        self.V_tot = float(self.cx.V_tot)
        self.N0 = int(self.cx.N0)
        self.N1 = int(self.cx.N1)
        self.N2 = int(self.cx.N2)
        self.N3 = int(self.cx.N3)

        self._entry_cache: dict[tuple[float, float, float], dict[str, np.ndarray]] = {}
        self._precompute_cache()

    def _build_m0_cons(self, qv: np.ndarray) -> np.ndarray:
        if self.lattice == "akn21":
            ph = self._f0_dx @ qv
            M0c = (
                np.bincount(self._f0_idx, weights=self._f0_val * np.cos(ph), minlength=self.N0 * self.N0)
                + 1j * np.bincount(self._f0_idx, weights=self._f0_val * np.sin(ph), minlength=self.N0 * self.N0)
            ).reshape(self.N0, self.N0)
            return 0.5 * (M0c + M0c.conj().T)
        cx: PeriodicBlochCubic = self.cx  # type: ignore[assignment]
        Mx, _ = cx._mass_1d(cx._px, cx._mx, float(qv[0]))
        My, _ = cx._mass_1d(cx._py, cx._my, float(qv[1]))
        Mz, _ = cx._mass_1d(cx._pz, cx._mz, float(qv[2]))
        M0c = Mx @ My @ Mz
        return 0.5 * (M0c + M0c.conj().T)

    def _get_entry(self, q_vec: np.ndarray) -> dict[str, np.ndarray]:
        qv = np.asarray(q_vec, dtype=np.float64)
        key = (float(qv[0]), float(qv[1]), float(qv[2]))
        if key in self._entry_cache:
            return self._entry_cache[key]
        d0, _, _, _, td1, td2, M1, _ = self.cx.build_raw_cochain_matrices(qv)
        w1, v1 = eigh(M1, check_finite=False)
        M1p = (v1 * np.sqrt(w1)) @ v1.conj().T
        M0_cons = self._build_m0_cons(qv)
        K0 = d0.conj().T @ (M1 @ d0)
        K0 = 0.5 * (K0 + K0.conj().T)
        ent = {
            "M1p_d0": M1p @ d0,
            "td1_neg_H": -td1.conj().T,
            "td2": td2,
            "M0_cons": M0_cons,
            "K0": K0,
        }
        self._entry_cache[key] = ent
        return ent

    def _precompute_cache(self) -> None:
        self._get_entry(np.zeros(3, dtype=np.float64))
        self._get_entry(np.array([2.0 * math.pi / self.cx.L_box, 0.0, 0.0], dtype=np.float64))
        for t, _ in self.twists:
            kb = (2.0 * math.pi / (3.0 * self.cx.L_box)) * np.array(t, dtype=np.float64)
            self._get_entry(kb)
            for qh, eh in self.geoms.values():
                self._get_entry(kb + 0.5 * self.dq * qh)
                self._get_entry(kb - 0.5 * self.dq * qh)
                self._get_entry(kb + self.h_j * eh)
                self._get_entry(kb - self.h_j * eh)

    def _m0_inv_sqrt(self, ent: dict[str, np.ndarray], theta: float) -> np.ndarray:
        if theta == 0.0:
            return np.diag(1.0 / np.sqrt(self._s0_diag)).astype(np.complex128)
        M0 = (1.0 - theta) * self._D0 + theta * ent["M0_cons"]
        M0 = 0.5 * (M0 + M0.conj().T)
        w0, v0 = eigh(M0, check_finite=False)
        return (v0 / np.sqrt(w0)) @ v0.conj().T

    def _A0_from_entry(self, ent: dict[str, np.ndarray], theta: float) -> np.ndarray:
        M0m = self._m0_inv_sqrt(ent, theta)
        A0 = M0m @ ent["K0"] @ M0m
        return 0.5 * (A0 + A0.conj().T)

    def _B_from_entry(self, ent: dict[str, np.ndarray], theta: float) -> np.ndarray:
        M0m = self._m0_inv_sqrt(ent, theta)
        B = np.zeros((self.N1 + self.N3, self.N0 + self.N2), dtype=np.complex128)
        B[: self.N1, : self.N0] = ent["M1p_d0"] @ M0m
        B[: self.N1, self.N0 :] = ent["td1_neg_H"]
        B[self.N1 :, self.N0 :] = ent["td2"]
        return B

    def verify_theta_invariants(self, thetas: tuple[float, ...] = (0.0, 0.5, 1.0)) -> dict[str, float]:
        q0 = np.zeros(3, dtype=np.float64)
        qG = np.array([2.0 * math.pi / self.cx.L_box, 0.0, 0.0], dtype=np.float64)
        e0 = self._get_entry(q0)
        eG = self._get_entry(qG)
        qh, eh = next(iter(self.geoms.values()))
        t0 = (2.0 * math.pi / (3.0 * self.cx.L_box)) * np.array([1.0, 0.0, 0.0], dtype=np.float64)
        ep = self._get_entry(t0 + self.h_j * eh)
        em = self._get_entry(t0 - self.h_j * eh)
        max_bloch_b = 0.0
        max_bloch_a = 0.0
        max_herm_a = 0.0
        max_herm_j = 0.0
        for th in thetas:
            A0 = self._A0_from_entry(e0, th)
            AG = self._A0_from_entry(eG, th)
            la0 = eigh(A0, eigvals_only=True, check_finite=False)
            laG = eigh(AG, eigvals_only=True, check_finite=False)
            denom_a = max(1.0, float(np.max(np.abs(la0))))
            max_bloch_a = max(max_bloch_a, float(np.max(np.abs(laG - la0)) / denom_a))
            max_herm_a = max(max_herm_a, float(np.max(np.abs(A0 - A0.conj().T))))

            J0 = (self._A0_from_entry(ep, th) - self._A0_from_entry(em, th)) / (2.0 * self.h_j)
            max_herm_j = max(max_herm_j, float(np.max(np.abs(J0 - J0.conj().T)) / max(float(np.max(np.abs(J0))), 1e-30)))

            _, s0, _ = deflated_chiral_svd(self._B_from_entry(e0, th))
            _, sG, _ = deflated_chiral_svd(self._B_from_entry(eG, th))
            max_bloch_b = max(max_bloch_b, float(np.max(np.abs(np.sort(sG) - np.sort(s0)))))
        return {
            "max_bloch_A0": max_bloch_a,
            "max_bloch_B": max_bloch_b,
            "max_herm_A0": max_herm_a,
            "max_herm_J0": max_herm_j,
        }

    def eval_scalar_qed(self, theta: float, m_val: float = 0.60, geom: str = "q001_E100") -> float:
        """Exact 3^3 Monkhorst-Pack 0-form complex scalar QED shift ``delta c^2 / e^2``."""
        qh, eh = self.geoms[geom]
        dq, dw, h = self.dq, self.dw, self.h_j
        tot = 0.0
        for t, wt in self.twists:
            kb = (2.0 * math.pi / (3.0 * self.cx.L_box)) * np.array(t, dtype=np.float64)
            A0 = self._A0_from_entry(self._get_entry(kb), theta)
            Ap = self._A0_from_entry(self._get_entry(kb + 0.5 * dq * qh), theta)
            Am = self._A0_from_entry(self._get_entry(kb - 0.5 * dq * qh), theta)
            J = (
                self._A0_from_entry(self._get_entry(kb + h * eh), theta)
                - self._A0_from_entry(self._get_entry(kb - h * eh), theta)
            ) / (2.0 * h)
            l0, U0 = eigh(A0, check_finite=False)
            lp, Up = eigh(Ap, check_finite=False)
            lm, Um = eigh(Am, check_finite=False)
            E0 = np.sqrt(np.maximum(l0, 0.0) + m_val * m_val)
            Ep = np.sqrt(np.maximum(lp, 0.0) + m_val * m_val)
            Em = np.sqrt(np.maximum(lm, 0.0) + m_val * m_val)

            def _bub(Ea: np.ndarray, Ua: np.ndarray, Eb: np.ndarray, Ub: np.ndarray, p4: float) -> float:
                M = Ua.conj().T @ (J @ Ub)
                S = Ea[:, None] + Eb[None, :]
                ker = S / (2.0 * Ea[:, None] * Eb[None, :] * (S * S + p4 * p4))
                return -float(np.sum(np.real(M.conj() * M) * ker)) / self.V_tot

            p0 = _bub(E0, U0, E0, U0, 0.0)
            pw = _bub(E0, U0, E0, U0, dw)
            pqp = _bub(Em, Um, Ep, Up, 0.0)
            pqm = _bub(Ep, Up, Em, Um, 0.0)
            tot += (wt / 27.0) * ((pqp + pqm - 2.0 * p0) / (2.0 * dq * dq) - (pw - p0) / (dw * dw))
        return float(tot)

    def eval_kd_and_cochain(
        self,
        theta: float,
        masses: tuple[float, ...] = (0.60,),
        geom: str = "q001_E100",
        with_cochain: bool = False,
    ) -> dict[str, object]:
        """Single-pass SVD evaluation of KD QED, KD Yukawa, and optional Cochain-Boson partner."""
        qh, eh = self.geoms[geom]
        dq, dw, h = self.dq, self.dw, self.h_j
        qed_map = {float(m): 0.0 for m in masses}
        yuk_map = {float(m): 0.0 for m in masses}
        cb_raw_map = {float(m): 0.0 for m in masses}
        evac_f_map = {float(m): 0.0 for m in masses}
        evac_b_map = {float(m): 0.0 for m in masses}

        for t, wt in self.twists:
            wf = wt / 27.0
            kb = (2.0 * math.pi / (3.0 * self.cx.L_box)) * np.array(t, dtype=np.float64)
            B0 = self._B_from_entry(self._get_entry(kb), theta)
            Bp = self._B_from_entry(self._get_entry(kb + 0.5 * dq * qh), theta)
            Bm = self._B_from_entry(self._get_entry(kb - 0.5 * dq * qh), theta)
            dB = (
                self._B_from_entry(self._get_entry(kb + h * eh), theta)
                - self._B_from_entry(self._get_entry(kb - h * eh), theta)
            ) / (2.0 * h)

            U0, s0, V0 = deflated_chiral_svd(B0)
            Up, sp, Vp = deflated_chiral_svd(Bp)
            Um, sm, Vm = deflated_chiral_svd(Bm)

            if with_cochain:
                Je = dB.conj().T @ B0 + B0.conj().T @ dB
                Jo = dB @ B0.conj().T + B0 @ dB.conj().T
                Me00 = V0.conj().T @ (Je @ V0)
                Mo00 = U0.conj().T @ (Jo @ U0)
                w00_sq = np.real(Me00.conj() * Me00) + np.real(Mo00.conj() * Mo00)
                Memp = Vm.conj().T @ (Je @ Vp)
                Momp = Um.conj().T @ (Jo @ Up)
                wmp_sq = np.real(Memp.conj() * Memp) + np.real(Momp.conj() * Momp)
                Mepm = Vp.conj().T @ (Je @ Vm)
                Mopm = Up.conj().T @ (Jo @ Um)
                wpm_sq = np.real(Mepm.conj() * Mepm) + np.real(Mopm.conj() * Mopm)

            for m_val in masses:
                mf = float(m_val)
                qed_map[mf] += wf * _eval_cont_dc2_qed(U0, s0, V0, Um, sm, Vm, Up, sp, Vp, dB, mf, self.V_tot, dq, dw)
                yuk_map[mf] += wf * _eval_cont_dc2_yuk(U0, s0, V0, Um, sm, Vm, Up, sp, Vp, mf, self.V_tot, dq, dw)
                if with_cochain:
                    E0 = np.sqrt(s0 * s0 + mf * mf)
                    Ep = np.sqrt(sp * sp + mf * mf)
                    Em = np.sqrt(sm * sm + mf * mf)
                    evac_f_map[mf] -= wf * float(np.sum(E0))
                    evac_b_map[mf] += wf * float(np.sum(E0))

                    def _cb_ker(Ea: np.ndarray, Eb: np.ndarray, wsq: np.ndarray, p4: float) -> float:
                        S = Ea[:, None] + Eb[None, :]
                        return -float(np.sum(wsq * S / (2.0 * Ea[:, None] * Eb[None, :] * (S * S + p4 * p4)))) / self.V_tot

                    p0 = _cb_ker(E0, E0, w00_sq, 0.0)
                    pw = _cb_ker(E0, E0, w00_sq, dw)
                    pqp = _cb_ker(Em, Ep, wmp_sq, 0.0)
                    pqm = _cb_ker(Ep, Em, wpm_sq, 0.0)
                    cb_raw_map[mf] += wf * ((pqp + pqm - 2.0 * p0) / (2.0 * dq * dq) - (pw - p0) / (dw * dw))

        return {
            "dc2_kd_qed_2flav": qed_map,
            "dc2_kd_yuk_2flav": yuk_map,
            "dc2_cb_raw_8": cb_raw_map,
            "dc2_cb_1flav": {m: 0.25 * v for m, v in cb_raw_map.items()},
            "dc2_cb_2flav": {m: 0.50 * v for m, v in cb_raw_map.items()},
            "E_vac_F": evac_f_map,
            "E_vac_B": evac_b_map,
        }


def eval_scalar_qed_bloch(lat: ThetaBlochLattice, theta: float, m_val: float = 0.60, geom: str = "q001_E100") -> float:
    return lat.eval_scalar_qed(theta=theta, m_val=m_val, geom=geom)


def build_theta_kd_B_and_grad(
    lat: ThetaBlochLattice, theta: float, q_vec: np.ndarray, e_hat: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    qv = np.asarray(q_vec, dtype=np.float64)
    eh = np.asarray(e_hat, dtype=np.float64)
    B0 = lat._B_from_entry(lat._get_entry(qv), theta)
    dB = (
        lat._B_from_entry(lat._get_entry(qv + lat.h_j * eh), theta)
        - lat._B_from_entry(lat._get_entry(qv - lat.h_j * eh), theta)
    ) / (2.0 * lat.h_j)
    return B0, dB


__all__ = [
    "E2_QED",
    "EXACT_COLLINS_QED",
    "EXACT_COLLINS_YUK",
    "EXACT_N1_SQED",
    "EXACT_SQED",
    "EXACT_WZ_MAJ",
    "EXACT_YM_FEYN",
    "ThetaBlochLattice",
    "build_theta_kd_B_and_grad",
    "continuum_multisector_table",
    "continuum_sqed_and_ym_shifts",
    "eval_continuum_fermion_shift",
    "eval_scalar_qed_bloch",
]
