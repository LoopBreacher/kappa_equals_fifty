r"""Phase 11C engine: Non-Abelian SU(2) & discrete binary icosahedral I* gauge-fermion sector.

Scope note: The minimum nonzero plaquette Wilson action 1 - phi/2 = 0.190983
is the finite-subgroup hardware discretization gap (discrete I* plaquette
action gap) of the 120-element binary icosahedral group I* \subset SU(2),
NOT a continuum Yang-Mills mass gap.
"""

from __future__ import annotations

from collections.abc import Callable
import itertools

import numpy as np

from core.cochain_akn import AKNCochainComplex
from core.constants import PHI


def build_binary_icosahedral_group() -> np.ndarray:
    """Return exact normalized ``(120, 4)`` unit quaternions of the binary icosahedral group I*."""
    inv_2phi = 0.5 / PHI
    half_phi = 0.5 * PHI
    raw: dict[tuple[float, ...], np.ndarray] = {}

    def add_q(vals: list[float] | tuple[float, ...] | np.ndarray) -> None:
        q = np.asarray(vals, dtype=np.float64)
        q = q / float(np.linalg.norm(q))
        key = tuple(np.round(q, 6).tolist())
        if key not in raw:
            raw[key] = q

    for i in range(4):
        for sgn in (-1.0, 1.0):
            vec = np.zeros(4, dtype=np.float64)
            vec[i] = sgn
            add_q(vec)

    for signs in itertools.product((-0.5, 0.5), repeat=4):
        add_q(signs)

    even_perms: list[tuple[int, ...]] = []
    for perm in itertools.permutations(range(4)):
        inversions = sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j])
        if inversions % 2 == 0:
            even_perms.append(perm)

    for perm in even_perms:
        for s1, s2, s3 in itertools.product((-1.0, 1.0), repeat=3):
            base = (0.0, s1 * 0.5, s2 * half_phi, s3 * inv_2phi)
            add_q((base[perm[0]], base[perm[1]], base[perm[2]], base[perm[3]]))

    return np.ascontiguousarray(list(raw.values()), dtype=np.float64)


def quat_to_su2(q: np.ndarray) -> np.ndarray:
    """Map unit quaternions ``(w, x, y, z)`` isomorphically to ``SU(2)`` 2x2 matrices."""
    qa = np.asarray(q, dtype=np.float64)
    w, x, y, z = qa[..., 0], qa[..., 1], qa[..., 2], qa[..., 3]
    out = np.empty(qa.shape[:-1] + (2, 2), dtype=np.complex128)
    out[..., 0, 0] = w - 1j * z
    out[..., 0, 1] = -y - 1j * x
    out[..., 1, 0] = y - 1j * x
    out[..., 1, 1] = w + 1j * z
    return out


def su2_exp(a_vec: np.ndarray) -> np.ndarray:
    """Evaluate exact ``exp(-i (a . sigma) / 2)`` in ``SU(2)`` from 3-vectors ``a``."""
    av = np.asarray(a_vec, dtype=np.float64)
    norm = np.linalg.norm(av, axis=-1)
    half = 0.5 * norm
    safe_n = np.where(norm > 1e-12, norm, 1.0)
    fac = np.where(norm > 1e-12, np.sin(half) / safe_n, 0.5 - (norm * norm) / 48.0)
    q = np.empty(av.shape[:-1] + (4,), dtype=np.float64)
    q[..., 0] = np.cos(half)
    q[..., 1:] = fac[..., None] * av
    return quat_to_su2(q)


def random_su2(rng: np.random.Generator, n: int) -> np.ndarray:
    """Draw ``n`` Haar-uniform random ``SU(2)`` link matrices."""
    q = rng.standard_normal((n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return quat_to_su2(q)


def spin_expect(psi: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float, float]:
    """Compute normalized Pauli expectation ``(<sigma_x>, <sigma_y>, <sigma_z>)``."""
    p = psi if mask is None else psi[mask]
    u = p[:, 0]
    d = p[:, 1]
    nrm = float(np.sum(np.abs(u) ** 2 + np.abs(d) ** 2))
    if nrm <= 1e-30:
        return (0.0, 0.0, 0.0)
    ud = np.vdot(u, d)
    sx = 2.0 * float(np.real(ud)) / nrm
    sy = 2.0 * float(np.imag(ud)) / nrm
    sz = float(np.sum(np.abs(u) ** 2 - np.abs(d) ** 2)) / nrm
    return (sx, sy, sz)


def _scatter_add_c2(idx: np.ndarray, vals: np.ndarray, n: int) -> np.ndarray:
    """Scatter-accumulate ``(K, 2)`` complex doublet values into ``(n, 2)`` target."""
    out = np.empty((n, 2), dtype=np.complex128)
    out[:, 0] = np.bincount(idx, weights=vals[:, 0].real, minlength=n) + 1j * np.bincount(
        idx, weights=vals[:, 0].imag, minlength=n
    )
    out[:, 1] = np.bincount(idx, weights=vals[:, 1].real, minlength=n) + 1j * np.bincount(
        idx, weights=vals[:, 1].imag, minlength=n
    )
    return out


def _matvec2(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Apply batched ``(N, 2, 2)`` matrices to ``(N, 2)`` spinors."""
    out = np.empty_like(vec)
    out[:, 0] = mat[:, 0, 0] * vec[:, 0] + mat[:, 0, 1] * vec[:, 1]
    out[:, 1] = mat[:, 1, 0] * vec[:, 0] + mat[:, 1, 1] * vec[:, 1]
    return out


def _matvec2_h(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Apply adjoints of batched ``(N, 2, 2)`` matrices to ``(N, 2)`` spinors."""
    out = np.empty_like(vec)
    out[:, 0] = np.conj(mat[:, 0, 0]) * vec[:, 0] + np.conj(mat[:, 1, 0]) * vec[:, 1]
    out[:, 1] = np.conj(mat[:, 0, 1]) * vec[:, 0] + np.conj(mat[:, 1, 1]) * vec[:, 1]
    return out


def _matmul2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Batched 2x2 matrix multiplication ``A @ B``."""
    return np.einsum("nij,njk->nik", a, b)


def _dag2(a: np.ndarray) -> np.ndarray:
    """Batched Hermitian conjugate of ``(..., 2, 2)`` arrays."""
    return np.conj(np.swapaxes(a, -1, -2))


def _r2_score(y: np.ndarray, y_model: np.ndarray) -> float:
    """Compute coefficient of determination R^2."""
    ss_res = float(np.sum((y - y_model) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-30)


class NonAbelianSU2KDEngine:
    r"""Matrix-free vectorized ``SU(2)`` & ``I*`` Kahler-Dirac gauge engine on ``AKNCochainComplex``.

    Couples 1-cochain non-Abelian link variables $U_e \in SU(2)$ (or $\mathcal{I}^* \subset SU(2)$)
    to Kahler-Dirac fermion doublets $\Psi \in (C^0 \oplus C^1 \oplus C^2 \oplus C^3) \otimes \mathbb{C}^2$
    with zero FFTs and zero periodic cubic grids.
    """

    def __init__(self, cx: AKNCochainComplex) -> None:
        self.cx: AKNCochainComplex = cx
        self.N0: int = cx.N0
        self.N1: int = cx.N1
        self.N2: int = cx.N2
        self.N3: int = cx.N3
        self.N_tot: int = self.N0 + self.N1 + self.N2 + self.N3

        self.s0h: np.ndarray = np.sqrt(cx.star0)
        self.s0ih: np.ndarray = 1.0 / self.s0h
        self.s1h: np.ndarray = np.sqrt(cx.star1)
        self.s1ih: np.ndarray = 1.0 / self.s1h
        self.s2h: np.ndarray = np.sqrt(cx.star2)
        self.s2ih: np.ndarray = 1.0 / self.s2h
        self.s3h: np.ndarray = np.sqrt(cx.star3)

        self.gamma: np.ndarray = np.ascontiguousarray(
            np.concatenate(
                [
                    np.ones(self.N0, dtype=np.float64),
                    -np.ones(self.N1, dtype=np.float64),
                    np.ones(self.N2, dtype=np.float64),
                    -np.ones(self.N3, dtype=np.float64),
                ]
            ),
            dtype=np.float64,
        )
        self.pos_all: np.ndarray = np.ascontiguousarray(
            np.vstack([cx.pos0, cx.edge_mid, cx.f_ctr, cx.cell_ctr]), dtype=np.float64
        )

        self.e_i: np.ndarray = cx.edges[:, 0]
        self.e_j: np.ndarray = cx.edges[:, 1]
        self.c0_i: np.ndarray = (self.s1h * self.s0ih[self.e_i])[:, None]
        self.c0_j: np.ndarray = (self.s1h * self.s0ih[self.e_j])[:, None]

        fe = cx.face_edges
        self.fe_va: np.ndarray = fe[:, 0]
        self.fe_ab: np.ndarray = fe[:, 1]
        self.fe_ba: np.ndarray = fe[:, 2]
        self.fe_vb: np.ndarray = fe[:, 3]
        self.c1_va: np.ndarray = (self.s2h * self.s1ih[self.fe_va])[:, None]
        self.c1_ab: np.ndarray = (self.s2h * self.s1ih[self.fe_ab])[:, None]
        self.c1_ba: np.ndarray = (self.s2h * self.s1ih[self.fe_ba])[:, None]
        self.c1_vb: np.ndarray = (self.s2h * self.s1ih[self.fe_vb])[:, None]

        cf = cx.cell_faces
        ca = cx.cell_anchor_edges
        sgn = cx.cell_orient
        self.cf: np.ndarray = cf
        self.ca: np.ndarray = ca
        self.sgn: np.ndarray = sgn
        self.c2_0: np.ndarray = (sgn * self.s3h * self.s2ih[cf[:, 0]])[:, None]
        self.c2_1: np.ndarray = (sgn * self.s3h * self.s2ih[cf[:, 1]])[:, None]
        self.c2_2: np.ndarray = (sgn * self.s3h * self.s2ih[cf[:, 2]])[:, None]
        self.c2_3: np.ndarray = (sgn * self.s3h * self.s2ih[cf[:, 3]])[:, None]
        self.c2_4: np.ndarray = (sgn * self.s3h * self.s2ih[cf[:, 4]])[:, None]
        self.c2_5: np.ndarray = (sgn * self.s3h * self.s2ih[cf[:, 5]])[:, None]

    def apply_d0(self, U: np.ndarray, f0: np.ndarray) -> np.ndarray:
        """Apply basepoint-anchored non-Abelian ``d0_U`` to a 0-cochain doublet."""
        return _matvec2(U, f0[self.e_j]) - f0[self.e_i]

    def apply_d1(self, U: np.ndarray, f1: np.ndarray) -> np.ndarray:
        """Apply basepoint-anchored non-Abelian ``d1_U`` to a 1-cochain doublet."""
        return (
            f1[self.fe_va]
            + _matvec2(U[self.fe_va], f1[self.fe_ab])
            - _matvec2(U[self.fe_vb], f1[self.fe_ba])
            - f1[self.fe_vb]
        )

    def apply_d2(self, U: np.ndarray, f2: np.ndarray) -> np.ndarray:
        """Apply basepoint-anchored non-Abelian ``d2_U`` to a 2-cochain doublet."""
        ca = self.ca
        cf = self.cf
        s = self.sgn[:, None]
        return s * (
            _matvec2(U[ca[:, 0]], f2[cf[:, 0]])
            - f2[cf[:, 1]]
            - _matvec2(U[ca[:, 1]], f2[cf[:, 2]])
            + f2[cf[:, 3]]
            + _matvec2(U[ca[:, 2]], f2[cf[:, 4]])
            - f2[cf[:, 5]]
        )

    def apply_td0(self, U: np.ndarray, p0: np.ndarray) -> np.ndarray:
        """Apply Hodge-normalized covariant derivative ``td0_U`` to ``p0``."""
        return self.c0_j * _matvec2(U, p0[self.e_j]) - self.c0_i * p0[self.e_i]

    def apply_td0_H(self, U: np.ndarray, p1: np.ndarray) -> np.ndarray:
        """Apply exact Hermitian adjoint ``td0_U^H`` to ``p1``."""
        return _scatter_add_c2(self.e_j, self.c0_j * _matvec2_h(U, p1), self.N0) - _scatter_add_c2(
            self.e_i, self.c0_i * p1, self.N0
        )

    def apply_D0(self, U: np.ndarray, p0: np.ndarray) -> np.ndarray:
        """Apply gauge-covariant 0-form Laplacian ``D0_U = td0_U^H @ td0_U``."""
        return self.apply_td0_H(U, self.apply_td0(U, p0))

    def apply_K_U(self, U: np.ndarray, psi: np.ndarray) -> np.ndarray:
        """Apply Hermitian massless non-Abelian Kahler-Dirac operator ``K_U``."""
        n0, n1, n2 = self.N0, self.N1, self.N2
        p0 = psi[:n0]
        p1 = psi[n0 : n0 + n1]
        p2 = psi[n0 + n1 : n0 + n1 + n2]
        p3 = psi[n0 + n1 + n2 :]

        td0_p0 = self.apply_td0(U, p0)
        td0h_p1 = self.apply_td0_H(U, p1)

        u_va = U[self.fe_va]
        u_vb = U[self.fe_vb]
        td1_p1 = (
            self.c1_va * p1[self.fe_va]
            + self.c1_ab * _matvec2(u_va, p1[self.fe_ab])
            - self.c1_ba * _matvec2(u_vb, p1[self.fe_ba])
            - self.c1_vb * p1[self.fe_vb]
        )
        td1h_p2 = (
            _scatter_add_c2(self.fe_va, self.c1_va * p2, n1)
            + _scatter_add_c2(self.fe_ab, self.c1_ab * _matvec2_h(u_va, p2), n1)
            - _scatter_add_c2(self.fe_ba, self.c1_ba * _matvec2_h(u_vb, p2), n1)
            - _scatter_add_c2(self.fe_vb, self.c1_vb * p2, n1)
        )

        ca = self.ca
        cf = self.cf
        u_c0 = U[ca[:, 0]]
        u_c1 = U[ca[:, 1]]
        u_c2 = U[ca[:, 2]]
        td2_p2 = (
            self.c2_0 * _matvec2(u_c0, p2[cf[:, 0]])
            - self.c2_1 * p2[cf[:, 1]]
            - self.c2_2 * _matvec2(u_c1, p2[cf[:, 2]])
            + self.c2_3 * p2[cf[:, 3]]
            + self.c2_4 * _matvec2(u_c2, p2[cf[:, 4]])
            - self.c2_5 * p2[cf[:, 5]]
        )
        td2h_p3 = (
            _scatter_add_c2(cf[:, 0], self.c2_0 * _matvec2_h(u_c0, p3), n2)
            - _scatter_add_c2(cf[:, 1], self.c2_1 * p3, n2)
            - _scatter_add_c2(cf[:, 2], self.c2_2 * _matvec2_h(u_c1, p3), n2)
            + _scatter_add_c2(cf[:, 3], self.c2_3 * p3, n2)
            + _scatter_add_c2(cf[:, 4], self.c2_4 * _matvec2_h(u_c2, p3), n2)
            - _scatter_add_c2(cf[:, 5], self.c2_5 * p3, n2)
        )

        out = np.empty_like(psi)
        out[:n0] = -1j * td0h_p1
        out[n0 : n0 + n1] = 1j * (td0_p0 - td1h_p2)
        out[n0 + n1 : n0 + n1 + n2] = 1j * (td1_p1 - td2h_p3)
        out[n0 + n1 + n2 :] = 1j * td2_p2
        return out

    def apply_H(self, U: np.ndarray, m_val: float, psi: np.ndarray) -> np.ndarray:
        """Apply massive ``SU(2)``-gauged Kahler-Dirac Hamiltonian ``(K_U + m Gamma) psi``."""
        return self.apply_K_U(U, psi) + float(m_val) * (self.gamma[:, None] * psi)

    def taylor_step(
        self,
        U: np.ndarray,
        m_val: float,
        psi: np.ndarray,
        dt: float,
        order: int = 10,
    ) -> np.ndarray:
        """Advance one step via ``order``-term local Taylor expansion of ``exp(-i H dt)``."""
        out = psi.copy()
        term = psi.copy()
        dt_f = float(dt)
        for k in range(1, order + 1):
            term = (-1j * dt_f / float(k)) * self.apply_H(U, m_val, term)
            out = out + term
        return out

    def gauge_transform_links(self, U: np.ndarray, g_v: np.ndarray) -> np.ndarray:
        """Apply local ``SU(2)`` gauge transformation ``U_{(i,j)} -> g_i U_{(i,j)} g_j^H``."""
        return _matmul2(_matmul2(g_v[self.e_i], U), _dag2(g_v[self.e_j]))

    def gauge_transform_psi(self, psi: np.ndarray, g_v: np.ndarray) -> np.ndarray:
        """Transform basepoint-anchored doublet ``psi_s -> g_{base(s)} psi_s``."""
        return _matvec2(g_v[self.cx.base_all], psi)

    def wilson_plaquettes(self, U: np.ndarray) -> np.ndarray:
        """Compute exact ordered loop holonomies ``W_f`` around all ``N2`` rhombic faces."""
        return _matmul2(
            _matmul2(U[self.fe_va], U[self.fe_ab]),
            _matmul2(_dag2(U[self.fe_ba]), _dag2(U[self.fe_vb])),
        )

    def wilson_action(self, U: np.ndarray) -> float:
        """Compute Hodge-2 weighted non-Abelian Wilson action ``sum star2 (1 - 0.5 Re Tr W)``."""
        w_f = self.wilson_plaquettes(U)
        tr_half = 0.5 * np.real(w_f[:, 0, 0] + w_f[:, 1, 1])
        return float(np.sum(self.cx.star2 * (1.0 - tr_half)))

    def bianchi_error(self, U: np.ndarray) -> float:
        """Verify exact discrete non-Abelian Bianchi identity on every golden rhombohedron."""
        w_f = self.wilson_plaquettes(U)
        ca = self.ca
        cf = self.cf
        t_abc = _matmul2(_matmul2(U[ca[:, 0]], w_f[cf[:, 0]]), _dag2(U[ca[:, 0]]))
        w_vac = w_f[cf[:, 3]]
        t_cab = _matmul2(_matmul2(U[ca[:, 2]], w_f[cf[:, 4]]), _dag2(U[ca[:, 2]]))
        w_vbc_h = _dag2(w_f[cf[:, 1]])
        t_bac_h = _dag2(_matmul2(_matmul2(U[ca[:, 1]], w_f[cf[:, 2]]), _dag2(U[ca[:, 1]])))
        w_vab_h = _dag2(w_f[cf[:, 5]])
        prod = _matmul2(_matmul2(_matmul2(t_abc, w_vac), _matmul2(t_cab, w_vbc_h)), _matmul2(t_bac_h, w_vab_h))
        eye2 = np.broadcast_to(np.eye(2, dtype=np.complex128), prod.shape)
        return float(np.max(np.abs(prod - eye2)))

    def make_covariant_packet(
        self,
        U: np.ndarray,
        k_vec: list[float] | np.ndarray,
        m_val: float,
        x0: list[float] | np.ndarray,
        sigma: float,
        spinor: list[complex | float] | np.ndarray,
        a_loc_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        n_dress: int = 4,
    ) -> tuple[np.ndarray, float, float]:
        """Construct gauge-covariant dressed positive-energy ``SU(2)`` Kahler-Dirac packet."""
        dr = self.cx.pos0 - np.asarray(x0, dtype=np.float64)[None, :]
        r2 = np.sum(dr * dr, axis=1)
        env = self.s0h * np.exp(-0.5 * r2 / (sigma * sigma)) * np.exp(1j * (dr @ np.asarray(k_vec, dtype=np.float64)))
        p0 = env[:, None] * np.asarray(spinor, dtype=np.complex128)[None, :]
        if a_loc_fn is not None:
            p0 = _matvec2(su2_exp(a_loc_fn(dr)), p0)
        for _ in range(n_dress):
            p0 = p0 - 0.045 * self.apply_D0(U, p0)
        p0 /= float(np.linalg.norm(p0))

        td0_p0 = self.apply_td0(U, p0)
        p_eff = float(np.linalg.norm(td0_p0))
        m_f = float(m_val)
        e_eff = float(np.sqrt(p_eff * p_eff + m_f * m_f))

        psi = np.zeros((self.N_tot, 2), dtype=np.complex128)
        psi[: self.N0] = p0
        psi[self.N0 : self.N0 + self.N1] = 1j * td0_p0 / (e_eff + m_f)
        psi /= float(np.linalg.norm(psi))
        return psi, p_eff, e_eff

    def _audit_single_gauge_type(
        self,
        U_arb: np.ndarray,
        g_v: np.ndarray,
        psi1: np.ndarray,
        psi2: np.ndarray,
        f0: np.ndarray,
        m_chk: float,
    ) -> dict[str, float]:
        """Run full algebraic, gauge-covariance, Cartan, and Bianchi suite on ``(U_arb, g_v)``."""
        u_trf = self.gauge_transform_links(U_arb, g_v)
        u_id = np.broadcast_to(np.eye(2, dtype=np.complex128), U_arb.shape).copy()
        u_pure = self.gauge_transform_links(u_id, g_v)

        herm_err = float(
            abs(np.vdot(psi1, self.apply_K_U(U_arb, psi2)) - np.vdot(self.apply_K_U(U_arb, psi1), psi2))
        )
        anti_err = float(
            np.linalg.norm(
                self.gamma[:, None] * self.apply_K_U(U_arb, psi1)
                + self.apply_K_U(U_arb, self.gamma[:, None] * psi1)
            )
        )
        pure_gauge_d1d0 = float(np.max(np.abs(self.apply_d1(u_pure, self.apply_d0(u_pure, f0)))))

        lhs_g = self.apply_H(u_trf, m_chk, self.gauge_transform_psi(psi1, g_v))
        rhs_g = self.gauge_transform_psi(self.apply_H(U_arb, m_chk, psi1), g_v)
        gauge_cov_err = float(np.linalg.norm(lhs_g - rhs_g) / np.linalg.norm(rhs_g))

        w_arb = self.wilson_plaquettes(U_arb)
        eye2 = np.broadcast_to(np.eye(2, dtype=np.complex128), w_arb.shape)
        c_lhs = self.apply_d1(U_arb, self.apply_d0(U_arb, f0))
        c_rhs = _matvec2(
            _matmul2(w_arb - eye2, _matmul2(U_arb[self.fe_vb], U_arb[self.fe_ba])),
            f0[self.cx.f_ab_corner],
        )
        cartan_err = float(np.max(np.abs(c_lhs - c_rhs)))
        bianchi_err = self.bianchi_error(U_arb)
        sw_arb = self.wilson_action(U_arb)
        sw_trf = self.wilson_action(u_trf)
        wilson_gauge_inv_err = float(abs(sw_trf - sw_arb) / max(abs(sw_arb), 1e-12))

        return {
            "herm_err": herm_err,
            "anti_err": anti_err,
            "pure_gauge_d1d0": pure_gauge_d1d0,
            "gauge_cov_err": gauge_cov_err,
            "cartan_err": cartan_err,
            "bianchi_err": bianchi_err,
            "wilson_gauge_inv_err": wilson_gauge_inv_err,
        }

    def audit_su2_and_istar_algebra(
        self,
        seed: int = 113,
        m_chk: float = 0.7,
        dt: float = 0.08,
        n_steps: int = 80,
    ) -> dict[str, object]:
        """Exp 11C-1: audit I* group, SU(2) & I* covariance, Cartan, Bianchi, and reversibility."""
        q_i = build_binary_icosahedral_group()
        u_i = quat_to_su2(q_i)

        prod_all = np.einsum("aij,bjk->abik", u_i, u_i).reshape(-1, 2, 2)
        diff = np.max(np.abs(prod_all[:, None, :, :] - u_i[None, :, :, :]), axis=(2, 3))
        closure_err = float(np.max(np.min(diff, axis=1)))

        _, counts_w = np.unique(np.round(q_i[:, 0], 6), return_counts=True)
        # np.unique returns sorted ascending (-1 .. +1); palindromic for I*
        delta_istar = float(1.0 - np.max(q_i[q_i[:, 0] < 0.999999, 0]))

        rng = np.random.default_rng(seed)
        psi1 = rng.standard_normal((self.N_tot, 2)) + 1j * rng.standard_normal((self.N_tot, 2))
        psi1 /= float(np.linalg.norm(psi1))
        psi2 = rng.standard_normal((self.N_tot, 2)) + 1j * rng.standard_normal((self.N_tot, 2))
        psi2 /= float(np.linalg.norm(psi2))
        f0 = rng.standard_normal((self.N0, 2)) + 1j * rng.standard_normal((self.N0, 2))

        u_su2 = random_su2(rng, self.N1)
        g_su2 = random_su2(rng, self.N0)
        su2_stats = self._audit_single_gauge_type(u_su2, g_su2, psi1, psi2, f0, m_chk)

        u_ist = u_i[rng.integers(0, len(q_i), size=self.N1)]
        g_ist = u_i[rng.integers(0, len(q_i), size=self.N0)]
        ist_stats = self._audit_single_gauge_type(u_ist, g_ist, psi1, psi2, f0, m_chk)

        # 80+80 tick symplectic reversibility inside random discrete I* field
        dt_f = float(dt)
        p1 = self.taylor_step(u_ist, m_chk, psi1, dt_f, order=10)
        ns0 = float(np.real(np.vdot(psi1, p1)))
        es0 = float(np.real(np.vdot(psi1, self.apply_H(u_ist, m_chk, p1))))
        pm, pc = psi1, p1
        max_dn = 0.0
        max_de = 0.0
        for _ in range(1, n_steps):
            pn = pm - 2j * dt_f * self.apply_H(u_ist, m_chk, pc)
            max_dn = max(max_dn, abs(float(np.real(np.vdot(pc, pn))) - ns0))
            max_de = max(max_de, abs(float(np.real(np.vdot(pc, self.apply_H(u_ist, m_chk, pn)))) - es0))
            pm, pc = pc, pn

        rm, rc = pc, pm
        for _ in range(1, n_steps):
            rm, rc = rc, rm + 2j * dt_f * self.apply_H(u_ist, m_chk, rc)
        rev_err = float(np.linalg.norm(rc - psi1))

        return {
            "N0": self.N0,
            "N1": self.N1,
            "N2": self.N2,
            "N3": self.N3,
            "spinor_dof": 2 * self.N_tot,
            "istar_order": int(len(q_i)),
            "closure_err": closure_err,
            "classes_counts": [int(c) for c in counts_w],
            "delta_istar": delta_istar,
            "su2": su2_stats,
            "istar": ist_stats,
            "max_dN": float(max_dn),
            "max_dE": float(max_de),
            "rev_err": rev_err,
        }

    def audit_istar_wilson_action_spectrum(self, seed: int = 113) -> dict[str, object]:
        """Exp 11C-4: compare quantized 9-level I* Wilson plaquette action spectrum vs Haar SU(2).

        The minimum nonzero action ``1 - phi/2 = 0.190983`` is the finite-subgroup
        hardware discretization gap (discrete ``I*`` plaquette action gap) of
        ``I* subset SU(2)``, NOT a continuum Yang-Mills mass gap.
        """
        q_i = build_binary_icosahedral_group()
        u_i = quat_to_su2(q_i)
        w_vals_q, grp_counts = np.unique(np.round(q_i[:, 0], 6), return_counts=True)
        ord_desc = np.argsort(-w_vals_q)
        w_sorted = w_vals_q[ord_desc]
        grp_sorted = grp_counts[ord_desc]

        # Recompute exact unrounded conjugacy w values matching each rounded class
        w_exact_sorted = np.array(
            [float(np.mean(q_i[np.isclose(q_i[:, 0], wr, atol=1e-5), 0])) for wr in w_sorted],
            dtype=np.float64,
        )
        s_levels = 1.0 - w_exact_sorted

        rng = np.random.default_rng(seed)
        _ = random_su2(rng, self.N1)
        _ = random_su2(rng, self.N0)
        u_ist = u_i[rng.integers(0, len(q_i), size=self.N1)]
        w_ist = self.wilson_plaquettes(u_ist)
        act_ist = 1.0 - 0.5 * np.real(w_ist[:, 0, 0] + w_ist[:, 1, 1])

        u_haar = random_su2(rng, self.N1)
        w_haar = self.wilson_plaquettes(u_haar)
        act_haar = 1.0 - 0.5 * np.real(w_haar[:, 0, 0] + w_haar[:, 1, 1])

        gap_exact = 1.0 - 0.5 * PHI
        plaquettes_in_gap = int(np.sum((act_ist > 1e-6) & (act_ist < gap_exact - 1e-6)))
        haar_in_gap = int(np.sum((act_haar > 1e-6) & (act_haar < gap_exact - 1e-6)))
        min_nonzero = float(np.min(act_ist[act_ist > 1e-6]))

        # Voronoi bins around the 9 exact s_levels inside [0, 2]
        mids = 0.5 * (s_levels[:-1] + s_levels[1:])
        edges = np.concatenate([[0.0], mids, [2.0]])
        haar_counts, _ = np.histogram(np.clip(act_haar, 0.0, 2.0), bins=edges)

        rows: list[dict[str, float | int]] = []
        n_unique_levels = 0
        for idx, (wv, sv, gc, hc) in enumerate(zip(w_exact_sorted, s_levels, grp_sorted, haar_counts)):
            p_cnt = int(np.sum(np.abs(act_ist - sv) < 1e-5))
            if p_cnt > 0:
                n_unique_levels += 1
            rot_deg = float(np.rad2deg(2.0 * np.arccos(np.clip(wv, -1.0, 1.0))))
            rows.append(
                {
                    "class_idx": idx,
                    "w_trace": float(wv),
                    "rot_angle_deg": rot_deg,
                    "wilson_action_exact": float(sv),
                    "group_count_120": int(gc),
                    "plaquette_count_4224": p_cnt,
                    "plaquette_frac": float(p_cnt) / float(self.N2),
                    "su2_haar_bin_frac": float(hc) / float(self.N2),
                }
            )

        return {
            "n_unique_levels": n_unique_levels,
            "plaquettes_in_gap": plaquettes_in_gap,
            "haar_in_gap": haar_in_gap,
            "min_nonzero_istar_action": min_nonzero,
            "rows": rows,
            "act_I": act_ist,
            "act_haar": act_haar,
        }

    def audit_wong_precession_and_commutator_force(
        self,
        dt: float = 0.08,
        n_steps: int = 64,
    ) -> dict[str, object]:
        """Exp 11C-2: verify Wong isospin precession & pure commutator F_xy = -i[A_x, A_y] force."""
        cx = self.cx
        dt_f = float(dt)
        m_val = 0.50
        omega_s = 0.60
        alpha = 0.72
        x_all = self.pos_all[:, 0]
        y_all = self.pos_all[:, 1]
        t_arr = np.arange(n_steps + 1, dtype=np.float64) * dt_f

        # 11C-2A: Wong isospin precession under A_x = (omega_s/2) sigma_x
        a_wong = np.zeros((self.N1, 3), dtype=np.float64)
        a_wong[:, 0] = omega_s * cx.edge_vec[:, 0]
        u_wong = su2_exp(a_wong)

        psi_w, _, _ = self.make_covariant_packet(
            u_wong,
            k_vec=(0.85, 0.0, 0.0),
            m_val=m_val,
            x0=(-3.0, 0.0, 0.0),
            sigma=1.35,
            spinor=(1.0, 0.0),
            a_loc_fn=lambda dr: np.column_stack([-omega_s * dr[:, 0], np.zeros(len(dr)), np.zeros(len(dr))]),
            n_dress=4,
        )
        p1_w = self.taylor_step(u_wong, m_val, psi_w, dt_f, order=10)
        xs_w = np.empty(n_steps + 1, dtype=np.float64)
        sz_w = np.empty(n_steps + 1, dtype=np.float64)
        sy_w = np.empty(n_steps + 1, dtype=np.float64)

        def rec_w(step: int, state: np.ndarray) -> None:
            prob = np.sum(np.abs(state) ** 2, axis=1)
            xs_w[step] = float(np.dot(prob, x_all))
            _, sy_v, sz_v = spin_expect(state)
            sz_w[step] = sz_v
            sy_w[step] = sy_v

        rec_w(0, psi_w)
        rec_w(1, p1_w)
        pm, pc = psi_w, p1_w
        for step in range(2, n_steps + 1):
            pn = pm - 2j * dt_f * self.apply_H(u_wong, m_val, pc)
            pm, pc = pc, pn
            rec_w(step, pc)

        dx_w = xs_w - xs_w[0]
        phi_spin = np.unwrap(np.arctan2(sy_w, sz_w))
        phi_exact = omega_s * dx_w
        r2_phi = _r2_score(phi_spin, phi_exact)
        slope_wong = float(np.polyfit(dx_w, phi_spin, 1)[0])

        # 11C-2B: Commuting control vs spatially constant non-Abelian commutator curvature
        a_comm = np.zeros((self.N1, 3), dtype=np.float64)
        a_comm[:, 2] = alpha * (cx.edge_vec[:, 0] + cx.edge_vec[:, 1])
        u_comm = su2_exp(a_comm)

        a_na = np.zeros((self.N1, 3), dtype=np.float64)
        a_na[:, 0] = alpha * cx.edge_vec[:, 0]
        a_na[:, 1] = alpha * cx.edge_vec[:, 1]
        u_na = su2_exp(a_na)

        sw_comm = self.wilson_action(u_comm)
        sw_na = self.wilson_action(u_na)
        w_na = self.wilson_plaquettes(u_na)
        bch_meas = -np.imag(w_na[:, 0, 0])
        bch_th = 0.5 * (alpha * alpha) * cx.f_nrm[:, 2] * cx.A_f
        r2_bch = _r2_score(bch_meas, bch_th)

        def evolve_traj(
            u_links: np.ndarray,
            spinor: tuple[float, float],
            a_loc_fn: Callable[[np.ndarray], np.ndarray],
        ) -> tuple[np.ndarray, np.ndarray]:
            psi0, _, _ = self.make_covariant_packet(
                u_links,
                k_vec=(0.85, 0.0, 0.0),
                m_val=m_val,
                x0=(-3.0, 0.0, 0.0),
                sigma=1.9,
                spinor=spinor,
                a_loc_fn=a_loc_fn,
                n_dress=4,
            )
            p1 = self.taylor_step(u_links, m_val, psi0, dt_f, order=10)
            xs_t = np.empty(n_steps + 1, dtype=np.float64)
            ys_t = np.empty(n_steps + 1, dtype=np.float64)
            w0 = np.sum(np.abs(psi0) ** 2, axis=1)
            w1 = np.sum(np.abs(p1) ** 2, axis=1)
            xs_t[0], ys_t[0] = float(np.dot(w0, x_all)), float(np.dot(w0, y_all))
            xs_t[1], ys_t[1] = float(np.dot(w1, x_all)), float(np.dot(w1, y_all))
            pm_c, pc_c = psi0, p1
            for step in range(2, n_steps + 1):
                pn_c = pm_c - 2j * dt_f * self.apply_H(u_links, m_val, pc_c)
                pm_c, pc_c = pc_c, pn_c
                wc = np.sum(np.abs(pc_c) ** 2, axis=1)
                xs_t[step] = float(np.dot(wc, x_all))
                ys_t[step] = float(np.dot(wc, y_all))
            return xs_t, ys_t - ys_t[0]

        x_comm, dy_comm = evolve_traj(
            u_comm,
            (1.0, 0.0),
            lambda dr: np.column_stack([np.zeros(len(dr)), np.zeros(len(dr)), -alpha * (dr[:, 0] + dr[:, 1])]),
        )
        loc_na = lambda dr: np.column_stack([-alpha * dr[:, 0], -alpha * dr[:, 1], np.zeros(len(dr))])
        x_na_up, dy_na_up = evolve_traj(u_na, (1.0, 0.0), loc_na)
        x_na_dn, dy_na_dn = evolve_traj(u_na, (0.0, 1.0), loc_na)

        return {
            "t": t_arr,
            "dx_wong": dx_w,
            "sz_wong": sz_w,
            "sy_wong": sy_w,
            "phi_spin_rad": phi_spin,
            "phi_wong_exact_rad": phi_exact,
            "R2_phi": r2_phi,
            "slope_wong": slope_wong,
            "SW_comm": sw_comm,
            "SW_nonab": sw_na,
            "R2_bch": r2_bch,
            "x_comm": x_comm,
            "dy_comm": dy_comm,
            "x_na_up": x_na_up,
            "dy_na_up": dy_na_up,
            "x_na_dn": x_na_dn,
            "dy_na_dn": dy_na_dn,
            "dy_comm_fin": float(dy_comm[-1]),
            "dy_nonab_up_fin": float(dy_na_up[-1]),
            "dy_nonab_dn_fin": float(dy_na_dn[-1]),
            "split_fin": float(dy_na_dn[-1] - dy_na_up[-1]),
        }

    def audit_nonabelian_4pi_aharonov_bohm_ring(
        self,
        dt: float = 0.08,
        n_steps: int = 200,
    ) -> dict[str, object]:
        """Exp 11C-3: measure 4pi spin-1/2 Aharonov-Bohm holonomy sweep over 17 I* angles."""
        cx = self.cx
        dt_f = float(dt)
        th_v = np.arctan2(cx.pos0[:, 1], cx.pos0[:, 0])
        dth = (th_v[cx.edges[:, 1]] - th_v[cx.edges[:, 0]] + np.pi) % (2.0 * np.pi) - np.pi
        a_unit_r = np.ascontiguousarray(dth / (2.0 * np.pi), dtype=np.float64)

        x_launch = np.array([-3.6, 0.0, 0.0], dtype=np.float64)
        alpha_r = np.arctan2(-cx.pos0[:, 1], -cx.pos0[:, 0])
        env_r = self.s0h * np.exp(-0.5 * np.sum((cx.pos0 - x_launch[None, :]) ** 2, axis=1) / (1.05**2))

        m_far0 = (cx.pos0[:, 0] >= 2.2) & (np.abs(cx.pos0[:, 1]) <= 1.0)
        m_far1 = (cx.edge_mid[:, 0] >= 2.2) & (np.abs(cx.edge_mid[:, 1]) <= 1.0)
        m_far_all = np.zeros(self.N_tot, dtype=bool)
        m_far_all[: self.N0] = m_far0
        m_far_all[self.N0 : self.N0 + self.N1] = m_far1

        angles_deg = (0, 72, 120, 144, 180, 216, 240, 288, 360, 432, 480, 504, 540, 576, 600, 648, 720)
        rows: list[dict[str, float]] = []
        max_b_ring_su2 = 0.0
        eye2 = np.eye(2, dtype=np.complex128)[None, :, :]
        th_base = th_v[cx.base_all]

        for deg in angles_deg:
            th_rad = float(np.deg2rad(deg))
            a_r = np.zeros((self.N1, 3), dtype=np.float64)
            a_r[:, 0] = th_rad * a_unit_r
            u_r = su2_exp(a_r)
            w_r = self.wilson_plaquettes(u_r)
            max_b_ring_su2 = max(max_b_ring_su2, float(np.max(np.abs(w_r - eye2))))

            a_loc = np.zeros((self.N0, 3), dtype=np.float64)
            a_loc[:, 0] = -th_rad * alpha_r / (2.0 * np.pi)
            p0 = _matvec2(su2_exp(a_loc), env_r[:, None] * np.array([[1.0, 0.0]], dtype=np.complex128))
            for _ in range(3):
                p0 = p0 - 0.045 * self.apply_D0(u_r, p0)
            p0 /= float(np.linalg.norm(p0))

            psi0 = np.zeros((self.N_tot, 2), dtype=np.complex128)
            psi0[: self.N0] = p0
            p1 = self.taylor_step(u_r, 0.0, psi0, dt_f, order=10)

            a_det = np.zeros((int(np.sum(m_far_all)), 3), dtype=np.float64)
            a_det[:, 0] = th_rad * th_base[m_far_all] / (2.0 * np.pi)
            g_det = su2_exp(a_det)

            pm, pc = psi0, p1
            s0_acc = 0.0
            s1_acc = 0.0
            sz_num = 0.0
            sz_den = 0.0
            cnt = 0

            for step in range(2, n_steps + 1):
                pn = pm - 2j * dt_f * self.apply_H(u_r, 0.0, pc)
                pm, pc = pc, pn
                t_now = step * dt_f
                if 8.0 - 1e-9 <= t_now <= 16.0 + 1e-9:
                    pr0 = np.sum(np.abs(pc[: self.N0]) ** 2, axis=1)
                    pr1 = np.sum(np.abs(pc[self.N0 : self.N0 + self.N1]) ** 2, axis=1)
                    s0_acc += float(np.sum(pr0[m_far0]))
                    s1_acc += float(np.sum(pr1[m_far1]))
                    pf_det = _matvec2(g_det, pc[m_far_all])
                    sz_num += float(np.sum(np.abs(pf_det[:, 0]) ** 2 - np.abs(pf_det[:, 1]) ** 2))
                    sz_den += float(np.sum(np.abs(pf_det[:, 0]) ** 2 + np.abs(pf_det[:, 1]) ** 2))
                    cnt += 1

            c_half = float(np.cos(0.5 * th_rad))
            rows.append(
                {
                    "theta_deg": float(deg),
                    "half_tr_holonomy": c_half,
                    "P0_far": s0_acc / float(cnt),
                    "P1_far": s1_acc / float(cnt),
                    "sz_far": sz_num / max(sz_den, 1e-30),
                    "cos_half_theta": c_half,
                }
            )

        sz_arr = np.array([r["sz_far"] for r in rows], dtype=np.float64)
        cos_arr = np.array([r["cos_half_theta"] for r in rows], dtype=np.float64)
        r2_sz_cos_half = _r2_score(sz_arr, cos_arr)

        r0 = rows[0]
        r360 = rows[8]
        r720 = rows[-1]
        per_720 = float(max(abs(r720["P0_far"] - r0["P0_far"]), abs(r720["sz_far"] - r0["sz_far"])))
        return {
            "max_B_ring_su2": max_b_ring_su2,
            "P0_0": float(r0["P0_far"]),
            "P0_360": float(r360["P0_far"]),
            "P1_360": float(r360["P1_far"]),
            "P0_contrast": float(r0["P0_far"] / max(r360["P0_far"], 1e-30)),
            "sz_0": float(r0["sz_far"]),
            "sz_360": float(r360["sz_far"]),
            "sz_720": float(r720["sz_far"]),
            "R2_sz_cos_half": r2_sz_cos_half,
            "per_720": per_720,
            "rows": rows,
        }
