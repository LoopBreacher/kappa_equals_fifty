r"""Full-GR (gamma_PPN = 1) spatial curvature optics and curved-space Kahler-Dirac Weitzenbock engine.

Paper 3 live engine module importing read-only from:
- ``engines.whitney_hodge_akn`` (``PrunedWhitneyAKNComplex``)
- ``engines.elastic_metric_strain_akn`` (``RiemannianWhitneyHelper``, ``_T1``, ``_M1_1D``,
  ``_ONES2``, ``_S_FACE_MAT``, ``_B_PAR``, ``traceless_strain_matrix``, ``traceless_expm_batch``)
- ``engines.coupled_semiclassical_akn`` (``BornInfeldWhitneyGravitySolver``, ``_REF_EDGE_PAIRS``)

Strictly zero FFT libraries or FFT-based routines are used anywhere.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import bmat, block_diag, coo_matrix, csc_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigsh, gmres, lobpcg, splu

_REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "engines").is_dir() and (p / "core").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.coupled_semiclassical_akn import (  # noqa: E402
    BornInfeldWhitneyGravitySolver,
    _REF_EDGE_PAIRS,
)
from engines.elastic_metric_strain_akn import (  # noqa: E402
    RiemannianWhitneyHelper,
    _B_PAR,
    _M1_1D,
    _ONES2,
    _S_FACE_MAT,
    _T1,
    traceless_expm_batch,
    traceless_strain_matrix,
)
from engines.whitney_hodge_akn import PrunedWhitneyAKNComplex  # noqa: E402

# Reference trilinear 0-form element mass matrix on [0, 1]^3
_M0_REF: np.ndarray = np.kron(np.kron(_M1_1D, _M1_1D), _M1_1D)
# 3-point Gauss-Legendre rule on [0, 1]
_GL3_X: np.ndarray = 0.5 + 0.5 * np.array([-math.sqrt(0.6), 0.0, math.sqrt(0.6)], dtype=np.float64)
_GL3_W: np.ndarray = 0.5 * np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0], dtype=np.float64)


def _assemble_m1_m2_batch(
    alpha_cells: np.ndarray,
    g_cells: np.ndarray,
    E_cells: np.ndarray,
    vol0: np.ndarray,
    r1: np.ndarray,
    c1: np.ndarray,
    r2: np.ndarray,
    c2: np.ndarray,
    n1: int,
    n2: int,
) -> tuple[csc_matrix, csc_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble exact metric-and-lapse-weighted Whitney (M1_eff, M2_eff) and local cell tensors."""
    det_g = np.linalg.det(g_cells)
    if np.any(det_g <= 0.0) or not np.all(np.isfinite(det_g)):
        raise ValueError("Non-positive or non-finite cell metric determinant encountered.")
    if np.any(alpha_cells <= 0.0) or not np.all(np.isfinite(alpha_cells)):
        raise ValueError("Non-positive or non-finite cell lapse encountered.")

    vol_g = vol0 * np.sqrt(det_g)
    G_c = np.einsum("cia,cij,cjb->cab", E_cells, g_cells, E_cells)
    G_inv = np.linalg.inv(G_c)

    M1_c = (vol_g / alpha_cells)[:, None, None] * np.einsum("cab,abij->cij", G_inv, _T1)
    M2_c = np.zeros((len(vol0), 6, 6), dtype=np.float64)
    fac = (alpha_cells[:, None, None] * G_c) / vol_g[:, None, None]
    for k in range(3):
        for l in range(3):
            blk = _M1_1D if k == l else _ONES2
            M2_c[:, 2 * k : 2 * k + 2, 2 * l : 2 * l + 2] = fac[:, k, l][:, None, None] * blk[None, :, :]
    M2_c *= _S_FACE_MAT[None, :, :]

    M1 = coo_matrix((M1_c.ravel(), (r1, c1)), shape=(n1, n1)).tocsc()
    M2 = coo_matrix((M2_c.ravel(), (r2, c2)), shape=(n2, n2)).tocsc()
    M1 = (0.5 * (M1 + M1.T)).tocsc()
    M2 = (0.5 * (M2 + M2.T)).tocsc()
    return M1, M2, M1_c, M2_c, vol_g


def make_ppn_metric_cells(
    phi_cells: np.ndarray,
    gamma_ppn: float,
    h_tt_cells: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(alpha_cells, g_cells)`` for isotropic PPN metric with optional TT strain ``h_tt``."""
    alpha_c = np.exp(phi_cells)
    conf = np.exp(-2.0 * float(gamma_ppn) * phi_cells)
    if h_tt_cells is None:
        g_c = conf[:, None, None] * np.eye(3, dtype=np.float64)[None, :, :]
    else:
        g_tt = traceless_expm_batch(h_tt_cells)
        g_c = conf[:, None, None] * g_tt
    return alpha_c, g_c


def make_isotropic_conformal_metric(
    pos: np.ndarray,
    omega_fn,
) -> np.ndarray:
    """Build cell SPD metric batch ``g_c = omega(pos)^2 * I_3``."""
    om = np.asarray(omega_fn(pos), dtype=np.float64)
    return (om * om)[:, None, None] * np.eye(3, dtype=np.float64)[None, :, :]


def s3_h3_omega(pos: np.ndarray, K: float) -> np.ndarray:
    """Conformal factor ``Omega(r) = 1 / (1 + K r^2 / 4)`` for constant sectional curvature ``K``."""
    r2 = np.sum(pos * pos, axis=1)
    denom = 1.0 + 0.25 * float(K) * r2
    if np.any(denom <= 0.0):
        raise ValueError(f"Conformal pole encountered for K={K} on mesh.")
    return 1.0 / denom


def schw_isotropic_omega(pos: np.ndarray, M: float, eps2: float = 0.25) -> np.ndarray:
    """Conformal factor ``psi(r)^2 = (1 + M / (2 sqrt(r^2 + eps2)))^2`` so ``g = psi^4 I_3``."""
    r_reg = np.sqrt(np.sum(pos * pos, axis=1) + float(eps2))
    psi = 1.0 + 0.5 * float(M) / r_reg
    return psi * psi


def continuum_schw_tidal_exact_avg(
    x0: np.ndarray,
    sig: float,
    M: float,
    eps2: float = 0.25,
    half_box: float = 6.5,
    n_grid: int = 21,
) -> dict[str, float]:
    """Compute exact packet-averaged continuum ``<Ric_yy - Ric_xx>`` and ``<Ric + conn>`` shifts."""
    if abs(M) < 1e-15:
        return {"pointwise_3M_r3": 0.0, "avg_ric_diff": 0.0, "avg_ric_plus_conn": 0.0}

    r0 = float(np.sqrt(np.sum(x0 * x0) + eps2))
    om0 = 1.0 + 0.5 * M / r0
    r_ar0 = r0 * om0 * om0
    pt_3m = 3.0 * M / (r_ar0 ** 3)

    # Local 3D Cartesian quadrature centered at x0 (clipped to ball r <= half_box)
    span = 4.0 * sig
    ax = np.linspace(-span, span, n_grid)
    dx, dy, dz = np.meshgrid(ax, ax, ax, indexing="ij")
    pts = np.column_stack([x0[0] + dx.ravel(), x0[1] + dy.ravel(), x0[2] + dz.ravel()])
    keep = np.linalg.norm(pts, axis=1) <= half_box
    pts = pts[keep]
    d2 = np.sum((pts - x0[None, :]) ** 2, axis=1)
    w = np.exp(-d2 / (sig * sig))
    w /= float(np.sum(w))

    def _f(p: np.ndarray) -> np.ndarray:
        rr = np.sqrt(np.sum(p * p, axis=1) + eps2)
        return 2.0 * np.log(1.0 + 0.5 * M / rr)

    h = 1e-4
    ex = np.array([h, 0.0, 0.0], dtype=np.float64)
    ey = np.array([0.0, h, 0.0], dtype=np.float64)
    f0 = _f(pts)
    fx = (_f(pts + ex) - _f(pts - ex)) / (2.0 * h)
    fy = (_f(pts + ey) - _f(pts - ey)) / (2.0 * h)
    fxx = (_f(pts + ex) - 2.0 * f0 + _f(pts - ex)) / (h * h)
    fyy = (_f(pts + ey) - 2.0 * f0 + _f(pts - ey)) / (h * h)
    inv_om2 = np.exp(-2.0 * f0)

    ric_diff = inv_om2 * ((fxx - fyy) + (fy * fy - fx * fx))
    conn_diff = inv_om2 * (fy * fy - fx * fx)
    return {
        "pointwise_3M_r3": float(pt_3m),
        "avg_ric_diff": float(np.sum(w * ric_diff)),
        "avg_ric_plus_conn": float(np.sum(w * (ric_diff + conn_diff))),
    }


class MetricMaxwell3p1Engine:
    """Exact 3+1D metric-coupled Hybrid-Whitney Maxwell engine with symplectic leapfrog evolution."""

    def __init__(self, cx: PrunedWhitneyAKNComplex) -> None:
        self.cx = cx
        self.helper = RiemannianWhitneyHelper(cx)
        self.d0 = cx.d0
        self.d1 = cx.d1
        self.d2 = cx.d2
        self.d0T = cx.d0T
        self.d1T = cx.d1T
        self.d2T = cx.d2T

        # Precompute 3-point Gauss-Legendre edge quadrature nodes and tangents
        d0_coo = cx.d0.tocoo()
        tail = np.empty(cx.N1, dtype=np.int32)
        head = np.empty(cx.N1, dtype=np.int32)
        tail[d0_coo.row[d0_coo.data < 0.0]] = d0_coo.col[d0_coo.data < 0.0]
        head[d0_coo.row[d0_coo.data > 0.0]] = d0_coo.col[d0_coo.data > 0.0]
        self.p0_edge = cx.pos0[tail]
        self.edge_vec = cx.edge_vec
        self.gl3_pts = self.p0_edge[:, None, :] + _GL3_X[None, :, None] * self.edge_vec[:, None, :]

    def assemble_3p1_maxwell(
        self,
        alpha_cells: np.ndarray,
        g_cells: np.ndarray,
        factorize: bool = True,
    ) -> dict[str, object]:
        """Assemble ``M1_eff = M_{1, alpha^{-1}}(g)`` and ``M2_eff = M_{2, alpha}(g)``."""
        M1_eff, M2_eff, M1_c, M2_c, vol_g = _assemble_m1_m2_batch(
            alpha_cells=np.asarray(alpha_cells, dtype=np.float64),
            g_cells=np.asarray(g_cells, dtype=np.float64),
            E_cells=self.helper.E_cells,
            vol0=self.helper.vol0,
            r1=self.helper._r1,
            c1=self.helper._c1,
            r2=self.helper._r2,
            c2=self.helper._c2,
            n1=self.cx.N1,
            n2=self.cx.N2,
        )
        lu_M1 = splu(M1_eff) if factorize else None
        return {
            "M1_eff": M1_eff,
            "M2_eff": M2_eff,
            "M1_c": M1_c,
            "M2_c": M2_c,
            "vol_g": vol_g,
            "lu_M1": lu_M1,
        }

    def verify_constitutive_speed(
        self,
        phi0: float = -0.12,
        gammas: tuple[float, ...] = (0.0, 0.5, 1.0),
    ) -> list[dict[str, float]]:
        """Verify exact uniform-metric constitutive speed ``c_eff = exp((1+gamma) Phi_0)``."""
        v_test = np.array([0.7, -0.4, 0.5], dtype=np.float64)
        b_test = np.array([-0.3, 0.8, 0.6], dtype=np.float64)
        e_vec = self.edge_vec @ v_test
        b_vec = (self.cx.f_nrm * self.cx.f_area[:, None]) @ b_test
        V0 = float(np.sum(self.helper.vol0))
        rows: list[dict[str, float]] = []
        phi_arr = np.full(self.cx.N3, float(phi0), dtype=np.float64)
        for gam in gammas:
            alpha_c, g_c = make_ppn_metric_cells(phi_arr, gam)
            sys_m = self.assemble_3p1_maxwell(alpha_c, g_c, factorize=False)
            M1_eff: csc_matrix = sys_m["M1_eff"]  # type: ignore[assignment]
            M2_eff: csc_matrix = sys_m["M2_eff"]  # type: ignore[assignment]
            eps_eff = float(e_vec @ (M1_eff @ e_vec)) / (V0 * float(np.dot(v_test, v_test)))
            mu_inv_eff = float(b_vec @ (M2_eff @ b_vec)) / (V0 * float(np.dot(b_test, b_test)))
            c_num = math.sqrt(mu_inv_eff / eps_eff)
            c_exact = math.exp((1.0 + gam) * phi0)
            rel_err = abs(c_num - c_exact) / c_exact
            rows.append(
                {
                    "gamma_ppn": float(gam),
                    "phi0": float(phi0),
                    "eps_eff": eps_eff,
                    "mu_inv_eff": mu_inv_eff,
                    "c_num": c_num,
                    "c_exact": c_exact,
                    "rel_err": rel_err,
                }
            )
        return rows

    def project_1form_gl3(self, field_fn) -> np.ndarray:
        """Project vector field ``field_fn(pts_Nx3) -> (N,3)`` onto edges via 3-pt Gauss-Legendre."""
        flat = self.gl3_pts.reshape(-1, 3)
        vals = np.asarray(field_fn(flat), dtype=np.float64).reshape(self.cx.N1, 3, 3)
        avg = np.einsum("q,eqd->ed", _GL3_W, vals)
        return np.sum(avg * self.edge_vec, axis=1)

    def make_divfree_maxwell_packet(
        self,
        sys_m: dict[str, object],
        x0: tuple[float, float, float],
        k_x: float = 1.8,
        sig_par: float = 0.95,
        sig_perp: float = 1.25,
        pol_axis: int = 1,
        c_loc: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Build strictly divergence-free right-moving Gaussian wavepacket ``(E0, B0)``."""
        x0_arr = np.asarray(x0, dtype=np.float64)
        p_hat = np.zeros(3, dtype=np.float64)
        p_hat[pol_axis] = 1.0

        def _env(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            dx = pts[:, 0] - x0_arr[0]
            dy = pts[:, 1] - x0_arr[1]
            dz = pts[:, 2] - x0_arr[2]
            g = np.exp(-0.5 * (dx * dx) / (sig_par * sig_par) - 0.5 * (dy * dy + dz * dz) / (sig_perp * sig_perp))
            return dx, g

        def _a_fn(pts: np.ndarray) -> np.ndarray:
            dx, g = _env(pts)
            return (g * np.cos(k_x * dx))[:, None] * p_hat[None, :]

        def _e_fn(pts: np.ndarray) -> np.ndarray:
            dx, g = _env(pts)
            a_prime = (-(dx / (sig_par * sig_par)) * np.cos(k_x * dx) - k_x * np.sin(k_x * dx)) * g
            return (c_loc * a_prime)[:, None] * p_hat[None, :]

        A0 = self.project_1form_gl3(_a_fn)
        B0 = self.d1 @ A0
        E_raw = self.project_1form_gl3(_e_fn)

        # Exact discrete Hodge projection on connected ball (pin vertex 0 -> all N0 vertices Gauss-free)
        M1_eff: csc_matrix = sys_m["M1_eff"]  # type: ignore[assignment]
        div_raw = self.d0T @ (M1_eff @ E_raw)
        L0 = (self.d0T @ M1_eff @ self.d0).tocsc()
        free = np.arange(1, self.cx.N0, dtype=np.int32)
        phi = np.zeros(self.cx.N0, dtype=np.float64)
        phi[free] = splu(L0[free][:, free].tocsc()).solve(div_raw[free])
        E0 = E_raw - self.d0 @ phi

        e_norm = max(float(np.linalg.norm(E0)), 1e-30)
        b_norm = max(float(np.linalg.norm(B0)), 1e-30)
        gauss0 = float(np.max(np.abs(self.d0T @ (M1_eff @ E0)))) / e_norm
        divb0 = float(np.max(np.abs(self.d2 @ B0))) / b_norm
        return E0, B0, gauss0, divb0

    def energy_and_cells(
        self,
        sys_m: dict[str, object],
        E: np.ndarray,
        B: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Return exact total EM Hamiltonian ``H_EM`` and cell-wise positive energy array ``u_c``."""
        M1_c: np.ndarray = sys_m["M1_c"]  # type: ignore[assignment]
        M2_c: np.ndarray = sys_m["M2_c"]  # type: ignore[assignment]
        ec = E[self.cx.cell_en]
        bc = B[self.cx.cell_fn]
        ue = np.einsum("ci,cij,cj->c", ec, M1_c, ec)
        ub = np.einsum("ci,cij,cj->c", bc, M2_c, bc)
        u_c = 0.5 * (ue + ub)
        return float(np.sum(u_c)), u_c

    def step_leapfrog(
        self,
        sys_m: dict[str, object],
        E: np.ndarray,
        B: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """One symmetric, symplectic, time-reversible Störmer-Verlet step."""
        M2_eff: csc_matrix = sys_m["M2_eff"]  # type: ignore[assignment]
        lu_M1 = sys_m["lu_M1"]
        B_half = B - (0.5 * dt) * (self.d1 @ E)
        E_new = E + dt * lu_M1.solve(self.d1T @ (M2_eff @ B_half))  # type: ignore[union-attr]
        B_new = B_half - (0.5 * dt) * (self.d1 @ E_new)
        return E_new, B_new

    def run_packet(
        self,
        sys_m: dict[str, object],
        E0: np.ndarray,
        B0: np.ndarray,
        dt: float,
        n_steps: int,
        x_det: float = 2.6,
        det_sig: float = 0.75,
        y_track_max_t: float | None = None,
        n_rev: int = 0,
    ) -> dict[str, object]:
        """Evolve Maxwell wavepacket and return arrival trace, centroid trajectory, and invariants."""
        M1_eff: csc_matrix = sys_m["M1_eff"]  # type: ignore[assignment]
        E = E0.copy()
        B = B0.copy()
        H0, u0 = self.energy_and_cells(sys_m, E, B)
        e_ref = max(float(np.linalg.norm(E0)), 1e-30)
        b_ref = max(float(np.linalg.norm(B0)), 1e-30)

        w_det = np.exp(-0.5 * ((self.cx.cell_ctr[:, 0] - x_det) / det_sig) ** 2)
        det_trace = np.zeros(n_steps + 1, dtype=np.float64)
        det_trace[0] = float(np.dot(w_det, u0))

        t_arr = np.arange(n_steps + 1, dtype=np.float64) * dt
        cx_tr = np.zeros(n_steps + 1, dtype=np.float64)
        cy_tr = np.zeros(n_steps + 1, dtype=np.float64)
        cz_tr = np.zeros(n_steps + 1, dtype=np.float64)
        u_sum0 = max(float(np.sum(u0)), 1e-30)
        cx_tr[0] = float(np.dot(u0, self.cx.cell_ctr[:, 0]) / u_sum0)
        cy_tr[0] = float(np.dot(u0, self.cx.cell_ctr[:, 1]) / u_sum0)
        cz_tr[0] = float(np.dot(u0, self.cx.cell_ctr[:, 2]) / u_sum0)

        max_dH = 0.0
        max_gauss = float(np.max(np.abs(self.d0T @ (M1_eff @ E)))) / e_ref
        max_divb = float(np.max(np.abs(self.d2 @ B))) / b_ref

        for step in range(1, n_steps + 1):
            E, B = self.step_leapfrog(sys_m, E, B, dt)
            H_now, u_now = self.energy_and_cells(sys_m, E, B)
            det_trace[step] = float(np.dot(w_det, u_now))
            u_s = max(float(np.sum(u_now)), 1e-30)
            cx_tr[step] = float(np.dot(u_now, self.cx.cell_ctr[:, 0]) / u_s)
            cy_tr[step] = float(np.dot(u_now, self.cx.cell_ctr[:, 1]) / u_s)
            cz_tr[step] = float(np.dot(u_now, self.cx.cell_ctr[:, 2]) / u_s)

            max_dH = max(max_dH, abs(H_now - H0) / max(H0, 1e-30))
            max_gauss = max(max_gauss, float(np.max(np.abs(self.d0T @ (M1_eff @ E)))) / e_ref)
            max_divb = max(max_divb, float(np.max(np.abs(self.d2 @ B))) / b_ref)

        # Parabolic sub-step detector peak arrival time
        ip = int(np.argmax(det_trace))
        if 0 < ip < len(det_trace) - 1:
            y0, y1, y2 = float(det_trace[ip - 1]), float(det_trace[ip]), float(det_trace[ip + 1])
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-30 else 0.0
        else:
            delta = 0.0
        t_peak = (ip + delta) * dt
        t_mean_det = float(np.dot(t_arr, det_trace) / max(float(np.sum(det_trace)), 1e-30))

        # Optional centroid-weighted arrival (backup/cross-check)
        # Deflection angle from velocity tangent at end of y_track window
        dy_defl = 0.0
        theta_defl = 0.0
        if y_track_max_t is not None:
            idx_end = min(n_steps, int(round(y_track_max_t / dt)))
            dy_defl = float(cy_tr[idx_end] - cy_tr[0])
            # Linear slope fit over late segment [0.65*t_end, t_end]
            i0 = max(1, int(round(0.65 * idx_end)))
            vx = float(np.polyfit(t_arr[i0 : idx_end + 1], cx_tr[i0 : idx_end + 1], 1)[0])
            vy = float(np.polyfit(t_arr[i0 : idx_end + 1], cy_tr[i0 : idx_end + 1], 1)[0])
            theta_defl = math.atan2(-vy, vx)

        # Optional time-reversal check (n_rev forward + n_rev backward)
        rev_err = 0.0
        if n_rev > 0:
            Er, Br = E0.copy(), B0.copy()
            for _ in range(n_rev):
                Er, Br = self.step_leapfrog(sys_m, Er, Br, dt)
            for _ in range(n_rev):
                Er, Br = self.step_leapfrog(sys_m, Er, Br, -dt)
            rev_err = max(
                float(np.linalg.norm(Er - E0)) / e_ref,
                float(np.linalg.norm(Br - B0)) / b_ref,
            )

        return {
            "t": t_arr,
            "det_trace": det_trace,
            "t_peak": float(t_peak),
            "t_mean_det": t_mean_det,
            "cx": cx_tr,
            "cy": cy_tr,
            "cz": cz_tr,
            "dy_defl": dy_defl,
            "theta_defl": theta_defl,
            "H0": float(H0),
            "max_dH_rel": float(max_dH),
            "max_gauss_rel": float(max_gauss),
            "max_divb_rel": float(max_divb),
            "rev_err": float(rev_err),
        }


class RiemannianKDComplex:
    """Exact metric-coupled Hybrid-Whitney Kahler-Dirac & Hodge complex on ball or carved shell."""

    def __init__(self, R_phys: float = 5.5, r_H: float | None = None) -> None:
        self.R_phys = float(R_phys)
        self.r_H = None if r_H is None else float(r_H)
        cx_full = PrunedWhitneyAKNComplex(R_phys=R_phys)

        d0_coo = cx_full.d0.tocoo()
        tail_f = np.empty(cx_full.N1, dtype=np.int32)
        head_f = np.empty(cx_full.N1, dtype=np.int32)
        tail_f[d0_coo.row[d0_coo.data < 0.0]] = d0_coo.col[d0_coo.data < 0.0]
        head_f[d0_coo.row[d0_coo.data > 0.0]] = d0_coo.col[d0_coo.data > 0.0]
        e0, e1, e2, e3 = (
            cx_full.cell_en[:, 0],
            cx_full.cell_en[:, 1],
            cx_full.cell_en[:, 2],
            cx_full.cell_en[:, 3],
        )
        vn_full = np.ascontiguousarray(
            np.column_stack([tail_f[e0], tail_f[e2], tail_f[e1], tail_f[e3], head_f[e0], head_f[e2], head_f[e1], head_f[e3]]),
            dtype=np.int32,
        )

        if r_H is None:
            keep_c = np.ones(cx_full.N3, dtype=bool)
        else:
            keep_c = np.linalg.norm(cx_full.cell_ctr, axis=1) >= float(r_H)

        used_v = np.zeros(cx_full.N0, dtype=bool)
        used_e = np.zeros(cx_full.N1, dtype=bool)
        used_f = np.zeros(cx_full.N2, dtype=bool)
        used_v[vn_full[keep_c].ravel()] = True
        used_e[cx_full.cell_en[keep_c].ravel()] = True
        used_f[cx_full.cell_fn[keep_c].ravel()] = True

        self.N0 = int(np.sum(used_v))
        self.N1 = int(np.sum(used_e))
        self.N2 = int(np.sum(used_f))
        self.N3 = int(np.sum(keep_c))
        self.N_tot = self.N0 + self.N1 + self.N2 + self.N3
        self.chi = self.N0 - self.N1 + self.N2 - self.N3

        v2n = np.full(cx_full.N0, -1, dtype=np.int32)
        e2n = np.full(cx_full.N1, -1, dtype=np.int32)
        f2n = np.full(cx_full.N2, -1, dtype=np.int32)
        v2n[used_v] = np.arange(self.N0, dtype=np.int32)
        e2n[used_e] = np.arange(self.N1, dtype=np.int32)
        f2n[used_f] = np.arange(self.N2, dtype=np.int32)

        self.d0: csc_matrix = cx_full.d0[used_e][:, used_v].tocsc()
        self.d1: csc_matrix = cx_full.d1[used_f][:, used_e].tocsc()
        self.d2: csc_matrix = cx_full.d2[keep_c][:, used_f].tocsc()
        self.d0.eliminate_zeros()
        self.d1.eliminate_zeros()
        self.d2.eliminate_zeros()
        self.d0T: csc_matrix = self.d0.T.tocsc()
        self.d1T: csc_matrix = self.d1.T.tocsc()
        self.d2T: csc_matrix = self.d2.T.tocsc()

        d1d0 = self.d1 @ self.d0
        d1d0.eliminate_zeros()
        d2d1 = self.d2 @ self.d1
        d2d1.eliminate_zeros()
        self.nnz_d1d0 = int(d1d0.nnz)
        self.nnz_d2d1 = int(d2d1.nnz)
        assert self.nnz_d1d0 == 0 and self.nnz_d2d1 == 0

        d2_abs = np.abs(self.d2)
        n_comp, _ = connected_components(d2_abs @ d2_abs.T, directed=False)
        self.face_components = int(n_comp)
        assert self.face_components == 1, f"Expected face_components == 1, got {self.face_components}"

        expected_chi = 1 if r_H is None else 2
        assert self.chi == expected_chi, f"Expected chi={expected_chi}, got {self.chi}"

        self.pos0 = np.ascontiguousarray(cx_full.pos0[used_v], dtype=np.float64)
        self.edge_vec = np.ascontiguousarray(cx_full.edge_vec[used_e], dtype=np.float64)
        self.edge_mid = np.ascontiguousarray(cx_full.edge_mid[used_e], dtype=np.float64)
        self.f_nrm = np.ascontiguousarray(cx_full.f_nrm[used_f], dtype=np.float64)
        self.f_area = np.ascontiguousarray(cx_full.f_area[used_f], dtype=np.float64)
        self.f_ctr = np.ascontiguousarray(cx_full.f_ctr[used_f], dtype=np.float64)
        self.cell_ctr = np.ascontiguousarray(cx_full.cell_ctr[keep_c], dtype=np.float64)
        self.cell_vn = np.ascontiguousarray(v2n[vn_full[keep_c]], dtype=np.int32)
        self.cell_en = np.ascontiguousarray(e2n[cx_full.cell_en[keep_c]], dtype=np.int32)
        self.cell_fn = np.ascontiguousarray(f2n[cx_full.cell_fn[keep_c]], dtype=np.int32)

        c_indices = np.nonzero(keep_c)[0]
        self.E_cells = np.ascontiguousarray(
            [np.column_stack([_B_PAR[:, a], _B_PAR[:, b], _B_PAR[:, c]]) for (a, b, c) in (cx_full.cell_abc[i] for i in c_indices)],
            dtype=np.float64,
        )
        self.vol0 = np.abs(np.linalg.det(self.E_cells))

        # Edge endpoints and 3-pt Gauss-Legendre points for exact 1-form projection
        d0_c = self.d0.tocoo()
        self.tail = np.empty(self.N1, dtype=np.int32)
        self.head = np.empty(self.N1, dtype=np.int32)
        self.tail[d0_c.row[d0_c.data < 0.0]] = d0_c.col[d0_c.data < 0.0]
        self.head[d0_c.row[d0_c.data > 0.0]] = d0_c.col[d0_c.data > 0.0]
        self.gl3_pts = self.pos0[self.tail][:, None, :] + _GL3_X[None, :, None] * self.edge_vec[:, None, :]

        # Precompute COO row/col indices for fast mass matrix assembly
        ii0, jj0 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
        self._r0 = np.ascontiguousarray(self.cell_vn[:, ii0].ravel(), dtype=np.int32)
        self._c0 = np.ascontiguousarray(self.cell_vn[:, jj0].ravel(), dtype=np.int32)
        ii1, jj1 = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
        self._r1 = np.ascontiguousarray(self.cell_en[:, ii1].ravel(), dtype=np.int32)
        self._c1 = np.ascontiguousarray(self.cell_en[:, jj1].ravel(), dtype=np.int32)
        ii2, jj2 = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
        self._r2 = np.ascontiguousarray(self.cell_fn[:, ii2].ravel(), dtype=np.int32)
        self._c2 = np.ascontiguousarray(self.cell_fn[:, jj2].ravel(), dtype=np.int32)

        # Boundary & inner-horizon S^2 face orientation
        f_inc = np.asarray(np.abs(self.d2).sum(axis=0)).ravel()
        self.bdy_f = f_inc == 1
        if r_H is None:
            self.inner_bdy_f = np.zeros(self.N2, dtype=bool)
            self.inner_bdy_idx = np.empty(0, dtype=np.int32)
            self.inner_bdy_sgn = np.empty(0, dtype=np.float64)
        else:
            r_mid = 0.5 * (float(r_H) + float(R_phys))
            r_f = np.linalg.norm(self.f_ctr, axis=1)
            self.inner_bdy_f = self.bdy_f & (r_f < r_mid)
            self.inner_bdy_idx = np.nonzero(self.inner_bdy_f)[0].astype(np.int32)
            self.inner_bdy_sgn = np.sign(np.sum(self.f_ctr[self.inner_bdy_idx] * self.f_nrm[self.inner_bdy_idx], axis=1))
            assert len(self.inner_bdy_idx) > 0 and np.all(np.abs(self.inner_bdy_sgn) == 1.0)

        self.r_v = np.linalg.norm(self.pos0, axis=1)

    def assemble_masses(
        self,
        g_cells: np.ndarray,
        m0_mode: str = "lumped",
    ) -> dict[str, object]:
        """Assemble ``(M0, M1, M2, M3)`` for cell SPD metric batch ``g_cells``."""
        ones_alpha = np.ones(self.N3, dtype=np.float64)
        M1, M2, _, _, vol_g = _assemble_m1_m2_batch(
            alpha_cells=ones_alpha,
            g_cells=np.asarray(g_cells, dtype=np.float64),
            E_cells=self.E_cells,
            vol0=self.vol0,
            r1=self._r1,
            c1=self._c1,
            r2=self._r2,
            c2=self._c2,
            n1=self.N1,
            n2=self.N2,
        )
        if m0_mode == "lumped":
            w_lump = np.repeat(0.125 * vol_g, 8)
            s0 = np.bincount(self.cell_vn.ravel(), weights=w_lump, minlength=self.N0)
            M0: csc_matrix = diags(s0, format="csc")
            inv_s0: np.ndarray | None = 1.0 / s0
            lu_M0 = None
        elif m0_mode == "consistent":
            M0_c = vol_g[:, None, None] * _M0_REF[None, :, :]
            M0 = coo_matrix((M0_c.ravel(), (self._r0, self._c0)), shape=(self.N0, self.N0)).tocsc()
            M0 = (0.5 * (M0 + M0.T)).tocsc()
            inv_s0 = None
            lu_M0 = splu(M0)
        else:
            raise ValueError(f"Unsupported m0_mode: {m0_mode!r}")

        M3 = diags(1.0 / vol_g, format="csc")
        return {
            "M0": M0,
            "M1": M1,
            "M2": M2,
            "M3": M3,
            "vol_g": vol_g,
            "m0_mode": m0_mode,
            "inv_s0": inv_s0,
            "lu_M0": lu_M0,
        }

    def build_kd_operators(
        self,
        masses: dict[str, object],
        m0_mass: float = 0.0,
    ) -> tuple[csc_matrix, csc_matrix, csc_matrix]:
        """Return ``(M, A_M, H_M)`` where ``A_M = M D - D^T M`` and ``H_M = i A_M + m0_mass M Gamma``."""
        M0: csc_matrix = masses["M0"]  # type: ignore[assignment]
        M1: csc_matrix = masses["M1"]  # type: ignore[assignment]
        M2: csc_matrix = masses["M2"]  # type: ignore[assignment]
        M3: csc_matrix = masses["M3"]  # type: ignore[assignment]
        N0, N1, N2, N3 = self.N0, self.N1, self.N2, self.N3
        M = block_diag([M0, M1, M2, M3], format="csc")
        D_op = bmat(
            [
                [csc_matrix((N0, N0)), csc_matrix((N0, N1)), csc_matrix((N0, N2)), csc_matrix((N0, N3))],
                [self.d0, csc_matrix((N1, N1)), csc_matrix((N1, N2)), csc_matrix((N1, N3))],
                [csc_matrix((N2, N0)), self.d1, csc_matrix((N2, N2)), csc_matrix((N2, N3))],
                [csc_matrix((N3, N0)), csc_matrix((N3, N1)), self.d2, csc_matrix((N3, N3))],
            ],
            format="csc",
        )
        A_M = (M @ D_op - D_op.T @ M).tocsc()
        if m0_mass != 0.0:
            gam = np.concatenate(
                [
                    np.ones(N0, dtype=np.float64),
                    -np.ones(N1, dtype=np.float64),
                    np.ones(N2, dtype=np.float64),
                    -np.ones(N3, dtype=np.float64),
                ]
            )
            H_M = (1j * A_M + float(m0_mass) * (M @ diags(gam, format="csc"))).tocsc()
        else:
            H_M = (1j * A_M).tocsc()
        return M, A_M, H_M

    def _apply_M0_inv(self, masses: dict[str, object], v: np.ndarray) -> np.ndarray:
        if masses["inv_s0"] is not None:
            return masses["inv_s0"] * v  # type: ignore[operator]
        return masses["lu_M0"].solve(v)  # type: ignore[union-attr]

    def verify_cochain_invariants(self, g_cells: np.ndarray, m0_mode: str = "lumped") -> dict[str, float]:
        """Verify nilpotency, M-Hermiticity, and exact longitudinal Delta_0 <-> Delta_1 pairing."""
        masses = self.assemble_masses(g_cells, m0_mode=m0_mode)
        M, A_M, H_M = self.build_kd_operators(masses, m0_mass=0.7)
        M0: csc_matrix = masses["M0"]  # type: ignore[assignment]
        M1: csc_matrix = masses["M1"]  # type: ignore[assignment]
        M2: csc_matrix = masses["M2"]  # type: ignore[assignment]

        diff_h = H_M - H_M.conj().T
        diff_a = A_M + A_M.T
        h_err = float(np.max(np.abs(diff_h.data)) / np.max(np.abs(H_M.data))) if (diff_h.nnz and H_M.nnz) else 0.0
        a_err = float(np.max(np.abs(diff_a.data)) / np.max(np.abs(A_M.data))) if (diff_a.nnz and A_M.nnz) else 0.0

        L0 = (self.d0T @ M1 @ self.d0).tocsc()
        evals, evecs = eigsh(L0, k=4, M=M0, sigma=0.05, which="LM", tol=1e-13)
        idx = int(np.argmax(evals))
        u0 = evecs[:, idx]
        lam0 = float(evals[idx])
        u1 = self.d0 @ u0
        lhs = self.d1T @ (M2 @ (self.d1 @ u1)) + M1 @ (self.d0 @ self._apply_M0_inv(masses, self.d0T @ (M1 @ u1)))
        rhs = lam0 * (M1 @ u1)
        pair_err = float(np.linalg.norm(lhs - rhs) / max(float(np.linalg.norm(rhs)), 1e-30))
        return {
            "nnz_d1d0": float(self.nnz_d1d0),
            "nnz_d2d1": float(self.nnz_d2d1),
            "herm_err": h_err,
            "skew_err": a_err,
            "pair_err": pair_err,
        }

    def project_1form_gl3(self, field_fn) -> np.ndarray:
        """Project vector field ``field_fn(pts_Nx3) -> (N,3)`` onto edges via 3-pt Gauss-Legendre."""
        flat = self.gl3_pts.reshape(-1, 3)
        vals = np.asarray(field_fn(flat), dtype=np.float64).reshape(self.N1, 3, 3)
        avg = np.einsum("q,eqd->ed", _GL3_W, vals)
        return np.sum(avg * self.edge_vec, axis=1)

    def rayleigh_hodge_0_and_1(
        self,
        masses: dict[str, object],
        u0: np.ndarray,
        u1: np.ndarray,
    ) -> dict[str, float]:
        """Compute exact Rayleigh quotients of ``Delta_H^(0)`` and ``Delta_H^(1) = curl + div``."""
        M0: csc_matrix = masses["M0"]  # type: ignore[assignment]
        M1: csc_matrix = masses["M1"]  # type: ignore[assignment]
        M2: csc_matrix = masses["M2"]  # type: ignore[assignment]

        n0 = float(u0 @ (M0 @ u0))
        e0 = float((self.d0 @ u0) @ (M1 @ (self.d0 @ u0))) / max(n0, 1e-30)

        n1 = float(u1 @ (M1 @ u1))
        d1u1 = self.d1 @ u1
        e1_curl = float(d1u1 @ (M2 @ d1u1)) / max(n1, 1e-30)
        cod = self.d0T @ (M1 @ u1)
        e1_div = float(cod @ self._apply_M0_inv(masses, cod)) / max(n1, 1e-30)
        return {
            "E0": e0,
            "E1_curl": e1_curl,
            "E1_div": e1_div,
            "E1": e1_curl + e1_div,
            "dE": (e1_curl + e1_div) - e0,
        }

    def lowest_dirichlet_0_and_1trans(
        self,
        g_cells: np.ndarray,
        margin: float = 0.8,
        k: int = 4,
        alpha_pen: float = 50.0,
        m0_mode: str = "lumped",
    ) -> dict[str, object]:
        """Compute lowest ``k`` interior Dirichlet eigenvalues of ``Delta_H^(0)`` and ``Delta_H^(1,trans)``."""
        masses = self.assemble_masses(g_cells, m0_mode=m0_mode)
        M0: csc_matrix = masses["M0"]  # type: ignore[assignment]
        M1: csc_matrix = masses["M1"]  # type: ignore[assignment]
        M2: csc_matrix = masses["M2"]  # type: ignore[assignment]

        iv = self.r_v < (self.R_phys - float(margin))
        # Exact relative Dirichlet subcomplex: u0=0 on ~iv, u1=0 on edges with neither endpoint in iv
        # Guarantees d1[:, ie] @ d0[ie, iv] == (d1 @ d0)[:, iv] == 0 identically!
        ie = iv[self.tail] | iv[self.head]
        d0_ii = self.d0[ie][:, iv].tocsc()
        d1_i = self.d1[:, ie].tocsc()
        M0_ii = M0[iv][:, iv].tocsc()
        M1_ii = M1[ie][:, ie].tocsc()

        L0_ii = (d0_ii.T @ M1_ii @ d0_ii).tocsc()
        eval0, _ = eigsh(L0_ii, k=k, M=M0_ii, sigma=-1e-4, which="LM", tol=1e-12)
        eval0 = np.sort(np.real(eval0))

        C1_ii = (d1_i.T @ M2 @ d1_i).tocsc()
        if m0_mode == "lumped":
            inv_m0_ii = diags(1.0 / M0_ii.diagonal(), format="csc")
            P_div = (float(alpha_pen) * (M1_ii @ d0_ii @ inv_m0_ii @ d0_ii.T @ M1_ii)).tocsc()
            L1_pen = (C1_ii + P_div).tocsc()
            eval1, evec1 = eigsh(L1_pen, k=k, M=M1_ii, sigma=-1e-4, which="LM", tol=1e-12)
            order = np.argsort(np.real(eval1))
            eval1 = np.real(eval1[order])
            evec1 = np.real(evec1[:, order])
            div_fracs = []
            for j in range(k):
                u = evec1[:, j]
                cod = d0_ii.T @ (M1_ii @ u)
                d_norm = float(cod @ (inv_m0_ii @ cod))
                u_norm = max(float(u @ (M1_ii @ u)), 1e-30)
                div_fracs.append(d_norm / u_norm)
        else:
            lu_m0_ii = splu(M0_ii)
            lu_L1_shift = splu((C1_ii + 0.05 * M1_ii).tocsc())
            # Exact saddle-free action via dense-free LinearOperator on shifted penalty operator
            def _a_mat(v: np.ndarray) -> np.ndarray:
                cod = d0_ii.T @ (M1_ii @ v)
                return C1_ii @ v + float(alpha_pen) * (M1_ii @ (d0_ii @ lu_m0_ii.solve(cod)))

            n_ie = int(np.sum(ie))
            A_op = LinearOperator((n_ie, n_ie), matvec=_a_mat, dtype=np.float64)
            M_pre = LinearOperator((n_ie, n_ie), matvec=lu_L1_shift.solve, dtype=np.float64)
            rng = np.random.default_rng(17)
            X0 = rng.standard_normal((n_ie, k + 4))
            w_all, V_all = lobpcg(A_op, X0, B=M1_ii, M=M_pre, largest=False, tol=1e-10, maxiter=250)
            order = np.argsort(w_all)[:k]
            eval1 = np.real(w_all[order])
            evec1 = np.real(V_all[:, order])
            div_fracs = []
            for j in range(k):
                u = evec1[:, j]
                cod = d0_ii.T @ (M1_ii @ u)
                d_norm = float(cod @ lu_m0_ii.solve(cod))
                u_norm = max(float(u @ (M1_ii @ u)), 1e-30)
                div_fracs.append(d_norm / u_norm)

        return {
            "eval0": eval0,
            "eval1_trans": eval1,
            "max_div_frac": float(np.max(div_fracs)),
            "n_int_v": int(np.sum(iv)),
            "n_int_e": int(np.sum(ie)),
        }

    def evolve_kd_midpoint(
        self,
        g_cells: np.ndarray,
        psi0: np.ndarray,
        m0: float = 1.0,
        dt: float = 0.04,
        n_steps: int = 80,
        m0_mode: str = "lumped",
        rtol: float = 1e-13,
    ) -> dict[str, object]:
        """Unitary implicit-midpoint evolution of ``i M dpsi/dt = H_M psi`` via block-preconditioned GMRES."""
        masses = self.assemble_masses(g_cells, m0_mode=m0_mode)
        M, _, H_M = self.build_kd_operators(masses, m0_mass=m0)
        M0: csc_matrix = masses["M0"]  # type: ignore[assignment]
        M1: csc_matrix = masses["M1"]  # type: ignore[assignment]
        M2: csc_matrix = masses["M2"]  # type: ignore[assignment]
        M3: csc_matrix = masses["M3"]  # type: ignore[assignment]

        inv_s0 = masses["inv_s0"]
        lu_M0 = masses["lu_M0"]
        lu_M1 = splu(M1)
        lu_M2 = splu(M2)
        inv_s3 = 1.0 / M3.diagonal()
        N0, N1, N2 = self.N0, self.N1, self.N2
        s1 = N0 + N1
        s2 = s1 + N2

        def _minv(x: np.ndarray) -> np.ndarray:
            out = np.empty_like(x)
            x0, x1, x2, x3 = x[:N0], x[N0:s1], x[s1:s2], x[s2:]
            if inv_s0 is not None:
                out[:N0] = inv_s0 * x0  # type: ignore[operator]
            else:
                out[:N0] = lu_M0.solve(x0.real) + 1j * lu_M0.solve(x0.imag)  # type: ignore[union-attr]
            out[N0:s1] = lu_M1.solve(x1.real) + 1j * lu_M1.solve(x1.imag)
            out[s1:s2] = lu_M2.solve(x2.real) + 1j * lu_M2.solve(x2.imag)
            out[s2:] = inv_s3 * x3
            return out

        LHS = (M + (0.5j * dt) * H_M).tocsc()
        RHS = (M - (0.5j * dt) * H_M).tocsc()
        M_pre = LinearOperator((self.N_tot, self.N_tot), matvec=_minv, dtype=np.complex128)

        psi = psi0.astype(np.complex128, copy=True)
        norm0 = float(np.real(np.vdot(psi, M @ psi)))
        psi /= math.sqrt(max(norm0, 1e-30))
        norm0 = float(np.real(np.vdot(psi, M @ psi)))
        E0_val = float(np.real(np.vdot(psi, H_M @ psi)))

        max_norm_drift = 0.0
        max_E_drift = 0.0
        max_gmres_info = 0
        for _ in range(n_steps):
            b = RHS @ psi
            psi_new, info = gmres(LHS, b, x0=psi, M=M_pre, rtol=rtol, atol=1e-15, restart=40, maxiter=200)
            max_gmres_info = max(max_gmres_info, int(info))
            if info != 0:
                raise RuntimeError(f"GMRES did not converge in evolve_kd_midpoint (info={info}).")
            psi = psi_new
            n_now = float(np.real(np.vdot(psi, M @ psi)))
            e_now = float(np.real(np.vdot(psi, H_M @ psi)))
            max_norm_drift = max(max_norm_drift, abs(n_now - norm0))
            max_E_drift = max(max_E_drift, abs(e_now - E0_val) / max(abs(E0_val), 1.0))

        # Return normalized 1-form spatial centroid & final state
        u1 = psi[N0:s1]
        ec = u1[self.cell_en]
        det_g = np.linalg.det(g_cells)
        vol_g = self.vol0 * np.sqrt(det_g)
        G_c = np.einsum("cia,cij,cjb->cab", self.E_cells, g_cells, self.E_cells)
        M1_c = vol_g[:, None, None] * np.einsum("cab,abij->cij", np.linalg.inv(G_c), _T1)
        u1_c = np.maximum(np.real(np.einsum("ci,cij,cj->c", np.conj(ec), M1_c, ec)), 0.0)
        ctr1 = np.sum(u1_c[:, None] * self.cell_ctr, axis=0) / max(float(np.sum(u1_c)), 1e-30)
        return {
            "psi_final": psi,
            "norm0": norm0,
            "E0": E0_val,
            "max_norm_drift": float(max_norm_drift),
            "max_E_drift": float(max_E_drift),
            "max_gmres_info": int(max_gmres_info),
            "ctr1_final": ctr1,
        }

    def lowest_hodge2_eigs(
        self,
        g_cells: np.ndarray,
        k: int = 6,
        tol: float = 1e-12,
        maxiter: int = 250,
        seed: int = 42,
    ) -> dict[str, object]:
        """Compute lowest ``k`` eigenvalues of ``Delta_H^(2)(g)`` via preconditioned LOBPCG."""
        masses = self.assemble_masses(g_cells, m0_mode="lumped")
        M1: csc_matrix = masses["M1"]  # type: ignore[assignment]
        M2: csc_matrix = masses["M2"]  # type: ignore[assignment]
        M3: csc_matrix = masses["M3"]  # type: ignore[assignment]

        lu_M1 = splu(M1)
        d2T_M3_d2 = (self.d2T @ M3 @ self.d2).tocsc()

        # Sparse surrogate preconditioner (diagonal M1^{-1} inside d1 d1^T + shift)
        d1_inv = diags(1.0 / M1.diagonal(), format="csc")
        P_mat = (d2T_M3_d2 + M2 @ self.d1 @ d1_inv @ self.d1T @ M2 + 0.05 * M2).tocsc()
        lu_P = splu(P_mat)

        def _a_mat(v: np.ndarray) -> np.ndarray:
            t1 = d2T_M3_d2 @ v
            cod = self.d1T @ (M2 @ v)
            t2 = M2 @ (self.d1 @ lu_M1.solve(cod))
            return t1 + t2

        A_op = LinearOperator((self.N2, self.N2), matvec=_a_mat, dtype=np.float64)
        P_op = LinearOperator((self.N2, self.N2), matvec=lu_P.solve, dtype=np.float64)

        rng = np.random.default_rng(seed)
        n_block = k + 4
        X0 = rng.standard_normal((self.N2, n_block))
        w_all, V_all = lobpcg(A_op, X0, B=M2, M=P_op, largest=False, tol=tol, maxiter=maxiter)
        order = np.argsort(w_all)
        evals = np.real(w_all[order[:k]])
        evecs = np.real(V_all[:, order[:k]])

        # Verify harmonic mode residuals explicitly
        w0 = evecs[:, 0]
        nrm_m2 = math.sqrt(max(float(w0 @ (M2 @ w0)), 1e-30))
        w0 = w0 / nrm_m2
        d2w0 = self.d2 @ w0
        res_d2 = float(np.linalg.norm(d2w0))
        res_d2_M3 = math.sqrt(max(float(d2w0 @ (M3 @ d2w0)), 0.0))
        res_cod = float(np.linalg.norm(self.d1T @ (M2 @ w0)))

        # Eigenpair residual check across all k modes
        eig_res = []
        for j in range(k):
            vj = evecs[:, j]
            nm = math.sqrt(max(float(vj @ (M2 @ vj)), 1e-30))
            vj = vj / nm
            r = _a_mat(vj) - evals[j] * (M2 @ vj)
            eig_res.append(float(np.linalg.norm(r) / max(float(np.linalg.norm(M2 @ vj)), 1e-30)))

        flux_s2 = 0.0
        if len(self.inner_bdy_idx) > 0:
            flux_s2 = float(np.sum(self.inner_bdy_sgn * w0[self.inner_bdy_idx]))

        return {
            "evals": evals,
            "w0": w0,
            "res_d2": res_d2,
            "res_d2_M3": res_d2_M3,
            "res_cod": res_cod,
            "max_eig_res": float(np.max(eig_res)),
            "eig_res": eig_res,
            "flux_s2": flux_s2,
        }


__all__ = [
    "BornInfeldWhitneyGravitySolver",
    "MetricMaxwell3p1Engine",
    "RiemannianKDComplex",
    "continuum_schw_tidal_exact_avg",
    "make_isotropic_conformal_metric",
    "make_ppn_metric_cells",
    "s3_h3_omega",
    "schw_isotropic_omega",
    "traceless_expm_batch",
    "traceless_strain_matrix",
]
