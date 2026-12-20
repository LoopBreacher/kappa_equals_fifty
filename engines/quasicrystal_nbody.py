r"""Live variational N-body engine on the frustrated 12-face 6D -> 3D quasicrystal graph."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial import cKDTree

from core.quasicrystal_6d3d import IcosahedralQuasicrystal6D3D


class QuasicrystalVariationalNBody:
    r"""C^2 Wendland Partition-of-Unity variational N-body engine on an aperiodic quasicrystal.

    All field solves execute strictly via Jacobi-preconditioned Conjugate Gradient
    (PCG) over static CSR sparse matrices built once from the frustrated 12-face
    ``IcosahedralQuasicrystal6D3D`` edge network (zero FFTs, zero background grids).
    Particle-to-graph coupling uses fixed-width ``(N_p, k_neigh)`` neighbor arrays
    with no jagged Python loops in the hot Velocity Verlet path, maintaining a
    compact fixed-width CSR sparse array layout.
    """

    def __init__(
        self,
        qc: IcosahedralQuasicrystal6D3D,
        bdy_margin: float = 1.0,
        h_kern: float = 1.65,
        k_neigh: int = 40,
    ) -> None:
        self.qc = qc
        self.n_sites: int = int(qc.N_sites)
        self.n_edges: int = int(len(qc.edges))
        self.bdy_margin: float = float(bdy_margin)
        self.h_kern: float = float(h_kern)
        self.k_neigh: int = int(k_neigh)
        self.r_wall: float = float(qc.R_phys - self.bdy_margin - 1.0)
        if self.r_wall <= 0.0:
            raise ValueError(
                f"Quasicrystal R_phys={qc.R_phys} too small for bdy_margin={self.bdy_margin}"
            )

        self.pos_sites: np.ndarray = np.ascontiguousarray(qc.pos_3d, dtype=np.float64)
        self.bdy_mask: np.ndarray = np.ascontiguousarray(
            qc.r_3d > (qc.R_phys - self.bdy_margin), dtype=bool
        )
        self.int_mask: np.ndarray = ~self.bdy_mask
        self.int_idx: np.ndarray = np.ascontiguousarray(
            np.flatnonzero(self.int_mask), dtype=np.int32
        )

        # Static CSR edge-to-site incidence operator (+1 at ei, -1 at ej)
        ei = np.ascontiguousarray(qc.edges[:, 0], dtype=np.int32)
        ej = np.ascontiguousarray(qc.edges[:, 1], dtype=np.int32)
        e_idx = np.arange(self.n_edges, dtype=np.int32)
        rows_b = np.concatenate([ei, ej])
        cols_b = np.concatenate([e_idx, e_idx])
        vals_b = np.concatenate(
            [np.ones(self.n_edges, dtype=np.float64), -np.ones(self.n_edges, dtype=np.float64)]
        )
        self.B_inc: csr_matrix = coo_matrix(
            (vals_b, (rows_b, cols_b)), shape=(self.n_sites, self.n_edges)
        ).tocsr()
        self.B_inc_T: csr_matrix = self.B_inc.T.tocsr()

        # Symmetric full graph Laplacian & strictly SPD interior block with Jacobi preconditioner
        l_full = (self.B_inc @ self.B_inc_T).tocsr()
        self.L_int: csr_matrix = l_full[self.int_idx][:, self.int_idx].tocsr()
        self.inv_diag_int: np.ndarray = np.ascontiguousarray(
            1.0 / np.maximum(self.L_int.diagonal(), 1.0), dtype=np.float64
        )

        # Ensure static cKDTree fixed-width K neighborhood fully encloses h_kern
        self.site_tree: cKDTree = cKDTree(self.pos_sites)
        d_chk, _ = self.site_tree.query(self.pos_sites[self.int_mask], k=self.k_neigh)
        self.min_dist_to_k_neigh: float = float(np.min(d_chk[:, -1]))
        assert self.min_dist_to_k_neigh > self.h_kern, (
            f"k_neigh={self.k_neigh} cutoff {self.min_dist_to_k_neigh:.4f} <= h_kern={self.h_kern}"
        )

    def solve_graph_pcg(
        self,
        rhs_full: np.ndarray,
        x0_full: np.ndarray | None = None,
        tol: float = 1e-9,
        max_iter: int = 250,
    ) -> tuple[np.ndarray, float, int]:
        """Solve ``L_int x = rhs_full[int_idx]`` via Jacobi-preconditioned CG."""
        b = rhs_full[self.int_idx]
        bnorm = float(np.linalg.norm(b))
        phi_full = np.zeros(self.n_sites, dtype=np.float64)
        if bnorm < 1e-30:
            return phi_full, 0.0, 0

        x = (
            np.zeros_like(b)
            if x0_full is None
            else np.ascontiguousarray(x0_full[self.int_idx], dtype=np.float64).copy()
        )
        r = b - self.L_int.dot(x)
        rel_res = float(np.linalg.norm(r)) / bnorm
        if rel_res <= tol:
            phi_full[self.int_idx] = x
            return phi_full, rel_res, 0

        z = self.inv_diag_int * r
        p = z.copy()
        rz = float(np.dot(r, z))
        iters = 0

        for it in range(1, max_iter + 1):
            iters = it
            ap = self.L_int.dot(p)
            p_ap = float(np.dot(p, ap))
            if p_ap <= 1e-30:
                break
            alpha_cg = rz / p_ap
            x += alpha_cg * p
            r -= alpha_cg * ap
            rel_res = float(np.linalg.norm(r)) / bnorm
            if rel_res <= tol:
                break
            z = self.inv_diag_int * r
            rz_new = float(np.dot(r, z))
            p *= rz_new / max(rz, 1e-30)
            p += z
            rz = rz_new

        phi_full[self.int_idx] = x
        return phi_full, rel_res, iters

    def deposit_and_cache(
        self, pos_p: np.ndarray, m_p: np.ndarray
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Deposit particles via C^2 Wendland Partition-of-Unity and cache gradient factors."""
        pos_arr = np.ascontiguousarray(np.atleast_2d(pos_p), dtype=np.float64)
        m_arr = np.ascontiguousarray(np.atleast_1d(m_p), dtype=np.float64)

        dists, nbr_idx = self.site_tree.query(pos_arr, k=self.k_neigh)
        nbr_idx = np.ascontiguousarray(nbr_idx, dtype=np.int32)
        q = dists / self.h_kern
        mask = q < 1.0
        q_c = np.where(mask, q, 1.0)
        omq = 1.0 - q_c

        psi = np.where(mask, (omq**4) * (1.0 + 4.0 * q_c), 0.0)
        s_p = np.sum(psi, axis=1, keepdims=True)
        if not np.all(s_p > 0.0):
            raise ValueError("Particle outside quasicrystal kernel support (S_p <= 0)")
        w = np.ascontiguousarray(psi / s_p, dtype=np.float64)

        rho = np.zeros(self.n_sites, dtype=np.float64)
        np.add.at(rho, nbr_idx.ravel(), (m_arr[:, None] * w).ravel())

        coeff = np.where(mask, (-20.0 / (self.h_kern**2)) * (omq**3), 0.0)
        grad_psi = np.ascontiguousarray(
            coeff[:, :, None] * (pos_arr[:, None, :] - self.pos_sites[nbr_idx]),
            dtype=np.float64,
        )
        return rho, (nbr_idx, w, grad_psi, s_p)

    def eval_potential_at_particles(
        self,
        phi_tot: np.ndarray,
        cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> np.ndarray:
        """Evaluate Partition-of-Unity interpolated potential at particle positions."""
        nbr_idx, w, _, _ = cache
        return np.sum(w * phi_tot[nbr_idx], axis=1)

    def eval_variational_accel(
        self,
        phi_tot: np.ndarray,
        cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> np.ndarray:
        r"""Compute exact variational acceleration ``-(1/m_p) dW_G/dx_p`` from cached weights."""
        nbr_idx, w, grad_psi, s_p = cache
        phi_nbr = phi_tot[nbr_idx]
        phi_bar = np.sum(w * phi_nbr, axis=1, keepdims=True)
        return -np.sum((phi_nbr - phi_bar)[:, :, None] * grad_psi, axis=1) / s_p

    def step_field(
        self,
        pos_p: np.ndarray,
        m_p: np.ndarray,
        j_cap: float,
        alpha: float = 0.0,
        pN_prev: np.ndarray | None = None,
        pT_prev: np.ndarray | None = None,
        tol: float = 1e-9,
        max_iter: int = 250,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int, float, int]:
        """Solve linear + per-edge Born-Infeld field equations and variational accelerations."""
        rho, cache = self.deposit_and_cache(pos_p, m_p)
        phi_n, res_n, it_n = self.solve_graph_pcg(
            -rho, x0_full=pN_prev, tol=tol, max_iter=max_iter
        )

        dphi = -self.B_inc_T.dot(phi_n)
        adp = np.abs(dphi)
        over = adp > j_cap
        n_over = int(np.count_nonzero(over))
        max_dphi = float(np.max(adp)) if adp.size else 0.0

        excess = np.where(over, adp - j_cap, 0.0)
        w_g = float(np.sum(-0.5 * dphi * dphi + 0.5 * alpha * excess * excess))

        if alpha == 0.0 or n_over == 0:
            acc = self.eval_variational_accel(phi_n, cache)
            return acc, phi_n, phi_n, w_g, max_dphi, n_over, res_n, it_n

        j_eff = dphi - np.where(over, alpha * np.sign(dphi) * excess, 0.0)
        rhs_tot = -self.B_inc.dot(j_eff)
        phi_tot, res_t, it_t = self.solve_graph_pcg(
            rhs_tot, x0_full=pT_prev, tol=tol, max_iter=max_iter
        )
        acc = self.eval_variational_accel(phi_tot, cache)
        return acc, phi_n, phi_tot, w_g, max_dphi, n_over, max(res_n, res_t), it_n + it_t

    def apply_spherical_wall(self, pos: np.ndarray, vel: np.ndarray) -> int:
        """Reflect stray halo particles inside ``r_wall`` to stay clear of the Dirichlet rim."""
        r = np.linalg.norm(pos, axis=1)
        out = r > self.r_wall
        n_b = int(np.count_nonzero(out))
        if n_b == 0:
            return 0

        idx_out = np.flatnonzero(out)
        n_hat = pos[idx_out] / r[idx_out, None]
        r_new = np.clip(2.0 * self.r_wall - r[idx_out], 0.5 * self.r_wall, self.r_wall)
        pos[idx_out] = r_new[:, None] * n_hat

        vr = np.sum(vel[idx_out] * n_hat, axis=1)
        outward = vr > 0.0
        if np.any(outward):
            idx_flip = idx_out[outward]
            vel[idx_flip] -= 2.0 * vr[outward, None] * n_hat[outward]
        return n_b

    def kdk_step_self_consistent(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        acc: np.ndarray,
        m_p: np.ndarray,
        dt: float,
        j_cap: float,
        alpha: float = 0.0,
        pN_prev: np.ndarray | None = None,
        pT_prev: np.ndarray | None = None,
        tol: float = 1e-9,
        max_iter: int = 250,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int, float, int, int]:
        """Advance positions/velocities one symplectic KDK Velocity Verlet step."""
        vel += 0.5 * dt * acc
        pos += dt * vel
        n_bounces = self.apply_spherical_wall(pos, vel)
        acc_new, phi_n, phi_tot, w_g, max_dphi, n_over, rel_res, total_iters = (
            self.step_field(
                pos,
                m_p,
                j_cap=j_cap,
                alpha=alpha,
                pN_prev=pN_prev,
                pT_prev=pT_prev,
                tol=tol,
                max_iter=max_iter,
            )
        )
        vel += 0.5 * dt * acc_new
        return (
            acc_new,
            phi_n,
            phi_tot,
            w_g,
            max_dphi,
            n_over,
            rel_res,
            total_iters,
            n_bounces,
        )

    def kdk_step_fixed_potential(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        acc: np.ndarray,
        phi_fixed: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Advance test particles one symplectic KDK step in a static graph potential."""
        vel += 0.5 * dt * acc
        pos += dt * vel
        n_bounces = self.apply_spherical_wall(pos, vel)
        unit_m = np.ones(len(pos), dtype=np.float64)
        _, cache = self.deposit_and_cache(pos, unit_m)
        acc_new = self.eval_variational_accel(phi_fixed, cache)
        phi_bar = self.eval_potential_at_particles(phi_fixed, cache)
        vel += 0.5 * dt * acc_new
        return acc_new, phi_bar, n_bounces
