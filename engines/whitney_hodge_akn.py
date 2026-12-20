r"""Metric-consistent Whitney non-diagonal Hodge mass matrices on the pruned 3D AKN complex.

Strict isolation note:
Core Hybrid-Whitney module importing
``core.cochain_akn.AKNCochainComplex`` read-only.
Zero FFT libraries are used anywhere.
"""

from __future__ import annotations

from collections.abc import Callable
import itertools
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import bmat, block_diag, coo_matrix, csc_matrix, diags
from scipy.sparse.linalg import LinearOperator, eigsh, splu, spsolve

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.cochain_akn import AKNCochainComplex  # noqa: E402


_CONST_FIELDS: tuple[tuple[str, np.ndarray], ...] = (
    ("x", np.array([1.0, 0.0, 0.0], dtype=np.float64)),
    ("y", np.array([0.0, 1.0, 0.0], dtype=np.float64)),
    ("z", np.array([0.0, 0.0, 1.0], dtype=np.float64)),
    ("tilt", np.array([0.7, -1.3, 0.5], dtype=np.float64)),
)


def _gl_w1_weights() -> list[np.ndarray]:
    """Return 8 Gauss-Legendre quadrature shape-matrix blocks W1 in R^{12x3} on [0,1]^3."""
    s3 = 0.5 / np.sqrt(3.0)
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


class PrunedWhitneyAKNComplex:
    r"""Orphan-free pruned 3D AKN complex with v1 diagonal and v2 Whitney Hodge mass matrices.

    Removes all boundary 0-, 1-, and 2-cells attached to zero 3-cells, preserves exact
    coboundary nilpotency (:math:`d_1 d_0 = 0`, :math:`d_2 d_1 = 0`), and constructs:

    - ``D0, D1, D2, D3``: v1 diagonal barycentric Hodge duals on the pruned mesh.
    - ``M0, M1, M2, M3``: v2 metric-consistent non-diagonal trilinear Whitney mass matrices.
    """

    def __init__(
        self,
        R_phys: float = 6.5,
        shift: tuple[float, float, float] | np.ndarray = (0.013, 0.017, 0.019),
        domain_fn: Callable[[np.ndarray], bool] | None = None,
    ) -> None:
        t0 = time.perf_counter()
        cx = AKNCochainComplex(R_phys=R_phys, shift=shift, domain_fn=domain_fn)
        self.R_phys: float = float(R_phys)
        b_par = np.ascontiguousarray(cx.qc.B_par, dtype=np.float64)

        dots = cx.edge_vec @ b_par
        e_axis = np.argmax(dots, axis=1)
        if not np.allclose(dots[np.arange(cx.N1), e_axis], 1.0, atol=1e-12):
            raise RuntimeError("Failed to identify unit icosahedral axis for AKN edges.")

        nbr_pos = np.full((cx.N0, 6), -1, dtype=np.int32)
        e_map_raw: dict[tuple[int, int], int] = {}
        for eid in range(cx.N1):
            v, u = int(cx.edges[eid, 0]), int(cx.edges[eid, 1])
            a = int(e_axis[eid])
            nbr_pos[v, a] = u
            e_map_raw[(v, a)] = eid

        f_map_raw: dict[tuple[int, int, int], int] = {}
        for fid in range(cx.N2):
            e_va, _, _, e_vb = cx.face_edges[fid]
            v = int(cx.edges[e_va, 0])
            a = int(e_axis[e_va])
            b = int(e_axis[e_vb])
            f_map_raw[(v, a, b)] = fid

        used_v = np.zeros(cx.N0, dtype=bool)
        used_e = np.zeros(cx.N1, dtype=bool)
        used_f = np.zeros(cx.N2, dtype=bool)
        cells_info: list[tuple[tuple[int, int, int], tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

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
                    for c in range(b + 1, 6):
                        vc = int(nbr_pos[v, c])
                        if vc < 0:
                            continue
                        vac = int(nbr_pos[va, c])
                        if vac < 0:
                            continue
                        vbc = int(nbr_pos[vb, c])
                        if vbc < 0:
                            continue
                        vabc = int(nbr_pos[vab, c])
                        if vabc < 0:
                            continue
                        vs_lex = (v, vc, vb, vbc, va, vac, vab, vabc)
                        es = (
                            e_map_raw[(v, a)],
                            e_map_raw[(vb, a)],
                            e_map_raw[(vc, a)],
                            e_map_raw[(vbc, a)],
                            e_map_raw[(v, b)],
                            e_map_raw[(va, b)],
                            e_map_raw[(vc, b)],
                            e_map_raw[(vac, b)],
                            e_map_raw[(v, c)],
                            e_map_raw[(va, c)],
                            e_map_raw[(vb, c)],
                            e_map_raw[(vab, c)],
                        )
                        fs = (
                            f_map_raw[(v, b, c)],
                            f_map_raw[(va, b, c)],
                            f_map_raw[(v, a, c)],
                            f_map_raw[(vb, a, c)],
                            f_map_raw[(v, a, b)],
                            f_map_raw[(vc, a, b)],
                        )
                        used_v[list(vs_lex)] = True
                        used_e[list(es)] = True
                        used_f[list(fs)] = True
                        cells_info.append(((a, b, c), vs_lex, es, fs))

        if len(cells_info) != cx.N3:
            raise RuntimeError(f"Expected {cx.N3} 3-cells, recovered {len(cells_info)}.")

        self.orphans: tuple[int, int, int] = (
            int(np.sum(~used_v)),
            int(np.sum(~used_e)),
            int(np.sum(~used_f)),
        )
        self.raw_counts: tuple[int, int, int, int] = (cx.N0, cx.N1, cx.N2, cx.N3)

        v2n = np.full(cx.N0, -1, dtype=np.int32)
        e2n = np.full(cx.N1, -1, dtype=np.int32)
        f2n = np.full(cx.N2, -1, dtype=np.int32)
        self.N0: int = int(np.sum(used_v))
        self.N1: int = int(np.sum(used_e))
        self.N2: int = int(np.sum(used_f))
        self.N3: int = len(cells_info)
        self.N_tot: int = self.N0 + self.N1 + self.N2 + self.N3
        v2n[used_v] = np.arange(self.N0, dtype=np.int32)
        e2n[used_e] = np.arange(self.N1, dtype=np.int32)
        f2n[used_f] = np.arange(self.N2, dtype=np.int32)

        self.d0: csc_matrix = cx.d0[used_e][:, used_v].tocsc()
        self.d1: csc_matrix = cx.d1[used_f][:, used_e].tocsc()
        self.d2: csc_matrix = cx.d2[:, used_f].tocsc()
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
        self.nnz_d1d0: int = int(d1d0.nnz)
        self.nnz_d2d1: int = int(d2d1.nnz)
        assert self.nnz_d1d0 == 0, f"Expected pruned d1 @ d0 == 0, got nnz={self.nnz_d1d0}"
        assert self.nnz_d2d1 == 0, f"Expected pruned d2 @ d1 == 0, got nnz={self.nnz_d2d1}"

        self.pos0: np.ndarray = np.ascontiguousarray(cx.pos0[used_v], dtype=np.float64)
        self.edge_vec: np.ndarray = np.ascontiguousarray(cx.edge_vec[used_e], dtype=np.float64)
        self.edge_mid: np.ndarray = np.ascontiguousarray(cx.edge_mid[used_e], dtype=np.float64)
        self.f_nrm: np.ndarray = np.ascontiguousarray(cx.f_nrm[used_f], dtype=np.float64)
        self.f_area: np.ndarray = np.ascontiguousarray(cx.f_area[used_f], dtype=np.float64)
        self.f_ctr: np.ndarray = np.ascontiguousarray(cx.f_ctr[used_f], dtype=np.float64)
        self.cell_ctr: np.ndarray = np.ascontiguousarray(cx.cell_ctr, dtype=np.float64)
        self.cell_vols: np.ndarray = np.ascontiguousarray(cx.cell_vols, dtype=np.float64)
        self.V_tot: float = float(np.sum(self.cell_vols))

        # Local reference element mass matrices across all 20 golden rhombohedral axis triples
        m1_1d = np.array([[1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0]], dtype=np.float64)
        m0_ref = np.kron(np.kron(m1_1d, m1_1d), m1_1d)
        w1_q = _gl_w1_weights()
        s_face = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float64)
        s_face_mat = np.outer(s_face, s_face)
        ones2 = np.full((2, 2), 0.25, dtype=np.float64)

        self.loc_M0: dict[tuple[int, int, int], np.ndarray] = {}
        self.loc_M1: dict[tuple[int, int, int], np.ndarray] = {}
        self.loc_M2: dict[tuple[int, int, int], np.ndarray] = {}
        loc_vol: dict[tuple[int, int, int], float] = {}

        for abc in itertools.combinations(range(6), 3):
            a, b, c = abc
            E = np.column_stack([b_par[:, a], b_par[:, b], b_par[:, c]])
            vol = abs(float(np.linalg.det(E)))
            G = E.T @ E
            G_inv = np.linalg.inv(G)
            loc_vol[abc] = vol
            self.loc_M0[abc] = vol * m0_ref

            m1_loc = np.zeros((12, 12), dtype=np.float64)
            for W in w1_q:
                m1_loc += (0.125 * vol) * (W @ G_inv @ W.T)
            self.loc_M1[abc] = 0.5 * (m1_loc + m1_loc.T)

            m2_cyc = np.zeros((6, 6), dtype=np.float64)
            for k in range(3):
                for l in range(3):
                    block = (G[k, l] / vol) * (m1_1d if k == l else ones2)
                    m2_cyc[2 * k : 2 * k + 2, 2 * l : 2 * l + 2] = block
            m2_loc = m2_cyc * s_face_mat
            self.loc_M2[abc] = 0.5 * (m2_loc + m2_loc.T)

        # Assemble both v1 diagonal stars and v2 Whitney sparse mass matrices
        s0 = np.zeros(self.N0, dtype=np.float64)
        s1 = np.zeros(self.N1, dtype=np.float64)
        s2_vol = np.zeros(self.N2, dtype=np.float64)
        s3 = 1.0 / self.cell_vols

        r0: list[np.ndarray] = []
        c0: list[np.ndarray] = []
        v0: list[np.ndarray] = []
        r1: list[np.ndarray] = []
        c1: list[np.ndarray] = []
        v1: list[np.ndarray] = []
        r2: list[np.ndarray] = []
        c2: list[np.ndarray] = []
        v2: list[np.ndarray] = []
        cell_abc: list[tuple[int, int, int]] = []
        cell_en: list[np.ndarray] = []
        cell_fn: list[np.ndarray] = []

        ii0, jj0 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
        ii1, jj1 = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
        ii2, jj2 = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")

        for abc, vs_lex, es, fs in cells_info:
            vol = loc_vol[abc]
            vn = v2n[np.asarray(vs_lex, dtype=np.int32)]
            en = e2n[np.asarray(es, dtype=np.int32)]
            fn = f2n[np.asarray(fs, dtype=np.int32)]
            cell_abc.append(abc)
            cell_en.append(en)
            cell_fn.append(fn)

            s0[vn] += 0.125 * vol
            s1[en] += 0.25 * vol
            s2_vol[fn] += 0.5 * vol

            r0.append(vn[ii0].ravel())
            c0.append(vn[jj0].ravel())
            v0.append(self.loc_M0[abc].ravel())

            r1.append(en[ii1].ravel())
            c1.append(en[jj1].ravel())
            v1.append(self.loc_M1[abc].ravel())

            r2.append(fn[ii2].ravel())
            c2.append(fn[jj2].ravel())
            v2.append(self.loc_M2[abc].ravel())

        self.cell_abc: list[tuple[int, int, int]] = cell_abc
        self.cell_en: np.ndarray = np.ascontiguousarray(cell_en, dtype=np.int32)
        self.cell_fn: np.ndarray = np.ascontiguousarray(cell_fn, dtype=np.int32)

        self.M0: csc_matrix = coo_matrix(
            (np.concatenate(v0), (np.concatenate(r0), np.concatenate(c0))),
            shape=(self.N0, self.N0),
        ).tocsc()
        self.M1: csc_matrix = coo_matrix(
            (np.concatenate(v1), (np.concatenate(r1), np.concatenate(c1))),
            shape=(self.N1, self.N1),
        ).tocsc()
        self.M2: csc_matrix = coo_matrix(
            (np.concatenate(v2), (np.concatenate(r2), np.concatenate(c2))),
            shape=(self.N2, self.N2),
        ).tocsc()
        self.M3: csc_matrix = diags(s3, format="csc")

        s2 = s2_vol / (self.f_area ** 2)
        if not (np.all(s0 > 0.0) and np.all(s1 > 0.0) and np.all(s2 > 0.0) and np.all(s3 > 0.0)):
            raise RuntimeError("Found non-positive Hodge weight after orphan pruning.")

        self.D0: csc_matrix = diags(s0, format="csc")
        self.D1: csc_matrix = diags(s1, format="csc")
        self.D2: csc_matrix = diags(s2, format="csc")
        self.D3: csc_matrix = self.M3

        # Polyhedral boundary masks (zero orphans guaranteed)
        f_deg = np.asarray(np.abs(self.d2).sum(axis=0)).ravel()
        self.bdy_f: np.ndarray = f_deg == 1
        self.int_f: np.ndarray = ~self.bdy_f
        self.bdy_e: np.ndarray = np.asarray(np.abs(self.d1[self.bdy_f]).sum(axis=0)).ravel() > 0
        self.bdy_v: np.ndarray = np.asarray(np.abs(self.d0[self.bdy_e]).sum(axis=0)).ravel() > 0
        self.int_v: np.ndarray = ~self.bdy_v
        self.outward_sgn: np.ndarray = np.asarray(self.d2.sum(axis=0)).ravel()
        self.build_time_s: float = time.perf_counter() - t0

    def mass_matrices(self, mode: str) -> tuple[csc_matrix, csc_matrix, csc_matrix, csc_matrix]:
        """Return ``(M0, M1, M2, M3)`` for ``'whitney'`` or ``'diag'`` mode."""
        if mode == "diag":
            return self.D0, self.D1, self.D2, self.D3
        if mode == "whitney":
            return self.M0, self.M1, self.M2, self.M3
        raise ValueError(f"Unsupported Hodge mode: {mode!r}")


class WhitneyHodgeAuditEngine:
    """Head-to-head verifier contrasting v1 diagonal stars vs. v2 Whitney Hodge mass matrices."""

    @staticmethod
    def _build_kd_system(
        cx: PrunedWhitneyAKNComplex,
        M0: csc_matrix,
        M1: csc_matrix,
        M2: csc_matrix,
        M3: csc_matrix,
    ) -> tuple[csc_matrix, csc_matrix]:
        """Assemble generalized Kahler-Dirac block mass M and Hermitian Hamiltonian H_M."""
        N0, N1, N2, N3 = cx.N0, cx.N1, cx.N2, cx.N3
        M = block_diag([M0, M1, M2, M3], format="csc")
        D_op = bmat(
            [
                [csc_matrix((N0, N0)), csc_matrix((N0, N1)), csc_matrix((N0, N2)), csc_matrix((N0, N3))],
                [cx.d0, csc_matrix((N1, N1)), csc_matrix((N1, N2)), csc_matrix((N1, N3))],
                [csc_matrix((N2, N0)), cx.d1, csc_matrix((N2, N2)), csc_matrix((N2, N3))],
                [csc_matrix((N3, N0)), csc_matrix((N3, N1)), cx.d2, csc_matrix((N3, N3))],
            ],
            format="csc",
        )
        H_M = (1j * (M @ D_op - D_op.T @ M)).tocsc()
        return M, H_M

    @staticmethod
    def _binned_phase_fit(
        pos_x: np.ndarray,
        field_c: np.ndarray,
        x_bins: np.ndarray,
        half_w: float = 0.45,
    ) -> tuple[float, float]:
        """Extract axial wavenumber k_x and R^2 from unwrapped complex bin averages."""
        ph = np.array(
            [np.angle(np.mean(field_c[np.abs(pos_x - xb) < half_w])) for xb in x_bins],
            dtype=np.float64,
        )
        ph_u = np.unwrap(ph)
        k_meas = abs(float(np.polyfit(x_bins, ph_u, 1)[0]))
        r2 = float(np.corrcoef(x_bins, ph_u)[0, 1] ** 2)
        return k_meas, r2

    @staticmethod
    def _binned_density_1d(x_vals: np.ndarray, dens: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """Histogram weighted 1D axial density normalized to peak 1.0 for clean plotting."""
        hist, _ = np.histogram(x_vals, bins=edges, weights=np.maximum(dens, 0.0))
        peak = float(np.max(hist))
        return hist / peak if peak > 0.0 else hist

    def audit_patch_test(
        self,
        ball: PrunedWhitneyAKNComplex,
        bar: PrunedWhitneyAKNComplex,
    ) -> dict[str, object]:
        """Exp P1-A: Constant-field 1-form and 2-form patch test on pruned ball and bar."""
        records: list[dict[str, object]] = []
        a_f = float(ball.f_area[0])

        for domain_name, cx in (("ball", ball), ("bar", bar)):
            c1_all = {name: cx.edge_vec @ vec for name, vec in _CONST_FIELDS}
            c2_all = {name: (cx.f_nrm * cx.f_area[:, None]) @ vec for name, vec in _CONST_FIELDS}

            for mode in ("diag", "whitney"):
                _, M1, M2, _ = cx.mass_matrices(mode)
                for name, vec in _CONST_FIELDS:
                    exact = cx.V_tot * float(np.dot(vec, vec))
                    c1 = c1_all[name]
                    c2 = c2_all[name]
                    rel_1f = abs(float(c1 @ (M1 @ c1)) - exact) / exact
                    rel_2f = abs(float(c2 @ (M2 @ c2)) - exact) / exact

                    norm2 = float(np.dot(vec, vec))
                    e1_cells = np.empty(cx.N3, dtype=np.float64)
                    e2_cells = np.empty(cx.N3, dtype=np.float64)
                    for idx_c in range(cx.N3):
                        vol = float(cx.cell_vols[idx_c])
                        exact_c = vol * norm2
                        c1_loc = c1[cx.cell_en[idx_c]]
                        c2_loc = c2[cx.cell_fn[idx_c]]
                        if mode == "diag":
                            val1 = 0.25 * vol * float(np.dot(c1_loc, c1_loc))
                            val2 = (0.5 * vol / (a_f * a_f)) * float(np.dot(c2_loc, c2_loc))
                        else:
                            abc = cx.cell_abc[idx_c]
                            val1 = float(c1_loc @ cx.loc_M1[abc] @ c1_loc)
                            val2 = float(c2_loc @ cx.loc_M2[abc] @ c2_loc)
                        e1_cells[idx_c] = abs(val1 - exact_c) / exact_c
                        e2_cells[idx_c] = abs(val2 - exact_c) / exact_c
                    cell_max_1f = float(np.max(e1_cells))
                    cell_mean_1f = float(np.mean(e1_cells))
                    cell_max_2f = float(np.max(e2_cells))
                    cell_mean_2f = float(np.mean(e2_cells))

                    records.append(
                        {
                            "domain": domain_name,
                            "mode": mode,
                            "field": name,
                            "global_err_1form": rel_1f,
                            "global_err_2form": rel_2f,
                            "cell_max_err_1form": cell_max_1f,
                            "cell_mean_err_1form": cell_mean_1f,
                            "cell_max_err_2form": cell_max_2f,
                            "cell_mean_err_2form": cell_mean_2f,
                        }
                    )

        summary: dict[str, dict[str, float]] = {}
        for mode in ("diag", "whitney"):
            ball_rows = [r for r in records if r["domain"] == "ball" and r["mode"] == mode]
            bar_rows = [r for r in records if r["domain"] == "bar" and r["mode"] == mode]
            summary[mode] = {
                "ball_global_1f_max": max(float(r["global_err_1form"]) for r in ball_rows),
                "ball_global_2f_max": max(float(r["global_err_2form"]) for r in ball_rows),
                "ball_cell_1f_max": max(float(r["cell_max_err_1form"]) for r in ball_rows),
                "ball_cell_1f_mean": max(float(r["cell_mean_err_1form"]) for r in ball_rows),
                "ball_cell_2f_max": max(float(r["cell_max_err_2form"]) for r in ball_rows),
                "ball_cell_2f_mean": max(float(r["cell_mean_err_2form"]) for r in ball_rows),
                "bar_global_1f_max": max(float(r["global_err_1form"]) for r in bar_rows),
                "bar_global_2f_max": max(float(r["global_err_2form"]) for r in bar_rows),
            }

        return {"records": records, "summary": summary}

    def audit_static_homogenization_and_eigenmodes(
        self,
        ball: PrunedWhitneyAKNComplex,
    ) -> dict[str, object]:
        """Exp P1-B: 0/1 & 2/3 static homogenization plus Dirichlet and Neumann eigenmodes."""
        int_v = ball.int_v
        bdy_v = ball.bdy_v
        int_f = ball.int_f
        bdy_f = ball.bdy_f
        inv_sqrt_v = 1.0 / np.sqrt(ball.cell_vols)

        results: dict[str, dict[str, float]] = {}
        field_rows: list[dict[str, object]] = []

        for mode in ("diag", "whitney"):
            M0, M1, M2, _ = ball.mass_matrices(mode)

            # 0/1-form elliptic Dirichlet homogenization: (d0^T M1 d0) Phi = 0
            L0 = (ball.d0T @ M1 @ ball.d0).tocsc()
            L0_ii = L0[int_v][:, int_v].tocsc()
            L0_ib = L0[int_v][:, bdy_v].tocsc()

            # 2/3-form mixed Darcy boundary pressure problem
            saddle = bmat([[M2, -ball.d2T], [-ball.d2, None]], format="csc")
            lu_saddle = splu(saddle)

            eps_list: list[float] = []
            lin_errs: list[float] = []
            mu_inv_list: list[float] = []
            q_errs: list[float] = []
            p_errs: list[float] = []

            for name, k_vec in _CONST_FIELDS:
                phi_ex = ball.pos0 @ k_vec
                phi = phi_ex.copy()
                phi[int_v] = spsolve(L0_ii, -(L0_ib @ phi_ex[bdy_v]))
                lin_err = float(np.max(np.abs(phi[int_v] - phi_ex[int_v])))
                eps_eff = float((phi @ (L0 @ phi)) / (ball.V_tot * float(np.dot(k_vec, k_vec))))
                eps_list.append(eps_eff)
                lin_errs.append(lin_err)

                b_bdy = np.zeros(ball.N2, dtype=np.float64)
                b_bdy[bdy_f] = -ball.outward_sgn[bdy_f] * (ball.f_ctr[bdy_f] @ k_vec)
                sol = lu_saddle.solve(np.concatenate([b_bdy, np.zeros(ball.N3, dtype=np.float64)]))
                q = sol[: ball.N2]
                p = sol[ball.N2 :]
                q_ex = -(ball.f_nrm * ball.f_area[:, None]) @ k_vec
                p_ex = ball.cell_ctr @ k_vec
                q_err = float(np.max(np.abs(q - q_ex)))
                p_err = float(np.max(np.abs(p - p_ex)))
                mu_inv = float((q @ (M2 @ q)) / (ball.V_tot * float(np.dot(k_vec, k_vec))))
                mu_inv_list.append(mu_inv)
                q_errs.append(q_err)
                p_errs.append(p_err)

                field_rows.append(
                    {
                        "mode": mode,
                        "field": name,
                        "eps_eff": eps_eff,
                        "max_lin_err": lin_err,
                        "mu_inv_eff": mu_inv,
                        "max_q_err": q_err,
                        "max_p_err": p_err,
                        "constitutive_ratio": float(np.sqrt(mu_inv / eps_eff)),
                    }
                )

            # Dirichlet 0-form vs natural 3-form eigenvalues (zero dense inverse)
            M0_ii = M0[int_v][:, int_v].tocsc()
            lam0_dir, _ = eigsh(L0_ii, k=4, M=M0_ii, sigma=0.0, which="LM")
            lam0_dir = np.sort(np.real(lam0_dir))

            lu_m2 = splu(M2)
            op3_nat = LinearOperator(
                (ball.N3, ball.N3),
                matvec=lambda z, _lu=lu_m2: inv_sqrt_v * (ball.d2 @ _lu.solve(ball.d2T @ (inv_sqrt_v * z))),
                dtype=np.float64,
            )
            lam3_nat, _ = eigsh(op3_nat, k=4, which="SM", tol=1e-10)
            lam3_nat = np.sort(np.real(lam3_nat))

            # Matched-boundary Neumann 0-form vs Neumann 3-form (zero flux on bdy_f)
            lam0_neu, _ = eigsh(L0, k=5, M=M0, sigma=-1e-4, which="LM")
            lam0_neu = np.sort(np.real(lam0_neu))

            M2_ii = M2[int_f][:, int_f].tocsc()
            d2_i = ball.d2[:, int_f].tocsc()
            d2_iT = d2_i.T.tocsc()
            lu_m2_i = splu(M2_ii)
            op3_neu = LinearOperator(
                (ball.N3, ball.N3),
                matvec=lambda z, _lu=lu_m2_i, _d=d2_i, _dT=d2_iT: inv_sqrt_v * (_d @ _lu.solve(_dT @ (inv_sqrt_v * z))),
                dtype=np.float64,
            )
            lam3_neu, _ = eigsh(op3_neu, k=5, which="SM", tol=1e-10)
            lam3_neu = np.sort(np.real(lam3_neu))

            eps_mean = float(np.mean(eps_list))
            mu_inv_mean = float(np.mean(mu_inv_list))
            const_ratio = float(np.sqrt(mu_inv_mean / eps_mean))
            neu_ratio = float(np.sqrt(lam3_neu[1] / lam0_neu[1]))
            dir_ratio = float(np.sqrt(lam3_nat[0] / lam0_dir[0]))

            results[mode] = {
                "eps_eff_mean": eps_mean,
                "eps_eff_min": float(np.min(eps_list)),
                "eps_eff_max": float(np.max(eps_list)),
                "max_lin_err": float(np.max(lin_errs)),
                "mu_inv_eff_mean": mu_inv_mean,
                "mu_inv_eff_min": float(np.min(mu_inv_list)),
                "mu_inv_eff_max": float(np.max(mu_inv_list)),
                "max_q_err": float(np.max(q_errs)),
                "max_p_err": float(np.max(p_errs)),
                "constitutive_speed_ratio": const_ratio,
                "constitutive_split_pct": abs(const_ratio - 1.0) * 100.0,
                "lam0_dir_1": float(lam0_dir[0]),
                "lam3_nat_1": float(lam3_nat[0]),
                "dirichlet_speed_ratio": dir_ratio,
                "lam0_neu_1": float(lam0_neu[1]),
                "lam3_neu_1": float(lam3_neu[1]),
                "neumann_speed_ratio": neu_ratio,
                "neumann_split_pct": abs(neu_ratio - 1.0) * 100.0,
                "lam0_neu_2": float(lam0_neu[2]),
                "lam0_neu_3": float(lam0_neu[3]),
                "lam3_neu_2": float(lam3_neu[2]),
                "lam3_neu_3": float(lam3_neu[3]),
            }

        return {"summary": results, "field_rows": field_rows}

    def audit_bar_wave_speeds(
        self,
        bar: PrunedWhitneyAKNComplex,
        dt: float = 0.08,
    ) -> dict[str, object]:
        """Exp P1-C: Live Maxwell vs Kahler-Dirac wave speeds on the shared pruned bar."""
        N0, N1, N2, N3, Ntot = bar.N0, bar.N1, bar.N2, bar.N3, bar.N_tot
        x0 = bar.pos0[:, 0]
        xe = bar.edge_mid[:, 0]
        xf = bar.f_ctr[:, 0]
        x3 = bar.cell_ctr[:, 0]
        x_all = np.concatenate([x0, xe, xf, x3])

        x_bins = np.linspace(2.5, 10.5, 17)
        snap_edges = np.linspace(-18.0, 18.0, 73)
        snap_centers = 0.5 * (snap_edges[:-1] + snap_edges[1:])

        om_em_list = [1.02, 1.12, 1.22, 1.32]
        om_kd_list = [0.40, 0.55, 0.70]
        n_cw = 220

        src_e = np.exp(-0.5 * (xe / 1.2) ** 2) * bar.edge_vec[:, 2]
        src_e[np.abs(xe) > 3.0] = 0.0
        src_0 = np.exp(-0.5 * (x0 / 1.2) ** 2)
        src_0[np.abs(x0) > 3.0] = 0.0

        damp_e = 1.0 / (1.0 + dt * 0.15 * np.maximum(0.0, np.abs(xe) - 12.0) ** 2)
        damp_all = 1.0 / (1.0 + dt * 0.15 * np.maximum(0.0, np.abs(x_all) - 12.0) ** 2)

        rng = np.random.default_rng(7)
        out: dict[str, dict[str, object]] = {}
        dispersion_rows: list[dict[str, object]] = []
        snapshots: dict[str, object] = {"x_phase": x_bins, "x_snap": snap_centers}

        for mode in ("diag", "whitney"):
            M0, M1, M2, M3 = bar.mass_matrices(mode)
            lu_M0 = splu(M0)
            lu_M1 = splu(M1)

            # CFL check for Maxwell M1^-1 d1^T M2 d1
            v = rng.normal(size=N1)
            v /= np.linalg.norm(v)
            lam_max_em = 0.0
            for _ in range(30):
                w = lu_M1.solve(bar.d1T @ (M2 @ (bar.d1 @ v)))
                lam_max_em = float(np.linalg.norm(w))
                v = w / lam_max_em
            dt_cfl_em = 2.0 / np.sqrt(lam_max_em)
            assert dt < dt_cfl_em, f"Maxwell CFL violated for {mode}: dt={dt} >= {dt_cfl_em}"

            # 1. Maxwell symplectic leapfrog CW dispersion
            M1_src = M1 @ src_e
            kx_em: list[float] = []
            max_divB = 0.0
            max_gauss_drift = 0.0

            for om in om_em_list:
                E_re = np.zeros(N1, dtype=np.float64)
                E_im = np.zeros(N1, dtype=np.float64)
                B_re = np.zeros(N2, dtype=np.float64)
                B_im = np.zeros(N2, dtype=np.float64)
                g0_re = bar.d0T @ (M1 @ E_re)

                for n in range(n_cw):
                    t = n * dt
                    env = 0.5 * (1.0 - np.cos(np.pi * min(t / 2.0, 1.0)))
                    B_re -= dt * (bar.d1 @ E_re)
                    B_im -= dt * (bar.d1 @ E_im)
                    E_re = damp_e * (
                        E_re + dt * lu_M1.solve(bar.d1T @ (M2 @ B_re) - (env * np.cos(om * t)) * M1_src)
                    )
                    E_im = damp_e * (
                        E_im + dt * lu_M1.solve(bar.d1T @ (M2 @ B_im) - (env * np.sin(om * t)) * M1_src)
                    )

                max_divB = max(max_divB, float(np.max(np.abs(bar.d2 @ B_re))))
                max_gauss_drift = max(max_gauss_drift, float(np.max(np.abs(bar.d0T @ (M1 @ E_re) - g0_re))))
                By_f = (B_re + 1j * B_im) * bar.f_nrm[:, 1] / bar.f_area
                k_m, r2_p = self._binned_phase_fit(xf, By_f, x_bins)
                kx_em.append(k_m)
                dispersion_rows.append(
                    {"mode": mode, "sector": "Maxwell_EM", "omega": om, "k_meas": k_m, "phase_r2": r2_p}
                )
                if mode == "whitney" and abs(om - 1.22) < 1e-9:
                    snapshots["em_by_re_x"] = np.array(
                        [float(np.mean(By_f.real[np.abs(xf - xb) < 0.45])) for xb in snap_centers],
                        dtype=np.float64,
                    )
                    snapshots["em_by_env_x"] = np.array(
                        [float(np.mean(np.abs(By_f[np.abs(xf - xb) < 0.45]))) for xb in snap_centers],
                        dtype=np.float64,
                    )

            slope_em, omc2 = np.polyfit(np.square(kx_em), np.square(om_em_list), 1)
            c_em = float(np.sqrt(slope_em))
            om_cutoff = float(np.sqrt(max(omc2, 0.0)))
            r2_em_disp = float(np.corrcoef(np.square(kx_em), np.square(om_em_list))[0, 1] ** 2)

            # 2. Kahler-Dirac exact unitary implicit midpoint
            M, H_M = self._build_kd_system(bar, M0, M1, M2, M3)
            A_plus = (M + 0.5j * dt * H_M).tocsc()
            A_minus = (M - 0.5j * dt * H_M).tocsc()
            lu_kd = splu(A_plus)

            M_src_kd = np.zeros(Ntot, dtype=np.complex128)
            M_src_kd[:N0] = M0 @ src_0
            kx_kd: list[float] = []
            r2_kd_min = 1.0

            for om in om_kd_list:
                psi = np.zeros(Ntot, dtype=np.complex128)
                for n in range(n_cw):
                    t = n * dt
                    env = 0.5 * (1.0 - np.cos(np.pi * min(t / 2.0, 1.0)))
                    src_term = (1j * dt * env * np.exp(-1j * om * (t + 0.5 * dt))) * M_src_kd
                    psi = damp_all * lu_kd.solve(A_minus @ psi - src_term)

                k_m, r2_p = self._binned_phase_fit(x0, psi[:N0], x_bins)
                kx_kd.append(k_m)
                r2_kd_min = min(r2_kd_min, r2_p)
                dispersion_rows.append(
                    {"mode": mode, "sector": "KahlerDirac_CW", "omega": om, "k_meas": k_m, "phase_r2": r2_p}
                )

            c_kd_cw = float(np.mean(np.asarray(om_kd_list) / np.asarray(kx_kd)))

            # 3. Undamped unitary dressed 0+1-form KD packet (vg_KD + t=0 / t=9.6 snapshots)
            L0 = (bar.d0T @ M1 @ bar.d0).tocsc()
            p0 = np.exp(-0.5 * ((x0 + 9.0) / 3.2) ** 2) * np.exp(0.65j * (x0 + 9.0))
            alpha0 = 0.04 if mode == "diag" else 0.008
            for _ in range(10):
                lp = L0 @ p0
                p0 = p0 - alpha0 * (lu_M0.solve(lp.real) + 1j * lu_M0.solve(lp.imag))
            dp0 = bar.d0 @ p0
            om_pkt = float(np.sqrt(np.real(np.vdot(dp0, M1 @ dp0)) / np.real(np.vdot(p0, M0 @ p0))))

            psi_pkt = np.zeros(Ntot, dtype=np.complex128)
            psi_pkt[:N0] = p0
            psi_pkt[N0 : N0 + N1] = (1j / om_pkt) * dp0
            psi_pkt /= np.sqrt(np.real(np.vdot(psi_pkt, M @ psi_pkt)))

            if mode == "whitney":
                dens0 = np.real(np.conj(psi_pkt) * (M @ psi_pkt))
                snapshots["kd_t0"] = self._binned_density_1d(x_all, dens0, snap_edges)

            ts_pkt: list[float] = []
            xs_pkt: list[float] = []
            max_dn_pkt = 0.0
            for n in range(1, 181):
                psi_pkt = lu_kd.solve(A_minus @ psi_pkt)
                dens = np.real(np.conj(psi_pkt) * (M @ psi_pkt))
                dn = abs(float(np.real(np.vdot(psi_pkt, M @ psi_pkt))) - 1.0)
                max_dn_pkt = max(max_dn_pkt, dn)
                if n == 120 and mode == "whitney":
                    snapshots["kd_t96"] = self._binned_density_1d(x_all, dens, snap_edges)
                if 20 <= n <= 160 and n % 10 == 0:
                    w = np.maximum(dens, 0.0)
                    ts_pkt.append(n * dt)
                    xs_pkt.append(float(np.sum(x_all * w) / np.sum(w)))

            vg_kd_pkt = float(np.polyfit(ts_pkt, xs_pkt, 1)[0])
            split_cw_pct = abs(c_em - c_kd_cw) / c_em * 100.0
            split_pkt_pct = abs(c_em - vg_kd_pkt) / c_em * 100.0

            out[mode] = {
                "lam_max_em": lam_max_em,
                "dt_cfl_em": dt_cfl_em,
                "c_em": c_em,
                "om_cutoff": om_cutoff,
                "r2_em_disp": r2_em_disp,
                "c_kd_cw": c_kd_cw,
                "r2_kd_min": r2_kd_min,
                "vg_kd_pkt": vg_kd_pkt,
                "speed_split_cw_pct": split_cw_pct,
                "speed_split_pkt_pct": split_pkt_pct,
                "max_divB": max_divB,
                "max_gauss_drift": max_gauss_drift,
                "max_dNorm_pkt": max_dn_pkt,
            }

        return {"summary": out, "dispersion": dispersion_rows, "snapshots": snapshots}

    def audit_reversibility_and_invariants(
        self,
        bar: PrunedWhitneyAKNComplex,
        dt: float = 0.08,
        n_steps: int = 40,
    ) -> dict[str, dict[str, float]]:
        """Exp P1-D: Exact 40+40 forward/reverse symplectic & unitary audit."""
        N0, N1, Ntot = bar.N0, bar.N1, bar.N_tot
        x0 = bar.pos0[:, 0]
        xe = bar.edge_mid[:, 0]
        results: dict[str, dict[str, float]] = {}

        for mode in ("diag", "whitney"):
            M0, M1, M2, M3 = bar.mass_matrices(mode)
            lu_M0 = splu(M0)
            lu_M1 = splu(M1)

            # Maxwell 40 forward + 40 reverse
            A0 = bar.edge_vec[:, 2] * np.exp(-0.5 * (xe / 2.2) ** 2) * np.cos(0.6 * xe)
            B0 = bar.d1 @ A0
            E0 = np.zeros(N1, dtype=np.float64)
            g0 = bar.d0T @ (M1 @ E0)
            B = B0.copy()
            E = E0.copy()
            max_divB = float(np.max(np.abs(bar.d2 @ B)))
            max_gauss_drift = 0.0

            for _ in range(n_steps):
                B = B - dt * (bar.d1 @ E)
                E = E + dt * lu_M1.solve(bar.d1T @ (M2 @ B))
                max_divB = max(max_divB, float(np.max(np.abs(bar.d2 @ B))))
                max_gauss_drift = max(max_gauss_drift, float(np.max(np.abs(bar.d0T @ (M1 @ E) - g0))))
            for _ in range(n_steps):
                E = E - dt * lu_M1.solve(bar.d1T @ (M2 @ B))
                B = B + dt * (bar.d1 @ E)

            b_norm = float(np.linalg.norm(B0))
            rev_E = float(np.linalg.norm(E - E0) / b_norm)
            rev_B = float(np.linalg.norm(B - B0) / b_norm)

            # Kahler-Dirac 40 forward + 40 reverse (exact unitary implicit midpoint)
            M, H_M = self._build_kd_system(bar, M0, M1, M2, M3)
            A_p = (M + 0.5j * dt * H_M).tocsc()
            A_m = (M - 0.5j * dt * H_M).tocsc()
            lu_fwd = splu(A_p)
            lu_rev = splu(A_m)

            L0 = (bar.d0T @ M1 @ bar.d0).tocsc()
            p0 = np.exp(-0.5 * ((x0 + 9.0) / 3.2) ** 2) * np.exp(0.65j * (x0 + 9.0))
            alpha0 = 0.04 if mode == "diag" else 0.008
            for _ in range(10):
                lp = L0 @ p0
                p0 = p0 - alpha0 * (lu_M0.solve(lp.real) + 1j * lu_M0.solve(lp.imag))
            dp0 = bar.d0 @ p0
            om_p = float(np.sqrt(np.real(np.vdot(dp0, M1 @ dp0)) / np.real(np.vdot(p0, M0 @ p0))))

            psi0 = np.zeros(Ntot, dtype=np.complex128)
            psi0[:N0] = p0
            psi0[N0 : N0 + N1] = (1j / om_p) * dp0
            psi0 /= np.sqrt(np.real(np.vdot(psi0, M @ psi0)))
            E_kd0 = float(np.real(np.vdot(psi0, H_M @ psi0)))

            psi = psi0.copy()
            max_dn = 0.0
            max_de = 0.0
            for _ in range(n_steps):
                psi = lu_fwd.solve(A_m @ psi)
                max_dn = max(max_dn, abs(float(np.real(np.vdot(psi, M @ psi))) - 1.0))
                max_de = max(max_de, abs(float(np.real(np.vdot(psi, H_M @ psi))) - E_kd0))
            for _ in range(n_steps):
                psi = lu_rev.solve(A_p @ psi)
            rev_kd = float(np.linalg.norm(psi - psi0) / np.linalg.norm(psi0))

            results[mode] = {
                "max_divB": max_divB,
                "max_gauss_drift": max_gauss_drift,
                "rev_E": rev_E,
                "rev_B": rev_B,
                "max_dNorm_kd": max_dn,
                "max_dEnergy_kd": max_de,
                "rev_kd": rev_kd,
            }

        return results
