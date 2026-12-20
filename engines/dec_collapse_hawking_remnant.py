r"""Phase 14 engine: Self-gravitating collapse, live Hawking radiation, First Law & BI remnant.

Implements all four Phase 14 investigations cleanly without FFTs or periodic
global grids, reusing the canonical 6D -> 3D quasicrystal, AKN DEC cochain
complex (shift = (0.013, 0.017, 0.019)), and Phase 13 Kahler-Dirac operators:

- Exp 14A: Spontaneous self-gravitating collapse on 3D AKN (kappa=50): 50/50 core vs BI gravastar
- Exp 14B: Live dynamical Hawking pair creation & thermal law (T_H ~ kappa_H) on 3D AKN Dirac sea
- Exp 14C: Sub-bond Hawking ceiling, discrete First Law (dM = T_H dS) & evaporation back-reaction
- Exp 14D: Born-Infeld / Hayward regular black-hole Hawking shutoff & cold stable remnant

Scope note: This module explicitly distinguishes:
  (i) Newtonian pure-integer 50/50 solid-core collapse (positive heat capacity,
      effective core radius r_dead ~ M^0.47, microcanonical virial halt vs.
      radiative cooling) from relativistic prescribed-metric Killing horizons
      (negative heat capacity, r_s ~ M); and
  (ii) free-fermion unitary Dirac-sea Bogoliubov pair creation via exact
      correlation-matrix evolution C(t) = U(t) P_-^(0) U(t)^dagger from full
      interacting quantum-gravity back-reaction.
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import curve_fit
from scipy.sparse import diags, eye as speye
from scipy.sparse.linalg import splu
from scipy.special import gammaln

from core.cochain_akn import AKNCochainComplex
from core.constants import KAPPA
from core.quasicrystal_6d3d import IcosahedralQuasicrystal6D3D
from engines.dec_bandwidth_horizon import build_kd_operators


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-30))


class Phase14CollapseHawkingEngine:
    """Unified Phase 14 engine spanning Exps 14A through 14D (zero FFTs)."""

    def __init__(self) -> None:
        self._bar: dict[str, object] | None = None

    # ------------------------------------------------------------------
    # Exp 14A: Spontaneous Self-Gravitating Collapse on 3D AKN (kappa=50)
    # ------------------------------------------------------------------
    def run_exp14a_self_gravity_collapse(
        self,
        j_cap: int = 35000,
        seed: int = 1302,
    ) -> dict[str, object]:
        """Exp 14A: Spontaneous pure-integer 50/50 collapse vs Born-Infeld gravastar on 3D AKN."""
        t0 = time.perf_counter()
        qc = IcosahedralQuasicrystal6D3D(R_phys=5.2)
        int_mask = qc.r_3d <= 4.2
        int_idx = np.flatnonzero(int_mask)
        old_to_new = np.full(qc.N_sites, -1, dtype=np.int32)
        old_to_new[int_idx] = np.arange(len(int_idx), dtype=np.int32)

        ei_all = qc.edges[:, 0]
        ej_all = qc.edges[:, 1]
        m_int_e = int_mask[ei_all] & int_mask[ej_all]
        m_bdy_e = int_mask[ei_all] != int_mask[ej_all]

        ae_u = np.ascontiguousarray(old_to_new[ei_all[m_int_e]], dtype=np.int32)
        ae_v = np.ascontiguousarray(old_to_new[ej_all[m_int_e]], dtype=np.int32)
        bdy_u = np.ascontiguousarray(
            np.where(int_mask[ei_all[m_bdy_e]], old_to_new[ei_all[m_bdy_e]], old_to_new[ej_all[m_bdy_e]]),
            dtype=np.int32,
        )

        n_int = len(int_idx)
        n_e = len(ae_u)
        n_b = len(bdy_u)
        r_int = np.ascontiguousarray(qc.r_3d[int_idx], dtype=np.float64)
        r_edge = np.ascontiguousarray(0.5 * (r_int[ae_u] + r_int[ae_v]), dtype=np.float64)
        n_site_int = float(n_int) / ((4.0 / 3.0) * math.pi * (4.2 ** 3))

        # Exact integer Dirichlet Laplacian on dynamic interior
        l_int = np.zeros((n_int, n_int), dtype=np.int64)
        np.add.at(l_int, (ae_u, ae_u), 1)
        np.add.at(l_int, (ae_v, ae_v), 1)
        l_int[ae_u, ae_v] -= 1
        l_int[ae_v, ae_u] -= 1
        np.add.at(l_int, (bdy_u, bdy_u), 1)

        g_q = np.rint(4096.0 * np.linalg.inv(l_int.astype(np.float64))).astype(np.int64)
        g_q = np.ascontiguousarray((g_q + g_q.T) // 2, dtype=np.int64)

        dg = np.ascontiguousarray(g_q[ae_u] - g_q[ae_v], dtype=np.int64)
        lg = np.ascontiguousarray(dg @ l_int, dtype=np.int64)
        glg = np.ascontiguousarray(np.einsum("ij,ij->i", dg, lg), dtype=np.int64)

        j_cap_i = int(j_cap)
        log2_binom = np.array(
            [(gammaln(KAPPA + 1) - gammaln(k + 1) - gammaln(KAPPA + 1 - k)) / math.log(2.0) for k in range(KAPPA + 1)],
            dtype=np.float64,
        )

        stride_e = 503
        assert math.gcd(stride_e, n_e) == 1
        e_ord = [(j * stride_e) % n_e for j in range(n_e)]
        u_list = ae_u.tolist()
        v_list = ae_v.tolist()

        def compute_w_exact(phi: np.ndarray, alpha: int) -> int:
            dphi = phi[ae_v] - phi[ae_u]
            pb = phi[bdy_u]
            w_lin = -int(np.dot(dphi, dphi)) - int(np.dot(pb, pb))
            if alpha == 0:
                return w_lin
            ad = np.abs(dphi)
            ab = np.abs(pb)
            ex_e = ad[ad > j_cap_i] - j_cap_i
            ex_b = ab[ab > j_cap_i] - j_cap_i
            return w_lin + int(alpha) * (int(np.dot(ex_e, ex_e)) + int(np.dot(ex_b, ex_b)))

        def run_pass_bijective(
            bits_in: np.ndarray,
            alpha: int,
            n_passes: int,
            cooled: bool,
            reverse: bool = False,
            demons_in: np.ndarray | None = None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int, float, float, int]:
            bits = bits_in.copy()
            occ = bits.sum(axis=1, dtype=np.int64)
            phi = -(g_q @ occ)
            w_cur = compute_w_exact(phi, alpha)
            if demons_in is not None:
                demons = demons_in.copy()
            elif cooled:
                demons = np.zeros(n_e, dtype=np.int64)
            else:
                demons = np.full(n_e, 2_000_000_000, dtype=np.int64)
            k_dem = int(demons.sum())
            e0_int = w_cur + k_dem
            max_de = 0
            n_acc = 0

            p_iter = range(n_passes - 1, -1, -1) if reverse else range(n_passes)
            sp_iter = range(4, -1, -1) if reverse else range(5)
            j_iter = range(n_e - 1, -1, -1) if reverse else range(n_e)

            for p in p_iter:
                if cooled and not reverse:
                    demons[:] = 0
                for sp in sp_iter:
                    s_base = (p * 5 + sp) * 17
                    for j in j_iter:
                        e = e_ord[j]
                        slot = (s_base + j * 7) % KAPPA
                        u = u_list[e]
                        v = v_list[e]
                        bu = bits[u, slot]
                        bv = bits[v, slot]
                        if bu != bv:
                            sgn = 1 if bu == 1 else -1
                            if alpha == 0:
                                dw = -2 * sgn * int(np.dot(phi, lg[e])) - int(glg[e])
                                if int(demons[e]) - dw >= 0:
                                    bits[u, slot] = bv
                                    bits[v, slot] = bu
                                    occ[u] -= sgn
                                    occ[v] += sgn
                                    if sgn == 1:
                                        phi += dg[e]
                                    else:
                                        phi -= dg[e]
                                    w_cur += dw
                                    demons[e] -= dw
                                    k_dem -= dw
                                    n_acc += 1
                                    if not cooled:
                                        err = abs((w_cur + k_dem) - e0_int)
                                        if err > max_de:
                                            max_de = err
                            else:
                                phi_try = phi + dg[e] if sgn == 1 else phi - dg[e]
                                w_try = compute_w_exact(phi_try, alpha)
                                dw = w_try - w_cur
                                if int(demons[e]) - dw >= 0:
                                    bits[u, slot] = bv
                                    bits[v, slot] = bu
                                    occ[u] -= sgn
                                    occ[v] += sgn
                                    phi = phi_try
                                    w_cur = w_try
                                    demons[e] -= dw
                                    k_dem -= dw
                                    n_acc += 1
                                    if not cooled:
                                        err = abs((w_cur + k_dem) - e0_int)
                                        if err > max_de:
                                            max_de = err

            s_act = float(np.sum(log2_binom[occ]))
            m_str = float(np.max(np.abs(phi[ae_v] - phi[ae_u]))) / float(j_cap_i)
            return bits, demons, occ, phi, max_de, int(np.sum(occ == KAPPA)), n_acc, s_act, m_str, abs(int(occ.sum()) - int(bits_in.sum()))

        # --- Part 14A-1: Cold cloud M = 4,500 inside r <= 3.7 ---
        idx_cloud = np.flatnonzero(r_int <= 3.7)
        rng_c = np.random.default_rng(int(seed))
        chosen_c = rng_c.choice(len(idx_cloud) * KAPPA, size=4500, replace=False)
        bits0_cloud = np.zeros((n_int, KAPPA), dtype=np.int8)
        for ch in chosen_c:
            bits0_cloud[idx_cloud[int(ch) // KAPPA], int(ch) % KAPPA] = 1
        occ0_cloud = bits0_cloud.sum(axis=1, dtype=np.int64)
        s0_cloud = float(np.sum(log2_binom[occ0_cloud]))
        assert int(np.sum(occ0_cloud == KAPPA)) == 0

        modes_14a1 = (
            ("Micro-Lin (a=0)", 0, 30, False),
            ("Micro-BI (a=16)", 16, 30, False),
            ("Cooled-Lin (a=0)", 0, 50, True),
            ("Cooled-BI (a=8)", 8, 50, True),
            ("Cooled-BI (a=16)", 16, 50, True),
        )

        rows: list[dict[str, float | int | str]] = []
        radial_profiles: dict[str, dict[str, np.ndarray]] = {}
        r_bins_site = np.linspace(0.0, 4.2, 8)
        r_mid_site = 0.5 * (r_bins_site[:-1] + r_bins_site[1:])
        r_bins_edge = np.linspace(0.0, 4.2, 8)
        r_mid_edge = 0.5 * (r_bins_edge[:-1] + r_bins_edge[1:])

        rev_bit_errors = -1
        rev_demon_errors = -1

        for mode_label, alpha_v, n_pass, is_cooled in modes_14a1:
            bits_fin, dem_fin, occ_fin, phi_fin, max_de, dead_cnt, n_acc, s_act, max_str, pkt_err = (
                run_pass_bijective(bits0_cloud, alpha_v, n_pass, is_cooled, reverse=False)
            )
            if mode_label == "Micro-BI (a=16)":
                dem0_ref = np.full(n_e, 2_000_000_000, dtype=np.int64)
                bits_rev, dem_rev, _, _, max_de_rev, _, _, _, _, _ = run_pass_bijective(
                    bits_fin, alpha_v, n_pass, False, reverse=True, demons_in=dem_fin
                )
                max_de = max(max_de, max_de_rev)
                rev_bit_errors = int(np.count_nonzero(bits_rev != bits0_cloud))
                rev_demon_errors = int(np.count_nonzero(dem_rev != dem0_ref))

            dead_in = int(np.sum((occ_fin == KAPPA) & (r_int < 2.2)))
            r_d_eff = float((3.0 * dead_cnt / (4.0 * math.pi * n_site_int)) ** (1.0 / 3.0)) if dead_cnt > 0 else 0.0
            r_d_max = float(np.max(r_int[occ_fin == KAPPA])) if dead_cnt > 0 else 0.0

            rows.append(
                {
                    "part": "14A-1_cloud_4500",
                    "mode": mode_label,
                    "alpha_int": int(alpha_v),
                    "M_bits": 4500,
                    "n_passes": int(n_pass),
                    "N_50": int(dead_cnt),
                    "N_50_inner": int(dead_in),
                    "r_dead_eff": r_d_eff,
                    "r_dead_max": r_d_max,
                    "S_active": s_act,
                    "S_frac_init": float(s_act / max(s0_cloud, 1e-12)),
                    "max_strain_jcap": max_str,
                    "g_edge_mean": 0.0,
                    "max_dE_int": int(max_de),
                    "packet_cons_err": int(pkt_err),
                    "n_acc_swaps": int(n_acc),
                }
            )

            # Binned radial profiles for plotting
            b_edge_all = ((phi_fin[ae_v] - phi_fin[ae_u]).astype(np.float64) / float(j_cap_i)) ** 2
            occ_prof = np.zeros(len(r_mid_site), dtype=np.float64)
            s_prof = np.zeros(len(r_mid_site), dtype=np.float64)
            be_prof = np.zeros(len(r_mid_edge), dtype=np.float64)
            for bi in range(len(r_mid_site)):
                ms = (r_int >= r_bins_site[bi]) & (r_int < r_bins_site[bi + 1] + (1e-9 if bi == len(r_mid_site) - 1 else 0.0))
                me = (r_edge >= r_bins_edge[bi]) & (r_edge < r_bins_edge[bi + 1] + (1e-9 if bi == len(r_mid_edge) - 1 else 0.0))
                occ_prof[bi] = float(np.mean(occ_fin[ms])) if np.any(ms) else 0.0
                s_prof[bi] = float(np.mean(log2_binom[occ_fin[ms]])) if np.any(ms) else 0.0
                be_prof[bi] = float(np.mean(b_edge_all[me])) if np.any(me) else 0.0
            radial_profiles[mode_label] = {
                "r_site": r_mid_site,
                "occ": occ_prof,
                "s_site": s_prof,
                "r_edge": r_mid_edge,
                "B_edge": be_prof,
            }

        # --- Part 14A-2: Dynamical accretion sweep ---
        masses_acc = (1000, 2000, 3500, 5500, 8000, 11000)
        lin_s_list: list[float] = []
        lin_r_eff_list: list[float] = []
        lin_r_max_list: list[float] = []
        bi_inner_dead: list[int] = []

        for m_bits in masses_acc:
            rng_m = np.random.default_rng(2000 + int(m_bits))
            bits0_m = np.zeros(n_int * KAPPA, dtype=np.int8)
            bits0_m[rng_m.choice(n_int * KAPPA, size=int(m_bits), replace=False)] = 1
            bits0_m = bits0_m.reshape(n_int, KAPPA)
            s0_m = float(np.sum(log2_binom[bits0_m.sum(axis=1)]))

            for mode_lbl, alpha_v in (("Accrete-Lin (a=0)", 0), ("Accrete-BI (a=16)", 16)):
                _, _, occ_f, phi_f, mde_f, d_cnt, n_acc_f, s_f, mstr_f, pkt_f = run_pass_bijective(
                    bits0_m, alpha_v, 55, True, reverse=False
                )
                d_in = int(np.sum((occ_f == KAPPA) & (r_int < 2.2)))
                r_eff_f = float((3.0 * d_cnt / (4.0 * math.pi * n_site_int)) ** (1.0 / 3.0)) if d_cnt > 0 else 0.0
                r_max_f = float(np.max(r_int[occ_f == KAPPA])) if d_cnt > 0 else 0.0
                if d_cnt > 0:
                    dm = occ_f == KAPPA
                    cm = dm[ae_u] != dm[ae_v]
                    g_e = float(np.mean(np.abs(phi_f[ae_v[cm]] - phi_f[ae_u[cm]]))) if np.any(cm) else 0.0
                else:
                    g_e = 0.0

                rows.append(
                    {
                        "part": "14A-2_accretion",
                        "mode": mode_lbl,
                        "alpha_int": int(alpha_v),
                        "M_bits": int(m_bits),
                        "n_passes": 55,
                        "N_50": int(d_cnt),
                        "N_50_inner": int(d_in),
                        "r_dead_eff": r_eff_f,
                        "r_dead_max": r_max_f,
                        "S_active": s_f,
                        "S_frac_init": float(s_f / max(s0_m, 1e-12)),
                        "max_strain_jcap": mstr_f,
                        "g_edge_mean": g_e,
                        "max_dE_int": int(mde_f),
                        "packet_cons_err": int(pkt_f),
                        "n_acc_swaps": int(n_acc_f),
                    }
                )
                if alpha_v == 0 and m_bits >= 2000:
                    lin_s_list.append(s_f)
                    lin_r_eff_list.append(r_eff_f)
                    lin_r_max_list.append(r_max_f)
                if alpha_v == 16:
                    bi_inner_dead.append(d_in)

        ms_sub = np.asarray(masses_acc[1:], dtype=np.float64)
        ss_sub = np.asarray(lin_s_list, dtype=np.float64)
        re_sub = np.asarray(lin_r_eff_list, dtype=np.float64)
        p_s_lin = float(np.polyfit(np.log(ms_sub), np.log(ss_sub), 1)[0])
        p_r_lin = float(np.polyfit(np.log(ms_sub), np.log(re_sub), 1)[0])

        return {
            "N_sites": int(qc.N_sites),
            "N_int": int(n_int),
            "N_e": int(n_e),
            "N_b": int(n_b),
            "J_cap": int(j_cap_i),
            "S0_cloud": s0_cloud,
            "rev_bit_errors": int(rev_bit_errors),
            "rev_demon_errors": int(rev_demon_errors),
            "p_S_lin": p_s_lin,
            "p_r_eff_lin": p_r_lin,
            "max_bi_inner_dead": int(max(bi_inner_dead)),
            "masses_sub": ms_sub,
            "S_lin_sub": ss_sub,
            "r_eff_lin_sub": re_sub,
            "radial_profiles": radial_profiles,
            "rows": rows,
            "runtime_s": float(time.perf_counter() - t0),
        }

    # ------------------------------------------------------------------
    # Shared 3D AKN Bar (Built ONCE and Reused Across Exps 14B, 14C, 14D)
    # ------------------------------------------------------------------
    def _get_akn_bar(self) -> dict[str, object]:
        if self._bar is not None:
            return self._bar

        t0 = time.perf_counter()
        cx = AKNCochainComplex(
            R_phys=25.0,
            domain_fn=lambda p: abs(p[0]) <= 24.0 and (p[1] ** 2 + p[2] ** 2 <= 1.35 ** 2),
        )
        n_tot = cx.N0 + cx.N1 + cx.N2 + cx.N3
        td0, td1, td2, d0_op, a_kd, gam, pos_all, _ = build_kd_operators(cx)
        x_all = np.ascontiguousarray(pos_all[:, 0], dtype=np.float64)
        m0 = 1e-3

        d0_dense = d0_op.toarray()
        ev0_d = np.linalg.eigvalsh(d0_dense)
        c_akn = float(np.mean([math.sqrt(ev0_d[n]) / (n * math.pi / 48.0) for n in range(1, 5)]))

        blocks = (
            d0_dense,
            (td0 @ td0.T + td1.T @ td1).toarray(),
            (td1 @ td1.T + td2.T @ td2).toarray(),
            (td2 @ td2.T).toarray(),
        )
        offs = (0, cx.N0, cx.N0 + cx.N1, cx.N0 + cx.N1 + cx.N2, n_tot)
        inv_h = np.zeros((n_tot, n_tot), dtype=np.float64)
        for bi, blk in enumerate(blocks):
            ev_b, ec_b = np.linalg.eigh(blk + (m0 * m0) * np.eye(blk.shape[0]))
            a0, a1 = offs[bi], offs[bi + 1]
            inv_h[a0:a1, a0:a1] = (ec_b * (1.0 / np.sqrt(ev_b))[None, :]) @ ec_b.T

        a_dense = np.ascontiguousarray(a_kd.toarray(), dtype=np.float64)
        h0 = 1j * a_dense + np.diag(m0 * gam)
        p_minus_block = 0.5 * (np.eye(n_tot, dtype=np.complex128) - h0 @ inv_h)
        pm_herm_err = float(np.max(np.abs(p_minus_block - p_minus_block.conj().T)))
        pm_idem_err = float(np.max(np.abs(p_minus_block @ p_minus_block - p_minus_block)))

        ev_h0, v_h0 = np.linalg.eigh(h0)
        psi0 = np.ascontiguousarray(v_h0[:, ev_h0 < 0.0], dtype=np.complex128)
        p_minus = np.ascontiguousarray(psi0 @ psi0.conj().T, dtype=np.complex128)
        p_plus = np.ascontiguousarray(np.eye(n_tot, dtype=np.complex128) - p_minus, dtype=np.complex128)

        idx_w = np.flatnonzero((x_all >= 5.0) & (x_all <= 21.5))
        ev_w, v_w = np.linalg.eigh(h0[np.ix_(idx_w, idx_w)])
        p0_win = np.ascontiguousarray(p_minus[np.ix_(idx_w, idx_w)], dtype=np.complex128)

        self._bar = {
            "cx": cx,
            "N_tot": n_tot,
            "chi": cx.chi,
            "c_AKN": c_akn,
            "m0": m0,
            "a_kd": a_kd,
            "a_dense": a_dense,
            "gam": gam,
            "x_all": x_all,
            "h0": h0,
            "psi0": psi0,
            "p_minus": p_minus,
            "p_plus": p_plus,
            "pm_herm_err": pm_herm_err,
            "pm_idem_err": pm_idem_err,
            "idx_w": idx_w,
            "ev_w": ev_w,
            "v_w": v_w,
            "p0_win": p0_win,
            "i_sp": speye(n_tot, format="csc", dtype=np.complex128),
            "build_s": float(time.perf_counter() - t0),
        }
        return self._bar

    def _evolve_dirac_sea(
        self,
        u_target: np.ndarray,
        tau_c: float,
        n_cayley: int,
        t_coast: float,
        ev_fin: np.ndarray | None = None,
        v_fin: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float, np.ndarray, np.ndarray]:
        """Exact unitary correlation evolution C(t) = U(t) P_-^(0) U(t)^dagger."""
        bar = self._get_akn_bar()
        a_kd = bar["a_kd"]
        a_dense: np.ndarray = bar["a_dense"]  # type: ignore[assignment]
        gam: np.ndarray = bar["gam"]  # type: ignore[assignment]
        m0 = float(bar["m0"])  # type: ignore[arg-type]
        psi: np.ndarray = bar["psi0"].copy()  # type: ignore[union-attr]
        p_minus: np.ndarray = bar["p_minus"]  # type: ignore[assignment]
        p_plus: np.ndarray = bar["p_plus"]  # type: ignore[assignment]
        idx_w: np.ndarray = bar["idx_w"]  # type: ignore[assignment]
        ev_w: np.ndarray = bar["ev_w"]  # type: ignore[assignment]
        v_w: np.ndarray = bar["v_w"]  # type: ignore[assignment]
        p0_win: np.ndarray = bar["p0_win"]  # type: ignore[assignment]
        i_sp = bar["i_sp"]

        if tau_c > 0.0 and n_cayley > 0:
            dt_c = float(tau_c) / float(n_cayley)
            m_diag = diags(m0 * gam)
            for k in range(n_cayley):
                t_mid = (float(k) + 0.5) * dt_c
                f_t = 0.5 * (1.0 - math.cos(math.pi * t_mid / float(tau_c)))
                u_mid = (1.0 - f_t) + f_t * u_target
                u_diag = diags(u_mid)
                hm = (0.5j * (u_diag @ a_kd + a_kd @ u_diag) + m_diag).tocsc()
                rhs = psi - (0.5j * dt_c) * (hm @ psi)
                lu = splu((i_sp + (0.5j * dt_c) * hm).tocsc())
                psi = lu.solve(rhs)

        if ev_fin is None or v_fin is None:
            h_fin = 0.5j * (u_target[:, None] * a_dense + a_dense * u_target[None, :]) + np.diag(m0 * gam)
            ev_fin, v_fin = np.linalg.eigh(h_fin)

        proj = v_fin.conj().T @ psi
        proj *= np.exp(-1j * ev_fin * float(t_coast))[:, None]
        psi_fin = v_fin @ proj
        c_mat = psi_fin @ psi_fin.conj().T

        idem_err = float(np.max(np.abs(c_mat @ c_mat - c_mat)))
        tr_err = abs(float(np.real(np.trace(c_mat - p_minus))))
        n_bar = float(np.real(np.sum(p_plus * c_mat.T)))

        dc_w = c_mat[np.ix_(idx_w, idx_w)] - p0_win
        dn = np.real(np.einsum("ik,ij,jk->k", v_w.conj(), dc_w, v_w))
        m_pos = ev_w > 0.0
        dn_pos = np.maximum(dn[m_pos], 0.0)
        n_out = float(np.sum(dn_pos))
        e_out = float(np.sum(ev_w[m_pos] * dn_pos))

        return c_mat, dn, n_out, e_out, n_bar, idem_err, tr_err, ev_fin, v_fin

    # ------------------------------------------------------------------
    # Exp 14B & Exp 14C: Live Hawking Sweep, Smooth Collapse, Ceiling & First Law
    # ------------------------------------------------------------------
    def run_exp14b_and_14c(self, res_14a: dict[str, object]) -> tuple[dict[str, object], dict[str, object]]:
        """Run Exps 14B (Rindler, live Hawking, smooth collapse) and 14C (ceiling, First Law, ODE)."""
        t0 = time.perf_counter()
        bar = self._get_akn_bar()
        a_dense: np.ndarray = bar["a_dense"]  # type: ignore[assignment]
        gam: np.ndarray = bar["gam"]  # type: ignore[assignment]
        x_all: np.ndarray = bar["x_all"]  # type: ignore[assignment]
        p_minus: np.ndarray = bar["p_minus"]  # type: ignore[assignment]
        p_plus: np.ndarray = bar["p_plus"]  # type: ignore[assignment]
        psi0: np.ndarray = bar["psi0"]  # type: ignore[assignment]
        ev_w: np.ndarray = bar["ev_w"]  # type: ignore[assignment]
        m0 = float(bar["m0"])  # type: ignore[arg-type]
        c_akn = float(bar["c_AKN"])  # type: ignore[arg-type]

        # --- Part 14B-1: Static Rindler Unruh calibration ---
        idx_r = np.flatnonzero(x_all > 0.0)
        a_r = a_dense[np.ix_(idx_r, idx_r)]
        u_r = x_all[idx_r]
        h_rin = 0.5j * (u_r[:, None] * a_r + a_r * u_r[None, :]) + np.diag(m0 * u_r * gam[idx_r])
        ev_r, v_r = np.linalg.eigh(h_rin)
        occ_r = np.real(np.einsum("ik,ij,jk->k", v_r.conj(), p_minus[np.ix_(idx_r, idx_r)], v_r))
        m_rin_fit = (ev_r >= 0.05) & (ev_r <= 1.2)
        er_f, nr_f = ev_r[m_rin_fit], occ_r[m_rin_fit]
        popt_u, _ = curve_fit(
            lambda e_v, t_v: 1.0 / (np.exp(e_v / t_v) + 1.0),
            er_f,
            nr_f,
            p0=[c_akn / (2.0 * math.pi)],
            bounds=(1e-3, 5.0),
        )
        t_unruh = float(popt_u[0])
        alpha_h_ratio = t_unruh / (c_akn / (2.0 * math.pi))
        r2_unruh = _r2_score(nr_f, 1.0 / (np.exp(er_f / t_unruh) + 1.0))

        # --- Part 14B-2 & 14C-1: 10-point live Hawking sweep ---
        kaps = (0.15, 0.25, 0.40, 0.60, 0.85, 1.20, 1.80, 2.80, 4.50, 8.00)
        mf = (ev_w >= 0.08) & (ev_w <= 1.35)
        ew_fit = ev_w[mf]

        rows_14b: list[dict[str, float | str]] = []
        rows_14c: list[dict[str, float | str]] = []
        spectra_samples: dict[float, tuple[np.ndarray, np.ndarray, float, float]] = {}
        ev_040: np.ndarray | None = None
        v_040: np.ndarray | None = None
        x_bins = np.linspace(-24.0, 24.0, 49)
        x_bin_mid = 0.5 * (x_bins[:-1] + x_bins[1:])
        t_slices = np.linspace(0.0, 24.0, 33)
        spacetime_grid = np.zeros((len(t_slices), len(x_bin_mid)), dtype=np.float64)
        cross_corr_max = 0.0
        cross_corr_mean = 0.0

        for kap in kaps:
            u_vec = np.tanh(float(kap) * x_all)
            c_mat, dn, n_out, e_out, n_bar, idem_e, tr_e, evf, vf = self._evolve_dirac_sea(
                u_vec, tau_c=0.0, n_cayley=0, t_coast=24.0
            )
            yw = dn[mf]
            p_guess = min(float(kap) / (2.0 * math.pi), 0.35)
            pf, _ = curve_fit(
                lambda e_v, amp, t_v: amp / (np.exp(e_v / t_v) + 1.0),
                ew_fit,
                yw,
                p0=[0.5, p_guess],
                bounds=([0.05, 1e-3], [3.0, 5.0]),
            )
            r2_free = _r2_score(yw, pf[0] / (np.exp(ew_fit / pf[1]) + 1.0))

            pc, _ = curve_fit(
                lambda e_v, t_v: 0.5 / (np.exp(e_v / t_v) + 1.0),
                ew_fit,
                yw,
                p0=[p_guess],
                bounds=(1e-3, 5.0),
            )
            r2_ch = _r2_score(yw, 0.5 / (np.exp(ew_fit / pc[0]) + 1.0))

            l_h = float(e_out / 19.0)
            mean_e = float(e_out / max(n_out, 1e-12))

            row_common = {
                "part": "14B-2_hawking_sweep" if kap <= 1.20 else "14C-1_ultra_kappa",
                "kappa_H": float(kap),
                "tau_c": 0.0,
                "r_s": float(0.5 / float(kap)),
                "T_free": float(pf[1]),
                "A_free": float(pf[0]),
                "R2_free": r2_free,
                "T_chiral": float(pc[0]),
                "R2_chiral": r2_ch,
                "N_out": n_out,
                "E_out": e_out,
                "L_H": l_h,
                "mean_E": mean_e,
                "N_bar": n_bar,
                "idem_err": idem_e,
                "tr_err": tr_e,
            }
            if kap <= 1.20:
                rows_14b.append(row_common)
            rows_14c.append(dict(row_common))

            if round(float(kap), 2) in (0.25, 0.40, 0.60):
                spectra_samples[float(kap)] = (ew_fit, yw.copy(), float(pf[0]), float(pf[1]))

            if abs(float(kap) - 0.40) < 1e-9:
                ev_040, v_040 = evf, vf
                # Compute spacetime excitation density n_exc(x, t) across 33 slices
                proj0 = v_040.conj().T @ psi0
                for ti, t_val in enumerate(t_slices):
                    psi_t = v_040 @ (np.exp(-1j * ev_040 * float(t_val))[:, None] * proj0)
                    p_exc = p_plus @ psi_t
                    n_site_t = np.sum(np.abs(p_exc) ** 2, axis=1)
                    for bi in range(len(x_bin_mid)):
                        bm = (x_all >= x_bins[bi]) & (x_all < x_bins[bi + 1] + (1e-9 if bi == len(x_bin_mid) - 1 else 0.0))
                        spacetime_grid[ti, bi] = float(np.sum(n_site_t[bm]))
                # Cross-horizon pair correlations
                dc_all = c_mat - p_minus
                m_l = x_all < -2.0
                m_r = x_all > 2.0
                cross_blk = np.abs(dc_all[np.ix_(m_l, m_r)]) ** 2
                cross_corr_max = float(np.max(cross_blk))
                cross_corr_mean = float(np.mean(cross_blk))

        assert ev_040 is not None and v_040 is not None

        # Fit linear Hawking law T_H(kap) across kap in [0.15..1.20]
        r_b2 = [r for r in rows_14b if r["part"] == "14B-2_hawking_sweep"]
        k_6 = np.array([float(r["kappa_H"]) for r in r_b2], dtype=np.float64)
        tf_6 = np.array([float(r["T_free"]) for r in r_b2], dtype=np.float64)
        tc_6 = np.array([float(r["T_chiral"]) for r in r_b2], dtype=np.float64)
        poly_f = np.polyfit(k_6, tf_6, 1)
        poly_c = np.polyfit(k_6, tc_6, 1)
        r2_hawking_free = _r2_score(tf_6, np.polyval(poly_f, k_6))
        r2_hawking_chiral = _r2_score(tc_6, np.polyval(poly_c, k_6))

        # --- Part 14B-3: Smooth collapse robustness at kappa_H = 0.40 ---
        u_040 = np.tanh(0.40 * x_all)
        smooth_rows: list[dict[str, float | str]] = []
        t_ch_sudden = None
        for tau_c in (0.0, 3.0, 6.0, 12.0):
            _, dn_s, n_out_s, e_out_s, n_bar_s, id_s, tr_s, _, _ = self._evolve_dirac_sea(
                u_040,
                tau_c=float(tau_c),
                n_cayley=14 if tau_c > 0.0 else 0,
                t_coast=20.0,
                ev_fin=ev_040,
                v_fin=v_040,
            )
            yw_s = dn_s[mf]
            pc_s, _ = curve_fit(
                lambda e_v, t_v: 0.5 / (np.exp(e_v / t_v) + 1.0),
                ew_fit,
                yw_s,
                p0=[0.13],
                bounds=(1e-3, 5.0),
            )
            r2_cs = _r2_score(yw_s, 0.5 / (np.exp(ew_fit / pc_s[0]) + 1.0))
            if tau_c == 0.0:
                t_ch_sudden = float(pc_s[0])
            row_s = {
                "part": "14B-3_smooth_collapse",
                "kappa_H": 0.40,
                "tau_c": float(tau_c),
                "r_s": 1.25,
                "T_free": float(pc_s[0]),
                "A_free": 0.5,
                "R2_free": r2_cs,
                "T_chiral": float(pc_s[0]),
                "R2_chiral": r2_cs,
                "N_out": n_out_s,
                "E_out": e_out_s,
                "L_H": float(e_out_s / 19.0),
                "mean_E": float(e_out_s / max(n_out_s, 1e-12)),
                "N_bar": n_bar_s,
                "idem_err": id_s,
                "tr_err": tr_s,
            }
            rows_14b.append(row_s)
            smooth_rows.append(row_s)

        assert t_ch_sudden is not None
        max_smooth_rel_diff = max(
            abs(float(r["T_chiral"]) - t_ch_sudden) / t_ch_sudden for r in smooth_rows
        )

        # --- Part 14C-2: Discrete First Law Audit ---
        ca_densities = (
            ("Scalar Vacuum", 0.0417),
            ("Kahler-Dirac Sea", 1.3084),
            ("kappa=50 Deadlocked", 31.3005),
        )
        implied_a_over_lp = {
            nm: float(math.sqrt(4.0 * alpha_h_ratio * ca)) for nm, ca in ca_densities
        }

        ms_sub: np.ndarray = res_14a["masses_sub"]  # type: ignore[assignment]
        ss_sub: np.ndarray = res_14a["S_lin_sub"]  # type: ignore[assignment]
        re_sub: np.ndarray = res_14a["r_eff_lin_sub"]  # type: ignore[assignment]
        m_mid_arr: list[float] = []
        fl_prods: list[float] = []
        for i in range(len(ms_sub) - 1):
            ds_dm = (ss_sub[i + 1] - ss_sub[i]) / (ms_sub[i + 1] - ms_sub[i])
            m_mid = 0.5 * (ms_sub[i + 1] + ms_sub[i])
            r_mid = 0.5 * (re_sub[i + 1] + re_sub[i])
            prod = float((m_mid / (r_mid * r_mid)) * ds_dm)
            m_mid_arr.append(float(m_mid))
            fl_prods.append(prod)
            rows_14c.append(
                {
                    "part": "14C-2_first_law_newtonian",
                    "kappa_H": float(m_mid),
                    "tau_c": float(r_mid),
                    "r_s": float(ds_dm),
                    "T_free": float(prod),
                    "A_free": 0.0,
                    "R2_free": 0.0,
                    "T_chiral": 0.0,
                    "R2_chiral": 0.0,
                    "N_out": 0.0,
                    "E_out": 0.0,
                    "L_H": 0.0,
                    "mean_E": 0.0,
                    "N_bar": 0.0,
                    "idem_err": 0.0,
                    "tr_err": 0.0,
                }
            )
        fl_arr = np.asarray(fl_prods, dtype=np.float64)
        first_law_cv_pct = float(100.0 * np.std(fl_arr) / max(float(np.mean(fl_arr)), 1e-30))

        # --- Part 14C-3: Evaporation ODE Back-Reaction M_0 = 2.5 -> 0.05 ---
        kaps_arr = np.asarray(kaps, dtype=np.float64)
        l_akn_arr = np.asarray([float(r["L_H"]) for r in rows_14c[: len(kaps)]], dtype=np.float64)
        c_sb = float(np.mean(l_akn_arr[1:4] / (kaps_arr[1:4] ** 2)))
        k_end = 1.0 / (2.0 * 0.05)  # r_s = M => kappa(M) = 1/(2M), so kappa(0.05) = 10.0
        l_gr_end = float(c_sb * (k_end ** 2))
        l_akn_end = float(np.interp(k_end, kaps_arr, l_akn_arr))
        endpoint_supp = float(l_gr_end / max(l_akn_end, 1e-30))

        # Integrate dM/dt = -L(M) for 3 models from M0=2.5 until M<=0.05
        ode_results: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        dt_ode = 0.5
        for ode_name in ("Continuum_GR", "Discrete_AKN", "AKN_BI_Cap"):
            m_cur = 2.50
            ts_o = [0.0]
            ms_o = [m_cur]
            for st in range(1, 20000):
                k_m = 1.0 / (2.0 * m_cur)
                if ode_name == "Continuum_GR":
                    lum = c_sb * (k_m ** 2)
                elif ode_name == "Discrete_AKN":
                    lum = float(np.interp(k_m, kaps_arr, l_akn_arr))
                else:
                    lum = float(np.interp(min(k_m, 0.80), kaps_arr, l_akn_arr))
                m_cur = max(0.05, m_cur - lum * dt_ode)
                if st % 20 == 0 or m_cur <= 0.05:
                    ts_o.append(st * dt_ode)
                    ms_o.append(m_cur)
                if m_cur <= 0.05:
                    break
            ode_results[ode_name] = (np.asarray(ts_o, dtype=np.float64), np.asarray(ms_o, dtype=np.float64))

        res_14b = {
            "N_tot": int(bar["N_tot"]),  # type: ignore[arg-type]
            "chi": int(bar["chi"]),  # type: ignore[arg-type]
            "c_AKN": c_akn,
            "pm_herm_err": float(bar["pm_herm_err"]),  # type: ignore[arg-type]
            "pm_idem_err": float(bar["pm_idem_err"]),  # type: ignore[arg-type]
            "T_unruh": t_unruh,
            "alpha_H_ratio": alpha_h_ratio,
            "R2_unruh": r2_unruh,
            "r2_hawking_free": r2_hawking_free,
            "r2_hawking_chiral": r2_hawking_chiral,
            "slope_hawking_free": float(poly_f[0]),
            "slope_hawking_chiral": float(poly_c[0]),
            "max_smooth_rel_diff": max_smooth_rel_diff,
            "spacetime_t": t_slices,
            "spacetime_x": x_bin_mid,
            "spacetime_n_exc": spacetime_grid,
            "cross_corr_max": cross_corr_max,
            "cross_corr_mean": cross_corr_mean,
            "spectra_samples": spectra_samples,
            "smooth_rows": smooth_rows,
            "rows": rows_14b,
        }

        res_14c = {
            "T_max_k8": float(rows_14c[9]["T_free"]),
            "T_sat_rel_diff": abs(float(rows_14c[9]["T_free"]) - float(rows_14c[8]["T_free"])) / float(rows_14c[9]["T_free"]),
            "mean_E_max": float(max(float(r["mean_E"]) for r in rows_14c[:10])),
            "C_SB": c_sb,
            "endpoint_suppression": endpoint_supp,
            "implied_a_over_lp": implied_a_over_lp,
            "first_law_M_mid": np.asarray(m_mid_arr, dtype=np.float64),
            "first_law_prods": fl_arr,
            "first_law_cv_pct": first_law_cv_pct,
            "ode_results": ode_results,
            "rows": rows_14c,
            "runtime_s": float(time.perf_counter() - t0),
        }
        return res_14b, res_14c

    # ------------------------------------------------------------------
    # Exp 14D: Born-Infeld / Hayward Regular BH Shutoff & Cold Remnant
    # ------------------------------------------------------------------
    def run_exp14d_regular_bh_remnant(self, l_bi: float = 0.45) -> dict[str, object]:
        """Exp 14D: Live Hayward regular-core Hawking shutoff and long-time remnant stabilization."""
        t0 = time.perf_counter()
        bar = self._get_akn_bar()
        x_all: np.ndarray = bar["x_all"]  # type: ignore[assignment]
        l_bi_f = float(l_bi)
        m_crit = float((3.0 * math.sqrt(3.0) / 4.0) * l_bi_f)

        def hayward_f(r: np.ndarray, m_v: float) -> np.ndarray:
            return 1.0 - (2.0 * m_v * r * r) / (r ** 3 + 2.0 * m_v * l_bi_f * l_bi_f)

        def hayward_r_shift_and_kappa(m_v: float) -> tuple[float, float]:
            if m_v <= m_crit + 1e-9:
                r_pk = float((4.0 * m_v * l_bi_f * l_bi_f) ** (1.0 / 3.0))
                return r_pk, 0.0
            roots = np.roots([1.0, -2.0 * m_v, 0.0, 2.0 * m_v * l_bi_f * l_bi_f])
            real_r = np.real(roots[np.abs(np.imag(roots)) < 1e-8])
            r_plus = float(np.max(real_r))
            # f'(r_+) = -2M * [2r(r^3+a) - r^2(3r^2)] / (r^3+a)^2 where a = 2*M*l_bi^2, r_+^3+a = 2*M*r_+^2
            a_val = 2.0 * m_v * l_bi_f * l_bi_f
            df_dr = -2.0 * m_v * (2.0 * r_plus * (r_plus ** 3 + a_val) - 3.0 * (r_plus ** 4)) / ((r_plus ** 3 + a_val) ** 2)
            return r_plus, float(0.5 * df_dr)

        masses = (2.20, 1.50, 1.05, 0.80, 0.66, 0.60, m_crit, 0.45)
        rows_14d: list[dict[str, float | str]] = []

        for m_val in masses:
            r_sh, kap_reg = hayward_r_shift_and_kappa(float(m_val))
            u_reg = hayward_f(np.abs(x_all + r_sh), float(m_val))
            u_sing = np.tanh(x_all / (4.0 * float(m_val)))

            _, _, n_q, e_q, nb_q, id_q, tr_q, ev_reg, v_reg = self._evolve_dirac_sea(
                u_reg, tau_c=0.0, n_cayley=0, t_coast=22.0
            )
            _, _, n_s, e_s, nb_s, id_s, tr_s, _, _ = self._evolve_dirac_sea(
                u_reg, tau_c=10.0, n_cayley=10, t_coast=18.0, ev_fin=ev_reg, v_fin=v_reg
            )
            _, _, n_sg, e_sg, nb_sg, id_sg, tr_sg, _, _ = self._evolve_dirac_sea(
                u_sing, tau_c=10.0, n_cayley=10, t_coast=18.0
            )

            rows_14d.append(
                {
                    "M": float(m_val),
                    "M_over_Mcrit": float(m_val / m_crit),
                    "r_shift": r_sh,
                    "kappa_reg": kap_reg,
                    "E_reg_quench": e_q,
                    "N_reg_quench": n_q,
                    "Nbar_reg_quench": nb_q,
                    "E_reg_smooth": e_s,
                    "N_reg_smooth": n_s,
                    "Nbar_reg_smooth": nb_s,
                    "E_sing_smooth": e_sg,
                    "N_sing_smooth": n_sg,
                    "Nbar_sing_smooth": nb_sg,
                    "max_idem_err": max(id_q, id_s, id_sg),
                    "max_tr_err": max(tr_q, tr_s, tr_sg),
                }
            )

        # Long-time remnant evaporation ODE (M_0 = 2.20, t in [0, 4500])
        ms_arr = np.asarray([float(r["M"]) for r in rows_14d], dtype=np.float64)
        ord_m = np.argsort(ms_arr)
        ms_asc = ms_arr[ord_m]
        l_reg_asc = np.asarray([float(r["E_reg_smooth"]) for r in rows_14d], dtype=np.float64)[ord_m] / 18.0
        l_sing_asc = np.asarray([float(r["E_sing_smooth"]) for r in rows_14d], dtype=np.float64)[ord_m] / 18.0
        l_crit_floor = float(l_reg_asc[int(np.argmin(np.abs(ms_asc - m_crit)))])

        t_max = 4500
        ts_ode = np.arange(t_max + 1, dtype=np.float64)
        m_sing_t = np.zeros(t_max + 1, dtype=np.float64)
        m_raw_t = np.zeros(t_max + 1, dtype=np.float64)
        m_steady_t = np.zeros(t_max + 1, dtype=np.float64)
        m_sing_t[0] = m_raw_t[0] = m_steady_t[0] = 2.20
        t_evap_sing = t_max + 1

        for st in range(1, t_max + 1):
            ms = m_sing_t[st - 1]
            if ms > 0.0:
                ms = max(0.0, ms - float(np.interp(ms, ms_asc, l_sing_asc)))
                if ms == 0.0 and t_evap_sing > t_max:
                    t_evap_sing = st
            m_sing_t[st] = ms

            mr = m_raw_t[st - 1]
            m_raw_t[st] = max(0.0, mr - float(np.interp(mr, ms_asc, l_reg_asc)))

            mst = m_steady_t[st - 1]
            if mst > m_crit:
                lh_st = max(float(np.interp(mst, ms_asc, l_reg_asc)) - l_crit_floor, 0.0)
                mst = max(m_crit, mst - lh_st)
            m_steady_t[st] = mst

        by_m = {round(float(r["M"]), 4): r for r in rows_14d}
        pk = by_m[0.8000]
        cr = by_m[round(m_crit, 4)]
        sub = by_m[0.4500]

        return {
            "l_BI": l_bi_f,
            "M_crit": m_crit,
            "peak_E_reg_sm": float(pk["E_reg_smooth"]),
            "crit_E_reg_sm": float(cr["E_reg_smooth"]),
            "sub_E_reg_sm": float(sub["E_reg_smooth"]),
            "e_drop_crit": float(pk["E_reg_smooth"]) / max(float(cr["E_reg_smooth"]), 1e-12),
            "e_drop_sub": float(pk["E_reg_smooth"]) / max(float(sub["E_reg_smooth"]), 1e-12),
            "nbar_drop_crit": float(pk["Nbar_reg_smooth"]) / max(float(cr["Nbar_reg_smooth"]), 1e-12),
            "nbar_drop_sub": float(pk["Nbar_reg_smooth"]) / max(float(sub["Nbar_reg_smooth"]), 1e-12),
            "sing_over_reg_045": float(sub["E_sing_smooth"]) / max(float(sub["E_reg_smooth"]), 1e-12),
            "t_evap_sing": int(t_evap_sing),
            "M_sing_4500": float(m_sing_t[-1]),
            "M_reg_raw_4500": float(m_raw_t[-1]),
            "M_reg_steady_4500": float(m_steady_t[-1]),
            "ode_t": ts_ode,
            "ode_M_sing": m_sing_t,
            "ode_M_raw": m_raw_t,
            "ode_M_steady": m_steady_t,
            "rows": rows_14d,
            "runtime_s": float(time.perf_counter() - t0),
        }
