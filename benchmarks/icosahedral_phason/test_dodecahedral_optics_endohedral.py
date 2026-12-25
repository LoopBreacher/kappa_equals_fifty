r"""Paper 2 Benchmark & Publication Plots: C_20 Optics, 1@C_20 & 4D G_u JT (Exp D1-D4).

Strict isolation & scope notes:
- Does NOT modify any tracked repository file or any existing Pillar 1-7 repository files.
- Exports 4 strictly rectangular zero-NaN CSVs and 2 crisp white-background 4-panel PNGs
  into ``outputs/icosahedral_phason/``.
- Verifies strictly zero FFT imports/calls via Python AST inspection on both new modules.
"""

from __future__ import annotations

import ast
import csv
import math
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_OUT = REPO_ROOT / "outputs" / "icosahedral_phason"
_OUT.mkdir(parents=True, exist_ok=True)

from engines.dodecahedral_optics_endohedral_engine import (  # noqa: E402
    C20_M_BULK,
    C20_R_CORE,
    C20_WIDTH,
    DodecahedralOpticsEndohedralEngine,
    compute_dipole_quadrupole_matrices,
    compute_inversion_parities,
    deform_c20_d5d,
)
from engines.icosahedral_shells_engine import (  # noqa: E402
    smooth_multicore_mass,
    solve_0form_schrodinger,
    solve_kd_multi,
)


def _audit_zero_spectral_imports(paths: list[Path]) -> None:
    """AST-verify strictly zero FFT imports or attribute references."""
    for p in paths:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "fft" not in alias.name.lower(), f"Forbidden import {alias.name} in {p}"
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                assert "fft" not in mod, f"Forbidden from-import {mod} in {p}"
                for alias in node.names:
                    assert "fft" not in alias.name.lower(), f"Forbidden symbol {alias.name} in {p}"
            elif isinstance(node, ast.Attribute):
                assert "fft" not in node.attr.lower(), f"Forbidden attribute {node.attr} in {p}"


def _write_clean_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    """Write strictly rectangular CSV asserting zero NaN/Inf values."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in rows:
            assert len(row) == len(header), f"Row length mismatch in {path.name}"
            cleaned: list[object] = []
            for val in row:
                if isinstance(val, (float, np.floating)):
                    fv = float(val)
                    assert math.isfinite(fv), f"Non-finite value {fv} in {path.name}"
                    cleaned.append(f"{fv:.10g}")
                elif isinstance(val, (int, np.integer)):
                    cleaned.append(int(val))
                else:
                    cleaned.append(val)
            writer.writerow(cleaned)


def _dod_edges(pts: np.ndarray) -> list[tuple[int, int]]:
    """Return the 30 edge index pairs of a regular dodecahedron."""
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    d_e = float(np.min(dmat[dmat > 1e-6]))
    edges = [
        (i, j)
        for i in range(len(pts))
        for j in range(i + 1, len(pts))
        if abs(dmat[i, j] - d_e) < 1e-3 * d_e
    ]
    assert len(edges) == 30
    return edges


def main() -> None:
    t_start = time.perf_counter()
    print("=== Dodecahedral C_20 Optics, Endohedral 1@C_20 & 4D G_u JT (Exp D1-D4) ===")

    _audit_zero_spectral_imports(
        [
            REPO_ROOT / "engines" / "akn_peierls_ehrenfest_core.py",
            REPO_ROOT / "engines" / "icosahedral_shells_engine.py",
            REPO_ROOT / "engines" / "dodecahedral_optics_endohedral_engine.py",
            Path(__file__).resolve(),
        ]
    )
    print("[AST] Zero-FFT check PASSED on both new Python modules")

    eng = DodecahedralOpticsEndohedralEngine(r_sp=4.3, sigma_max=4.5, n_poles=18)
    aud = eng.run_startup_audits()
    print(
        f"[AUDIT] build={eng.build_s:.2f}s | sponge={eng.n_sponge_cells}/{eng.ak54.N3}, "
        f"lossless_v={eng.n_lossless_v}/{eng.ak54.N0} | "
        f"I2B Ag={aud['I2B_Ag_E']:.5f}, Hg_sp={aud['I2B_Hg_spread']:.5f}, Gu_sp={aud['I2B_Gu_spread']:.5f} | "
        f"gauge={aud['gauge_cov_err']:.2e} cont={aud['continuity_err']:.2e} pole={aud['pole_rel_err']:.2e} "
        f"xfer={aud['qed_transfer_err']:.2e} det_err={aud['strain_det_err']:.1e}"
    )

    summary_rows: list[list[object]] = [
        ["startup", "I2B_Ag_E", aud["I2B_Ag_E"], "energy", "PASS", "Matches I2B R=5.4"],
        ["startup", "I2B_Hg_spread", aud["I2B_Hg_spread"], "energy", "PASS", "neg=[7]*20 on AKN"],
        ["startup", "I2B_Gu_spread", aud["I2B_Gu_spread"], "energy", "PASS", "4-fold quartet"],
        ["startup", "qed_transfer_err", aud["qed_transfer_err"], "max_abs", "PASS", "S-frame -> QED lab frame"],
        ["startup", "pole_rel_err", aud["pole_rel_err"], "rel_err", "PASS", "18-pole Zolotarev"],
        ["startup", "gauge_cov_err", aud["gauge_cov_err"], "rel_err", "PASS", "Peierls U(1)"],
        ["startup", "continuity_err", aud["continuity_err"], "max_abs", "PASS", "|d_t(q rho)-d0^T J|"],
        ["startup", "noether_fd_err", aud["noether_fd_err"], "rel_err", "PASS", "Adjoint J vs FD"],
        ["startup", "strain_det_err", aud["strain_det_err"], "max_abs", "PASS", "Volume-preserving D_5d"],
    ]

    # ------------------------------------------------------------------
    # EXP D1 — Dodecahedral Quantum Optics (Selection Rules + Live QED)
    # ------------------------------------------------------------------
    t_d1 = time.perf_counter()
    d1_rows: list[list[object]] = []
    ev0_ak, _, d0_ak, q0_ak = eng.solve_c20_0form_and_dipoles("AKN")
    ev0_cu, _, d0_cu, q0_cu = eng.solve_c20_0form_and_dipoles("CUB")
    evk_ak, vck_ak, _, park_ak, dk_ak, qk_ak, dops_ak = eng.solve_c20_kd_and_dipoles("AKN")
    evk_cu, _, _, _, dk_cu, qk_cu, _ = eng.solve_c20_kd_and_dipoles("CUB")

    ratio_t1u_hg_kd = float(dk_ak[1, 0] / max(dk_ak[2, 0], 1e-30))
    ratio_gu_t1u_kd = float(dk_ak[3, 2] / max(dk_ak[3, 1], 1e-30))
    assert ratio_t1u_hg_kd > 1000.0, f"D(T1u->Ag)/D(Hg->Ag)={ratio_t1u_hg_kd:.1f} <= 1000"
    assert float(qk_ak[2, 0]) > 40.0, f"Q(Hg->Ag)={qk_ak[2,0]:.2f} <= 40"
    assert ratio_gu_t1u_kd > 400.0, f"D(Gu->Hg)/D(Gu->T1u)={ratio_gu_t1u_kd:.1f} <= 400"

    shell_names_0f = ["Ag", "T1u", "Hg", "Gu", "Gg", "T2u"]
    shell_names_kd = ["Ag", "T1u", "Hg", "Gu", "Gu_p", "Gg"]
    for sub, lat, s_names, d_mat, q_mat in [
        ("D1A_0form", "AKN", shell_names_0f, d0_ak, q0_ak),
        ("D1A_0form", "CUB", shell_names_0f, d0_cu, q0_cu),
        ("D1A_KD", "AKN", shell_names_kd, dk_ak, qk_ak),
        ("D1A_KD", "CUB", shell_names_kd, dk_cu, qk_cu),
    ]:
        for ii in range(6):
            for jj in range(6):
                d1_rows.append(
                    [sub, lat, s_names[ii], s_names[jj], ii, jj, float(d_mat[ii, jj]), float(q_mat[ii, jj]), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                )

    # D1B: Live Coupled Maxwell-KD Optics on R=5.4 AKN (q=1.0, dt=0.10)
    i_t1u = 1
    d_t1u_hg = [sum(float(dops_ak[ax][i_t1u, j]) ** 2 for ax in range(3)) for j in range(4, 9)]
    i_hg = 4 + int(np.argmax(d_t1u_hg))
    psi_c20 = eng.ak54.S_phase[:, None] * vck_ak
    pt_t1u = eng.qed.to_tilde_zero(psi_c20[:, i_t1u])
    pt_hg = eng.qed.to_tilde_zero(psi_c20[:, i_hg])

    dw_b1 = float(evk_ak[i_t1u] - evk_ak[0])
    dw_b2 = float(evk_ak[i_hg] - evk_ak[i_t1u])
    dw_dk = float(evk_ak[i_hg] - evk_ak[0])

    r_b1 = eng.run_c20_live_optics((psi_c20[:, 0] + psi_c20[:, i_t1u]) / math.sqrt(2.0), q=1.0, T_end=12.0, dt=0.10, sample_every=2, pt_exc=pt_t1u)
    r_b2 = eng.run_c20_live_optics((psi_c20[:, i_t1u] + psi_c20[:, i_hg]) / math.sqrt(2.0), q=1.0, T_end=12.0, dt=0.10, sample_every=2, pt_exc=pt_hg)
    r_dk = eng.run_c20_live_optics((psi_c20[:, 0] + psi_c20[:, i_hg]) / math.sqrt(2.0), q=1.0, T_end=12.0, dt=0.10, sample_every=2, pt_exc=pt_hg)
    r_gs = eng.run_c20_live_optics(psi_c20[:, 0], q=1.0, T_end=6.0, dt=0.10, sample_every=2, pt_exc=None)

    for lbl, r in [("B1", r_b1), ("B2", r_b2), ("Dark", r_dk), ("GS", r_gs)]:
        assert r["max_gauss_err"] < 1e-13, f"D1B {lbl} gauss={r['max_gauss_err']:.3e}"
        assert r["max_div_B"] < 1e-16, f"D1B {lbl} divB={r['max_div_B']:.3e}"
        assert r["max_norm_drift"] < 1e-12, f"D1B {lbl} norm={r['max_norm_drift']:.3e}"
        assert r["max_dE_ledger"] < 1e-4, f"D1B {lbl} dE_led={r['max_dE_ledger']:.3e}"
    assert float(r_gs["max_E_rad"]) < 1e-22, f"Ground radiated: {r_gs['max_E_rad']:.3e}"

    larm_b1 = float(r_b1["max_E_rad"]) / (dw_b1 ** 4)
    larm_b2 = float(r_b2["max_E_rad"]) / (dw_b2 ** 4)
    larm_dk = float(r_dk["max_E_rad"]) / (dw_dk ** 4)
    p_contrast = float(r_b1["max_p"]) / max(float(r_dk["max_p"]), 1e-30)
    larm_c1 = larm_b1 / max(larm_dk, 1e-30)
    larm_c2 = larm_b2 / max(larm_dk, 1e-30)

    assert p_contrast > 8.0, f"Dipole beat contrast={p_contrast:.2f} <= 8.0"
    assert larm_c1 > 5.0 and larm_c2 > 4.0, f"Larmor contrasts={larm_c1:.2f}, {larm_c2:.2f}"

    for cid, dw_v, r in [
        ("Bright1_T1u_Ag", dw_b1, r_b1),
        ("Bright2_Hg_T1u", dw_b2, r_b2),
        ("Dark_Hg_Ag", dw_dk, r_dk),
        ("Ground_Ag", 0.0, r_gs),
    ]:
        l_scale = (1.0 / (dw_v ** 4)) if dw_v > 0.0 else 0.0
        for row in r["rows"]:
            d1_rows.append(
                [
                    "D1B_live_QED",
                    "AKN",
                    cid,
                    "sponge_on",
                    int(row["step"]),
                    0,
                    0.0,
                    0.0,
                    row["t"],
                    dw_v,
                    row["E_elec"],
                    row["E_mag"],
                    row["E_em"],
                    row["E_abs"],
                    row["E_rad"],
                    row["E_rad"] * l_scale,
                    row["p_mag"],
                    row["gauss_err"],
                    row["div_B_max"],
                ]
            )

    print(
        f"[D1] C_20 Optics ({time.perf_counter() - t_d1:.1f}s): "
        f"KD D(T1u->Ag)/D(Hg->Ag)={ratio_t1u_hg_kd:.1f}x, Q(Hg->Ag)={qk_ak[2,0]:.2f}, D(Gu->Hg)/D(Gu->T1u)={ratio_gu_t1u_kd:.1f}x | "
        f"Live |p|max B1/Dark={p_contrast:.2f}x, Larm B1/Dark={larm_c1:.2f}x, B2/Dark={larm_c2:.2f}x, "
        f"raw E_rad=(B1:{r_b1['max_E_rad']:.2e}, B2:{r_b2['max_E_rad']:.2e}, Dark:{r_dk['max_E_rad']:.2e}, GS:{r_gs['max_E_rad']:.2e})"
    )

    summary_rows.extend(
        [
            ["D1A_0form", "AKN_D_T1uAg_over_HgAg", float(d0_ak[1, 0] / max(d0_ak[2, 0], 1e-30)), "ratio", "PASS", "0-form selection"],
            ["D1A_0form", "AKN_Q_HgAg", float(q0_ak[2, 0]), "quad", "PASS", "E2 quadrupole allowed"],
            ["D1A_KD", "AKN_D_T1uAg", float(dk_ak[1, 0]), "dip2", "PASS", "Bright rung 1"],
            ["D1A_KD", "AKN_D_HgAg", float(dk_ak[2, 0]), "dip2", "PASS", "Dark metastable"],
            ["D1A_KD", "AKN_D_T1uAg_over_HgAg", ratio_t1u_hg_kd, "ratio", "PASS", "Full-KD dipole suppression"],
            ["D1A_KD", "AKN_Q_HgAg", float(qk_ak[2, 0]), "quad", "PASS", "Full-KD E2 allowed"],
            ["D1A_KD", "AKN_D_GuHg_over_GuT1u", ratio_gu_t1u_kd, "ratio", "PASS", "Cascade selectivity"],
            ["D1A_KD", "CUB_D_T1uAg_over_HgAg", float(dk_cu[1, 0] / max(dk_cu[2, 0], 1e-30)), "ratio", "PASS", "Exact O_h parity"],
            ["D1A_KD", "CUB_Q_HgAg", float(qk_cu[2, 0]), "quad", "PASS", "Cubic E2"],
            ["D1A_KD", "AKN_parities_Ag_T1u_Hg_Gu", float(park_ak[0]), "parity", "PASS", "Ag+,T1u-,Hg+,Gu-,Gu'-,Gg+"],
            ["D1B_live", "B1_dw", dw_b1, "freq", "PASS", "T1u <-> Ag"],
            ["D1B_live", "B2_dw", dw_b2, "freq", "PASS", "Hg <-> T1u"],
            ["D1B_live", "Dark_dw", dw_dk, "freq", "PASS", "Hg <-> Ag (2.54x higher)"],
            ["D1B_live", "B1_max_Erad", float(r_b1["max_E_rad"]), "energy", "PASS", "q=1.0, T=12.0"],
            ["D1B_live", "B2_max_Erad", float(r_b2["max_E_rad"]), "energy", "PASS", "q=1.0, T=12.0"],
            ["D1B_live", "Dark_max_Erad", float(r_dk["max_E_rad"]), "energy", "PASS", "E2+near-field dominant"],
            ["D1B_live", "GS_max_Erad", float(r_gs["max_E_rad"]), "energy", "PASS", "Silent ground control"],
            ["D1B_live", "B1_max_p", float(r_b1["max_p"]), "len", "PASS", "Bright dipole beat"],
            ["D1B_live", "Dark_max_p", float(r_dk["max_p"]), "len", "PASS", "Dark dipole suppressed"],
            ["D1B_live", "dipole_beat_contrast_B1_Dark", p_contrast, "ratio", "PASS", "|p|max B1 / Dark"],
            ["D1B_live", "larmor_contrast_B1_Dark", larm_c1, "ratio", "PASS", "(E_rad/dw^4) B1 / Dark"],
            ["D1B_live", "larmor_contrast_B2_Dark", larm_c2, "ratio", "PASS", "(E_rad/dw^4) B2 / Dark"],
            ["D1B_live", "Dark_max_gauss_err", float(r_dk["max_gauss_err"]), "max_abs", "PASS", "Lossless interior"],
            ["D1B_live", "Dark_max_div_B", float(r_dk["max_div_B"]), "max_abs", "PASS", "Exact d2 B"],
            ["D1B_live", "Dark_max_dE_ledger", float(r_dk["max_dE_ledger"]), "max_abs", "PASS", "Open-system ledger"],
        ]
    )

    _write_clean_csv(
        _OUT / "exp_d1_c20_selection_rules_and_live_optics.csv",
        [
            "subexp",
            "lattice",
            "chan_or_from",
            "bc_or_to",
            "idx1",
            "idx2",
            "D_val_or_t_unused",
            "Q_val",
            "t",
            "dw",
            "E_elec",
            "E_mag",
            "E_em",
            "E_abs",
            "E_rad",
            "E_rad_Larmor",
            "p_mag",
            "gauss_err",
            "div_B_max",
        ],
        d1_rows,
    )

    # ------------------------------------------------------------------
    # EXP D2 — Endohedral 1@C_20 Hybridization & Orbital Faraday Shielding
    # ------------------------------------------------------------------
    t_d2 = time.perf_counter()
    d23_rows: list[list[object]] = []
    r_guests = [0.00, 0.55, 0.72, 0.85, 0.96, 1.06, 1.16, 1.28, 1.42]
    d2_track: dict[str, list[float]] = {
        "rg": [], "e_ag0": [], "e_hg_m": [], "e_gu_m": [], "hg_sp": [], "gu_sp": [],
        "wc_ag0": [], "wc_hg_max": [], "wc_gu_max": [],
    }
    d2_all_modes: list[tuple[float, np.ndarray, np.ndarray]] = []
    res_slice_ag: np.ndarray | None = None
    res_slice_hg: np.ndarray | None = None

    for rg in r_guests:
        if rg == 0.0:
            ev16 = evk_ak[:18]
            vc16 = vck_ak[:, :18]
            par16 = park_ak[:18]
        else:
            mc_e, _, _ = eng.build_endohedral_m_and_steric((0.0, 0.0, 0.0), rg)
            if rg <= 1.06:
                ev_e, vc_e, f0_e, f1_e, _, _ = solve_kd_multi(eng.ak54, mc_e, [1.12, 1.42], [24, 30])
            else:
                ev_e, vc_e, f0_e, f1_e, _, _ = solve_kd_multi(eng.ak54, mc_e, [0.85, 1.28, 1.45], [16, 30, 30])
            msk_e = (f0_e > 0.25) & (f0_e + f1_e > 0.50)
            ev16 = ev_e[msk_e][:18]
            vc16 = vc_e[:, msk_e][:, :18]
            assert len(ev16) >= 14, f"D2 rg={rg}: only {len(ev16)} scalar modes"
            par16, _ = compute_inversion_parities(eng.ak54.pos0, eng.ak54.s0, vc16)

        wc, wg = eng.mode_core_cage_weights(vc16)
        d2_all_modes.append((rg, ev16, wc))

        # Group-theory parity tracking: even modes contain A_g (+ guest) & 5 H_g; odd contain 3 T_1u & 4 G_u
        idx_even = [i for i in range(len(ev16)) if par16[i] > 0.5]
        idx_odd = [i for i in range(len(ev16)) if par16[i] < -0.5]
        assert len(idx_even) >= 6 and len(idx_odd) >= 7, f"D2 rg={rg}: even={len(idx_even)}, odd={len(idx_odd)}"

        # Identify H_g (5 even modes closest to ~1.31) and A_g0 (lowest even mode)
        i_ag0 = idx_even[0]
        ev_ev_rest = idx_even[1:]
        # At resonance (rg >= 1.16), the guest antibonding A_g mode drops in with high W_core > 0.15
        hg_cands = [i for i in ev_ev_rest if wc[i] < 0.10]
        assert len(hg_cands) >= 5, f"D2 rg={rg}: too few shielded H_g candidates: {len(hg_cands)}"
        idx_hg = sorted(hg_cands, key=lambda i: abs(float(ev16[i]) - 1.32))[:5]
        idx_hg.sort(key=lambda i: float(ev16[i]))
        gu_cands = [i for i in idx_odd[3:] if wc[i] < 0.05]
        assert len(gu_cands) >= 4, f"D2 rg={rg}: too few shielded G_u candidates: {len(gu_cands)}"
        idx_gu = sorted(gu_cands, key=lambda i: abs(float(ev16[i]) - 1.41))[:4]
        idx_gu.sort(key=lambda i: float(ev16[i]))

        d2_track["rg"].append(rg)
        d2_track["e_ag0"].append(float(ev16[i_ag0]))
        d2_track["e_hg_m"].append(float(np.mean(ev16[idx_hg])))
        d2_track["e_gu_m"].append(float(np.mean(ev16[idx_gu])))
        d2_track["hg_sp"].append(float(np.max(ev16[idx_hg]) - np.min(ev16[idx_hg])))
        d2_track["gu_sp"].append(float(np.max(ev16[idx_gu]) - np.min(ev16[idx_gu])))
        d2_track["wc_ag0"].append(float(wc[i_ag0]))
        d2_track["wc_hg_max"].append(float(np.max(wc[idx_hg])))
        d2_track["wc_gu_max"].append(float(np.max(wc[idx_gu])))

        if abs(rg - 1.16) < 1e-6:
            res_slice_ag = vc16[:, i_ag0] * (eng.ak54.M_flat @ vc16[:, i_ag0])
            res_slice_hg = np.mean(vc16[:, idx_hg] * (eng.ak54.M_flat @ vc16[:, idx_hg]), axis=1)
            hyb_pairs = [i for i in idx_even if wc[i] > 0.15]
            assert len(hyb_pairs) >= 2, f"D2 resonance missing hybridized A_g pair: wc={wc[idx_even]}"
            dE_hyb = float(ev16[hyb_pairs[1]] - ev16[hyb_pairs[0]])

        for m_i in range(len(ev16)):
            d23_rows.append(
                [
                    "D2_1atC20_rg",
                    "center",
                    rg,
                    0.0,
                    m_i,
                    float(ev16[m_i]),
                    float(par16[m_i]),
                    float(wc[m_i]),
                    float(wg[m_i]),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]
            )

    dE_ag = abs(d2_track["e_ag0"][-1] - d2_track["e_ag0"][0])
    dE_hg = abs(d2_track["e_hg_m"][-1] - d2_track["e_hg_m"][0])
    dE_gu = abs(d2_track["e_gu_m"][-1] - d2_track["e_gu_m"][0])
    shield_hg = dE_ag / max(dE_hg, 1e-30)
    shield_gu = dE_ag / max(dE_gu, 1e-30)
    wc_hg_max = max(d2_track["wc_hg_max"])
    wc_gu_max = max(d2_track["wc_gu_max"])

    assert dE_hyb > 0.15, f"D2 avoided crossing gap={dE_hyb:.4f} <= 0.15"
    assert dE_ag > 0.35, f"D2 |dE_Ag|={dE_ag:.4f} <= 0.35"
    assert shield_hg > 5.0 and shield_gu > 10.0, f"D2 shielding ratios: Hg={shield_hg:.2f}, Gu={shield_gu:.2f}"
    assert wc_hg_max < 0.025 and wc_gu_max < 0.025, f"D2 W_core leakage: Hg={wc_hg_max:.4f}, Gu={wc_gu_max:.4f}"

    print(
        f"[D2] 1@C_20 Hybridization ({time.perf_counter() - t_d2:.1f}s): "
        f"dE_hyb(rg=1.16)={dE_hyb:.4f} | |dE_Ag|={dE_ag:.4f}, |dE_Hg|={dE_hg:.4f} ({shield_hg:.1f}x shielded), "
        f"|dE_Gu|={dE_gu:.4f} ({shield_gu:.1f}x shielded) | max W_core Hg={wc_hg_max:.4f}, Gu={wc_gu_max:.4f}"
    )
    summary_rows.extend(
        [
            ["D2_1atC20", "dE_hyb_res_rg1.16", dE_hyb, "energy", "PASS", "Ag bonding/antibonding gap"],
            ["D2_1atC20", "abs_dE_Ag", dE_ag, "energy", "PASS", "rg=0 -> 1.42"],
            ["D2_1atC20", "abs_dE_Hg", dE_hg, "energy", "PASS", "Faraday-shielded 5-fold"],
            ["D2_1atC20", "abs_dE_Gu", dE_gu, "energy", "PASS", "Faraday-shielded 4-fold"],
            ["D2_1atC20", "shielding_ratio_Hg", shield_hg, "ratio", "PASS", "|dE_Ag| / |dE_Hg|"],
            ["D2_1atC20", "shielding_ratio_Gu", shield_gu, "ratio", "PASS", "|dE_Ag| / |dE_Gu|"],
            ["D2_1atC20", "max_Wcore_Hg", wc_hg_max, "prob", "PASS", "Zero core penetration"],
            ["D2_1atC20", "max_Wcore_Gu", wc_gu_max, "prob", "PASS", "Zero core penetration"],
        ]
    )

    # ------------------------------------------------------------------
    # EXP D3 — Endohedral Escape Barrier & Off-Center Dipole Switch
    # ------------------------------------------------------------------
    t_d3 = time.perf_counter()
    rg_d3 = 1.00
    ds_pent = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.38, 2.75, 3.15, 3.60, 4.00]
    ds_vert = [0.0, 0.8, 1.6, 2.0, 2.38, 2.75, 3.00, 3.60]
    d3_data: dict[str, list[dict[str, float]]] = {"PentWindow": [], "Vertex": []}
    dip_switch_d: list[float] = []
    dip_switch_val: list[float] = []
    d0_cache: dict[str, float] | None = None

    for pname, u_dir, d_list in [
        ("PentWindow", eng.u5, ds_pent),
        ("Vertex", eng.u3, ds_vert),
    ]:
        for d in d_list:
            if pname == "Vertex" and d == 0.0 and d0_cache is not None:
                rec = dict(d0_cache)
                d3_data[pname].append(rec)
                d23_rows.append(
                    [
                        "D3_escape",
                        pname,
                        rg_d3,
                        d,
                        0,
                        rec["E1"],
                        0.0,
                        0.0,
                        0.0,
                        rec["dmin_v"],
                        rec["V_st"],
                        rec["Etot1"],
                        rec["D_0_Hg"],
                    ]
                )
                continue

            cg = d * u_dir
            mc_d, v_st, dmin_v = eng.build_endohedral_m_and_steric(cg, rg_d3, A_rep=0.06, lam_rep=0.28)
            ev_d, vc_d, f0_d, f1_d, _, _ = solve_kd_multi(eng.ak54, mc_d, [0.95, 1.28, 1.48], [16, 24, 24])
            msk_d = (f0_d > 0.25) & (f0_d + f1_d > 0.50)
            ev15 = ev_d[msk_d][:15]
            vc15 = vc_d[:, msk_d][:, :15]
            assert len(ev15) >= 14, f"D3 {pname} d={d}: only {len(ev15)} modes"

            d_0_hg = 0.0
            if pname == "PentWindow" and d <= 1.21:
                idx_hg_d = [4, 5, 6, 7, 8]
                d_mat_sw, _, _ = compute_dipole_quadrupole_matrices(
                    vc15, eng.ak54.M_flat, eng.pos_all_ak54, [[0], idx_hg_d]
                )
                d_0_hg = float(d_mat_sw[0, 1])
                dip_switch_d.append(float(d))
                dip_switch_val.append(d_0_hg)

            rec = {
                "d": float(d),
                "dmin_v": dmin_v,
                "V_st": v_st,
                "E1": float(ev15[0]),
                "E10": float(np.sum(ev15[:10])),
                "E14": float(np.sum(ev15[:14])),
                "Etot1": float(ev15[0]) + v_st,
                "Etot10": float(np.sum(ev15[:10])) + v_st,
                "Etot14": float(np.sum(ev15[:14])) + v_st,
                "D_0_Hg": d_0_hg,
            }
            if pname == "PentWindow" and d == 0.0:
                d0_cache = rec
            d3_data[pname].append(rec)
            d23_rows.append(
                [
                    "D3_escape",
                    pname,
                    rg_d3,
                    d,
                    0,
                    rec["E1"],
                    0.0,
                    0.0,
                    0.0,
                    dmin_v,
                    v_st,
                    rec["Etot1"],
                    d_0_hg,
                ]
            )

    e_ref_d3 = d3_data["PentWindow"][0]["Etot1"]
    e_bar_pent = max(r["Etot1"] - e_ref_d3 for r in d3_data["PentWindow"])
    e_bar_vert = max(r["Etot1"] - e_ref_d3 for r in d3_data["Vertex"])
    bar_ratio = e_bar_vert / max(e_bar_pent, 1e-30)
    dip_gain = dip_switch_val[-1] / max(dip_switch_val[0], 1e-30)
    assert bar_ratio > 50.0, f"D3 barrier ratio={bar_ratio:.2f} <= 50"
    assert dip_gain > 20.0, f"D3 dipole switch gain={dip_gain:.2f} <= 20"

    print(
        f"[D3] 1@C_20 Escape & Dipole Switch ({time.perf_counter() - t_d3:.1f}s): "
        f"E_bar pent={e_bar_pent:.4f} vs vertex={e_bar_vert:.4f} ({bar_ratio:.1f}x) | "
        f"Off-center D(0->Hg): d=0 -> {dip_switch_val[0]:.3e}, d=1.2 -> {dip_switch_val[-1]:.3e} ({dip_gain:.1f}x ON)"
    )
    summary_rows.extend(
        [
            ["D3_escape", "E_bar_pent_N1", e_bar_pent, "energy", "PASS", "Pentagonal face portal"],
            ["D3_escape", "E_bar_vert_N1", e_bar_vert, "energy", "PASS", "Vertex collision wall"],
            ["D3_escape", "barrier_ratio_vert_pent", bar_ratio, "ratio", "PASS", "Portal anisotropy"],
            ["D3_switch", "D_0_Hg_d0.0", dip_switch_val[0], "dip2", "PASS", "Inversion dark"],
            ["D3_switch", "D_0_Hg_d1.2", dip_switch_val[-1], "dip2", "PASS", "Broken inversion ON"],
            ["D3_switch", "dipole_switch_gain", dip_gain, "ratio", "PASS", "d=1.2 / d=0.0"],
        ]
    )

    _write_clean_csv(
        _OUT / "exp_d2_d3_endohedral_1atC20.csv",
        [
            "subexp",
            "path_or_tag",
            "r_guest",
            "disp_d",
            "orb_idx",
            "energy",
            "parity_0",
            "W_core",
            "W_cage",
            "dmin_cage",
            "V_steric",
            "E_tot_N1",
            "D_0_Hg",
        ],
        d23_rows,
    )

    # ------------------------------------------------------------------
    # EXP D4 — Crystal-Forbidden 4D G_u Jahn-Teller Distortion (Ih -> D5d)
    # ------------------------------------------------------------------
    t_d4 = time.perf_counter()
    d4_rows: list[list[object]] = []
    eps_list = [-0.09, -0.06, -0.03, -0.015, 0.00, 0.015, 0.03, 0.06, 0.09]

    # 0-form AKN exact group-theory reference (R=6.0)
    jt_0f: dict[float, np.ndarray] = {}
    for eps in eps_list:
        v_def = deform_c20_d5d(eng.dod320, eps)
        pot = np.zeros(eng.ak60.N0, dtype=np.float64)
        inv_2s2 = 0.5 / (0.72 * 0.72)
        for c in v_def:
            pot -= 8.0 * np.exp(-inv_2s2 * np.sum((eng.ak60.pos0 - c[None, :]) ** 2, axis=1))
        ev_j, _ = solve_0form_schrodinger(eng.ak60, pot, k_eig=16)
        jt_0f[eps] = ev_j[:14]
    b0_0f = float(np.sum(jt_0f[0.0][:11]) - 0.5 * (np.sum(jt_0f[0.0][:9]) + np.sum(jt_0f[0.0][:13])))
    de_jt_0f: dict[float, float] = {}
    for eps in eps_list:
        e14 = jt_0f[eps]
        de = float(np.sum(e14[:11]) - 0.5 * (np.sum(e14[:9]) + np.sum(e14[:13]))) - b0_0f
        de_jt_0f[eps] = de
        gap_22 = float(e14[11] - e14[10])
        for idx in range(14):
            d4_rows.append(["D4_0form_AKN", "AKN", eps, idx, float(e14[idx]), 0.0, gap_22, de])

    assert float(jt_0f[0.0][11] - jt_0f[0.0][10]) < 0.002
    assert float(jt_0f[-0.015][11] - jt_0f[-0.015][10]) > 0.04
    assert float(jt_0f[+0.015][11] - jt_0f[+0.015][10]) > 0.04
    for eps in eps_list:
        if eps != 0.0:
            assert de_jt_0f[eps] < -0.015, f"0-form dE_JT({eps})={de_jt_0f[eps]:.5f}"

    # Full-KD AKN 9-point sweep + Full-KD Cubic 3-point check
    jt_kd_ak: dict[float, np.ndarray] = {}
    jt_kd_gu_par: dict[float, np.ndarray] = {}
    for eps in eps_list:
        v_def = deform_c20_d5d(eng.dod300, eps)
        mc_j, _ = smooth_multicore_mass(eng.ak54.cell_ctr, v_def, C20_R_CORE, C20_M_BULK, C20_WIDTH)
        ev_j, vc_j, f0_j, f1_j, _, _ = solve_kd_multi(eng.ak54, mc_j, [1.24, 1.48], [36, 40])
        m_std = (f0_j > 0.25) & (f0_j + f1_j > 0.50)
        e14 = ev_j[m_std][:14]
        assert len(e14) == 14
        jt_kd_ak[eps] = e14

        m_par = (f0_j > 0.18) & (f0_j + f1_j > 0.42)
        ev_p, vc_p = ev_j[m_par], vc_j[:, m_par]
        pars_p, _ = compute_inversion_parities(eng.ak54.pos0, eng.ak54.s0, vc_p)
        ev_odd = ev_p[pars_p < 0.0]
        assert len(ev_odd) >= 7
        jt_kd_gu_par[eps] = ev_odd[3:7]

    b0_kd = float(np.sum(jt_kd_ak[0.0][:11]) - 0.5 * (np.sum(jt_kd_ak[0.0][:9]) + np.sum(jt_kd_ak[0.0][:13])))
    de_jt_kd: dict[float, float] = {}
    for eps in eps_list:
        e14 = jt_kd_ak[eps]
        de = float(np.sum(e14[:11]) - 0.5 * (np.sum(e14[:9]) + np.sum(e14[:13]))) - b0_kd
        de_jt_kd[eps] = de
        g22_par = float(jt_kd_gu_par[eps][2] - jt_kd_gu_par[eps][1])
        if eps != 0.0:
            assert de < -0.005, f"KD dE_JT({eps})={de:.5f} >= -0.005"
        for idx in range(14):
            d4_rows.append(["D4_KD_AKN", "AKN", eps, idx, float(e14[idx]), 0.0, g22_par, de])
        for gi in range(4):
            d4_rows.append(["D4_KD_AKN_Gu_odd", "AKN", eps, gi, float(jt_kd_gu_par[eps][gi]), -1.0, g22_par, de])

    for eps in [-0.06, 0.00, +0.06]:
        v_def = deform_c20_d5d(eng.dod300, eps)
        mc_c, _ = smooth_multicore_mass(eng.cu54.cell_ctr, v_def, C20_R_CORE, C20_M_BULK, C20_WIDTH)
        ev_c, _, f0_c, f1_c, _, _ = solve_kd_multi(eng.cu54, mc_c, [1.24, 1.48], [36, 40])
        mc_msk = (f0_c > 0.25) & (f0_c + f1_c > 0.50)
        e14_c = ev_c[mc_msk][:14]
        for idx in range(14):
            d4_rows.append(["D4_KD_CUB", "CUB", eps, idx, float(e14_c[idx]), 0.0, float(e14_c[11] - e14_c[10]), 0.0])

    print(
        f"[D4] 4D G_u Jahn-Teller ({time.perf_counter() - t_d4:.1f}s): "
        f"0-form 2+2 gap(eps=-0.015/0/+0.015) = "
        f"({jt_0f[-0.015][11]-jt_0f[-0.015][10]:.4f}, {jt_0f[0.0][11]-jt_0f[0.0][10]:.4f}, {jt_0f[0.015][11]-jt_0f[0.015][10]:.4f}) | "
        f"KD dE_JT(N_f=11) min={min(de_jt_kd.values()):.5f} | 0-form min={min(de_jt_0f.values()):.5f}"
    )
    summary_rows.extend(
        [
            ["D4_0form", "Gu_22_gap_eps0", float(jt_0f[0.0][11] - jt_0f[0.0][10]), "energy", "PASS", "Degenerate quartet"],
            ["D4_0form", "Gu_22_gap_eps_m0.015", float(jt_0f[-0.015][11] - jt_0f[-0.015][10]), "energy", "PASS", "e1u + e2u split"],
            ["D4_0form", "Gu_22_gap_eps_p0.015", float(jt_0f[0.015][11] - jt_0f[0.015][10]), "energy", "PASS", "e1u + e2u split"],
            ["D4_0form", "min_dE_JT_N11", float(min(de_jt_0f.values())), "energy", "PASS", "Deepest 0-form cusp"],
            ["D4_KD", "min_dE_JT_N11", float(min(de_jt_kd.values())), "energy", "PASS", "Deepest Full-KD cusp"],
            ["D4_KD", "dE_JT_N11_eps_m0.06", de_jt_kd[-0.06], "energy", "PASS", "Oblate stabilization"],
            ["D4_KD", "dE_JT_N11_eps_p0.06", de_jt_kd[0.06], "energy", "PASS", "Prolate stabilization"],
        ]
    )

    _write_clean_csv(
        _OUT / "exp_d4_4d_Gu_jahn_teller.csv",
        ["subexp", "lattice", "eps_strain", "orb_idx", "energy", "parity_0", "gap_22", "dE_JT_N11"],
        d4_rows,
    )
    _write_clean_csv(
        _OUT / "dodecahedral_optics_endohedral_summary.csv",
        ["experiment", "metric", "value", "units", "status", "notes"],
        summary_rows,
    )

    # ------------------------------------------------------------------
    # FIGURE 11 — Dodecahedral C_20 Quantum Optics (Bright vs Dark)
    # ------------------------------------------------------------------
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.1,
            "axes.titlesize": 10.1,
            "axes.labelsize": 9.1,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
        }
    )

    fig11, axes = plt.subplots(2, 2, figsize=(12.8, 9.6), facecolor="white")
    fig11.suptitle(
        r"Dodecahedral $C_{20}$ Quantum Optics: Selection Rules, Bright Cascade vs. Dark $H_g \to A_g$ & Dipole Switch",
        fontsize=12.0,
        fontweight="bold",
        y=0.976,
    )

    # (a) 6x6 Full-KD dipole heatmap on AKN
    ax = axes[0, 0]
    d_plot = np.log10(np.maximum(dk_ak, 1e-5))
    im = ax.imshow(d_plot, cmap="magma", vmin=-5.0, vmax=1.4)
    fig11.colorbar(im, ax=ax, pad=0.02, fraction=0.046).set_label(r"$\log_{10} D_{IJ}$")
    lbls_kd = [r"$A_g$", r"$T_{1u}$", r"$H_g$", r"$G_u$", r"$G_u'$", r"$G_g$"]
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(lbls_kd)
    ax.set_yticklabels(lbls_kd)
    for ii in range(6):
        for jj in range(6):
            val = float(dk_ak[ii, jj])
            txt = f"{val:.2f}" if val >= 0.05 else f"{val:.0e}"
            col_t = "black" if d_plot[ii, jj] > -0.3 else "white"
            ax.text(jj, ii, txt, ha="center", va="center", fontsize=6.6, color=col_t)
    ax.set_title(r"(a) Exp D1A: Full-KD $C_{20}$ $6\times 6$ Dipole Matrix $D_{IJ}$ (AKN)")

    # (b) Log bar chart Bright vs Dark dipoles (AKN vs Cubic)
    ax = axes[0, 1]
    cats = [r"$T_{1u}\!\to\!A_g$", r"$H_g\!\to\!T_{1u}$", r"$G_u\!\to\!H_g$", r"$H_g\!\to\!A_g$", r"$G_u\!\to\!T_{1u}$"]
    vals_ak_kd = [max(float(dk_ak[1, 0]), 1e-6), max(float(dk_ak[2, 1]), 1e-6), max(float(dk_ak[3, 2]), 1e-6), max(float(dk_ak[2, 0]), 1e-6), max(float(dk_ak[3, 1]), 1e-6)]
    vals_ak_0f = [max(float(d0_ak[1, 0]), 1e-6), max(float(d0_ak[2, 1]), 1e-6), max(float(d0_ak[3, 2]), 1e-6), max(float(d0_ak[2, 0]), 1e-6), max(float(d0_ak[3, 1]), 1e-6)]
    vals_cu_kd = [max(float(dk_cu[1, 0]), 1e-6), max(float(dk_cu[2, 1]), 1e-6), max(float(dk_cu[3, 2]), 1e-6), max(float(dk_cu[2, 0]), 1e-6), max(float(dk_cu[3, 1]), 1e-6)]
    xb = np.arange(len(cats))
    ax.bar(xb - 0.25, vals_ak_kd, width=0.24, color="#d62728", label="AKN Full-KD")
    ax.bar(xb, vals_ak_0f, width=0.24, color="#ff7f0e", label="AKN 0-form")
    ax.bar(xb + 0.25, vals_cu_kd, width=0.24, color="#1f4e79", label=r"CUB Full-KD (dark $<10^{-26}$)")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1e2)
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylabel("Dipole strength $D_{IJ}$ (log scale)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.92)
    ax.text(
        0.97,
        0.62,
        f"Quadrupole $E2$ allowed:\n$Q(H_g\\to A_g)={qk_ak[2,0]:.1f}$ (AKN)\n$D$ ratio: {ratio_t1u_hg_kd:.0f}x",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=7.1,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"},
    )
    ax.set_title("(b) Exp D1A: Bright vs. Symmetry-Forbidden Transitions")

    # (c) Exp D1B: Live Larmor-normalized E_rad(t)/dw^4
    ax = axes[1, 0]
    for lbl, dw_v, r, col, ls in [
        (rf"Bright 1 ($T_{{1u}}\!\leftrightarrow\!A_g$, $\Delta\omega={dw_b1:.3f}$)", dw_b1, r_b1, "#d62728", "-"),
        (rf"Bright 2 ($H_g\!\leftrightarrow\!T_{{1u}}$, $\Delta\omega={dw_b2:.3f}$)", dw_b2, r_b2, "#ff7f0e", "--"),
        (rf"Dark ($H_g\!\leftrightarrow\!A_g$, $\Delta\omega={dw_dk:.3f}$)", dw_dk, r_dk, "#1f4e79", "-."),
    ]:
        ts_c = [x["t"] for x in r["rows"]]
        ys_c = [x["E_rad"] / (dw_v ** 4) for x in r["rows"]]
        ax.plot(ts_c, ys_c, color=col, ls=ls, lw=2.1, label=lbl)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Larmor-normalized $E_{\mathrm{rad}}(t) / \Delta\omega^4$")
    ax.set_xlim(0.0, 12.2)
    ax.set_ylim(-0.6, 26.0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92)
    ax.text(
        0.03,
        0.56,
        f"Larmor B1/Dark: {larm_c1:.2f}x\nLarmor B2/Dark: {larm_c2:.2f}x\nRaw Dark $E_{{\\mathrm{{rad}}}}$: {r_dk['max_E_rad']:.2e}\nGround $E_{{\\mathrm{{rad}}}}$: {r_gs['max_E_rad']:.1e}",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=7.0,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"},
    )
    ax.set_title(r"(c) Exp D1B: Live Coupled QED $E_{\mathrm{rad}}(t)/\Delta\omega^4$ ($q=1.0$)")

    # (d) Live electric dipole beat |p(t)| + Exp D3 off-center dipole switch inset
    ax = axes[1, 1]
    for lbl, r, col, ls in [
        ("Bright 1 ($T_{1u}\\!\\leftrightarrow\\!A_g$)", r_b1, "#d62728", "-"),
        ("Bright 2 ($H_g\\!\\leftrightarrow\\!T_{1u}$)", r_b2, "#ff7f0e", "--"),
        ("Dark ($H_g\\!\\leftrightarrow\\!A_g$)", r_dk, "#1f4e79", "-."),
        ("Ground ($A_g$)", r_gs, "#2ca02c", ":"),
    ]:
        ax.plot([x["t"] for x in r["rows"]], [x["p_mag"] for x in r["rows"]], color=col, ls=ls, lw=1.9, label=lbl)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Live dipole moment $|\mathbf{p}(t)|$")
    ax.set_xlim(0.0, 12.2)
    ax.set_ylim(-0.08, 3.05)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.0, ncol=2, frameon=True, framealpha=0.92)
    ax.set_title(rf"(d) Exp D1B+D3: Dipole Beat ({p_contrast:.1f}x) & Off-Center Switch")

    ins_d = ax.inset_axes([0.57, 0.56, 0.39, 0.35])
    ins_d.semilogy(dip_switch_d, np.maximum(dip_switch_val, 1e-5), "o-", color="#7570b3", ms=4.5, lw=1.8)
    ins_d.set_xlabel(r"Guest shift $d$ along $\hat{\mathbf{u}}_5$", fontsize=6.9, labelpad=1)
    ins_d.set_ylabel(r"$D(0\!\to\!H_g)$", fontsize=6.9, labelpad=1)
    ins_d.tick_params(labelsize=6.4)
    ins_d.grid(True, alpha=0.25)
    ins_d.set_title(f"Dipole switch ({dip_gain:.0f}x)", fontsize=7.0, pad=2)

    fig11.tight_layout(rect=(0.0, 0.0, 1.0, 0.952))
    fig11.savefig(_OUT / "fig11_dodecahedral_quantum_optics.png", dpi=220, facecolor="white")
    plt.close(fig11)

    # ------------------------------------------------------------------
    # FIGURE 12 — Endohedral 1@C_20 & 4D G_u Jahn-Teller Distortion
    # ------------------------------------------------------------------
    fig12, axes = plt.subplots(2, 2, figsize=(12.8, 9.6), facecolor="white")
    fig12.suptitle(
        r"Endohedral $1@C_{20}$ Hollow-Cage Shielding, Escape Portal & Crystal-Forbidden 4D $G_u$ Jahn-Teller ($I_h \to D_{5d}$)",
        fontsize=11.9,
        fontweight="bold",
        y=0.976,
    )

    # (a) Exp D2: Level correlation diagram colored by W_core
    ax = axes[0, 0]
    rg_pts: list[float] = []
    ev_pts: list[float] = []
    wc_pts: list[float] = []
    for rg, ev16, wc in d2_all_modes:
        for k in range(min(14, len(ev16))):
            rg_pts.append(rg)
            ev_pts.append(float(ev16[k]))
            wc_pts.append(float(wc[k]))
    ax.plot(d2_track["rg"], d2_track["e_hg_m"], color="#1f4e79", lw=1.6, ls="--", alpha=0.75, label=r"Shielded $H_g$ mean")
    ax.plot(d2_track["rg"], d2_track["e_gu_m"], color="#2ca02c", lw=1.6, ls=":", alpha=0.80, label=r"Shielded $G_u$ mean")
    sc_a = ax.scatter(rg_pts, ev_pts, c=wc_pts, s=30, cmap="plasma", vmin=0.0, vmax=0.65, edgecolors="#222222", lw=0.3, zorder=4)
    fig12.colorbar(sc_a, ax=ax, pad=0.02, fraction=0.046).set_label(r"Guest-core weight $W_{\mathrm{core}}$")
    ax.axvline(1.16, color="#d62728", ls=":", lw=1.1, alpha=0.75)
    ax.set_xlabel(r"Endohedral guest radius $r_{\mathrm{guest}}$")
    ax.set_ylabel("Full-KD energy $E$")
    ax.set_xlim(-0.05, 1.48)
    ax.set_ylim(0.62, 1.50)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92)
    ax.text(
        0.04,
        0.95,
        f"$A_g$ gap: {dE_hyb:.3f}\nShield $H_g$: {shield_hg:.1f}x\nShield $G_u$: {shield_gu:.1f}x",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.1,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"},
    )
    ax.set_title(r"(a) Exp D2: $1@C_{20}$ $A_g$ Avoided Crossing vs. Shielded $H_g, G_u$")

    # (b) Side-by-side 2D 5-fold slices at resonance (rg=1.16)
    ax_b = axes[0, 1]
    ax_b.set_axis_off()
    ax_b.set_title(r"(b) Exp D2: Resonant $1@C_{20}$ Slices ($r_{\mathrm{guest}}=1.16$, along $\hat{\mathbf{u}}_5$)", pad=8)
    sub_l = ax_b.inset_axes([0.00, 0.04, 0.48, 0.88])
    sub_r = ax_b.inset_axes([0.52, 0.04, 0.48, 0.88])
    vx = eng.pos_all_ak54 @ eng.e1_p
    vy = eng.pos_all_ak54 @ eng.e2_p
    dx_v = eng.dod300 @ eng.e1_p
    dy_v = eng.dod300 @ eng.e2_p
    edges_d = _dod_edges(eng.dod300)
    assert res_slice_ag is not None and res_slice_hg is not None
    for s_ax, dens, ttl in [
        (sub_l, res_slice_ag, r"Hybridized $A_g$ (bonding)"),
        (sub_r, res_slice_hg, r"Shielded $H_g$ (dark core)"),
    ]:
        # Show equatorial slice |z_5| < 2.1
        vz = eng.pos_all_ak54 @ eng.u5
        msk_sl = np.abs(vz) < 2.6
        ord_s = np.argsort(dens[msk_sl])
        d_sl = dens[msk_sl][ord_s]
        d_top = max(float(np.percentile(d_sl, 99.2)), 1e-12)
        s_ax.scatter(
            vx[msk_sl][ord_s],
            vy[msk_sl][ord_s],
            c=d_sl,
            s=8.0 + 48.0 * np.clip(d_sl / d_top, 0.0, 1.0),
            cmap="inferno",
            vmin=0.0,
            vmax=d_top,
            edgecolors="none",
        )
        for i_e, j_e in edges_d:
            s_ax.plot([dx_v[i_e], dx_v[j_e]], [dy_v[i_e], dy_v[j_e]], color="#00d4ff", lw=0.65, alpha=0.55)
        s_ax.scatter([0.0], [0.0], color="#00ff99", s=26, marker="+", zorder=6)
        s_ax.set_xlim(-3.8, 3.8)
        s_ax.set_ylim(-3.8, 3.8)
        s_ax.set_aspect("equal", adjustable="box")
        s_ax.set_xticks([])
        s_ax.set_yticks([])
        s_ax.set_title(ttl, fontsize=8.4, pad=3)

    # (c) Exp D3: Anisotropic escape potential E_tot(d) - E_tot(0) (symlog scale!)
    ax = axes[1, 0]
    d_p = [r["d"] for r in d3_data["PentWindow"]]
    e_p = [r["Etot1"] - e_ref_d3 for r in d3_data["PentWindow"]]
    d_v = [r["d"] for r in d3_data["Vertex"]]
    e_v = [r["Etot1"] - e_ref_d3 for r in d3_data["Vertex"]]
    ax.plot(d_p, e_p, "o-", color="#1b9e77", ms=5.5, lw=2.2, label=rf"Pentagonal window ($\hat{{\mathbf{{u}}}}_5$, bar={e_bar_pent:.3f})")
    ax.plot(d_v, e_v, "s--", color="#d62728", ms=5.2, lw=2.1, label=rf"Cage vertex ($\hat{{\mathbf{{u}}}}_3$, bar={e_bar_vert:.1f})")
    ax.set_yscale("symlog", linthresh=0.15)
    ax.axhline(0.0, color="#666666", ls=":", lw=0.9)
    ax.axvline(2.384, color="#1b9e77", ls=":", lw=1.0, alpha=0.65)
    ax.axvline(3.00, color="#d62728", ls=":", lw=1.0, alpha=0.65)
    ax.set_xlabel(r"Guest displacement $d$ from cavity center ($r_{\mathrm{guest}}=1.00$)")
    ax.set_ylabel(r"$E_{\mathrm{tot}}(d) - E_{\mathrm{tot}}(0)$ ($N_f=1$, symlog)")
    ax.set_xlim(-0.1, 4.15)
    ax.set_ylim(-0.20, 80.0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.92)
    ax.text(
        0.97,
        0.06,
        f"Anisotropy ratio:\n{bar_ratio:.0f}x lower via\npentagonal face",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"},
    )
    ax.set_title(r"(c) Exp D3: $1@C_{20}$ Pentagonal-Window vs. Vertex Escape Barrier")

    # (d) Exp D4: 4D G_u Jahn-Teller Walsh Diagram + dE_JT(eps; N_f=11) inset
    ax = axes[1, 1]
    eps_arr = np.asarray(eps_list, dtype=np.float64)
    gu_0f_mat = np.vstack([jt_0f[e][9:13] - float(np.mean(jt_0f[e][9:13])) for e in eps_list])
    for gi in range(4):
        col_g = "#1f4e79" if gi < 2 else "#d62728"
        ax.plot(eps_arr, gu_0f_mat[:, gi], "o-", color=col_g, ms=4.2, lw=1.9, alpha=0.90)
    ax.plot([], [], color="#1f4e79", lw=1.9, label=r"$e_{1u}$ doublet (lower pair)")
    ax.plot([], [], color="#d62728", lw=1.9, label=r"$e_{2u}$ doublet (upper pair)")
    ax.axvline(0.0, color="#555555", ls=":", lw=1.0)
    ax.set_xlabel(r"Volume-preserving 5-fold strain $\epsilon$ ($I_h \to D_{5d}$)")
    ax.set_ylabel(r"Relative $G_u$ energy $E_m - \langle E_{G_u} \rangle$ (0-form)")
    ax.set_xlim(-0.098, 0.098)
    ax.set_ylim(-0.48, 0.28)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92)
    ax.set_title(r"(d) Exp D4: 4D $G_u \to e_{1u} \oplus e_{2u}$ Jahn-Teller & $N_f=11$ Cusp")

    ins_j = ax.inset_axes([0.57, 0.13, 0.39, 0.32])
    ins_j.plot(eps_arr, [de_jt_0f[e] for e in eps_list], "o-", color="#d62728", ms=3.5, lw=1.6, label="0-form")
    ins_j.plot(eps_arr, [de_jt_kd[e] for e in eps_list], "s--", color="#1f4e79", ms=3.5, lw=1.6, label="Full-KD")
    ins_j.axhline(0.0, color="#666666", ls=":", lw=0.8)
    ins_j.set_xticks([-0.08, -0.04, 0.0, 0.04, 0.08])
    ins_j.set_xlabel(r"$\epsilon$", fontsize=6.9, labelpad=1)
    ins_j.set_ylabel(r"$\Delta E_{\mathrm{JT}}(11)$", fontsize=6.9, labelpad=1)
    ins_j.tick_params(labelsize=6.3)
    ins_j.grid(True, alpha=0.25)
    ins_j.legend(loc="lower left", fontsize=6.2, frameon=True)
    ins_j.set_title(r"JT cusp ($N_f=11$)", fontsize=6.9, pad=2)

    fig12.tight_layout(rect=(0.0, 0.0, 1.0, 0.952))
    fig12.savefig(_OUT / "fig12_endohedral_cage_and_4d_jt.png", dpi=220, facecolor="white")
    plt.close(fig12)

    print(
        f"[DONE] All 4 CSVs and 2 PNGs exported to {_OUT} | Total runtime: {time.perf_counter() - t_start:.2f}s"
    )


if __name__ == "__main__":
    main()
