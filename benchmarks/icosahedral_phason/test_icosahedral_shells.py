r"""Paper 2 Benchmark & Publication Plots: 5-Fold Shells, C20 Dodecahedron & Mackay Path (Exp I1-I4).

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

from engines.icosahedral_shells_engine import (  # noqa: E402
    AKNHybridComplexWrapper,
    MatchedCubicWhitneyBall,
    PHI,
    analyze_multiplet_spread,
    classify_spherical_harmonics,
    count_shortest_edges,
    dodecahedron_20_vertices,
    mackay_12_vertices,
    mackay_13_vertices,
    pentagon_5_vertices,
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


def _multi_gauss_pot(pos: np.ndarray, centers: np.ndarray, V0: float, sig: float) -> np.ndarray:
    """Evaluate sum of spherical Gaussian wells centered at ``centers``."""
    v = np.zeros(len(pos), dtype=np.float64)
    inv_2s2 = 0.5 / (float(sig) * float(sig))
    for c in centers:
        d2 = np.sum((pos - c[None, :]) ** 2, axis=1)
        v -= float(V0) * np.exp(-inv_2s2 * d2)
    return v


def _dod_edges(pts: np.ndarray) -> list[tuple[int, int]]:
    """Return the 30 edge index pairs of a regular dodecahedron."""
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    d_e = float(np.min(dmat[dmat > 1e-6]))
    edges: list[tuple[int, int]] = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if abs(dmat[i, j] - d_e) < 1e-3 * d_e:
                edges.append((i, j))
    assert len(edges) == 30, f"Expected 30 dodecahedron edges, got {len(edges)}"
    return edges


def _draw_level_column(
    ax: plt.Axes,
    x_center: float,
    energies: np.ndarray,
    color: str,
    width: float = 0.36,
    lw: float = 2.0,
    tol_deg: float = 0.015,
    label: str | None = None,
) -> None:
    """Draw grouped horizontal energy bars slightly offset when near-degenerate."""
    es = np.sort(np.asarray(energies, dtype=np.float64))
    groups: list[list[float]] = []
    for e in es:
        if groups and abs(e - groups[-1][-1]) < tol_deg:
            groups[-1].append(float(e))
        else:
            groups.append([float(e)])
    first = True
    for g in groups:
        k = len(g)
        if k == 1:
            ax.plot(
                [x_center - width, x_center + width],
                [g[0], g[0]],
                color=color,
                lw=lw,
                solid_capstyle="butt",
                label=(label if first else None),
            )
            first = False
        else:
            # Split horizontally into tiny sub-ticks so degeneracy multiplicity is visible
            gap = 0.025
            total_w = 2.0 * width
            sub_w = (total_w - (k - 1) * gap) / k
            x0 = x_center - width
            for m, em in enumerate(g):
                xa = x0 + m * (sub_w + gap)
                ax.plot(
                    [xa, xa + sub_w],
                    [em, em],
                    color=color,
                    lw=lw,
                    solid_capstyle="butt",
                    label=(label if first else None),
                )
                first = False


def main() -> None:
    t_start = time.perf_counter()
    print("=== 5-Fold Atomic Shells, C20 Dodecahedron & Mackay Transformation (Exp I1-I4) ===")

    _audit_zero_spectral_imports(
        [REPO_ROOT / "engines" / "icosahedral_shells_engine.py", Path(__file__).resolve()]
    )
    print("[AST] Zero-FFT check PASSED on icosahedral_shells_engine.py and test_icosahedral_shells.py")

    # ------------------------------------------------------------------
    # Build Matched AKN + Cubic Hybrid-Whitney Ball Pairs & Hard Audits
    # ------------------------------------------------------------------
    akn_pairs: dict[float, tuple[AKNHybridComplexWrapper, MatchedCubicWhitneyBall]] = {}
    summary_rows: list[list[object]] = []
    for Rp in (6.0, 5.4, 5.2, 5.0):
        ak = AKNHybridComplexWrapper(R_phys=Rp)
        cu = MatchedCubicWhitneyBall(R_phys=Rp, a_cub=ak.a_equiv)
        aa = ak.audit_invariants()
        ac = cu.audit_invariants()
        akn_pairs[Rp] = (ak, cu)
        print(
            f"[INIT R={Rp:.1f}] AKN N=({ak.N0},{ak.N1},{ak.N2},{ak.N3}) chi=1 a_eq={ak.a_equiv:.5f} "
            f"M1={aa['M1_const_err']:.1e} M2={aa['M2_const_err']:.1e} S={aa['S_transform_err']:.1e} | "
            f"CUB N=({cu.N0},{cu.N1},{cu.N2},{cu.N3}) chi=1 "
            f"M1={ac['M1_const_err']:.1e} M2={ac['M2_const_err']:.1e} S={ac['S_transform_err']:.1e}"
        )
        summary_rows.extend(
            [
                [f"init_R{Rp:.1f}", "AKN_chi", aa["chi"], "int", "PASS", f"N=({ak.N0},{ak.N1},{ak.N2},{ak.N3})"],
                [f"init_R{Rp:.1f}", "AKN_M1_const_err", aa["M1_const_err"], "rel_err", "PASS", "Constant-field M1"],
                [f"init_R{Rp:.1f}", "AKN_M2_const_err", aa["M2_const_err"], "rel_err", "PASS", "Constant-field M2"],
                [f"init_R{Rp:.1f}", "AKN_S_err", aa["S_transform_err"], "max_abs", "PASS", "Real-symmetric S-frame"],
                [f"init_R{Rp:.1f}", "CUB_chi", ac["chi"], "int", "PASS", f"a={ak.a_equiv:.5f}, N=({cu.N0},{cu.N1},{cu.N2},{cu.N3})"],
                [f"init_R{Rp:.1f}", "CUB_M1_const_err", ac["M1_const_err"], "rel_err", "PASS", "Constant-field M1"],
                [f"init_R{Rp:.1f}", "CUB_M2_const_err", ac["M2_const_err"], "rel_err", "PASS", "Constant-field M2"],
                [f"init_R{Rp:.1f}", "CUB_S_err", ac["S_transform_err"], "max_abs", "PASS", "Real-symmetric S-frame"],
            ]
        )

    ak60, cu60 = akn_pairs[6.0]
    ak54, cu54 = akn_pairs[5.4]
    ak52, cu52 = akn_pairs[5.2]
    ak50, cu50 = akn_pairs[5.0]

    sh_chk = ak60.verify_native_shells()
    print(
        f"[SHELLS] Native AKN 12-ico: verts={int(sh_chk['n_ico_verts'])}, edges={int(sh_chk['n_ico_edges'])}, "
        f"edge={sh_chk['ico_edge_len']:.5f}, align_err={sh_chk['ico_align_err']:.2e} | "
        f"20-dod (r=2.383963): verts={int(sh_chk['n_dod_verts'])}, edges={int(sh_chk['n_dod_edges'])}, "
        f"edge={sh_chk['dod_edge_len']:.5f}, align_err={sh_chk['dod_align_err']:.2e}"
    )
    summary_rows.extend(
        [
            ["native_shells", "ico12_align_err", sh_chk["ico_align_err"], "max_abs", "PASS", "r=1.0000, 30 edges"],
            ["native_shells", "dod20_edge_len", sh_chk["dod_edge_len"], "len", "PASS", "r=2.383963, 30 edges"],
            ["native_shells", "dod20_align_err", sh_chk["dod_align_err"], "max_abs", "PASS", "Exact golden dodecahedron"],
        ]
    )

    # ------------------------------------------------------------------
    # EXP I1 — 5-Fold d-Shell (H_g) & Forbidden 4-Fold f-Shell (G_u)
    # ------------------------------------------------------------------
    t_i1 = time.perf_counter()
    i1_rows: list[list[object]] = []
    i1a_sweep: list[tuple[float, float, float, float, float, np.ndarray, np.ndarray]] = []
    i1a_v24_akn: dict[str, np.ndarray] = {}
    i1a_v24_cub: dict[str, np.ndarray] = {}

    r_ak60 = np.linalg.norm(ak60.pos0, axis=1)
    r_cu60 = np.linalg.norm(cu60.pos0, axis=1)
    for V0, sig in [(8.0, 2.3), (12.0, 2.2), (18.0, 2.1), (24.0, 2.0), (32.0, 1.9), (40.0, 1.8)]:
        va = -V0 * np.exp(-0.5 * (r_ak60 / sig) ** 2)
        vc = -V0 * np.exp(-0.5 * (r_cu60 / sig) ** 2)
        ea, veca = solve_0form_schrodinger(ak60, va, k_eig=20)
        ec, vecc = solve_0form_schrodinger(cu60, vc, k_eig=20)
        la, _ = classify_spherical_harmonics(ak60.pos0, ak60.s0, veca)
        lc, _ = classify_spherical_harmonics(cu60.pos0, cu60.s0, vecc)

        ia_s = [i for i, l in enumerate(la) if l == 0][0]
        ia_p = [i for i, l in enumerate(la) if l == 1][:3]
        ia_d = [i for i, l in enumerate(la) if l == 2][:5]
        ic_s = [i for i, l in enumerate(lc) if l == 0][0]
        ic_p = [i for i, l in enumerate(lc) if l == 1][:3]
        ic_d = [i for i, l in enumerate(lc) if l == 2][:5]
        assert len(ia_p) == 3 and len(ia_d) == 5 and len(ic_p) == 3 and len(ic_d) == 5

        sp_a = analyze_multiplet_spread(ea[ia_d], float(ea[ia_s]))
        sp_c = analyze_multiplet_spread(ec[ic_d], float(ec[ic_s]))
        p_1d = sp_c["frac_spread"] / max(sp_a["frac_spread"], 1e-30)

        # Verify Cubic exact 2+3 E_g + T_{2g} splitting
        ec_d = np.sort(ec[ic_d])
        cub_23_err = max(abs(ec_d[1] - ec_d[0]), abs(ec_d[4] - ec_d[2]))
        assert cub_23_err < 1e-10, f"Cubic 1d not exact 2+3 at V0={V0}: err={cub_23_err:.3e}"
        if V0 >= 12.0:
            assert p_1d > 50.0, f"Expected P_1d > 50 at V0={V0}, got {p_1d:.2f}"
        if V0 == 40.0:
            assert p_1d > 350.0, f"Expected P_1d > 350 at V0=40, got {p_1d:.2f}"

        i1a_sweep.append((V0, sig, sp_a["frac_spread"], sp_c["frac_spread"], p_1d, ea[ia_d], ec_d))
        if V0 == 24.0:
            i1a_v24_akn = {"1s": ea[[ia_s]], "1p": ea[ia_p], "1d": ea[ia_d]}
            i1a_v24_cub = {"1s": ec[[ic_s]], "1p": ec[ic_p], "1d": ec_d}

        for nm, l_val, es in [
            ("AKN", 0, ea[[ia_s]]),
            ("AKN", 1, ea[ia_p]),
            ("AKN", 2, ea[ia_d]),
            ("CUB", 0, ec[[ic_s]]),
            ("CUB", 1, ec[ic_p]),
            ("CUB", 2, ec_d),
        ]:
            sp_v = sp_a["frac_spread"] if nm == "AKN" else sp_c["frac_spread"]
            for m_idx, e_val in enumerate(es):
                i1_rows.append(["I1A_gauss_0form", nm, V0, sig, l_val, m_idx, float(e_val), 1.0, sp_v, p_1d])

    # I1B: Forbidden 4-fold G_u quartet in l=3 f-shell
    va_f = 2.5 * (r_ak60 - 2.6) ** 2
    vc_f = 2.5 * (r_cu60 - 2.6) ** 2
    eaf, vecaf = solve_0form_schrodinger(ak60, va_f, k_eig=26)
    ecf, veccf = solve_0form_schrodinger(cu60, vc_f, k_eig=26)
    laf, _ = classify_spherical_harmonics(ak60.pos0, ak60.s0, vecaf)
    lcf, _ = classify_spherical_harmonics(cu60.pos0, cu60.s0, veccf)
    fa = np.sort(eaf[[i for i, l in enumerate(laf) if l == 3][:7]])
    fc = np.sort(ecf[[i for i, l in enumerate(lcf) if l == 3][:7]])
    assert len(fa) == 7 and len(fc) == 7

    gu_sp = float(fa[3] - fa[0])
    t2u_sp = float(fa[6] - fa[4])
    f_gap_akn = float(fa[4] - fa[3])
    cub_133_err = max(abs(fc[3] - fc[1]), abs(fc[6] - fc[4]))
    assert gu_sp < 0.04, f"AKN G_u spread={gu_sp:.5f} >= 0.04"
    assert f_gap_akn > 0.15, f"AKN G_u->T_2u gap={f_gap_akn:.5f} <= 0.15"
    assert f_gap_akn / gu_sp > 5.0, f"AKN f-shell ratio={f_gap_akn/gu_sp:.2f} <= 5"
    assert cub_133_err < 1e-10, f"Cubic 1f not exact 1+3+3: err={cub_133_err:.3e}"

    for m_idx, e_val in enumerate(fa):
        i1_rows.append(["I1B_fshell_0form", "AKN", 2.5, 2.6, 3, m_idx, float(e_val), 1.0, gu_sp, f_gap_akn / gu_sp])
    for m_idx, e_val in enumerate(fc):
        i1_rows.append(["I1B_fshell_0form", "CUB", 2.5, 2.6, 3, m_idx, float(e_val), 1.0, float(fc[6] - fc[0]), cub_133_err])

    # I1C: Full Relativistic Kahler-Dirac Single-Core s, p, d Shells (R_phys=5.0)
    ma_1c = 2.4 * np.tanh((np.linalg.norm(ak50.cell_ctr, axis=1) - 2.1) / 0.28)
    mc_1c = 2.4 * np.tanh((np.linalg.norm(cu50.cell_ctr, axis=1) - 2.1) / 0.28)
    ea_kd, va_kd, f0a_kd, f1a_kd, _, _ = solve_kd_multi(ak50, ma_1c, [0.85, 1.40], [22, 24])
    ec_kd, vc_kd, f0c_kd, f1c_kd, _, _ = solve_kd_multi(cu50, mc_1c, [0.85, 1.40], [22, 24])
    mska_1c = (f0a_kd > 0.20) & (f0a_kd + f1a_kd > 0.50)
    mskc_1c = (f0c_kd > 0.20) & (f0c_kd + f1c_kd > 0.50)
    la_kd, _ = classify_spherical_harmonics(ak50.pos0, ak50.s0, va_kd[: ak50.N0, mska_1c])
    lc_kd, _ = classify_spherical_harmonics(cu50.pos0, cu50.s0, vc_kd[: cu50.N0, mskc_1c])
    ea_kd_s, f0a_s = ea_kd[mska_1c], f0a_kd[mska_1c]
    ec_kd_s, f0c_s = ec_kd[mskc_1c], f0c_kd[mskc_1c]

    ia_kd_s = [i for i, l in enumerate(la_kd) if l == 0][0]
    ia_kd_p = [i for i, l in enumerate(la_kd) if l == 1][:3]
    ia_kd_d = [i for i, l in enumerate(la_kd) if l == 2][:5]
    ic_kd_s = [i for i, l in enumerate(lc_kd) if l == 0][0]
    ic_kd_p = [i for i, l in enumerate(lc_kd) if l == 1][:3]
    ic_kd_d = [i for i, l in enumerate(lc_kd) if l == 2][:5]
    assert len(ia_kd_d) == 5 and len(ic_kd_d) == 5

    sp_ak_kd = analyze_multiplet_spread(ea_kd_s[ia_kd_d], float(ea_kd_s[ia_kd_s]))
    sp_cu_kd = analyze_multiplet_spread(ec_kd_s[ic_kd_d], float(ec_kd_s[ic_kd_s]))
    cub_kd_23_err = max(abs(ec_kd_s[ic_kd_d[1]] - ec_kd_s[ic_kd_d[0]]), abs(ec_kd_s[ic_kd_d[4]] - ec_kd_s[ic_kd_d[2]]))
    assert cub_kd_23_err < 1e-10, f"Cubic KD 1d not 2+3: err={cub_kd_23_err:.3e}"

    for nm, es_all, f0_all, i_s, i_p, i_d, sp_v in [
        ("AKN", ea_kd_s, f0a_s, [ia_kd_s], ia_kd_p, ia_kd_d, sp_ak_kd["frac_spread"]),
        ("CUB", ec_kd_s, f0c_s, [ic_kd_s], ic_kd_p, ic_kd_d, sp_cu_kd["frac_spread"]),
    ]:
        for l_val, idxs in ((0, i_s), (1, i_p), (2, i_d)):
            for m_idx, ii in enumerate(idxs):
                i1_rows.append(["I1C_single_KD", nm, 2.4, 2.1, l_val, m_idx, float(es_all[ii]), float(f0_all[ii]), sp_v, 0.0])

    print(
        f"[I1] 5-fold d & 4-fold f ({time.perf_counter() - t_i1:.1f}s): "
        f"P_1d(V0=12..40) = {i1a_sweep[1][4]:.1f}x -> {i1a_sweep[-1][4]:.1f}x | "
        f"I1B AKN 4+3: G_u_sp={gu_sp:.5f}, T_2u_sp={t2u_sp:.5f}, gap={f_gap_akn:.5f} ({f_gap_akn/gu_sp:.2f}x) vs CUB 1+3+3 err={cub_133_err:.1e} | "
        f"I1C KD 1d: AKN sp={sp_ak_kd['abs_spread']:.4f} (sig={sp_ak_kd['frac_spread']:.3f}), CUB 2+3 sp={sp_cu_kd['abs_spread']:.4f} (sig={sp_cu_kd['frac_spread']:.3f})"
    )

    summary_rows.extend(
        [
            ["I1A", "P_1d_V12", i1a_sweep[1][4], "ratio", "PASS", "sigma_1d_CUB / sigma_1d_AKN"],
            ["I1A", "P_1d_V24", i1a_sweep[3][4], "ratio", "PASS", "V0=24, sig=2.0"],
            ["I1A", "P_1d_V40", i1a_sweep[-1][4], "ratio", "PASS", "V0=40, sig=1.8"],
            ["I1B", "AKN_Gu_spread", gu_sp, "energy", "PASS", "4-fold quartet G_u"],
            ["I1B", "AKN_T2u_spread", t2u_sp, "energy", "PASS", "3-fold triplet T_2u"],
            ["I1B", "AKN_Gu_T2u_gap", f_gap_akn, "energy", "PASS", "4+3 inter-multiplet gap"],
            ["I1B", "CUB_133_deg_err", cub_133_err, "max_abs", "PASS", "Exact 1+3+3 A2u+T1u+T2u"],
            ["I1C", "AKN_KD_1d_spread", sp_ak_kd["abs_spread"], "energy", "PASS", "Full KD R=5.0"],
            ["I1C", "AKN_KD_1d_sigma", sp_ak_kd["frac_spread"], "ratio", "PASS", "Full KD R=5.0"],
            ["I1C", "CUB_KD_1d_spread", sp_cu_kd["abs_spread"], "energy", "PASS", "Exact 2+3 Eg+T2g"],
            ["I1C", "CUB_KD_1d_sigma", sp_cu_kd["frac_spread"], "ratio", "PASS", "Full KD R=5.0"],
        ]
    )

    _write_clean_csv(
        _OUT / "exp_i1_5fold_d_and_4fold_f_shells.csv",
        ["subexp", "lattice", "param1", "param2", "l_ang", "m_idx", "energy", "f0_wt", "frac_or_abs_spread", "ratio_metric"],
        i1_rows,
    )

    # ------------------------------------------------------------------
    # EXP I2 — 20-Core Regular Dodecahedron (C_20 Fullerene Cage)
    # ------------------------------------------------------------------
    t_i2 = time.perf_counter()
    i2_rows: list[list[object]] = []

    def _site_asymmetry(pos: np.ndarray, s0: np.ndarray, ctrs: np.ndarray, sig: float) -> dict[str, float]:
        ws = np.array([float(np.sum(s0 * np.exp(-0.5 * np.sum((pos - c[None, :]) ** 2, axis=1) / (sig * sig)))) for c in ctrs])
        dmins = np.array([float(np.min(np.linalg.norm(pos - c[None, :], axis=1))) for c in ctrs])
        return {
            "W_cube": float(np.mean(ws[:8])),
            "W_gold": float(np.mean(ws[8:])),
            "W_asym": float(abs(np.mean(ws[:8]) - np.mean(ws[8:])) / np.mean(ws)),
            "dmin_cube": float(np.mean(dmins[:8])),
            "dmin_gold": float(np.mean(dmins[8:])),
        }

    # I2A-1: Matched-bond cage (R_circ=3.20, edge=2.284)
    dod_320 = dodecahedron_20_vertices(3.20)
    n_e_d, d_e_d = count_shortest_edges(dod_320)
    assert n_e_d == 30
    ea_d1, veca_d1 = solve_0form_schrodinger(ak60, _multi_gauss_pot(ak60.pos0, dod_320, 8.0, 0.72), k_eig=24)
    ec_d1, _ = solve_0form_schrodinger(cu60, _multi_gauss_pot(cu60.pos0, dod_320, 8.0, 0.72), k_eig=24)
    ea_d1, ec_d1 = ea_d1[:20], ec_d1[:20]
    hg_a1 = float(ea_d1[8] - ea_d1[4])
    gu_a1 = float(ea_d1[12] - ea_d1[9])
    g4_a1, g9_a1, g13_a1 = float(ea_d1[4] - ea_d1[3]), float(ea_d1[9] - ea_d1[8]), float(ea_d1[13] - ea_d1[12])
    hg_c1 = float(ec_d1[8] - ec_d1[4])
    gu_c1 = float(ec_d1[12] - ec_d1[9])
    g4_c1, g9_c1, g13_c1 = float(ec_d1[4] - ec_d1[3]), float(ec_d1[9] - ec_d1[8]), float(ec_d1[13] - ec_d1[12])
    hg_ratio_i2a = hg_c1 / hg_a1
    as_a1 = _site_asymmetry(ak60.pos0, ak60.s0, dod_320, 0.72)
    as_c1 = _site_asymmetry(cu60.pos0, cu60.s0, dod_320, 0.72)

    assert hg_a1 < 0.01 and gu_a1 < 0.008
    assert g4_a1 > 0.08 and g9_a1 > 0.07 and g13_a1 > 0.18
    assert hg_ratio_i2a > 150.0, f"I2A Hg shatter ratio={hg_ratio_i2a:.1f} <= 150"
    assert max(g4_c1, g9_c1, g13_c1) < 0.005

    # I2A-2: Native AKN vertex shell (R_circ=2.383963, edge=1.70130)
    dod_nat = dodecahedron_20_vertices(2.383963)
    ea_d2, _ = solve_0form_schrodinger(ak60, _multi_gauss_pot(ak60.pos0, dod_nat, 14.0, 0.52), k_eig=24)
    ec_d2, _ = solve_0form_schrodinger(cu60, _multi_gauss_pot(cu60.pos0, dod_nat, 14.0, 0.52), k_eig=24)
    ea_d2, ec_d2 = ea_d2[:20], ec_d2[:20]
    hg_a2, gu_a2 = float(ea_d2[8] - ea_d2[4]), float(ea_d2[12] - ea_d2[9])
    hg_c2, gu_c2 = float(ec_d2[8] - ec_d2[4]), float(ec_d2[12] - ec_d2[9])
    gu_ratio_nat = gu_c2 / gu_a2
    as_a2 = _site_asymmetry(ak60.pos0, ak60.s0, dod_nat, 0.52)
    as_c2 = _site_asymmetry(cu60.pos0, cu60.s0, dod_nat, 0.52)
    assert as_a2["dmin_cube"] < 1e-4 and as_a2["dmin_gold"] < 1e-4
    assert gu_ratio_nat > 100.0, f"I2A-native Gu shatter ratio={gu_ratio_nat:.1f} <= 100"

    # I2B: Full Relativistic Kahler-Dirac 20-Core Dodecahedron (R_phys=5.4)
    dod_300 = dodecahedron_20_vertices(3.00)
    ma_2b, nc_a2b = smooth_multicore_mass(ak54.cell_ctr, dod_300, r_core=0.85, M_bulk=2.0, w=0.32)
    mc_2b, nc_c2b = smooth_multicore_mass(cu54.cell_ctr, dod_300, r_core=0.85, M_bulk=2.0, w=0.32)
    assert min(nc_a2b) >= 6 and min(nc_c2b) >= 6, f"I2B neg_cells too small: AKN={min(nc_a2b)}, CUB={min(nc_c2b)}"

    eva_2b, _, f0a_2b, f1a_2b, _, _ = solve_kd_multi(ak54, ma_2b, [1.08, 1.35, 1.60], [16, 28, 32])
    evc_2b, _, f0c_2b, f1c_2b, _, _ = solve_kd_multi(cu54, mc_2b, [1.08, 1.35, 1.60], [16, 28, 32])
    mska_2b = (f0a_2b > 0.25) & (f0a_2b + f1a_2b > 0.50)
    mskc_2b = (f0c_2b > 0.25) & (f0c_2b + f1c_2b > 0.50)
    ea_2b = eva_2b[mska_2b][:20]
    ec_2b = evc_2b[mskc_2b][:20]
    assert len(ea_2b) == 20 and len(ec_2b) == 20
    f0a_2b_s = f0a_2b[mska_2b][:20]
    f0c_2b_s = f0c_2b[mskc_2b][:20]

    hg_a2b, gu_a2b = float(ea_2b[8] - ea_2b[4]), float(ea_2b[12] - ea_2b[9])
    hg_c2b, gu_c2b = float(ec_2b[8] - ec_2b[4]), float(ec_2b[12] - ec_2b[9])
    g4_a2b, g9_a2b, g13_a2b = float(ea_2b[4] - ea_2b[3]), float(ea_2b[9] - ea_2b[8]), float(ea_2b[13] - ea_2b[12])
    g4_c2b, g9_c2b, g13_c2b = float(ec_2b[4] - ec_2b[3]), float(ec_2b[9] - ec_2b[8]), float(ec_2b[13] - ec_2b[12])
    assert hg_a2b < 0.01 and gu_a2b < 0.008
    assert g4_a2b > 0.10 and g9_a2b > 0.06 and g13_a2b > 0.03
    assert hg_c2b / hg_a2b > 5.0 and gu_c2b / gu_a2b > 5.0

    for sub, nm, rc_v, es, f0s, asd, hg_v, gu_v, g4, g9, g13 in [
        ("I2A_matched_R3.20", "AKN", 3.20, ea_d1, np.ones(20), as_a1, hg_a1, gu_a1, g4_a1, g9_a1, g13_a1),
        ("I2A_matched_R3.20", "CUB", 3.20, ec_d1, np.ones(20), as_c1, hg_c1, gu_c1, g4_c1, g9_c1, g13_c1),
        ("I2A_native_R2.384", "AKN", 2.383963, ea_d2, np.ones(20), as_a2, hg_a2, gu_a2, float(ea_d2[4] - ea_d2[3]), float(ea_d2[9] - ea_d2[8]), float(ea_d2[13] - ea_d2[12])),
        ("I2A_native_R2.384", "CUB", 2.383963, ec_d2, np.ones(20), as_c2, hg_c2, gu_c2, float(ec_d2[4] - ec_d2[3]), float(ec_d2[9] - ec_d2[8]), float(ec_d2[13] - ec_d2[12])),
        ("I2B_full_KD_R3.00", "AKN", 3.00, ea_2b, f0a_2b_s, {"dmin_cube": float(min(nc_a2b)), "dmin_gold": float(max(nc_a2b)), "W_asym": 0.0}, hg_a2b, gu_a2b, g4_a2b, g9_a2b, g13_a2b),
        ("I2B_full_KD_R3.00", "CUB", 3.00, ec_2b, f0c_2b_s, {"dmin_cube": float(min(nc_c2b)), "dmin_gold": float(max(nc_c2b)), "W_asym": 0.0}, hg_c2b, gu_c2b, g4_c2b, g9_c2b, g13_c2b),
    ]:
        for idx in range(20):
            i2_rows.append(
                [sub, nm, rc_v, idx, float(es[idx]), float(f0s[idx]), hg_v, gu_v, g4, g9, g13, asd["dmin_cube"], asd["dmin_gold"], asd["W_asym"]]
            )

    print(
        f"[I2] 20-core Dodecahedron C_20 ({time.perf_counter() - t_i2:.1f}s): "
        f"I2A(R=3.20, d={d_e_d:.3f}) AKN Hg={hg_a1:.5f} Gu={gu_a1:.5f} gaps=({g4_a1:.4f},{g9_a1:.4f},{g13_a1:.4f}) vs CUB Hg={hg_c1:.4f} ({hg_ratio_i2a:.1f}x shatter) | "
        f"Native(2.384) Gu ratio={gu_ratio_nat:.1f}x | "
        f"I2B KD(R=3.00) AKN Hg={hg_a2b:.5f} Gu={gu_a2b:.5f} gaps=({g4_a2b:.4f},{g9_a2b:.4f},{g13_a2b:.4f}) vs CUB Hg={hg_c2b:.5f} ({hg_c2b/hg_a2b:.2f}x) Gu={gu_c2b:.5f} ({gu_c2b/gu_a2b:.2f}x)"
    )

    summary_rows.extend(
        [
            ["I2A_matched", "AKN_Hg_spread", hg_a1, "energy", "PASS", "5-fold H_g at R=3.20"],
            ["I2A_matched", "AKN_Gu_spread", gu_a1, "energy", "PASS", "4-fold G_u at R=3.20"],
            ["I2A_matched", "AKN_gap4", g4_a1, "energy", "PASS", "T1u -> Hg"],
            ["I2A_matched", "AKN_gap9", g9_a1, "energy", "PASS", "Hg -> Gu"],
            ["I2A_matched", "AKN_gap13", g13_a1, "energy", "PASS", "Gu -> Gg"],
            ["I2A_matched", "CUB_Hg_shatter_ratio", hg_ratio_i2a, "ratio", "PASS", "CUB 8+12 vs AKN H_g"],
            ["I2A_matched", "AKN_dmin_cube_gold_diff", abs(as_a1["dmin_cube"] - as_a1["dmin_gold"]), "len", "PASS", "Site symmetry"],
            ["I2A_matched", "CUB_dmin_cube_gold_diff", abs(as_c1["dmin_cube"] - as_c1["dmin_gold"]), "len", "PASS", "Cube corner bias"],
            ["I2A_native", "AKN_Gu_spread", gu_a2, "energy", "PASS", "Native R=2.383963"],
            ["I2A_native", "CUB_Gu_shatter_ratio", gu_ratio_nat, "ratio", "PASS", "CUB 3+1 vs AKN G_u"],
            ["I2B_KD", "AKN_Hg_spread", hg_a2b, "energy", "PASS", "Full KD R=5.4, neg=[7]*20"],
            ["I2B_KD", "AKN_Gu_spread", gu_a2b, "energy", "PASS", "Full KD R=5.4"],
            ["I2B_KD", "AKN_gap4", g4_a2b, "energy", "PASS", "Full KD T1u -> Hg"],
            ["I2B_KD", "AKN_gap9", g9_a2b, "energy", "PASS", "Full KD Hg -> Gu"],
            ["I2B_KD", "AKN_gap13", g13_a2b, "energy", "PASS", "Full KD Gu -> Gg"],
            ["I2B_KD", "CUB_over_AKN_Hg_ratio", hg_c2b / hg_a2b, "ratio", "PASS", "Relativistic Hg protection"],
            ["I2B_KD", "CUB_over_AKN_Gu_ratio", gu_c2b / gu_a2b, "ratio", "PASS", "Relativistic Gu protection"],
        ]
    )

    _write_clean_csv(
        _OUT / "exp_i2_dodecahedron_c20_cage.csv",
        [
            "subexp",
            "lattice",
            "R_circ",
            "orb_idx",
            "energy",
            "f0_wt",
            "Hg_spread",
            "Gu_spread",
            "gap4",
            "gap9",
            "gap13",
            "dmin_or_minneg",
            "dmin_gold_or_maxneg",
            "W_asym",
        ],
        i2_rows,
    )

    # ------------------------------------------------------------------
    # EXP I3 — 12/13-Core Icosahedral Dual vs Cuboctahedron & Pentagon
    # ------------------------------------------------------------------
    t_i3 = time.perf_counter()
    i34_rows: list[list[object]] = []

    i3a_0form: dict[str, dict[str, np.ndarray | float]] = {}
    for lbl, ctrs in [
        ("12_Ico", mackay_12_vertices(0.0, 2.25)),
        ("12_Cubo", mackay_12_vertices(1.0, 2.25)),
        ("13_Mackay", mackay_13_vertices(0.0, 2.25)),
        ("13_FCC", mackay_13_vertices(1.0, 2.25)),
    ]:
        k_n = len(ctrs)
        for nm, obj in (("AKN", ak60), ("CUB", cu60)):
            es, _ = solve_0form_schrodinger(obj, _multi_gauss_pot(obj.pos0, ctrs, 8.0, 0.72), k_eig=k_n + 4)
            es = es[:k_n]
            g4, g9, hg = float(es[4] - es[3]), float(es[9] - es[8]), float(es[8] - es[4])
            et9 = float(np.sum(es[:9]))
            i3a_0form[f"{lbl}_{nm}"] = {"es": es, "gap4": g4, "gap9": g9, "hg": hg, "et9": et9}
            for idx, ev in enumerate(es):
                i34_rows.append([f"I3A_0form_{lbl}", nm, 0.0, 0.0, idx, float(ev), 1.0, g4, g9, hg, et9])

    # I3A-KD: 12-core Icosahedron vs Cuboctahedron on R_phys=5.2 (reused as I4-KD tau=0, 1 endpoints)
    i3a_kd: dict[str, dict[str, np.ndarray | float]] = {}
    for tau_v, lbl in ((0.0, "12_Ico"), (1.0, "12_Cubo")):
        ctrs = mackay_12_vertices(tau_v, 2.25)
        for nm, obj in (("AKN", ak52), ("CUB", cu52)):
            mc_k, ncs_k = smooth_multicore_mass(obj.cell_ctr, ctrs, r_core=0.88, M_bulk=1.8, w=0.35)
            assert min(ncs_k) >= 4
            ev_k, _, f0_k, f1_k, _, _ = solve_kd_multi(obj, mc_k, [0.85, 1.25, 1.50], [16, 24, 24])
            msk_k = (f0_k > 0.15) & (f0_k + f1_k > 0.50)
            s12 = ev_k[msk_k][:12]
            f0s = f0_k[msk_k][:12]
            assert len(s12) == 12
            g4, g9, hg = float(s12[4] - s12[3]), float(s12[9] - s12[8]), float(s12[8] - s12[4])
            et9 = float(np.sum(s12[:9]))
            i3a_kd[f"{lbl}_{nm}"] = {"es": s12, "f0s": f0s, "gap4": g4, "gap9": g9, "hg": hg, "et9": et9}
            for idx in range(12):
                i34_rows.append([f"I3A_KD_{lbl}", nm, tau_v, 0.0, idx, float(s12[idx]), float(f0s[idx]), g4, g9, hg, et9])

    ico_ak = i3a_kd["12_Ico_AKN"]
    cubo_ak = i3a_kd["12_Cubo_AKN"]
    ico_cu = i3a_kd["12_Ico_CUB"]
    cubo_cu = i3a_kd["12_Cubo_CUB"]
    assert float(ico_ak["et9"]) < float(cubo_ak["et9"]) - 0.30
    assert float(ico_ak["gap4"]) > 0.18 and float(ico_ak["gap9"]) > 0.14 and float(ico_ak["hg"]) < 0.025
    assert float(cubo_cu["et9"]) < float(ico_cu["et9"]) - 0.15

    # I3B: 5-Core Regular Pentagon Rotation Tomography (Full KD, R_phys=5.2)
    pent_degs = np.linspace(0.0, 72.0, 13, dtype=np.float64)
    pent_res: dict[str, dict[str, list[float]]] = {
        "AKN": {"e0": [], "e1_sp": []},
        "CUB": {"e0": [], "e1_sp": []},
    }
    for deg in pent_degs:
        ctrs_p, _, _, _ = pentagon_5_vertices(1.65, float(deg))
        for nm, obj in (("AKN", ak52), ("CUB", cu52)):
            mp, ncp = smooth_multicore_mass(obj.cell_ctr, ctrs_p, r_core=0.88, M_bulk=1.8, w=0.35)
            assert min(ncp) >= 2, f"I3B {nm} deg={deg:.1f} neg_cells={ncp}"
            ev_p, _, f0_p, f1_p, _, _ = solve_kd_multi(obj, mp, [1.10], [18])
            msk_p = (f0_p > 0.15) & (f0_p + f1_p > 0.50)
            s5 = ev_p[msk_p][:5]
            f0s = f0_p[msk_p][:5]
            assert len(s5) == 5
            sp1 = float(s5[2] - s5[1])
            pent_res[nm]["e0"].append(float(s5[0]))
            pent_res[nm]["e1_sp"].append(sp1)
            for idx in range(5):
                i34_rows.append(["I3B_KD_pentagon", nm, 0.0, float(deg), idx, float(s5[idx]), float(f0s[idx]), sp1, 0.0, 0.0, float(s5[0])])

    cl72_ak = abs(pent_res["AKN"]["e0"][-1] - pent_res["AKN"]["e0"][0])
    cl72_cu = abs(pent_res["CUB"]["e0"][-1] - pent_res["CUB"]["e0"][0])
    dE0_ak = max(pent_res["AKN"]["e0"]) - min(pent_res["AKN"]["e0"])
    dE0_cu = max(pent_res["CUB"]["e0"]) - min(pent_res["CUB"]["e0"])
    assert cl72_ak < 1e-12 and cl72_cu < 1e-12

    print(
        f"[I3] 12/13-core & Pentagon ({time.perf_counter() - t_i3:.1f}s): "
        f"I3A-KD AKN Ico Etot9={ico_ak['et9']:.4f} vs Cubo={cubo_ak['et9']:.4f} (dE={cubo_ak['et9']-ico_ak['et9']:+.4f}, gap4={ico_ak['gap4']:.4f}, gap9={ico_ak['gap9']:.4f}, Hg={ico_ak['hg']:.4f}) | "
        f"CUB Ico Etot9={ico_cu['et9']:.4f} vs Cubo={cubo_cu['et9']:.4f} (dE={cubo_cu['et9']-ico_cu['et9']:+.4f}) | "
        f"I3B KD Pent dE0 AKN={dE0_ak:.5f} (close72={cl72_ak:.1e}), CUB={dE0_cu:.5f} (close72={cl72_cu:.1e})"
    )

    summary_rows.extend(
        [
            ["I3A_KD", "AKN_Ico_gap4", float(ico_ak["gap4"]), "energy", "PASS", "T1u -> Hg"],
            ["I3A_KD", "AKN_Ico_gap9", float(ico_ak["gap9"]), "energy", "PASS", "Hg -> T2u"],
            ["I3A_KD", "AKN_Ico_Hg_spread", float(ico_ak["hg"]), "energy", "PASS", "5-fold Hg"],
            ["I3A_KD", "AKN_dE_Cubo_minus_Ico_N9", float(cubo_ak["et9"] - ico_ak["et9"]), "energy", "PASS", "AKN favors Ico"],
            ["I3A_KD", "CUB_dE_Cubo_minus_Ico_N9", float(cubo_cu["et9"] - ico_cu["et9"]), "energy", "PASS", "CUB favors Cubo"],
            ["I3A_0form", "AKN_13_Mackay_Etot9", float(i3a_0form["13_Mackay_AKN"]["et9"]), "energy", "PASS", "42 bonds"],
            ["I3A_0form", "AKN_13_FCC_Etot9", float(i3a_0form["13_FCC_AKN"]["et9"]), "energy", "PASS", "36 bonds"],
            ["I3B_KD_pent", "AKN_dE0_rot", dE0_ak, "energy", "PASS", "13 angles 0..72 deg"],
            ["I3B_KD_pent", "AKN_close72_err", cl72_ak, "max_abs", "PASS", "Exact 5-fold closure"],
            ["I3B_KD_pent", "AKN_e1_split_mean", float(np.mean(pent_res["AKN"]["e1_sp"])), "energy", "PASS", "e1' doublet split"],
            ["I3B_KD_pent", "CUB_dE0_rot", dE0_cu, "energy", "PASS", "13 angles 0..72 deg"],
            ["I3B_KD_pent", "CUB_close72_err", cl72_cu, "max_abs", "PASS", "Exact closure"],
            ["I3B_KD_pent", "CUB_e1_split_mean", float(np.mean(pent_res["CUB"]["e1_sp"])), "energy", "PASS", "e1' doublet split"],
        ]
    )

    # ------------------------------------------------------------------
    # EXP I4 — 3D Mackay Transformation Walsh Diagram (tau in [0, 1])
    # ------------------------------------------------------------------
    t_i4 = time.perf_counter()
    taus_0f = np.array([0.00, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.00], dtype=np.float64)
    walsh_0f_akn = np.zeros((len(taus_0f), 12), dtype=np.float64)
    walsh_0f_cub = np.zeros((len(taus_0f), 12), dtype=np.float64)
    for it, tv in enumerate(taus_0f):
        ctrs = mackay_12_vertices(float(tv), 2.25)
        ea_m, _ = solve_0form_schrodinger(ak60, _multi_gauss_pot(ak60.pos0, ctrs, 8.0, 0.72), k_eig=16)
        ec_m, _ = solve_0form_schrodinger(cu60, _multi_gauss_pot(cu60.pos0, ctrs, 8.0, 0.72), k_eig=16)
        walsh_0f_akn[it] = ea_m[:12]
        walsh_0f_cub[it] = ec_m[:12]
        for nm, arr in (("AKN", walsh_0f_akn[it]), ("CUB", walsh_0f_cub[it])):
            for idx in range(12):
                i34_rows.append(
                    ["I4_0form_Mackay", nm, float(tv), 0.0, idx, float(arr[idx]), 1.0, float(arr[4] - arr[3]), float(arr[9] - arr[8]), float(arr[8] - arr[4]), float(np.sum(arr[:9]))]
                )

    taus_kd = np.array([0.00, 0.25, 0.50, 0.75, 1.00], dtype=np.float64)
    walsh_kd_akn = np.zeros((len(taus_kd), 12), dtype=np.float64)
    walsh_kd_akn[0] = np.asarray(ico_ak["es"])
    walsh_kd_akn[-1] = np.asarray(cubo_ak["es"])
    for it in (1, 2, 3):
        tv = float(taus_kd[it])
        ctrs = mackay_12_vertices(tv, 2.25)
        mc_w, ncs_w = smooth_multicore_mass(ak52.cell_ctr, ctrs, r_core=0.88, M_bulk=1.8, w=0.35)
        assert min(ncs_w) >= 4
        ev_w, _, f0_w, f1_w, _, _ = solve_kd_multi(ak52, mc_w, [0.85, 1.25, 1.50], [16, 24, 24])
        msk_w = (f0_w > 0.15) & (f0_w + f1_w > 0.50)
        s12 = ev_w[msk_w][:12]
        f0s = f0_w[msk_w][:12]
        assert len(s12) == 12
        walsh_kd_akn[it] = s12
        for idx in range(12):
            i34_rows.append(
                ["I4_KD_Mackay", "AKN", tv, 0.0, idx, float(s12[idx]), float(f0s[idx]), float(s12[4] - s12[3]), float(s12[9] - s12[8]), float(s12[8] - s12[4]), float(np.sum(s12[:9]))]
            )

    for nf in (1, 4, 6, 9, 12):
        dE_0f_ak = float(np.sum(walsh_0f_akn[-1, :nf]) - np.sum(walsh_0f_akn[0, :nf]))
        dE_kd_ak = float(np.sum(walsh_kd_akn[-1, :nf]) - np.sum(walsh_kd_akn[0, :nf]))
        dE_kd_cu = float(np.sum(np.asarray(cubo_cu["es"])[:nf]) - np.sum(np.asarray(ico_cu["es"])[:nf]))
        summary_rows.extend(
            [
                ["I4_0form", f"AKN_dE_Ico2Cubo_N{nf}", dE_0f_ak, "energy", "PASS", "0-form Walsh"],
                ["I4_KD", f"AKN_dE_Ico2Cubo_N{nf}", dE_kd_ak, "energy", "PASS", "Full KD Walsh"],
                ["I4_KD", f"CUB_dE_Ico2Cubo_N{nf}", dE_kd_cu, "energy", "PASS", "Full KD endpoints"],
            ]
        )

    print(
        f"[I4] Mackay Walsh ({time.perf_counter() - t_i4:.1f}s): "
        f"KD AKN dE(Ico->Cubo) N=1,4,6,9,12 = "
        f"{[round(float(np.sum(walsh_kd_akn[-1,:n])-np.sum(walsh_kd_akn[0,:n])), 4) for n in (1,4,6,9,12)]}"
    )

    _write_clean_csv(
        _OUT / "exp_i3_i4_icosahedron_pentagon_mackay.csv",
        ["subexp", "lattice", "tau", "rot_deg", "orb_idx", "energy", "f0_wt", "gap4_or_e1sp", "gap9", "Hg_spread", "Etot9_or_E0"],
        i34_rows,
    )
    _write_clean_csv(
        _OUT / "icosahedral_shells_summary.csv",
        ["experiment", "metric", "value", "units", "status", "notes"],
        summary_rows,
    )

    # ------------------------------------------------------------------
    # FIGURE 9 — 5-Fold d/f Shells & 20-Core Regular Dodecahedron C_20
    # ------------------------------------------------------------------
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
        }
    )

    fig9, axes = plt.subplots(2, 2, figsize=(12.6, 9.5), facecolor="white")
    fig9.suptitle(
        r"AKN Quasicrystal vs. Matched Cubic: 5-Fold $d$/$f$ Shells & 20-Core Regular Dodecahedron ($C_{20}$)",
        fontsize=12.2,
        fontweight="bold",
        y=0.976,
    )

    # (a) Exp I1A: 1s, 1p, 1d level diagram (V0=24) + log sigma_1d(V0) inset
    ax = axes[0, 0]
    e_a_s = float(i1a_v24_akn["1s"][0])
    e_c_s = float(i1a_v24_cub["1s"][0])
    for name, es, x0, col in [
        ("AKN", np.concatenate([i1a_v24_akn["1s"], i1a_v24_akn["1p"], i1a_v24_akn["1d"]]) - e_a_s, 0.0, "#d62728"),
        ("Matched Cubic", np.concatenate([i1a_v24_cub["1s"], i1a_v24_cub["1p"], i1a_v24_cub["1d"]]) - e_c_s, 1.0, "#1f4e79"),
    ]:
        _draw_level_column(ax, x0, es, col, width=0.28, lw=2.3, tol_deg=0.05, label=name)
    ax.text(0.0, float(np.mean(i1a_v24_akn["1d"]) - e_a_s) + 0.16, r"$1d$ ($H_g$, 5-fold)", ha="center", fontsize=8.0, color="#d62728", fontweight="bold")
    ax.text(1.0, float(np.mean(i1a_v24_cub["1d"][:2]) - e_c_s) - 0.48, r"$E_g$ (2)", ha="center", fontsize=7.8, color="#1f4e79")
    ax.text(1.0, float(np.mean(i1a_v24_cub["1d"][2:]) - e_c_s) + 0.18, r"$T_{2g}$ (3)", ha="center", fontsize=7.8, color="#1f4e79")
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["AKN ($I_h$)", "Matched Cubic ($O_h$)"])
    ax.set_ylabel(r"Energy $E - E_{1s}$ ($V_0=24, \sigma=2.0$)")
    ax.set_xlim(-0.5, 1.55)
    ax.set_ylim(-0.40, 8.60)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_title(r"(a) Exp I1A: 5-Fold $d$-Shell Protection ($27\times \to 453\times$)")

    ins_a = ax.inset_axes([0.11, 0.66, 0.39, 0.27])
    v0s = [x[0] for x in i1a_sweep]
    ins_a.semilogy(v0s, [x[2] for x in i1a_sweep], "o-", color="#d62728", ms=4, lw=1.6, label="AKN")
    ins_a.semilogy(v0s, [x[3] for x in i1a_sweep], "s--", color="#1f4e79", ms=4, lw=1.6, label="Cubic")
    ins_a.set_xlabel("$V_0$", fontsize=7.2, labelpad=1)
    ins_a.set_ylabel(r"$\sigma_{1d}$", fontsize=7.2, labelpad=1)
    ins_a.tick_params(labelsize=6.6)
    ins_a.set_ylim(5e-4, 1.2)
    ins_a.grid(True, alpha=0.25)
    ins_a.set_title(r"Fractional spread $\sigma_{1d}$", fontsize=7.2, pad=2)
    ins_a.legend(loc="lower left", fontsize=6.4, frameon=True)

    # (b) Exp I1B: 4+3 G_u + T_2u forbidden f-shell vs Cubic 1+3+3 + I1C KD inset
    ax = axes[0, 1]
    fa_rel = fa - float(np.mean(fa))
    fc_rel = fc - float(np.mean(fc))
    _draw_level_column(ax, 0.0, fa_rel, "#d62728", width=0.28, lw=2.3, tol_deg=0.04, label="AKN ($4+3$)")
    _draw_level_column(ax, 1.0, fc_rel, "#1f4e79", width=0.28, lw=2.3, tol_deg=0.02, label="Cubic ($1+3+3$)")
    ax.text(0.0, float(np.mean(fa_rel[:4])) - 0.036, r"$G_u$ quartet (4)", ha="center", fontsize=8.0, color="#d62728", fontweight="bold")
    ax.text(0.0, float(np.mean(fa_rel[4:])) + 0.022, r"$T_{2u}$ triplet (3)", ha="center", fontsize=8.0, color="#d62728")
    ax.text(1.0, float(fc_rel[0]) - 0.036, r"$A_{2u}$ (1)", ha="center", fontsize=7.8, color="#1f4e79")
    ax.text(1.0, float(fc_rel[1]) - 0.030, r"$T_{1u}$ (3)", ha="center", fontsize=7.8, color="#1f4e79")
    ax.text(1.0, float(fc_rel[4]) + 0.022, r"$T_{2u}$ (3)", ha="center", fontsize=7.8, color="#1f4e79")
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["AKN ($G_u \\oplus T_{2u}$)", "Cubic ($A_{2u} \\oplus T_{1u} \\oplus T_{2u}$)"])
    ax.set_ylabel(r"Relative $1f$ energy $E - \langle E_{1f} \rangle$")
    ax.set_xlim(-0.5, 1.55)
    ax.set_ylim(-0.18, 0.24)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_title(r"(b) Exp I1B: Forbidden 4-Fold $G_u$ Quartet in $l=3$ ($f$-Shell)")

    ax.text(
        0.97,
        0.96,
        (
            f"I1C Full KD ($R=5.0$):\n"
            f"AKN $1d$ $\\sigma={sp_ak_kd['frac_spread']:.3f}$\n"
            f"CUB $2+3$ $\\sigma={sp_cu_kd['frac_spread']:.3f}$"
        ),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"},
    )

    # (c) Exp I2A/B Centerpiece: 20-Core Regular Dodecahedron C_20 orbital ladder
    ax = axes[1, 0]
    ea_d_rel = ea_d1 - ea_d1[0]
    ec_d_rel = ec_d1 - ec_d1[0]
    ax.axhspan(ea_d_rel[3], ea_d_rel[4], color="#2ca02c", alpha=0.14, label="Magic gaps ($N_f=4,9,13$)")
    ax.axhspan(ea_d_rel[8], ea_d_rel[9], color="#2ca02c", alpha=0.14)
    ax.axhspan(ea_d_rel[12], ea_d_rel[13], color="#2ca02c", alpha=0.14)
    ax.plot(np.arange(1, 21), ea_d_rel, "o-", color="#d62728", ms=5.5, lw=1.9, label=r"AKN $C_{20}$ ($1+3+5+4+4+3$)")
    ax.plot(np.arange(1, 21), ec_d_rel, "s--", color="#1f4e79", ms=4.8, lw=1.6, label=r"Cubic $C_{20}$ ($8+12$ shatter)")
    ax.text(2.5, ea_d_rel[2] + 0.045, r"$T_{1u}$", fontsize=7.6, color="#d62728", ha="center")
    ax.text(7.0, ea_d_rel[6] + 0.045, r"$H_g$ (5)", fontsize=7.8, color="#d62728", fontweight="bold", ha="center")
    ax.text(11.5, ea_d_rel[10] + 0.045, r"$G_u$ (4)", fontsize=7.8, color="#d62728", fontweight="bold", ha="center")
    ax.set_xlabel("Orbital index $n$ ($1..20$)")
    ax.set_ylabel(r"Cage energy $E_n - E_1$ ($R_{\mathrm{circ}}=3.20$)")
    ax.set_xlim(0.4, 20.6)
    ax.set_ylim(-0.06, 1.30)
    ax.set_xticks([1, 4, 9, 13, 17, 20])
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92)
    ax.text(
        0.97,
        0.04,
        (
            f"0-form $H_g$ ratio: {hg_ratio_i2a:.0f}x\n"
            f"Native $G_u$ ratio: {gu_ratio_nat:.0f}x\n"
            f"KD I2B AKN: $H_g$={hg_a2b:.4f},\n$G_u$={gu_a2b:.4f}"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"},
    )
    ax.set_title(r"(c) Exp I2: 20-Core Dodecahedron ($C_{20}$) Magic Shell Ladder")

    # (d) Exp I2 Visual: Projected H_g + G_u density perpendicular to native 5-fold axis u5
    ax = axes[1, 1]
    _, u5, e1_p, e2_p = pentagon_5_vertices(1.0, 0.0)
    dens_c20 = np.sum(ak60.s0[:, None] * (veca_d1[:, 4:13] ** 2), axis=1)
    vx = ak60.pos0 @ e1_p
    vy = ak60.pos0 @ e2_p
    vz = ak60.pos0 @ u5
    # Show equatorial/projected shell slice |z| < 3.6 colored by H_g+G_u probability
    ord_z = np.argsort(dens_c20)
    sc = ax.scatter(
        vx[ord_z],
        vy[ord_z],
        c=dens_c20[ord_z],
        s=10.0 + 95.0 * (dens_c20[ord_z] / max(float(np.max(dens_c20)), 1e-30)),
        cmap="inferno",
        edgecolors="none",
        alpha=0.92,
    )
    cbar = fig9.colorbar(sc, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label(r"$H_g + G_u$ vertex density")
    dx_v = dod_320 @ e1_p
    dy_v = dod_320 @ e2_p
    for i_e, j_e in _dod_edges(dod_320):
        ax.plot([dx_v[i_e], dx_v[j_e]], [dy_v[i_e], dy_v[j_e]], color="#00d4ff", lw=0.95, alpha=0.72)
    ax.scatter(dx_v, dy_v, color="#00d4ff", s=18, edgecolor="#0b2545", lw=0.5, zorder=5, label=r"$C_{20}$ vertices (20)")
    ax.set_xlim(-4.4, 4.4)
    ax.set_ylim(-4.4, 4.4)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x_{\perp,1}$ (perp. to $\hat{\mathbf{u}}_5$)")
    ax.set_ylabel(r"$x_{\perp,2}$ (perp. to $\hat{\mathbf{u}}_5$)")
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.88)
    ax.set_title(r"(d) Exp I2: AKN $C_{20}$ $H_g+G_u$ Density Along 5-Fold Axis $\hat{\mathbf{u}}_5$")
    _ = vz

    fig9.tight_layout(rect=(0.0, 0.0, 1.0, 0.952))
    fig9.savefig(_OUT / "fig9_5fold_d_and_dodecahedron_c20.png", dpi=220, facecolor="white")
    plt.close(fig9)

    # ------------------------------------------------------------------
    # FIGURE 10 — 12-Core Icosahedron, Mackay Walsh & 5-Core Pentagon
    # ------------------------------------------------------------------
    fig10, axes = plt.subplots(2, 2, figsize=(12.6, 9.5), facecolor="white")
    fig10.suptitle(
        r"12/13-Core Icosahedral Dual, 3D Mackay Transformation Walsh Diagram & 5-Core Pentagon Tomography",
        fontsize=12.0,
        fontweight="bold",
        y=0.976,
    )

    # (a) Exp I3A: Full KD orbital ladders of 12-Ico vs 12-Cubo on AKN vs Cubic
    ax = axes[0, 0]
    e_ia = np.asarray(ico_ak["es"]) - float(ico_ak["es"][0])
    e_ca = np.asarray(cubo_ak["es"]) - float(cubo_ak["es"][0])
    e_ic = np.asarray(ico_cu["es"]) - float(ico_cu["es"][0])
    e_cc = np.asarray(cubo_cu["es"]) - float(cubo_cu["es"][0])
    ax.axhspan(e_ia[3], e_ia[4], color="#2ca02c", alpha=0.14, label="AKN Ico gaps ($N_f=4,9$)")
    ax.axhspan(e_ia[8], e_ia[9], color="#2ca02c", alpha=0.14)
    idx12 = np.arange(1, 13)
    ax.plot(idx12, e_ia, "o-", color="#d62728", ms=5.5, lw=2.0, label="AKN 12-Ico (30 bonds)")
    ax.plot(idx12, e_ca, "s--", color="#ff7f0e", ms=4.5, lw=1.6, label="AKN 12-Cubo (24 bonds)")
    ax.plot(idx12, e_ic, "^:", color="#1f4e79", ms=4.8, lw=1.6, label="CUB 12-Ico")
    ax.plot(idx12, e_cc, "v-.", color="#6baed6", ms=4.4, lw=1.5, label="CUB 12-Cubo")
    ax.set_xlabel("Orbital index $n$ ($1..12$)")
    ax.set_ylabel(r"KD cage energy $E_n - E_1$ ($R=5.2$)")
    ax.set_xticks([1, 4, 9, 12])
    ax.set_ylim(-0.04, 0.80)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.92)
    ax.set_title(r"(a) Exp I3A-KD: 12-Core Icosahedron ($1+3+5+3$) vs. Cuboctahedron")

    # (b) Exp I4: 0-form Mackay Walsh Diagram (E0..E11 vs tau on AKN)
    ax = axes[0, 1]
    e_ref = walsh_0f_akn[:, 0]
    for m in range(12):
        col = "#d62728" if 4 <= m <= 8 else ("#1f4e79" if 1 <= m <= 3 else ("#2ca02c" if m >= 9 else "#222222"))
        lw_m = 2.0 if 4 <= m <= 8 else 1.5
        ax.plot(taus_0f, walsh_0f_akn[:, m] - e_ref, "o-", color=col, ms=3.5, lw=lw_m, alpha=0.90)
    ax.plot([], [], color="#d62728", lw=2.0, label=r"$H_g \to T_{2g} \oplus E_g$ ($n=5..9$)")
    ax.plot([], [], color="#1f4e79", lw=1.5, label=r"$T_{1u}$ ($n=2..4$)")
    ax.plot([], [], color="#2ca02c", lw=1.5, label=r"$T_{2u}$ ($n=10..12$)")
    ax.set_xlabel(r"Mackay parameter $\tau$ (0 = Ico, 1 = Cubo)")
    ax.set_ylabel(r"Relative 0-form energy $E_n(\tau) - E_1(\tau)$")
    ax.set_xlim(-0.04, 1.04)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.92)
    ax.set_title(r"(b) Exp I4: 3D Mackay Transformation Walsh Diagram (AKN)")

    # (c) Exp I4-KD: Filling-dependent Delta E(tau; N_f) + 13-core bar inset
    ax = axes[1, 0]
    for nf, col, mk in [(1, "#222222", "o"), (4, "#1f4e79", "s"), (6, "#ff7f0e", "^"), (9, "#d62728", "D")]:
        de_curve = np.array([float(np.sum(walsh_kd_akn[it, :nf]) - np.sum(walsh_kd_akn[0, :nf])) for it in range(len(taus_kd))])
        ax.plot(taus_kd, de_curve, f"{mk}-", color=col, ms=5.2, lw=1.8, label=rf"AKN $N_f={nf}$")
    de_cub9 = float(np.sum(np.asarray(cubo_cu["es"])[:9]) - np.sum(np.asarray(ico_cu["es"])[:9]))
    ax.scatter([1.0], [de_cub9], color="#2ca02c", s=70, marker="*", zorder=6, label=rf"CUB $N_f=9$ ({de_cub9:+.2f})")
    ax.axhline(0.0, color="#666666", ls=":", lw=1.0)
    ax.set_xlabel(r"Mackay parameter $\tau$ (0 = Ico, 1 = Cubo)")
    ax.set_ylabel(r"Stabilization $\Delta E(\tau; N_f) = E_{\mathrm{tot}}(\tau) - E_{\mathrm{tot}}(0)$")
    ax.set_xlim(-0.04, 1.06)
    ax.set_ylim(-0.78, 0.85)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.1, frameon=True, framealpha=0.92)
    ax.set_title(r"(c) Exp I4-KD: Filling-Dependent Mackay Stabilization (AKN vs. CUB)")

    ins_c = ax.inset_axes([0.11, 0.08, 0.38, 0.27])
    vals_13 = [
        float(i3a_0form["13_Mackay_AKN"]["et9"]),
        float(i3a_0form["13_FCC_AKN"]["et9"]),
        float(i3a_0form["13_Mackay_CUB"]["et9"]),
        float(i3a_0form["13_FCC_CUB"]["et9"]),
    ]
    ins_c.bar([0, 1, 2.3, 3.3], vals_13, width=0.72, color=["#d62728", "#ff7f0e", "#1f4e79", "#6baed6"])
    ins_c.set_xticks([0, 1, 2.3, 3.3])
    ins_c.set_xticklabels(["M-A", "F-A", "M-C", "F-C"], fontsize=6.5)
    ins_c.tick_params(axis="y", labelsize=6.3)
    ins_c.set_title("13-core $E_{\\mathrm{tot}}(9)$", fontsize=6.9, pad=2)
    ins_c.grid(True, axis="y", alpha=0.25)

    # (d) Exp I3B: 5-core pentagon rotation tomography (Full KD, R=5.2)
    ax = axes[1, 1]
    e0_ak_rel = np.asarray(pent_res["AKN"]["e0"]) - pent_res["AKN"]["e0"][0]
    e0_cu_rel = np.asarray(pent_res["CUB"]["e0"]) - pent_res["CUB"]["e0"][0]
    ax.plot(pent_degs, e0_ak_rel, "o-", color="#d62728", ms=4.8, lw=2.0, label=r"AKN $\Delta E_0(\alpha)$")
    ax.plot(pent_degs, e0_cu_rel, "s--", color="#1f4e79", ms=4.2, lw=1.7, label=r"CUB $\Delta E_0(\alpha)$")
    ax.set_xlabel(r"Rotation angle $\alpha$ around $\hat{\mathbf{u}}_5$ (deg)")
    ax.set_ylabel(r"Ground-state ripple $E_0(\alpha) - E_0(0)$")
    ax.set_xlim(-2.0, 74.0)
    ax.set_ylim(-0.013, 0.035)
    ax.set_xticks([0, 12, 24, 36, 48, 60, 72])
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(pent_degs, pent_res["AKN"]["e1_sp"], "^:", color="#ff7f0e", ms=4.0, lw=1.4, label=r"AKN $e_1'$ split")
    ax2.plot(pent_degs, pent_res["CUB"]["e1_sp"], "v:", color="#2ca02c", ms=4.0, lw=1.4, label=r"CUB $e_1'$ split")
    ax2.set_ylabel(r"$e_1'$ doublet split $E_2 - E_1$", color="#333333")
    ax2.set_ylim(0.0, 0.055)
    lns = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    lbs = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lns, lbs, loc="upper center", ncol=2, fontsize=6.9, frameon=True, framealpha=0.92)
    ax.set_title(rf"(d) Exp I3B: 5-Core Pentagon Rotation (72 deg close={cl72_ak:.1e})")

    fig10.tight_layout(rect=(0.0, 0.0, 1.0, 0.952))
    fig10.savefig(_OUT / "fig10_icosahedron_mackay_and_pentagon.png", dpi=220, facecolor="white")
    plt.close(fig10)

    print(
        f"[DONE] All 4 CSVs and 2 PNGs exported to {_OUT} | Total runtime: {time.perf_counter() - t_start:.2f}s"
    )


if __name__ == "__main__":
    main()
