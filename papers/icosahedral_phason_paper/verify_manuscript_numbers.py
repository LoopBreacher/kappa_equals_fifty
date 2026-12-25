"""Verify Paper 2 main.tex numerical claims, figures, and bibliography keys against CSV ground truth."""

from __future__ import annotations

from pathlib import Path
import re

import pandas as pd

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
OUT_DIR = REPO_ROOT / "outputs" / "icosahedral_phason"
TEX_PATH = PAPER_DIR / "main.tex"
BIB_PATH = PAPER_DIR / "references.bib"


def _load_bib_keys(bib_text: str) -> set[str]:
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text))


def _load_cited_keys(tex_text: str) -> set[str]:
    keys: set[str] = set()
    for grp in re.findall(r"\\cite\w*\s*(?:\[[^\]]*\])*\s*\{([^}]+)\}", tex_text):
        for k in grp.split(","):
            kk = k.strip()
            if kk:
                keys.add(kk)
    return keys


def _load_figures(tex_text: str) -> list[str]:
    return re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_text)


def _smap(fname: str) -> dict[tuple[str, str], float]:
    df = pd.read_csv(OUT_DIR / fname)
    return {(str(r["experiment"]), str(r["metric"])): float(r["value"]) for _, r in df.iterrows()}


def main() -> None:
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")

    # 1. Bibliography & citation audit
    bib_keys = _load_bib_keys(bib)
    cited_keys = _load_cited_keys(tex)
    missing_cites = sorted(cited_keys - bib_keys)
    unused_bibs = sorted(bib_keys - cited_keys)

    # 2. Figure existence audit
    figs = _load_figures(tex)
    missing_figs = [f for f in figs if not (PAPER_DIR / f).exists()]

    # 3. Ground-truth CSV numerical cross-checks across I, D, PD (aligned PD4B!), Ph
    si = _smap("icosahedral_shells_summary.csv")
    sd = _smap("dodecahedral_optics_endohedral_summary.csv")
    spd = _smap("phason_c20_bridge_summary.csv")
    sph = _smap("phason_reactions_summary.csv")
    df_i1 = pd.read_csv(OUT_DIR / "exp_i1_5fold_d_and_4fold_f_shells.csv")
    df_i2 = pd.read_csv(OUT_DIR / "exp_i2_dodecahedron_c20_cage.csv")
    df_pd4 = pd.read_csv(OUT_DIR / "exp_pd4_finite_size_convergence.csv")
    df_pd1 = pd.read_csv(OUT_DIR / "exp_pd1_phason_parity_dial_and_jt.csv")
    df_d23 = pd.read_csv(OUT_DIR / "exp_d2_d3_endohedral_1atC20.csv")
    d3_rg = df_d23[df_d23["subexp"] == "D3_escape"]["r_guest"].unique()
    df_d1 = pd.read_csv(OUT_DIR / "exp_d1_c20_selection_rules_and_live_optics.csv")
    ak_i2b = df_i2[(df_i2["subexp"] == "I2B_full_KD_R3.00") & (df_i2["lattice"] == "AKN")].sort_values("energy")
    f0_means = [float(ak_i2b.iloc[a:b]["f0_wt"].mean()) for a, b in [(0, 1), (1, 4), (4, 9), (9, 13), (13, 17), (17, 20)]]
    d1_h = df_d1[(df_d1["subexp"] == "D1A_KD") & (df_d1["lattice"] == "AKN")]
    d_ii = [float(r["D_val_or_t_unused"]) for _, r in d1_h[d1_h["idx1"] == d1_h["idx2"]].sort_values("idx1").iterrows()]

    p1d_v8 = float(df_i1[(df_i1["subexp"] == "I1A_gauss_0form") & (df_i1["lattice"] == "AKN") & (df_i1["param1"] == 8.0) & (df_i1["l_ang"] == 2)]["ratio_metric"].iloc[0])
    cub_e0 = float(df_i2[(df_i2["subexp"] == "I2B_full_KD_R3.00") & (df_i2["lattice"] == "CUB")]["energy"].iloc[0])
    cub_f0 = float(df_i2[(df_i2["subexp"] == "I2B_full_KD_R3.00") & (df_i2["lattice"] == "CUB")]["f0_wt"].iloc[0])
    r54_kd = df_pd4[(df_pd4["subexp"] == "PD4B_I2B_KD") & (df_pd4["R_phys"] == 5.4)].iloc[0]
    r60_kd = df_pd4[(df_pd4["subexp"] == "PD4B_I2B_KD") & (df_pd4["R_phys"] == 6.0)].iloc[0]
    r50_kd = df_pd4[(df_pd4["subexp"] == "PD4B_I2B_KD") & (df_pd4["R_phys"] == 5.0)].iloc[0]
    cub_dmin = float(df_pd1[(df_pd1["subexp"] == "PD1A_KD") & (df_pd1["lattice"] == "CUB")]["D_HgAg"].min())
    cub_dmax = float(df_pd1[(df_pd1["subexp"] == "PD1A_KD") & (df_pd1["lattice"] == "CUB")]["D_HgAg"].max())
    ratio_ph4_cub = sph[("Ph4A", "E_em_max")] / sph[("Ph4D", "cubic_E_em_max")]

    checks: list[tuple[str, bool, str]] = [
        ("I1A P_1d(V0=8) = 27.18x", abs(p1d_v8 - 27.185) < 0.01 and "27.18\\times" in tex, f"{p1d_v8:.2f}x"),
        ("I1A P_1d(V0=12) = 71.08x", abs(si[("I1A", "P_1d_V12")] - 71.078) < 0.01 and "71.08\\times" in tex, f"{si[('I1A','P_1d_V12')]:.2f}x"),
        ("I1A P_1d(V0=24) = 187.19x", abs(si[("I1A", "P_1d_V24")] - 187.193) < 0.01 and "187.19\\times" in tex, f"{si[('I1A','P_1d_V24')]:.2f}x"),
        ("I1A P_1d(V0=40) = 452.84x", abs(si[("I1A", "P_1d_V40")] - 452.841) < 0.01 and "452.84\\times" in tex, f"{si[('I1A','P_1d_V40')]:.2f}x"),
        ("I1B f-shell gap=0.18569 & CUB err 2.55e-14", abs(si[("I1B", "AKN_Gu_T2u_gap")] - 0.18569) < 1e-4 and abs(si[("I1B", "CUB_133_deg_err")] - 2.5535e-14) < 1e-16 and "0.18569" in tex and "2.55 \\times 10^{-14}" in tex, "0.18569 / 2.55e-14"),
        ("I1C neg ctrl sigma 0.1614 vs 0.1030", abs(si[("I1C", "AKN_KD_1d_sigma")] - 0.16136) < 1e-4 and abs(si[("I1C", "CUB_KD_1d_sigma")] - 0.10304) < 1e-4 and "0.1614" in tex and "0.1030" in tex, "0.1614 / 0.1030"),
        ("I2A 0-form Hg shatter 175.92x & native Gu 104.26x", abs(si[("I2A_matched", "CUB_Hg_shatter_ratio")] - 175.919) < 0.02 and abs(si[("I2A_native", "CUB_Gu_shatter_ratio")] - 104.264) < 0.02 and "175.92\\times" in tex and "104.26\\times" in tex, "175.92x / 104.26x"),
        ("I2B CUB E_Ag=1.004921, f0=0.8522", abs(cub_e0 - 1.004921) < 1e-5 and abs(cub_f0 - 0.85218) < 1e-4 and "1.004921" in tex and "0.8522" in tex, f"{cub_e0:.6f} / {cub_f0:.4f}"),
        ("I2B Hg=6.0719x, Gu=13.8172x", abs(si[("I2B_KD", "CUB_over_AKN_Hg_ratio")] - 6.07188) < 1e-3 and abs(si[("I2B_KD", "CUB_over_AKN_Gu_ratio")] - 13.81718) < 1e-3 and "6.0719\\times" in tex and "13.8172\\times" in tex, "6.0719x / 13.8172x"),
        ("PD4B R=5.4 matches I2B exactly", abs(float(r54_kd["ratio_cub_over_akn"]) - si[("I2B_KD", "CUB_over_AKN_Hg_ratio")]) < 1e-6 and abs(float(r54_kd["ratio2_cub_over_akn"]) - si[("I2B_KD", "CUB_over_AKN_Gu_ratio")]) < 1e-6 and abs(float(r54_kd["cub_metric1"]) - 0.029172) < 1e-5 and abs(float(r54_kd["cub_metric2"]) - 0.044693) < 1e-5, f"{r54_kd['ratio_cub_over_akn']:.4f}x / {r54_kd['ratio2_cub_over_akn']:.4f}x"),
        ("PD4B R=6.0 aligned 5.7336x / 21.8260x", abs(float(r60_kd["ratio_cub_over_akn"]) - 5.73356) < 1e-3 and abs(float(r60_kd["ratio2_cub_over_akn"]) - 21.82596) < 1e-3 and "5.7336\\times" in tex and "21.8260\\times" in tex, f"{r60_kd['ratio_cub_over_akn']:.4f}x / {r60_kd['ratio2_cub_over_akn']:.4f}x"),
        ("PD4B R=5.0 boundary 1.11x / 0.86x", abs(float(r50_kd["ratio_cub_over_akn"]) - 1.1091) < 1e-3 and abs(float(r50_kd["ratio2_cub_over_akn"]) - 0.8577) < 1e-3 and "1.11\\times / 0.86\\times" in tex, f"{r50_kd['ratio_cub_over_akn']:.2f}x / {r50_kd['ratio2_cub_over_akn']:.2f}x"),
        ("PD4A P1d(24) 188.07x -> 186.60x", abs(spd[("PD4A_R4.8", "P_1d_V24")] - 188.065) < 0.01 and abs(spd[("PD4A_R6.6", "P_1d_V24")] - 186.603) < 0.01 and "188.07\\times" in tex and "186.60\\times" in tex, "188.07x / 186.60x"),
        ("I3A/I4 Mackay N=9,12 AKN +0.5787/+0.7434", abs(si[("I4_KD", "AKN_dE_Ico2Cubo_N9")] - 0.57868) < 1e-4 and abs(si[("I4_KD", "AKN_dE_Ico2Cubo_N12")] - 0.74341) < 1e-4 and "+0.5787" in tex and "+0.7434" in tex, "+0.5787 / +0.7434"),
        ("I4 Mackay N=9,12 CUB -0.3220/-0.3759", abs(si[("I4_KD", "CUB_dE_Ico2Cubo_N9")] + 0.32204) < 1e-4 and abs(si[("I4_KD", "CUB_dE_Ico2Cubo_N12")] + 0.37594) < 1e-4 and "-0.3220" in tex and "-0.3759" in tex, "-0.3220 / -0.3759"),
        ("I3B pentagon closure 2.22e-16 & ripple 0.02526", abs(si[("I3B_KD_pent", "AKN_close72_err")] - 2.2204e-16) < 1e-18 and abs(si[("I3B_KD_pent", "AKN_dE0_rot")] - 0.025258) < 1e-4 and "2.22 \\times 10^{-16}" in tex and "0.02526" in tex, "2.22e-16 / 0.02526"),
        ("D1A KD dark supp 3,630.9x & Q=60.99", abs(sd[("D1A_KD", "AKN_D_T1uAg_over_HgAg")] - 3630.85) < 0.2 and abs(sd[("D1A_KD", "AKN_Q_HgAg")] - 60.9897) < 0.02 and "3{,}630.9\\times" in tex and "60.99" in tex, "3630.9x / 60.99"),
        ("D1A KD Gu cascade 677.0x & CUB 1.39e27", abs(sd[("D1A_KD", "AKN_D_GuHg_over_GuT1u")] - 676.99) < 0.2 and "677.0\\times" in tex and "1.39 \\times 10^{27}" in tex, "677.0x / 1.39e27"),
        ("I2B shell f0_wt (0.908..0.597) & S_6+ in tex", all(abs(m - t) < 0.001 for m, t in zip(f0_means, [0.9085, 0.8311, 0.7900, 0.3588, 0.4269, 0.5968])) and all(s in tex for s in ["0.908", "0.831", "0.790", "0.359", "0.427", "0.597", "S_6^+"]), "/".join(f"{m:.3f}" for m in f0_means)),
        ("D1A diagonal D_II (0.0035..0.449) in tex", all(abs(v - t) < 0.001 for v, t in zip(d_ii, [0.00353, 0.02822, 0.17895, 0.09038, 0.06258, 0.44870])) and "0.0035, 0.028, 0.179, 0.090, 0.063, 0.449" in tex, "/".join(f"{v:.4f}" for v in d_ii)),
        ("D1B live beat 11.32x & freq.-scaled 6.30x/4.69x", abs(sd[("D1B_live", "dipole_beat_contrast_B1_Dark")] - 11.320) < 0.01 and abs(sd[("D1B_live", "larmor_contrast_B1_Dark")] - 6.295) < 0.01 and abs(sd[("D1B_live", "larmor_contrast_B2_Dark")] - 4.691) < 0.01 and "11.32\\times" in tex and "6.30\\times" in tex and "4.69\\times" in tex, "11.32x / 6.30x / 4.69x"),
        ("D1B near-field k*r_sp & reframed claims", "0.346" in tex and "0.880" in tex and "Faraday-shielded" not in tex and "Larmor-normalized" not in tex and "Larmor $q^2$" not in tex, "k*r_sp=0.346/0.880"),
        ("D1B ground silent 1.27e-28", abs(sd[("D1B_live", "GS_max_Erad")] - 1.2696e-28) < 1e-30 and "1.27 \\times 10^{-28}" in tex, f"{sd[('D1B_live','GS_max_Erad')]:.2e}"),
        ("D2 1@C20 shield 8.38x / 15.26x & hyb 0.2212", abs(sd[("D2_1atC20", "shielding_ratio_Hg")] - 8.384) < 0.01 and abs(sd[("D2_1atC20", "shielding_ratio_Gu")] - 15.264) < 0.01 and abs(sd[("D2_1atC20", "dE_hyb_res_rg1.16")] - 0.22121) < 1e-4 and "8.38\\times" in tex and "15.26\\times" in tex and "0.2212" in tex, "8.38x / 15.26x / 0.2212"),
        ("D3 escape 850.1x & dipole switch 84.25x", abs(sd[("D3_escape", "barrier_ratio_vert_pent")] - 850.09) < 0.1 and abs(sd[("D3_switch", "dipole_switch_gain")] - 84.252) < 0.02 and "850.1\\times" in tex and "84.25\\times" in tex, "850.1x / 84.25x"),
        ("D3_escape r_guest == 1.00 in CSV & tex", len(d3_rg) == 1 and abs(float(d3_rg[0]) - 1.0) < 1e-12 and "r_g = 1.00" in tex, f"{float(d3_rg[0]):.2f}"),
        ("D4 4D Gu JT cusps -0.3256 / -0.1046", abs(sd[("D4_0form", "min_dE_JT_N11")] + 0.32562) < 1e-4 and abs(sd[("D4_KD", "min_dE_JT_N11")] + 0.10462) < 1e-4 and "-0.3256" in tex and "-0.1046" in tex, "-0.3256 / -0.1046"),
        ("PD startup loop 2.48e-16 & power 6.25e-15", abs(spd[("startup", "ak54_loop_err")] - 2.4825e-16) < 1e-18 and abs(spd[("startup", "phason_power_id_err")] - 6.2506e-15) < 1e-17 and "2.48 \\times 10^{-16}" in tex and "6.25 \\times 10^{-15}" in tex, "2.48e-16 / 6.25e-15"),
        ("PD1A KD sin^2 12.10x R2=0.9932 & Gu 12.01x R2=0.9907", abs(spd[("PD1A_KD", "HgAg_ON_over_OFF")] - 12.098) < 0.01 and abs(spd[("PD1A_KD", "HgAg_sin2_R2")] - 0.99320) < 1e-4 and abs(spd[("PD1A_KD", "GuT1u_ON_over_OFF")] - 12.015) < 0.01 and abs(spd[("PD1A_KD", "GuT1u_sin2_R2")] - 0.99066) < 1e-4 and "12.10\\times" in tex and "0.9932" in tex and "12.01\\times" in tex and "0.9907" in tex, "12.10x / 12.01x"),
        ("PD1A CUB null span 7.10e-27", abs((cub_dmax - cub_dmin) - spd[("PD1A_KD", "CUB_HgAg_span")]) < 1e-30 and "7.10 \\times 10^{-27}" in tex, f"{spd[('PD1A_KD','CUB_HgAg_span')]:.2e}"),
        ("PD1A 0-form 692.7x / 185.7x", abs(spd[("PD1A_0form", "HgAg_ON_over_OFF")] - 692.66) < 0.1 and abs(spd[("PD1A_0form", "GuT1u_ON_over_OFF")] - 185.70) < 0.1 and "692.7\\times" in tex and "185.7\\times" in tex, "692.7x / 185.7x"),
        ("PD1B JT max_22 0.01014 / 0.05563", abs(spd[("PD1B_KD", "max_Gu_22_gap")] - 0.010138) < 1e-4 and abs(spd[("PD1B_0form", "max_Gu_22_gap")] - 0.055627) < 1e-4 and "0.01014" in tex and "0.05563" in tex, "0.01014 / 0.05563"),
        ("PD2 dynamic beat 9.20x / 14.15x & gs90 0.6580", abs(spd[("PD2", "odd90_over_even0_dp")] - 9.200) < 0.01 and abs(spd[("PD2", "odd90_over_base_dp")] - 14.149) < 0.01 and abs(spd[("PD2", "gs90_max_p")] - 0.65798) < 1e-4 and "9.20\\times" in tex and "14.15\\times" in tex and "0.6580" in tex, f"{spd[('PD2','odd90_over_even0_dp')]:.2f}x / {spd[('PD2','odd90_over_base_dp')]:.2f}x"),
        ("PD3 late beat 5.97x & ledger 1.75e-5", abs(spd[("PD3", "trg_over_hld_late_dp")] - 5.966) < 0.01 and abs(spd[("PD3", "trg_max_dE_ledger")] - 1.7487e-5) < 1e-7 and "5.97\\times" in tex and "1.75 \\times 10^{-5}" in tex, f"{spd[('PD3','trg_over_hld_late_dp')]:.2f}x / 1.75e-5"),
        ("Ph1A 176 flips, hop 0.649839, dx -2.752764", abs(sph[("Ph1A", "tot_flips")] - 176.0) < 1e-6 and abs(sph[("Ph1A", "d_hop_exact")] - 0.649839) < 1e-5 and abs(sph[("Ph1A", "dx_pump_end")] + 2.752764) < 1e-5 and "176" in tex and "0.649839" in tex and "-2.752764" in tex, "176 / 0.649839 / -2.752764"),
        ("Ph2A charge pump 0.2031 vs CUB 3.68e-15", abs(sph[("Ph2A", "akn_dQ0_pp")] - 0.20306) < 1e-4 and abs(sph[("Ph2A", "cubic_dQ0_max")] - 3.6817e-15) < 1e-17 and "0.2031" in tex and "3.68 \\times 10^{-15}" in tex, "0.2031 / 3.68e-15"),
        ("Ph2B Berry R^2=0.99971, TRS=0, CUB 4.79e-16", abs(sph[("Ph2B", "akn_Rw2_R2")] - 0.999709) < 1e-5 and sph[("Ph2B", "akn_TRS_gamma")] == 0.0 and abs(sph[("Ph2B", "cubic_gamma_max")] - 4.7878e-16) < 1e-18 and "0.99971" in tex and "4.79 \\times 10^{-16}" in tex, "0.99971 / 4.79e-16"),
        ("Ph3B zero-E fission 7.710 vs 2.775 (10.94x)", abs(sph[("Ph3B", "res_090_d_max")] - 7.7102) < 1e-3 and abs(sph[("Ph3B", "blue_200_4x_d_max")] - 2.7754) < 1e-3 and abs(sph[("Ph3B", "fvi_recoil_ratio")] - 10.943) < 0.01 and "7.710" in tex and "2.775" in tex and "10.94\\times" in tex, "7.710 / 2.775 / 10.94x"),
        ("Ph3B Cubic null P1*=1.43e-32", abs(sph[("Ph3B", "cubic_P1ss_Tp")] - 1.4340e-32) < 1e-34 and "1.43 \\times 10^{-32}" in tex, f"{sph[('Ph3B','cubic_P1ss_Tp')]:.2e}"),
        ("Ph4A transduction 18.62%, E_EM=0.04775, led 2.40e-5", abs(sph[("Ph4A", "conversion_pct")] - 18.622) < 0.01 and abs(sph[("Ph4A", "E_em_max")] - 0.047750) < 1e-5 and abs(sph[("Ph4A", "max_dE_ledger")] - 2.4014e-5) < 1e-7 and "18.62\\%" in tex and "0.04775" in tex and "2.40 \\times 10^{-5}" in tex, "18.62% / 0.04775 / 2.40e-5"),
        ("Ph4B q^2 R^2=0.9936 & Ph4D CUB 1.79e-26", abs(sph[("Ph4B", "larmor_q2_R2")] - 0.99362) < 1e-4 and abs(sph[("Ph4D", "cubic_E_em_max")] - 1.7919e-26) < 1e-28 and "0.9936" in tex and "1.79 \\times 10^{-26}" in tex and abs(ratio_ph4_cub - 2.6648e24) < 1e22 and "2.66 \\times 10^{24}" in tex, f"0.9936 / {ratio_ph4_cub:.2e}x"),
        ("Zenodo Concept DOIs & clickable notes in bib", "10.5281/zenodo.25449300" in bib and "10.5281/zenodo.25449387" in bib and "note   = {{DOI}: \\href{https://doi.org/10.5281/zenodo.25449387}" in bib and "note         = {v1.1.0 (extends v1.0.1), DOI: \\href{https://doi.org/10.5281/zenodo.25449300}" in bib and len(bib_keys) == 49, f"{len(bib_keys)} entries"),
    ]

    print("=" * 78)
    print("Paper 2 Manuscript Numerical, Figure & Bibliography Audit")
    print("=" * 78)
    print(f"  Citations: {len(cited_keys)} unique cited / {len(bib_keys)} bib entries | missing={len(missing_cites)} | unused={len(unused_bibs)}")
    if missing_cites:
        print(f"    MISSING CITES: {missing_cites}")
    if unused_bibs:
        print(f"    UNUSED BIBS  : {unused_bibs}")
    print(f"  Figures  : {len(figs)} referenced | missing={len(missing_figs)}")
    if missing_figs:
        print(f"    MISSING FIGS : {missing_figs}")

    n_fail = 0
    for label, ok, val in checks:
        if not ok:
            n_fail += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:<52s} | {val}")

    needles = ("v2" + "_lab", "lab" + ".", "lab" + "_frustrated_mortar")
    bad_hits = [n for n in needles if n in tex or n in bib]
    stale_ok = len(bad_hits) == 0
    print(f"  [{'PASS' if stale_ok else 'FAIL'}] {'Zero stale sandbox refs in tex/bib':<52s} | clean={stale_ok}")
    if not stale_ok:
        n_fail += 1

    all_ok = len(missing_cites) == 0 and len(unused_bibs) == 0 and len(missing_figs) == 0 and n_fail == 0
    print("-" * 78)
    print(
        f"  RESULT: {'ALL CHECKS PASSED' if all_ok else 'FAILED'} "
        f"({len(checks) - n_fail}/{len(checks)} numeric checks, {len(figs)} figures, {len(cited_keys)} cites)"
    )
    print("=" * 78)
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
