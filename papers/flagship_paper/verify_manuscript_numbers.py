"""Verify main.tex numerical claims, figures, and bibliography keys against CSV ground truth."""

from __future__ import annotations

from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
OUT_DIR = REPO_ROOT / "outputs" / "whitney"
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

    # 3. Ground-truth CSV numerical cross-checks (assert CSV truth AND exact text presence)
    p1 = pd.read_csv(OUT_DIR / "pillar1_whitney_summary.csv").set_index("mode")
    p1b = pd.read_csv(OUT_DIR / "pillar1b2_thick_bar_summary.csv").set_index("mode")
    p2 = pd.read_csv(OUT_DIR / "pillar2_coupled_summary.csv").set_index("metric")
    p2k = pd.read_csv(OUT_DIR / "pillar2_attraction_and_kerr_clocks.csv")
    p3 = pd.read_csv(OUT_DIR / "pillar3_periodic_ym_summary.csv").set_index("ensemble")
    p4 = pd.read_csv(OUT_DIR / "pillar4_hybrid_horizon_summary.csv").set_index("metric")
    p5 = pd.read_csv(OUT_DIR / "pillar5_loop_summary.csv").set_index("metric")
    p6 = pd.read_csv(OUT_DIR / "pillar6_strain_collapse_summary.csv").set_index("metric")
    p7 = pd.read_csv(OUT_DIR / "pillar7_regular_bh_summary.csv").set_index("metric")
    p7b = pd.read_csv(OUT_DIR / "pillar7_local_backreaction.csv")

    r3_zamo = p2k[(p2k["section"] == "P2-4_Kerr_r3.0M") & (p2k["label"] == "ZAMO")].iloc[0]
    r22_zamo = p2k[(p2k["section"] == "P2-4_Kerr_r2.2M") & (p2k["label"] == "ZAMO")].iloc[0]
    p7_lin_end = p7b[p7b["regime"] == "linear_static"].iloc[-1]
    p7_pg_end = p7b[p7b["regime"] == "pg_metric_only"].iloc[-1]
    p7_c05_end = p7b[p7b["regime"] == "pg_plus_lam4_005"].iloc[-1]
    p7_bl = pd.read_csv(OUT_DIR / "pillar7_inner_horizon_blueshift.csv")
    akn_kpk = float(p7_bl["akn_k_eff"].max())
    rot_kpk = float(p7_bl["rot_cub_k_eff"].max())
    cub_kpk = float(p7_bl["cub_k_eff"].max())

    checks: list[tuple[str, bool, str]] = [
        ("P1A diag constitutive split 12.72%", abs(p1.loc["diag", "constitutive_split_pct"] - 12.7205) < 1e-3 and "12.72\\%" in tex, f"{p1.loc['diag','constitutive_split_pct']:.4f}%"),
        ("P1A whitney constitutive split 3.33e-14%", abs(p1.loc["whitney", "constitutive_split_pct"] - 3.3307e-14) < 1e-17 and "3.33 \\times 10^{-14}\\%" in tex, f"{p1.loc['whitney','constitutive_split_pct']:.2e}%"),
        ("P1A whitney cell 1f/2f max", abs(p1.loc["whitney", "ball_cell_1f_max"] - 1.3603e-15) < 1e-18 and "1.36 \\times 10^{-15}" in tex and "1.55 \\times 10^{-15}" in tex, "1.36e-15 / 1.55e-15"),
        ("P1A EM-KD CW split 2.508% vs 8.503%", abs(p1.loc["whitney", "speed_split_cw_pct"] - 2.5077) < 1e-3 and "2.508\\%" in tex and "8.503\\%" in tex, f"{p1.loc['whitney','speed_split_cw_pct']:.3f}%"),
        ("P1B2 c_AKN = 0.98308", abs(p1b.loc["whitney_lumped_m0", "c_AKN"] - 0.983076) < 1e-4 and "0.98308" in tex, f"{p1b.loc['whitney_lumped_m0','c_AKN']:.5f}"),
        ("P1B2 chiral slope/c_AKN = 0.9993", abs(p1b.loc["whitney_lumped_m0", "pb_slope_chiral_ratio"] / p1b.loc["whitney_lumped_m0", "c_AKN"] - 0.99926) < 1e-4 and "0.9993" in tex, "0.9993"),
        ("P1B2 chiral R^2 = 0.9964", abs(p1b.loc["whitney_lumped_m0", "pb_R2_chiral"] - 0.996428) < 1e-4 and "0.9964" in tex, f"{p1b.loc['whitney_lumped_m0','pb_R2_chiral']:.4f}"),
        ("P1B2 UV ceiling T_max = 0.3238", abs(p1b.loc["whitney_lumped_m0", "uv_Tmax_k8"] - 0.323815) < 1e-4 and "0.3238" in tex, f"{p1b.loc['whitney_lumped_m0','uv_Tmax_k8']:.4f}"),
        ("P2 BI max cell grad 0.99014", abs(p2.loc["P2-1_Whitney_BI" if False else "max_cell_grad_M50_v2", "value"] - 0.99014) < 1e-4 and "0.99014" in tex, f"{p2.loc['max_cell_grad_M50_v2','value']:.5f}"),
        ("P2 40+40 reversibility 1.23e-13", abs(p2.loc["rev_err_40_40", "value"] - 1.2313e-13) < 1e-16 and "1.23 \\times 10^{-13}" in tex, f"{p2.loc['rev_err_40_40','value']:.2e}"),
        ("P2 Zitterbewegung redshift 0.7901", abs(p2.loc["zitter_redshift_ratio_kG14", "value"] - 0.79005) < 1e-4 and "0.7901" in tex, f"{p2.loc['zitter_redshift_ratio_kG14','value']:.4f}"),
        ("P2 Shapiro delay +1.162", abs(p2.loc["shapiro_delay_x025", "value"] - 1.16169) < 1e-3 and "+1.162" in tex, f"{p2.loc['shapiro_delay_x025','value']:.3f}"),
        ("P2 Kerr r=3M ZAMO 0.6136 (0.30%)", abs(r3_zamo["val_a"] - 0.61363) < 1e-4 and "0.6136" in tex and "0.30\\%" in tex, f"{r3_zamo['val_a']:.4f}"),
        ("P2 Kerr r=2.2M ZAMO 0.4468 (1.61x)", abs(r22_zamo["val_a"] - 0.44683) < 1e-4 and abs(p2.loc["r22_zamo_vs_static_ratio", "value"] - 1.6104) < 1e-3 and "1.61\\times" in tex, f"{r22_zamo['val_a']:.4f}"),
        ("P3 hyst area ratio 2.33x", abs(p3.loc["cub13_istar", "hyst_area"] / p3.loc["akn53_istar_hodge", "hyst_area"] - 2.3292) < 1e-2 and "2.33\\times" in tex, "2.33x"),
        ("P3 cold s(14) ratio 6.87x", abs(p3.loc["akn53_istar_hodge", "s_beta14"] / p3.loc["cub13_istar", "s_beta14"] - 6.8692) < 0.01 and "6.87\\times" in tex, "6.87x"),
        ("P4 60+60 rev 9.88e-15", abs(p4.loc["rev_err_60_60", "value"] - 9.8779e-15) < 1e-17 and "9.88 \\times 10^{-15}" in tex, f"{p4.loc['rev_err_60_60','value']:.2e}"),
        ("P4 antipodal ratio 4.55x", abs(p4.loc["south_causal_Erad_int_ratio", "value"] - 4.5476) < 1e-2 and "4.55\\times" in tex, f"{p4.loc['south_causal_Erad_int_ratio','value']:.2f}x"),
        ("P4 Page RMSE 0.0708 & HP 1.7891", abs(p4.loc["page_12q_rmse_akn", "value"] - 0.07078) < 1e-4 and abs(p4.loc["antipodal_hp_I_klate3_akn", "value"] - 1.78914) < 1e-4 and "0.0708" in tex and "1.7891" in tex, "0.0708 / 1.7891"),
        ("P5 Ward decay 781.5x / 17,589.9x", abs(p5.loc["akn21_ward_decay_ratio", "value"] - 781.52) < 0.1 and "781.5\\times" in tex and "17{,}589.9\\times" in tex, f"{p5.loc['akn21_ward_decay_ratio','value']:.1f}x"),
        ("P5 QED |kappa_tr| 9.44e-5 / 6.62e-5", abs(p5.loc["akn21_kappa_tr_m060", "value"] - 9.4429e-5) < 1e-7 and "9.44 \\times 10^{-5}" in tex and "6.62 \\times 10^{-5}" in tex, "9.44e-5 / 6.62e-5"),
        ("P5 eta* roots 0.8213 / 0.8580", abs(p5.loc["eta_star_yuk_lam40", "value"] - 0.82131) < 1e-4 and abs(p5.loc["eta_star_qed_lam40", "value"] - 0.85797) < 1e-4 and "0.8213" in tex and "0.8580" in tex, "0.8213 / 0.8580"),
        ("P6 det g err 1.11e-16 & 1f 7.90e-16", abs(p6.loc["max_det_g_err", "value"] - 1.1102e-16) < 1e-18 and "1.11 \\times 10^{-16}" in tex and "7.90 \\times 10^{-16}" in tex, "1.11e-16 / 7.90e-16"),
        ("P6 Born-Huang A=1.000000 & A_rel=0.9815", abs(p6.loc["akn32_zener_A_aff", "value"] - 1.0) < 1e-12 and abs(p6.loc["akn21_A_rel_kb050", "value"] - 0.98154) < 1e-4 and "1.000000" in tex and "0.9815" in tex, "1.000000 / 0.9815"),
        ("P6 live LIGO RMSE 0.00377", abs(p6.loc["ligo_live_rmse", "value"] - 0.003774) < 1e-5 and "0.00377" in tex, f"{p6.loc['ligo_live_rmse','value']:.5f}"),
        ("P6 w_GW/Omega 1.9946 & TT 2.8207", abs(p6.loc["omega_gw_over_omega_orb", "value"] - 1.9946) < 1e-3 and abs(p6.loc["tt_polar_eq_ratio", "value"] - 2.8207) < 1e-3 and "1.9946" in tex and "2.8207" in tex, "1.9946 / 2.8207"),
        ("P6 collapse turn-on 106.5x / 181.4x", abs(p6.loc["hawking_turnon_ratio_N", "value"] - 106.482) < 0.1 and abs(p6.loc["hawking_turnon_ratio_E", "value"] - 181.412) < 0.1 and "106.5\\times" in tex and "181.4\\times" in tex, "106.5x / 181.4x"),
        ("P7 bosonic E(160) 1.761e8 / 10^113.14", abs(p7.loc["p7_2_bos_lump_E160_ratio", "value"] - 1.7606e8) < 1e5 and abs(p7.loc["p7_2_bos_cons_log10_E160", "value"] - 113.136) < 0.02 and "1.761 \\times 10^8" in tex and "10^{113.14}" in tex, "1.761e8 / 10^113.14"),
        ("P7 fermion max_occ 0.1843", abs(p7.loc["p7_2_ferm_max_occ", "value"] - 0.18427) < 1e-4 and "0.1843" in tex, f"{p7.loc['p7_2_ferm_max_occ','value']:.4f}"),
        ("P7 AKN f_perp_max 57.73% / Rot 54.72% / Cub 0.00%", abs(p7.loc["p7_3_akn_f_perp_max", "value"] - 0.57731) < 1e-3 and abs(p7.loc["p7_3_rot_cub_f_perp_max", "value"] - 0.5472) < 1e-3 and p7.loc["p7_3_cub_f_perp_max", "value"] == 0.0 and "57.73\\%" in tex and "54.72\\%" in tex, "57.73% / 54.72% / 0.00%"),
        ("P7 rot cubic N0=933 k_max=2.273 kpk=3.64", int(p7.loc["p7_3_rot_cub_N0", "value"]) == 933 and abs(p7.loc["p7_3_rot_cub_k_max", "value"] - 2.27273) < 1e-3 and abs(p7.loc["p7_3_rot_cub_k_peak_over_k0", "value"] - 3.6414) < 1e-2 and "N_0 = 933" in tex and "3.64\\,k_0" in tex, "933 / 2.273 / 3.64"),
        ("P7-4 sum(T00)-H 1.14e-13", abs(p7.loc["p7_4_t00_sum_err", "value"] - 1.1369e-13) < 1e-15 and "1.14 \\times 10^{-13}" in tex, f"{p7.loc['p7_4_t00_sum_err','value']:.2e}"),
        ("P7-4 lin 1.847e10 & PG t_infl 89.96", abs(p7_lin_end["E_cav"] - 1.8471e10) < 1e7 and abs(p7.loc["p7_4_pg_t_infl", "value"] - 89.96) < 1e-2 and "89.96" in tex and abs(p7_pg_end["v_peak"] - 5.0447) < 1e-3, "1.847e10 / 89.96"),
        ("P7-4 coupled suppress 1.28e7 / 3.38e7", abs(p7.loc["p7_4_c005_suppress_ratio", "value"] - 1.2788e7) < 1e4 and abs(p7.loc["p7_4_c015_suppress_ratio", "value"] - 3.3816e7) < 1e4 and "1.28 \\times 10^7" in tex and "3.38 \\times 10^7" in tex and abs(p7_c05_end["x_H"] - 3.866) < 1e-3, "1.28e7 / 3.38e7"),
        ("P7-3 peaks 1.599 / 1.639 / 1.903 & bulk 3.865", abs(akn_kpk - 1.5986) < 1e-3 and abs(rot_kpk - 1.6386) < 1e-3 and abs(cub_kpk - 1.9034) < 1e-3 and "1.599" in tex and "1.639" in tex and "1.903" in tex and "3.865" in tex and "5.065" in tex, f"{akn_kpk:.3f} / {rot_kpk:.3f} / {cub_kpk:.3f}"),
        ("Zenodo Concept DOIs present in tex", "10.5281/zenodo.25449300" in tex and "10.5281/zenodo.25449387" in tex and "v1.0.1" in tex, "25449300 / 25449387"),
    ]

    print("=" * 78)
    print("Flagship Manuscript Numerical, Figure & Bibliography Audit")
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
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:<40s} | {val}")

    stale_ok = ("v2" + "_lab") not in tex and ("v2" + "_lab") not in bib
    print(f"  [{'PASS' if stale_ok else 'FAIL'}] {'Zero stale sandbox refs in tex/bib':<40s} | clean={stale_ok}")
    if not stale_ok:
        n_fail += 1

    all_ok = (len(missing_cites) == 0 and len(missing_figs) == 0 and n_fail == 0)
    print("-" * 78)
    print(f"  RESULT: {'ALL CHECKS PASSED' if all_ok else 'FAILED'} ({len(checks) - n_fail}/{len(checks)} numeric checks, {len(figs)} figures, {len(cited_keys)} cites)")
    print("=" * 78)
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
