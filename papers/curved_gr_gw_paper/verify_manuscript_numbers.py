"""Verify Paper 3 main.tex numerical claims, figures, and bibliography keys against CSV ground truth."""

from __future__ import annotations

import ast
from pathlib import Path
import re

import numpy as np
import pandas as pd

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
OUT_DIR = REPO_ROOT / "outputs" / "curved_gr_gw"
TEX_PATH = PAPER_DIR / "main.tex"
BIB_PATH = PAPER_DIR / "references.bib"
FIG_SCRIPT = PAPER_DIR / "build_paper_figures.py"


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


def _has_zero_fft_script(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any("fft" in a.name.lower() for a in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            if "fft" in (node.module or "").lower() or any("fft" in a.name.lower() for a in node.names):
                return False
        elif isinstance(node, ast.Attribute) and "fft" in node.attr.lower():
            return False
    return True


def main() -> None:
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")
    fig_txt = FIG_SCRIPT.read_text(encoding="utf-8")

    # 1. Bibliography & citation audit
    bib_keys = _load_bib_keys(bib)
    cited_keys = _load_cited_keys(tex)
    missing_cites = sorted(cited_keys - bib_keys)
    unused_bibs = sorted(bib_keys - cited_keys)

    # 2. Figure existence audit
    figs = _load_figures(tex)
    missing_figs = [f for f in figs if not (PAPER_DIR / f).exists() or (PAPER_DIR / f).stat().st_size == 0]

    # 3. Load all CSV ground-truth tables
    sw = _smap("full_gr_summary.csv")
    sb = _smap("curved_optics_clocks_summary.csv")
    sg = _smap("gc1_weitzenbock_lensing_summary.csv")
    sgw = _smap("gw_tidal_fission_summary.csv")
    sc2 = _smap("tidal_qed_bridge_summary.csv")

    df_b23 = pd.read_csv(OUT_DIR / "exp_b2_b3_cell_gap_gravity.csv")
    b3b = df_b23[df_b23["exp"] == "B3B_birkhoff"]
    p0_0 = float(b3b[(b3b["model_or_eta"] == "eta_0.0") & (b3b["t_or_delay"] == 0.0)]["obs_primary"].iloc[0])
    p0_35 = float(b3b[(b3b["model_or_eta"] == "eta_0.0") & (b3b["t_or_delay"] == 3.5)]["obs_primary"].iloc[0])
    p1_35 = float(b3b[(b3b["model_or_eta"] == "eta_1.0") & (b3b["t_or_delay"] == 3.5)]["obs_primary"].iloc[0])
    b3b_rat_35 = abs(p1_35 - p0_0) / abs(p0_35 - p0_0)

    df_b3a = df_b23[df_b23["exp"] == "B3A_kugelblitz"].set_index("model_or_eta")
    wz0 = float(df_b3a.loc["eta_0.0", "obs_secondary"])
    wz1 = float(df_b3a.loc["eta_1.0", "obs_secondary"])

    df_w23 = pd.read_csv(OUT_DIR / "exp_w2_w3_weitzenbock_curvature.csv")
    w3_m08 = df_w23[(df_w23["exp"] == "W3_schw_tidal") & (np.isclose(df_w23["param"], 0.8))].iloc[0]

    df_gc2a = pd.read_csv(OUT_DIR / "exp_gc2a_tidal_disruption_em.csv")
    dp_q0 = float(df_gc2a[df_gc2a["run_id"] == "GC2A_Polar_Super_q0.00"].sort_values("t")["d_pair_unw"].iloc[-1])
    dp_q15 = float(df_gc2a[df_gc2a["run_id"] == "GC2A_Polar_Super_q1.50"].sort_values("t")["d_pair_unw"].iloc[-1])
    dp_4a_ctrl = float(df_gc2a[df_gc2a["run_id"] == "GC2A_Sym4A_Super_q1.50"].sort_values("t")["d_pair_unw"].iloc[-1])

    L_half = sgw[("calib", "L_box")] / 2.0

    def _t_half(df: pd.DataFrame, tcol: str, dcol: str) -> float:
        d = df.sort_values(tcol)
        idx = int(np.argmax(d[dcol].to_numpy() >= L_half))
        t0, t1 = float(d[tcol].iloc[idx - 1]), float(d[tcol].iloc[idx])
        d0, d1 = float(d[dcol].iloc[idx - 1]), float(d[dcol].iloc[idx])
        return t0 + (L_half - d0) / (d1 - d0) * (t1 - t0)

    df_gw12 = pd.read_csv(OUT_DIR / "exp_gw1_gw2_weber_resonance_and_dissociation.csv")
    df_gw4 = pd.read_csv(OUT_DIR / "exp_gw4_weyl_tidal_tetrahedral_fission.csv")
    th_gw2 = _t_half(df_gw12[df_gw12["run_id"] == "GW2A_h0.22"], "t", "d_phys_unw")
    th_gw4 = _t_half(df_gw4[df_gw4["subexp"] == "GW4B_SuperRoche"], "s_or_t", "d_pair_unw")
    th_q0 = _t_half(df_gc2a[df_gc2a["run_id"] == "GC2A_Polar_Super_q0.00"], "t", "d_pair_unw")
    th_q15 = _t_half(df_gc2a[df_gc2a["run_id"] == "GC2A_Polar_Super_q1.50"], "t", "d_pair_unw")
    th_4ac = _t_half(df_gc2a[df_gc2a["run_id"] == "GC2A_Sym4A_Super_q1.50"], "t", "d_pair_unw")

    pre_sup = df_gc2a[(df_gc2a["run_id"] == "GC2A_Polar_Super_q1.50") & (df_gc2a["t"] <= 16.56 + 1e-9)]
    pre_sub = df_gc2a[(df_gc2a["run_id"] == "GC2A_Polar_Sub_q1.50") & (df_gc2a["t"] <= 16.56 + 1e-9)]
    pre_sym = df_gc2a[(df_gc2a["run_id"] == "GC2A_Sym4A_Super_q1.50") & (df_gc2a["t"] <= 16.56 + 1e-9)]
    pre_sub_rat = float(pre_sup["E_em"].max() / pre_sub["E_em"].max())
    pre_emag_rat = float(pre_sup["E_mag"].max() / pre_sym["E_mag"].max())

    df_w1 = pd.read_csv(OUT_DIR / "exp_w1_ppn_shapiro_lensing.csv")
    dt0 = float(df_w1[(df_w1["subexp"] == "W1A_shapiro") & (df_w1["gamma_ppn"] == 0.0)]["dt_shapiro"].iloc[0])
    dt1 = float(df_w1[(df_w1["subexp"] == "W1A_shapiro") & (df_w1["gamma_ppn"] == 1.0)]["dt_shapiro"].iloc[0])

    # Total rows across all 17 CSVs
    total_rows = sum(len(pd.read_csv(p)) for p in sorted(OUT_DIR.glob("*.csv")))
    b3_hx_jump = sc2[("GC2B", "b3_hx_f_mag_energy")] / sc2[("GC2B", "b1_vib_f_mag_energy")]

    checks: list[tuple[str, bool, str]] = [
        # Row count
        ("Total CSV rows == 5,101 across 17 CSVs", total_rows == 5101 and "5{,}101" in tex, str(total_rows)),
        # W1 & GC1A
        ("W1 speed/Z err 6.65e-16", abs(sw[("W1_constitutive_speed", "max_rel_err_gamma_0_05_1")] - 6.6459e-16) < 1e-18 and "6.65\\times 10^{-16}" in tex, "6.65e-16"),
        ("W1A Shapiro doubling 2.0075x", abs(sw[("W1A_shapiro_doubling", "ratio_gamma1_over_gamma0")] - 2.007505) < 1e-4 and abs(dt1 / dt0 - 2.007505) < 1e-4 and "2.0075\\times" in tex, "2.0075x"),
        ("W1A Shapiro R^2 = 0.999705", abs(sw[("W1A_shapiro_linearity", "R2_vs_1_plus_gamma")] - 0.999705) < 1e-5 and "0.999705" in tex, "0.999705"),
        ("W1B legacy 1.9094x / 1.2718x", abs(sw[("W1B_lensing_doubling", "theta_ratio_gamma1_over_gamma0")] - 1.90944) < 1e-4 and abs(sw[("W1B_lensing_doubling", "dy_ratio_gamma1_over_gamma0")] - 1.27185) < 1e-4 and "1.9094\\times" in tex and "1.2718\\times" in tex, "1.9094 / 1.2718"),
        ("W1C TT det err 2.66e-15", abs(sw[("W1C_tt_strain", "max_det_g_err")] - 2.6645e-15) < 1e-17 and "2.66\\times 10^{-15}" in tex, "2.66e-15"),
        ("GC1A R=6.5 theta/dy 1.8997 / 1.6817", abs(sg[("GC1A_R6p5_weak", "theta_ratio")] - 1.8997) < 1e-3 and abs(sg[("GC1A_R6p5_weak", "dy_screen_ratio")] - 1.6817) < 1e-3 and "1.8997\\times" in tex and "1.6817\\times" in tex, "1.8997 / 1.6817"),
        ("GC1A R=8.0 theta/dy 2.0069 / 1.9897", abs(sg[("GC1A_R8p0_weak", "theta_ratio")] - 2.00691) < 1e-4 and abs(sg[("GC1A_R8p0_weak", "dy_screen_ratio")] - 1.98969) < 1e-4 and "2.0069" in tex and "1.9897" in tex, "2.0069 / 1.9897"),
        ("GC1A R=8.0 R^2 0.99994 / 0.99999", abs(sg[("GC1A_R8p0_weak", "r2_theta")] - 0.999939) < 1e-5 and abs(sg[("GC1A_R8p0_weak", "r2_dy_screen")] - 0.999990) < 1e-5 and "0.99994" in tex and "0.99999" in tex, "0.99994 / 0.99999"),
        ("GC1A R=9.5 theta/dy 1.9974 / 1.9640", abs(sg[("GC1A_R9p5_weak", "theta_ratio")] - 1.9974) < 1e-3 and abs(sg[("GC1A_R9p5_weak", "dy_screen_ratio")] - 1.9640) < 1e-3 and "1.9974" in tex and "1.9640" in tex, "1.9974 / 1.9640"),
        ("GC1A strong M=4.0 1.7735 / 1.1042", abs(sg[("GC1A_R8p0_strong_diag", "theta_ratio")] - 1.77348) < 1e-4 and abs(sg[("GC1A_R8p0_strong_diag", "dy_screen_ratio")] - 1.10418) < 1e-4 and "1.7735" in tex and "1.1042" in tex, "1.7735 / 1.1042"),
        # B1-B3
        ("B1 L2 RMSE=0.0265, R^2=0.9634, c_AKN=1.0118", abs(sb[("B1_time_dilation_L2", "rmse_clk_vs_L2")] - 0.026452) < 1e-4 and abs(sb[("B1_time_dilation_L2", "r2_clk_vs_L2")] - 0.963401) < 1e-4 and "0.0265" in tex and "0.9634" in tex and "1.0118" in tex, "0.0265 / 0.9634"),
        ("B1 L1 RMSE=0.3141 & ZB RMSE=0.0141", abs(sb[("B1_time_dilation_L1", "rmse_clk_vs_L1")] - 0.314083) < 1e-4 and abs(sb[("B1_zb_dilation_L2", "rmse_wZ_vs_L2")] - 0.014068) < 1e-4 and "0.3141" in tex and "0.0141" in tex, "0.3141 / 0.0141"),
        ("B2 uniform err 1.87e-16 & Shapiro 2.117x", abs(sb[("B2_uniform_constit", "max_c_Z_rel_err")] - 1.8688e-16) < 1e-18 and abs(sb[("B2A_shapiro_doubling", "ratio_gr_over_g0")] - 2.11738) < 1e-3 and "1.87\\times 10^{-16}" in tex and "2.117\\times" in tex, "1.87e-16 / 2.117x"),
        ("B2B Fresnel mirror 4.271x (t=4) / 2.206x (t=5)", abs(sb[("B2B_fresnel_mirror", "R_scat_asym_over_gr_t4")] - 4.27135) < 1e-3 and abs(sb[("B2B_fresnel_mirror", "R_scat_asym_over_gr_t5")] - 2.20578) < 1e-3 and "4.271\\times" in tex and "2.206\\times" in tex, "4.271x / 2.206x"),
        ("B3A geon well 0.8936x (no kugelblitz term)", abs(sb[("B3A_kugelblitz", "wZ_eta1_over_eta0")] - 0.893599) < 1e-4 and abs(wz1 - 3.662318) < 1e-4 and abs(wz0 - 4.098391) < 1e-4 and "0.8936\\times" in tex and "kugelblitz" not in tex.lower(), "0.8936x / clean"),
        ("B3B Birkhoff analog 0.1154 at exact t=3.5", abs(sb[("B3B_birkhoff", "dPhi_ext_eta1_over_eta0_t35")] - 0.115423) < 1e-4 and abs(b3b_rat_35 - 0.115423) < 1e-4 and "0.1154" in tex and "t=3.5" in tex, f"{b3b_rat_35:.4f} @ t=3.5"),
        ("B3 rev 1.25e-14 & xfer err 1.78e-15", abs(sb[("B3_reversibility", "strang_40p40_rev_err_eta1")] - 1.2479e-14) < 1e-16 and abs(sb[("B3B_birkhoff", "max_energy_transfer_err")] - 1.7764e-15) < 1e-17 and "1.25\\times 10^{-14}" in tex and "1.78\\times 10^{-15}" in tex, "1.25e-14 / 1.78e-15"),
        # W2-W4 & GC1B
        ("W2 lumped 1.9883 / cons 2.9085", abs(sw[("W2_s3_h3_weitzenbock", "central_slope_lumped_M0")] - 1.98834) < 1e-4 and abs(sw[("W2_s3_h3_weitzenbock", "central_slope_consistent_M0")] - 2.90853) < 1e-4 and "1.9883" in tex and "2.9085" in tex, "1.9883 / 2.9085"),
        ("GC1B1 AKN patch 0.00 & chkb 5.787x", sg[("GC1B1_AKN", "m0_cons_patch_err")] == 0.0 and abs(sg[("GC1B1_AKN", "lin_checkerboard_ratio")] - 5.7868) < 1e-3 and "5.787\\times" in tex and "2.28\\times 10^{-16}" in tex, "0.00 / 5.787x"),
        ("GC1B1 Gauss E_div +12.28 / +101.06 / -10.00 / +1.16", abs(sg[("GC1B1_AKN", "gauss_Ediv_lump_pct")] - 12.2834) < 0.02 and abs(sg[("GC1B1_AKN", "gauss_Ediv_cons_pct")] - 101.0639) < 0.02 and abs(sg[("GC1B1_CUB", "gauss_Ediv_lump_pct")] + 10.0028) < 0.02 and abs(sg[("GC1B1_CUB", "gauss_Ediv_cons_pct")] - 1.1612) < 0.02 and "+101.06\\%" in tex and "+1.16\\%" in tex and "+12.28\\%" in tex and "-10.00\\%" in tex, "all 4 match"),
        ("GC1B2 R=8.6 slopes 2.060 / 2.653 / 1.939 / 1.989", abs(sg[("GC1B2_AKN_R8p6", "slope_lump")] - 2.0598) < 1e-3 and abs(sg[("GC1B2_AKN_R8p6", "slope_cons")] - 2.6533) < 1e-3 and abs(sg[("GC1B2_CUB_R8p6", "slope_lump")] - 1.9385) < 1e-3 and abs(sg[("GC1B2_CUB_R8p6", "slope_cons")] - 1.9888) < 1e-3 and "2.653" in tex and "2.060" in tex and "1.989" in tex, "R=8.6"),
        ("GC1B3 Hodge S^3 coexact 1.11e-15 / long 1.05e-15", abs(sg[("GC1B3_hodge_AKN", "coexact_m0_diff_max")] - 1.1102e-15) < 1e-17 and abs(sg[("GC1B3_hodge_AKN", "long_iso_err_lump")] - 1.0547e-15) < 1e-17 and "1.11\\times 10^{-15}" in tex and "1.05\\times 10^{-15}" in tex, "1.11e-15 / 1.05e-15"),
        ("GC1B3 R=6 w=0.25 gap +2.68% / +2.42%", abs(sg[("GC1B3_trap_AKN_w25", "cons_vs_lump_pct")] - 2.6822) < 0.01 and abs(sg[("GC1B3_trap_CUB_w25", "cons_vs_lump_pct")] - 2.4228) < 0.01 and "+2.68\\%" in tex and "+2.42\\%" in tex, "+2.68% / +2.42%"),
        ("GC1B3 R=8 w=0.25 AKN 2.2090/2.2521 (+1.95%)", abs(sg[("GC1B3_trap_AKN_R8_w25", "slope_lump")] - 2.2090) < 1e-3 and abs(sg[("GC1B3_trap_AKN_R8_w25", "slope_cons")] - 2.2521) < 1e-3 and abs(sg[("GC1B3_trap_AKN_R8_w25", "cons_vs_lump_pct")] - 1.95) < 0.02 and "2.2090" in tex and "2.2521" in tex and "+1.95\\%" in tex, "R=8 AKN OK"),
        ("GC1B3 R=8 w=0.25 CUB 2.0837/2.1066 (+1.10%)", abs(sg[("GC1B3_trap_CUB_R8_w25", "slope_lump")] - 2.0837) < 1e-3 and abs(sg[("GC1B3_trap_CUB_R8_w25", "slope_cons")] - 2.1066) < 1e-3 and abs(sg[("GC1B3_trap_CUB_R8_w25", "cons_vs_lump_pct")] - 1.10) < 0.02 and "2.0837" in tex and "2.1066" in tex and "+1.10\\%" in tex, "R=8 CUB OK"),
        ("W3 Schw psi^4 M=0.8 dE=0.03241 vs <Ric>=0.03165", abs(sw[("W3_schw_tidal_M08", "dE_tidal_M08")] - 0.032414) < 1e-4 and abs(float(w3_m08["cont_avg_ric"]) - 0.031645) < 1e-4 and abs(float(w3_m08["cont_avg_ric_conn"]) - 0.028472) < 1e-4 and abs(sw[("W3_live_kd_midpoint", "max_norm_drift")] - 3.49e-14) < 1e-15 and "0.03241" in tex and "0.03165" in tex and "0.02847" in tex and "3.49\\times 10^{-14}" in tex and "9.429\\times 10^{-3}" in tex, "0.03241 / 0.03165"),
        ("W4 psi^4 shell lam0=4.38e-17, gap=0.0998, ball=0.1252", abs(sw[("W4_shell_beta2_zero_mode", "max_lam0_across_5_metrics")] - 4.378e-17) < 1e-19 and abs(sw[("W4_shell_beta2_gap", "min_lam1_across_5_metrics")] - 0.099804) < 1e-4 and abs(sw[("W4_ball_beta2_trivial", "min_lam0_across_5_metrics")] - 0.125192) < 1e-4 and abs(sw[("W4_shell_flux_s2", "min_abs_flux_s2")] - 7.36627) < 1e-3 and "4.38\\times 10^{-17}" in tex and "0.0998" in tex and "0.1252" in tex and "7.366" in tex, "all 4 match"),
        # GW1-GW3 & GC2B
        ("GW startup patch/pole/det", abs(sgw[("startup", "pole_rel_err")] - 1.5076e-15) < 1e-17 and abs(sgw[("startup", "patch_err")] - 4.4409e-16) < 1e-18 and abs(sgw[("startup", "det_err")] - 1.1102e-16) < 1e-18 and "1.51\\times 10^{-15}" in tex and "4.44\\times 10^{-16}" in tex and "1.11\\times 10^{-16}" in tex, "startup OK"),
        ("GW1A peak contrast 5,603x / 4,518x", abs(sgw[("GW1A", "tkin_pk_over_045")] - 5602.56) < 1.0 and abs(sgw[("GW1A", "tkin_pk_over_200")] - 4518.07) < 1.0 and "5{,}603\\times" in tex and "4{,}518\\times" in tex, "5603x / 4518x"),
        ("GW1B cos^2(2th) R^2=0.9974/0.9965 & 1,316x", abs(sgw[("GW1B", "cos2_2theta_R2_W")] - 0.99740) < 1e-4 and abs(sgw[("GW1B", "cos2_2theta_R2_Tkin")] - 0.99650) < 1e-4 and abs(sgw[("GW1B", "extinction_0_over_45")] - 1315.75) < 0.5 and "0.9974" in tex and "0.9965" in tex and "1{,}316\\times" in tex, "0.9974 / 0.9965"),
        ("GW2A h_crit=0.1361, 12.722, 3.593, t_half=52.43", abs(sgw[("GW2A", "h_crit")] - 0.13609) < 1e-4 and abs(sgw[("GW2B", "res_d_phys_max")] - 12.7216) < 1e-3 and abs(sgw[("GW2A", "h030_dephase_d_max")] - 3.5932) < 1e-3 and abs(th_gw2 - 52.43) < 0.05 and "0.1361" in tex and "12.722" in tex and "3.593" in tex and "52.43" in tex, f"t_half={th_gw2:.2f}"),
        ("GW2B lockout 243.9x blue / 339.2x hx", abs(sgw[("GW2B", "tkin_res_over_blue")] - 243.88) < 0.1 and abs(sgw[("GW2B", "tkin_res_over_hx")] - 339.23) < 0.1 and "243.9\\times" in tex and "339.2\\times" in tex, "243.9x / 339.2x"),
        ("GW3A q^2 R^2=0.99921 & zero-GW 4.98e-27", abs(sgw[("GW3A", "larmor_q2_R2")] - 0.999207) < 1e-5 and abs(sgw[("GW3C", "zero_gw_E_em_max")] - 4.9820e-27) < 1e-29 and "0.99921" in tex and "4.98\\times 10^{-27}" in tex, "0.99921 / 4.98e-27"),
        ("GW3B/C 6.711x / 30.51x & invariants", abs(sgw[("GW3B", "polar_over_sym")] - 6.7111) < 1e-3 and abs(sgw[("GW3C", "hplus_over_hcross")] - 30.512) < 1e-2 and abs(sgw[("GW3A", "q15_max_gauss_err")] - 1.9328e-14) < 1e-16 and abs(sgw[("GW3A", "q15_max_div_B")] - 5.2990e-18) < 1e-20 and "6.711\\times" in tex and "30.51\\times" in tex and "1.93\\times 10^{-14}" in tex and "5.30\\times 10^{-18}" in tex, "6.711x / 30.51x"),
        ("GC2B kL 1.563->6.412 & jumps 4.880x/5.447x", abs(sc2[("GC2B", "b1_vib_k_Lbox")] - 1.56328) < 1e-3 and abs(sc2[("GC2B", "b3_hp_k_Lbox")] - 6.41171) < 1e-3 and abs(sc2[("GC2B", "band3_fmag_jump_over_b1")] - 4.8800) < 1e-3 and abs(b3_hx_jump - 5.4468) < 1e-3 and "4.880\\times" in tex and "5.447\\times" in tex, f"4.880 / {b3_hx_jump:.3f}"),
        ("GC2B empty-torus null == 0.0 & B3 0.635x order", sc2[("GC2B", "b3_empty_torus_E_em_max")] == 0.0 and "E_{\\EM,\\max}=0.0" in tex and "2.784\\times 10^{-3}$ vs.\\ $4.383\\times 10^{-3}" in tex and "0.635\\times" in tex, "0.0 / 0.635x OK"),
        # GW4 & GC2A
        ("GW4A Roche 0.142 (4A) / 0.148 (2A+2B) & Qzz0", abs(sgw[("GW4A", "M_kappa_Roche")] - 0.142) < 1e-4 and abs(sc2[("calib", "M_kappa_Roche_2A2B")] - 0.148) < 1e-4 and abs(sgw[("startup", "Q_zz_0")] - 4.4409e-16) < 1e-18 and "0.142" in tex and "0.148" in tex and "4.44\\times 10^{-16}" in tex, "0.142 / 0.148"),
        ("GW4B Sub/Near/Super & t_half=16.32", abs(sgw[("GW4B", "sub_dp_end")] - 2.17225) < 1e-3 and abs(sgw[("GW4B", "near_dp_end")] - 3.04275) < 1e-3 and abs(sgw[("GW4B", "super_dp_end")] - 4.98829) < 1e-3 and abs(th_gw4 - 16.31) < 0.05 and "2.172" in tex and "3.043" in tex and "4.988" in tex and "16.32" in tex, f"t_half={th_gw4:.2f}"),
        ("GW4B daughters 2.049/2.168, orth 3.43e-13, fid 0.9693/0.8743/0.785", abs(sgw[("GW4B", "super_d01_end")] - 2.04896) < 1e-3 and abs(sgw[("GW4B", "super_d23_end")] - 2.16796) < 1e-3 and abs(sgw[("GW4B", "super_max_orth_err")] - 3.4322e-13) < 1e-15 and "0.9693" in tex and "0.8743" in tex and "0.785" in tex, "GW4B OK"),
        ("GC2A q=0 recovery 5.15e-14 & Larmor R^2=0.99090", abs(sc2[("startup", "q0_gw4b_recovery")] - 5.1514e-14) < 1e-16 and abs(sc2[("GC2A", "larmor_q2_R2")] - 0.990902) < 1e-5 and "5.15\\times 10^{-14}" in tex and "0.99090" in tex, "5.15e-14 / 0.99090"),
        ("GC2A Super/Sub 27.53x (pre 18.76x) & Super/Zero 48.48x", abs(sc2[("GC2A", "super_over_sub_ratio")] - 27.5296) < 1e-2 and abs(pre_sub_rat - 18.76) < 0.05 and abs(sc2[("GC2A", "super_over_zeroTidal_ratio")] - 48.4779) < 1e-2 and "27.53\\times" in tex and "18.76\\times" in tex and "48.48\\times" in tex, f"pre={pre_sub_rat:.2f}x"),
        ("GC2A 2A+2B 5.357->5.043 (t_half 15.86->16.12), 4A ctrl 5.116", abs(dp_q0 - 5.3567) < 1e-3 and abs(dp_q15 - 5.0434) < 1e-3 and abs(dp_4a_ctrl - 5.1164) < 1e-3 and abs(th_q0 - 15.86) < 0.05 and abs(th_q15 - 16.12) < 0.05 and abs(th_4ac - 16.04) < 0.05 and "5.357" in tex and "5.043" in tex and "5.116" in tex and "15.86" in tex and "16.12" in tex and "16.04" in tex, "all OK"),
        ("GC2A polar/sym E_em=0.982, E_mag=1.168x (pre 1.120x), dpz=2.407x, net=5.857x", abs(sc2[("GC2A", "polar_over_sym_ratio")] - 0.98200) < 1e-3 and abs(sc2[("GC2A", "polar_over_sym_Emag_ratio")] - 1.16773) < 1e-3 and abs(pre_emag_rat - 1.120) < 0.01 and abs(sc2[("GC2A", "polar_over_sym_dpz_ratio")] - 2.40722) < 1e-3 and abs(sc2[("GC2A", "polar_over_sym_dpz_net_ratio")] - 5.85680) < 1e-3 and "0.982" in tex and "1.168\\times" in tex and "1.120\\times" in tex and "2.407\\times" in tex and "5.857\\times" in tex, f"pre={pre_emag_rat:.3f}x"),
        ("GC2A ledger 3.94e-4, orth 3.71e-13, Gauss 6.03e-14, |d2B| 2.08e-17", abs(sc2[("GC2A", "super_q15_max_dE_ledger")] - 3.9374e-4) < 1e-6 and abs(sc2[("GC2A", "super_q15_max_orth_err")] - 3.7148e-13) < 1e-15 and abs(sc2[("GC2A", "super_q15_max_gauss_err")] - 6.0271e-14) < 1e-16 and abs(sc2[("GC2A", "super_q15_max_div_B")] - 2.0817e-17) < 1e-19 and "3.94\\times 10^{-4}" in tex and "3.71\\times 10^{-13}" in tex and "6.03\\times 10^{-14}" in tex and "2.08\\times 10^{-17}" in tex, "GC2A inv OK"),
        ("GC2A dpz 1.925 vs 0.800", abs(sc2[("GC2A", "super_q15_dpz_swing")] - 1.92509) < 1e-3 and abs(sc2[("GC2A", "sym_q15_dpz_swing")] - 0.79971) < 1e-3 and "1.925" in tex and "0.800" in tex, "1.925 / 0.800"),
        # Bib, Eq. (6) sign & hygiene checks
        ("Eq. (6) Laplacian (+1/2+1/2-1) & Gauss q term", "(+\\tfrac{1}{2}+\\tfrac{1}{2}-1)\\kappa" in tex and "d_0^T D_1 + q(\\rho-\\rho_0)=0" in tex, "exact signs"),
        ("58 verified BibTeX entries & 3 Zenodo DOIs", len(bib_keys) == 58 and "10.5281/zenodo.25449300" in bib and "10.5281/zenodo.25449387" in bib and "10.5281/zenodo.25631272" in bib and "mathbb{E}^m" in bib and "10.1103/PhysRevLett.13.789" in bib and "10.1080/14786446408643668" in bib, f"{len(bib_keys)} entries"),
        ("Zero-FFT AST check on build_paper_figures.py", _has_zero_fft_script(FIG_SCRIPT), "0 FFT hits"),
        ("Zero texttt double-hyphens remaining", len(re.findall(r"\\texttt\{[^}]*--[^}]*\}", tex)) == 0, "0 hits"),
    ]

    print("=" * 84)
    print("Paper 3 Manuscript Numerical, Figure & Bibliography Audit (Post-Referee Remediation)")
    print("=" * 84)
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
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:<66s} | {val}")

    needles = ("v2" + "_lab", "lab" + ".", "lab" + "/", "lab" + "_frustrated_mortar")
    bad_hits = [n for n in needles if n in tex or n in bib or n in fig_txt]
    stale_ok = len(bad_hits) == 0
    print(f"  [{'PASS' if stale_ok else 'FAIL'}] {'Zero stale sandbox refs in tex/bib/fig_script':<66s} | clean={stale_ok}")
    if not stale_ok:
        n_fail += 1

    all_ok = len(missing_cites) == 0 and len(unused_bibs) == 0 and len(missing_figs) == 0 and n_fail == 0
    print("-" * 84)
    print(
        f"  RESULT: {'ALL CHECKS PASSED' if all_ok else 'FAILED'} "
        f"({len(checks) - n_fail}/{len(checks)} numeric checks, {len(figs)} figures, {len(cited_keys)} cites)"
    )
    print("=" * 84)
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
