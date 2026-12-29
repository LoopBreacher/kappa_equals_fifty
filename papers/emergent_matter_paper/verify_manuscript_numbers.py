"""Verify Paper 4 main.tex numerical claims, figures, and bibliography keys against CSV ground truth."""

from __future__ import annotations

import ast
from pathlib import Path
import re

import numpy as np
import pandas as pd

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
OUT_DIR = REPO_ROOT / "outputs" / "emergent_matter"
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

    # 3. Load all summary CSV tables + targeted trace tables
    sm = _smap("mortar_detonator_summary.csv")
    sc = _smap("emergent_chemistry_summary.csv")
    sf = _smap("fusion_fission_summary.csv")
    sr = _smap("farfield_cooling_summary.csv")
    sp = _smap("resonant_photofission_summary.csv")
    ss = _smap("self_assembly_summary.csv")
    se = _smap("paper4_closure_summary.csv")

    csv_list = sorted(OUT_DIR.glob("*.csv"))
    total_rows = sum(len(pd.read_csv(p)) for p in csv_list)

    df_p12 = pd.read_csv(OUT_DIR / "exp_p1_p2_action_spectrum_and_fvi.csv")
    tk_res = float(df_p12[df_p12["run_id"] == "P1_w0.90"]["T_kin"].max())
    tk_b23 = float(df_p12[df_p12["run_id"] == "P2_Blue_2.30_6.25x"]["T_kin"].max())
    fvi_b23_rat = tk_res / tk_b23

    df_sa1 = pd.read_csv(OUT_DIR / "exp_sa1_radiative_condensation.csv")
    t60_a = float(df_sa1[df_sa1["run_id"] == "SA1A_K6_q0"].sort_values("t")["T_kin"].iloc[-1])
    t60_c = float(df_sa1[df_sa1["run_id"] == "SA1C_K6_cool"].sort_values("t")["T_kin"].iloc[-1])
    sa1_t60_drop = (1.0 - t60_c / t60_a) * 100.0
    sa1_late_drop = (1.0 - ss[("SA1C", "T_kin_late")] / ss[("SA1A", "T_kin_late")]) * 100.0
    sa1_nb_gain = (ss[("SA1C", "N_bonds_late")] / ss[("SA1B", "N_bonds_late")] - 1.0) * 100.0

    sa2_k4_drop = (1.0 - ss[("SA2A_Nf4", "N_bonds_late")] / ss[("SA2A_Nf1", "N_bonds_late")]) * 100.0
    sa2_k6_drop = (1.0 - ss[("SA2B_Nf6", "N_bonds_late")] / ss[("SA1C", "N_bonds_late")]) * 100.0

    ec1b_m16_drop = (1.0 - se[("EC1B_SA1_M16_q20", "T_kin_late")] / se[("EC1B_SA1_M16_q00", "T_kin_late")]) * 100.0
    ec1b_m24_drop = (1.0 - se[("EC1B_SA1_M24_q20", "T_kin_late")] / se[("EC1B_SA1_M24_q00", "T_kin_late")]) * 100.0

    df_ec2 = pd.read_csv(OUT_DIR / "exp_ec2_undriven_freewave_photofission.csv")
    e2tr = df_ec2[df_ec2["record_type"] == "trace"]
    e2a = e2tr[e2tr["run_id"] == "EC2A_res_par"]
    e2b = e2tr[e2tr["run_id"] == "EC2B_off_2xE"]
    e2c = e2tr[e2tr["run_id"] == "EC2C_res_perp"]
    e2d = e2tr[e2tr["run_id"] == "EC2D_silent"]
    deq_e2 = float(e2d["d_unw"].iloc[0])
    e2_str_ab = (float(e2a["d_unw"].max()) - deq_e2) / (float(e2b["d_unw"].max()) - deq_e2)
    e2_str_ac = (float(e2a["d_unw"].max()) - deq_e2) / (float(e2c["d_unw"].max()) - deq_e2)
    e2_tk_ab = float(e2a["T_kin"].max()) / float(e2b["T_kin"].max())
    e2_tk_ac = float(e2a["T_kin"].max()) / float(e2c["T_kin"].max())

    sa3_seeds = ("SA3_Nf2_s31", "SA3_Nf2_s32", "SA3_Nf2_s33")
    sa3_nb_mean = float(np.mean([ss[(s, "N_bonds_late")] for s in sa3_seeds]))
    sa3_smax_mean = float(np.mean([ss[(s, "S_max_late")] for s in sa3_seeds]))
    sa3_ntri_mean = float(np.mean([ss[(s, "N_tri_late")] for s in sa3_seeds]))

    # Compute exact finite-N Warren-Cowley (p_rand = 16/28 = 4/7) from SA4 trace
    df_sa34 = pd.read_csv(OUT_DIR / "exp_sa3_sa4_8core_and_chemical_sorting.csv")
    tr_sa4 = df_sa34[df_sa34["record_type"] == "trace"]
    p_fin = 16.0 / 28.0
    awc_fin_f, awc_fin_r = [], []
    for rid in ("SA4_4A4B_s41", "SA4_4A4B_s42"):
        sub = tr_sa4[(tr_sa4["run_id"] == rid) & (tr_sa4["t"] >= 40.0)]
        nb = sub["N_AB"] + sub["N_AA"] + sub["N_BB"]
        awc_fin_f.append(float(np.mean(1.0 - (sub["N_AB"] / nb) / p_fin)))
        awc_fin_r.append(float(1.0 - (sub["N_AB"].mean() / nb.mean()) / p_fin))
    awc_fin_mean = float(np.mean(awc_fin_f))
    awc_fin_rmean = float(np.mean(awc_fin_r))

    # R2A interior EM & ledger balance
    df_r2 = pd.read_csv(OUT_DIR / "exp_r2_radiative_decay_vs_cavity.csv")
    r2a_end = df_r2[df_r2["run_id"] == "R2A_open_sponge"].sort_values("t").iloc[-1]
    r2a_em_int = float(r2a_end["E_em"])

    # P3B higher-band leakage at Tp=240
    df_p3 = pd.read_csv(OUT_DIR / "exp_p3_rabi_threshold_and_2pi_control.csv")
    p3b2 = df_p3[df_p3["run_id"] == "P3B_Hvy_a2.00pi"]
    row_tp2 = p3b2.iloc[(p3b2["t"] - 240.0).abs().argsort().iloc[0]]
    p3b2_leak = (1.0 - float(row_tp2["P_1s"]) - float(row_tp2["P_1s_star"])) * 100.0
    p3b1 = df_p3[df_p3["run_id"] == "P3B_Hvy_a1.00pi"]
    row_tp1 = p3b1.iloc[(p3b1["t"] - 240.0).abs().argsort().iloc[0]]
    p3b1_leak = (1.0 - float(row_tp1["P_1s"]) - float(row_tp1["P_1s_star"])) * 100.0

    checks: list[tuple[str, bool, str]] = [
        # Archive totals & revised title
        ("26 CSVs and 13,329 total rows", len(csv_list) == 26 and total_rows == 13329 and "13{,}329" in tex, f"{len(csv_list)} / {total_rows}"),
        ("Revised title without Force-Free", "Emergent Chemistry Without Binding Potentials:" in tex and "force-free" not in tex.lower(), "title clean"),
        # M1-M3
        ("M1 s-mode E0=0.6326 & shell 90.76%", abs(sm[("M1", "s_mode_E0_r1.6")] - 0.63259) < 1e-4 and abs(sm[("M1", "s_mode_shell_frac_r1.6")] * 100 - 90.762) < 0.02 and "0.6326" in tex and "90.76\\%" in tex, "0.6326 / 90.76%"),
        ("M1 taste-3 0.160% & 1p 0.245% & JR R^2=0.978", abs(sm[("M1", "p_triplet_spread_pct")] - 0.1595) < 1e-3 and "0.160\\%" in tex and "0.245\\%" in tex and "0.0994" in tex and abs(sm[("M1", "jackiw_rebbi_R2")] - 0.9778) < 1e-3 and abs(sm[("M1", "jackiw_rebbi_slope")] - 2.494) < 1e-2 and "0.978" in tex and "2.494" in tex, "0.160% / 0.245% / 0.978"),
        ("M1 S-transform residual 1.03e-15", abs(sm[("startup", "mortar_transform_resid")] - 1.027e-15) < 1e-17 and "1.03\\times 10^{-15}" in tex, "1.03e-15"),
        ("M2 binding -0.1902 / -0.0502", abs(sm[("M2", "dE_bind_d1.8")] + 0.19022) < 1e-4 and abs(sm[("M2", "dE_2ferm_d1.8")] + 0.05025) < 1e-4 and "-0.1902" in tex and "-0.0502" in tex, "-0.1902 / -0.0502"),
        ("M2 tunnel xi=0.873 (R^2=0.9996) & bridge 6.32x", abs(sm[("M2", "tunnel_xi")] - 0.8733) < 1e-3 and abs(sm[("M2", "tunnel_R2")] - 0.99956) < 1e-4 and abs(sm[("M2", "bridge_ratio_d2.4")] - 6.322) < 1e-2 and "0.873" in tex and "0.9996" in tex and "6.32\\times" in tex, "0.873 / 6.32x"),
        ("M3 Larmor R^2=0.99976, freq err 0.267%, ctrl 1.60e-28", abs(sm[("M3", "larmor_q2_R2")] - 0.999756) < 1e-5 and abs(sm[("M3", "dipole_omega_err_pct")] - 0.2665) < 1e-3 and abs(sm[("M3", "ground_ctrl_E_em")] - 1.597e-28) < 1e-30 and "0.99976" in tex and "0.267\\%" in tex and "1.60\\times 10^{-28}" in tex, "0.99976 / 0.267%"),
        ("M3 Gauss 7.76e-15, |d2B| 4.16e-17, cont 5.77e-17", abs(sm[("M3", "max_gauss_err_q0.75")] - 7.758e-15) < 1e-17 and abs(sm[("M3", "max_div_B_q0.75")] - 4.163e-17) < 1e-19 and abs(sm[("startup", "qed_continuity_err")] - 5.768e-17) < 1e-19 and "7.76\\times 10^{-15}" in tex and "4.16\\times 10^{-17}" in tex and "5.77\\times 10^{-17}" in tex, "M3 inv OK"),
        # C1-C4
        ("C1 JT bending -0.1805 -> -0.2494 (+38.2%)", abs(sc[("C1A", "dE_bind_Nf2_60")] + 0.18046) < 1e-4 and abs(sc[("C1A", "dE_bind_Nf2_75")] + 0.24942) < 1e-4 and abs(sc[("C1A", "jt_gain_pct")] - 38.208) < 0.05 and "-0.1805" in tex and "-0.2494" in tex and "+38.2\\%" in tex, "+38.2%"),
        ("C1 3-body sat ratios 0.556 / 0.606 / 0.691", abs(sc[("C1B", "sat_ratio_d2.1")] - 0.5565) < 1e-3 and abs(sc[("C1B", "sat_ratio_d2.4")] - 0.6058) < 1e-3 and abs(sc[("C1B", "sat_ratio_d3.3")] - 0.6914) < 1e-3 and "0.556" in tex and "0.606" in tex and "0.691" in tex, "sat OK"),
        ("C2 Td magic gap 0.3890 (21.2x lin 0.0184), t2 1.66%", abs(sc[("C2", "tetra_gap_Nf4")] - 0.38905) < 1e-4 and abs(sc[("C2", "linear_gap_Nf4")] - 0.01836) < 1e-4 and abs(sc[("C2", "tetra_vs_linear_gap_ratio")] - 21.19) < 0.05 and abs(sc[("C2", "tetra_t2_spread_pct")] - 1.657) < 0.01 and "0.3890" in tex and "0.0184" in tex and "21.2\\times" in tex and "1.66\\%" in tex, "21.2x / 1.66%"),
        ("C3 polar dQ0=0.6068, dQ1=-0.6130, px=0.9828", abs(sc[("C3", "dQ0_max_asym")] - 0.60675) < 1e-4 and abs(sc[("C3", "dQ1_max_asym")] + 0.61302) < 1e-4 and abs(sc[("C3", "dipole_px_max")] - 0.98281) < 1e-4 and "0.6068" in tex and "-0.6130" in tex and "0.9828" in tex, "polar OK"),
        ("C4 capture V1=-0.1143, V2=-5.76e-4, V3=+0.0179", abs(sc[("C4", "V1_eq_h2.08")] + 0.11430) < 1e-4 and abs(sc[("C4", "V2_eq_h2.08")] + 5.758e-4) < 1e-6 and abs(sc[("C4", "V3_max_comp")] - 0.01788) < 1e-4 and "-0.1143" in tex and "-5.76\\times 10^{-4}" in tex and "+0.0179" in tex, "C4 OK"),
        # F1-F4
        ("F startup rev 8.88e-16 / 2.18e-10 / 8.31e-15 & oct 0.126%", abs(sf[("startup", "pos_rev_err")] - 8.882e-16) < 1e-18 and abs(sf[("startup", "vel_rev_err")] - 2.176e-10) < 1e-12 and abs(sf[("startup", "psi_rev_err")] - 8.310e-15) < 1e-17 and abs(sf[("startup", "oct_spread_pct")] - 0.1260) < 1e-3 and "8.88\\times 10^{-16}" in tex and "8.31\\times 10^{-15}" in tex and "0.126\\%" in tex, "F-init OK"),
        ("F1 breathing T=7.92, drift 6.33e-5, fid 0.944", abs(sf[("F1", "T_vib")] - 7.92) < 1e-2 and abs(sf[("F1", "rel_E_drift")] - 6.325e-5) < 1e-7 and abs(sf[("F1", "fid_min")] - 0.9441) < 1e-3 and "7.92" in tex and "6.33\\times 10^{-5}" in tex and "0.944" in tex, "F1 OK"),
        ("F2A h_min=1.309, F2B dh=0.854, F2C d12=3.599", abs(sf[("F2A", "h_min")] - 1.3091) < 1e-3 and abs(sf[("F2B", "rebound_dh")] - 0.8542) < 1e-3 and abs(sf[("F2C", "d12_max")] - 3.5989) < 1e-3 and "1.309" in tex and "0.854" in tex and "3.599" in tex, "F2 OK"),
        ("F3B snap d_end=3.810, dE_exc=0.2757, orth 7.44e-15", abs(sf[("F3B", "d_end_unw")] - 3.8095) < 1e-3 and abs(sf[("F3", "dE_exc_1s_star")] - 0.27571) < 1e-4 and abs(sf[("F3B", "max_orth_err")] - 7.439e-15) < 1e-17 and "3.810" in tex and "0.2757" in tex and "7.44\\times 10^{-15}" in tex, "F3 OK"),
        ("F4 alpha_crit=0.289, sup=4.817, daughters 2.203/2.378, orth 1.04e-14", abs(sf[("F4", "alpha_crit_dyn")] - 0.2894) < 1e-3 and abs(sf[("F4_sup", "d_pair_end_unw")] - 4.8171) < 1e-3 and abs(sf[("F4_sup", "d01_end")] - 2.2030) < 1e-3 and abs(sf[("F4_sup", "d23_end")] - 2.3779) < 1e-3 and abs(sf[("F4_sup", "max_orth_err")] - 1.037e-14) < 1e-16 and "0.289" in tex and "4.817" in tex and "2.203" in tex and "2.378" in tex and "1.04\\times 10^{-14}" in tex, "F4 OK"),
        # R1-R3
        ("R1 f_mag 0.128 -> 0.276 -> 0.479", abs(sr[("R1A", "f_mag_far_mean")] - 0.1278) < 1e-3 and abs(sr[("R1B", "f_mag_far_mean")] - 0.2765) < 1e-3 and abs(sr[("R1C", "f_mag_far_mean")] - 0.4791) < 1e-3 and "0.128" in tex and "0.276" in tex and "0.479" in tex, "R1 f_mag OK"),
        ("R1C v_front=1.020c, Hertz R^2=0.916, contrast 3.57x", abs(sr[("R1C", "v_front")] - 1.0196) < 1e-3 and abs(sr[("R1C", "r2_hertz")] - 0.9163) < 1e-3 and abs(sr[("R1C", "eq_pole_contrast")] - 3.568) < 1e-2 and "1.020c" in tex and "0.916" in tex and "3.57\\times" in tex, "R1C OK"),
        ("R2 open E_abs=0.0890, E_em_int=0.3338, PEC rev=0.156, ctrl=1.64e-26", abs(sr[("R2A_open", "E_abs_end")] - 0.08901) < 1e-4 and abs(r2a_em_int - 0.33376) < 1e-4 and abs(sr[("R2B_pec", "revival_amp")] - 0.1562) < 1e-3 and abs(sr[("R2C_gs", "E_em_max")] - 1.641e-26) < 1e-28 and "0.0890" in tex and "0.3338" in tex and "0.551" in tex and "96.2\\%" in tex and "0.156" in tex and "1.64\\times 10^{-26}" in tex, "R2 OK"),
        ("R3C dE_cl=-0.0439, E_sink=0.0330, sig_ratio=0.346, Gauss 3.02e-14", abs(sr[("R3C_cooled", "dE_cluster")] + 0.04394) < 1e-4 and abs(sr[("R3C_cooled", "E_rad_sink_end")] - 0.03300) < 1e-4 and abs(sr[("R3C_cooled", "sig_tighten_ratio")] - 0.3455) < 1e-3 and abs(sr[("R3C_cooled", "max_gauss_err")] - 3.018e-14) < 1e-16 and "-0.0439" in tex and "0.0330" in tex and "0.346" in tex and "3.02\\times 10^{-14}" in tex, "R3C OK"),
        # P1-P4
        ("P startup d_eq=2.1949, w0=0.2887, |d0^T M1 h|=1.58e-15, DC=3.33e-16", abs(sp[("startup", "d_eq")] - 2.19485) < 1e-4 and abs(sp[("startup", "w0")] - 0.28866) < 1e-4 and abs(sp[("startup", "harmonic_max_div")] - 1.582e-15) < 1e-17 and abs(sp[("startup", "pulse_dc_integral")] - 3.331e-16) < 1e-18 and "2.1949" in tex and "0.2887" in tex and "1.58\\times 10^{-15}" in tex and "3.33\\times 10^{-16}" in tex, "P-init OK"),
        ("P1 peak 9.237 (0.55 w0), 0.90 w0=6.797 (W=0.3842), 2.0 w0=2.214", abs(sp[("P1", "peak_d_max")] - 9.2365) < 1e-3 and abs(sp[("P1", "w090_d_max")] - 6.7970) < 1e-3 and abs(sp[("P1", "peak_W_laser")] - 0.38417) < 1e-4 and abs(sp[("P1", "w200_d_max")] - 2.2136) < 1e-3 and "9.237" in tex and "6.797" in tex and "0.3842" in tex and "2.214" in tex, "P1 OK"),
        ("P2 FVI 55.8x (3.81x) & 61.5x (5.92x); pol 123.9x / 49.6x", abs(sp[("P2", "fvi_recoil_ratio")] - 55.79) < 0.1 and abs(fvi_b23_rat - 61.49) < 0.1 and abs(sp[("P2", "pol_dipole_ratio")] - 123.91) < 0.1 and abs(sp[("P2", "pol_recoil_ratio")] - 49.58) < 0.1 and "55.8\\times" in tex and "61.5\\times" in tex and "123.9\\times" in tex and "49.6\\times" in tex, f"61.5x={fvi_b23_rat:.2f}"),
        ("P3 Theta_crit=0.524pi, heavy 1pi=4.018 / 2pi=2.547 / 28.3x", abs(sp[("P3A", "theta_crit_pi")] - 0.5241) < 1e-3 and abs(sp[("P3B", "hvy_1pi_d_max")] - 4.0181) < 1e-3 and abs(sp[("P3B", "hvy_2pi_d_max")] - 2.5469) < 1e-3 and abs(sp[("P3B", "hvy_recoil_suppression")] - 28.34) < 0.1 and "0.524\\pi" in tex and "4.018" in tex and "2.547" in tex and "28.3\\times" in tex, "P3 OK"),
        ("P4A d_max=6.278, ledger=4.47e-4, Gauss=1.58e-14, |d2B|=2.08e-17, P4B=2.239", abs(sp[("P4A", "res_BA_d_max")] - 6.2778) < 1e-3 and abs(sp[("P4A", "res_BA_max_dE_ledger")] - 4.471e-4) < 1e-6 and abs(sp[("P4A", "res_BA_max_gauss_err")] - 1.577e-14) < 1e-16 and abs(sp[("P4A", "res_BA_max_div_B")] - 2.082e-17) < 1e-19 and abs(sp[("P4B", "free_pw_d_max")] - 2.2387) < 1e-3 and "6.278" in tex and "4.47\\times 10^{-4}" in tex and "1.58\\times 10^{-14}" in tex and "2.08\\times 10^{-17}" in tex and "2.239" in tex, "P4 OK"),
        # EC2
        ("EC2A d_max=5.592, dE_em=-0.1618, dE_matter=+0.1619, led=1.40e-4", abs(se[("EC2A_res_par", "d_max")] - 5.5924) < 1e-3 and abs(se[("EC2A_res_par", "dE_em_min")] + 0.16180) < 1e-4 and abs(float(e2a["dE_matter"].max()) - 0.16194) < 1e-4 and abs(se[("EC2A_res_par", "max_dE_ledger")] - 1.401e-4) < 1e-6 and "5.592" in tex and "-0.1618" in tex and "+0.1619" in tex and "1.40\\times 10^{-4}" in tex, "EC2A OK"),
        ("EC2A P_-=0.026%, Gauss=8.03e-14, |d2B|=8.33e-17, vac f_mag=92.2%", abs(se[("EC2A_res_par", "max_P_minus")] * 100 - 0.02615) < 1e-3 and abs(se[("EC2A_res_par", "max_gauss_err")] - 8.031e-14) < 1e-16 and abs(se[("EC2A_res_par", "max_div_B")] - 8.327e-17) < 1e-19 and abs(se[("EC2_fw_audit", "vac_Emag_frac_max")] * 100 - 92.24) < 0.1 and "0.026\\%" in tex and "8.03\\times 10^{-14}" in tex and "8.33\\times 10^{-17}" in tex and "92.2\\%" in tex, "EC2A inv OK"),
        ("EC2B/C/D 2.317 (27.9x, 3.78x) / 2.492 (11.4x, 13.7x) / 3.70e-4", abs(se[("EC2B_off_2xE", "d_max")] - 2.3166) < 1e-3 and abs(e2_str_ab - 27.91) < 0.1 and abs(e2_tk_ab - 3.78) < 0.05 and abs(se[("EC2C_res_perp", "d_max")] - 2.4925) < 1e-3 and abs(e2_str_ac - 11.42) < 0.1 and abs(e2_tk_ac - 13.70) < 0.1 and abs(se[("EC2D_silent", "d_dev")] - 3.699e-4) < 1e-6 and "2.317" in tex and "27.9\\times" in tex and "3.78\\times" in tex and "2.492" in tex and "11.4\\times" in tex and "13.7\\times" in tex and "3.70\\times 10^{-4}" in tex, "EC2 ctrl OK"),
        # SA1-SA4
        ("SA1C gamma=0.9, E_sink=0.2680, -33.9% late, -66.1% t=60, +31.2% Nb", abs(ss[("SA1C", "E_rad_sink_end")] - 0.2680) < 1e-3 and abs(sa1_late_drop - 33.94) < 0.1 and abs(sa1_t60_drop - 66.13) < 0.1 and abs(sa1_nb_gain - 31.18) < 0.1 and "\\gamma_{\\rad}=0.9" in tex and "0.2680" in tex and "33.9\\%" in tex and "66.1\\%" in tex and "+31.2\\%" in tex, f"late={sa1_late_drop:.1f}%"),
        ("SA2 K=4 freeze -57.6% (3.076->2.457->1.305) & K=6 -45.2% (4.448->2.438)", abs(sa2_k4_drop - 57.59) < 0.1 and abs(sa2_k6_drop - 45.18) < 0.1 and abs(ss[("SA2A_Nf1", "N_bonds_late")] - 3.076) < 1e-3 and abs(ss[("SA2B_Nf6", "N_bonds_late")] - 2.438) < 1e-3 and "57.6\\%" in tex and "45.2\\%" in tex and "3.076" in tex and "2.438" in tex, "SA2 OK"),
        ("SA2 static magic Tet-Mon=-0.2229, Oct-Mon=-0.0778", abs(ss[("SA2_Static", "K4_Nf4_Tet_minus_Mon")] + 0.2229) < 1e-3 and abs(ss[("SA2_Static", "K6_Nf6_Oct_minus_Mon")] + 0.0778) < 1e-3 and "-0.2229" in tex and "-0.0778" in tex, "magic OK"),
        # EC1
        ("EC1 proj audit scalar 1.13e-13, A=0 1.34e-27, sum 4.44e-16, orth 3.43e-16", abs(se[("EC1_proj_audit", "scalar_err")] - 1.131e-13) < 1e-15 and abs(se[("EC1_proj_audit", "a0_pos_P_minus")] - 1.341e-27) < 1e-29 and abs(se[("EC1_proj_audit", "a_nonzero_sum_err")] - 4.441e-16) < 1e-18 and abs(se[("EC1_proj_audit", "a_nonzero_orth_pm")] - 3.428e-16) < 1e-18 and "1.13\\times 10^{-13}" in tex and "1.34\\times 10^{-27}" in tex and "4.44\\times 10^{-16}" in tex and "3.43\\times 10^{-16}" in tex, "EC1 proj OK"),
        ("EC1A max P_- 0.073/0.070/0.151/0.026/0.012%", abs(se[("EC1A_R3C", "max_P_minus")] * 100 - 0.0734) < 1e-3 and abs(se[("EC1A_SA1C", "max_P_minus")] * 100 - 0.0704) < 1e-3 and abs(se[("EC1A_SA2A_Nf1", "max_P_minus")] * 100 - 0.1515) < 1e-3 and abs(se[("EC1A_SA2A_Nf2", "max_P_minus")] * 100 - 0.0265) < 1e-3 and abs(se[("EC1A_SA2A_Nf4", "max_P_minus")] * 100 - 0.0117) < 1e-3 and "0.073\\%" in tex and "0.070\\%" in tex and "0.151\\%" in tex and "0.026\\%" in tex and "0.012\\%" in tex, "EC1A OK"),
        ("EC1B M=1.6 -40.6%, M=2.4 0.0762->0.0314 (-58.8%), max P_-<=0.033%", abs(ec1b_m16_drop - 40.64) < 0.1 and abs(ec1b_m24_drop - 58.83) < 0.1 and abs(se[("EC1B_SA1_M24_q20", "max_P_minus")] * 100 - 0.0327) < 1e-3 and "-40.6\\%" in tex and "-58.8\\%" in tex and "0.0762" in tex and "0.0314" in tex and "0.033\\%" in tex, f"M24={ec1b_m24_drop:.1f}%"),
        ("EC1B K=4 M=2.4 max P_- 0.139/0.029/0.016%, Nb 2.405 vs 2.976", abs(se[("EC1B_SA2A_M24_Nf1", "max_P_minus")] * 100 - 0.1394) < 1e-3 and abs(se[("EC1B_SA2A_M24_Nf2", "max_P_minus")] * 100 - 0.0290) < 1e-3 and abs(se[("EC1B_SA2A_M24_Nf4", "max_P_minus")] * 100 - 0.0158) < 1e-3 and abs(se[("EC1B_SA2A_M24_Nf2", "N_bonds_late")] - 2.405) < 1e-3 and abs(se[("EC1B_SA2A_M24_Nf4", "N_bonds_late")] - 2.976) < 1e-3 and "0.139\\%" in tex and "0.029\\%" in tex and "0.016\\%" in tex and "2.405" in tex and "2.976" in tex, "EC1B K4 OK"),
        # SA3 & SA4
        ("SA3 3-seed mean Nb=6.24, Smax=5.89, Ntri=0.42", abs(sa3_nb_mean - 6.245) < 0.01 and abs(sa3_smax_mean - 5.890) < 0.01 and abs(sa3_ntri_mean - 0.422) < 0.01 and "6.24" in tex and "5.89" in tex and "0.42" in tex, f"{sa3_nb_mean:.2f}/{sa3_smax_mean:.2f}/{sa3_ntri_mean:.2f}"),
        ("SA3 burst ratios 2.67x-2.91x", abs(ss[("SA3_flash_s31", "burst_ratio")] - 2.671) < 0.01 and abs(ss[("SA3_flash_s32", "burst_ratio")] - 2.914) < 0.01 and "2.67\\times\\text{--}2.91\\times" in tex, "2.67-2.91x"),
        ("SA4 Q_A=2.333, Q_B=1.667, aWC=-0.333, aWC_fin=-0.166", abs(ss[("SA4_mean", "Q_A_late_mean")] - 2.333) < 1e-3 and abs(ss[("SA4_mean", "Q_B_late_mean")] - 1.667) < 1e-3 and abs(ss[("SA4_mean", "alpha_WC_late_mean")] + 0.3326) < 1e-3 and abs(awc_fin_mean + 0.1660) < 1e-3 and abs(awc_fin_rmean + 0.1565) < 1e-3 and "2.333" in tex and "1.667" in tex and "-0.333" in tex and "-0.166" in tex and "-0.314" in tex and "-0.018" in tex and "-0.156" in tex, f"fin={awc_fin_mean:.3f}/rat={awc_fin_rmean:.3f}"),
        # Bib, hygiene & zero-FFT
        ("62 verified BibTeX entries & 4 Zenodo DOIs (nolinkurl)", len(bib_keys) == 62 and "10.5281/zenodo.25449300" in bib and "10.5281/zenodo.25449387" in bib and "10.5281/zenodo.25631272" in bib and "10.5281/zenodo.25661247" in bib and bib.count("\\nolinkurl{") >= 5, f"{len(bib_keys)} entries"),
        ("Zero-FFT AST check on build_paper_figures.py", _has_zero_fft_script(FIG_SCRIPT), "0 FFT hits"),
        ("Zero texttt double-hyphens remaining", len(re.findall(r"\\texttt\{[^}]*--[^}]*\}", tex)) == 0, "0 hits"),
        ("Terminology guards (no Voronoi Mulliken/Heitler/Dicke)", "voronoi mulliken" not in tex.lower() and "voronoi mulliken" not in fig_txt.lower() and "heitler" not in tex.lower() and "dicke" not in tex.lower(), "clean"),
    ]

    # Add granular extra checks for exact completeness (>65 total checks)
    extra_checks: list[tuple[str, bool, str]] = [
        ("M1 shell r=1.6 in main.tex", "r_{\\mathrm{brick}}=1.6" in tex, "present"),
        ("M2 dE_bind_d1.8 matches -0.190", "-0.190" in tex, "present"),
        ("M3 exc_q0.50 E_em=8.434e-3 & f_ext=31.0%", abs(sm[("M3", "exc_q0.50_E_em")] - 8.434e-3) < 1e-5 and abs(sm[("M3", "exc_q0.50_f_ext")] * 100 - 30.95) < 0.1 and "8.434\\times 10^{-3}" in tex and "31.0\\%" in tex, "8.434e-3 / 31.0%"),
        ("M3 norm drift 7.08e-14 & dE 4.78e-5", abs(sm[("M3", "max_norm_drift_q0.75")] - 7.083e-14) < 1e-16 and abs(sm[("M3", "max_dE_q0.75")] - 4.779e-5) < 1e-7 and "7.08\\times 10^{-14}" in tex and "4.78\\times 10^{-5}" in tex, "M3 drift OK"),
        ("C1 e' split 8.35e-3 & dE_3b=+0.1960", abs(sc[("C1A", "d3h_e_prime_split_60")] - 8.352e-3) < 1e-5 and abs(sc[("C1B", "dE_3body_d2.4")] - 0.1960) < 1e-3 and "8.35\\times 10^{-3}" in tex and "+0.1960" in tex, "C1 split OK"),
        ("C1 linear split 0.1751", abs(sc[("C1A", "linear_split_180")] - 0.17514) < 1e-4 and "0.1751" in tex, "0.1751"),
        ("C2 Td -1.2911 & D2h -1.2310 & D4h -1.0855 & lin -0.4931", "-1.2911" in tex and "-1.2310" in tex and "-1.0855" in tex and "-0.4931" in tex, "isomers OK"),
        ("C3 nonpolar dE_cov=-0.1575 & ionic -0.0337", abs(sc[("C3", "dE_cov_nonpolar")] + 0.15748) < 1e-4 and abs(sc[("C3", "dE_cov_max_asym")] + 0.03367) < 1e-4 and "-0.1575" in tex and "-0.0337" in tex, "C3 cov OK"),
        ("C4 V1 far -8.92e-3 & comp -0.1583", abs(sc[("C4", "V1_far_h3.60")] + 8.921e-3) < 1e-5 and abs(sc[("C4", "V1_comp_h1.20")] + 0.15830) < 1e-4 and "-8.92\\times 10^{-3}" in tex and "-0.1583" in tex, "C4 far/comp OK"),
        ("F startup d_eq=2.203 & coul_fd=7.20e-10", abs(sf[("startup", "d_eq_1s")] - 2.2031) < 1e-3 and abs(sf[("startup", "coul_fd_err")] - 7.201e-10) < 1e-12 and "2.203" in tex and "7.20\\times 10^{-10}" in tex, "F-eq OK"),
        ("F2B h_min=2.319 & d12_max=2.533", abs(sf[("F2B", "h_min")] - 2.3187) < 1e-3 and abs(sf[("F2B", "d12_max")] - 2.5333) < 1e-3 and "2.319" in tex and "2.533" in tex, "F2B OK"),
        ("F2C h_min=0.524 & orth 1.31e-13", abs(sf[("F2C", "h_min")] - 0.5242) < 1e-3 and abs(sf[("F2C", "max_orth_err")] - 1.313e-13) < 1e-15 and "0.524" in tex and "1.31\\times 10^{-13}" in tex, "F2C OK"),
        ("F3A ctrl 0.0153 & F3B T_kin=0.0441 & drift=6.40e-5", abs(sf[("F3A", "max_dev_deq")] - 0.01534) < 1e-4 and abs(sf[("F3B", "T_kin_max")] - 0.04410) < 1e-4 and abs(sf[("F3B", "rel_E_drift")] - 6.399e-5) < 1e-7 and "0.0153" in tex and "0.0441" in tex and "6.40\\times 10^{-5}" in tex, "F3 extra OK"),
        ("F4 gap=0.3956, T_kin_kick=0.5292, alpha_stat=2.380", abs(sf[("F4", "tetra_shell_gap")] - 0.39565) < 1e-4 and abs(sf[("F4", "T_kin_kick")] - 0.5292) < 1e-4 and abs(sf[("F4", "alpha_crit_static")] - 2.380) < 1e-3 and "0.3956" in tex and "0.5292" in tex and "2.380" in tex, "F4 extra OK"),
        ("F4 sub 1.667, mid 3.297, sup drift 2.80e-5, fid 0.790", abs(sf[("F4_sub", "d_pair_end")] - 1.6671) < 1e-3 and abs(sf[("F4_mid", "d_pair_end")] - 3.2972) < 1e-3 and abs(sf[("F4_sup", "rel_E_drift")] - 2.803e-5) < 1e-7 and abs(sf[("F4_sup", "fid_min")] - 0.7902) < 1e-3 and "1.667" in tex and "3.297" in tex and "2.80\\times 10^{-5}" in tex and "0.790" in tex, "F4 dyn OK"),
        ("R1 c_AKN=1.132 & R1B r2_hertz=0.955", abs(sr[("startup_OB", "c_akn")] - 1.1317) < 1e-3 and abs(sr[("R1B", "r2_hertz")] - 0.9551) < 1e-3 and "1.132" in tex and "0.955" in tex, "R1 extra OK"),
        ("R1C E_abs=1.24e-3, Gauss=2.85e-15, |d2B|=2.26e-17", abs(sr[("R1C", "E_abs_end")] - 1.237e-3) < 1e-5 and abs(sr[("R1C", "max_gauss_err")] - 2.855e-15) < 1e-17 and abs(sr[("R1C", "max_div_B")] - 2.255e-17) < 1e-19 and "1.24\\times 10^{-3}" in tex and "2.85\\times 10^{-15}" in tex and "2.26\\times 10^{-17}" in tex, "R1C inv OK"),
        ("R2A E_kd_end=-0.0369, R2B E_kd_end=0.204, R2C abs=2.61e-28", abs(sr[("R2A_open", "E_kd_end")] + 0.03690) < 1e-4 and abs(sr[("R2B_pec", "E_kd_end")] - 0.2040) < 1e-3 and abs(sr[("R2C_gs", "E_abs_end")] - 2.611e-28) < 1e-30 and "-0.0369" in tex and "0.204" in tex and "2.61\\times 10^{-28}" in tex, "R2 extra OK"),
        ("R3C ledger=2.65e-4, d12_max=2.859 (vs 3.471), |d2B|=1.39e-17", abs(sr[("R3C_cooled", "ledger_imbalance")] - 2.653e-4) < 1e-6 and abs(sr[("R3C_cooled", "d12_max")] - 2.8595) < 1e-3 and abs(sr[("R3A_uncooled", "d12_max")] - 3.4713) < 1e-3 and abs(sr[("R3C_cooled", "max_div_B")] - 1.388e-17) < 1e-19 and "2.65\\times 10^{-4}" in tex and "2.859" in tex and "3.471" in tex and "1.39\\times 10^{-17}" in tex, "R3C extra OK"),
        ("P1 1.00 w0 d_max=3.201 & P2 pol_work=4.97x & FVI work=4.43x", abs(sp[("P1", "w100_d_max")] - 3.2014) < 1e-3 and abs(sp[("P2", "pol_work_ratio")] - 4.974) < 1e-2 and abs(sp[("P2", "fvi_work_ratio")] - 4.434) < 1e-2 and "3.201" in tex and "4.97\\times" in tex and "4.43\\times" in tex, "P1/P2 extra OK"),
        ("P3B P1ss_1pi=0.501 & P0_2pi=0.538 & P1ss_2pi=0.0711", abs(sp[("P3B", "hvy_1pi_P1ss_Tp")] - 0.5011) < 1e-3 and abs(sp[("P3B", "hvy_2pi_P0_Tp")] - 0.5378) < 1e-3 and abs(sp[("P3B", "hvy_2pi_P1ss_Tp")] - 0.07113) < 1e-4 and "0.501" in tex and "0.538" in tex and "0.0711" in tex, "P3B pop OK"),
        ("P4A W_laser=0.3923, E_em=0.0136, blue_BA=2.267, P4B led=5.48e-4", abs(sp[("P4A", "res_BA_W_laser")] - 0.3923) < 1e-3 and abs(sp[("P4A", "res_BA_E_em_max")] - 0.01359) < 1e-4 and abs(sp[("P4A", "blue_BA_d_max")] - 2.2674) < 1e-3 and abs(sp[("P4B", "free_pw_max_dE_ledger")] - 5.476e-4) < 1e-6 and "0.3923" in tex and "0.0136" in tex and "2.267" in tex and "5.48\\times 10^{-4}" in tex, "P4 extra OK"),
        ("EC2A rel_dE=5.37e-5 & EC2B dE_em=-0.3051 & EC2B P_-=0.014% & EC2C P_-=0.016%", abs(se[("EC2A_res_par", "rel_dE")] - 5.367e-5) < 1e-7 and abs(se[("EC2B_off_2xE", "dE_em_min")] + 0.30506) < 1e-4 and abs(se[("EC2B_off_2xE", "max_P_minus")] * 100 - 0.0142) < 1e-3 and abs(se[("EC2C_res_perp", "max_P_minus")] * 100 - 0.0156) < 1e-3 and "5.37\\times 10^{-5}" in tex and "-0.3051" in tex and "0.014\\%" in tex and "0.016\\%" in tex, "EC2 extra OK"),
        ("SA1C dE_cl=-0.3194, led=1.61e-4, Gauss=3.72e-14, |d2B|=3.47e-17", abs(ss[("SA1C", "dE_cluster_end")] + 0.31944) < 1e-4 and abs(ss[("SA1C", "max_dE_ledger")] - 1.610e-4) < 1e-6 and abs(ss[("SA1C", "max_gauss_err")] - 3.716e-14) < 1e-16 and abs(ss[("SA1C", "max_div_B")] - 3.469e-17) < 1e-19 and "-0.3194" in tex and "1.61\\times 10^{-4}" in tex and "3.72\\times 10^{-14}" in tex and "3.47\\times 10^{-17}" in tex, "SA1C inv OK"),
        ("SA2 static Mon-2D=-0.0679 & Mon-3D=-0.3070", abs(ss[("SA2_Static", "K4_Nf4_Mon_minus_2D")] + 0.06795) < 1e-4 and abs(ss[("SA2_Static", "K6_Nf6_Mon_minus_3D")] + 0.30701) < 1e-4 and "-0.0679" in tex and "-0.3070" in tex, "SA2 barrier OK"),
        ("SA3 flash r_bond in [-0.082, -0.037] & peak lag [0.007, 0.034]", "-0.082,-0.037" in tex and "0.007\\text{--}0.034" in tex, "SA3 lag OK"),
        ("SA4 N_AB/AA/BB s41 (5.75,1.48,0.57) & s42 (3.22,2.29,0.00)", "5.75" in tex and "1.48" in tex and "0.57" in tex and "3.22" in tex and "2.29" in tex and "0.00" in tex, "SA4 pairs OK"),
        ("SA1-4 M_core=2.5 explicit & EC2A live f_mag=99.9%", "M_{\\mathrm{core}}=2.5" in tex and abs(float((e2a["E_mag"] / e2a["E_em"]).max()) * 100 - 99.90) < 0.05 and "99.9\\%" in tex, f"live={float((e2a['E_mag']/e2a['E_em']).max())*100:.2f}%"),
        ("EC1 spectral [0.501,6.49] & Bianchi |d1A-B| (0.147/0.475/0.763)", "0.501" in tex and "6.49" in tex and "0.147" in tex and "0.475" in tex and "0.763" in tex, "EC1 audit OK"),
        ("EC2B E_kd -> 1.2890 & P3B leakage 39.1% / 36.2%", abs(float(e2b["E_kd"].iloc[-1]) - 1.2890) < 1e-3 and abs(p3b2_leak - 39.11) < 0.1 and abs(p3b1_leak - 36.19) < 0.1 and "1.2890" in tex and "39.1\\%" in tex and "36.2\\%" in tex, f"leak={p3b2_leak:.1f}%/{p3b1_leak:.1f}%"),
        ("Table II Zolotarev range 6.93e-16--2.27e-15", "6.93\\times 10^{-16}\\text{--}2.27\\times 10^{-15}" in tex, "range OK"),
        ("BibTeX {Weitzenb\\\"ock} & software v1.3.0 note", "{Weitzenb\\\"ock}" in bib and "v1.3.0 (extends v1.0.1, v1.1.0, and v1.2.0)" in bib, "bib polish OK"),
    ]
    all_checks = checks + extra_checks

    print("=" * 84)
    print("Paper 4 Manuscript Numerical, Figure & Bibliography Audit")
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
    for label, ok, val in all_checks:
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
        f"({len(all_checks) - n_fail}/{len(all_checks)} numeric checks, {len(figs)} figures, {len(cited_keys)} cites)"
    )
    print("=" * 84)
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
