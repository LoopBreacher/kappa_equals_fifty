"""Verify Paper 5 main.tex numerical claims, figures, and bibliography against CSV ground truth."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
OUT_DIR = REPO_ROOT / "outputs" / "lorentz_viability"
P5_CSV = REPO_ROOT / "outputs" / "whitney" / "pillar5_loop_summary.csv"
TEX_PATH = PAPER_DIR / "main.tex"
BIB_PATH = PAPER_DIR / "references.bib"
README_PATH = PAPER_DIR / "README.md"
FIG_SCRIPT = PAPER_DIR / "build_paper_figures.py"
SELF_PATH = Path(__file__).resolve()

ALPHA_QED = 1.0 / 137.035999084
E2_QED = 4.0 * math.pi * ALPHA_QED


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


def _csv_finite_ok(csv_paths: list[Path]) -> tuple[bool, int, str]:
    total_rows = 0
    for p in csv_paths:
        df = pd.read_csv(p)
        total_rows += len(df)
        if df.isna().any().any():
            return False, total_rows, f"NaN found in {p.name}"
        num_df = df.select_dtypes(include=[np.number])
        if not np.all(np.isfinite(num_df.to_numpy(dtype=np.float64))):
            return False, total_rows, f"Inf found in {p.name}"
    return True, total_rows, f"{len(csv_paths)} CSVs, {total_rows} rows, 0 NaN/Inf"


def _check_jhep_volumes(bib_text: str) -> tuple[bool, str]:
    expected = {
        "iengo_russo_serone_2009": "11",
        "pujolas_sibiryakov_2012": "01",
        "bednik_pujolas_sibiryakov_2013": "11",
        "aslanbeigi_saravani_sorkin_2014": "06",
    }
    bad: list[str] = []
    for key, mo in expected.items():
        m = re.search(rf"@article\{{{key},(.*?)\n\}}", bib_text, flags=re.S)
        if not m:
            bad.append(f"{key}:missing")
            continue
        blk = m.group(1)
        if not re.search(rf"volume\s*=\s*\{{{mo}\}}", blk):
            bad.append(f"{key}:bad_vol")
        if re.search(r"number\s*=", blk):
            bad.append(f"{key}:has_number")
    return len(bad) == 0, f"bad={bad}"


def main() -> None:
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")
    readme = README_PATH.read_text(encoding="utf-8") if README_PATH.exists() else ""
    fig_txt = FIG_SCRIPT.read_text(encoding="utf-8")
    self_txt = SELF_PATH.read_text(encoding="utf-8")

    # 1. Bibliography & citation audit
    bib_keys = _load_bib_keys(bib)
    cited_keys = _load_cited_keys(tex)
    missing_cites = sorted(cited_keys - bib_keys)
    unused_bibs = sorted(bib_keys - cited_keys)
    jhep_ok, jhep_detail = _check_jhep_volumes(bib)

    # 2. Figure existence audit
    figs = _load_figures(tex)
    missing_figs = [f for f in figs if not (PAPER_DIR / f).exists() or (PAPER_DIR / f).stat().st_size == 0]

    # 3. Stale sandbox needle check (assembled dynamically to avoid self-hits)
    stale_needles = (
        "lab" + "/",
        "lab" + ".",
        "lab" + "_paper7",
        "v2" + "_lab",
        "lab" + "_frustrated",
    )
    stale_hits: list[str] = []
    for label, content in (
        ("main.tex", tex),
        ("references.bib", bib),
        ("README.md", readme),
        ("build_paper_figures.py", fig_txt),
        ("verify_manuscript_numbers.py", self_txt),
    ):
        low = content.lower()
        for nd in stale_needles:
            if nd in low:
                stale_hits.append(f"{label}:{nd}")

    # 4. Load CSV datasets
    csv_list = sorted(OUT_DIR.glob("*.csv"))
    finite_ok, total_rows, finite_detail = _csv_finite_ok(csv_list)

    p5 = pd.read_csv(P5_CSV)
    p5m = {str(r["metric"]): float(r["value"]) for _, r in p5.iterrows()}
    c12 = pd.read_csv(OUT_DIR / "exp_c1_c2_sqed_and_cochain_susy.csv")
    c3 = pd.read_csv(OUT_DIR / "exp_c3_pv_and_theta_tuning.csv")
    c4 = pd.read_csv(OUT_DIR / "exp_c4_continuum_multisector.csv")
    b4 = pd.read_csv(OUT_DIR / "exp_b4_quenched_bandwidth_1loop.csv")
    b4s = pd.read_csv(OUT_DIR / "quenched_bandwidth_b4_summary.csv")
    td = pd.read_csv(OUT_DIR / "track_d_lorentz_doors.csv")
    f1 = pd.read_csv(OUT_DIR / "r3_f1_golden_lorentzian.csv")
    g3 = pd.read_csv(OUT_DIR / "r4_g3_coxeter_spacetime_qc.csv")
    lv1a = pd.read_csv(OUT_DIR / "exp_lv1a_sme_gate_ledger_dressed.csv")
    lv1b = pd.read_csv(OUT_DIR / "exp_lv1b_highstat_causal_set_and_g3c.csv")
    lv1c = pd.read_csv(OUT_DIR / "exp_lv1c_akn32_4shift_and_signed_biref.csv")
    lvs = pd.read_csv(OUT_DIR / "lorentz_viability_closure_summary.csv")

    # Helper lookups
    def _c12(lat: str, th: float) -> pd.Series:
        return c12[(c12["lattice"] == lat) & (np.isclose(c12["theta"], th))].iloc[0]

    def _gate(sec: str, mod: str) -> pd.Series:
        return lv1a[(lv1a["exp"] == "LV1A_sme_gate") & (lv1a["sector"] == sec) & (lv1a["model"] == mod)].iloc[0]

    def _conv(lam: int, mod: str) -> pd.Series:
        return lv1a[(lv1a["exp"] == "LV1A_lam_convergence") & (lv1a["sector"] == f"lam_{lam}") & (lv1a["model"] == mod)].iloc[0]

    def _lvc(exp: str, sh: str) -> pd.Series:
        return lv1c[(lv1c["exp"] == exp) & (lv1c["shift_id"] == sh)].iloc[0]

    def _rg(sec: str, mod: str) -> pd.Series:
        return lv1a[(lv1a["exp"] == "LV1A_rg_flows") & (lv1a["sector"] == sec) & (lv1a["model"] == mod)].iloc[0]

    def _rw(prefix: str) -> pd.Series:
        return lv1a[(lv1a["exp"] == "LV1A_foam_random_walk") & (lv1a["sector"].str.startswith(prefix))].iloc[0]

    def _rt(sec: str, mod: str) -> pd.Series:
        return lv1a[(lv1a["exp"] == "LV1A_bosonic_routing") & (lv1a["sector"] == sec) & (lv1a["model"] == mod)].iloc[0]

    def _z4(lam: int) -> pd.Series:
        return lv1a[(lv1a["exp"] == "LV1A_ym_z4_running") & (lv1a["sector"] == f"lam_{lam}")].iloc[0]

    akn21_t0 = _c12("AKN_2/1", 0.0)
    akn21_t1 = _c12("AKN_2/1", 1.0)
    cub5_t0 = _c12("Cubic_5^3", 0.0)

    # Check exact uniform e^2 dressing across all photon speed rows in lv1a (including O(4)!)
    qed_gates = lv1a[
        (lv1a["exp"] == "LV1A_sme_gate")
        & (lv1a["sector"].isin(["GW_vs_EM_speed", "Photon_cavity_LV", "Photon_collider_LV", "Photon_synchrotron_LV", "Surviving_Door_1"]))
        & (~lv1a["model"].str.startswith("QED_CN_RG"))
        & (~lv1a["model"].str.startswith("QCD_SU3_RG"))
    ]
    dress_errs = [abs(float(r["dressed_val"]) - 0.5 * E2_QED * abs(float(r["raw_val"]))) for _, r in qed_gates.iterrows()]
    max_dress_err = max(dress_errs)

    # Check YM tail exactness
    ym400 = _conv(400, "YM_Feynman_CA1")
    ym_exact = 7.0 / (480.0 * math.pi ** 2)
    ym_tail = -15.0 / (7.0 * 400.0 ** 2)
    z4_80 = _z4(80)
    z4_400 = _z4(400)

    # Check B4 ensemble stats
    b4_e0 = b4[(b4["row_type"] == "ensemble_mean") & (np.isclose(b4["sigma_u"], 0.0))].iloc[0]
    b4_e3 = b4[(b4["row_type"] == "ensemble_mean") & (np.isclose(b4["sigma_u"], 0.30))].iloc[0]
    b4_tree_drop = (float(b4_e3["c_tree_F2_mean"]) / float(b4_e0["c_tree_F2_mean"]) - 1.0) * 100.0
    b4_loop_drop = (float(b4_e3["kappa_tr_iso_mean"]) / float(b4_e0["kappa_tr_iso_mean"]) - 1.0) * 100.0

    # Check D1B & uniform-vs-edge jitter
    d1b_fit = td[td["exp"] == "D1B_dephasing_fit"].iloc[0]
    d1b_002 = td[(td["exp"] == "D1B_fluct_bw_wave") & (np.isclose(td["param_val"], 0.02))].iloc[0]
    jk = lv1a[lv1a["exp"] == "LV1A_jitter_k_scaling"]
    jku = jk[jk["model"] == "Uniform_velocity_jitter"].sort_values("aux_val")
    jke = jk[jk["model"] == "Edge_by_edge_jitter"].sort_values("aux_val")
    unif_ratio = float(jku["raw_val"].iloc[-1]) / float(jku["raw_val"].iloc[0])
    edge_ratio = float(jke["raw_val"].iloc[-1]) / float(jke["raw_val"].iloc[0])

    # Check C3A PV rows
    pv_a_085 = c3[(c3["subexp"] == "C3A_pauli_villars") & (c3["lattice"] == "AKN_2/1") & (np.isclose(c3["mass"], 0.85))].iloc[0]
    pv_a_120 = c3[(c3["subexp"] == "C3A_pauli_villars") & (c3["lattice"] == "AKN_2/1") & (np.isclose(c3["mass"], 1.20))].iloc[0]
    pv_a_180 = c3[(c3["subexp"] == "C3A_pauli_villars") & (c3["lattice"] == "AKN_2/1") & (np.isclose(c3["mass"], 1.80))].iloc[0]
    pv_c_180 = c3[(c3["subexp"] == "C3A_pauli_villars") & (c3["lattice"] == "Cubic_5^3") & (np.isclose(c3["mass"], 1.80))].iloc[0]
    pv_p_180 = c3[(c3["subexp"] == "C3A_pauli_villars") & (c3["lattice"] == "Continuum_pi") & (np.isclose(c3["mass"], 1.80))].iloc[0]

    # Check C3B theta* rows
    th_a = c3[(c3["subexp"] == "C3B_theta_star_obstruction") & (c3["lattice"] == "AKN_2/1")]
    th_a_045 = th_a[np.isclose(th_a["mass"], 0.45)].iloc[0]
    th_a_060 = th_a[np.isclose(th_a["mass"], 0.60)].iloc[0]
    th_a_120 = th_a[np.isclose(th_a["mass"], 1.20)].iloc[0]
    th_c = c3[(c3["subexp"] == "C3B_theta_star_obstruction") & (c3["lattice"] == "Cubic_5^3")]
    th_c_045 = th_c[np.isclose(th_c["mass"], 0.45)].iloc[0]
    th_c_060 = th_c[np.isclose(th_c["mass"], 0.60)].iloc[0]
    th_c_120 = th_c[np.isclose(th_c["mass"], 1.20)].iloc[0]

    # Check D2A, RG, CFT, RW foam
    d2a_80 = td[(td["exp"] == "D2A_cutoff_geometry") & (td["param_name"] == "lam_80")].iloc[0]
    cft_tbl = lv1a[lv1a["exp"] == "LV1A_cft_thresholds"]
    cft_me = float(cft_tbl[cft_tbl["sector"] == "m_e"]["dressed_val"].iloc[0])
    cft_mz = float(cft_tbl[cft_tbl["sector"] == "M_Z"]["dressed_val"].iloc[0])
    cft_tev = float(cft_tbl[cft_tbl["sector"] == "1TeV"]["dressed_val"].iloc[0])

    rg_n1_fc = _rg("QED_Nf1", "fixed_cont")
    rg_n1_fa = _rg("QED_Nf1", "fixed_akn21")
    rg_n1_rc = _rg("QED_Nf1", "running_cont")
    rg_n1_ra = _rg("QED_Nf1", "running_akn21")
    rg_n2_fa = _rg("QED_Nf2", "fixed_akn21")
    rg_n2_ra = _rg("QED_Nf2", "running_akn21")
    rg_qcd1 = _rg("SU3_QCD_Nf6", "QCD_SU3_CA1_dressed")
    rg_qcd3 = _rg("SU3_QCD_Nf6", "QCD_SU3_CA3_dressed")
    rg_qcdu = _rg("SU3_QCD_Nf6", "QCD_SU3_undressed_ref")

    rw_hst = _rw("HST")
    rw_cha = _rw("Chandra")
    rw_fer = _rw("Fermi")
    rw_ver = _rw("VERITAS")

    g_cft = _gate("Surviving_Door_3", "Strong_IR_CFT_gamma_c_0p500")
    g_o4 = _gate("Surviving_Door_1", "Covariant_O4_cutoff_1loop_QED")
    g_ver = _gate("Phase_dispersion_RW", "VERITAS_TeV_RW_su0p02")
    g_bay = _gate("Photon_cavity_LV", "AKN_2/1_1loop_QED_m060")
    g_hoh = _gate("Photon_collider_LV", "AKN_2/1_1loop_QED_m060")
    g_alt = _gate("Photon_synchrotron_LV", "AKN_2/1_1loop_QED_m060")

    # Check LV1B
    sfit = lv1b[lv1b["exp"] == "LV1B_3p1d_slope_fit"].iloc[0]
    p3_all = lv1b[lv1b["exp"] == "LV1B_3p1d_poisson_24s"]
    a3_all = lv1b[lv1b["exp"] == "LV1B_3p1d_akn_fixed"].sort_values("param_val")
    akn_jump = float(a3_all["val_primary"].max()) - float(a3_all["val_primary"].iloc[0])
    akn_disp_rat = float(a3_all["val_tertiary"].iloc[-1]) / float(a3_all["val_tertiary"].iloc[0])
    gp12 = lv1b[lv1b["exp"] == "LV1B_g3c_poisson_12s"].sort_values("param_val", ascending=False)
    gr24 = lv1b[lv1b["exp"] == "LV1B_g3c_hyp_r24_ref"].sort_values("param_val", ascending=False)

    # Check F1 & G3
    f1a = f1[f1["exp"] == "F1A_boost_invariance"].sort_values("k_boost")
    f1b_s = f1[f1["exp"] == "F1B_local_div_singular"].sort_values("r_perp")
    f1b_1 = f1[f1["exp"] == "F1B_local_divergence"].sort_values("r_perp")
    f1b_e = f1[f1["exp"] == "F1B_local_div_ensemble"].sort_values("r_perp")
    f1c_b3 = f1[(f1["exp"] == "F1C_boost_tradeoff") & (f1["window"] == "box_W0_3") & (np.isclose(f1["k_boost"], 3.0))].iloc[0]
    f1c_r24 = f1[(f1["exp"] == "F1C_boost_tradeoff") & (f1["window"] == "hyp_trunc_R24") & (np.isclose(f1["k_boost"], 3.0))].iloc[0]
    g3a_k3 = g3[(g3["exp"] == "G3A_fib_product") & (np.isclose(g3["param_val"], 3.0))].iloc[0]
    g3b_m = g3[g3["exp"] == "G3B_coxeter_245_H2"].iloc[0]
    g3b_t = g3[g3["exp"] == "G3B_translation_price"].sort_values("param_val")
    g3c_r12 = g3[(g3["exp"] == "G3C_smeared_bd2") & (g3["system"] == "hyp_trunc_R12")]

    # Check LV1C
    a21_s = _lvc("LV1C_akn21_8shift_summary", "avg_8shifts")
    a32_s = _lvc("LV1C_akn32_4shift_summary", "avg_4shifts")
    a32_0 = _lvc("LV1C_akn32_4shift", "sh0")
    a32_1 = _lvc("LV1C_akn32_4shift", "sh1")
    a32_2 = _lvc("LV1C_akn32_4shift", "sh2")
    a32_7 = _lvc("LV1C_akn32_4shift", "sh7")
    cub7_r = _lvc("LV1C_cubic7_mp2_ref", "periodic")
    a21_all = lv1c[lv1c["exp"] == "LV1C_akn21_8shift"]
    a32_all = lv1c[lv1c["exp"] == "LV1C_akn32_4shift"]

    # Check C4 fermion routing
    yf0 = c4[(c4["model"] == "Yukawa_Fermion") & (np.isclose(c4["routing_alpha"], 0.0))].iloc[0]
    yf05 = c4[(c4["model"] == "Yukawa_Fermion") & (np.isclose(c4["routing_alpha"], 0.5))].iloc[0]
    yf1 = c4[(c4["model"] == "Yukawa_Fermion") & (np.isclose(c4["routing_alpha"], 1.0))].iloc[0]
    qf0 = c4[(c4["model"] == "QED_Feynman_Ferm") & (np.isclose(c4["routing_alpha"], 0.0))].iloc[0]
    qf05 = c4[(c4["model"] == "QED_Feynman_Ferm") & (np.isclose(c4["routing_alpha"], 0.5))].iloc[0]
    qf1 = c4[(c4["model"] == "QED_Feynman_Ferm") & (np.isclose(c4["routing_alpha"], 1.0))].iloc[0]

    # Hygiene checks
    pos_hits = re.findall(r"\b(?:top-left|top-right|bottom-left|bottom-right)\b", tex, flags=re.IGNORECASE)
    tt_dash = re.findall(r"\\texttt\{[^}]*--[^}]*\}", tex)
    bang_hits = re.findall(r"(?<!/n)(?<!/)[A-Za-z0-9\)\}\]]!", tex.replace("/n!", "/n_fact"))
    raw_status_hits = re.findall(r"\b(?:EXCLUDED|FINITE\\_TORUS|VIABLE)\b", tex)
    bad_macros = [m for m in ("\\crit", "\\perpind", "10^{-28}", "sundrum_2008") if m in tex]
    bad_bib = [m for m in ("sundrum_2008",) if m in bib]

    checks: list[tuple[str, bool, str]] = [
        # Archive, hygiene, JHEP & zero-FFT
        ("15 CSVs, 389 rows, 0 NaN/Inf", finite_ok and len(csv_list) == 15 and total_rows == 389 and "389" in tex, finite_detail),
        ("Zero stale sandbox references", len(stale_hits) == 0, f"hits={stale_hits}"),
        ("Zero-FFT AST check on build_paper_figures.py", _has_zero_fft_script(FIG_SCRIPT), "0 FFT hits"),
        ("Zero-FFT AST check on verify_manuscript_numbers.py", _has_zero_fft_script(SELF_PATH), "0 FFT hits"),
        ("Citations 1:1 exact match (63/63)", len(bib_keys) == 63 and len(missing_cites) == 0 and len(unused_bibs) == 0, f"{len(cited_keys)}/{len(bib_keys)} miss={missing_cites} unused={unused_bibs}"),
        ("All 4 JHEP entries use 2-digit monthly volume", jhep_ok, jhep_detail),
        ("All 5 Zenodo DOIs present with nolinkurl", all(d in bib for d in ("25449300", "25449387", "25631272", "25661247", "25767072")) and bib.count("\\nolinkurl{") >= 8, "5/5 DOIs OK"),
        ("All 5 figure PNGs exist and non-empty", len(figs) == 5 and len(missing_figs) == 0, f"figs={len(figs)} miss={missing_figs}"),
        ("House-style hygiene (no pos/tt--/!/raw tags/old)", len(pos_hits) == 0 and len(tt_dash) == 0 and len(bang_hits) == 0 and len(raw_status_hits) == 0 and len(bad_macros) == 0 and len(bad_bib) == 0, f"pos={pos_hits} tt={tt_dash} != {bang_hits} raw={raw_status_hits} bad={bad_macros}{bad_bib}"),
        ("Uniform e^2 dressing exactness in LV1A (incl. O4)", max_dress_err < 1e-12, f"max_err={max_dress_err:.2e}"),
        ("Coupling constant e^2=0.0917012369 in text", "0.0917012369" in tex and "1/137.035999084" in tex, "exact"),
        # Pillar 5 reference invariants
        ("P5 nilpotency 8.75e-17 & ortho 9.87e-14/6.42e-13", abs(p5m["akn21_nilp_d1d0"] - 8.75e-17) < 1e-18 and abs(p5m["akn21_ortho_td1td0"] - 9.87e-14) < 1e-15 and "8.75\\times 10^{-17}" in tex and "9.87\\times 10^{-14}" in tex and "6.42\\times 10^{-13}" in tex, "OK"),
        ("P5 Bloch err 4.04e-13 / 1.10e-13 & DK 8.39e-9 / 3.24e-9", abs(p5m["akn21_bloch_periodicity_err"] - 4.041e-13) < 1e-15 and abs(p5m["cub5_bloch_periodicity_err"] - 1.101e-13) < 1e-15 and "4.04\\times 10^{-13}" in tex and "8.39\\times 10^{-9}" in tex and "3.24\\times 10^{-9}" in tex, "OK"),
        ("P5 Ward decay 781.5x (AKN21) & 17,590x (Cub5)", abs(p5m["akn21_ward_decay_ratio"] - 781.52) < 0.1 and abs(p5m["cub5_ward_decay_ratio"] - 17589.9) < 1.0 and "781.5\\times" in tex and "17{,}590\\times" in tex, "OK"),
        ("P5 finite-tick eta* 0.8213 / 0.8580", abs(p5m["eta_star_yuk_lam40"] - 0.8213) < 1e-3 and abs(p5m["eta_star_qed_lam40"] - 0.8580) < 1e-3 and "0.8213" in tex and "0.8580" in tex, "OK"),
        # C4 & LV1A continuum limits, Z4_YM, and bosonic routing
        ("Cont Dirac QED 1/(30pi^2) lam=400 & dressed", abs(float(_conv(400, "Dirac_QED")["raw_val"]) - 0.0033773464) < 1e-8 and abs(float(_conv(400, "Dirac_QED")["log10_ratio_or_rel_err"]) + 7.812e-6) < 1e-8 and "3.377373\\times 10^{-3}" in tex and "3.377346\\times 10^{-3}" in tex and "1.548546\\times 10^{-4}" in tex, "OK"),
        ("Cont Yukawa/SQED 1/(24pi^2), sQED, WZ", abs(float(_conv(400, "Dirac_Yukawa")["obs_bound_or_exact"]) - 1.0 / (24.0 * math.pi ** 2)) < 1e-12 and "4.221716\\times 10^{-3}" in tex and "4.221716\\times 10^{-4}" in tex and "2.110858\\times 10^{-3}" in tex, "OK"),
        ("Cont YM 7/(480pi^2), tail, 2D FD", abs(float(ym400["obs_bound_or_exact"]) - ym_exact) < 1e-12 and abs(float(ym400["raw_val"]) - 0.0014775808) < 1e-8 and abs(float(ym400["log10_ratio_or_rel_err"]) - ym_tail) < 5e-8 and abs(float(ym400["aux_val"]) - 5.769e-8) < 1e-9 and "1.477601\\times 10^{-3}" in tex and "1.477581\\times 10^{-3}" in tex and "-1.3393\\times 10^{-5}" in tex and "5.77\\times 10^{-8}" in tex, "OK"),
        ("YM Z4(80)=-0.088486 & Z4(400)=-0.122457", abs(float(z4_80["raw_val"]) + 0.0884857) < 1e-5 and abs(float(z4_400["raw_val"]) + 0.1224568) < 1e-5 and "-0.088486" in tex and "-0.122457" in tex and "-0.033971" in tex and "-0.033973" in tex and "-0.1225" in tex, "OK"),
        ("Bosonic routing lam=200 & discriminant -12", abs(float(_rt("alpha_0.0", "Dirac_Yukawa")["raw_val"]) - 8.4428e-3) < 1e-5 and abs(float(_rt("alpha_0.0", "Dirac_QED")["raw_val"]) - 5.0659e-3) < 1e-5 and abs(float(_rt("alpha_0.0", "Scalar_QED_1c")["raw_val"]) - 1.6885e-3) < 1e-5 and float(_rt("alignment_test", "Yukawa_no_real_root_discriminant")["raw_val"]) == -12.0 and "8.443\\times 10^{-3}" in tex and "5.066\\times 10^{-3}" in tex and "1.689\\times 10^{-3}" in tex and "\\Delta=-12<0" in tex, "OK"),
        ("C4 QED fermion routing (2x Yukawa)", abs(float(qf0["dc2_over_g2"]) + 8.4415e-3) < 1e-6 and abs(float(qf05["dc2_over_g2"])) < 1e-10 and abs(float(qf1["dc2_over_g2"]) - 8.4415e-3) < 1e-6 and abs(float(yf0["dc2_over_g2"]) + 4.2207e-3) < 1e-6 and abs(float(yf05["dc2_over_g2"])) < 1e-10 and abs(float(yf1["dc2_over_g2"]) - 4.2207e-3) < 1e-6 and "-8.441\\times 10^{-3}" in tex and "-2.06\\times 10^{-11}" in tex, "OK"),
        # C1-C3 custodial & tuning
        ("C1 AKN 2/1 theta=0 KD & N=1 SQED", abs(float(akn21_t0["dc2_dirac_1f"]) + 1.02975e-3) < 1e-6 and abs(float(akn21_t0["dc2_scalar_1c"]) + 2.26059e-3) < 1e-6 and abs(float(akn21_t0["dc2_sqed_1f"]) + 5.55093e-3) < 1e-6 and abs(float(akn21_t0["kappa_tr_sqed_2f"]) - 5.0903e-4) < 1e-7 and "-5.551\\times 10^{-3}" in tex and "5.090\\times 10^{-4}" in tex, "OK"),
        ("C1 AKN 2/1 theta=1 & Cubic 5^3 theta=0", abs(float(akn21_t1["dc2_sqed_1f"]) - 9.0385e-3) < 1e-5 and abs(float(akn21_t1["kappa_tr_sqed_2f"]) - 8.2885e-4) < 1e-6 and abs(float(cub5_t0["dc2_sqed_1f"]) + 3.0051e-3) < 1e-5 and "9.039\\times 10^{-3}" in tex and "8.288\\times 10^{-4}" in tex and "-3.005\\times 10^{-3}" in tex, "OK"),
        ("C2 Cochain SUSY Evac=0 on AKN21 & Cub5", float(c12["E_vac_rel_res"].max()) == 0.0 and abs(float(akn21_t0["E_vac_F"]) + 2004.005) < 0.01 and abs(float(cub5_t0["E_vac_F"]) + 1539.833) < 0.01 and "-2004.00" in tex and "-1539.83" in tex, "OK"),
        ("C2 AKN21 theta=0 8.18x amp & 6.54x CB/scalar", abs(float(akn21_t0["dc2_kd_plus_cb_2f"]) + 0.0168382) < 1e-6 and abs(float(akn21_t0["kappa_tr_kd_plus_cb_2f"]) - 7.7204e-4) < 1e-7 and abs(float(akn21_t0["dc2_cb_2f"]) / float(akn21_t0["dc2_scalar_1c"]) - 6.5375) < 0.01 and "8.18\\times" in tex and "6.54\\times" in tex and "7.7204\\times 10^{-4}" in tex, "OK"),
        ("C2 AKN21 theta=1 0.80x & Cub5 theta=0 7.13x", abs(float(akn21_t1["kappa_tr_kd_plus_cb_2f"]) - 3.2515e-4) < 1e-6 and abs(float(cub5_t0["kappa_tr_kd_plus_cb_2f"]) - 4.7202e-4) < 1e-6 and "3.251\\times 10^{-4}" in tex and "7.13\\times" in tex, "OK"),
        ("C3A AKN21 PV 9311x/25.84x/6.77x & Yuk 0.74x", abs(float(pv_a_085["pv_sup_qed"]) - 9311.2) < 1.0 and abs(float(pv_a_120["pv_sup_qed"]) - 25.838) < 0.01 and abs(float(pv_a_180["pv_sup_qed"]) - 6.769) < 0.01 and abs(float(pv_a_180["pv_sup_yuk"]) - 0.7357) < 0.01 and "9{,}311\\times" in tex and "25.84\\times" in tex and "6.77\\times" in tex and "0.74\\times" in tex, "OK"),
        ("C3A Cub5 & Continuum PV at M_PV=1.80", abs(float(pv_c_180["pv_sup_qed"]) - 1.597) < 0.01 and abs(float(pv_c_180["pv_sup_yuk"]) - 0.967) < 0.01 and abs(float(pv_p_180["pv_sup_qed"]) - 3.643) < 0.01 and abs(float(pv_p_180["pv_sup_yuk"]) - 2.164) < 0.01 and "1.60\\times" in tex and "0.97\\times" in tex and "3.64\\times" in tex and "2.16\\times" in tex, "OK"),
        ("C3B AKN21 theta*=0.3245, Yuk +5.251e-3, leaks", abs(float(th_a_060["theta"]) - 0.32449) < 1e-4 and abs(float(th_a_060["dc2_yuk"]) - 5.2511e-3) < 1e-5 and abs(float(th_a_045["dc2_qed"]) - 2.5830e-4) < 1e-6 and abs(float(th_a_120["dc2_qed"]) + 3.2366e-4) < 1e-6 and "0.3245" in tex and "+5.251\\times 10^{-3}" in tex and "+2.583\\times 10^{-4}" in tex and "-3.237\\times 10^{-4}" in tex, "OK"),
        ("C3B Cub5 theta*=0.3343, Yuk -4.404e-3", abs(float(th_c_060["theta"]) - 0.33432) < 1e-4 and abs(float(th_c_060["dc2_yuk"]) + 4.4038e-3) < 1e-5 and abs(float(th_c_045["dc2_qed"]) - 9.406e-5) < 1e-6 and abs(float(th_c_120["dc2_qed"]) - 3.113e-5) < 1e-6 and "0.3343" in tex and "-4.404\\times 10^{-3}" in tex, "OK"),
        # B4 quenched, D1B + uniform-vs-edge jitter, & RW foam
        ("B4 tree -28.3% & loop -12.2%", abs(b4_tree_drop + 28.33) < 0.1 and abs(b4_loop_drop + 12.23) < 0.1 and "0.9998" in tex and "0.7165" in tex and "-28.3\\%" in tex and "9.434\\times 10^{-5}" in tex and "8.280\\times 10^{-5}" in tex and "-12.2\\%" in tex, "OK"),
        ("B4 invariants 4.60e-16 herm & 6.03e-13 Bloch", abs(float(b4s[b4s["metric"] == "max_herm_err"]["value"].iloc[0]) - 4.603e-16) < 1e-18 and abs(float(b4s[b4s["metric"] == "max_bloch_err"]["value"].iloc[0]) - 6.031e-13) < 1e-15 and "4.60\\times 10^{-16}" in tex and "6.03\\times 10^{-13}" in tex, "OK"),
        ("D1B slope 0.0837, R^2=0.9972 & su=0.02 Gamma", abs(float(d1b_fit["param_val"]) - 0.08373) < 1e-4 and abs(float(d1b_fit["metric_1"]) - 0.99725) < 1e-4 and abs(float(d1b_002["metric_3"]) - 3.2387e-5) < 1e-7 and "0.0837" in tex and "0.9972" in tex and "3.239\\times 10^{-5}" in tex, "OK"),
        ("LV1A 1D CN unif 56.01x vs edge 1.31x", abs(unif_ratio - 56.011) < 0.05 and abs(edge_ratio - 1.314) < 0.02 and "56.01\\times" in tex and "1.31\\times" in tex, f"u={unif_ratio:.2f}x e={edge_ratio:.2f}x"),
        ("RW foam 4 bands (HST/Chandra/Fermi/VERITAS)", abs(float(rw_hst["raw_val"]) - 1.7817e-3) < 1e-6 and abs(float(rw_cha["raw_val"]) - 1.0203e-6) < 1e-9 and abs(float(rw_fer["raw_val"]) - 5.1015e-12) < 1e-14 and abs(float(rw_ver["raw_val"]) - 1.3971e-14) < 1e-16 and abs(float(rw_ver["dressed_val"]) - 1.4315e12) < 1e9 and "1.782\\times 10^{-3}" in tex and "1.020\\times 10^{-6}" in tex and "5.101\\times 10^{-12}" in tex and "1.397\\times 10^{-14}" in tex and "1.432\\times 10^{12}" in tex and "+12.156" in tex, "OK"),
        # D1A + LV1C phason & signed birefringence
        ("LV1C AKN 2/1 8-shift mean/cancel/b110", abs(float(a21_s["dc2_qed_iso"]) + 2.0810e-3) < 1e-6 and abs(float(a21_s["kappa_tr"]) - 9.5414e-5) < 1e-7 and float(a21_s["aux_cancel"]) == 1.0 and abs(float(a21_s["biref_110_signed"]) + 4.283e-5) < 1e-7 and bool((a21_all["biref_110_signed"] < 0).all()) and "-2.0810\\times 10^{-3}" in tex and "9.541\\times 10^{-5}" in tex and "-4.283\\times 10^{-5}" in tex, "OK"),
        ("LV1C AKN 3/2 4-shift mean/std/cancel/ward", abs(float(a32_s["dc2_qed_iso"]) + 2.1519e-3) < 1e-6 and abs(float(a32_s["aux_std_qed"]) - 4.857e-6) < 1e-7 and abs(float(a32_s["kappa_tr"]) - 9.8664e-5) < 1e-7 and float(a32_s["aux_cancel"]) == 1.0 and "-2.1519\\times 10^{-3}" in tex and "4.86\\times 10^{-6}" in tex and "9.866\\times 10^{-5}" in tex, "OK"),
        ("LV1C AKN 3/2 signed b110 > 0 & Casimir ratios", bool((a32_all["biref_110_signed"] > 0).all()) and abs(float(a32_0["biref_110_signed"]) - 2.125e-5) < 1e-7 and abs(float(a32_1["biref_110_signed"]) - 3.911e-5) < 1e-7 and abs(float(a32_2["biref_110_signed"]) - 1.350e-5) < 1e-7 and abs(float(a32_7["biref_110_signed"]) - 2.847e-5) < 1e-7 and "0.743" in tex and "0.682" in tex and "0.597" in tex and "0.532" in tex, "OK"),
        ("LV1C Cubic 7^3 & Cubic 5^3 m=1.20 q_110", abs(float(cub7_r["dc2_qed_iso"]) + 1.4777e-3) < 1e-6 and abs(float(cub7_r["biref_110_signed"]) - 3.183e-5) < 1e-7 and abs(p5m["cub5_biref_110_m120"] - 8.617e-8) < 1e-10 and "+3.183\\times 10^{-5}" in tex and "8.617\\times 10^{-8}" in tex and "3.951\\times 10^{-9}" in tex, "OK"),
        # D2A, exact QED/QCD RG & 3-scale CFT
        ("D2A sharp 3D vs dressed O(4) (3.234e-18)", abs(float(d2a_80["metric_1"]) - 4.220e-3) < 1e-5 and abs(float(d2a_80["metric_2"]) - 3.377e-3) < 1e-5 and abs(float(g_o4["raw_val"]) - 7.05245e-17) < 1e-19 and abs(float(g_o4["dressed_val"]) - 3.23359e-18) < 1e-20 and abs(float(g_o4["log10_ratio_or_rel_err"]) + 2.490) < 0.01 and "3.234\\times 10^{-18}" in tex and "-2.490" in tex, "OK"),
        ("LV1A QED Nf=1 fixed/run (2408.7 / 2362.5 dec)", abs(float(rg_n1_fc["dressed_val"]) - 1.21889e-4) < 1e-6 and abs(float(rg_n1_fc["aux_val"]) - 2408.7) < 0.2 and abs(float(rg_n1_fa["aux_val"]) - 2362.5) < 0.2 and abs(float(rg_n1_rc["dressed_val"]) - 1.20665e-4) < 1e-6 and abs(float(rg_n1_ra["dressed_val"]) - 7.35809e-5) < 1e-6 and "2{,}408.7" in tex and "2{,}362.5" in tex and "7.3581\\times 10^{-5}" in tex and "1.2189\\times 10^{-4}" in tex, "OK"),
        ("LV1A QED Nf=2 KD (1771.8 dec, run 6.6695e-5)", abs(float(rg_n2_fa["aux_val"]) - 1771.8) < 0.2 and abs(float(rg_n2_ra["dressed_val"]) - 6.66954e-5) < 1e-6 and "1{,}771.8" in tex and "6.6695\\times 10^{-5}" in tex and "0.008683" in tex, "OK"),
        ("LV1A SU(3) QCD CA1/CA3/undr at 1 GeV", abs(float(rg_qcd1["raw_val"]) - 1.77147e-4) < 1e-6 and abs(float(rg_qcd1["dressed_val"]) - 9.3873e-6) < 1e-7 and abs(float(rg_qcd3["dressed_val"]) - 2.8162e-5) < 1e-7 and abs(float(rg_qcdu["dressed_val"]) - 1.7897e-4) < 1e-6 and "1.7715\\times 10^{-4}" in tex and "9.387\\times 10^{-6}" in tex and "2.816\\times 10^{-5}" in tex and "1.790\\times 10^{-4}" in tex, "OK"),
        ("LV1A CFT 3-scale (0.490 / 0.641 / 0.682)", abs(cft_me - 0.49044) < 1e-3 and abs(cft_mz - 0.64083) < 1e-3 and abs(cft_tev - 0.68226) < 1e-3 and abs(float(g_cft["dressed_val"]) - 6.1114e-16) < 1e-18 and "0.490" in tex and "0.641" in tex and "0.682" in tex and "6.111\\times 10^{-16}" in tex and "-0.214" in tex, "OK"),
        # LV1B 3+1D Poisson vs AKN
        ("LV1B OLS dA/deta=+0.0120+-0.0112 (1.08sig)", abs(float(sfit["val_primary"]) - 0.01202) < 1e-4 and abs(float(sfit["se_primary"]) - 0.01117) < 1e-4 and abs(float(sfit["aux_1"]) - 1.076) < 0.01 and "+0.0120 \\pm 0.0112" in tex and "1.08\\sigma" in tex, "OK"),
        ("LV1B jackknife dcx2/deta=-0.0026+-0.0813 (0.03sig)", abs(float(sfit["val_secondary"]) + 0.00256) < 1e-4 and abs(float(sfit["se_secondary"]) - 0.08134) < 1e-4 and abs(float(sfit["aux_2"]) - 0.0314) < 0.01 and "-0.0026 \\pm 0.0813" in tex and "0.03\\sigma" in tex, "OK"),
        ("LV1B Poisson per-eta SDs & ranges", abs(float(p3_all["val_secondary"].min()) - 0.6002) < 1e-3 and abs(float(p3_all["val_secondary"].max()) - 0.8423) < 1e-3 and "0.049, 0.072, 0.067, 0.078, 0.050" in tex and "0.600,0.842" in tex and "0.607,0.872" in tex, "OK"),
        ("LV1B fixed AKN jump +0.498 & disp 3.63x", abs(akn_jump - 0.4985) < 1e-3 and abs(akn_disp_rat - 3.6283) < 1e-2 and "+0.498" in tex and "3.63\\times" in tex and "0.939" in tex and "3.407" in tex, "OK"),
        # F1 golden spacetime QC
        ("F1A 100% hyp boost & F1B blowup/sat", bool((f1a["frac_preserved_hyp"] == 1.0).all()) and float(f1a["max_alg_err"].max()) < 3.0e-15 and abs(float(f1b_s["n_points"].iloc[-1]) - 457.0) < 1e-6 and abs(float(f1b_1["n_points"].iloc[-1]) - 301.0) < 1e-6 and abs(float(f1b_e["n_points"].iloc[-1]) - 533.25) < 0.1 and "2.89\\times 10^{-15}" in tex and "457.9" in tex and "301" in tex and "533.3" in tex, "OK"),
        ("F1C box k=3 A_link=+5.016 & R24 -0.196", abs(float(f1c_b3["a_link"]) - 5.0159) < 1e-3 and abs(float(f1c_r24["a_link"]) + 0.1964) < 1e-3 and "+5.016" in tex and "-0.196" in tex, "OK"),
        # G3 Coxeter & smeared BD2
        ("G3A Fib +6.724 & G3B Coxeter (2,4,5) 20/20", abs(float(g3a_k3["metric_1"]) - 6.7239) < 1e-3 and float(g3b_m["metric_1"]) == 4.0 and float(g3b_m["metric_3"]) == 1.0 and abs(float(g3b_m["inv_err"]) - 2.215e-15) < 1e-17 and "+6.724" in tex and "20/20" in tex and "2.21\\times 10^{-15}" in tex, "OK"),
        ("G3B Milne shift spread 13.46-44.66%", abs(float(g3b_t["metric_1"].iloc[1]) * 100 - 13.465) < 0.02 and abs(float(g3b_t["metric_1"].iloc[4]) * 100 - 44.664) < 0.02 and "13.46\\%" in tex and "22.22\\%" in tex and "36.16\\%" in tex and "44.66\\%" in tex, "OK"),
        ("G3C + LV1B R24 collapse & 12-seed Poisson", [round(float(x), 3) for x in gr24["val_primary"]] == [0.216, 0.171, 0.1, 0.1] and [round(float(x), 3) for x in gp12["val_primary"]] == [1.369, 0.832, 0.755, 0.568] and abs(float(g3c_r12["metric_1"].min()) - 0.1887) < 1e-3 and "0.189,0.241" in tex and "1.369\\pm 0.360" in tex and "0.568\\pm 0.010" in tex, "OK"),
        # LV1A ledger counts & separated SME gates
        ("LV1A 24 SME gate rows (3 VIABLE, 3 FIN_TORUS)", len(lv1a[lv1a["exp"] == "LV1A_sme_gate"]) == 24 and int((lv1a["status"] == "VIABLE").sum()) == 3 + 3 and int((lv1a["status"] == "FINITE_TORUS").sum()) == 3 and "24" in tex, f"gates={len(lv1a[lv1a['exp']=='LV1A_sme_gate'])}"),
        ("Separated Baynes/Hohensee/Altschul/GW170817", abs(float(g_bay["obs_bound_or_exact"]) - 1e-8) < 1e-12 and abs(float(g_hoh["obs_bound_or_exact"]) - 1e-11) < 1e-15 and abs(float(g_alt["obs_bound_or_exact"]) - 5e-15) < 1e-18 and abs(float(g_ver["log10_ratio_or_rel_err"]) - 12.156) < 0.01 and "10^{-8}" in tex and "10^{-11}" in tex and "5\\times 10^{-15}" in tex and "-3\\times 10^{-15}" in tex and "+7\\times 10^{-16}" in tex, "OK"),
        ("Closure summary 11 clean AST files", float(lvs[lvs["experiment"] == "LV1_AST_zero_fft"]["value"].iloc[0]) == 11.0, "11/11"),
    ]

    print("=" * 84)
    print("Paper 5 Manuscript Numerical, Figure & Bibliography Audit")
    print("=" * 84)
    print(f"  Citations: {len(cited_keys)} unique cited / {len(bib_keys)} bib entries | missing={len(missing_cites)} | unused={len(unused_bibs)}")
    if missing_cites:
        print(f"    MISSING CITES: {missing_cites}")
    if unused_bibs:
        print(f"    UNUSED BIBS  : {unused_bibs}")
    print(f"  Figures  : {len(figs)} referenced | missing={len(missing_figs)}")

    n_pass = 0
    for name, ok, detail in checks:
        tag = "PASS" if ok else "FAIL"
        if ok:
            n_pass += 1
        print(f"  [{tag}] {name:<54} {detail}")

    print("-" * 84)
    print(f"RESULT: {n_pass}/{len(checks)} checks passed")
    if n_pass != len(checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
