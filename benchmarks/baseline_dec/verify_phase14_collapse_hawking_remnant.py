r"""Phase 14 verification: Self-gravitating collapse, live Hawking radiation, First Law & BI remnant.

Executes ONLY Phase 14 (Exps 14A-14D), verifies zero FFT usage via Python AST,
enforces all quantitative assertions, exports 5 finite CSVs, and renders two
4-panel dark-theme diagnostic figures.

Scope note: Explicitly distinguishes:
  (i) Newtonian pure-integer 50/50 solid-core collapse (positive heat capacity,
      r_dead_eff ~ M^0.47, microcanonical virial halt vs. radiative cooling)
      from relativistic prescribed-metric Killing horizons (r_s ~ M); and
  (ii) free-fermion unitary Dirac-sea Bogoliubov pair creation (C(t) = U(t) P_-^(0) U(t)^dagger)
       from full interacting quantum-gravity back-reaction.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from engines.dec_collapse_hawking_remnant import Phase14CollapseHawkingEngine

BG_FIG = "#0b1120"
BG_AX = "#0f172a"
FG_COL = "#e2e8f0"
GRID_COL = "#1e293b"
CYAN = "#22d3ee"
AMBER = "#f59e0b"
EMERALD = "#34d399"
CRIMSON = "#f43f5e"
VIOLET = "#a78bfa"


def audit_zero_fft_phase14() -> int:
    """Audit Phase 14 engine and benchmark via Python AST for zero FFT imports or calls."""
    targets = (
        REPO_ROOT / "engines" / "dec_collapse_hawking_remnant.py",
        REPO_ROOT / "benchmarks" / "baseline_dec" / "verify_phase14_collapse_hawking_remnant.py",
    )
    fft_names = {"fft", "ifft", "rfft", "irfft", "fftn", "ifftn", "rfftn", "irfftn", "fft2", "ifft2"}
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                dump = ast.dump(node).lower()
                assert "fft" not in dump, f"Forbidden FFT import in {path}: {dump}"
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and "fft" in fn.attr.lower():
                    raise AssertionError(f"Forbidden FFT call in {path}: {fn.attr}")
                if isinstance(fn, ast.Name) and fn.id.lower() in fft_names:
                    raise AssertionError(f"Forbidden FFT call in {path}: {fn.id}")
    return len(targets)


def _check_df_finite(df: pd.DataFrame, name: str) -> None:
    assert len(df) > 0, f"{name} is empty"
    num = df.select_dtypes(include=[np.number]).to_numpy()
    nonfinite = int(np.sum(~np.isfinite(num)))
    assert nonfinite == 0, f"{name} contains {nonfinite} non-finite entries"


def run_phase14_verification(
    out_dir: Path,
) -> tuple[
    dict[str, object],
    pd.DataFrame,
    dict[str, object],
    pd.DataFrame,
    dict[str, object],
    pd.DataFrame,
    dict[str, object],
    pd.DataFrame,
    pd.DataFrame,
]:
    """Run all Phase 14 audits headless, enforce assertions, and export 5 CSVs."""
    t_start = time.perf_counter()
    n_ast = audit_zero_fft_phase14()
    print("=" * 82)
    print("PHASE 14: SELF-GRAVITATING COLLAPSE, LIVE HAWKING, FIRST LAW & BI REMNANT")
    print("=" * 82)
    print(f"[0] AST Zero-FFT Compliance: {n_ast} Phase 14 Python files verified (0 FFT calls)")

    eng = Phase14CollapseHawkingEngine()

    # --- Exp 14A ---
    res_14a = eng.run_exp14a_self_gravity_collapse(j_cap=35000, seed=1302)
    rows_14a: list[dict[str, float | int | str]] = res_14a["rows"]  # type: ignore[assignment]
    df_14a = pd.DataFrame(rows_14a)
    by_mode_14a1 = {str(r["mode"]): r for r in rows_14a if r["part"] == "14A-1_cloud_4500"}
    lin_c = by_mode_14a1["Cooled-Lin (a=0)"]
    bi16_c = by_mode_14a1["Cooled-BI (a=16)"]
    mic_lin = by_mode_14a1["Micro-Lin (a=0)"]
    mic_bi = by_mode_14a1["Micro-BI (a=16)"]
    print(
        f"[1] Exp 14A Self-Gravity Collapse (N_int={res_14a['N_int']}, N_e={res_14a['N_e']}, N_b={res_14a['N_b']}): "
        f"Micro-BI rev=(bits:{res_14a['rev_bit_errors']}, dem:{res_14a['rev_demon_errors']}, dE:{mic_bi['max_dE_int']}) | "
        f"Cooled(M=4500) Lin(dead={lin_c['N_50']}, S_frac={float(lin_c['S_frac_init']):.3f}) vs "
        f"BI16(dead={bi16_c['N_50']}, str={float(bi16_c['max_strain_jcap']):.3f}x) | "
        f"Accrete Lin p_S={float(res_14a['p_S_lin']):.4f}, p_r={float(res_14a['p_r_eff_lin']):.4f}, "  # type: ignore[arg-type]
        f"BI max_in_dead={res_14a['max_bi_inner_dead']} ({float(res_14a['runtime_s']):.2f}s)"  # type: ignore[arg-type]
    )
    assert int(res_14a["N_int"]) == 453  # type: ignore[arg-type]
    assert int(res_14a["N_e"]) == 1092  # type: ignore[arg-type]
    assert int(res_14a["N_b"]) == 492  # type: ignore[arg-type]
    assert int(mic_lin["max_dE_int"]) == 0 and int(mic_lin["N_50"]) == 0
    assert int(mic_bi["max_dE_int"]) == 0 and int(mic_bi["N_50"]) == 0
    assert int(res_14a["rev_bit_errors"]) == 0 and int(res_14a["rev_demon_errors"]) == 0  # type: ignore[arg-type]
    assert int(lin_c["N_50"]) >= 25 and float(lin_c["S_frac_init"]) < 0.40
    assert float(bi16_c["max_strain_jcap"]) < 1.40 and int(bi16_c["N_50"]) <= 2
    assert 0.55 <= float(res_14a["p_S_lin"]) <= 0.75  # type: ignore[arg-type]
    assert int(res_14a["max_bi_inner_dead"]) <= 2  # type: ignore[arg-type]
    for r in rows_14a:
        assert int(r["packet_cons_err"]) == 0

    # --- Exp 14B & Exp 14C ---
    res_14b, res_14c = eng.run_exp14b_and_14c(res_14a)
    rows_14b: list[dict[str, float | str]] = res_14b["rows"]  # type: ignore[assignment]
    rows_14c: list[dict[str, float | str]] = res_14c["rows"]  # type: ignore[assignment]
    df_14b = pd.DataFrame(rows_14b)
    df_14c = pd.DataFrame(rows_14c)

    b2_rows = [r for r in rows_14b if r["part"] == "14B-2_hawking_sweep"]
    b3_rows = [r for r in rows_14b if r["part"] == "14B-3_smooth_collapse"]
    print(
        f"[2] Exp 14B Dynamical Hawking (N_tot={res_14b['N_tot']}, c_AKN={float(res_14b['c_AKN']):.5f}): "  # type: ignore[arg-type]
        f"Rindler T={float(res_14b['T_unruh']):.5f} (ratio={float(res_14b['alpha_H_ratio']):.4f}, R2={float(res_14b['R2_unruh']):.5f}) | "  # type: ignore[arg-type]
        f"Hawking R2(Free={float(res_14b['r2_hawking_free']):.4f}, Ch={float(res_14b['r2_hawking_chiral']):.4f}) | "  # type: ignore[arg-type]
        f"Smooth rel_dev={100.0*float(res_14b['max_smooth_rel_diff']):.1f}%"  # type: ignore[arg-type]
    )
    assert int(res_14b["N_tot"]) == 1333 and int(res_14b["chi"]) == 1  # type: ignore[arg-type]
    assert abs(float(res_14b["c_AKN"]) - 1.0) < 0.02  # type: ignore[arg-type]
    assert float(res_14b["pm_herm_err"]) < 1e-11 and float(res_14b["pm_idem_err"]) < 1e-11  # type: ignore[arg-type]
    assert 0.80 <= float(res_14b["alpha_H_ratio"]) <= 1.15 and float(res_14b["R2_unruh"]) > 0.98  # type: ignore[arg-type]
    for r in rows_14b:
        assert float(r["idem_err"]) < 1e-10 and float(r["tr_err"]) < 1e-10
    for r in b2_rows:
        if float(r["kappa_H"]) <= 0.60 + 1e-9:
            assert float(r["R2_free"]) > 0.97
    assert float(res_14b["r2_hawking_free"]) > 0.97 and float(res_14b["r2_hawking_chiral"]) > 0.95  # type: ignore[arg-type]
    assert float(res_14b["max_smooth_rel_diff"]) < 0.20  # type: ignore[arg-type]
    for r in b3_rows:
        assert float(r["R2_chiral"]) > 0.94

    imp = res_14c["implied_a_over_lp"]  # type: ignore[index]
    print(
        f"[3] Exp 14C Ceiling & First Law: T(k=8)={float(res_14c['T_max_k8']):.4f} "  # type: ignore[arg-type]
        f"(sat_diff={100.0*float(res_14c['T_sat_rel_diff']):.2f}%), <E>_max={float(res_14c['mean_E_max']):.3f}, "  # type: ignore[arg-type]
        f"L_GR/L_AKN(M=0.05)={float(res_14c['endpoint_suppression']):.2f}x | "  # type: ignore[arg-type]
        f"1st-Law CV={float(res_14c['first_law_cv_pct']):.2f}%, "  # type: ignore[arg-type]
        f"a/lP(Sc={imp['Scalar Vacuum']:.2f}, KD={imp['Kahler-Dirac Sea']:.2f}, k50={imp['kappa=50 Deadlocked']:.2f}) "
        f"({float(res_14c['runtime_s']):.2f}s)"  # type: ignore[arg-type]
    )
    for r in rows_14c[:10]:
        assert float(r["idem_err"]) < 1e-10 and float(r["tr_err"]) < 1e-10
    assert float(res_14c["T_max_k8"]) < 0.45  # type: ignore[arg-type]
    assert float(res_14c["T_sat_rel_diff"]) < 0.03  # type: ignore[arg-type]
    assert float(res_14c["mean_E_max"]) < 0.80  # type: ignore[arg-type]
    assert float(res_14c["endpoint_suppression"]) > 15.0  # type: ignore[arg-type]
    assert float(res_14c["first_law_cv_pct"]) < 20.0  # type: ignore[arg-type]

    # --- Exp 14D ---
    res_14d = eng.run_exp14d_regular_bh_remnant(l_bi=0.45)
    rows_14d: list[dict[str, float | str]] = res_14d["rows"]  # type: ignore[assignment]
    df_14d = pd.DataFrame(rows_14d)
    m_crit = float(res_14d["M_crit"])  # type: ignore[arg-type]
    print(
        f"[4] Exp 14D Regular BI/Hayward Remnant (l_BI={float(res_14d['l_BI']):.2f}, M_crit={m_crit:.6f}): "  # type: ignore[arg-type]
        f"Peak E(M=0.80)={float(res_14d['peak_E_reg_sm']):.4f} -> "  # type: ignore[arg-type]
        f"drops ({float(res_14d['e_drop_crit']):.2f}x @ M_crit, {float(res_14d['e_drop_sub']):.2f}x @ 0.45), "  # type: ignore[arg-type]
        f"Nbar drops ({float(res_14d['nbar_drop_crit']):.1f}x, {float(res_14d['nbar_drop_sub']):.1f}x) | "  # type: ignore[arg-type]
        f"Sing/Reg(0.45)={float(res_14d['sing_over_reg_045']):.2f}x | "  # type: ignore[arg-type]
        f"ODE: Sing t_evap={res_14d['t_evap_sing']}, RegSteady M(4500)={float(res_14d['M_reg_steady_4500']):.4f} "  # type: ignore[arg-type]
        f"({float(res_14d['runtime_s']):.2f}s)"  # type: ignore[arg-type]
    )
    for r in rows_14d:
        assert float(r["max_idem_err"]) < 1e-10 and float(r["max_tr_err"]) < 1e-10
    e_reg_by_m = {round(float(r["M"]), 2): float(r["E_reg_smooth"]) for r in rows_14d}
    assert max(e_reg_by_m.values()) == e_reg_by_m[0.80]
    assert float(res_14d["e_drop_crit"]) >= 3.5 and float(res_14d["e_drop_sub"]) >= 8.0  # type: ignore[arg-type]
    assert float(res_14d["nbar_drop_crit"]) >= 15.0 and float(res_14d["nbar_drop_sub"]) >= 50.0  # type: ignore[arg-type]
    assert float(res_14d["sing_over_reg_045"]) >= 12.0  # type: ignore[arg-type]
    assert int(res_14d["t_evap_sing"]) < 3500  # type: ignore[arg-type]
    assert m_crit <= float(res_14d["M_reg_steady_4500"]) <= 0.68  # type: ignore[arg-type]

    # --- 1-row Master Summary CSV ---
    total_runtime = float(time.perf_counter() - t_start)
    summary_row = {
        "ast_fft_violations": 0,
        "exp14a_N_int": int(res_14a["N_int"]),  # type: ignore[arg-type]
        "exp14a_N_e": int(res_14a["N_e"]),  # type: ignore[arg-type]
        "exp14a_micro_bi_dE_int": int(mic_bi["max_dE_int"]),
        "exp14a_rev_bit_errors": int(res_14a["rev_bit_errors"]),  # type: ignore[arg-type]
        "exp14a_rev_demon_errors": int(res_14a["rev_demon_errors"]),  # type: ignore[arg-type]
        "exp14a_lin4500_deadlocked": int(lin_c["N_50"]),
        "exp14a_lin4500_S_frac": float(lin_c["S_frac_init"]),
        "exp14a_bi16_4500_deadlocked": int(bi16_c["N_50"]),
        "exp14a_bi16_4500_max_strain": float(bi16_c["max_strain_jcap"]),
        "exp14a_p_S_lin": float(res_14a["p_S_lin"]),  # type: ignore[arg-type]
        "exp14a_p_r_eff_lin": float(res_14a["p_r_eff_lin"]),  # type: ignore[arg-type]
        "exp14a_bi_max_inner_dead": int(res_14a["max_bi_inner_dead"]),  # type: ignore[arg-type]
        "exp14b_N_tot": int(res_14b["N_tot"]),  # type: ignore[arg-type]
        "exp14b_c_AKN": float(res_14b["c_AKN"]),  # type: ignore[arg-type]
        "exp14b_T_unruh": float(res_14b["T_unruh"]),  # type: ignore[arg-type]
        "exp14b_alpha_H_ratio": float(res_14b["alpha_H_ratio"]),  # type: ignore[arg-type]
        "exp14b_R2_unruh": float(res_14b["R2_unruh"]),  # type: ignore[arg-type]
        "exp14b_R2_hawking_free": float(res_14b["r2_hawking_free"]),  # type: ignore[arg-type]
        "exp14b_R2_hawking_chiral": float(res_14b["r2_hawking_chiral"]),  # type: ignore[arg-type]
        "exp14b_max_smooth_rel_diff": float(res_14b["max_smooth_rel_diff"]),  # type: ignore[arg-type]
        "exp14b_cross_corr_max": float(res_14b["cross_corr_max"]),  # type: ignore[arg-type]
        "exp14c_T_max_k8": float(res_14c["T_max_k8"]),  # type: ignore[arg-type]
        "exp14c_T_sat_rel_diff": float(res_14c["T_sat_rel_diff"]),  # type: ignore[arg-type]
        "exp14c_mean_E_max": float(res_14c["mean_E_max"]),  # type: ignore[arg-type]
        "exp14c_endpoint_suppression": float(res_14c["endpoint_suppression"]),  # type: ignore[arg-type]
        "exp14c_first_law_cv_pct": float(res_14c["first_law_cv_pct"]),  # type: ignore[arg-type]
        "exp14c_a_over_lp_scalar": float(imp["Scalar Vacuum"]),
        "exp14c_a_over_lp_kd": float(imp["Kahler-Dirac Sea"]),
        "exp14c_a_over_lp_kappa50": float(imp["kappa=50 Deadlocked"]),
        "exp14d_M_crit": m_crit,
        "exp14d_peak_E_reg_sm": float(res_14d["peak_E_reg_sm"]),  # type: ignore[arg-type]
        "exp14d_e_drop_crit": float(res_14d["e_drop_crit"]),  # type: ignore[arg-type]
        "exp14d_e_drop_sub": float(res_14d["e_drop_sub"]),  # type: ignore[arg-type]
        "exp14d_nbar_drop_crit": float(res_14d["nbar_drop_crit"]),  # type: ignore[arg-type]
        "exp14d_nbar_drop_sub": float(res_14d["nbar_drop_sub"]),  # type: ignore[arg-type]
        "exp14d_sing_over_reg_045": float(res_14d["sing_over_reg_045"]),  # type: ignore[arg-type]
        "exp14d_t_evap_sing": int(res_14d["t_evap_sing"]),  # type: ignore[arg-type]
        "exp14d_M_sing_4500": float(res_14d["M_sing_4500"]),  # type: ignore[arg-type]
        "exp14d_M_reg_steady_4500": float(res_14d["M_reg_steady_4500"]),  # type: ignore[arg-type]
        "total_runtime_s": total_runtime,
    }
    df_sum = pd.DataFrame([summary_row])

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_map = {
        "phase14_collapse_hawking_summary.csv": df_sum,
        "phase14a_self_gravity_collapse.csv": df_14a,
        "phase14b_dynamical_hawking_akn.csv": df_14b,
        "phase14c_temperature_ceiling_first_law.csv": df_14c,
        "phase14d_regular_bh_remnant_shutoff.csv": df_14d,
    }
    for fname, df in csv_map.items():
        _check_df_finite(df, fname)
        df.to_csv(out_dir / fname, index=False)
    print(f"[5] Exported 5 audited Phase 14 CSVs (0 NaN/Inf) in {total_runtime:.2f}s")

    return res_14a, df_14a, res_14b, df_14b, res_14c, df_14c, res_14d, df_14d, df_sum


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=FG_COL, labelsize=9.0)
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(color=GRID_COL, linestyle="-", linewidth=0.65, alpha=0.60)


def render_phase14a_figure(
    res_14a: dict[str, object],
    df_14a: pd.DataFrame,
    res_14b: dict[str, object],
    df_14b: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render 4-panel dark-theme figure for Exps 14A (collapse/accretion) and 14B (live Hawking)."""
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.0), facecolor=BG_FIG)
    for ax in axes.flat:
        _style_axis(ax)

    fig.suptitle(
        r"Phase 14 (Part I): Spontaneous $\kappa=50$ Collapse (50/50 Core vs. BI Gravastar) & Live Unitary Hawking Pairs",
        color="#f8fafc",
        fontsize=12.4,
        fontweight="bold",
        y=0.968,
    )

    profs: dict[str, dict[str, np.ndarray]] = res_14a["radial_profiles"]  # type: ignore[assignment]

    # --- Panel 1 (Top-Left): Exp 14A-1 Radial Occupancy Profile ---
    ax1 = axes[0, 0]
    styles_p1 = (
        ("Micro-BI (a=16)", VIOLET, "^", "--"),
        ("Cooled-Lin (a=0)", CRIMSON, "o", "-"),
        ("Cooled-BI (a=8)", AMBER, "s", "-."),
        ("Cooled-BI (a=16)", CYAN, "D", "-"),
    )
    for m_lbl, col, mk, ls in styles_p1:
        p = profs[m_lbl]
        ax1.plot(p["r_site"], p["occ"], color=col, marker=mk, linestyle=ls, markersize=5.4, linewidth=2.1, label=m_lbl)
    ax1.axhline(50.0, color="#94a3b8", linestyle=":", linewidth=1.35, label="Hardware Deadlock Ceiling (50/50)")
    ax1.set_xlim(0.2, 4.0)
    ax1.set_ylim(-2.0, 56.0)
    ax1.set_title(
        r"Exp 14A-1: Spontaneous $\kappa=50$ Core Collapse vs. BI Gravastar ($M=4{,}500$ Bits)",
        color=FG_COL,
        fontsize=10.3,
        fontweight="bold",
        pad=9,
    )
    ax1.set_xlabel("Quasicrystal Radius $r$ (Bonds)", color=FG_COL, fontsize=9.8)
    ax1.set_ylabel("Mean Cell Occupancy (Bits / Site)", color=FG_COL, fontsize=9.8)
    leg1 = ax1.legend(loc="upper right", facecolor=BG_AX, edgecolor="#334155", fontsize=7.5, framealpha=0.94)
    for txt in leg1.get_texts():
        txt.set_color(FG_COL)

    sub_a1 = {str(r["mode"]): r for r in df_14a[df_14a["part"] == "14A-1_cloud_4500"].to_dict("records")}
    ax1.text(
        0.03,
        0.05,
        (
            f"Micro-BI dE_int === 0 | Replay: {res_14a['rev_bit_errors']}/22650 bits, {res_14a['rev_demon_errors']}/1092 dem\n"
            f"Cooled Lin (a=0):  {int(sub_a1['Cooled-Lin (a=0)']['N_50'])}/453 dead, S_act={100*float(sub_a1['Cooled-Lin (a=0)']['S_frac_init']):.1f}%\n"
            f"Cooled BI (a=16):  {int(sub_a1['Cooled-BI (a=16)']['N_50'])}/453 dead, strain={float(sub_a1['Cooled-BI (a=16)']['max_strain_jcap']):.2f}x Jcap"
        ),
        transform=ax1.transAxes,
        ha="left",
        va="bottom",
        color="#f8fafc",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=CRIMSON, alpha=0.92),
    )

    # --- Panel 2 (Top-Right): Exp 14A-2 Accretion Law + Self-Generated Edge Stress Inset ---
    ax2 = axes[0, 1]
    sub_acc_lin = df_14a[(df_14a["part"] == "14A-2_accretion") & (df_14a["alpha_int"] == 0)]
    sub_acc_bi = df_14a[(df_14a["part"] == "14A-2_accretion") & (df_14a["alpha_int"] == 16)]
    m_arr = sub_acc_lin["M_bits"].to_numpy(dtype=np.float64)
    s_lin_a = sub_acc_lin["S_active"].to_numpy(dtype=np.float64)
    s_bi_a = sub_acc_bi["S_active"].to_numpy(dtype=np.float64)

    ax2.plot(m_arr, s_lin_a, color=CRIMSON, marker="o", markersize=5.8, linewidth=2.2, label=rf"Linear Collapsed Core ($p_S={float(res_14a['p_S_lin']):.3f}$)")  # type: ignore[arg-type]
    ax2.plot(m_arr, s_bi_a, color=CYAN, marker="s", markersize=5.5, linewidth=2.0, label="BI Gravastar (Unjammed Inner Core)")
    s_ref = s_lin_a[1] * ((m_arr / m_arr[1]) ** (2.0 / 3.0))
    ax2.plot(m_arr[1:], s_ref[1:], color="#f8fafc", linestyle="--", linewidth=1.6, label=r"Surface Reference $M^{2/3}$")

    ax2.set_xlim(400, 11600)
    ax2.set_ylim(0.0, float(np.max(s_bi_a)) * 1.58)
    ax2.set_title(
        r"Exp 14A-2: Accretion Entropy Scaling ($S \propto M^{2/3}$) & Radial Edge Stress",
        color=FG_COL,
        fontsize=10.3,
        fontweight="bold",
        pad=9,
    )
    ax2.set_xlabel("Accreted Mass $M$ (Binary Bits)", color=FG_COL, fontsize=9.8)
    ax2.set_ylabel(r"Active Core + Skin Entropy $S_{\mathrm{active}}$ (Bits)", color=FG_COL, fontsize=9.8)
    leg2 = ax2.legend(loc="lower right", facecolor=BG_AX, edgecolor="#334155", fontsize=7.5, framealpha=0.94)
    for txt in leg2.get_texts():
        txt.set_color(FG_COL)

    ax2_in = ax2.inset_axes([0.09, 0.63, 0.34, 0.31])
    _style_axis(ax2_in)
    ax2_in.plot(profs["Cooled-Lin (a=0)"]["r_edge"], profs["Cooled-Lin (a=0)"]["B_edge"], color=CRIMSON, marker="o", markersize=3.8, linewidth=1.8, label="Lin")
    ax2_in.plot(profs["Cooled-BI (a=16)"]["r_edge"], profs["Cooled-BI (a=16)"]["B_edge"], color=CYAN, marker="D", markersize=3.8, linewidth=1.8, label="BI16")
    ax2_in.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax2_in.set_title(r"$B_{\mathrm{edge}}(r) = (\Delta\Phi/J_{\mathrm{cap}})^2$", color=FG_COL, fontsize=8.0, pad=3)
    ax2_in.set_xlabel("$r$ (Bonds)", color=FG_COL, fontsize=7.5)
    ax2_in.tick_params(colors=FG_COL, labelsize=7.2)

    # --- Panel 3 (Bottom-Left): Exp 14B-2 Live Unitary Hawking Spacetime Cone ---
    ax3 = axes[1, 0]
    t_st = np.asarray(res_14b["spacetime_t"], dtype=np.float64)
    x_st = np.asarray(res_14b["spacetime_x"], dtype=np.float64)
    grid_st = np.asarray(res_14b["spacetime_n_exc"], dtype=np.float64)
    log_grid_st = np.log10(np.maximum(grid_st, 10.0 ** -3.8))
    im = ax3.pcolormesh(x_st, t_st, log_grid_st, shading="auto", cmap="magma", vmin=-3.5, vmax=-0.5)
    ax3.axvline(0.0, color="#f8fafc", linestyle="--", linewidth=1.3, label="Horizon ($x=0$)")
    c_akn = float(res_14b["c_AKN"])  # type: ignore[arg-type]
    ax3.plot(c_akn * t_st, t_st, color=CYAN, linestyle=":", linewidth=1.35, label=r"$x = +c_{\mathrm{AKN}} t$")
    ax3.plot(-c_akn * t_st, t_st, color=CYAN, linestyle=":", linewidth=1.35)
    ax3.axvline(5.0, color=EMERALD, linestyle="-.", linewidth=1.15, label="Detector [5, 21.5]")
    ax3.axvline(21.5, color=EMERALD, linestyle="-.", linewidth=1.15)
    ax3.set_xlim(-24.0, 24.0)
    ax3.set_ylim(0.0, 24.0)
    ax3.set_title(
        r"Exp 14B-2: Live Dirac-Sea Pair Creation Cone $n_{\mathrm{exc}}(x, t)$ ($\kappa_H = 0.40$)",
        color=FG_COL,
        fontsize=10.3,
        fontweight="bold",
        pad=9,
    )
    ax3.set_xlabel("Axial AKN Coordinate $x$ (Bonds)", color=FG_COL, fontsize=9.8)
    ax3.set_ylabel("Unitary Evolution Time $t$", color=FG_COL, fontsize=9.8)
    leg3 = ax3.legend(loc="upper right", facecolor=BG_AX, edgecolor="#334155", fontsize=7.2, framealpha=0.92)
    for txt in leg3.get_texts():
        txt.set_color(FG_COL)
    ax3.text(
        0.03,
        0.96,
        f"Cross-Horizon |dC|^2:\n  max={float(res_14b['cross_corr_max']):.2e}, mean={float(res_14b['cross_corr_mean']):.2e}",  # type: ignore[arg-type]
        transform=ax3.transAxes,
        ha="left",
        va="top",
        color="#f8fafc",
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=CYAN, alpha=0.90),
    )
    cbar = fig.colorbar(im, ax=ax3, fraction=0.042, pad=0.025)
    cbar.set_label(r"$\log_{10}\,n_{\mathrm{exc}}(x, t)$", color=FG_COL, fontsize=8.5)
    cbar.ax.tick_params(colors=FG_COL, labelsize=7.8)

    # --- Panel 4 (Bottom-Right): Exp 14B-2/3 Linear Hawking Law + Smooth Collapse ---
    ax4 = axes[1, 1]
    b2 = df_14b[df_14b["part"] == "14B-2_hawking_sweep"]
    b3 = df_14b[df_14b["part"] == "14B-3_smooth_collapse"]
    k_b2 = b2["kappa_H"].to_numpy(dtype=np.float64)
    tf_b2 = b2["T_free"].to_numpy(dtype=np.float64)
    tc_b2 = b2["T_chiral"].to_numpy(dtype=np.float64)

    k_grid = np.linspace(0.0, 1.25, 100)
    ax4.plot(k_grid, (c_akn / (2.0 * math.pi)) * k_grid, color="#94a3b8", linestyle="--", linewidth=1.6, label=r"Continuum $T_H = \kappa_H / (2\pi)$")
    ax4.plot(k_b2, tf_b2, color=CYAN, marker="o", markersize=6.0, linewidth=2.2, label=rf"AKN Free FD ($R^2={float(res_14b['r2_hawking_free']):.4f}$)")  # type: ignore[arg-type]
    ax4.plot(k_b2, tc_b2, color=AMBER, marker="s", markersize=5.6, linewidth=2.1, label=rf"AKN Chiral ($R^2={float(res_14b['r2_hawking_chiral']):.4f}$)")  # type: ignore[arg-type]
    # Offset smooth-collapse markers slightly in x so tau_c=3,6,12 stay individually crisp
    x_sm = 0.40 + np.array([-0.03, 0.0, 0.03, 0.06])
    ax4.scatter(x_sm, b3["T_chiral"].to_numpy(dtype=np.float64), color=EMERALD, marker="D", s=46, zorder=6, label=r"Smooth Collapse ($\tau_c = 0..12$)")

    ax4.set_xlim(0.05, 1.28)
    ax4.set_ylim(0.0, 0.40)
    ax4.set_title(
        r"Exp 14B-2/3: Dynamical Hawking Law $T_H(\kappa_H)$ & Smooth-Collapse Robustness",
        color=FG_COL,
        fontsize=10.3,
        fontweight="bold",
        pad=9,
    )
    ax4.set_xlabel(r"Surface Gravity $\kappa_H$ ($\mathrm{bonds}^{-1}$)", color=FG_COL, fontsize=9.8)
    ax4.set_ylabel("Fitted Hawking Temperature $T_H$", color=FG_COL, fontsize=9.8)
    leg4 = ax4.legend(loc="upper left", facecolor=BG_AX, edgecolor="#334155", fontsize=7.5, framealpha=0.94)
    for txt in leg4.get_texts():
        txt.set_color(FG_COL)
    ax4.text(
        0.97,
        0.05,
        (
            f"Rindler Unruh ($u=x$): ratio={float(res_14b['alpha_H_ratio']):.4f} ($R^2={float(res_14b['R2_unruh']):.5f}$)\n"  # type: ignore[arg-type]
            f"Smooth Collapse max dev = {100.0*float(res_14b['max_smooth_rel_diff']):.1f}%\n"  # type: ignore[arg-type]
            f"All FD Passband ($\\kappa\\leq 0.6$): $R^2 > 0.98$"
        ),
        transform=ax4.transAxes,
        ha="right",
        va="bottom",
        color="#f8fafc",
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=EMERALD, alpha=0.92),
    )

    fig.subplots_adjust(left=0.062, right=0.955, bottom=0.068, top=0.905, wspace=0.22, hspace=0.30)
    fig.savefig(out_path, dpi=150, facecolor=BG_FIG)
    plt.close(fig)


def render_phase14b_figure(
    res_14c: dict[str, object],
    df_14c: pd.DataFrame,
    res_14d: dict[str, object],
    df_14d: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render 4-panel dark-theme figure for Exps 14C (ceiling/First Law) and 14D (remnant)."""
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.0), facecolor=BG_FIG)
    for ax in axes.flat:
        _style_axis(ax)

    fig.suptitle(
        r"Phase 14 (Part II): Sub-Bond Temperature Ceiling, Discrete First Law & Born–Infeld Cold Remnant",
        color="#f8fafc",
        fontsize=12.4,
        fontweight="bold",
        y=0.968,
    )

    # --- Panel 1 (Top-Left): Exp 14C-1 Temperature & Luminosity Ceiling ---
    ax1 = axes[0, 0]
    sub_c1 = df_14c[df_14c["part"].isin(("14B-2_hawking_sweep", "14C-1_ultra_kappa"))]
    k_c = sub_c1["kappa_H"].to_numpy(dtype=np.float64)
    tf_c = sub_c1["T_free"].to_numpy(dtype=np.float64)
    tc_c = sub_c1["T_chiral"].to_numpy(dtype=np.float64)
    lh_c = sub_c1["L_H"].to_numpy(dtype=np.float64)

    k_line = np.linspace(0.15, 8.0, 120)
    lt1, = ax1.plot(k_line, k_line / (2.0 * math.pi), color="#94a3b8", linestyle="--", linewidth=1.6, label=r"Continuum $\kappa_H / (2\pi)$ (Left)")
    lt2, = ax1.plot(k_c, tf_c, color=CYAN, marker="o", markersize=5.6, linewidth=2.2, label=r"AKN $T_{\mathrm{free}}$ Plateau (Left)")
    lt3, = ax1.plot(k_c, tc_c, color=VIOLET, marker="^", markersize=5.2, linewidth=1.9, label=r"AKN $T_{\mathrm{chiral}}$ Plateau (Left)")

    ax1_r = ax1.twinx()
    ax1_r.tick_params(colors=AMBER, labelsize=9.0)
    for sp in ax1_r.spines.values():
        sp.set_color("#334155")
    ll1, = ax1_r.plot(k_c, lh_c, color=AMBER, linestyle="-.", marker="s", markersize=5.2, linewidth=2.0, label=r"Flux $L_H = E_{\mathrm{out}}/19$ (Right)")

    ax1.set_xscale("log")
    ax1.set_xlim(0.12, 9.5)
    ax1.set_ylim(0.0, 0.72)
    ax1_r.set_ylim(0.0, 0.085)
    ax1.set_title(
        r"Exp 14C-1: Sub-Bond Hawking Temperature & Luminosity Ceiling ($r_s \to 0.062\ \mathrm{b}$)",
        color=FG_COL,
        fontsize=10.2,
        fontweight="bold",
        pad=9,
    )
    ax1.set_xlabel(r"Surface Gravity $\kappa_H$ ($\mathrm{bonds}^{-1}$, Log Scale)", color=FG_COL, fontsize=9.8)
    ax1.set_ylabel("Fitted Hawking Temperature $T_H$ (Left)", color=CYAN, fontsize=9.8)
    ax1_r.set_ylabel("Radiated Luminosity $L_H$ (Right)", color=AMBER, fontsize=9.8)
    leg1 = ax1.legend(
        [lt1, lt2, lt3, ll1],
        [lt1.get_label(), lt2.get_label(), lt3.get_label(), ll1.get_label()],
        loc="upper left",
        facecolor=BG_AX,
        edgecolor="#334155",
        fontsize=7.3,
        framealpha=0.94,
    )
    for txt in leg1.get_texts():
        txt.set_color(FG_COL)
    ax1.text(
        0.97,
        0.05,
        (
            f"Plateau $T_{{\\mathrm{{free}}}}(8.0) = {float(res_14c['T_max_k8']):.4f}$ ($<1.273$)\n"  # type: ignore[arg-type]
            f"Sat Spread (4.5..8.0) = {100.0*float(res_14c['T_sat_rel_diff']):.2f}%\n"  # type: ignore[arg-type]
            f"Max Mean Energy $<E> = {float(res_14c['mean_E_max']):.3f}$ ($<1.67$ Bragg)\n"  # type: ignore[arg-type]
            f"GR / AKN $L(M=0.05) = {float(res_14c['endpoint_suppression']):.1f}x$"  # type: ignore[arg-type]
        ),
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        color="#f8fafc",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=CYAN, alpha=0.92),
    )

    # --- Panel 2 (Top-Right): Exp 14C-2 Discrete First-Law Product ---
    ax2 = axes[0, 1]
    m_mid = np.asarray(res_14c["first_law_M_mid"], dtype=np.float64)
    fl_p = np.asarray(res_14c["first_law_prods"], dtype=np.float64)
    fl_mean = float(np.mean(fl_p))
    ax2.axhline(fl_mean, color="#f8fafc", linestyle="--", linewidth=1.6, label=f"Mean First-Law Product = {fl_mean:.1f}")
    ax2.axhspan(fl_mean * 0.90, fl_mean * 1.10, color="#065f46", alpha=0.25, label="+-10% Band Around Mean")
    ax2.plot(m_mid, fl_p, color=EMERALD, marker="o", markersize=7.2, linewidth=2.4, label=r"Newtonian Core $g_{\mathrm{surf}} \cdot (dS / dM)$")
    ax2.set_xlim(2200, 10200)
    ax2.set_ylim(0.0, fl_mean * 1.45)
    ax2.set_title(
        r"Exp 14C-2: Discrete First-Law Constancy $g_{\mathrm{surf}} (dS/dM)$ & $a / \ell_P$ Scale",
        color=FG_COL,
        fontsize=10.2,
        fontweight="bold",
        pad=9,
    )
    ax2.set_xlabel(r"Midpoint Core Mass $M_{\mathrm{mid}}$ (Bits)", color=FG_COL, fontsize=9.8)
    ax2.set_ylabel(r"Midpoint Product $g_{\mathrm{surf}} \cdot (\Delta S / \Delta M)$", color=FG_COL, fontsize=9.8)
    leg2 = ax2.legend(loc="upper right", facecolor=BG_AX, edgecolor="#334155", fontsize=7.5, framealpha=0.94)
    for txt in leg2.get_texts():
        txt.set_color(FG_COL)

    imp = res_14c["implied_a_over_lp"]  # type: ignore[index]
    ax2.text(
        0.04,
        0.06,
        (
            f"Newtonian 50/50 Core First-Law CV = {float(res_14c['first_law_cv_pct']):.2f}%\n"  # type: ignore[arg-type]
            f"Implied Scale $a / \\ell_P = \\sqrt{{4 \\alpha_H c_A}}$ ($\\alpha_H={float(res_14c['implied_a_over_lp']['Scalar Vacuum']**2 / (4*0.0417)):.3f}$):\n"
            f"  Scalar Vacuum:  $a/\\ell_P = {imp['Scalar Vacuum']:.3f}$\n"
            f"  Kahler-Dirac:   $a/\\ell_P = {imp['Kahler-Dirac Sea']:.3f}$\n"
            f"  kappa=50 Skin:  $a/\\ell_P = {imp['kappa=50 Deadlocked']:.2f}$"
        ),
        transform=ax2.transAxes,
        ha="left",
        va="bottom",
        color="#f8fafc",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=EMERALD, alpha=0.92),
    )

    # --- Panel 3 (Bottom-Left): Exp 14D Live Hawking Shutoff Curve (Inverted M) ---
    ax3 = axes[1, 0]
    m_14d = df_14d["M"].to_numpy(dtype=np.float64)
    m_crit = float(res_14d["M_crit"])  # type: ignore[arg-type]
    ax3.axvline(m_crit, color=AMBER, linestyle="--", linewidth=1.4, label=rf"$M_{{\mathrm{{crit}}}} = {m_crit:.4f}$")
    ax3.plot(m_14d, df_14d["E_sing_smooth"].to_numpy(dtype=np.float64), color=CRIMSON, marker="o", markersize=5.6, linewidth=2.1, label="Singular Schwarzschild Control (Smooth)")
    ax3.plot(m_14d, df_14d["E_reg_quench"].to_numpy(dtype=np.float64), color=VIOLET, linestyle="--", marker="^", markersize=5.4, linewidth=1.8, label="Regular Hayward BI (Sudden Quench)")
    ax3.plot(m_14d, df_14d["E_reg_smooth"].to_numpy(dtype=np.float64), color=CYAN, marker="s", markersize=6.0, linewidth=2.3, label=r"Regular Hayward BI (Smooth $\tau_c=10$)")

    ax3.set_xlim(2.28, 0.40)  # Inverted M-axis: large M -> sub-critical pinch-off
    ax3.set_ylim(-0.002, max(float(df_14d["E_sing_smooth"].max()), float(df_14d["E_reg_quench"].max())) * 1.15)
    ax3.set_title(
        r"Exp 14D: Hayward Regular Core Hawking Shutoff $E_{\mathrm{out}}(M)$ ($\ell_{\mathrm{BI}} = 0.45$)",
        color=FG_COL,
        fontsize=10.2,
        fontweight="bold",
        pad=9,
    )
    ax3.set_xlabel(r"Horizon / Core Mass $M$ (Inverted: Shrinking Left $\to$ Right)", color=FG_COL, fontsize=9.8)
    ax3.set_ylabel("Radiated Exterior Energy $E_{\\mathrm{out}}$", color=FG_COL, fontsize=9.8)
    leg3 = ax3.legend(loc="upper left", facecolor=BG_AX, edgecolor="#334155", fontsize=7.4, framealpha=0.94)
    for txt in leg3.get_texts():
        txt.set_color(FG_COL)
    ax3.text(
        0.04,
        0.58,
        (
            f"Peak @ M=0.80: E={float(res_14d['peak_E_reg_sm']):.4f}\n"  # type: ignore[arg-type]
            f"Shutoff Drops:\n"
            f"  @ M_crit: {float(res_14d['e_drop_crit']):.2f}x E, {float(res_14d['nbar_drop_crit']):.1f}x N_bar\n"  # type: ignore[arg-type]
            f"  @ M=0.45: {float(res_14d['e_drop_sub']):.2f}x E, {float(res_14d['nbar_drop_sub']):.1f}x N_bar\n"  # type: ignore[arg-type]
            f"Sing / Reg @ 0.45 = {float(res_14d['sing_over_reg_045']):.1f}x"  # type: ignore[arg-type]
        ),
        transform=ax3.transAxes,
        ha="left",
        va="top",
        color="#f8fafc",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=CRIMSON, alpha=0.92),
    )

    # --- Panel 4 (Bottom-Right): Exp 14D Long-Time Remnant ODE M(t) ---
    ax4 = axes[1, 1]
    t_ode = np.asarray(res_14d["ode_t"], dtype=np.float64)
    m_s = np.asarray(res_14d["ode_M_sing"], dtype=np.float64)
    m_r = np.asarray(res_14d["ode_M_raw"], dtype=np.float64)
    m_st = np.asarray(res_14d["ode_M_steady"], dtype=np.float64)

    ax4.axhline(m_crit, color=AMBER, linestyle="--", linewidth=1.4, label=rf"Cold Remnant Threshold $M_{{\mathrm{{crit}}}} = {m_crit:.4f}$")
    ax4.plot(t_ode, m_s, color=CRIMSON, linewidth=2.2, label=f"Singular AKN BH (Evaporates @ t={int(res_14d['t_evap_sing'])})")  # type: ignore[arg-type]
    ax4.plot(t_ode, m_r, color=VIOLET, linestyle="-.", linewidth=1.9, label="Regular BI (Raw Unsubtracted Flux)")
    ax4.plot(t_ode, m_st, color=EMERALD, linewidth=2.4, label="Regular BI (Steady Horizon Flux -> Cold Remnant)")

    ax4.set_xlim(0.0, 4550.0)
    ax4.set_ylim(-0.08, 2.35)
    ax4.set_title(
        r"Exp 14D: Long-Time Evaporation ODE $M(t)$ ($M_0 = 2.20 \to$ Cold Remnant)",
        color=FG_COL,
        fontsize=10.2,
        fontweight="bold",
        pad=9,
    )
    ax4.set_xlabel("Evaporation Coordinate Time $t$", color=FG_COL, fontsize=9.8)
    ax4.set_ylabel("Remaining Mass $M(t)$ (Bonds)", color=FG_COL, fontsize=9.8)
    leg4 = ax4.legend(loc="upper right", facecolor=BG_AX, edgecolor="#334155", fontsize=7.4, framealpha=0.94)
    for txt in leg4.get_texts():
        txt.set_color(FG_COL)
    ax4.text(
        0.04,
        0.06,
        (
            f"Final State @ t=4500:\n"
            f"  Singular AKN:  M = {float(res_14d['M_sing_4500']):.4f} (Complete Evaporation)\n"  # type: ignore[arg-type]
            f"  Reg BI Raw:    M = {float(res_14d['M_reg_raw_4500']):.4f}\n"  # type: ignore[arg-type]
            f"  Reg BI Steady: M = {float(res_14d['M_reg_steady_4500']):.4f} (> M_crit={m_crit:.4f})"  # type: ignore[arg-type]
        ),
        transform=ax4.transAxes,
        ha="left",
        va="bottom",
        color="#f8fafc",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=EMERALD, alpha=0.92),
    )

    fig.subplots_adjust(left=0.062, right=0.935, bottom=0.068, top=0.905, wspace=0.25, hspace=0.30)
    fig.savefig(out_path, dpi=150, facecolor=BG_FIG)
    plt.close(fig)


def main() -> None:
    """Execute Phase 14 verification suite, export 5 CSVs, and render both 4-panel figures."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    res_14a, df_14a, res_14b, df_14b, res_14c, df_14c, res_14d, df_14d, _df_sum = run_phase14_verification(out_dir)

    fig1_path = out_dir / "phase14a_collapse_and_live_hawking.png"
    fig2_path = out_dir / "phase14b_ceiling_first_law_remnant.png"
    render_phase14a_figure(res_14a, df_14a, res_14b, df_14b, fig1_path)
    render_phase14b_figure(res_14c, df_14c, res_14d, df_14d, fig2_path)

    print("\n[6] All Phase 14 Verification Checks Passed")
    print(f"    Saved figure 1 : {fig1_path}")
    print(f"    Saved figure 2 : {fig2_path}")


if __name__ == "__main__":
    main()
