r"""Phase 13 verification: Finite-rate causal lapse budget, kappa=50 deadlock, 3D spherical horizon & area laws.

Runs only Phase 13 (Exps 13A-13E), audits zero FFT usage via Python AST,
asserts all physical/combinatorial invariants, exports 6 finite CSVs, and
renders two 4-panel dark-theme diagnostic figures.

Scope note: Demonstrates classical/first-quantized horizon kinematics (Bragg
blueshift saturation, isotropic 3D stretched horizon, charged-horizon Dirac-sea
parity flip) and vacuum/combinatorial Area Laws (S propto r_H^2), NOT
second-quantized thermal Hawking evaporation or a derivation of G_N.
"""

from __future__ import annotations

import ast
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

from engines.dec_bandwidth_horizon import Phase13BandwidthHorizonEngine

# Shared Phase 9-13 dark-theme palette
BG_FIG = "#0b1120"
BG_AX = "#0f172a"
FG_COL = "#e2e8f0"
GRID_COL = "#1e293b"
CYAN = "#22d3ee"
AMBER = "#f59e0b"
EMERALD = "#34d399"
CRIMSON = "#f43f5e"
VIOLET = "#a78bfa"


def audit_zero_fft_phase13() -> int:
    """Inspect Phase 13 engine and benchmark via AST to confirm zero FFT imports or calls."""
    targets = (
        REPO_ROOT / "engines" / "dec_bandwidth_horizon.py",
        REPO_ROOT / "benchmarks" / "baseline_dec" / "verify_phase13_bandwidth_horizon.py",
    )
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
                if isinstance(fn, ast.Name) and fn.id.lower() in {
                    "fft",
                    "ifft",
                    "rfft",
                    "irfft",
                    "fftn",
                    "ifftn",
                    "rfftn",
                    "irfftn",
                    "fft2",
                    "ifft2",
                }:
                    raise AssertionError(f"Forbidden FFT call in {path}: {fn.id}")
    return len(targets)


def _check_df_finite(df: pd.DataFrame, name: str) -> None:
    """Assert non-empty DataFrame and zero NaN/Inf values in numeric columns."""
    assert len(df) > 0, f"{name} CSV is empty"
    num = df.select_dtypes(include=[np.number]).to_numpy()
    nonfinite = int(np.sum(~np.isfinite(num)))
    assert nonfinite == 0, f"{name} has {nonfinite} non-finite entries"


def run_phase13_verification(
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
    dict[str, object],
    pd.DataFrame,
    pd.DataFrame,
]:
    """Run all five Phase 13 audits headless, enforce assertions, and write 6 CSVs."""
    t_start = time.perf_counter()
    n_ast = audit_zero_fft_phase13()
    print("=" * 80)
    print("PHASE 13: CAUSAL LAPSE BUDGET, KAPPA=50 DEADLOCK, 3D HORIZON & HOLOGRAPHIC AREA LAW")
    print("=" * 80)
    print(f"[0] AST Zero-FFT Compliance: {n_ast} Phase 13 Python files verified (0 FFT calls)")

    eng = Phase13BandwidthHorizonEngine()

    # --- Exp 13A ---
    res_13a = eng.run_exp13a_bandwidth_competition(R_phys=14.5, dt=0.20)
    rows_13a: list[dict[str, float | str]] = res_13a["rows"]  # type: ignore[assignment]
    df_13a = pd.DataFrame(rows_13a)
    print(
        f"[1] Exp 13A 3-Channel Causal Lapse (N={res_13a['N_sites']}, c_pulse={float(res_13a['c_pulse']):.5f}): "  # type: ignore[arg-type]
        f"R2={float(res_13a['R2_collapse']):.5f}, RMSE={float(res_13a['rmse']):.4f}, "  # type: ignore[arg-type]
        f"max_B={float(res_13a['max_B_alloc']):.4f} ({float(res_13a['runtime_s']):.2f}s)"  # type: ignore[arg-type]
    )
    assert float(res_13a["R2_collapse"]) > 0.85  # type: ignore[arg-type]
    assert float(res_13a["max_B_alloc"]) > 0.90  # type: ignore[arg-type]

    # --- Exp 13B ---
    res_13b = eng.run_exp13b_kappa50_jamming_deadlock(seed=120, n_steps=25000)
    rows_13b: list[dict[str, float | int | str]] = res_13b["rows"]  # type: ignore[assignment]
    df_13b = pd.DataFrame(rows_13b)
    lin_by_f = {round(float(r["fill"]), 2): r for r in rows_13b if r["mode"] == "Linear_alpha0"}
    bi_by_f = {round(float(r["fill"]), 2): r for r in rows_13b if r["mode"] == "BI_alpha16"}
    min_bi_lin_ratio = min(
        float(bi_by_f[fk]["acc_rate"]) / max(float(lin_by_f[fk]["acc_rate"]), 1e-12)
        for fk in (0.24, 0.50, 0.70, 0.85)
    )
    print(
        f"[2] Exp 13B kappa=50 Deadlock (6000 bits, 25k steps): "
        f"rev(f=0.85) bits={res_13b['rev_bit_errors']}, demons={res_13b['rev_demon_errors']}, "
        f"dE_int={res_13b['rev_max_dE_int']} | "
        f"f=0.92 dead(Lin={lin_by_f[0.92]['n_deadlocked']}, BI={bi_by_f[0.92]['n_deadlocked']}) | "
        f"min BI/Lin rate(0.24..0.85)={min_bi_lin_ratio:.3f}x ({float(res_13b['runtime_s']):.2f}s)"  # type: ignore[arg-type]
    )
    for r in rows_13b:
        assert int(r["max_dE_int"]) == 0
        assert int(r["packet_cons_err"]) == 0
    assert int(res_13b["rev_bit_errors"]) == 0
    assert int(res_13b["rev_demon_errors"]) == 0
    assert int(res_13b["rev_max_dE_int"]) == 0
    assert int(bi_by_f[0.92]["n_deadlocked"]) == 0
    assert int(lin_by_f[0.92]["n_deadlocked"]) >= 5
    assert min_bi_lin_ratio >= 1.25
    assert float(lin_by_f[1.00]["acc_rate"]) == 0.0 and int(lin_by_f[1.00]["n_deadlocked"]) == 120
    assert float(bi_by_f[1.00]["acc_rate"]) == 0.0 and int(bi_by_f[1.00]["n_deadlocked"]) == 120

    # --- Exp 13C ---
    res_13c = eng.run_exp13c_kd_horizon(dt=0.05)
    rows_13c: list[dict[str, float | str]] = res_13c["rows"]  # type: ignore[assignment]
    df_13c = pd.DataFrame(rows_13c)
    rows_c1 = [r for r in rows_13c if r["part"] == "13C-1_blueshift"]
    rows_c2 = {round(float(r["V_H"]), 1): r for r in rows_13c if r["part"] == "13C-2_charged_horizon"}
    c1_m0_turns = [float(r["x_turn"]) for r in rows_c1 if float(r["m"]) == 0.0]
    p_max_mean = float(np.mean([float(r["p_max"]) for r in rows_c1]))
    print(
        f"[3] Exp 13C KD Waveguide Horizon (N_tot={res_13c['N_tot']}, chi={res_13c['chi']}): "
        f"antisym={float(res_13c['antisym_err']):.1e}, rev_200t={float(res_13c['rev_err_200t']):.2e} | "  # type: ignore[arg-type]
        f"p_max_mean={p_max_mean:.4f} | "
        f"gam_near(V=0:{float(rows_c2[0.0]['gamma_near']):+.4f}, V=1.4:{float(rows_c2[1.4]['gamma_near']):+.4f}, "
        f"V=3.0:{float(rows_c2[3.0]['gamma_near']):+.4f}) ({float(res_13c['runtime_s']):.2f}s)"  # type: ignore[arg-type]
    )
    assert int(res_13c["N_tot"]) == 13275
    assert int(res_13c["chi"]) == 1
    assert float(res_13c["antisym_err"]) == 0.0  # type: ignore[arg-type]
    assert float(res_13c["rev_err_200t"]) < 1e-14  # type: ignore[arg-type]
    for r in rows_c1:
        assert 1.50 <= float(r["p_max"]) <= 1.85
        assert float(r["B_turn"]) < 1.0 and float(r["x_turn"]) < 6.0
    assert all(c1_m0_turns[i] > c1_m0_turns[i + 1] for i in range(len(c1_m0_turns) - 1))
    assert float(rows_c2[0.0]["gamma_near"]) > 0.30
    assert float(rows_c2[1.4]["gamma_near"]) > 0.30
    assert float(rows_c2[3.0]["gamma_near"]) < -0.15
    assert float(rows_c2[3.0]["gamma_far"]) > 0.55

    # --- Exp 13D ---
    res_13d = eng.run_exp13d_3d_spherical_horizon(dt=0.05)
    cub = res_13d["Cubic"]  # type: ignore[index]
    akn = res_13d["AKN"]  # type: ignore[index]
    rows_13d: list[dict[str, float | int | str]] = res_13d["rows"]  # type: ignore[assignment]
    df_13d = pd.DataFrame(rows_13d)
    print(
        f"[4] Exp 13D 3D Flamm-Schwarzschild (du/drho_err={float(res_13d['du_drho_err']):.2e}): "  # type: ignore[arg-type]
        f"CV60(Cub={float(cub['cv_26_t60']):.2f}% vs AKN={float(akn['cv_26_t60']):.2f}%, "
        f"ratio={float(res_13d['isotropy_ratio_cub_over_akn']):.2f}x) | "  # type: ignore[arg-type]
        f"t_echo(Cub={float(cub['t_echo']):.2f} vs AKN={float(akn['t_echo']):.2f}, "
        f"delay={float(res_13d['echo_delay_ratio_akn_over_cub']):.2f}x) | "  # type: ignore[arg-type]
        f"beam_skin={float(res_13d['beam_skin_ratio_akn_over_cub']):.2f}x, "  # type: ignore[arg-type]
        f"beam_esc={float(res_13d['beam_esc_ratio_akn_over_cub']):.2f}x ({float(res_13d['runtime_s']):.2f}s)"  # type: ignore[arg-type]
    )
    assert int(akn["N_tot"]) == 33857 and int(akn["chi"]) == 1
    assert int(cub["N_tot"]) == 21645 and int(cub["chi"]) == 1
    assert float(res_13d["du_drho_err"]) < 1e-5  # type: ignore[arg-type]
    assert float(akn["cv_26_t60"]) < 8.0
    assert float(cub["cv_26_t60"]) > 20.0
    assert float(res_13d["isotropy_ratio_cub_over_akn"]) >= 4.0  # type: ignore[arg-type]
    assert float(res_13d["echo_delay_ratio_akn_over_cub"]) >= 1.8  # type: ignore[arg-type]
    assert float(res_13d["beam_skin_ratio_akn_over_cub"]) >= 1.25  # type: ignore[arg-type]
    assert float(res_13d["beam_esc_ratio_akn_over_cub"]) < 0.65  # type: ignore[arg-type]

    # --- Exp 13E ---
    res_13e = eng.run_exp13e_area_law(seed=50)
    sc = res_13e["scalar"]  # type: ignore[index]
    kd = res_13e["kd"]  # type: ignore[index]
    k50 = res_13e["kappa50"]  # type: ignore[index]
    rows_13e: list[dict[str, float | int | str]] = res_13e["rows"]  # type: ignore[assignment]
    df_13e = pd.DataFrame(rows_13e)
    print(
        f"[5] Exp 13E Area Law: Scalar AKN p=({sc['AKN_m0.05']['p_ee']:.3f}, {sc['AKN_m0.60']['p_ee']:.3f}) "
        f"[vol={sc['AKN_m0.05']['p_vol']:.3f}] | "
        f"KD Sea p=({kd['m0.15']['p_kd']:.3f}, {kd['m0.80']['p_kd']:.3f}) [dof={kd['m0.15']['p_dof']:.3f}] | "
        f"kappa=50: Therm p={k50['p_therm']:.3f} (R2_V={k50['r2_vol_therm']:.4f}) vs "
        f"Dead50 p={k50['p_active']:.3f} (R2_A={k50['r2_area_active']:.4f}, {k50['mean_bits_per_area']:.2f} b/b2, "
        f"p_hops={k50['p_hops']:.3f}, rev_err={k50['rev_bit_err_r35']}) ({float(res_13e['runtime_s']):.2f}s)"  # type: ignore[arg-type]
    )
    assert 1.85 <= float(sc["AKN_m0.05"]["p_ee"]) <= 2.20
    assert 1.85 <= float(sc["AKN_m0.60"]["p_ee"]) <= 2.20
    assert float(sc["AKN_m0.05"]["p_vol"]) > 2.8
    assert float(sc["AKN_m0.05"]["r2_area"]) > 0.96 and float(sc["AKN_m0.60"]["r2_area"]) > 0.96
    assert int(res_13e["N_tot_kd_43"]) == 3089
    assert float(kd["m0.15"]["herm_err"]) < 1e-12 and float(kd["m0.15"]["idem_err"]) < 1e-12
    assert float(kd["m0.80"]["herm_err"]) < 1e-12 and float(kd["m0.80"]["idem_err"]) < 1e-12
    assert float(kd["m0.15"]["p_kd"]) < 2.2 and float(kd["m0.80"]["p_kd"]) < 2.2
    assert float(kd["m0.15"]["p_dof"]) > 2.8
    assert int(k50["rev_bit_err_r35"]) == 0
    assert float(k50["p_therm"]) > 2.6 and float(k50["r2_vol_therm"]) > 0.99
    assert 1.90 <= float(k50["p_active"]) <= 2.35 and float(k50["r2_area_active"]) > 0.98
    assert 35.0 <= float(k50["mean_bits_per_area"]) <= 52.0
    assert float(k50["p_hops"]) >= 1.80

    # --- Build 1-row Master Summary ---
    total_runtime = float(time.perf_counter() - t_start)
    summary_row = {
        "ast_fft_violations": 0,
        "exp13a_N_sites": int(res_13a["N_sites"]),  # type: ignore[arg-type]
        "exp13a_c_pulse": float(res_13a["c_pulse"]),  # type: ignore[arg-type]
        "exp13a_R2_collapse": float(res_13a["R2_collapse"]),  # type: ignore[arg-type]
        "exp13a_rmse": float(res_13a["rmse"]),  # type: ignore[arg-type]
        "exp13a_max_B_alloc": float(res_13a["max_B_alloc"]),  # type: ignore[arg-type]
        "exp13b_rev_bit_errors": int(res_13b["rev_bit_errors"]),  # type: ignore[arg-type]
        "exp13b_rev_demon_errors": int(res_13b["rev_demon_errors"]),  # type: ignore[arg-type]
        "exp13b_rev_max_dE_int": int(res_13b["rev_max_dE_int"]),  # type: ignore[arg-type]
        "exp13b_f92_lin_deadlocked": int(lin_by_f[0.92]["n_deadlocked"]),
        "exp13b_f92_bi_deadlocked": int(bi_by_f[0.92]["n_deadlocked"]),
        "exp13b_min_bi_over_lin_rate": min_bi_lin_ratio,
        "exp13c_N_tot": int(res_13c["N_tot"]),  # type: ignore[arg-type]
        "exp13c_antisym_err": float(res_13c["antisym_err"]),  # type: ignore[arg-type]
        "exp13c_rev_err_200t": float(res_13c["rev_err_200t"]),  # type: ignore[arg-type]
        "exp13c_p_max_mean": p_max_mean,
        "exp13c_gam_near_V0": float(rows_c2[0.0]["gamma_near"]),
        "exp13c_gam_near_V3": float(rows_c2[3.0]["gamma_near"]),
        "exp13c_gam_far_V3": float(rows_c2[3.0]["gamma_far"]),
        "exp13d_du_drho_err": float(res_13d["du_drho_err"]),  # type: ignore[arg-type]
        "exp13d_cubic_cv60_pct": float(cub["cv_26_t60"]),
        "exp13d_akn_cv60_pct": float(akn["cv_26_t60"]),
        "exp13d_isotropy_ratio": float(res_13d["isotropy_ratio_cub_over_akn"]),  # type: ignore[arg-type]
        "exp13d_cubic_t_echo": float(cub["t_echo"]),
        "exp13d_akn_t_echo": float(akn["t_echo"]),
        "exp13d_echo_delay_ratio": float(res_13d["echo_delay_ratio_akn_over_cub"]),  # type: ignore[arg-type]
        "exp13d_beam_skin_ratio": float(res_13d["beam_skin_ratio_akn_over_cub"]),  # type: ignore[arg-type]
        "exp13d_beam_esc_ratio": float(res_13d["beam_esc_ratio_akn_over_cub"]),  # type: ignore[arg-type]
        "exp13e1_akn_p_ee_m005": float(sc["AKN_m0.05"]["p_ee"]),
        "exp13e1_akn_p_vol": float(sc["AKN_m0.05"]["p_vol"]),
        "exp13e1_akn_r2_area_m005": float(sc["AKN_m0.05"]["r2_area"]),
        "exp13e2_kd_p_m015": float(kd["m0.15"]["p_kd"]),
        "exp13e2_kd_p_dof": float(kd["m0.15"]["p_dof"]),
        "exp13e2_kd_idem_err": float(kd["m0.15"]["idem_err"]),
        "exp13e3_k50_p_therm": float(k50["p_therm"]),
        "exp13e3_k50_r2_vol_therm": float(k50["r2_vol_therm"]),
        "exp13e3_k50_p_active": float(k50["p_active"]),
        "exp13e3_k50_r2_area_active": float(k50["r2_area_active"]),
        "exp13e3_k50_bits_per_area": float(k50["mean_bits_per_area"]),
        "exp13e3_k50_p_hops": float(k50["p_hops"]),
        "exp13e3_k50_rev_bit_err": int(k50["rev_bit_err_r35"]),
        "total_runtime_s": total_runtime,
    }
    df_sum = pd.DataFrame([summary_row])

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_map = {
        "phase13_bandwidth_horizon_summary.csv": df_sum,
        "phase13a_bandwidth_competition.csv": df_13a,
        "phase13b_kappa50_jamming_deadlock.csv": df_13b,
        "phase13c_kd_horizon_blueshift_and_rn.csv": df_13c,
        "phase13d_3d_spherical_horizon.csv": df_13d,
        "phase13e_bekenstein_area_law.csv": df_13e,
    }
    for fname, df in csv_map.items():
        _check_df_finite(df, fname)
        df.to_csv(out_dir / fname, index=False)
    print(f"[6] Exported 6 audited Phase 13 CSVs (0 NaN/Inf) in {total_runtime:.2f}s")

    return res_13a, df_13a, res_13b, df_13b, res_13c, df_13c, res_13d, df_13d, res_13e, df_13e, df_sum


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=FG_COL, labelsize=9.0)
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(color=GRID_COL, linestyle="-", linewidth=0.65, alpha=0.60)


def render_phase13a_figure(
    res_13a: dict[str, object],
    df_13a: pd.DataFrame,
    res_13b: dict[str, object],
    df_13b: pd.DataFrame,
    res_13c: dict[str, object],
    df_13c: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render 4-panel dark-theme figure for Exps 13A, 13B, 13C-1, and 13C-2."""
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.0), facecolor=BG_FIG)
    for ax in axes.flat:
        _style_axis(ax)

    fig.suptitle(
        r"Phase 13 (Part I): Finite-Rate Causal Lapse Budget ($B_{\mathrm{alloc}} \to 1$), $\kappa=50$ Deadlock & Horizon Kinematics",
        color="#f8fafc",
        fontsize=12.6,
        fontweight="bold",
        y=0.968,
    )

    # --- Panel 1 (Top-Left): Exp 13A 3-Channel Causal Lapse Collapse ---
    ax1 = axes[0, 0]
    b_curve = np.linspace(0.0, 0.995, 250)
    ax1.plot(b_curve, np.sqrt(1.0 - b_curve), color="#f8fafc", linestyle="--", linewidth=1.8, label=r"Universal Law $\sqrt{1 - B_{\mathrm{alloc}}}$")
    track_styles = (
        ("Flat Vacuum", CYAN, "o"),
        ("Gravity Well", AMBER, "s"),
        ("Deep Kerr", CRIMSON, "^"),
    )
    for trk, col, mk in track_styles:
        sub = df_13a[df_13a["track"] == trk]
        ax1.plot(
            sub["B_alloc"].to_numpy(),
            sub["u_omega_meas"].to_numpy(),
            color=col,
            marker=mk,
            markersize=6.2,
            linewidth=2.0,
            label=trk,
        )
    ax1.set_xlim(-0.03, 1.03)
    ax1.set_ylim(-0.03, 1.12)
    ax1.set_title(
        r"Exp 13A: 3-Channel Causal Lapse Competition ($B_{\mathrm{alloc}} = g_\Omega^2 + \alpha_\Omega^2 + v_\Omega^2$)",
        color=FG_COL,
        fontsize=10.3,
        fontweight="bold",
        pad=9,
    )
    ax1.set_xlabel(r"Total Causal Lapse Allocation $B_{\mathrm{alloc}}$", color=FG_COL, fontsize=9.8)
    ax1.set_ylabel(r"Normalized Clock Tick Rate $u_\Omega$", color=FG_COL, fontsize=9.8)
    leg1 = ax1.legend(loc="upper right", facecolor=BG_AX, edgecolor="#334155", fontsize=7.8, framealpha=0.94)
    for txt in leg1.get_texts():
        txt.set_color(FG_COL)
    ax1.text(
        0.04,
        0.06,
        (
            f"17 Quasicrystal Clock Runs (0 Hardcoded $\\gamma$)\n"
            f"$R^2$ Collapse = {float(res_13a['R2_collapse']):.4f} | RMSE = {float(res_13a['rmse']):.4f}\n"  # type: ignore[arg-type]
            f"Max Tested $B_{{\\mathrm{{alloc}}}}$ = {float(res_13a['max_B_alloc']):.4f}"  # type: ignore[arg-type]
        ),
        transform=ax1.transAxes,
        ha="left",
        va="bottom",
        color="#f8fafc",
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=CYAN, alpha=0.92),
    )

    # --- Panel 2 (Top-Right): Exp 13B Pure-Integer kappa=50 Jamming & BI Deadlock ---
    ax2 = axes[0, 1]
    sub_lin = df_13b[df_13b["mode"] == "Linear_alpha0"]
    sub_bi = df_13b[df_13b["mode"] == "BI_alpha16"]
    f_arr = sub_lin["fill"].to_numpy()
    l1, = ax2.plot(f_arr, sub_lin["acc_rate"].to_numpy(), color=CRIMSON, marker="o", markersize=5.2, linewidth=2.1, label=r"Linear Gravity ($\alpha_{\mathrm{int}}=0$) Hop Rate")
    l2, = ax2.plot(f_arr, sub_bi["acc_rate"].to_numpy(), color=CYAN, marker="s", markersize=5.2, linewidth=2.2, label=r"Born-Infeld ($\alpha_{\mathrm{int}}=16$) Hop Rate")
    ax2_r = ax2.twinx()
    ax2_r.tick_params(colors=AMBER, labelsize=9.0)
    for sp in ax2_r.spines.values():
        sp.set_color("#334155")
    l3, = ax2_r.plot(f_arr, sub_lin["n_deadlocked"].to_numpy(), color=AMBER, linestyle="--", marker="^", markersize=5.2, linewidth=1.8, label="Linear Deadlocked 50/50 Cells (Right)")
    l4, = ax2_r.plot(f_arr, sub_bi["n_deadlocked"].to_numpy(), color=EMERALD, linestyle="-.", marker="D", markersize=4.8, linewidth=1.9, label="BI Deadlocked 50/50 Cells (Right)")

    ax2.set_xlim(0.0, 1.03)
    ax2.set_ylim(-0.02, max(float(sub_bi["acc_rate"].max()), 0.42) * 1.18)
    ax2_r.set_ylim(-4.0, 132.0)
    ax2.set_title(
        r"Exp 13B: Pure-Integer $\kappa=50$ Hardware Jamming & BI Deadlock Prevention",
        color=FG_COL,
        fontsize=10.3,
        fontweight="bold",
        pad=9,
    )
    ax2.set_xlabel(r"Global Slot Filling Fraction $f = N_{\mathrm{pk}} / 6000$", color=FG_COL, fontsize=9.8)
    ax2.set_ylabel("Accepted Swap Rate (Hops / Tick)", color=CYAN, fontsize=9.8)
    ax2_r.set_ylabel("Deadlocked 50/50 Cells (of 120)", color=AMBER, fontsize=9.8)
    leg2 = ax2.legend(
        [l1, l2, l3, l4],
        [l1.get_label(), l2.get_label(), l3.get_label(), l4.get_label()],
        loc="upper left",
        facecolor=BG_AX,
        edgecolor="#334155",
        fontsize=7.3,
        framealpha=0.94,
    )
    for txt in leg2.get_texts():
        txt.set_color(FG_COL)
    f92_lin = int(sub_lin.loc[np.isclose(sub_lin["fill"], 0.92), "n_deadlocked"].iloc[0])
    f92_bi = int(sub_bi.loc[np.isclose(sub_bi["fill"], 0.92), "n_deadlocked"].iloc[0])
    ax2.text(
        0.04,
        0.54,
        (
            f"Exact Int64 Conservation:\n"
            f"$\\Delta E_{{\\mathrm{{int}}}} \\equiv 0$ (all 20 runs)\n"
            f"f=0.85 Replay: {res_13b['rev_bit_errors']}/6000 bits, {res_13b['rev_demon_errors']}/720 demons\n"
            f"f=0.92 Deadlocked: Lin={f92_lin} vs BI={f92_bi}"
        ),
        transform=ax2.transAxes,
        ha="left",
        va="top",
        color="#f8fafc",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=EMERALD, alpha=0.92),
    )

    # --- Panel 3 (Bottom-Left): Exp 13C-1 KD Blueshift Ceiling ---
    ax3 = axes[1, 0]
    ts_dict: dict[str, list[tuple[float, float, float]]] = res_13c["ts_13c1"]  # type: ignore[assignment]
    cols_c1 = (CYAN, "#67e8f9", EMERALD, AMBER, CRIMSON, VIOLET, "#f472b6")
    for (lbl, arr_l), col in zip(ts_dict.items(), cols_c1):
        arr = np.asarray(arr_l, dtype=np.float64)
        ax3.plot(arr[:, 0], arr[:, 1], color=col, linewidth=1.85, label=lbl)
    ax3.axhspan(1.50, 1.85, color="#1e293b", alpha=0.45, label=r"Bragg Ceiling Band ($1.50$–$1.85\ \mathrm{b}^{-1}$)")
    ax3.set_xlim(0.0, 56.0)
    ax3.set_ylim(0.0, 2.05)
    ax3.set_title(
        r"Exp 13C-1: Kähler–Dirac Universal Gravitational Blueshift Ceiling",
        color=FG_COL,
        fontsize=10.3,
        fontweight="bold",
        pad=9,
    )
    ax3.set_xlabel("Evolution Time $t$ (Natural Units)", color=FG_COL, fontsize=9.8)
    ax3.set_ylabel(r"Local Wavenumber $\|K_{\mathrm{KD}}\psi\| / \|\psi\|$ ($\mathrm{bonds}^{-1}$)", color=FG_COL, fontsize=9.8)
    leg3 = ax3.legend(loc="lower right", ncol=2, facecolor=BG_AX, edgecolor="#334155", fontsize=7.0, framealpha=0.94)
    for txt in leg3.get_texts():
        txt.set_color(FG_COL)
    rows_c1 = [r for r in df_13c.to_dict("records") if r["part"] == "13C-1_blueshift"]
    p_mean = float(np.mean([float(r["p_max"]) for r in rows_c1]))
    ax3.text(
        0.04,
        0.95,
        (
            f"13C Waveguide ($N_{{\\mathrm{{tot}}}}={res_13c['N_tot']}$, $\\chi=1$):\n"
            f"Mean Saturation $p_{{\\max}} = {p_mean:.3f}\\ \\mathrm{{b}}^{{-1}}$\n"
            f"Antisym Err = {float(res_13c['antisym_err']):.1e} | Rev(200t) = {float(res_13c['rev_err_200t']):.1e}"  # type: ignore[arg-type]
        ),
        transform=ax3.transAxes,
        ha="left",
        va="top",
        color="#f8fafc",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=VIOLET, alpha=0.92),
    )

    # --- Panel 4 (Bottom-Right): Exp 13C-2 Charged Horizon Antiparticle Parity Conversion ---
    ax4 = axes[1, 1]
    profs: dict[float, tuple[np.ndarray, np.ndarray]] = res_13c["parity_profiles"]  # type: ignore[assignment]
    x0, g0 = profs[0.0]
    x3, g3 = profs[3.0]
    ax4.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=1.2)
    ax4.axvline(1.5, color=AMBER, linestyle="--", linewidth=1.2, label=r"Near-Horizon Zone ($x > 1.5$)")
    ax4.axvline(6.0, color="#64748b", linestyle="-.", linewidth=1.2, label=r"Horizon $x_H = 6.0$")
    ax4.plot(x0, g0, color=CYAN, marker="o", markersize=4.8, linewidth=2.1, label=r"Uncharged $V_H = 0.0$ ($t=25$)")
    ax4.plot(x3, g3, color=CRIMSON, marker="s", markersize=4.8, linewidth=2.2, label=r"Charged $V_H = 3.0$ ($t=25$)")
    ax4.set_xlim(-10.2, 6.4)
    ax4.set_ylim(-0.62, 1.02)
    ax4.set_title(
        r"Exp 13C-2: Charged-Horizon Dirac-Sea Parity Flip ($m=0.55$, $k_0=0.70$)",
        color=FG_COL,
        fontsize=10.3,
        fontweight="bold",
        pad=9,
    )
    ax4.set_xlabel("Axial Waveguide Coordinate $x$ (Bonds)", color=FG_COL, fontsize=9.8)
    ax4.set_ylabel(r"Local Even–Odd Chiral Parity $\langle \Gamma \rangle(x)$", color=FG_COL, fontsize=9.8)
    leg4 = ax4.legend(loc="lower left", facecolor=BG_AX, edgecolor="#334155", fontsize=7.4, framealpha=0.94)
    for txt in leg4.get_texts():
        txt.set_color(FG_COL)

    df_c2 = df_13c[df_13c["part"] == "13C-2_charged_horizon"]
    r_c2 = {round(float(r["V_H"]), 1): r for r in df_c2.to_dict("records")}
    ax4.text(
        0.04,
        0.95,
        (
            "Near-Horizon Parity Sweep ($x>1.5$):\n"
            f"  $V_H=0.0$: $\\langle\\Gamma\\rangle_{{near}} = {float(r_c2[0.0]['gamma_near']):+.3f}$\n"
            f"  $V_H=1.4$: $\\langle\\Gamma\\rangle_{{near}} = {float(r_c2[1.4]['gamma_near']):+.3f}$\n"
            f"  $V_H=2.2$: $\\langle\\Gamma\\rangle_{{near}} = {float(r_c2[2.2]['gamma_near']):+.3f}$\n"
            f"  $V_H=3.0$: $\\langle\\Gamma\\rangle_{{near}} = {float(r_c2[3.0]['gamma_near']):+.3f}$ "
            f"(Refl={float(r_c2[3.0]['gamma_far']):+.3f})"
        ),
        transform=ax4.transAxes,
        ha="left",
        va="top",
        color="#f8fafc",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=CRIMSON, alpha=0.92),
    )

    fig.subplots_adjust(left=0.062, right=0.935, bottom=0.068, top=0.905, wspace=0.25, hspace=0.30)
    fig.savefig(out_path, dpi=150, facecolor=BG_FIG)
    plt.close(fig)


def _render_eq_heatmap(xy: np.ndarray, prob: np.ndarray, grid_lim: float = 7.4, n_grid: int = 115) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate smooth 2D equatorial probability density via local Gaussian kernel (zero FFTs)."""
    ax_1d = np.linspace(-grid_lim, grid_lim, n_grid)
    gx, gy = np.meshgrid(ax_1d, ax_1d)
    pts_g = np.column_stack([gx.ravel(), gy.ravel()])
    d2 = (pts_g[:, 0:1] - xy[:, 0][None, :]) ** 2 + (pts_g[:, 1:2] - xy[:, 1][None, :]) ** 2
    sig = 0.42
    z_grid = np.exp(-0.5 * d2 / (sig * sig)) @ prob
    z_grid = z_grid.reshape(n_grid, n_grid)
    r_g = np.sqrt(gx * gx + gy * gy)
    z_grid[r_g > 7.3] = np.nan
    return gx, gy, z_grid


def render_phase13b_figure(
    res_13d: dict[str, object],
    res_13e: dict[str, object],
    out_path: Path,
) -> None:
    """Render 4-panel dark-theme figure for Exp 13D 3D Spherical Horizon & Exp 13E Area Law."""
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.0), facecolor=BG_FIG)
    for ax in axes.flat:
        _style_axis(ax)

    fig.suptitle(
        r"Phase 13 (Part II): 3D Flamm–Schwarzschild Spherical Horizon (Cubic vs. AKN) & Holographic Area Laws",
        color="#f8fafc",
        fontsize=12.6,
        fontweight="bold",
        y=0.968,
    )

    cub = res_13d["Cubic"]  # type: ignore[index]
    akn = res_13d["AKN"]  # type: ignore[index]

    gx_c, gy_c, z_c = _render_eq_heatmap(np.asarray(cub["eq_xy"]), np.asarray(cub["eq_prob"]))
    gx_a, gy_a, z_a = _render_eq_heatmap(np.asarray(akn["eq_xy"]), np.asarray(akn["eq_prob"]))
    vmax_shared = float(max(np.nanpercentile(z_c, 99.2), np.nanpercentile(z_a, 99.2)))
    cmap = plt.cm.magma.copy()
    cmap.set_bad(color=BG_AX)

    for idx_p, (ax, gx, gy, z_mat, title_s, badge_s, edge_c) in enumerate(
        (
            (
                axes[0, 0],
                gx_c,
                gy_c,
                z_c,
                r"Exp 13D: 3D Cubic Ball Horizon Slice ($t=60$, $|z|\leq 0.75$)",
                f"3D Cubic ($N_{{\\mathrm{{tot}}}}={cub['N_tot']}$, $\\chi=1$):\n"
                f"26-Cone Skin CV($t=60$) = {float(cub['cv_26_t60']):.2f}%\n"
                f"Skin Ret = {float(cub['shell_skin_60']):.3f} | $t_{{echo}}$ = {float(cub['t_echo']):.2f}",
                CRIMSON,
            ),
            (
                axes[0, 1],
                gx_a,
                gy_a,
                z_a,
                r"Exp 13D: 3D AKN Quasicrystal Horizon Slice ($t=60$, $|z|\leq 0.75$)",
                f"3D AKN ($N_{{\\mathrm{{tot}}}}={akn['N_tot']}$, $\\chi=1$):\n"
                f"26-Cone Skin CV($t=60$) = {float(akn['cv_26_t60']):.2f}% "
                f"({float(res_13d['isotropy_ratio_cub_over_akn']):.2f}x smoother)\n"  # type: ignore[arg-type]
                f"Skin Ret = {float(akn['shell_skin_60']):.3f} | $t_{{echo}}$ = {float(akn['t_echo']):.2f}",
                CYAN,
            ),
        )
    ):
        im = ax.pcolormesh(gx, gy, z_mat, shading="auto", cmap=cmap, vmin=0.0, vmax=vmax_shared)
        th = np.linspace(0.0, 2.0 * np.pi, 240)
        ax.plot(2.0 * np.cos(th), 2.0 * np.sin(th), color="#f8fafc", linestyle="--", linewidth=1.4, label=r"Horizon $r_H=2.0$")
        ax.plot(3.8 * np.cos(th), 3.8 * np.sin(th), color=CYAN if idx_p == 1 else AMBER, linestyle=":", linewidth=1.3, label=r"Skin $r=3.8$")
        ax.set_aspect("equal")
        ax.set_xlim(-7.4, 7.4)
        ax.set_ylim(-7.4, 7.4)
        ax.set_title(title_s, color=FG_COL, fontsize=10.3, fontweight="bold", pad=9)
        ax.set_xlabel("$x$ (Bonds)", color=FG_COL, fontsize=9.8)
        ax.set_ylabel("$y$ (Bonds)", color=FG_COL, fontsize=9.8)
        ax.text(
            0.03,
            0.97,
            badge_s,
            transform=ax.transAxes,
            ha="left",
            va="top",
            color="#f8fafc",
            fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=edge_c, alpha=0.90),
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.025)
        cbar.ax.tick_params(colors=FG_COL, labelsize=8.0)

    # --- Panel 3 (Bottom-Left): Exp 13D 3D Echo Delay & Blueshift Saturation ---
    ax3 = axes[1, 0]
    t_c = np.asarray(cub["t_curve"], dtype=np.float64)
    det_c = np.asarray(cub["det_curve"], dtype=np.float64)
    p_c = np.asarray(cub["p_curve"], dtype=np.float64)
    t_a = np.asarray(akn["t_curve"], dtype=np.float64)
    det_a = np.asarray(akn["det_curve"], dtype=np.float64)
    p_a = np.asarray(akn["p_curve"], dtype=np.float64)

    ld1, = ax3.plot(t_c, det_c, color=CRIMSON, linewidth=2.1, label=r"Cubic Echo $P_{\mathrm{det}}(t)$ (Left)")
    ld2, = ax3.plot(t_a, det_a, color=CYAN, linewidth=2.2, label=r"AKN Echo $P_{\mathrm{det}}(t)$ (Left)")
    ax3.axvline(float(cub["t_echo"]), color=CRIMSON, linestyle=":", linewidth=1.3)
    ax3.axvline(float(akn["t_echo"]), color=CYAN, linestyle=":", linewidth=1.3)

    ax3_r = ax3.twinx()
    ax3_r.tick_params(colors=AMBER, labelsize=9.0)
    for sp in ax3_r.spines.values():
        sp.set_color("#334155")
    lp1, = ax3_r.plot(t_c, p_c, color=AMBER, linestyle="--", linewidth=1.6, label=r"Cubic $\|K\psi\|/\|\psi\|$ (Right)")
    lp2, = ax3_r.plot(t_a, p_a, color=EMERALD, linestyle="-.", linewidth=1.6, label=r"AKN $\|K\psi\|/\|\psi\|$ (Right)")

    ax3.set_xlim(0.0, 60.5)
    ax3.set_ylim(-0.005, max(float(det_c.max()), float(det_a.max())) * 1.25)
    ax3_r.set_ylim(0.0, 3.45)
    ax3.set_title(
        r"Exp 13D: 3D Spherical Echo Delay & Horizon Blueshift Saturation",
        color=FG_COL,
        fontsize=10.3,
        fontweight="bold",
        pad=9,
    )
    ax3.set_xlabel("Evolution Time $t$ (Natural Units)", color=FG_COL, fontsize=9.8)
    ax3.set_ylabel(r"Outer Detector Probability ($6 \leq r \leq 7$)", color=CYAN, fontsize=9.8)
    ax3_r.set_ylabel(r"Local Blueshift $\|K_{\mathrm{KD}}\psi\| / \|\psi\|$", color=AMBER, fontsize=9.8)
    leg3 = ax3.legend(
        [ld1, ld2, lp1, lp2],
        [ld1.get_label(), ld2.get_label(), lp1.get_label(), lp2.get_label()],
        loc="upper right",
        facecolor=BG_AX,
        edgecolor="#334155",
        fontsize=7.2,
        framealpha=0.94,
    )
    for txt in leg3.get_texts():
        txt.set_color(FG_COL)
    ax3.text(
        0.04,
        0.95,
        (
            f"Flamm $du/d\\rho|_H$ Err = {float(res_13d['du_drho_err']):.1e}\n"  # type: ignore[arg-type]
            f"Echo Delay: {float(akn['t_echo']):.2f} / {float(cub['t_echo']):.2f} = "
            f"{float(res_13d['echo_delay_ratio_akn_over_cub']):.2f}x\n"  # type: ignore[arg-type]
            f"Head-On Beam ($t=45$):\n"
            f"  Skin Retention = {float(res_13d['beam_skin_ratio_akn_over_cub']):.2f}x AKN/Cub\n"  # type: ignore[arg-type]
            f"  Escaped Refl   = {float(res_13d['beam_esc_ratio_akn_over_cub']):.2f}x AKN/Cub"  # type: ignore[arg-type]
        ),
        transform=ax3.transAxes,
        ha="left",
        va="top",
        color="#f8fafc",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=AMBER, alpha=0.92),
    )

    # --- Panel 4 (Bottom-Right): Exp 13E Normalized Area-Law Collapse S / (4*pi*r_H^2) ---
    ax4 = axes[1, 1]
    sc = res_13e["scalar"]  # type: ignore[index]
    kd = res_13e["kd"]  # type: ignore[index]
    k50 = res_13e["kappa50"]  # type: ignore[index]

    r_sc = np.asarray(sc["AKN_m0.05"]["radii"], dtype=np.float64)
    s_sc_pa = np.asarray(sc["AKN_m0.05"]["S"], dtype=np.float64) / (4.0 * np.pi * (r_sc ** 2))
    s_sc_pa /= s_sc_pa[2]  # Normalize to 1.0 at r_H = 2.5

    r_kd = np.asarray(kd["m0.15"]["radii"], dtype=np.float64)
    s_kd_pa = np.asarray(kd["m0.15"]["S"], dtype=np.float64) / (4.0 * np.pi * (r_kd ** 2))
    s_kd_pa /= s_kd_pa[2]  # Normalize to 1.0 at r_H = 1.8

    r_k50 = np.asarray(k50["radii"], dtype=np.float64)[1:]  # r_H >= 2.5
    s_bh_pa = (np.asarray(k50["S_active"], dtype=np.float64)[1:]) / (4.0 * np.pi * (r_k50 ** 2))
    s_bh_pa /= s_bh_pa[0]  # Normalize to 1.0 at r_H = 2.5

    s_th_pa = (np.asarray(k50["S_therm"], dtype=np.float64)[1:]) / (4.0 * np.pi * (r_k50 ** 2))
    s_th_pa /= s_th_pa[0]  # Normalize to 1.0 at r_H = 2.5

    ax4.axhline(1.0, color="#94a3b8", linestyle="--", linewidth=1.3, label="Exact Area-Law Flat Reference (1.0)")
    ax4.plot(r_sc, s_sc_pa, color=CYAN, marker="o", markersize=5.6, linewidth=2.1, label=rf"Scalar Vacuum AKN ($p={float(sc['AKN_m0.05']['p_ee']):.2f}$)")
    ax4.plot(r_kd, s_kd_pa, color=VIOLET, marker="^", markersize=5.8, linewidth=2.1, label=rf"Kähler–Dirac Sea AKN ($p={float(kd['m0.15']['p_kd']):.2f}$)")
    ax4.plot(r_k50, s_bh_pa, color=EMERALD, marker="s", markersize=5.8, linewidth=2.2, label=rf"Deadlocked 50/50 $\kappa=50$ Skin ($p={float(k50['p_active']):.2f}$)")
    ax4.plot(r_k50, s_th_pa, color=CRIMSON, marker="D", markersize=5.6, linewidth=2.2, label=rf"Thermal $\kappa=50$ Volume Gas ($p={float(k50['p_therm']):.2f}$)")

    ax4.set_xlim(1.0, 6.75)
    ax4.set_ylim(0.55, max(float(s_th_pa.max()) * 1.15, 2.75))
    ax4.set_title(
        r"Exp 13E: Normalized Area-Law Collapse $S(r_H) / (4\pi r_H^2)$ Across All 3 Substrates",
        color=FG_COL,
        fontsize=10.3,
        fontweight="bold",
        pad=9,
    )
    ax4.set_xlabel("Horizon / Region Radius $r_H$ (Bonds)", color=FG_COL, fontsize=9.8)
    ax4.set_ylabel(r"Entropy / Area (Normalized to $1.0$ at $r_{\mathrm{ref}}$)", color=FG_COL, fontsize=9.8)
    leg4 = ax4.legend(loc="upper left", facecolor=BG_AX, edgecolor="#334155", fontsize=7.3, framealpha=0.94)
    for txt in leg4.get_texts():
        txt.set_color(FG_COL)
    ax4.text(
        0.97,
        0.06,
        (
            "All 3 Substrates Show Area Law:\n"
            f"  Scalar EE: $p={float(sc['AKN_m0.05']['p_ee']):.2f}$ (vol $p={float(sc['AKN_m0.05']['p_vol']):.2f}$)\n"
            f"  KD Sea:    $p={float(kd['m0.15']['p_kd']):.2f}$ (dof $p={float(kd['m0.15']['p_dof']):.2f}$)\n"
            f"  $\\kappa=50$ Dead: $p={float(k50['p_active']):.2f}$ ($R^2_A={float(k50['r2_area_active']):.4f}$)\n"
            f"  Mean Skin Density = {float(k50['mean_bits_per_area']):.1f} bits/bond$^2$"
        ),
        transform=ax4.transAxes,
        ha="right",
        va="bottom",
        color="#f8fafc",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=EMERALD, alpha=0.92),
    )

    fig.subplots_adjust(left=0.062, right=0.935, bottom=0.068, top=0.905, wspace=0.23, hspace=0.30)
    fig.savefig(out_path, dpi=150, facecolor=BG_FIG)
    plt.close(fig)


def main() -> None:
    """Execute Phase 13 verification suite, export CSVs, and render both figures."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    res_13a, df_13a, res_13b, df_13b, res_13c, df_13c, res_13d, _df_13d, res_13e, _df_13e, _df_sum = (
        run_phase13_verification(out_dir)
    )

    fig1_path = out_dir / "phase13a_bandwidth_deadlock_horizon.png"
    fig2_path = out_dir / "phase13b_3d_horizon_and_area_law.png"
    render_phase13a_figure(res_13a, df_13a, res_13b, df_13b, res_13c, df_13c, fig1_path)
    render_phase13b_figure(res_13d, res_13e, fig2_path)

    print("\n[7] All Phase 13 Verification Checks Passed")
    print(f"    Saved figure 1 : {fig1_path}")
    print(f"    Saved figure 2 : {fig2_path}")


if __name__ == "__main__":
    main()
