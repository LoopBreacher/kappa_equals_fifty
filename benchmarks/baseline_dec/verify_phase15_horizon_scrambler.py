r"""Phase 15 verification: Interacting 12-Face Horizon Scrambler, Exact Page Curve,
Hayden–Preskill Mirror, Fast OTOC & kappa = 50 Remnant Capacity Audit.

Executes ONLY Phase 15 (Exps 15A–15D), verifies zero FFT imports/calls via
Python AST, enforces all quantitative invariants, exports 5 finite CSVs,
and renders a 4-panel dark-theme diagnostic figure into outputs/.

Scientific Scope:
  - Explicitly reports both bare_hardware (J = 1 per physical bond, capturing
    5-regular connectivity and diameter-3 speedup) and equal_energy (J_eff = 12 / E)
    OTOC scrambling dynamics so hardware connectivity vs. bond-dilution physics
    remains completely transparent.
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

from engines.horizon_scrambler_page import Phase15HorizonScramblerEngine

BG_FIG = "#0b1120"
BG_AX = "#0f172a"
FG_COL = "#e2e8f0"
GRID_COL = "#1e293b"
CYAN = "#22d3ee"
AMBER = "#f59e0b"
EMERALD = "#34d399"
CRIMSON = "#f43f5e"
VIOLET = "#a78bfa"


def audit_zero_fft_phase15() -> int:
    """Audit Phase 15 engine and benchmark via Python AST for zero FFT imports or calls."""
    targets = (
        REPO_ROOT / "engines" / "horizon_scrambler_page.py",
        REPO_ROOT / "benchmarks" / "baseline_dec" / "verify_phase15_horizon_scrambler.py",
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


def run_phase15_verification(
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
    """Run Exps 15A–15D headless, enforce assertions, and export 5 audited CSVs."""
    t_start = time.perf_counter()
    n_ast = audit_zero_fft_phase15()
    print("=" * 84)
    print("PHASE 15: INTERACTING 12-FACE HORIZON SCRAMBLER, PAGE CURVE, HP MIRROR & KAPPA=50")
    print("=" * 84)
    print(f"[0] AST Zero-FFT Compliance: {n_ast} Phase 15 Python files verified (0 FFT calls)")

    eng = Phase15HorizonScramblerEngine()

    # --- Exp 15A ---
    res_15a = eng.run_exp15a_page_curve(dt=0.28, seed=120, J=1.0, Delta=0.73)
    df_15a = pd.DataFrame(res_15a["rows"])  # type: ignore[arg-type]
    ico_m_15a: dict[str, int] = res_15a["ico_meta"]  # type: ignore[assignment]
    ring_m_15a: dict[str, int] = res_15a["ring_meta"]  # type: ignore[assignment]
    print(
        f"[1] Exp 15A Page Curve (N=12, dim=4096): "
        f"Ico RMSE={float(res_15a['ico_rmse']):.5f} bits | "  # type: ignore[arg-type]
        f"S(6)={float(res_15a['S_ico_peak']):.4f} (Ring={float(res_15a['S_ring_peak']):.4f}) | "  # type: ignore[arg-type]
        f"S_end={float(res_15a['S_ico_end']):.2e} | "  # type: ignore[arg-type]
        f"BI_Rem2={float(res_15a['S_rem2_end']):.4f}<=2, BI_Rem3={float(res_15a['S_rem3_end']):.4f}<=3 | "  # type: ignore[arg-type]
        f"rev={float(res_15a['rev_err']):.2e}, norm={float(res_15a['max_norm_err']):.2e} "  # type: ignore[arg-type]
        f"({float(res_15a['runtime_s']):.2f}s)"  # type: ignore[arg-type]
    )
    assert (ico_m_15a["n_edges"], ico_m_15a["deg_min"], ico_m_15a["deg_max"], ico_m_15a["diameter"]) == (30, 5, 5, 3)
    assert (ring_m_15a["n_edges"], ring_m_15a["deg_min"], ring_m_15a["deg_max"], ring_m_15a["diameter"]) == (12, 2, 2, 6)
    assert float(res_15a["max_norm_err"]) < 1e-12  # type: ignore[arg-type]
    assert float(res_15a["rev_err"]) < 1e-12  # type: ignore[arg-type]
    assert float(res_15a["ico_rmse"]) < 0.03  # type: ignore[arg-type]
    assert float(res_15a["S_ico_peak"]) > 5.15  # type: ignore[arg-type]
    assert float(res_15a["S_ico_end"]) < 1e-10  # type: ignore[arg-type]
    assert float(res_15a["S_rem2_peak"]) > 5.15  # type: ignore[arg-type]
    assert float(res_15a["S_rem2_end"]) <= 2.000  # type: ignore[arg-type]
    assert float(res_15a["S_rem3_end"]) <= 3.000  # type: ignore[arg-type]

    # --- Exp 15B ---
    res_15b = eng.run_exp15b_hayden_preskill(dt_decode=0.30, dt_sweep=0.25, seed=77, J=1.0, Delta=0.73)
    df_15b = pd.DataFrame(res_15b["rows"])  # type: ignore[arg-type]
    print(
        f"[2] Exp 15B Hayden-Preskill (N=14, dim=16384): "
        f"I_ico(k=2)={float(res_15b['I_ico_k2']):.4f} (>1.65), "  # type: ignore[arg-type]
        f"I_ico(k=3)={float(res_15b['I_ico_k3']):.4f} ({50.0*float(res_15b['I_ico_k3']):.1f}%) | "  # type: ignore[arg-type]
        f"t90_Ico={float(res_15b['t90_ico']):.4f} < t90_1D={float(res_15b['t90_chain']):.4f} | "  # type: ignore[arg-type]
        f"non_int_max(k<=6)={float(res_15b['non_int_max_k_le_6']):.2e} | "  # type: ignore[arg-type]
        f"cons_err={float(res_15b['max_cons_err']):.2e} ({float(res_15b['runtime_s']):.2f}s)"  # type: ignore[arg-type]
    )
    assert float(res_15b["max_cons_err"]) < 1e-11  # type: ignore[arg-type]
    assert float(res_15b["non_int_max_k_le_6"]) < 1e-10  # type: ignore[arg-type]
    assert float(res_15b["I_ico_k2"]) > 1.65  # type: ignore[arg-type]
    assert float(res_15b["I_ico_k3"]) > 1.80  # type: ignore[arg-type]
    assert float(res_15b["t90_ico"]) < float(res_15b["t90_chain"])  # type: ignore[arg-type]

    # --- Exp 15C ---
    res_15c = eng.run_exp15c_otoc_and_i3(
        dt=0.18,
        n_steps=28,
        sample_every=2,
        seed_state=314,
        seed_field=99,
        J=1.0,
        Delta=0.73,
    )
    df_15c = pd.DataFrame(res_15c["rows"])  # type: ignore[arg-type]
    ico_m_15c: dict[str, int] = res_15c["ico_meta"]  # type: ignore[assignment]
    prism_m_15c: dict[str, int] = res_15c["prism_meta"]  # type: ignore[assignment]
    ring_m_15c: dict[str, int] = res_15c["ring_meta"]  # type: ignore[assignment]
    t50_b_ico = float(res_15c["t50_bare_ico"])  # type: ignore[arg-type]
    t50_b_prism = float(res_15c["t50_bare_prism"])  # type: ignore[arg-type]
    t50_b_ring = float(res_15c["t50_bare_ring"])  # type: ignore[arg-type]
    t50_e_ico = float(res_15c["t50_eq_ico"])  # type: ignore[arg-type]
    t50_e_prism = float(res_15c["t50_eq_prism"])  # type: ignore[arg-type]
    t50_e_ring = float(res_15c["t50_eq_ring"])  # type: ignore[arg-type]
    print(
        f"[3] Exp 15C Antipodal OTOC & I3 (N=12): "
        f"Bare(J=1) t50 Ico={t50_b_ico:.4f}, Prism={t50_b_prism:.4f} (ratio={t50_b_ico/t50_b_prism:.4f}, {t50_b_prism/t50_b_ico:.2f}x), "
        f"Ring={t50_b_ring:.4f} ({t50_b_ring/t50_b_ico:.2f}x) | "
        f"EqualE(J=12/E) t50 Ico={t50_e_ico:.4f}, Prism={t50_e_prism:.4f}, Ring={t50_e_ring:.4f} | "
        f"min_I3=({float(res_15c['min_I3_bare_ico']):.3f}, {float(res_15c['min_I3_bare_prism']):.3f}, "  # type: ignore[arg-type]
        f"{float(res_15c['min_I3_bare_ring']):.3f}) ({float(res_15c['runtime_s']):.2f}s)"  # type: ignore[arg-type]
    )
    assert (ico_m_15c["n_edges"], ico_m_15c["deg_min"], ico_m_15c["deg_max"], ico_m_15c["diameter"]) == (30, 5, 5, 3)
    assert (prism_m_15c["n_edges"], prism_m_15c["deg_min"], prism_m_15c["deg_max"], prism_m_15c["diameter"]) == (18, 3, 3, 4)
    assert (ring_m_15c["n_edges"], ring_m_15c["deg_min"], ring_m_15c["deg_max"], ring_m_15c["diameter"]) == (12, 2, 2, 6)
    assert t50_b_ico <= 0.65 * t50_b_prism
    assert t50_b_ico <= 0.65 * t50_b_ring
    assert float(res_15c["min_I3_bare_ico"]) < -2.5  # type: ignore[arg-type]
    assert float(res_15c["min_I3_bare_prism"]) < -2.5  # type: ignore[arg-type]
    assert float(res_15c["min_I3_bare_ring"]) < -2.5  # type: ignore[arg-type]

    # --- Exp 15D ---
    res_15d = eng.run_exp15d_remnant_capacity_platonic(s_area_density=45.157)
    df_15d = pd.DataFrame(res_15d["rows"])  # type: ignore[arg-type]
    plat_recs: list[dict[str, int | str]] = res_15d["platonic"]  # type: ignore[assignment]
    k_by_name = {str(r["name"]): int(r["kappa_exact"]) for r in plat_recs}
    print(
        f"[4] Exp 15D Platonic & kappa=50 Ceiling: "
        f"Tet={k_by_name['Tetrahedron']}, Oct={k_by_name['Octahedron']}, Ico={k_by_name['Icosahedron']}, "
        f"Cube={k_by_name['Cube']}, Dodec={k_by_name['Dodecahedron']} | "
        f"AKN(r<=1.5)={res_15d['n_sites_1p5']} sites->{res_15d['C_rem_1p5']}b (R0_cross={float(res_15d['R0_cross_1p5']):.4f}), "  # type: ignore[arg-type]
        f"AKN(r<=2.5)={res_15d['n_sites_2p5']} sites->{res_15d['C_rem_2p5']}b (R0_cross={float(res_15d['R0_cross_2p5']):.4f}) "  # type: ignore[arg-type]
        f"({float(res_15d['runtime_s']):.2f}s)"  # type: ignore[arg-type]
    )
    assert k_by_name == {
        "Tetrahedron": 18,
        "Octahedron": 18,
        "Icosahedron": 18,
        "Cube": 32,
        "Dodecahedron": 50,
    }
    assert int(res_15d["kappa_max"]) == 50  # type: ignore[arg-type]
    assert int(res_15d["n_sites_1p5"]) == 13 and int(res_15d["C_rem_1p5"]) == 650  # type: ignore[arg-type]
    assert int(res_15d["n_sites_2p5"]) == 111 and int(res_15d["C_rem_2p5"]) == 5550  # type: ignore[arg-type]
    assert abs(float(res_15d["R0_cross_1p5"]) - 1.0703) < 0.01  # type: ignore[arg-type]
    assert abs(float(res_15d["R0_cross_2p5"]) - 3.1274) < 0.01  # type: ignore[arg-type]

    total_runtime = time.perf_counter() - t_start
    summary_row: dict[str, float | int] = {
        "ast_files_zero_fft": n_ast,
        "exp15a_max_norm_err": float(res_15a["max_norm_err"]),  # type: ignore[arg-type]
        "exp15a_rev_err": float(res_15a["rev_err"]),  # type: ignore[arg-type]
        "exp15a_ico_rmse_bits": float(res_15a["ico_rmse"]),  # type: ignore[arg-type]
        "exp15a_S_ico_peak_bits": float(res_15a["S_ico_peak"]),  # type: ignore[arg-type]
        "exp15a_S_ico_end_bits": float(res_15a["S_ico_end"]),  # type: ignore[arg-type]
        "exp15a_S_rem2_end_bits": float(res_15a["S_rem2_end"]),  # type: ignore[arg-type]
        "exp15a_S_rem3_end_bits": float(res_15a["S_rem3_end"]),  # type: ignore[arg-type]
        "exp15a_S_ring_peak_bits": float(res_15a["S_ring_peak"]),  # type: ignore[arg-type]
        "exp15b_max_info_cons_err": float(res_15b["max_cons_err"]),  # type: ignore[arg-type]
        "exp15b_non_int_max_k_le_6": float(res_15b["non_int_max_k_le_6"]),  # type: ignore[arg-type]
        "exp15b_I_ico_k2_bits": float(res_15b["I_ico_k2"]),  # type: ignore[arg-type]
        "exp15b_I_ico_k3_bits": float(res_15b["I_ico_k3"]),  # type: ignore[arg-type]
        "exp15b_recovery_k3_pct": 50.0 * float(res_15b["I_ico_k3"]),  # type: ignore[arg-type]
        "exp15b_t90_ico": float(res_15b["t90_ico"]),  # type: ignore[arg-type]
        "exp15b_t90_chain": float(res_15b["t90_chain"]),  # type: ignore[arg-type]
        "exp15c_t50_bare_ico": t50_b_ico,
        "exp15c_t50_bare_prism": t50_b_prism,
        "exp15c_t50_bare_ring": t50_b_ring,
        "exp15c_ratio_bare_ico_over_prism": t50_b_ico / t50_b_prism,
        "exp15c_speedup_bare_prism_over_ico": t50_b_prism / t50_b_ico,
        "exp15c_speedup_bare_ring_over_ico": t50_b_ring / t50_b_ico,
        "exp15c_t50_eq_ico": t50_e_ico,
        "exp15c_t50_eq_prism": t50_e_prism,
        "exp15c_t50_eq_ring": t50_e_ring,
        "exp15c_min_I3_bare_ico": float(res_15c["min_I3_bare_ico"]),  # type: ignore[arg-type]
        "exp15c_min_I3_bare_prism": float(res_15c["min_I3_bare_prism"]),  # type: ignore[arg-type]
        "exp15c_min_I3_bare_ring": float(res_15c["min_I3_bare_ring"]),  # type: ignore[arg-type]
        "exp15d_kappa_max": int(res_15d["kappa_max"]),  # type: ignore[arg-type]
        "exp15d_n_sites_r1p5": int(res_15d["n_sites_1p5"]),  # type: ignore[arg-type]
        "exp15d_C_rem_r1p5_bits": int(res_15d["C_rem_1p5"]),  # type: ignore[arg-type]
        "exp15d_R0_cross_r1p5": float(res_15d["R0_cross_1p5"]),  # type: ignore[arg-type]
        "exp15d_n_sites_r2p5": int(res_15d["n_sites_2p5"]),  # type: ignore[arg-type]
        "exp15d_C_rem_r2p5_bits": int(res_15d["C_rem_2p5"]),  # type: ignore[arg-type]
        "exp15d_R0_cross_r2p5": float(res_15d["R0_cross_2p5"]),  # type: ignore[arg-type]
        "total_runtime_s": total_runtime,
    }
    df_sum = pd.DataFrame([summary_row])

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_map = {
        "phase15_horizon_scrambler_summary.csv": df_sum,
        "phase15a_page_curve_remnant.csv": df_15a,
        "phase15b_hayden_preskill.csv": df_15b,
        "phase15c_otoc_scrambling.csv": df_15c,
        "phase15d_remnant_capacity_platonic.csv": df_15d,
    }
    for fname, df in csv_map.items():
        _check_df_finite(df, fname)
        df.to_csv(out_dir / fname, index=False)
    print(f"[5] Exported 5 audited Phase 15 CSVs (0 NaN/Inf) in {total_runtime:.2f}s")

    return res_15a, df_15a, res_15b, df_15b, res_15c, df_15c, res_15d, df_15d, df_sum


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=FG_COL, labelsize=9.0)
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(color=GRID_COL, linestyle="-", linewidth=0.65, alpha=0.60)


def render_phase15_figure(
    res_15a: dict[str, object],
    df_15a: pd.DataFrame,
    res_15b: dict[str, object],
    df_15b: pd.DataFrame,
    res_15c: dict[str, object],
    res_15d: dict[str, object],
    out_path: Path,
) -> None:
    """Render 4-panel dark-theme diagnostic figure for Phase 15."""
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.2), facecolor=BG_FIG)
    for ax in axes.flat:
        _style_axis(ax)

    fig.suptitle(
        r"Phase 15: Interacting 12-Face Horizon Scrambler, Exact Page Curve, Hayden-Preskill Mirror & $\kappa=50$ Remnant Ceiling",
        color="#f8fafc",
        fontsize=12.4,
        fontweight="bold",
        y=0.968,
    )

    # --- Panel 1 (Top-Left): Exp 15A Live Page Curve + BI Remnant Freeze ---
    ax1 = axes[0, 0]
    k_arr = df_15a["k_emitted"].to_numpy(dtype=np.float64)
    ax1.plot(
        k_arr,
        df_15a["S_page_exact"],
        color="#e2e8f0",
        linestyle="--",
        linewidth=1.8,
        marker="o",
        markersize=4.0,
        alpha=0.85,
        label="Exact Haar Page (1993)",
    )
    ax1.plot(
        k_arr,
        df_15a["S_ico_full"],
        color=CYAN,
        linestyle="-",
        linewidth=2.3,
        marker="o",
        markersize=5.6,
        label="Icosahedron Full (30 edges)",
    )
    ax1.plot(
        k_arr,
        df_15a["S_ico_bi_rem2"],
        color=EMERALD,
        linestyle="-",
        linewidth=2.0,
        marker="D",
        markersize=5.0,
        label=r"BI Remnant Freeze ($N_{\rm rem}=2$)",
    )
    ax1.plot(
        k_arr,
        df_15a["S_ico_bi_rem3"],
        color=VIOLET,
        linestyle="-",
        linewidth=2.0,
        marker="^",
        markersize=5.2,
        label=r"BI Remnant Freeze ($N_{\rm rem}=3$)",
    )
    ax1.plot(
        k_arr,
        df_15a["S_ring_slow"],
        color=CRIMSON,
        linestyle="-.",
        linewidth=1.9,
        marker="s",
        markersize=4.6,
        label="Slow 1D Ring Control",
    )
    ax1.axhline(2.0, color=EMERALD, linestyle=":", linewidth=1.2, alpha=0.75)
    ax1.axhline(3.0, color=VIOLET, linestyle=":", linewidth=1.2, alpha=0.75)
    ax1.set_xlim(-0.3, 12.3)
    ax1.set_ylim(-0.35, 7.10)
    ax1.set_xticks(range(0, 13, 2))
    ax1.set_title(
        r"Exp 15A: Exact 12-Face Page Curve & BI Remnant Purifications ($N=12$, dim$=4{,}096$)",
        color=FG_COL,
        fontsize=10.1,
        fontweight="bold",
        pad=9,
    )
    ax1.set_xlabel("Emitted Hawking Qubits $k$", color=FG_COL, fontsize=9.7)
    ax1.set_ylabel("Radiation Entropy $S(R)$ (Bits)", color=FG_COL, fontsize=9.7)
    leg1 = ax1.legend(loc="upper left", facecolor=BG_AX, edgecolor="#334155", fontsize=7.6, framealpha=0.94)
    for txt in leg1.get_texts():
        txt.set_color(FG_COL)
    ax1.text(
        0.97,
        0.96,
        (
            f"Ico vs Page RMSE = {float(res_15a['ico_rmse']):.5f} bits\n"
            f"Peak S(6) = {float(res_15a['S_ico_peak']):.4f} | End S(12) = {float(res_15a['S_ico_end']):.1e}\n"
            f"BI Rem2 = {float(res_15a['S_rem2_end']):.4f}<=2 | Rem3 = {float(res_15a['S_rem3_end']):.4f}<=3\n"
            f"Time-Rev Err = {float(res_15a['rev_err']):.2e} | Norm Err = {float(res_15a['max_norm_err']):.2e}"
        ),
        transform=ax1.transAxes,
        ha="right",
        va="top",
        color="#f8fafc",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=CYAN, alpha=0.92),
    )

    # --- Panel 2 (Top-Right): Exp 15B-1 Hayden-Preskill Decoding Curve ---
    ax2 = axes[0, 1]
    sub_b1 = df_15b[df_15b["section"] == "15B1_decode_curve"]
    styles_b1 = (
        ("Ico_Cap", "Ico Cap (8 steps, 15 edges)", CYAN, "o", "-"),
        ("Ico_Cap_Early", "Ico Cap Early (2 steps)", VIOLET, "D", "--"),
        ("Chain_1D", "1D Chain (8 steps, 6 edges)", AMBER, "s", "-."),
        ("Non_Interacting", "Non-Interacting (0 steps)", CRIMSON, "^", ":"),
    )
    for gkey, lbl, col, mk, ls in styles_b1:
        g_df = sub_b1[sub_b1["graph"] == gkey]
        ax2.plot(
            g_df["step_or_k"],
            g_df["I_R_EL"],
            color=col,
            marker=mk,
            linestyle=ls,
            markersize=5.4,
            linewidth=2.1,
            label=lbl,
        )
    ax2.axhline(1.80, color=EMERALD, linestyle="--", linewidth=1.3, label="90% Bell Recovery (1.80 bits)")
    ax2.axhline(2.00, color="#94a3b8", linestyle=":", linewidth=1.2, alpha=0.8)
    ax2.set_xlim(-0.2, 7.2)
    ax2.set_ylim(-0.14, 2.24)
    ax2.set_xticks(range(0, 8))
    ax2.set_title(
        r"Exp 15B-1: 14-Qubit Hayden-Preskill Mirror Decoding ($\dim=16{,}384$)",
        color=FG_COL,
        fontsize=10.1,
        fontweight="bold",
        pad=9,
    )
    ax2.set_xlabel(r"Late Emitted Hawking Qubits $k_{\rm late}$", color=FG_COL, fontsize=9.7)
    ax2.set_ylabel(r"Recovered Information $I(R_{\rm ref} : E \cup L)$ (Bits)", color=FG_COL, fontsize=9.7)
    leg2 = ax2.legend(
        loc="center",
        bbox_to_anchor=(0.45, 0.45),
        facecolor=BG_AX,
        edgecolor="#334155",
        fontsize=7.5,
        framealpha=0.94,
    )
    for txt in leg2.get_texts():
        txt.set_color(FG_COL)
    ax2.text(
        0.45,
        0.10,
        (
            f"Ico Cap: I(k=2)={float(res_15b['I_ico_k2']):.3f}, I(k=3)={float(res_15b['I_ico_k3']):.3f} bits ({50.0*float(res_15b['I_ico_k3']):.1f}%)\n"
            f"Non-Int locked at k<=6: {float(res_15b['non_int_max_k_le_6']):.1e} | Sum Err: {float(res_15b['max_cons_err']):.1e}"
        ),
        transform=ax2.transAxes,
        ha="center",
        va="bottom",
        color="#f8fafc",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.33", facecolor=BG_AX, edgecolor=EMERALD, alpha=0.92),
    )

    # --- Panel 3 (Bottom-Left): Exp 15B-2 Scrambling Speed at k_late = 3 ---
    ax3 = axes[1, 0]
    sub_b2 = df_15b[df_15b["section"] == "15B2_scrambling_speed_k3"]
    for gkey, lbl, col, mk, ls in (
        ("Ico_Cap", "Ico Cap (15 edges, frustrated)", CYAN, "o", "-"),
        ("Chain_1D", "1D Chain (6 edges)", AMBER, "s", "--"),
    ):
        g_df = sub_b2[sub_b2["graph"] == gkey]
        ax3.plot(
            g_df["t_scr"],
            g_df["I_R_EL"],
            color=col,
            marker=mk,
            linestyle=ls,
            markersize=5.2,
            linewidth=2.2,
            label=lbl,
        )
    t90_ico = float(res_15b["t90_ico"])  # type: ignore[arg-type]
    t90_ch = float(res_15b["t90_chain"])  # type: ignore[arg-type]
    ax3.axhline(1.80, color=EMERALD, linestyle="--", linewidth=1.35, label="90% Mirror Threshold (1.80 bits)")
    ax3.axvline(t90_ico, color=CYAN, linestyle=":", linewidth=1.5)
    ax3.axvline(t90_ch, color=AMBER, linestyle=":", linewidth=1.5)
    ax3.scatter([t90_ico, t90_ch], [1.80, 1.80], color=[CYAN, AMBER], s=65, zorder=5, edgecolor="#f8fafc", linewidth=0.9)
    ax3.set_xlim(-0.08, 3.58)
    ax3.set_ylim(-0.10, 2.22)
    ax3.set_title(
        r"Exp 15B-2: Hayden-Preskill Scrambling Speed Sweep ($k_{\rm late}=3$ Fixed)",
        color=FG_COL,
        fontsize=10.1,
        fontweight="bold",
        pad=9,
    )
    ax3.set_xlabel(r"Scrambling Time $t_{\rm scr}$ (Trotter Units)", color=FG_COL, fontsize=9.7)
    ax3.set_ylabel(r"Mutual Information $I(R_{\rm ref} : E \cup L)$ (Bits)", color=FG_COL, fontsize=9.7)
    leg3 = ax3.legend(
        loc="lower right",
        bbox_to_anchor=(0.98, 0.30),
        facecolor=BG_AX,
        edgecolor="#334155",
        fontsize=7.7,
        framealpha=0.94,
    )
    for txt in leg3.get_texts():
        txt.set_color(FG_COL)
    ax3.text(
        0.98,
        0.06,
        (
            f"Ico Cap 90% time: t_90 = {t90_ico:.4f}\n"
            f"1D Chain 90% time: t_90 = {t90_ch:.4f}\n"
            f"Ico Cap reaches 90% mirror {(t90_ch/t90_ico - 1.0)*100:.1f}% faster ({t90_ch/t90_ico:.2f}x)"
        ),
        transform=ax3.transAxes,
        ha="right",
        va="bottom",
        color="#f8fafc",
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_AX, edgecolor=AMBER, alpha=0.92),
    )

    # --- Panel 4 (Bottom-Right): Exp 15C OTOC + I_3 & Exp 15D Ceiling Badge ---
    ax4 = axes[1, 1]
    ser: dict[tuple[str, str], dict[str, object]] = res_15c["series"]  # type: ignore[assignment]
    s_b_ico = ser[("bare_hardware", "Icosahedron")]
    s_b_pri = ser[("bare_hardware", "Cubic_Prism")]
    s_b_rng = ser[("bare_hardware", "Ring_1D")]
    s_e_ico = ser[("equal_energy", "Icosahedron")]

    t_arr = s_b_ico["t"]  # type: ignore[assignment]
    l1 = ax4.plot(
        t_arr,
        s_b_ico["C"],
        color=CYAN,
        marker="o",
        markersize=4.8,
        linewidth=2.2,
        label=r"OTOC Ico ($J=1$, $t_{50\%}=$" + f"{float(s_b_ico['t50']):.2f})",
    )
    l2 = ax4.plot(
        t_arr,
        s_b_pri["C"],
        color=AMBER,
        marker="s",
        markersize=4.5,
        linewidth=2.0,
        label=r"OTOC Prism ($J=1$, $t_{50\%}=$" + f"{float(s_b_pri['t50']):.2f})",
    )
    l3 = ax4.plot(
        t_arr,
        s_b_rng["C"],
        color=EMERALD,
        marker="^",
        markersize=4.8,
        linewidth=2.0,
        label=r"OTOC Ring ($J=1$, $t_{50\%}=$" + f"{float(s_b_rng['t50']):.2f})",
    )
    l4 = ax4.plot(
        t_arr,
        s_e_ico["C"],
        color="#94a3b8",
        linestyle=":",
        linewidth=1.8,
        label=r"OTOC Ico Equal-E ($J=0.4$, $t_{50\%}=$" + f"{float(s_e_ico['t50']):.2f})",
    )
    ax4.axhline(0.50, color="#cbd5e1", linestyle="--", linewidth=1.1, alpha=0.65)
    ax4.axhline(0.00, color="#475569", linestyle="-", linewidth=0.9, alpha=0.7)

    # Align left y=0 with right y=0 so upper C and lower I_3 never intersect
    ax4.set_xlim(-0.10, 5.15)
    ax4.set_ylim(-0.85, 1.55)
    ax4.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00])

    ax4_r = ax4.twinx()
    ax4_r.set_ylim(-4.00, 7.294)
    ax4_r.set_yticks([-3.5, -2.5, -1.5, 0.0])
    ax4_r.tick_params(colors=CRIMSON, labelsize=8.8)
    for sp in ax4_r.spines.values():
        sp.set_color("#334155")

    l5 = ax4_r.plot(
        t_arr,
        s_b_ico["I3"],
        color=CRIMSON,
        linestyle="--",
        marker="v",
        markersize=4.4,
        linewidth=2.0,
        label=r"Tripartite $I_3$ Ico ($\min=$" + f"{float(s_b_ico['min_I3']):.2f})",
    )
    l6 = ax4_r.plot(
        t_arr,
        s_b_pri["I3"],
        color=VIOLET,
        linestyle="-.",
        linewidth=1.7,
        label=r"Tripartite $I_3$ Prism ($\min=$" + f"{float(s_b_pri['min_I3']):.2f})",
    )

    ax4.set_title(
        r"Exp 15C & 15D: Antipodal OTOC Butterfly, $I_3(A:B:C) < 0$ & $\kappa=50$ Remnant Ceiling",
        color=FG_COL,
        fontsize=9.9,
        fontweight="bold",
        pad=9,
    )
    ax4.set_xlabel("Time $t$ (Trotter Units)", color=FG_COL, fontsize=9.7)
    ax4.set_ylabel(r"Antipodal OTOC $C_{\rm anti}(t)$", color=CYAN, fontsize=9.5)
    ax4_r.set_ylabel(r"Tripartite Mutual Info $I_3(A:B:C)$ (Bits)", color=CRIMSON, fontsize=9.5)

    handles = l1 + l2 + l3 + l4 + l5 + l6
    labels = [str(h.get_label()) for h in handles]
    leg4 = ax4.legend(
        handles,
        labels,
        loc="upper right",
        ncol=2,
        facecolor=BG_AX,
        edgecolor="#334155",
        fontsize=6.9,
        framealpha=0.94,
    )
    for txt in leg4.get_texts():
        txt.set_color(FG_COL)

    t50_ico = float(s_b_ico["t50"])  # type: ignore[arg-type]
    t50_pri = float(s_b_pri["t50"])  # type: ignore[arg-type]
    t50_rng = float(s_b_rng["t50"])  # type: ignore[arg-type]
    ax4.text(
        0.975,
        0.378,
        (
            f"15C Speedup: Ico {t50_pri/t50_ico:.2f}x vs Prism | {t50_rng/t50_ico:.2f}x vs Ring\n"
            f"15D Platonic Max kappa = {int(res_15d['kappa_max'])} (Dodecahedron = 2*5^2)\n"
            f"Remnant r<=1.5: {res_15d['C_rem_1p5']}b (R0>{float(res_15d['R0_cross_1p5']):.2f}) | "
            f"r<=2.5: {res_15d['C_rem_2p5']}b (R0>{float(res_15d['R0_cross_2p5']):.2f})"
        ),
        transform=ax4.transAxes,
        ha="right",
        va="bottom",
        color="#f8fafc",
        fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.33", facecolor=BG_AX, edgecolor=VIOLET, alpha=0.92),
    )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.945))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=BG_FIG)
    plt.close(fig)


def main() -> None:
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    res_15a, df_15a, res_15b, df_15b, res_15c, _, res_15d, _, _ = run_phase15_verification(out_dir)
    fig_path = out_dir / "phase15_horizon_scrambler_page_hp.png"
    render_phase15_figure(res_15a, df_15a, res_15b, df_15b, res_15c, res_15d, fig_path)
    print(f"[6] Saved Phase 15 figure: {fig_path}")


if __name__ == "__main__":
    main()
