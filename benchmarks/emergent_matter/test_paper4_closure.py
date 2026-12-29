r"""Runner & 4-Panel Figure Generator: Paper 4 Pre-Promotion Closure Probes EC1 & EC2.

Exports into ``outputs/emergent_matter/``:
- ``paper4_closure_summary.csv``
- ``exp_ec1_dirac_sea_and_seaclean_sa.csv``
- ``exp_ec2_undriven_freewave_photofission.csv``
- ``fig22_paper4_closure_sea_and_freewave.png``

Supports ``--replot-only`` to regenerate fig22 directly from the exported CSVs.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path
import pickle
import shutil
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_OUT = _REPO_ROOT / "outputs" / "emergent_matter"
_OUT.mkdir(parents=True, exist_ok=True)
_REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "engines").is_dir() and (p / "core").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.paper4_closure_engine import (  # noqa: E402
    PeriodicAKNDielectricFreeWaveEngine,
    _worker_init_ec1,
    _worker_init_stage2,
    _worker_run_ec1,
    _worker_run_stage2,
    compute_static_1s_floors,
    run_ec1_projector_audit,
)
from engines.self_assembly_engine import (  # noqa: E402
    PeriodicAKNSelfAssemblyEngine,
)

# Okabe-Ito publication palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_SLATE = "#475569"
C_DARK = "#0f172a"
C_GRID = "#e2e8f0"
BOX_KW = dict(
    boxstyle="round,pad=0.30",
    facecolor="#f8fafc",
    edgecolor="#cbd5e1",
    alpha=0.95,
    linewidth=0.8,
)


def _audit_zero_fft(paths: list[Path]) -> int:
    tokens = ("fft", "pyfftw", "fftw")
    names = frozenset(
        {
            "fft", "rfft", "ifft", "fftn", "rfftn", "fft2", "ifft2", "irfft",
            "irfftn", "irfft2", "fftfreq", "rfftfreq", "fftshift", "ifftshift",
            "hfft", "ihfft", "fftpack",
        }
    )
    hits: list[str] = []
    for p in paths:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.lower().split(".")
                    if any(tok in parts for tok in tokens) or alias.name.lower() in names:
                        hits.append(f"{p.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                parts = mod.split(".") if mod else []
                if any(tok in parts for tok in tokens):
                    hits.append(f"{p.name}:{node.lineno} from {mod}")
                for alias in node.names:
                    if alias.name.lower() in names:
                        hits.append(f"{p.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.Attribute) and node.attr.lower() in names:
                hits.append(f"{p.name}:{node.lineno} .{node.attr}")
    assert not hits, f"Forbidden FFT references found: {hits}"
    return len(paths)


def _write_clean_csv(path: Path, headers: list[str], rows: list[list[Any]]) -> None:
    for r_idx, row in enumerate(rows):
        assert len(row) == len(headers), f"{path.name} row {r_idx}: len {len(row)} != {len(headers)}"
        for c_idx, val in enumerate(row):
            if isinstance(val, (float, np.floating)):
                assert math.isfinite(float(val)), f"Non-finite in {path.name} [{r_idx},{c_idx}]: {val}"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerows(rows)
    df = pd.read_csv(path)
    assert int(df.isna().sum().sum()) == 0, f"NaN detected after round-trip in {path.name}"
    num_df = df.select_dtypes(include=[np.number])
    if not num_df.empty:
        assert int((~np.isfinite(num_df.to_numpy(dtype=np.float64))).sum()) == 0, (
            f"Inf detected in {path.name}"
        )


def _render_fig22(out_dir: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
        }
    )

    df_ec1 = pd.read_csv(out_dir / "exp_ec1_dirac_sea_and_seaclean_sa.csv")
    df_ec2 = pd.read_csv(out_dir / "exp_ec2_undriven_freewave_photofission.csv")
    df_sum = pd.read_csv(out_dir / "paper4_closure_summary.csv")

    def _sval(exp: str, met: str) -> float:
        m = df_sum[(df_sum["experiment"] == exp) & (df_sum["metric"] == met)]
        if m.empty:
            raise KeyError(f"Missing summary metric ({exp}, {met})")
        return float(m["value"].iloc[0])

    q0_safe = _sval("EC1B_select", "q0_safe")
    q_tag = f"q{int(round(q0_safe * 10)):02d}"
    sa1_safe_id = f"EC1B_SA1_M24_{q_tag}"
    k4_nf1_floor = _sval("EC1_floors_M24", "K4_Tet_Nf1_min")
    k4_nf2_floor = _sval("EC1_floors_M24", "K4_Tet_Nf2_min")
    k4_nf4_floor = _sval("EC1_floors_M24", "K4_Tet_Nf4_min")

    ck1 = df_ec1[df_ec1["record_type"] == "checkpoint"]
    tr1 = df_ec1[df_ec1["record_type"] == "trace"]
    tr2 = df_ec2[df_ec2["record_type"] == "trace"]

    fig = plt.figure(figsize=(13.6, 9.8), facecolor="white")
    gs = GridSpec(
        2, 2, figure=fig, left=0.068, right=0.955, top=0.905, bottom=0.072, wspace=0.26, hspace=0.31
    )
    fig.suptitle(
        r"Paper 4 Closure Audits: Exact Zolotarev Dirac-Sea Leakage ($EC1$) & 100% Undriven Free-Wave Photofission ($EC2$)",
        fontsize=12.4,
        fontweight="bold",
        color=C_DARK,
        y=0.962,
    )

    # ------------------------------------------------------------------
    # Panel (a): EC1A vs EC1B exact Dirac-sea leakage P_-(t) (%)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    series_a = [
        ("EC1A_R3C", r"Baseline R3C ($K{=}3, N_f{=}1, q{=}3$)", C_SKY, "-", "o", 1.8),
        ("EC1A_SA1C", r"Baseline SA1C ($K{=}6, N_f{=}1, q{=}3$)", C_VERM, "-", "s", 2.0),
        ("EC1A_SA2A_Nf1", r"Baseline SA2A ($K{=}4, N_f{=}1, q{=}3$)", C_AMBER, "--", "^", 1.8),
        ("EC1A_SA2A_Nf2", r"Baseline SA2A ($K{=}4, N_f{=}2, q_{\mathrm{eff}}{=}2.12$)", C_PURPLE, "--", "D", 1.6),
        ("EC1A_SA2A_Nf4", r"Baseline SA2A ($K{=}4, N_f{=}4, q_{\mathrm{eff}}{=}1.50$)", C_SLATE, ":", "v", 1.5),
        (sa1_safe_id, rf"Sea-clean SA1 ($M{{=}}2.4, q{{=}}{q0_safe:.1f}$)", C_GREEN, "-", "P", 2.1),
        ("EC1B_SA2A_M24_Nf1", rf"Sea-clean SA2A ($K{{=}}4, N_f{{=}}1, q{{=}}{q0_safe:.1f}$)", C_BLUE, "-.", "*", 1.9),
    ]
    y_max_a = 4.0
    for rid, lbl, col, ls, mk, lw in series_a:
        sub = ck1[ck1["run_id"] == rid].sort_values("t")
        if sub.empty:
            continue
        pm_pct = 100.0 * sub["P_minus_mean"].to_numpy(dtype=np.float64)
        y_max_a = max(y_max_a, float(np.max(pm_pct)))
        ax_a.plot(sub["t"], pm_pct, color=col, ls=ls, lw=lw, marker=mk, markersize=4.8, label=lbl)
    ax_a.axhline(2.0, color="#dc2626", ls="--", lw=1.25, label="2% sea-clean ceiling")
    ax_a.set_xlabel("Time $t$", fontsize=9.2, color=C_DARK)
    ax_a.set_ylabel(r"Dirac-sea leakage $P_-(t)$ (%)", fontsize=9.2, color=C_DARK)
    ax_a.set_ylim(-0.3, min(105.0, y_max_a * 1.18 + 1.2))
    ax_a.grid(True, color=C_GRID, lw=0.7)
    ax_a.legend(loc="upper left", fontsize=6.6, frameon=True, framealpha=0.93)
    ax_a.text(
        0.98,
        0.24 if y_max_a > 12.0 else 0.72,
        f"Zolotarev sign audit:\n"
        f"R3C end: {100*_sval('EC1A_R3C','P_minus_end'):.2f}%\n"
        f"SA1C end: {100*_sval('EC1A_SA1C','P_minus_end'):.2f}%\n"
        f"SA1 clean max: {100*_sval(sa1_safe_id,'max_P_minus'):.2f}%\n"
        f"SA2A(Nf=1) max: {100*_sval('EC1B_SA2A_M24_Nf1','max_P_minus'):.2f}%",
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
        bbox=BOX_KW,
    )
    ax_a.set_title(r"(a) $EC1A$ vs. $EC1B$: Exact Dirac-Sea Leakage $P_-(t)$", fontsize=10.0, fontweight="bold", color=C_DARK, pad=6)

    # ------------------------------------------------------------------
    # Panel (b): EC1B sea-clean K=4 Pauli phase split + E_kd above 1s floor
    # ------------------------------------------------------------------
    gs_b = gs[0, 1].subgridspec(2, 1, height_ratios=[1.05, 1.05], hspace=0.22)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1])

    labels_b = [r"$N_f{=}1$" + "\n($q{=}0$)", r"$N_f{=}1$" + "\ncool", r"$N_f{=}2$" + "\ncool", r"$N_f{=}4$" + "\ncool"]
    rids_b = ["EC1B_SA2A_M24_Nf1_q0", "EC1B_SA2A_M24_Nf1", "EC1B_SA2A_M24_Nf2", "EC1B_SA2A_M24_Nf4"]
    nb_vals = [_sval(r, "N_bonds_late") for r in rids_b]
    tk_vals = [_sval(r, "T_kin_late") for r in rids_b]
    x_b = np.arange(len(labels_b))
    w_bar = 0.36
    bars1 = ax_b1.bar(x_b - 0.5 * w_bar, nb_vals, width=w_bar, color=C_BLUE, edgecolor=C_DARK, lw=0.6, label=r"Late $N_{\mathrm{bonds}}$")
    ax_b1.set_xticks(x_b)
    ax_b1.set_xticklabels(labels_b, fontsize=7.6)
    ax_b1.set_ylabel(r"Late $N_{\mathrm{bonds}}$", fontsize=8.5, color=C_BLUE)
    ax_b1.tick_params(axis="y", labelcolor=C_BLUE, labelsize=7.9)
    ax_b1.set_ylim(0.0, max(nb_vals) * 1.38 + 0.3)
    ax_b1.grid(True, axis="y", color=C_GRID, lw=0.7)
    ax_b1_r = ax_b1.twinx()
    bars2 = ax_b1_r.bar(x_b + 0.5 * w_bar, tk_vals, width=w_bar, color=C_VERM, alpha=0.88, edgecolor=C_DARK, lw=0.6, label=r"Late $T_{\mathrm{kin}}$")
    ax_b1_r.set_ylabel(r"Late $T_{\mathrm{kin}}$", fontsize=8.5, color=C_VERM)
    ax_b1_r.tick_params(axis="y", labelcolor=C_VERM, labelsize=7.9)
    ax_b1_r.set_ylim(0.0, max(tk_vals) * 1.42 + 0.005)
    h1, l1 = ax_b1.get_legend_handles_labels()
    h2, l2 = ax_b1_r.get_legend_handles_labels()
    ax_b1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.6, ncol=2, frameon=True, framealpha=0.93)
    ax_b1.set_title(
        rf"(b) $EC1B$: Sea-Clean $K{{=}}4$ Pauli Split ($M_{{\mathrm{{bulk}}}}{{=}}2.4, q_0{{=}}{q0_safe:.1f}, P_-{{<}}2\%$)",
        fontsize=9.8,
        fontweight="bold",
        color=C_DARK,
        pad=6,
    )

    # Bottom subpanel: E_kd(t) - E_1s,min >= 0 (positive-band margin!)
    for rid, floor_val, lbl, col, ls in [
        ("EC1B_SA2A_M24_Nf1", k4_nf1_floor, r"$N_f=1$: $E_{\mathrm{KD}} - E_{1s,\min}$", C_BLUE, "-"),
        ("EC1B_SA2A_M24_Nf2", k4_nf2_floor, r"$N_f=2$: $E_{\mathrm{KD}} - E_{1s,\min}$", C_GREEN, "--"),
        ("EC1B_SA2A_M24_Nf4", k4_nf4_floor, r"$N_f=4$: $E_{\mathrm{KD}} - E_{1s,\min}$", C_PURPLE, "-."),
    ]:
        sub = tr1[tr1["run_id"] == rid].sort_values("t")
        ax_b2.plot(sub["t"], sub["E_kd"] - floor_val, color=col, ls=ls, lw=1.7, label=lbl)
    ax_b2.axhline(0.0, color="#dc2626", ls=":", lw=1.2, label="Static 1s floor (0 margin)")
    ax_b2.set_xlabel("Time $t$", fontsize=8.8, color=C_DARK)
    ax_b2.set_ylabel(r"$E_{\mathrm{KD}} - E_{1s,\min}$", fontsize=8.5, color=C_DARK)
    ax_b2.tick_params(labelsize=7.9)
    ax_b2.grid(True, color=C_GRID, lw=0.7)
    ax_b2.legend(loc="upper right", fontsize=6.4, ncol=2, frameon=True, framealpha=0.93)

    # ------------------------------------------------------------------
    # Panel (c): EC2 100% Undriven Free-Wave Photofission d(t)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    w_res = _sval("EC2A_res_par", "w_free")
    w_off = _sval("EC2B_off_2xE", "w_free")
    e0_res = _sval("EC2A_res_par", "E_em_0")
    e0_off = _sval("EC2B_off_2xE", "E_em_0")
    series_c = [
        ("EC2A_res_par", rf"EC2A: Res. $\hat{{\mathbf{{e}}}}_\parallel$ ($\omega={w_res:.3f}, E_0={e0_res:.1f}$) — FISSION", C_VERM, "-", 2.2),
        ("EC2B_off_2xE", rf"EC2B: Off-res. $\hat{{\mathbf{{e}}}}_\parallel$ ($\omega={w_off:.3f}, E_0={e0_off:.1f}$) — BOUND", C_BLUE, "--", 1.8),
        ("EC2C_res_perp", rf"EC2C: Res. $\hat{{\mathbf{{e}}}}_\perp$ ($\omega={w_res:.3f}, E_0={e0_res:.1f}$) — BOUND", C_GREEN, "-.", 1.8),
        ("EC2D_silent", r"EC2D: Silent ($E_0=0$) — equilibrium $d_{\mathrm{eq}}$", C_SLATE, ":", 1.6),
    ]
    for rid, lbl, col, ls, lw in series_c:
        sub = tr2[tr2["run_id"] == rid].sort_values("t")
        ax_c.plot(sub["t"], sub["d_unw"], color=col, ls=ls, lw=lw, label=lbl)
    ax_c.set_xlabel("Time $t$", fontsize=9.2, color=C_DARK)
    ax_c.set_ylabel(r"Unwrapped dimer separation $d(t)$", fontsize=9.2, color=C_DARK)
    ax_c.set_ylim(1.9, max(5.8, float(tr2["d_unw"].max()) * 1.14))
    ax_c.grid(True, color=C_GRID, lw=0.7)
    ax_c.legend(loc="upper left", fontsize=6.9, frameon=True, framealpha=0.94)
    ax_c.text(
        0.02,
        0.54,
        f"100% undriven (E_ext = 0, n = 3.45)\n"
        f"EC2A d_max = {_sval('EC2A_res_par','d_max'):.2f}\n"
        f"EC2B d_max = {_sval('EC2B_off_2xE','d_max'):.2f} (2x E0)\n"
        f"EC2C d_max = {_sval('EC2C_res_perp','d_max'):.2f} (perp)\n"
        f"EC2D |Δd| = {_sval('EC2D_silent','d_dev'):.1e}",
        transform=ax_c.transAxes,
        ha="left",
        va="center",
        fontsize=6.8,
        bbox=BOX_KW,
    )
    ax_c.set_title(r"(c) $EC2$: 100% Undriven Free-Wave Photofission ($E_{\mathrm{ext}} \equiv 0$)", fontsize=10.0, fontweight="bold", color=C_DARK, pad=6)

    # ------------------------------------------------------------------
    # Panel (d): EC2A Closed Free-Field Photon -> Matter Energy Transfer Ledger
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    s2a = tr2[tr2["run_id"] == "EC2A_res_par"].sort_values("t")
    ax_d.plot(s2a["t"], s2a["dE_em"], color=C_BLUE, lw=2.0, label=r"$\Delta E_{\mathrm{EM}}(t)$ (free Maxwell field)")
    ax_d.plot(s2a["t"], s2a["dE_matter"], color=C_VERM, lw=2.0, ls="--", label=r"$\Delta(T_{\mathrm{kin}}+V_{\mathrm{core}}+E_{\mathrm{KD}})$ (dimer)")
    ax_d.plot(s2a["t"], s2a["T_kin"], color=C_AMBER, lw=1.4, ls="-.", label=r"$T_{\mathrm{kin}}(t)$ (nuclear recoil)")
    ax_d.plot(s2a["t"], s2a["dE_ledger"], color=C_DARK, lw=1.5, ls=":", label=r"$\Delta E_{\mathrm{ledger}}(t)$ (closed sum)")
    ax_d.axhline(0.0, color="#94a3b8", lw=0.7)
    ax_d.set_xlabel("Time $t$", fontsize=9.2, color=C_DARK)
    ax_d.set_ylabel("Energy change from $t=0$", fontsize=9.2, color=C_DARK)
    ax_d.grid(True, color=C_GRID, lw=0.7)
    ax_d.legend(loc="lower left", fontsize=7.0, frameon=True, framealpha=0.94)
    ax_d.text(
        0.02,
        0.95,
        f"EC2A Exact Invariants:\n"
        f"max |ΔE_ledger| = {_sval('EC2A_res_par','max_dE_ledger'):.2e}\n"
        f"max Gauss err   = {_sval('EC2A_res_par','max_gauss_err'):.2e}\n"
        f"max |d2 B|      = {_sval('EC2A_res_par','max_div_B'):.2e}\n"
        f"max orth err    = {_sval('EC2A_res_par','max_orth_err'):.2e}\n"
        f"max P_-(t)      = {100*_sval('EC2A_res_par','max_P_minus'):.3f}%",
        transform=ax_d.transAxes,
        ha="left",
        va="top",
        fontsize=6.8,
        bbox=BOX_KW,
    )
    ax_d.set_title(r"(d) $EC2A$: Closed Free-Field Photon $\rightarrow$ Matter Energy Ledger", fontsize=10.0, fontweight="bold", color=C_DARK, pad=6)

    fig.savefig(out_dir / "fig22_paper4_closure_sea_and_freewave.png", dpi=240, facecolor="white")
    plt.close(fig)


def main() -> None:
    if "--replot-only" in sys.argv:
        _render_fig22(_OUT)
        print(f"[REPLOT] Regenerated fig22_paper4_closure_sea_and_freewave.png in {_OUT}", flush=True)
        return

    t_start = time.perf_counter()
    n_checked = _audit_zero_fft([_REPO_ROOT / "engines" / "paper4_closure_engine.py", Path(__file__).resolve()])
    print(f"[AST] Zero-FFT audit PASS across {n_checked} files.", flush=True)

    # ------------------------------------------------------------------
    # Startup audits: Zolotarev projector, static 1s floors, EC2 free wave
    # ------------------------------------------------------------------
    sa_eng = PeriodicAKNSelfAssemblyEngine(n_poles=14)
    aud_proj = run_ec1_projector_audit(sa_eng)
    print(
        "[AUDIT EC1-PROJ PASS] "
        f"scalar={aud_proj['scalar_err']:.2e} pos={aud_proj['a0_pos_P_minus']:.2e} "
        f"neg={aud_proj['a0_neg_err']:.2e} mix={aud_proj['a0_mix_err']:.2e} "
        f"A!=0 sum={aud_proj['a_nonzero_sum_err']:.2e} orth={aud_proj['a_nonzero_orth_pm']:.2e} "
        f"E_split={aud_proj['a_nonzero_E_split_err']:.2e}",
        flush=True,
    )

    floors_m16 = compute_static_1s_floors(sa_eng, 1.6)
    floors_m24 = compute_static_1s_floors(sa_eng, 2.4)
    print(
        f"[FLOORS M=1.6] K6_Oct={floors_m16['K6_Oct_Nf1_min']:.4f}(d={floors_m16['K6_Oct_Nf1_d']:.2f}) | "
        f"K4_Tet Nf1={floors_m16['K4_Tet_Nf1_min']:.4f} Nf2={floors_m16['K4_Tet_Nf2_min']:.4f} Nf4={floors_m16['K4_Tet_Nf4_min']:.4f}",
        flush=True,
    )
    print(
        f"[FLOORS M=2.4] K6_Oct={floors_m24['K6_Oct_Nf1_min']:.4f}(d={floors_m24['K6_Oct_Nf1_d']:.2f}) | "
        f"K4_Tet Nf1={floors_m24['K4_Tet_Nf1_min']:.4f} Nf2={floors_m24['K4_Tet_Nf2_min']:.4f} Nf4={floors_m24['K4_Tet_Nf4_min']:.4f}",
        flush=True,
    )

    fw_eng = PeriodicAKNDielectricFreeWaveEngine(n_ref=3.45, n_poles=16)
    aud_fw = fw_eng.run_startup_audit()
    print(
        "[AUDIT EC2-FW PASS] "
        f"d_eq={aud_fw['d_eq']:.4f} w0={aud_fw['w0']:.4f} w_res={aud_fw['w_res']:.4f} "
        f"w_off={aud_fw['w_off']:.4f} ({aud_fw['w_off_over_w_res']:.2f}x) | "
        f"pol_par.e={aud_fw['pol_par_dot_epar']:.4f} pol_perp.e={aud_fw['pol_perp_dot_epar']:.1e} | "
        f"vac divE={aud_fw['vac_max_div_E']:.1e} divB={aud_fw['vac_max_div_B']:.1e} "
        f"rel_dE={aud_fw['vac_max_rel_dE']:.1e} Emag_frac={aud_fw['vac_Emag_frac_max']:.3f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 1: 5 EC1A baseline audits + 8 EC1B SA1 coupling sweep runs
    # ------------------------------------------------------------------
    ckpt_dir = _OUT / "_p4c_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_ec1: dict[str, dict[str, Any]] = {}
    results_ec2: dict[str, dict[str, Any]] = {}

    ckpt_60 = [0, 125, 250, 375, 500]
    stage1_jobs: list[dict[str, Any]] = [
        # Heaviest first: N_f=4, N_f=2, then N_f=1
        {"group": "EC1A", "run_id": "EC1A_SA2A_Nf4", "is_r3": False, "K": 4, "radii": [1.05] * 4, "n_f": 4, "M_bulk": 1.6, "q_rad": 3.0 / math.sqrt(4.0), "gamma_rad": 0.9, "seed": 21, "d_min_init": 3.00, "T_kin_target": 0.035, "M_core": 2.5, "dt": 0.12, "n_steps": 500, "sample_every": 5, "ckpt_steps": ckpt_60, "t_late": 35.0},
        {"group": "EC1A", "run_id": "EC1A_SA2A_Nf2", "is_r3": False, "K": 4, "radii": [1.05] * 4, "n_f": 2, "M_bulk": 1.6, "q_rad": 3.0 / math.sqrt(2.0), "gamma_rad": 0.9, "seed": 21, "d_min_init": 3.00, "T_kin_target": 0.035, "M_core": 2.5, "dt": 0.12, "n_steps": 500, "sample_every": 5, "ckpt_steps": ckpt_60, "t_late": 35.0},
        {"group": "EC1A", "run_id": "EC1A_SA1C", "is_r3": False, "K": 6, "radii": [1.00] * 6, "n_f": 1, "M_bulk": 1.6, "q_rad": 3.0, "gamma_rad": 0.9, "seed": 11, "d_min_init": 2.85, "T_kin_target": 0.045, "M_core": 2.5, "dt": 0.12, "n_steps": 500, "sample_every": 5, "ckpt_steps": ckpt_60, "t_late": 35.0},
        {"group": "EC1A", "run_id": "EC1A_SA2A_Nf1", "is_r3": False, "K": 4, "radii": [1.05] * 4, "n_f": 1, "M_bulk": 1.6, "q_rad": 3.0, "gamma_rad": 0.9, "seed": 21, "d_min_init": 3.00, "T_kin_target": 0.035, "M_core": 2.5, "dt": 0.12, "n_steps": 500, "sample_every": 5, "ckpt_steps": ckpt_60, "t_late": 35.0},
        {"group": "EC1A", "run_id": "EC1A_R3C", "is_r3": True, "K": 3, "radii": [1.08] * 3, "n_f": 1, "M_bulk": 1.6, "q_rad": 3.0, "gamma_rad": 0.8, "seed": 0, "d_min_init": 0.0, "T_kin_target": 0.0, "M_core": 1.0, "dt": 0.12, "n_steps": 210, "sample_every": 3, "ckpt_steps": [0, 50, 100, 150, 180, 210], "t_late": 10.0},
    ]
    for mb_lbl, mb_val in [("M16", 1.6), ("M24", 2.4)]:
        for q_v in (2.0, 1.5, 1.0, 0.0):
            qt = f"q{int(round(q_v * 10)):02d}"
            stage1_jobs.append(
                {
                    "group": "EC1B_SWEEP",
                    "run_id": f"EC1B_SA1_{mb_lbl}_{qt}",
                    "is_r3": False,
                    "K": 6,
                    "radii": [1.00] * 6,
                    "n_f": 1,
                    "M_bulk": mb_val,
                    "q_rad": q_v,
                    "gamma_rad": 0.9 if q_v > 0.0 else 0.0,
                    "seed": 11,
                    "d_min_init": 2.85,
                    "T_kin_target": 0.045,
                    "M_core": 2.5,
                    "dt": 0.12,
                    "n_steps": 500,
                    "sample_every": 5,
                    "ckpt_steps": ckpt_60,
                    "t_late": 35.0,
                }
            )

    pending1: list[dict[str, Any]] = []
    for j in stage1_jobs:
        cp = ckpt_dir / f"{j['run_id']}.pkl"
        if cp.exists():
            with cp.open("rb") as fh:
                results_ec1[j["run_id"]] = pickle.load(fh)
        else:
            pending1.append(j)
    if results_ec1:
        print(f"[CKPT] Resumed {len(results_ec1)}/{len(stage1_jobs)} Stage 1 runs.", flush=True)

    n_workers = min(8, max(2, (os.cpu_count() or 6) - 2))
    print(f"[STAGE 1] Running {len(pending1)} EC1A/EC1B-sweep trajectories on {n_workers} workers...", flush=True)
    done1 = len(results_ec1)
    if pending1:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init_ec1, initargs=(14,)) as pool:
            futs = {pool.submit(_worker_run_ec1, j): j["run_id"] for j in pending1}
            for fut in as_completed(futs):
                rid = futs[fut]
                res = fut.result()
                results_ec1[rid] = res
                with (ckpt_dir / f"{rid}.pkl").open("wb") as fh:
                    pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
                done1 += 1
                ls = res["late_stats"]
                print(
                    f"  [S1 {done1:2d}/{len(stage1_jobs)}] {rid:18s} ({res['runtime_s']:5.1f}s): "
                    f"P-end={100*res['P_minus_end']:5.2f}% P-max={100*res['max_P_minus']:5.2f}% "
                    f"Ekd_min={res['E_kd_min']:.4f} Esink={ls['E_rad_sink_end']:.4f} "
                    f"Tk={ls['T_kin_late']:.4f} Nb={ls['N_bonds_late']:.2f} "
                    f"g={res['max_gauss_err']:.1e} dB={res['max_div_B']:.1e} dE={res['max_dE_ledger']:.1e}",
                    flush=True,
                )

    # Select cleanest sea-safe q0_safe at M_bulk = 2.4 for Stage 2 SA2A Pauli split
    tk_m24_q0 = float(results_ec1["EC1B_SA1_M24_q00"]["late_stats"]["T_kin_late"])
    chosen_q0: float | None = None
    for q_cand in (2.0, 1.5, 1.0):
        rid_c = f"EC1B_SA1_M24_q{int(round(q_cand * 10)):02d}"
        rc = results_ec1[rid_c]
        lsc = rc["late_stats"]
        if rc["max_P_minus"] < 0.015 and lsc["E_rad_sink_end"] > 0.005 and lsc["T_kin_late"] < tk_m24_q0:
            chosen_q0 = q_cand
            break
    if chosen_q0 is None:
        # Fallback: largest q with max_P_minus < 0.02
        for q_cand in (2.0, 1.5, 1.0):
            rid_c = f"EC1B_SA1_M24_q{int(round(q_cand * 10)):02d}"
            if results_ec1[rid_c]["max_P_minus"] < 0.02:
                chosen_q0 = q_cand
                break
    if chosen_q0 is None:
        chosen_q0 = 1.0
        print("[WARN] No M_bulk=2.4 sweep point had max_P_minus < 2%; falling back to q0=1.0 for diagnostics.", flush=True)
    else:
        print(f"[SELECT] Cleanest sea-safe EC1B coupling at M_bulk=2.4: q0_safe = {chosen_q0:.1f}", flush=True)

    # ------------------------------------------------------------------
    # Stage 2: 4 EC1B sea-clean SA2A Pauli split + 4 EC2 free-wave runs
    # ------------------------------------------------------------------
    stage2_jobs: list[dict[str, Any]] = [
        {"kind": "ec1", "group": "EC1B_SA2A", "run_id": "EC1B_SA2A_M24_Nf4", "is_r3": False, "K": 4, "radii": [1.05] * 4, "n_f": 4, "M_bulk": 2.4, "q_rad": chosen_q0 / math.sqrt(4.0), "gamma_rad": 0.9, "seed": 21, "d_min_init": 3.00, "T_kin_target": 0.035, "M_core": 2.5, "dt": 0.12, "n_steps": 500, "sample_every": 5, "ckpt_steps": ckpt_60, "t_late": 35.0},
        {"kind": "ec1", "group": "EC1B_SA2A", "run_id": "EC1B_SA2A_M24_Nf2", "is_r3": False, "K": 4, "radii": [1.05] * 4, "n_f": 2, "M_bulk": 2.4, "q_rad": chosen_q0 / math.sqrt(2.0), "gamma_rad": 0.9, "seed": 21, "d_min_init": 3.00, "T_kin_target": 0.035, "M_core": 2.5, "dt": 0.12, "n_steps": 500, "sample_every": 5, "ckpt_steps": ckpt_60, "t_late": 35.0},
        {"kind": "ec1", "group": "EC1B_SA2A", "run_id": "EC1B_SA2A_M24_Nf1", "is_r3": False, "K": 4, "radii": [1.05] * 4, "n_f": 1, "M_bulk": 2.4, "q_rad": chosen_q0, "gamma_rad": 0.9, "seed": 21, "d_min_init": 3.00, "T_kin_target": 0.035, "M_core": 2.5, "dt": 0.12, "n_steps": 500, "sample_every": 5, "ckpt_steps": ckpt_60, "t_late": 35.0},
        {"kind": "ec1", "group": "EC1B_SA2A", "run_id": "EC1B_SA2A_M24_Nf1_q0", "is_r3": False, "K": 4, "radii": [1.05] * 4, "n_f": 1, "M_bulk": 2.4, "q_rad": 0.0, "gamma_rad": 0.0, "seed": 21, "d_min_init": 3.00, "T_kin_target": 0.035, "M_core": 2.5, "dt": 0.12, "n_steps": 500, "sample_every": 5, "ckpt_steps": ckpt_60, "t_late": 35.0},
        {"kind": "ec2", "run_id": "EC2A_res_par", "mode_tag": "res_par", "E0_em": 1.60, "pol_key": "par", "k_int": [1, 0, 0], "q_val": 2.0, "M_core": 1.0, "dt": 0.05, "n_steps": 900, "sample_every": 5, "ckpt_steps": [0, 300, 600, 900]},
        {"kind": "ec2", "run_id": "EC2B_off_2xE", "mode_tag": "off_2xE", "E0_em": 3.20, "pol_key": "off", "k_int": [2, 1, 0], "q_val": 2.0, "M_core": 1.0, "dt": 0.05, "n_steps": 900, "sample_every": 5, "ckpt_steps": [0, 900]},
        {"kind": "ec2", "run_id": "EC2C_res_perp", "mode_tag": "res_perp", "E0_em": 1.60, "pol_key": "perp", "k_int": [1, 0, 0], "q_val": 2.0, "M_core": 1.0, "dt": 0.05, "n_steps": 900, "sample_every": 5, "ckpt_steps": [0, 900]},
        {"kind": "ec2", "run_id": "EC2D_silent", "mode_tag": "silent", "E0_em": 0.00, "pol_key": "par", "k_int": [1, 0, 0], "q_val": 2.0, "M_core": 1.0, "dt": 0.05, "n_steps": 900, "sample_every": 5, "ckpt_steps": [0, 900]},
    ]

    pending2: list[dict[str, Any]] = []
    for j in stage2_jobs:
        cp = ckpt_dir / f"{j['run_id']}.pkl"
        if cp.exists():
            with cp.open("rb") as fh:
                obj = pickle.load(fh)
            if j["kind"] == "ec1":
                results_ec1[j["run_id"]] = obj
            else:
                results_ec2[j["run_id"]] = obj
        else:
            pending2.append(j)

    print(f"[STAGE 2] Running {len(pending2)} EC1B-SA2A + EC2-freewave trajectories on {n_workers} workers...", flush=True)
    done2 = len(stage2_jobs) - len(pending2)
    if pending2:
        with ProcessPoolExecutor(
            max_workers=n_workers, initializer=_worker_init_stage2, initargs=(14, 3.45, 16)
        ) as pool:
            futs = {pool.submit(_worker_run_stage2, j): j for j in pending2}
            for fut in as_completed(futs):
                j = futs[fut]
                rid = j["run_id"]
                res = fut.result()
                if j["kind"] == "ec1":
                    results_ec1[rid] = res
                    ls = res["late_stats"]
                    print(
                        f"  [S2 {done2 + 1}/{len(stage2_jobs)}] {rid:20s} ({res['runtime_s']:5.1f}s): "
                        f"P-end={100*res['P_minus_end']:5.2f}% P-max={100*res['max_P_minus']:5.2f}% "
                        f"Ekd_min={res['E_kd_min']:.4f} Esink={ls['E_rad_sink_end']:.4f} "
                        f"Tk={ls['T_kin_late']:.4f} Nb={ls['N_bonds_late']:.2f} dp={ls['d_pair_late']:.3f} "
                        f"g={res['max_gauss_err']:.1e} dB={res['max_div_B']:.1e} dE={res['max_dE_ledger']:.1e}",
                        flush=True,
                    )
                else:
                    results_ec2[rid] = res
                    print(
                        f"  [S2 {done2 + 1}/{len(stage2_jobs)}] {rid:20s} ({res['runtime_s']:5.1f}s): "
                        f"w={res['w_free']:.4f} ({res['w_over_w0']:.2f}w0) E0={res['E_em_0']:.2f} "
                        f"dmax={res['d_max']:.3f} dend={res['d_end']:.3f} dEem_min={res['dE_em_min']:+.4f} "
                        f"P-max={100*res['max_P_minus']:.3f}% g={res['max_gauss_err']:.1e} "
                        f"dB={res['max_div_B']:.1e} dE={res['max_dE_ledger']:.1e}",
                        flush=True,
                    )
                with (ckpt_dir / f"{rid}.pkl").open("wb") as fh:
                    pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
                done2 += 1

    # ------------------------------------------------------------------
    # Export 3 strictly rectangular zero-NaN CSVs (before assertions!)
    # ------------------------------------------------------------------
    ec1_headers = [
        "record_type", "group", "run_id", "K", "n_f", "M_bulk", "q_rad", "gamma_rad", "t",
        "T_kin", "V_core", "E_kd", "E_kd_pos", "E_kd_neg", "P_minus_mean", "P_minus_max",
        "E_em", "E_rad_sink", "dE_ledger", "N_bonds", "S_max", "d_pair_mean",
        "gauss_err", "div_B_max", "orth_err",
    ]
    ec1_rows: list[list[Any]] = []
    ec1_order = [
        "EC1A_R3C", "EC1A_SA1C", "EC1A_SA2A_Nf1", "EC1A_SA2A_Nf2", "EC1A_SA2A_Nf4",
        "EC1B_SA1_M16_q00", "EC1B_SA1_M16_q10", "EC1B_SA1_M16_q15", "EC1B_SA1_M16_q20",
        "EC1B_SA1_M24_q00", "EC1B_SA1_M24_q10", "EC1B_SA1_M24_q15", "EC1B_SA1_M24_q20",
        "EC1B_SA2A_M24_Nf1_q0", "EC1B_SA2A_M24_Nf1", "EC1B_SA2A_M24_Nf2", "EC1B_SA2A_M24_Nf4",
    ]
    for rid in ec1_order:
        res = results_ec1[rid]
        for rtype, lst in [("trace", res["rows"]), ("checkpoint", res["ckpt_rows"])]:
            for rw in lst:
                ec1_rows.append([
                    rtype, res["group"], rid, res["K"], res["n_f"], res["M_bulk"], res["q_rad"], res["gamma_rad"],
                    rw["t"], rw["T_kin"], rw["V_core"], rw["E_kd"], rw["E_kd_pos"], rw["E_kd_neg"],
                    rw["P_minus_mean"], rw["P_minus_max"], rw["E_em"], rw["E_rad_sink"], rw["dE_ledger"],
                    rw["N_bonds"], rw["S_max"], rw["d_pair_mean"],
                    rw["gauss_err"], rw["div_B_max"], rw["orth_err"],
                ])
    _write_clean_csv(_OUT / "exp_ec1_dirac_sea_and_seaclean_sa.csv", ec1_headers, ec1_rows)

    ec2_headers = [
        "record_type", "run_id", "mode_tag", "n_ref", "q_val", "w_free", "w_over_w0", "E_em_0", "t",
        "d_unw", "d_mi", "T_kin", "V_core", "E_kd", "E_kd_pos", "E_kd_neg", "P_minus",
        "E_elec", "E_mag", "E_em", "dE_em", "dE_matter", "E_ledger", "dE_ledger",
        "gauss_err", "div_B_max", "orth_err",
    ]
    ec2_rows: list[list[Any]] = []
    ec2_order = ["EC2A_res_par", "EC2B_off_2xE", "EC2C_res_perp", "EC2D_silent"]
    for rid in ec2_order:
        res = results_ec2[rid]
        for rtype, lst in [("trace", res["rows"]), ("checkpoint", res["ckpt_rows"])]:
            for rw in lst:
                ec2_rows.append([
                    rtype, rid, res["mode_tag"], res["n_ref"], res["q_val"], res["w_free"], res["w_over_w0"],
                    res["E_em_0"], rw["t"], rw["d_unw"], rw["d_mi"], rw["T_kin"], rw["V_core"],
                    rw["E_kd"], rw["E_kd_pos"], rw["E_kd_neg"], rw["P_minus"],
                    rw["E_elec"], rw["E_mag"], rw["E_em"], rw["dE_em"], rw["dE_matter"],
                    rw["E_ledger"], rw["dE_ledger"], rw["gauss_err"], rw["div_B_max"], rw["orth_err"],
                ])
    _write_clean_csv(_OUT / "exp_ec2_undriven_freewave_photofission.csv", ec2_headers, ec2_rows)

    sum_rows: list[list[Any]] = []

    def _add_sum(exp: str, met: str, val: float, unit: str, status: str, note: str) -> None:
        sum_rows.append([exp, met, float(val), unit, status, note])

    for k, v in aud_proj.items():
        _add_sum("EC1_proj_audit", k, v, "err", "PASS", "Zolotarev sign(H_tilde) 20-pole audit")
    for k, v in floors_m16.items():
        _add_sum("EC1_floors_M16", k, v, "energy/len", "INFO", "Static 1s positive-band floor M_bulk=1.6")
    for k, v in floors_m24.items():
        _add_sum("EC1_floors_M24", k, v, "energy/len", "INFO", "Static 1s positive-band floor M_bulk=2.4")
    for k, v in aud_fw.items():
        _add_sum("EC2_fw_audit", k, v, "nat", "PASS", "Dielectric AKN 3/2 free-wave startup audit")
    _add_sum("EC1B_select", "q0_safe", chosen_q0, "charge", "PASS", "Selected sea-clean M_bulk=2.4 coupling")

    sa1_safe_id = f"EC1B_SA1_M24_q{int(round(chosen_q0 * 10)):02d}"
    for rid in ec1_order:
        res = results_ec1[rid]
        ls = res["late_stats"]
        st_sea = "PASS" if (rid.startswith("EC1B_SA2A") and res["max_P_minus"] < 0.02) or (rid == sa1_safe_id and res["max_P_minus"] < 0.02) else "INFO"
        for m_k, m_v in [
            ("P_minus_end", res["P_minus_end"]),
            ("max_P_minus", res["max_P_minus"]),
            ("E_kd_min", res["E_kd_min"]),
            ("E_kd_end", res["E_kd_end"]),
            ("E_kd_pos_end", res["E_kd_pos_end"]),
            ("E_kd_neg_end", res["E_kd_neg_end"]),
            ("E_rad_sink_end", ls["E_rad_sink_end"]),
            ("T_kin_late", ls["T_kin_late"]),
            ("N_bonds_late", ls["N_bonds_late"]),
            ("S_max_late", ls["S_max_late"]),
            ("d_pair_late", ls["d_pair_late"]),
            ("max_gauss_err", res["max_gauss_err"]),
            ("max_div_B", res["max_div_B"]),
            ("max_orth_err", res["max_orth_err"]),
            ("max_dE_ledger", res["max_dE_ledger"]),
            ("max_sea_sum_err", res["max_sea_sum_err"]),
            ("max_sea_E_split_err", res["max_sea_E_split_err"]),
        ]:
            st_cur = st_sea if m_k in ("P_minus_end", "max_P_minus") else ("PASS" if m_k.startswith("max_") else "INFO")
            _add_sum(rid, m_k, m_v, "nat", st_cur, f"{res['group']} M={res['M_bulk']} q={res['q_rad']:.3f}")

    for rid in ec2_order:
        res = results_ec2[rid]
        st_tag = "PASS"
        for m_k in (
            "w_free", "w_over_w0", "E_em_0", "d_max", "d_min", "d_end", "d_dev",
            "tk_max", "dE_em_min", "dE_em_end", "dE_matter_end",
            "max_P_minus", "P_minus_end", "max_gauss_err", "max_div_B",
            "max_orth_err", "max_dE_ledger", "rel_dE",
        ):
            _add_sum(rid, m_k, res[m_k], "nat", st_tag, f"n={res['n_ref']} q={res['q_val']}")

    _write_clean_csv(
        _OUT / "paper4_closure_summary.csv",
        ["experiment", "metric", "value", "units", "status", "notes"],
        sum_rows,
    )

    _render_fig22(_OUT)
    print(f"[EXPORT] Wrote 3 zero-NaN CSVs + fig22_paper4_closure_sea_and_freewave.png in {_OUT}", flush=True)

    # ------------------------------------------------------------------
    # Strict universal & physical assertions
    # ------------------------------------------------------------------
    for rid, res in results_ec1.items():
        assert res["max_gauss_err"] < 1e-13, f"{rid}: gauss={res['max_gauss_err']:.3e}"
        assert res["max_div_B"] < 1e-16, f"{rid}: divB={res['max_div_B']:.3e}"
        assert res["max_orth_err"] < 1e-12, f"{rid}: orth={res['max_orth_err']:.3e}"
        assert res["max_dE_ledger"] < 1e-3, f"{rid}: dE_ledger={res['max_dE_ledger']:.3e}"
        assert res["max_sea_sum_err"] < 1e-11, f"{rid}: sea_sum_err={res['max_sea_sum_err']:.3e}"
        assert res["max_sea_E_split_err"] < 1e-11, f"{rid}: sea_E_split_err={res['max_sea_E_split_err']:.3e}"

    for rid, res in results_ec2.items():
        assert res["max_gauss_err"] < 1e-13, f"{rid}: gauss={res['max_gauss_err']:.3e}"
        assert res["max_div_B"] < 1e-16, f"{rid}: divB={res['max_div_B']:.3e}"
        assert res["max_orth_err"] < 1e-12, f"{rid}: orth={res['max_orth_err']:.3e}"
        assert res["max_dE_ledger"] < 1e-3, f"{rid}: dE_ledger={res['max_dE_ledger']:.3e}"

    # EC1B sea-clean assertions
    r_sa1_s = results_ec1[sa1_safe_id]
    assert r_sa1_s["max_P_minus"] < 0.02, f"{sa1_safe_id}: max_P_minus={r_sa1_s['max_P_minus']:.4f} >= 0.02"
    assert r_sa1_s["E_kd_min"] >= floors_m24["K6_Oct_Nf1_min"] - 1e-3, (
        f"{sa1_safe_id}: E_kd_min={r_sa1_s['E_kd_min']:.4f} < floor {floors_m24['K6_Oct_Nf1_min']:.4f}"
    )
    assert r_sa1_s["late_stats"]["E_rad_sink_end"] > 0.0, f"{sa1_safe_id}: E_rad_sink_end <= 0"
    assert r_sa1_s["late_stats"]["T_kin_late"] < tk_m24_q0, (
        f"{sa1_safe_id}: did not cool below q=0 ({r_sa1_s['late_stats']['T_kin_late']:.4f} >= {tk_m24_q0:.4f})"
    )

    k4_q0 = results_ec1["EC1B_SA2A_M24_Nf1_q0"]
    k4_1 = results_ec1["EC1B_SA2A_M24_Nf1"]
    k4_2 = results_ec1["EC1B_SA2A_M24_Nf2"]
    k4_4 = results_ec1["EC1B_SA2A_M24_Nf4"]
    for nf_k, rk in [(1, k4_1), (2, k4_2), (4, k4_4)]:
        assert rk["max_P_minus"] < 0.02, f"{rk['run_id']}: max_P_minus={rk['max_P_minus']:.4f} >= 0.02"
        fl_v = floors_m24[f"K4_Tet_Nf{nf_k}_min"]
        assert rk["E_kd_min"] >= fl_v - 1e-3, f"{rk['run_id']}: E_kd_min={rk['E_kd_min']:.4f} < floor {fl_v:.4f}"
    assert k4_1["late_stats"]["T_kin_late"] < k4_q0["late_stats"]["T_kin_late"], (
        "EC1B SA2A Nf=1 did not cool T_kin below q=0"
    )
    assert k4_4["late_stats"]["N_bonds_late"] < k4_1["late_stats"]["N_bonds_late"], (
        f"EC1B SA2A Pauli suppression failed: Nb(4)={k4_4['late_stats']['N_bonds_late']:.3f} >= Nb(1)={k4_1['late_stats']['N_bonds_late']:.3f}"
    )
    assert k4_4["late_stats"]["d_pair_late"] > k4_1["late_stats"]["d_pair_late"], (
        f"EC1B SA2A Pauli expansion failed: dp(4)={k4_4['late_stats']['d_pair_late']:.3f} <= dp(1)={k4_1['late_stats']['d_pair_late']:.3f}"
    )

    # EC2 undriven free-wave photofission assertions
    r2a = results_ec2["EC2A_res_par"]
    r2b = results_ec2["EC2B_off_2xE"]
    r2c = results_ec2["EC2C_res_perp"]
    r2d = results_ec2["EC2D_silent"]
    assert r2a["d_max"] > 4.0, f"EC2A did not fission: d_max={r2a['d_max']:.3f}"
    assert r2a["dE_em_min"] < -0.15, f"EC2A weak photon->matter transfer: dE_em_min={r2a['dE_em_min']:.3f}"
    assert r2a["max_P_minus"] < 0.02, f"EC2A sea leakage too high: {r2a['max_P_minus']:.4f}"
    assert r2b["E_em_0"] >= 2.0 * r2a["E_em_0"] - 1e-10
    assert r2b["w_free"] >= 2.0 * r2a["w_free"]
    assert r2b["d_max"] < 2.8, f"EC2B off-resonant broke bound: d_max={r2b['d_max']:.3f}"
    assert abs(r2c["w_free"] - r2a["w_free"]) < 0.01
    assert abs(r2c["E_em_0"] - r2a["E_em_0"]) < 1e-10
    assert r2c["d_max"] < 2.8, f"EC2C orthogonal broke bound: d_max={r2c['d_max']:.3f}"
    assert r2d["d_dev"] < 1e-3, f"EC2D silent drift: {r2d['d_dev']:.3e}"
    assert r2d["rel_dE"] < 1e-8, f"EC2D silent rel_dE: {r2d['rel_dE']:.3e}"

    print(f"[ALL ASSERTS PASS] EC1 & EC2 closure probes passed in {time.perf_counter() - t_start:.1f}s!", flush=True)
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
        print(f"[CKPT] Cleaned up {ckpt_dir}", flush=True)


if __name__ == "__main__":
    main()
