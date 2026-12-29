r"""Isolated Benchmark & Publication Figures: Spontaneous Multi-Core Self-Assembly (Exp SA1-SA4).

Strict isolation & scope notes:
- Does NOT modify any tracked repository file or any existing lab file.
- Exports 4 strictly rectangular zero-NaN CSVs and 2 crisp white-background 4-panel PNGs
  into ``outputs/emergent_matter/``.
- Verifies strictly zero FFT imports/calls via Python AST inspection on both new modules.
- Supports ``--replot-only`` to regenerate figures directly from the saved CSVs.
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
from matplotlib.colors import Normalize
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

from engines.self_assembly_engine import (  # noqa: E402
    PeriodicAKNSelfAssemblyEngine,
    _worker_init_sa,
    _worker_run_sa,
    compute_capture_flash_metrics,
)

# Okabe-Ito publication palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_SLATE = "#334155"
C_DARK = "#0f172a"
C_GRID = "#e2e8f0"
BOX_KW = dict(
    boxstyle="round,pad=0.28",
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
    # Round-trip integrity verification
    df = pd.read_csv(path)
    n_nan = int(df.isna().sum().sum())
    num_df = df.select_dtypes(include=[np.number])
    n_inf = int((~np.isfinite(num_df.to_numpy(dtype=np.float64))).sum()) if not num_df.empty else 0
    assert n_nan == 0 and n_inf == 0, f"CSV {path.name} failed zero-NaN/Inf check: nan={n_nan}, inf={n_inf}"


def _encode_bonds_str(bonds: list[tuple[int, int]]) -> str:
    if not bonds:
        return "none"
    return ";".join(f"{i}-{j}" for i, j in bonds)


def _decode_bonds_str(raw: str) -> list[tuple[int, int]]:
    s = str(raw).strip()
    if not s or s == "none":
        return []
    out: list[tuple[int, int]] = []
    for tok in s.split(";"):
        a, b = tok.split("-")
        out.append((int(a), int(b)))
    return out


def _pca_2d_project(coords: np.ndarray) -> np.ndarray:
    """Deterministic 2D PCA projection for crisp cluster morphology viewing."""
    c = coords - np.mean(coords, axis=0, keepdims=True)
    if len(c) <= 2:
        return c[:, :2]
    cov = c.T @ c
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    u = eigvecs[:, order[:2]]
    proj = c @ u
    # Deterministic sign convention
    for ax in (0, 1):
        idx = int(np.argmax(np.abs(proj[:, ax])))
        if proj[idx, ax] < 0.0:
            proj[:, ax] *= -1.0
    return proj


def _draw_cluster_subax(
    ax: plt.Axes,
    coords3: np.ndarray,
    bonds: list[tuple[int, int]],
    radii: np.ndarray,
    species: np.ndarray,
    charges: np.ndarray,
    title: str,
    badge: str,
    color_by_charge: bool = False,
    cmap: Any = None,
    norm: Any = None,
) -> None:
    proj = _pca_2d_project(coords3)
    # Depth ordering using 3rd PCA axis
    c0 = coords3 - np.mean(coords3, axis=0, keepdims=True)
    _, eigvecs = np.linalg.eigh(c0.T @ c0)
    z_axis = eigvecs[:, 0]
    depth = c0 @ z_axis

    for i, j in bonds:
        si, sj = int(species[i]), int(species[j])
        if color_by_charge and si != sj:
            bcol = "#475569"
            lw = 1.6
        elif color_by_charge and si == 0:
            bcol = C_VERM
            lw = 1.9
        elif color_by_charge and si == 1:
            bcol = C_BLUE
            lw = 1.4
        else:
            bcol = "#64748b"
            lw = 1.5
        ax.plot([proj[i, 0], proj[j, 0]], [proj[i, 1], proj[j, 1]], color=bcol, lw=lw, alpha=0.82, zorder=1)

    order = np.argsort(depth)
    for idx in order:
        sz = 125.0 * (float(radii[idx]) / 1.00) ** 2.2
        if color_by_charge and cmap is not None and norm is not None:
            fc = cmap(norm(float(charges[idx])))
            ec = "#0f172a" if int(species[idx]) == 0 else "#475569"
            lw_m = 1.25 if int(species[idx]) == 0 else 0.85
        else:
            fc = C_VERM if int(species[idx]) == 1 else C_BLUE
            ec = "#0f172a"
            lw_m = 0.9
        ax.scatter(
            [proj[idx, 0]],
            [proj[idx, 1]],
            s=sz,
            color=[fc],
            edgecolors=ec,
            linewidths=lw_m,
            zorder=2 + float(depth[idx]) * 0.01,
        )

    pad = 1.05
    span = max(float(np.max(np.abs(proj))) + pad, 2.2)
    ax.set_xlim(-span, span)
    ax.set_ylim(-span, span)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp_edge in ax.spines.values():
        sp_edge.set_color("#cbd5e1")
        sp_edge.set_linewidth(0.8)
    ax.set_facecolor("#f8fafc")
    ax.set_title(title, fontsize=7.6, fontweight="bold", color=C_DARK, pad=2.5)
    ax.text(
        0.5,
        0.04,
        badge,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.6,
        color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#cbd5e1", alpha=0.9, lw=0.6),
    )


def _render_figures(out_dir: Path) -> None:
    """Render fig18 and fig19 directly from the 4 saved CSVs in ``out_dir``."""
    df_sum = pd.read_csv(out_dir / "self_assembly_summary.csv")
    df_sa1 = pd.read_csv(out_dir / "exp_sa1_radiative_condensation.csv")
    df_sa2 = pd.read_csv(out_dir / "exp_sa2_pauli_phase_diagram.csv")
    df_34 = pd.read_csv(out_dir / "exp_sa3_sa4_8core_and_chemical_sorting.csv")

    def _sval(exp: str, met: str) -> float:
        sub = df_sum[(df_sum["experiment"] == exp) & (df_sum["metric"] == met)]
        return float(sub["value"].iloc[0])

    # ==================================================================
    # FIGURE 18 — Radiative Condensation vs Bounce & Pauli Phase Diagram
    # ==================================================================
    fig18 = plt.figure(figsize=(13.8, 10.4), facecolor="white")
    fig18.suptitle(
        r"Periodic AKN 3/2 Self-Assembly: Radiative Condensation vs. Virial Bounce & Pauli Phase Diagram ($q_{\mathrm{eff}}=3/\sqrt{N_f}$, $\gamma_{\mathrm{rad}}=0.9$, Zero Core Drag)",
        fontsize=12.0,
        fontweight="bold",
        color=C_DARK,
        y=0.976,
    )
    gs18 = fig18.add_gridspec(2, 2, left=0.06, right=0.96, top=0.915, bottom=0.06, wspace=0.26, hspace=0.31)

    # Panel (a): Exp SA1 live bond count, largest cluster, and kinetic temperature
    gs_a = gs18[0, 0].subgridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.08)
    ax_a1 = fig18.add_subplot(gs_a[0])
    ax_a2 = fig18.add_subplot(gs_a[1], sharex=ax_a1)
    for rid, lbl, col, ls, lw in [
        ("SA1A_K6_q0", r"SA1A Uncooled ($q=0$)", C_VERM, "--", 1.8),
        ("SA1B_K6_closed", r"SA1B Closed EM ($\gamma=0$)", C_AMBER, "-.", 1.7),
        ("SA1C_K6_cool", r"SA1C Cooled ($\gamma=0.9$)", C_GREEN, "-", 2.2),
    ]:
        sub = df_sa1[df_sa1["run_id"] == rid].sort_values("t")
        ax_a1.plot(sub["t"], sub["N_bonds"], color=col, ls=ls, lw=lw, label=lbl)
        ax_a2.plot(sub["t"], sub["T_kin"], color=col, ls=ls, lw=lw, label=lbl)
    sub_c = df_sa1[df_sa1["run_id"] == "SA1C_K6_cool"].sort_values("t")
    ax_a1.plot(sub_c["t"], sub_c["S_max"], color=C_BLUE, ls=":", lw=1.7, label=r"SA1C $S_{\max}$")
    ax_a1.set_ylabel(r"$N_{\mathrm{bonds}}$, $S_{\max}$", fontsize=9.2, color=C_DARK)
    ax_a1.tick_params(labelbottom=False, labelsize=8.3)
    ax_a1.grid(True, color=C_GRID, lw=0.7)
    ax_a1.set_ylim(-0.3, 10.2)
    ax_a1.legend(loc="upper left", fontsize=7.0, ncol=2, frameon=True, framealpha=0.93)
    ax_a1.set_title(r"(a) Exp SA1: $K=6, N_f=1$ Condensation vs. Virial Bounce", fontsize=10.2, fontweight="bold", color=C_DARK, pad=6)

    ax_a2.set_xlabel("Time $t$", fontsize=9.2, color=C_DARK)
    ax_a2.set_ylabel(r"Kinetic $T_{\mathrm{kin}}$", fontsize=9.2, color=C_DARK)
    ax_a2.tick_params(labelsize=8.3)
    ax_a2.grid(True, color=C_GRID, lw=0.7)
    ax_a2.set_ylim(0.0, max(float(df_sa1["T_kin"].max()) * 1.24, 0.08))
    ax_a2.text(
        0.98,
        0.93,
        f"Late $T_{{kin}}$: {_sval('SA1A', 'T_kin_late'):.3f} -> {_sval('SA1C', 'T_kin_late'):.3f}\n"
        f"Late $N_b$: {_sval('SA1A', 'N_bonds_late'):.2f} -> {_sval('SA1C', 'N_bonds_late'):.2f}",
        transform=ax_a2.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        bbox=BOX_KW,
    )

    # Panel (b): Exp SA1C exact open-system cooling energy ledger
    ax_b = fig18.add_subplot(gs18[0, 1])
    tc = sub_c["t"].to_numpy()
    ecl = sub_c["E_cluster"].to_numpy()
    ecl0 = float(ecl[0])
    eem = sub_c["E_em"].to_numpy()
    esink = sub_c["E_rad_sink"].to_numpy()
    dled = sub_c["dE_ledger"].to_numpy()
    ax_b.plot(tc, ecl - ecl0, color=C_VERM, lw=2.2, label=r"$\Delta E_{\mathrm{cluster}}$ (cores + KD)")
    ax_b.plot(tc, eem + esink, color=C_BLUE, lw=2.0, ls="--", label=r"$E_{\mathrm{EM}} + E_{\mathrm{rad,sink}}$")
    ax_b.plot(tc, esink, color=C_GREEN, lw=1.8, ls="-.", label=r"$E_{\mathrm{rad,sink}}$ (drained)")
    ax_b.plot(tc, eem, color=C_AMBER, lw=1.4, ls=":", label=r"$E_{\mathrm{EM}}$ (in flight)")
    ax_b.plot(tc, dled, color=C_DARK, lw=1.2, label=r"$\Delta E_{\mathrm{ledger}}$ (total)")
    ax_b.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    ax_b.set_xlabel("Time $t$", fontsize=9.2, color=C_DARK)
    ax_b.set_ylabel("Energy change", fontsize=9.2, color=C_DARK)
    ax_b.tick_params(labelsize=8.3)
    ax_b.grid(True, color=C_GRID, lw=0.7)
    ax_b.set_ylim(-0.36, 0.36)
    ax_b.legend(loc="lower left", fontsize=7.4, frameon=True, framealpha=0.93)
    ax_b.text(
        0.025,
        0.96,
        f"SA1C Invariants (max):\n"
        f"Gauss: {_sval('SA1C', 'max_gauss_err'):.1e}\n"
        f"$|d_2 B|$: {_sval('SA1C', 'max_div_B'):.1e}\n"
        f"Norm: {_sval('SA1C', 'max_orth_err'):.1e}\n"
        f"$|\\Delta E_{{led}}|$: {_sval('SA1C', 'max_dE_ledger'):.1e}",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        bbox=BOX_KW,
    )
    ax_b.set_title(r"(b) Exp SA1C: Exact 6-Core Cooling Energy Ledger", fontsize=10.2, fontweight="bold", color=C_DARK, pad=6)

    # Panel (c): Exp SA2 Pauli Phase Diagram (Static K=6 binding + Live late-stage bars)
    gs_c = gs18[1, 0].subgridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.40)
    ax_c1 = fig18.add_subplot(gs_c[0])
    ax_c2 = fig18.add_subplot(gs_c[1])

    st6 = df_sa2[(df_sa2["record_type"] == "static_morph") & (df_sa2["K"] == 6)]
    mon6 = st6[st6["morphology"] == "Monomers (inf)"].set_index("n_f")["E_tot"].to_dict()
    for m_name, col, mk, ls in [
        ("Octahedron (12b)", C_BLUE, "o", "-"),
        ("2x Triangles (6b)", C_GREEN, "s", "--"),
        ("3x Dimers (3b)", C_VERM, "^", "-."),
        ("6-Ring (6b)", C_PURPLE, "D", ":"),
        ("Gas (0b)", C_SLATE, "x", ":"),
    ]:
        sub_m = st6[st6["morphology"] == m_name].sort_values("n_f")
        de = [float(r["E_tot"] - mon6[int(r["n_f"])]) for _, r in sub_m.iterrows()]
        ax_c1.plot(sub_m["n_f"], de, color=col, marker=mk, ms=4.5, lw=1.6, ls=ls, label=m_name)
    ax_c1.axhline(0.0, color="#0f172a", lw=0.9, ls="--")
    ax_c1.set_xticks([1, 2, 3, 4, 5, 6])
    ax_c1.set_xlabel(r"Fermion filling $N_f$ ($K=6$ static AKN)", fontsize=8.5, color=C_DARK)
    ax_c1.set_ylabel(r"$E_{\mathrm{tot}} - N_f E_{\mathrm{mon}}$", fontsize=8.5, color=C_DARK)
    ax_c1.tick_params(labelsize=7.9)
    ax_c1.grid(True, color=C_GRID, lw=0.7)
    ax_c1.legend(loc="upper left", fontsize=6.4, ncol=2, frameon=True, framealpha=0.93)
    ax_c1.set_title(r"(c) Exp SA2: Pauli Phase Diagram (Static & Live Self-Assembly)", fontsize=10.2, fontweight="bold", color=C_DARK, pad=6)

    # Bottom bar chart: live late-stage N_bonds and S_max
    bar_labels = ["K4\nNf=1", "K4\nNf=2", "K4\nNf=4", "K6\nNf=1", "K6\nNf=2", "K6\nNf=3", "K6\nNf=6"]
    bar_exps = ["SA2A_Nf1", "SA2A_Nf2", "SA2A_Nf4", "SA1C", "SA2B_Nf2", "SA2B_Nf3", "SA2B_Nf6"]
    nb_vals = [_sval(e, "N_bonds_late") for e in bar_exps]
    sm_vals = [_sval(e, "S_max_late") for e in bar_exps]
    xb = np.arange(len(bar_labels))
    bw = 0.36
    ax_c2.bar(xb - bw / 2, nb_vals, width=bw, color=C_BLUE, alpha=0.92, label=r"Late $\langle N_{\mathrm{bonds}}\rangle$")
    ax_c2.bar(xb + bw / 2, sm_vals, width=bw, color=C_VERM, alpha=0.92, label=r"Late $\langle S_{\max}\rangle$")
    ax_c2.axvline(2.5, color="#94a3b8", lw=1.0, ls="--")
    ax_c2.set_xticks(xb)
    ax_c2.set_xticklabels(bar_labels, fontsize=7.6)
    ax_c2.set_ylabel("Count", fontsize=8.5, color=C_DARK)
    ax_c2.tick_params(labelsize=7.9)
    ax_c2.grid(True, axis="y", color=C_GRID, lw=0.7)
    ax_c2.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.93)
    ax_c2.text(
        0.99,
        0.94,
        "Droplet -> Molecules -> Gas",
        transform=ax_c2.transAxes,
        ha="right",
        va="top",
        fontsize=6.9,
        color=C_SLATE,
        bbox=BOX_KW,
    )

    # Panel (d): 2x3 gallery of final unwrapped snapshots (K=4 top, K=6 bottom)
    gs_d_outer = gs18[1, 1].subgridspec(2, 3, wspace=0.14, hspace=0.26)
    fc_sa2 = df_sa2[df_sa2["record_type"] == "final_core"]
    gallery_spec = [
        (0, 0, "SA2A_K4_Nf1", r"$K=4, N_f=1$ Droplet", "SA2A_Nf1"),
        (0, 1, "SA2A_K4_Nf2", r"$K=4, N_f=2$ Valence", "SA2A_Nf2"),
        (0, 2, "SA2A_K4_Nf4", r"$K=4, N_f=4$ Pauli Gas", "SA2A_Nf4"),
        (1, 0, "SA1C_K6_cool", r"$K=6, N_f=1$ Droplet", "SA1C"),
        (1, 1, "SA2B_K6_Nf3", r"$K=6, N_f=3$ Valence", "SA2B_Nf3"),
        (1, 2, "SA2B_K6_Nf6", r"$K=6, N_f=6$ Pauli Gas", "SA2B_Nf6"),
    ]
    # Add invisible frame title axis for Panel (d)
    ax_d_lbl = fig18.add_subplot(gs18[1, 1])
    ax_d_lbl.axis("off")
    ax_d_lbl.set_title(
        r"(d) Exp SA2 Final Unwrapped Snapshots (Same Gas Across $N_f$)",
        fontsize=10.2,
        fontweight="bold",
        color=C_DARK,
        pad=14,
    )
    for rr, cc, rid, ttl, sexp in gallery_spec:
        sub_f = fc_sa2[fc_sa2["run_id"] == rid].sort_values("core_idx")
        ax_m = fig18.add_subplot(gs_d_outer[rr, cc])
        coords3 = sub_f[["unw_x", "unw_y", "unw_z"]].to_numpy(dtype=np.float64)
        bonds = _decode_bonds_str(str(sub_f["bonds_str"].iloc[0]))
        rads = sub_f["r_core"].to_numpy(dtype=np.float64)
        sps = sub_f["species"].to_numpy(dtype=np.int64)
        qs = sub_f["Q_core"].to_numpy(dtype=np.float64)
        nb_end = len(bonds)
        sm_end = int(round(float(sub_f["S_max"].iloc[0])))
        _draw_cluster_subax(ax_m, coords3, bonds, rads, sps, qs, ttl, f"Nb={nb_end}, S={sm_end}")
        _ = sexp

    fig18.savefig(out_dir / "fig18_radiative_condensation_and_pauli_phases.png", dpi=220, facecolor="white")
    plt.close(fig18)

    # ==================================================================
    # FIGURE 19 — 8-Core Primordial Ensemble & Heteronuclear 4A+4B Sorting
    # ==================================================================
    fig19 = plt.figure(figsize=(13.8, 10.4), facecolor="white")
    fig19.suptitle(
        r"Periodic AKN 3/2: 8-Core Primordial Condensation, Capture-Flash Spectroscopy & Heteronuclear $4\mathrm{A}+4\mathrm{B}$ Chemical Sorting",
        fontsize=11.9,
        fontweight="bold",
        color=C_DARK,
        y=0.976,
    )
    gs19 = fig19.add_gridspec(2, 2, left=0.06, right=0.96, top=0.915, bottom=0.06, wspace=0.26, hspace=0.31)
    tr34 = df_34[df_34["record_type"] == "trace"]
    fc34 = df_34[df_34["record_type"] == "final_core"]

    # Panel (a): Exp SA3 8-core primordial condensation ensemble + motif emergence
    ax19a = fig19.add_subplot(gs19[0, 0])
    for rid, lbl, col, ls, lw in [
        ("SA3_Nf2_s31", r"$N_f=2$ seed 31 (cool)", C_BLUE, "-", 1.9),
        ("SA3_Nf2_s32", r"$N_f=2$ seed 32 (cool)", C_SKY, "-", 1.5),
        ("SA3_Nf2_s33", r"$N_f=2$ seed 33 (cool)", C_GREEN, "-", 1.5),
        ("SA3_Nf4_s31", r"$N_f=4$ seed 31 (cool)", C_PURPLE, "-.", 1.9),
        ("SA3_Nf2_q0", r"$N_f=2$ seed 31 ($q=0$)", C_VERM, "--", 1.7),
    ]:
        sub = tr34[tr34["run_id"] == rid].sort_values("t")
        ax19a.plot(sub["t"], sub["N_bonds"], color=col, ls=ls, lw=lw, label=lbl)
    s31 = tr34[tr34["run_id"] == "SA3_Nf2_s31"].sort_values("t")
    ax19a.fill_between(s31["t"], 0.0, s31["N_tri"], color=C_AMBER, alpha=0.22, label=r"$N_\triangle$ (seed 31)")
    ax19a.plot(s31["t"], s31["N_tet"], color=C_DARK, ls=":", lw=1.4, label=r"$N_{\mathrm{tet}}$ (seed 31)")
    ax19a.set_xlabel("Time $t$", fontsize=9.2, color=C_DARK)
    ax19a.set_ylabel(r"Bonds $N_{\mathrm{bonds}}$ / Motifs ($N_\triangle, N_{\mathrm{tet}}$)", fontsize=9.0, color=C_DARK)
    ax19a.tick_params(labelsize=8.3)
    ax19a.grid(True, color=C_GRID, lw=0.7)
    ax19a.legend(loc="upper left", fontsize=6.7, ncol=2, frameon=True, framealpha=0.93)
    ax19a.text(
        0.98,
        0.05,
        f"Cool Nf=2 mean (3 seeds):\n"
        f"Nb={_sval('SA3_Nf2_ens', 'N_bonds_late_mean'):.2f}, S={_sval('SA3_Nf2_ens', 'S_max_late_mean'):.2f}\n"
        f"N_tri={_sval('SA3_Nf2_ens', 'N_tri_late_mean'):.2f}, N_tet={_sval('SA3_Nf2_ens', 'N_tet_late_mean'):.2f}",
        transform=ax19a.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.9,
        bbox=BOX_KW,
    )
    ax19a.set_title(r"(a) Exp SA3: 8-Core Primordial Condensation & Motif Emergence", fontsize=10.0, fontweight="bold", color=C_DARK, pad=6)

    # Panel (b): Exp SA3 Capture-Flash Spectroscopy
    ax19b = fig19.add_subplot(gs19[0, 1])
    t_s = s31["t"].to_numpy()
    p_rad = s31["P_rad"].to_numpy()
    nb_s = s31["N_bonds"].to_numpy()
    dp_s = s31["d_pair_mean"].to_numpy()
    dt_s = float(t_s[1] - t_s[0])
    comp = -np.gradient(dp_s, dt_s)
    # Light 3-point box smooth only for visual legibility of -d(d_pair)/dt
    comp_sm = np.convolve(comp, np.ones(3) / 3.0, mode="same")

    ax19b.fill_between(t_s, 0.0, p_rad, color=C_VERM, alpha=0.22)
    l1 = ax19b.plot(t_s, p_rad, color=C_VERM, lw=1.8, label=r"$P_{\mathrm{rad}}(t) = \gamma_{\mathrm{rad}} B^T M_2 B$")
    ax19b.set_xlabel("Time $t$", fontsize=9.2, color=C_DARK)
    ax19b.set_ylabel(r"Radiated power $P_{\mathrm{rad}}(t)$", fontsize=9.2, color=C_VERM)
    ax19b.tick_params(axis="y", labelcolor=C_VERM, labelsize=8.3)
    ax19b.tick_params(axis="x", labelsize=8.3)
    ax19b.grid(True, color=C_GRID, lw=0.7)

    ax19b_r = ax19b.twinx()
    l2 = ax19b_r.step(t_s, nb_s, where="post", color=C_BLUE, lw=1.5, alpha=0.88, label=r"Bond count $N_{\mathrm{bonds}}(t)$")
    comp_scaled = np.maximum(comp_sm, 0.0) * (max(float(np.max(nb_s)), 1.0) / max(float(np.max(comp_sm)), 1e-6)) * 0.45
    l3 = ax19b_r.plot(t_s, comp_scaled, color=C_GREEN, lw=1.2, ls="--", alpha=0.85, label=r"$[-\dot{\bar{d}}_{\mathrm{pair}}]_+$ (scaled)")
    ax19b.set_ylim(0.0, 0.0142)
    ax19b_r.set_ylabel(r"$N_{\mathrm{bonds}}$ / Compression", fontsize=9.0, color=C_BLUE)
    ax19b_r.set_ylim(0.0, 13.8)
    ax19b_r.tick_params(axis="y", labelcolor=C_BLUE, labelsize=8.3)
    h1, lb1 = ax19b.get_legend_handles_labels()
    h2, lb2 = ax19b_r.get_legend_handles_labels()
    ax19b.legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=6.9, frameon=True, framealpha=0.93)
    ax19b.text(
        0.64,
        0.97,
        f"SA3 s31 Flash Metrics:\n"
        f"Burst max/mean: {_sval('SA3_flash_s31', 'burst_ratio'):.2f}x\n"
        f"$r_{{\\mathrm{{comp,peak}}}}$: {_sval('SA3_flash_s31', 'r_comp_peak_lag'):.2f} (lag {_sval('SA3_flash_s31', 'lag_comp_peak_t'):.2f})\n"
        f"$E_{{\\mathrm{{sink}}}}$: {_sval('SA3_Nf2_s31', 'E_rad_sink_end'):.3f}",
        transform=ax19b.transAxes,
        ha="center",
        va="top",
        fontsize=6.8,
        bbox=BOX_KW,
    )
    ax19b.set_title(r"(b) Exp SA3: Capture-Flash Spectroscopy ($N_f=2$, seed 31)", fontsize=10.0, fontweight="bold", color=C_DARK, pad=6)

    # Panel (c): Exp SA4 Heteronuclear 4A + 4B chemical sorting & Mulliken charges
    gs_c19 = gs19[1, 0].subgridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.14)
    ax19c1 = fig19.add_subplot(gs_c19[0])
    ax19c2 = fig19.add_subplot(gs_c19[1], sharex=ax19c1)
    s41 = tr34[tr34["run_id"] == "SA4_4A4B_s41"].sort_values("t")
    s42 = tr34[tr34["run_id"] == "SA4_4A4B_s42"].sort_values("t")

    ax19c1.plot(s41["t"], s41["N_AA"], color=C_VERM, lw=1.9, label=r"$N_{AA}$ (s41)")
    ax19c1.plot(s41["t"], s41["N_AB"], color=C_PURPLE, lw=1.9, label=r"$N_{AB}$ (s41)")
    ax19c1.plot(s41["t"], s41["N_BB"], color=C_BLUE, lw=1.9, label=r"$N_{BB}$ (s41)")
    ax19c1.plot(s42["t"], s42["N_AA"], color=C_VERM, lw=1.1, ls="--", alpha=0.6)
    ax19c1.plot(s42["t"], s42["N_AB"], color=C_PURPLE, lw=1.1, ls="--", alpha=0.6)
    ax19c1.plot(s42["t"], s42["N_BB"], color=C_BLUE, lw=1.1, ls="--", alpha=0.6)
    ax19c1.set_ylabel("Pair bonds", fontsize=8.8, color=C_DARK)
    ax19c1.tick_params(labelbottom=False, labelsize=8.1)
    ax19c1.grid(True, color=C_GRID, lw=0.7)
    ax19c1.legend(loc="upper left", fontsize=6.9, ncol=3, frameon=True, framealpha=0.93)
    ax19c1.set_title(r"(c) Exp SA4: $4\mathrm{A}+4\mathrm{B}$ Chemical Sorting & Mulliken Charge ($N_f=4$)", fontsize=10.0, fontweight="bold", color=C_DARK, pad=6)

    ax19c2.plot(s41["t"], s41["Q_A"], color=C_VERM, lw=2.0, label=r"$Q_A$ (4 large, s41)")
    ax19c2.plot(s41["t"], s41["Q_B"], color=C_BLUE, lw=2.0, label=r"$Q_B$ (4 small, s41)")
    ax19c2.plot(s42["t"], s42["Q_A"], color=C_VERM, lw=1.2, ls="--", alpha=0.65, label="s42 (dashed)")
    ax19c2.plot(s42["t"], s42["Q_B"], color=C_BLUE, lw=1.2, ls="--", alpha=0.65)
    ax19c2.set_xlabel("Time $t$", fontsize=9.2, color=C_DARK)
    ax19c2.set_ylabel(r"Mulliken $Q$", fontsize=8.8, color=C_DARK)
    ax19c2.set_ylim(0.0, 4.75)
    ax19c2.tick_params(labelsize=8.1)
    ax19c2.grid(True, color=C_GRID, lw=0.7)
    ax19c2_r = ax19c2.twinx()
    ax19c2_r.plot(s41["t"], s41["alpha_WC"], color=C_GREEN, lw=1.4, ls="-.", label=r"$\alpha_{\mathrm{WC}}$ (s41)")
    ax19c2_r.axhline(0.0, color="#94a3b8", lw=0.7, ls=":")
    ax19c2_r.set_ylabel(r"$\alpha_{\mathrm{WC}}$", fontsize=8.5, color=C_GREEN)
    ax19c2_r.tick_params(axis="y", labelcolor=C_GREEN, labelsize=7.9)
    ax19c2_r.set_ylim(-1.15, 1.45)
    h1c, l1c = ax19c2.get_legend_handles_labels()
    h2c, l2c = ax19c2_r.get_legend_handles_labels()
    ax19c2.legend(h1c + h2c, l1c + l2c, loc="upper right", ncol=2, fontsize=6.4, frameon=True, framealpha=0.93)

    # Panel (d): 1x2 final unwrapped cluster snapshots (SA3 N_f=2 vs SA4 4A+4B charge-colored)
    gs_d19 = gs19[1, 1].subgridspec(1, 2, wspace=0.14)
    ax_d19_lbl = fig19.add_subplot(gs19[1, 1])
    ax_d19_lbl.axis("off")
    ax_d19_lbl.set_title(
        r"(d) Final Unwrapped 8-Core Primordial & Chemically Sorted Clusters",
        fontsize=10.0,
        fontweight="bold",
        color=C_DARK,
        pad=14,
    )
    f_sa3 = fc34[fc34["run_id"] == "SA3_Nf2_s31"].sort_values("core_idx")
    f_sa4 = fc34[fc34["run_id"] == "SA4_4A4B_s41"].sort_values("core_idx")
    cmap_q = plt.get_cmap("viridis")
    q_vmax = max(float(f_sa4["Q_core"].max()), float(f_sa3["Q_core"].max()), 0.9)
    norm_q = Normalize(vmin=0.0, vmax=q_vmax)

    ax_m3 = fig19.add_subplot(gs_d19[0, 0])
    b3 = _decode_bonds_str(str(f_sa3["bonds_str"].iloc[0]))
    _draw_cluster_subax(
        ax_m3,
        f_sa3[["unw_x", "unw_y", "unw_z"]].to_numpy(dtype=np.float64),
        b3,
        f_sa3["r_core"].to_numpy(dtype=np.float64),
        f_sa3["species"].to_numpy(dtype=np.int64),
        f_sa3["Q_core"].to_numpy(dtype=np.float64),
        r"SA3: $K=8, N_f=2$ (s31)",
        f"Nb={len(b3)}, S={int(round(float(f_sa3['S_max'].iloc[0])))}",
        color_by_charge=True,
        cmap=cmap_q,
        norm=norm_q,
    )

    ax_m4 = fig19.add_subplot(gs_d19[0, 1])
    b4 = _decode_bonds_str(str(f_sa4["bonds_str"].iloc[0]))
    _draw_cluster_subax(
        ax_m4,
        f_sa4[["unw_x", "unw_y", "unw_z"]].to_numpy(dtype=np.float64),
        b4,
        f_sa4["r_core"].to_numpy(dtype=np.float64),
        f_sa4["species"].to_numpy(dtype=np.int64),
        f_sa4["Q_core"].to_numpy(dtype=np.float64),
        r"SA4: $4\mathrm{A}+4\mathrm{B}, N_f=4$ (s41)",
        f"QA={f_sa4[f_sa4['species']==0]['Q_core'].sum():.2f}, QB={f_sa4[f_sa4['species']==1]['Q_core'].sum():.2f}",
        color_by_charge=True,
        cmap=cmap_q,
        norm=norm_q,
    )

    sm_cb = plt.cm.ScalarMappable(cmap=cmap_q, norm=norm_q)
    sm_cb.set_array([])
    cb_ax = fig19.add_axes([0.625, 0.048, 0.25, 0.014])
    cb = fig19.colorbar(sm_cb, cax=cb_ax, orientation="horizontal")
    cb.set_label(r"Voronoi Mulliken fermion population $Q_k$ per core", fontsize=7.6, color=C_DARK)
    cb.ax.tick_params(labelsize=7.1)

    fig19.savefig(out_dir / "fig19_8core_primordial_and_chemical_sorting.png", dpi=220, facecolor="white")
    plt.close(fig19)


def main() -> None:
    if "--replot-only" in sys.argv:
        _render_figures(_OUT)
        print(f"[REPLOT] Regenerated fig18 & fig19 in {_OUT}", flush=True)
        return

    t_start = time.perf_counter()
    n_checked = _audit_zero_fft([_REPO_ROOT / "engines" / "self_assembly_engine.py", Path(__file__).resolve()])
    print(f"[AST] Zero-FFT audit PASS across {n_checked} files.", flush=True)

    eng = PeriodicAKNSelfAssemblyEngine(n_poles=14)
    print(
        f"[INIT] PeriodicAKNSelfAssemblyEngine built (L_box={eng.L_box:.6f}, "
        f"N=({eng.N0},{eng.N1},{eng.N2},{eng.N3}), pole_rel_err={eng.pole_rel_err:.2e})",
        flush=True,
    )

    # Mandatory startup audits (K=6, N_f=3 + q=0 recovery)
    aud = eng.run_startup_audits()
    print(
        "[AUDIT PASS] "
        f"gcov={aud['gauge_cov_err']:.2e} inst_cont={aud['cont_inst_err']:.2e} "
        f"cn_cont={aud['cont_cn_err']:.2e} hf_A_fd={aud['hf_A_fd_err']:.2e} | "
        f"20st: gauss={aud['live20_gauss_err']:.2e} divB={aud['live20_div_B']:.2e} "
        f"orth={aud['live20_orth_err']:.2e} dE={aud['live20_dE_ledger']:.2e} | "
        f"q0_rec={aud['q0_recovery_err']:.2e} q0_K6_dE={aud['q0_K6_Nf3_dE_ledger']:.2e}",
        flush=True,
    )

    # SA2-Static exact AKN Full-KD morphology benchmark
    static_rows = eng.run_sa2_static_morphologies()
    st_df = pd.DataFrame(static_rows)
    for kv in (4, 6):
        sk = st_df[st_df["K"] == kv]
        s1 = sk[sk["n_f"] == 1].sort_values("E_tot")
        s_full = sk[sk["n_f"] == kv].sort_values("E_tot")
        print(
            f"[SA2-Static K={kv}] Nf=1 lowest={s1.iloc[0]['morphology']} ({s1.iloc[0]['E_tot']:.4f}) | "
            f"Nf={kv} lowest={s_full.iloc[0]['morphology']} ({s_full.iloc[0]['E_tot']:.4f})",
            flush=True,
        )
    # Verify exact qualitative static predictions
    k4_nf1 = st_df[(st_df["K"] == 4) & (st_df["n_f"] == 1)].set_index("morphology")["E_tot"]
    k4_nf4 = st_df[(st_df["K"] == 4) & (st_df["n_f"] == 4)].set_index("morphology")["E_tot"]
    assert float(k4_nf1["Tetrahedron (6b)"]) < float(k4_nf1["Square (4b)"]) < float(k4_nf1["2x Dimers (2b)"]) < float(k4_nf1["Gas (0b)"])
    assert float(k4_nf4["Monomers (inf)"]) < float(k4_nf4["2x Dimers (2b)"])
    assert float(k4_nf4["Monomers (inf)"]) < float(k4_nf4["Square (4b)"])

    k6_nf1 = st_df[(st_df["K"] == 6) & (st_df["n_f"] == 1)].set_index("morphology")["E_tot"]
    k6_nf2 = st_df[(st_df["K"] == 6) & (st_df["n_f"] == 2)].set_index("morphology")["E_tot"]
    k6_nf3 = st_df[(st_df["K"] == 6) & (st_df["n_f"] == 3)].set_index("morphology")["E_tot"]
    k6_nf6 = st_df[(st_df["K"] == 6) & (st_df["n_f"] == 6)].set_index("morphology")["E_tot"]
    assert float(k6_nf1["Octahedron (12b)"]) < float(k6_nf1["2x Triangles (6b)"]) < float(k6_nf1["6-Ring (6b)"]) < float(k6_nf1["3x Dimers (3b)"]) < float(k6_nf1["Gas (0b)"])
    assert float(k6_nf2["2x Triangles (6b)"]) < float(k6_nf2["Octahedron (12b)"])
    for bound_name in ("6-Ring (6b)", "3x Dimers (3b)", "2x Triangles (6b)"):
        assert float(k6_nf6["Monomers (inf)"]) < float(k6_nf6[bound_name])

    # Unified 16-job queue ordered heaviest-first for optimal worker load balancing.
    # Hold collective radiative coupling N_f * q_eff^2 = q0_rad^2 = 9.0 constant across N_f
    # to avoid supercritical few-particle Dirac-sea cascades at N_f >= 3.
    q0_rad = 3.0

    def _q_eff(n_f: int) -> float:
        return q0_rad / math.sqrt(float(n_f))

    sp_4a4b = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    r_4a4b = np.array([1.12, 1.12, 1.12, 1.12, 0.88, 0.88, 0.88, 0.88], dtype=np.float64)
    jobs: list[dict[str, Any]] = [
        {"group": "SA2B", "run_id": "SA2B_K6_Nf6", "K": 6, "radii": [1.00] * 6, "n_f": 6, "q_rad": _q_eff(6), "gamma_rad": 0.9, "seed": 11, "d_min_init": 2.85, "T_kin_target": 0.045, "T_end": 60.0, "t_late": 35.0},
        {"group": "SA4", "run_id": "SA4_4A4B_s41", "K": 8, "radii": r_4a4b, "species": sp_4a4b, "n_f": 4, "q_rad": _q_eff(4), "gamma_rad": 0.9, "seed": 41, "d_min_init": 2.65, "T_kin_target": 0.060, "T_end": 66.0, "t_late": 40.0},
        {"group": "SA4", "run_id": "SA4_4A4B_s42", "K": 8, "radii": r_4a4b, "species": sp_4a4b, "n_f": 4, "q_rad": _q_eff(4), "gamma_rad": 0.9, "seed": 42, "d_min_init": 2.65, "T_kin_target": 0.060, "T_end": 66.0, "t_late": 40.0},
        {"group": "SA3", "run_id": "SA3_Nf4_s31", "K": 8, "radii": [0.95] * 8, "n_f": 4, "q_rad": _q_eff(4), "gamma_rad": 0.9, "seed": 31, "d_min_init": 2.65, "T_kin_target": 0.060, "T_end": 66.0, "t_late": 40.0},
        {"group": "SA2A", "run_id": "SA2A_K4_Nf4", "K": 4, "radii": [1.05] * 4, "n_f": 4, "q_rad": _q_eff(4), "gamma_rad": 0.9, "seed": 21, "d_min_init": 3.00, "T_kin_target": 0.035, "T_end": 60.0, "t_late": 35.0},
        {"group": "SA2B", "run_id": "SA2B_K6_Nf3", "K": 6, "radii": [1.00] * 6, "n_f": 3, "q_rad": _q_eff(3), "gamma_rad": 0.9, "seed": 11, "d_min_init": 2.85, "T_kin_target": 0.045, "T_end": 60.0, "t_late": 35.0},
        {"group": "SA3", "run_id": "SA3_Nf2_s31", "K": 8, "radii": [0.95] * 8, "n_f": 2, "q_rad": _q_eff(2), "gamma_rad": 0.9, "seed": 31, "d_min_init": 2.65, "T_kin_target": 0.060, "T_end": 66.0, "t_late": 40.0},
        {"group": "SA3", "run_id": "SA3_Nf2_s32", "K": 8, "radii": [0.95] * 8, "n_f": 2, "q_rad": _q_eff(2), "gamma_rad": 0.9, "seed": 32, "d_min_init": 2.65, "T_kin_target": 0.060, "T_end": 66.0, "t_late": 40.0},
        {"group": "SA3", "run_id": "SA3_Nf2_s33", "K": 8, "radii": [0.95] * 8, "n_f": 2, "q_rad": _q_eff(2), "gamma_rad": 0.9, "seed": 33, "d_min_init": 2.65, "T_kin_target": 0.060, "T_end": 66.0, "t_late": 40.0},
        {"group": "SA2B", "run_id": "SA2B_K6_Nf2", "K": 6, "radii": [1.00] * 6, "n_f": 2, "q_rad": _q_eff(2), "gamma_rad": 0.9, "seed": 11, "d_min_init": 2.85, "T_kin_target": 0.045, "T_end": 60.0, "t_late": 35.0},
        {"group": "SA2A", "run_id": "SA2A_K4_Nf2", "K": 4, "radii": [1.05] * 4, "n_f": 2, "q_rad": _q_eff(2), "gamma_rad": 0.9, "seed": 21, "d_min_init": 3.00, "T_kin_target": 0.035, "T_end": 60.0, "t_late": 35.0},
        {"group": "SA3", "run_id": "SA3_Nf2_q0", "K": 8, "radii": [0.95] * 8, "n_f": 2, "q_rad": 0.0, "gamma_rad": 0.0, "seed": 31, "d_min_init": 2.65, "T_kin_target": 0.060, "T_end": 66.0, "t_late": 40.0},
        {"group": "SA1", "run_id": "SA1C_K6_cool", "K": 6, "radii": [1.00] * 6, "n_f": 1, "q_rad": _q_eff(1), "gamma_rad": 0.9, "seed": 11, "d_min_init": 2.85, "T_kin_target": 0.045, "T_end": 60.0, "t_late": 35.0},
        {"group": "SA1", "run_id": "SA1B_K6_closed", "K": 6, "radii": [1.00] * 6, "n_f": 1, "q_rad": _q_eff(1), "gamma_rad": 0.0, "seed": 11, "d_min_init": 2.85, "T_kin_target": 0.045, "T_end": 60.0, "t_late": 35.0},
        {"group": "SA2A", "run_id": "SA2A_K4_Nf1", "K": 4, "radii": [1.05] * 4, "n_f": 1, "q_rad": _q_eff(1), "gamma_rad": 0.9, "seed": 21, "d_min_init": 3.00, "T_kin_target": 0.035, "T_end": 60.0, "t_late": 35.0},
        {"group": "SA1", "run_id": "SA1A_K6_q0", "K": 6, "radii": [1.00] * 6, "n_f": 1, "q_rad": 0.0, "gamma_rad": 0.0, "seed": 11, "d_min_init": 2.85, "T_kin_target": 0.045, "T_end": 60.0, "t_late": 35.0},
    ]

    ckpt_dir = _OUT / "_sa_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    pending_jobs: list[dict[str, Any]] = []
    for j in jobs:
        cp = ckpt_dir / f"{j['run_id']}.pkl"
        if cp.exists():
            with cp.open("rb") as fh:
                results[j["run_id"]] = pickle.load(fh)
        else:
            pending_jobs.append(j)
    if results:
        print(f"[CKPT] Resumed {len(results)}/{len(jobs)} completed trajectories from {ckpt_dir}", flush=True)

    n_workers = min(8, max(2, (os.cpu_count() or 6) - 2))
    print(f"[POOL] Launching {len(pending_jobs)} live trajectories on {n_workers} workers (q_eff=3/sqrt(N_f), gmres_rtol=1e-14)...", flush=True)
    done_cnt = len(results)
    if pending_jobs:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init_sa, initargs=(14,)) as pool:
            futs = {pool.submit(_worker_run_sa, j): j["run_id"] for j in pending_jobs}
            for fut in as_completed(futs):
                rid = futs[fut]
                res = fut.result()
                results[rid] = res
                with (ckpt_dir / f"{rid}.pkl").open("wb") as fh:
                    pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
                done_cnt += 1
                ls = res["late_stats"]
                print(
                    f"  [{done_cnt:2d}/{len(jobs)}] {rid:15s} ({res['runtime_s']:5.1f}s): "
                    f"Nb0={int(res['rows'][0]['N_bonds'])} Nb={ls['N_bonds_late']:.2f} "
                    f"S={ls['S_max_late']:.2f} tri={ls['N_tri_late']:.2f} tet={ls['N_tet_late']:.2f} "
                    f"Tk={ls['T_kin_late']:.4f} Esink={ls['E_rad_sink_end']:.3f} "
                    f"QA={ls['Q_A_late']:.2f} QB={ls['Q_B_late']:.2f} "
                    f"g={res['max_gauss_err']:.1e} dB={res['max_div_B']:.1e} "
                    f"or={res['max_orth_err']:.1e} dE={res['max_dE_ledger']:.1e}",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # Universal conservation assertions (STRICT, before CSV export)
    # ------------------------------------------------------------------
    for rid, res in results.items():
        assert res["rows"][0]["N_bonds"] == 0.0, f"{rid}: initial N_bonds != 0"
        assert res["max_gauss_err"] < 1e-13, f"{rid}: Gauss={res['max_gauss_err']:.3e}"
        assert res["max_div_B"] < 1e-16, f"{rid}: divB={res['max_div_B']:.3e}"
        assert res["max_orth_err"] < 1e-12, f"{rid}: orth={res['max_orth_err']:.3e}"
        assert res["max_dE_ledger"] < 1e-3, f"{rid}: dE_ledger={res['max_dE_ledger']:.3e}"

    sa1a = results["SA1A_K6_q0"]["late_stats"]
    sa1b = results["SA1B_K6_closed"]["late_stats"]
    sa1c = results["SA1C_K6_cool"]["late_stats"]
    k4_1 = results["SA2A_K4_Nf1"]["late_stats"]
    k4_2 = results["SA2A_K4_Nf2"]["late_stats"]
    k4_4 = results["SA2A_K4_Nf4"]["late_stats"]
    k6_1 = sa1c
    k6_2 = results["SA2B_K6_Nf2"]["late_stats"]
    k6_3 = results["SA2B_K6_Nf3"]["late_stats"]
    k6_6 = results["SA2B_K6_Nf6"]["late_stats"]
    sa3_cool_ids = ["SA3_Nf2_s31", "SA3_Nf2_s32", "SA3_Nf2_s33"]
    sa3_mean_esink = float(np.mean([results[r]["late_stats"]["E_rad_sink_end"] for r in sa3_cool_ids]))
    sa3_mean_nb = float(np.mean([results[r]["late_stats"]["N_bonds_late"] for r in sa3_cool_ids]))
    sa3_mean_sm = float(np.mean([results[r]["late_stats"]["S_max_late"] for r in sa3_cool_ids]))
    sa3_mean_tri = float(np.mean([results[r]["late_stats"]["N_tri_late"] for r in sa3_cool_ids]))
    sa3_mean_tet = float(np.mean([results[r]["late_stats"]["N_tet_late"] for r in sa3_cool_ids]))
    flashes = {r: compute_capture_flash_metrics(results[r]["rows"]) for r in sa3_cool_ids}

    # ------------------------------------------------------------------
    # Export 4 strictly rectangular, zero-NaN CSVs
    # ------------------------------------------------------------------
    # 1. exp_sa1_radiative_condensation.csv
    sa1_headers = [
        "run_id", "q_rad", "gamma_rad", "t", "T_kin", "V_core", "E_kd", "E_cluster",
        "E_elec", "E_mag", "E_em", "E_rad_sink", "P_rad", "E_ledger", "dE_ledger",
        "N_bonds", "z_mean", "N_clust", "S_max", "N_tri", "N_tet", "d_pair_mean", "R_g",
        "gauss_err", "div_B_max", "orth_err",
    ]
    sa1_rows: list[list[Any]] = []
    for rid in ("SA1A_K6_q0", "SA1B_K6_closed", "SA1C_K6_cool"):
        res = results[rid]
        for rw in res["rows"]:
            sa1_rows.append([
                rid, res["q_rad"], res["gamma_rad"], rw["t"], rw["T_kin"], rw["V_core"], rw["E_kd"],
                rw["E_cluster"], rw["E_elec"], rw["E_mag"], rw["E_em"], rw["E_rad_sink"], rw["P_rad"],
                rw["E_ledger"], rw["dE_ledger"], rw["N_bonds"], rw["z_mean"], rw["N_clust"], rw["S_max"],
                rw["N_tri"], rw["N_tet"], rw["d_pair_mean"], rw["R_g"],
                rw["gauss_err"], rw["div_B_max"], rw["orth_err"],
            ])
    _write_clean_csv(_OUT / "exp_sa1_radiative_condensation.csv", sa1_headers, sa1_rows)

    # 2. exp_sa2_pauli_phase_diagram.csv (static_morph + trace + final_core)
    sa2_headers = [
        "record_type", "run_id", "K", "r_core", "n_f", "morphology", "target_bonds",
        "E_kd", "V_steric", "E_tot", "t", "T_kin", "E_em", "E_rad_sink", "dE_ledger",
        "N_bonds", "z_mean", "N_clust", "S_max", "n_monomers", "n_dimers", "n_trimers",
        "n_tetramers", "n_droplets", "N_tri", "N_tet", "d_pair_mean", "R_g",
        "gauss_err", "div_B_max", "orth_err",
        "core_idx", "species", "unw_x", "unw_y", "unw_z", "Q_core", "bonds_str",
    ]
    sa2_rows: list[list[Any]] = []
    for sr in static_rows:
        sa2_rows.append([
            "static_morph", "SA2_STATIC", sr["K"], sr["r_core"], sr["n_f"], sr["morphology"], sr["target_bonds"],
            sr["E_kd"], sr["V_steric"], sr["E_tot"], 0.0, 0.0, 0.0, 0.0, 0.0,
            sr["target_bonds"], (2.0 * sr["target_bonds"]) / sr["K"], 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            -1, 0, 0.0, 0.0, 0.0, 0.0, "none",
        ])
    sa2_live_ids = ["SA2A_K4_Nf1", "SA2A_K4_Nf2", "SA2A_K4_Nf4", "SA1C_K6_cool", "SA2B_K6_Nf2", "SA2B_K6_Nf3", "SA2B_K6_Nf6"]
    for rid in sa2_live_ids:
        res = results[rid]
        r0 = float(res["final_radii"][0])
        for rw in res["rows"]:
            sa2_rows.append([
                "trace", rid, res["K"], r0, res["n_f"], "live", 0,
                rw["E_kd"], rw["V_core"], rw["E_ledger"], rw["t"], rw["T_kin"], rw["E_em"], rw["E_rad_sink"], rw["dE_ledger"],
                rw["N_bonds"], rw["z_mean"], rw["N_clust"], rw["S_max"], rw["n_monomers"], rw["n_dimers"], rw["n_trimers"],
                rw["n_tetramers"], rw["n_droplets"], rw["N_tri"], rw["N_tet"], rw["d_pair_mean"], rw["R_g"],
                rw["gauss_err"], rw["div_B_max"], rw["orth_err"],
                -1, 0, 0.0, 0.0, 0.0, 0.0, "none",
            ])
        bstr = _encode_bonds_str(res["final_bonds"])
        rw_end = res["rows"][-1]
        for ci in range(res["K"]):
            sa2_rows.append([
                "final_core", rid, res["K"], float(res["final_radii"][ci]), res["n_f"], "final", len(res["final_bonds"]),
                rw_end["E_kd"], rw_end["V_core"], rw_end["E_ledger"], rw_end["t"], rw_end["T_kin"], rw_end["E_em"], rw_end["E_rad_sink"], rw_end["dE_ledger"],
                rw_end["N_bonds"], rw_end["z_mean"], rw_end["N_clust"], rw_end["S_max"], rw_end["n_monomers"], rw_end["n_dimers"], rw_end["n_trimers"],
                rw_end["n_tetramers"], rw_end["n_droplets"], rw_end["N_tri"], rw_end["N_tet"], rw_end["d_pair_mean"], rw_end["R_g"],
                rw_end["gauss_err"], rw_end["div_B_max"], rw_end["orth_err"],
                ci, int(res["final_species"][ci]), float(res["final_coords_unw"][ci, 0]),
                float(res["final_coords_unw"][ci, 1]), float(res["final_coords_unw"][ci, 2]),
                float(res["final_Q"][ci]), bstr,
            ])
    _write_clean_csv(_OUT / "exp_sa2_pauli_phase_diagram.csv", sa2_headers, sa2_rows)

    # 3. exp_sa3_sa4_8core_and_chemical_sorting.csv (trace + final_core)
    s34_headers = [
        "record_type", "group", "run_id", "seed", "K", "n_f", "q_rad", "gamma_rad", "t",
        "T_kin", "E_kd", "E_cluster", "E_em", "E_rad_sink", "P_rad", "dE_ledger",
        "N_bonds", "z_mean", "N_clust", "S_max", "n_monomers", "n_dimers", "n_trimers",
        "n_tetramers", "n_droplets", "N_tri", "N_tet", "d_pair_mean", "R_g",
        "N_AA", "N_AB", "N_BB", "alpha_WC", "d_AA_nn", "d_AB_nn", "d_BB_nn",
        "Q_A", "Q_B", "gauss_err", "div_B_max", "orth_err",
        "core_idx", "species", "r_core", "unw_x", "unw_y", "unw_z", "Q_core", "bonds_str",
    ]
    s34_rows: list[list[Any]] = []
    s34_ids = ["SA3_Nf2_s31", "SA3_Nf2_s32", "SA3_Nf2_s33", "SA3_Nf4_s31", "SA3_Nf2_q0", "SA4_4A4B_s41", "SA4_4A4B_s42"]
    for rid in s34_ids:
        res = results[rid]
        for rw in res["rows"]:
            s34_rows.append([
                "trace", res["group"], rid, res["seed"], res["K"], res["n_f"], res["q_rad"], res["gamma_rad"], rw["t"],
                rw["T_kin"], rw["E_kd"], rw["E_cluster"], rw["E_em"], rw["E_rad_sink"], rw["P_rad"], rw["dE_ledger"],
                rw["N_bonds"], rw["z_mean"], rw["N_clust"], rw["S_max"], rw["n_monomers"], rw["n_dimers"], rw["n_trimers"],
                rw["n_tetramers"], rw["n_droplets"], rw["N_tri"], rw["N_tet"], rw["d_pair_mean"], rw["R_g"],
                rw["N_AA"], rw["N_AB"], rw["N_BB"], rw["alpha_WC"], rw["d_AA_nn"], rw["d_AB_nn"], rw["d_BB_nn"],
                rw["Q_A"], rw["Q_B"], rw["gauss_err"], rw["div_B_max"], rw["orth_err"],
                -1, 0, 0.0, 0.0, 0.0, 0.0, 0.0, "none",
            ])
        bstr = _encode_bonds_str(res["final_bonds"])
        rw_end = res["rows"][-1]
        for ci in range(res["K"]):
            s34_rows.append([
                "final_core", res["group"], rid, res["seed"], res["K"], res["n_f"], res["q_rad"], res["gamma_rad"], rw_end["t"],
                rw_end["T_kin"], rw_end["E_kd"], rw_end["E_cluster"], rw_end["E_em"], rw_end["E_rad_sink"], rw_end["P_rad"], rw_end["dE_ledger"],
                rw_end["N_bonds"], rw_end["z_mean"], rw_end["N_clust"], rw_end["S_max"], rw_end["n_monomers"], rw_end["n_dimers"], rw_end["n_trimers"],
                rw_end["n_tetramers"], rw_end["n_droplets"], rw_end["N_tri"], rw_end["N_tet"], rw_end["d_pair_mean"], rw_end["R_g"],
                rw_end["N_AA"], rw_end["N_AB"], rw_end["N_BB"], rw_end["alpha_WC"], rw_end["d_AA_nn"], rw_end["d_AB_nn"], rw_end["d_BB_nn"],
                rw_end["Q_A"], rw_end["Q_B"], rw_end["gauss_err"], rw_end["div_B_max"], rw_end["orth_err"],
                ci, int(res["final_species"][ci]), float(res["final_radii"][ci]),
                float(res["final_coords_unw"][ci, 0]), float(res["final_coords_unw"][ci, 1]),
                float(res["final_coords_unw"][ci, 2]), float(res["final_Q"][ci]), bstr,
            ])
    _write_clean_csv(_OUT / "exp_sa3_sa4_8core_and_chemical_sorting.csv", s34_headers, s34_rows)

    # 4. self_assembly_summary.csv
    sum_rows: list[list[Any]] = []

    def _add_sum(exp: str, met: str, val: float, unit: str, status: str, note: str) -> None:
        sum_rows.append([exp, met, float(val), unit, status, note])

    for k, v in aud.items():
        _add_sum("startup", k, v, "abs/rel", "PASS", "K=6,Nf=3 multi-fermion startup audit")

    # SA1
    for tag, rid in [("SA1A", "SA1A_K6_q0"), ("SA1B", "SA1B_K6_closed"), ("SA1C", "SA1C_K6_cool")]:
        res = results[rid]
        ls = res["late_stats"]
        for m in ("N_bonds_late", "S_max_late", "d_pair_late", "R_g_late", "T_kin_late", "E_rad_sink_end", "dE_cluster_end", "N_tri_late", "N_tet_late"):
            _add_sum(tag, m, ls[m], "nat", "PASS" if tag == "SA1C" else "INFO", rid)
        for m in ("max_gauss_err", "max_div_B", "max_orth_err", "max_dE_ledger"):
            _add_sum(tag, m, res[m], "err", "PASS", rid)

    # SA2-Static key benchmarks
    _add_sum("SA2_Static", "K4_Nf1_OctTet_minus_Gas", float(k4_nf1["Tetrahedron (6b)"] - k4_nf1["Gas (0b)"]), "energy", "PASS", "K=4 Nf=1 Tet vs Gas")
    _add_sum("SA2_Static", "K4_Nf4_Mon_minus_2D", float(k4_nf4["Monomers (inf)"] - k4_nf4["2x Dimers (2b)"]), "energy", "PASS", "K=4 Nf=4 Pauli unbound")
    _add_sum("SA2_Static", "K6_Nf1_Oct_minus_Gas", float(k6_nf1["Octahedron (12b)"] - k6_nf1["Gas (0b)"]), "energy", "PASS", "K=6 Nf=1 Oct vs Gas")
    _add_sum("SA2_Static", "K6_Nf2_2Tri_minus_Oct", float(k6_nf2["2x Triangles (6b)"] - k6_nf2["Octahedron (12b)"]), "energy", "PASS", "K=6 Nf=2 favors 2x triangles over oct")
    _add_sum("SA2_Static", "K4_Nf4_Tet_minus_Mon", float(k4_nf4["Tetrahedron (6b)"] - k4_nf4["Monomers (inf)"]), "energy", "INFO", "K=4 Nf=4 a1+t2 magic shell vs monomers")
    _add_sum("SA2_Static", "K6_Nf3_3D_minus_Oct", float(k6_nf3["3x Dimers (3b)"] - k6_nf3["Octahedron (12b)"]), "energy", "INFO", "K=6 Nf=3 placed 3x dimers vs oct")
    _add_sum("SA2_Static", "K6_Nf6_Mon_minus_3D", float(k6_nf6["Monomers (inf)"] - k6_nf6["3x Dimers (3b)"]), "energy", "PASS", "K=6 Nf=6 2-body Pauli barrier (Mon < 3D)")
    _add_sum("SA2_Static", "K6_Nf6_Oct_minus_Mon", float(k6_nf6["Octahedron (12b)"] - k6_nf6["Monomers (inf)"]), "energy", "INFO", "K=6 Nf=6 a1g+t1u+eg magic shell vs monomers")

    # SA2 live
    for tag, rid in [
        ("SA2A_Nf1", "SA2A_K4_Nf1"),
        ("SA2A_Nf2", "SA2A_K4_Nf2"),
        ("SA2A_Nf4", "SA2A_K4_Nf4"),
        ("SA2B_Nf2", "SA2B_K6_Nf2"),
        ("SA2B_Nf3", "SA2B_K6_Nf3"),
        ("SA2B_Nf6", "SA2B_K6_Nf6"),
    ]:
        res = results[rid]
        ls = res["late_stats"]
        for m in ("N_bonds_late", "S_max_late", "n_dimers_late", "N_tri_late", "N_tet_late", "d_pair_late", "T_kin_late", "E_rad_sink_end"):
            _add_sum(tag, m, ls[m], "nat", "PASS", rid)
        for m in ("max_gauss_err", "max_div_B", "max_orth_err", "max_dE_ledger"):
            _add_sum(tag, m, res[m], "err", "PASS", rid)
    r_k4_fr = k4_4["N_bonds_late"] / max(k4_1["N_bonds_late"], 1e-12)
    r_k6_fr = k6_6["N_bonds_late"] / max(k6_1["N_bonds_late"], 1e-12)
    _add_sum("SA2A_freeze", "Nb_ratio_Nf4_over_Nf1", r_k4_fr, "ratio", "PASS" if r_k4_fr < 0.65 else "INFO", "Pauli noble-gas suppression K=4")
    _add_sum("SA2B_freeze", "Nb_ratio_Nf6_over_Nf1", r_k6_fr, "ratio", "PASS" if r_k6_fr < 0.65 else "INFO", "Pauli noble-gas suppression K=6")

    # SA3 individual + ensemble + flashes
    for rid in ["SA3_Nf2_s31", "SA3_Nf2_s32", "SA3_Nf2_s33", "SA3_Nf4_s31", "SA3_Nf2_q0"]:
        res = results[rid]
        ls = res["late_stats"]
        for m in ("N_bonds_late", "S_max_late", "N_tri_late", "N_tet_late", "d_pair_late", "T_kin_late", "E_rad_sink_end"):
            _add_sum(rid, m, ls[m], "nat", "INFO" if rid == "SA3_Nf2_q0" else "PASS", rid)
        for m in ("max_gauss_err", "max_div_B", "max_orth_err", "max_dE_ledger"):
            _add_sum(rid, m, res[m], "err", "PASS", rid)
    _add_sum("SA3_Nf2_ens", "N_bonds_late_mean", sa3_mean_nb, "bonds", "PASS", "3-seed cooled Nf=2 mean")
    _add_sum("SA3_Nf2_ens", "S_max_late_mean", sa3_mean_sm, "cores", "PASS", "3-seed cooled Nf=2 mean")
    _add_sum("SA3_Nf2_ens", "N_tri_late_mean", sa3_mean_tri, "cliques", "PASS", "3-seed cooled Nf=2 mean")
    _add_sum("SA3_Nf2_ens", "N_tet_late_mean", sa3_mean_tet, "cliques", "INFO", "3-seed cooled Nf=2 mean")
    _add_sum("SA3_Nf2_ens", "E_rad_sink_mean", sa3_mean_esink, "energy", "PASS", "3-seed cooled Nf=2 mean")
    for rid in sa3_cool_ids:
        ftag = "SA3_flash_" + rid.split("_")[-1]
        for k, v in flashes[rid].items():
            _add_sum(ftag, k, v, "corr/ratio", "INFO", f"Capture flash stats {rid}")

    # SA4
    for rid in ("SA4_4A4B_s41", "SA4_4A4B_s42"):
        res = results[rid]
        ls = res["late_stats"]
        for m in ("N_bonds_late", "S_max_late", "N_AA_late", "N_AB_late", "N_BB_late", "alpha_WC_late", "d_AA_nn_late", "d_AB_nn_late", "d_BB_nn_late", "Q_A_late", "Q_B_late", "E_rad_sink_end"):
            _add_sum(rid, m, ls[m], "nat", "PASS" if m in ("Q_A_late", "Q_B_late", "E_rad_sink_end") else "INFO", rid)
        for m in ("max_gauss_err", "max_div_B", "max_orth_err", "max_dE_ledger"):
            _add_sum(rid, m, res[m], "err", "PASS", rid)
    _add_sum("SA4_mean", "alpha_WC_late_mean", float(np.mean([results[r]["late_stats"]["alpha_WC_late"] for r in ("SA4_4A4B_s41", "SA4_4A4B_s42")])), "wc", "INFO", "2-seed WC order")
    _add_sum("SA4_mean", "Q_A_late_mean", float(np.mean([results[r]["late_stats"]["Q_A_late"] for r in ("SA4_4A4B_s41", "SA4_4A4B_s42")])), "charge", "PASS", "2-seed large-A Mulliken charge")
    _add_sum("SA4_mean", "Q_B_late_mean", float(np.mean([results[r]["late_stats"]["Q_B_late"] for r in ("SA4_4A4B_s41", "SA4_4A4B_s42")])), "charge", "PASS", "2-seed small-B Mulliken charge")

    _write_clean_csv(
        _OUT / "self_assembly_summary.csv",
        ["experiment", "metric", "value", "units", "status", "notes"],
        sum_rows,
    )

    _render_figures(_OUT)
    print(f"[DONE] Exported 4 zero-NaN CSVs + fig18 & fig19 to {_OUT} | Total runtime: {time.perf_counter() - t_start:.1f}s", flush=True)

    # Physical comparison assertions (after CSVs & plots are written so diagnostics survive)
    assert sa1c["E_rad_sink_end"] > 0.10, f"SA1C weak radiation: {sa1c['E_rad_sink_end']}"
    assert sa1c["dE_cluster_end"] < -0.10, f"SA1C weak cluster cooling: {sa1c['dE_cluster_end']}"
    assert abs(sa1a["dE_cluster_end"]) < 1e-4, f"SA1A cluster energy drift: {sa1a['dE_cluster_end']}"
    assert sa1c["T_kin_late"] < sa1a["T_kin_late"], "SA1C did not cool T_kin below SA1A"
    assert sa1c["N_bonds_late"] > sa1b["N_bonds_late"], "SA1C did not exceed closed-EM SA1B N_bonds"

    assert k4_4["N_bonds_late"] < k4_1["N_bonds_late"], f"SA2A freeze-out failed: {k4_4['N_bonds_late']} vs {k4_1['N_bonds_late']}"
    assert k4_4["d_pair_late"] > k4_1["d_pair_late"], f"SA2A d_pair failed: {k4_4['d_pair_late']} vs {k4_1['d_pair_late']}"
    assert k6_6["N_bonds_late"] < k6_1["N_bonds_late"], f"SA2B freeze-out failed: {k6_6['N_bonds_late']} vs {k6_1['N_bonds_late']}"
    assert k6_6["d_pair_late"] > k6_1["d_pair_late"], f"SA2B d_pair failed: {k6_6['d_pair_late']} vs {k6_1['d_pair_late']}"

    assert sa3_mean_esink > 0.10, f"SA3 mean E_rad_sink={sa3_mean_esink}"
    assert sa3_mean_nb >= 3.5, f"SA3 mean N_bonds_late={sa3_mean_nb}"
    assert sa3_mean_sm >= 3.5, f"SA3 mean S_max_late={sa3_mean_sm}"
    assert sa3_mean_tri > 0.10, f"SA3 mean N_tri_late={sa3_mean_tri}"

    for rid in ("SA4_4A4B_s41", "SA4_4A4B_s42"):
        ls = results[rid]["late_stats"]
        assert ls["Q_A_late"] > ls["Q_B_late"] + 0.40, f"{rid}: weak charge differentiation QA={ls['Q_A_late']}, QB={ls['Q_B_late']}"
        assert abs(ls["Q_A_late"] + ls["Q_B_late"] - 4.0) < 1e-10, f"{rid}: charge sum != 4.0"
        assert ls["E_rad_sink_end"] > 0.05, f"{rid}: weak E_rad_sink={ls['E_rad_sink_end']}"
    print("[PHYS ASSERTS PASS] All SA1-SA4 physical comparison assertions passed.", flush=True)
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
        print(f"[CKPT] Cleaned up {ckpt_dir}", flush=True)


if __name__ == "__main__":
    main()
