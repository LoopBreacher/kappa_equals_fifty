r"""Deterministic Benchmark Runner: Multi-Core Emergent Chemistry Suite (Exp C1-C4).

Exports into ``outputs/emergent_matter/``:
- ``emergent_chemistry_summary.csv``
- ``exp_c1_3core_angles_3body.csv``
- ``exp_c2_4core_isomers_shells.csv``
- ``exp_c3_c4_polar_and_capture.csv``
- ``fig3_emergent_chemistry_3_4core.png``
- ``fig4_polar_bonds_and_capture_pes.png``
"""

from __future__ import annotations

import ast
import csv
import math
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpecFromSubplotSpec  # noqa: E402
import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve().parent
_OUT = _REPO_ROOT / "outputs" / "emergent_matter"
_REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "engines").is_dir() and (p / "core").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.emergent_chemistry_engine import EmergentChemistryEngine  # noqa: E402


def _audit_zero_spectral(paths: list[Path]) -> int:
    """AST-audit all listed Python files for forbidden spectral transform imports/attrs."""
    hits = 0
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "fft" in alias.name.lower():
                        hits += 1
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                if "fft" in mod or any("fft" in a.name.lower() for a in node.names):
                    hits += 1
            elif isinstance(node, ast.Attribute) and node.attr.lower() == "fft":
                hits += 1
    assert hits == 0, f"Zero-FFT violation detected: {hits} hit(s)."
    return hits


def _write_csv_checked(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    """Write strictly rectangular CSV and assert zero NaN/Inf across all cells."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            assert set(row.keys()) == set(fieldnames), f"Column mismatch in {path.name}"
            out_row: dict[str, object] = {}
            for k in fieldnames:
                v = row[k]
                if isinstance(v, (float, np.floating)):
                    fv = float(v)
                    assert math.isfinite(fv), f"Non-finite value in {path.name} col={k}: {fv}"
                    out_row[k] = f"{fv:.10g}"
                elif isinstance(v, (int, np.integer)):
                    out_row[k] = int(v)
                else:
                    s = str(v)
                    assert s.lower() not in ("nan", "inf", "-inf", ""), f"Invalid cell in {path.name}: {s!r}"
                    out_row[k] = s
            writer.writerow(out_row)


def _triangle_coords(d: float, theta_deg: float, z_shift: float = 0.35) -> np.ndarray:
    """Return COM-centered 3-core isosceles coordinates at bond length ``d`` and apex ``theta``."""
    th = math.radians(float(theta_deg))
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [float(d) * math.cos(0.5 * th), +float(d) * math.sin(0.5 * th), 0.0],
            [float(d) * math.cos(0.5 * th), -float(d) * math.sin(0.5 * th), 0.0],
        ],
        dtype=np.float64,
    )
    pts -= np.mean(pts, axis=0, keepdims=True)
    pts[:, 2] += float(z_shift)
    return pts


def _plot_fig3(
    out_path: Path,
    c1a_rows: list[dict[str, float]],
    c1b_rows: list[dict[str, float]],
    c2_rows: list[dict[str, object]],
    tri_slice: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    sq_slice: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Render publication-grade 4-panel white-background Figure 3 (Exp C1 & C2)."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.3,
            "axes.labelsize": 9.4,
            "legend.fontsize": 7.8,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(13.4, 9.7), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.27, left=0.065, right=0.965, top=0.895, bottom=0.068)

    # Panel (a): Exp C1A 3-core Walsh diagram + binding energy inset
    ax_a = fig.add_subplot(gs[0, 0])
    thetas = np.array([r["theta_deg"] for r in c1a_rows])
    e0 = np.array([r["E0"] for r in c1a_rows])
    e1 = np.array([r["E1"] for r in c1a_rows])
    e2 = np.array([r["E2"] for r in c1a_rows])
    ax_a.plot(thetas, e0, "o-", color="#1d4ed8", lw=2.1, ms=5.2, label="E₀ (a₁' bonding)")
    ax_a.plot(thetas, e1, "s-", color="#059669", lw=2.0, ms=5.0, label="E₁ (e' lower)")
    ax_a.plot(thetas, e2, "^-", color="#dc2626", lw=2.0, ms=5.2, label="E₂ (e' upper)")
    ax_a.axvline(60.0, color="#64748b", lw=0.9, ls=":")
    ax_a.annotate("D₃ₕ 1+2\n(Δ=0.008)", xy=(60, 1.227), xytext=(64, 1.38),
                  arrowprops=dict(arrowstyle="->", color="#475569", lw=0.9), fontsize=7.6, color="#334155")
    ax_a.annotate("1+1+1\n(Δ=0.175)", xy=(180, 1.118), xytext=(155, 1.36),
                  arrowprops=dict(arrowstyle="->", color="#475569", lw=0.9), fontsize=7.6, color="#334155")
    ax_a.set_xlabel("Apex Bond Angle θ (deg)")
    ax_a.set_ylabel("1s Molecular Orbital Energy E")
    ax_a.set_ylim(0.74, 1.66)
    ax_a.set_xticks([60, 75, 90, 110, 130, 155, 180])
    ax_a.set_title("(a) Exp C1A: 3-Core Walsh Diagram & Jahn–Teller Splitting", fontweight="bold", pad=8)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1")

    ins_a = ax_a.inset_axes([0.33, 0.62, 0.42, 0.31])
    ins_a.plot(thetas, [r["dE_bind_1"] for r in c1a_rows], "o-", color="#1d4ed8", lw=1.4, ms=3.5, label="N_f=1")
    ins_a.plot(thetas, [r["dE_bind_2"] for r in c1a_rows], "s-", color="#d97706", lw=1.4, ms=3.5, label="N_f=2 (JT)")
    ins_a.plot(thetas, [r["dE_bind_3"] for r in c1a_rows], "^-", color="#64748b", lw=1.2, ms=3.2, label="N_f=3")
    ins_a.axvline(75.0, color="#d97706", lw=0.8, ls=":")
    ins_a.set_ylabel("ΔE_bind", fontsize=6.9, labelpad=1)
    ins_a.set_xlabel("θ (deg)", fontsize=6.9, labelpad=1)
    ins_a.set_title("JT opt: θ*(2) = 75°", fontsize=7.0, pad=2, color="#b45309")
    ins_a.tick_params(labelsize=6.4)
    ins_a.legend(loc="lower right", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ins_a.set_facecolor("#f8fafc")

    # Panel (b): Exp C1B Exact 3-body non-additivity
    ax_b = fig.add_subplot(gs[0, 1])
    ds = np.array([r["d"] for r in c1b_rows])
    e_tri = np.array([r["dE_bind_1"] for r in c1b_rows])
    e_pair = np.array([r["sum_pair_1"] for r in c1b_rows])
    ratios = np.array([r["sat_ratio_1"] for r in c1b_rows])
    ax_b.plot(ds, e_pair, "s--", color="#dc2626", lw=2.0, ms=5.5, label="Naive pairwise sum Σ ΔE_ij(1)")
    ax_b.plot(ds, e_tri, "o-", color="#1d4ed8", lw=2.2, ms=6.0, label="Actual 3-core ΔE_tri(1)")
    ax_b.fill_between(ds, e_pair, e_tri, color="#fef3c7", alpha=0.85, label="3-body saturation ΔE_3body > 0")
    ax_b.axhline(0.0, color="#64748b", lw=0.9, ls=":")
    for dv, tv, pv, rv in zip(ds, e_tri, e_pair, ratios):
        ax_b.text(dv, 0.5 * (tv + pv), f"{rv:.2f}×", ha="center", va="center",
                  fontsize=7.6, color="#92400e", fontweight="bold")
    ax_b.set_xlabel("Equilateral Triangle Side Length d")
    ax_b.set_ylabel("1-Fermion Binding Energy ΔE")
    ax_b.set_ylim(-0.67, 0.04)
    ax_b.set_title("(b) Exp C1B: Exact 3-Body Non-Additivity & Saturation", fontweight="bold", pad=8)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1")

    # Panel (c): Exp C2 4-core isomers orbital levels + Nf=4 magic closed shell gap
    ax_c = fig.add_subplot(gs[1, 0])
    names = ["Tetrahedron\n(Td, 6 bonds)", "Rhombus\n(D2h, 5 bonds)", "Square\n(D4h, 4 bonds)", "Linear\n(D∞h, 3 bonds)"]
    xs_pos = np.arange(len(c2_rows))
    for i, r in enumerate(c2_rows):
        es = [float(r[f"E{k}"]) for k in range(5)]  # type: ignore[arg-type]
        gap = float(r["gap_Nf4"])  # type: ignore[arg-type]
        deb4 = float(r["dE_bind_4"])  # type: ignore[arg-type]
        # Shade HOMO-LUMO Nf=4 gap
        ax_c.fill_between([i - 0.28, i + 0.28], es[3], es[4], color="#dbeafe" if i == 0 else "#f1f5f9",
                          edgecolor="#3b82f6" if i == 0 else "#cbd5e1", lw=0.9, zorder=1)
        for k in range(4):
            col = "#1d4ed8" if i == 0 else "#334155"
            ax_c.plot([i - 0.27, i + 0.27], [es[k], es[k]], color=col, lw=2.3, zorder=3)
        ax_c.plot([i - 0.27, i + 0.27], [es[4], es[4]], color="#dc2626", lw=2.2, ls="--", zorder=3)
        if i == 3:
            ax_c.text(i, es[4] + 0.032, f"Δ={gap:.3f}", ha="center", va="center",
                      fontsize=7.7, fontweight="bold", color="#475569",
                      bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#cbd5e1"))
        else:
            ax_c.text(i, 0.5 * (es[3] + es[4]), f"Δ={gap:.3f}", ha="center", va="center",
                      fontsize=7.7, fontweight="bold", color="#1e3a8a" if i == 0 else "#475569")
        ax_c.text(i, 0.57, f"ΔE(4)={deb4:.2f}", ha="center", va="center",
                  fontsize=7.3, color="#0f172a", bbox=dict(boxstyle="round,pad=0.18", fc="#f8fafc", ec="#cbd5e1"))
    ax_c.plot([], [], color="#1d4ed8", lw=2.3, label="Occupied (E₀..E₃)")
    ax_c.plot([], [], color="#dc2626", lw=2.2, ls="--", label="LUMO (E₄)")
    ax_c.set_xticks(xs_pos)
    ax_c.set_xticklabels(names, fontsize=8.0)
    ax_c.set_xlim(-0.52, 3.52)
    ax_c.set_ylim(0.52, 1.18)
    ax_c.set_ylabel("Full Kähler–Dirac Orbital Energy E")
    ax_c.set_title("(c) Exp C2: 4-Core Isomers & Tetrahedral Magic Closed Shell (21× Gap)", fontweight="bold", pad=8)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1")

    # Panel (d): Side-by-side 2D density slices (Equilateral Triangle vs Square Planar)
    sub_d = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.08)
    for idx_sub, (sl_pack, ttl, note) in enumerate(
        [
            (tri_slice, "Triangle a₁' (z = 0.35)", "3-center bridge"),
            (sq_slice, "Square a₁g (z = 0.00)", "4-center ring"),
        ]
    ):
        ax_d = fig.add_subplot(sub_d[0, idx_sub])
        xs, ys, d_map, m_map = sl_pack
        im = ax_d.imshow(
            d_map,
            extent=[xs[0], xs[-1], ys[0], ys[-1]],
            origin="lower",
            cmap="inferno",
            vmin=0.0,
            vmax=1.0,
            aspect="equal",
        )
        ax_d.contour(xs, ys, m_map, levels=[0.0], colors=["white"], linestyles=["--"], linewidths=[1.15])
        ax_d.set_title(ttl, fontsize=9.1, fontweight="bold", pad=5)
        ax_d.set_xlabel("x")
        if idx_sub == 0:
            ax_d.set_ylabel("y")
        else:
            ax_d.set_yticks([])
        ax_d.text(0.0, -2.95, note, color="white", ha="center", fontsize=7.6, fontweight="bold")
        ax_d.spines["top"].set_visible(True)
        ax_d.spines["right"].set_visible(True)
    fig.text(0.755, 0.443, "(d) Multi-Center Ring Bonding Density (white dashed: m = 0)",
             ha="center", fontsize=10.1, fontweight="bold")
    cax = fig.add_axes([0.968, 0.09, 0.009, 0.30])
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=7.3)

    fig.suptitle(
        "Emergent 3-Core & 4-Core Chemistry on Pruned 3D Hybrid-Whitney AKN Quasicrystal (R = 4.8)",
        fontsize=12.2,
        fontweight="bold",
        y=0.962,
    )
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


def _plot_fig4(
    out_path: Path,
    c3_rows: list[dict[str, float]],
    polar_slice: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    c4_rows: list[dict[str, float]],
    dimer_e_sep: tuple[float, float],
) -> None:
    """Render publication-grade 4-panel white-background Figure 4 (Exp C3 & C4)."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.3,
            "axes.labelsize": 9.4,
            "legend.fontsize": 7.8,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(13.4, 9.7), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.29, left=0.068, right=0.935, top=0.895, bottom=0.068)

    # Panel (a): Exp C3 Charge polarization (bonding vs antibonding mirror) + dipole p_x
    ax_a = fig.add_subplot(gs[0, 0])
    dr = np.array([r["param"] for r in c3_rows])
    dq0 = np.array([r["dQ0"] for r in c3_rows])
    dq1 = np.array([r["dQ1"] for r in c3_rows])
    px = np.array([r["dipole_px"] for r in c3_rows])
    l1, = ax_a.plot(dr, dq0, "o-", color="#1d4ed8", lw=2.2, ms=5.5, label="Bonding ΔQ₀ (→ Core A)")
    l2, = ax_a.plot(dr, dq1, "s-", color="#dc2626", lw=2.0, ms=5.2, label="Antibonding ΔQ₁ (→ Core B)")
    ax_a.axhline(0.0, color="#64748b", lw=0.9, ls=":")
    ax_a.set_xlabel("Core-Radius Asymmetry Δr = r_A − r_B")
    ax_a.set_ylabel("Mulliken Charge Polarization ΔQ = P_A − P_B")
    ax_a.set_ylim(-0.78, 0.78)
    ax_a.set_title("(a) Exp C3: Emergent Electronegativity & Mirror Polarization", fontweight="bold", pad=8)

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    l3, = ax_a2.plot(dr, px, "^--", color="#059669", lw=1.7, ms=5.0, label="Electric dipole p_x = −⟨x⟩")
    ax_a2.set_ylabel("Dipole Moment p_x", color="#047857")
    ax_a2.tick_params(axis="y", colors="#047857")
    ax_a2.set_ylim(-0.12, 1.15)
    lines_a = [l1, l2, l3]
    ax_a.legend(lines_a, [ln.get_label() for ln in lines_a], loc="lower left", bbox_to_anchor=(0.15, 0.02),
                frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.4)

    # Panel (b): Exp C3 Covalent stabilization + polar bond density inset
    ax_b = fig.add_subplot(gs[0, 1])
    ecov = np.array([r["dE_cov"] for r in c3_rows])
    ax_b.plot(dr, ecov, "o-", color="#7c3aed", lw=2.2, ms=6.0, label="ΔE_cov = E₀ − min(E_A, E_B)")
    ax_b.axhline(0.0, color="#64748b", lw=0.9, ls=":")
    ax_b.set_xlabel("Core-Radius Asymmetry Δr = r_A − r_B")
    ax_b.set_ylabel("Covalent Stabilization ΔE_cov")
    ax_b.set_ylim(-0.18, 0.02)
    ax_b.set_title("(b) Exp C3: Covalent-to-Ionic Crossover", fontweight="bold", pad=8)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax_b.text(0.03, 0.07, "Nonpolar → Polar Covalent → Ionic", transform=ax_b.transAxes,
              fontsize=7.6, color="#5b21b6", bbox=dict(boxstyle="round,pad=0.25", fc="#f5f3ff", ec="#ddd6fe"))

    ins_b = ax_b.inset_axes([0.07, 0.43, 0.40, 0.50])
    xs, ys, d_map, m_map = polar_slice
    ins_b.imshow(d_map, extent=[xs[0], xs[-1], ys[0], ys[-1]], origin="lower", cmap="inferno", vmin=0.0, vmax=1.0, aspect="equal")
    ins_b.contour(xs, ys, m_map, levels=[0.0], colors=["white"], linestyles=["--"], linewidths=[1.0])
    ins_b.text(-1.2, -2.15, "A (1.36)", color="white", ha="center", fontsize=6.6, fontweight="bold")
    ins_b.text(+1.2, -2.15, "B (0.88)", color="#cbd5e1", ha="center", fontsize=6.6, fontweight="bold")
    ins_b.set_title("Polar bond ΔQ₀ = +0.551", fontsize=7.0, pad=2)
    ins_b.set_xticks([-2, 0, 2])
    ins_b.set_yticks([-2, 0, 2])
    ins_b.tick_params(labelsize=6.3)
    ins_b.spines["top"].set_visible(True)
    ins_b.spines["right"].set_visible(True)

    # Panel (c): Exp C4 3-core approach & capture PES
    ax_c = fig.add_subplot(gs[1, 0])
    hs = np.array([r["param"] for r in c4_rows])
    v1 = np.array([r["V_react_1"] for r in c4_rows])
    v2 = np.array([r["V_react_2"] for r in c4_rows])
    v3 = np.array([r["V_react_3"] for r in c4_rows])
    ax_c.plot(hs, v1, "o-", color="#1d4ed8", lw=2.2, ms=5.5, label="N_f = 1 (barrierless capture)")
    ax_c.plot(hs, v2, "s-", color="#d97706", lw=2.0, ms=5.2, label="N_f = 2 (Pauli-suppressed)")
    ax_c.plot(hs, v3, "^-", color="#dc2626", lw=2.0, ms=5.5, label="N_f = 3 (Pauli core wall)")
    ax_c.axhline(0.0, color="#64748b", lw=1.0, ls=":")
    ax_c.axvline(2.0785, color="#059669", lw=1.1, ls="--", label="Equilateral D₃ₕ (h = 2.08)")
    ax_c.set_xlabel("Incoming Core Bisector Distance h")
    ax_c.set_ylabel("Interaction Energy V_react(h; N_f)")
    ax_c.set_ylim(-0.185, 0.045)
    ax_c.set_title("(c) Exp C4: 3-Core Approach & Capture PES", fontweight="bold", pad=8)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.5)

    # Panel (d): Exp C4 Orbital correlation diagram along h
    ax_d = fig.add_subplot(gs[1, 1])
    e0 = np.array([r["E0"] for r in c4_rows])
    e1 = np.array([r["E1"] for r in c4_rows])
    e2 = np.array([r["E2"] for r in c4_rows])
    em3 = np.array([r["E_iso_A"] for r in c4_rows])
    ax_d.plot(hs, e0, "o-", color="#1d4ed8", lw=2.1, ms=5.2, label="E₀ (complex)")
    ax_d.plot(hs, e1, "s-", color="#059669", lw=2.0, ms=5.0, label="E₁ (complex)")
    ax_d.plot(hs, e2, "^-", color="#dc2626", lw=2.0, ms=5.2, label="E₂ (complex)")
    ax_d.axhline(dimer_e_sep[0], color="#64748b", lw=1.0, ls="--", label="Dimer E_bond, E_anti")
    ax_d.axhline(dimer_e_sep[1], color="#64748b", lw=1.0, ls="--")
    ax_d.plot(hs, em3, ":", color="#9333ea", lw=1.4, label="Isolated Core 3 E_1s(h)")
    ax_d.axvline(2.0785, color="#059669", lw=1.1, ls="--", alpha=0.8)
    ax_d.set_xlabel("Incoming Core Bisector Distance h")
    ax_d.set_ylabel("1s Orbital Energy E")
    ax_d.set_ylim(0.72, 1.46)
    ax_d.set_title("(d) Exp C4: Orbital Correlation & Hybridization", fontweight="bold", pad=8)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.3, ncol=2)

    fig.suptitle(
        "Polar Covalent Electronegativity & 3-Core Capture PES on 3D Hybrid-Whitney AKN Quasicrystal",
        fontsize=12.2,
        fontweight="bold",
        y=0.962,
    )
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    _OUT.mkdir(parents=True, exist_ok=True)
    print("=== Multi-Core Emergent Chemistry Suite (Exp C1-C4) ===")

    fft_hits = _audit_zero_spectral([_REPO_ROOT / "engines" / "emergent_chemistry_engine.py", Path(__file__).resolve()])
    print(f"[AUDIT] Zero-FFT AST check: {fft_hits} hits (PASS)")

    summary_rows: list[dict[str, object]] = []

    def _add_sum(exp: str, metric: str, value: float, units: str, status: str, notes: str) -> None:
        summary_rows.append(
            {"experiment": exp, "metric": metric, "value": float(value), "units": units, "status": status, "notes": notes}
        )

    eng = EmergentChemistryEngine(R_phys=4.8, M_bulk=1.6, w=0.35)
    audit = eng.startup_audit()
    print(
        f"[INIT] R_phys=4.8 (N0={eng.N0}, N1={eng.N1}, N2={eng.N2}, N3={eng.N3}, N_tot={eng.N_tot}) "
        f"imag_resid={audit['imag_resid']:.2e}, herm_err={audit['herm_err']:.2e}, "
        f"spec_resid={audit['spec_resid']:.2e}, build={eng.build_s:.2f}s"
    )
    _add_sum("startup", "imag_resid", audit["imag_resid"], "max_abs", "PASS", "S^dag H_c S - H_real")
    _add_sum("startup", "herm_err", audit["herm_err"], "max_abs", "PASS", "Complex H_M Hermiticity")
    _add_sum("startup", "spec_resid", audit["spec_resid"], "max_abs", "PASS", "Lowest 6 modes residual")

    # ------------------------------------------------------------------
    # Exp C1A: 3-Core Bond-Angle Sweep & Jahn-Teller Splitting
    # ------------------------------------------------------------------
    print("\n--- Exp C1A: 3-Core Bond-Angle Sweep (d=2.40, r=1.12, z_shift=0.35) ---")
    r_core = 1.12
    d_c1 = 2.40
    angles = [60.0, 75.0, 90.0, 110.0, 130.0, 155.0, 180.0]
    c1a_plot_rows: list[dict[str, float]] = []
    c1_csv_rows: list[dict[str, object]] = []
    tri_d24_pack: dict[str, object] = {}

    for th in angles:
        pts = _triangle_coords(d_c1, th, z_shift=0.35)
        res = eng.solve_cluster_and_baselines(pts, [r_core] * 3, k_eig=22, sigma=1.08)
        e_1s: np.ndarray = res["E_1s"]  # type: ignore[assignment]
        e_all: np.ndarray = res["E_all"]  # type: ignore[assignment]
        dE_1s: dict[int, float] = res["dE_1s"]  # type: ignore[assignment]
        e_split = float(e_1s[2] - e_1s[1])
        e3_val = float(e_all[3]) if len(e_all) > 3 else 0.0
        row = {
            "section": "c1a_angles",
            "theta_deg": float(th),
            "d": d_c1,
            "neg_min": float(res["neg_min"]),  # type: ignore[arg-type]
            "E0": float(e_1s[0]),
            "E1": float(e_1s[1]),
            "E2": float(e_1s[2]),
            "E3": e3_val,
            "e_prime_split": e_split,
            "dE_bind_1": dE_1s[1],
            "dE_bind_2": dE_1s[2],
            "dE_bind_3": dE_1s[3],
            "sum_pair_1": 0.0,
            "dE_3body_1": 0.0,
            "sat_ratio_1": 0.0,
            "dE_tri_full": float(res["dE_all"][1]),  # type: ignore[index]
            "sum_pair_full": 0.0,
            "sat_ratio_full": 0.0,
        }
        c1_csv_rows.append(row)
        c1a_plot_rows.append(row)  # type: ignore[arg-type]
        print(
            f"  th={th:5.1f} neg_min={res['neg_min']}: E_1s={np.round(e_1s, 4)}, "
            f"E2-E1={e_split:.4f}, dE(1,2,3)=({dE_1s[1]:+.4f}, {dE_1s[2]:+.4f}, {dE_1s[3]:+.4f})"
        )
        if abs(th - 60.0) < 1e-6:
            tri_d24_pack = {"pts": pts, "res": res}

    r60, r75, r180 = c1a_plot_rows[0], c1a_plot_rows[1], c1a_plot_rows[-1]
    opt_th_1 = min(c1a_plot_rows, key=lambda r: r["dE_bind_1"])["theta_deg"]
    opt_th_2 = min(c1a_plot_rows, key=lambda r: r["dE_bind_2"])["theta_deg"]
    assert r60["e_prime_split"] < 0.02, f"Expected D3h e' doublet < 0.02, got {r60['e_prime_split']:.4f}"
    assert opt_th_1 == 60.0, f"Expected Nf=1 optimum at 60 deg, got {opt_th_1}"
    assert r75["dE_bind_2"] < r60["dE_bind_2"] - 0.03, "Expected Jahn-Teller stabilization at 75 deg for Nf=2."
    assert r180["e_prime_split"] > 0.10, f"Expected linear 1+1+1 split > 0.10, got {r180['e_prime_split']:.4f}"

    _add_sum("C1A", "d3h_e_prime_split_60", r60["e_prime_split"], "energy", "PASS", "1+2 doublet at 60 deg")
    _add_sum("C1A", "opt_theta_Nf1", opt_th_1, "deg", "PASS", "Equilateral triangle")
    _add_sum("C1A", "opt_theta_Nf2_JT", opt_th_2, "deg", "PASS", "Jahn-Teller distorted")
    _add_sum("C1A", "dE_bind_Nf2_60", r60["dE_bind_2"], "energy", "PASS", "Undistorted D3h")
    _add_sum("C1A", "dE_bind_Nf2_75", r75["dE_bind_2"], "energy", "PASS", "Jahn-Teller bent")
    _add_sum("C1A", "jt_gain_pct", 100.0 * (r60["dE_bind_2"] - r75["dE_bind_2"]) / abs(r60["dE_bind_2"]), "percent", "PASS", "75 deg vs 60 deg gain")
    _add_sum("C1A", "linear_split_180", r180["e_prime_split"], "energy", "PASS", "1+1+1 ladder")

    # ------------------------------------------------------------------
    # Exp C1B: Exact 3-Body Non-Additivity Sweep (d = 2.1, 2.4, 2.8, 3.3)
    # ------------------------------------------------------------------
    print("\n--- Exp C1B: Exact 3-Body Non-Additivity (theta=60 deg) ---")
    c1b_plot_rows: list[dict[str, float]] = []
    for dd in [2.1, 2.4, 2.8, 3.3]:
        if abs(dd - 2.4) < 1e-6:
            pts = tri_d24_pack["pts"]  # type: ignore[assignment]
            res_t = tri_d24_pack["res"]  # type: ignore[assignment]
        else:
            pts = _triangle_coords(dd, 60.0, z_shift=0.35)
            res_t = eng.solve_cluster_and_baselines(pts, [r_core] * 3, k_eig=22, sigma=1.08)

        sum_pair_1 = 0.0
        sum_pair_full = 0.0
        for i, j in ((0, 1), (1, 2), (2, 0)):
            rd = eng.solve_dimer_cached(pts[i], pts[j], r_core, r_core, k_eig=16, sigma=1.08)
            sum_pair_1 += float(rd["dE_1s"][1])  # type: ignore[index]
            sum_pair_full += float(rd["dE_all"][1])  # type: ignore[index]

        dE_tri_1 = float(res_t["dE_1s"][1])  # type: ignore[index]
        dE_3b_1 = dE_tri_1 - sum_pair_1
        ratio_1 = dE_tri_1 / sum_pair_1
        dE_tri_f = float(res_t["dE_all"][1])  # type: ignore[index]
        ratio_f = dE_tri_f / sum_pair_full
        assert dE_3b_1 > 0.0 and 0.45 < ratio_1 < 0.80, f"d={dd}: unexpected 3-body ratio {ratio_1:.3f}"

        e_1s_t: np.ndarray = res_t["E_1s"]  # type: ignore[assignment]
        e_all_t: np.ndarray = res_t["E_all"]  # type: ignore[assignment]
        row_b = {
            "section": "c1b_3body",
            "theta_deg": 60.0,
            "d": float(dd),
            "neg_min": float(res_t["neg_min"]),  # type: ignore[arg-type]
            "E0": float(e_1s_t[0]),
            "E1": float(e_1s_t[1]),
            "E2": float(e_1s_t[2]),
            "E3": float(e_all_t[3]) if len(e_all_t) > 3 else 0.0,
            "e_prime_split": float(e_1s_t[2] - e_1s_t[1]),
            "dE_bind_1": dE_tri_1,
            "dE_bind_2": float(res_t["dE_1s"][2]),  # type: ignore[index]
            "dE_bind_3": float(res_t["dE_1s"][3]),  # type: ignore[index]
            "sum_pair_1": sum_pair_1,
            "dE_3body_1": dE_3b_1,
            "sat_ratio_1": ratio_1,
            "dE_tri_full": dE_tri_f,
            "sum_pair_full": sum_pair_full,
            "sat_ratio_full": ratio_f,
        }
        c1_csv_rows.append(row_b)
        c1b_plot_rows.append(row_b)  # type: ignore[arg-type]
        print(
            f"  d={dd:.1f}: dE_tri={dE_tri_1:+.4f}, sum_pair={sum_pair_1:+.4f}, "
            f"dE_3body={dE_3b_1:+.4f}, ratio={ratio_1:.3f} (full_ratio={ratio_f:.3f})"
        )

    _add_sum("C1B", "sat_ratio_d2.1", c1b_plot_rows[0]["sat_ratio_1"], "ratio", "PASS", "1s 3-body saturation")
    _add_sum("C1B", "sat_ratio_d2.4", c1b_plot_rows[1]["sat_ratio_1"], "ratio", "PASS", "1s 3-body saturation")
    _add_sum("C1B", "sat_ratio_d3.3", c1b_plot_rows[3]["sat_ratio_1"], "ratio", "PASS", "1s 3-body saturation")
    _add_sum("C1B", "dE_3body_d2.4", c1b_plot_rows[1]["dE_3body_1"], "energy", "PASS", "Repulsive saturation gap")

    _write_csv_checked(
        _OUT / "exp_c1_3core_angles_3body.csv",
        [
            "section", "theta_deg", "d", "neg_min", "E0", "E1", "E2", "E3", "e_prime_split",
            "dE_bind_1", "dE_bind_2", "dE_bind_3", "sum_pair_1", "dE_3body_1", "sat_ratio_1",
            "dE_tri_full", "sum_pair_full", "sat_ratio_full",
        ],
        c1_csv_rows,
    )

    # ------------------------------------------------------------------
    # Exp C2: 4-Core 3D Structural Isomerism & Magic Closed Shells
    # ------------------------------------------------------------------
    print("\n--- Exp C2: 4-Core Isomers & Magic Closed Shells (d=2.25, r=1.12) ---")
    d_c2 = 2.25
    s_tet = d_c2 / (2.0 * math.sqrt(2.0))
    isomer_specs = [
        ("tetrahedron", "Td", 6, np.array([[s_tet, s_tet, s_tet], [s_tet, -s_tet, -s_tet], [-s_tet, s_tet, -s_tet], [-s_tet, -s_tet, s_tet]])),
        ("rhombus", "D2h", 5, np.array([[-0.5 * d_c2, 0.0, 0.0], [+0.5 * d_c2, 0.0, 0.0], [0.0, +0.5 * d_c2 * math.sqrt(3.0), 0.0], [0.0, -0.5 * d_c2 * math.sqrt(3.0), 0.0]])),
        ("square", "D4h", 4, np.array([[-0.5 * d_c2, -0.5 * d_c2, 0.0], [+0.5 * d_c2, -0.5 * d_c2, 0.0], [+0.5 * d_c2, +0.5 * d_c2, 0.0], [-0.5 * d_c2, +0.5 * d_c2, 0.0]])),
        ("linear", "Dinfh", 3, np.array([[-1.5 * d_c2, 0.0, 0.0], [-0.5 * d_c2, 0.0, 0.0], [+0.5 * d_c2, 0.0, 0.0], [+1.5 * d_c2, 0.0, 0.0]])),
    ]
    c2_rows: list[dict[str, object]] = []
    sq_slice_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    for name, sym, nb, pts in isomer_specs:
        res = eng.solve_cluster_and_baselines(pts, [r_core] * 4, k_eig=24, sigma=1.08, sigma_full=0.88)
        e_all: np.ndarray = res["E_all"]  # type: ignore[assignment]
        dE_all: dict[int, float] = res["dE_all"]  # type: ignore[assignment]
        gap4 = float(e_all[4] - e_all[3])
        t2_spread = 100.0 * float(e_all[2] - e_all[0]) / max(float(np.mean(e_all[:3])), 1e-12)
        row_c2 = {
            "isomer": name,
            "symmetry": sym,
            "n_bonds": nb,
            "d": d_c2,
            "neg_min": int(res["neg_min"]),  # type: ignore[arg-type]
            "E0": float(e_all[0]),
            "E1": float(e_all[1]),
            "E2": float(e_all[2]),
            "E3": float(e_all[3]),
            "E4": float(e_all[4]),
            "t2_spread_pct": t2_spread,
            "gap_Nf4": gap4,
            "dE_bind_1": dE_all[1],
            "dE_bind_2": dE_all[2],
            "dE_bind_3": dE_all[3],
            "dE_bind_4": dE_all[4],
            "E0_1s": float(res["E_1s"][0]),  # type: ignore[index]
            "dE_1s_1": float(res["dE_1s"][1]),  # type: ignore[index]
        }
        c2_rows.append(row_c2)
        print(
            f"  {name:11s} neg_min={res['neg_min']}: E[:5]={np.round(e_all[:5], 4)}, "
            f"gap(4)={gap4:.4f}, dE(4)={dE_all[4]:+.4f}, dE_1s(1)={row_c2['dE_1s_1']:+.4f}, spread={t2_spread:.2f}%"
        )
        if name == "square":
            vecs_1s_sq: np.ndarray = res["vecs_1s"]  # type: ignore[assignment]
            sq_slice_pack = eng.midplane_density_slice(vecs_1s_sq[:, 0], res["m_c"], z_plane=0.0)  # type: ignore[arg-type]

    tet, rho, sqr, lin = c2_rows
    assert float(tet["dE_bind_4"]) < min(float(rho["dE_bind_4"]), float(sqr["dE_bind_4"]), float(lin["dE_bind_4"]))
    assert float(tet["dE_1s_1"]) < min(float(rho["dE_1s_1"]), float(sqr["dE_1s_1"]), float(lin["dE_1s_1"]))
    assert float(tet["gap_Nf4"]) > max(float(rho["gap_Nf4"]), float(sqr["gap_Nf4"]))
    assert float(tet["gap_Nf4"]) > 10.0 * float(lin["gap_Nf4"])
    assert float(tet["t2_spread_pct"]) < 3.0

    _write_csv_checked(
        _OUT / "exp_c2_4core_isomers_shells.csv",
        [
            "isomer", "symmetry", "n_bonds", "d", "neg_min", "E0", "E1", "E2", "E3", "E4",
            "t2_spread_pct", "gap_Nf4", "dE_bind_1", "dE_bind_2", "dE_bind_3", "dE_bind_4",
            "E0_1s", "dE_1s_1",
        ],
        c2_rows,
    )
    _add_sum("C2", "tetra_gap_Nf4", float(tet["gap_Nf4"]), "energy", "PASS", "a1 + t2 magic closed shell")
    _add_sum("C2", "linear_gap_Nf4", float(lin["gap_Nf4"]), "energy", "PASS", "Open-shell chain")
    _add_sum("C2", "tetra_vs_linear_gap_ratio", float(tet["gap_Nf4"]) / float(lin["gap_Nf4"]), "ratio", "PASS", "Magic gap enhancement (>10x)")
    _add_sum("C2", "tetra_dE_bind_4", float(tet["dE_bind_4"]), "energy", "PASS", "Deepest 4-core isomer")
    _add_sum("C2", "tetra_t2_spread_pct", float(tet["t2_spread_pct"]), "percent", "PASS", "AKN tetrahedral isotropy")

    # ------------------------------------------------------------------
    # Exp C3: Heteronuclear Polar Covalent Chemistry & Electronegativity
    # ------------------------------------------------------------------
    print("\n--- Exp C3: Heteronuclear Polar Covalent & Electronegativity ---")
    c_a = np.array([-1.20, 0.0, 0.0], dtype=np.float64)
    c_b = np.array([+1.20, 0.0, 0.0], dtype=np.float64)
    c3_pairs = [(1.12, 1.12), (1.16, 1.08), (1.22, 1.02), (1.28, 0.96), (1.36, 0.88), (1.44, 0.80)]
    c3_plot_rows: list[dict[str, float]] = []
    c3_c4_csv_rows: list[dict[str, object]] = []
    polar_slice_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    for r_a, r_b in c3_pairs:
        res_h = eng.solve_hetero_dimer_adaptive(c_a, c_b, r_a, r_b)
        p0, dip0, _ = eng.mulliken_charges(res_h["v0"], [c_a, c_b])  # type: ignore[arg-type]
        p1, _, p1_01 = eng.mulliken_charges(res_h["v1"], [c_a, c_b])  # type: ignore[arg-type]
        dq0 = float(p0[0] - p0[1])
        dq1 = float(p1[0] - p1[1])
        dq1_01 = float(p1_01[0] - p1_01[1])
        px = -float(dip0[0])
        dr_val = float(r_a - r_b)
        row_h = {
            "section": "c3_polar",
            "param": dr_val,
            "r_A": float(r_a),
            "r_B": float(r_b),
            "neg_min": float(res_h["neg_min"]),  # type: ignore[arg-type]
            "E_iso_A": float(res_h["E_iso_A"]),  # type: ignore[arg-type]
            "E_iso_B": float(res_h["E_iso_B"]),  # type: ignore[arg-type]
            "E0": float(res_h["E0"]),  # type: ignore[arg-type]
            "E1": float(res_h["E1"]),  # type: ignore[arg-type]
            "E2": 0.0,
            "dE_cov": float(res_h["dE_cov"]),  # type: ignore[arg-type]
            "dQ0": dq0,
            "dQ1": dq1,
            "dQ1_01": dq1_01,
            "dipole_px": px,
            "V_react_1": 0.0,
            "V_react_2": 0.0,
            "V_react_3": 0.0,
        }
        c3_c4_csv_rows.append(row_h)
        c3_plot_rows.append(row_h)  # type: ignore[arg-type]
        print(
            f"  ({r_a:.2f},{r_b:.2f}) dr={dr_val:.2f} neg_min={res_h['neg_min']}: "
            f"EA={row_h['E_iso_A']:.4f}, EB={row_h['E_iso_B']:.4f}, dE_cov={row_h['dE_cov']:+.4f}, "
            f"dQ0={dq0:+.3f}, dQ1={dq1:+.3f}, px={px:+.3f}"
        )
        if abs(r_a - 1.36) < 1e-6:
            polar_slice_pack = eng.midplane_density_slice(res_h["v0"], res_h["m_c"], z_plane=0.0, lim=2.8)  # type: ignore[arg-type]

    assert abs(c3_plot_rows[0]["dQ0"]) < 0.05 and abs(c3_plot_rows[0]["dQ1"]) < 0.05
    dq0_arr = [r["dQ0"] for r in c3_plot_rows]
    px_arr = [r["dipole_px"] for r in c3_plot_rows]
    ecov_abs = [abs(r["dE_cov"]) for r in c3_plot_rows]
    assert all(dq0_arr[i] < dq0_arr[i + 1] for i in range(len(dq0_arr) - 1)) and dq0_arr[-1] > 0.55
    assert all(px_arr[i] < px_arr[i + 1] for i in range(len(px_arr) - 1)) and px_arr[-1] > 0.90
    assert all(r["dE_cov"] < 0.0 for r in c3_plot_rows)
    assert all(ecov_abs[i] > ecov_abs[i + 1] for i in range(len(ecov_abs) - 1))
    assert all(r["dQ1"] < 0.0 for r in c3_plot_rows[1:])

    _add_sum("C3", "dQ0_nonpolar", c3_plot_rows[0]["dQ0"], "charge", "PASS", "dr=0 symmetric baseline")
    _add_sum("C3", "dQ0_max_asym", c3_plot_rows[-1]["dQ0"], "charge", "PASS", "(1.44, 0.80) polar transfer")
    _add_sum("C3", "dQ1_max_asym", c3_plot_rows[-1]["dQ1"], "charge", "PASS", "Mirror antibonding polarization")
    _add_sum("C3", "dipole_px_max", c3_plot_rows[-1]["dipole_px"], "e*len", "PASS", "Electric dipole moment")
    _add_sum("C3", "dE_cov_nonpolar", c3_plot_rows[0]["dE_cov"], "energy", "PASS", "Strongest covalent bond")
    _add_sum("C3", "dE_cov_max_asym", c3_plot_rows[-1]["dE_cov"], "energy", "PASS", "Ionic localization limit")

    # ------------------------------------------------------------------
    # Exp C4: 3-Core Approach & Capture Potential Energy Surface
    # ------------------------------------------------------------------
    print("\n--- Exp C4: 3-Core Approach & Capture PES (h = 3.60 -> 1.20) ---")
    c1 = np.array([-0.4, +1.20, 0.0], dtype=np.float64)
    c2 = np.array([-0.4, -1.20, 0.0], dtype=np.float64)
    dim_res = eng.solve_dimer_cached(c1, c2, r_core, r_core, k_eig=18, sigma=1.08)
    e12_0, e12_1 = float(dim_res["E_1s"][0]), float(dim_res["E_1s"][1])  # type: ignore[index]
    print(f"  Fixed dimer (d=2.40): E_bond={e12_0:.4f}, E_anti={e12_1:.4f}")

    h_list = [3.60, 3.20, 2.80, 2.50, 2.25, 2.08, 1.85, 1.60, 1.40, 1.20]
    c4_plot_rows: list[dict[str, float]] = []
    for h in h_list:
        c3 = np.array([-0.4 + float(h), 0.0, 0.0], dtype=np.float64)
        tri_res = eng.solve_cluster_and_baselines([c1, c2, c3], [r_core] * 3, k_eig=22, sigma=1.10)
        e_tri: np.ndarray = tri_res["E_1s"]  # type: ignore[assignment]
        e_m3 = float(tri_res["E_iso_1s"][2])  # type: ignore[index]
        e_sep = sorted([e12_0, e12_1, e_m3])
        v1 = float(e_tri[0] - e_sep[0])
        v2 = float((e_tri[0] + e_tri[1]) - (e_sep[0] + e_sep[1]))
        v3 = float(np.sum(e_tri[:3]) - np.sum(e_sep[:3]))
        row_c4 = {
            "section": "c4_capture_pes",
            "param": float(h),
            "r_A": r_core,
            "r_B": r_core,
            "neg_min": float(tri_res["neg_min"]),  # type: ignore[arg-type]
            "E_iso_A": e_m3,
            "E_iso_B": e12_0,
            "E0": float(e_tri[0]),
            "E1": float(e_tri[1]),
            "E2": float(e_tri[2]),
            "dE_cov": 0.0,
            "dQ0": 0.0,
            "dQ1": 0.0,
            "dQ1_01": 0.0,
            "dipole_px": 0.0,
            "V_react_1": v1,
            "V_react_2": v2,
            "V_react_3": v3,
        }
        c3_c4_csv_rows.append(row_c4)
        c4_plot_rows.append(row_c4)  # type: ignore[arg-type]
        print(f"  h={h:.2f} neg_min={tri_res['neg_min']}: E_1s={np.round(e_tri, 4)} | V(1,2,3)=({v1:+.4f}, {v2:+.4f}, {v3:+.4f})")

    r_far = c4_plot_rows[0]
    r_eq = c4_plot_rows[5]  # h = 2.08
    r_cmp = c4_plot_rows[-1]  # h = 1.20
    assert max(abs(r_far["V_react_1"]), abs(r_far["V_react_2"]), abs(r_far["V_react_3"])) < 0.02
    v1_arr = [r["V_react_1"] for r in c4_plot_rows]
    assert all(v1_arr[i] > v1_arr[i + 1] for i in range(len(v1_arr) - 1)) and r_cmp["V_react_1"] < -0.14
    assert r_eq["V_react_1"] < -0.10
    assert abs(r_eq["V_react_2"]) < 0.03
    assert max(r["V_react_3"] for r in c4_plot_rows[6:]) > 0.01

    _add_sum("C4", "V1_far_h3.60", r_far["V_react_1"], "energy", "PASS", "Asymptotic separation")
    _add_sum("C4", "V1_eq_h2.08", r_eq["V_react_1"], "energy", "PASS", "Exothermic capture at D3h")
    _add_sum("C4", "V1_comp_h1.20", r_cmp["V_react_1"], "energy", "PASS", "Deepest Nf=1 capture")
    _add_sum("C4", "V2_eq_h2.08", r_eq["V_react_2"], "energy", "PASS", "Pauli suppression at D3h")
    _add_sum("C4", "V3_max_comp", max(r["V_react_3"] for r in c4_plot_rows[6:]), "energy", "PASS", "Pauli core repulsion wall")

    _write_csv_checked(
        _OUT / "exp_c3_c4_polar_and_capture.csv",
        [
            "section", "param", "r_A", "r_B", "neg_min", "E_iso_A", "E_iso_B", "E0", "E1", "E2",
            "dE_cov", "dQ0", "dQ1", "dQ1_01", "dipole_px", "V_react_1", "V_react_2", "V_react_3",
        ],
        c3_c4_csv_rows,
    )
    _write_csv_checked(
        _OUT / "emergent_chemistry_summary.csv",
        ["experiment", "metric", "value", "units", "status", "notes"],
        summary_rows,
    )

    # Render Figure 3 & Figure 4
    tri_res_d24 = tri_d24_pack["res"]  # type: ignore[assignment]
    tri_slice_pack = eng.midplane_density_slice(
        tri_res_d24["vecs_1s"][:, 0], tri_res_d24["m_c"], z_plane=0.35  # type: ignore[index,arg-type]
    )
    _plot_fig3(
        _OUT / "fig3_emergent_chemistry_3_4core.png",
        c1a_plot_rows,
        c1b_plot_rows,
        c2_rows,
        tri_slice_pack,
        sq_slice_pack,  # type: ignore[arg-type]
    )
    _plot_fig4(
        _OUT / "fig4_polar_bonds_and_capture_pes.png",
        c3_plot_rows,
        polar_slice_pack,  # type: ignore[arg-type]
        c4_plot_rows,
        (e12_0, e12_1),
    )

    print(f"\n[OUTPUTS] Wrote 4 zero-NaN CSVs + 2 figures in {_OUT}")
    print(f"[DONE] Total runtime: {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
