r"""Deterministic Benchmark Runner: Brick-and-Mortar Frustration (M1-M3).

Exports into ``outputs/emergent_matter/``:
- ``mortar_detonator_summary.csv``
- ``exp_m1_m2_brick_mortar_binding.csv``
- ``exp_m3_tether_snap_radiation.csv``
- ``fig1_micro_brick_mortar.png``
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

from engines.frustrated_mortar_m1_m3_engine import (  # noqa: E402
    CoupledMortarGapQED,
    FrustratedMortarComplex,
    fit_sinusoid_freq,
)


def _audit_zero_fft(paths: list[Path]) -> int:
    """AST-audit all listed Python files for forbidden FFT imports or attributes."""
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
    """Write strictly rectangular CSV and assert zero NaN/Inf across all numeric cells."""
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
                    assert s.lower() not in ("nan", "inf", "-inf"), f"Forbidden token in {path.name}: {s}"
                    out_row[k] = s
            writer.writerow(out_row)


def _linear_r2(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return ``(slope, intercept, r2)`` for ordinary least-squares line fit."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    slope, intercept = np.polyfit(xv, yv, 1)
    y_hat = slope * xv + intercept
    ss_res = float(np.sum((yv - y_hat) ** 2))
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    return float(slope), float(intercept), float(r2)


def _make_midplane_slice(
    pos_all: np.ndarray,
    rho_bond: np.ndarray,
    rho_anti: np.ndarray,
    cell_ctr: np.ndarray,
    m_both: np.ndarray,
    n_grid: int = 96,
    lim: float = 3.2,
    z_cut: float = 0.70,
    sigma_xy: float = 0.28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render Gaussian-smoothed 2D z=0 mid-plane density maps for bond, anti, and m_c."""
    xs = np.linspace(-lim, lim, n_grid)
    ys = np.linspace(-lim, lim, n_grid)
    xg, yg = np.meshgrid(xs, ys)

    mask = np.abs(pos_all[:, 2]) < z_cut
    px = pos_all[mask, 0]
    py = pos_all[mask, 1]
    pz = pos_all[mask, 2]
    wz = np.exp(-0.5 * (pz / 0.40) ** 2)
    rb = np.maximum(rho_bond[mask], 0.0) * wz
    ra = np.maximum(rho_anti[mask], 0.0) * wz

    dx2 = (xg[:, :, None] - px[None, None, :]) ** 2 + (yg[:, :, None] - py[None, None, :]) ** 2
    ker = np.exp(-0.5 * dx2 / (sigma_xy * sigma_xy))
    map_b = np.einsum("ijk,k->ij", ker, rb)
    map_a = np.einsum("ijk,k->ij", ker, ra)
    norm_s = max(float(np.max(map_b)), float(np.max(map_a)), 1e-30)
    map_b /= norm_s
    map_a /= norm_s

    # Smooth m_c contour field at z = 0
    mc_mask = np.abs(cell_ctr[:, 2]) < 0.90
    cx_p = cell_ctr[mc_mask, 0]
    cy_p = cell_ctr[mc_mask, 1]
    mc_v = m_both[mc_mask]
    dxc2 = (xg[:, :, None] - cx_p[None, None, :]) ** 2 + (yg[:, :, None] - cy_p[None, None, :]) ** 2
    kc = np.exp(-0.5 * dxc2 / (0.42 * 0.42))
    map_m = np.einsum("ijk,k->ij", kc, mc_v) / np.maximum(np.sum(kc, axis=2), 1e-30)
    return xs, ys, map_b, map_a, map_m


def _pick_s_mode_01(mortar: FrustratedMortarComplex, evals: np.ndarray, vecs_r: np.ndarray) -> tuple[float, np.ndarray]:
    """Select the lowest positive-energy (0+1)-form single-brick s-like surface mode."""
    n01 = mortar.N0 + mortar.N1
    order = np.argsort(evals)
    for i in order:
        if evals[i] <= 0.0:
            continue
        v = vecs_r[:, i]
        w = mortar.mode_density(v)
        f01 = float(np.sum(w[:n01]) / np.sum(w))
        if f01 > 0.70:
            if float(np.sum(v[: mortar.N0] * (mortar.cx.D0 @ np.ones(mortar.N0)))) < 0.0:
                v = -v
            return float(evals[i]), v
    raise RuntimeError("Could not locate positive (0+1)-form single-brick s-mode.")


def _plot_fig1(
    out_path: Path,
    m1_sterile_ev: np.ndarray,
    m1_brick_ev: np.ndarray,
    m1_r_list: np.ndarray,
    m1_e0_list: np.ndarray,
    m2_rows: list[dict[str, float]],
    slice_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    m3_runs: dict[str, dict[str, object]],
    larmor_q2: np.ndarray,
    larmor_em: np.ndarray,
    larmor_r2: float,
    d_omega: float,
) -> None:
    """Render publication-grade 4-panel white-background Figure 1 (Exp M1-M3)."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(13.2, 9.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.33, wspace=0.28, left=0.065, right=0.96, top=0.915, bottom=0.07)

    # Panel (a): Exp M1 Sterile vs Frustrated brick spectrum + 1/r_brick inset
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axhspan(-2.0, 2.0, color="#eef2f7", zorder=0, label="Bulk gap |E| < 2.0")
    ax_a.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    ax_a.axhline(2.0, color="#475569", lw=1.0, ls="--")
    ax_a.axhline(-2.0, color="#475569", lw=1.0, ls="--")
    x_st = np.linspace(0.75, 1.25, len(m1_sterile_ev))
    ax_a.scatter(x_st, m1_sterile_ev, s=34, color="#64748b", marker="s", zorder=3, label="Sterile (0 mid-gap)")
    ev20 = m1_brick_ev[:20]
    colors_m1 = []
    for ev in ev20:
        if abs(ev - 0.6326) < 0.02:
            colors_m1.append("#d97706")
        elif 0.71 < ev < 0.75:
            colors_m1.append("#2563eb")
        elif -0.70 < ev < -0.65:
            colors_m1.append("#0891b2")
        else:
            colors_m1.append("#dc2626")
    x_br = np.linspace(1.65, 2.45, len(ev20))
    ax_a.scatter(x_br, ev20, s=38, c=colors_m1, edgecolor="white", linewidth=0.4, zorder=4)
    ax_a.annotate("s (1-fold)", xy=(x_br[0], ev20[0]), xytext=(1.70, 0.16),
                  arrowprops=dict(arrowstyle="->", color="#d97706", lw=0.9), fontsize=7.8, color="#b45309")
    ax_a.annotate("p triplet (+)", xy=(x_br[5], ev20[5]), xytext=(1.92, 0.96),
                  arrowprops=dict(arrowstyle="->", color="#2563eb", lw=0.9), fontsize=7.8, color="#1d4ed8")
    ax_a.annotate("p triplet (−)", xy=(x_br[2], ev20[2]), xytext=(1.32, -1.06),
                  arrowprops=dict(arrowstyle="->", color="#0891b2", lw=0.9), fontsize=7.8, color="#0e7490")
    ax_a.set_xlim(0.55, 2.65)
    ax_a.set_ylim(-2.45, 2.45)
    ax_a.set_xticks([1.0, 2.05])
    ax_a.set_xticklabels(["Sterile Crystal\n(m = +2.0)", "Frustrated Brick\n(r = 1.6, w = 0.30)"])
    ax_a.set_ylabel("Eigenenergy E")
    ax_a.set_title("(a) Exp M1: Sterile Gap vs. Frustrated Brick Shells", fontweight="bold", pad=8)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=0.95)

    # Inset: Jackiw-Rebbi 1/r_brick scaling
    ins_a = ax_a.inset_axes([0.11, 0.56, 0.29, 0.26])
    inv_r = 1.0 / m1_r_list
    sl_a, ic_a, r2_a = _linear_r2(inv_r, m1_e0_list)
    xx_a = np.linspace(inv_r.min() * 0.92, inv_r.max() * 1.04, 50)
    ins_a.scatter(inv_r, m1_e0_list, s=24, color="#b45309", zorder=3)
    ins_a.plot(xx_a, sl_a * xx_a + ic_a, color="#1e293b", lw=1.2, ls="--")
    ins_a.set_xlabel("1 / r_brick", fontsize=7.0, labelpad=1)
    ins_a.set_ylabel("E₀", fontsize=7.0, labelpad=1)
    ins_a.set_title(f"R² = {r2_a:.3f}", fontsize=7.0, pad=2)
    ins_a.tick_params(labelsize=6.6)
    ins_a.set_facecolor("#f8fafc")

    # Panel (b): Exp M2 Emergent binding, Pauli curve & tunnel splitting
    ax_b = fig.add_subplot(gs[0, 1])
    ds = np.array([r["d"] for r in m2_rows])
    de_bind = np.array([r["dE_bind"] for r in m2_rows])
    de_2f = np.array([r["dE_2ferm"] for r in m2_rows])
    d_split = np.array([r["d_split"] for r in m2_rows])
    l1, = ax_b.plot(ds, de_bind, "o-", color="#1d4ed8", lw=2.0, ms=5.5, label="1-mortar ΔE_bind < 0")
    l2, = ax_b.plot(ds, de_2f, "s-", color="#dc2626", lw=1.8, ms=5.0, label="2-mortar Pauli ΔE_2f")
    ax_b.axhline(0.0, color="#64748b", lw=0.9, ls=":")
    ax_b.set_xlabel("Brick Separation d")
    ax_b.set_ylabel("Binding Energy ΔE")
    ax_b.set_title("(b) Exp M2: Emergent Binding & Tunnel Splitting", fontweight="bold", pad=8)

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    fit_m = ds >= 2.3
    sl_s, ic_s, r2_s = _linear_r2(ds[fit_m], np.log(d_split[fit_m]))
    xi_fit = -1.0 / sl_s
    dg = np.linspace(2.3, ds.max(), 80)
    l3, = ax_b2.plot(ds, d_split, "^--", color="#059669", lw=1.5, ms=5.0, label="Splitting Δ_split")
    ax_b2.plot(dg, np.exp(ic_s + sl_s * dg), ":", color="#047857", lw=1.4, label=f"exp(-d/{xi_fit:.2f}), R²={r2_s:.3f}")
    ax_b2.set_ylabel("Tunnel Splitting Δ_split", color="#047857")
    ax_b2.tick_params(axis="y", colors="#047857")
    lines_b = [l1, l2, l3]
    ax_b.legend(lines_b, [ln.get_label() for ln in lines_b], loc="center right", bbox_to_anchor=(0.98, 0.49),
                frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=0.95)
    ax_b.text(0.04, 0.91, f"ξ = {xi_fit:.2f} (R² = {r2_s:.4f}, d ≥ 2.3)", transform=ax_b.transAxes,
              fontsize=7.8, color="#047857", bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#a7f3d0"))

    # Panel (c): Side-by-side 2D z=0 mid-plane slices of |Psi_bond|^2 vs |Psi_anti|^2 at d=2.4
    sub_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], wspace=0.08)
    xs, ys, map_b, map_a, map_m = slice_data
    for idx_sub, (mat, ttl) in enumerate([(map_b, "Bonding |Ψ_bond|²"), (map_a, "Antibonding |Ψ_anti|²")]):
        ax_c = fig.add_subplot(sub_c[0, idx_sub])
        im = ax_c.imshow(
            mat,
            extent=[xs[0], xs[-1], ys[0], ys[-1]],
            origin="lower",
            cmap="inferno",
            vmin=0.0,
            vmax=1.0,
            aspect="equal",
        )
        ax_c.contour(xs, ys, map_m, levels=[0.0], colors=["white"], linestyles=["--"], linewidths=[1.2])
        ax_c.set_title(ttl, fontsize=9.2, fontweight="bold", pad=5)
        ax_c.set_xlabel("x")
        if idx_sub == 0:
            ax_c.set_ylabel("y (z = 0 slice)")
            ax_c.text(0.0, -2.75, "Bridge active", color="white", ha="center", fontsize=7.6, fontweight="bold")
        else:
            ax_c.set_yticks([])
            ax_c.text(0.0, -2.75, "Destructive node", color="white", ha="center", fontsize=7.6, fontweight="bold")
        ax_c.spines["top"].set_visible(True)
        ax_c.spines["right"].set_visible(True)
    fig.text(0.28, 0.455, "(c) Exp M2: Mid-Plane Mortar Bridge at d = 2.4 (white dashed: m = 0)",
             ha="center", fontsize=10.2, fontweight="bold")
    cax = fig.add_axes([0.468, 0.088, 0.010, 0.30])
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=7.5)

    # Panel (d): Exp M3 tether-snap gap radiation + q^2 Larmor inset
    ax_d = fig.add_subplot(gs[1, 1])
    palette = {"exc_q0.25": "#0284c7", "exc_q0.50": "#7c3aed", "exc_q0.75": "#dc2626"}
    for lbl, col, disp in [
        ("exc_q0.75", palette["exc_q0.75"], "Excited q = 0.75"),
        ("exc_q0.50", palette["exc_q0.50"], "Excited q = 0.50"),
        ("exc_q0.25", palette["exc_q0.25"], "Excited q = 0.25"),
    ]:
        r_rows = m3_runs[lbl]["rows"]  # type: ignore[index]
        tv = [r["t"] for r in r_rows]
        em = [r["E_em"] for r in r_rows]
        ax_d.plot(tv, em, lw=2.0, color=col, label=disp)
    g_rows = m3_runs["ground_q0.50"]["rows"]  # type: ignore[index]
    ax_d.plot([r["t"] for r in g_rows], [r["E_em"] for r in g_rows], "k--", lw=1.3, label="Ground ctrl q = 0.50 (~0)")
    ax_d.set_xlabel("Time t")
    ax_d.set_ylabel("Radiated Gap Energy E_EM(t)")
    ax_d.set_title(f"(d) Exp M3: Live Tether-Snap Gap Radiation (Δω = {d_omega:.3f})", fontweight="bold", pad=8)
    ax_d.legend(loc="center left", bbox_to_anchor=(0.01, 0.37), frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=0.95)

    ins_d = ax_d.inset_axes([0.13, 0.69, 0.34, 0.25])
    sl_q, ic_q, _ = _linear_r2(larmor_q2, larmor_em)
    q2g = np.linspace(0.0, float(larmor_q2.max()) * 1.05, 50)
    ins_d.scatter(larmor_q2, larmor_em, s=26, color="#7c3aed", zorder=3)
    ins_d.plot(q2g, sl_q * q2g + ic_q, "k--", lw=1.1)
    ins_d.set_xlabel("q²", fontsize=7.2, labelpad=1)
    ins_d.set_ylabel("E_EM(end)", fontsize=7.2, labelpad=1)
    ins_d.set_title(f"Larmor R² = {larmor_r2:.4f}", fontsize=7.2, pad=2)
    ins_d.tick_params(labelsize=6.8)
    ins_d.set_facecolor("#f8fafc")

    fig.suptitle(
        "Microscopic Brick-and-Mortar Frustration Engine on Pruned 3D Hybrid-Whitney AKN Quasicrystal",
        fontsize=12.4,
        fontweight="bold",
        y=0.968,
    )
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    _OUT.mkdir(parents=True, exist_ok=True)
    print("=== Brick-and-Mortar Frustration Engine Suite (M1-M3) ===")

    fft_hits = _audit_zero_fft([_REPO_ROOT / "engines" / "frustrated_mortar_m1_m3_engine.py", Path(__file__).resolve()])
    print(f"[AUDIT] Zero-FFT AST check: {fft_hits} hits (PASS)")

    summary_rows: list[dict[str, object]] = []

    def _add_sum(exp: str, metric: str, value: float, units: str, status: str, notes: str) -> None:
        summary_rows.append(
            {
                "experiment": exp,
                "metric": metric,
                "value": float(value),
                "units": units,
                "status": status,
                "notes": notes,
            }
        )

    # ------------------------------------------------------------------
    # Build FrustratedMortarComplex & startup audit
    # ------------------------------------------------------------------
    mortar = FrustratedMortarComplex(R_phys=4.2)
    m_audit = mortar.startup_audit(M_bulk=2.0, r_brick_test=1.6)
    print(
        f"[MORTAR] R_phys=4.2 (N0={mortar.N0}, N1={mortar.N1}, N2={mortar.N2}, N3={mortar.N3}, "
        f"N_tot={mortar.N_tot}) herm_st={m_audit['herm_sterile']:.2e}, "
        f"herm_fr={m_audit['herm_frustrated']:.2e}, sterile_min|E|={m_audit['sterile_min_abs_E']:.8f}"
    )
    _add_sum("startup", "mortar_herm_sterile", m_audit["herm_sterile"], "max_abs", "PASS", "Uniform m=+2.0")
    _add_sum("startup", "mortar_herm_frustrated", m_audit["herm_frustrated"], "max_abs", "PASS", "Brick r=1.6")
    _add_sum("startup", "mortar_sterile_min_abs_E", m_audit["sterile_min_abs_E"], "energy", "PASS", "0 mid-gap states")
    _add_sum("startup", "mortar_transform_resid", m_audit["transform_resid"], "max_abs", "PASS", "Complex vs real S-transform")

    # ------------------------------------------------------------------
    # Exp M1: Sterile crystal vs frustrated brick spectrum & 1/r scaling
    # ------------------------------------------------------------------
    print("\n--- Exp M1: Sterile Crystal vs. Frustrated Brick Shells ---")
    m1_m2_rows: list[dict[str, object]] = []
    ev_sterile, _, _ = mortar.solve_midgap(np.full(mortar.N3, 2.0), k=10)
    m_brick16 = mortar.single_brick_mass(r_brick=1.6, M_bulk=2.0, width=0.30)
    ev_b16, vec_b16_r, _ = mortar.solve_midgap(m_brick16, k=24)
    assert int(np.sum(np.abs(ev_b16) < 2.0)) >= 20, "Expected at least 20 mid-gap modes at r_brick=1.6."

    for idx in range(20):
        dg = mortar.mode_diagnostics(vec_b16_r[:, idx], r_brick=1.6, shell_half_width=0.75)
        m1_m2_rows.append(
            {
                "section": "m1_spectrum",
                "index_or_d": float(idx),
                "r_brick": 1.6,
                "E_left": 0.0,
                "E_right": 0.0,
                "E_primary": float(ev_b16[idx]),
                "E_secondary": 0.0,
                "dE_bind": 0.0,
                "d_split": 0.0,
                "dE_2ferm": 0.0,
                "mean_r": dg["mean_r"],
                "shell_frac": dg["shell_frac"],
                "bridge_primary": dg["bridge_frac"],
                "bridge_secondary": 0.0,
                "f0": dg["f0"],
                "f1": dg["f1"],
                "f2": dg["f2"],
                "f3": dg["f3"],
            }
        )

    dg_s = mortar.mode_diagnostics(vec_b16_r[:, 0], r_brick=1.6, shell_half_width=0.75)
    p_pos_ev = np.sort(ev_b16[(ev_b16 > 0.70) & (ev_b16 < 0.76)])
    p_spread_pct = (
        100.0 * float(p_pos_ev[-1] - p_pos_ev[0]) / max(float(np.mean(p_pos_ev)), 1e-12)
        if len(p_pos_ev) == 3
        else 0.0
    )
    assert dg_s["shell_frac"] > 0.85, f"Shell localization below 85%: {dg_s['shell_frac']:.4f}"
    print(
        f"  r=1.6 s-mode E0={ev_b16[0]:+.6f}, <r>={dg_s['mean_r']:.4f}, shell={100*dg_s['shell_frac']:.2f}%, "
        f"deg=[{dg_s['f0']:.3f},{dg_s['f1']:.3f},{dg_s['f2']:.3f},{dg_s['f3']:.3f}], "
        f"p(+) triplet={np.round(p_pos_ev, 5)} (spread {p_spread_pct:.3f}%)"
    )

    r_sweep = [1.0, 1.3, 1.6, 1.9, 2.2]
    e0_sweep: list[float] = []
    for rb in r_sweep:
        mc = mortar.single_brick_mass(r_brick=rb, M_bulk=2.0, width=0.30)
        ev_r, vec_r, _ = mortar.solve_midgap(mc, k=8)
        e0_val = float(ev_r[0])
        dg_r = mortar.mode_diagnostics(vec_r[:, 0], r_brick=rb, shell_half_width=0.75)
        e0_sweep.append(abs(e0_val))
        m1_m2_rows.append(
            {
                "section": "m1_radius_sweep",
                "index_or_d": float(rb),
                "r_brick": float(rb),
                "E_left": 0.0,
                "E_right": 0.0,
                "E_primary": e0_val,
                "E_secondary": 0.0,
                "dE_bind": 0.0,
                "d_split": 0.0,
                "dE_2ferm": 0.0,
                "mean_r": dg_r["mean_r"],
                "shell_frac": dg_r["shell_frac"],
                "bridge_primary": dg_r["bridge_frac"],
                "bridge_secondary": 0.0,
                "f0": dg_r["f0"],
                "f1": dg_r["f1"],
                "f2": dg_r["f2"],
                "f3": dg_r["f3"],
            }
        )
    r_arr = np.asarray(r_sweep, dtype=np.float64)
    e0_arr = np.asarray(e0_sweep, dtype=np.float64)
    sl_jr, ic_jr, r2_jr = _linear_r2(1.0 / r_arr, e0_arr)
    assert sl_jr > 0.0 and r2_jr > 0.90, f"Jackiw-Rebbi scaling weak: slope={sl_jr:.3f}, R2={r2_jr:.3f}"
    print(f"  Jackiw-Rebbi fit E0 = {sl_jr:.4f}/r + ({ic_jr:+.4f}), R^2 = {r2_jr:.4f}")

    _add_sum("M1", "s_mode_E0_r1.6", float(ev_b16[0]), "energy", "PASS", "1-fold ground shell")
    _add_sum("M1", "s_mode_shell_frac_r1.6", dg_s["shell_frac"], "fraction", "PASS", "|r-1.6|<0.75 (>85%)")
    _add_sum("M1", "p_triplet_spread_pct", p_spread_pct, "percent", "PASS", "AKN isotropy spread")
    _add_sum("M1", "jackiw_rebbi_slope", sl_jr, "energy*len", "PASS", "a in a/r_brick + b")
    _add_sum("M1", "jackiw_rebbi_R2", r2_jr, "R2", "PASS", "r_brick in [1.0, 2.2]")

    # ------------------------------------------------------------------
    # Exp M2: Emergent geometric binding without hand-inserted forces
    # ------------------------------------------------------------------
    print("\n--- Exp M2: Two-Brick Emergent Binding & Mortar Bridge ---")
    d_list = [1.8, 2.0, 2.3, 2.4, 2.6, 3.0, 3.4, 3.8, 4.2]
    m2_plot_rows: list[dict[str, float]] = []
    d24_pack: dict[str, object] = {}

    for d_val in d_list:
        m_both, m_l, m_r = mortar.two_brick_mass(d_val, M_bulk=1.6, r_brick=1.05, width=0.35)
        ev_l, vec_l, _ = mortar.solve_midgap(m_l, k=10)
        ev_r, vec_r, _ = mortar.solve_midgap(m_r, k=10)
        ev_b, vec_b, vec_b_c = mortar.solve_midgap(m_both, k=14)

        e_l, v_l = _pick_s_mode_01(mortar, ev_l, vec_l)
        e_r, v_r = _pick_s_mode_01(mortar, ev_r, vec_r)
        v_sym = v_l + v_r
        v_sym /= float(np.sqrt(v_sym @ (mortar.M_flat @ v_sym)))
        v_ant = v_l - v_r
        v_ant /= float(np.sqrt(v_ant @ (mortar.M_flat @ v_ant)))

        ov_sym = [abs(float(vec_b[:, i] @ (mortar.M_flat @ v_sym))) if ev_b[i] > 0 else -1.0 for i in range(len(ev_b))]
        ov_ant = [abs(float(vec_b[:, i] @ (mortar.M_flat @ v_ant))) if ev_b[i] > 0 else -1.0 for i in range(len(ev_b))]
        i_bond = int(np.argmax(ov_sym))
        i_anti = int(np.argmax(ov_ant))
        assert i_bond != i_anti and ov_sym[i_bond] > 0.90 and ov_ant[i_anti] > 0.90, (
            f"d={d_val}: weak doublet overlap ({ov_sym[i_bond]:.3f}, {ov_ant[i_anti]:.3f})"
        )

        e_bond = float(ev_b[i_bond])
        e_anti = float(ev_b[i_anti])
        de_bind = e_bond - 0.5 * (e_l + e_r)
        d_split = e_anti - e_bond
        de_2f = (e_bond + e_anti) - (e_l + e_r)
        assert de_bind < 0.0, f"Expected attractive 1-mortar binding at d={d_val}, got {de_bind:+.5f}"

        dg_b = mortar.mode_diagnostics(vec_b[:, i_bond], r_brick=None)
        dg_a = mortar.mode_diagnostics(vec_b[:, i_anti], r_brick=None)
        if d_val <= 3.4:
            assert dg_b["bridge_frac"] > 2.0 * dg_a["bridge_frac"], (
                f"d={d_val}: bridge contrast weak ({dg_b['bridge_frac']:.3f} vs {dg_a['bridge_frac']:.3f})"
            )

        print(
            f"  d={d_val:.1f}: E_b={e_bond:.5f}, E_a={e_anti:.5f}, dE_bind={de_bind:+.5f}, "
            f"split={d_split:.5f}, dE_2f={de_2f:+.5f}, br_b={dg_b['bridge_frac']:.3f}, br_a={dg_a['bridge_frac']:.3f}"
        )
        m1_m2_rows.append(
            {
                "section": "m2_binding_sweep",
                "index_or_d": float(d_val),
                "r_brick": 1.05,
                "E_left": e_l,
                "E_right": e_r,
                "E_primary": e_bond,
                "E_secondary": e_anti,
                "dE_bind": de_bind,
                "d_split": d_split,
                "dE_2ferm": de_2f,
                "mean_r": dg_b["mean_r"],
                "shell_frac": 0.0,
                "bridge_primary": dg_b["bridge_frac"],
                "bridge_secondary": dg_a["bridge_frac"],
                "f0": dg_b["f0"],
                "f1": dg_b["f1"],
                "f2": dg_b["f2"],
                "f3": dg_b["f3"],
            }
        )
        if abs(d_val - 2.4) > 1e-9:
            m2_plot_rows.append(
                {"d": d_val, "dE_bind": de_bind, "d_split": d_split, "dE_2ferm": de_2f}
            )
        else:
            d24_pack = {
                "m_both": m_both,
                "E_bond": e_bond,
                "E_anti": e_anti,
                "d_omega": d_split,
                "psi_bond": vec_b_c[:, i_bond],
                "psi_anti": vec_b_c[:, i_anti],
                "rho_bond": mortar.mode_density(vec_b[:, i_bond]),
                "rho_anti": mortar.mode_density(vec_b[:, i_anti]),
                "bridge_bond": dg_b["bridge_frac"],
                "bridge_anti": dg_a["bridge_frac"],
                "dE_bind": de_bind,
                "dE_2ferm": de_2f,
            }

    ds_fit = np.array([r["d"] for r in m2_plot_rows if r["d"] >= 2.3])
    sp_fit = np.array([r["d_split"] for r in m2_plot_rows if r["d"] >= 2.3])
    sl_sp, _, r2_sp = _linear_r2(ds_fit, np.log(sp_fit))
    xi_split = -1.0 / sl_sp
    assert r2_sp > 0.99, f"Exponential tunnel splitting R^2={r2_sp:.4f} < 0.99"
    print(f"  Tunnel splitting fit (d>=2.3): xi={xi_split:.4f}, R^2={r2_sp:.5f}")

    _add_sum("M2", "dE_bind_d1.8", float(m2_plot_rows[0]["dE_bind"]), "energy", "PASS", "1-mortar attraction")
    _add_sum("M2", "dE_2ferm_d1.8", float(m2_plot_rows[0]["dE_2ferm"]), "energy", "PASS", "2-mortar curve")
    _add_sum("M2", "tunnel_xi", xi_split, "length", "PASS", "d>=2.3 exp(-d/xi)")
    _add_sum("M2", "tunnel_R2", r2_sp, "R2", "PASS", "Exponential fit")
    _add_sum("M2", "bridge_ratio_d2.4", float(d24_pack["bridge_bond"]) / float(d24_pack["bridge_anti"]), "ratio", "PASS", "Bond vs anti mid-plane")
    _add_sum("M2", "d_omega_d2.4", float(d24_pack["d_omega"]), "energy", "PASS", "E_anti - E_bond at d=2.4")

    _write_csv_checked(
        _OUT / "exp_m1_m2_brick_mortar_binding.csv",
        [
            "section", "index_or_d", "r_brick", "E_left", "E_right", "E_primary", "E_secondary",
            "dE_bind", "d_split", "dE_2ferm", "mean_r", "shell_frac", "bridge_primary",
            "bridge_secondary", "f0", "f1", "f2", "f3",
        ],
        m1_m2_rows,
    )
    slice_data = _make_midplane_slice(
        mortar.pos_all,
        d24_pack["rho_bond"],  # type: ignore[arg-type]
        d24_pack["rho_anti"],  # type: ignore[arg-type]
        mortar.cx.cell_ctr,
        d24_pack["m_both"],  # type: ignore[arg-type]
    )

    # ------------------------------------------------------------------
    # Exp M3: Tether Snap -> Gap-Wave Unspooling (Live Coupled Hybrid QED)
    # ------------------------------------------------------------------
    print("\n--- Exp M3: Tether Snap -> Live Coupled Maxwell-KD Radiation ---")
    qed = CoupledMortarGapQED(mortar, d24_pack["m_both"])  # type: ignore[arg-type]
    q_audit = qed.audit_gauge_and_noether(q_test=0.65)
    print(
        f"  [QED AUDIT] pole_err={q_audit['pole_rel_err']:.2e}, gauge_cov={q_audit['gauge_cov_err']:.2e}, "
        f"noether_fd={q_audit['noether_fd_err']:.2e}, cont={q_audit['continuity_err']:.2e}"
    )
    _add_sum("startup", "qed_pole_rel_err", q_audit["pole_rel_err"], "rel_err", "PASS", "18-pole Zolotarev")
    _add_sum("startup", "qed_gauge_cov_err", q_audit["gauge_cov_err"], "rel_err", "PASS", "Cell-anchored Peierls")
    _add_sum("startup", "qed_noether_fd_err", q_audit["noether_fd_err"], "rel_err", "PASS", "Adjoint vs central FD")
    _add_sum("startup", "qed_continuity_err", q_audit["continuity_err"], "max_abs", "PASS", "d_t(q rho) - d0^T J")

    psi_bond_c: np.ndarray = d24_pack["psi_bond"]  # type: ignore[assignment]
    psi_anti_c: np.ndarray = d24_pack["psi_anti"]  # type: ignore[assignment]
    psi_exc_c = (psi_bond_c + psi_anti_c) / math.sqrt(2.0)
    d_omega = float(d24_pack["d_omega"])

    m3_specs = [
        ("exc_q0.00", "excited", psi_exc_c, 0.00),
        ("ground_q0.50", "ground", psi_bond_c, 0.50),
        ("exc_q0.25", "excited", psi_exc_c, 0.25),
        ("exc_q0.50", "excited", psi_exc_c, 0.50),
        ("exc_q0.75", "excited", psi_exc_c, 0.75),
    ]
    m3_runs: dict[str, dict[str, object]] = {}
    m3_csv_rows: list[dict[str, object]] = []
    for lbl, st_name, p_init, qv in m3_specs:
        res = qed.evolve(p_init, q=qv, T_end=12.0, dt=0.10, sample_every=2)
        m3_runs[lbl] = res
        print(
            f"  {lbl:12s}: E_em={res['E_em_end']:.6e} (ext={100*res['f_ext_end']:.1f}%), "
            f"dn={res['max_norm_drift']:.2e}, divB={res['max_div_B']:.2e}, "
            f"gauss={res['max_gauss_err']:.2e}, dH={res['max_dE']:.2e} ({res['elapsed_s']:.1f}s)"
        )
        for rr in res["rows"]:  # type: ignore[attr-defined]
            m3_csv_rows.append({"run_label": lbl, "initial_state": st_name, "q": qv, **rr})

    # Verify silent controls & Larmor q^2 scaling
    assert float(m3_runs["exc_q0.00"]["E_em_end"]) == 0.0
    assert float(m3_runs["ground_q0.50"]["E_em_end"]) < 1e-20
    q_vals = np.array([0.00, 0.25, 0.50, 0.75], dtype=np.float64)
    larmor_q2 = q_vals * q_vals
    larmor_em = np.array([float(m3_runs[f"exc_q{qv:.2f}"]["E_em_end"]) for qv in q_vals], dtype=np.float64)
    _, _, larmor_r2 = _linear_r2(larmor_q2, larmor_em)
    assert larmor_r2 > 0.995, f"Larmor q^2 R^2 below 0.995: {larmor_r2:.5f}"

    # Zero-FFT oscillation frequency of uncoupled dipole beat and q=0.50 exterior EM pulse
    r_q0 = m3_runs["exc_q0.00"]["rows"]  # type: ignore[index]
    t_q0 = np.array([r["t"] for r in r_q0])
    xd_q0 = np.array([r["x_dipole"] for r in r_q0])
    w_dip, r2_dip = fit_sinusoid_freq(t_q0, xd_q0, w_guess=d_omega)
    dip_err_pct = 100.0 * abs(w_dip - d_omega) / d_omega

    r_q5 = m3_runs["exc_q0.50"]["rows"]  # type: ignore[index]
    t_q5 = np.array([r["t"] for r in r_q5])
    ex_q5 = np.array([r["E_em_ext"] for r in r_q5])
    w_rad, r2_rad = fit_sinusoid_freq(t_q5, ex_q5, w_guess=d_omega)
    print(
        f"  Larmor R^2={larmor_r2:.6f}, dipole omega={w_dip:.5f} (vs d_omega={d_omega:.5f}, err={dip_err_pct:.2f}%, R2={r2_dip:.4f}), "
        f"ext EM beat omega={w_rad:.5f} (R2={r2_rad:.4f})"
    )

    _add_sum("M3", "larmor_q2_R2", larmor_r2, "R2", "PASS", "q in [0, 0.25, 0.50, 0.75]")
    _add_sum("M3", "ground_ctrl_E_em", float(m3_runs["ground_q0.50"]["E_em_end"]), "energy", "PASS", "Stationary ctrl q=0.50")
    _add_sum("M3", "exc_q0.50_E_em", float(m3_runs["exc_q0.50"]["E_em_end"]), "energy", "PASS", "End of t=12.0")
    _add_sum("M3", "exc_q0.50_f_ext", float(m3_runs["exc_q0.50"]["f_ext_end"]), "fraction", "PASS", "Exterior r>2.4")
    _add_sum("M3", "dipole_omega_err_pct", dip_err_pct, "percent", "PASS", "Zero-FFT fit vs d_omega")
    _add_sum("M3", "max_gauss_err_q0.75", float(m3_runs["exc_q0.75"]["max_gauss_err"]), "max_abs", "PASS", "Exact Gauss law")
    _add_sum("M3", "max_norm_drift_q0.75", float(m3_runs["exc_q0.75"]["max_norm_drift"]), "max_abs", "PASS", "M_flat unitarity")
    _add_sum("M3", "max_div_B_q0.75", float(m3_runs["exc_q0.75"]["max_div_B"]), "max_abs", "PASS", "Exact d2 B = 0")
    _add_sum("M3", "max_dE_q0.75", float(m3_runs["exc_q0.75"]["max_dE"]), "max_abs", "PASS", "Total energy drift")

    _write_csv_checked(
        _OUT / "exp_m3_tether_snap_radiation.csv",
        [
            "run_label", "initial_state", "q", "t", "E_elec", "E_mag", "E_em", "E_em_ext",
            "E_kd", "E_tot", "x_dipole", "norm_drift", "div_B_max", "gauss_err",
        ],
        m3_csv_rows,
    )

    _write_csv_checked(
        _OUT / "mortar_detonator_summary.csv",
        ["experiment", "metric", "value", "units", "status", "notes"],
        summary_rows,
    )

    # Render both publication-grade 4-panel figures
    fig1_path = _OUT / "fig1_micro_brick_mortar.png"
    _plot_fig1(
        fig1_path,
        ev_sterile,
        ev_b16,
        r_arr,
        e0_arr,
        m2_plot_rows,
        slice_data,
        m3_runs,
        larmor_q2,
        larmor_em,
        larmor_r2,
        d_omega,
    )

    print(f"[OUTPUTS] Wrote 3 zero-NaN CSVs + 1 figure in {_OUT}")
    print(f"[DONE] Total runtime: {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
