"""Phase 3 headless verification: 6D -> 3D frustrated 12-face quasicrystal automaton & BI graph solver."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.constants import (
    BASE_FACE_FRACTION,
    BURKERT_PC_OVER_PCAP,
    FRUSTRATION_WEDGE_DEG,
    GAMMA_GEOM,
    KAPPA,
    N_FACES_PER_CELL,
    N_INTERNAL_SLOTS,
    THETA_DODECA_DEG,
)
from core.quasicrystal_6d3d import IcosahedralQuasicrystal6D3D
from engines.frustrated_12face_fsm import (
    Frustrated12FaceFSM,
    QuasicrystalGraphBornInfeldSolver,
    VALID_FRUSTRATED_RULES,
)


def run_experiment_3a(
    out_dir: Path,
) -> tuple[IcosahedralQuasicrystal6D3D, pd.DataFrame, dict[str, object]]:
    """Verify 6D -> 3D orthogonality, Rank-4 isotropy, dihedral frustration, cages, and phasons."""
    print("=" * 78)
    print("PHASE 3 VERIFICATION: FRUSTRATED 12-FACE DODECAHEDRAL QUASICRYSTAL (KAPPA = 50)")
    print("=" * 78)

    qc85 = IcosahedralQuasicrystal6D3D.build_patch(R_phys=8.5)
    audit = qc85.dihedral_frustration_audit()

    assert qc85.orth_err < 1e-14
    assert qc85.rank4_err < 1e-14
    assert qc85.bijection_ok
    assert abs(audit["theta_dodeca_deg"] - THETA_DODECA_DEG) < 1e-12
    assert abs(audit["frustration_wedge_deg"] - 10.30484647) < 1e-5
    assert abs(audit["gamma_geom"] - 0.9976056) < 1e-5

    int_mask = qc85.r_3d <= (qc85.R_phys - 1.5)
    deg = np.sum(qc85.nbr >= 0, axis=1)
    mean_int_deg = float(np.mean(deg[int_mask]))
    assert 5.85 <= mean_int_deg <= 6.15, f"Unexpected mean interior degree: {mean_int_deg}"

    worm_lens = qc85.worm_segment_lengths(axis=0, interior_margin=1.5)
    max_worm = int(np.max(worm_lens))
    mean_worm = float(np.mean(worm_lens))
    assert max_worm <= 5, f"Expected strictly finite worm cages <= 5, got max={max_worm}"

    phason = qc85.phason_shift_audit(R_phys=8.5, delta_shift=np.array([0.15, 0.0, 0.0]))
    assert float(phason["flipped_frac"]) > 0.03
    assert 5.85 <= float(phason["mean_int_deg_shifted"]) <= 6.15

    rows = [
        {"metric": "N_sites_R8.5", "value": float(qc85.N_sites), "notes": "sites"},
        {"metric": "N_edges_R8.5", "value": float(len(qc85.edges)), "notes": "undirected_edges"},
        {"metric": "proj_orthogonality_err", "value": qc85.orth_err, "notes": "max|B_par@B_perp.T|"},
        {"metric": "dodeca12_rank4_err", "value": qc85.rank4_err, "notes": "max_Rank4_dev"},
        {"metric": "theta_dodeca_deg", "value": audit["theta_dodeca_deg"], "notes": "deg"},
        {"metric": "frustration_wedge_deg", "value": audit["frustration_wedge_deg"], "notes": "deg"},
        {"metric": "dual_face_deflection_deg", "value": audit["dual_face_deflection_deg"], "notes": "deg"},
        {"metric": "gamma_geom", "value": audit["gamma_geom"], "notes": "sinc_factor"},
        {"metric": "bounce_back_bijection_ok", "value": float(int(qc85.bijection_ok)), "notes": "1=exact"},
        {"metric": "interior_mean_degree", "value": mean_int_deg, "notes": "out_of_12_faces"},
        {"metric": "worm_length_max", "value": float(max_worm), "notes": "sites_axis0"},
        {"metric": "worm_length_mean", "value": mean_worm, "notes": "sites_axis0"},
        {"metric": "phason_flipped_frac", "value": float(phason["flipped_frac"]), "notes": "delta_shift=0.15"},
        {"metric": "phason_shifted_mean_deg", "value": float(phason["mean_int_deg_shifted"]), "notes": "out_of_12_faces"},
    ]
    df_3a = pd.DataFrame(rows)
    df_3a.to_csv(out_dir / "phase3_quasicrystal_geometry.csv", index=False)

    print("\n[3A] 6D -> 3D Quasicrystal Geometry, Dihedral Frustration & Phason Shift")
    print(df_3a.to_string(index=False))
    return qc85, df_3a, {"audit": audit, "phason": phason, "max_worm": max_worm}


def run_experiment_3b(
    qc85: IcosahedralQuasicrystal6D3D, out_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, object]]]:
    """Run pure-integer kappa = 50 frustrated 12-face FSM across all 3 rules (800 ticks)."""
    fsm = Frustrated12FaceFSM(qc85)
    core = qc85.r_3d <= 2.4
    n_ticks = 400

    results: dict[str, dict[str, object]] = {}
    summary_rows: list[dict[str, object]] = []
    ts_frames: list[pd.DataFrame] = []

    for rule in VALID_FRUSTRATED_RULES:
        dir0 = np.zeros((qc85.N_sites, N_FACES_PER_CELL), dtype=np.int8)
        int0 = np.zeros((qc85.N_sites, N_INTERNAL_SLOTS), dtype=np.int8)
        dir0[core, :] = 1
        if rule == "full_kappa50_frustrated_equipartition":
            int0[core, :] = 1

        res = fsm.run_simulation(dir0, int0, n_ticks=n_ticks, rule=rule)
        assert res["bit_errors_total"] == 0, f"{rule} bit errors: {res['bit_errors_total']}"
        assert res["packet_conservation_error"] == 0, (
            f"{rule} packet error: {res['packet_conservation_error']}"
        )
        results[rule] = res

        svar = np.asarray(res["shell_var"])
        f_dir = np.asarray(res["f_dir"])
        s_spat = np.asarray(res["S_spatial"])
        var_drop = float(svar[0]) / float(np.mean(svar[150:]))
        fdir_mean = float(np.mean(f_dir[150:]))
        fdir_std = float(np.std(f_dir[150:]))

        summary_rows.append(
            {
                "rule": rule,
                "N_sites": int(res["N_sites"]),
                "total_slots": int(res["total_slots"]),
                "N_packets": int(res["N_packets"]),
                "n_ticks": n_ticks,
                "total_swaps": int(res["total_swaps"]),
                "settled_f_dir_mean": fdir_mean,
                "settled_f_dir_std": fdir_std,
                "shell_var_init": float(svar[0]),
                "shell_var_settled": float(np.mean(svar[150:])),
                "shell_var_drop_ratio": var_drop,
                "S_spatial_init": float(s_spat[0]),
                "S_spatial_final": float(s_spat[-1]),
                "packet_cons_err": int(res["packet_conservation_error"]),
                "bit_errors_800_ticks": int(res["bit_errors_total"]),
                "runtime_s": float(res["runtime_s"]),
            }
        )
        ts_frames.append(
            pd.DataFrame(
                {
                    "rule": rule,
                    "t": np.asarray(res["ticks"]),
                    "f_dir": f_dir,
                    "shell_var": svar,
                    "S_spatial": s_spat,
                    "cum_swaps": np.asarray(res["cum_swaps"]),
                }
            )
        )

    r1 = results["pure_1d_bounce_localization"]
    r2 = results["frustration_chiral_reroute"]
    r3 = results["full_kappa50_frustrated_equipartition"]

    drop_r1 = float(r1["shell_var"][0]) / float(np.mean(r1["shell_var"][150:]))
    drop_r2 = float(r2["shell_var"][0]) / float(np.mean(r2["shell_var"][150:]))
    drop_r3 = float(r3["shell_var"][0]) / float(np.mean(r3["shell_var"][150:]))
    fdir_r3 = float(np.mean(r3["f_dir"][150:]))

    assert drop_r1 < 1.05, f"Rule 1 failed localization check: drop={drop_r1:.4f}"
    assert drop_r2 > 100.0, f"Rule 2 failed frustration delocalization: drop={drop_r2:.2f}"
    assert drop_r3 > 50.0, f"Rule 3 failed delocalization: drop={drop_r3:.2f}"
    assert abs(fdir_r3 - BASE_FACE_FRACTION) < 0.015, (
        f"Rule 3 f_dir settled {fdir_r3:.4f} too far from {BASE_FACE_FRACTION:.4f}"
    )

    df_summary = pd.DataFrame(summary_rows)
    df_ts = pd.concat(ts_frames, ignore_index=True)
    df_summary.to_csv(out_dir / "phase3_frustrated_fsm_summary.csv", index=False)
    df_ts.to_csv(out_dir / "phase3_frustrated_fsm_timeseries.csv", index=False)

    print("\n[3B] Pure-Integer Frustrated 12-Face FSM (800-Tick Time-Reversal Audit)")
    print(df_summary.to_string(index=False))
    return df_summary, df_ts, results


def run_experiment_3c(
    out_dir: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Verify emergent 1/r graph potential and exact per-edge BI variational derivatives."""
    qc90 = IcosahedralQuasicrystal6D3D.build_patch(R_phys=9.0)
    solver90 = QuasicrystalGraphBornInfeldSolver(qc90, bdy_margin=1.0)

    rho9 = np.exp(-0.5 * (qc90.r_3d / 1.0) ** 2)
    rho9[solver90.bdy_mask] = 0.0
    rho9 /= np.sum(rho9)

    lin = solver90.solve_born_infeld(rho9, j_cap=1.0, alpha=0.0, tol=1e-14)
    phi_n = np.asarray(lin["Phi_N"])
    rel_res_n = float(lin["rel_res_N"])
    assert rel_res_n < 1e-11, f"Graph Poisson residual too large: {rel_res_n}"

    fit_mask = (qc90.r_3d >= 2.5) & (qc90.r_3d <= 6.5)
    r_fit = qc90.r_3d[fit_mask]
    phi_fit = phi_n[fit_mask]
    design = np.column_stack([1.0 / r_fit, np.ones(len(r_fit), dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(design, phi_fit, rcond=None)
    pred_fit = design @ coef
    ss_res = float(np.sum((phi_fit - pred_fit) ** 2))
    ss_tot = float(np.sum((phi_fit - np.mean(phi_fit)) ** 2))
    r2_fit = 1.0 - ss_res / ss_tot
    assert r2_fit > 0.97, f"1/r fit R^2 too low: {r2_fit}"

    j_cap = 0.45 * float(lin["max_dPhi"])
    order = np.argsort(qc90.r_3d)
    test_sites = [
        int(order[0]),
        int(order[np.searchsorted(qc90.r_3d[order], 1.5)]),
        int(order[np.searchsorted(qc90.r_3d[order], 3.0)]),
    ]

    audit_rows: list[dict[str, object]] = [
        {
            "category": "emergent_1_over_r",
            "alpha": 0.0,
            "site_idx": -1,
            "site_r": 0.0,
            "N_over_edges": 0,
            "fit_C_or_Phi_tot": float(coef[0]),
            "fit_C0_or_Phi_exc": float(coef[1]),
            "R2_or_W_fd_err": r2_fit,
            "rel_res_or_V_fd_err": rel_res_n,
        }
    ]

    eps = 1e-6
    max_fd_err = 0.0
    for alpha in (1.0, BURKERT_PC_OVER_PCAP):
        base = solver90.solve_born_infeld(rho9, j_cap, alpha=alpha, tol=1e-14)
        phi_tot = np.asarray(base["Phi_tot"])
        phi_exc = np.asarray(base["Phi_exc"])
        n_over = int(base["N_over_edges"])

        for si in test_sites:
            rp = rho9.copy()
            rp[si] += eps
            rm = rho9.copy()
            rm[si] -= eps
            res_p = solver90.solve_born_infeld(rp, j_cap, alpha=alpha, tol=1e-14)
            res_m = solver90.solve_born_infeld(rm, j_cap, alpha=alpha, tol=1e-14)

            dw_fd = (float(res_p["W_G"]) - float(res_m["W_G"])) / (2.0 * eps)
            dv_fd = (float(res_p["V_exc"]) - float(res_m["V_exc"])) / (2.0 * eps)
            err_w = abs(dw_fd - float(phi_tot[si])) / max(abs(float(phi_tot[si])), 1e-12)
            err_v = abs(dv_fd - float(phi_exc[si])) / max(abs(float(phi_exc[si])), 1e-12)
            max_fd_err = max(max_fd_err, err_w, err_v)

            assert err_w < 1e-9, f"W_G FD error >= 1e-9: {err_w}"
            assert err_v < 1e-9, f"V_exc FD error >= 1e-9: {err_v}"

            audit_rows.append(
                {
                    "category": "bi_variational_fd",
                    "alpha": float(alpha),
                    "site_idx": si,
                    "site_r": float(qc90.r_3d[si]),
                    "N_over_edges": n_over,
                    "fit_C_or_Phi_tot": float(phi_tot[si]),
                    "fit_C0_or_Phi_exc": float(phi_exc[si]),
                    "R2_or_W_fd_err": err_w,
                    "rel_res_or_V_fd_err": err_v,
                }
            )

    df_3c = pd.DataFrame(audit_rows)
    df_3c.to_csv(out_dir / "phase3_graph_poisson_bi_audit.csv", index=False)

    print(f"\n[3C] Emergent 1/r Potential & Per-Edge BI FD Audit (R=9.0, N_sites={qc90.N_sites})")
    print(df_3c.to_string(index=False))
    return df_3c, {
        "r_all": qc90.r_3d,
        "phi_n": phi_n,
        "coef": coef,
        "R2": r2_fit,
        "rel_res": rel_res_n,
        "max_fd_err": max_fd_err,
        "N_sites": qc90.N_sites,
    }


def run_experiment_3d(
    qc85: IcosahedralQuasicrystal6D3D, out_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Run zero-grid mass-conserving cusp-to-core relaxation along quasicrystal edges."""
    solver85 = QuasicrystalGraphBornInfeldSolver(qc85, bdy_margin=1.0)
    rho0 = np.exp(-0.5 * (qc85.r_3d / 2.0) ** 2) / (qc85.r_3d + 0.25)
    rho0[solver85.bdy_mask] = 0.0
    rho0 /= np.sum(rho0)

    res0 = solver85.solve_born_infeld(rho0, j_cap=1.0, alpha=0.0, tol=1e-12)
    j_cap = 0.45 * float(res0["max_dPhi"])

    rel = solver85.relax_cusp_to_core(
        rho0, j_cap=j_cap, alpha=BURKERT_PC_OVER_PCAP, max_steps=160, tol=1e-12
    )
    hist = rel["history"]
    rho_final = np.asarray(rel["rho_final"])
    last = hist[-1]
    first = hist[0]
    core_ratio = float(last["rho_core_mean"]) / float(first["rho_core_mean"])

    assert int(last["N_over_edges"]) == 0, f"Unresolved over-strained edges: {last['N_over_edges']}"
    assert float(last["max_dPhi_over_jcap"]) <= 1.001
    assert float(last["V_exc"]) == 0.0
    assert float(rel["mass_err_max"]) < 1e-13
    assert core_ratio < 0.55, f"Core failed to flatten enough: ratio={core_ratio:.4f}"

    df_ts = pd.DataFrame(hist)
    df_ts.to_csv(out_dir / "phase3_cusp_relaxation_timeseries.csv", index=False)

    rad_edges = np.linspace(0.0, 7.5, 16)
    prof_rows: list[dict[str, object]] = []
    for k in range(len(rad_edges) - 1):
        m = (qc85.r_3d >= rad_edges[k]) & (qc85.r_3d < rad_edges[k + 1])
        if not np.any(m):
            continue
        prof_rows.append(
            {
                "r_mid": 0.5 * float(rad_edges[k] + rad_edges[k + 1]),
                "n_sites": int(np.sum(m)),
                "rho_init_mean": float(np.mean(rho0[m])),
                "rho_final_mean": float(np.mean(rho_final[m])),
            }
        )
    df_prof = pd.DataFrame(prof_rows)
    df_prof.to_csv(out_dir / "phase3_cusp_radial_profile.csv", index=False)

    print(
        f"\n[3D] Zero-Grid Cusp-to-Core Relaxation: steps={rel['n_steps']}, "
        f"N_over: {first['N_over_edges']} -> {last['N_over_edges']}, "
        f"max|dPhi|/j_cap: {first['max_dPhi_over_jcap']:.4f} -> {last['max_dPhi_over_jcap']:.6f}, "
        f"core_ratio={core_ratio:.4f}, dM_max={rel['mass_err_max']:.2e}"
    )
    print(df_prof.to_string(index=False))
    return df_ts, df_prof, {
        "n_steps": rel["n_steps"],
        "mass_err_max": rel["mass_err_max"],
        "core_ratio": core_ratio,
        "j_cap": j_cap,
    }


def render_phase3_figure(
    info_3a: dict[str, object],
    res_3b: dict[str, dict[str, object]],
    info_3c: dict[str, object],
    df_ts_3d: pd.DataFrame,
    df_prof_3d: pd.DataFrame,
    info_3d: dict[str, object],
    out_path: Path,
) -> None:
    """Create dark-theme 4-panel Phase 3 diagnostic figure."""
    bg_fig = "#0b1120"
    bg_ax = "#111827"
    grid_col = "#1e293b"
    fg_col = "#f8fafc"
    muted_col = "#94a3b8"

    cyan = "#38bdf8"
    amber = "#f59e0b"
    emerald = "#10b981"
    rose = "#f43f5e"

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=bg_fig)
    fig.suptitle(
        r"Phase 3: Frustrated 12-Face Regular Dodecahedral ($6\mathrm{D} \to 3\mathrm{D}$ Quasicrystal) $\kappa=50$ Automaton",
        color=fg_col,
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )

    for ax in axes.ravel():
        ax.set_facecolor(bg_ax)
        ax.grid(True, color=grid_col, linestyle="-", linewidth=0.7, alpha=0.85)
        ax.tick_params(colors=fg_col, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Panel 1: Experiment 3B log10(shell_var(t))
    ax1 = axes[0, 0]
    styles_3b = [
        ("pure_1d_bounce_localization", rose, "Rule 1: 1D Bounce Localization (1.03x)"),
        ("frustration_chiral_reroute", amber, "Rule 2: Frustration Chiral Reroute (225x)"),
        ("full_kappa50_frustrated_equipartition", emerald, r"Rule 3: Full $\kappa=50$ Equipartition (73x)"),
    ]
    for rname, col, lbl in styles_3b:
        r_obj = res_3b[rname]
        svar = np.asarray(r_obj["shell_var"])
        ax1.plot(r_obj["ticks"], np.log10(np.maximum(svar, 1e-12)), color=col, linewidth=1.8, label=lbl)

    audit = info_3a["audit"]
    ax1.text(
        0.50,
        0.04,
        rf"Dihedral Wedge $\Delta\theta = {audit['frustration_wedge_deg']:.2f}^\circ$"
        "\n"
        rf"$\gamma_{{\mathrm{{geom}}}} = {audit['gamma_geom']:.6f}$, Worm max = {info_3a['max_worm']} sites",
        transform=ax1.transAxes,
        ha="center",
        va="bottom",
        color="#ecfeff",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    ax1.set_title(
        r"1D Worm Localization vs. Frustration Delocalization $\log_{10}(\mathrm{shell\_var})$",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("Tick $t$", color=fg_col, fontsize=10)
    ax1.set_ylabel(r"$\log_{10}(\mathrm{shell\_var})$", color=fg_col, fontsize=10)
    ax1.set_xlim(0, 399)
    ax1.set_ylim(-2.9, 2.8)
    leg1 = ax1.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=8)
    for txt in leg1.get_texts():
        txt.set_color(fg_col)

    # Panel 2: Experiment 3B f_dir(t) -> 12/50 = 0.2400 + Bit-Reversal Badge
    ax2 = axes[0, 1]
    r3_obj = res_3b["full_kappa50_frustrated_equipartition"]
    fdir_r3 = np.asarray(r3_obj["f_dir"])
    ax2.plot(
        r3_obj["ticks"],
        fdir_r3,
        color=emerald,
        linewidth=1.8,
        label=r"Rule 3 Directional Fraction $f_{\mathrm{dir}}(t)$",
    )
    ax2.axhline(
        BASE_FACE_FRACTION,
        color=rose,
        linestyle="--",
        linewidth=1.8,
        label=rf"Exact 12-Face Partition $12 / 50 = {BASE_FACE_FRACTION:.4f}$",
    )

    total_slots = int(r3_obj["total_slots"])
    f3_mean = float(np.mean(fdir_r3[150:]))
    f3_std = float(np.std(fdir_r3[150:]))
    ax2.text(
        0.96,
        0.84,
        f"0 / {total_slots:,} Bit Errors\nAfter 800-Tick Time Reversal\n"
        rf"(Settled $f_{{\mathrm{{dir}}}} = {f3_mean:.4f} \pm {f3_std:.4f}$)",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        color="#ecfeff",
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    ax2.set_title(
        r"Frustrated 12-Face Equipartition: $f_{\mathrm{dir}}(t) \to 12/50$",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel("Tick $t$", color=fg_col, fontsize=10)
    ax2.set_ylabel(r"Directional Fraction $f_{\mathrm{dir}}$", color=fg_col, fontsize=10)
    ax2.set_xlim(0, 399)
    ax2.set_ylim(0.20, 0.34)
    leg2 = ax2.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", fontsize=8)
    for txt in leg2.get_texts():
        txt.set_color(fg_col)

    # Panel 3: Experiment 3C Emergent 1/r Potential + BI FD Badge
    ax3 = axes[1, 0]
    r_all = np.asarray(info_3c["r_all"])
    phi_n = np.asarray(info_3c["phi_n"])
    coef = np.asarray(info_3c["coef"])
    ax3.scatter(
        r_all,
        phi_n,
        s=5,
        color=cyan,
        alpha=0.35,
        edgecolors="none",
        label=rf"Aperiodic Quasicrystal Sites ($N = {info_3c['N_sites']:,}$)",
    )
    r_line = np.linspace(1.5, 7.8, 200)
    phi_line = coef[0] / r_line + coef[1]
    ax3.plot(
        r_line,
        phi_line,
        color=amber,
        linewidth=2.0,
        linestyle="--",
        label=rf"Fit $\Phi(r) = C/r + C_0$ ($R^2 = {info_3c['R2']:.4f}$)",
    )

    ax3.text(
        0.96,
        0.10,
        f"Zero Grids / Zero FFTs\n"
        rf"Graph CG rel_res = {info_3c['rel_res']:.2e}"
        "\n"
        rf"Per-Edge BI FD err = {info_3c['max_fd_err']:.2e} (< 1e-9)",
        transform=ax3.transAxes,
        ha="right",
        va="bottom",
        color="#ecfeff",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f172a", edgecolor=cyan, alpha=0.92),
    )

    ax3.set_title(
        r"Emergent $1/r$ Graph Potential & Per-Edge BI Variational Audit",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax3.set_xlabel(r"Physical Radius $r$", color=fg_col, fontsize=10)
    ax3.set_ylabel(r"Graph Potential $\Phi_N(r)$", color=fg_col, fontsize=10)
    ax3.set_xlim(0.0, 9.1)
    leg3 = ax3.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", fontsize=8)
    for txt in leg3.get_texts():
        txt.set_color(fg_col)

    # Panel 4: Experiment 3D Zero-Grid Cusp-to-Core Relaxation + Inset
    ax4 = axes[1, 1]
    r_prof = df_prof_3d["r_mid"].to_numpy()
    ax4.plot(
        r_prof,
        df_prof_3d["rho_init_mean"].to_numpy(),
        color=rose,
        marker="o",
        markersize=4,
        linewidth=1.9,
        linestyle="--",
        label=r"Initial Over-Strained Cusp ($t = 0$)",
    )
    ax4.plot(
        r_prof,
        df_prof_3d["rho_final_mean"].to_numpy(),
        color=emerald,
        marker="s",
        markersize=4,
        linewidth=2.0,
        label=rf"Relaxed Core ($N_{{\mathrm{{over}}}} = 0$, core ratio = {info_3d['core_ratio']:.3f})",
    )
    ax4.set_yscale("log")
    ax4.set_title(
        r"Zero-Grid Per-Edge BI Cusp-to-Core Relaxation ($\alpha = 8.1208$)",
        color=fg_col,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax4.set_xlabel(r"Physical Radius $r$", color=fg_col, fontsize=10)
    ax4.set_ylabel(r"Site Density $\rho(r)$", color=fg_col, fontsize=10)
    ax4.set_xlim(0.0, 7.6)
    leg4 = ax4.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", fontsize=8)
    for txt in leg4.get_texts():
        txt.set_color(fg_col)

    ax_ins = ax4.inset_axes([0.45, 0.52, 0.42, 0.40])
    ax_ins.set_facecolor("#0f172a")
    ax_ins.grid(True, color=grid_col, linewidth=0.5, alpha=0.8)
    ax_ins.tick_params(colors=fg_col, labelsize=7.5)
    for spine in ax_ins.spines.values():
        spine.set_color("#475569")

    steps_arr = df_ts_3d["step"].to_numpy()
    ratio_arr = df_ts_3d["max_dPhi_over_jcap"].to_numpy()
    nover_arr = df_ts_3d["N_over_edges"].to_numpy()
    ax_ins.plot(steps_arr, ratio_arr, color=amber, linewidth=1.6, label=r"$\max|\Delta\Phi|/j_{\mathrm{cap}}$")
    ax_ins.axhline(1.0, color=cyan, linestyle="--", linewidth=1.1)
    ax_ins_r = ax_ins.twinx()
    ax_ins_r.plot(steps_arr, nover_arr, color=cyan, linewidth=1.4, linestyle=":")
    ax_ins_r.tick_params(colors=cyan, labelsize=7.5)
    for spine in ax_ins_r.spines.values():
        spine.set_color("#475569")
    ax_ins.set_title(
        rf"$\max|\Delta\Phi|/j_{{\mathrm{{cap}}}} \to 1.000$ ($|\Delta M| = {info_3d['mass_err_max']:.1e}$)",
        color=fg_col,
        fontsize=7.6,
        pad=4,
    )
    ax_ins.set_xlabel("Step", color=fg_col, fontsize=7.5)
    ax_ins.set_ylabel(r"$\max|\Delta\Phi|/j_{\mathrm{cap}}$", color=amber, fontsize=7.5)
    ax_ins_r.set_ylabel(r"$N_{\mathrm{over}}$", color=cyan, fontsize=7.5)

    fig.subplots_adjust(left=0.065, right=0.965, top=0.90, bottom=0.065, wspace=0.22, hspace=0.28)
    fig.savefig(out_path, dpi=150, facecolor=bg_fig)
    plt.close(fig)


def main() -> None:
    """Execute Experiments 3A, 3B, 3C, and 3D and export all Phase 3 artifacts."""
    out_dir = REPO_ROOT / "outputs" / "baseline_dec"
    out_dir.mkdir(parents=True, exist_ok=True)

    qc85, _, info_3a = run_experiment_3a(out_dir)
    _, _, res_3b = run_experiment_3b(qc85, out_dir)
    _, info_3c = run_experiment_3c(out_dir)
    df_ts_3d, df_prof_3d, info_3d = run_experiment_3d(qc85, out_dir)

    fig_path = out_dir / "phase3_frustrated_quasicrystal.png"
    render_phase3_figure(info_3a, res_3b, info_3c, df_ts_3d, df_prof_3d, info_3d, fig_path)

    print("\n[5] Phase 3 Verification Checks Passed")
    print(f"    KAPPA = {KAPPA} (12 regular dodecahedral ports + 38 internal, target f_dir = {BASE_FACE_FRACTION:.4f})")
    print("    Zero-FFT & Zero-Grid    : strictly aperiodic 6D -> 3D quasicrystal graph")
    print(f"    Saved diagnostic figure : {fig_path}")


if __name__ == "__main__":
    main()
