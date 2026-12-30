r"""Standalone benchmark for quenched spatial cell-bandwidth disorder (``Exp B4``).

Runs 26 realizations of zero-mean log-normal spatial bandwidth disorder on Periodic
``AKN 2/1`` (distinct from temporal jitter ``D1B``) and writes
``exp_b4_quenched_bandwidth_1loop.csv`` and ``quenched_bandwidth_b4_summary.csv``
into ``outputs/lorentz_viability/``. Strictly zero FFT imports or calls.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

from concurrent.futures import ProcessPoolExecutor
import csv
import math
from pathlib import Path
import sys
import time

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.quenched_bandwidth_1loop_engine import (  # noqa: E402
    _b4_worker_init,
    _b4_worker_realization,
)

_OUT_DIR = _REPO_ROOT / "outputs" / "lorentz_viability"


def write_csv_checked(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = list(rows[0].keys())
    for idx, row in enumerate(rows):
        assert list(row.keys()) == fieldnames, f"Non-rectangular row {idx}"
        for k, v in row.items():
            if isinstance(v, (float, np.floating)):
                assert math.isfinite(float(v)), f"Non-finite {path.name} row {idx} col {k}: {v}"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    t0 = time.perf_counter()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    sigmas = (0.00, 0.05, 0.10, 0.15, 0.20, 0.30)
    tasks: list[tuple[float, int]] = [(0.00, 0)]
    for sig in sigmas[1:]:
        for seed in (101, 102, 103, 104, 105):
            tasks.append((sig, seed))

    with ProcessPoolExecutor(
        max_workers=3,
        initializer=_b4_worker_init,
        initargs=(0.60, 1e-3, 1e-5),
    ) as ex:
        results = list(ex.map(_b4_worker_realization, tasks))

    rows: list[dict[str, object]] = []
    by_sig: dict[float, list[dict[str, object]]] = {s: [] for s in sigmas}
    for r in results:
        sig = float(r["sigma_u"])
        gd: dict[str, float] = r["geom_dc2"]  # type: ignore[assignment]
        assert float(r["herm_err"]) < 1e-13
        assert float(r["bloch_err"]) < 1e-12
        assert float(r["min_gap_E"]) > 0.05
        by_sig[sig].append(r)
        rows.append({
            "row_type": "realization", "sigma_u": sig, "seed": int(r["seed"]),
            "dc2_q001": gd["q001_E100"], "dc2_iso_mean": float(r["dc2_iso"]), "dc2_iso_std": 0.0,
            "kappa_tr_q001": float(r["kappa_tr_q001"]), "kappa_tr_iso_mean": float(r["kappa_tr"]), "kappa_tr_iso_std": 0.0,
            "biref_110_mean": float(r["biref_110"]), "biref_110_std": 0.0,
            "c_tree_F2_mean": float(r["c_tree_F2"]), "u_mean_V": float(r["u_mean_V"]), "u_harm_V": float(r["u_harm_V"]),
            "herm_err": float(r["herm_err"]), "bloch_err": float(r["bloch_err"]), "min_gap_E": float(r["min_gap_E"]),
        })

    ens_cf2: dict[float, float] = {}
    ens_kt: dict[float, float] = {}
    for sig in sigmas:
        rs = by_sig[sig]
        d_arr = np.array([float(x["dc2_iso"]) for x in rs])
        k_arr = np.array([float(x["kappa_tr"]) for x in rs])
        b_arr = np.array([float(x["biref_110"]) for x in rs])
        q0_arr = np.array([float(x["geom_dc2"]["q001_E100"]) for x in rs])  # type: ignore[index]
        kq_arr = np.array([float(x["kappa_tr_q001"]) for x in rs])
        c2_arr = np.array([float(x["c_tree_F2"]) for x in rs])
        ens_cf2[sig] = float(np.mean(c2_arr))
        ens_kt[sig] = float(np.mean(k_arr))
        rows.append({
            "row_type": "ensemble_mean", "sigma_u": sig, "seed": -1,
            "dc2_q001": float(np.mean(q0_arr)), "dc2_iso_mean": float(np.mean(d_arr)), "dc2_iso_std": float(np.std(d_arr)),
            "kappa_tr_q001": float(np.mean(kq_arr)), "kappa_tr_iso_mean": float(np.mean(k_arr)), "kappa_tr_iso_std": float(np.std(k_arr)),
            "biref_110_mean": float(np.mean(b_arr)), "biref_110_std": float(np.std(b_arr)),
            "c_tree_F2_mean": float(np.mean(c2_arr)),
            "u_mean_V": float(np.mean([float(x["u_mean_V"]) for x in rs])),
            "u_harm_V": float(np.mean([float(x["u_harm_V"]) for x in rs])),
            "herm_err": max(float(x["herm_err"]) for x in rs),
            "bloch_err": max(float(x["bloch_err"]) for x in rs),
            "min_gap_E": min(float(x["min_gap_E"]) for x in rs),
        })

    r0 = by_sig[0.00][0]
    dc2_0 = float(r0["geom_dc2"]["q001_E100"])  # type: ignore[index]
    ktr_0 = float(r0["kappa_tr_q001"])
    assert abs(dc2_0 - (-0.002060)) < 1e-5
    assert abs(ktr_0 - 9.44e-5) < 5e-7

    summary = [
        {"experiment": "B4_static_baseline", "metric": "dc2_q001_sigma0", "value": dc2_0, "target_or_ref": "-0.002060", "status": "PASS"},
        {"experiment": "B4_static_baseline", "metric": "kappa_tr_q001_sigma0", "value": ktr_0, "target_or_ref": "9.44e-05", "status": "PASS"},
        {"experiment": "B4_jitter_sigma030", "metric": "kappa_tr_iso_mean", "value": ens_kt[0.30], "target_or_ref": f"vs_{ens_kt[0.00]:.3e}", "status": "INFO"},
        {"experiment": "B4_jitter_invariants", "metric": "max_herm_err", "value": max(float(x["herm_err"]) for x in results), "target_or_ref": "<1e-13", "status": "PASS"},
        {"experiment": "B4_jitter_invariants", "metric": "max_bloch_err", "value": max(float(x["bloch_err"]) for x in results), "target_or_ref": "<1e-12", "status": "PASS"},
        {"experiment": "B4_tree_frosted_glass", "metric": "c_tree_F2_sigma0", "value": ens_cf2[0.00], "target_or_ref": "1.000", "status": "INFO"},
        {"experiment": "B4_tree_frosted_glass", "metric": "c_tree_F2_sigma030", "value": ens_cf2[0.30], "target_or_ref": f"vs_sigma0={ens_cf2[0.00]:.5f}", "status": "INFO"},
    ]
    write_csv_checked(_OUT_DIR / "exp_b4_quenched_bandwidth_1loop.csv", rows)
    write_csv_checked(_OUT_DIR / "quenched_bandwidth_b4_summary.csv", summary)
    print(f"[Quenched Bandwidth B4] PASS in {time.perf_counter() - t0:.2f}s -> 2 CSVs in {_OUT_DIR}")


if __name__ == "__main__":
    main()
