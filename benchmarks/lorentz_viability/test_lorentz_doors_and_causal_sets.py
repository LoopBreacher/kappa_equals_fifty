r"""Benchmark runner for Lorentz-viability doors ``D1-D4A``.

Writes ``track_d_lorentz_doors.csv``, ``r2_d1a_fullbz_phason_and_akn32_1loop.csv``,
and ``r2_d4_3p1d_causal_set_and_sme_bounds.csv`` into ``outputs/lorentz_viability/``.
Strictly zero FFT imports or calls.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engines.lorentz_doors_engine import (  # noqa: E402
    run_d1a_fullbz_phason_and_akn32,
    run_d4a_3p1d_boosts,
    run_exp_d1a_phason_averaging,
    run_exp_d1b_fluctuating_bandwidth_wave,
    run_exp_d2_foliation_and_causal_set,
    run_exp_d3_ir_rg_flow,
)

_OUT_DIR = _REPO_ROOT / "outputs" / "lorentz_viability"


def _save_checked(df: pd.DataFrame, path: Path) -> None:
    assert int(df.isna().sum().sum()) == 0, f"NaN in {path.name}"
    num = df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
    assert bool(np.all(np.isfinite(num))), f"Inf in {path.name}"
    df.to_csv(path, index=False)


def main() -> None:
    t0 = time.perf_counter()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    td_rows = (
        run_exp_d1a_phason_averaging()
        + run_exp_d1b_fluctuating_bandwidth_wave()
        + run_exp_d2_foliation_and_causal_set()
        + run_exp_d3_ir_rg_flow()
    )
    _save_checked(pd.DataFrame(td_rows), _OUT_DIR / "track_d_lorentz_doors.csv")
    d1a_out = run_d1a_fullbz_phason_and_akn32(
        out_csv=_OUT_DIR / "r2_d1a_fullbz_phason_and_akn32_1loop.csv",
        max_workers_21=8,
        max_workers_32=4,
    )
    _save_checked(d1a_out["df"], _OUT_DIR / "r2_d1a_fullbz_phason_and_akn32_1loop.csv")
    _, d4a_rows = run_d4a_3p1d_boosts(n_seeds=6)
    _save_checked(pd.DataFrame(d4a_rows), _OUT_DIR / "r2_d4_3p1d_causal_set_and_sme_bounds.csv")
    print(f"[Lorentz Doors D1-D4A] PASS in {time.perf_counter() - t0:.2f}s -> 3 CSVs in {_OUT_DIR}")


if __name__ == "__main__":
    main()
