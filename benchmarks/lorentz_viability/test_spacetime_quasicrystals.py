r"""Benchmark runner for deterministic Lorentzian spacetime quasicrystals (``F1, G3``).

Writes ``r3_f1_golden_lorentzian.csv`` and ``r4_g3_coxeter_spacetime_qc.csv`` into
``outputs/lorentz_viability/``. Strictly zero FFT imports or calls.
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

from engines.spacetime_quasicrystal_engine import (  # noqa: E402
    run_f1a_exact_boost_invariance,
    run_f1b_local_density_divergence,
    run_f1c_finite_cutoff_tradeoff,
    run_g3a_fibonacci_product,
    run_g3b_hyperbolic_coxeter_245,
    run_g3c_smeared_bd2_rescue,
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
    _, f1a = run_f1a_exact_boost_invariance()
    _, f1b = run_f1b_local_density_divergence()
    _, f1c = run_f1c_finite_cutoff_tradeoff()
    _save_checked(pd.DataFrame(f1a + f1b + f1c), _OUT_DIR / "r3_f1_golden_lorentzian.csv")

    _, g3a = run_g3a_fibonacci_product()
    _, g3b = run_g3b_hyperbolic_coxeter_245()
    _, g3c = run_g3c_smeared_bd2_rescue(n_poisson_seeds=6)
    _save_checked(pd.DataFrame(g3a + g3b + g3c), _OUT_DIR / "r4_g3_coxeter_spacetime_qc.csv")
    print(f"[Spacetime Quasicrystals F1+G3] PASS in {time.perf_counter() - t0:.2f}s -> 2 CSVs in {_OUT_DIR}")


if __name__ == "__main__":
    main()
