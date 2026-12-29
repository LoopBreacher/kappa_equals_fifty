r"""Live Brick-and-Mortar Frustration Engine (Exp M1-M3).

Re-exports ``FrustratedMortarComplex``, ``CoupledMortarGapQED``, and the
Zolotarev/multishift-CG helpers from ``engines.akn_peierls_ehrenfest_core``
without duplication, and provides the zero-FFT ``fit_sinusoid_freq`` helper
used by Exp M3 dipole-frequency verification.
"""

from __future__ import annotations

import math

import numpy as np

from engines.akn_peierls_ehrenfest_core import (
    CoupledMortarGapQED,
    FrustratedMortarComplex,
    _V_PATH_LOC,
    _hht_inv_sqrt_poles,
    _multishift_cg,
)

__all__ = [
    "CoupledMortarGapQED",
    "FrustratedMortarComplex",
    "_V_PATH_LOC",
    "_hht_inv_sqrt_poles",
    "_multishift_cg",
    "fit_sinusoid_freq",
]


def fit_sinusoid_freq(
    t: np.ndarray,
    y: np.ndarray,
    w_guess: float,
    half_span_frac: float = 0.65,
    n_coarse: int = 121,
) -> tuple[float, float]:
    """Zero-FFT least-squares cosine/sine frequency fit around ``w_guess``.

    Returns ``(omega_best, r2_fit)`` fitting ``y(t) ~ c0 + c1 cos(w t) + c2 sin(w t)``.
    """
    tv = np.asarray(t, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    if ss_tot < 1e-30:
        return 0.0, 1.0

    def _sse(w: float) -> float:
        design = np.column_stack([np.ones_like(tv), np.cos(w * tv), np.sin(w * tv)])
        coef, _, _, _ = np.linalg.lstsq(design, yv, rcond=None)
        resid = yv - design @ coef
        return float(np.dot(resid, resid))

    lo = max(1e-4, float(w_guess) * (1.0 - half_span_frac))
    hi = float(w_guess) * (1.0 + half_span_frac)
    grid = np.linspace(lo, hi, n_coarse)
    errs = np.array([_sse(float(w)) for w in grid], dtype=np.float64)
    i_min = int(np.argmin(errs))
    a = float(grid[max(0, i_min - 1)])
    b = float(grid[min(len(grid) - 1, i_min + 1)])

    # Golden-section refinement
    inv_phi = 0.5 * (math.sqrt(5.0) - 1.0)
    c = b - inv_phi * (b - a)
    d = a + inv_phi * (b - a)
    fc, fd = _sse(c), _sse(d)
    for _ in range(36):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - inv_phi * (b - a)
            fc = _sse(c)
        else:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = _sse(d)
    w_best = 0.5 * (a + b)
    sse_best = _sse(w_best)
    return w_best, 1.0 - sse_best / ss_tot
