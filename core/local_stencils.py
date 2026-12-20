"""Exact 3D integer stencils, Rank-2/Rank-4 isotropy checks, and port-cap identity."""

from __future__ import annotations

import itertools
from typing import Iterable

import numpy as np

from core.constants import BURKERT_PC_OVER_PCAP, PHI


def get_fib_d3q12_ab(
    a: int, b: int
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Build 12 cyclic integer vectors (0, +-a, +-b) approximating dodecahedral normals."""
    dirs: list[list[int]] = []
    for s1, s2 in itertools.product((1, -1), repeat=2):
        dirs.append([0, s1 * a, s2 * b])
        dirs.append([s1 * a, s2 * b, 0])
        dirs.append([s2 * b, 0, s1 * a])
    dirs_arr = np.asarray(dirs, dtype=np.int32)
    weights = np.ones(len(dirs_arr), dtype=np.float64)
    c_l = float(np.sum(weights * (dirs_arr[:, 0].astype(np.float64) ** 2)))
    w_tot = float(np.sum(weights))
    d_norms = np.linalg.norm(dirs_arr.astype(np.float64), axis=1)
    return dirs_arr, weights, c_l, w_tot, d_norms


def get_stencil(
    kind: str, a: int = 1, b: int = 2
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Return (dirs, weights, c_L, W_tot, d_norms) for exact 3D integer lattice stencils."""
    if kind == "cubic_d3q6":
        pair_vecs = [
            ([1, 0, 0], [-1, 0, 0]),
            ([0, 1, 0], [0, -1, 0]),
            ([0, 0, 1], [0, 0, -1]),
        ]
        dirs = [v for pair in pair_vecs for v in pair]
        weights = [1.0] * 6
    elif kind == "fcc_d3q12":
        pair_vecs = [
            ([1, 1, 0], [-1, -1, 0]),
            ([1, -1, 0], [-1, 1, 0]),
            ([1, 0, 1], [-1, 0, -1]),
            ([1, 0, -1], [-1, 0, 1]),
            ([0, 1, 1], [0, -1, -1]),
            ([0, 1, -1], [0, -1, 1]),
        ]
        dirs = [v for pair in pair_vecs for v in pair]
        weights = [1.0] * 12
    elif kind == "fchc_d3q18":
        # 9 consecutive antipodal pairs [v, -v]: 3 axial (w=2.0) + 6 diagonal (w=1.0)
        axial_pairs = [
            ([1, 0, 0], [-1, 0, 0]),
            ([0, 1, 0], [0, -1, 0]),
            ([0, 0, 1], [0, 0, -1]),
        ]
        diag_pairs = [
            ([1, 1, 0], [-1, -1, 0]),
            ([1, -1, 0], [-1, 1, 0]),
            ([1, 0, 1], [-1, 0, -1]),
            ([1, 0, -1], [-1, 0, 1]),
            ([0, 1, 1], [0, -1, -1]),
            ([0, 1, -1], [0, -1, 1]),
        ]
        dirs = [v for pair in axial_pairs + diag_pairs for v in pair]
        weights = [2.0] * 6 + [1.0] * 12
    elif kind == "fib_d3q12_ab":
        return get_fib_d3q12_ab(a, b)
    else:
        raise ValueError(
            f"Unknown stencil kind {kind!r}; expected one of "
            "('cubic_d3q6', 'fcc_d3q12', 'fchc_d3q18', 'fib_d3q12_ab')"
        )

    dirs_arr = np.asarray(dirs, dtype=np.int32)
    weights_arr = np.asarray(weights, dtype=np.float64)
    c_l = float(np.sum(weights_arr * (dirs_arr[:, 0].astype(np.float64) ** 2)))
    w_tot = float(np.sum(weights_arr))
    d_norms = np.linalg.norm(dirs_arr.astype(np.float64), axis=1)
    return dirs_arr, weights_arr, c_l, w_tot, d_norms


def regular_dodecahedron_normals() -> np.ndarray:
    """Return the 12 normalized face-normal vectors (0, +-1, +-phi) of a regular dodecahedron."""
    vecs: list[list[float]] = []
    for s1, s2 in itertools.product((1.0, -1.0), repeat=2):
        vecs.append([0.0, s1, s2 * PHI])
        vecs.append([s1, s2 * PHI, 0.0])
        vecs.append([s2 * PHI, 0.0, s1])
    arr = np.asarray(vecs, dtype=np.float64)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    return arr


def compute_rank2_rank4_isotropy(
    vecs: np.ndarray, weights: np.ndarray | None = None
) -> dict[str, float]:
    """Compute Rank-2 and Rank-4 lattice tensor isotropy deviations for a 3D vector set."""
    v = np.asarray(vecs, dtype=np.float64)
    w = (
        np.ones(v.shape[0], dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    eye3 = np.eye(3, dtype=np.float64)

    t2 = np.einsum("a,ai,aj->ij", w, v, v)
    err2 = float(np.max(np.abs(t2 - t2[0, 0] * eye3)))

    t4 = np.einsum("a,ai,aj,ak,al->ijkl", w, v, v, v, v)
    t4_iso = t4[0, 0, 1, 1] * (
        np.einsum("ij,kl->ijkl", eye3, eye3)
        + np.einsum("ik,jl->ijkl", eye3, eye3)
        + np.einsum("il,jk->ijkl", eye3, eye3)
    )
    err4 = float(np.max(np.abs(t4 - t4_iso)))
    return {
        "err2": err2,
        "err4": err4,
        "T_xxxx": float(t4[0, 0, 0, 0]),
        "three_T_xxyy": float(3.0 * t4[0, 0, 1, 1]),
    }


def verify_port_cap_born_infeld_identity(
    alpha_list: Iterable[float] = (1.0, BURKERT_PC_OVER_PCAP, 16.0),
    g_cap: float = 1.0,
    n_pts: int = 4001,
) -> list[dict[str, float]]:
    """Verify exact equivalence between per-face port saturation and Born-Infeld excess flux."""
    g = np.linspace(-4.0 * g_cap, 4.0 * g_cap, n_pts, dtype=np.float64)
    abs_g = np.abs(g)
    safe_abs = np.maximum(abs_g, 1e-30)

    results: list[dict[str, float]] = []
    for alpha in alpha_list:
        alpha_f = float(alpha)
        j_port = g - alpha_f * np.sign(g) * np.maximum(0.0, abs_g - g_cap)
        v_prime = np.where(abs_g > g_cap, alpha_f * (1.0 - g_cap / safe_abs), 0.0)
        j_bi = (1.0 - v_prime) * g
        max_diff = float(np.max(np.abs(j_port - j_bi)))
        assert max_diff < 1e-14, (
            f"Port-cap Born-Infeld identity violated for alpha={alpha_f}: {max_diff}"
        )
        results.append({"alpha": alpha_f, "max_abs_diff": max_diff})
    return results
