"""One-command repository integrity, zero-FFT, import, and CSV audit suite."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_FFT_MOD_TOKENS = ("fft", "pyfftw", "fftw")
_FFT_NAMES = frozenset(
    {
        "fft",
        "rfft",
        "ifft",
        "fftn",
        "rfftn",
        "fft2",
        "ifft2",
        "irfft",
        "irfftn",
        "irfft2",
        "fftfreq",
        "rfftfreq",
        "fftshift",
        "ifftshift",
        "hfft",
        "ihfft",
        "fftpack",
    }
)
_WHITNEY_ENGINES: tuple[str, ...] = (
    "engines.whitney_hodge_akn",
    "engines.whitney_hawking_dirac_sea",
    "engines.coupled_semiclassical_akn",
    "engines.periodic_akn_approximant",
    "engines.hybrid_horizon_interface",
    "engines.preferred_frame_loop_akn",
    "engines.elastic_metric_strain_akn",
    "engines.regular_bh_laser_akn",
)
_PAPER2_ENGINES: tuple[str, ...] = (
    "engines.akn_peierls_ehrenfest_core",
    "engines.icosahedral_shells_engine",
    "engines.dodecahedral_optics_endohedral_engine",
    "engines.phason_c20_bridge_engine",
    "engines.phason_reactions_engine",
)
_PAPER3_ENGINES: tuple[str, ...] = (
    "engines.full_gr_weitzenbock_engine",
    "engines.weitzenbock_lensing_closure_engine",
    "engines.curved_optics_clocks_engine",
    "engines.gw_tidal_fission_engine",
    "engines.tidal_qed_bridge_engine",
)
_PAPER4_ENGINES: tuple[str, ...] = (
    "engines.frustrated_mortar_m1_m3_engine",
    "engines.emergent_chemistry_engine",
    "engines.farfield_photon_cooling_engine",
    "engines.resonant_photofission_engine",
    "engines.self_assembly_engine",
    "engines.paper4_closure_engine",
)
_PAPER5_ENGINES: tuple[str, ...] = (
    "engines.custodial_1loop_engine",
    "engines.quenched_bandwidth_1loop_engine",
    "engines.lorentz_doors_engine",
    "engines.spacetime_quasicrystal_engine",
    "engines.lorentz_viability_closure_engine",
)
_ALL_LIVE_ENGINES: tuple[str, ...] = (
    _WHITNEY_ENGINES + _PAPER2_ENGINES + _PAPER3_ENGINES + _PAPER4_ENGINES + _PAPER5_ENGINES
)


def _collect_py_files() -> list[Path]:
    files: list[Path] = []
    for folder in ("core", "engines", "benchmarks", "tests"):
        base = REPO_ROOT / folder
        if base.exists():
            files.extend(
                p for p in sorted(base.rglob("*.py")) if "__pycache__" not in p.parts
            )
    return files


def _check_py_compile(py_files: list[Path]) -> tuple[bool, str]:
    cmd = [sys.executable, "-W", "error::SyntaxWarning", "-m", "py_compile", *[str(p) for p in py_files]]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    ok = proc.returncode == 0
    detail = f"{len(py_files)} files compiled cleanly" if ok else proc.stderr.strip()[:200]
    return ok, detail


def _check_zero_fft(py_files: list[Path]) -> tuple[bool, str]:
    hits: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.lower().split(".")
                    if any(tok in parts for tok in _FFT_MOD_TOKENS) or alias.name.lower() in _FFT_NAMES:
                        hits.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                parts = mod.split(".") if mod else []
                if any(tok in parts for tok in _FFT_MOD_TOKENS):
                    hits.append(f"{rel}:{node.lineno} from {mod}")
                else:
                    for alias in node.names:
                        if alias.name.lower() in _FFT_NAMES:
                            hits.append(f"{rel}:{node.lineno} from {mod} import {alias.name}")
            elif isinstance(node, ast.Attribute) and node.attr.lower() in _FFT_NAMES:
                hits.append(f"{rel}:{node.lineno} .{node.attr}")
    ok = len(hits) == 0
    detail = f"{len(hits)} hits across {len(py_files)} .py files" if ok else f"{len(hits)} hits: {hits[:3]}"
    return ok, detail


def _check_no_stale_sandbox_refs(py_files: list[Path]) -> tuple[bool, str]:
    needles = (
        "v2" + "_lab",
        "lab" + ".",
        "lab" + "_frustrated_mortar",
        "lab" + "_paper7",
        "lab" + "/",
    )
    targets = list(py_files)
    for extra in ("README.md", "CITATION.cff", ".gitignore"):
        p = REPO_ROOT / extra
        if p.exists():
            targets.append(p)
    hits: list[str] = []
    for path in targets:
        txt = path.read_text(encoding="utf-8")
        matched = [n for n in needles if n in txt]
        if matched:
            hits.append(f"{path.relative_to(REPO_ROOT)}({','.join(matched)})")
    ok = len(hits) == 0
    detail = f"0 stale refs across {len(targets)} files" if ok else f"Found in: {hits}"
    return ok, detail


def _check_engine_imports() -> tuple[bool, str]:
    failed: list[str] = []
    for mod in _ALL_LIVE_ENGINES:
        try:
            importlib.import_module(mod)
        except Exception as exc:  # pragma: no cover - diagnostic reporting
            failed.append(f"{mod} ({exc})")
    ok = len(failed) == 0
    detail = (
        f"{len(_ALL_LIVE_ENGINES)}/{len(_ALL_LIVE_ENGINES)} live engines imported "
        f"({len(_WHITNEY_ENGINES)} flagship + {len(_PAPER2_ENGINES)} Paper 2 + "
        f"{len(_PAPER3_ENGINES)} Paper 3 + {len(_PAPER4_ENGINES)} Paper 4 + "
        f"{len(_PAPER5_ENGINES)} Paper 5)"
        if ok
        else f"Failed: {failed}"
    )
    return ok, detail


def _audit_output_dir(out_dir: Path, expected_csvs: int | None = None, expected_pngs: int | None = None) -> tuple[bool, str]:
    if not out_dir.is_dir():
        return False, f"Missing directory: {out_dir}"
    csvs = sorted(out_dir.glob("*.csv"))
    pngs = sorted(out_dir.glob("*.png"))
    total_rows = 0
    bad_nan = 0
    bad_inf = 0
    issues: list[str] = []

    for cp in csvs:
        df = pd.read_csv(cp)
        total_rows += int(len(df))
        na_cnt = int(df.isna().sum().sum())
        num_df = df.select_dtypes(include=[np.number])
        inf_cnt = int((~np.isfinite(num_df.to_numpy(dtype=np.float64))).sum()) if not num_df.empty else 0
        bad_nan += na_cnt
        bad_inf += inf_cnt
        if na_cnt > 0 or inf_cnt > 0:
            issues.append(f"{cp.name}(na={na_cnt},inf={inf_cnt})")

    empty_pngs = [p.name for p in pngs if p.stat().st_size == 0]
    if empty_pngs:
        issues.append(f"empty_pngs={empty_pngs}")
    if expected_csvs is not None and len(csvs) != expected_csvs:
        issues.append(f"csv_count={len(csvs)}!={expected_csvs}")
    if expected_pngs is not None and len(pngs) != expected_pngs:
        issues.append(f"png_count={len(pngs)}!={expected_pngs}")

    ok = len(csvs) > 0 and bad_nan == 0 and bad_inf == 0 and not issues
    if ok:
        detail = f"{len(csvs)} CSVs ({total_rows} rows, 0 NaN, 0 Inf), {len(pngs)} PNG figures"
    else:
        detail = f"Issues: {issues}"
    return ok, detail


def _check_whitney_outputs() -> tuple[bool, str]:
    return _audit_output_dir(REPO_ROOT / "outputs" / "whitney")


def _check_icosahedral_phason_outputs() -> tuple[bool, str]:
    return _audit_output_dir(
        REPO_ROOT / "outputs" / "icosahedral_phason",
        expected_csvs=16,
        expected_pngs=7,
    )


def _check_curved_gr_gw_outputs() -> tuple[bool, str]:
    return _audit_output_dir(
        REPO_ROOT / "outputs" / "curved_gr_gw",
        expected_csvs=17,
        expected_pngs=5,
    )


def _check_emergent_matter_outputs() -> tuple[bool, str]:
    return _audit_output_dir(
        REPO_ROOT / "outputs" / "emergent_matter",
        expected_csvs=26,
        expected_pngs=11,
    )


def _check_lorentz_viability_outputs() -> tuple[bool, str]:
    ok, detail = _audit_output_dir(
        REPO_ROOT / "outputs" / "lorentz_viability",
        expected_csvs=15,
        expected_pngs=0,
    )
    fig_dir = REPO_ROOT / "papers" / "lorentz_viability_paper" / "figures"
    pngs = sorted(fig_dir.glob("*.png")) if fig_dir.is_dir() else []
    empty_pngs = [p.name for p in pngs if p.stat().st_size == 0]
    fig_ok = len(pngs) == 5 and not empty_pngs
    if ok and fig_ok:
        return True, f"{detail}, {len(pngs)} paper figures"
    return False, f"{detail}; paper_figs={len(pngs)} (empty={empty_pngs})"


def main() -> None:
    t0 = time.perf_counter()
    py_files = _collect_py_files()
    checks = [
        ("Syntax & Warnings (py_compile)", _check_py_compile(py_files)),
        ("Zero-FFT AST Audit", _check_zero_fft(py_files)),
        ("Zero Stale Sandbox Refs", _check_no_stale_sandbox_refs(py_files)),
        ("Live Engine Imports", _check_engine_imports()),
        ("Whitney CSV & Figure Integrity", _check_whitney_outputs()),
        ("Icosahedral-Phason CSV & Figs", _check_icosahedral_phason_outputs()),
        ("Curved-GR / GW / Tidal Outputs", _check_curved_gr_gw_outputs()),
        ("Emergent matter outputs", _check_emergent_matter_outputs()),
        ("Lorentz-Viability Outputs", _check_lorentz_viability_outputs()),
    ]

    print("=" * 78)
    print("kappa_equals_fifty — Repository Verification Audit")
    print("=" * 78)
    all_ok = True
    for name, (ok, detail) in checks:
        badge = "PASS" if ok else "FAIL"
        all_ok = all_ok and ok
        print(f"  [{badge}] {name:<32s} | {detail}")
    print("-" * 78)
    elapsed = time.perf_counter() - t0
    overall = "ALL CHECKS PASSED" if all_ok else "AUDIT FAILED"
    print(f"  {overall} in {elapsed:.2f}s")
    print("=" * 78)
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
