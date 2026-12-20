"""Exact bare-metal algebraic constants for the kappa = 50 120-cell universe."""

import numpy as np

# Hard integer capacity per dodecahedral cell (12 directional + 38 internal)
KAPPA: int = 50

# Closed 120-cell on simply connected S^3 (120-fold universal cover of S^3 / I*)
N_CELLS: int = 120
N_FACES_PER_CELL: int = 12
N_ANTIPODAL_AXES: int = N_FACES_PER_CELL // 2
N_INTERNAL_SLOTS: int = KAPPA - N_FACES_PER_CELL
N_INTERNAL_PAIRS: int = N_INTERNAL_SLOTS // 2
N_SHARED_FACES: int = (N_CELLS * N_FACES_PER_CELL) // 2
N_EDGES_PER_FACE: int = 5

# Total binary state slots across the closed 120-cell (120 * 50 = 6,000)
TOTAL_120CELL_SLOTS: int = N_CELLS * KAPPA

# Golden ratio
PHI: float = float((1.0 + np.sqrt(5.0)) / 2.0)

# Bare-metal directional face partition fraction (12 / 50 = 0.2400)
BASE_FACE_FRACTION: float = N_FACES_PER_CELL / KAPPA

# Phase 2: Local flat-3D FCHC D3Q18 + 32-slot register (18 + 32 = 50 = KAPPA)
N_D3Q18_PORTS: int = 18
N_D3Q18_ANTIPODAL_AXES: int = N_D3Q18_PORTS // 2
N_D3Q18_INTERNAL_SLOTS: int = KAPPA - N_D3Q18_PORTS
LOCAL_D3Q18_FACE_FRACTION: float = N_D3Q18_PORTS / KAPPA

# Exact dimensionless Burkert core constants & galactic surface-density calibration
BURKERT_F_B_MAX: float = 0.508967
BURKERT_PC_OVER_PCAP: float = 8.120770
SIGMA_POCKET_GALAXY_MSUN_PC2: float = 169.472315
SIGMA_TARGET_DIMLESS: float = float(1.0 / (BURKERT_F_B_MAX * np.pi))

# Phase 3: Genuine regular-dodecahedral dihedral frustration (6D -> 3D quasicrystal)
THETA_DODECA_DEG: float = float(np.degrees(np.arccos(-1.0 / np.sqrt(5.0))))
FRUSTRATION_WEDGE_DEG: float = float(360.0 - 3.0 * THETA_DODECA_DEG)
GAMMA_GEOM: float = float(
    np.sin(np.radians(2.0 * FRUSTRATION_WEDGE_DEG / 3.0))
    / np.radians(2.0 * FRUSTRATION_WEDGE_DEG / 3.0)
)


