"""Discrete pure-integer FSM, Zero-FFT local, and frustrated 12-face quasicrystal engines."""

from engines.frustrated_12face_fsm import (
    Frustrated12FaceFSM,
    QuasicrystalGraphBornInfeldSolver,
    VALID_FRUSTRATED_RULES,
)
from engines.global_120cell_fsm import Global120CellFSM, VALID_RULES
from engines.local_d3q18_automaton import (
    LocalKappa50LatticeGas,
    VALID_LOCAL_GAS_RULES,
    ZeroFFTLocalPortSolver,
)
from engines.pure_integer_gravity_fsm import PureIntegerGravityFSM
from engines.quasicrystal_nbody import QuasicrystalVariationalNBody
from engines.quasicrystal_optics_doran import (
    ExactDoranRiverBenchmark,
    QuasicrystalCausalWaveEngine,
    QuasicrystalRiverOptics,
)
from engines.quasicrystal_quantum_sector import (
    BackendAdjacencyBellAuditor,
    QuasicrystalInterferenceEngine,
)
from engines.quasicrystal_emergent_relativity import QuasicrystalEmergentRelativityEngine

__all__ = [
    "Global120CellFSM",
    "VALID_RULES",
    "LocalKappa50LatticeGas",
    "VALID_LOCAL_GAS_RULES",
    "ZeroFFTLocalPortSolver",
    "Frustrated12FaceFSM",
    "VALID_FRUSTRATED_RULES",
    "QuasicrystalGraphBornInfeldSolver",
    "QuasicrystalVariationalNBody",
    "PureIntegerGravityFSM",
    "QuasicrystalRiverOptics",
    "ExactDoranRiverBenchmark",
    "QuasicrystalCausalWaveEngine",
    "QuasicrystalInterferenceEngine",
    "BackendAdjacencyBellAuditor",
    "QuasicrystalEmergentRelativityEngine",
]
