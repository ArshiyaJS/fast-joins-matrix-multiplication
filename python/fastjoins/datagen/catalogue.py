from typing import List, Dict, Any

from fastjoins.datagen.dataset import Dataset
from fastjoins.datagen.shapes import generate

# ==========================================================================
# Smoke Grid (baselines plan section 5, gate G3, laptop only)
# ==========================================================================
# shapes {matrix, line-3, star-2, triangle} x z {0, 0.8, 1.2}
#   x n_B {30, 100, 400} x rho {1e-1, 1e-2, 1e-3} x N {1e3, 1e4}  = 216 datasets

SMOKE_SHAPES: List[Dict[str, Any]] = [
    {'shape': 'matrix'},
    {'shape': 'line', 'k': 3},
    {'shape': 'star', 'k': 2},
    {'shape': 'triangle'},
]
SMOKE_Z = [0.0, 0.8, 1.2]
SMOKE_N_B = [30, 100, 400]
SMOKE_DENSITY = [1e-1, 1e-2, 1e-3]
SMOKE_N = [1_000, 10_000]


def smoke_configs(seed: int = 42) -> List[Dict[str, Any]]:
    configs = []
    for shape in SMOKE_SHAPES:
        for z in SMOKE_Z:
            for n_B in SMOKE_N_B:
                for rho in SMOKE_DENSITY:
                    for N in SMOKE_N:
                        configs.append({**shape, 'z': z, 'n_B': n_B, 'density': rho, 'N': N, 'seed': seed})
    return configs


def smoke_catalogue(seed: int = 42) -> List[Dataset]:
    return [generate(**cfg) for cfg in smoke_configs(seed)]
