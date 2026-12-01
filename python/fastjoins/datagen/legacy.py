import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any

from fastjoins.datagen.dataset import Dataset

# ==========================================================================
# Legacy Mode: reproduces the old Exp1-6 tables row for row
# ==========================================================================
# These functions are kept byte-for-byte equivalent to
#   src/encoders/workload_generator_zipfianSkewSelectivity.py
#   generate_triangle_query() in run_benchmark_joins.py / benchmark_leapfrog.py
# so results produced with the old Python baselines stay comparable.
# Do not "fix" them here (the clipping and the modulo are part of the old data);
# generator v2 in shapes.py is where the fixes live.


def legacy_zipfian_relation(
    num_tuples: int,
    domain_size_A: int,
    domain_size_B: int,
    skew_factor_B: float,
    col_A_name: str = 'A',
    col_B_name: str = 'B',
    seed: int = 42
) -> pd.DataFrame:
    """Same as generate_zipfian_relation (numpy zipf, clipped to domain_size_B - 1)."""
    rng = np.random.default_rng(seed)
    domain_A = np.arange(domain_size_A)
    column_A = rng.choice(domain_A, size=num_tuples, replace=True)

    if skew_factor_B > 0:
        zipf_param = skew_factor_B + 1
        column_B = rng.zipf(a=zipf_param, size=num_tuples) - 1
        column_B = np.clip(column_B, 0, domain_size_B - 1)
    else:
        domain_B = np.arange(domain_size_B)
        column_B = rng.choice(domain_B, size=num_tuples, replace=True)

    df = pd.DataFrame({
        col_A_name: column_A,
        col_B_name: column_B
    })
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def legacy_matrix_query(N: int, n_A: int, n_B: int, n_C: int, skew_b: float, base_seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    R = legacy_zipfian_relation(N, n_A, n_B, skew_b, 'A', 'B', seed=base_seed)
    S = legacy_zipfian_relation(N, n_C, n_B, skew_b, 'C', 'B', seed=base_seed + 1)
    S = S[['B', 'C']]
    return R, S


def legacy_star_query(N: int, num_leaves: int, domain_center_b: int, skew_b: float, base_seed: int = 42) -> Tuple[pd.DataFrame, List[pd.DataFrame]]:
    center_table = legacy_zipfian_relation(N, int(N * 0.5), domain_center_b, skew_b, 'id', 'B', seed=base_seed)
    leaves = []
    for i in range(num_leaves):
        leaf_df = legacy_zipfian_relation(int(N * 0.8), int(N * 0.4), domain_center_b, skew_b,
                                          f'val_{i+1}', 'B', seed=base_seed + 10 + i)
        leaves.append(leaf_df[['B', f'val_{i+1}']])
    return center_table, leaves


def legacy_path_query(N: int, path_length: int, domain_sizes: List[int], skew_factors: List[float], base_seed: int = 42) -> List[pd.DataFrame]:
    if len(domain_sizes) != path_length + 1 or len(skew_factors) != path_length:
        raise ValueError("Domain/skew list sizes do not match path length.")
    relations = []
    for i in range(path_length):
        relations.append(legacy_zipfian_relation(
            N, domain_sizes[i], domain_sizes[i + 1], skew_factors[i],
            f'X_{i}', f'X_{i+1}', seed=base_seed + i * 100
        ))
    return relations


def legacy_triangle_query(N: int = 1_000, domain_size: int = 100, skew_z: float = 1.0, seed: int = 42) -> Dict[str, pd.DataFrame]:
    """Same as the Exp6 generate_triangle_query (global np.random, modulo, deduped edges)."""
    np.random.seed(seed)

    if skew_z == 0.0:
        a_vals = np.random.randint(0, domain_size, size=N)
        b_vals = np.random.randint(0, domain_size, size=N)
        c_vals = np.random.randint(0, domain_size, size=N)
    else:
        a_param = max(1.01, 1.0 + skew_z)
        a_vals = (np.random.zipf(a=a_param, size=N) - 1) % domain_size
        b_vals = (np.random.zipf(a=a_param, size=N) - 1) % domain_size
        c_vals = (np.random.zipf(a=a_param, size=N) - 1) % domain_size

    triangles = pd.DataFrame({'A': a_vals, 'B': b_vals, 'C': c_vals})
    R = triangles[['A', 'B']].drop_duplicates().reset_index(drop=True)
    S = triangles[['B', 'C']].drop_duplicates().reset_index(drop=True)
    T = triangles[['C', 'A']].drop_duplicates().reset_index(drop=True)
    return {'R': R, 'S': S, 'T': T}


# ==========================================================================
# Exp1-6 Catalogue (same configurations as run_benchmark_joins.py)
# ==========================================================================
def _identity_query(tables: Dict[str, pd.DataFrame]) -> List[Dict[str, Any]]:
    return [{'name': n, 'table': n, 'attrs': {c: c for c in df.columns}} for n, df in tables.items()]


def legacy_dataset(experiment: str, value: Any) -> Dataset:
    """
    Builds one old experiment configuration, e.g. legacy_dataset('Exp1_Skew', 0.8).
    `value` is the swept parameter: z, N, or the domain size, as in the old scripts.
    For Exp2 it is a tuple (N, z).
    """
    if experiment == 'Exp1_Skew':
        R, S = legacy_matrix_query(1_000, 500, 100, 500, value)
        tables, shape, params = {'R': R, 'S': S}, 'matrix', {'N': 1_000, 'n_B': 100, 'z': value}
        plan = [{'left': 'R', 'right': 'S', 'on': ['B']}]
    elif experiment == 'Exp2_Scalability':
        N, z = value
        R, S = legacy_matrix_query(N, N // 2, 100, N // 2, z)
        tables, shape, params = {'R': R, 'S': S}, 'matrix', {'N': N, 'n_B': 100, 'z': z}
        plan = [{'left': 'R', 'right': 'S', 'on': ['B']}]
    elif experiment == 'Exp3_Selectivity':
        R, S = legacy_matrix_query(1_000, 500, value, 500, 1.0)
        tables, shape, params = {'R': R, 'S': S}, 'matrix', {'N': 1_000, 'n_B': value, 'z': 1.0}
        plan = [{'left': 'R', 'right': 'S', 'on': ['B']}]
    elif experiment in ('Exp4a_Star_Skew', 'Exp4b_Star_Scalability', 'Exp4c_Star_Selectivity'):
        N, n_B, z = {'Exp4a_Star_Skew': (1_000, 100, value),
                     'Exp4b_Star_Scalability': (value, 100, 1.0),
                     'Exp4c_Star_Selectivity': (1_000, value, 1.0)}[experiment]
        center, leaves = legacy_star_query(N, 2, n_B, z)
        tables, shape, params = {'center': center, 'leaf_0': leaves[0], 'leaf_1': leaves[1]}, 'star', {'N': N, 'n_B': n_B, 'z': z}
        plan = [{'left': 'center', 'right': 'leaf_0', 'on': ['B']},
                {'left': 'step_0', 'right': 'leaf_1', 'on': ['B']}]
    elif experiment in ('Exp5a_Line_Skew', 'Exp5b_Line_Scalability', 'Exp5c_Line_Selectivity'):
        N, mid, z = {'Exp5a_Line_Skew': (1_000, 100, value),
                     'Exp5b_Line_Scalability': (value, 100, 1.0),
                     'Exp5c_Line_Selectivity': (1_000, value, 1.0)}[experiment]
        rels = legacy_path_query(N, 2, [500, mid, 500], [z, z])
        tables, shape, params = {'R1': rels[0], 'R2': rels[1]}, 'line', {'N': N, 'n_B': mid, 'z': z}
        plan = [{'left': 'R1', 'right': 'R2', 'on': ['X_1']}]
    elif experiment in ('Exp6a_Triangle_Skew', 'Exp6b_Triangle_Scalability', 'Exp6c_Triangle_Selectivity'):
        N, dom, z = {'Exp6a_Triangle_Skew': (1_000, 100, value),
                     'Exp6b_Triangle_Scalability': (value, 100, 1.0),
                     'Exp6c_Triangle_Selectivity': (1_000, value, 1.0)}[experiment]
        tables, shape, params = legacy_triangle_query(N, dom, z), 'triangle', {'N': N, 'n_B': dom, 'z': z}
        plan = [{'left': 'R', 'right': 'S', 'on': ['B']},
                {'left': 'step_0', 'right': 'T', 'on': ['C', 'A']}]
    else:
        raise ValueError(f"unknown legacy experiment '{experiment}'")

    params = {'legacy': True, 'experiment': experiment, 'value': value, 'shape': shape, 'seed': 42, **params}
    value_tag = 'x'.join(f'{v:g}' for v in value) if isinstance(value, tuple) else f'{value:g}'
    name = f"legacy_{experiment}_{value_tag}"
    return Dataset(name, shape, tables, _identity_query(tables), plan, params)


LEGACY_EXPERIMENTS: Dict[str, List[Any]] = {
    'Exp1_Skew': [0.0, 0.8, 1.2],
    'Exp2_Scalability': [(N, z) for N in [50, 150, 300] for z in [0.0, 1.2]],
    'Exp3_Selectivity': [30, 100, 400],
    'Exp4a_Star_Skew': [0.0, 0.8, 1.2],
    'Exp4b_Star_Scalability': [50, 150, 300],
    'Exp4c_Star_Selectivity': [30, 100, 400],
    'Exp5a_Line_Skew': [0.0, 0.8, 1.2],
    'Exp5b_Line_Scalability': [50, 150, 300],
    'Exp5c_Line_Selectivity': [30, 100, 400],
    'Exp6a_Triangle_Skew': [0.0, 0.8, 1.2],
    'Exp6b_Triangle_Scalability': [100, 500, 1_000],
    'Exp6c_Triangle_Selectivity': [30, 100, 300],
}


def legacy_catalogue() -> List[Dataset]:
    """Every old Exp1-6 configuration as a Dataset."""
    return [legacy_dataset(exp, v) for exp, values in LEGACY_EXPERIMENTS.items() for v in values]
