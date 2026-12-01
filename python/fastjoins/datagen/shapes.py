import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any, Optional

from fastjoins.datagen.dataset import Dataset
from fastjoins.datagen.zipf import sample_bounded_zipf, capped_zipf_degrees

INT64_MIN = int(np.iinfo(np.int64).min)
INT64_MAX = int(np.iinfo(np.int64).max)

SHAPES = ['matrix', 'line', 'star', 'triangle', 'cycle4', 'self_join']
KEY_MODES = ['zipf', 'all_equal', 'all_distinct']


# ==========================================================================
# 1. One Binary Relation
# ==========================================================================
def generate_relation(
    rng: np.random.Generator,
    num_rows: int,
    columns: Tuple[str, str],
    primary: str,
    variables: Dict[str, Dict[str, Any]],
    use_density: bool
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Generates R(u, v) as dense ranks 0..domain-1 (key transforms come later).

    primary is the join-key column that carries the Zipf skew.
    use_density=True : every (u, v) pair is distinct, so nnz = num_rows exactly and
                       density = num_rows / (|u| * |v|). Degrees of the primary key
                       follow a bounded Zipf, capped at the other column's domain.
    use_density=False: both columns are drawn independently with replacement,
                       each with its own variable's skew.
    """
    other = columns[1] if columns[0] == primary else columns[0]
    p_var, o_var = variables[primary], variables[other]
    info: Dict[str, Any] = {'rows_moved_by_cap': 0, 'density_fallback': False}

    # --- Not enough distinct cells for the requested density: sample with replacement ---
    if use_density and num_rows > p_var['domain'] * o_var['domain']:
        use_density = False
        info['density_fallback'] = True

    # --- Adversarial: every primary key distinct ---
    if p_var.get('distinct'):
        primary_vals = rng.permutation(p_var['domain'])[:num_rows].astype(np.int64)
        other_vals = sample_bounded_zipf(rng, o_var['domain'], o_var['skew'], num_rows)

    # --- Density mode: distinct pairs, Zipf degrees capped at |other| ---
    elif use_density:
        degrees, moved = capped_zipf_degrees(rng, p_var['domain'], p_var['skew'], num_rows, o_var['domain'])
        info['rows_moved_by_cap'] = moved
        primary_vals = np.repeat(np.arange(p_var['domain'], dtype=np.int64), degrees)
        other_vals = np.empty(num_rows, dtype=np.int64)
        start = 0
        for d in degrees.tolist():
            if d:
                other_vals[start:start + d] = rng.choice(o_var['domain'], size=d, replace=False)
                start += d

    # --- Independent sampling with replacement ---
    else:
        primary_vals = sample_bounded_zipf(rng, p_var['domain'], p_var['skew'], num_rows)
        other_vals = sample_bounded_zipf(rng, o_var['domain'], o_var['skew'], num_rows)

    order = rng.permutation(num_rows)
    df = pd.DataFrame({primary: primary_vals[order], other: other_vals[order]})
    return df[list(columns)], info


# ==========================================================================
# 2. Planted Cycles (every edge lies on at least one cycle)
# ==========================================================================
def generate_planted_cycle(
    rng: np.random.Generator,
    num_cycles: int,
    cycle_vars: List[str],
    variables: Dict[str, Dict[str, Any]],
    dedupe: bool
) -> Dict[str, pd.DataFrame]:
    """
    Samples num_cycles full cycles (one value per variable), then projects each
    consecutive pair into an edge relation. dedupe=True drops repeated edges,
    as the old Exp6 generator did.
    """
    values = {v: sample_bounded_zipf(rng, variables[v]['domain'], variables[v]['skew'], num_cycles)
              for v in cycle_vars}
    cycles = pd.DataFrame(values)
    edges: Dict[str, pd.DataFrame] = {}
    for i in range(len(cycle_vars)):
        u, v = cycle_vars[i], cycle_vars[(i + 1) % len(cycle_vars)]
        edge = cycles[[u, v]]
        if dedupe:
            edge = edge.drop_duplicates()
        edges[f'{u}{v}'] = edge.reset_index(drop=True)
    return edges


# ==========================================================================
# 3. Row-Level Knobs: duplicates, NULLs, key transforms
# ==========================================================================
def add_duplicate_rows(rng: np.random.Generator, df: pd.DataFrame, duplicate_rate: float) -> pd.DataFrame:
    """Replaces a fraction of rows with exact copies of other rows (same size)."""
    if duplicate_rate <= 0 or len(df) < 2:
        return df
    n_dup = int(round(duplicate_rate * len(df)))
    n_base = max(1, len(df) - n_dup)
    base = df.iloc[:n_base]
    copies = base.iloc[rng.integers(0, n_base, size=len(df) - n_base)]
    out = pd.concat([base, copies], ignore_index=True)
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


def add_nulls(rng: np.random.Generator, df: pd.DataFrame, columns: List[str], null_rate: float) -> pd.DataFrame:
    """Sets a fraction of each key column to NULL (nullable Int64 dtype)."""
    if null_rate <= 0 or len(df) == 0:
        return df
    df = df.copy()
    n_null = int(round(null_rate * len(df)))
    for col in columns:
        col_vals = df[col].astype('Int64')
        positions = rng.choice(len(df), size=n_null, replace=False)
        col_vals.iloc[positions] = pd.NA
        df[col] = col_vals
    return df


def check_key_transform(domain: int, key_offset: int, key_sign: int, key_stride: int) -> None:
    """The map k -> offset + sign * stride * k must stay inside int64 for k in 0..domain-1."""
    if key_sign not in (1, -1):
        raise ValueError("key_sign must be 1 or -1")
    if key_stride < 1:
        raise ValueError("key_stride must be >= 1")
    ends = [key_offset, key_offset + key_sign * key_stride * (domain - 1)]
    if min(ends) < INT64_MIN or max(ends) > INT64_MAX:
        raise ValueError(f"key transform leaves int64: offset={key_offset}, sign={key_sign}, "
                         f"stride={key_stride}, domain={domain}")


def transform_keys(values: pd.Series, key_offset: int, key_sign: int, key_stride: int) -> pd.Series:
    """Maps ranks to final key values; NULLs stay NULL. Done in Python ints, so no overflow."""
    if key_offset == 0 and key_sign == 1 and key_stride == 1:
        return values
    nullable = isinstance(values.dtype, pd.Int64Dtype)
    out = [None if pd.isna(v) else key_offset + key_sign * key_stride * int(v) for v in values.tolist()]
    return pd.Series(out, index=values.index, dtype='Int64' if nullable else np.int64)


# ==========================================================================
# 4. Shape Specifications
# ==========================================================================
def _shape_spec(shape: str, k: int, n_B: int, n_other: int, z: float) -> Dict[str, Any]:
    """
    Variables (domain, skew), relations (columns, primary key) and the pairwise
    plan for each shape. Hub variables carry n_B and the skew z.
    """
    hub = lambda: {'domain': n_B, 'skew': z, 'hub': True}
    side = lambda: {'domain': n_other, 'skew': 0.0, 'hub': False}

    if shape == 'matrix':
        variables = {'A': side(), 'B': hub(), 'C': side()}
        relations = [('R', ('A', 'B'), 'B'), ('S', ('B', 'C'), 'B')]
        plan = [{'left': 'R', 'right': 'S', 'on': ['B']}]

    elif shape == 'line':
        # X0 - X1 - ... - Xk, odd X are hubs, so every relation pairs a hub with a side
        if k < 2:
            raise ValueError("line needs k >= 2 relations")
        variables = {f'X{i}': (hub() if i % 2 == 1 else side()) for i in range(k + 1)}
        relations = []
        for i in range(1, k + 1):
            u, v = f'X{i - 1}', f'X{i}'
            relations.append((f'R{i}', (u, v), v if i % 2 == 1 else u))
        plan = [{'left': 'R1', 'right': 'R2', 'on': ['X1']}]
        for i in range(3, k + 1):
            plan.append({'left': f'step_{i - 3}', 'right': f'R{i}', 'on': [f'X{i - 1}']})

    elif shape == 'star':
        if k < 1:
            raise ValueError("star needs k >= 1 leaves")
        variables = {'id': side(), 'B': hub()}
        relations = [('center', ('id', 'B'), 'B')]
        for i in range(1, k + 1):
            variables[f'val_{i}'] = side()
            relations.append((f'leaf_{i}', ('B', f'val_{i}'), 'B'))
        plan = [{'left': 'center', 'right': 'leaf_1', 'on': ['B']}]
        for i in range(2, k + 1):
            plan.append({'left': f'step_{i - 2}', 'right': f'leaf_{i}', 'on': ['B']})

    elif shape == 'triangle':
        cyc = lambda: {'domain': n_other, 'skew': z, 'hub': False}
        variables = {'A': cyc(), 'B': hub(), 'C': cyc()}
        relations = [('R', ('A', 'B'), 'B'), ('S', ('B', 'C'), 'B'), ('T', ('C', 'A'), 'C')]
        plan = [{'left': 'R', 'right': 'S', 'on': ['B']},
                {'left': 'step_0', 'right': 'T', 'on': ['C', 'A']}]

    elif shape == 'cycle4':
        cyc = lambda: {'domain': n_other, 'skew': z, 'hub': False}
        variables = {'A': cyc(), 'B': hub(), 'C': cyc(), 'D': hub()}
        relations = [('R', ('A', 'B'), 'B'), ('S', ('B', 'C'), 'B'),
                     ('T', ('C', 'D'), 'D'), ('U', ('D', 'A'), 'D')]
        plan = [{'left': 'R', 'right': 'S', 'on': ['B']},
                {'left': 'step_0', 'right': 'T', 'on': ['C']},
                {'left': 'step_1', 'right': 'U', 'on': ['D', 'A']}]

    elif shape == 'self_join':
        variables = {'A': side(), 'B': hub()}
        relations = [('R', ('A', 'B'), 'B')]
        plan = [{'left': 'R', 'right': 'R2', 'on': ['B']}]

    else:
        raise ValueError(f"unknown shape '{shape}' (expected one of {SHAPES})")

    return {'variables': variables, 'relations': relations, 'plan': plan}


def _query_for(shape: str, relations: List[Tuple[str, Tuple[str, str], str]]) -> List[Dict[str, Any]]:
    query = [{'name': name, 'table': name, 'attrs': {c: c for c in cols}} for name, cols, _ in relations]
    if shape == 'self_join':
        # R(A,B) JOIN R(C,B): the same table, with column A renamed to variable C
        query.append({'name': 'R2', 'table': 'R', 'attrs': {'A': 'C', 'B': 'B'}})
    return query


# ==========================================================================
# 5. Generator v2 Entry Point
# ==========================================================================
def generate(
    shape: str,
    N: int,
    n_B: int,
    z: float = 0.0,
    density: Optional[float] = None,
    n_other: Optional[int] = None,
    k: int = 2,
    seed: int = 42,
    planted: bool = False,
    dedupe_planted: bool = True,
    duplicate_rate: float = 0.0,
    null_rate: float = 0.0,
    key_offset: int = 0,
    key_sign: int = 1,
    key_stride: int = 1,
    key_mode: str = 'zipf',
    name: Optional[str] = None
) -> Dataset:
    """
    Generates one seeded workload.

    N          rows per relation
    n_B        domain of the hub (join) variables -> selectivity knob
    z          bounded Zipf exponent of the hub variables, 0..3
    density    rho = N / (|hub| * |side|); sets the side domain and makes every
               (hub, side) pair distinct. None -> side domain n_other (default N // 2)
    k          line length (relations) or number of star leaves
    planted    triangle / cycle4: sample whole cycles and project them (old Exp6 style)
    duplicate_rate, null_rate         fractions of rows
    key_offset, key_sign, key_stride  rank k -> offset + sign * stride * k
                                      (stride 2^b gives "all keys = 0 mod 2^b")
    key_mode   'zipf' | 'all_equal' (one hub key) | 'all_distinct' (hub keys unique)
    """
    if key_mode not in KEY_MODES:
        raise ValueError(f"key_mode must be one of {KEY_MODES}")
    if N < 0 or n_B < 1:
        raise ValueError("N must be >= 0 and n_B >= 1")
    if not 0 <= z <= 3:
        raise ValueError("z must be in [0, 3]")
    for rate_name, rate in (('duplicate_rate', duplicate_rate), ('null_rate', null_rate)):
        if not 0 <= rate <= 1:
            raise ValueError(f"{rate_name} must be in [0, 1]")

    # --- Domains ---
    hub_domain = 1 if key_mode == 'all_equal' else (max(N, 1) if key_mode == 'all_distinct' else n_B)
    if density is not None:
        if not 0 < density <= 1:
            raise ValueError("density must be in (0, 1]")
        side_domain = max(1, int(round(N / (density * hub_domain))))
    else:
        side_domain = n_other if n_other is not None else max(1, N // 2)

    spec = _shape_spec(shape, k, hub_domain, side_domain, z)
    variables = spec['variables']
    for v in variables.values():
        if v['hub'] and key_mode == 'all_distinct':
            v['distinct'] = True
        if v['hub'] and key_mode == 'all_equal':
            v['skew'] = 0.0

    for var in variables.values():
        check_key_transform(var['domain'], key_offset, key_sign, key_stride)

    # --- One independent random stream per relation (stable if shapes grow) ---
    streams = np.random.SeedSequence(seed).spawn(len(spec['relations']) + 1)
    knob_rng = np.random.default_rng(streams[-1])

    # --- Relations ---
    tables: Dict[str, pd.DataFrame] = {}
    gen_info: Dict[str, Any] = {}
    if planted and shape in ('triangle', 'cycle4'):
        cycle_vars = ['A', 'B', 'C'] if shape == 'triangle' else ['A', 'B', 'C', 'D']
        edges = generate_planted_cycle(np.random.default_rng(streams[0]), N, cycle_vars, variables, dedupe_planted)
        for name_r, cols, _ in spec['relations']:
            tables[name_r] = edges[''.join(cols)]
    else:
        for i, (name_r, cols, primary) in enumerate(spec['relations']):
            rng = np.random.default_rng(streams[i])
            df, info = generate_relation(rng, N, cols, primary, variables, density is not None)
            tables[name_r] = df
            gen_info[name_r] = info

    # --- Row-level knobs (duplicates, NULLs, key transform) ---
    for name_r, cols, _ in spec['relations']:
        df = add_duplicate_rows(knob_rng, tables[name_r], duplicate_rate)
        df = add_nulls(knob_rng, df, list(cols), null_rate)
        for c in cols:
            df[c] = transform_keys(df[c], key_offset, key_sign, key_stride)
        tables[name_r] = df.reset_index(drop=True)

    params = {
        'shape': shape, 'N': N, 'n_B': n_B, 'z': z, 'density': density, 'k': k, 'seed': seed,
        'planted': planted, 'dedupe_planted': dedupe_planted,
        'duplicate_rate': duplicate_rate, 'null_rate': null_rate,
        'key_offset': key_offset, 'key_sign': key_sign, 'key_stride': key_stride, 'key_mode': key_mode,
        'hub_domain': hub_domain, 'side_domain': side_domain,
        'variable_domains': {v: d['domain'] for v, d in variables.items()},
        'variable_skews': {v: d['skew'] for v, d in variables.items()},
        'hub_variables': [v for v, d in variables.items() if d['hub']],
        'generation': gen_info,
    }
    if name is None:
        name = default_name(params)
    return Dataset(name, shape, tables, _query_for(shape, spec['relations']), spec['plan'], params)


def default_name(params: Dict[str, Any]) -> str:
    """A readable, unique folder name built from the parameters that change."""
    parts = [params['shape']]
    if params['shape'] in ('line', 'star'):
        parts.append(f"k{params['k']}")
    if params.get('planted'):
        parts.append('planted')
    parts += [f"N{params['N']}", f"nB{params['n_B']}", f"z{params['z']:g}"]
    if params['density'] is not None:
        parts.append(f"rho{params['density']:g}")
    if params['duplicate_rate']:
        parts.append(f"dup{params['duplicate_rate']:g}")
    if params['null_rate']:
        parts.append(f"null{params['null_rate']:g}")
    if params['key_mode'] != 'zipf':
        parts.append(params['key_mode'])
    if params['key_offset'] or params['key_sign'] != 1 or params['key_stride'] != 1:
        parts.append(f"keys{params['key_offset']}x{params['key_sign'] * params['key_stride']}")
    parts.append(f"s{params['seed']}")
    return '_'.join(parts)
