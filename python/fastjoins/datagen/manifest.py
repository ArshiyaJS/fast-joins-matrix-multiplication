import os
import subprocess
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any, Optional

from fastjoins.datagen.dataset import Dataset
from fastjoins.datagen.zipf import fit_bounded_zipf

GENERATOR_VERSION = "datagen-v2.0"


# ==========================================================================
# 1. Provenance
# ==========================================================================
def generator_git_hash() -> str:
    """Commit of the repo the generator lives in ('unknown' outside git)."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=here, capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return 'unknown'
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', '.'], cwd=here,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return out.stdout.strip() + ('-dirty' if dirty else '')
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


# ==========================================================================
# 2. Exact Full-Join Output Size (DuckDB, bag semantics)
# ==========================================================================
def exact_output_size(dataset: Dataset) -> int:
    """
    Bag size of the natural join of every query relation (columns renamed to
    their variables; NULL keys never match), computed WITHOUT materialising it.

    Counting by variable elimination: each relation becomes a factor
    (vars..., count). Eliminating a variable v joins every factor that mentions
    v, multiplies their counts and sums v out. For acyclic queries this is
    Yannakakis-style counting, so a star with 2.4e10 output rows is counted in
    milliseconds. Counts are HUGEINT (128-bit) inside DuckDB and come back as
    exact Python ints.
    """
    import duckdb
    con = duckdb.connect()
    try:
        # --- One counted factor per query relation ---
        factors: List[Tuple[str, List[str]]] = []
        for i, rel in enumerate(dataset.query):
            variables = list(rel['attrs'].values())
            con.register(f"raw_{i}", dataset.relation(rel['name']))
            cols = ", ".join(f'"{v}"' for v in variables)
            not_null = " AND ".join(f'"{v}" IS NOT NULL' for v in variables)
            con.execute(f'CREATE TEMP TABLE f{i} AS SELECT {cols}, CAST(COUNT(*) AS HUGEINT) AS c_f{i} '
                        f'FROM raw_{i} WHERE {not_null} GROUP BY {cols}')
            factors.append((f"f{i}", variables))

        # --- Eliminate variables, smallest resulting factor first ---
        next_id = len(factors)
        remaining = {v for _, vs in factors for v in vs}
        while remaining:
            def cost(v: str) -> Tuple[int, int]:
                touching = [vs for _, vs in factors if v in vs]
                return (len({u for vs in touching for u in vs}), len(touching))
            v = min(sorted(remaining), key=cost)
            touching = [(name, vs) for name, vs in factors if v in vs]
            keep = sorted({u for _, vs in touching for u in vs} - {v})

            new_name = f"f{next_id}"
            next_id += 1
            product = " * ".join(f"c_{name}" for name, _ in touching)
            source = " NATURAL JOIN ".join(name for name, _ in touching)
            if keep:
                cols = ", ".join(f'"{u}"' for u in keep)
                con.execute(f'CREATE TEMP TABLE {new_name} AS SELECT {cols}, SUM({product}) AS c_{new_name} '
                            f'FROM {source} GROUP BY {cols}')
            else:
                con.execute(f'CREATE TEMP TABLE {new_name} AS SELECT COALESCE(SUM({product}), 0) AS c_{new_name} '
                            f'FROM {source}')
            factors = [(name, vs) for name, vs in factors if v not in vs] + [(new_name, keep)]
            remaining.discard(v)

        # --- Disconnected components multiply ---
        total = 1
        for name, _ in factors:
            value = con.execute(f"SELECT CAST(c_{name} AS VARCHAR) FROM {name}").fetchone()
            total *= int(value[0]) if value and value[0] is not None else 0
        return total
    finally:
        con.close()


# ==========================================================================
# 3. Per-Relation Statistics
# ==========================================================================
def column_stats(series: pd.Series, domain: Optional[int], top_k: int, fit_zipf: bool) -> Dict[str, Any]:
    non_null = series.dropna()
    counts = non_null.value_counts(sort=True)
    stats: Dict[str, Any] = {
        'distinct': int(non_null.nunique()),
        'nulls': int(series.isna().sum()),
        'min': int(non_null.min()) if len(non_null) else None,
        'max': int(non_null.max()) if len(non_null) else None,
        'top_k': [[int(k), int(c)] for k, c in counts.head(top_k).items()],
        'top1_fraction': float(counts.iloc[0] / len(non_null)) if len(non_null) else 0.0,
    }
    if domain is not None:
        stats['domain'] = int(domain)
    # --- Zipf fit is only meaningful on the skewed (hub) key columns ---
    if fit_zipf and domain is not None and len(non_null):
        stats['zipf_fit'] = round(fit_bounded_zipf(counts.to_numpy(), int(domain)), 4)
    return stats


def relation_stats(df: pd.DataFrame, domains: Dict[str, int], hubs: List[str], top_k: int = 5) -> Dict[str, Any]:
    cols = list(df.columns)
    stats: Dict[str, Any] = {
        'rows': int(len(df)),
        'duplicate_rows': int(df.duplicated().sum()),
        'columns': {c: column_stats(df[c], domains.get(c), top_k, c in hubs) for c in cols},
    }
    # --- Density of the relation as a |u| x |v| 0/1 matrix ---
    if len(cols) == 2 and all(c in domains for c in cols):
        nnz = int(len(df.dropna().drop_duplicates()))
        cells = int(domains[cols[0]]) * int(domains[cols[1]])
        stats['nnz'] = nnz
        stats['density'] = nnz / cells if cells else 0.0
    return stats


# ==========================================================================
# 4. Manifest
# ==========================================================================
def build_manifest(dataset: Dataset, compute_output_size: bool = True) -> Dict[str, Any]:
    """Everything needed to reproduce and describe the dataset (also the cost-model input)."""
    domains: Dict[str, int] = dict(dataset.params.get('variable_domains', {}))
    hubs: List[str] = list(dataset.params.get('hub_variables', []))
    relations: Dict[str, Any] = {}
    for table_name, df in dataset.tables.items():
        relations[table_name] = relation_stats(df, domains, hubs)

    manifest: Dict[str, Any] = {
        'name': dataset.name,
        'shape': dataset.shape,
        'generator': GENERATOR_VERSION,
        'generator_git_hash': generator_git_hash(),
        'params': dataset.params,
        'versions': {'numpy': np.__version__, 'pandas': pd.__version__},
        'query': dataset.query,
        'plan': dataset.plan,
        'relations': relations,
    }
    if compute_output_size:
        manifest['output_size'] = exact_output_size(dataset)
    dataset.manifest = manifest
    return manifest
