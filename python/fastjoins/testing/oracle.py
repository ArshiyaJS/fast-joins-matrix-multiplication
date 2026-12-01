import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any

from fastjoins.testing.canonical import canonical_pairs, Bag, binding_key


class OracleDisagreement(AssertionError):
    """DuckDB and pandas gave different answers. The test fails loudly; neither is trusted."""


# ==========================================================================
# 1. Binary Join Oracle -> row-id pairs
# ==========================================================================
# Both oracles return the bag as (left_row, right_row) pairs, where the row ids
# are positions in df1 / df2. NULL keys never match (SQL inner-join semantics).

def _as_list(on: Any) -> List[str]:
    return [on] if isinstance(on, str) else list(on)


def _plain(series: pd.Series) -> pd.Series:
    """Categoricals become plain objects, so DuckDB compares values, not two ENUM types."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        return series.astype(object)
    return series


def duckdb_binary_pairs(df1: pd.DataFrame, df2: pd.DataFrame, left_on: Any, right_on: Any) -> np.ndarray:
    import duckdb
    left_keys, right_keys = _as_list(left_on), _as_list(right_on)
    l = pd.DataFrame({f'lk{i}': _plain(df1[k]) for i, k in enumerate(left_keys)})
    r = pd.DataFrame({f'rk{i}': _plain(df2[k]) for i, k in enumerate(right_keys)})
    l['_lrow'] = np.arange(len(df1), dtype=np.int64)
    r['_rrow'] = np.arange(len(df2), dtype=np.int64)

    con = duckdb.connect()
    try:
        con.register('l', l)
        con.register('r', r)
        condition = " AND ".join(f'l.lk{i} = r.rk{i}' for i in range(len(left_keys)))
        out = con.execute(f'SELECT l._lrow, r._rrow FROM l JOIN r ON {condition}').fetchnumpy()
    finally:
        con.close()
    pairs = np.column_stack([np.asarray(out['_lrow'], dtype=np.int64), np.asarray(out['_rrow'], dtype=np.int64)])
    return canonical_pairs(pairs)


def pandas_binary_pairs(df1: pd.DataFrame, df2: pd.DataFrame, left_on: Any, right_on: Any) -> np.ndarray:
    left_keys, right_keys = _as_list(left_on), _as_list(right_on)
    l = pd.DataFrame({f'k{i}': _plain(df1[k]) for i, k in enumerate(left_keys)})
    r = pd.DataFrame({f'k{i}': _plain(df2[k]) for i, k in enumerate(right_keys)})
    l['_lrow'] = np.arange(len(df1), dtype=np.int64)
    r['_rrow'] = np.arange(len(df2), dtype=np.int64)

    # --- pandas.merge matches NaN with NaN, so NULL keys are dropped first ---
    keys = [f'k{i}' for i in range(len(left_keys))]
    l = l.dropna(subset=keys)
    r = r.dropna(subset=keys)
    if len(l) == 0 or len(r) == 0:
        return canonical_pairs(np.empty((0, 2), dtype=np.int64))
    merged = l.merge(r, on=keys, how='inner')
    return canonical_pairs(merged[['_lrow', '_rrow']].to_numpy(dtype=np.int64))


def oracle_binary(df1: pd.DataFrame, df2: pd.DataFrame, left_on: Any, right_on: Any) -> np.ndarray:
    """DuckDB (primary) and pandas (secondary). Raises OracleDisagreement if they differ."""
    primary = duckdb_binary_pairs(df1, df2, left_on, right_on)
    secondary = pandas_binary_pairs(df1, df2, left_on, right_on)
    if not np.array_equal(primary, secondary):
        raise OracleDisagreement(f"DuckDB gave {len(primary)} pairs, pandas gave {len(secondary)}")
    return primary


# ==========================================================================
# 2. Multi-Way Join Oracle -> bag of bindings
# ==========================================================================
# query = [{'name': 'R', 'attrs': ['A', 'B'], 'table': R}, ...]  (LFTJ format;
# table columns are the variable names). Returns binding -> multiplicity, with
# bindings ordered by sorted variable name.

def query_variables(query: List[Dict[str, Any]]) -> List[str]:
    return sorted({a for rel in query for a in rel['attrs']})


def duckdb_multiway_bag(query: List[Dict[str, Any]]) -> Bag:
    import duckdb
    variables = query_variables(query)
    con = duckdb.connect()
    try:
        # --- NATURAL JOIN on shared variables; CROSS JOIN when there are none ---
        source = ''
        seen: set = set()
        for i, rel in enumerate(query):
            con.register(f'q{i}', rel['table'][list(rel['attrs'])])
            if i == 0:
                source = 'q0'
            else:
                joiner = 'NATURAL JOIN' if seen & set(rel['attrs']) else 'CROSS JOIN'
                source = f'{source} {joiner} q{i}'
            seen |= set(rel['attrs'])
        cols = ", ".join(f'"{v}"' for v in variables)
        sql = f'SELECT {cols}, COUNT(*) FROM {source} GROUP BY ALL'
        rows = con.execute(sql).fetchall()
    finally:
        con.close()
    return Bag({binding_key(row[:-1]): int(row[-1]) for row in rows})


def pandas_multiway_bag(query: List[Dict[str, Any]]) -> Bag:
    variables = query_variables(query)
    tables = [rel['table'][list(rel['attrs'])].dropna() for rel in query]
    out = tables[0]
    for t in tables[1:]:
        common = [c for c in t.columns if c in out.columns]
        out = out.merge(t, on=common, how='inner') if common else out.merge(t, how='cross')
    if len(out) == 0:
        return Bag({})
    counts = out.groupby(variables, sort=False, dropna=False).size()
    if len(variables) == 1:
        return Bag({binding_key((k,)): int(c) for k, c in counts.items()})
    return Bag({binding_key(k): int(c) for k, c in counts.items()})


def oracle_multiway(query: List[Dict[str, Any]]) -> Bag:
    """DuckDB (primary) and pandas (secondary). Raises OracleDisagreement if they differ."""
    primary = duckdb_multiway_bag(query)
    secondary = pandas_multiway_bag(query)
    if primary != secondary:
        raise OracleDisagreement(f"DuckDB bag size {primary.total()}, pandas bag size {secondary.total()}; "
                                 f"{primary.diff_summary(secondary)}")
    return primary
