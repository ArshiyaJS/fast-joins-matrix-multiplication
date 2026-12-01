# tests/core/test_modes.py
import pytest
import numpy as np
import pandas as pd
from collections import Counter

import fastjoins
from fastjoins import run, OutputTooLarge


def _random_pair(seed, n=60, domain=8):
    rng = np.random.default_rng(seed)
    df1 = pd.DataFrame({'key': rng.integers(0, domain, n), 'val_a': rng.integers(0, 1000, n)})
    df2 = pd.DataFrame({'key': rng.integers(0, domain, n), 'val_b': rng.integers(0, 1000, n)})
    return df1, df2


def _bag(df: pd.DataFrame, columns):
    return Counter(map(tuple, df[columns].itertuples(index=False, name=None)))


# ==========================================================================
# 1. Binary Joins: count / materialise agree with pandas.merge as a bag
# ==========================================================================
@pytest.mark.parametrize("seed", range(5))
def test_binary_count_equals_materialise_equals_pandas(seed):
    """Test Case 1: count == len(materialise) == len(pandas.merge), and the bags are equal."""
    df1, df2 = _random_pair(seed)
    expected = pd.merge(df1, df2, on='key', how='inner')

    count, _ = run('_debug_nested_loop', [df1, df2], {'on': 'key'}, mode='count')
    result, diag = run('_debug_nested_loop', [df1, df2], {'on': 'key'}, mode='materialise')

    assert count == len(result) == len(expected) == diag['output_count']
    assert _bag(result, ['key', 'val_a', 'val_b']) == _bag(expected, ['key', 'val_a', 'val_b'])


def test_binary_factorised_is_rejected():
    """Test Case 2: Binary joins do not support factorised mode."""
    df1, df2 = _random_pair(0)
    with pytest.raises(ValueError, match="does not support"):
        run('_debug_nested_loop', [df1, df2], {'on': 'key'}, mode='factorised')


def test_raw_row_ids_are_positions_in_the_inputs():
    """Test Case 2b: decode=False returns row ids into df1/df2, even after NULL rows were dropped."""
    df1 = pd.DataFrame({'key': [np.nan, 5.0, np.nan, 7.0]})
    df2 = pd.DataFrame({'key': [7.0, np.nan, 5.0]})
    raw, _ = run('_debug_nested_loop', [df1, df2], {'on': 'key'}, mode='materialise', decode=False)
    pairs = sorted(zip(raw['columns']['left_row'].tolist(), raw['columns']['right_row'].tolist()))
    assert pairs == [(1, 2), (3, 0)]


# ==========================================================================
# 2. Output Budget
# ==========================================================================
def test_materialise_over_budget_raises_output_too_large():
    """Test Case 3: materialise raises OutputTooLarge instead of running out of memory."""
    df1 = pd.DataFrame({'key': [7] * 100})
    df2 = pd.DataFrame({'key': [7] * 100})
    with pytest.raises(OutputTooLarge):
        run('_debug_nested_loop', [df1, df2], {'on': 'key'}, mode='materialise', output_budget=9_999)


def test_count_ignores_budget():
    """Test Case 4: count mode never allocates output, so the budget does not apply."""
    df1 = pd.DataFrame({'key': [7] * 100})
    df2 = pd.DataFrame({'key': [7] * 100})
    count, _ = run('_debug_nested_loop', [df1, df2], {'on': 'key'}, mode='count', output_budget=1)
    assert count == 10_000


def test_output_too_large_is_a_runtime_error():
    """Test Case 5: OutputTooLarge can be caught as a RuntimeError."""
    assert issubclass(fastjoins.OutputTooLarge, RuntimeError)


# ==========================================================================
# 3. Multi-Way Joins: count / materialise / factorised agree
# ==========================================================================
def _triangle(seed, n=25, domain=4):
    rng = np.random.default_rng(seed)
    R = pd.DataFrame({'A': rng.integers(0, domain, n), 'B': rng.integers(0, domain, n)})
    S = pd.DataFrame({'B': rng.integers(0, domain, n), 'C': rng.integers(0, domain, n)})
    T = pd.DataFrame({'C': rng.integers(0, domain, n), 'A': rng.integers(0, domain, n)})
    query = [
        {'name': 'R', 'attrs': ['A', 'B'], 'table': R},
        {'name': 'S', 'attrs': ['B', 'C'], 'table': S},
        {'name': 'T', 'attrs': ['C', 'A'], 'table': T},
    ]
    expected = R.merge(S, on='B').merge(T, on=['C', 'A'])
    return query, expected


@pytest.mark.parametrize("seed", range(3))
def test_multiway_modes_agree_with_pandas(seed):
    """Test Case 6: Triangle bag from all three modes equals the pandas.merge bag."""
    query, expected = _triangle(seed)
    plan = {'variable_order': ['A', 'B', 'C']}

    count, _ = run('_debug_nested_loop_multiway', query, plan, mode='count')
    materialised, _ = run('_debug_nested_loop_multiway', query, plan, mode='materialise')
    factorised, _ = run('_debug_nested_loop_multiway', query, plan, mode='factorised')

    assert count == len(materialised) == len(expected) == int(factorised['_multiplicity'].sum())
    assert _bag(materialised, ['A', 'B', 'C']) == _bag(expected, ['A', 'B', 'C'])

    # --- factorised: unique bindings, multiplicity expands to the same bag ---
    assert not factorised.duplicated(subset=['A', 'B', 'C']).any()
    unrolled = Counter({tuple(r[:3]): r[3] for r in factorised.itertuples(index=False, name=None)})
    assert unrolled == _bag(expected, ['A', 'B', 'C'])


def test_multiway_duplicate_rows_multiply():
    """Test Case 7: Duplicate rows in every relation multiply the multiplicity (3 * 2 = 6)."""
    R = pd.DataFrame({'A': [1, 1, 1], 'B': [2, 2, 2]})
    S = pd.DataFrame({'B': [2, 2], 'C': [3, 3]})
    query = [{'name': 'R', 'attrs': ['A', 'B'], 'table': R},
             {'name': 'S', 'attrs': ['B', 'C'], 'table': S}]
    factorised, _ = run('_debug_nested_loop_multiway', query, mode='factorised')
    assert len(factorised) == 1
    assert int(factorised['_multiplicity'].iloc[0]) == 6


def test_multiway_project_mode_reserved():
    """Test Case 8: project mode is reserved for the MM phase."""
    query, _ = _triangle(0)
    with pytest.raises(ValueError):
        run('_debug_nested_loop_multiway', query, mode='project')
