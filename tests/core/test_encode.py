# tests/core/test_encode.py
import pytest
import numpy as np
import pandas as pd
from collections import Counter

from fastjoins import run, join

INT64_MIN = np.iinfo(np.int64).min
INT64_MAX = np.iinfo(np.int64).max


def _bag(df: pd.DataFrame, columns):
    return Counter(map(tuple, df[columns].itertuples(index=False, name=None)))


def _nested(df1, df2, plan, **kwargs):
    return run('_debug_nested_loop', [df1, df2], plan, mode='materialise', **kwargs)


# ==========================================================================
# 1. Integer Keys
# ==========================================================================
def test_int64_extremes_are_ordinary_keys():
    """Test Case 1: INT64_MIN, INT64_MAX, 0 and -1 join like any other key (no sentinels)."""
    keys = [INT64_MIN, INT64_MAX, 0, -1, 5]
    df1 = pd.DataFrame({'key': np.array(keys, dtype=np.int64), 'val_a': range(5)})
    df2 = pd.DataFrame({'key': np.array([INT64_MAX, INT64_MIN, -1, 7], dtype=np.int64), 'val_b': range(4)})
    result, _ = _nested(df1, df2, {'on': 'key'})
    assert sorted(result['key'].tolist()) == sorted([INT64_MIN, INT64_MAX, -1])


def test_sparse_and_negative_keys():
    """Test Case 2: Very sparse and negative key values (catches 'array indexed by key')."""
    df1 = pd.DataFrame({'key': [1, 10 ** 12, 2 ** 62, -(2 ** 40)]})
    df2 = pd.DataFrame({'key': [2 ** 62, -(2 ** 40), 3]})
    result, _ = _nested(df1, df2, {'on': 'key'})
    assert sorted(result['key'].tolist()) == sorted([2 ** 62, -(2 ** 40)])


def test_int32_and_int64_sides_match():
    """Test Case 3: Mixed integer widths are cast to int64 and still match."""
    df1 = pd.DataFrame({'key': np.array([1, 2, 3], dtype=np.int32)})
    df2 = pd.DataFrame({'key': np.array([2, 3, 4], dtype=np.int64)})
    count, _ = run('_debug_nested_loop', [df1, df2], {'on': 'key'}, mode='count')
    assert count == 2


# ==========================================================================
# 2. Float Keys
# ==========================================================================
def test_integral_floats_are_accepted():
    """Test Case 4: 1.0 joins with 1."""
    df1 = pd.DataFrame({'key': [1.0, 2.0]})
    df2 = pd.DataFrame({'key': [1, 3]})
    count, _ = run('_debug_nested_loop', [df1, df2], {'on': 'key'}, mode='count')
    assert count == 1


def test_fractional_floats_are_rejected():
    """Test Case 5: Fractional float keys raise ValueError (float keys are out of scope)."""
    df1 = pd.DataFrame({'key': [1.5, 2.0]})
    df2 = pd.DataFrame({'key': [1, 2]})
    with pytest.raises(ValueError, match="fractional"):
        run('_debug_nested_loop', [df1, df2], {'on': 'key'}, mode='count')


# ==========================================================================
# 3. String and Categorical Keys (shared dictionary)
# ==========================================================================
def test_string_keys_use_a_shared_dictionary():
    """Test Case 6: Equal strings on both sides get the same code and match."""
    df1 = pd.DataFrame({'key': ['x', 'y', 'z', 'y'], 'val_a': range(4)})
    df2 = pd.DataFrame({'key': ['y', 'w', 'x'], 'val_b': range(3)})
    expected = pd.merge(df1, df2, on='key')
    result, _ = _nested(df1, df2, {'on': 'key'})
    assert _bag(result, ['key', 'val_a', 'val_b']) == _bag(expected, ['key', 'val_a', 'val_b'])


def test_categorical_keys():
    """Test Case 7: Categorical keys are dictionary-encoded too."""
    df1 = pd.DataFrame({'key': pd.Categorical(['a', 'b', 'a'])})
    df2 = pd.DataFrame({'key': pd.Categorical(['a', 'c'])})
    count, _ = run('_debug_nested_loop', [df1, df2], {'on': 'key'}, mode='count')
    assert count == 2


def test_mixed_numeric_and_string_keys_rejected():
    """Test Case 8: One side numeric and the other string raises ValueError."""
    df1 = pd.DataFrame({'key': [1, 2]})
    df2 = pd.DataFrame({'key': ['1', '2']})
    with pytest.raises(ValueError, match="mix numeric"):
        run('_debug_nested_loop', [df1, df2], {'on': 'key'}, mode='count')


# ==========================================================================
# 4. NULL Keys (filtered in Python, counted in diagnostics)
# ==========================================================================
def test_null_keys_dropped_and_counted():
    """Test Case 9: NaN keys never match; dropped rows are reported."""
    df1 = pd.DataFrame({'key': [1, np.nan, 3], 'val_a': ['a', 'b', 'c']})
    df2 = pd.DataFrame({'key': [1, 3, np.nan], 'val_b': ['x', 'y', 'z']})
    result, diag = _nested(df1, df2, {'on': 'key'})
    assert len(result) == 2
    assert diag['null_rows_dropped'] == 2
    assert set(result['val_a']) == {'a', 'c'}


def test_null_on_both_sides_do_not_match():
    """Test Case 10: NULL never equals NULL in an inner join."""
    df1 = pd.DataFrame({'key': [None, None]}, dtype=object)
    df2 = pd.DataFrame({'key': [None]}, dtype=object)
    count, diag = run('_debug_nested_loop', [df1, df2], {'on': 'key'}, mode='count')
    assert count == 0
    assert diag['null_rows_dropped'] == 3


def test_empty_after_null_filtering_keeps_schema():
    """Test Case 11: All-NULL input gives an empty result with the right columns."""
    df1 = pd.DataFrame({'key': [np.nan], 'val_a': [1]})
    df2 = pd.DataFrame({'key': [1.0], 'val_b': [2]})
    result, _ = _nested(df1, df2, {'on': 'key'})
    assert len(result) == 0
    assert list(result.columns) == ['key', 'val_a', 'val_b']


# ==========================================================================
# 5. Key Names, Payload Collisions and Composite Keys
# ==========================================================================
def test_different_key_names():
    """Test Case 12: left_on != right_on keeps both key columns, like pandas.merge."""
    df1 = pd.DataFrame({'a_id': [1, 2], 'val_a': [10, 20]})
    df2 = pd.DataFrame({'b_id': [2, 2], 'val_b': [30, 40]})
    expected = pd.merge(df1, df2, left_on='a_id', right_on='b_id')
    result, _ = _nested(df1, df2, {'left_on': 'a_id', 'right_on': 'b_id'})
    assert list(result.columns) == list(expected.columns)
    assert _bag(result, list(expected.columns)) == _bag(expected, list(expected.columns))


def test_colliding_payload_columns_match_pandas_names():
    """Test Case 13: Colliding payload names get the same suffixes as pandas.merge."""
    df1 = pd.DataFrame({'key': [1, 2], 'val': ['foo1', 'foo2']})
    df2 = pd.DataFrame({'key': [1, 2], 'val': ['bar1', 'bar2']})
    expected = pd.merge(df1, df2, on='key', suffixes=('_left', '_right'))
    result, _ = join(df1, df2, 'key', '_debug_nested_loop')
    assert list(result.columns) == list(expected.columns)
    assert _bag(result, list(expected.columns)) == _bag(expected, list(expected.columns))


def test_composite_two_column_key():
    """Test Case 14: A join on (C, A) matches pandas.merge(on=['C', 'A'])."""
    rng = np.random.default_rng(3)
    df1 = pd.DataFrame({'C': rng.integers(0, 3, 40), 'A': rng.integers(0, 3, 40), 'x': range(40)})
    df2 = pd.DataFrame({'C': rng.integers(0, 3, 30), 'A': rng.integers(0, 3, 30), 'y': range(30)})
    expected = pd.merge(df1, df2, on=['C', 'A'])
    result, _ = _nested(df1, df2, {'on': ['C', 'A']})
    assert _bag(result, ['C', 'A', 'x', 'y']) == _bag(expected, ['C', 'A', 'x', 'y'])


def test_self_join_same_dataframe():
    """Test Case 15: R JOIN R with the same DataFrame object on both sides."""
    df = pd.DataFrame({'key': [1, 1, 2], 'val': [1, 2, 3]})
    expected = pd.merge(df, df, on='key', suffixes=('_left', '_right'))
    result, _ = join(df, df, 'key', '_debug_nested_loop')
    assert len(result) == len(expected) == 5


# ==========================================================================
# 6. Multi-Way Encoding
# ==========================================================================
def test_multiway_string_variables_decode_back():
    """Test Case 16: String variables in a multi-way query come back as the original strings."""
    R = pd.DataFrame({'A': ['u', 'v'], 'B': ['p', 'q']})
    S = pd.DataFrame({'B': ['q', 'p', 'q'], 'C': [1, 2, 3]})
    query = [{'name': 'R', 'attrs': ['A', 'B'], 'table': R},
             {'name': 'S', 'attrs': ['B', 'C'], 'table': S}]
    expected = R.merge(S, on='B')
    result, _ = run('_debug_nested_loop_multiway', query, {'variable_order': ['A', 'B', 'C']})
    assert _bag(result, ['A', 'B', 'C']) == _bag(expected, ['A', 'B', 'C'])
