# tests/cpp/test_generic_binary.py
# Baselines plan section 4.1: the generic catalogue every binary join must pass
# (simple, Grace, hybrid, radix, sort-merge), compared as bags of row-id pairs.
import pytest
import numpy as np
import pandas as pd
from collections import Counter

import fastjoins
from fastjoins.testing.oracle import oracle_binary
from fastjoins.testing.canonical import canonical_pairs, pair_diff_summary
from fastjoins.testing.edge_cases import binary_cases
from fastjoins.datagen import legacy_dataset

CASES = binary_cases()
CASE_IDS = [c.case_id for c in CASES]


def _skip_reason(algo, case):
    if case.encoder_only and not algo.encoder_contract:
        return "encode-layer contract (C++ path only)"
    return algo.supports(case.df1, case.df2, case.left_on, case.right_on)


# ==========================================================================
# 1. Catalogue: materialise and count against the oracle
# ==========================================================================
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_catalogue_materialise(binary_algo, case):
    """Test Case 1-19: the row-id pair bag equals the DuckDB/pandas oracle exactly."""
    reason = _skip_reason(binary_algo, case)
    if reason:
        pytest.skip(reason)
    if case.expect_error is not None:
        with pytest.raises(case.expect_error):
            binary_algo.run(case.df1, case.df2, case.left_on, case.right_on, 'materialise')
        return

    expected = oracle_binary(case.df1, case.df2, case.left_on, case.right_on)
    got, _ = binary_algo.run(case.df1, case.df2, case.left_on, case.right_on, 'materialise')
    assert np.array_equal(got['pairs'], expected), pair_diff_summary(expected, got['pairs'])
    assert got['count'] == len(expected)


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_catalogue_count(binary_algo, case):
    """Test Case 1-19 (count mode): the count equals the oracle's bag size."""
    reason = _skip_reason(binary_algo, case)
    if reason or case.expect_error is not None:
        pytest.skip(reason or "error case covered in materialise")
    if 'count' not in binary_algo.modes:
        pytest.skip("count mode not supported")
    expected = oracle_binary(case.df1, case.df2, case.left_on, case.right_on)
    got, _ = binary_algo.run(case.df1, case.df2, case.left_on, case.right_on, 'count')
    assert got['count'] == len(expected)


# ==========================================================================
# 2. Properties: determinism and input-order invariance
# ==========================================================================
@pytest.mark.parametrize("case_id", ['05_dup_2x3', '13_string_keys', '19_skew_z1.2'])
def test_determinism(binary_algo, case_id):
    """Test Case 24: Two runs on the same input give the same bag."""
    case = next(c for c in CASES if c.case_id == case_id)
    reason = _skip_reason(binary_algo, case)
    if reason:
        pytest.skip(reason)
    a, _ = binary_algo.run(case.df1, case.df2, case.left_on, case.right_on, 'materialise')
    b, _ = binary_algo.run(case.df1, case.df2, case.left_on, case.right_on, 'materialise')
    assert np.array_equal(a['pairs'], b['pairs'])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_shuffle_invariance(binary_algo, seed):
    """Test Case 18: Shuffling both inputs permutes row ids but never changes the bag."""
    case = next(c for c in CASES if c.case_id == '19_skew_z1.2')
    reason = _skip_reason(binary_algo, case)
    if reason:
        pytest.skip(reason)
    rng = np.random.default_rng(seed)
    p1 = rng.permutation(len(case.df1))
    p2 = rng.permutation(len(case.df2))
    base, _ = binary_algo.run(case.df1, case.df2, case.left_on, case.right_on, 'materialise')
    shuffled, _ = binary_algo.run(case.df1.iloc[p1].reset_index(drop=True), case.df2.iloc[p2].reset_index(drop=True),
                                  case.left_on, case.right_on, 'materialise')
    mapped = canonical_pairs(np.column_stack([p1[shuffled['pairs'][:, 0]], p2[shuffled['pairs'][:, 1]]]))
    assert np.array_equal(mapped, base['pairs'])


def test_inputs_not_modified(binary_algo):
    """Test Case 17b: The join never changes the caller's DataFrames (e.g. sorting in place)."""
    df1 = pd.DataFrame({'key': [3, 1, 2, 1], 'val_a': [0, 1, 2, 3]})
    df2 = pd.DataFrame({'key': [2, 1, 3], 'val_b': [0, 1, 2]})
    before1, before2 = df1.copy(), df2.copy()
    binary_algo.run(df1, df2, 'key', 'key', 'materialise')
    pd.testing.assert_frame_equal(df1, before1)
    pd.testing.assert_frame_equal(df2, before2)


# ==========================================================================
# 3. C++ Path Only: overflow, budget, scale, decode layer, Python parity
# ==========================================================================
def _cpp_only(algo):
    if algo.family != 'cpp':
        pytest.skip("C++ path only")


def test_count_above_2pow32(binary_algo):
    """Test Case 20: A 70k x 70k hot key counts 4.9e9 rows in uint64 (count mode)."""
    _cpp_only(binary_algo)
    df1 = pd.DataFrame({'key': np.full(70_000, 5, dtype=np.int64)})
    df2 = pd.DataFrame({'key': np.full(70_000, 5, dtype=np.int64)})
    reason = binary_algo.supports(df1, df2, 'key', 'key')
    if reason:
        pytest.skip(reason)
    got, _ = binary_algo.run(df1, df2, 'key', 'key', 'count')
    assert got['count'] == 70_000 * 70_000


def test_output_too_large(binary_algo):
    """Test Case 21: materialise above the budget raises OutputTooLarge, not a crash."""
    _cpp_only(binary_algo)
    df1 = pd.DataFrame({'key': np.full(2_000, 1, dtype=np.int64)})
    df2 = pd.DataFrame({'key': np.full(2_000, 1, dtype=np.int64)})
    with pytest.raises(fastjoins.OutputTooLarge):
        binary_algo.run(df1, df2, 'key', 'key', 'materialise', output_budget=1_000_000)


def test_large_smoke_one_million(binary_algo):
    """Test Case 27: N = 10^6 per side (catches O(n^2) slips and memory blow-ups)."""
    _cpp_only(binary_algo)
    rng = np.random.default_rng(27)
    df1 = pd.DataFrame({'key': rng.integers(0, 2_000_000, 1_000_000)})
    df2 = pd.DataFrame({'key': rng.integers(0, 2_000_000, 1_000_000)})
    reason = binary_algo.supports(df1, df2, 'key', 'key')
    if reason:
        pytest.skip(reason)
    expected = oracle_binary(df1, df2, 'key', 'key')
    got, _ = binary_algo.run(df1, df2, 'key', 'key', 'materialise')
    assert np.array_equal(got['pairs'], expected)


def test_decoded_columns_match_pandas_merge(binary_algo):
    """Test Case 16: fastjoins.join gives pandas.merge column names and values (decode layer)."""
    _cpp_only(binary_algo)
    df1 = pd.DataFrame({'key': [1, 2, 2], 'val': ['a', 'b', 'c'], 'x': [1, 2, 3]})
    df2 = pd.DataFrame({'key': [2, 2, 1], 'val': ['p', 'q', 'r']})
    expected = pd.merge(df1, df2, on='key', suffixes=('_left', '_right'))
    result, _ = fastjoins.join(df1, df2, 'key', binary_algo.algo, **binary_algo.params)
    assert list(result.columns) == list(expected.columns)
    cols = list(expected.columns)
    assert Counter(result[cols].itertuples(index=False, name=None)) == \
        Counter(expected[cols].itertuples(index=False, name=None))


@pytest.mark.parametrize("experiment, value", [('Exp1_Skew', 0.0), ('Exp1_Skew', 1.2), ('Exp3_Selectivity', 30)])
def test_python_parity_on_legacy_data(binary_algo, experiment, value):
    """Test Case 26: On the old Exp data, the C++ bag equals the old Python simple hash join's bag."""
    _cpp_only(binary_algo)
    from fastjoins.testing.adapters import python_baselines
    ds = legacy_dataset(experiment, value)
    R, S = ds.tables['R'], ds.tables['S']
    reason = binary_algo.supports(R, S, 'B', 'B')
    if reason:
        pytest.skip(reason)
    reference = next(a for a in python_baselines()[0] if a.name == 'py_simple_hash')
    old, _ = reference.run(R, S, 'B', 'B', 'materialise')
    new, _ = binary_algo.run(R, S, 'B', 'B', 'materialise')
    assert np.array_equal(new['pairs'], old['pairs'])
