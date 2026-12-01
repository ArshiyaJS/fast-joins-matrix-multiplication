# tests/cpp/test_grace_hash.py
# Baselines plan section 4.3: cases specific to the Grace hash join.
# (The generic section 4.1 catalogue runs on it automatically through the registry.)
import pytest
import numpy as np
import pandas as pd

from fastjoins import run
from fastjoins.testing.oracle import oracle_binary
from fastjoins.testing.canonical import canonical_pairs, pair_diff_summary
from fastjoins.datagen import generate


def _grace(df1, df2, on='key', mode='materialise', **params):
    raw, diag = run('grace_hash', [df1, df2], {'on': on}, mode=mode, params=params, decode=False)
    if mode == 'count':
        return int(raw), diag
    return canonical_pairs(np.column_stack([raw['columns']['left_row'], raw['columns']['right_row']])), diag


def _skewed(seed=1, N=3_000, n_B=60, z=1.2):
    ds = generate('matrix', N=N, n_B=n_B, z=z, seed=seed)
    return ds.tables['R'], ds.tables['S']


# ==========================================================================
# 1. Invariance under the number of partitions
# ==========================================================================
@pytest.mark.parametrize("P", [1, 2, 3, 4, 7, 8, 16, 61, 500, 5_000])
def test_bag_invariant_under_P(P):
    """Test Case 1: P = 1 (simple hash), powers of two, non-powers of two, P > distinct keys, P > N."""
    df1, df2 = _skewed()
    expected = oracle_binary(df1, df2, 'B', 'B')
    got, diag = _grace(df1, df2, on='B', num_partitions=P)
    assert np.array_equal(got, expected), pair_diff_summary(expected, got)
    assert diag['num_partitions'] == P
    assert diag['partitions_used'] <= min(P, 60)


def test_P1_equals_simple_hash():
    """Test Case 2: With one partition, Grace degenerates to the simple hash join."""
    df1, df2 = _skewed(seed=2)
    a, _ = _grace(df1, df2, on='B', num_partitions=1)
    raw, _ = run('simple_hash', [df1, df2], {'on': 'B'}, mode='materialise', decode=False)
    b = canonical_pairs(np.column_stack([raw['columns']['left_row'], raw['columns']['right_row']]))
    assert np.array_equal(a, b)


def test_many_empty_partitions_skipped():
    """Test Case 3: P far above the number of distinct keys leaves most partitions empty, safely."""
    df1 = pd.DataFrame({'key': [5, 5, 9]})
    df2 = pd.DataFrame({'key': [9, 5, 1]})
    got, diag = _grace(df1, df2, num_partitions=1_000)
    assert np.array_equal(got, oracle_binary(df1, df2, 'key', 'key'))
    assert diag['partitions_used'] <= 2


# ==========================================================================
# 2. Skew: all keys in one partition
# ==========================================================================
def test_all_keys_in_one_partition():
    """Test Case 4: Every row shares one key: one partition holds all N rows (max_partition = N)."""
    N = 2_000
    df1 = pd.DataFrame({'key': np.full(N, 77, dtype=np.int64)})
    df2 = pd.DataFrame({'key': np.full(N // 2, 77, dtype=np.int64)})
    count, diag = _grace(df1, df2, mode='count', num_partitions=16)
    assert count == N * (N // 2)
    assert diag['max_partition'] == N
    assert diag['partitions_used'] == 1


def test_partition_and_table_hashes_are_independent():
    """Test Case 5: Keys in one partition still spread over the table (different seeds), so few collisions."""
    df1, df2 = _skewed(seed=5, N=20_000, n_B=5_000, z=0.0)
    _, diag = _grace(df1, df2, on='B', num_partitions=16)
    assert diag['collisions'] < 0.5 * diag['probes']


# ==========================================================================
# 3. Recursive Re-Partitioning
# ==========================================================================
def test_recursive_repartitioning_is_exact():
    """Test Case 6: A build partition above max_partition_rows is split again with a new seed; the bag is unchanged."""
    df1, df2 = _skewed(seed=6, N=5_000, n_B=2_000, z=0.3)
    expected = oracle_binary(df1, df2, 'B', 'B')
    got, diag = _grace(df1, df2, on='B', num_partitions=2, max_partition_rows=200, max_depth=6)
    assert np.array_equal(got, expected)
    assert diag['repartitions'] > 0
    assert diag['max_recursion_depth'] >= 1


def test_unsplittable_partition_falls_back():
    """Test Case 7: All-equal keys can never be split; the fallback joins them in memory."""
    df1 = pd.DataFrame({'key': np.full(1_000, 3, dtype=np.int64)})
    df2 = pd.DataFrame({'key': np.full(10, 3, dtype=np.int64)})
    count, diag = _grace(df1, df2, mode='count', num_partitions=4, max_partition_rows=5)
    assert count == 10_000
    assert diag['unsplittable_partitions'] >= 1


def test_depth_limit_stops_recursion():
    """Test Case 8: max_depth bounds the recursion even when partitions stay large."""
    df1, df2 = _skewed(seed=8, N=4_000, n_B=3_000, z=0.0)
    expected = oracle_binary(df1, df2, 'B', 'B')
    got, diag = _grace(df1, df2, on='B', num_partitions=2, max_partition_rows=1, max_depth=2)
    assert np.array_equal(got, expected)
    assert diag['max_recursion_depth'] <= 2


# ==========================================================================
# 4. Collisions, build side, composite keys
# ==========================================================================
def test_bad_table_hash_still_exact():
    """Test Case 9: The identity table hash inside partitions does not change the result."""
    df1, df2 = _skewed(seed=9)
    got, _ = _grace(df1, df2, on='B', num_partitions=8, bad_hash=1)
    assert np.array_equal(got, oracle_binary(df1, df2, 'B', 'B'))


@pytest.mark.parametrize("side", [0, 1, 2])
def test_build_side_choices(side):
    """Test Case 10: auto / left / right build sides inside partitions give the same bag."""
    df1, df2 = _skewed(seed=10)
    got, _ = _grace(df1, df2, on='B', num_partitions=8, build_side=side)
    assert np.array_equal(got, oracle_binary(df1, df2, 'B', 'B'))


def test_composite_key_partitioning():
    """Test Case 11: Partitioning on a 2-column key (C, A) keeps matching pairs together."""
    rng = np.random.default_rng(11)
    df1 = pd.DataFrame({'C': rng.integers(0, 8, 500), 'A': rng.integers(0, 8, 500)})
    df2 = pd.DataFrame({'C': rng.integers(0, 8, 400), 'A': rng.integers(0, 8, 400)})
    got, _ = _grace(df1, df2, on=['C', 'A'], num_partitions=7)
    assert np.array_equal(got, oracle_binary(df1, df2, ['C', 'A'], ['C', 'A']))


def test_bad_num_partitions_rejected():
    """Test Case 12: P < 1 raises ValueError."""
    df = pd.DataFrame({'key': [1]})
    with pytest.raises(ValueError):
        _grace(df, df, num_partitions=0)
