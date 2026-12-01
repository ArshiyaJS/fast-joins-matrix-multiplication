# tests/cpp/test_simple_hash.py
# Baselines plan section 4.2: cases specific to the simple hash join.
# (The generic section 4.1 catalogue runs on it automatically through the registry.)
import time
import pytest
import numpy as np
import pandas as pd

import fastjoins
from fastjoins import run
from fastjoins.testing.oracle import oracle_binary
from fastjoins.testing.canonical import canonical_pairs, pair_diff_summary
from fastjoins.testing.edge_cases import binary_cases

INT64_MIN = int(np.iinfo(np.int64).min)
CASES = [c for c in binary_cases() if c.expect_error is None]


def _pairs(df1, df2, on='key', mode='materialise', **params):
    raw, diag = run('simple_hash', [df1, df2], {'on': on}, mode=mode, params=params, decode=False)
    if mode == 'count':
        return int(raw), diag
    return canonical_pairs(np.column_stack([raw['columns']['left_row'], raw['columns']['right_row']])), diag


# ==========================================================================
# 1. Build Side
# ==========================================================================
@pytest.mark.parametrize("case", CASES, ids=[c.case_id for c in CASES])
def test_forced_build_side_gives_same_bag(case):
    """Test Case 1: Building on the left or on the right gives the identical bag (every catalogue case)."""
    expected = oracle_binary(case.df1, case.df2, case.left_on, case.right_on)
    plan = {'left_on': case.left_on, 'right_on': case.right_on}
    for side in (1, 2):
        raw, diag = run('simple_hash', [case.df1, case.df2], plan, mode='materialise',
                        params={'build_side': side}, decode=False)
        got = canonical_pairs(np.column_stack([raw['columns']['left_row'], raw['columns']['right_row']]))
        assert np.array_equal(got, expected), pair_diff_summary(expected, got)
        if len(case.df1) and len(case.df2):
            assert diag['build_side'] == (0 if side == 1 else 1)


def test_auto_build_side_is_the_smaller_one():
    """Test Case 2: auto builds on the smaller side; equal sizes tie to the LEFT (documented rule)."""
    small = pd.DataFrame({'key': [1, 2]})
    big = pd.DataFrame({'key': [1, 2, 3, 4]})
    assert _pairs(small, big)[1]['build_side'] == 0
    assert _pairs(big, small)[1]['build_side'] == 1
    assert _pairs(big, big.copy())[1]['build_side'] == 0


def test_probe_side_much_larger_and_much_smaller():
    """Test Case 3: Correct with a 10-row build side against 100k probes, and the reverse."""
    rng = np.random.default_rng(3)
    tiny = pd.DataFrame({'key': rng.integers(0, 50, 10)})
    huge = pd.DataFrame({'key': rng.integers(0, 50, 100_000)})
    for df1, df2 in ((tiny, huge), (huge, tiny)):
        expected = oracle_binary(df1, df2, 'key', 'key')
        got, _ = _pairs(df1, df2)
        assert np.array_equal(got, expected)


# ==========================================================================
# 2. Collisions and Hashing
# ==========================================================================
@pytest.mark.parametrize("capacity_power", [4, 10, 16])
def test_bad_hash_with_keys_multiple_of_table_size(capacity_power):
    """Test Case 4: Identity hash + keys = 0 mod table size: every key collides, the result is still exact."""
    cap = 2 ** capacity_power
    keys = np.arange(0, 400, dtype=np.int64) * cap
    df1 = pd.DataFrame({'key': np.repeat(keys, 2)})
    df2 = pd.DataFrame({'key': keys[::3]})
    expected = oracle_binary(df1, df2, 'key', 'key')
    got, diag = _pairs(df1, df2, bad_hash=1, initial_capacity=cap)
    assert np.array_equal(got, expected)
    assert diag['collisions'] > len(keys)


def test_mixing_hash_handles_power_of_two_keys():
    """Test Case 5: With the real hash, keys that are multiples of 2^20 barely collide."""
    keys = np.arange(0, 5_000, dtype=np.int64) * 2 ** 20
    df = pd.DataFrame({'key': keys})
    got, diag = _pairs(df, df.copy())
    assert len(got) == len(keys)
    assert diag['collisions'] < diag['probes']


def test_composite_key_with_bad_hash():
    """Test Case 6: 2-column keys stay exact when (a, b) and (b, a) hash to the same slot."""
    rng = np.random.default_rng(6)
    df1 = pd.DataFrame({'C': rng.integers(0, 6, 300), 'A': rng.integers(0, 6, 300)})
    df2 = pd.DataFrame({'C': rng.integers(0, 6, 200), 'A': rng.integers(0, 6, 200)})
    expected = oracle_binary(df1, df2, ['C', 'A'], ['C', 'A'])
    got, _ = _pairs(df1, df2, on=['C', 'A'], bad_hash=1)
    assert np.array_equal(got, expected)


@pytest.mark.parametrize("seed", [1, 12345, 2 ** 40 + 7])
def test_hash_seed_does_not_change_the_result(seed):
    """Test Case 7: Changing the hash seed changes slot placement, never the bag."""
    case = next(c for c in CASES if c.case_id == '19_skew_z1.2')
    expected = oracle_binary(case.df1, case.df2, 'B', 'B')
    got, _ = _pairs(case.df1, case.df2, on='B', hash_seed=seed)
    assert np.array_equal(got, expected)


# ==========================================================================
# 3. Resize, Sentinels and Long Duplicate Groups
# ==========================================================================
def test_rehash_during_build_loses_no_rows():
    """Test Case 8: Starting from a tiny table forces many rehashes; no row is lost or duplicated."""
    rng = np.random.default_rng(8)
    df1 = pd.DataFrame({'key': rng.integers(0, 5_000, 20_000)})
    df2 = pd.DataFrame({'key': rng.integers(0, 5_000, 20_000)})
    expected = oracle_binary(df1, df2, 'key', 'key')
    got, diag = _pairs(df1, df2, initial_capacity=2)
    assert diag['rehashes'] >= 5
    assert np.array_equal(got, expected)


def test_keys_that_look_like_empty_markers():
    """Test Case 9: INT64_MIN, 0 and -1 are real keys (the table marks empty slots with group ids, not keys)."""
    df1 = pd.DataFrame({'key': np.array([INT64_MIN, 0, -1, INT64_MIN, 5], dtype=np.int64)})
    df2 = pd.DataFrame({'key': np.array([-1, 0, INT64_MIN, 6], dtype=np.int64)})
    expected = oracle_binary(df1, df2, 'key', 'key')
    for side in (1, 2):
        got, _ = _pairs(df1, df2, build_side=side)
        assert np.array_equal(got, expected)


def test_one_long_group_count_mode_is_fast():
    """Test Case 10: 10^5 equal keys on both sides: count = 10^10 in one multiplication, not 10^10 steps."""
    df1 = pd.DataFrame({'key': np.full(100_000, 3, dtype=np.int64)})
    df2 = pd.DataFrame({'key': np.full(100_000, 3, dtype=np.int64)})
    t0 = time.perf_counter()
    count, diag = _pairs(df1, df2, mode='count')
    assert count == 10 ** 10
    assert time.perf_counter() - t0 < 5.0
    assert diag['max_key_group'] == 100_000
    assert diag['distinct_build_keys'] == 1


def test_one_long_group_materialise_respects_budget():
    """Test Case 11: The same hot key in materialise mode raises OutputTooLarge instead of exhausting memory."""
    df = pd.DataFrame({'key': np.full(100_000, 3, dtype=np.int64)})
    with pytest.raises(fastjoins.OutputTooLarge):
        run('simple_hash', [df, df.copy()], {'on': 'key'}, mode='materialise', output_budget=1_000_000)


def test_unknown_build_side_rejected():
    """Test Case 12: build_side outside {0, 1, 2} raises ValueError."""
    df = pd.DataFrame({'key': [1]})
    with pytest.raises(ValueError):
        _pairs(df, df, build_side=3)


def test_diagnostics_counters():
    """Test Case 13: Build/probe phases and table counters are reported."""
    df1 = pd.DataFrame({'key': [1, 2, 2, 3]})
    df2 = pd.DataFrame({'key': [2, 3, 3, 4, 5]})
    _, diag = _pairs(df1, df2)
    for key in ('build_time_sec', 'probe_time_sec', 'kernel_time_sec', 'probes', 'collisions', 'rehashes',
                'build_table_size', 'probe_table_size', 'distinct_build_keys', 'table_capacity', 'peak_rss_bytes'):
        assert key in diag
    assert diag['build_table_size'] == 4 and diag['distinct_build_keys'] == 3
