# tests/cpp/test_hybrid_hash.py
# Baselines plan section 4.4: cases specific to the hybrid hash join (simulated spill).
# (The generic section 4.1 catalogue runs on it automatically through the registry.)
import pytest
import numpy as np
import pandas as pd

from fastjoins import run
from fastjoins.testing.oracle import oracle_binary
from fastjoins.testing.canonical import canonical_pairs, pair_diff_summary
from fastjoins.datagen import generate

TUPLE_BYTES = 16   # one int64 key + one int64 row id


def _hybrid(df1, df2, on='key', mode='materialise', **params):
    raw, diag = run('hybrid_hash', [df1, df2], {'on': on}, mode=mode, params=params, decode=False)
    if mode == 'count':
        return int(raw), diag
    return canonical_pairs(np.column_stack([raw['columns']['left_row'], raw['columns']['right_row']])), diag


def _data(seed=1, N=4_000, n_B=200, z=1.0):
    ds = generate('matrix', N=N, n_B=n_B, z=z, seed=seed)
    return ds.tables['R'], ds.tables['S']


def _assert_accounting(diag, n_build, n_probe):
    """Every build row is in memory or spilled; every probe row is in memory, spilled or dropped early."""
    assert diag['build_rows_in_memory'] + diag['build_rows_spilled'] == n_build
    assert diag['probe_rows_in_memory'] + diag['probe_rows_spilled'] + diag['probe_rows_dropped_early'] == n_probe
    assert diag['bytes_spilled'] == diag['bytes_reread']


# ==========================================================================
# 1. Budget Extremes
# ==========================================================================
def test_budget_zero_spills_everything_and_equals_grace():
    """Test Case 1: Budget 0 spills every partition; the bag equals the oracle (Grace behaviour)."""
    df1, df2 = _data()
    expected = oracle_binary(df1, df2, 'B', 'B')
    got, diag = _hybrid(df1, df2, on='B', memory_budget_bytes=0, max_depth=0)
    assert np.array_equal(got, expected), pair_diff_summary(expected, got)
    assert diag['resident_partitions'] == 0
    assert diag['build_rows_in_memory'] == 0
    _assert_accounting(diag, 4_000, 4_000)


def test_huge_budget_spills_nothing_and_equals_simple_hash():
    """Test Case 2: A huge budget keeps everything in memory; nothing is spilled or re-read."""
    df1, df2 = _data(seed=2)
    got, diag = _hybrid(df1, df2, on='B', memory_budget_bytes=10 ** 12)
    raw, _ = run('simple_hash', [df1, df2], {'on': 'B'}, mode='materialise', decode=False)
    simple = canonical_pairs(np.column_stack([raw['columns']['left_row'], raw['columns']['right_row']]))
    assert np.array_equal(got, simple)
    assert diag['bytes_spilled'] == 0 and diag['bytes_reread'] == 0
    assert diag['spilled_partitions'] == 0


def test_default_keeps_partition_zero_only():
    """Test Case 3: The default budget (-1) reproduces the Python rule: only partition 0 stays in memory."""
    df1, df2 = _data(seed=3)
    got, diag = _hybrid(df1, df2, on='B')
    assert np.array_equal(got, oracle_binary(df1, df2, 'B', 'B'))
    assert diag['resident_partitions'] == 1
    _assert_accounting(diag, 4_000, 4_000)


# ==========================================================================
# 2. Boundary of the "fits" check
# ==========================================================================
def test_budget_exactly_at_partition_zero_size():
    """Test Case 4: Budget == bytes of partition 0 keeps it; one byte less spills it (no off-by-one)."""
    df1, df2 = _data(seed=4)
    _, d_default = _hybrid(df1, df2, on='B', num_partitions=8)
    p0_bytes = d_default['build_rows_in_memory'] * TUPLE_BYTES
    assert p0_bytes > 0

    got, exact = _hybrid(df1, df2, on='B', num_partitions=8, memory_budget_bytes=p0_bytes)
    assert exact['resident_partitions'] >= 1
    assert exact['build_rows_in_memory'] >= d_default['build_rows_in_memory']
    assert np.array_equal(got, oracle_binary(df1, df2, 'B', 'B'))

    got, below = _hybrid(df1, df2, on='B', num_partitions=8, memory_budget_bytes=p0_bytes - 1, max_depth=0)
    assert below['build_rows_in_memory'] < exact['build_rows_in_memory']
    assert np.array_equal(got, oracle_binary(df1, df2, 'B', 'B'))


def test_partition_zero_empty():
    """Test Case 5: When no key hashes to partition 0, residency moves on to later partitions correctly."""
    df1 = pd.DataFrame({'key': [11]})
    df2 = pd.DataFrame({'key': [11, 11]})
    for P in (2, 3, 5, 8, 16):
        got, diag = _hybrid(df1, df2, num_partitions=P, memory_budget_bytes=TUPLE_BYTES)
        assert np.array_equal(got, oracle_binary(df1, df2, 'key', 'key'))
        assert diag['resident_partitions'] >= 1


# ==========================================================================
# 3. Spilled partitions larger than the budget, cost model, invariants
# ==========================================================================
def test_spilled_partition_larger_than_budget_recurses():
    """Test Case 6: A spilled partition above the budget is split again (as in Grace)."""
    df1, df2 = _data(seed=6, N=6_000, n_B=3_000, z=0.2)
    expected = oracle_binary(df1, df2, 'B', 'B')
    got, diag = _hybrid(df1, df2, on='B', num_partitions=2, memory_budget_bytes=100 * TUPLE_BYTES, max_depth=5)
    assert np.array_equal(got, expected)
    assert diag['repartitions'] > 0


def test_hot_key_spill_cannot_be_split():
    """Test Case 7: One hot key larger than the budget is detected as unsplittable and still joined exactly."""
    df1 = pd.DataFrame({'key': np.full(3_000, 5, dtype=np.int64)})
    df2 = pd.DataFrame({'key': np.full(50, 5, dtype=np.int64)})
    count, diag = _hybrid(df1, df2, mode='count', memory_budget_bytes=10 * TUPLE_BYTES)
    assert count == 3_000 * 50
    assert diag['unsplittable_partitions'] >= 1


def test_modelled_io_cost_is_separate():
    """Test Case 8: spill_cost_ns_per_byte gives modelled_io_time_sec = cost x (spilled + re-read) bytes."""
    df1, df2 = _data(seed=8)
    _, diag = _hybrid(df1, df2, on='B', memory_budget_bytes=0, spill_cost_ns_per_byte=2.5, max_depth=0)
    expected = 2.5e-9 * (diag['bytes_spilled'] + diag['bytes_reread'])
    assert diag['modelled_io_time_sec'] == pytest.approx(expected)
    assert diag['modelled_io_time_sec'] > 0
    _, zero = _hybrid(df1, df2, on='B', memory_budget_bytes=0, max_depth=0)
    assert zero['modelled_io_time_sec'] == 0.0


@pytest.mark.parametrize("budget", [-1, 0, 64, 1_000, 10_000, 10 ** 9])
@pytest.mark.parametrize("P", [1, 3, 8])
def test_bag_invariant_under_budget_and_P(budget, P):
    """Test Case 9: The bag never depends on the budget or on P; accounting always adds up."""
    df1, df2 = _data(seed=9, N=1_500, n_B=80, z=1.2)
    got, diag = _hybrid(df1, df2, on='B', num_partitions=P, memory_budget_bytes=budget)
    assert np.array_equal(got, oracle_binary(df1, df2, 'B', 'B'))
    _assert_accounting(diag, 1_500, 1_500)


@pytest.mark.parametrize("side", [1, 2])
def test_forced_build_side_with_spill(side):
    """Test Case 10: Forcing either build side under heavy spilling gives the same bag."""
    df1, df2 = _data(seed=10, N=2_000)
    df2 = df2.iloc[:700]
    got, _ = _hybrid(df1, df2, on='B', build_side=side, memory_budget_bytes=500)
    assert np.array_equal(got, oracle_binary(df1, df2, 'B', 'B'))


def test_composite_key_spill():
    """Test Case 11: 2-column keys survive the spill write/re-read (tuple = 2 keys + row id)."""
    rng = np.random.default_rng(11)
    df1 = pd.DataFrame({'C': rng.integers(0, 6, 600), 'A': rng.integers(0, 6, 600)})
    df2 = pd.DataFrame({'C': rng.integers(0, 6, 500), 'A': rng.integers(0, 6, 500)})
    got, diag = _hybrid(df1, df2, on=['C', 'A'], memory_budget_bytes=0, max_depth=0)
    assert np.array_equal(got, oracle_binary(df1, df2, ['C', 'A'], ['C', 'A']))
    assert diag['bytes_spilled'] % 24 == 0


def test_bad_budget_rejected():
    """Test Case 12: A budget below -1 raises ValueError."""
    df = pd.DataFrame({'key': [1]})
    with pytest.raises(ValueError):
        _hybrid(df, df, memory_budget_bytes=-5)
