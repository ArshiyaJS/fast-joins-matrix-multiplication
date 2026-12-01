# tests/cpp/test_radix_hash.py
# Baselines plan section 4.5: cases specific to the radix hash join.
# (The generic section 4.1 catalogue runs on it automatically through the registry.)
import pytest
import numpy as np
import pandas as pd

from fastjoins import run
from fastjoins.testing.oracle import oracle_binary
from fastjoins.testing.canonical import canonical_pairs, pair_diff_summary
from fastjoins.datagen import generate


def _radix(df1, df2, on='key', mode='materialise', **params):
    raw, diag = run('radix_hash', [df1, df2], {'on': on}, mode=mode, params=params, decode=False)
    if mode == 'count':
        return int(raw), diag
    return canonical_pairs(np.column_stack([raw['columns']['left_row'], raw['columns']['right_row']])), diag


def _data(seed=1, N=3_000, n_B=500, z=1.0, **kw):
    ds = generate('matrix', N=N, n_B=n_B, z=z, seed=seed, **kw)
    return ds.tables['R'], ds.tables['S']


# ==========================================================================
# 1. Invariance under b, passes and hashing
# ==========================================================================
@pytest.mark.parametrize("bits", [0, 1, 2, 4, 5, 8, 12, 16])
@pytest.mark.parametrize("passes", [1, 2])
@pytest.mark.parametrize("hash_first", [0, 1])
def test_bag_invariant_under_bits_and_passes(bits, passes, hash_first):
    """Test Case 1: b = 0 (one partition) .. 16, 1-pass vs 2-pass, raw vs hashed radix: same bag."""
    df1, df2 = _data()
    expected = oracle_binary(df1, df2, 'B', 'B')
    got, diag = _radix(df1, df2, on='B', num_radix_bits=bits, passes=passes, hash_before_radix=hash_first)
    assert np.array_equal(got, expected), pair_diff_summary(expected, got)
    assert diag['num_partitions'] == 2 ** bits


def test_two_pass_equals_one_pass_partitions():
    """Test Case 2: 2-pass partitioning produces exactly the 1-pass partition sizes (via diagnostics)."""
    df1, df2 = _data(seed=2)
    _, d1 = _radix(df1, df2, on='B', num_radix_bits=9, passes=1)
    _, d2 = _radix(df1, df2, on='B', num_radix_bits=9, passes=2)
    for k in ('partitions_used', 'empty_partitions', 'max_partition_left', 'max_partition_right'):
        assert d1[k] == d2[k]


def test_more_bits_than_useful_key_bits():
    """Test Case 3: b above the key's useful bits (keys < 16, b = 20): most partitions empty, result exact."""
    df1 = pd.DataFrame({'key': np.arange(16).repeat(3)})
    df2 = pd.DataFrame({'key': np.arange(16)})
    got, diag = _radix(df1, df2, num_radix_bits=20)
    assert np.array_equal(got, oracle_binary(df1, df2, 'key', 'key'))
    assert diag['empty_partitions'] == 2 ** 20 - 16


@pytest.mark.parametrize("bits", [64, 65, 100])
def test_bits_64_or_more_rejected(bits):
    """Test Case 4: b >= 64 is rejected (a shift by 64 bits is undefined behaviour in C++)."""
    df = pd.DataFrame({'key': [1]})
    with pytest.raises(ValueError, match="< 64"):
        _radix(df, df, num_radix_bits=bits)


@pytest.mark.parametrize("bits, passes", [(-1, 1), (25, 1), (4, 3)])
def test_other_bad_settings_rejected(bits, passes):
    """Test Case 5: Negative b, b above 24 and passes not in {1, 2} raise ValueError."""
    df = pd.DataFrame({'key': [1]})
    with pytest.raises(ValueError):
        _radix(df, df, num_radix_bits=bits, passes=passes)


# ==========================================================================
# 2. Key Bits: negative keys, shared low bits
# ==========================================================================
def test_negative_keys_mask_correctly():
    """Test Case 6: Negative keys are cast to uint64 before masking, so -1 and 2^b - 1 share a partition correctly."""
    rng = np.random.default_rng(6)
    df1 = pd.DataFrame({'key': rng.integers(-300, 300, 2_000)})
    df2 = pd.DataFrame({'key': rng.integers(-300, 300, 1_500)})
    for passes in (1, 2):
        got, _ = _radix(df1, df2, num_radix_bits=6, passes=passes)
        assert np.array_equal(got, oracle_binary(df1, df2, 'key', 'key'))


def test_keys_sharing_low_bits_are_skewed_without_hashing():
    """Test Case 7: Keys that are multiples of 2^b all land in partition 0 with raw bits; hashing first spreads them."""
    df1, df2 = _data(seed=7, key_stride=2 ** 8, n_other=1_000)
    expected = oracle_binary(df1, df2, 'B', 'B')
    raw_got, raw_diag = _radix(df1, df2, on='B', num_radix_bits=8)
    hashed_got, hashed_diag = _radix(df1, df2, on='B', num_radix_bits=8, hash_before_radix=1)
    assert np.array_equal(raw_got, expected)
    assert np.array_equal(hashed_got, expected)
    assert raw_diag['partitions_used'] == 1
    assert raw_diag['max_partition_left'] == len(df1)
    assert hashed_diag['partitions_used'] > 50


def test_empty_partitions_in_prefix_sums():
    """Test Case 8: Keys only in partitions 0 and 2^b - 1 (everything between empty): scatter offsets stay right."""
    b = 6
    keys = np.array([0, 63, 64, 127, 128, 191], dtype=np.int64)   # low 6 bits: 0 or 63
    df1 = pd.DataFrame({'key': np.repeat(keys, 2)})
    df2 = pd.DataFrame({'key': keys[::-1]})
    for passes in (1, 2):
        got, diag = _radix(df1, df2, num_radix_bits=b, passes=passes)
        assert np.array_equal(got, oracle_binary(df1, df2, 'key', 'key'))
        assert diag['empty_partitions'] == 2 ** b - 2


def test_int64_extremes_low_bits():
    """Test Case 9: INT64_MIN (low bits 0) and INT64_MAX (low bits all 1) partition and match correctly."""
    lo, hi = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    df1 = pd.DataFrame({'key': np.array([lo, hi, 0, -1, lo], dtype=np.int64)})
    df2 = pd.DataFrame({'key': np.array([hi, lo, -1], dtype=np.int64)})
    for passes in (1, 2):
        got, _ = _radix(df1, df2, num_radix_bits=7, passes=passes)
        assert np.array_equal(got, oracle_binary(df1, df2, 'key', 'key'))


def test_composite_key_radix():
    """Test Case 10: 2-column keys partition on a combined radix value, raw or hashed."""
    rng = np.random.default_rng(10)
    df1 = pd.DataFrame({'C': rng.integers(-4, 4, 600), 'A': rng.integers(-4, 4, 600)})
    df2 = pd.DataFrame({'C': rng.integers(-4, 4, 500), 'A': rng.integers(-4, 4, 500)})
    expected = oracle_binary(df1, df2, ['C', 'A'], ['C', 'A'])
    for hash_first in (0, 1):
        got, _ = _radix(df1, df2, on=['C', 'A'], num_radix_bits=5, passes=2, hash_before_radix=hash_first)
        assert np.array_equal(got, expected)
