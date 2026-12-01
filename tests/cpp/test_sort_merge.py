# tests/cpp/test_sort_merge.py
# Baselines plan section 4.6: cases specific to the sort-merge join.
# (The generic section 4.1 catalogue runs on it automatically through the registry.)
import time
import pytest
import numpy as np
import pandas as pd

import fastjoins
from fastjoins import run
from fastjoins.testing.oracle import oracle_binary
from fastjoins.testing.canonical import canonical_pairs, pair_diff_summary

INT64_MIN = int(np.iinfo(np.int64).min)
INT64_MAX = int(np.iinfo(np.int64).max)
VARIANTS = [{'galloping': 0}, {'galloping': 1}, {'stable_sort': 1}, {'stable_sort': 1, 'galloping': 1}]
VARIANT_IDS = ['plain', 'galloping', 'stable', 'stable+galloping']


def _smj(df1, df2, on='key', mode='materialise', **params):
    raw, diag = run('sort_merge', [df1, df2], {'on': on}, mode=mode, params=params, decode=False)
    if mode == 'count':
        return int(raw), diag
    return canonical_pairs(np.column_stack([raw['columns']['left_row'], raw['columns']['right_row']])), diag


def _check(df1, df2, on='key', **params):
    expected = oracle_binary(df1, df2, on, on)
    got, diag = _smj(df1, df2, on=on, **params)
    assert np.array_equal(got, expected), pair_diff_summary(expected, got)
    return diag


# ==========================================================================
# 1. Input Orders
# ==========================================================================
ORDERS = {
    'already_sorted': (np.arange(0, 200) // 3, np.arange(0, 150) // 2),
    'reverse_sorted': ((np.arange(0, 200) // 3)[::-1], (np.arange(0, 150) // 2)[::-1]),
    'random': (np.random.default_rng(1).integers(0, 40, 200), np.random.default_rng(2).integers(0, 40, 150)),
    'all_equal': (np.full(120, 9), np.full(80, 9)),
    'all_distinct': (np.random.default_rng(3).permutation(300), np.random.default_rng(4).permutation(300)[:200]),
}


@pytest.mark.parametrize("variant", VARIANTS, ids=VARIANT_IDS)
@pytest.mark.parametrize("order", list(ORDERS))
def test_input_orders(order, variant):
    """Test Case 1: Already sorted, reverse sorted, random, all equal and all distinct inputs."""
    a, b = ORDERS[order]
    _check(pd.DataFrame({'key': a}), pd.DataFrame({'key': b}), **variant)


def test_presorted_input_skips_the_sort():
    """Test Case 2: Sorted inputs are detected in O(n) (diagnostics say so) and still joined exactly."""
    a, b = ORDERS['already_sorted']
    diag = _check(pd.DataFrame({'key': a}), pd.DataFrame({'key': b}))
    assert diag['left_input_was_sorted'] == 1 and diag['right_input_was_sorted'] == 1
    a, b = ORDERS['random']
    diag = _check(pd.DataFrame({'key': a}), pd.DataFrame({'key': b}))
    assert diag['left_input_was_sorted'] == 0


# ==========================================================================
# 2. Duplicate Blocks (the classic pointer-overrun bugs)
# ==========================================================================
@pytest.mark.parametrize("variant", VARIANTS, ids=VARIANT_IDS)
@pytest.mark.parametrize("left, right", [
    ([1, 1, 1, 2, 3], [1, 1, 4]),                 # block at the very start
    ([1, 2, 3, 9, 9, 9], [0, 9, 9]),              # block at the very end
    ([5, 5, 5, 5], [5]),                          # N x 1
    ([5], [5, 5, 5, 5]),                          # 1 x N
    ([1, 2, 2, 2, 3], [2]),                       # block on one side only
    ([7, 7], [7, 7, 7]),                          # whole arrays are one block
], ids=['start', 'end', 'Nx1', '1xN', 'one_side', 'whole'])
def test_duplicate_blocks(left, right, variant):
    """Test Case 3: Duplicate blocks at the start, at the end, on one side, and spanning everything."""
    _check(pd.DataFrame({'key': left}), pd.DataFrame({'key': right}), **variant)


@pytest.mark.parametrize("variant", VARIANTS, ids=VARIANT_IDS)
def test_interleaved_keys_with_gaps_and_nested_ranges(variant):
    """Test Case 4: Interleaved keys with gaps, and one side's range strictly inside the other's."""
    _check(pd.DataFrame({'key': np.arange(0, 1_000, 2)}), pd.DataFrame({'key': np.arange(1, 1_000, 3)}), **variant)
    _check(pd.DataFrame({'key': np.arange(-500, 500)}), pd.DataFrame({'key': np.arange(-10, 10).repeat(3)}), **variant)


# ==========================================================================
# 3. Comparisons at the int64 limits
# ==========================================================================
@pytest.mark.parametrize("variant", VARIANTS, ids=VARIANT_IDS)
def test_int64_limits_never_use_subtraction(variant):
    """Test Case 5: INT64_MIN vs INT64_MAX: a - b would overflow; '<' comparisons sort them correctly."""
    keys1 = np.array([INT64_MAX, INT64_MIN, 0, -1, 1, INT64_MIN, INT64_MAX - 1], dtype=np.int64)
    keys2 = np.array([INT64_MIN, INT64_MAX, -1, INT64_MIN + 1], dtype=np.int64)
    _check(pd.DataFrame({'key': keys1}), pd.DataFrame({'key': keys2}), **variant)


# ==========================================================================
# 4. Stability, Huge Blocks, Input Immutability, Composite Keys
# ==========================================================================
def test_stability_does_not_matter():
    """Test Case 6: Unstable and stable sorts give the same bag (stability is not needed)."""
    rng = np.random.default_rng(6)
    df1 = pd.DataFrame({'key': rng.integers(0, 20, 3_000)})
    df2 = pd.DataFrame({'key': rng.integers(0, 20, 2_000)})
    a, _ = _smj(df1, df2, stable_sort=0)
    b, _ = _smj(df1, df2, stable_sort=1)
    assert np.array_equal(a, b)


def test_huge_block_count_mode_multiplies():
    """Test Case 7: Two 10^5-row blocks of one key: count = 10^10 by multiplying block sizes, fast."""
    df = pd.DataFrame({'key': np.full(100_000, 4, dtype=np.int64)})
    t0 = time.perf_counter()
    count, diag = _smj(df, df.copy(), mode='count')
    assert count == 10 ** 10
    assert time.perf_counter() - t0 < 5.0
    assert diag['max_block_left'] == 100_000 and diag['matched_key_blocks'] == 1


def test_huge_block_materialise_raises_output_too_large():
    """Test Case 8: The same block in materialise mode hits the output budget cleanly."""
    df = pd.DataFrame({'key': np.full(100_000, 4, dtype=np.int64)})
    with pytest.raises(fastjoins.OutputTooLarge):
        run('sort_merge', [df, df.copy()], {'on': 'key'}, mode='materialise', output_budget=1_000_000)


def test_inputs_unchanged_after_sorting_including_self_join():
    """Test Case 9: Sorting works on copies: the caller's arrays are unchanged, also for R JOIN R."""
    keys = np.array([5, 3, 9, 3, 1], dtype=np.int64)
    df = pd.DataFrame({'key': keys.copy()})
    before = df.copy()
    _check(df, df)
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("variant", VARIANTS, ids=VARIANT_IDS)
def test_composite_keys_lexicographic(variant):
    """Test Case 10: 2-column keys merge in lexicographic order; (1,2) never matches (2,1)."""
    rng = np.random.default_rng(10)
    df1 = pd.DataFrame({'C': rng.integers(-3, 3, 400), 'A': rng.integers(-3, 3, 400)})
    df2 = pd.DataFrame({'C': rng.integers(-3, 3, 300), 'A': rng.integers(-3, 3, 300)})
    _check(df1, df2, on=['C', 'A'], **variant)
    swap1 = pd.DataFrame({'C': [1, 2], 'A': [2, 1]})
    swap2 = pd.DataFrame({'C': [2, 1, 1], 'A': [1, 1, 2]})
    _check(swap1, swap2, on=['C', 'A'], **variant)


def test_galloping_takes_fewer_steps_on_sparse_overlap():
    """Test Case 11: With few matches among long runs, galloping advances in far fewer steps."""
    df1 = pd.DataFrame({'key': np.arange(200_000)})
    df2 = pd.DataFrame({'key': np.arange(0, 200_000, 10_000)})
    _, plain = _smj(df1, df2, galloping=0)
    _, gallop = _smj(df1, df2, galloping=1)
    assert gallop['advance_steps'] < plain['advance_steps'] / 10
