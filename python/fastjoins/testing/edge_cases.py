import itertools
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional

from fastjoins.datagen import generate

INT64_MIN = int(np.iinfo(np.int64).min)
INT64_MAX = int(np.iinfo(np.int64).max)


# ==========================================================================
# 1. Binary Edge-Case Catalogue (baselines plan section 4.1)
# ==========================================================================
class BinaryCase:
    """
    One generic binary-join case. Every binary algorithm runs it.
    expect_error : exception type the encode layer must raise (C++ path only)
    encoder_only : the case tests the shared encode/decode contract, so Python
                   baselines (which have their own ad-hoc handling) skip it
    """
    def __init__(self, case_id: str, df1: pd.DataFrame, df2: pd.DataFrame, left_on: Any = 'key',
                 right_on: Any = None, expect_error: Optional[type] = None, encoder_only: bool = False,
                 note: str = ''):
        self.case_id = case_id
        self.df1 = df1
        self.df2 = df2
        self.left_on = left_on
        self.right_on = right_on if right_on is not None else left_on
        self.expect_error = expect_error
        self.encoder_only = encoder_only
        self.note = note

    def __repr__(self) -> str:
        return self.case_id


def _df(keys, payload_name: str = 'val', dtype=None) -> pd.DataFrame:
    keys = list(keys)
    df = pd.DataFrame({'key': pd.Series(keys, dtype=dtype) if dtype else keys})
    df[payload_name] = np.arange(len(keys))
    return df


def binary_cases() -> List[BinaryCase]:
    rng = np.random.default_rng(2026)
    cases: List[BinaryCase] = []
    add = cases.append

    # --- 1. Happy path, partial overlap ---
    add(BinaryCase('01_happy_path', _df([1, 2, 3, 4], 'val_a'), _df([3, 4, 5, 6], 'val_b')))

    # --- 2. Empty inputs (and empty after NULL filtering) ---
    add(BinaryCase('02_empty_left', _df([], 'val_a', 'int64'), _df([1, 2], 'val_b')))
    add(BinaryCase('02_empty_right', _df([1, 2], 'val_a'), _df([], 'val_b', 'int64')))
    add(BinaryCase('02_empty_both', _df([], 'val_a', 'int64'), _df([], 'val_b', 'int64')))
    add(BinaryCase('02_empty_after_null_filter', _df([np.nan, np.nan], 'val_a'), _df([1.0, 2.0], 'val_b')))

    # --- 3. Single row each ---
    add(BinaryCase('03_single_row_match', _df([7], 'val_a'), _df([7], 'val_b')))
    add(BinaryCase('03_single_row_no_match', _df([7], 'val_a'), _df([8], 'val_b')))

    # --- 4. Disjoint keys ---
    add(BinaryCase('04_disjoint', _df([1, 2, 3], 'val_a'), _df([4, 5, 6], 'val_b')))

    # --- 5. Duplicates on both sides ---
    add(BinaryCase('05_dup_2x3', _df([5, 5], 'val_a'), _df([5, 5, 5], 'val_b')))
    add(BinaryCase('05_dup_1xN', _df([5], 'val_a'), _df([5] * 200, 'val_b')))
    add(BinaryCase('05_dup_Nx1', _df([5] * 200, 'val_a'), _df([5], 'val_b')))
    add(BinaryCase('05_dup_1000x1000', _df([9] * 1000, 'val_a'), _df([9] * 1000, 'val_b')))

    # --- 6. Fully duplicate rows (identical tuples, bag semantics) ---
    add(BinaryCase('06_identical_tuples', pd.DataFrame({'key': [1, 1, 1], 'val_a': [0, 0, 0]}),
                   pd.DataFrame({'key': [1, 1], 'val_b': [3, 3]})))

    # --- 7. Every row shares one key (N x M cartesian) ---
    add(BinaryCase('07_one_key_cartesian', _df([42] * 300, 'val_a'), _df([42] * 250, 'val_b')))

    # --- 8. NULL keys ---
    add(BinaryCase('08_null_one_side', _df([1, np.nan, 3], 'val_a'), _df([1.0, 3.0, 4.0], 'val_b')))
    add(BinaryCase('08_null_both_sides', _df([1, np.nan, 3], 'val_a'), _df([1, 3, np.nan], 'val_b')))
    add(BinaryCase('08_all_null', _df([np.nan, np.nan], 'val_a'), _df([np.nan], 'val_b')))
    add(BinaryCase('08_nullable_int64', _df([1, None, 2], 'val_a', 'Int64'), _df([None, 2, 2], 'val_b', 'Int64'),
                   encoder_only=True, note='pandas nullable Int64 with pd.NA'))

    # --- 9. int64 extremes as keys ---
    extremes = [INT64_MIN, INT64_MAX, 0, -1, 1, INT64_MIN + 1, INT64_MAX - 1]
    add(BinaryCase('09_int64_extremes', _df(extremes * 2, 'val_a', 'int64'), _df(extremes, 'val_b', 'int64')))

    # --- 10. Negative keys ---
    add(BinaryCase('10_negative_keys', _df(rng.integers(-50, 0, 300), 'val_a'), _df(rng.integers(-50, 0, 300), 'val_b')))

    # --- 11. Sparse key values ---
    sparse = [1, 10 ** 12, 2 ** 62, -(2 ** 62), 3 * 10 ** 15]
    add(BinaryCase('11_sparse_keys', _df(sparse * 3, 'val_a', 'int64'), _df(sparse[::-1], 'val_b', 'int64')))

    # --- 12. Mixed dtypes ---
    add(BinaryCase('12_int32_vs_int64', _df([1, 2, 3], 'val_a', 'int32'), _df([2, 3, 4], 'val_b', 'int64')))
    add(BinaryCase('12_float_vs_int', _df([1.0, 2.0, 3.0], 'val_a'), _df([2, 3, 4], 'val_b')))
    add(BinaryCase('12_fractional_rejected', _df([1.5, 2.0], 'val_a'), _df([1, 2], 'val_b'),
                   expect_error=ValueError, encoder_only=True))
    add(BinaryCase('12_numeric_vs_string_rejected', _df([1, 2], 'val_a'), _df(['1', '2'], 'val_b'),
                   expect_error=ValueError, encoder_only=True))

    # --- 13. String and categorical keys (shared dictionary) ---
    add(BinaryCase('13_string_keys', _df(['x', 'y', 'z', 'y'], 'val_a'), _df(['y', 'w', 'x'], 'val_b')))
    add(BinaryCase('13_categorical_keys', pd.DataFrame({'key': pd.Categorical(['a', 'b', 'a']), 'val_a': [0, 1, 2]}),
                   pd.DataFrame({'key': pd.Categorical(['a', 'c', 'b']), 'val_b': [0, 1, 2]})))

    # --- 14. Different key names ---
    add(BinaryCase('14_different_key_names', pd.DataFrame({'a_id': [1, 2, 2], 'val_a': [0, 1, 2]}),
                   pd.DataFrame({'b_id': [2, 2, 3], 'val_b': [0, 1, 2]}), left_on='a_id', right_on='b_id'))

    # --- 15. Composite (2-column) keys, with collisions on each column alone ---
    l = pd.DataFrame({'C': rng.integers(0, 4, 200), 'A': rng.integers(0, 4, 200), 'val_a': np.arange(200)})
    r = pd.DataFrame({'C': rng.integers(0, 4, 150), 'A': rng.integers(0, 4, 150), 'val_b': np.arange(150)})
    add(BinaryCase('15_composite_key', l, r, left_on=['C', 'A']))
    swap = pd.DataFrame({'C': [1, 2], 'A': [2, 1], 'val_a': [0, 1]})
    add(BinaryCase('15_composite_key_swapped_values', swap, pd.DataFrame({'C': [2, 1], 'A': [1, 1], 'val_b': [0, 1]}),
                   left_on=['C', 'A'], note='(1,2) must not match (2,1)'))

    # --- 16. Payload name collisions (row-id result must still be exact) ---
    add(BinaryCase('16_payload_collision', pd.DataFrame({'key': [1, 2], 'val': [10, 20]}),
                   pd.DataFrame({'key': [1, 2], 'val': [30, 40]})))

    # --- 17. Self-join with the same DataFrame object ---
    same = _df([1, 1, 2, 3, 3, 3], 'val')
    add(BinaryCase('17_self_join_same_object', same, same))

    # --- 18. Input order: sorted, reverse, shuffled ---
    keys = rng.integers(0, 40, 400)
    other = rng.integers(0, 40, 300)
    add(BinaryCase('18_sorted_inputs', _df(np.sort(keys), 'val_a'), _df(np.sort(other), 'val_b')))
    add(BinaryCase('18_reverse_sorted_inputs', _df(np.sort(keys)[::-1], 'val_a'), _df(np.sort(other)[::-1], 'val_b')))
    add(BinaryCase('18_shuffled_inputs', _df(keys, 'val_a'), _df(other, 'val_b')))

    # --- 19. Skew extremes ---
    for z in (0.0, 1.2, 3.0):
        ds = generate('matrix', N=1_500, n_B=100, z=z, seed=19)
        add(BinaryCase(f'19_skew_z{z:g}', ds.tables['R'], ds.tables['S'], left_on='B'))
    hot = np.where(rng.random(2_000) < 0.99, 7, rng.integers(100, 10_000, 2_000))
    add(BinaryCase('19_one_key_holds_99pct', _df(hot, 'val_a'), _df(hot[:500], 'val_b')))

    # --- Power-of-two strides (bad for naive power-of-two tables / radix masks) ---
    stride = _df([k * 2 ** 16 for k in rng.integers(0, 64, 500)], 'val_a', 'int64')
    add(BinaryCase('xx_keys_multiple_of_2pow16', stride, _df([k * 2 ** 16 for k in range(64)], 'val_b', 'int64')))

    return cases


# ==========================================================================
# 2. Multi-Way Edge-Case Catalogue (baselines plan section 4.7, generic part)
# ==========================================================================
class MultiwayCase:
    def __init__(self, case_id: str, query: List[Dict[str, Any]], expect_error: Optional[type] = None,
                 all_orders: bool = False, note: str = ''):
        self.case_id = case_id
        self.query = query
        self.expect_error = expect_error
        self.all_orders = all_orders            # test every variable order (small queries only)
        self.note = note

    def variables(self) -> List[str]:
        return sorted({a for rel in self.query for a in rel['attrs']})

    def orders(self, limit: int = 120) -> List[List[str]]:
        """Every permutation of the variables (capped), for variable-order invariance."""
        return [list(p) for p in itertools.islice(itertools.permutations(self.variables()), limit)]

    def __repr__(self) -> str:
        return self.case_id


def _rel(name: str, attrs: List[str], data: Dict[str, Any]) -> Dict[str, Any]:
    return {'name': name, 'attrs': attrs, 'table': pd.DataFrame(data)[attrs]}


def _random_rel(rng, name: str, attrs: List[str], n: int, domain: int) -> Dict[str, Any]:
    return _rel(name, attrs, {a: rng.integers(0, domain, n) for a in attrs})


def _cycle(rng, length: int, n: int, domain: int) -> List[Dict[str, Any]]:
    names = [chr(ord('A') + i) for i in range(length)]
    return [_random_rel(rng, f'E{i}', [names[i], names[(i + 1) % length]], n, domain) for i in range(length)]


def multiway_cases() -> List[MultiwayCase]:
    rng = np.random.default_rng(4747)
    cases: List[MultiwayCase] = []
    add = cases.append

    # --- Acyclic: line (3..5), star, branching tree ---
    for k in (3, 4, 5):
        ds = generate('line', k=k, N=60, n_B=6, z=0.8, seed=k)
        add(MultiwayCase(f'acyclic_line_{k}', ds.lftj_query(), all_orders=(k <= 4)))
    ds = generate('star', k=3, N=40, n_B=5, z=1.0, seed=3)
    add(MultiwayCase('acyclic_star_3', ds.lftj_query(), all_orders=True))
    add(MultiwayCase('acyclic_tree', [
        _random_rel(rng, 'R', ['A', 'B'], 40, 5), _random_rel(rng, 'S', ['B', 'C'], 40, 5),
        _random_rel(rng, 'T', ['B', 'D'], 40, 5), _random_rel(rng, 'U', ['D', 'E'], 40, 5)], all_orders=True))

    # --- Cyclic: triangle, 4-cycle, 5-cycle, K4 ---
    add(MultiwayCase('cyclic_triangle', _cycle(rng, 3, 80, 6), all_orders=True))
    add(MultiwayCase('cyclic_triangle_planted', generate('triangle', N=200, n_B=10, z=1.2, planted=True, seed=6).lftj_query(),
                     all_orders=True))
    add(MultiwayCase('cyclic_4cycle', _cycle(rng, 4, 60, 5), all_orders=True))
    add(MultiwayCase('cyclic_5cycle', _cycle(rng, 5, 40, 4), all_orders=True))
    k4 = [_random_rel(rng, f'K{a}{b}', [a, b], 50, 4) for a, b in itertools.combinations('ABCD', 2)]
    add(MultiwayCase('cyclic_K4', k4, all_orders=True))
    add(MultiwayCase('cyclic_10cycle_depth', _cycle(rng, 10, 6, 2), note='recursion depth (output kept small: 12 rows per edge gives 5.4e7 bindings)'))

    # --- Structure edge cases ---
    add(MultiwayCase('disconnected_components', [_random_rel(rng, 'R', ['A', 'B'], 6, 3),
                                                 _random_rel(rng, 'S', ['C', 'D'], 5, 3)], all_orders=True))
    add(MultiwayCase('variable_in_one_relation', [_random_rel(rng, 'R', ['A', 'B'], 30, 4),
                                                  _random_rel(rng, 'S', ['B', 'C'], 30, 4)], all_orders=True))
    add(MultiwayCase('empty_relation', [_random_rel(rng, 'R', ['A', 'B'], 20, 4),
                                        _rel('S', ['B', 'C'], {'B': np.array([], dtype=np.int64),
                                                               'C': np.array([], dtype=np.int64)})]))
    add(MultiwayCase('single_rows', [_rel('R', ['A', 'B'], {'A': [1], 'B': [2]}),
                                     _rel('S', ['B', 'C'], {'B': [2], 'C': [3]})]))
    add(MultiwayCase('disjoint', [_rel('R', ['A', 'B'], {'A': [1, 2], 'B': [1, 2]}),
                                  _rel('S', ['B', 'C'], {'B': [3, 4], 'C': [1, 2]})]))
    add(MultiwayCase('duplicates_in_every_relation', [
        _rel('R', ['A', 'B'], {'A': [1, 1, 1, 2], 'B': [2, 2, 2, 2]}),
        _rel('S', ['B', 'C'], {'B': [2, 2, 2], 'C': [3, 3, 4]}),
        _rel('T', ['C', 'A'], {'C': [3, 3, 4], 'A': [1, 1, 2]})], all_orders=True))
    add(MultiwayCase('hot_key_skew_z3', generate('triangle', N=300, n_B=20, z=3.0, seed=9).lftj_query(), all_orders=True))
    add(MultiwayCase('arity_1_relation', [_random_rel(rng, 'R', ['A', 'B'], 30, 5), _random_rel(rng, 'U', ['B'], 6, 5)],
                     all_orders=True))
    add(MultiwayCase('arity_3_relation', [_random_rel(rng, 'R', ['A', 'B', 'C'], 40, 3),
                                          _random_rel(rng, 'S', ['C', 'D'], 20, 3),
                                          _random_rel(rng, 'T', ['A', 'D'], 20, 3)], all_orders=True))
    add(MultiwayCase('single_relation_query', [_random_rel(rng, 'R', ['A', 'B'], 25, 3)], all_orders=True))
    base = pd.DataFrame({'X': rng.integers(0, 5, 40), 'Y': rng.integers(0, 5, 40)})
    add(MultiwayCase('same_table_used_twice', [
        {'name': 'R1', 'attrs': ['A', 'B'], 'table': base.rename(columns={'X': 'A', 'Y': 'B'})},
        {'name': 'R2', 'attrs': ['B', 'C'], 'table': base.rename(columns={'X': 'B', 'Y': 'C'})}], all_orders=True))
    ext = [INT64_MIN, INT64_MAX, 0, -1]
    add(MultiwayCase('int64_extremes', [
        _rel('R', ['A', 'B'], {'A': np.array(ext, dtype=np.int64), 'B': np.array(ext[::-1], dtype=np.int64)}),
        _rel('S', ['B', 'C'], {'B': np.array(ext, dtype=np.int64), 'C': np.array(ext, dtype=np.int64)}),
        _rel('T', ['C', 'A'], {'C': np.array(ext, dtype=np.int64), 'A': np.array(ext[::-1], dtype=np.int64)})],
        all_orders=True))
    add(MultiwayCase('string_values', [_rel('R', ['A', 'B'], {'A': ['u', 'v', 'v'], 'B': ['p', 'q', 'p']}),
                                       _rel('S', ['B', 'C'], {'B': ['q', 'p', 'p'], 'C': ['x', 'y', 'z']})],
                     all_orders=True))
    return cases
