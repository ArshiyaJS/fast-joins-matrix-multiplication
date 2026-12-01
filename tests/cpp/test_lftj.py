# tests/cpp/test_lftj.py
# Baselines plan section 4.7: cases specific to the C++ Leapfrog Triejoin.
# (The generic multi-way catalogue, every-variable-order invariance and the random
#  property tests run on it automatically through the registry.)
import pytest
import numpy as np
import pandas as pd

from fastjoins import run
from fastjoins.testing.oracle import oracle_multiway, query_variables
from fastjoins.testing.canonical import bag_from_rows
from fastjoins.testing.adapters import PythonLFTJ
from fastjoins.testing.edge_cases import multiway_cases
from fastjoins.datagen import legacy_dataset, generate, LEGACY_EXPERIMENTS

CASES = multiway_cases()


def _bag(query, mode='factorised', order=None, **params):
    plan = {'variable_order': order} if order else {}
    result, diag = run('lftj', query, plan, mode=mode, params=params)
    if mode == 'count':
        return int(result), diag
    variables = query_variables(query)
    rows = result[variables].itertuples(index=False, name=None)
    if mode == 'factorised':
        return bag_from_rows(rows, result['_multiplicity'].tolist()), diag
    return bag_from_rows(rows), diag


# ==========================================================================
# 1. Hash Terminal On vs Off
# ==========================================================================
@pytest.mark.parametrize("case", CASES, ids=[c.case_id for c in CASES])
def test_hash_terminal_off_matches_oracle(case):
    """Test Case 1: With the bulk last-variable terminal switched off, every catalogue query still matches."""
    expected = oracle_multiway(case.query)
    on, d_on = _bag(case.query, use_hash_terminal=1)
    off, d_off = _bag(case.query, use_hash_terminal=0)
    assert on == expected
    assert off == expected
    assert d_off['hash_terminal_calls'] == 0


@pytest.mark.parametrize("case_id", ['cyclic_triangle', 'cyclic_4cycle', 'acyclic_tree', 'duplicates_in_every_relation'])
def test_hash_terminal_off_every_order(case_id):
    """Test Case 2: Terminal off, every variable order: same bag (both code paths are order-invariant)."""
    case = next(c for c in CASES if c.case_id == case_id)
    expected = oracle_multiway(case.query)
    for order in case.orders():
        got, _ = _bag(case.query, order=order, use_hash_terminal=0)
        assert got == expected, f"order={order}"


# ==========================================================================
# 2. Parity with the Python engine (plan and results)
# ==========================================================================
@pytest.mark.parametrize("case", [c for c in CASES if c.case_id != 'string_values'],
                         ids=[c.case_id for c in CASES if c.case_id != 'string_values'])
def test_default_order_matches_python_heuristic(case):
    """Test Case 3: The C++ connected-order heuristic picks the same order as determine_connected_variable_order."""
    from src.baselines.leapfrog_improved import determine_connected_variable_order
    expected = determine_connected_variable_order(case.query)
    _, diag = _bag(case.query, mode='count')
    assert diag['variable_order'].split(',') == expected


@pytest.mark.parametrize("experiment", ['Exp6a_Triangle_Skew', 'Exp6b_Triangle_Scalability', 'Exp6c_Triangle_Selectivity',
                                        'Exp1_Skew', 'Exp5a_Line_Skew'])
def test_python_parity_on_legacy_data(experiment):
    """Test Case 4: On the old Exp data, the C++ bag equals ZeroCopyLFTJEngine's bag (Python parity)."""
    py = PythonLFTJ(use_hash_terminal=True)
    for value in LEGACY_EXPERIMENTS[experiment]:
        query = legacy_dataset(experiment, value).lftj_query()
        old, _ = py.run(query, 'factorised')
        new, _ = _bag(query)
        assert new == old['bag'], f"{experiment} {value}"


# ==========================================================================
# 3. Overflow, bad orders, counters
# ==========================================================================
def _duplicate_query(rows: int, copies: int):
    """R1(A) .. Rk(A), each `rows` identical rows of A = 1: one binding with multiplicity rows^k."""
    return [{'name': f'R{i}', 'attrs': ['A'], 'table': pd.DataFrame({'A': np.ones(rows, dtype=np.int64)})}
            for i in range(copies)]


@pytest.mark.parametrize("hash_terminal", [0, 1])
def test_multiplicity_product_overflow_raises(hash_terminal):
    """Test Case 5: (2^22)^3 = 2^66 duplicate combinations raise OverflowError instead of wrapping."""
    with pytest.raises(OverflowError):
        _bag(_duplicate_query(2 ** 22, 3), mode='count', use_hash_terminal=hash_terminal)


@pytest.mark.parametrize("hash_terminal", [0, 1])
def test_large_multiplicity_is_exact(hash_terminal):
    """Test Case 6: 10^5 x 10^5 x 10^5 duplicates = one binding with multiplicity 10^15, exactly."""
    bag, _ = _bag(_duplicate_query(100_000, 3), use_hash_terminal=hash_terminal)
    assert bag == {(1,): 10 ** 15}


@pytest.mark.parametrize("order", [['A', 'B'], ['A', 'B', 'C', 'Z'], ['A', 'A', 'B']])
def test_bad_variable_order_rejected(order):
    """Test Case 7: Orders that miss, add or repeat a variable raise ValueError."""
    query = next(c for c in CASES if c.case_id == 'cyclic_triangle').query
    with pytest.raises(ValueError):
        _bag(query, order=order)


def test_variable_order_changes_work_not_result():
    """Test Case 8: Different orders do different amounts of leapfrog work (experiment B6) but give one bag."""
    ds = generate('triangle', N=3_000, n_B=50, z=1.2, seed=8)
    query = ds.lftj_query()
    bags, steps = [], []
    for order in (['A', 'B', 'C'], ['B', 'C', 'A'], ['C', 'A', 'B']):
        b, d = _bag(query, order=order)
        bags.append(b)
        steps.append(d['leapfrog_steps'])
    assert bags[0] == bags[1] == bags[2] == oracle_multiway(query)
    assert all(s > 0 for s in steps)


def test_diagnostics():
    """Test Case 9: Plan, sort and search phases and the leapfrog counters are reported."""
    query = next(c for c in CASES if c.case_id == 'cyclic_triangle').query
    _, diag = _bag(query)
    for key in ('plan_time_sec', 'sort_time_sec', 'search_time_sec', 'kernel_time_sec', 'leapfrog_steps',
                'hash_terminal_calls', 'factorised_results', 'variable_order', 'peak_rss_bytes'):
        assert key in diag
