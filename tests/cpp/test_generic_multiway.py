# tests/cpp/test_generic_multiway.py
# Baselines plan section 4.7 (generic part): every multi-way engine must return
# the oracle's bag in every mode and under EVERY variable order.
import pytest
import pandas as pd

import fastjoins
from fastjoins.testing.oracle import oracle_multiway
from fastjoins.testing.edge_cases import multiway_cases

CASES = multiway_cases()
CASE_IDS = [c.case_id for c in CASES]


def _check(algo, case, mode, order=None):
    reason = algo.supports(case.query)
    if reason:
        pytest.skip(reason)
    if mode not in algo.modes:
        pytest.skip(f"{mode} not supported")
    expected = oracle_multiway(case.query)
    got, _ = algo.run(case.query, mode, variable_order=order)
    assert got['count'] == expected.total(), f"order={order}"
    if mode != 'count':
        assert got['bag'] == expected, f"order={order}: {expected.diff_summary(got['bag'])}"


# ==========================================================================
# 1. Catalogue in every mode (engine's default order)
# ==========================================================================
@pytest.mark.parametrize("mode", ['count', 'materialise', 'factorised'])
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_catalogue(multiway_algo, case, mode):
    """Test Case 1: Bag (and count) equal the oracle for every catalogue query."""
    _check(multiway_algo, case, mode)


# ==========================================================================
# 2. Variable-Order Invariance (the most important missing LFTJ test)
# ==========================================================================
ORDER_CASES = [c for c in CASES if c.all_orders]


@pytest.mark.parametrize("case", ORDER_CASES, ids=[c.case_id for c in ORDER_CASES])
def test_every_variable_order(multiway_algo, case):
    """Test Case 2: Every permutation of the variables gives the same bag."""
    mode = 'factorised' if 'factorised' in multiway_algo.modes else 'materialise'
    for order in case.orders():
        _check(multiway_algo, case, mode, order)


# ==========================================================================
# 3. Mode Agreement
# ==========================================================================
@pytest.mark.parametrize("case_id", ['cyclic_triangle', 'duplicates_in_every_relation', 'acyclic_star_3'])
def test_factorised_matches_materialise(multiway_algo, case_id):
    """Test Case 3: factorised multiplicities unroll to exactly the materialised bag; bindings are unique."""
    case = next(c for c in CASES if c.case_id == case_id)
    if 'factorised' not in multiway_algo.modes:
        pytest.skip("factorised not supported")
    fact, _ = multiway_algo.run(case.query, 'factorised')
    mat, _ = multiway_algo.run(case.query, 'materialise')
    assert fact['bag'] == mat['bag']
    assert fact['count'] == mat['count']


# ==========================================================================
# 4. C++ Path Only
# ==========================================================================
def test_repeated_attribute_rejected(multiway_algo):
    """Test Case 4: R(A, A) is rejected with a clear error (decision: unsupported, filter in Python if needed)."""
    if multiway_algo.family != 'cpp':
        pytest.skip("C++ path only")
    df = pd.DataFrame({'A': [1, 2]})
    query = [{'name': 'R', 'attrs': ['A', 'A'], 'table': df}]
    with pytest.raises(ValueError):
        multiway_algo.run(query, 'count')


def test_multiway_output_too_large(multiway_algo):
    """Test Case 5: materialise above the budget raises OutputTooLarge."""
    if multiway_algo.family != 'cpp':
        pytest.skip("C++ path only")
    query = [{'name': 'R', 'attrs': ['A', 'B'], 'table': pd.DataFrame({'A': range(300), 'B': [1] * 300})},
             {'name': 'S', 'attrs': ['B', 'C'], 'table': pd.DataFrame({'B': [1] * 300, 'C': range(300)})}]
    with pytest.raises(fastjoins.OutputTooLarge):
        multiway_algo.run(query, 'materialise', output_budget=10_000)
