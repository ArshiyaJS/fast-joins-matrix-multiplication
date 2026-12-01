# tests/cpp/test_oracle.py
# The oracle is the ground truth for everything else, so it is tested first:
# DuckDB and pandas must agree, and both must match hand-computed answers.
import pytest
import numpy as np
import pandas as pd

from fastjoins.testing.oracle import (
    oracle_binary, oracle_multiway, duckdb_binary_pairs, pandas_binary_pairs,
    duckdb_multiway_bag, pandas_multiway_bag
)
from fastjoins.testing.edge_cases import binary_cases, multiway_cases

BINARY_CASES = [c for c in binary_cases() if c.expect_error is None]
MULTIWAY_CASES = multiway_cases()


# ==========================================================================
# 1. Hand-Computed Answers
# ==========================================================================
def test_binary_happy_path_pairs():
    """Test Case 1: keys 3 and 4 match, giving pairs (2,0) and (3,1)."""
    df1 = pd.DataFrame({'key': [1, 2, 3, 4]})
    df2 = pd.DataFrame({'key': [3, 4, 5, 6]})
    assert oracle_binary(df1, df2, 'key', 'key').tolist() == [[2, 0], [3, 1]]


def test_binary_null_never_matches_null():
    """Test Case 2: NULL = NULL is not a match in either oracle."""
    df1 = pd.DataFrame({'key': [np.nan, 1.0]})
    df2 = pd.DataFrame({'key': [np.nan, 1.0]})
    assert oracle_binary(df1, df2, 'key', 'key').tolist() == [[1, 1]]


def test_multiway_duplicate_multiplicity():
    """Test Case 3: 3 identical R rows x 2 identical S rows -> one binding with multiplicity 6."""
    query = [{'name': 'R', 'attrs': ['A', 'B'], 'table': pd.DataFrame({'A': [1, 1, 1], 'B': [2, 2, 2]})},
             {'name': 'S', 'attrs': ['B', 'C'], 'table': pd.DataFrame({'B': [2, 2], 'C': [3, 3]})}]
    assert oracle_multiway(query) == {(1, 2, 3): 6}


def test_multiway_cross_product():
    """Test Case 4: Relations with no shared variable give a cartesian product."""
    query = [{'name': 'R', 'attrs': ['A'], 'table': pd.DataFrame({'A': [1, 2]})},
             {'name': 'S', 'attrs': ['B'], 'table': pd.DataFrame({'B': [5, 6, 7]})}]
    assert oracle_multiway(query).total() == 6


# ==========================================================================
# 2. DuckDB and pandas Agree on the Whole Catalogue
# ==========================================================================
@pytest.mark.parametrize("case", BINARY_CASES, ids=[c.case_id for c in BINARY_CASES])
def test_binary_oracles_agree(case):
    """Test Case 5: The two binary oracles give identical pair bags on every catalogue case."""
    a = duckdb_binary_pairs(case.df1, case.df2, case.left_on, case.right_on)
    b = pandas_binary_pairs(case.df1, case.df2, case.left_on, case.right_on)
    assert np.array_equal(a, b)
    assert len({tuple(p) for p in a.tolist()}) == len(a)


@pytest.mark.parametrize("case", MULTIWAY_CASES, ids=[c.case_id for c in MULTIWAY_CASES])
def test_multiway_oracles_agree(case):
    """Test Case 6: The two multi-way oracles give identical bags on every catalogue case."""
    assert duckdb_multiway_bag(case.query) == pandas_multiway_bag(case.query)
