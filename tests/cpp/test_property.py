# tests/cpp/test_property.py
# Test Case 25: randomised property tests against the oracle. hypothesis shrinks
# any failing input to a minimal example, which is printed in the failure.
import numpy as np
import pandas as pd
from hypothesis import given, settings, HealthCheck, strategies as st

from fastjoins.testing.oracle import oracle_binary, oracle_multiway
from fastjoins.testing.canonical import pair_diff_summary

SETTINGS = dict(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])


# ==========================================================================
# 1. Binary: 200 random small cases per algorithm
# ==========================================================================
@st.composite
def binary_inputs(draw):
    domain = draw(st.integers(1, 12))
    offset = draw(st.sampled_from([0, -6, 2 ** 40, -(2 ** 62)]))
    n1 = draw(st.integers(0, 40))
    n2 = draw(st.integers(0, 40))
    null_p = draw(st.sampled_from([0.0, 0.0, 0.2]))
    keys1 = draw(st.lists(st.integers(0, domain - 1), min_size=n1, max_size=n1))
    keys2 = draw(st.lists(st.integers(0, domain - 1), min_size=n2, max_size=n2))
    nulls1 = draw(st.lists(st.floats(0, 1), min_size=n1, max_size=n1))
    nulls2 = draw(st.lists(st.floats(0, 1), min_size=n2, max_size=n2))

    def column(keys, nulls):
        values = [None if u < null_p else k + offset for k, u in zip(keys, nulls)]
        return pd.Series(values, dtype='Int64' if null_p else 'int64')

    df1 = pd.DataFrame({'key': column(keys1, nulls1), 'val_a': np.arange(n1)})
    df2 = pd.DataFrame({'key': column(keys2, nulls2), 'val_b': np.arange(n2)})
    return df1, df2


@settings(max_examples=200, **SETTINGS)
@given(data=binary_inputs())
def test_random_binary_joins_match_oracle(binary_algo, data):
    """Test Case 25a: size, domain, duplicates, NULLs and negative/huge offsets all vary."""
    df1, df2 = data
    if not binary_algo.encoder_contract:
        # Python baselines handle NaN keys themselves; give them float NaN, not pd.NA
        df1 = df1.assign(key=df1['key'].astype('float64'))
        df2 = df2.assign(key=df2['key'].astype('float64'))
        if df1['key'].abs().max() > 2 ** 52 or df2['key'].abs().max() > 2 ** 52:
            df1 = df1.assign(key=df1['key'] % 1_000)
            df2 = df2.assign(key=df2['key'] % 1_000)
    expected = oracle_binary(df1, df2, 'key', 'key')
    got, _ = binary_algo.run(df1, df2, 'key', 'key', 'materialise')
    assert np.array_equal(got['pairs'], expected), pair_diff_summary(expected, got['pairs'])


# ==========================================================================
# 2. Multi-way: random queries over random small relations
# ==========================================================================
SHAPES = {
    'line3': [('R', ['A', 'B']), ('S', ['B', 'C']), ('T', ['C', 'D'])],
    'star3': [('R', ['B', 'A']), ('S', ['B', 'C']), ('T', ['B', 'D'])],
    'triangle': [('R', ['A', 'B']), ('S', ['B', 'C']), ('T', ['C', 'A'])],
    'cycle4': [('R', ['A', 'B']), ('S', ['B', 'C']), ('T', ['C', 'D']), ('U', ['D', 'A'])],
}


@st.composite
def multiway_inputs(draw):
    shape = draw(st.sampled_from(sorted(SHAPES)))
    domain = draw(st.integers(1, 5))
    query = []
    for name, attrs in SHAPES[shape]:
        n = draw(st.integers(0, 12))
        data = {a: draw(st.lists(st.integers(-2, domain - 3), min_size=n, max_size=n)) for a in attrs}
        query.append({'name': name, 'attrs': attrs, 'table': pd.DataFrame(data, columns=attrs).astype('int64')})
    variables = sorted({a for _, attrs in SHAPES[shape] for a in attrs})
    order = draw(st.permutations(variables))
    return query, list(order)


@settings(max_examples=100, **SETTINGS)
@given(data=multiway_inputs())
def test_random_multiway_joins_match_oracle(multiway_algo, data):
    """Test Case 25b: random line / star / triangle / 4-cycle queries under a random variable order."""
    query, order = data
    mode = 'factorised' if 'factorised' in multiway_algo.modes else 'materialise'
    expected = oracle_multiway(query)
    got, _ = multiway_algo.run(query, mode, variable_order=order)
    assert got['bag'] == expected, expected.diff_summary(got['bag'])
