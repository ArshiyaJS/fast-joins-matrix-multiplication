# tests/cpp/test_plan_and_smoke.py
# The pairwise plan executor (binary algorithms on multi-relation shapes) and the
# smoke runner itself are checked here, using the core's debug nested-loop join.
import os
import pytest
import pandas as pd

from fastjoins.datagen import generate, build_manifest
from fastjoins.testing.oracle import oracle_multiway
from fastjoins.testing.plan_executor import execute_plan, plan_result_bag
from fastjoins.testing.smoke import run_smoke

PLAN_SHAPES = [('matrix', {}), ('line', {'k': 3}), ('line', {'k': 5}), ('star', {'k': 3}),
               ('triangle', {}), ('cycle4', {}), ('self_join', {})]


# ==========================================================================
# 1. Pairwise Plans
# ==========================================================================
@pytest.mark.parametrize("shape, kw", PLAN_SHAPES, ids=[f"{s}{kw.get('k', '')}" for s, kw in PLAN_SHAPES])
def test_pairwise_plan_matches_multiway_oracle(binary_algo, shape, kw):
    """Test Case 1: Every shape's pairwise plan (incl. the triangle's composite (C, A) step) gives the oracle bag."""
    if binary_algo.family != 'cpp':
        pytest.skip("plan executor drives C++ algorithms")
    if not binary_algo.composite_keys and shape in ('triangle', 'cycle4'):
        pytest.skip("composite keys not supported")
    ds = generate(shape, N=60, n_B=6, z=1.0, seed=31, **kw)
    expected = oracle_multiway(ds.lftj_query())
    result, diag = execute_plan(binary_algo.algo, ds, mode='materialise', params=binary_algo.params)
    assert plan_result_bag(result, ds.variables()) == expected
    count, _ = execute_plan(binary_algo.algo, ds, mode='count', params=binary_algo.params)
    assert count == expected.total()


# ==========================================================================
# 2. Smoke Runner Machinery
# ==========================================================================
def test_oversized_multiway_count_runs_at_reduced_size():
    """Test Case 3: A multi-way count run above the enumeration limit is re-run at a smaller N and labelled."""
    from fastjoins.testing.smoke import smoke_one
    ds = generate('matrix', N=200, n_B=5, z=1.0, seed=3)
    build_manifest(ds)
    row = smoke_one('_debug_nested_loop_multiway', 'multiway', ds, 'count', warmup=0, repeats=1,
                    count_enumeration_limit=500)
    assert row['status'] == 'PASS', row['reason']
    assert row['reduced_from_N'] == 200 and row['N'] < 200
    assert row['expected_output'] <= 500
    assert row['size_note'].startswith('REDUCED SIZE')


def test_smoke_runner_on_debug_join(tmp_path):
    """Test Case 2: The smoke runner times, checks and reports a small slice of the grid."""
    df = run_smoke('_debug_nested_loop', shapes=['matrix'], max_N=1_000, data_root=str(tmp_path / 'data'),
                   results_root=str(tmp_path / 'results'), warmup=0, repeats=1, verbose=False)
    assert len(df) == 27 * 2
    assert (df['status'] == 'PASS').all(), df[df['status'] != 'PASS'][['dataset', 'mode', 'reason']].to_string()
    report = (tmp_path / 'results' / '_debug_nested_loop' / 'smoke_report.txt').read_text(encoding='utf-8')
    assert 'Pass / fail by shape and mode' in report
    assert os.path.isfile(tmp_path / 'results' / '_debug_nested_loop' / 'smoke_results.csv')
