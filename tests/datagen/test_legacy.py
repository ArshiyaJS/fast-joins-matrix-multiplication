# tests/datagen/test_legacy.py
# Gate G1: legacy mode reproduces the old Exp1-6 tables exactly.
import os
import pytest
import pandas as pd

from src.encoders.workload_generator_zipfianSkewSelectivity import MultiTopologyWorkloadGenerator
from fastjoins.datagen import legacy_dataset, exact_output_size, LEGACY_EXPERIMENTS

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLD = MultiTopologyWorkloadGenerator(base_seed=42)


# ==========================================================================
# 1. Row-for-row equality with the old generator (matrix, star, line)
# ==========================================================================
@pytest.mark.parametrize("z", LEGACY_EXPERIMENTS['Exp1_Skew'])
def test_exp1_matrix_tables_identical(z):
    """Test Case 1: Exp1 R and S equal MultiTopologyWorkloadGenerator output exactly."""
    R_old, S_old = OLD.generate_matrix_query(N=1_000, n_A=500, n_B=100, n_C=500, skew_b=z)
    ds = legacy_dataset('Exp1_Skew', z)
    pd.testing.assert_frame_equal(ds.tables['R'], R_old)
    pd.testing.assert_frame_equal(ds.tables['S'], S_old)


@pytest.mark.parametrize("N, z", LEGACY_EXPERIMENTS['Exp2_Scalability'])
def test_exp2_matrix_tables_identical(N, z):
    """Test Case 2: Exp2 tables are identical for every (N, z)."""
    R_old, S_old = OLD.generate_matrix_query(N=N, n_A=N // 2, n_B=100, n_C=N // 2, skew_b=z)
    ds = legacy_dataset('Exp2_Scalability', (N, z))
    pd.testing.assert_frame_equal(ds.tables['R'], R_old)
    pd.testing.assert_frame_equal(ds.tables['S'], S_old)


@pytest.mark.parametrize("n_B", LEGACY_EXPERIMENTS['Exp4c_Star_Selectivity'])
def test_exp4_star_tables_identical(n_B):
    """Test Case 3: Star center and both leaves are identical."""
    center_old, leaves_old = OLD.generate_star_query(N=1_000, num_leaves=2, domain_center_b=n_B, skew_b=1.0)
    ds = legacy_dataset('Exp4c_Star_Selectivity', n_B)
    pd.testing.assert_frame_equal(ds.tables['center'], center_old)
    pd.testing.assert_frame_equal(ds.tables['leaf_0'], leaves_old[0])
    pd.testing.assert_frame_equal(ds.tables['leaf_1'], leaves_old[1])


@pytest.mark.parametrize("z", LEGACY_EXPERIMENTS['Exp5a_Line_Skew'])
def test_exp5_line_tables_identical(z):
    """Test Case 4: The 2-relation line tables are identical."""
    old = OLD.generate_acyclic_path_query(N=1_000, path_length=2, domain_sizes=[500, 100, 500], skew_factors=[z, z])
    ds = legacy_dataset('Exp5a_Line_Skew', z)
    pd.testing.assert_frame_equal(ds.tables['R1'], old[0])
    pd.testing.assert_frame_equal(ds.tables['R2'], old[1])


# ==========================================================================
# 2. Output sizes equal the ones recorded by the old benchmark runs
# ==========================================================================
def _recorded_output_rows(experiment):
    """pandas ground truth for Exp1-5; leapfrog_improved for Exp6 (the only engine that ran it)."""
    if experiment.startswith('Exp6'):
        path = os.path.join(REPO_ROOT, 'benchmark results leapfrog', f'{experiment}_results.csv')
        algo = 'leapfrog_improved'
    else:
        path = os.path.join(REPO_ROOT, 'benchmark results', f'{experiment}_results.csv')
        algo = 'pandas'
    df = pd.read_csv(path)
    return df[df['algorithm'] == algo]['output_rows'].astype(int).tolist()


@pytest.mark.parametrize("experiment", list(LEGACY_EXPERIMENTS))
def test_output_sizes_match_old_results(experiment):
    """Test Case 5: For every Exp1-6 configuration, the exact output size equals the old recorded result."""
    recorded = _recorded_output_rows(experiment)
    values = LEGACY_EXPERIMENTS[experiment]
    assert len(recorded) == len(values)
    computed = [exact_output_size(legacy_dataset(experiment, v)) for v in values]
    assert computed == recorded
