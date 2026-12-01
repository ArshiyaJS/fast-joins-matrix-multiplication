# tests/datagen/test_generate.py
import os
import pytest
import numpy as np
import pandas as pd

from fastjoins.datagen import (
    generate, save_dataset, load_dataset, build_manifest, exact_output_size, smoke_configs, SHAPES
)

INT64_MIN = int(np.iinfo(np.int64).min)
INT64_MAX = int(np.iinfo(np.int64).max)

SHAPE_CASES = [
    ('matrix', {}),
    ('line', {'k': 2}),
    ('line', {'k': 3}),
    ('line', {'k': 5}),
    ('star', {'k': 1}),
    ('star', {'k': 3}),
    ('triangle', {}),
    ('triangle', {'planted': True}),
    ('cycle4', {}),
    ('cycle4', {'planted': True}),
    ('self_join', {}),
]


def _pandas_output_size(ds):
    """Independent count: chain pandas merges on the shared variables (small inputs only)."""
    rels = [ds.relation(r['name']).dropna() for r in ds.query]
    out = rels[0]
    for rel in rels[1:]:
        common = [c for c in rel.columns if c in out.columns]
        out = out.merge(rel, on=common) if common else out.merge(rel, how='cross')
    return len(out)


# ==========================================================================
# 1. Determinism: same seed -> byte-identical Parquet
# ==========================================================================
@pytest.mark.parametrize("shape, kw", SHAPE_CASES)
def test_same_seed_gives_identical_parquet(tmp_path, shape, kw):
    """Test Case 1: Two runs with the same seed write byte-identical Parquet files."""
    a = save_dataset(generate(shape, N=2_000, n_B=50, z=1.2, density=1e-2, seed=7, **kw), str(tmp_path / 'a'))
    b = save_dataset(generate(shape, N=2_000, n_B=50, z=1.2, density=1e-2, seed=7, **kw), str(tmp_path / 'b'))
    files = sorted(f for f in os.listdir(a) if f.endswith('.parquet'))
    assert files
    for f in files:
        with open(os.path.join(a, f), 'rb') as fa, open(os.path.join(b, f), 'rb') as fb:
            assert fa.read() == fb.read(), f
    with open(os.path.join(a, 'manifest.json'), 'rb') as fa, open(os.path.join(b, 'manifest.json'), 'rb') as fb:
        assert fa.read() == fb.read()


def test_different_seed_gives_different_data():
    """Test Case 2: Changing the seed changes the rows."""
    a = generate('matrix', N=1_000, n_B=30, z=0.8, seed=1)
    b = generate('matrix', N=1_000, n_B=30, z=0.8, seed=2)
    assert not a.tables['R'].equals(b.tables['R'])


def test_save_load_round_trip(tmp_path):
    """Test Case 3: Loading a saved dataset gives the same tables, query and plan."""
    ds = generate('triangle', N=500, n_B=20, z=1.0, seed=3, null_rate=0.05)
    loaded = load_dataset(save_dataset(ds, str(tmp_path)))
    for name, df in ds.tables.items():
        pd.testing.assert_frame_equal(loaded.tables[name], df)
    assert loaded.query == ds.query
    assert loaded.plan == ds.plan
    assert loaded.manifest['output_size'] == ds.manifest['output_size']


# ==========================================================================
# 2. Domains, Density and Skew
# ==========================================================================
@pytest.mark.parametrize("shape, kw", SHAPE_CASES)
def test_no_keys_outside_domain(shape, kw):
    """Test Case 4: Every value lies inside its variable's domain."""
    ds = generate(shape, N=3_000, n_B=40, z=1.2, density=1e-2, seed=5, **kw)
    domains = ds.params['variable_domains']
    for df in ds.tables.values():
        for col in df.columns:
            assert df[col].min() >= 0
            assert df[col].max() <= domains[col] - 1


@pytest.mark.parametrize("shape, kw", [('matrix', {}), ('line', {'k': 3}), ('star', {'k': 2}), ('self_join', {})])
@pytest.mark.parametrize("rho", [1e-1, 1e-2, 1e-3])
def test_density_is_exact_for_hub_side_relations(shape, kw, rho):
    """Test Case 5: In density mode every (hub, side) relation has density N / (|hub| * |side|) = rho."""
    N, n_B = 10_000, 100
    ds = generate(shape, N=N, n_B=n_B, z=1.2, density=rho, seed=6, **kw)
    m = build_manifest(ds, compute_output_size=False)
    side = ds.params['side_domain']
    expected = N / (n_B * side)
    assert expected == pytest.approx(rho, rel=0.01)
    for stats in m['relations'].values():
        assert stats['nnz'] == N
        assert stats['density'] == pytest.approx(expected)


@pytest.mark.parametrize("z", [0.5, 1.2, 2.0])
def test_measured_skew_close_to_requested(z):
    """Test Case 6: The manifest's Zipf fit on the hub column is within 0.1 of z."""
    ds = generate('matrix', N=50_000, n_B=200, z=z, seed=8, n_other=10_000)
    m = build_manifest(ds, compute_output_size=False)
    for rel in ('R', 'S'):
        assert m['relations'][rel]['columns']['B']['zipf_fit'] == pytest.approx(z, abs=0.1)


# ==========================================================================
# 3. Row-Level Knobs
# ==========================================================================
def test_duplicate_rate():
    """Test Case 7: In density mode base rows are distinct, so duplicates = round(rate * N)."""
    ds = generate('matrix', N=4_000, n_B=50, z=0.8, density=1e-2, duplicate_rate=0.1, seed=9)
    for df in ds.tables.values():
        assert len(df) == 4_000
        assert int(df.duplicated().sum()) == 400


def test_null_rate():
    """Test Case 8: Each key column gets exactly round(rate * N) NULLs."""
    ds = generate('triangle', N=2_000, n_B=40, z=1.0, null_rate=0.05, seed=10)
    for df in ds.tables.values():
        for col in df.columns:
            assert int(df[col].isna().sum()) == 100


def test_keys_near_int64_max():
    """Test Case 9: An offset pushes keys right up to INT64_MAX without overflow."""
    n_B = 50
    ds = generate('matrix', N=1_000, n_B=n_B, z=1.0, n_other=n_B, seed=11, key_offset=INT64_MAX - (n_B - 1))
    assert int(ds.tables['R']['B'].max()) <= INT64_MAX
    assert int(ds.tables['R']['B'].min()) >= INT64_MAX - (n_B - 1)


def test_negative_keys():
    """Test Case 10: key_sign = -1 gives keys at and below the offset."""
    ds = generate('matrix', N=1_000, n_B=30, z=0.0, seed=12, key_sign=-1, key_offset=-5)
    assert int(ds.tables['S']['B'].max()) <= -5


def test_keys_multiple_of_power_of_two():
    """Test Case 11: Adversarial: all keys = 0 mod 2^b."""
    ds = generate('matrix', N=1_000, n_B=30, z=0.8, seed=13, key_stride=2 ** 12)
    assert (ds.tables['R']['B'] % (2 ** 12) == 0).all()


def test_key_transform_overflow_rejected():
    """Test Case 12: A transform that would leave int64 raises ValueError."""
    with pytest.raises(ValueError):
        generate('matrix', N=100, n_B=10, seed=14, key_offset=INT64_MAX - 3)


def test_all_equal_keys():
    """Test Case 13: Adversarial: every hub key equal."""
    ds = generate('matrix', N=500, n_B=30, z=1.2, seed=15, key_mode='all_equal')
    assert ds.tables['R']['B'].nunique() == 1 and ds.tables['S']['B'].nunique() == 1
    assert exact_output_size(ds) == 500 * 500


def test_all_distinct_keys():
    """Test Case 14: Adversarial: every hub key distinct inside each relation."""
    ds = generate('matrix', N=500, n_B=30, z=1.2, seed=16, key_mode='all_distinct')
    assert ds.tables['R']['B'].is_unique and ds.tables['S']['B'].is_unique


# ==========================================================================
# 4. Shapes and Exact Output Size
# ==========================================================================
@pytest.mark.parametrize("shape, kw", SHAPE_CASES)
def test_exact_output_size_matches_pandas(shape, kw):
    """Test Case 15: The counting-based output size equals a pandas merge chain (bag semantics)."""
    ds = generate(shape, N=300, n_B=12, z=1.0, seed=17, null_rate=0.02, duplicate_rate=0.05, **kw)
    assert exact_output_size(ds) == _pandas_output_size(ds)


def test_exact_output_size_beyond_int64_products():
    """Test Case 16: A star with one hot key (20000^5 > 2^64 rows) is counted exactly without materialising."""
    ds = generate('star', k=4, N=20_000, n_B=30, z=0.0, seed=18, key_mode='all_equal')
    assert exact_output_size(ds) == 20_000 ** 5


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_line_lengths(k):
    """Test Case 17: Line queries really have k relations chained on shared variables (old line had only 2)."""
    ds = generate('line', k=k, N=200, n_B=10, seed=19)
    assert len(ds.query) == k
    assert len(ds.plan) == k - 1
    for i in range(1, k):
        shared = set(ds.query[i - 1]['attrs'].values()) & set(ds.query[i]['attrs'].values())
        assert len(shared) == 1


def test_self_join_reuses_one_table():
    """Test Case 18: R JOIN R stores R once and renames A to C in the second copy."""
    ds = generate('self_join', N=200, n_B=10, seed=20)
    assert list(ds.tables) == ['R']
    assert [r['table'] for r in ds.query] == ['R', 'R']
    assert ds.lftj_query()[1]['attrs'] == ['C', 'B']


def test_unknown_shape_and_bad_knobs():
    """Test Case 19: Bad parameters raise ValueError."""
    with pytest.raises(ValueError):
        generate('hexagon', N=10, n_B=5)
    with pytest.raises(ValueError):
        generate('matrix', N=10, n_B=5, z=3.5)
    with pytest.raises(ValueError):
        generate('matrix', N=10, n_B=5, null_rate=1.5)


def test_smoke_grid_size():
    """Test Case 20: The smoke grid has 4 shapes x 3 z x 3 n_B x 3 rho x 2 N = 216 configurations."""
    configs = smoke_configs()
    assert len(configs) == 216
    assert {c['shape'] for c in configs} == {'matrix', 'line', 'star', 'triangle'}
