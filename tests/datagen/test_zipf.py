# tests/datagen/test_zipf.py
import pytest
import numpy as np

from fastjoins.datagen.zipf import (
    bounded_zipf_probabilities, sample_bounded_zipf, capped_zipf_degrees, fit_bounded_zipf
)


# ==========================================================================
# 1. Bounded Zipf Distribution
# ==========================================================================
@pytest.mark.parametrize("n, z", [(1, 0.0), (30, 0.0), (100, 0.8), (400, 3.0)])
def test_probabilities_sum_to_one_and_decrease(n, z):
    """Test Case 1: A valid distribution over exactly n keys, most frequent key first."""
    p = bounded_zipf_probabilities(n, z)
    assert len(p) == n
    assert p.sum() == pytest.approx(1.0)
    assert np.all(np.diff(p) <= 1e-15)


def test_z_zero_is_uniform():
    """Test Case 2: z = 0 gives the uniform distribution."""
    assert np.allclose(bounded_zipf_probabilities(50, 0.0), 1 / 50)


@pytest.mark.parametrize("z", [0.0, 0.8, 1.2, 3.0])
def test_samples_stay_in_domain(z):
    """Test Case 3: Every sample is a key in 0..n-1."""
    rng = np.random.default_rng(0)
    keys = sample_bounded_zipf(rng, 37, z, 20_000)
    assert keys.min() >= 0 and keys.max() <= 36


def test_no_second_hot_key_at_the_end():
    """Test Case 4: The old clipping put extra mass on key n-1; bounded Zipf does not."""
    rng = np.random.default_rng(1)
    n, z, size = 100, 1.2, 200_000
    counts = np.bincount(sample_bounded_zipf(rng, n, z, size), minlength=n)
    expected_last = bounded_zipf_probabilities(n, z)[-1] * size
    assert counts[-1] < 3 * expected_last + 20
    assert counts[-1] < counts[n // 2]


# ==========================================================================
# 2. Capped Degrees (density knob)
# ==========================================================================
@pytest.mark.parametrize("total, cap", [(1_000, 1_000), (1_750, 60), (2_900, 100), (3_000, 100)])
def test_capped_degrees_sum_and_cap(total, cap):
    """Test Case 5: Degrees sum to the row count and no key exceeds the cap."""
    rng = np.random.default_rng(2)
    degrees, _ = capped_zipf_degrees(rng, 30, 1.2, total, cap)
    assert degrees.sum() == total
    assert degrees.max() <= cap


def test_capped_degrees_reject_density_above_one():
    """Test Case 6: More rows than cells in the matrix is impossible."""
    rng = np.random.default_rng(3)
    with pytest.raises(ValueError):
        capped_zipf_degrees(rng, 10, 1.0, 101, 10)


# ==========================================================================
# 3. Measured Skew (MLE fit)
# ==========================================================================
@pytest.mark.parametrize("z", [0.0, 0.5, 0.8, 1.2, 2.0, 3.0])
def test_fit_recovers_z(z):
    """Test Case 7: The maximum-likelihood fit is within 0.05 of the requested z."""
    rng = np.random.default_rng(4)
    n = 200
    keys = sample_bounded_zipf(rng, n, z, 100_000)
    counts = np.bincount(keys, minlength=n)
    assert fit_bounded_zipf(counts, n) == pytest.approx(z, abs=0.05)
