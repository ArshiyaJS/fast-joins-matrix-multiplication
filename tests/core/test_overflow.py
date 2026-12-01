# tests/core/test_overflow.py
import pytest

from fastjoins import _fjcore

UINT64_MAX = 2 ** 64 - 1


# ==========================================================================
# Overflow-Checked uint64 Count Arithmetic
# ==========================================================================
@pytest.mark.parametrize("a, b", [(0, 0), (1, UINT64_MAX - 1), (2 ** 32, 2 ** 31), (UINT64_MAX, 0)])
def test_checked_add_in_range(a, b):
    """Test Case 1: Sums that fit in uint64 are exact."""
    assert _fjcore._checked_add(a, b) == a + b


def test_checked_add_overflow_raises():
    """Test Case 2: UINT64_MAX + 1 raises OverflowError instead of wrapping to 0."""
    with pytest.raises(OverflowError):
        _fjcore._checked_add(UINT64_MAX, 1)


@pytest.mark.parametrize("a, b", [(0, UINT64_MAX), (70_000, 70_000), (2 ** 32, 2 ** 31), (2 ** 32 - 1, 2 ** 32 + 1)])
def test_checked_mul_in_range(a, b):
    """Test Case 3: Products past 2^31 and 2^32 (a 70k x 70k hot key) are exact."""
    assert _fjcore._checked_mul(a, b) == a * b


@pytest.mark.parametrize("a, b", [(2 ** 32, 2 ** 32), (UINT64_MAX, 2), (3, 2 ** 63)])
def test_checked_mul_overflow_raises(a, b):
    """Test Case 4: Products past 2^64 raise OverflowError."""
    with pytest.raises(OverflowError):
        _fjcore._checked_mul(a, b)
