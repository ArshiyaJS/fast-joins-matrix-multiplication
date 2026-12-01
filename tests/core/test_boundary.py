# tests/core/test_boundary.py
import gc
import pytest
import numpy as np

from fastjoins import _fjcore, list_algorithms, build_info


def _rel(name, **columns):
    return {"name": name, "columns": columns}


def _i64(values):
    return np.ascontiguousarray(np.asarray(values, dtype=np.int64))


# ==========================================================================
# 1. Registry and Build Info
# ==========================================================================
def test_registry_lists_debug_algorithms():
    """Test Case 1: The registry exposes name, kind, modes and parameter schema."""
    algos = list_algorithms()
    assert algos["_debug_nested_loop"]["kind"] == "binary"
    assert algos["_debug_nested_loop"]["modes"] == ["count", "materialise"]
    assert algos["_debug_nested_loop_multiway"]["kind"] == "multiway"
    assert "factorised" in algos["_debug_nested_loop_multiway"]["modes"]


def test_build_info_records_compiler_and_openmp():
    """Test Case 2: build_info has everything a result file must record."""
    info = build_info()
    for field in ("compiler", "build_type", "native_arch", "openmp", "logical_cores"):
        assert field in info
    assert info["cplusplus"] >= 202002


# ==========================================================================
# 2. Strict Input Checks (no silent casts or copies)
# ==========================================================================
@pytest.mark.parametrize("bad_column, reason", [
    (np.array([1, 2, 3], dtype=np.int32), "int32"),
    (np.array([1.0, 2.0, 3.0]), "float64"),
    (np.arange(6, dtype=np.int64)[::2], "non-contiguous slice"),
    (np.arange(6, dtype=np.int64).reshape(2, 3), "2-D"),
    ([1, 2, 3], "python list"),
])
def test_rejects_bad_columns(bad_column, reason):
    """Test Case 3: Non-int64, non-contiguous, 2-D or non-array columns raise ValueError."""
    left = _rel("left", k0=bad_column)
    right = _rel("right", k0=_i64([1, 2, 3]))
    with pytest.raises(ValueError):
        _fjcore.run("_debug_nested_loop", [left, right], left_keys=["k0"], right_keys=["k0"])


def test_rejects_mismatched_column_lengths():
    """Test Case 4: Columns of one relation must have equal length."""
    left = _rel("left", k0=_i64([1, 2, 3]), k1=_i64([1, 2]))
    right = _rel("right", k0=_i64([1]), k1=_i64([1]))
    with pytest.raises(ValueError, match="different lengths"):
        _fjcore.run("_debug_nested_loop", [left, right], left_keys=["k0"], right_keys=["k0"])


def test_rejects_missing_key_column():
    """Test Case 5: A key column that does not exist raises ValueError."""
    left = _rel("left", k0=_i64([1]))
    right = _rel("right", k0=_i64([1]))
    with pytest.raises(ValueError, match="no column"):
        _fjcore.run("_debug_nested_loop", [left, right], left_keys=["missing"], right_keys=["k0"])


@pytest.mark.parametrize("kwargs, message", [
    ({"algorithm": "no_such_join"}, "unknown algorithm"),
    ({"params": {"num_partition": 4.0}}, "no parameter"),
    ({"mode": "factorised"}, "does not support"),
    ({"mode": "nonsense"}, "unknown output mode"),
    ({"threads": 0}, "threads"),
])
def test_rejects_bad_arguments(kwargs, message):
    """Test Case 6: Unknown algorithm / parameter / mode and bad thread counts raise ValueError."""
    call = {"algorithm": "_debug_nested_loop", "mode": "count"}
    call.update(kwargs)
    left = _rel("left", k0=_i64([1]))
    right = _rel("right", k0=_i64([1]))
    with pytest.raises(ValueError, match=message):
        _fjcore.run(relations=[left, right], left_keys=["k0"], right_keys=["k0"], **call)


# ==========================================================================
# 3. Zero-Copy In and Out
# ==========================================================================
def test_inputs_are_not_modified():
    """Test Case 7: C++ reads the input buffers but never writes to them."""
    left_keys = _i64([3, 1, 2, 1])
    right_keys = _i64([1, 3])
    before = (left_keys.copy(), right_keys.copy())
    _fjcore.run("_debug_nested_loop", [_rel("l", k0=left_keys), _rel("r", k0=right_keys)],
                left_keys=["k0"], right_keys=["k0"], mode="materialise")
    assert np.array_equal(left_keys, before[0])
    assert np.array_equal(right_keys, before[1])


def test_outputs_own_their_memory():
    """Test Case 8: Result arrays are backed by a C++ vector through a capsule and outlive the call."""
    result, _ = _fjcore.run("_debug_nested_loop", [_rel("l", k0=_i64([1, 1])), _rel("r", k0=_i64([1, 1, 1]))],
                            left_keys=["k0"], right_keys=["k0"], mode="materialise")
    left_rows = result["columns"]["left_row"]
    del result
    gc.collect()
    assert left_rows.dtype == np.int64
    assert left_rows.flags["C_CONTIGUOUS"]
    assert not left_rows.flags["OWNDATA"]
    assert left_rows.base is not None
    assert sorted(left_rows.tolist()) == [0, 0, 0, 1, 1, 1]


def test_empty_output_arrays():
    """Test Case 9: An empty materialised result still returns int64 arrays of length 0."""
    result, _ = _fjcore.run("_debug_nested_loop", [_rel("l", k0=_i64([1])), _rel("r", k0=_i64([2]))],
                            left_keys=["k0"], right_keys=["k0"], mode="materialise")
    assert result["count"] == 0
    assert result["columns"]["left_row"].dtype == np.int64
    assert len(result["columns"]["right_row"]) == 0


# ==========================================================================
# 4. Diagnostics
# ==========================================================================
def test_diagnostics_have_phases_counters_and_memory():
    """Test Case 10: Diagnostics hold phase times, counters, threads and peak RSS."""
    _, diag = _fjcore.run("_debug_nested_loop", [_rel("l", k0=_i64([1, 2])), _rel("r", k0=_i64([2, 3]))],
                          left_keys=["k0"], right_keys=["k0"], mode="count", threads=1)
    assert diag["kernel_time_sec"] >= 0.0
    assert diag["probe_time_sec"] >= 0.0
    assert diag["comparisons"] == 4
    assert diag["threads"] == 1
    assert diag["peak_rss_bytes"] > 0
    assert diag["algorithm"] == "_debug_nested_loop"
    assert diag["mode"] == "count"
