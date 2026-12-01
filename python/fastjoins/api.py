import time
import pandas as pd
from typing import List, Dict, Tuple, Any, Optional

from fastjoins import _fjcore
from fastjoins.encode import encode_binary, encode_multiway
from fastjoins.decode import decode_pairs, decode_bindings

DEFAULT_OUTPUT_BUDGET = 100_000_000
_ALGORITHMS: Optional[Dict[str, Dict]] = None


# ==========================================================================
# 1. Registry Lookups
# ==========================================================================
def list_algorithms() -> Dict[str, Dict]:
    """Returns every registered C++ algorithm: kind, modes and parameter schema."""
    global _ALGORITHMS
    if _ALGORITHMS is None:
        _ALGORITHMS = {a["name"]: a for a in _fjcore.list_algorithms()}
    return _ALGORITHMS


def build_info() -> Dict[str, Any]:
    """Compiler, build type and OpenMP status, recorded with every result."""
    return dict(_fjcore.build_info())


# ==========================================================================
# 2. Single Entry Point: run(...)
# ==========================================================================
def run(
    algo: str,
    relations: List[Any],
    plan: Optional[Dict[str, Any]] = None,
    mode: str = 'materialise',
    params: Optional[Dict[str, float]] = None,
    output_budget: int = DEFAULT_OUTPUT_BUDGET,
    threads: int = 1,
    decode: bool = True,
    lsuffix: str = '_left',
    rsuffix: str = '_right'
) -> Tuple[Any, Dict]:
    """
    Runs one C++ algorithm end to end: encode -> kernel -> decode.
    Every algorithm goes through here, so measurement overhead is identical.

    binary:   relations = [df1, df2]
              plan = {'on': 'B'} or {'left_on': 'B', 'right_on': 'B2'} (str or 2-column list)
    multiway: relations = [{'name': 'R', 'attrs': ['A', 'B'], 'table': R}, ...]
              plan = {'variable_order': ['A', 'B', 'C']} (optional)

    Returns (result, diagnostics):
        count       -> int
        materialise -> DataFrame (or, with decode=False, the raw arrays: binary row ids are
                       positions in df1 / df2, multiway bindings stay int64-encoded)
        factorised  -> DataFrame with a '_multiplicity' column
    """
    plan = plan or {}
    params = dict(params or {})
    algorithms = list_algorithms()
    if algo not in algorithms:
        raise ValueError(f"unknown algorithm '{algo}' (registered: {sorted(algorithms)})")
    kind = algorithms[algo]["kind"]

    # --- Encode Phase ---
    t_encode_start = time.perf_counter()
    if kind == "binary":
        if len(relations) != 2:
            raise ValueError(f"binary join '{algo}' needs exactly 2 relations")
        left_on = plan.get('left_on', plan.get('on'))
        right_on = plan.get('right_on', plan.get('on'))
        if left_on is None or right_on is None:
            raise ValueError("binary plan needs 'on' or both 'left_on' and 'right_on'")
        specs, mapping = encode_binary(relations[0], relations[1], left_on, right_on)
        n_keys = len(mapping["left_keys"])
        left_keys = right_keys = [f"k{i}" for i in range(n_keys)]
        variable_order: List[str] = []
    else:
        specs, mapping = encode_multiway(relations)
        left_keys = right_keys = []
        variable_order = list(plan.get('variable_order', []))
    encode_time = time.perf_counter() - t_encode_start

    # --- Kernel Phase (GIL released inside C++) ---
    t_kernel_start = time.perf_counter()
    raw, diagnostics = _fjcore.run(
        algo, specs,
        left_keys=left_keys, right_keys=right_keys,
        variable_order=variable_order,
        mode=mode, output_budget=output_budget, threads=threads,
        params={k: float(v) for k, v in params.items()},
    )
    call_time = time.perf_counter() - t_kernel_start

    # --- Decode Phase ---
    t_decode_start = time.perf_counter()
    if raw["mode"] == "count":
        result: Any = int(raw["count"])
    elif not decode:
        # --- raw arrays; binary row ids mapped back to positions in df1 / df2 ---
        result = raw
        if kind == "binary":
            columns = raw["columns"]
            columns["left_row"] = mapping["left_positions"][columns["left_row"]]
            columns["right_row"] = mapping["right_positions"][columns["right_row"]]
    elif kind == "binary":
        result = decode_pairs(
            relations[0], relations[1],
            raw["columns"]["left_row"], raw["columns"]["right_row"],
            mapping, lsuffix=lsuffix, rsuffix=rsuffix
        )
    else:
        result = decode_bindings(raw["columns"], raw["column_order"], mapping["dictionaries"], raw["multiplicity"])
    decode_time = time.perf_counter() - t_decode_start

    diagnostics = dict(diagnostics)
    diagnostics['encode_time_sec'] = encode_time
    diagnostics['call_time_sec'] = call_time
    diagnostics['decode_time_sec'] = decode_time
    diagnostics['total_time_sec'] = encode_time + call_time + decode_time
    diagnostics['null_rows_dropped'] = mapping["null_rows_dropped"]
    diagnostics['output_count'] = int(raw["count"])
    if kind == "multiway":
        diagnostics.setdefault('variable_order', raw["column_order"])
    return result, diagnostics


# ==========================================================================
# 3. Drop-In Signature for the Existing Python Harness
# ==========================================================================
def join(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    key: str,
    algo: str,
    lsuffix: str = '_left',
    rsuffix: str = '_right',
    **kwargs
) -> Tuple[Any, Dict]:
    """
    Same shape as the Python baselines (df1, df2, key, ...) -> (result, diagnostics),
    so a C++ algorithm can sit in JOIN_ALGORITHMS next to the Python ones.
    Tunables are read from kwargs, as in the Python versions.
    """
    mode = kwargs.pop('mode', 'materialise')
    threads = kwargs.pop('threads', 1)
    output_budget = kwargs.pop('output_budget', DEFAULT_OUTPUT_BUDGET)
    plan = {'left_on': kwargs.pop('left_on', key), 'right_on': kwargs.pop('right_on', key)}
    return run(algo, [df1, df2], plan, mode=mode, params=kwargs, output_budget=output_budget,
               threads=threads, lsuffix=lsuffix, rsuffix=rsuffix)
