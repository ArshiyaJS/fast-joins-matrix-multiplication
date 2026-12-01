import pandas as pd
import numpy as np
from typing import List, Dict, Callable, Tuple, Any
import time

# 1. --- Import all physical pairwise operators ---
from src.baselines.hash_joins_collision_domainSkewPartition import (
    simple_hash_join, grace_hash_join, hybrid_hash_join, radix_hash_join
)
from src.baselines.sort_merge_join import sort_merge_join

# --- Import the legacy generalised Leapfrog engine (kept for comparison) ---
from src.baselines.leapfrog_generalised import RobustGeneralLFTJEngine

# --- Import the latest production Leapfrog Triejoin engine ---
from src.baselines.leapfrog_improved import (
    ZeroCopyLFTJEngine,
    determine_connected_variable_order,
)


# 2. --- Create a "Registry" of Algorithms ---
JOIN_ALGORITHMS: Dict[str, Callable] = {
    "simple_hash": simple_hash_join,
    "grace_hash": grace_hash_join,
    "hybrid_hash": hybrid_hash_join,
    "radix_hash": radix_hash_join,
    "sort_merge": sort_merge_join,
    "pandas": pd.merge,
    "leapfrog": None,          # legacy generalised engine
    "leapfrog_improved": None, # latest zero-copy engine
}


# 3. --- The Main Executor Function ---
def execute_query_plan(
    tables: Dict[str, pd.DataFrame],
    plan: List[Dict],
    join_algorithm: str = "simple_hash",
    unroll_results: bool = False,
) -> pd.DataFrame:
    """
    Executes a query plan for multi-table joins. Supports both traditional
    pairwise physical operators and multi-way Leapfrog Triejoins (LFTJ).

    Parameters
    ----------
    tables : dict of {name: DataFrame}
        Input relations.
    plan : list of dicts
        Pairwise join plan for the traditional operators. Ignored for the
        multi-way LFTJ engines.
    join_algorithm : str
        One of JOIN_ALGORITHMS keys.
    unroll_results : bool
        Only meaningful for leapfrog_improved. If True, expand factorized
        multiplicities into physical rows (OOM risk on large outputs).
    """
    if join_algorithm not in JOIN_ALGORITHMS:
        raise ValueError(
            f"Unknown algorithm: {join_algorithm}. "
            f"Available: {list(JOIN_ALGORITHMS.keys())}"
        )

    # --- Special Handling for Legacy Multi-Way Leapfrog Triejoin ---
    if join_algorithm == "leapfrog":
        print(f"\n>>> Executing multi-way join using Legacy LFTJ Engine...")
        start_time = time.time()

        query_def = [
            {"name": name, "table": df, "attrs": list(df.columns)}
            for name, df in tables.items()
        ]

        engine = RobustGeneralLFTJEngine(query_def)
        result_df, diagnostics = engine.execute()

        end_time = time.time()

        print(f"    Execution time: {end_time - start_time:.4f} seconds")
        print(f"    Result size: {len(result_df)} rows")
        print(f"    Variable Order: {diagnostics.get('variable_order')}")

        return result_df

    # --- Special Handling for Latest Zero-Copy Multi-Way Leapfrog Triejoin ---
    if join_algorithm == "leapfrog_improved":
        print(f"\n>>> Executing multi-way join using Zero-Copy LFTJ Engine...")

        query_def = [
            {"name": name, "table": df, "attrs": list(df.columns)}
            for name, df in tables.items()
        ]

        # Measure the planning + physical prep (sorting) phase.
        t_encode_start = time.perf_counter()
        variable_order = determine_connected_variable_order(query_def)
        engine = ZeroCopyLFTJEngine(query_def, variable_order=variable_order)
        t_encode_end = time.perf_counter()
        t_encode = t_encode_end - t_encode_start

        # Measure the core kernel execution phase.
        t_kernel_start = time.perf_counter()
        result_df, diagnostics = engine.execute(unroll_results=unroll_results)
        t_kernel_end = time.perf_counter()
        t_kernel = t_kernel_end - t_kernel_start

        t_total = t_encode + t_kernel

        # New diagnostics keys: plan_time_sec, sort_time_sec, join_time_sec,
        # total_time_sec, num_leapfrog_steps, num_hash_terminal_calls,
        # num_factorized_results, total_tuples, peak_rss_bytes,
        # python_peak_bytes.
        print(f"    ---------------- LFTJ_IMPROVED Performance Breakdown ----------------")
        print(f"    T_encode  (plan + lexsort)              : {t_encode:.4f} sec")
        print(f"      └─ plan (variable order)              : "
              f"{diagnostics.get('plan_time_sec', 0.0):.4f} sec")
        print(f"      └─ sort (np.lexsort + array extract)  : "
              f"{diagnostics.get('sort_time_sec', 0.0):.4f} sec")
        print(f"    T_kernel  (pure zero-copy leapfrog)     : {t_kernel:.4f} sec")
        print(f"    T_total                                 : {t_total:.4f} sec")
        print(f"    Leapfrog steps (searchsorted calls)     : "
              f"{diagnostics.get('num_leapfrog_steps', 0)}")
        print(f"    Hash terminal calls                     : "
              f"{diagnostics.get('num_hash_terminal_calls', 0)}")
        print(f"    Factorized results                      : "
              f"{diagnostics.get('num_factorized_results', 0)}")
        print(f"    Total tuples (bag)                      : "
              f"{diagnostics.get('total_tuples', 0)}")
        print(f"    Peak RSS                                : "
              f"{diagnostics.get('peak_rss_bytes', 0) / (1024**2):.2f} MB")
        print(f"    Python peak (tracemalloc)               : "
              f"{diagnostics.get('python_peak_bytes', 0) / (1024**2):.2f} MB")
        print(f"    Variable Order                          : {variable_order}")
        print(f"    ---------------------------------------------------------------------")

        return result_df

    # --- Standard Pairwise Join Execution Flow ---
    join_func = JOIN_ALGORITHMS.get(join_algorithm)
    result_df = tables[plan[0]["left"]].copy()

    for step in plan:
        right_table_name = step["right"]
        join_key = step["on"]

        print(
            f"\n>>> Joining with '{right_table_name}' on key '{join_key}' "
            f"using '{join_algorithm}'..."
        )

        right_df = tables[right_table_name]
        start_time = time.time()

        if join_func == pd.merge:
            result_df = join_func(
                result_df, right_df, on=join_key,
                how="inner", suffixes=("_left", "_right"),
            )
            diagnostics = {"info": "Using pandas internal implementation."}
        else:
            result_df, diagnostics = join_func(
                result_df, right_df, key=join_key,
                lsuffix="_left", rsuffix="_right",
            )

        end_time = time.time()

        print(f"    Execution time: {end_time - start_time:.4f} seconds")
        print(f"    Result size: {len(result_df)} rows")

    return result_df