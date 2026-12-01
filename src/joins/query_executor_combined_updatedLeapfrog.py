import pandas as pd
import numpy as np
from typing import List, Dict, Callable, Tuple, Any
import time

# 1. --- Import all physical pairwise operators ---
from src.baselines.hash_joins_collision_domainSkewPartition import (
    simple_hash_join, grace_hash_join, hybrid_hash_join, radix_hash_join
)
from src.baselines.sort_merge_join import sort_merge_join

# --- Import the Leapfrog Triejoin Engines ---
from src.baselines.leapfrog_generalised import RobustGeneralLFTJEngine
from src.baselines.leapfrog_corrected import (
    ProductionZeroCopyLFTJEngine, 
    determine_connected_variable_order
)


# 2. --- Create a "Registry" of Algorithms ---
JOIN_ALGORITHMS: Dict[str, Callable] = {
    "simple_hash": simple_hash_join,
    "grace_hash": grace_hash_join,
    "hybrid_hash": hybrid_hash_join,
    "radix_hash": radix_hash_join,
    "sort_merge": sort_merge_join,
    "pandas": pd.merge,      
    "leapfrog": None,        
    "leapfrog_new": None,    
}


# 3. --- The Main Executor Function ---
def execute_query_plan(
    tables: Dict[str, pd.DataFrame], 
    plan: List[Dict], 
    join_algorithm: str = "simple_hash",
    unroll_results: bool = False
) -> pd.DataFrame:
    """
    Executes a query plan for multi-table joins. Supports both traditional 
    pairwise physical operators and multi-way Leapfrog Triejoins (LFTJ).
    """
    if join_algorithm not in JOIN_ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {join_algorithm}. Available: {list(JOIN_ALGORITHMS.keys())}")

    # --- Special Handling for Legacy Multi-Way Leapfrog Triejoin ---
    if join_algorithm == "leapfrog":
        print(f"\n>>> Executing multi-way join using Legacy LFTJ Engine...")
        start_time = time.time()
        
        query_def = [
            {
                'name': name, 
                'table': df, 
                'attrs': list(df.columns)
            }
            for name, df in tables.items()
        ]
        
        engine = RobustGeneralLFTJEngine(query_def)
        result_df, diagnostics = engine.execute()
        
        end_time = time.time()
        
        print(f"    Execution time: {end_time - start_time:.4f} seconds")
        print(f"    Result size: {len(result_df)} rows")
        print(f"    Optimal Variable Order: {diagnostics.get('variable_order')}")
        
        return result_df

    # --- Special Handling for Production Zero-Copy Multi-Way Leapfrog Triejoin ---
    if join_algorithm == "leapfrog_new":
        print(f"\n>>> Executing multi-way join using Production Zero-Copy LFTJ Engine...")
        
        query_def = [
            {
                'name': name, 
                'table': df, 
                'attrs': list(df.columns)
            }
            for name, df in tables.items()
        ]
        
        # Measure encoding phase
        t_encode_start = time.time()
        variable_order = determine_connected_variable_order(query_def)
        engine = ProductionZeroCopyLFTJEngine(query_def, variable_order=variable_order)
        t_encode_end = time.time()
        
        # Measure core kernel execution phase (passing unroll option)
        result_df, diagnostics = engine.execute(unroll_results=unroll_results)
        
        t_encode = t_encode_end - t_encode_start
        t_kernel = diagnostics.get("execution_time_sec", 0.0)
        t_total = t_encode + t_kernel
        
        print(f"    ----------------- LFTJ_NEW Performance Breakdown -----------------")
        print(f"    T_encode (schema alignment & indexing)  : {t_encode:.4f} sec")
        print(f"    T_kernel (pure zero-copy leapfrog search): {t_kernel:.4f} sec")
        print(f"    T_total                                 : {t_total:.4f} sec")
        print(f"    Peak Memory                             : {diagnostics.get('peak_memory_bytes', 0) / (1024**2):.2f} MB")
        print(f"    Result Size                             : {diagnostics.get('output_rows', len(result_df))} rows")
        print(f"    Variable Order                          : {variable_order}")
        print(f"    ------------------------------------------------------------------")
        
        return result_df

    # --- Standard Pairwise Join Execution Flow ---
    join_func = JOIN_ALGORITHMS.get(join_algorithm)
    result_df = tables[plan[0]['left']].copy()
    
    for step in plan:
        right_table_name = step['right']
        join_key = step['on']
        
        print(f"\n>>> Joining with '{right_table_name}' on key '{join_key}' using '{join_algorithm}'...")
        
        right_df = tables[right_table_name]
        start_time = time.time()
        
        if join_func == pd.merge:
            result_df = join_func(result_df, right_df, on=join_key, how='inner', suffixes=('_left', '_right'))
            diagnostics = {"info": "Using pandas internal implementation."}
        else:
            result_df, diagnostics = join_func(result_df, right_df, key=join_key, lsuffix='_left', rsuffix='_right')
            
        end_time = time.time()
        
        print(f"    Execution time: {end_time - start_time:.4f} seconds")
        print(f"    Result size: {len(result_df)} rows")

    return result_df