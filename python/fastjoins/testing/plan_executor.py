import time
import pandas as pd
from typing import List, Dict, Tuple, Any

from fastjoins.datagen import Dataset
from fastjoins.testing.canonical import Bag, bag_from_rows


# ==========================================================================
# Pairwise Plan Executor (binary algorithms on multi-relation queries)
# ==========================================================================
# Walks the plan [{'left', 'right', 'on'}, ...]; step i's result is named
# 'step_i' and feeds the next step. Only the variable columns flow through,
# so a triangle's last step joins on the composite key (C, A).
# Intermediate steps are always materialised; the LAST step runs in `mode`.

def execute_plan(
    algo: str,
    dataset: Dataset,
    mode: str = 'materialise',
    params: Dict[str, Any] = None,
    output_budget: int = 100_000_000,
    threads: int = 1
) -> Tuple[Any, Dict[str, Any]]:
    """
    Runs one C++ binary algorithm over the dataset's pairwise plan.
    Returns (count or DataFrame of variable columns, diagnostics with per-step times).
    """
    from fastjoins import run
    frames: Dict[str, pd.DataFrame] = {rel['name']: dataset.relation(rel['name']) for rel in dataset.query}
    steps = dataset.plan
    diagnostics: Dict[str, Any] = {'steps': [], 'kernel_time_sec': 0.0, 'total_time_sec': 0.0,
                                   'intermediate_rows': []}

    t_start = time.perf_counter()
    result: Any = None
    for i, step in enumerate(steps):
        left, right = frames[step['left']], frames[step['right']]
        on = list(step['on'])
        last = i == len(steps) - 1
        step_mode = mode if last else 'materialise'

        out, diag = run(algo, [left, right], {'on': on}, mode=step_mode, params=params,
                        output_budget=output_budget, threads=threads)
        diagnostics['steps'].append(diag)
        diagnostics['kernel_time_sec'] += diag.get('kernel_time_sec', 0.0)
        if last:
            result = out
        else:
            frames[f'step_{i}'] = out
            diagnostics['intermediate_rows'].append(len(out))

    diagnostics['total_time_sec'] = time.perf_counter() - t_start
    diagnostics['output_count'] = int(result) if mode == 'count' else len(result)
    return result, diagnostics


def plan_result_bag(result: pd.DataFrame, variables: List[str]) -> Bag:
    """Bag of bindings from a materialised plan result (same form as the multiway oracle)."""
    return bag_from_rows(result[sorted(variables)].itertuples(index=False, name=None))
