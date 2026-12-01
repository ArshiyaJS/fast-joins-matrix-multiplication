import numpy as np
import pandas as pd
import tracemalloc
import time
from typing import List, Dict, Any, Tuple, Set


def determine_connected_variable_order(query: List[Dict[str, Any]]) -> List[str]:
    """
    Builds a connected variable order starting from the smallest initial domain variable 
    and greedily adding connected variables to prevent Cartesian products.
    """
    all_vars = set()
    var_domains: Dict[str, Set[Any]] = {}
    rel_map = []  # list of (rel_name, set_of_attrs)
    
    for rel in query:
        attrs = rel['attrs']
        rel_map.append((rel['name'], set(attrs)))
        for attr in attrs:
            all_vars.add(attr)
            if attr not in var_domains:
                var_domains[attr] = set()
            var_domains[attr].update(rel['table'][attr].unique())

    # Pick the first variable with the smallest initial domain
    first_var = min(all_vars, key=lambda v: len(var_domains[v]))
    
    bound_vars = {first_var}
    ordered_vars = [first_var]
    
    # Greedily add connected variables
    while len(bound_vars) < len(all_vars):
        candidates = []
        for v in all_vars - bound_vars:
            isConnected = any(v in rel_attrs and not rel_attrs.isdisjoint(bound_vars) for _, rel_attrs in rel_map)
            if isConnected:
                candidates.append(v)
                
        if not candidates:
            remaining = all_vars - bound_vars
            next_var = min(remaining, key=lambda v: len(var_domains[v]))
        else:
            next_var = min(candidates, key=lambda v: len(var_domains[v]))
            
        bound_vars.add(next_var)
        ordered_vars.append(next_var)
        
    return ordered_vars


class ProductionZeroCopyLFTJEngine:
    def __init__(self, query: List[Dict[str, Any]], variable_order: List[str] = None):
        """
        True Zero-Copy WCOJ Leapfrog Engine supporting Dynamic Variable Selection 
        via Active Row Index Tracking and Factorized Outputs.
        """
        self.query = query
        self.variable_order = variable_order if variable_order else determine_connected_variable_order(query)
        self.indexed_relations = {}
        
        # Store flat C-contiguous NumPy arrays for all relation columns
        for rel in query:
            name = rel['name']
            df = rel['table']
            attrs = rel['attrs']
            
            self.indexed_relations[name] = {
                'attrs': attrs,
                'data': {col: df[col].to_numpy() for col in attrs},
                'size': len(df)
            }

    def _get_next_variable_dynamically(self, bound_vars: Set[str], current_bounds: Dict[str, np.ndarray]) -> str:
        """
        Preserves original functionality: Dynamic Variable Selection heuristic.
        Picks the next unbound variable with the smallest dynamic candidate set based on active row indices.
        """
        remaining_vars = [v for v in self.variable_order if v not in bound_vars]
        if not remaining_vars:
            return None

        def estimate_dynamic_cardinality(var: str) -> int:
            min_count = float('inf')
            for rel_name, rel_info in self.indexed_relations.items():
                if var in rel_info['attrs']:
                    row_indices = current_bounds[rel_name]
                    if len(row_indices) == 0:
                        return 0
                    active_vals = rel_info['data'][var][row_indices]
                    count = len(np.unique(active_vals))
                    if count < min_count:
                        min_count = count
            return min_count if min_count != float('inf') else 0

        return min(remaining_vars, key=estimate_dynamic_cardinality)

    def execute(self, unroll_results: bool = False) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Executes LFTJ using dynamic index-array pointer leaps and returns (df_out, diagnostics).
        If unroll_results is False, returns compressed factorized representation to prevent OOM.
        """
        tracemalloc.start()
        t0 = time.perf_counter()
        
        results = []
        bound_vars = set()

        # Initial bounds represent the full array of row indices for each table
        initial_bounds = {name: np.arange(rel['size']) for name, rel in self.indexed_relations.items()}

        def leapfrog_search(current_assignment: Dict[str, Any], current_bounds: Dict[str, np.ndarray]):
            # Base Case: All variables bound
            if len(current_assignment) == len(self.variable_order):
                mult = 1
                for rel_name, row_indices in current_bounds.items():
                    mult *= len(row_indices)
                    if mult == 0:
                        break
                
                if mult > 0:
                    row = current_assignment.copy()
                    row['_multiplicity'] = mult
                    results.append(row)
                return

            # Dynamically select next variable based on active candidate bounds
            current_var = self._get_next_variable_dynamically(bound_vars, current_bounds)
            bound_vars.add(current_var)

            active_rels = [
                name for name, rel in self.indexed_relations.items() 
                if current_var in rel['attrs']
            ]

            streams = []
            for name in active_rels:
                row_indices = current_bounds[name]
                if len(row_indices) == 0:
                    continue
                
                arr = self.indexed_relations[name]['data'][current_var][row_indices]
                sort_order = np.argsort(arr)
                sorted_arr = arr[sort_order]
                sorted_row_indices = row_indices[sort_order]
                
                streams.append({
                    'arr': sorted_arr,
                    'row_indices': sorted_row_indices,
                    'low': 0,
                    'high': len(sorted_arr),
                    'name': name
                })

            if not streams:
                bound_vars.remove(current_var)
                return

            iters = [s['low'] for s in streams]
            ends = [s['high'] for s in streams]
            stream_count = len(streams)

            while True:
                if any(iters[i] >= ends[i] for i in range(stream_count)):
                    break

                max_val = streams[0]['arr'][iters[0]]
                p = 0
                restart = False

                while p < stream_count:
                    arr = streams[p]['arr']
                    curr_idx = iters[p]
                    end_idx = ends[p]

                    local_idx = np.searchsorted(arr[curr_idx:end_idx], max_val, side='left')
                    abs_idx = curr_idx + local_idx
                    iters[p] = abs_idx

                    if abs_idx >= end_idx:
                        restart = True
                        break

                    if arr[abs_idx] > max_val:
                        max_val = arr[abs_idx]
                        p = 0
                        continue

                    p += 1

                if restart or any(iters[i] >= ends[i] for i in range(stream_count)):
                    break

                val = max_val
                current_assignment[current_var] = val

                next_bounds = current_bounds.copy()
                for i, s in enumerate(streams):
                    rel_name = s['name']
                    arr = s['arr']
                    row_indices = s['row_indices']
                    l = iters[i]
                    r = ends[i]

                    new_low = l + np.searchsorted(arr[l:r], val, side='left')
                    new_high = l + np.searchsorted(arr[l:r], val, side='right')
                    next_bounds[rel_name] = row_indices[new_low:new_high]

                leapfrog_search(current_assignment, next_bounds)

                for i in range(stream_count):
                    rel_name = streams[i]['name']
                    arr = streams[i]['arr']
                    l = iters[i]
                    r = ends[i]
                    iters[i] = l + np.searchsorted(arr[l:r], val, side='right')

                del current_assignment[current_var]

            bound_vars.remove(current_var)

        leapfrog_search({}, initial_bounds)

        t1 = time.perf_counter()
        _, peak_memory = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        if unroll_results:
            unrolled_results = []
            for r in results:
                mult = r.pop('_multiplicity')
                for _ in range(mult):
                    unrolled_results.append(r.copy())
            df_out = pd.DataFrame(unrolled_results)
        else:
            df_out = pd.DataFrame(results)

        diagnostics = {
            "info": "Zero-Copy WCOJ Leapfrog Engine with Dynamic Ordering Executed Successfully",
            "variable_order": self.variable_order,
            "output_rows": len(df_out) if not unroll_results else sum(r.get('_multiplicity', 1) for r in results),
            "execution_time_sec": t1 - t0,
            "peak_memory_bytes": peak_memory
        }
        
        return df_out, diagnostics