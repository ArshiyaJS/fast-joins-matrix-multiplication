import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any, Optional, Callable

from fastjoins.testing.canonical import canonical_pairs, Bag, bag_from_rows, binding_key
from fastjoins.testing.oracle import query_variables

# ==========================================================================
# Algorithms Under Test
# ==========================================================================
# One adapter per algorithm turns its native output into a canonical form:
#   binary   -> {'count': int, 'pairs': sorted (left_row, right_row) array or None}
#   multiway -> {'count': int, 'bag': Bag of bindings (sorted variable order)}
# The same tests then run on every algorithm: the current Python baselines
# (gate G2: proves the tests are right) and every registered C++ algorithm.


class BinaryAlgorithm:
    kind = 'binary'

    def __init__(self, name: str, family: str, modes: List[str], max_work: Optional[int] = None,
                 composite_keys: bool = True, key_names_may_differ: bool = True, encoder_contract: bool = True,
                 params: Optional[Dict[str, Any]] = None):
        self.name = name
        self.family = family                    # 'python' or 'cpp'
        self.modes = modes
        self.max_work = max_work                # skip cases with len(df1) * len(df2) above this
        self.composite_keys = composite_keys
        self.key_names_may_differ = key_names_may_differ
        self.encoder_contract = encoder_contract  # goes through fastjoins encode (type checks, NULL filter)
        self.params = params or {}

    def supports(self, df1: pd.DataFrame, df2: pd.DataFrame, left_on: Any, right_on: Any) -> Optional[str]:
        """None if the case can run, else the reason to skip it."""
        n_keys = 1 if isinstance(left_on, str) else len(left_on)
        if n_keys > 1 and not self.composite_keys:
            return "composite keys not supported"
        if left_on != right_on and not self.key_names_may_differ:
            return "different key names not supported"
        if self.max_work is not None and len(df1) * len(df2) > self.max_work:
            return f"input too large for {self.name}"
        return None

    def run(self, df1, df2, left_on, right_on, mode: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        raise NotImplementedError

    def __repr__(self) -> str:
        return self.name


class MultiwayAlgorithm:
    kind = 'multiway'

    def __init__(self, name: str, family: str, modes: List[str], max_work: Optional[int] = None,
                 encoder_contract: bool = True):
        self.name = name
        self.family = family
        self.modes = modes
        self.max_work = max_work                # skip cases whose product of sizes is above this
        self.encoder_contract = encoder_contract

    def supports(self, query: List[Dict[str, Any]]) -> Optional[str]:
        if self.max_work is not None:
            work = 1
            for rel in query:
                work *= max(1, len(rel['table']))
            if work > self.max_work:
                return f"input too large for {self.name}"
        return None

    def run(self, query, mode: str, variable_order: Optional[List[str]] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        raise NotImplementedError

    def __repr__(self) -> str:
        return self.name


# ==========================================================================
# 1. C++ Algorithms (every entry in the registry)
# ==========================================================================
class CppBinary(BinaryAlgorithm):
    def __init__(self, info: Dict[str, Any], params: Optional[Dict[str, Any]] = None, label: Optional[str] = None):
        max_work = 50_000_000 if info['name'].startswith('_debug') else None
        super().__init__(label or info['name'], 'cpp', list(info['modes']), max_work=max_work, params=params)
        self.algo = info['name']

    def run(self, df1, df2, left_on, right_on, mode, output_budget: int = 100_000_000, threads: int = 1):
        from fastjoins import run
        raw, diag = run(self.algo, [df1, df2], {'left_on': left_on, 'right_on': right_on}, mode=mode,
                        params=self.params, output_budget=output_budget, threads=threads, decode=False)
        if mode == 'count':
            return {'count': int(raw), 'pairs': None}, diag
        pairs = np.column_stack([raw['columns']['left_row'], raw['columns']['right_row']])
        return {'count': int(raw['count']), 'pairs': canonical_pairs(pairs)}, diag


class CppMultiway(MultiwayAlgorithm):
    def __init__(self, info: Dict[str, Any], params: Optional[Dict[str, Any]] = None, label: Optional[str] = None):
        max_work = 50_000_000 if info['name'].startswith('_debug') else None
        super().__init__(label or info['name'], 'cpp', list(info['modes']), max_work=max_work)
        self.algo = info['name']
        self.params = params or {}

    def run(self, query, mode, variable_order=None, output_budget: int = 100_000_000, threads: int = 1):
        from fastjoins import run
        plan = {'variable_order': list(variable_order)} if variable_order else {}
        result, diag = run(self.algo, query, plan, mode=mode, params=self.params,
                           output_budget=output_budget, threads=threads)
        if mode == 'count':
            return {'count': int(result), 'bag': None}, diag
        variables = query_variables(query)
        rows = result[variables].itertuples(index=False, name=None)
        if mode == 'factorised':
            bag = bag_from_rows(rows, result['_multiplicity'].tolist())
        else:
            bag = bag_from_rows(rows)
        return {'count': bag.total(), 'bag': bag}, diag


def cpp_algorithms(include_debug: bool = True) -> Tuple[List[CppBinary], List[CppMultiway]]:
    from fastjoins import list_algorithms
    binary, multiway = [], []
    for name, info in sorted(list_algorithms().items()):
        if name.startswith('_debug') and not include_debug:
            continue
        if info['kind'] == 'binary':
            binary.append(CppBinary(info))
        else:
            multiway.append(CppMultiway(info))
    return binary, multiway


# ==========================================================================
# 2. Current Python Baselines (src/baselines) for gate G2
# ==========================================================================
class PythonBinary(BinaryAlgorithm):
    """
    Wraps the old (df1, df2, key, **kwargs) -> (DataFrame, diagnostics) joins.
    Unique row-id payload columns are added to the inputs and read back from the
    output, so the result compares as (left_row, right_row) pairs.
    """
    def __init__(self, name: str, func: Callable, params: Optional[Dict[str, Any]] = None):
        super().__init__(name, 'python', ['count', 'materialise'], max_work=3_000_000,
                         composite_keys=False, key_names_may_differ=False, encoder_contract=False,
                         params=params)
        self.func = func

    def run(self, df1, df2, left_on, right_on, mode, **_):
        key = left_on if isinstance(left_on, str) else left_on[0]
        l = df1.copy()
        r = df2.copy()
        l['__lrow'] = np.arange(len(df1), dtype=np.int64)
        r['__rrow'] = np.arange(len(df2), dtype=np.int64)
        result, diag = self.func(l, r, key, **self.params)
        if mode == 'count':
            return {'count': len(result), 'pairs': None}, diag
        if len(result) == 0:
            return {'count': 0, 'pairs': canonical_pairs(np.empty((0, 2)))}, diag
        pairs = result[['__lrow', '__rrow']].to_numpy(dtype=np.int64)
        return {'count': len(result), 'pairs': canonical_pairs(pairs)}, diag


class PythonLFTJ(MultiwayAlgorithm):
    """
    Wraps ZeroCopyLFTJEngine. NULL filtering is the encode layer's job in the new
    design, so NULL rows are dropped before the engine sees the query.
    """
    def __init__(self, use_hash_terminal: bool = True):
        name = 'py_lftj' if use_hash_terminal else 'py_lftj_no_hash_terminal'
        super().__init__(name, 'python', ['count', 'materialise', 'factorised'], max_work=None)
        self.use_hash_terminal = use_hash_terminal

    def run(self, query, mode, variable_order=None, **_):
        from src.baselines.leapfrog_improved import ZeroCopyLFTJEngine
        clean = [{'name': rel['name'], 'attrs': list(rel['attrs']),
                  'table': rel['table'][list(rel['attrs'])].dropna()} for rel in query]
        engine = ZeroCopyLFTJEngine(clean, variable_order=list(variable_order) if variable_order else None)
        variables = query_variables(query)
        position = [engine.variable_order.index(v) for v in variables]
        bag = Bag()
        for tup, mult in engine.execute_iter(use_hash_terminal=self.use_hash_terminal):
            k = binding_key(tup[p] for p in position)
            bag[k] = bag.get(k, 0) + int(mult)
        diag = {'num_leapfrog_steps': engine._num_leapfrog_steps, 'variable_order': engine.variable_order}
        return {'count': bag.total(), 'bag': bag if mode != 'count' else None}, diag


def python_baselines() -> Tuple[List[PythonBinary], List[PythonLFTJ]]:
    from src.baselines.hash_joins_collision_domainSkewPartition import (
        simple_hash_join, grace_hash_join, hybrid_hash_join, radix_hash_join
    )
    from src.baselines.sort_merge_join import sort_merge_join
    binary = [
        PythonBinary('py_simple_hash', simple_hash_join),
        PythonBinary('py_grace_hash', grace_hash_join, {'num_partitions': 8}),
        PythonBinary('py_hybrid_hash', hybrid_hash_join, {'num_partitions': 8}),
        PythonBinary('py_radix_hash', radix_hash_join, {'num_radix_bits': 4}),
        PythonBinary('py_sort_merge', sort_merge_join),
    ]
    multiway = [PythonLFTJ(True), PythonLFTJ(False)]
    return binary, multiway
