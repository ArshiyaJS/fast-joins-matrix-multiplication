"""
Edge-case test suite for the zero-copy Leapfrog Triejoin engine.

Notes on semantics
------------------
The new engine computes the BAG natural join: if a relation contains
duplicate rows matching the current prefix, the multiplicity of the output
tuple equals the product of per-relation match counts.

Two counts are reported for every test:
  * num_factorized_results  — number of distinct tuples emitted
  * total_tuples            — sum of multiplicities (bag output size)

Both are compared against expected values, and both are cross-validated
against a brute-force reference join.
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.baselines.leapfrog_improved import (
    ZeroCopyLFTJEngine,
    determine_connected_variable_order,
)


# =============================================================================
# Brute-force reference (small instances only)
# =============================================================================

_MISSING = object()


def brute_force_join(
    query_def: List[Dict[str, Any]],
    variable_order: Sequence[str],
) -> List[Tuple[Any, ...]]:
    """Enumerate the BAG natural join by Cartesian product + filter."""
    tables = []
    for rel in query_def:
        df = rel["table"]
        tables.append((set(rel["attrs"]), df.to_dict("records")))

    out: List[Tuple[Any, ...]] = []
    ranges_per = [range(len(rows)) for _, rows in tables]
    for combo in itertools.product(*ranges_per):
        bound: Dict[str, Any] = {}
        ok = True
        for (attrs, rows), idx in zip(tables, combo):
            row = rows[idx]
            for a in attrs:
                v = row[a]
                prev = bound.get(a, _MISSING)
                if prev is _MISSING:
                    bound[a] = v
                elif prev != v:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            out.append(tuple(bound.get(v) for v in variable_order))
    return out


def run_engine(
    query_def: List[Dict[str, Any]],
    use_hash_terminal: bool = True,
) -> Tuple[List[Tuple[Any, ...]], int, int, List[str]]:
    """
    Execute the engine and return:
        (unrolled_tuples, num_factorized, total_tuples, variable_order)
    """
    variable_order = determine_connected_variable_order(query_def)
    engine = ZeroCopyLFTJEngine(query_def, variable_order=variable_order)

    unrolled: List[Tuple[Any, ...]] = []
    num_factorized = 0
    total = 0
    for tup, mult in engine.execute_iter(use_hash_terminal=use_hash_terminal):
        num_factorized += 1
        total += mult
        for _ in range(mult):
            unrolled.append(tup)
    return unrolled, num_factorized, total, variable_order


def bag_equal(a: Sequence[Any], b: Sequence[Any]) -> bool:
    from collections import Counter
    return Counter(a) == Counter(b)


# =============================================================================
# Test cases
# =============================================================================

def build_edge_cases() -> List[Tuple[str, List[Dict[str, Any]], int, int]]:
    """
    Each entry: (name, query_def, expected_unique, expected_total).
    """
    cases: List[Tuple[str, List[Dict[str, Any]], int, int]] = []

    # =========================================================================
    # 1. BINARY JOIN EDGE CASES (2 relations)
    # =========================================================================

    # 1.1 Completely empty relation
    cases.append((
        "Binary: Empty Relation",
        [
            {"name": "R", "attrs": ["A", "B"],
             "table": pd.DataFrame({"A": [1, 2], "B": [10, 20]})},
            {"name": "S", "attrs": ["B", "C"],
             "table": pd.DataFrame(columns=["B", "C"])},
        ],
        0, 0,
    ))

    # 1.2 Zero overlap (disjoint values on the join key)
    cases.append((
        "Binary: Disjoint Values (No Match)",
        [
            {"name": "R", "attrs": ["A", "B"],
             "table": pd.DataFrame({"A": [1, 2], "B": [10, 20]})},
            {"name": "S", "attrs": ["B", "C"],
             "table": pd.DataFrame({"B": [99, 100], "C": [500, 600]})},
        ],
        0, 0,
    ))

    # 1.3 Duplicate rows in both relations (bag multiplicity)
    # R: (A=1,B=1) twice ; S: (B=1,C=2) three times
    # Expected: 1 unique tuple, total = 2 * 3 = 6
    cases.append((
        "Binary: Duplicate Rows on Both Sides (Bag)",
        [
            {"name": "R", "attrs": ["A", "B"],
             "table": pd.DataFrame({"A": [1, 1], "B": [1, 1]})},
            {"name": "S", "attrs": ["B", "C"],
             "table": pd.DataFrame({"B": [1, 1, 1], "C": [2, 2, 2]})},
        ],
        1, 6,
    ))

    # =========================================================================
    # 2. LINE QUERY EDGE CASES
    # =========================================================================

    # 2.1 Broken pipeline: middle relation blocks flow
    cases.append((
        "Line: Broken Middle Link",
        [
            {"name": "R", "attrs": ["A", "B"],
             "table": pd.DataFrame({"A": [1], "B": [10]})},
            {"name": "S", "attrs": ["B", "C"],
             "table": pd.DataFrame({"B": [10], "C": [999]})},
            {"name": "T", "attrs": ["C", "D"],
             "table": pd.DataFrame({"C": [100], "D": [1000]})},
        ],
        0, 0,
    ))

    # =========================================================================
    # 3. STAR QUERY EDGE CASES
    # =========================================================================

    # 3.1 Duplicate rows in satellite relations.
    # R(A,B): A=1 twice, A=2 once
    # S(A,C): A=1 twice, A=2 once
    # T(A,D): A=1 once,  A=2 once
    # Unique tuples: 2.  Total (bag):
    #     A=1 -> 2 * 2 * 1 = 4
    #     A=2 -> 1 * 1 * 1 = 1
    #     sum = 5
    cases.append((
        "Star: Duplicate Rows Handling (Bag)",
        [
            {"name": "R", "attrs": ["A", "B"],
             "table": pd.DataFrame({"A": [1, 1, 2], "B": [10, 10, 20]})},
            {"name": "S", "attrs": ["A", "C"],
             "table": pd.DataFrame({"A": [1, 1, 2], "C": [100, 100, 200]})},
            {"name": "T", "attrs": ["A", "D"],
             "table": pd.DataFrame({"A": [1, 2], "D": [1000, 2000]})},
        ],
        2, 5,
    ))

    # =========================================================================
    # 4. TRIANGLE QUERY EDGE CASES (cyclic)
    # =========================================================================

    # 4.1 Sparse triangle: only one closed loop
    cases.append((
        "Triangle: Sparse / Single Closed Triangle",
        [
            {"name": "R", "attrs": ["A", "B"],
             "table": pd.DataFrame({"A": [1, 5], "B": [1, 5]})},
            {"name": "S", "attrs": ["B", "C"],
             "table": pd.DataFrame({"B": [1, 8], "C": [10, 80]})},
            {"name": "T", "attrs": ["C", "A"],
             "table": pd.DataFrame({"C": [10, 90], "A": [1, 9]})},
        ],
        1, 1,
    ))

    # 4.2 Fully mismatched triangle: no closed loop
    cases.append((
        "Triangle: Complete Mismatch (0 Triangles)",
        [
            {"name": "R", "attrs": ["A", "B"],
             "table": pd.DataFrame({"A": [1], "B": [1]})},
            {"name": "S", "attrs": ["B", "C"],
             "table": pd.DataFrame({"B": [2], "C": [2]})},
            {"name": "T", "attrs": ["C", "A"],
             "table": pd.DataFrame({"C": [3], "A": [3]})},
        ],
        0, 0,
    ))

    # =========================================================================
    # 5. 4-CYCLE QUERY EDGE CASES
    # =========================================================================

    # 5.1 Constant-value loops: 4 relations all with 2 identical rows.
    # Unique tuple: 1.  Total multiplicity: 2 * 2 * 2 * 2 = 16.
    cases.append((
        "4-Cycle: Constant Value Loops (Bag x16)",
        [
            {"name": "R", "attrs": ["A", "B"],
             "table": pd.DataFrame({"A": [1, 1], "B": [5, 5]})},
            {"name": "S", "attrs": ["B", "C"],
             "table": pd.DataFrame({"B": [5, 5], "C": [10, 10]})},
            {"name": "T", "attrs": ["C", "D"],
             "table": pd.DataFrame({"C": [10, 10], "D": [20, 20]})},
            {"name": "U", "attrs": ["D", "A"],
             "table": pd.DataFrame({"D": [20, 20], "A": [1, 1]})},
        ],
        1, 16,
    ))

    # =========================================================================
    # 6. ADDITIONAL EDGE CASES FOR THE NEW ENGINE
    # =========================================================================

    # 6.1 Single-row relations only
    cases.append((
        "Minimal: Single Row Per Relation",
        [
            {"name": "R", "attrs": ["A", "B"],
             "table": pd.DataFrame({"A": [1], "B": [2]})},
            {"name": "S", "attrs": ["B", "C"],
             "table": pd.DataFrame({"B": [2], "C": [3]})},
        ],
        1, 1,
    ))

    # 6.2 One relation fully subsumed by another on shared key
    # R(A,B): (1,1), (2,2), (3,3)
    # S(B,C): (1,10), (3,30)
    # Join on B -> tuples (A=1,B=1,C=10), (A=3,B=3,C=30).  2 unique.
    cases.append((
        "Binary: Partial Overlap (Subset)",
        [
            {"name": "R", "attrs": ["A", "B"],
             "table": pd.DataFrame({"A": [1, 2, 3], "B": [1, 2, 3]})},
            {"name": "S", "attrs": ["B", "C"],
             "table": pd.DataFrame({"B": [1, 3], "C": [10, 30]})},
        ],
        2, 2,
    ))

    # 6.3 Variable appears in only one relation (singleton column)
    # R(A,B), S(B,C) — C is bound only by S; no constraint forces A.
    # R: (1,1), (2,2); S: (1,10), (2,20) -> 2 unique tuples.
    cases.append((
        "Variable in Only One Relation",
        [
            {"name": "R", "attrs": ["A", "B"],
             "table": pd.DataFrame({"A": [1, 2], "B": [1, 2]})},
            {"name": "S", "attrs": ["B", "C"],
             "table": pd.DataFrame({"B": [1, 2], "C": [10, 20]})},
        ],
        2, 2,
    ))

    # 6.4 Cartesian-product edge: two relations with no shared key.
    # This will trigger the disconnected-graph fallback in the ordering
    # heuristic and produce a genuine Cartesian product.
    # R(A,B): 2 rows; S(C,D): 3 rows -> 6 unique tuples, all mult=1.
    cases.append((
        "Disconnected: True Cartesian Product",
        [
            {"name": "R", "attrs": ["A", "B"],
             "table": pd.DataFrame({"A": [1, 2], "B": [10, 20]})},
            {"name": "S", "attrs": ["C", "D"],
             "table": pd.DataFrame({"C": [1, 2, 3], "D": [100, 200, 300]})},
        ],
        6, 6,
    ))

    return cases


# =============================================================================
# Execution harness
# =============================================================================

def run_edge_case_tests() -> None:
    cases = build_edge_cases()

    print("=" * 78)
    print("      ZERO-COPY LFTJ — EDGE CASE SUITE (bag semantics)")
    print("=" * 78)

    passed_unique = 0
    passed_total = 0
    passed_ref = 0
    crashed = 0

    for name, query_def, exp_unique, exp_total in cases:
        print(f"\n[TEST] {name}")
        print(f"  Input relations:")
        for rel in query_def:
            df = rel["table"]
            print(f"    {rel['name']}{tuple(rel['attrs'])}  rows={len(df)}")

        for use_hash_terminal in (True, False):
            label = "hash_terminal=ON " if use_hash_terminal else "hash_terminal=OFF"
            try:
                unrolled, n_fact, total, vorder = run_engine(
                    query_def, use_hash_terminal=use_hash_terminal
                )
            except Exception as e:
                crashed += 1
                print(f"  [{label}] CRASHED: {type(e).__name__}: {e}")
                continue

            # Cross-check against brute-force reference.
            ref = brute_force_join(query_def, vorder)
            ref_ok = bag_equal(unrolled, ref)

            unique_ok = (n_fact == exp_unique)
            total_ok = (total == exp_total)

            print(f"  [{label}]")
            print(f"    Variable order           : {vorder}")
            print(f"    Unique tuples (got/exp)  : {n_fact} / {exp_unique} "
                  f"[{'OK' if unique_ok else 'FAIL'}]")
            print(f"    Total tuples  (got/exp)  : {total} / {exp_total} "
                  f"[{'OK' if total_ok else 'FAIL'}]")
            print(f"    Reference (bag size)     : {len(ref)} "
                  f"[{'OK' if ref_ok else 'FAIL'}]")

            if len(unrolled) > 0 and len(unrolled) <= 6:
                print(f"    Result snippet           :")
                for tup, m in zip(unrolled, [1] * len(unrolled)):
                    pass  # unrolled loses multiplicity info; print factorized form
                # Re-run just for the snippet with multiplicity preserved.
                vorder2 = determine_connected_variable_order(query_def)
                eng = ZeroCopyLFTJEngine(query_def, variable_order=vorder2)
                snippet = list(itertools.islice(
                    eng.execute_iter(use_hash_terminal=use_hash_terminal), 6
                ))
                for tup, m in snippet:
                    print(f"        {tup}  x{m}")

            if unique_ok and total_ok and ref_ok:
                passed_unique += 1
                passed_total += 1
                passed_ref += 1
            else:
                if not unique_ok:
                    print("    !! unique-count mismatch")
                if not total_ok:
                    print("    !! total-count mismatch")
                if not ref_ok:
                    print("    !! reference-mismatch")

        print("-" * 74)

    total_runs = len(cases) * 2  # two hash_terminal modes
    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"  Test cases              : {len(cases)}")
    print(f"  Runs (2 modes each)     : {total_runs}")
    print(f"  Crashes                 : {crashed}")
    print(f"  Unique-count matches    : {passed_unique} / {total_runs}")
    print(f"  Total-count matches     : {passed_total} / {total_runs}")
    print(f"  Reference matches       : {passed_ref} / {total_runs}")
    print()
    if crashed == 0 and passed_ref == total_runs:
        print("  OVERALL: PASS")
    else:
        print("  OVERALL: FAIL")


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    run_edge_case_tests()