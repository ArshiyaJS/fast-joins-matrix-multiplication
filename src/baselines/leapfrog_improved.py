"""
Zero-Copy Worst-Case Optimal Join (WCOJ) Leapfrog Triejoin Engine.
==================================================================

See module docstring of the original file for full design notes.

Usage
-----
    python leapfrog_improved.py
    python leapfrog_improved.py --log results.txt
    python leapfrog_improved.py --no-tests
    python leapfrog_improved.py --no-benchmarks
    python leapfrog_improved.py --quiet
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import io
import itertools
import os
import platform
import sys
import time
import tracemalloc
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    TextIO,
    Tuple,
)

import numpy as np
import pandas as pd

try:
    import resource  # type: ignore
    _HAS_RESOURCE = True
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore
    _HAS_RESOURCE = False

try:
    import psutil  # type: ignore
    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False


# =============================================================================
# Logging infrastructure
# =============================================================================

class TeeLogger:
    """Writes every line to stdout AND to an in-memory buffer (for a log file)."""

    def __init__(self, quiet: bool = False) -> None:
        self.buffer = io.StringIO()
        self.quiet = quiet

    def write(self, text: str) -> None:
        self.buffer.write(text)
        if not self.quiet:
            sys.stdout.write(text)
            sys.stdout.flush()

    def line(self, text: str = "") -> None:
        self.write(text + "\n")

    def rule(self, char: str = "-", width: int = 78) -> None:
        self.line(char * width)

    def header(self, title: str, char: str = "=", width: int = 78) -> None:
        self.line(char * width)
        self.line(title)
        self.line(char * width)

    def section(self, title: str) -> None:
        self.line()
        self.line("#" * 78)
        self.line(f"# {title}")
        self.line("#" * 78)
        self.line()

    def table(self, headers: Sequence[str], rows: Sequence[Sequence[Any]],
              col_widths: Optional[Sequence[int]] = None) -> None:
        if col_widths is None:
            col_widths = [
                max(len(str(headers[i])),
                    max((len(str(r[i])) for r in rows), default=0))
                for i in range(len(headers))
            ]
        sep = "  ".join("-" * w for w in col_widths)
        head = "  ".join(str(headers[i]).ljust(col_widths[i])
                         for i in range(len(headers)))
        self.line(head)
        self.line(sep)
        for r in rows:
            self.line("  ".join(str(r[i]).ljust(col_widths[i])
                                for i in range(len(headers))))

    def flush_to(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.buffer.getvalue())


# =============================================================================
# Variable ordering
# =============================================================================

def determine_connected_variable_order(query: List[Dict[str, Any]]) -> List[str]:
    all_vars: Set[str] = set()
    var_domains: Dict[str, Set[Any]] = {}
    rel_map: List[Tuple[str, Set[str]]] = []

    for rel in query:
        attrs = set(rel["attrs"])
        rel_map.append((rel["name"], attrs))
        for attr in attrs:
            all_vars.add(attr)
            var_domains.setdefault(attr, set()).update(
                pd.unique(rel["table"][attr]).tolist()
            )

    if not all_vars:
        return []

    first_var = min(all_vars, key=lambda v: (len(var_domains[v]), v))
    bound: Set[str] = {first_var}
    order: List[str] = [first_var]

    while len(bound) < len(all_vars):
        candidates = [
            v
            for v in all_vars - bound
            if any(v in rattrs and not rattrs.isdisjoint(bound) for _, rattrs in rel_map)
        ]
        pool = candidates if candidates else (all_vars - bound)
        nxt = min(pool, key=lambda v: (len(var_domains[v]), v))
        bound.add(nxt)
        order.append(nxt)

    return order


# =============================================================================
# Peak-RSS measurement (cross-platform)
# =============================================================================

class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _rss_bytes_windows() -> int:
    try:
        GetProcessMemoryInfo = ctypes.windll.psapi.GetProcessMemoryInfo
        GetCurrentProcess = ctypes.windll.kernel32.GetCurrentProcess
    except AttributeError:
        return 0
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    if not GetProcessMemoryInfo(
        GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        return 0
    return int(counters.PeakWorkingSetSize)


def _rss_bytes_posix() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # type: ignore
    return rss if sys.platform == "darwin" else rss * 1024


def _rss_bytes() -> int:
    if _HAS_PSUTIL:
        try:
            info = psutil.Process(os.getpid()).memory_info()
            peak = getattr(info, "peak_wset", None) or info.rss
            return int(peak)
        except Exception:
            pass
    if sys.platform.startswith("win"):
        return _rss_bytes_windows()
    if _HAS_RESOURCE:
        return _rss_bytes_posix()
    return 0


# =============================================================================
# Engine
# =============================================================================

class ZeroCopyLFTJEngine:
    """Leapfrog Triejoin with zero-copy range-offset trie nodes."""

    def __init__(
        self,
        query: List[Dict[str, Any]],
        variable_order: Optional[List[str]] = None,
        assume_sorted: bool = False,
    ) -> None:
        self.query = query
        self.semantics = "bag"

        t_plan = time.perf_counter()
        self.variable_order = (
            variable_order if variable_order else determine_connected_variable_order(query)
        )
        self.var_index: Dict[str, int] = {v: i for i, v in enumerate(self.variable_order)}
        self.num_vars: int = len(self.variable_order)

        self.rel_names: List[str] = []
        self.rel_attrs: List[Set[str]] = []
        self.rel_data: List[Dict[str, np.ndarray]] = []
        self.rel_sizes: List[int] = []
        self.plan_time_sec: float = time.perf_counter() - t_plan

        t_sort = time.perf_counter()
        for rel in query:
            name = rel["name"]
            df = rel["table"]
            attrs = set(rel["attrs"])

            ordered_attrs = sorted(attrs, key=self.var_index.__getitem__)

            if assume_sorted:
                sort_idx = None
            else:
                keys = [df[a].to_numpy() for a in reversed(ordered_attrs)]
                sort_idx = np.lexsort(keys)

            data: Dict[str, np.ndarray] = {}
            for a in ordered_attrs:
                col = df[a].to_numpy()
                if sort_idx is not None:
                    col = col[sort_idx]
                data[a] = np.ascontiguousarray(col)

            rid = len(self.rel_names)
            self.rel_names.append(name)
            self.rel_attrs.append(attrs)
            self.rel_data.append(data)
            self.rel_sizes.append(len(df))

        self.sort_time_sec: float = time.perf_counter() - t_sort

        self.active_rids: List[List[int]] = [[] for _ in range(self.num_vars)]
        self.var_arrays: List[List[np.ndarray]] = [[] for _ in range(self.num_vars)]

        for rid, rattrs in enumerate(self.rel_attrs):
            for a in rattrs:
                vi = self.var_index[a]
                self.active_rids[vi].append(rid)
                self.var_arrays[vi].append(self.rel_data[rid][a])

        self._num_leapfrog_steps: int = 0
        self._num_hash_terminal_calls: int = 0

    def execute_iter(
        self, use_hash_terminal: bool = True
    ) -> Iterator[Tuple[Tuple[Any, ...], int]]:
        num_vars = self.num_vars
        active_rids = self.active_rids
        var_arrays = self.var_arrays
        num_rels = len(self.rel_names)

        ranges: List[Tuple[int, int]] = [(0, sz) for sz in self.rel_sizes]
        assignment: List[Any] = [None] * num_vars

        self._num_leapfrog_steps = 0
        self._num_hash_terminal_calls = 0
        steps = 0

        def rec_hash_terminal(var_idx: int) -> Iterator[Tuple[Tuple[Any, ...], int]]:
            rids = active_rids[var_idx]
            if not rids:
                mult = 1
                for lo, hi in ranges:
                    d = hi - lo
                    if d == 0:
                        return
                    mult *= d
                yield (tuple(assignment), mult)
                return

            k = len(rids)
            arrs = var_arrays[var_idx]

            sizes = [ranges[rid][1] - ranges[rid][0] for rid in rids]
            min_i = int(np.argmin(sizes))
            if sizes[min_i] == 0:
                return
            small_rid = rids[min_i]
            lo, hi = ranges[small_rid]
            small_arr = arrs[min_i]
            sub = small_arr[lo:hi]
            vals, counts = np.unique(sub, return_counts=True)

            for i in range(k):
                if i == min_i:
                    continue
                rid = rids[i]
                rlo, rhi = ranges[rid]
                if rlo >= rhi:
                    return
                arr_i = arrs[i]
                sub_i = arr_i[rlo:rhi]
                left_local = np.searchsorted(sub_i, vals, side="left")
                right_local = np.searchsorted(sub_i, vals, side="right")
                left = left_local + rlo
                right = right_local + rlo
                cnt = right - left
                np.maximum(cnt, 0, out=cnt)
                counts = counts * cnt

            rids_set = set(rids)
            base_mult = 1
            for rid in range(num_rels):
                if rid in rids_set:
                    continue
                d = ranges[rid][1] - ranges[rid][0]
                if d == 0:
                    return
                base_mult *= d

            self._num_hash_terminal_calls += 1
            for v, c in zip(vals.tolist(), counts.tolist()):
                if c <= 0:
                    continue
                assignment[var_idx] = v
                try:
                    yield (tuple(assignment), int(c) * base_mult)
                finally:
                    assignment[var_idx] = None

        def rec(var_idx: int) -> Iterator[Tuple[Tuple[Any, ...], int]]:
            nonlocal steps

            if var_idx == num_vars:
                mult = 1
                for lo, hi in ranges:
                    d = hi - lo
                    if d == 0:
                        return
                    mult *= d
                yield (tuple(assignment), mult)
                return

            if use_hash_terminal and var_idx == num_vars - 1:
                yield from rec_hash_terminal(var_idx)
                return

            rids = active_rids[var_idx]
            if not rids:
                yield from rec(var_idx + 1)
                return

            k = len(rids)
            arrs = var_arrays[var_idx]
            lows = [ranges[rid][0] for rid in rids]
            highs = [ranges[rid][1] for rid in rids]

            while True:
                exhausted = False
                for i in range(k):
                    if lows[i] >= highs[i]:
                        exhausted = True
                        break
                if exhausted:
                    break

                max_val = arrs[0][lows[0]]
                for i in range(1, k):
                    v = arrs[i][lows[i]]
                    if v > max_val:
                        max_val = v

                p = 0
                while p < k:
                    arr = arrs[p]
                    lo = lows[p]
                    hi = highs[p]
                    if lo >= hi:
                        lows[p] = hi
                        break
                    sub = arr[lo:hi]
                    steps += 1
                    idx_local = int(np.searchsorted(sub, max_val, side="left"))
                    idx = lo + idx_local
                    if idx >= hi:
                        lows[p] = hi
                        break
                    v = arr[idx]
                    lows[p] = idx
                    if v > max_val:
                        max_val = v
                        p = 0
                    else:
                        p += 1

                if p < k:
                    break

                val = max_val

                new_ranges: List[Tuple[int, int]] = []
                for i in range(k):
                    arr = arrs[i]
                    lo = lows[i]
                    hi = highs[i]
                    sub = arr[lo:hi]
                    nl_local = int(np.searchsorted(sub, val, side="left"))
                    nh_local = int(np.searchsorted(sub, val, side="right"))
                    new_ranges.append((lo + nl_local, lo + nh_local))

                saved = [ranges[rid] for rid in rids]
                for i, rid in enumerate(rids):
                    ranges[rid] = new_ranges[i]

                assignment[var_idx] = val
                try:
                    yield from rec(var_idx + 1)
                finally:
                    for i, rid in enumerate(rids):
                        ranges[rid] = saved[i]
                    assignment[var_idx] = None

                for i in range(k):
                    arr = arrs[i]
                    lo = lows[i]
                    hi = highs[i]
                    sub = arr[lo:hi]
                    nl_local = int(np.searchsorted(sub, val, side="right"))
                    lows[i] = lo + nl_local

        try:
            yield from rec(0)
        finally:
            self._num_leapfrog_steps = steps

    def execute(
        self,
        unroll_results: bool = False,
        use_hash_terminal: bool = True,
        project: Optional[Sequence[str]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        if project is not None:
            missing = set(project) - set(self.variable_order)
            if missing:
                raise ValueError(f"project contains unknown variables: {sorted(missing)}")
            project_cols = list(project)
        else:
            project_cols = list(self.variable_order)

        tracemalloc.start()
        t0 = time.perf_counter()

        rows: List[Dict[str, Any]] = []
        total_tuples = 0
        num_factorized = 0
        cols = project_cols

        if unroll_results:
            for tup, mult in self.execute_iter(use_hash_terminal=use_hash_terminal):
                num_factorized += 1
                total_tuples += mult
                d = dict(zip(self.variable_order, tup))
                base = {k: d[k] for k in cols}
                for _ in range(mult):
                    rows.append(dict(base))
        else:
            for tup, mult in self.execute_iter(use_hash_terminal=use_hash_terminal):
                num_factorized += 1
                total_tuples += mult
                d = dict(zip(self.variable_order, tup))
                d = {k: d[k] for k in cols}
                d["_multiplicity"] = mult
                rows.append(d)

        t1 = time.perf_counter()
        _, py_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        if rows:
            df = pd.DataFrame(rows)
        else:
            empty_cols = list(cols)
            if not unroll_results:
                empty_cols = empty_cols + ["_multiplicity"]
            df = pd.DataFrame(columns=empty_cols)

        join_time = t1 - t0
        diagnostics: Dict[str, Any] = {
            "info": "Zero-Copy WCOJ Leapfrog Engine (static order, zero-copy ranges)",
            "semantics": "bag",
            "variable_order": list(self.variable_order),
            "plan_time_sec": self.plan_time_sec,
            "sort_time_sec": self.sort_time_sec,
            "join_time_sec": join_time,
            "total_time_sec": self.plan_time_sec + self.sort_time_sec + join_time,
            "num_leapfrog_steps": self._num_leapfrog_steps,
            "num_hash_terminal_calls": self._num_hash_terminal_calls,
            "num_factorized_results": num_factorized,
            "total_tuples": total_tuples,
            "peak_rss_bytes": _rss_bytes(),
            "python_peak_bytes": py_peak,
        }
        return df, diagnostics


ProductionZeroCopyLFTJEngine = ZeroCopyLFTJEngine


# =============================================================================
# Brute-force reference join (tests only)
# =============================================================================

def brute_force_join_tuples(
    query: List[Dict[str, Any]], variable_order: Sequence[str]
) -> List[Tuple[Any, ...]]:
    tables: List[Tuple[Set[str], List[Dict[str, Any]]]] = []
    for rel in query:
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


class _Missing:
    pass


_MISSING = _Missing()


def _bag_equal(a: Iterable[Any], b: Iterable[Any]) -> bool:
    from collections import Counter
    return Counter(a) == Counter(b)


# =============================================================================
# Logging helpers
# =============================================================================

def _write_environment_header(log: TeeLogger) -> None:
    log.header("LEAPFROG TRIEJOIN ENGINE — EXECUTION RESULTS LOG")
    log.line(f"Generated:        {datetime.datetime.now().isoformat(timespec='seconds')}")
    log.line(f"Python:           {sys.version.split()[0]}")
    log.line(f"Platform:         {platform.platform()}")
    log.line(f"NumPy:            {np.__version__}")
    log.line(f"pandas:           {pd.__version__}")
    log.line(f"psutil available: {_HAS_PSUTIL}")
    log.line(f"resource module:  {_HAS_RESOURCE}")
    log.line("Class:            ZeroCopyLFTJEngine")
    log.line()


def _format_table_df(df: pd.DataFrame) -> List[Tuple[str, ...]]:
    if df.empty:
        return []
    return [tuple(str(v) for v in row) for row in df.itertuples(index=False)]


def _sample_inputs(log: TeeLogger, query: List[Dict[str, Any]],
                    head: int = 8) -> None:
    """Print a sample of each relation's rows (up to `head`)."""
    for rel in query:
        df = rel["table"]
        log.line(f"Relation '{rel['name']}' attrs={rel['attrs']} rows={len(df)}")
        if len(df) <= head:
            log.table(list(df.columns), _format_table_df(df))
        else:
            log.line(f"  First {head} rows:")
            log.table(list(df.columns), _format_table_df(df.head(head)))
            log.line(f"  ... ({len(df) - head} more rows omitted)")
        log.line()


def _format_diag(log: TeeLogger, diag: Dict[str, Any],
                 extra: Optional[Dict[str, Any]] = None) -> None:
    def emit(k: str, v: Any) -> None:
        if isinstance(v, float):
            log.line(f"  {k:<26} {v:.6f}")
        else:
            log.line(f"  {k:<26} {v}")

    for k in (
        "variable_order",
        "plan_time_sec",
        "sort_time_sec",
        "join_time_sec",
        "total_time_sec",
        "num_leapfrog_steps",
        "num_hash_terminal_calls",
        "num_factorized_results",
        "total_tuples",
        "peak_rss_bytes",
        "python_peak_bytes",
    ):
        if k in diag:
            emit(k, diag[k])
    if extra:
        for k, v in extra.items():
            emit(k, v)


# =============================================================================
# Correctness tests
# =============================================================================

def test_correctness(log: TeeLogger) -> bool:
    """Slightly larger instances than before. Returns True on success."""
    import random

    log.section("SECTION 1 — CORRECTNESS TESTS")

    random.seed(0)
    failures = 0
    trials = 30

    # --- 1.1 Triangle, hash terminal ----------------------------------------
    log.rule("=")
    log.line("TEST 1.1 — Triangle query on 30 random instances (n <= 30, d <= 4)")
    log.rule("=")
    log.line("Query shape:   R(A,B) JOIN S(B,C) JOIN T(C,A)")
    log.line("Parameters:    n ~ Uniform[5, 30], d ~ Uniform[2, 4]")
    log.line("Reference:     brute_force_join_tuples()")
    log.line("Comparison:    bag equality")
    log.line()

    trial_rows: List[Tuple[Any, ...]] = []

    for trial in range(trials):
        n = random.randint(5, 30)
        d = random.randint(2, 4)

        R = pd.DataFrame(
            {"A": np.random.randint(0, d, n), "B": np.random.randint(0, d, n)}
        )
        S = pd.DataFrame(
            {"B": np.random.randint(0, d, n), "C": np.random.randint(0, d, n)}
        )
        T = pd.DataFrame(
            {"C": np.random.randint(0, d, n), "A": np.random.randint(0, d, n)}
        )

        query = [
            {"name": "R", "attrs": ["A", "B"], "table": R},
            {"name": "S", "attrs": ["B", "C"], "table": S},
            {"name": "T", "attrs": ["C", "A"], "table": T},
        ]

        engine = ZeroCopyLFTJEngine(query)
        vorder = engine.variable_order

        lftj_rows: List[Tuple[Any, ...]] = []
        for tup, mult in engine.execute_iter(use_hash_terminal=True):
            for _ in range(mult):
                lftj_rows.append(tup)

        ref = brute_force_join_tuples(query, vorder)
        match = _bag_equal(lftj_rows, ref)

        trial_rows.append(
            (trial, n, d, len(lftj_rows), len(ref), "OK" if match else "FAIL")
        )
        if not match:
            failures += 1
            if failures > 3:
                break

    log.table(
        ["Trial", "n", "d", "LFTJ rows", "Reference rows", "Match"],
        trial_rows,
    )
    log.line()
    log.line(f"Passed: {trials - failures} / {trials}")
    log.line(f"Result: {'[OK]' if failures == 0 else '[FAIL]'}")
    log.line()

    if failures > 0:
        return False

    # --- 1.2 Off-path (no hash terminal) ------------------------------------
    log.rule("=")
    log.line("TEST 1.2 — Off-path (use_hash_terminal=False), n <= 20, d <= 3")
    log.rule("=")
    log.line("Query shape:   R(A,B) JOIN S(B,C)")
    log.line()

    off_rows: List[Tuple[Any, ...]] = []

    for trial in range(10):
        n = random.randint(5, 20)
        d = random.randint(2, 3)
        R = pd.DataFrame(
            {"A": np.random.randint(0, d, n), "B": np.random.randint(0, d, n)}
        )
        S = pd.DataFrame(
            {"B": np.random.randint(0, d, n), "C": np.random.randint(0, d, n)}
        )
        query = [
            {"name": "R", "attrs": ["A", "B"], "table": R},
            {"name": "S", "attrs": ["B", "C"], "table": S},
        ]
        engine = ZeroCopyLFTJEngine(query)
        vorder = engine.variable_order

        got: List[Tuple[Any, ...]] = []
        for tup, mult in engine.execute_iter(use_hash_terminal=False):
            got.extend([tup] * mult)
        ref = brute_force_join_tuples(query, vorder)
        match = _bag_equal(got, ref)

        off_rows.append(
            (trial, n, d, len(got), len(ref), "OK" if match else "FAIL")
        )
        if not match:
            failures += 1

    log.table(
        ["Trial", "n", "d", "LFTJ rows", "Reference rows", "Match"],
        off_rows,
    )
    log.line()
    log.line(f"Passed: {10 - sum(1 for r in off_rows if r[5] == 'FAIL')} / 10")
    log.line(f"Result: {'[OK]' if all(r[5] == 'OK' for r in off_rows) else '[FAIL]'}")
    log.line()

    # --- 1.3 Duplicate multiplicity -----------------------------------------
    log.rule("=")
    log.line("TEST 1.3 — Duplicate-row multiplicity (bag semantics)")
    log.rule("=")
    log.line("R(A,B) has 3 identical rows; S(B,C) has 2 identical rows.")
    log.line("Expected multiplicity = 3 * 2 = 6.")
    log.line()

    R = pd.DataFrame({"A": [1, 1, 1], "B": [2, 2, 2]})
    S = pd.DataFrame({"B": [2, 2], "C": [3, 3]})
    query = [
        {"name": "R", "attrs": ["A", "B"], "table": R},
        {"name": "S", "attrs": ["B", "C"], "table": S},
    ]
    engine = ZeroCopyLFTJEngine(query)

    log.line(f"Variable order: {engine.variable_order}")
    log.line()

    total = sum(m for _, m in engine.execute_iter())
    log.line(f"Engine total tuples: {total}")
    log.line(f"Expected total:      {3 * 2}")
    log.line(f"Match:               {'YES' if total == 3 * 2 else 'NO'}")
    log.line()

    dup_ok = total == 3 * 2
    if not dup_ok:
        failures += 1

    log.rule("=")
    log.line("CORRECTNESS SUMMARY")
    log.rule("=")
    log.line(f"  Triangle, hash terminal:    {'PASS' if failures == 0 else 'FAIL'}")
    log.line(f"  Triangle, off-path:         {'PASS' if all(r[5] == 'OK' for r in off_rows) else 'FAIL'}")
    log.line(f"  Duplicate multiplicity:     {'PASS' if dup_ok else 'FAIL'}")
    log.line()
    log.line(f"  Overall: {'[OK] ALL CORRECTNESS TESTS PASSED' if failures == 0 else '[FAIL]'}")
    log.line()

    return failures == 0


# =============================================================================
# Benchmarks — larger tuples
# =============================================================================

def benchmark_star(log: TeeLogger) -> None:
    log.section("SECTION 2 — BENCHMARK: STAR SCHEMA (larger)")

    rng = np.random.default_rng(0)
    # Scaled up: 10000 Fact rows, 500-cardinality dimensions.
    N, D1, D2 = 10_000, 500, 500

    Fact = pd.DataFrame(
        {"k1": rng.integers(0, D1, N), "k2": rng.integers(0, D2, N)}
    )
    Dim1 = pd.DataFrame({"k1": np.arange(D1), "v1": rng.integers(0, 100, D1)})
    Dim2 = pd.DataFrame({"k2": np.arange(D2), "v2": rng.integers(0, 100, D2)})

    query = [
        {"name": "Fact", "attrs": ["k1", "k2"], "table": Fact},
        {"name": "Dim1", "attrs": ["k1", "v1"], "table": Dim1},
        {"name": "Dim2", "attrs": ["k2", "v2"], "table": Dim2},
    ]

    log.rule("=")
    log.line("2.1 INPUT")
    log.rule("=")
    log.line("Query shape:  Fact(k1, k2) JOIN Dim1(k1, v1) JOIN Dim2(k2, v2)")
    log.line(f"Sizes:        Fact={len(Fact)}, Dim1={len(Dim1)}, Dim2={len(Dim2)}")
    log.line(f"Domains:      D1={D1} (k1), D2={D2} (k2)")
    log.line()
    _sample_inputs(log, query, head=5)

    engine = ZeroCopyLFTJEngine(query)

    log.rule("=")
    log.line("2.2 VARIABLE ORDER")
    log.rule("=")
    log.line(f"Order chosen: {engine.variable_order}")
    log.line()

    # LFTJ run — streaming, we only count tuples.
    t0 = time.perf_counter()
    total_tuples = 0
    n_factorized = 0
    sample: List[Tuple[Tuple[Any, ...], int]] = []
    for tup, mult in engine.execute_iter():
        total_tuples += mult
        n_factorized += 1
        if len(sample) < 10:
            sample.append((tup, mult))
    t1 = time.perf_counter()
    lftj_time = t1 - t0

    log.rule("=")
    log.line("2.3 SAMPLE OUTPUT (first 10 factorized tuples)")
    log.rule("=")
    log.table(
        list(engine.variable_order) + ["_multiplicity"],
        [(*(str(v) for v in tup), str(m)) for tup, m in sample],
    )
    log.line(f"  ... ({n_factorized - len(sample)} more distinct tuples omitted)")
    log.line()

    log.rule("=")
    log.line("2.4 DIAGNOSTICS")
    log.rule("=")
    _format_diag(log, {
        "variable_order":           engine.variable_order,
        "plan_time_sec":            engine.plan_time_sec,
        "sort_time_sec":            engine.sort_time_sec,
        "join_time_sec":            lftj_time,
        "num_leapfrog_steps":       engine._num_leapfrog_steps,
        "num_hash_terminal_calls":  engine._num_hash_terminal_calls,
        "num_factorized_results":   n_factorized,
        "total_tuples":             total_tuples,
        "peak_rss_bytes":           _rss_bytes(),
    })
    log.line()

    # pandas comparison.
    t0 = time.perf_counter()
    j = Fact.merge(Dim1, on="k1").merge(Dim2, on="k2")
    t1 = time.perf_counter()
    pandas_time = t1 - t0

    log.rule("=")
    log.line("2.5 COMPARISON WITH pandas.merge")
    log.rule("=")
    log.line(f"  LFTJ star   : {lftj_time:.4f}s   factorized={n_factorized}   "
             f"tuples={total_tuples}   leaps={engine._num_leapfrog_steps}")
    log.line(f"  pandas star : {pandas_time:.4f}s   rows={len(j)}")
    log.line()


def benchmark_triangle(log: TeeLogger) -> None:
    log.section("SECTION 3 — BENCHMARK: TRIANGLE (larger)")

    rng = np.random.default_rng(1)
    # Scaled up: 2000 edges per relation, domain 100.
    # Expected triangle count ~ N^3 / D^2 = 8e9 / 1e4 = 800K in the limit,
    # but sparse random graphs yield far fewer; empirically 1K-50K.
    N, D = 2_000, 100

    R = pd.DataFrame({"A": rng.integers(0, D, N), "B": rng.integers(0, D, N)})
    S = pd.DataFrame({"B": rng.integers(0, D, N), "C": rng.integers(0, D, N)})
    T = pd.DataFrame({"C": rng.integers(0, D, N), "A": rng.integers(0, D, N)})

    query = [
        {"name": "R", "attrs": ["A", "B"], "table": R},
        {"name": "S", "attrs": ["B", "C"], "table": S},
        {"name": "T", "attrs": ["C", "A"], "table": T},
    ]

    log.rule("=")
    log.line("3.1 INPUT")
    log.rule("=")
    log.line("Query shape:  R(A,B) JOIN S(B,C) JOIN T(C,A)")
    log.line(f"Sizes:        R={len(R)}, S={len(S)}, T={len(T)}")
    log.line(f"Domain:       D={D}")
    log.line()
    _sample_inputs(log, query, head=5)

    engine = ZeroCopyLFTJEngine(query)

    log.rule("=")
    log.line("3.2 VARIABLE ORDER")
    log.rule("=")
    log.line(f"Order chosen: {engine.variable_order}")
    log.line()

    # LFTJ run.
    t0 = time.perf_counter()
    total_tuples = 0
    n_factorized = 0
    sample: List[Tuple[Tuple[Any, ...], int]] = []
    for tup, mult in engine.execute_iter():
        total_tuples += mult
        n_factorized += 1
        if len(sample) < 10:
            sample.append((tup, mult))
    t1 = time.perf_counter()
    lftj_time = t1 - t0

    log.rule("=")
    log.line("3.3 SAMPLE OUTPUT (first 10 factorized tuples)")
    log.rule("=")
    log.table(
        list(engine.variable_order) + ["_multiplicity"],
        [(*(str(v) for v in tup), str(m)) for tup, m in sample],
    )
    log.line(f"  ... ({n_factorized - len(sample)} more distinct tuples omitted)")
    log.line()

    log.rule("=")
    log.line("3.4 DIAGNOSTICS")
    log.rule("=")
    _format_diag(log, {
        "variable_order":           engine.variable_order,
        "plan_time_sec":            engine.plan_time_sec,
        "sort_time_sec":            engine.sort_time_sec,
        "join_time_sec":            lftj_time,
        "num_leapfrog_steps":       engine._num_leapfrog_steps,
        "num_hash_terminal_calls":  engine._num_hash_terminal_calls,
        "num_factorized_results":   n_factorized,
        "total_tuples":             total_tuples,
        "peak_rss_bytes":           _rss_bytes(),
    })
    log.line()

    # pandas comparison.
    t0 = time.perf_counter()
    j = R.merge(S, on="B").merge(T, on="C")
    j = j[j["A_x"] == j["A_y"]]
    t1 = time.perf_counter()
    pandas_time = t1 - t0

    log.rule("=")
    log.line("3.5 COMPARISON WITH pandas.merge")
    log.rule("=")
    log.line(f"  LFTJ tri   : {lftj_time:.4f}s   factorized={n_factorized}   "
             f"tuples={total_tuples}   leaps={engine._num_leapfrog_steps}   "
             f"hash_calls={engine._num_hash_terminal_calls}")
    log.line(f"  pandas tri : {pandas_time:.4f}s   rows={len(j)}")
    log.line()


# =============================================================================
# Summary
# =============================================================================

def write_summary(log: TeeLogger, tests_ok: bool) -> None:
    log.section("SECTION 4 — SUMMARY")
    log.line(f"Correctness tests:  {'PASS' if tests_ok else 'FAIL'}")
    log.line("Benchmarks:         completed")
    log.line()
    log.line("Interpretation:")
    log.line("  * num_leapfrog_steps is the algorithmic work unit. Plot this")
    log.line("    against N^(rho*) for a WCOJ scaling figure.")
    log.line("  * Zero-copy invariant: no per-level index arrays are allocated.")
    log.line("  * Bag semantics: duplicate rows multiply output multiplicity.")
    log.line()
    log.header("END OF RESULTS LOG")


# =============================================================================
# Entry point
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run LFTJ correctness tests and benchmarks, "
                    "writing a results log to a text file."
    )
    parser.add_argument(
        "--log",
        default="leapfrog_results.txt",
        help="Path to write the results log (default: leapfrog_results.txt)",
    )
    parser.add_argument("--no-tests", action="store_true")
    parser.add_argument("--no-benchmarks", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    log = TeeLogger(quiet=args.quiet)
    _write_environment_header(log)

    tests_ok = True
    if not args.no_tests:
        tests_ok = test_correctness(log)

    if not args.no_benchmarks:
        benchmark_star(log)
        benchmark_triangle(log)

    write_summary(log, tests_ok)

    log.flush_to(args.log)
    if not args.quiet:
        sys.stdout.write(f"\nResults log written to: {os.path.abspath(args.log)}\n")
        sys.stdout.flush()

    return 0 if tests_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())