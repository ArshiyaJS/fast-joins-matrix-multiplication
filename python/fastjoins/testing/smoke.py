import os
import json
import time
import argparse
import datetime
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional

from fastjoins.datagen import generate, save_dataset, load_dataset, smoke_configs
from fastjoins.testing.oracle import duckdb_multiway_bag
from fastjoins.testing.plan_executor import execute_plan, plan_result_bag
from fastjoins.testing.canonical import bag_from_rows
from fastjoins.testing.machine import machine_info

DEFAULT_DATA_ROOT = os.path.join('data', 'generated', 'smoke')
DEFAULT_RESULTS_ROOT = os.path.join('results', 'smoke')


# ==========================================================================
# 1. One Dataset, One Mode: warm-up + repeats + correctness check
# ==========================================================================
def _run_once(algo: str, kind: str, dataset, mode: str, params, output_budget: int, threads: int):
    from fastjoins import run
    if kind == 'binary':
        return execute_plan(algo, dataset, mode=mode, params=params, output_budget=output_budget, threads=threads)
    result, diag = run(algo, dataset.lftj_query(), {}, mode=mode, params=params,
                       output_budget=output_budget, threads=threads)
    return result, diag


def _result_bag(kind: str, result, variables: List[str], mode: str):
    if kind == 'binary':
        return plan_result_bag(result, variables)
    rows = result[sorted(variables)].itertuples(index=False, name=None)
    if mode == 'factorised':
        return bag_from_rows(rows, result['_multiplicity'].tolist())
    return bag_from_rows(rows)


def reduce_dataset(dataset, limit: int):
    """Same generator parameters, N halved until the exact output size is at most `limit`."""
    from fastjoins.datagen import build_manifest
    keys = ('shape', 'n_B', 'z', 'density', 'k', 'seed', 'planted', 'dedupe_planted', 'duplicate_rate',
            'null_rate', 'key_offset', 'key_sign', 'key_stride', 'key_mode')
    config = {k: dataset.params[k] for k in keys if k in dataset.params}
    N = dataset.params['N']
    while True:
        N = max(1, N // 2)
        reduced = generate(N=N, **config)
        build_manifest(reduced)
        if reduced.manifest['output_size'] <= limit or N == 1:
            return reduced


def smoke_one(
    algo: str,
    kind: str,
    dataset,
    mode: str,
    warmup: int = 1,
    repeats: int = 3,
    params: Optional[Dict[str, Any]] = None,
    output_budget: int = 20_000_000,
    check_limit: int = 2_000_000,
    threads: int = 1,
    count_enumeration_limit: int = 50_000_000
) -> Dict[str, Any]:
    """
    Times one (dataset, mode) and checks it:
      count        -> must equal the manifest's exact output size
      materialise  -> bag must equal DuckDB's (when output <= check_limit);
      factorised      above output_budget, OutputTooLarge is the expected outcome
    """
    from fastjoins import OutputTooLarge
    expected = int(dataset.manifest['output_size'])
    row: Dict[str, Any] = {'dataset': dataset.name, 'shape': dataset.shape, 'mode': mode,
                           'N': dataset.params['N'], 'n_B': dataset.params['n_B'], 'z': dataset.params['z'],
                           'density': dataset.params['density'], 'expected_output': expected}

    # --- Multi-way count mode walks every binding: an output too large to enumerate is
    #     re-run on the SAME configuration with N halved until it fits (marked as reduced,
    #     not comparable with the other rows) ---
    if kind == 'multiway' and mode == 'count' and expected > count_enumeration_limit:
        original_N = dataset.params['N']
        dataset = reduce_dataset(dataset, count_enumeration_limit)
        expected = int(dataset.manifest['output_size'])
        row.update(reduced_from_N=original_N, N=dataset.params['N'], expected_output=expected,
                   dataset=dataset.name, size_note='REDUCED SIZE - not comparable')

    if mode != 'count' and expected > output_budget:
        try:
            result, diag = _run_once(algo, kind, dataset, mode, params, output_budget, threads)
            # factorised budgets count distinct bindings, which can fit even when the bag does not
            if mode == 'factorised' and int(result['_multiplicity'].sum()) == expected:
                row.update(status='PASS', reason='factorised bindings fit the budget; total equals exact size')
            else:
                row.update(status='FAIL', reason=f'expected OutputTooLarge above budget {output_budget}')
        except OutputTooLarge:
            row.update(status='PASS', reason='OutputTooLarge as expected (output above budget)')
        return row

    totals, kernels = [], []
    result, diag = None, {}
    try:
        for i in range(warmup + repeats):
            t0 = time.perf_counter()
            result, diag = _run_once(algo, kind, dataset, mode, params, output_budget, threads)
            elapsed = time.perf_counter() - t0
            if i >= warmup:
                totals.append(elapsed)
                kernels.append(diag.get('kernel_time_sec', float('nan')))
    except Exception as e:  # report every failure as a row, never stop the batch
        row.update(status='ERROR', reason=f'{type(e).__name__}: {e}')
        return row

    got = int(result) if mode == 'count' else int(diag.get('output_count', len(result)))
    row['output'] = got
    row['median_total_sec'] = float(np.median(totals))
    row['iqr_total_sec'] = float(np.percentile(totals, 75) - np.percentile(totals, 25))
    row['median_kernel_sec'] = float(np.median(kernels))
    last_step = diag['steps'][-1] if 'steps' in diag else diag
    row['peak_rss_bytes'] = last_step.get('peak_rss_bytes')

    if got != expected:
        row.update(status='FAIL', reason=f'output {got} != exact {expected}')
    elif mode != 'count' and expected <= check_limit:
        bag = _result_bag(kind, result, dataset.variables(), mode)
        oracle = duckdb_multiway_bag(dataset.lftj_query())
        if bag != oracle:
            row.update(status='FAIL', reason=f'bag differs from DuckDB: {oracle.diff_summary(bag)}')
        else:
            row.update(status='PASS', reason='bag equals DuckDB')
    else:
        row.update(status='PASS', reason='count equals exact output size' if mode == 'count'
                   else 'count matches (bag check skipped above check_limit)')
    return row


# ==========================================================================
# 2. The Smoke Batch
# ==========================================================================
def load_or_generate(config: Dict[str, Any], data_root: str):
    ds = generate(**config)
    folder = os.path.join(data_root, ds.name)
    if os.path.isfile(os.path.join(folder, 'manifest.json')):
        return load_dataset(folder)
    save_dataset(ds, data_root)
    return ds


def run_smoke(
    algo: str,
    modes: Optional[List[str]] = None,
    data_root: str = DEFAULT_DATA_ROOT,
    results_root: str = DEFAULT_RESULTS_ROOT,
    shapes: Optional[List[str]] = None,
    max_N: Optional[int] = None,
    params: Optional[Dict[str, Any]] = None,
    warmup: int = 1,
    repeats: int = 3,
    output_budget: int = 20_000_000,
    threads: int = 1,
    verbose: bool = True
) -> pd.DataFrame:
    """Runs the section-5 smoke grid for one algorithm and writes a CSV and a text report."""
    from fastjoins import list_algorithms
    info = list_algorithms()[algo]
    kind = info['kind']
    modes = modes or [m for m in ('count', 'materialise') if m in info['modes']]

    # --- binary algorithms run every shape through its pairwise plan
    #     (the triangle's last step joins on the composite key (C, A)) ---
    configs = smoke_configs()
    if shapes:
        configs = [c for c in configs if c['shape'] in shapes]
    if max_N:
        configs = [c for c in configs if c['N'] <= max_N]

    out_dir = os.path.join(results_root, algo)
    os.makedirs(out_dir, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    for i, cfg in enumerate(configs):
        ds = load_or_generate(cfg, data_root)
        for mode in modes:
            row = smoke_one(algo, kind, ds, mode, warmup=warmup, repeats=repeats, params=params,
                            output_budget=output_budget, threads=threads)
            rows.append(row)
            if verbose:
                print(f"[{i + 1}/{len(configs)}] {row['status']:<5} {mode:<11} {ds.name} "
                      f"{row.get('median_total_sec', float('nan')):.4f}s  {row['reason']}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'smoke_results.csv'), index=False)
    write_report(algo, df, os.path.join(out_dir, 'smoke_report.txt'), time.perf_counter() - t_start,
                 dict(params or {}), threads, warmup, repeats)
    return df


# ==========================================================================
# 3. Text Report
# ==========================================================================
def write_report(algo: str, df: pd.DataFrame, path: str, elapsed: float, params: Dict[str, Any],
                 threads: int, warmup: int, repeats: int) -> None:
    lines = []
    lines.append("=" * 78)
    lines.append(f"SMOKE BATCH REPORT: {algo}")
    lines.append("=" * 78)
    lines.append(f"Generated:   {datetime.datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"Purpose:     sanity check (gate G3), laptop timings are NOT results")
    lines.append(f"Params:      {params}   threads={threads}   warm-up={warmup}   repeats={repeats}")
    lines.append(f"Wall time:   {elapsed:.1f}s")
    lines.append("")
    lines.append("Machine:")
    for k, v in machine_info().items():
        lines.append(f"  {k:<16} {v}")
    lines.append("")

    counts = df['status'].value_counts().to_dict()
    lines.append(f"Summary: {counts}")
    lines.append("")

    lines.append("-" * 78)
    lines.append("Pass / fail by shape and mode")
    lines.append("-" * 78)
    table = df.pivot_table(index='shape', columns='mode', values='status',
                           aggfunc=lambda s: f"{(s == 'PASS').sum()}/{len(s)}")
    lines.append(table.to_string())
    lines.append("")

    timed = df[df['median_total_sec'].notna()] if 'median_total_sec' in df else df.iloc[0:0]
    if len(timed):
        lines.append("-" * 78)
        lines.append("Rough median total time (s) by shape, mode and N")
        lines.append("-" * 78)
        lines.append(timed.pivot_table(index=['shape', 'N'], columns='mode', values='median_total_sec',
                                       aggfunc='median').to_string(float_format=lambda x: f"{x:.4f}"))
        lines.append("")

    if 'size_note' in df.columns and df['size_note'].notna().any():
        reduced = df[df['size_note'].notna()]
        lines.append("-" * 78)
        lines.append(f"Reduced-size runs ({len(reduced)}): NOT comparable with the other rows")
        lines.append("-" * 78)
        lines.append("  Count mode walks every binding, so these configurations were re-run with N halved")
        lines.append("  until the exact output fitted the enumeration limit. They show correctness only.")
        for _, r in reduced.iterrows():
            lines.append(f"  {r['status']}  {r['dataset']}: N {int(r['reduced_from_N'])} -> {int(r['N'])}, "
                         f"output {int(r['expected_output'])}, {r.get('median_total_sec', float('nan')):.4f}s")
        lines.append("")

    bad = df[df['status'] != 'PASS']
    lines.append("-" * 78)
    lines.append(f"Failures, errors and skips ({len(bad)})")
    lines.append("-" * 78)
    for _, r in bad.iterrows():
        lines.append(f"  {r['status']}  {r['mode']:<11} {r['dataset']}: {r['reason']}")
    if not len(bad):
        lines.append("  none")
    lines.append("")
    with open(path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the smoke batch for one algorithm.")
    parser.add_argument('algo')
    parser.add_argument('--modes', nargs='*')
    parser.add_argument('--shapes', nargs='*')
    parser.add_argument('--max-N', type=int)
    parser.add_argument('--param', action='append', default=[], help="name=value, repeatable")
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--results', default=DEFAULT_RESULTS_ROOT)
    args = parser.parse_args()
    params = {k: float(v) for k, v in (p.split('=', 1) for p in args.param)}
    df = run_smoke(args.algo, modes=args.modes, shapes=args.shapes, max_N=args.max_N, params=params,
                   threads=args.threads, results_root=args.results)
    return 0 if df['status'].isin(['PASS', 'SKIP']).all() else 1


if __name__ == '__main__':
    raise SystemExit(main())
