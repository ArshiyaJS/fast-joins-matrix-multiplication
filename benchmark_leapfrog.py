# run_comprehensive_benchmark.py
import time
import gc
import pandas as pd
import numpy as np
import os

from src.encoders.workload_generator_zipfianSkewSelectivity import MultiTopologyWorkloadGenerator
from src.joins.query_executor_leapfrog import execute_query_plan, JOIN_ALGORITHMS

# --- Import the updated zero-copy Leapfrog engine directly. ---
from src.baselines.leapfrog_improved import (
    ZeroCopyLFTJEngine,
    determine_connected_variable_order,
)

# Create output directory for modular results
OUTPUT_DIR = "benchmark results leapfrog"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# Helper: run the updated leapfrog engine and stream factorized output
# =============================================================================

def _run_leapfrog_improved(tables: dict, use_hash_terminal: bool = True) -> dict:
    """
    Execute ZeroCopyLFTJEngine over all input tables at once.

    Streams factorized (tuple, multiplicity) pairs via execute_iter so no
    unrolled DataFrame is materialized. `total_tuples` is the bag output size
    and is directly comparable to len(pandas.merge result).

    Returns a dict with timing, bag counts, and WCOJ-specific diagnostics.
    """
    query_def = [
        {"name": name, "table": df, "attrs": list(df.columns)}
        for name, df in tables.items()
    ]

    t_plan_start = time.perf_counter()
    variable_order = determine_connected_variable_order(query_def)
    engine = ZeroCopyLFTJEngine(query_def, variable_order=variable_order)
    t_plan_end = time.perf_counter()

    t_kernel_start = time.perf_counter()
    total_tuples = 0
    n_factorized = 0
    for _tup, mult in engine.execute_iter(use_hash_terminal=use_hash_terminal):
        total_tuples += mult
        n_factorized += 1
    t_kernel_end = time.perf_counter()

    return {
        "total_tuples": total_tuples,
        "num_factorized_results": n_factorized,
        "variable_order": list(variable_order),
        "plan_time_sec": engine.plan_time_sec,
        "sort_time_sec": engine.sort_time_sec,
        "kernel_time_sec": t_kernel_end - t_kernel_start,
        "wall_time_sec": (t_plan_end - t_plan_start)
                         + (t_kernel_end - t_kernel_start),
        "num_leapfrog_steps": engine._num_leapfrog_steps,
        "num_hash_terminal_calls": engine._num_hash_terminal_calls,
        "use_hash_terminal": use_hash_terminal,
    }


# =============================================================================
# Main benchmark driver
# =============================================================================

def run_comprehensive_benchmark():
    generator = MultiTopologyWorkloadGenerator(base_seed=42)

    # Only the updated engine is benchmarked here. Add more names to compare.
    algorithms = ["leapfrog_improved"]

    def run_single_experiment(exp_name, topology_name, config_generator_func):
        results = []
        report_lines = []

        report_lines.append("=" * 60)
        report_lines.append(f"    BENCHMARK REPORT: {exp_name} ({topology_name})")
        report_lines.append("=" * 60 + "\n")

        def evaluate_and_record(exp_n, topo_n, config_params, tables, plan_template):
            # -----------------------------------------------------------------
            # 1. Compute ground truth
            # -----------------------------------------------------------------
            expected_len = -1
            try:
                if topo_n == "Q_triangle":
                    # Manual 3-way merge for the cyclic triangle query.
                    # R(A,B) join S(B,C) on B, then join T(C,A) on (C,A).
                    df_r = tables.get("R")
                    df_s = tables.get("S")
                    df_t = tables.get("T")
                    gt_df = df_r.merge(df_s, on="B").merge(df_t, on=["C", "A"])
                    expected_len = len(gt_df)
                    del gt_df
                else:
                    gt_res = execute_query_plan(
                        tables.copy(), plan_template, join_algorithm="pandas"
                    )
                    gt_df = gt_res[0] if isinstance(gt_res, tuple) else gt_res
                    expected_len = len(gt_df)
                    del gt_df
            except Exception as e:
                report_lines.append(
                    f"[{exp_n} | {topo_n}] [GROUND TRUTH FAILED]: {e}"
                )

            gc.collect()

            # -----------------------------------------------------------------
            # 2. Run each candidate algorithm
            # -----------------------------------------------------------------
            for algo_name in algorithms:
                passed = False
                error_msg = ""
                row_count = 0
                elapsed = 0.0

                # WCOJ diagnostics (populated only for leapfrog_improved).
                wcoj = {
                    "variable_order": None,
                    "plan_time_sec": None,
                    "sort_time_sec": None,
                    "kernel_time_sec": None,
                    "num_leapfrog_steps": None,
                    "num_hash_terminal_calls": None,
                    "num_factorized_results": None,
                }

                try:
                    if algo_name == "leapfrog_improved":
                        diag = _run_leapfrog_improved(tables)
                        elapsed = diag["wall_time_sec"]
                        row_count = diag["total_tuples"]  # bag size

                        wcoj["variable_order"] = diag["variable_order"]
                        wcoj["plan_time_sec"] = diag["plan_time_sec"]
                        wcoj["sort_time_sec"] = diag["sort_time_sec"]
                        wcoj["kernel_time_sec"] = diag["kernel_time_sec"]
                        wcoj["num_leapfrog_steps"] = diag["num_leapfrog_steps"]
                        wcoj["num_hash_terminal_calls"] = diag[
                            "num_hash_terminal_calls"
                        ]
                        wcoj["num_factorized_results"] = diag[
                            "num_factorized_results"
                        ]

                        if expected_len != -1 and row_count == expected_len:
                            passed = True
                        elif expected_len != -1:
                            error_msg = (
                                f"Bag-size mismatch: got {row_count}, "
                                f"expected {expected_len}"
                            )
                    else:
                        # Fallback: delegate to the shared executor for any
                        # other registered algorithm.
                        start_t = time.perf_counter()
                        res = execute_query_plan(
                            tables.copy(), plan_template, join_algorithm=algo_name
                        )
                        final_result = res[0] if isinstance(res, tuple) else res
                        elapsed = time.perf_counter() - start_t
                        row_count = (
                            len(final_result) if final_result is not None else 0
                        )
                        if expected_len != -1 and row_count == expected_len:
                            passed = True
                        elif expected_len != -1:
                            error_msg = (
                                f"Length mismatch: got {row_count}, "
                                f"expected {expected_len}"
                            )
                        if final_result is not None:
                            del final_result
                except Exception as e:
                    error_msg = str(e)
                    passed = False

                gc.collect()

                status_str = "PASS" if passed else "FAIL"

                record = {
                    "experiment": exp_n,
                    "topology": topo_n,
                    "algorithm": algo_name,
                    "num_partitions": None,
                    "status": status_str,
                    "execution_time_sec": elapsed,
                    "output_rows": row_count,
                    "partition_skew_metric": 0.0,
                    "error": error_msg,
                    # WCOJ-specific columns (None for other algorithms).
                    "variable_order": wcoj["variable_order"],
                    "plan_time_sec": wcoj["plan_time_sec"],
                    "sort_time_sec": wcoj["sort_time_sec"],
                    "kernel_time_sec": wcoj["kernel_time_sec"],
                    "num_leapfrog_steps": wcoj["num_leapfrog_steps"],
                    "num_hash_terminal_calls": wcoj["num_hash_terminal_calls"],
                    "num_factorized_results": wcoj["num_factorized_results"],
                    **config_params,
                }
                results.append(record)

                if algo_name == "leapfrog_improved":
                    report_lines.append(
                        f"[{exp_n} | {topo_n}] Algo={algo_name:17} | "
                        f"Status={status_str} | Time={elapsed:.4f}s | "
                        f"Bag={row_count} | "
                        f"Unique={wcoj['num_factorized_results']} | "
                        f"Leaps={wcoj['num_leapfrog_steps']} | "
                        f"Order={wcoj['variable_order']} | "
                        f"Notes={error_msg or 'None'}"
                    )
                else:
                    report_lines.append(
                        f"[{exp_n} | {topo_n}] Algo={algo_name:17} | "
                        f"Status={status_str} | Time={elapsed:.4f}s | "
                        f"Notes={error_msg or 'None'}"
                    )

        config_generator_func(evaluate_and_record)

        csv_path = os.path.join(OUTPUT_DIR, f"{exp_name}_results.csv")
        txt_path = os.path.join(OUTPUT_DIR, f"{exp_name}_report.txt")

        pd.DataFrame(results).to_csv(csv_path, index=False)
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(report_lines))

        print(f" -> Completed & Saved: {exp_name} -> '{OUTPUT_DIR}/'")

    # =========================================================================
    # EXPERIMENT 1: Skew Impact (Q_matrix Binary Join)
    # =========================================================================
    def exp1_logic(eval_func):
        skew_values = [0.0, 0.8, 1.2]
        for z in skew_values:
            print(f"Running Exp1_Skew with z={z}...")
            R, S = generator.generate_matrix_query(
                N=1_000, n_A=500, n_B=100, n_C=500, skew_b=z
            )
            tables = {"R": R, "S": S}
            plan = [
                {
                    "left": "R",
                    "right": "S",
                    "on": "B",
                    "lsuffix": "_left",
                    "rsuffix": "_right",
                }
            ]
            params = {"num_tuples_N": 1_000, "n_B": 100, "skew_z": z}
            eval_func("Exp1_Skew", "Q_matrix", params, tables, plan)
            del R, S, tables
            gc.collect()

    run_single_experiment("Exp1_Skew", "Q_matrix", exp1_logic)

    # =========================================================================
    # EXPERIMENT 2: Scalability Impact (Q_matrix Binary Join)
    # =========================================================================
    def exp2_logic(eval_func):
        n_values = [50, 150, 300]
        scalability_skews = [0.0, 1.2]
        for N in n_values:
            for z in scalability_skews:
                print(f"Running Exp2_Scalability with N={N}, skew={z}...")
                R, S = generator.generate_matrix_query(
                    N=N, n_A=N // 2, n_B=100, n_C=N // 2, skew_b=z
                )
                tables = {"R": R, "S": S}
                plan = [
                    {
                        "left": "R",
                        "right": "S",
                        "on": "B",
                        "lsuffix": "_left",
                        "rsuffix": "_right",
                    }
                ]
                params = {"num_tuples_N": N, "n_B": 100, "skew_z": z}
                eval_func("Exp2_Scalability", "Q_matrix", params, tables, plan)
                del R, S, tables
                gc.collect()

    run_single_experiment("Exp2_Scalability", "Q_matrix", exp2_logic)

    # =========================================================================
    # EXPERIMENT 3: Selectivity Impact (Q_matrix Binary Join)
    # =========================================================================
    def exp3_logic(eval_func):
        selectivity_nb_values = [30, 100, 400]
        for n_B in selectivity_nb_values:
            print(f"Running Exp3_Selectivity with n_B={n_B}...")
            R, S = generator.generate_matrix_query(
                N=1_000, n_A=500, n_B=n_B, n_C=500, skew_b=1.0
            )
            tables = {"R": R, "S": S}
            plan = [
                {
                    "left": "R",
                    "right": "S",
                    "on": "B",
                    "lsuffix": "_left",
                    "rsuffix": "_right",
                }
            ]
            params = {"num_tuples_N": 1_000, "n_B": n_B, "skew_z": 1.0}
            eval_func("Exp3_Selectivity", "Q_matrix", params, tables, plan)
            del R, S, tables
            gc.collect()

    run_single_experiment("Exp3_Selectivity", "Q_matrix", exp3_logic)

    # =========================================================================
    # EXPERIMENT 4a-c: Star Queries (multi-way on B)
    # =========================================================================
    if hasattr(generator, "generate_star_query"):

        def exp4a_logic(eval_func):
            for z in [0.0, 0.8, 1.2]:
                print(f"Running Exp4a_Star_Skew with z={z}...")
                center, leaves = generator.generate_star_query(
                    N=1_000, num_leaves=2, domain_center_b=100, skew_b=z
                )
                tables = {
                    "center": center,
                    "leaf_0": leaves[0],
                    "leaf_1": leaves[1],
                }
                # Plan is only used for the pandas ground-truth branch.
                plan = [
                    {"left": "center", "right": "leaf_0", "on": "B",
                     "lsuffix": "_c", "rsuffix": "_l0"},
                    {"left": "intermediate_step_0", "right": "leaf_1", "on": "B",
                     "lsuffix": "_step0", "rsuffix": "_l1"},
                ]
                eval_func(
                    "Exp4a_Star_Skew", "Q_star",
                    {"num_tuples_N": 1_000, "skew_z": z},
                    tables, plan,
                )
                del center, leaves, tables
                gc.collect()

        run_single_experiment("Exp4a_Star_Skew", "Q_star", exp4a_logic)

        def exp4b_logic(eval_func):
            for N in [50, 150, 300]:
                print(f"Running Exp4b_Star_Scalability with N={N}...")
                center, leaves = generator.generate_star_query(
                    N=N, num_leaves=2, domain_center_b=100, skew_b=1.0
                )
                tables = {
                    "center": center,
                    "leaf_0": leaves[0],
                    "leaf_1": leaves[1],
                }
                plan = [
                    {"left": "center", "right": "leaf_0", "on": "B",
                     "lsuffix": "_c", "rsuffix": "_l0"},
                    {"left": "intermediate_step_0", "right": "leaf_1", "on": "B",
                     "lsuffix": "_step0", "rsuffix": "_l1"},
                ]
                eval_func(
                    "Exp4b_Star_Scalability", "Q_star",
                    {"num_tuples_N": N, "skew_z": 1.0},
                    tables, plan,
                )
                del center, leaves, tables
                gc.collect()

        run_single_experiment("Exp4b_Star_Scalability", "Q_star", exp4b_logic)

        def exp4c_logic(eval_func):
            for n_B in [30, 100, 400]:
                print(f"Running Exp4c_Star_Selectivity with domain size={n_B}...")
                center, leaves = generator.generate_star_query(
                    N=1_000, num_leaves=2, domain_center_b=n_B, skew_b=1.0
                )
                tables = {
                    "center": center,
                    "leaf_0": leaves[0],
                    "leaf_1": leaves[1],
                }
                plan = [
                    {"left": "center", "right": "leaf_0", "on": "B",
                     "lsuffix": "_c", "rsuffix": "_l0"},
                    {"left": "intermediate_step_0", "right": "leaf_1", "on": "B",
                     "lsuffix": "_step0", "rsuffix": "_l1"},
                ]
                eval_func(
                    "Exp4c_Star_Selectivity", "Q_star",
                    {"num_tuples_N": 1_000, "n_B": n_B, "skew_z": 1.0},
                    tables, plan,
                )
                del center, leaves, tables
                gc.collect()

        run_single_experiment("Exp4c_Star_Selectivity", "Q_star", exp4c_logic)

    # =========================================================================
    # EXPERIMENT 5a-c: Line Path Queries (multi-way on X_1)
    # =========================================================================
    if hasattr(generator, "generate_acyclic_path_query"):

        def exp5a_logic(eval_func):
            for z in [0.0, 0.8, 1.2]:
                print(f"Running Exp5a_Line_Skew with z={z}...")
                path_relations = generator.generate_acyclic_path_query(
                    N=1_000, path_length=2,
                    domain_sizes=[500, 100, 500],
                    skew_factors=[z, z],
                )
                tables = {"R1": path_relations[0], "R2": path_relations[1]}
                plan = [{"left": "R1", "right": "R2", "on": "X_1",
                         "lsuffix": "_r1", "rsuffix": "_r2"}]
                eval_func(
                    "Exp5a_Line_Skew", "Q_line",
                    {"num_tuples_N": 1_000, "skew_z": z},
                    tables, plan,
                )
                del path_relations, tables
                gc.collect()

        run_single_experiment("Exp5a_Line_Skew", "Q_line", exp5a_logic)

        def exp5b_logic(eval_func):
            for N in [50, 150, 300]:
                print(f"Running Exp5b_Line_Scalability with N={N}...")
                path_relations = generator.generate_acyclic_path_query(
                    N=N, path_length=2,
                    domain_sizes=[500, 100, 500],
                    skew_factors=[1.0, 1.0],
                )
                tables = {"R1": path_relations[0], "R2": path_relations[1]}
                plan = [{"left": "R1", "right": "R2", "on": "X_1",
                         "lsuffix": "_r1", "rsuffix": "_r2"}]
                eval_func(
                    "Exp5b_Line_Scalability", "Q_line",
                    {"num_tuples_N": N, "skew_z": 1.0},
                    tables, plan,
                )
                del path_relations, tables
                gc.collect()

        run_single_experiment("Exp5b_Line_Scalability", "Q_line", exp5b_logic)

        def exp5c_logic(eval_func):
            for mid_domain in [30, 100, 400]:
                print(
                    f"Running Exp5c_Line_Selectivity with mid_domain={mid_domain}..."
                )
                path_relations = generator.generate_acyclic_path_query(
                    N=1_000, path_length=2,
                    domain_sizes=[500, mid_domain, 500],
                    skew_factors=[1.0, 1.0],
                )
                tables = {"R1": path_relations[0], "R2": path_relations[1]}
                plan = [{"left": "R1", "right": "R2", "on": "X_1",
                         "lsuffix": "_r1", "rsuffix": "_r2"}]
                eval_func(
                    "Exp5c_Line_Selectivity", "Q_line",
                    {"num_tuples_N": 1_000, "mid_domain_size": mid_domain,
                     "skew_z": 1.0},
                    tables, plan,
                )
                del path_relations, tables
                gc.collect()

        run_single_experiment("Exp5c_Line_Selectivity", "Q_line", exp5c_logic)

    # =========================================================================
    # EXPERIMENTS 6a-c: Triangle Query (Q_triangle - cyclic multi-way)
    # =========================================================================
    def generate_triangle_query(N=1_000, domain_size=100, skew_z=1.0, seed=42):
        np.random.seed(seed)

        if skew_z == 0.0:
            a_vals = np.random.randint(0, domain_size, size=N)
            b_vals = np.random.randint(0, domain_size, size=N)
            c_vals = np.random.randint(0, domain_size, size=N)
        else:
            a_param = max(1.01, 1.0 + skew_z)
            a_vals = (np.random.zipf(a=a_param, size=N) - 1) % domain_size
            b_vals = (np.random.zipf(a=a_param, size=N) - 1) % domain_size
            c_vals = (np.random.zipf(a=a_param, size=N) - 1) % domain_size

        triangles = pd.DataFrame({"A": a_vals, "B": b_vals, "C": c_vals})
        R = triangles[["A", "B"]].drop_duplicates().reset_index(drop=True)
        S = triangles[["B", "C"]].drop_duplicates().reset_index(drop=True)
        T = triangles[["C", "A"]].drop_duplicates().reset_index(drop=True)
        return {"R": R, "S": S, "T": T}

    def exp6a_logic(eval_func):
        for z in [0.0, 0.8, 1.2]:
            print(f"Running Exp6a_Triangle_Skew with z={z}...")
            tables = generate_triangle_query(N=1_000, domain_size=100, skew_z=z)
            eval_func(
                "Exp6a_Triangle_Skew", "Q_triangle",
                {"num_tuples_N": 1_000, "skew_z": z},
                tables, [],
            )
            del tables
            gc.collect()

    run_single_experiment("Exp6a_Triangle_Skew", "Q_triangle", exp6a_logic)

    def exp6b_logic(eval_func):
        for N in [100, 500, 1_000]:
            print(f"Running Exp6b_Triangle_Scalability with N={N}...")
            tables = generate_triangle_query(N=N, domain_size=100, skew_z=1.0)
            eval_func(
                "Exp6b_Triangle_Scalability", "Q_triangle",
                {"num_tuples_N": N, "skew_z": 1.0},
                tables, [],
            )
            del tables
            gc.collect()

    run_single_experiment("Exp6b_Triangle_Scalability", "Q_triangle", exp6b_logic)

    def exp6c_logic(eval_func):
        for domain_sz in [30, 100, 300]:
            print(
                f"Running Exp6c_Triangle_Selectivity with domain_size={domain_sz}..."
            )
            tables = generate_triangle_query(
                N=1_000, domain_size=domain_sz, skew_z=1.0
            )
            eval_func(
                "Exp6c_Triangle_Selectivity", "Q_triangle",
                {"num_tuples_N": 1_000, "domain_size": domain_sz},
                tables, [],
            )
            del tables
            gc.collect()

    run_single_experiment(
        "Exp6c_Triangle_Selectivity", "Q_triangle", exp6c_logic
    )

    print(
        "\nAll benchmark experiments (updated Leapfrog + Triangle) "
        "finished successfully!"
    )
    print(f" -> Individual CSVs and Reports saved inside: '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    run_comprehensive_benchmark()