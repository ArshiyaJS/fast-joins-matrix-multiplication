"""
Shared correctness framework: oracles (DuckDB primary, pandas secondary),
canonical bag comparison, adapters for every algorithm under test, the generic
edge-case catalogues, the pairwise plan executor and the smoke runner.

Algorithm-specific tests live on each algorithm's branch in tests/cpp/test_<algo>.py.
"""
from fastjoins.testing.oracle import oracle_binary, oracle_multiway, OracleDisagreement
from fastjoins.testing.canonical import Bag, canonical_pairs
from fastjoins.testing.adapters import cpp_algorithms, python_baselines
from fastjoins.testing.edge_cases import binary_cases, multiway_cases

__all__ = [
    "oracle_binary", "oracle_multiway", "OracleDisagreement",
    "Bag", "canonical_pairs",
    "cpp_algorithms", "python_baselines",
    "binary_cases", "multiway_cases",
]
