"""
fast-joins: C++ join baselines driven from Python.

    from fastjoins import run
    result, diagnostics = run('simple_hash', [R, S], {'on': 'B'}, mode='count')
"""
from fastjoins._fjcore import OutputTooLarge
from fastjoins.api import run, join, list_algorithms, build_info

__all__ = ["run", "join", "list_algorithms", "build_info", "OutputTooLarge"]
