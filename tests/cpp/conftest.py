# tests/cpp/conftest.py
# Shared fixtures for the correctness framework. Every test that takes
# `binary_algo` or `multiway_algo` runs once per algorithm under test:
#   - every registered C++ algorithm (picked up from the registry automatically)
#   - the current Python baselines (gate G2: proves the tests themselves are right)
#
#   pytest tests/cpp                         all algorithms
#   pytest tests/cpp --family cpp            C++ only
#   pytest tests/cpp --algos simple_hash     one algorithm (comma-separated list)
import os
import datetime
import pytest

from fastjoins.testing.adapters import cpp_algorithms, python_baselines

REPORT_DIR = os.path.join('results', 'testing')
REPORT_FILE = os.path.join(REPORT_DIR, 'correctness_report.txt')


def pytest_addoption(parser):
    parser.addoption("--family", default="all", choices=["all", "cpp", "python"],
                     help="which algorithms to test")
    parser.addoption("--algos", default="", help="comma-separated algorithm names (default: all)")


def _selected(config):
    family = config.getoption("--family")
    names = [n for n in config.getoption("--algos").split(",") if n]
    cpp_bin, cpp_multi = cpp_algorithms(include_debug=True)
    py_bin, py_multi = python_baselines()
    binary, multiway = [], []
    if family in ("all", "cpp"):
        binary += cpp_bin
        multiway += cpp_multi
    if family in ("all", "python"):
        binary += py_bin
        multiway += py_multi
    if names:
        binary = [a for a in binary if a.name in names]
        multiway = [a for a in multiway if a.name in names]
    return binary, multiway


def pytest_generate_tests(metafunc):
    binary, multiway = _selected(metafunc.config)
    if "binary_algo" in metafunc.fixturenames:
        metafunc.parametrize("binary_algo", binary, ids=[a.name for a in binary])
    if "multiway_algo" in metafunc.fixturenames:
        metafunc.parametrize("multiway_algo", multiway, ids=[a.name for a in multiway])


# ==========================================================================
# Text Report (one entry per test, like test_execution_report.txt)
# ==========================================================================
def pytest_sessionstart(session):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("============================================================\n")
        f.write("        FAST-JOINS C++ CORRECTNESS REPORT (cpp/testing)      \n")
        f.write("============================================================\n")
        f.write(f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}\n\n")


def pytest_runtest_logreport(report):
    if report.when != "call" and not (report.when == "setup" and report.outcome != "passed"):
        return
    status = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}[report.outcome]
    reason = ""
    if report.outcome == "skipped" and isinstance(report.longrepr, tuple):
        reason = report.longrepr[2]
    elif report.outcome == "failed":
        reason = str(report.longrepr).strip().splitlines()[-1][:300]
    with open(REPORT_FILE, "a", encoding="utf-8") as f:
        f.write(f"{status:<5} {report.nodeid}")
        f.write(f"\n      {reason}\n" if reason else "\n")


def skip_unless_supported(reason):
    if reason:
        pytest.skip(reason)
