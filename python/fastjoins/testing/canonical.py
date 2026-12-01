import numpy as np
from typing import Dict, Tuple, Any, Iterable


# ==========================================================================
# 1. Canonical Values
# ==========================================================================
def canonical_value(v: Any) -> Any:
    """numpy scalars -> Python ints / strings, so bags from different engines compare equal."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        if float(v).is_integer():
            return int(v)
        return float(v)
    if isinstance(v, np.str_):
        return str(v)
    return v


def binding_key(values: Iterable[Any]) -> Tuple[Any, ...]:
    return tuple(canonical_value(v) for v in values)


# ==========================================================================
# 2. Binary Results: sorted (left_row, right_row) pairs
# ==========================================================================
def canonical_pairs(pairs: np.ndarray) -> np.ndarray:
    """Sorts pairs lexicographically so two bags compare with np.array_equal."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if len(pairs) == 0:
        return pairs
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    return pairs[order]


def pair_diff_summary(expected: np.ndarray, got: np.ndarray, limit: int = 5) -> str:
    """Human-readable difference between two canonical pair arrays."""
    exp = {tuple(p) for p in expected.tolist()}
    act = {tuple(p) for p in got.tolist()}
    missing = sorted(exp - act)[:limit]
    extra = sorted(act - exp)[:limit]
    return (f"expected {len(expected)} pairs, got {len(got)}; "
            f"missing e.g. {missing}; unexpected e.g. {extra}")


# ==========================================================================
# 3. Multi-Way Results: Bag (binding -> multiplicity)
# ==========================================================================
class Bag(dict):
    """A multiset of bindings. Equal bags mean equal results (counts alone are not enough)."""

    def total(self) -> int:
        return sum(self.values())

    def diff_summary(self, other: 'Bag', limit: int = 5) -> str:
        keys = set(self) | set(other)
        diffs = [(k, self.get(k, 0), other.get(k, 0)) for k in keys if self.get(k, 0) != other.get(k, 0)]
        diffs.sort(key=lambda d: repr(d[0]))
        shown = ", ".join(f"{k}: {a} vs {b}" for k, a, b in diffs[:limit])
        return f"{len(diffs)} bindings differ (e.g. {shown})"


def bag_from_rows(rows: Iterable[Tuple[Any, ...]], multiplicities: Iterable[int] = None) -> Bag:
    bag = Bag()
    if multiplicities is None:
        for r in rows:
            k = binding_key(r)
            bag[k] = bag.get(k, 0) + 1
    else:
        for r, m in zip(rows, multiplicities):
            k = binding_key(r)
            bag[k] = bag.get(k, 0) + int(m)
    return bag
