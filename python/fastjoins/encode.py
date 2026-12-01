import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any, Optional

INT64_MIN = np.iinfo(np.int64).min
INT64_MAX = np.iinfo(np.int64).max


# ==========================================================================
# 1. Column Classification
# ==========================================================================
def _is_numeric_key(series: pd.Series) -> bool:
    """
    True if the column can be cast to int64 directly (ints, bools, integral floats).
    Strings, categoricals and mixed objects are dictionary-encoded instead.
    """
    if isinstance(series.dtype, pd.CategoricalDtype):
        return False
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_integer_dtype(series):
        return True
    if pd.api.types.is_float_dtype(series):
        return True
    if series.dtype == object:
        non_null = series.dropna()
        return len(non_null) > 0 and all(
            isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in non_null
        )
    return False


# ==========================================================================
# 2. Numeric Cast (int64, reject fractional floats)
# ==========================================================================
def _cast_to_int64(series: pd.Series, column_name: str) -> np.ndarray:
    """
    Casts a NULL-free numeric column to a C-contiguous int64 array.
    """
    if pd.api.types.is_float_dtype(series):
        values = series.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"key column '{column_name}' contains inf")
        if np.any(values != np.floor(values)):
            raise ValueError(f"key column '{column_name}' has fractional float values; join keys must be integral")
        # --- floats can only hold integers exactly up to 2^53 ---
        if np.any(np.abs(values) > 2 ** 53):
            raise ValueError(f"key column '{column_name}' has float values beyond 2^53 that are not exact integers")
        return np.ascontiguousarray(values.astype(np.int64))

    if pd.api.types.is_unsigned_integer_dtype(series) and len(series) > 0:
        if int(series.max()) > INT64_MAX:
            raise ValueError(f"key column '{column_name}' has uint64 values above INT64_MAX")

    if series.dtype == object:
        values = [int(v) for v in series]
        if any(v < INT64_MIN or v > INT64_MAX for v in values):
            raise ValueError(f"key column '{column_name}' has values outside the int64 range")
        return np.ascontiguousarray(np.asarray(values, dtype=np.int64))

    return np.ascontiguousarray(series.to_numpy(dtype=np.int64))


# ==========================================================================
# 3. Shared Dictionary Encoding (strings / categoricals)
# ==========================================================================
class SharedKeyDictionary:
    """
    One dictionary per join variable, shared by every relation that uses it,
    so equal strings on both sides get the same int64 code.
    """
    def __init__(self):
        self.code_of: Dict[Any, int] = {}
        self.values: List[Any] = []

    def encode(self, series: pd.Series) -> np.ndarray:
        codes = np.empty(len(series), dtype=np.int64)
        for i, v in enumerate(series.tolist()):
            code = self.code_of.get(v)
            if code is None:
                code = len(self.values)
                self.code_of[v] = code
                self.values.append(v)
            codes[i] = code
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        lookup = np.asarray(self.values, dtype=object)
        return lookup[codes] if len(codes) else np.asarray([], dtype=object)


# ==========================================================================
# 4. NULL Filtering
# ==========================================================================
def drop_null_keys(df: pd.DataFrame, key_columns: List[str]) -> Tuple[np.ndarray, int]:
    """
    Returns the positions of rows whose key columns are all non-NULL, and the
    number of rows dropped. NULL never equals NULL in an inner join.
    """
    if len(df) == 0:
        return np.arange(0, dtype=np.int64), 0
    mask = np.ones(len(df), dtype=bool)
    for col in key_columns:
        mask &= df[col].notna().to_numpy()
    kept = np.flatnonzero(mask).astype(np.int64)
    return kept, int(len(df) - len(kept))


# ==========================================================================
# 5. Encode a Group of Columns that Must Compare Equal
# ==========================================================================
def encode_variable(columns: List[Tuple[str, pd.Series]]) -> Tuple[List[np.ndarray], Optional[SharedKeyDictionary]]:
    """
    Encodes every column bound to one join variable with the same rule:
    all numeric -> int64 cast; all non-numeric -> one shared dictionary.
    Mixing numbers and strings in one variable is rejected.
    """
    numeric_flags = [_is_numeric_key(s) for _, s in columns if len(s) > 0]

    if numeric_flags and all(numeric_flags):
        return [_cast_to_int64(s, name) for name, s in columns], None

    if numeric_flags and any(numeric_flags):
        names = [name for name, _ in columns]
        raise ValueError(f"join columns {names} mix numeric and non-numeric types")

    dictionary = SharedKeyDictionary()
    encoded = []
    for name, s in columns:
        if isinstance(s.dtype, pd.CategoricalDtype):
            s = s.astype(object)
        encoded.append(np.ascontiguousarray(dictionary.encode(s)))
    return encoded, dictionary


# ==========================================================================
# 6. Binary Join Encoding
# ==========================================================================
def _as_list(on: Any) -> List[str]:
    return [on] if isinstance(on, str) else list(on)


def encode_binary(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    left_on: Any,
    right_on: Any
) -> Tuple[List[Dict], Dict]:
    """
    Turns two DataFrames into the relation specs _fjcore.run expects.
    Only key columns are passed to C++; payloads stay in pandas.
    """
    left_keys = _as_list(left_on)
    right_keys = _as_list(right_on)

    if len(left_keys) != len(right_keys) or not left_keys:
        raise ValueError("left_on and right_on must name the same number of key columns")
    for k in left_keys:
        if k not in df1.columns:
            raise ValueError(f"left relation has no column '{k}'")
    for k in right_keys:
        if k not in df2.columns:
            raise ValueError(f"right relation has no column '{k}'")

    # --- NULL Filtering ---
    left_positions, left_dropped = drop_null_keys(df1, left_keys)
    right_positions, right_dropped = drop_null_keys(df2, right_keys)
    left_kept = df1.iloc[left_positions]
    right_kept = df2.iloc[right_positions]

    # --- Encode each key pair with a shared rule / dictionary ---
    left_columns: Dict[str, np.ndarray] = {}
    right_columns: Dict[str, np.ndarray] = {}
    dictionaries: Dict[str, Optional[SharedKeyDictionary]] = {}
    for i, (lk, rk) in enumerate(zip(left_keys, right_keys)):
        (left_arr, right_arr), dictionary = encode_variable([(lk, left_kept[lk]), (rk, right_kept[rk])])
        left_columns[f"k{i}"] = left_arr
        right_columns[f"k{i}"] = right_arr
        dictionaries[f"k{i}"] = dictionary

    relations = [
        {"name": "left", "columns": left_columns},
        {"name": "right", "columns": right_columns},
    ]
    mapping = {
        "left_positions": left_positions,
        "right_positions": right_positions,
        "left_keys": left_keys,
        "right_keys": right_keys,
        "dictionaries": dictionaries,
        "null_rows_dropped": left_dropped + right_dropped,
    }
    return relations, mapping


# ==========================================================================
# 7. Multi-Way Join Encoding (query = [{'name', 'attrs', 'table'}, ...])
# ==========================================================================
def encode_multiway(query: List[Dict[str, Any]]) -> Tuple[List[Dict], Dict]:
    """
    Encodes a multi-way query in the same format as ZeroCopyLFTJEngine.
    Column names become variable names; each variable gets one shared encoding.
    """
    kept_tables = []
    null_rows_dropped = 0
    for rel in query:
        df = rel["table"]
        attrs = list(rel["attrs"])
        for a in attrs:
            if a not in df.columns:
                raise ValueError(f"relation '{rel['name']}' has no column '{a}'")
        if len(set(attrs)) != len(attrs):
            raise ValueError(f"relation '{rel['name']}' repeats an attribute")
        positions, dropped = drop_null_keys(df, attrs)
        null_rows_dropped += dropped
        kept_tables.append(df.iloc[positions])

    # --- Group columns by variable ---
    by_variable: Dict[str, List[Tuple[int, pd.Series]]] = {}
    for r, rel in enumerate(query):
        for a in rel["attrs"]:
            by_variable.setdefault(a, []).append((r, kept_tables[r][a]))

    encoded_columns: List[Dict[str, np.ndarray]] = [{} for _ in query]
    dictionaries: Dict[str, Optional[SharedKeyDictionary]] = {}
    for var, cols in by_variable.items():
        arrays, dictionary = encode_variable([(var, s) for _, s in cols])
        dictionaries[var] = dictionary
        for (r, _), arr in zip(cols, arrays):
            encoded_columns[r][var] = arr

    relations = [
        {"name": rel["name"], "columns": {a: encoded_columns[r][a] for a in rel["attrs"]}}
        for r, rel in enumerate(query)
    ]
    mapping = {
        "dictionaries": dictionaries,
        "null_rows_dropped": null_rows_dropped,
    }
    return relations, mapping
