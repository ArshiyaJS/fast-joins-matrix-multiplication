import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any, Optional

from fastjoins.encode import SharedKeyDictionary


# ==========================================================================
# 1. Binary Joins: row-id pairs -> joined DataFrame
# ==========================================================================
def decode_pairs(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    left_rows: np.ndarray,
    right_rows: np.ndarray,
    mapping: Dict[str, Any],
    lsuffix: str = '_left',
    rsuffix: str = '_right'
) -> pd.DataFrame:
    """
    Gathers payload columns for each (left_row, right_row) pair.
    Column naming follows pandas.merge: key columns shared by name appear once,
    and other colliding column names get lsuffix / rsuffix.
    """
    # --- Row ids from C++ index the NULL-filtered rows; map back to df positions ---
    left_pos = mapping["left_positions"][left_rows] if len(left_rows) else np.arange(0, dtype=np.int64)
    right_pos = mapping["right_positions"][right_rows] if len(right_rows) else np.arange(0, dtype=np.int64)

    left_keys: List[str] = mapping["left_keys"]
    right_keys: List[str] = mapping["right_keys"]
    shared_keys = {lk for lk, rk in zip(left_keys, right_keys) if lk == rk}

    # --- Handle Column Collisions ---
    left_cols = list(df1.columns)
    right_cols = [c for c in df2.columns if c not in shared_keys]
    colliding = set(left_cols) & set(right_cols)

    out: Dict[str, Any] = {}
    for c in left_cols:
        name = c + lsuffix if c in colliding else c
        out[name] = df1[c].to_numpy()[left_pos]
    for c in right_cols:
        name = c + rsuffix if c in colliding else c
        out[name] = df2[c].to_numpy()[right_pos]

    result = pd.DataFrame(out)
    # --- keep source dtypes for the empty case (pandas would make them object) ---
    if result.empty:
        for c in left_cols:
            name = c + lsuffix if c in colliding else c
            result[name] = result[name].astype(df1[c].dtype)
        for c in right_cols:
            name = c + rsuffix if c in colliding else c
            result[name] = result[name].astype(df2[c].dtype)
    return result


# ==========================================================================
# 2. Multi-Way Joins: bindings -> DataFrame (decoded through the dictionaries)
# ==========================================================================
def decode_bindings(
    columns: Dict[str, np.ndarray],
    column_order: List[str],
    dictionaries: Dict[str, Optional[SharedKeyDictionary]],
    multiplicity: Optional[np.ndarray] = None
) -> pd.DataFrame:
    """
    Turns per-variable int64 columns back into original values.
    Factorised results get a '_multiplicity' column, as in ZeroCopyLFTJEngine.
    """
    out: Dict[str, Any] = {}
    for var in column_order:
        codes = columns[var]
        dictionary = dictionaries.get(var)
        out[var] = dictionary.decode(codes) if dictionary is not None else codes
    if multiplicity is not None:
        out["_multiplicity"] = multiplicity
    return pd.DataFrame(out, columns=list(column_order) + (["_multiplicity"] if multiplicity is not None else []))
