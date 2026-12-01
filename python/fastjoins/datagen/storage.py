import os
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from typing import List, Dict, Any

from fastjoins.datagen.dataset import Dataset
from fastjoins.datagen.manifest import build_manifest

MANIFEST_FILE = "manifest.json"


# ==========================================================================
# 1. JSON helper (numpy scalars, tuples)
# ==========================================================================
def _to_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


# ==========================================================================
# 2. Save
# ==========================================================================
def save_dataset(dataset: Dataset, root: str, compute_output_size: bool = True) -> str:
    """
    Writes <root>/<name>/<table>.parquet and manifest.json.
    Parquet is written with fixed options and no index, so the same seed gives
    byte-identical files (on the same library versions).
    """
    folder = os.path.join(root, dataset.name)
    os.makedirs(folder, exist_ok=True)

    for table_name, df in dataset.tables.items():
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, os.path.join(folder, f"{table_name}.parquet"),
                       compression='zstd', write_statistics=True, use_dictionary=False)

    manifest = dataset.manifest or build_manifest(dataset, compute_output_size=compute_output_size)
    with open(os.path.join(folder, MANIFEST_FILE), 'w', encoding='utf-8') as f:
        json.dump(_to_json(manifest), f, indent=2, sort_keys=False)
        f.write("\n")
    return folder


# ==========================================================================
# 3. Load
# ==========================================================================
def load_dataset(folder: str) -> Dataset:
    """Reads a dataset folder back; every algorithm and both oracles read these bytes."""
    with open(os.path.join(folder, MANIFEST_FILE), encoding='utf-8') as f:
        manifest = json.load(f)
    table_names = sorted({rel['table'] for rel in manifest['query']})
    tables = {name: pq.read_table(os.path.join(folder, f"{name}.parquet")).to_pandas() for name in table_names}
    return Dataset(manifest['name'], manifest['shape'], tables, manifest['query'], manifest['plan'],
                   manifest['params'], manifest)


def list_datasets(root: str) -> List[str]:
    """Every dataset folder under root."""
    if not os.path.isdir(root):
        return []
    return sorted(os.path.join(root, d) for d in os.listdir(root)
                  if os.path.isfile(os.path.join(root, d, MANIFEST_FILE)))
