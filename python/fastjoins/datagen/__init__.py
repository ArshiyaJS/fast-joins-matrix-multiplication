"""
Shared, seeded workload generator. Every algorithm and both oracles read the
same Parquet files.

    from fastjoins.datagen import generate, save_dataset, load_dataset
    ds = generate('triangle', N=10_000, n_B=100, z=1.2, density=1e-2, seed=7)
    folder = save_dataset(ds, 'data/generated')
"""
from fastjoins.datagen.dataset import Dataset
from fastjoins.datagen.shapes import generate, SHAPES, KEY_MODES
from fastjoins.datagen.legacy import legacy_dataset, legacy_catalogue, LEGACY_EXPERIMENTS
from fastjoins.datagen.manifest import build_manifest, exact_output_size
from fastjoins.datagen.storage import save_dataset, load_dataset, list_datasets
from fastjoins.datagen.catalogue import smoke_configs, smoke_catalogue

__all__ = [
    "Dataset", "generate", "SHAPES", "KEY_MODES",
    "legacy_dataset", "legacy_catalogue", "LEGACY_EXPERIMENTS",
    "build_manifest", "exact_output_size",
    "save_dataset", "load_dataset", "list_datasets",
    "smoke_configs", "smoke_catalogue",
]
