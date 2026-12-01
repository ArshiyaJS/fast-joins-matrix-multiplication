import argparse
import os
import time

from fastjoins.datagen.legacy import legacy_catalogue
from fastjoins.datagen.catalogue import smoke_configs
from fastjoins.datagen.shapes import generate
from fastjoins.datagen.storage import save_dataset

# ==========================================================================
# Command Line: python -m fastjoins.datagen --catalogue smoke --out data/generated
# ==========================================================================


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate seeded Parquet workloads with manifests.")
    parser.add_argument('--catalogue', choices=['legacy', 'smoke'], required=True)
    parser.add_argument('--out', default=os.path.join('data', 'generated'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-output-size', action='store_true', help="skip the DuckDB exact output count")
    args = parser.parse_args()

    root = os.path.join(args.out, args.catalogue)
    os.makedirs(root, exist_ok=True)
    t_start = time.perf_counter()

    if args.catalogue == 'legacy':
        datasets = legacy_catalogue()
        for ds in datasets:
            folder = save_dataset(ds, root, compute_output_size=not args.no_output_size)
            print(f"  {os.path.basename(folder)}  output_size={ds.manifest.get('output_size')}")
        count = len(datasets)
    else:
        configs = smoke_configs(args.seed)
        for cfg in configs:
            ds = generate(**cfg)
            folder = save_dataset(ds, root, compute_output_size=not args.no_output_size)
            print(f"  {os.path.basename(folder)}  output_size={ds.manifest.get('output_size')}")
        count = len(configs)

    print(f"Wrote {count} datasets to {root} in {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
