#!/usr/bin/env python3
"""
One-time conversion: re-save Parquet files with proper numeric dtypes.
Uses config.CLINVAR_NUMERICAL_COLS as the authoritative list of columns to cast to float32.
Missing values ("NA", ".", etc.) are replaced with 0.

Usage:
    python fix_parquet_dtypes.py /path/to/parquet_dir/ --output-dir /path/to/fixed/ --workers 8
"""

import sys
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import gc

try:
    import config
    NUMERICAL_COLS = config.CLINVAR_NUMERICAL_COLS
except ImportError:
    sys.exit("ERROR: Could not import config. Make sure config.py is on your PYTHONPATH.")
except AttributeError:
    sys.exit("ERROR: config.py exists but has no CLINVAR_NUMERICAL_COLS attribute.")

NA_STRINGS = {"NA", "na", "N/A", "n/a", ".", "", "nan", "NaN", "None", "none"}


def fix_file(filepath, output_dir, numeric_cols):
    try:
        df = pd.read_parquet(filepath)
        cols_to_convert = [c for c in numeric_cols if c in df.columns]
        missing_cols = [c for c in numeric_cols if c not in df.columns]

        for col in cols_to_convert:
            if df[col].dtype == object:
                df[col] = pd.to_numeric(
                    df[col].replace(list(NA_STRINGS), np.nan),
                    errors='coerce'
                ).fillna(0).astype(np.float32)
            else:
                df[col] = df[col].fillna(0).astype(np.float32)

        out_path = output_dir / filepath.name
        df.to_parquet(out_path, index=False)
        del df
        gc.collect()
        return (filepath.name, "success", missing_cols)
    except Exception as e:
        return (filepath.name, "failed", str(e))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--preview-only", action="store_true",
                        help="Show what would be converted without writing files.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if args.workers is None:
        cpu = mp.cpu_count()
        args.workers = min(32, cpu - 1) if cpu > 1 else 1

    files = list(input_dir.glob("*.parquet"))
    if not files:
        sys.exit(f"No .parquet files in {input_dir}")

    print(f"Found {len(files)} files.")
    print(f"config.CLINVAR_NUMERICAL_COLS has {len(NUMERICAL_COLS)} columns.\n")

    # Preview against first file
    df_peek = pd.read_parquet(files[0])
    present = [c for c in NUMERICAL_COLS if c in df_peek.columns]
    absent  = [c for c in NUMERICAL_COLS if c not in df_peek.columns]

    print(f"  Columns in config AND in file : {len(present)}  (these will be cast to float32)")
    print(f"  Columns in config but MISSING : {len(absent)}")
    if absent:
        for c in absent:
            print(f"    {c}")

    # Sanity-check a few values
    print(f"\n  Sample values from first file (first 5 config columns):")
    for col in present[:5]:
        sample = df_peek[col].dropna().head(3).tolist()
        print(f"    '{col}' dtype={df_peek[col].dtype}  sample={sample}")

    del df_peek
    gc.collect()

    if args.preview_only:
        print("\n--preview-only: no files written.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nConverting {len(files)} files with {args.workers} workers -> {output_dir}\n")

    success, failed = 0, 0
    total = len(files)
    warned_missing = set()

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(fix_file, fp, output_dir, NUMERICAL_COLS): fp
            for fp in files
        }
        for future in as_completed(futures):
            fname, status, extra = future.result()
            if status == "success":
                success += 1
                # Warn once per missing column across all files
                for col in extra:
                    if col not in warned_missing:
                        print(f"  WARNING: column '{col}' from config not found in {fname}")
                        warned_missing.add(col)
            else:
                failed += 1
                print(f"  FAILED {fname}: {extra}")
            done = success + failed
            if done % 20 == 0 or done == total:
                print(f"  {done}/{total}  ({success} ok, {failed} failed)")

    print(f"\nDone. {success} converted, {failed} failed.")
    print(f"Now run data_pca_runner.py pointing at: {output_dir}")


if __name__ == "__main__":
    main()
