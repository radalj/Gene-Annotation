#!/usr/bin/env python3
"""
PCA dimensionality reduction on Parquet chunks with inline dtype fixing.
Reads each file once: fixes string->float32, scales, transforms, writes output.
No temp files. Parallel transformation after fitting on a sample.

Usage:
    python data_pca_runner.py /path/to/parquet_dir/ \
        --variance-threshold 0.90 \
        --sample-files 10 \
        --output-dir /path/to/output/ \
        --workers 4
"""

import os
import sys
import argparse
import random
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pickle
import gc
import json
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import pyarrow.parquet as pq

warnings.filterwarnings('ignore')

try:
    import config
    NUMERICAL_COLS   = list(getattr(config, 'NUMERICAL_COLS',   []))
    CATEGORICAL_COLS = list(getattr(config, 'CATEGORICAL_COLS', []))
except ImportError:
    sys.exit("ERROR: Could not import config.py — make sure it is on your PYTHONPATH.")

NA_STRINGS = {"NA", "na", "N/A", "n/a", ".", "", "nan", "NaN", "None", "none"}
METADATA_COLS = ['#Chrom', 'Pos', 'Ref']


# -----------------------------------------------------------------------
# FILE READING
# -----------------------------------------------------------------------

def load_file(filepath):
    """
    Read one Parquet file and return:
        X        – float32 numeric feature array (metadata excluded)
        meta     – DataFrame with #Chrom / Pos / Ref (or None)
        cat_data – int32 numpy array of encoded categoricals (or None)
        cat_cols – list of categorical column names
        """
    requested_cols = dict.fromkeys(NUMERICAL_COLS + CATEGORICAL_COLS + METADATA_COLS)
    available_cols = set(pq.ParquetFile(filepath).schema.names)
    needed_cols = [col for col in requested_cols if col in available_cols]
    table = pq.read_table(filepath, columns=needed_cols)
    df = table.to_pandas()
    # --- numerical features ---
    # Pos is listed in config.NUMERICAL_COLS for other workflows, but is genomic
    # metadata and must not drive PCA. Keep it in meta for the output instead.
    num_cols_present = [
        c for c in NUMERICAL_COLS
        if c in df.columns and c not in METADATA_COLS
    ]
    if not num_cols_present:
        return None, None, None, []

    X_df = df[num_cols_present].copy()
    for col in num_cols_present:
        if X_df[col].dtype == object:
            X_df[col] = pd.to_numeric(
                X_df[col].replace(list(NA_STRINGS), np.nan),
                errors='coerce'
            )
    X = X_df.to_numpy(dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    del X_df

    # --- metadata ---
    meta_present = [c for c in METADATA_COLS if c in df.columns]
    meta = df[meta_present].copy() if meta_present else None

    # --- categoricals ---
    cat_cols_present = [c for c in CATEGORICAL_COLS if c in df.columns
                        and c not in METADATA_COLS]
    cat_data = None
    if cat_cols_present:
        cat_df = df[cat_cols_present].copy()
        for col in cat_cols_present:
            if pd.api.types.is_numeric_dtype(cat_df[col]):
                cat_df[col] = cat_df[col].fillna(-1).astype(np.int32)
            else:
                cat_df[col] = pd.factorize(cat_df[col])[0].astype(np.int32)
        cat_data = cat_df.to_numpy(dtype=np.int32)
        del cat_df

    del df
    gc.collect()
    return X, meta, cat_data, cat_cols_present


# -----------------------------------------------------------------------
# PARALLEL TRANSFORM WORKER
# -----------------------------------------------------------------------

def transform_and_save(filepath, scaler, pca, output_dir):
    """
    Fix dtypes + scale + PCA transform + save — all in one pass.
    Returns (filename, status, error_msg).
    """
    try:
        X, meta, cat_data, cat_cols = load_file(filepath)

        if X is None or len(X) == 0:
            return (filepath.name, "skipped", None)

        X_pca = pca.transform(scaler.transform(X))
        del X

        # Assemble output DataFrame
        parts = []
        if meta is not None:
            parts.append(meta.reset_index(drop=True))
        if cat_data is not None and len(cat_cols):
            parts.append(pd.DataFrame(cat_data, columns=cat_cols))
        pc_cols = [f"PC{i+1}" for i in range(X_pca.shape[1])]
        parts.append(pd.DataFrame(X_pca, columns=pc_cols, dtype=np.float32))

        output_df = pd.concat(parts, axis=1)
        out_path = output_dir / (filepath.stem + "_pca.parquet")
        output_df.to_parquet(out_path, index=False)

        del X_pca, output_df, meta, cat_data
        gc.collect()
        return (filepath.name, "success", None)
    except Exception as e:
        return (filepath.name, "failed", str(e))


# -----------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fix dtypes + PCA in one pass. No temp files."
    )
    parser.add_argument("input_dir")
    parser.add_argument("--output-dir",         type=str,   default="./pca_output")
    parser.add_argument("--sample-files",        type=int,   default=10)
    parser.add_argument("--variance-threshold",  type=float, default=0.90)
    parser.add_argument("--max-components",      type=int,   default=None)
    parser.add_argument("--save-model",          action="store_true")
    parser.add_argument("--random-seed",         type=int,   default=42)
    parser.add_argument("--workers",             type=int,   default=None)
    args = parser.parse_args()

    if not (0.0 < args.variance_threshold <= 1.0):
        sys.exit("--variance-threshold must be between 0 and 1.")

    input_dir  = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.workers is None:
        cpu = mp.cpu_count()
        args.workers = min(4, cpu - 1) if cpu > 1 else 1  # conservative default
    else:
        args.workers = max(1, args.workers)

    parquet_files = sorted(input_dir.glob("*.parquet"))
    if not parquet_files:
        sys.exit(f"No *.parquet files found in {input_dir}")

    print(f"Found {len(parquet_files)} Parquet files.")
    print(f"config.NUMERICAL_COLS   : {len(NUMERICAL_COLS)} columns")
    print(f"config.CATEGORICAL_COLS : {len(CATEGORICAL_COLS)} columns")
    print(f"Workers for transform   : {args.workers}")

    random.seed(args.random_seed)
    n_sample = min(args.sample_files, len(parquet_files))
    sample_files = random.sample(parquet_files, n_sample)

    # ------------------------------------------------------------------
    # FIT: load sample, fix dtypes inline, fit scaler + PCA
    # ------------------------------------------------------------------
    print(f"\n--- FITTING on {n_sample} sample files ---")
    X_list = []
    for fp in sample_files:
        X, _, _, _ = load_file(fp)
        if X is not None and len(X) > 0:
            X_list.append(X)
        gc.collect()

    if not X_list:
        sys.exit("No usable data in sample files.")

    X_sample = np.vstack(X_list)
    del X_list
    gc.collect()
    print(f"Sample shape: {X_sample.shape}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sample)
    del X_sample
    gc.collect()

    pca_full = PCA()
    pca_full.fit(X_scaled)
    del X_scaled
    gc.collect()

    # Select number of components
    if args.max_components is not None:
        n_components = min(args.max_components, pca_full.n_components_)
    else:
        cumsum = np.cumsum(pca_full.explained_variance_ratio_)
        n_components = int(np.searchsorted(cumsum, args.variance_threshold)) + 1
        n_components = min(n_components, len(cumsum))

    # Trim PCA to selected components
    pca_full.components_             = pca_full.components_[:n_components]
    pca_full.explained_variance_     = pca_full.explained_variance_[:n_components]
    pca_full.explained_variance_ratio_ = pca_full.explained_variance_ratio_[:n_components]
    pca_full.n_components            = n_components

    total_var = float(np.sum(pca_full.explained_variance_ratio_))
    print(f"Selected {n_components} components  ({total_var:.4f} variance explained)")

    if args.save_model:
        model_path = output_dir / "pca_model.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump({'scaler': scaler, 'pca': pca_full}, f)
        print(f"Model saved to {model_path}")

    # ------------------------------------------------------------------
    # TRANSFORM: fix + scale + PCA all in one read per file
    # ------------------------------------------------------------------
    print(f"\n--- TRANSFORMING {len(parquet_files)} files ({args.workers} workers) ---")
    success_count = failed_count = 0
    total = len(parquet_files)

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(transform_and_save, fp, scaler, pca_full, output_dir): fp
            for fp in parquet_files
        }
        for future in as_completed(futures):
            fp = future_to_file = futures[future]
            try:
                fname, status, error = future.result()
                if status == "success":
                    success_count += 1
                elif status == "skipped":
                    pass
                else:
                    failed_count += 1
                    print(f"  FAILED {fname}: {error}")
            except Exception as e:
                failed_count += 1
                print(f"  UNEXPECTED ERROR {fp.name}: {e}")

            done = success_count + failed_count
            if done % 20 == 0 or done == total:
                print(f"  {done}/{total}  ({success_count} ok, {failed_count} failed)")

    print(f"\nTransformation complete — {success_count} succeeded, {failed_count} failed.")

    # Summary
    summary = {
        "input_dir":                  str(input_dir),
        "output_dir":                 str(output_dir),
        "n_sample_files":             n_sample,
        "variance_threshold":         args.variance_threshold,
        "n_components":               n_components,
        "total_explained_variance":   total_var,
        "explained_variance_ratio":   pca_full.explained_variance_ratio_.tolist(),
        "numerical_cols":             [c for c in NUMERICAL_COLS if c not in METADATA_COLS],
        "categorical_cols":           CATEGORICAL_COLS,
        "metadata_cols":              METADATA_COLS,
        "workers":                    args.workers,
        "successful_transforms":      success_count,
        "failed_transforms":          failed_count,
    }
    summary_path = output_dir / "pca_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {summary_path}")
    print("\nDone!")


if __name__ == "__main__":
    main()
