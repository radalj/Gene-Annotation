#!/usr/bin/env python3
"""Diagnose why MiniBatchKMeans predictions collapse into a single cluster.

Loads the saved model (for its numerical_cols/scaler) and inspects the first
N parquet chunks: NaN fraction per feature, how many rows become identical
after nan_to_num + scaling, and which cluster those "zeroed" rows fall into.

Usage:
    python inspect_chunks.py INPUT_DIR MODEL_PATH [--pattern GLOB] [--n-chunks N] [--sample-rows N]
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_PATTERN = "cleaned_data_chunk_*.parquet"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect parquet chunks for clustering NaN/collapse issues.")
    p.add_argument("input_dir", type=Path)
    p.add_argument("model_path", type=Path)
    p.add_argument("--pattern", default=DEFAULT_PATTERN)
    p.add_argument("--n-chunks", type=int, default=30, help="How many chunks to inspect (default: 30)")
    p.add_argument("--sample-rows", type=int, default=200_000,
                    help="Cap rows read per chunk for speed; None-like via 0 = all rows")
    return p.parse_args()


def load_model(model_path: Path):
    with model_path.open("rb") as f:
        model_data = pickle.load(f)
    kmeans = model_data["kmeans"]
    scaler_mean = np.asarray(model_data["scaler_mean"], dtype=np.float64)
    scaler_scale = np.asarray(model_data["scaler_scale"], dtype=np.float64)
    feature_columns = list(model_data["numerical_cols"])
    return kmeans, scaler_mean, scaler_scale, feature_columns


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    model_path = args.model_path.expanduser().resolve()

    kmeans, scaler_mean, scaler_scale, feature_columns = load_model(model_path)
    print(f"Model: {model_path}")
    print(f"n_features={len(feature_columns)}  n_clusters={kmeans.n_clusters}")

    # Sanity check on centroid separation
    centers = kmeans.cluster_centers_
    dists = []
    for i in range(min(len(centers), 50)):
        for j in range(i + 1, min(len(centers), 50)):
            dists.append(np.linalg.norm(centers[i] - centers[j]))
    if dists:
        print(f"Centroid pairwise dist (first 50 clusters): min={min(dists):.4g} "
              f"mean={np.mean(dists):.4g} max={max(dists):.4g}")

    # Which cluster does the all-zero (post nan_to_num, pre-scale) vector fall into?
    zero_features = np.zeros((1, len(feature_columns)))
    zero_scaled = (zero_features - scaler_mean) / scaler_scale
    zero_cluster = kmeans.predict(zero_scaled)[0]
    print(f"All-NaN row (zeroed -> scaled) would be assigned to cluster: {zero_cluster}")
    print()

    source_files = sorted(p for p in input_dir.glob(args.pattern) if p.is_file())
    if not source_files:
        raise FileNotFoundError(f"No files matching {args.pattern!r} in {input_dir}")
    source_files = source_files[: args.n_chunks]

    missing_cols_reported = False
    for idx, path in enumerate(source_files, 1):
        print("=" * 70)
        print(f"[{idx}/{len(source_files)}] {path.name}")
        df = pd.read_parquet(path)
        if args.sample_rows and len(df) > args.sample_rows:
            df = df.sample(n=args.sample_rows, random_state=0)
        print(f"  rows loaded (sampled): {len(df):,}  total columns: {len(df.columns)}")

        missing = [c for c in feature_columns if c not in df.columns]
        if missing:
            missing_cols_reported = True
            print(f"  MISSING {len(missing)} model feature columns: {missing[:10]}"
                  f"{' ...' if len(missing) > 10 else ''}")
            continue

        raw = df.loc[:, feature_columns].to_numpy(dtype=np.float64, copy=True)

        # NaN / inf fraction per column, worst offenders first
        nan_frac = np.isnan(raw).mean(axis=0)
        inf_frac = np.isinf(raw).mean(axis=0)
        bad_frac = nan_frac + inf_frac
        order = np.argsort(-bad_frac)
        print("  Top 10 columns by NaN+Inf fraction:")
        for k in order[:10]:
            if bad_frac[k] > 0:
                print(f"    {feature_columns[k]:<30} nan={nan_frac[k]:.3f} inf={inf_frac[k]:.3f}")
        print(f"  Overall mean NaN fraction across features: {nan_frac.mean():.4f}")
        print(f"  Rows with >=50% NaN features: {(np.isnan(raw).mean(axis=1) >= 0.5).mean():.4f}")
        print(f"  Rows fully NaN (all features): {(np.isnan(raw).mean(axis=1) == 1.0).mean():.4f}")

        features = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

        for i, feature in enumerate(features):
            #Print scaler mean and std for each feature
            print(f"  Feature {feature_columns[i]}: mean={scaler_mean[i]:.4f}, std={scaler_scale[i]:.4f}")

        n_unique = np.unique(features, axis=0).shape[0]
        print(f"  Unique feature-vectors after nan_to_num: {n_unique:,} / {features.shape[0]:,}")

        scaled = (features - scaler_mean) / scaler_scale
        preds = kmeans.predict(scaled)
        vals, counts = np.unique(preds, return_counts=True)
        top = np.argsort(-counts)[:5]
        print(f"  Clusters used in this chunk: {len(vals)} / {kmeans.n_clusters}")
        print("  Top 5 clusters (sampled rows):")
        for t in top:
            print(f"    cluster {vals[t]:>4}: {counts[t]:,} rows ({counts[t] / len(preds):.2%})")

        # How many rows map to the "zero vector" exactly (post nan_to_num)?
        zero_row_mask = (features == 0).all(axis=1)
        if zero_row_mask.any():
            zc = kmeans.predict(scaled[zero_row_mask][:1])[0]
            print(f"  Rows that are exactly all-zero after nan_to_num: {zero_row_mask.sum():,} "
                  f"({zero_row_mask.mean():.2%}) -> cluster {zc}")
        print()

    if missing_cols_reported:
        print("NOTE: some chunks are missing model feature columns entirely — "
              "that alone would break prediction for those chunks.")


if __name__ == "__main__":
    main()