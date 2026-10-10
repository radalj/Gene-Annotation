#!/usr/bin/env python3
"""Diagnose why MiniBatchKMeans predictions collapse into a single cluster.

This script checks:
1. If data is properly normalized (mean=0, std=1 after scaling)
2. If features have enough variance
3. If clusters are well-separated in the model
4. What happens when you scale the data
5. The distribution of predictions
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

DEFAULT_PATTERN = "cleaned_data_chunk_*.parquet"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Diagnose why clustering collapses to one cluster."
    )
    p.add_argument("input_dir", type=Path, help="Directory containing parquet chunks")
    p.add_argument("model_path", type=Path, help="Saved MiniBatchKMeans .pkl model")
    p.add_argument(
        "--pattern",
        default=DEFAULT_PATTERN,
        help=f"Input parquet glob (default: {DEFAULT_PATTERN!r})",
    )
    p.add_argument(
        "--n-chunks",
        type=int,
        default=3,
        help="Number of chunks to inspect (default: 3)",
    )
    p.add_argument(
        "--sample-rows",
        type=int,
        default=50000,
        help="Rows to sample per chunk (default: 50000)",
    )
    return p.parse_args()


def load_model(model_path: Path):
    """Load the saved model and extract all components."""
    with model_path.open("rb") as f:
        model_data = pickle.load(f)
    
    # Extract components
    kmeans = model_data["kmeans"]
    scaler_mean = np.asarray(model_data["scaler_mean"], dtype=np.float64)
    scaler_scale = np.asarray(model_data["scaler_scale"], dtype=np.float64)
    feature_columns = list(model_data.get("numerical_cols", []))
    #drop pos column
    pos_index = feature_columns.index("Pos") if "Pos" in feature_columns else None
    if pos_index is not None:
        feature_columns.pop(pos_index)
        scaler_mean = np.delete(scaler_mean, pos_index)
        scaler_scale = np.delete(scaler_scale, pos_index)
    print(f"Feature columns loaded: {feature_columns}")
    
    if not feature_columns:
        raise ValueError("Model missing numerical_cols")
    
    # Check if we have cluster centers
    if not hasattr(kmeans, 'cluster_centers_'):
        raise ValueError("KMeans model doesn't have cluster_centers_")
    
    return kmeans, scaler_mean, scaler_scale, feature_columns


def analyze_features(df: pd.DataFrame, feature_columns: list[str], 
                     scaler_mean: np.ndarray, scaler_scale: np.ndarray) -> dict:
    """Comprehensive analysis of features and clustering behavior."""
    
    # Check for missing columns
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        return {"error": f"Missing {len(missing)} columns: {missing[:5]}"}
    
    # Extract features
    raw = df.loc[:, feature_columns].to_numpy(dtype=np.float64, copy=True)
    
    # Statistics of raw data
    raw_mean = np.nanmean(raw, axis=0)
    raw_std = np.nanstd(raw, axis=0)
    raw_nan_frac = np.isnan(raw).mean(axis=0)
    raw_inf_frac = np.isinf(raw).mean(axis=0)
    
    # Clean data (replace NaN/Inf with 0)
    cleaned = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Apply the model's scaler
    scaled = (cleaned - scaler_mean) / scaler_scale
    
    # Check if any features are constant (variance=0)
    constant_features = np.where(scaler_scale == 0)[0]
    constant_scaled = np.where(np.std(scaled, axis=0) == 0)[0]
    
    # Statistics of scaled data
    scaled_mean = np.mean(scaled, axis=0)
    scaled_std = np.std(scaled, axis=0)
    scaled_min = np.min(scaled, axis=0)
    scaled_max = np.max(scaled, axis=0)
    
    # Check for extreme outliers
    outlier_threshold = 5
    outliers_per_feature = np.mean(np.abs(scaled) > outlier_threshold, axis=0)
    
    # Check if scaled data is properly normalized
    mean_deviation = np.abs(scaled_mean).mean()
    std_deviation = np.abs(scaled_std - 1.0).mean()
    
    return {
        "n_rows": len(df),
        "n_features": len(feature_columns),
        "raw": {
            "mean": raw_mean,
            "std": raw_std,
            "nan_frac": raw_nan_frac,
            "inf_frac": raw_inf_frac,
        },
        "scaled": {
            "mean": scaled_mean,
            "std": scaled_std,
            "min": scaled_min,
            "max": scaled_max,
            "constant_features": constant_scaled,
            "outlier_fraction": outliers_per_feature,
        },
        "summary": {
            "mean_abs_deviation_from_zero": mean_deviation,
            "mean_abs_deviation_from_one": std_deviation,
            "mean_nan_fraction": raw_nan_frac.mean(),
            "mean_raw_mean": raw_mean.mean(),        # ADD THIS
            "mean_raw_std": raw_std.mean(),          # ADD THIS
            "mean_scaled_mean": scaled_mean.mean(),  # ADD THIS
            "mean_scaled_std": scaled_std.mean(),    # ADD THIS
            "constant_features_raw": len(constant_features),
            "constant_features_scaled": len(constant_scaled),
            "mean_outlier_fraction": outliers_per_feature.mean(),
        }
    }


def analyze_clusters(kmeans, scaled_data: np.ndarray) -> dict:
    """Analyze cluster assignments and separation."""
    
    # Get predictions
    predictions = kmeans.predict(scaled_data)
    
    # Count assignments
    unique, counts = np.unique(predictions, return_counts=True)
    n_clusters_used = len(unique)
    
    # Check if all in one cluster
    all_same = n_clusters_used == 1
    
    # Get cluster centers
    centers = kmeans.cluster_centers_
    
    # For each point, calculate distance to its assigned cluster center
    distances_to_center = np.zeros(len(scaled_data))
    for i, pred in enumerate(predictions):
        distances_to_center[i] = np.linalg.norm(scaled_data[i] - centers[pred])
    
    # Calculate distance between cluster centers
    center_distances = cdist(centers, centers)
    # Remove diagonal (distance to self)
    np.fill_diagonal(center_distances, np.inf)
    min_center_distance = np.min(center_distances) if len(centers) > 1 else 0
    
    return {
        "predictions": predictions,
        "unique_clusters": unique,
        "counts": counts,
        "n_clusters_used": n_clusters_used,
        "all_same": all_same,
        "dominant_cluster": unique[np.argmax(counts)] if len(counts) > 0 else -1,
        "dominant_fraction": np.max(counts) / len(predictions) if len(counts) > 0 else 0,
        "distances_to_center": {
            "mean": np.mean(distances_to_center),
            "std": np.std(distances_to_center),
            "min": np.min(distances_to_center),
            "max": np.max(distances_to_center),
        },
        "min_center_distance": min_center_distance,
        "n_clusters_total": len(centers),
    }


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    model_path = args.model_path.expanduser().resolve()
    
    # Load model
    print("Loading model...")
    kmeans, scaler_mean, scaler_scale, feature_columns = load_model(model_path)
    
    print(f"\n{'='*80}")
    print(f"MODEL INFORMATION")
    print(f"{'='*80}")
    print(f"Model path: {model_path}")
    print(f"Number of features: {len(feature_columns):,}")
    print(f"Number of clusters: {kmeans.n_clusters}")
    print(f"Scaler mean shape: {scaler_mean.shape}")
    print(f"Scaler scale shape: {scaler_scale.shape}")
    
    # Check for zero scales
    zero_scale_count = np.sum(scaler_scale == 0)
    if zero_scale_count > 0:
        print(f"⚠️ WARNING: {zero_scale_count} features have zero scale (constant features)")
        zero_features = [feature_columns[i] for i in np.where(scaler_scale == 0)[0]]
        print(f"   First 10: {zero_features[:10]}")
    
    # Check cluster centers
    centers = kmeans.cluster_centers_
    print(f"\nCluster centers shape: {centers.shape}")
    
    # Check center separation
    if len(centers) > 1:
        center_distances = cdist(centers, centers)
        np.fill_diagonal(center_distances, np.inf)
        min_dist = np.min(center_distances)
        max_dist = np.max(center_distances[center_distances != np.inf])
        mean_dist = np.mean(center_distances[center_distances != np.inf])
        print(f"Center distances: min={min_dist:.4f}, mean={mean_dist:.4f}, max={max_dist:.4f}")
        
        if min_dist < 0.01:
            print(f"⚠️ WARNING: Some cluster centers are extremely close (min distance {min_dist:.6f})")
            print("   This means clusters are not well-separated")
    
    # Find source files
    source_files = sorted(p for p in input_dir.glob(args.pattern) if p.is_file())
    if not source_files:
        raise FileNotFoundError(f"No files matching {args.pattern!r} in {input_dir}")
    
    source_files = source_files[:args.n_chunks]
    print(f"\nAnalyzing {len(source_files)} chunks...")
    
    all_results = []
    
    for idx, path in enumerate(source_files, 1):
        print(f"\n{'='*80}")
        print(f"CHUNK {idx}/{len(source_files)}: {path.name}")
        print(f"{'='*80}")
        
        # Read and sample
        df = pd.read_parquet(path)
        if args.sample_rows and len(df) > args.sample_rows:
            df = df.sample(n=args.sample_rows, random_state=42)
        print(f"Rows: {len(df):,}")
        
        # Analyze features
        feature_analysis = analyze_features(df, feature_columns, scaler_mean, scaler_scale)
        
        if "error" in feature_analysis:
            print(f"ERROR: {feature_analysis['error']}")
            continue
        
        s = feature_analysis["summary"]
        print(f"\nFeature Statistics:")
        print(f"  Raw Mean (avg across features): {s['mean_raw_mean']:.4f}")
        print(f"  Raw Std (avg across features): {s['mean_raw_std']:.4f}")
        print(f"  Scaled Mean (avg): {s['mean_scaled_mean']:.4f}")
        print(f"  Scaled Std (avg): {s['mean_scaled_std']:.4f}")
        print(f"  Mean abs deviation from 0: {s['mean_abs_deviation_from_zero']:.4f}")
        print(f"  Mean abs deviation from 1: {s['mean_abs_deviation_from_one']:.4f}")
        print(f"  Mean NaN fraction: {s['mean_nan_fraction']:.4f}")
        print(f"  Constant features (raw/scaled): {s['constant_features_raw']} / {s['constant_features_scaled']}")
        print(f"  Mean outlier fraction (>5 std): {s['mean_outlier_fraction']:.2%}")
        
        # Check if data is properly normalized
        if s['mean_abs_deviation_from_zero'] > 0.1 or s['mean_abs_deviation_from_one'] > 0.1:
            print(f"\n⚠️ WARNING: Data may not be properly normalized!")
            print(f"   Mean deviation from 0: {s['mean_abs_deviation_from_zero']:.4f} (should be < 0.1)")
            print(f"   Mean deviation from 1: {s['mean_abs_deviation_from_one']:.4f} (should be < 0.1)")
        
        # Extract scaled data for clustering analysis
        raw = df.loc[:, feature_columns].to_numpy(dtype=np.float64, copy=True)
        cleaned = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        scaled = (cleaned - scaler_mean) / scaler_scale
        
        # Analyze clusters
        cluster_analysis = analyze_clusters(kmeans, scaled)
        
        print(f"\nClustering Results:")
        print(f"  Total clusters in model: {cluster_analysis['n_clusters_total']}")
        print(f"  Clusters used: {cluster_analysis['n_clusters_used']}")
        
        if cluster_analysis['all_same']:
            print(f"  ❌ ALL DATA ASSIGNED TO ONE CLUSTER: {cluster_analysis['dominant_cluster']}")
        else:
            print(f"  Dominant cluster: {cluster_analysis['dominant_cluster']} ({cluster_analysis['dominant_fraction']:.2%})")
            print(f"  Top 5 clusters:")
            top_indices = np.argsort(cluster_analysis['counts'])[-5:][::-1]
            for i in top_indices[:5]:
                cluster_id = cluster_analysis['unique_clusters'][i]
                count = cluster_analysis['counts'][i]
                pct = count / len(scaled)
                print(f"    Cluster {cluster_id}: {count:,} rows ({pct:.2%})")
        
        print(f"\nDistance to assigned cluster center:")
        d = cluster_analysis['distances_to_center']
        print(f"  Mean: {d['mean']:.4f} ± {d['std']:.4f}")
        print(f"  Range: [{d['min']:.4f}, {d['max']:.4f}]")
        
        if cluster_analysis['min_center_distance'] > 0:
            print(f"  Min distance between centers: {cluster_analysis['min_center_distance']:.4f}")
        
        # Store results
        all_results.append({
            "chunk": path.name,
            "feature_analysis": feature_analysis,
            "cluster_analysis": cluster_analysis,
        })
    
    # Overall summary
    print(f"\n{'='*80}")
    print("OVERALL SUMMARY")
    print(f"{'='*80}")
    
    all_same_count = sum(1 for r in all_results if r["cluster_analysis"]["all_same"])
    if all_same_count == len(all_results):
        print("\n❌❌❌ ALL CHUNKS ASSIGN TO A SINGLE CLUSTER ❌❌❌")
        print("\nThis indicates a serious problem:")
        print("1. The data may not be properly normalized (check scaled statistics above)")
        print("2. The cluster centers may be very close to each other")
        print("3. The data may have very little variance")
        print("4. The model may not be appropriate for this data")
        print("\nRECOMMENDATIONS:")
        print("- Check if the same scaling was applied during training and prediction")
        print("- Verify that the feature columns match exactly")
        print("- Try reducing the number of clusters")
        print("- Check for data leakage or preprocessing differences")
    elif all_same_count > 0:
        print(f"\n⚠️ {all_same_count}/{len(all_results)} chunks assign to a single cluster")
    else:
        print("\n✅ Multiple clusters are being used!")
        print("The clustering is working, but check if the assignments make sense.")
    
    # Check normalization across all chunks
    all_normalized = True
    for r in all_results:
        s = r["feature_analysis"]["summary"]
        if s['mean_abs_deviation_from_zero'] > 0.1 or s['mean_abs_deviation_from_one'] > 0.1:
            all_normalized = False
            break
    
    if all_normalized:
        print("\n✅ Data appears properly normalized across all chunks")
    else:
        print("\n❌ Data does NOT appear properly normalized in some chunks")
        print("   This is likely the cause of the clustering issue")
        print("   Check the preprocessing steps and ensure StandardScaler is applied correctly")


if __name__ == "__main__":
    main()