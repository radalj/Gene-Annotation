#!/usr/bin/env python3
"""
Assign MiniBatchKMeans cluster IDs to variants, writing one output file per input chunk.

Row i in input chunk j maps EXACTLY to row i in output chunk j: same row count,
same row order, no drops. This is enforced with an assertion, not just assumed.
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
from multiprocessing import Manager
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from joblib import Parallel, delayed
from feature_profiles import numeric_features, validate_screen_checkpoint

DEFAULT_PATTERN = "*.parquet"
LOG_EVERY = 10
ENCODED_REF_CODES = {0: "A", 1: "C", 2: "G", 3: "T"}

logger = logging.getLogger("assign_clusters")


def normalize_reference_bases(values: pd.Series) -> pd.Series:
    """Handle raw Ref letters and the category codes used by the cleaning pipeline."""
    numeric = pd.to_numeric(values, errors="coerce")
    letters = values.astype(str).str.strip().str.upper()
    return numeric.map(ENCODED_REF_CODES).fillna(letters)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Assign cluster IDs per input chunk, preserving row counts and row order."
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing input parquet chunks")
    parser.add_argument("model_path", type=Path,
                        help="Saved model .pkl, or directory containing separate A/T/G/C models")
    parser.add_argument("output_dir", type=Path, help="Directory for output parquet files")
    parser.add_argument("--model-prefix", default=None,
                        help="Training input name in model filenames (default: input directory name)")
    parser.add_argument('--feature-profile', choices=('clinvar', 'screen'), default='clinvar')
    parser.add_argument("--pattern", default=DEFAULT_PATTERN, help=f"Input parquet glob (default: {DEFAULT_PATTERN!r})")
    parser.add_argument("--cluster-column", default="cluster_id", help="Name of the output cluster-ID column")
    parser.add_argument("--compression", default="snappy", help="Parquet compression codec")
    parser.add_argument("--max-chunks", type=int, default=None, help="Only process the first N chunks")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of parallel workers")
    parser.add_argument("--keep-columns", nargs="*", default=[],
                        help="Additional columns to keep (besides chromosome, position, cluster_id)")
    parser.add_argument("--log-every", type=int, default=LOG_EVERY, help=f"Log progress every N completed files (default: {LOG_EVERY})")
    return parser.parse_args()


def output_name_for(source_path: Path) -> str:
    """Map a PCA chunk name to its token output name."""
    stem = source_path.stem
    if stem.endswith("_pca"):
        stem = stem[:-4]
    return stem.replace("__", "_") + ".parquet"


def process_chunk(source_path: Path, model_data: dict, cluster_column: str, keep_cols: list[str],
                  output_dir: Path, compression: str) -> tuple[str, int]:
    """Process a single chunk and write output file directly. Guarantees len(out) == len(in)."""
    nucleotide_models = model_data if all(base in model_data for base in "ATGC") else None
    reference_model = next(iter(nucleotide_models.values())) if nucleotide_models else model_data
    feature_columns = reference_model.get("numerical_cols")
    if not feature_columns:
        raise ValueError("Model data missing 'numerical_cols'")

    available_columns = set(pq.ParquetFile(source_path).schema.names)
    missing = [col for col in feature_columns if col not in available_columns]
    if missing:
        raise ValueError(f"{source_path.name} is missing model feature columns: {missing}")
    needed_columns = dict.fromkeys(
        [*feature_columns, "Ref", "#Chrom", "Chrom", "Pos", *keep_cols]
    )
    read_columns = [col for col in needed_columns if col in available_columns]
    df = pd.read_parquet(source_path, columns=read_columns).reset_index(drop=True)
    n_in = len(df)

    if nucleotide_models:
        if "Ref" not in df.columns:
            raise ValueError(f"{source_path.name} has no 'Ref' column for nucleotide-specific prediction")
        references = normalize_reference_bases(df["Ref"]).to_numpy()
        tokens = np.full(n_in, -1, dtype=np.int32)
        for base in "ATGC":
            rows = np.flatnonzero(references == base)
            if not len(rows):
                continue
            model = nucleotide_models[base]
            model_features = numeric_features(df.loc[rows], model['numerical_cols'], dtype=np.float64)
            kmeans = model["kmeans"]
            kmeans.cluster_centers_ = kmeans.cluster_centers_.astype(np.float64)
            mean = np.asarray(model["scaler_mean"], dtype=np.float64)
            scale = np.asarray(model["scaler_scale"], dtype=np.float64)
            scaled = np.ascontiguousarray((model_features - mean) / scale, dtype=np.float64)
            # Store the cluster number within its nucleotide model (1..n_clusters).
            tokens[rows] = kmeans.predict(scaled).astype(np.int32) + 1
        unsupported = sorted(set(references) - set("ATGC"))
        if unsupported:
            raise ValueError(f"Unsupported Ref nucleotide(s) in {source_path.name}: {unsupported}")
        df["Ref"] = references
        df[cluster_column] = tokens
    else:
        # Prepare features -- NaN/inf are imputed to 0, never dropped, so row count never changes here.
        features = numeric_features(df, feature_columns, dtype=np.float64)
        kmeans = model_data["kmeans"]
        kmeans.cluster_centers_ = kmeans.cluster_centers_.astype(np.float64)
        scaler_mean = np.asarray(model_data["scaler_mean"], dtype=np.float64)
        scaler_scale = np.asarray(model_data["scaler_scale"], dtype=np.float64)
        scaled = (features - scaler_mean) / scaler_scale
        scaled = np.ascontiguousarray(scaled, dtype=np.float64)
        df[cluster_column] = kmeans.predict(scaled).astype(np.int32)

    # Chromosome column: best-effort metadata only, never used to drop rows.
    if "#Chrom" in df.columns:
        df["chromosome"] = df["#Chrom"].astype(str)
    elif "Chrom" in df.columns:
        df["chromosome"] = df["Chrom"].astype(str)
    else:
        df["chromosome"] = pd.NA

    # Pos column: keep as nullable Int64 rather than coercing-then-dropping, so a bad
    # value becomes <NA> in place instead of deleting the row and shifting everything after it.
    if "Pos" in df.columns:
        df["Pos"] = pd.to_numeric(df["Pos"], errors="coerce").astype("Int64")
    else:
        df["Pos"] = pd.NA

    # Select columns to keep -- row count/order untouched from here on.
    keep = ["chromosome", "Pos"]
    if nucleotide_models:
        keep.append("Ref")
    keep += [cluster_column, *keep_cols]
    keep = [col for col in dict.fromkeys(keep) if col in df.columns]
    out_df = df.loc[:, keep].copy()

    # Hard guarantee: row i in -> row i out, same count, same order.
    assert len(out_df) == n_in, (
        f"{source_path.name}: row count changed ({n_in} -> {len(out_df)}); "
        "row-i-to-row-i correspondence would be broken"
    )
    assert (out_df.index == df.index).all() and (df.index == pd.RangeIndex(n_in)).all(), (
        f"{source_path.name}: row order/index was not preserved"
    )

    out_name = output_name_for(source_path)
    out_path = output_dir / out_name

    out_df.to_parquet(out_path, index=False, compression=compression)
    return out_name, len(out_df)


def _process_and_log(source_path: Path, model_data: dict, cluster_column: str, keep_cols: list[str],
                     output_dir: Path, compression: str, counter, lock, total: int,
                     log_every: int) -> tuple[str, int]:
    """Wraps process_chunk with a shared, multiprocessing-safe completion counter."""
    result = process_chunk(source_path, model_data, cluster_column, keep_cols, output_dir, compression)

    with lock:
        counter.value += 1
        done = counter.value

    if done % log_every == 0 or done == total:
        out_name, n_rows = result
        logger.info(f"Finished {done}/{total} parquet files (latest: {out_name}, {n_rows:,} rows)")

    return result


def main() -> int:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    model_path = args.model_path.expanduser().resolve()

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")

    if model_path.is_dir():
        nucleotide_models = {}
        model_prefix = args.model_prefix or input_dir.name
        for base in "ATGC":
            pattern = f"{model_prefix}_{base}_pathogenic_downstream_kmeans*_chunked_optimized_*.pkl"
            candidates = sorted(model_path.glob(pattern))
            if not candidates:
                raise FileNotFoundError(f"No model for nucleotide {base} matching {pattern} in {model_path}")
            with candidates[-1].open("rb") as f:
                nucleotide_models[base] = pickle.load(f)
            logger.info("Selected %s model: %s", base, candidates[-1])

        first_model = nucleotide_models["A"]
        for base in "TGC":
            model = nucleotide_models[base]
            if tuple(model.get("numerical_cols", ())) != tuple(first_model.get("numerical_cols", ())):
                raise ValueError(f"{base} model uses different numerical columns from A model")
            if model["kmeans"].n_clusters != first_model["kmeans"].n_clusters:
                raise ValueError(f"{base} model has a different number of clusters from A model")
        model_data = nucleotide_models
    else:
        with open(model_path, "rb") as f:
            model_data = pickle.load(f)

    if args.feature_profile == 'screen':
        checkpoints = model_data.values() if model_path.is_dir() else [model_data]
        for checkpoint in checkpoints:
            validate_screen_checkpoint(checkpoint)

    source_files = sorted(input_dir.glob(args.pattern))
    if args.max_chunks is not None:
        source_files = source_files[:args.max_chunks]

    if not source_files:
        raise FileNotFoundError(f"No parquet chunks matching {args.pattern!r} in {input_dir}")

    output_names = [output_name_for(source) for source in source_files]
    if len(output_names) != len(set(output_names)):
        raise ValueError("Multiple input chunks map to the same token output filename")
    if output_dir.is_dir():
        stale_files = sorted(
            path.name for path in output_dir.glob("*.parquet")
            if path.name not in output_names
        )
        if stale_files:
            raise ValueError(
                f"Output directory contains {len(stale_files)} parquet files from another run "
                f"(for example {stale_files[0]}). Use an empty output directory."
            )

    total = len(source_files)
    logger.info(f"Model: {model_path}")
    if model_path.is_dir():
        logger.info("Using separate A/T/G/C models; output Ref and cluster_id within each model (1..n_clusters)")
    logger.info(f"Processing {total} input chunks using {args.num_workers} workers")
    logger.info(f"Output: one file per input chunk, row i -> row i, no drops. Logging every {args.log_every} files.")

    output_dir.mkdir(parents=True, exist_ok=True)

    manager = Manager()
    counter = manager.Value("i", 0)
    lock = manager.Lock()

    results = Parallel(n_jobs=args.num_workers, verbose=0)(
        delayed(_process_and_log)(
            source,
            model_data,
            args.cluster_column,
            args.keep_columns,
            output_dir,
            args.compression,
            counter,
            lock,
            total,
            args.log_every,
        )
        for source in source_files
    )

    total_rows = sum(rows for _, rows in results)
    logger.info(f"Total rows processed: {total_rows:,}")
    logger.info(f"Wrote {len(results)} output files to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
