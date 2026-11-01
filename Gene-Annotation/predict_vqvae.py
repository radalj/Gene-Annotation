#!/usr/bin/env python3
"""
Assign VQ-VAE codebook token IDs to variants, writing one output file per input chunk.

Row i in input chunk j maps EXACTLY to row i in output chunk j: same row count,
same row order, no drops. This is enforced with an assertion, not just assumed.

Unlike the MiniBatchKMeans version, the VQ-VAE model is a torch nn.Module, so
chunks are processed sequentially in the main process (one shared model/device)
rather than farmed out to worker processes -- encode_to_indices_batched already
mini-batches internally to use the GPU efficiently within a chunk.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import config
from feature_profiles import numeric_features, validate_screen_checkpoint

DEFAULT_PATTERN = "*.parquet"
LOG_EVERY = 10

logger = logging.getLogger("assign_vqvae_tokens")


# ============================================================
# Model definition (must match VQ-VAE.py's VQVAE architecture
# exactly, so a checkpoint trained there loads here unchanged).
# ============================================================
class VQVAE(nn.Module):
    def __init__(self, input_dim, num_embeddings=64, embedding_dim=32, hidden_dim=128, commitment_cost=0.25):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        self.input_mean = None
        self.input_scale = None

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),

            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),

            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, embedding_dim),
        )

        self.codebook = nn.Embedding(num_embeddings, embedding_dim)
        self.codebook.weight.data.uniform_(-1 / num_embeddings, 1 / num_embeddings)

        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(),

            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(),

            nn.Linear(hidden_dim * 2, input_dim)
        )

    def quantize(self, z_e):
        distances = (z_e.unsqueeze(1) - self.codebook.weight).pow(2).sum(-1)
        indices = torch.argmin(distances, dim=1)
        z_q = self.codebook(indices)
        z_q_st = z_e + (z_q - z_e).detach()
        return z_q, z_q_st, indices

    def encode_to_indices_batched(self, x, batch_size=8192):
        """Encode-only, in mini-batches. Returns a CPU LongTensor of indices."""
        device = next(self.parameters()).device
        if not torch.is_tensor(x):
            x = torch.tensor(x, dtype=torch.float32)
        n = x.shape[0]
        all_indices = []
        was_training = self.training
        self.eval()
        with torch.no_grad():
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch = x[start:end].to(device)
                if self.input_mean is not None:
                    batch = (batch - self.input_mean) / self.input_scale
                z_e = self.encoder(batch)
                _, _, indices = self.quantize(z_e)
                all_indices.append(indices.cpu())
        if was_training:
            self.train()
        return torch.cat(all_indices, dim=0) if all_indices else torch.empty(0, dtype=torch.long)


def load_vqvae(model_path: Path, device: torch.device) -> tuple[VQVAE, dict]:
    """Load a checkpoint saved by VQ-VAE.py: {'state_dict', 'best_params', 'input_dim'}."""
    try:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)

    params = checkpoint["best_params"]
    input_dim = checkpoint["input_dim"]

    model = VQVAE(
        input_dim=input_dim,
        num_embeddings=params["num_embeddings"],
        embedding_dim=params["embedding_dim"],
        hidden_dim=params["hidden_dim"],
        commitment_cost=params["commitment_cost"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.feature_columns = checkpoint.get("numerical_cols") or checkpoint.get(
        "model_specification", {}
    ).get("numerical_columns")
    if model.feature_columns is not None and len(model.feature_columns) != input_dim:
        raise ValueError(f"{model_path}: saved feature count does not match input_dim={input_dim}")
    model.to(device)
    scaler = checkpoint.get('feature_scaler')
    if scaler is not None:
        mean = np.asarray(scaler['mean'], dtype=np.float32)
        scale = np.asarray(scaler['scale'], dtype=np.float32)
        if (mean.shape != (input_dim,) or scale.shape != (input_dim,)
                or not np.isfinite(mean).all() or not np.isfinite(scale).all()
                or (scale <= 0).any()):
            raise ValueError(f'{model_path}: invalid saved feature scaler')
        model.input_mean = torch.as_tensor(mean, device=device)
        model.input_scale = torch.as_tensor(scale, device=device)
    model.eval()
    return model, checkpoint


def get_numerical_columns(df: pd.DataFrame, pca_mode: bool, excluded_cols: set[str]) -> list[str]:
    """PCA-aware numerical column detection, mirroring VQ-VAE.py's get_numerical_columns."""
    if pca_mode:
        pc_cols = [col for col in df.columns if col.startswith("PC") and col not in excluded_cols]
        pc_cols = [col for col in pc_cols if pd.api.types.is_numeric_dtype(df[col])]
        return pc_cols

    numerical_cols = [
        col for col in config.CLINVAR_NUMERICAL_COLS
        if col in df.columns and col not in excluded_cols and not col.startswith("#")
    ]
    if numerical_cols:
        return numerical_cols
    for col in df.columns:
        if col in excluded_cols or col.startswith("#"):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numerical_cols.append(col)
    return numerical_cols


def normalize_reference_bases(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    letters = values.astype(str).str.strip().str.upper()
    return numeric.map({0: "A", 1: "C", 2: "G", 3: "T"}).fillna(letters)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Assign VQ-VAE token (codebook index) IDs per input chunk, preserving row counts and row order."
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing input parquet chunks")
    parser.add_argument("model_path", type=Path, help="Saved VQ-VAE .pt checkpoint (from VQ-VAE.py)")
    parser.add_argument("--model-t", type=Path, help="Optional T-specific checkpoint; model_path is used for A")
    parser.add_argument("--model-c", type=Path, help="Optional C-specific checkpoint; model_path is used for A")
    parser.add_argument("--model-g", type=Path, help="Optional G-specific checkpoint; model_path is used for A")
    parser.add_argument("output_dir", type=Path, help="Directory for output parquet files")
    parser.add_argument("--pattern", default=DEFAULT_PATTERN, help=f"Input parquet glob (default: {DEFAULT_PATTERN!r})")
    parser.add_argument("--token-column", default="cluster_id", help="Name of the output token-ID column")
    parser.add_argument("--compression", default="snappy", help="Parquet compression codec")
    parser.add_argument("--max-chunks", type=int, default=None, help="Only process the first N chunks")
    parser.add_argument("--batch-size", type=int, default=8192, help="Inference batch size within each chunk")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                        help="Inference device; cuda requires a working CUDA-enabled PyTorch installation")
    parser.add_argument("--pca", action="store_true", help="Use PCA mode: PC1, PC2, ... as features (must match training)")
    parser.add_argument('--feature-profile', choices=('clinvar', 'screen'), default='clinvar')
    parser.add_argument("--exclude-cols", nargs="*", default=["Pos", "#Chrom", "Chrom"],
                        help="Columns never treated as numerical features")
    parser.add_argument("--keep-columns", nargs="*", default=[],
                        help="Additional columns to keep (besides chromosome, position, token column)")
    parser.add_argument("--log-every", type=int, default=LOG_EVERY, help=f"Log progress every N completed files (default: {LOG_EVERY})")
    return parser.parse_args()


def process_chunk(source_path: Path, model: VQVAE | dict[str, VQVAE], token_column: str, keep_cols: list[str],
                   output_dir: Path, compression: str, pca_mode: bool, excluded_cols: set[str],
                   batch_size: int) -> tuple[str, int]:
    """Process a single chunk and write output file directly. Guarantees len(out) == len(in)."""
    models = list(model.values()) if isinstance(model, dict) else [model]
    saved_columns = [getattr(item, "feature_columns", None) for item in models]
    known_columns = [cols for cols in saved_columns if cols is not None]
    if known_columns and any(cols != known_columns[0] for cols in known_columns):
        raise ValueError("Nucleotide checkpoints have different training feature orders")
    read_columns = None
    if known_columns:
        available = set(pq.ParquetFile(source_path).schema_arrow.names)
        requested = dict.fromkeys([*known_columns[0], 'Ref', '#Chrom', 'Chrom', 'Pos', *keep_cols])
        read_columns = [col for col in requested if col in available]
    df = pd.read_parquet(source_path, columns=read_columns)
    n_in = len(df)
    input_index = df.index.copy()
    feature_columns = known_columns[0] if known_columns else get_numerical_columns(df, pca_mode, excluded_cols)
    if not feature_columns:
        raise ValueError(f"{source_path.name}: no numerical feature columns found")
    missing = [col for col in feature_columns if col not in df.columns]
    if missing:
        raise ValueError(f"{source_path.name}: missing training features: {missing}")
    for item in models:
        expected = item.encoder[0].in_features
        if len(feature_columns) != expected:
            raise ValueError(f"{source_path.name}: {len(feature_columns)} features, model expects {expected}")

    # Prepare features -- NaN/inf are imputed to 0, never dropped, so row count never changes here.
    features = numeric_features(df, feature_columns)

    if isinstance(model, dict):
        if "Ref" not in df.columns:
            raise ValueError(f"{source_path.name}: nucleotide-specific models require a Ref column")
        refs = normalize_reference_bases(df["Ref"]).to_numpy()
        unsupported = sorted(set(refs) - set("ATGC"))
        if unsupported:
            raise ValueError(f"Unsupported Ref nucleotide(s) in {source_path.name}: {unsupported}")
        token_ids = np.full(n_in, -1, dtype=np.int32)
        for base, base_model in model.items():
            rows = np.flatnonzero(refs == base)
            if len(rows):
                indices = base_model.encode_to_indices_batched(features[rows], batch_size=batch_size)
                token_ids[rows] = indices.numpy().astype(np.int32) + 1
        df["Ref"] = refs
        df[token_column] = token_ids
    else:
        indices = model.encode_to_indices_batched(features, batch_size=batch_size)
        df[token_column] = indices.numpy().astype(np.int32)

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
    if isinstance(model, dict):
        keep.append("Ref")
    keep += [token_column, *keep_cols]
    keep = [col for col in dict.fromkeys(keep) if col in df.columns]
    out_df = df.loc[:, keep].copy()

    # Hard guarantee: row i in -> row i out, same count, same order.
    assert len(out_df) == n_in, (
        f"{source_path.name}: row count changed ({n_in} -> {len(out_df)}); "
        "row-i-to-row-i correspondence would be broken"
    )
    assert out_df.index.equals(input_index), (
        f"{source_path.name}: row order/index was not preserved"
    )

    # Build output filename: replace "__" with "_" and strip "_pca" if present.
    stem = source_path.stem
    if stem.endswith("_pca"):
        stem = stem[:-4]
    out_name = stem.replace("__", "_") + ".parquet"
    out_path = output_dir / out_name

    out_df.to_parquet(out_path, index=False, compression=compression)
    return out_name, len(out_df)


def main() -> int:
    args = parse_args()
    if args.feature_profile == 'screen' and args.pca:
        raise ValueError('SCREEN prediction uses the 15 configured features; omit --pca')
    if args.batch_size < 1 or args.log_every < 1:
        raise ValueError("--batch-size and --log-every must be positive")
    if args.max_chunks is not None and args.max_chunks < 1:
        raise ValueError("--max-chunks must be positive")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    model_path = args.model_path.expanduser().resolve()
    excluded_cols = set(args.exclude_cols)

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")

    cuda_available = torch.cuda.is_available()
    logger.info("Python: %s; PyTorch: %s; PyTorch CUDA build: %s",
                sys.executable, torch.__version__, torch.version.cuda)
    if args.device == "cuda" and not cuda_available:
        raise RuntimeError(
            "GPU inference requested, but torch.cuda.is_available() is False. "
            "Use a CUDA-enabled PyTorch environment on a GPU compute node. "
            "Set VQVAE_VENV to that environment's directory before submitting the job. "
            f"Python={sys.executable}; PyTorch={torch.__version__}; "
            f"PyTorch CUDA build={torch.version.cuda}"
        )
    device = torch.device("cuda" if args.device == "auto" and cuda_available else
                          "cpu" if args.device == "auto" else args.device)
    logger.info(f"Device: {device}")
    if device.type == "cuda":
        # Verify a CUDA allocation and kernel before loading data or checkpoints.
        torch.ones(1, device=device).add_(1)
        torch.cuda.synchronize()
        logger.info("GPU: %s", torch.cuda.get_device_name(device))

    model_paths = {"A": model_path}
    for base, option in (("T", args.model_t), ("C", args.model_c), ("G", args.model_g)):
        if option is not None:
            model_paths[base] = option.expanduser().resolve()
    if len(model_paths) != 1 and len(model_paths) != 4:
        raise ValueError("Provide all three --model-t/--model-c/--model-g options with the A model")

    loaded_models = {}
    for base, path in model_paths.items():
        loaded_model, checkpoint = load_vqvae(path, device)
        specification = checkpoint.get("model_specification", {})
        if args.feature_profile == 'screen':
            validate_screen_checkpoint(checkpoint)
            if checkpoint.get('feature_scaler') is None:
                raise ValueError(f'{path}: SCREEN checkpoint is missing its training feature scaler')
        if len(model_paths) == 4 and specification.get("nucleotide_type", base) != base:
            raise ValueError(f"{path}: checkpoint was not trained for Ref={base}")
        feature_mode = specification.get("feature_mode")
        if feature_mode is not None and (feature_mode == "pca_components") != args.pca:
            raise ValueError(f"{path}: --pca setting does not match training mode {feature_mode}")
        if loaded_model.feature_columns is None:
            logger.warning("%s has no saved feature names; input columns must match training order", path)
        loaded_models[base] = loaded_model
        params = checkpoint["best_params"]
        logger.info(
            f"Loaded {base} VQ-VAE: input_dim={checkpoint['input_dim']}, "
            f"num_embeddings={params['num_embeddings']}, embedding_dim={params['embedding_dim']}, "
            f"hidden_dim={params['hidden_dim']}"
        )
    model = loaded_models if len(loaded_models) == 4 else loaded_models["A"]

    source_files = sorted(input_dir.glob(args.pattern))
    if args.max_chunks is not None:
        source_files = source_files[:args.max_chunks]

    if not source_files:
        raise FileNotFoundError(f"No parquet chunks matching {args.pattern!r} in {input_dir}")

    total = len(source_files)
    logger.info(f"Model: {model_path}")
    logger.info(f"Processing {total} input chunks sequentially (batch size {args.batch_size})")
    logger.info(f"Output: one file per input chunk, row i -> row i, no drops. Logging every {args.log_every} files.")

    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for done, source in enumerate(source_files, start=1):
        result = process_chunk(
            source,
            model,
            args.token_column,
            args.keep_columns,
            output_dir,
            args.compression,
            args.pca,
            excluded_cols,
            args.batch_size,
        )
        results.append(result)

        if done % args.log_every == 0 or done == total:
            out_name, n_rows = result
            logger.info(f"Finished {done}/{total} parquet files (latest: {out_name}, {n_rows:,} rows)")

    total_rows = sum(rows for _, rows in results)
    logger.info(f"Total rows processed: {total_rows:,}")
    logger.info(f"Wrote {len(results)} output files to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
