"""
VQ-VAE with Numerical Data - Supports both single TSV and chunked parquet processing
Memory-efficient: processes chunks one at a time
Shows real-time training progress with stats and plots
Uses config.CLINVAR_NUMERICAL_COLS for training features and config.CLINVAR_CATEGORICAL_COLS for evaluation
"""

from pathlib import Path
from itertools import product
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import evaluate
import argparse
import os
import gc
import sys
import config
from feature_profiles import read_profile_parquet, screen_columns, validate_screen_checkpoint, profile_output_path
import matplotlib.pyplot as plt
import umap
from sklearn.preprocessing import StandardScaler
import glob
import json
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')

# ----------------------------------------------------------------------
# GLOBAL EXCLUSION: columns that must NEVER be used as features
# ----------------------------------------------------------------------
EXCLUDED_COLS = {'#Chrom', 'Pos', 'Ref', 'Alt'}

# ----------------------------------------------------------------------
# GLOBAL FLAG: PCA mode (use PC1, PC2, ... as features)
# ----------------------------------------------------------------------
PCA_MODE = False
FEATURE_PROFILE = 'clinvar'
MODEL_OUTPUT_DIR = None
SCREEN_SCALER = None
ENCODED_REF_CODES = {0: 'A', 1: 'C', 2: 'G', 3: 'T'}
MODEL_SPECIFICATION = {
    'model_role': 'pathogenic_downstream',
    'model_description': 'Pathogenic downstream VQ-VAE model',
    'training_data': 'CADD PCA parquet chunks',
    'feature_mode': 'pca_components',
}


def feature_scaler_state():
    if SCREEN_SCALER is None:
        return None
    return {'mean': SCREEN_SCALER.mean_.tolist(), 'scale': SCREEN_SCALER.scale_.tolist()}


def read_input_frame(filepath, columns=None):
    return read_profile_parquet(filepath, FEATURE_PROFILE, columns=columns, scaler=SCREEN_SCALER)


def fit_screen_scaler(train_chunks):
    """Use training chunks only; freeze statistics for validation and inference."""
    scaler = StandardScaler()
    print('Fitting SCREEN StandardScaler on training chunks only (no PCA)...', flush=True)
    for filepath in train_chunks:
        frame = read_profile_parquet(filepath, 'screen')
        if len(frame):
            scaler.partial_fit(frame[config.SCREEN_NUMERICAL_COLS].to_numpy())
        del frame
    if not hasattr(scaler, 'mean_'):
        raise ValueError('No rows available for SCREEN scaler fitting')
    return scaler


def normalize_reference_bases(values):
    """Normalize raw Ref bases and encoded A/C/G/T category codes."""
    numeric = pd.to_numeric(values, errors='coerce')
    non_missing = numeric.dropna()
    if len(non_missing) and non_missing.isin([-1, 0, 1, 2, 3]).all():
        return numeric.map(ENCODED_REF_CODES).fillna('').astype(str)
    return values.astype(str).str.strip().str.upper()


def get_numerical_columns(df):
    """
    Return list of numerical columns based on PCA_MODE.
    If PCA_MODE is True, return columns starting with 'PC' (PC1, PC2, ...).
    Otherwise, use config.CLINVAR_NUMERICAL_COLS (falling back to auto-detected numeric
    columns) while ALWAYS excluding EXCLUDED_COLS / positional columns.
    """
    if FEATURE_PROFILE == 'screen':
        return screen_columns(df.columns)
    if PCA_MODE:
        pc_cols = [col for col in df.columns if col.startswith('PC') and col not in EXCLUDED_COLS]
        pc_cols = [col for col in pc_cols if pd.api.types.is_numeric_dtype(df[col])]
        return pc_cols

    numerical_cols = []
    if hasattr(config, 'CLINVAR_NUMERICAL_COLS'):
        numerical_cols = [col for col in config.CLINVAR_NUMERICAL_COLS if col in df.columns]
        numerical_cols = [col for col in numerical_cols if col not in EXCLUDED_COLS and not col.startswith('#')]

    if not numerical_cols:
        for col in df.columns:
            if col in EXCLUDED_COLS or col.startswith('#'):
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                numerical_cols.append(col)

    return numerical_cols



class TrainingHistory:
    """Track and visualize training history for VQ-VAE."""
    
    def __init__(self, save_dir=None):
        repo_root = Path(__file__).resolve().parent
        save_dir = (Path(save_dir) if save_dir is not None else
                    profile_output_path(Path("training_history") / "VQVAE", FEATURE_PROFILE))
        if not save_dir.is_absolute():
            save_dir = repo_root / save_dir
        self.save_dir = save_dir
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # History tracking
        self.chunk_numbers = []
        self.samples_processed = []
        self.loss = []
        self.recon_loss = []
        self.codebook_loss = []
        self.commitment_loss = []
        self.used_codes = []
        self.timestamps = []
        self.chunk_sizes = []
        self.code_usage_distributions = []
        
    def add_entry(self, chunk_num, samples_total, metrics, chunk_size, code_usage):
        """Add a training history entry."""
        self.chunk_numbers.append(chunk_num)
        self.samples_processed.append(samples_total)
        self.chunk_sizes.append(chunk_size)
        self.timestamps.append(datetime.now())
        
        # Metrics - convert numpy types to Python types
        self.loss.append(float(metrics.get('loss')) if metrics.get('loss') is not None else None)
        self.recon_loss.append(float(metrics.get('recon_loss')) if metrics.get('recon_loss') is not None else None)
        self.codebook_loss.append(float(metrics.get('codebook_loss')) if metrics.get('codebook_loss') is not None else None)
        self.commitment_loss.append(float(metrics.get('commitment_loss')) if metrics.get('commitment_loss') is not None else None)
        self.used_codes.append(int(metrics.get('used_codes')) if metrics.get('used_codes') is not None else 0)
        
        # Code usage distribution - convert numpy ints to Python ints
        if code_usage is not None:
            self.code_usage_distributions.append({int(k): int(v) for k, v in code_usage.items()})
        else:
            self.code_usage_distributions.append({})
        
    def save_history(self):
        """Save history to JSON file with proper type conversion."""
        history_data = {
            'chunk_numbers': [int(x) for x in self.chunk_numbers],
            'samples_processed': [int(x) for x in self.samples_processed],
            'chunk_sizes': [int(x) for x in self.chunk_sizes],
            'loss': [float(x) if x is not None else None for x in self.loss],
            'recon_loss': [float(x) if x is not None else None for x in self.recon_loss],
            'codebook_loss': [float(x) if x is not None else None for x in self.codebook_loss],
            'commitment_loss': [float(x) if x is not None else None for x in self.commitment_loss],
            'used_codes': [int(x) for x in self.used_codes],
            'timestamps': [str(t) for t in self.timestamps],
            'code_usage_distributions': self.code_usage_distributions
        }
        
        with open(self.save_dir / "training_history.json", 'w') as f:
            json.dump(history_data, f, indent=2)
    
    def plot_training_progress(self):
        """Plot training progress over chunks."""
        if len(self.chunk_numbers) < 2:
            print("Need at least 2 chunks for plotting.")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('VQ-VAE Training Progress Over Chunks', fontsize=16)
        
        # 1. Total Loss
        ax = axes[0, 0]
        valid_loss = [(i, v) for i, v in enumerate(self.loss) if v is not None]
        if valid_loss:
            idx, vals = zip(*valid_loss)
            ax.plot(idx, vals, 'b-', linewidth=2)
            ax.fill_between(idx, vals, alpha=0.3)
            ax.set_xlabel('Chunk Number')
            ax.set_ylabel('Total Loss')
            ax.set_title('Total Loss (Lower is Better)')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No loss data', ha='center', va='center')
        
        # 2. Reconstruction Loss
        ax = axes[0, 1]
        valid_recon = [(i, v) for i, v in enumerate(self.recon_loss) if v is not None]
        if valid_recon:
            idx, vals = zip(*valid_recon)
            ax.plot(idx, vals, 'g-', linewidth=2)
            ax.fill_between(idx, vals, alpha=0.3, color='green')
            ax.set_xlabel('Chunk Number')
            ax.set_ylabel('Reconstruction Loss')
            ax.set_title('Reconstruction Loss (Lower is Better)')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No reconstruction loss data', ha='center', va='center')
        
        # 3. Codebook Loss
        ax = axes[0, 2]
        valid_cb = [(i, v) for i, v in enumerate(self.codebook_loss) if v is not None]
        if valid_cb:
            idx, vals = zip(*valid_cb)
            ax.plot(idx, vals, 'r-', linewidth=2)
            ax.fill_between(idx, vals, alpha=0.3, color='red')
            ax.set_xlabel('Chunk Number')
            ax.set_ylabel('Codebook Loss')
            ax.set_title('Codebook Loss (Lower is Better)')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No codebook loss data', ha='center', va='center')
        
        # 4. Commitment Loss
        ax = axes[1, 0]
        valid_commit = [(i, v) for i, v in enumerate(self.commitment_loss) if v is not None]
        if valid_commit:
            idx, vals = zip(*valid_commit)
            ax.plot(idx, vals, 'orange', linewidth=2)
            ax.fill_between(idx, vals, alpha=0.3, color='orange')
            ax.set_xlabel('Chunk Number')
            ax.set_ylabel('Commitment Loss')
            ax.set_title('Commitment Loss (Lower is Better)')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No commitment loss data', ha='center', va='center')
        
        # 5. Used Codes
        ax = axes[1, 1]
        ax.plot(self.chunk_numbers, self.used_codes, 'purple', linewidth=2)
        ax.fill_between(self.chunk_numbers, self.used_codes, alpha=0.3, color='purple')
        ax.set_xlabel('Chunk Number')
        ax.set_ylabel('Used Codes')
        ax.set_title('Used Codes (Higher is Better)')
        ax.grid(True, alpha=0.3)
        
        # 6. Samples Processed
        ax = axes[1, 2]
        ax.bar(self.chunk_numbers, self.chunk_sizes, alpha=0.7, color='teal')
        ax.set_xlabel('Chunk Number')
        ax.set_ylabel('Samples in Chunk')
        ax.set_title(f'Total Samples: {self.samples_processed[-1]:,}')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = self.save_dir / "training_progress.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Training progress plot saved to: {plot_path}")
        
        # Also create combined metrics plot
        self.plot_combined_metrics()
    
    def plot_combined_metrics(self):
        """Plot combined metrics on one figure with normalized scales."""
        fig, ax = plt.subplots(figsize=(14, 8))
        fig.suptitle('VQ-VAE Training Progress - Combined Metrics', fontsize=14)
        
        # Normalize metrics for combined view
        metrics_to_plot = []
        labels = []
        
        # Loss (lower is better - invert)
        valid_loss = [v for v in self.loss if v is not None]
        if valid_loss:
            loss_inv = np.array([1.0/(v+1e-10) if v is not None else np.nan for v in self.loss])
            loss_norm = (loss_inv - np.nanmin(loss_inv)) / (np.nanmax(loss_inv) - np.nanmin(loss_inv) + 1e-10)
            metrics_to_plot.append(loss_norm)
            labels.append('Loss-inv (norm)')
        
        # Used codes (as proportion)
        if self.used_codes:
            max_codes = self.num_embeddings if hasattr(self, 'num_embeddings') else max(self.used_codes)
            used_norm = np.array(self.used_codes) / max_codes
            metrics_to_plot.append(used_norm)
            labels.append(f'Used Codes/{max_codes}')
        
        # Plot all metrics
        if metrics_to_plot:
            for i, (metric, label) in enumerate(zip(metrics_to_plot, labels)):
                ax.plot(self.chunk_numbers, metric, linewidth=2, label=label, alpha=0.8)
        
        ax.set_xlabel('Chunk Number')
        ax.set_ylabel('Normalized Score')
        ax.set_title('Training Metrics (Normalized)')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = self.save_dir / "training_progress_combined.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Combined metrics plot saved to: {plot_path}")
    
    def print_summary(self):
        """Print a summary of training progress."""
        print("\n" + "="*70)
        print("TRAINING SUMMARY")
        print("="*70)
        print(f"Total chunks processed: {len(self.chunk_numbers)}")
        print(f"Total samples processed: {self.samples_processed[-1]:,}")
        
        # Get latest metrics
        latest_loss = self.loss[-1] if self.loss else None
        latest_recon = self.recon_loss[-1] if self.recon_loss else None
        latest_used = self.used_codes[-1] if self.used_codes else None
        
        print(f"\nLatest metrics:")
        print(f"  Total Loss: {latest_loss:.6f}" if latest_loss else "  Total Loss: N/A")
        print(f"  Reconstruction Loss: {latest_recon:.6f}" if latest_recon else "  Reconstruction Loss: N/A")
        print(f"  Used Codes: {latest_used}")
        
        # Show improvement
        if len(self.loss) >= 2:
            first_loss = self.loss[0]
            last_loss = self.loss[-1]
            if first_loss and last_loss:
                improvement = (first_loss - last_loss) / first_loss * 100
                print(f"\nLoss improvement: {improvement:+.1f}%")
        
        print("="*70)


class VQVAE(nn.Module):
    def __init__(self, input_dim, num_embeddings=64, embedding_dim=32, hidden_dim=128, commitment_cost=0.25):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost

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

    def encode_to_indices(self, x):
        with torch.no_grad():
            device = next(self.parameters()).device
            x = x.to(device)
            z_e = self.encoder(x)
            _, _, indices = self.quantize(z_e)
        return indices

    def forward(self, x, mask=None):
        z_e = self.encoder(x)
        z_q, z_q_st, indices = self.quantize(z_e)
        x_recon = self.decoder(z_q_st)

        # Apply mask to ignore NA values in reconstruction loss
        if mask is not None:
            recon_loss = F.mse_loss(x_recon * mask, x * mask, reduction='sum')
            recon_loss = recon_loss / (mask.sum() + 1e-8)
        else:
            recon_loss = F.mse_loss(x_recon, x)
            
        codebook_loss = F.mse_loss(z_q, z_e.detach())
        commitment_loss = self.commitment_cost * F.mse_loss(z_e, z_q.detach())
        latent_l1 = 1e-2 * z_e.abs().mean()

        loss = recon_loss + codebook_loss + commitment_loss + latent_l1
        return (
            x_recon,
            indices,
            loss,
            recon_loss,
            codebook_loss,
            commitment_loss,
        )
    
    def quantize(self, z_e):
        distances = (z_e.unsqueeze(1) - self.codebook.weight).pow(2).sum(-1)
        indices = torch.argmin(distances, dim=1)
        z_q = self.codebook(indices)
        z_q_st = z_e + (z_q - z_e).detach()
        return z_q, z_q_st, indices
    
    def get_code_usage(self, indices):
        """Get code usage statistics from indices."""
        unique, counts = np.unique(indices.cpu().numpy(), return_counts=True)
        return {int(k): int(v) for k, v in zip(unique, counts)}
    
    def get_used_codes_count(self, indices):
        """Get number of used codes."""
        return len(np.unique(indices.cpu().numpy()))

    def encode_to_indices_batched(self, x, batch_size=8192):
        """
        Encode-only, in mini-batches. Avoids materializing a huge
        (N, num_embeddings, embedding_dim) distance tensor for the whole
        input at once (that tensor is what causes CUDA OOM on large chunks).
        Accepts a numpy array or torch tensor (any device/CPU).
        Returns a CPU LongTensor of indices.
        """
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
                z_e = self.encoder(batch)
                _, _, indices = self.quantize(z_e)
                all_indices.append(indices.cpu())
        if was_training:
            self.train()
        return torch.cat(all_indices, dim=0) if all_indices else torch.empty(0, dtype=torch.long)

    def evaluate_in_batches(self, x, batch_size=8192):
        """
        Full forward pass (loss + reconstruction), in mini-batches. Avoids
        materializing a huge (N, num_embeddings, embedding_dim) distance
        tensor for the whole input at once. Accepts a numpy array or torch
        tensor (any device/CPU).
        Returns (indices, avg_loss, avg_recon_loss, avg_codebook_loss, avg_commitment_loss)
        where indices is a CPU LongTensor and the rest are Python floats
        (sample-weighted averages across batches).
        """
        device = next(self.parameters()).device
        if not torch.is_tensor(x):
            x = torch.tensor(x, dtype=torch.float32)
        n = x.shape[0]
        all_indices = []
        total_loss = 0.0
        total_recon = 0.0
        total_codebook = 0.0
        total_commitment = 0.0
        total_n = 0
        was_training = self.training
        self.eval()
        with torch.no_grad():
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch = x[start:end].to(device)
                _, indices, loss, recon_loss, codebook_loss, commitment_loss = self.forward(batch)
                bs = batch.size(0)
                all_indices.append(indices.cpu())
                total_loss += loss.item() * bs
                total_recon += recon_loss.item() * bs
                total_codebook += codebook_loss.item() * bs
                total_commitment += commitment_loss.item() * bs
                total_n += bs
        if was_training:
            self.train()
        indices_cat = torch.cat(all_indices, dim=0) if all_indices else torch.empty(0, dtype=torch.long)
        avg_loss = total_loss / total_n if total_n else 0.0
        avg_recon = total_recon / total_n if total_n else 0.0
        avg_codebook = total_codebook / total_n if total_n else 0.0
        avg_commitment = total_commitment / total_n if total_n else 0.0
        return indices_cat, avg_loss, avg_recon, avg_codebook, avg_commitment


def get_chunk_files(data_dir, pattern=None):
    """Get sorted parquet chunks, preferring named PCA chunks in PCA mode."""
    data_dir = Path(data_dir)
    if pattern is None:
        pattern = "*_pca.parquet" if PCA_MODE else "*.parquet"
    chunk_files = sorted(glob.glob(str(data_dir / pattern)))
    if not chunk_files and PCA_MODE and pattern == "*_pca.parquet":
        chunk_files = sorted(glob.glob(str(data_dir / "*.parquet")))
    print(f"Found {len(chunk_files)} chunk files")
    return chunk_files


def read_chunk(filepath, include_categorical=True, nucleotide_type=None):
    """
    Read a single chunk file and extract numerical and categorical data.
    Memory is freed after extracting the data.
    Uses ALL data from the chunk (no sampling).
    
    Args:
        filepath: Path to parquet chunk file
        include_categorical: If False, skip categorical processing for speed.
        
    Returns:
        tuple: (X_numerical, cat_data, numerical_cols, categorical_cols)
    """
    df = read_input_frame(filepath)
    if nucleotide_type is not None:
        if 'Ref' not in df.columns:
            raise ValueError(f"{filepath} has no 'Ref' column for nucleotide-specific training")
        df = df.loc[normalize_reference_bases(df['Ref']) == nucleotide_type]
    
    # Get numerical columns (PCA-aware, falls back to config.CLINVAR_NUMERICAL_COLS / auto-detect)
    numerical_cols = get_numerical_columns(df)
    
    # Get categorical columns from config
    categorical_cols = []
    if include_categorical and FEATURE_PROFILE != 'screen':
        if hasattr(config, 'CLINVAR_CATEGORICAL_COLS'):
            categorical_cols = [
                col for col in config.CLINVAR_CATEGORICAL_COLS
                if col in df.columns and col not in EXCLUDED_COLS
            ]
        
        # Auto-detect additional categorical columns
        for col in df.columns:
            if col not in numerical_cols and col not in EXCLUDED_COLS and not col.startswith('#'):
                if df[col].dtype == 'object' or df[col].nunique() < 20:
                    if col not in categorical_cols:
                        categorical_cols.append(col)
    
    # Extract numerical features
    X = df[numerical_cols].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Keep the original labels for evaluation. Codes assigned independently per
    # chunk can refer to different categories, and string labels cannot be cast
    # to integers.
    cat_data = None
    if include_categorical and categorical_cols:
        cat_data = df[categorical_cols].to_numpy()
    
    # Free the DataFrame memory immediately
    del df
    gc.collect()
    
    return X, cat_data, numerical_cols, categorical_cols


def chunk_generator(chunk_files, include_categorical=True, nucleotide_type=None):
    """Generator that yields chunks one at a time."""
    for i, filepath in enumerate(chunk_files):
        print(f"\nLoading chunk {i+1}/{len(chunk_files)}: {Path(filepath).name}")
        X, cat_data, numerical_cols, categorical_cols = read_chunk(
            filepath, include_categorical=include_categorical,
            nucleotide_type=nucleotide_type,
        )
        
        if X is not None and len(X) > 0:
            yield X, cat_data, numerical_cols, categorical_cols, filepath
        
        # Force garbage collection after each chunk
        gc.collect()


def split_chunks(chunk_files, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_state=42):
    """Split chunk files into train, validation, and test sets.

    Shuffles the list of file paths (not the underlying data) before slicing,
    so the split isn't biased by whatever order the files were discovered in
    (e.g. alphabetical/chromosome order). random_state makes it reproducible.
    """
    # Shuffle a copy of the filename list only — nothing is loaded into memory here.
    chunk_files = list(chunk_files)
    random.Random(random_state).shuffle(chunk_files)

    n_chunks = len(chunk_files)
    train_end = int(n_chunks * train_ratio)
    val_end = train_end + int(n_chunks * val_ratio)
    
    train_chunks = chunk_files[:train_end]
    val_chunks = chunk_files[train_end:val_end]
    test_chunks = chunk_files[val_end:]
    
    print(f"\nChunk split:")
    print(f"  Train: {len(train_chunks)} chunks ({len(train_chunks)/n_chunks*100:.1f}%)")
    print(f"  Validation: {len(val_chunks)} chunks ({len(val_chunks)/n_chunks*100:.1f}%)")
    print(f"  Test: {len(test_chunks)} chunks ({len(test_chunks)/n_chunks*100:.1f}%)")
    
    return train_chunks, val_chunks, test_chunks


def training_batches_without_singleton(loader):
    """Fold a final one-row batch into the preceding batch for BatchNorm."""
    previous = None
    for (current,) in loader:
        if previous is not None:
            if len(current) == 1:
                yield torch.cat((previous, current), dim=0)
                previous = None
                continue
            yield previous
        previous = current
    if previous is not None:
        yield previous


def train_vqvae_batch(model, optimizer, batch, device):
    """Update one model from a batch and return its four loss components."""
    batch = torch.as_tensor(batch, dtype=torch.float32).to(device)
    model.train()

    # Only the final flush can contain one row in routed training. Use running
    # BatchNorm statistics for that one update while retaining the sample.
    batch_norm_states = []
    if batch.size(0) == 1:
        batch_norm_states = [
            (module, module.training)
            for module in model.modules()
            if isinstance(module, nn.BatchNorm1d)
        ]
        for module, _ in batch_norm_states:
            module.eval()

    optimizer.zero_grad()
    try:
        _, _, loss, recon_loss, codebook_loss, commitment_loss = model(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        return (loss.item(), recon_loss.item(), codebook_loss.item(), commitment_loss.item())
    finally:
        for module, was_training in batch_norm_states:
            module.train(was_training)


def train_vqvae_buffered_rows(state, rows, batch_size, device):
    """Train full batches, carrying fewer than batch_size rows to the next chunk."""
    loss_sums = np.zeros(4, dtype=np.float64)
    trained_rows = 0
    pending = state['buffer']
    offset = 0

    def update(batch):
        nonlocal trained_rows
        losses = train_vqvae_batch(state['model'], state['optimizer'], batch, device)
        loss_sums[:] += np.asarray(losses) * len(batch)
        trained_rows += len(batch)

    if len(pending):
        needed = batch_size - len(pending)
        take = min(needed, len(rows))
        pending = np.concatenate((pending, rows[:take]), axis=0)
        offset = take
        if len(pending) < batch_size:
            state['buffer'] = pending
            return loss_sums, trained_rows
        update(pending)

    while offset + batch_size <= len(rows):
        update(rows[offset:offset + batch_size])
        offset += batch_size

    # This copy is small: the buffer always holds fewer than batch_size rows.
    state['buffer'] = rows[offset:].copy()
    return loss_sums, trained_rows


def train_vqvae_on_chunk(model, optimizer, scheduler, X_chunk, epochs_per_chunk,
                         batch_size, device):
    """Train one model on an in-memory chunk without reading another file."""
    X_tensor = torch.tensor(X_chunk, dtype=torch.float32).to(device)
    avg_codebook = 0.0
    avg_commitment = 0.0

    for epoch in range(epochs_per_chunk):
        loader = DataLoader(TensorDataset(X_tensor), batch_size=batch_size, shuffle=True)

        epoch_loss = 0.0
        epoch_codebook = 0.0
        epoch_commitment = 0.0
        num_samples = 0

        for batch in training_batches_without_singleton(loader):
            loss_val, _, codebook_val, commitment_val = train_vqvae_batch(
                model, optimizer, batch, device
            )
            epoch_loss += loss_val * len(batch)
            epoch_codebook += codebook_val * len(batch)
            epoch_commitment += commitment_val * len(batch)
            num_samples += len(batch)

        avg_loss = epoch_loss / num_samples if num_samples > 0 else 0
        avg_codebook = epoch_codebook / num_samples if num_samples > 0 else 0
        avg_commitment = epoch_commitment / num_samples if num_samples > 0 else 0
        scheduler.step(avg_loss)

    del X_tensor
    return avg_codebook, avg_commitment


def train_vqvae_chunked(
    model,
    train_chunks,
    num_embeddings=64,
    embedding_dim=32,
    epochs_per_chunk=1,
    lr=1e-3,
    batch_size=512,
    device=None,
    eval_frequency=1,
    nucleotide_type=None,
    history_save_dir=None,
):
    """
    Train VQ-VAE using chunked data.
    Processes chunks one at a time, updating the model incrementally.
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6
    )
    
    # History tracking
    history = TrainingHistory(history_save_dir)
    history.num_embeddings = num_embeddings
    
    chunk_count = 0
    total_samples = 0
    
    print("\n" + "="*70)
    print("STARTING CHUNKED TRAINING WITH PROGRESS TRACKING")
    print("="*70)
    print(f"{'Chunk':>6} {'Samples':>10} {'Total':>12} {'Loss':>12} {'Recon':>12} {'Used':>8}")
    print("-"*70)
    
    # Store last few chunks for evaluation (only keep last 3)
    recent_chunks = []
    
    # Only need numerical data for training
    for X_chunk, _, _, _, _ in chunk_generator(
        train_chunks, include_categorical=False, nucleotide_type=nucleotide_type
    ):
        chunk_count += 1
        total_samples += len(X_chunk)
        
        avg_codebook, avg_commitment = train_vqvae_on_chunk(
            model, optimizer, scheduler, X_chunk, epochs_per_chunk, batch_size, device
        )
        
        # Store chunk for periodic evaluation
        recent_chunks.append(X_chunk)
        if len(recent_chunks) > 3:
            recent_chunks.pop(0)
        
        # Evaluate every N chunks
        if chunk_count % eval_frequency == 0 and recent_chunks:
            # Combine recent chunks for evaluation
            X_eval = np.vstack(recent_chunks)

            # Evaluate in mini-batches to avoid materializing a huge
            # (N, num_embeddings, embedding_dim) distance tensor at once.
            indices, loss_val, recon_val, _, _ = model.evaluate_in_batches(X_eval, batch_size=batch_size)
            used_codes = model.get_used_codes_count(indices)
            code_usage = model.get_code_usage(indices)

            metrics = {
                'loss': loss_val,
                'recon_loss': recon_val,
                'codebook_loss': avg_codebook,
                'commitment_loss': avg_commitment,
                'used_codes': used_codes
            }

            history.add_entry(
                chunk_count,
                total_samples,
                metrics,
                len(X_chunk),
                code_usage
            )

            print(f"{chunk_count:6d} {len(X_chunk):10,d} {total_samples:12,d} "
                  f"{loss_val:12.6f} {recon_val:12.6f} {used_codes:8d}")

            # Free memory
            del X_eval, indices
            gc.collect()
        
        # Free memory
        gc.collect()
    
    print("-"*70)
    print(f"Training completed!")
    print(f"Processed {total_samples:,} samples across {chunk_count} chunks")
    if total_samples == 0:
        raise ValueError(f"No training rows found for nucleotide {nucleotide_type}")
    
    # Save and plot history
    history.save_history()
    history.plot_training_progress()
    history.print_summary()
    
    return model, history


def tune_vqvae_hyperparameters_chunked(train_chunks, val_chunks, search_space=None, max_trials=8,
                                      nucleotide_type=None):
    """
    Tune hyperparameters using validation chunks.
    Processes chunks one at a time.
    """
    print("\n" + "="*70)
    print("TUNING VQ-VAE HYPERPARAMETERS (CHUNKED)")
    print("="*70)
    
    if search_space is None:
        search_space = {
            'num_embeddings': [256],
            'embedding_dim': [32, 64],
            'hidden_dim': [64, 128, 256],
            'commitment_cost': [0.1, 0.25, 0.5],
            'lr': [1e-3, 5e-4, 1e-4],
            'epochs_per_chunk': [1, 2],
        }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_params = None
    best_val_loss = float('inf')
    
    keys = list(search_space.keys())
    all_trials = list(product(*(search_space[key] for key in keys)))
    if max_trials is not None and max_trials < len(all_trials):
        rng = random.Random(42)
        all_trials = rng.sample(all_trials, max_trials)
    
    print(f"\nTesting {len(all_trials)} parameter combinations...")
    print("-"*70)
    
    # Use first few training chunks for tuning to save time
    train_chunks_tune = train_chunks[:min(10, len(train_chunks))]
    
    for trial_index, values in enumerate(all_trials, start=1):
        params = dict(zip(keys, values))
        
        print(f"\nTrial {trial_index}/{len(all_trials)}: "
              f"embeddings={params['num_embeddings']}, embedding_dim={params['embedding_dim']}, "
              f"hidden_dim={params['hidden_dim']}, commitment_cost={params['commitment_cost']}, "
              f"lr={params['lr']}, epochs_per_chunk={params['epochs_per_chunk']}")
        
        # Get input dimension from first chunk (only need numerical)
        X_first, _, numerical_cols, _ = read_chunk(
            train_chunks_tune[0], include_categorical=False, nucleotide_type=nucleotide_type
        )
        input_dim = X_first.shape[1]
        del X_first
        gc.collect()
        
        model = VQVAE(
            input_dim=input_dim,
            num_embeddings=params['num_embeddings'],
            embedding_dim=params['embedding_dim'],
            hidden_dim=params['hidden_dim'],
            commitment_cost=params['commitment_cost'],
        ).to(device)
        
        try:
            # Train on training chunks (no categorical needed)
            model, _ = train_vqvae_chunked(
                model,
                train_chunks_tune,
                num_embeddings=params['num_embeddings'],
                embedding_dim=params['embedding_dim'],
                epochs_per_chunk=params['epochs_per_chunk'],
                lr=params['lr'],
                batch_size=512,
                device=device,
                eval_frequency=10,
                nucleotide_type=nucleotide_type,
                history_save_dir=(profile_output_path(Path(__file__).resolve().parent / "training_history" / "VQVAE", FEATURE_PROFILE)
                                  / f"tuning_{nucleotide_type or 'all'}_{trial_index}"),
            )
            
            # Evaluate on validation chunks (only need numerical for loss)
            val_losses = []
            total_val_samples = 0
            
            for X_val, _, _, _, _ in chunk_generator(
                val_chunks, include_categorical=False, nucleotide_type=nucleotide_type
            ):
                if len(X_val) > 0:
                    _, loss_val, _, _, _ = model.evaluate_in_batches(X_val, batch_size=512)
                    val_losses.append(loss_val * len(X_val))
                    total_val_samples += len(X_val)
                    gc.collect()
            
            if val_losses:
                avg_val_loss = sum(val_losses) / total_val_samples if total_val_samples > 0 else float('inf')
                print(f"Validation loss: {avg_val_loss:.6f}")
                
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    best_params = params
                    print(f"  *** New best! ***")
            
        except Exception as e:
            print(f"  Trial failed: {e}")
            continue
        
        del model
        gc.collect()
    
    if best_params is None:
        best_params = {
            'num_embeddings': 64,
            'embedding_dim': 32,
            'hidden_dim': 128,
            'commitment_cost': 0.25,
            'lr': 1e-3,
            'epochs_per_chunk': 1,
        }
    
    print(f"\n" + "="*70)
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Best params: {best_params}")
    print("="*70)
    
    return best_params


def encode_data_chunked(model, chunk_files, batch_size=512, device=None):
    """Encode data from chunks one at a time."""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    all_clusters = []
    total_samples = 0
    
    print("\nEncoding data from chunks...")
    # Only need numerical data for encoding
    for X_chunk, _, _, _, filepath in chunk_generator(chunk_files, include_categorical=False):
        if len(X_chunk) == 0:
            continue
        
        indices = model.encode_to_indices_batched(X_chunk, batch_size=batch_size)
        all_clusters.extend(indices.numpy())
        total_samples += len(X_chunk)
        
        print(f"  Encoded {len(X_chunk):,} samples from {Path(filepath).name}")
        
        del indices
        gc.collect()
    
    print(f"Total encoded: {total_samples:,} samples")
    return np.array(all_clusters)


def evaluate_on_test_chunked(test_chunks, model, categorical_cols_config=None, batch_size=512, device=None,
                            nucleotide_type=None):
    """
    Evaluate the trained model on test chunks.
    Processes chunks one at a time, accumulating metrics.
    """
    print("\n" + "="*70)
    print("EVALUATING ON TEST DATA (CHUNKED)")
    print("="*70)
    print(f"Using {len(test_chunks)} test chunks (processing one at a time)")
    
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    # Accumulate metrics across all chunks
    all_losses = []
    all_recon_losses = []
    total_samples = 0
    all_labels = []
    all_cat_data = []
    categorical_cols = []
    chunks_processed = 0
    all_code_usage = {}
    
    # For test evaluation we need categorical data, so keep include_categorical=True (default)
    for X_test, cat_data, _, cat_cols, _ in chunk_generator(
        test_chunks, nucleotide_type=nucleotide_type
    ):
        if X_test is None or len(X_test) == 0:
            continue
        
        total_samples += len(X_test)
        chunks_processed += 1
        
        # Predict in mini-batches to avoid materializing a huge distance tensor
        indices, loss_val, recon_val, _, _ = model.evaluate_in_batches(X_test, batch_size=batch_size)
        used_codes = model.get_used_codes_count(indices)
        code_usage = model.get_code_usage(indices)
        
        all_labels.append(indices.numpy())
        all_losses.append(loss_val)
        all_recon_losses.append(recon_val)
        
        # Accumulate code usage
        for code, count in code_usage.items():
            all_code_usage[code] = all_code_usage.get(code, 0) + count
        
        # Keep one row per prediction. Concatenation aligns columns by name and
        # fills absent categorical columns with missing values.
        available_cols = [
            col for col in cat_cols
            if categorical_cols_config is None or col in categorical_cols_config
        ]
        if available_cols:
            cat_df_chunk = pd.DataFrame(cat_data, columns=cat_cols)[available_cols]
            categorical_cols.extend(col for col in available_cols if col not in categorical_cols)
        else:
            cat_df_chunk = pd.DataFrame(index=range(len(X_test)))
        all_cat_data.append(cat_df_chunk)
        
        print(f"  Chunk {chunks_processed}: {len(X_test):,} samples, "
              f"Loss: {loss_val:.6f}, Used codes: {used_codes}")
        
        # Free memory
        del indices
        if cat_data is not None:
            del cat_data
        gc.collect()
    
    if chunks_processed == 0:
        print("No test data found!")
        return {}
    
    # Compute aggregated metrics
    print("\n" + "-"*50)
    print("AGGREGATED METRICS ON TEST DATA:")
    print("-"*50)
    print(f"Total test samples: {total_samples:,}")
    print(f"Test chunks processed: {chunks_processed}")
    
    avg_loss = np.mean(all_losses) if all_losses else 0
    avg_recon = np.mean(all_recon_losses) if all_recon_losses else 0
    used_codes = len(all_code_usage)
    
    metrics_summary = {
        'total_samples': total_samples,
        'chunks_processed': chunks_processed,
        'avg_loss': avg_loss,
        'avg_reconstruction_loss': avg_recon,
        'used_codes': used_codes,
        'total_codes': model.num_embeddings,
        'code_usage': all_code_usage,
        'min_code_usage': min(all_code_usage.values()) if all_code_usage else 0,
        'max_code_usage': max(all_code_usage.values()) if all_code_usage else 0,
        'avg_code_usage': sum(all_code_usage.values()) / len(all_code_usage) if all_code_usage else 0
    }
    
    print(f"Average Loss: {avg_loss:.6f}")
    print(f"Average Reconstruction Loss: {avg_recon:.6f}")
    print(f"Used Codes: {used_codes} / {model.num_embeddings}")
    
    # Save metrics to file
    eval_dir = profile_output_path(Path(__file__).resolve().parent / "evaluation_results" / "vqvae", FEATURE_PROFILE)
    eval_dir.mkdir(parents=True, exist_ok=True)
    
    base_suffix = f"_{nucleotide_type}" if nucleotide_type else ""
    metrics_file = eval_dir / f"test_metrics_vqvae_chunked{base_suffix}.json"
    # Convert numpy types to Python types for JSON
    metrics_serializable = {}
    for k, v in metrics_summary.items():
        if isinstance(v, np.integer):
            metrics_serializable[k] = int(v)
        elif isinstance(v, np.floating):
            metrics_serializable[k] = float(v)
        elif isinstance(v, dict):
            metrics_serializable[k] = {int(key): int(val) for key, val in v.items()}
        else:
            metrics_serializable[k] = v
    
    with open(metrics_file, 'w') as f:
        json.dump(metrics_serializable, f, indent=2)
    print(f"\nMetrics saved to: {metrics_file}")
    
    # Evaluate with categorical columns
    if categorical_cols:
        print("\n" + "="*70)
        print("CATEGORICAL EVALUATION ON TEST DATA")
        print("="*70)
        
        # A column absent from a chunk stays missing for that chunk's rows.
        cat_df = pd.concat(all_cat_data, ignore_index=True, sort=False)
        
        # Combine all labels
        all_labels_combined = np.concatenate(all_labels)
        
        results = evaluate.evaluate_clusters(all_labels_combined, cat_df, categorical_cols)
        
        if results is not None and not results.empty:
            print("\n" + "-"*50)
            print("CATEGORICAL EVALUATION RESULTS:")
            print("-"*50)
            print(results.to_string(index=False))
            
            if 'mean_purity' in results.columns:
                print(f"\nAverage purity: {results['mean_purity'].mean():.4f}")
                print(f"Average entropy: {results['mean_entropy'].mean():.4f}")
            
            # Save results plot
            plot_dir = profile_output_path(Path(__file__).resolve().parent / "visualizations" / "vqvae_evaluation", FEATURE_PROFILE)
            plot_dir.mkdir(parents=True, exist_ok=True)
            
            plt.figure(figsize=(12, 6))
            plt.bar(range(len(results)), results['mean_purity'], alpha=0.6, label='Purity')
            plt.bar(range(len(results)), results['mean_entropy'], alpha=0.6, label='Entropy')
            plt.xticks(range(len(results)), results['clusters'], rotation=45, ha='right')
            plt.xlabel('Categorical Columns')
            plt.ylabel('Scores')
            plt.title('VQ-VAE Test Evaluation: Purity and Entropy per Categorical Column')
            plt.legend()
            plt.tight_layout()
            
            plot_path = plot_dir / "test_purity_entropy_plot.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"\nSaved evaluation plot to {plot_path}")
            
            # Save results to CSV
            results_file = eval_dir / f"test_categorical_evaluation_vqvae{base_suffix}.csv"
            results.to_csv(results_file, index=False)
            print(f"Saved categorical evaluation to {results_file}")
    else:
        print("Skipping categorical evaluation: no categorical columns are available.")
    
    # Create UMAP visualization using the last chunk
    # Get last chunk for an intrinsic visualization; category coloring is optional.
    last_chunk_data = None
    last_chunk_labels = None
    last_chunk_cat = None
    last_chunk_cat_cols = []
    
    for X_test, cat_data, _, cat_cols, _ in chunk_generator(
        test_chunks[-1:], nucleotide_type=nucleotide_type
    ):
        last_chunk_data = X_test
        last_chunk_cat = cat_data
        last_chunk_cat_cols = cat_cols
        break
    
    if last_chunk_data is not None:
        last_chunk_labels = model.encode_to_indices_batched(last_chunk_data, batch_size=batch_size).numpy()
        
        visualize_clusters_umap(
            last_chunk_data, last_chunk_labels, last_chunk_cat_cols, last_chunk_cat,
            output_suffix=base_suffix,
        )
        
        del last_chunk_data, last_chunk_labels
        gc.collect()
    
    return metrics_summary


def train_vqvae_single(train_df, val_df, num_embeddings=64, embedding_dim=32, hidden_dim=128,
                       commitment_cost=0.25, epochs=100, lr=1e-3, batch_size=512, device=None):
    """
    Train VQ-VAE on a single DataFrame (for TSV file mode).
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Get numerical columns (PCA-aware, falls back to config.CLINVAR_NUMERICAL_COLS / auto-detect)
    numerical_cols = get_numerical_columns(train_df)
    
    print(f"Training on {len(numerical_cols)} numerical features")
    
    # Extract data
    X_train = train_df[numerical_cols].values
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Convert to tensor
    train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    
    # Create model
    model = VQVAE(
        input_dim=train_tensor.shape[1],
        num_embeddings=num_embeddings,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        commitment_cost=commitment_cost,
    ).to(device)
    
    # Training
    print("\n" + "="*70)
    print("TRAINING VQ-VAE ON SINGLE FILE")
    print("="*70)
    print(f"Training samples: {len(train_tensor):,}")
    print(f"Input dimension: {train_tensor.shape[1]}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6
    )
    
    loader = DataLoader(TensorDataset(train_tensor), batch_size=batch_size, shuffle=True)
    
    print(f"\n{'Epoch':>6} {'Loss':>12} {'Recon':>12} {'Codebook':>12} {'Commit':>12} {'LR':>12}")
    print("-"*70)
    
    best_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        epoch_recon = 0.0
        epoch_codebook = 0.0
        epoch_commitment = 0.0
        num_samples = 0
        
        for batch in loader:
            batch = batch[0].to(device)
            
            optimizer.zero_grad()
            _, _, loss, recon_loss, codebook_loss, commitment_loss = model(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item() * batch.size(0)
            epoch_recon += recon_loss.item() * batch.size(0)
            epoch_codebook += codebook_loss.item() * batch.size(0)
            epoch_commitment += commitment_loss.item() * batch.size(0)
            num_samples += batch.size(0)
        
        avg_loss = epoch_loss / num_samples if num_samples > 0 else 0
        avg_recon = epoch_recon / num_samples if num_samples > 0 else 0
        avg_codebook = epoch_codebook / num_samples if num_samples > 0 else 0
        avg_commitment = epoch_commitment / num_samples if num_samples > 0 else 0
        
        scheduler.step(avg_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"{epoch+1:6d} {avg_loss:12.6f} {avg_recon:12.6f} {avg_codebook:12.6f} {avg_commitment:12.6f} {current_lr:12.2e}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
    
    print("-"*70)
    print(f"Training completed! Best loss: {best_loss:.6f}")
    
    return model, numerical_cols


def tune_vqvae_hyperparameters_single(train_df, val_df, search_space=None, max_trials=8):
    """
    Tune hyperparameters using train/val DataFrames (for single file mode).
    """
    print("\n" + "="*70)
    print("TUNING VQ-VAE HYPERPARAMETERS (SINGLE FILE)")
    print("="*70)
    
    if search_space is None:
        search_space = {
            'num_embeddings': [16, 32, 64, 128],
            'embedding_dim': [8, 16, 32, 64],
            'hidden_dim': [64, 128, 256],
            'commitment_cost': [0.1, 0.25, 0.5],
            'lr': [1e-3, 5e-4, 1e-4],
            'epochs': [50, 100, 150],
        }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Get numerical columns (PCA-aware, falls back to config.CLINVAR_NUMERICAL_COLS / auto-detect)
    numerical_cols = get_numerical_columns(train_df)
    
    # Extract data
    X_train = train_df[numerical_cols].values
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    
    X_val = val_df[numerical_cols].values
    X_val = np.nan_to_num(X_val, nan=0.0, posinf=0.0, neginf=0.0)
    
    train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
    
    best_params = None
    best_val_loss = float('inf')
    
    keys = list(search_space.keys())
    all_trials = list(product(*(search_space[key] for key in keys)))
    if max_trials is not None and max_trials < len(all_trials):
        rng = random.Random(42)
        all_trials = rng.sample(all_trials, max_trials)
    
    print(f"\nTesting {len(all_trials)} parameter combinations...")
    print("-"*70)
    
    for trial_index, values in enumerate(all_trials, start=1):
        params = dict(zip(keys, values))
        
        print(f"\nTrial {trial_index}/{len(all_trials)}: "
              f"embeddings={params['num_embeddings']}, embedding_dim={params['embedding_dim']}, "
              f"hidden_dim={params['hidden_dim']}, commitment_cost={params['commitment_cost']}, "
              f"lr={params['lr']}, epochs={params['epochs']}")
        
        model = VQVAE(
            input_dim=train_tensor.shape[1],
            num_embeddings=params['num_embeddings'],
            embedding_dim=params['embedding_dim'],
            hidden_dim=params['hidden_dim'],
            commitment_cost=params['commitment_cost'],
        ).to(device)
        
        try:
            optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])
            loader = DataLoader(TensorDataset(train_tensor), batch_size=512, shuffle=True)
            
            for epoch in range(params['epochs']):
                model.train()
                epoch_loss = 0.0
                num_samples = 0
                
                for batch in loader:
                    batch = batch[0].to(device)
                    optimizer.zero_grad()
                    _, _, loss, _, _, _ = model(batch)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    epoch_loss += loss.item() * batch.size(0)
                    num_samples += batch.size(0)
            
            # Evaluate on validation
            model.eval()
            val_losses = []
            val_loader = DataLoader(TensorDataset(val_tensor), batch_size=512, shuffle=False)
            
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch[0].to(device)
                    _, _, loss, _, _, _ = model(batch)
                    val_losses.append(loss.item() * batch.size(0))
            
            avg_val_loss = sum(val_losses) / len(val_tensor)
            print(f"Validation loss: {avg_val_loss:.6f}")
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_params = params
                print(f"  *** New best! ***")
                
        except Exception as e:
            print(f"  Trial failed: {e}")
            continue
        
        del model
        gc.collect()
    
    if best_params is None:
        best_params = {
            'num_embeddings': 64,
            'embedding_dim': 32,
            'hidden_dim': 128,
            'commitment_cost': 0.25,
            'lr': 1e-3,
            'epochs': 100,
        }
    
    print(f"\n" + "="*70)
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Best params: {best_params}")
    print("="*70)
    
    return best_params


def evaluate_on_test_single(test_df, model, numerical_cols, categorical_cols_config=None, batch_size=512,
                            device=None, nucleotide_type=None):
    """
    Evaluate the trained model on a single test DataFrame.
    """
    print("\n" + "="*70)
    print("EVALUATING ON TEST DATA (SINGLE FILE)")
    print("="*70)
    
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    # Get categorical columns
    requested_cols = categorical_cols_config
    if requested_cols is None:
        requested_cols = getattr(config, 'CLINVAR_CATEGORICAL_COLS', [])
    categorical_cols = [
        col for col in requested_cols
        if col in test_df.columns and col not in EXCLUDED_COLS
    ]
    
    # Extract data
    X_test = test_df[numerical_cols].values
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
    
    cat_data = test_df[categorical_cols].to_numpy() if categorical_cols else None
    
    print(f"Test data shape: {X_test.shape}")
    
    # Predict in mini-batches to avoid materializing a huge distance tensor
    indices, loss_val, recon_val, _, _ = model.evaluate_in_batches(X_test, batch_size=batch_size)
    used_codes = model.get_used_codes_count(indices)
    code_usage = model.get_code_usage(indices)
    
    labels = indices.numpy()
    
    print("\n" + "-"*50)
    print("CLUSTERING METRICS ON TEST DATA:")
    print("-"*50)
    print(f"Total test samples: {len(X_test):,}")
    print(f"Used Codes: {used_codes} / {model.num_embeddings}")
    print(f"Average Loss: {loss_val:.6f}")
    print(f"Average Reconstruction Loss: {recon_val:.6f}")
    
    # Save metrics
    eval_dir = profile_output_path(Path(__file__).resolve().parent / "evaluation_results" / "vqvae", FEATURE_PROFILE)
    eval_dir.mkdir(parents=True, exist_ok=True)
    
    base_suffix = f"_{nucleotide_type}" if nucleotide_type else ""
    metrics_file = eval_dir / f"test_metrics_vqvae_single{base_suffix}.json"
    metrics_serializable = {
        'total_samples': int(len(X_test)),
        'used_codes': int(used_codes),
        'total_codes': int(model.num_embeddings),
        'avg_loss': float(loss_val),
        'avg_reconstruction_loss': float(recon_val),
        'code_usage': {int(k): int(v) for k, v in code_usage.items()}
    }
    
    with open(metrics_file, 'w') as f:
        json.dump(metrics_serializable, f, indent=2)
    print(f"\nMetrics saved to: {metrics_file}")
    
    # Evaluate with categorical columns
    if cat_data is not None and len(categorical_cols) > 0:
        print("\n" + "="*70)
        print("CATEGORICAL EVALUATION ON TEST DATA")
        print("="*70)
        
        cat_df = pd.DataFrame(cat_data, columns=categorical_cols)
        results = evaluate.evaluate_clusters(labels, cat_df, categorical_cols)
        
        if results is not None and not results.empty:
            print("\n" + "-"*50)
            print("CATEGORICAL EVALUATION RESULTS:")
            print("-"*50)
            print(results.to_string(index=False))
            
            if 'mean_purity' in results.columns:
                print(f"\nAverage purity: {results['mean_purity'].mean():.4f}")
                print(f"Average entropy: {results['mean_entropy'].mean():.4f}")
            
            # Save results plot
            plot_dir = profile_output_path(Path(__file__).resolve().parent / "visualizations" / "vqvae_evaluation", FEATURE_PROFILE)
            plot_dir.mkdir(parents=True, exist_ok=True)
            
            plt.figure(figsize=(12, 6))
            plt.bar(range(len(results)), results['mean_purity'], alpha=0.6, label='Purity')
            plt.bar(range(len(results)), results['mean_entropy'], alpha=0.6, label='Entropy')
            plt.xticks(range(len(results)), results['clusters'], rotation=45, ha='right')
            plt.xlabel('Categorical Columns')
            plt.ylabel('Scores')
            plt.title('VQ-VAE Test Evaluation: Purity and Entropy per Categorical Column')
            plt.legend()
            plt.tight_layout()
            
            plot_path = plot_dir / "test_purity_entropy_plot.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"\nSaved evaluation plot to {plot_path}")
            
            # Save results to CSV
            results_file = eval_dir / f"test_categorical_evaluation_vqvae{base_suffix}.csv"
            results.to_csv(results_file, index=False)
            print(f"Saved categorical evaluation to {results_file}")
    else:
        print("Skipping categorical evaluation: no categorical columns are available.")
    
    # Create UMAP visualization
    visualize_clusters_umap(X_test, labels, categorical_cols, cat_data, output_suffix=base_suffix)
    
    # Free memory
    del indices
    gc.collect()
    
    return metrics_serializable


def visualize_clusters_umap(data, clusters, categorical_cols=None, cat_data=None, output_suffix=""):
    """Visualize clustering results using UMAP."""
    print("\n" + "="*70)
    print("CREATING UMAP VISUALIZATION")
    print("="*70)
    
    # Sample data if too large for UMAP (UMAP can handle ~50k points)
    if len(data) > 50000:
        print(f"Data has {len(data):,} points. Sampling 50,000 for UMAP...")
        indices = np.random.choice(len(data), 50000, replace=False)
        data = data[indices]
        clusters = clusters[indices]
        if cat_data is not None:
            cat_data = cat_data[indices]
    
    # Standardize the data
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)
    
    # Apply UMAP
    print("Applying UMAP to reduce to 2 dimensions...")
    try:
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
        umap_coords = reducer.fit_transform(data_scaled)
        print(f"UMAP projection shape: {umap_coords.shape}")
    except Exception as e:
        print(f"UMAP failed: {e}")
        return
    
    # Create visualization directory
    vis_dir = profile_output_path(Path(__file__).resolve().parent / "visualizations" / "vqvae_evaluation", FEATURE_PROFILE)
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot clusters
    fig, axes = plt.subplots(1, 2 if categorical_cols and cat_data is not None else 1, figsize=(14, 6))
    
    if categorical_cols and cat_data is not None:
        ax1, ax2 = axes
    else:
        ax1 = axes
        
    # Plot clusters
    unique_clusters = np.unique(clusters)
    n_clusters = len(unique_clusters)
    cmap = plt.cm.get_cmap('tab20')
    colors = [cmap(i % 20) for i in range(n_clusters)]
    
    for i, cluster_id in enumerate(unique_clusters):
        mask = clusters == cluster_id
        if mask.sum() > 0:
            ax1.scatter(
                umap_coords[mask, 0],
                umap_coords[mask, 1],
                c=[colors[i]],
                label=f'Code {cluster_id}',
                alpha=0.7,
                s=10
            )
    
    ax1.set_title(f'VQ-VAE Clustering ({n_clusters} codes)')
    ax1.set_xlabel('UMAP Dimension 1')
    ax1.set_ylabel('UMAP Dimension 2')
    ax1.grid(True, alpha=0.3)
    # ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Plot by categorical column if available
    if categorical_cols and cat_data is not None:
        col_idx = 0
        col_name = categorical_cols[0] if categorical_cols else "Categorical"
        
        if cat_data.ndim == 2:
            cat_values = cat_data[:, col_idx]
        else:
            cat_values = cat_data
        
        cat_values = pd.Series(cat_values).fillna('Missing').astype(str).to_numpy()
        unique_cats = np.unique(cat_values)
        n_cats = len(unique_cats)
        cat_colors = [plt.cm.Set3(i % 12) for i in range(n_cats)]
        
        for i, cat_val in enumerate(unique_cats):
            mask = cat_values == cat_val
            if mask.sum() > 0:
                ax2.scatter(
                    umap_coords[mask, 0],
                    umap_coords[mask, 1],
                    c=[cat_colors[i]],
                    label=f'{col_name}={cat_val}',
                    alpha=0.7,
                    s=10
                )
        
        ax2.set_title(f'Colored by {col_name}')
        ax2.set_xlabel('UMAP Dimension 1')
        ax2.set_ylabel('UMAP Dimension 2')
        ax2.grid(True, alpha=0.3)
        # ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plot_path = vis_dir / f"umap_clustering_visualization{output_suffix}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved UMAP visualization to {plot_path}")
    plt.close()
    
    # Save UMAP coordinates
    np.save(vis_dir / f"umap_coords{output_suffix}.npy", umap_coords)


def get_model_path(input_path, num_embeddings=None, embedding_dim=None, mode='chunked', nucleotide_type=None):
    """Generate a model save path based on input and parameters."""
    repo_root = Path(__file__).resolve().parent
    model_dir = MODEL_OUTPUT_DIR or repo_root / "models" / "VQVAE"
    if MODEL_OUTPUT_DIR is None and FEATURE_PROFILE == 'screen':
        model_dir = model_dir / 'screen'
    model_dir.mkdir(parents=True, exist_ok=True)
    
    if mode == 'chunked':
        base_name = Path(input_path).name if Path(input_path).is_dir() else Path(input_path).stem
        suffix = "chunked"
    else:
        base_name = Path(input_path).stem
        suffix = "single"
    
    nucleotide_suffix = f"_{nucleotide_type}" if nucleotide_type else ""
    if num_embeddings and embedding_dim:
        model_name = f"{base_name}{nucleotide_suffix}_pathogenic_downstream_vqvae_{num_embeddings}emb_{embedding_dim}dim_{suffix}.pt"
    else:
        model_name = f"{base_name}{nucleotide_suffix}_pathogenic_downstream_vqvae_{suffix}.pt"
    
    return model_dir / model_name


def load_model_safe(model_file, input_dim, device):
    """Safely load model with weights_only=False for PyTorch 2.6+"""
    try:
        # First try with weights_only=True (default in PyTorch 2.6+)
        checkpoint = torch.load(model_file, map_location='cpu', weights_only=True)
    except Exception as e:
        print(f"Warning: Failed to load with weights_only=True: {e}")
        print("Attempting to load with weights_only=False...")
        # Fallback to weights_only=False (allows numpy arrays)
        checkpoint = torch.load(model_file, map_location='cpu', weights_only=False)
    
    if FEATURE_PROFILE == 'screen':
        validate_screen_checkpoint(checkpoint)
        if checkpoint.get('feature_scaler') != feature_scaler_state():
            raise ValueError('Checkpoint scaler differs from current training data; retrain the codebook')
    return checkpoint


def load_data_tsv(filepath, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_state=42):
    """
    Load a single TSV file and split into train/val/test.
    
    Args:
        filepath: Path to TSV file
        train_ratio: Training ratio
        val_ratio: Validation ratio
        test_ratio: Test ratio
        random_state: Random seed
        
    Returns:
        tuple: (train_df, val_df, test_df)
    """
    print(f"\nLoading data from: {filepath}")
    df = pd.read_csv(filepath, sep='\t', low_memory=False)
    print(f"Total rows: {len(df):,}")
    
    # Shuffle
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    # Split
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    train_df = df[:train_end]
    val_df = df[train_end:val_end]
    test_df = df[val_end:]
    
    print(f"Train: {len(train_df):,} ({len(train_df)/n*100:.1f}%)")
    print(f"Validation: {len(val_df):,} ({len(val_df)/n*100:.1f}%)")
    print(f"Test: {len(test_df):,} ({len(test_df)/n*100:.1f}%)")
    
    return train_df, val_df, test_df


def train_vqvae_all_nucleotides_chunked(input_path, train_chunks, args):
    """Train A/T/G/C models while reading each training parquet file once."""
    bases = ('A', 'T', 'G', 'C')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = {}
    train_states = {}
    numerical_cols = None

    def record_progress(base, state):
        X_eval = np.vstack(state['recent_chunks'])
        indices, loss_val, recon_val, _, _ = state['model'].evaluate_in_batches(
            X_eval, batch_size=args.batch_size
        )
        used_codes = state['model'].get_used_codes_count(indices)
        code_usage = state['model'].get_code_usage(indices)
        state['history'].add_entry(
            state['chunks'], state['samples'],
            {
                'loss': loss_val,
                'recon_loss': recon_val,
                'codebook_loss': state['last_codebook'],
                'commitment_loss': state['last_commitment'],
                'used_codes': used_codes,
            },
            len(state['recent_chunks'][-1]), code_usage,
        )
        print(f"  {base}: {state['samples']:,} total rows, "
              f"loss {loss_val:.6f}, used codes {used_codes}")
        del X_eval, indices

    print("\nTraining nucleotide-specific VQ-VAE models in one parquet pass")
    for file_number, filepath in enumerate(train_chunks, start=1):
        # The first file establishes the feature set. Later reads request only
        # Ref and those features, avoiding I/O for unused categorical columns.
        read_cols = None if numerical_cols is None else ['Ref', *numerical_cols]
        df = read_input_frame(filepath, columns=read_cols)
        if 'Ref' not in df.columns:
            raise ValueError(f"{filepath} has no 'Ref' column for nucleotide-specific training")

        if numerical_cols is None:
            numerical_cols = get_numerical_columns(df)
            if not numerical_cols:
                raise ValueError(f"{filepath} has no numerical features for VQ-VAE training")
            input_dim = len(numerical_cols)

            for base in bases:
                model_path = get_model_path(
                    input_path,
                    args.num_embeddings if args.no_autotune else None,
                    args.embedding_dim if args.no_autotune else None,
                    mode='chunked', nucleotide_type=base,
                )
                model = None
                if not args.force_retrain and model_path.exists():
                    try:
                        checkpoint = load_model_safe(model_path, input_dim, device)
                        if checkpoint.get('numerical_cols') != numerical_cols:
                            raise ValueError("checkpoint feature columns differ from the input")
                        params = checkpoint.get('best_params', {})
                        model = VQVAE(
                            input_dim=input_dim,
                            num_embeddings=params.get('num_embeddings', args.num_embeddings),
                            embedding_dim=params.get('embedding_dim', args.embedding_dim),
                            hidden_dim=params.get('hidden_dim', args.hidden_dim),
                            commitment_cost=params.get('commitment_cost', args.commitment_cost),
                        ).to(device)
                        model.load_state_dict(checkpoint['state_dict'])
                        print(f"Loaded model for {base} from {model_path}")
                    except Exception as exc:
                        print(f"Could not load {model_path}: {exc}; training a replacement")
                        model = None

                if model is None:
                    model = VQVAE(
                        input_dim=input_dim,
                        num_embeddings=args.num_embeddings,
                        embedding_dim=args.embedding_dim,
                        hidden_dim=args.hidden_dim,
                        commitment_cost=args.commitment_cost,
                    ).to(device)
                    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
                    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6
                    )
                    history_dir = Path(__file__).resolve().parent / 'training_history' / 'VQVAE'
                    if FEATURE_PROFILE == 'screen':
                        history_dir = history_dir / 'screen'
                    history_dir = history_dir / base
                    history = TrainingHistory(history_dir)
                    history.num_embeddings = args.num_embeddings
                    train_states[base] = {
                        'model': model,
                        'model_path': model_path,
                        'optimizer': optimizer,
                        'scheduler': scheduler,
                        'history': history,
                        'chunks': 0,
                        'samples': 0,
                        'trained_rows': 0,
                        'recent_chunks': [],
                        'buffer': np.empty((0, input_dim), dtype=np.float32),
                        'rng': np.random.default_rng(args.random_state + ord(base)),
                        'last_codebook': 0.0,
                        'last_commitment': 0.0,
                    }
                    print(f"Training model for Ref={base}")
                models[base] = model

            if not train_states:
                print("All four checkpoints are available; skipping training data")
                del df
                break

        refs = normalize_reference_bases(df['Ref']).to_numpy()
        print(f"\nTraining chunk {file_number}/{len(train_chunks)}: {Path(filepath).name}")
        for base, state in train_states.items():
            rows = refs == base
            if not rows.any():
                continue
            X_chunk = df.loc[rows, numerical_cols].to_numpy(dtype=np.float32, copy=True)
            np.nan_to_num(X_chunk, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            state['chunks'] += 1
            state['samples'] += len(X_chunk)

            loss_sums = np.zeros(4, dtype=np.float64)
            trained_rows = 0
            for _ in range(args.epochs_per_chunk):
                state['rng'].shuffle(X_chunk, axis=0)
                epoch_sums, epoch_rows = train_vqvae_buffered_rows(
                    state, X_chunk, args.batch_size, device,
                )
                loss_sums += epoch_sums
                trained_rows += epoch_rows
            if trained_rows:
                state['trained_rows'] += trained_rows
                state['scheduler'].step(loss_sums[0] / trained_rows)
                state['last_codebook'] = loss_sums[2] / trained_rows
                state['last_commitment'] = loss_sums[3] / trained_rows

            recent_chunks = state['recent_chunks']
            recent_chunks.append(X_chunk)
            if len(recent_chunks) > 3:
                recent_chunks.pop(0)

            if state['chunks'] % args.eval_frequency == 0 and state['trained_rows']:
                record_progress(base, state)

            del X_chunk

        del df, refs
        gc.collect()

    for base, state in train_states.items():
        if state['samples'] == 0:
            print(f"Skipping {base}: no training rows found")
            del models[base]
            continue

        flushed = len(state['buffer']) > 0
        if flushed:
            # Only this final update may be shorter than the configured batch.
            final_rows = len(state['buffer'])
            final_losses = train_vqvae_batch(
                state['model'], state['optimizer'], state['buffer'], device,
            )
            state['trained_rows'] += final_rows
            state['scheduler'].step(final_losses[0])
            state['last_codebook'] = final_losses[2]
            state['last_commitment'] = final_losses[3]
            state['buffer'] = np.empty((0, len(numerical_cols)), dtype=np.float32)

        history = state['history']
        if not history.samples_processed or history.samples_processed[-1] != state['samples']:
            record_progress(base, state)
        history.save_history()
        history.plot_training_progress()
        history.print_summary()

        best_params = {
            'num_embeddings': args.num_embeddings,
            'embedding_dim': args.embedding_dim,
            'hidden_dim': args.hidden_dim,
            'commitment_cost': args.commitment_cost,
            'lr': args.lr,
            'epochs_per_chunk': args.epochs_per_chunk,
        }
        model_specification = {
            **MODEL_SPECIFICATION,
            'model_role': 'pathogenic_downstream',
            'training_data': 'CADD PCA parquet chunks' if PCA_MODE else 'configured input data',
            'feature_mode': 'pca_components' if PCA_MODE else 'numeric_columns',
            'nucleotide_type': base,
            'input_path': str(Path(input_path).expanduser().resolve()),
            'numerical_columns': numerical_cols,
            'input_dim': len(numerical_cols),
            'categorical_evaluation': 'skipped_no_categorical_columns',
        }
        checkpoint = {
            'state_dict': state['model'].state_dict(),
            'best_params': best_params,
            'input_dim': len(numerical_cols),
            'numerical_cols': numerical_cols,
            'model_specification': model_specification,
            'feature_scaler': feature_scaler_state(),
            'training_samples': state['samples'],
        }
        torch.save(checkpoint, state['model_path'])
        metadata_path = state['model_path'].with_suffix('.metadata.json')
        with open(metadata_path, 'w') as metadata_file:
            json.dump({
                **model_specification,
                'best_params': best_params,
                'training_samples': state['samples'],
            }, metadata_file, indent=2)
        print(f"Saved model: {state['model_path']}")
        print(f"Saved model metadata: {metadata_path}")
        state['recent_chunks'].clear()

    return models


def train_vqvae_for_nucleotide(input_path, nucleotide_type, train_chunks, val_chunks,
                               test_chunks, args, mode='chunked'):
    """Load or train, save, and evaluate one nucleotide-specific VQ-VAE."""
    first_file = train_chunks[0]
    X_first, _, numerical_cols, _ = read_chunk(
        first_file, include_categorical=False, nucleotide_type=nucleotide_type
    )
    input_dim = X_first.shape[1]
    del X_first
    gc.collect()
    if input_dim == 0:
        print(f"Skipping {nucleotide_type}: no numerical features found")
        return

    model_path = get_model_path(
        input_path,
        args.num_embeddings if args.no_autotune else None,
        args.embedding_dim if args.no_autotune else None,
        mode=mode,
        nucleotide_type=nucleotide_type,
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*70}\nVQ-VAE for Ref={nucleotide_type} ({device})\n{'='*70}")

    model = None
    checkpoint = None
    if not args.force_retrain and model_path.exists():
        try:
            checkpoint = load_model_safe(model_path, input_dim, device)
            best_params = checkpoint.get('best_params', {})
            model = VQVAE(
                input_dim=input_dim,
                num_embeddings=best_params.get('num_embeddings', args.num_embeddings),
                embedding_dim=best_params.get('embedding_dim', args.embedding_dim),
                hidden_dim=best_params.get('hidden_dim', args.hidden_dim),
                commitment_cost=best_params.get('commitment_cost', args.commitment_cost),
            ).to(device)
            model.load_state_dict(checkpoint['state_dict'])
            print(f"Loaded model for {nucleotide_type} from {model_path}")
        except Exception as exc:
            print(f"Could not load {model_path}: {exc}; training a replacement")
            model = None

    if model is None:
        if not args.no_autotune and val_chunks:
            best_params = tune_vqvae_hyperparameters_chunked(
                train_chunks, val_chunks, max_trials=args.max_trials,
                nucleotide_type=nucleotide_type,
            )
            best_params = best_params or {}
            num_embeddings = best_params.get('num_embeddings', args.num_embeddings)
            embedding_dim = best_params.get('embedding_dim', args.embedding_dim)
            hidden_dim = best_params.get('hidden_dim', args.hidden_dim)
            commitment_cost = best_params.get('commitment_cost', args.commitment_cost)
            lr = best_params.get('lr', args.lr)
            epochs_per_chunk = best_params.get('epochs_per_chunk', args.epochs_per_chunk)
        else:
            num_embeddings = args.num_embeddings
            embedding_dim = args.embedding_dim
            hidden_dim = args.hidden_dim
            commitment_cost = args.commitment_cost
            lr = args.lr
            epochs_per_chunk = args.epochs_per_chunk
            best_params = {
                'num_embeddings': num_embeddings,
                'embedding_dim': embedding_dim,
                'hidden_dim': hidden_dim,
                'commitment_cost': commitment_cost,
                'lr': lr,
                'epochs_per_chunk': epochs_per_chunk,
            }

        model = VQVAE(
            input_dim=input_dim,
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            commitment_cost=commitment_cost,
        ).to(device)
        history_dir = profile_output_path(
            Path(__file__).resolve().parent / 'training_history' / 'VQVAE', FEATURE_PROFILE
        ) / nucleotide_type
        try:
            model, history = train_vqvae_chunked(
                model, train_chunks, num_embeddings=num_embeddings,
                embedding_dim=embedding_dim, epochs_per_chunk=epochs_per_chunk,
                lr=lr, batch_size=args.batch_size, device=device,
                eval_frequency=args.eval_frequency, nucleotide_type=nucleotide_type,
                history_save_dir=history_dir,
            )
        except ValueError as exc:
            print(f"Skipping {nucleotide_type}: {exc}")
            return

        model_specification = {
            **MODEL_SPECIFICATION,
            'model_role': 'pathogenic_downstream',
            'training_data': 'CADD PCA parquet chunks' if PCA_MODE else 'configured input data',
            'feature_mode': 'pca_components' if PCA_MODE else 'numeric_columns',
            'nucleotide_type': nucleotide_type,
            'input_path': str(Path(input_path).expanduser().resolve()),
            'numerical_columns': numerical_cols,
            'input_dim': input_dim,
            'categorical_evaluation': 'skipped_no_categorical_columns',
        }
        checkpoint = {
            'state_dict': model.state_dict(),
            'best_params': best_params,
            'input_dim': input_dim,
            'numerical_cols': numerical_cols,
            'model_specification': model_specification,
            'feature_scaler': feature_scaler_state(),
            'training_samples': history.samples_processed[-1] if history.samples_processed else 0,
        }
        torch.save(checkpoint, model_path)
        metadata_path = model_path.with_suffix('.metadata.json')
        with open(metadata_path, 'w') as metadata_file:
            json.dump({
                **model_specification,
                'best_params': best_params,
                'training_samples': checkpoint['training_samples'],
            }, metadata_file, indent=2)
        print(f"Saved model: {model_path}")
        print(f"Saved model metadata: {metadata_path}")

    if test_chunks:
        evaluate_on_test_chunked(
            test_chunks, model, batch_size=args.batch_size, device=device,
            nucleotide_type=nucleotide_type,
        )
    else:
        print(f"No test chunks available for {nucleotide_type} evaluation.")


def train_vqvae_single_for_nucleotide(input_path, nucleotide_type, train_df, val_df,
                                      test_df, args):
    """Train and evaluate one nucleotide-specific VQ-VAE from a TSV split."""
    if 'Ref' not in train_df.columns:
        raise ValueError("Input TSV must contain a 'Ref' column for nucleotide-specific training")
    base_mask = normalize_reference_bases(train_df['Ref']) == nucleotide_type
    train_base = train_df.loc[base_mask]
    val_base = val_df.loc[normalize_reference_bases(val_df['Ref']) == nucleotide_type]
    test_base = test_df.loc[normalize_reference_bases(test_df['Ref']) == nucleotide_type]
    if train_base.empty:
        print(f"Skipping {nucleotide_type}: no training rows found")
        return

    numerical_cols = get_numerical_columns(train_base)
    input_dim = len(numerical_cols)
    model_path = get_model_path(
        input_path,
        args.num_embeddings if args.no_autotune else None,
        args.embedding_dim if args.no_autotune else None,
        mode='single', nucleotide_type=nucleotide_type,
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = None
    if not args.force_retrain and model_path.exists():
        try:
            checkpoint = load_model_safe(model_path, input_dim, device)
            params = checkpoint.get('best_params', {})
            model = VQVAE(
                input_dim=input_dim,
                num_embeddings=params.get('num_embeddings', args.num_embeddings),
                embedding_dim=params.get('embedding_dim', args.embedding_dim),
                hidden_dim=params.get('hidden_dim', args.hidden_dim),
                commitment_cost=params.get('commitment_cost', args.commitment_cost),
            ).to(device)
            model.load_state_dict(checkpoint['state_dict'])
        except Exception as exc:
            print(f"Could not load {model_path}: {exc}; training a replacement")
            model = None

    if model is None:
        if not args.no_autotune and not val_base.empty:
            params = tune_vqvae_hyperparameters_single(
                train_base, val_base, max_trials=args.max_trials
            ) or {}
        else:
            params = {}
        num_embeddings = params.get('num_embeddings', args.num_embeddings)
        embedding_dim = params.get('embedding_dim', args.embedding_dim)
        hidden_dim = params.get('hidden_dim', args.hidden_dim)
        commitment_cost = params.get('commitment_cost', args.commitment_cost)
        lr = params.get('lr', args.lr)
        epochs = params.get('epochs', args.epochs)
        model, numerical_cols = train_vqvae_single(
            train_base, val_base, num_embeddings=num_embeddings,
            embedding_dim=embedding_dim, hidden_dim=hidden_dim,
            commitment_cost=commitment_cost, epochs=epochs, lr=lr,
            batch_size=args.batch_size, device=device,
        )
        model_specification = {
            **MODEL_SPECIFICATION,
            'training_data': 'configured input data',
            'feature_mode': 'numeric_columns',
            'nucleotide_type': nucleotide_type,
            'input_path': str(Path(input_path).expanduser().resolve()),
            'numerical_columns': numerical_cols,
            'input_dim': input_dim,
            'categorical_evaluation': 'skipped_no_categorical_columns',
        }
        best_params = {
            'num_embeddings': num_embeddings, 'embedding_dim': embedding_dim,
            'hidden_dim': hidden_dim, 'commitment_cost': commitment_cost,
            'lr': lr, 'epochs': epochs,
        }
        torch.save({
            'state_dict': model.state_dict(), 'best_params': best_params,
            'input_dim': input_dim, 'numerical_cols': numerical_cols,
            'model_specification': model_specification,
            'feature_scaler': feature_scaler_state(),
        }, model_path)
        with open(model_path.with_suffix('.metadata.json'), 'w') as metadata_file:
            json.dump({**model_specification, 'best_params': best_params}, metadata_file, indent=2)
        print(f"Saved model: {model_path}")
        print(f"Saved model metadata: {model_path.with_suffix('.metadata.json')}")

    if not test_base.empty:
        evaluate_on_test_single(
            test_base, model, numerical_cols, batch_size=args.batch_size,
            device=device, nucleotide_type=nucleotide_type,
        )
    else:
        print(f"No test rows available for {nucleotide_type} evaluation.")


def main():
    parser = argparse.ArgumentParser(description='VQ-VAE on Numerical Data with Chunked Processing')
    parser.add_argument('input_path', type=str, 
                        help='Path to TSV file OR directory containing parquet chunks')
    parser.add_argument('--num-embeddings', type=int, default=256, help='Number of codebook embeddings')
    parser.add_argument('--embedding-dim', type=int, default=64, help='Embedding dimension')
    parser.add_argument('--hidden-dim', type=int, default=128, help='Hidden layer dimension')
    parser.add_argument('--commitment-cost', type=float, default=0.25, help='Commitment cost')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs (single file mode)')
    parser.add_argument('--epochs-per-chunk', type=int, default=1, help='Epochs per chunk (chunked mode)')
    parser.add_argument('--batch-size', type=int, default=512, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--no-autotune', action='store_true', help='Skip hyperparameter tuning')
    parser.add_argument('--max-trials', type=int, default=8, help='Maximum tuning trials')
    parser.add_argument('--force-retrain', action='store_true', help='Force retraining even if model exists')
    parser.add_argument('--train-ratio', type=float, default=0.7, help='Training ratio')
    parser.add_argument('--val-ratio', type=float, default=0.15, help='Validation ratio')
    parser.add_argument('--test-ratio', type=float, default=0.15, help='Test ratio')
    parser.add_argument('--eval-frequency', type=int, default=1, help='Evaluate after every N chunks (chunked mode)')
    parser.add_argument('--max-chunks', type=int, default=None, help='Maximum number of chunks to use (chunked mode)')
    parser.add_argument('--random-state', type=int, default=42, help='Random seed for shuffling/reproducibility')
    parser.add_argument('--pca', action='store_true', help='Use PCA mode: PC1, PC2, ... as features')
    parser.add_argument('--feature-profile', choices=('clinvar', 'screen'), default='clinvar')
    parser.add_argument('--model-dir', type=Path, help='Directory for saved codebooks')
    args = parser.parse_args()
    if args.batch_size < 2:
        parser.error('--batch-size must be at least 2 for BatchNorm training')
    if args.epochs_per_chunk < 1:
        parser.error('--epochs-per-chunk must be positive')
    if args.eval_frequency < 1:
        parser.error('--eval-frequency must be positive')
    
    # Set global PCA_MODE
    global PCA_MODE, FEATURE_PROFILE, MODEL_OUTPUT_DIR, SCREEN_SCALER
    PCA_MODE = args.pca
    FEATURE_PROFILE = args.feature_profile
    MODEL_SPECIFICATION['feature_profile'] = FEATURE_PROFILE
    MODEL_OUTPUT_DIR = args.model_dir
    SCREEN_SCALER = None
    if FEATURE_PROFILE == 'screen' and PCA_MODE:
        parser.error('SCREEN uses its configured features directly; omit --pca')
    
    input_path = Path(args.input_path).expanduser()
    if FEATURE_PROFILE == 'screen' and not input_path.is_dir():
        parser.error('SCREEN input must be a directory of CADD Parquet chunks')
    
    if not input_path.exists():
        print(f"Error: Path {input_path} not found.")
        sys.exit(1)
    
    print("="*70)
    print("VQ-VAE on Numerical Data with Chunked Processing")
    print("="*70)
    print(f"Input: {input_path}")
    print(f"PCA Mode: {'ON' if PCA_MODE else 'OFF'}")
    print(f"Feature profile: {FEATURE_PROFILE}")
    if FEATURE_PROFILE == 'screen':
        print(f"Features ({len(config.SCREEN_NUMERICAL_COLS)}): {config.SCREEN_NUMERICAL_COLS}")
    print(f"Num embeddings: {args.num_embeddings}")
    print(f"Embedding dim: {args.embedding_dim}")
    print(f"Hidden dim: {args.hidden_dim}")
    print(f"Commitment cost: {args.commitment_cost}")
    print(f"Batch size: {args.batch_size}")
    print(f"Autotune: {'DISABLED' if args.no_autotune else 'ENABLED'}")
    print(f"Force retrain: {'YES' if args.force_retrain else 'NO'}")
    print(f"Split: Train={args.train_ratio}, Val={args.val_ratio}, Test={args.test_ratio}")
    print("="*70)
    
    # Determine mode: chunked or single file
    if input_path.is_dir():
        mode = 'chunked'
        print("\nMODE: CHUNKED (Processing parquet chunks)")
        
        # Get chunk files
        chunk_files = get_chunk_files(input_path)
        if not chunk_files:
            print(f"Error: No chunk files found in {input_path}")
            sys.exit(1)
        
        if args.max_chunks is not None:
            chunk_files = chunk_files[:args.max_chunks]
        
        print(f"Total chunks available: {len(chunk_files)}")
        
        # Split into train, validation, test
        train_chunks, val_chunks, test_chunks = split_chunks(
            chunk_files,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            random_state=args.random_state
        )
        
        if not train_chunks:
            print("Error: No training chunks available.")
            sys.exit(1)
        
        if FEATURE_PROFILE == 'screen':
            SCREEN_SCALER = fit_screen_scaler(train_chunks)

        if args.no_autotune or not val_chunks:
            models = train_vqvae_all_nucleotides_chunked(input_path, train_chunks, args)
            for nucleotide_type, model in models.items():
                if test_chunks:
                    evaluate_on_test_chunked(
                        test_chunks, model, batch_size=args.batch_size,
                        nucleotide_type=nucleotide_type,
                    )
                else:
                    print(f"No test chunks available for {nucleotide_type} evaluation.")
        else:
            # Hyperparameter tuning performs additional reads for each trial.
            for nucleotide_type in ('A', 'T', 'G', 'C'):
                train_vqvae_for_nucleotide(
                    input_path, nucleotide_type, train_chunks, val_chunks,
                    test_chunks, args, mode='chunked',
                )
    
    else:
        mode = 'single'
        print("\nMODE: SINGLE FILE (Processing TSV)")
        
        # Load and split data
        train_df, val_df, test_df = load_data_tsv(
            input_path,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            random_state=args.random_state
        )
        
        if 'Ref' not in train_df.columns:
            raise ValueError("Input TSV must contain a 'Ref' column for nucleotide-specific training")
        for nucleotide_type in ('A', 'T', 'G', 'C'):
            train_vqvae_single_for_nucleotide(
                input_path, nucleotide_type, train_df, val_df, test_df, args
            )
    
    print("\n" + "="*70)
    print("Done!")
    print("="*70)


if __name__ == "__main__":
    main()
