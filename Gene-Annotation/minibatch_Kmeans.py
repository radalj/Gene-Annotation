"""
MiniBatch K-means Clustering - Optimized with Dynamic Batching
Supports both single TSV file and chunked parquet data
Memory-efficient: batches chunks until reaching target size
Shows entropy-based progress tracking
Uses config.CLINVAR_NUMERICAL_COLS for training and config.CLINVAR_CATEGORICAL_COLS for evaluation
ALWAYS EXCLUDES positional columns (#Chrom, Pos, Ref, Alt) from training features.
Supports PCA mode: uses PC1, PC2, ... columns as features.
"""

import os
# Disable GPU for TensorFlow to avoid conflicts
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from pathlib import Path
from itertools import product
import random
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import evaluate
import argparse
import sys
import config
from feature_profiles import read_profile_parquet, screen_columns, profile_output_path
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import pickle
import json
import warnings
import umap
import glob
import gc
import time
from datetime import datetime
from collections import Counter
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
ENCODED_REF_CODES = {0: 'A', 1: 'C', 2: 'G', 3: 'T'}


def normalize_reference_bases(values):
    """Normalize raw Ref bases and pandas categorical codes to A/T/G/C labels."""
    numeric = pd.to_numeric(values, errors='coerce')
    non_missing = numeric.dropna()
    if len(non_missing) and non_missing.isin([-1, 0, 1, 2, 3]).all():
        return numeric.map(ENCODED_REF_CODES).fillna('').astype(str)
    return values.astype(str).str.strip().str.upper()


MODEL_SPECIFICATION = {
    'model_role': 'pathogenic_downstream',
    'model_description': 'Pathogenic downstream MiniBatch K-means model',
    'training_data': 'CADD PCA parquet chunks',
    'feature_mode': 'pca_components',
    'categorical_evaluation': 'skipped_when_no_categorical_columns_are_available',
}


class TrainingHistory:
    """Track and visualize training history."""
    
    def __init__(self, save_dir="training_history"):
        repo_root = Path(__file__).resolve().parent
        save_dir = profile_output_path(repo_root / save_dir / "kmeans", FEATURE_PROFILE)
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # History tracking
        self.batch_numbers = []
        self.samples_processed = []
        self.inertia = []
        self.entropy = []  # Cluster entropy (lower is better)
        self.silhouette_scores = []
        self.calinski_harabasz = []
        self.davies_bouldin = []
        self.used_clusters = []
        self.timestamps = []
        self.batch_sizes = []
        
        # For tracking cluster distributions
        self.cluster_distributions = []
        
    def add_entry(self, batch_num, samples_total, kmeans, X_batch, labels, metrics, batch_size):
        """Add a training history entry."""
        self.batch_numbers.append(batch_num)
        self.samples_processed.append(samples_total)
        self.batch_sizes.append(batch_size)
        self.timestamps.append(datetime.now())
        
        # Get inertia from kmeans
        if hasattr(kmeans, 'inertia_'):
            self.inertia.append(kmeans.inertia_)
        else:
            self.inertia.append(None)
        
        # Metrics - convert numpy types to Python types
        self.entropy.append(float(metrics.get('entropy')) if metrics.get('entropy') is not None else None)
        self.silhouette_scores.append(float(metrics.get('silhouette')) if metrics.get('silhouette') is not None else None)
        self.calinski_harabasz.append(float(metrics.get('calinski_harabasz')) if metrics.get('calinski_harabasz') is not None else None)
        self.davies_bouldin.append(float(metrics.get('davies_bouldin')) if metrics.get('davies_bouldin') is not None else None)
        self.used_clusters.append(int(metrics.get('used_clusters')) if metrics.get('used_clusters') is not None else 0)
        
        # Cluster distribution - convert numpy ints to Python ints
        unique, counts = np.unique(labels, return_counts=True)
        self.cluster_distributions.append({int(k): int(v) for k, v in zip(unique, counts)})
        
    def save_history(self):
        """Save history to JSON file with proper type conversion."""
        history_data = {
            'batch_numbers': [int(x) for x in self.batch_numbers],
            'samples_processed': [int(x) for x in self.samples_processed],
            'batch_sizes': [int(x) for x in self.batch_sizes],
            'inertia': [float(x) if x is not None else None for x in self.inertia],
            'entropy': [float(x) if x is not None else None for x in self.entropy],
            'silhouette_scores': [float(x) if x is not None else None for x in self.silhouette_scores],
            'calinski_harabasz': [float(x) if x is not None else None for x in self.calinski_harabasz],
            'davies_bouldin': [float(x) if x is not None else None for x in self.davies_bouldin],
            'used_clusters': [int(x) for x in self.used_clusters],
            'timestamps': [str(t) for t in self.timestamps],
            'cluster_distributions': self.cluster_distributions
        }
        
        with open(self.save_dir / "training_history.json", 'w') as f:
            json.dump(history_data, f, indent=2)
    
    def plot_training_progress(self):
        """Plot training progress over batches."""
        if len(self.batch_numbers) < 2:
            print("Need at least 2 batches for plotting.")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('K-means Training Progress Over Batches', fontsize=16)
        
        # 1. Inertia (if available)
        ax = axes[0, 0]
        valid_inertia = [(i, v) for i, v in enumerate(self.inertia) if v is not None]
        if valid_inertia:
            idx, vals = zip(*valid_inertia)
            ax.plot(idx, vals, 'b-', linewidth=2)
            ax.fill_between(idx, vals, alpha=0.3)
            ax.set_xlabel('Batch Number')
            ax.set_ylabel('Inertia')
            ax.set_title('Inertia (Lower is Better)')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No inertia data', ha='center', va='center')
        
        # 2. Entropy (lower is better)
        ax = axes[0, 1]
        valid_entropy = [(i, v) for i, v in enumerate(self.entropy) if v is not None]
        if valid_entropy:
            idx, vals = zip(*valid_entropy)
            ax.plot(idx, vals, 'cyan', linewidth=2)
            ax.fill_between(idx, vals, alpha=0.3, color='cyan')
            ax.set_xlabel('Batch Number')
            ax.set_ylabel('Entropy')
            ax.set_title('Cluster Entropy (Lower is Better)')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No entropy data', ha='center', va='center')
        
        # 3. Silhouette Score
        ax = axes[0, 2]
        valid_sil = [(i, v) for i, v in enumerate(self.silhouette_scores) if v is not None]
        if valid_sil:
            idx, vals = zip(*valid_sil)
            ax.plot(idx, vals, 'g-', linewidth=2)
            ax.fill_between(idx, vals, alpha=0.3, color='green')
            ax.set_xlabel('Batch Number')
            ax.set_ylabel('Silhouette Score')
            ax.set_title('Silhouette Score (Higher is Better)')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No silhouette data', ha='center', va='center')
        
        # 4. Calinski-Harabasz Score
        ax = axes[1, 0]
        valid_ch = [(i, v) for i, v in enumerate(self.calinski_harabasz) if v is not None]
        if valid_ch:
            idx, vals = zip(*valid_ch)
            ax.plot(idx, vals, 'r-', linewidth=2)
            ax.fill_between(idx, vals, alpha=0.3, color='red')
            ax.set_xlabel('Batch Number')
            ax.set_ylabel('Calinski-Harabasz')
            ax.set_title('Calinski-Harabasz (Higher is Better)')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No CH data', ha='center', va='center')
        
        # 5. Used Clusters
        ax = axes[1, 1]
        ax.plot(self.batch_numbers, self.used_clusters, 'purple', linewidth=2)
        ax.fill_between(self.batch_numbers, self.used_clusters, alpha=0.3, color='purple')
        ax.axhline(y=len(self.cluster_distributions[0]) if self.cluster_distributions else 0, 
                   color='gray', linestyle='--', label='Initial clusters')
        ax.set_xlabel('Batch Number')
        ax.set_ylabel('Used Clusters')
        ax.set_title(f'Used Clusters')
        ax.grid(True, alpha=0.3)
        
        # 6. Samples Processed
        ax = axes[1, 2]
        ax.bar(self.batch_numbers, self.batch_sizes, alpha=0.7, color='teal')
        ax.set_xlabel('Batch Number')
        ax.set_ylabel('Samples in Batch')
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
        fig.suptitle('K-means Training Progress - Combined Metrics', fontsize=14)
        
        # Normalize metrics for combined view
        metrics_to_plot = []
        labels = []
        
        # Entropy (lower is better - invert)
        valid_entropy = [v for v in self.entropy if v is not None]
        if valid_entropy:
            entropy_inv = np.array([1.0/(v+1e-10) if v is not None else np.nan for v in self.entropy])
            entropy_norm = (entropy_inv - np.nanmin(entropy_inv)) / (np.nanmax(entropy_inv) - np.nanmin(entropy_inv) + 1e-10)
            metrics_to_plot.append(entropy_norm)
            labels.append('Entropy-inv (norm)')
        
        # Silhouette (higher is better)
        valid_sil = [v for v in self.silhouette_scores if v is not None]
        if valid_sil:
            sil_norm = np.array([v if v is not None else np.nan for v in self.silhouette_scores])
            sil_norm = (sil_norm - np.nanmin(sil_norm)) / (np.nanmax(sil_norm) - np.nanmin(sil_norm) + 1e-10)
            metrics_to_plot.append(sil_norm)
            labels.append('Silhouette (norm)')
        
        # Used clusters (as proportion)
        if self.used_clusters:
            max_clusters = self.num_clusters if hasattr(self, 'num_clusters') else max(self.used_clusters)
            used_norm = np.array(self.used_clusters) / max_clusters
            metrics_to_plot.append(used_norm)
            labels.append(f'Used Clusters/{max_clusters}')
        
        # Plot all metrics
        if metrics_to_plot:
            for i, (metric, label) in enumerate(zip(metrics_to_plot, labels)):
                ax.plot(self.batch_numbers, metric, linewidth=2, label=label, alpha=0.8)
        
        ax.set_xlabel('Batch Number')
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
        print(f"Total batches processed: {len(self.batch_numbers)}")
        print(f"Total samples processed: {self.samples_processed[-1] if self.samples_processed else 0:,}")
        
        # Only show metrics if we have data
        if len(self.batch_numbers) == 0:
            print("No training data processed yet.")
            print("="*70)
            return
        
        # Get latest metrics
        latest_entropy = self.entropy[-1] if self.entropy else None
        latest_sil = self.silhouette_scores[-1] if self.silhouette_scores else None
        latest_ch = self.calinski_harabasz[-1] if self.calinski_harabasz else None
        latest_db = self.davies_bouldin[-1] if self.davies_bouldin else None
        latest_used = self.used_clusters[-1] if self.used_clusters else None
        
        print(f"\nLatest metrics:")
        print(f"  Cluster Entropy: {latest_entropy:.4f}" if latest_entropy else "  Entropy: N/A")
        print(f"  Silhouette: {latest_sil:.4f}" if latest_sil else "  Silhouette: N/A")
        print(f"  Calinski-Harabasz: {latest_ch:.2f}" if latest_ch else "  CH: N/A")
        print(f"  Davies-Bouldin: {latest_db:.4f}" if latest_db else "  DB: N/A")
        print(f"  Used clusters: {latest_used}")
        
        # Show improvement
        if len(self.entropy) >= 2:
            first_entropy = self.entropy[0]
            last_entropy = self.entropy[-1]
            if first_entropy and last_entropy:
                improvement = (first_entropy - last_entropy) / first_entropy * 100
                print(f"\nEntropy improvement: {improvement:+.1f}%")
        
        print("="*70)


class MiniBatchKMeansClusterer:
    """MiniBatch K-means clustering with dynamic batching support."""
    
    def __init__(self, num_clusters=32, target_batch_size=262144, max_iter=50,
                 random_state=42, metric_sample_size=10000):
        self.num_clusters = num_clusters
        self.target_batch_size = target_batch_size
        self.max_iter = max_iter
        self.random_state = random_state
        self.metric_sample_size = metric_sample_size
        self.kmeans = None
        self.scaler = StandardScaler()
        self.fit_time = 0
        self.is_fitted = False
        self.n_features = None
        self.numerical_cols = None
        self.categorical_cols = None
        self.history = TrainingHistory()
        self.batch_count = 0
        self.total_samples = 0
        self.scaler_is_fitted = False

    def fit_scaler_chunked(self, chunk_generator):
        """Fit one stable scaler in a streaming pass before clustering."""
        samples = 0
        print("\nFitting StandardScaler in a streaming pre-pass...")
        for X_chunk in chunk_generator:
            self.scaler.partial_fit(X_chunk)
            samples += len(X_chunk)
        if samples == 0:
            raise ValueError("No samples were available for scaler fitting")
        self.scaler_is_fitted = True
        print(f"Scaler fitted on {samples:,} samples; statistics are now frozen")
        return self
        
    def fit(self, X, is_chunk=False):
        """Fit or partial fit on data."""
        if not self.scaler_is_fitted:
            self.scaler.fit(X)
            self.scaler_is_fitted = True
        X_scaled = self.scaler.transform(X)

        if not self.is_fitted:
            self.n_features = X.shape[1]
            actual_batch_size = min(self.target_batch_size, len(X_scaled))
            
            self.kmeans = MiniBatchKMeans(
                n_clusters=self.num_clusters,
                batch_size=actual_batch_size,
                max_iter=self.max_iter,
                random_state=self.random_state,
                n_init=1,
                reassignment_ratio=0.01,
                max_no_improvement=10,
                verbose=0,
                compute_labels=False
            )
            self.kmeans.partial_fit(X_scaled)
            self.is_fitted = True
        else:
            self.kmeans.partial_fit(X_scaled)
        return self
    
    def fit_from_dataframe(self, df, numerical_cols=None):
        """
        Fit on a single DataFrame (for TSV file mode).
        ALWAYS excludes columns in EXCLUDED_COLS.
        If PCA_MODE is True, uses PC columns as features.
        """
        if FEATURE_PROFILE == 'screen':
            numerical_cols = screen_columns(df.columns)
        if numerical_cols is None:
            if PCA_MODE:
                # Use PC1, PC2, ... columns
                numerical_cols = [col for col in df.columns if col.startswith('PC') and col not in EXCLUDED_COLS]
            else:
                numerical_cols = []
                for col in df.columns:
                    if col in EXCLUDED_COLS or col.startswith('#'):
                        continue
                    if pd.api.types.is_numeric_dtype(df[col]):
                        numerical_cols.append(col)
        else:
            # Filter out excluded columns even if they were passed
            numerical_cols = [col for col in numerical_cols if col not in EXCLUDED_COLS and not col.startswith('#')]
            
        self.numerical_cols = numerical_cols
        X = df[numerical_cols].values
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        print(f"\nFitting on DataFrame with {len(X):,} samples and {len(numerical_cols)} features")
        print(f"Features used: {numerical_cols}")
        self.fit(X)
        
        del X
        gc.collect()
        return self
    
    def fit_chunked(self, chunk_generator, eval_every=1, max_batches=None):
        """
        Fit using a generator of chunks with dynamic batching.
        Batches chunks until reaching target_batch_size.
        
        Args:
            chunk_generator: Generator yielding X chunks
            eval_every: Evaluate every N batches
            max_batches: Maximum number of batches to process
        """
        start_time = time.time()
        
        print("\n" + "="*70)
        print("STARTING TRAINING WITH DYNAMIC BATCHING")
        print("="*70)
        print(f"Target batch size: {self.target_batch_size:,} samples")
        print(f"Evaluation frequency: Every {eval_every} batch(es)")
        print(f"{'Batch':>6} {'Samples':>12} {'Total':>14} {'Entropy':>12} {'Inertia':>14} {'Used':>8}")
        print("-"*70)
        
        # Accumulate chunks until reaching target size
        current_batch = []
        current_batch_size = 0
        total_batches = 0
        
        for X_chunk in chunk_generator:
            current_batch.append(X_chunk)
            current_batch_size += len(X_chunk)
            self.total_samples += len(X_chunk)
            
            # When we have enough samples, process the batch
            if current_batch_size >= self.target_batch_size:
                # Combine chunks into one batch
                X_batch = np.vstack(current_batch)
                total_batches += 1
                self.batch_count += 1
                
                # Fit on this batch
                self.fit(X_batch, is_chunk=True)
                
                # Evaluate
                if total_batches % eval_every == 0:
                    self._evaluate_batch(X_batch, total_batches)
                
                # Clear batch
                del X_batch
                for chunk in current_batch:
                    del chunk
                current_batch = []
                current_batch_size = 0
                gc.collect()
                
                # Check max batches
                if max_batches and total_batches >= max_batches:
                    break
        
        # Process remaining data
        if current_batch:
            X_batch = np.vstack(current_batch)
            total_batches += 1
            self.batch_count += 1
            self.fit(X_batch, is_chunk=True)
            
            if total_batches % eval_every == 0:
                self._evaluate_batch(X_batch, total_batches)
            
            del X_batch
            for chunk in current_batch:
                del chunk
            gc.collect()
        
        self.fit_time = time.time() - start_time
        print("-"*70)
        print(f"Training completed in {self.fit_time:.2f} seconds")
        print(f"Processed {self.total_samples:,} samples across {total_batches} batches")
        
        # Save and plot history
        self.history.save_history()
        self.history.plot_training_progress()
        self.history.print_summary()
        
        return self
    
    def _evaluate_batch(self, X_batch, batch_num):
        """Evaluate a batch and update history."""
        X_scaled = self.scaler.transform(X_batch)
        labels = self.kmeans.predict(X_scaled)
        
        # Calculate inertia manually
        inertia = 0.0
        centers = self.kmeans.cluster_centers_
        for i, label in enumerate(labels):
            inertia += np.sum((X_scaled[i] - centers[label]) ** 2)
        
        # Calculate entropy (fast)
        entropy = self._calculate_entropy(labels)
        
        # Get metrics
        metrics = self.compute_clustering_metrics(
            X_scaled, labels, silhouette_sample_size=self.metric_sample_size
        )
        metrics['entropy'] = entropy
        
        # Update history
        self.history.num_clusters = self.num_clusters
        self.history.add_entry(
            batch_num,
            self.total_samples,
            self.kmeans,
            X_batch,
            labels,
            metrics,
            len(X_batch)
        )
        
        # Print progress
        print(f"{batch_num:6d} {len(X_batch):12,d} {self.total_samples:14,d} "
            f"{entropy:12.4f} {inertia:14.2f} {metrics.get('used_clusters', 0):8d}")
        
        del labels, X_scaled
        gc.collect()
    
    def _calculate_entropy(self, labels):
        """Calculate entropy of cluster assignments. Lower = more concentrated clusters."""
        counts = Counter(labels)
        total = sum(counts.values())
        probs = [c/total for c in counts.values()]
        return -sum(p * np.log2(p) for p in probs if p > 0)
    
    def predict(self, X):
        """Predict cluster labels."""
        if self.kmeans is None:
            raise ValueError("Model not fitted yet.")
        X_scaled = self.scaler.transform(X)
        return self.kmeans.predict(X_scaled)
    
    def get_cluster_centers(self):
        return self.scaler.inverse_transform(self.kmeans.cluster_centers_) if self.kmeans else None
    
    def compute_clustering_metrics(
        self, X_scaled, labels, silhouette_sample_size=None
    ):
        """Compute clustering metrics."""
        unique, counts = np.unique(labels, return_counts=True)
        metrics = {
            'silhouette': None,
            'used_clusters': len(unique),
            'cluster_sizes': {
                int(k): int(v) for k, v in zip(unique, counts)
            },
            'min_cluster_size': int(counts.min()) if len(counts) > 0 else 0,
            'max_cluster_size': int(counts.max()) if len(counts) > 0 else 0,
            'avg_cluster_size': float(counts.mean()) if len(counts) > 0 else 0.0,
        }

        if len(unique) >= 2:
            try:
                sample_size = silhouette_sample_size
                if sample_size is not None:
                    sample_size = min(int(sample_size), len(X_scaled))
                metrics['silhouette'] = silhouette_score(
                    X_scaled,
                    labels,
                    sample_size=sample_size,
                    random_state=self.random_state,
                )
            except Exception as e:
                print(f"Warning: Could not compute silhouette score: {e}")

        try:
            metrics['calinski_harabasz'] = calinski_harabasz_score(X_scaled, labels)
            metrics['davies_bouldin'] = davies_bouldin_score(X_scaled, labels)
        except Exception as e:
            print(f"Warning: Could not compute CH/DB metrics: {e}")
            metrics['calinski_harabasz'] = None
            metrics['davies_bouldin'] = None
        return metrics
    
    def save_model(self, save_path):
        """Save model to disk."""
        if self.kmeans is None:
            print("Error: Model not trained yet.")
            return False
        
        try:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)

            model_specification = dict(MODEL_SPECIFICATION)
            model_specification['feature_profile'] = FEATURE_PROFILE
            model_specification['training_data'] = (
                'CADD PCA parquet chunks' if PCA_MODE else 'configured input data'
            )
            model_specification['feature_mode'] = (
                'pca_components' if PCA_MODE else 'numeric_columns'
            )
            model_specification['categorical_evaluation'] = (
                'available' if self.categorical_cols else 'skipped_no_categorical_columns'
            )
            
            model_data = {
                'num_clusters': self.num_clusters,
                'target_batch_size': self.target_batch_size,
                'max_iter': self.max_iter,
                'random_state': self.random_state,
                'metric_sample_size': self.metric_sample_size,
                'kmeans': self.kmeans,
                'scaler_mean': self.scaler.mean_,
                'scaler_scale': self.scaler.scale_,
                'fit_time': self.fit_time,
                'model_type': 'MiniBatchKMeansClusterer',
                'version': '3.0',
                'n_features': self.n_features,
                'is_fitted': self.is_fitted,
                'numerical_cols': self.numerical_cols,
                'categorical_cols': self.categorical_cols,
                'batch_count': self.batch_count,
                'total_samples': self.total_samples,
                'scaler_is_fitted': self.scaler_is_fitted,
                'pca_mode': PCA_MODE,
                'model_specification': model_specification,
            }
            
            with open(save_path, 'wb') as f:
                pickle.dump(model_data, f)

            metadata_path = save_path.with_suffix('.metadata.json')
            metadata = {
                key: value for key, value in model_data.items()
                if key not in {'kmeans'}
            }
            metadata.pop('scaler_mean', None)
            metadata.pop('scaler_scale', None)
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2, default=str)
            
            print(f"Model saved to: {save_path}")
            print(f"Model metadata saved to: {metadata_path}")
            return True
            
        except Exception as e:
            print(f"Error saving model: {e}")
            return False
    
    @classmethod
    def load_model(cls, load_path):
        """Load model from disk."""
        load_path = Path(load_path)
        if not load_path.exists():
            print(f"Error: Model file {load_path} not found.")
            return None
        
        try:
            with open(load_path, 'rb') as f:
                model_data = pickle.load(f)
            
            instance = cls(
                num_clusters=model_data['num_clusters'],
                target_batch_size=model_data.get('target_batch_size', 2000000),
                max_iter=model_data.get('max_iter', 50),
                random_state=model_data['random_state'],
                metric_sample_size=model_data.get('metric_sample_size', 10000)
            )
            
            instance.kmeans = model_data['kmeans']
            instance.scaler.mean_ = model_data['scaler_mean']
            instance.scaler.scale_ = model_data['scaler_scale']
            instance.fit_time = model_data['fit_time']
            instance.is_fitted = model_data.get('is_fitted', True)
            instance.n_features = model_data.get('n_features', len(model_data['scaler_mean']))
            instance.numerical_cols = model_data.get('numerical_cols')
            instance.categorical_cols = model_data.get('categorical_cols')
            instance.batch_count = model_data.get('batch_count', 0)
            instance.total_samples = model_data.get('total_samples', 0)
            instance.scaler_is_fitted = model_data.get('scaler_is_fitted', True)
            # Optionally restore PCA_MODE from model, but we can keep global as is.
            
            print(f"Model loaded from: {load_path}")
            print(f"  - Clusters: {instance.num_clusters}")
            print(f"  - Features: {instance.n_features}")
            print(f"  - Batches: {instance.batch_count}")
            print(f"  - Samples: {instance.total_samples:,}")
            print(f"  - Fit time: {instance.fit_time:.2f}s")
            return instance
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return None


def get_chunk_files(data_dir, pattern=None):
    """Get sorted parquet chunks, preferring named PCA chunks in PCA mode."""
    data_dir = Path(data_dir)
    if pattern is None:
        pattern = "*_pca.parquet" if PCA_MODE else "*.parquet"
    chunk_files = sorted(glob.glob(str(data_dir / pattern)))
    # Retain compatibility with PCA directories whose chunks do not use the
    # `_pca.parquet` suffix.
    if not chunk_files and PCA_MODE and pattern == "*_pca.parquet":
        chunk_files = sorted(glob.glob(str(data_dir / "*.parquet")))
    print(f"Found {len(chunk_files)} chunk files")
    return chunk_files


def get_numerical_columns(df):
    """
    Return list of numerical columns based on PCA_MODE.
    If PCA_MODE is True, return columns starting with 'PC' (PC1, PC2, ...).
    Otherwise, use the original logic: exclude EXCLUDED_COLS and non-numeric.
    """
    if FEATURE_PROFILE == 'screen':
        return screen_columns(df.columns)
    if PCA_MODE:
        # In PCA mode, use PC columns as numerical features
        pc_cols = [col for col in df.columns if col.startswith('PC')]
        # Also ensure they are numeric
        pc_cols = [col for col in pc_cols if pd.api.types.is_numeric_dtype(df[col])]
        return pc_cols
    else:
        # Original logic
        numerical = []
        for col in df.columns:
            if col in EXCLUDED_COLS or col.startswith('#'):
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                numerical.append(col)
        return numerical


def read_chunk(filepath, include_categorical=True, nucleotide_type=None):
    """
    Read a single chunk file and extract numerical and categorical data.
    Memory is freed after extracting the data.
    Uses ALL data from the chunk (no sampling).
    ALWAYS excludes columns in EXCLUDED_COLS.
    Supports PCA_MODE: uses PC columns as numerical features.
    
    Args:
        filepath: Path to parquet chunk file
        
    Returns:
        tuple: (X_numerical, cat_data, numerical_cols, categorical_cols)
    """
    df = read_profile_parquet(filepath, FEATURE_PROFILE)
    if nucleotide_type is not None:
        if 'Ref' not in df.columns:
            raise ValueError(f"{filepath} has no 'Ref' column for nucleotide-specific training")
        df = df.loc[normalize_reference_bases(df['Ref']) == nucleotide_type]
    
    # Determine numerical columns (respecting PCA_MODE)
    numerical_cols = get_numerical_columns(df)
    
    # If PCA_MODE is True, we ignore config.CLINVAR_NUMERICAL_COLS; otherwise we might still use config.
    # But we already have numerical_cols from get_numerical_columns.
    # For non-PCA mode, we could additionally filter by config, but we already exclude excluded cols.
    
    # If no numerical columns found, try to use config as fallback (for non-PCA)
    if not numerical_cols and not PCA_MODE and hasattr(config, 'CLINVAR_NUMERICAL_COLS'):
        numerical_cols = [col for col in config.CLINVAR_NUMERICAL_COLS if col in df.columns]
        numerical_cols = [col for col in numerical_cols if col not in EXCLUDED_COLS and not col.startswith('#')]
    
    # If still empty, auto-detect (already done in get_numerical_columns, but fallback)
    if not numerical_cols:
        for col in df.columns:
            if col in EXCLUDED_COLS or col.startswith('#'):
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                numerical_cols.append(col)
    
    # Get categorical columns from config (if any)
    categorical_cols = []
    if hasattr(config, 'CLINVAR_CATEGORICAL_COLS'):
        categorical_cols = [col for col in config.CLINVAR_CATEGORICAL_COLS if col in df.columns]
        # Exclude excluded and metadata
        categorical_cols = [col for col in categorical_cols if col not in EXCLUDED_COLS and col not in ['#Chrom', 'Pos'] and not col.startswith('#')]
    
    # Auto-detect additional categorical columns (exclude forbidden ones and numerical ones)
    if include_categorical and FEATURE_PROFILE != 'screen':
        for col in df.columns:
            if col in EXCLUDED_COLS or col in ['#Chrom', 'Pos'] or col.startswith('#'):
                continue
            if col in numerical_cols or col in categorical_cols:
                continue
            # In PCA mode, we also skip PC columns as categorical
            if PCA_MODE and col.startswith('PC'):
                continue
            if df[col].dtype == 'object' or df[col].dtype == 'category' or df[col].nunique() < 20:
                categorical_cols.append(col)
    else:
        categorical_cols = []
    
    # Remove duplicates
    categorical_cols = list(dict.fromkeys(categorical_cols))
    
    # Extract numerical features
    X = df[numerical_cols].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Encode categorical columns
    cat_data = None
    if categorical_cols:
        cat_data = df[categorical_cols].copy()
        for col in categorical_cols:
            if not pd.api.types.is_numeric_dtype(cat_data[col]):
                cat_data[col] = cat_data[col].astype('category').cat.codes
            else:
                cat_data[col] = cat_data[col].fillna(-1).astype(int)
        cat_data = cat_data.values
        cat_data = np.nan_to_num(cat_data, nan=-1).astype(int)
    
    # Free the DataFrame memory immediately
    del df
    gc.collect()
    
    return X, cat_data, numerical_cols, categorical_cols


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


def chunk_generator(chunk_files, sample_size=None, include_categorical=True, nucleotide_type=None):
    """Generator that yields chunks one at a time."""
    for i, filepath in enumerate(chunk_files):
        if i % 10 == 0:  # Only print every 10 chunks to reduce output
            print(f"\nLoading chunk {i+1}/{len(chunk_files)}: {Path(filepath).name}")
        X, cat_data, numerical_cols, categorical_cols = read_chunk(
            filepath, include_categorical=include_categorical,
            nucleotide_type=nucleotide_type,
        )
        
        if X is not None and len(X) > 0:
            yield X, cat_data, numerical_cols, categorical_cols, filepath
        
        # Force garbage collection after each chunk
        gc.collect()


def train_kmeans_chunked(train_chunks, num_clusters=32, target_batch_size=262144, max_iter=50,
                         random_state=42, eval_every=10, max_batches=None,
                         metric_sample_size=10000, nucleotide_type=None):
    """Train MiniBatch K-means using chunked data with dynamic batching."""
    print("\n" + "="*70)
    print("TRAINING K-MEANS WITH CHUNKED DATA")
    print("="*70)
    print(f"Number of training chunks: {len(train_chunks)}")
    if nucleotide_type is not None:
        print(f"Training nucleotide type: {nucleotide_type}")
    print(f"Number of clusters: {num_clusters}")
    print(f"Target batch size: {target_batch_size:,} samples")
    print(f"Using ALL data from each chunk (no sampling)")
    
    clusterer = MiniBatchKMeansClusterer(
        num_clusters=num_clusters,
        target_batch_size=target_batch_size,
        max_iter=max_iter,
        random_state=random_state,
        metric_sample_size=metric_sample_size,
    )
    
    # Get column info from first chunk
    first_chunk = train_chunks[0]
    X_first, _, numerical_cols, categorical_cols = read_chunk(
        first_chunk, include_categorical=False, nucleotide_type=nucleotide_type
    )
    clusterer.numerical_cols = numerical_cols
    clusterer.categorical_cols = categorical_cols
    print(f"Training on {len(numerical_cols)} numerical features")
    print(f"Features used: {numerical_cols}")
    
    # Clean up first chunk data
    del X_first
    gc.collect()
    
    def scaler_generator():
        for X, _, _, _, _ in chunk_generator(
            train_chunks, include_categorical=False, nucleotide_type=nucleotide_type
        ):
            yield X

    clusterer.fit_scaler_chunked(scaler_generator())

    # Create a fresh generator for clustering with frozen scaling statistics.
    def data_generator():
        for X, _, _, _, _ in chunk_generator(
            train_chunks, include_categorical=False, nucleotide_type=nucleotide_type
        ):
            yield X
    
    clusterer.fit_chunked(data_generator(), eval_every=eval_every, max_batches=max_batches)
    return clusterer


def train_nucleotide_kmeans_chunked(train_chunks, num_clusters=32,
                                     target_batch_size=262144, max_iter=50,
                                     random_state=42, metric_sample_size=10000,
                                     max_batches=None):
    """Fit A/T/G/C models while reading each parquet chunk once per training pass."""
    bases = ('A', 'T', 'G', 'C')
    scalers = {base: StandardScaler() for base in bases}
    fitted_scalers = set()
    numerical_cols = None

    print("\nFitting one scaler per nucleotide in a streaming pass...")
    for chunk_index, filepath in enumerate(train_chunks):
        if max_batches is not None and chunk_index >= max_batches:
            break
        df = read_profile_parquet(filepath, FEATURE_PROFILE)
        if 'Ref' not in df.columns:
            raise ValueError(f"{filepath} has no 'Ref' column for nucleotide-specific training")
        cols = get_numerical_columns(df)
        if numerical_cols is None:
            numerical_cols = cols
        elif cols != numerical_cols:
            missing = [col for col in numerical_cols if col not in df.columns]
            if missing:
                raise ValueError(f"{filepath} is missing training features: {missing}")
        refs = normalize_reference_bases(df['Ref']).to_numpy()
        X = np.nan_to_num(
            df.loc[:, numerical_cols].to_numpy(), nan=0.0, posinf=0.0, neginf=0.0
        )
        for base in bases:
            rows = np.flatnonzero(refs == base)
            if len(rows):
                scalers[base].partial_fit(X[rows])
                fitted_scalers.add(base)
        del df, X, refs
        gc.collect()

    if numerical_cols is None:
        raise ValueError("No training chunks were available")
    per_model_batch_size = max(num_clusters, (target_batch_size + len(bases) - 1) // len(bases))
    models = {
        base: MiniBatchKMeansClusterer(
            num_clusters=num_clusters, target_batch_size=per_model_batch_size,
            max_iter=max_iter, random_state=random_state,
            metric_sample_size=metric_sample_size,
        )
        for base in bases if base in fitted_scalers
    }
    for base, clusterer in models.items():
        clusterer.scaler = scalers[base]
        clusterer.scaler_is_fitted = True
        clusterer.numerical_cols = numerical_cols

    pending = {base: [] for base in models}
    pending_sizes = {base: 0 for base in models}
    init_minimum = num_clusters
    batch_threshold = max(per_model_batch_size, init_minimum)

    def update_model(base, force=False):
        if pending_sizes[base] < init_minimum:
            return
        if not force and pending_sizes[base] < batch_threshold:
            return
        batch = np.vstack(pending[base])
        clusterer = models[base]
        clusterer.fit(batch)
        clusterer.numerical_cols = numerical_cols
        clusterer.total_samples += len(batch)
        clusterer.batch_count += 1
        pending[base] = []
        pending_sizes[base] = 0
        del batch

    print("\nTraining the four models in one routed streaming pass...")
    training_chunks = train_chunks if max_batches is None else train_chunks[:max_batches]
    for chunk_index, filepath in enumerate(training_chunks, start=1):
        df = read_profile_parquet(filepath, FEATURE_PROFILE)
        refs = normalize_reference_bases(df['Ref']).to_numpy()
        X = np.nan_to_num(
            df.loc[:, numerical_cols].to_numpy(), nan=0.0, posinf=0.0, neginf=0.0
        )
        for base, clusterer in models.items():
            rows = np.flatnonzero(refs == base)
            if len(rows):
                # fit() applies the frozen scaler once to these raw features.
                pending[base].append(X[rows])
                pending_sizes[base] += len(rows)
                update_model(base)
        if chunk_index % 10 == 0 or chunk_index == len(training_chunks):
            print(f"  Routed {chunk_index}/{len(training_chunks)} chunks")
        del df, X, refs
        gc.collect()

    for base in models:
        update_model(base, force=True)
        if not models[base].is_fitted:
            print(f"Skipping {base}: fewer than {num_clusters} training rows")
    models = {base: model for base, model in models.items() if model.is_fitted}
    if not models:
        raise ValueError("No nucleotide had enough training rows to initialize K-means")
    return models


def tune_kmeans_hyperparameters_chunked(train_chunks, val_chunks, search_space=None, max_trials=8):
    """
    Tune hyperparameters using validation chunks.
    Processes chunks one at a time, accumulating metrics.
    """
    print("\n" + "="*70)
    print("TUNING K-MEANS HYPERPARAMETERS (CHUNKED)")
    print("="*70)
    print("Using ALL validation data (processing chunk by chunk)")
    print("Each chunk is processed as one batch")
    
    if search_space is None:
        search_space = {
            'num_clusters': [32, 64, 128, 256],
            'batch_size': [65536, 131072, 262144],
            'max_iter': [50, 100, 150],
        }
    
    best_params = None
    best_entropy = float('inf')  # Lower is better
    
    keys = list(search_space.keys())
    all_trials = list(product(*(search_space[key] for key in keys)))
    if max_trials is not None and max_trials < len(all_trials):
        rng = random.Random(42)
        all_trials = rng.sample(all_trials, max_trials)
    
    print(f"\nTesting {len(all_trials)} parameter combinations on {len(val_chunks)} validation chunks...")
    print("-"*70)
    
    # Use first few training chunks for tuning to save time
    train_chunks_tune = train_chunks[:min(10, len(train_chunks))]
    
    for trial_index, values in enumerate(all_trials, start=1):
        params = dict(zip(keys, values))
        
        print(f"\nTrial {trial_index}/{len(all_trials)}: "
              f"clusters={params['num_clusters']}, batch_size={params['batch_size']}, "
              f"max_iter={params['max_iter']}")
        
        # Create clusterer
        clusterer = MiniBatchKMeansClusterer(
            num_clusters=params['num_clusters'],
            target_batch_size=params['batch_size'],
            max_iter=params['max_iter'],
            random_state=42
        )
        
        # Train on training chunks
        def tune_data_generator():
            for X, _, _, _, _ in chunk_generator(
                train_chunks_tune, include_categorical=False
            ):
                yield X
        
        try:
            def tune_scaler_generator():
                for X, _, _, _, _ in chunk_generator(
                    train_chunks_tune, include_categorical=False
                ):
                    yield X

            clusterer.fit_scaler_chunked(tune_scaler_generator())
            clusterer.fit_chunked(tune_data_generator(), eval_every=10)
            
            # Evaluate on validation chunks one at a time
            val_labels_list = []
            X_val_list = []
            total_val_samples = 0
            total_entropy = 0
            
            for X_val, _, _, _, _ in chunk_generator(
                val_chunks, include_categorical=False
            ):
                if len(X_val) > 0:
                    labels = clusterer.predict(X_val)
                    val_labels_list.append(labels)
                    X_val_list.append(X_val)
                    total_val_samples += len(X_val)
                    total_entropy += clusterer._calculate_entropy(labels)
                    
                    # Limit to prevent memory issues (keep last 10 chunks for metrics)
                    if len(X_val_list) > 10:
                        X_val_list.pop(0)
                        val_labels_list.pop(0)
            
            # Combine last chunks for metrics
            if X_val_list:
                avg_entropy = total_entropy / len(val_chunks) if val_chunks else 0
                print(f"  Validation samples: {total_val_samples:,}")
                print(f"  Average Entropy: {avg_entropy:.4f}")
                
                if avg_entropy < best_entropy:
                    best_entropy = avg_entropy
                    best_params = params
                    print(f"  *** New best! ***")
                
                # Free memory
                del X_val_list, val_labels_list
                gc.collect()
                
        except Exception as e:
            print(f"  Trial failed: {e}")
            continue
        
        del clusterer
        gc.collect()
    
    if best_params is None:
        best_params = {'num_clusters': 256, 'batch_size': 2000000, 'max_iter': 50}
    
    print(f"\n" + "="*70)
    print(f"Best entropy score: {best_entropy:.4f}")
    print(f"Best params: {best_params}")
    print("="*70)
    
    return best_params


def tune_kmeans_hyperparameters_single(train_df, val_df, search_space=None, max_trials=8):
    """Tune hyperparameters using train/val DataFrames (for single file mode)."""
    print("\n" + "="*70)
    print("TUNING K-MEANS HYPERPARAMETERS (SINGLE FILE)")
    print("="*70)
    
    if search_space is None:
        search_space = {
            'num_clusters': [16, 32, 64, 128, 256],
            'batch_size': [256, 512, 1024],
            'max_iter': [50, 100, 150],
        }
    
    # Get numerical columns, filtering out excluded ones
    numerical_cols = []
    if PCA_MODE:
        numerical_cols = [col for col in train_df.columns if col.startswith('PC')]
    elif hasattr(config, 'CLINVAR_NUMERICAL_COLS'):
        numerical_cols = [col for col in config.CLINVAR_NUMERICAL_COLS if col in train_df.columns]
        numerical_cols = [col for col in numerical_cols if col not in EXCLUDED_COLS and not col.startswith('#')]
    
    if not numerical_cols:
        for col in train_df.columns:
            if col in EXCLUDED_COLS or col.startswith('#'):
                continue
            if pd.api.types.is_numeric_dtype(train_df[col]):
                numerical_cols.append(col)
    
    # Extract data
    X_train = train_df[numerical_cols].values
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    
    X_val = val_df[numerical_cols].values
    X_val = np.nan_to_num(X_val, nan=0.0, posinf=0.0, neginf=0.0)
    
    best_params = None
    best_entropy = float('inf')
    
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
              f"clusters={params['num_clusters']}, batch_size={params['batch_size']}, "
              f"max_iter={params['max_iter']}")
        
        clusterer = MiniBatchKMeansClusterer(
            num_clusters=params['num_clusters'],
            target_batch_size=params['batch_size'],
            max_iter=params['max_iter'],
            random_state=42
        )
        
        try:
            clusterer.fit(X_train)
            val_labels = clusterer.predict(X_val)
            entropy = clusterer._calculate_entropy(val_labels)
            
            print(f"  Entropy: {entropy:.4f}")
            
            if entropy < best_entropy:
                best_entropy = entropy
                best_params = params
                print(f"  *** New best! ***")
        except Exception as e:
            print(f"  Trial failed: {e}")
            continue
        
        del clusterer
        gc.collect()
    
    if best_params is None:
        best_params = {'num_clusters': 256, 'batch_size': 2000000, 'max_iter': 50}
    
    print(f"\n" + "="*70)
    print(f"Best entropy score: {best_entropy:.4f}")
    print(f"Best params: {best_params}")
    print("="*70)
    
    return best_params


def evaluate_on_test_chunked(test_chunks, clusterer, sample_size=100000, nucleotide_type=None):
    """
    Evaluate the trained model on test chunks.
    Processes chunks one at a time, accumulating metrics.
    """
    print("\n" + "="*70)
    print("EVALUATING ON TEST DATA (CHUNKED)")
    print("="*70)
    print(f"Using {len(test_chunks)} test chunks (processing one at a time)")
    print(f"Sample size: {sample_size:,} samples")
    print("Using ALL test data (no sampling)")
    
    # Accumulate metrics across all chunks
    all_silhouettes = []
    all_ch_scores = []
    all_db_scores = []
    total_samples = 0
    all_cluster_sizes = {}
    categorical_cols = None
    all_cat_data = []
    all_labels = []
    chunks_processed = 0
    total_entropy = 0
    
    # FIX: Unpack all 5 values from chunk_generator
    for i, (X_test, cat_data, _, cat_cols, _) in enumerate(
        chunk_generator(test_chunks, nucleotide_type=nucleotide_type)
    ):
        if X_test is None or len(X_test) == 0:
            continue
        
        # Sample if needed
        if sample_size and total_samples >= sample_size:
            break
            
        total_samples += len(X_test)
        chunks_processed += 1
        
        # Predict on this chunk
        labels = clusterer.predict(X_test)
        all_labels.append(labels)
        
        # Calculate entropy
        entropy = clusterer._calculate_entropy(labels)
        total_entropy += entropy
        
        # Store categorical data for evaluation
        if cat_data is not None:
            all_cat_data.append(cat_data)
            if categorical_cols is None:
                categorical_cols = cat_cols
        
        # Compute per-chunk metrics
        X_scaled = clusterer.scaler.transform(X_test)
        metrics = clusterer.compute_clustering_metrics(
            X_scaled,
            labels,
            silhouette_sample_size=clusterer.metric_sample_size,
        )
        
        # Accumulate metrics
        if metrics.get('silhouette') is not None:
            all_silhouettes.append(metrics['silhouette'])
        if metrics.get('calinski_harabasz') is not None:
            all_ch_scores.append(metrics['calinski_harabasz'])
        if metrics.get('davies_bouldin') is not None:
            all_db_scores.append(metrics['davies_bouldin'])
        
        # Accumulate cluster sizes
        for cluster_id, size in metrics.get('cluster_sizes', {}).items():
            all_cluster_sizes[cluster_id] = all_cluster_sizes.get(cluster_id, 0) + size
        
        if i % 10 == 0 or i == len(test_chunks) - 1:
            print(f"  Chunk {i+1}: {len(X_test):,} samples, Entropy: {entropy:.4f}")
        
        # Free memory immediately
        del X_test, labels, X_scaled
        if cat_data is not None:
            del cat_data
        gc.collect()
    
    if chunks_processed == 0:
        print("No test data found!")
        return {}
    
    avg_entropy = total_entropy / chunks_processed if chunks_processed > 0 else 0
    
    # Compute aggregated metrics
    print("\n" + "-"*50)
    print("AGGREGATED CLUSTERING METRICS ON TEST DATA:")
    print("-"*50)
    print(f"Total test samples: {total_samples:,}")
    print(f"Test chunks processed: {chunks_processed}")
    print(f"Average Entropy: {avg_entropy:.4f}")
    
    metrics_summary = {
        'total_samples': total_samples,
        'chunks_processed': chunks_processed,
        'avg_entropy': avg_entropy,
        'used_clusters': len(all_cluster_sizes),
        'cluster_sizes': all_cluster_sizes,
        'min_cluster_size': min(all_cluster_sizes.values()) if all_cluster_sizes else 0,
        'max_cluster_size': max(all_cluster_sizes.values()) if all_cluster_sizes else 0,
        'avg_cluster_size': sum(all_cluster_sizes.values()) / len(all_cluster_sizes) if all_cluster_sizes else 0
    }
    
    if all_silhouettes:
        metrics_summary['silhouette_mean'] = np.mean(all_silhouettes)
        metrics_summary['silhouette_std'] = np.std(all_silhouettes)
        metrics_summary['silhouette_min'] = np.min(all_silhouettes)
        metrics_summary['silhouette_max'] = np.max(all_silhouettes)
        print(f"Silhouette score (mean ± std): {metrics_summary['silhouette_mean']:.4f} ± {metrics_summary['silhouette_std']:.4f}")
    else:
        print("Silhouette score: N/A")
    
    if all_ch_scores:
        metrics_summary['calinski_harabasz_mean'] = np.mean(all_ch_scores)
        metrics_summary['calinski_harabasz_std'] = np.std(all_ch_scores)
    
    if all_db_scores:
        metrics_summary['davies_bouldin_mean'] = np.mean(all_db_scores)
        metrics_summary['davies_bouldin_std'] = np.std(all_db_scores)
    
    print(f"Used clusters: {metrics_summary['used_clusters']} / {clusterer.num_clusters}")
    print(f"Cluster sizes - Min: {metrics_summary['min_cluster_size']}, Max: {metrics_summary['max_cluster_size']}, Avg: {metrics_summary['avg_cluster_size']:.1f}")
    
    # Save metrics to file
    eval_dir = profile_output_path(Path(__file__).resolve().parent / "evaluation_results" / "kmeans", FEATURE_PROFILE)
    eval_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_file = eval_dir / "test_metrics_chunked.json"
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
    
    # Categorical evaluation if data available
    if all_cat_data and categorical_cols:
        print("\n" + "="*70)
        print("CATEGORICAL EVALUATION ON TEST DATA")
        print("="*70)
        
        # Combine categorical data from all chunks
        cat_combined = np.vstack(all_cat_data)
        cat_df = pd.DataFrame(cat_combined, columns=categorical_cols)
        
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
            plot_dir = profile_output_path(Path(__file__).resolve().parent / "visualizations" / "kmeans_evaluation", FEATURE_PROFILE)
            plot_dir.mkdir(parents=True, exist_ok=True)
            
            plt.figure(figsize=(12, 6))
            plt.bar(range(len(results)), results['mean_purity'], alpha=0.6, label='Purity')
            plt.bar(range(len(results)), results['mean_entropy'], alpha=0.6, label='Entropy')
            plt.xticks(range(len(results)), results['clusters'], rotation=45, ha='right')
            plt.xlabel('Categorical Columns')
            plt.ylabel('Scores')
            plt.title('K-means Test Evaluation: Purity and Entropy per Categorical Column')
            plt.legend()
            plt.tight_layout()
            
            plot_path = plot_dir / "test_purity_entropy_plot.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"\nSaved evaluation plot to {plot_path}")
            
            # Save results to CSV
            results_file = eval_dir / "test_categorical_evaluation.csv"
            results.to_csv(results_file, index=False)
            print(f"Saved categorical evaluation to {results_file}")
    else:
        print("Skipping categorical evaluation: no categorical columns are available.")
    
    # Create UMAP visualization using the last chunk
    last_chunk_data = None
    last_chunk_labels = None
    last_chunk_cat = None
    
    # Get last chunk for visualization
    # FIX: Unpack all 5 values here too
    for X_test, cat_data, _, _, _ in chunk_generator(
        test_chunks[-1:], nucleotide_type=nucleotide_type
    ):
        last_chunk_data = X_test
        last_chunk_cat = cat_data
        break
    
    if last_chunk_data is not None:
        last_chunk_labels = clusterer.predict(last_chunk_data)
        visualize_clusters_umap(last_chunk_data, last_chunk_labels, categorical_cols, last_chunk_cat)
        
        del last_chunk_data, last_chunk_labels
        gc.collect()
    
    return metrics_summary


def evaluate_nucleotide_models_chunked(test_chunks, models, sample_size=100000):
    """Summarize all nucleotide models while reading each test chunk only once."""
    totals = {base: 0 for base in models}
    entropies = {base: [] for base in models}
    sampled = {base: 0 for base in models}
    print("\nEvaluating all nucleotide models in one routed test pass...")
    for filepath in test_chunks:
        df = read_profile_parquet(filepath, FEATURE_PROFILE)
        refs = normalize_reference_bases(df['Ref']).to_numpy()
        numerical_cols = get_numerical_columns(df)
        X = np.nan_to_num(
            df.loc[:, numerical_cols].to_numpy(), nan=0.0, posinf=0.0, neginf=0.0
        )
        for base, clusterer in models.items():
            rows = np.flatnonzero(refs == base)
            if not len(rows):
                continue
            if sample_size:
                rows = rows[:max(0, sample_size - sampled[base])]
            if not len(rows):
                continue
            labels = clusterer.predict(X[rows])
            totals[base] += len(rows)
            sampled[base] += len(rows)
            entropies[base].append(clusterer._calculate_entropy(labels))
        del df, refs, X
        gc.collect()
        if sample_size and all(count >= sample_size for count in sampled.values()):
            break
    for base in models:
        avg_entropy = float(np.mean(entropies[base])) if entropies[base] else float('nan')
        print(f"  {base}: {totals[base]:,} rows; mean chunk entropy={avg_entropy:.4f}")

def evaluate_on_test_single(test_df, clusterer):
    """Evaluate the trained model on a single test DataFrame."""
    print("\n" + "="*70)
    print("EVALUATING ON TEST DATA (SINGLE FILE)")
    print("="*70)
    
    # Get numerical columns, filtering out excluded ones
    numerical_cols = []
    if PCA_MODE:
        numerical_cols = [col for col in test_df.columns if col.startswith('PC')]
    elif hasattr(config, 'CLINVAR_NUMERICAL_COLS'):
        numerical_cols = [col for col in config.CLINVAR_NUMERICAL_COLS if col in test_df.columns]
        numerical_cols = [col for col in numerical_cols if col not in EXCLUDED_COLS and not col.startswith('#')]
    
    if not numerical_cols:
        for col in test_df.columns:
            if col in EXCLUDED_COLS or col.startswith('#'):
                continue
            if pd.api.types.is_numeric_dtype(test_df[col]):
                numerical_cols.append(col)
    
    # Get categorical columns
    categorical_cols = []
    if hasattr(config, 'CLINVAR_CATEGORICAL_COLS'):
        categorical_cols = [col for col in config.CLINVAR_CATEGORICAL_COLS if col in test_df.columns]
    
    # Extract data
    X_test = test_df[numerical_cols].values
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Encode categorical data
    cat_data = None
    if categorical_cols:
        cat_data = test_df[categorical_cols].copy()
        for col in categorical_cols:
            if cat_data[col].dtype == 'object':
                cat_data[col] = cat_data[col].astype('category').cat.codes
            elif cat_data[col].dtype == 'float':
                cat_data[col] = cat_data[col].fillna(-1).astype(int)
        cat_data = cat_data.values
        cat_data = np.nan_to_num(cat_data, nan=-1).astype(int)
    
    print(f"Test data shape: {X_test.shape}")
    print(f"Features used: {numerical_cols}")
    
    # Predict
    labels = clusterer.predict(X_test)
    X_scaled = clusterer.scaler.transform(X_test)
    
    # Compute metrics
    metrics = clusterer.compute_clustering_metrics(
        X_scaled,
        labels,
        silhouette_sample_size=clusterer.metric_sample_size,
    )
    entropy = clusterer._calculate_entropy(labels)
    
    print("\n" + "-"*50)
    print("CLUSTERING METRICS ON TEST DATA:")
    print("-"*50)
    print(f"Total test samples: {len(X_test):,}")
    print(f"Cluster Entropy: {entropy:.4f}")
    print(f"Used clusters: {metrics['used_clusters']} / {clusterer.num_clusters}")
    print(f"Silhouette score: {metrics['silhouette']:.4f}" if metrics['silhouette'] else "Silhouette score: N/A")
    print(f"Calinski-Harabasz score: {metrics['calinski_harabasz']:.2f}")
    print(f"Davies-Bouldin score: {metrics['davies_bouldin']:.4f}")
    print(f"Cluster sizes - Min: {metrics['min_cluster_size']}, Max: {metrics['max_cluster_size']}, Avg: {metrics['avg_cluster_size']:.1f}")
    
    # Save metrics
    eval_dir = profile_output_path(Path(__file__).resolve().parent / "evaluation_results", FEATURE_PROFILE)
    eval_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_file = eval_dir / "test_metrics_single.json"
    metrics_serializable = {
        'total_samples': int(len(X_test)),
        'entropy': float(entropy),
        'used_clusters': int(metrics['used_clusters']),
        'silhouette': float(metrics['silhouette']) if metrics['silhouette'] is not None else None,
        'calinski_harabasz': float(metrics['calinski_harabasz']),
        'davies_bouldin': float(metrics['davies_bouldin']),
        'min_cluster_size': int(metrics['min_cluster_size']),
        'max_cluster_size': int(metrics['max_cluster_size']),
        'avg_cluster_size': float(metrics['avg_cluster_size'])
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
    else:
        print("Skipping categorical evaluation: no categorical columns are available.")
    
    # Create UMAP visualization
    visualize_clusters_umap(X_test, labels, categorical_cols, cat_data)
    
    return metrics


def visualize_clusters_umap(data, clusters, categorical_cols=None, cat_data=None):
    """Visualize clustering results using UMAP."""
    print("\n" + "="*70)
    print("CREATING UMAP VISUALIZATION")
    print("="*70)
    
    # Sample data if too large for UMAP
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
    vis_dir = profile_output_path(Path(__file__).resolve().parent / "visualizations" / "kmeans_evaluation", FEATURE_PROFILE)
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
                label=f'Cluster {cluster_id}',
                alpha=0.7,
                s=10
            )
    
    ax1.set_title(f'K-means Clustering ({n_clusters} clusters)')
    ax1.set_xlabel('UMAP Dimension 1')
    ax1.set_ylabel('UMAP Dimension 2')
    ax1.grid(True, alpha=0.3)
    
    # Plot by categorical column if available
    if categorical_cols and cat_data is not None:
        col_idx = 0
        col_name = categorical_cols[0] if categorical_cols else "Categorical"
        
        if cat_data.ndim == 2:
            cat_values = cat_data[:, col_idx]
        else:
            cat_values = cat_data
        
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
    
    plt.tight_layout()
    plot_path = vis_dir / "umap_clustering_visualization.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved UMAP visualization to {plot_path}")
    plt.close()
    
    # Save UMAP coordinates
    np.save(vis_dir / "umap_coords.npy", umap_coords)


def get_model_path(data_dir_or_file, num_clusters=None, mode='chunked', nucleotide_type=None):
    """Generate a model save path based on input."""
    repo_root = Path(__file__).resolve().parent
    model_dir = MODEL_OUTPUT_DIR or repo_root / "models" / "Kmeans"
    if MODEL_OUTPUT_DIR is None and FEATURE_PROFILE == 'screen':
        model_dir = model_dir / 'screen'
    model_dir.mkdir(parents=True, exist_ok=True)
    
    if mode == 'chunked':
        base_name = Path(data_dir_or_file).name if Path(data_dir_or_file).is_dir() else Path(data_dir_or_file).stem
        suffix = "chunked"
    else:
        base_name = Path(data_dir_or_file).stem
        suffix = "single"
    
    nucleotide_suffix = f"_{nucleotide_type}" if nucleotide_type else ""
    role_suffix = "_pathogenic_downstream"
    if num_clusters:
        model_name = f"{base_name}{nucleotide_suffix}{role_suffix}_kmeans_{num_clusters}clusters_{suffix}_optimized_{time.strftime('%Y-%m-%d_%H-%M-%S')}.pkl"
    else:
        model_name = f"{base_name}{nucleotide_suffix}{role_suffix}_kmeans_{suffix}_optimized_{time.strftime('%Y-%m-%d_%H-%M-%S')}.pkl"
    
    return model_dir / model_name


def load_data_tsv(filepath, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_state=42):
    """Load a single TSV file and split into train/val/test."""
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


def main():
    parser = argparse.ArgumentParser(description='Optimized MiniBatch K-means with Dynamic Batching')
    parser.add_argument('input_path', type=str, 
                        help='Path to TSV file OR directory containing parquet chunks')
    parser.add_argument('--num-clusters', type=int, default=32, help='Number of clusters')
    parser.add_argument('--target-batch-size', type=int, default=262144,
                        help='Target streaming batch size (default: 262,144)')
    parser.add_argument('--max-iter', type=int, default=50, help='Maximum iterations per batch')
    tuning_group = parser.add_mutually_exclusive_group()
    tuning_group.add_argument(
        '--autotune',
        dest='no_autotune',
        action='store_false',
        help='Enable repeated hyperparameter-search runs',
    )
    tuning_group.add_argument(
        '--no-autotune',
        dest='no_autotune',
        action='store_true',
        help='Skip hyperparameter tuning (the default)',
    )
    parser.set_defaults(no_autotune=True)
    parser.add_argument('--max-trials', type=int, default=4, help='Maximum tuning trials')
    parser.add_argument('--random-state', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--force-retrain', action='store_true', help='Force retraining even if model exists')
    parser.add_argument('--train-ratio', type=float, default=0.7, help='Training ratio')
    parser.add_argument('--val-ratio', type=float, default=0.15, help='Validation ratio')
    parser.add_argument('--test-ratio', type=float, default=0.15, help='Test ratio')
    parser.add_argument('--eval-every', type=int, default=10,
                        help='Evaluate after every N batches (default: 10)')
    parser.add_argument(
        '--metric-sample-size',
        type=int,
        default=10000,
        help='Maximum rows used for silhouette calculations (default: 10,000)',
    )
    parser.add_argument('--max-batches', type=int, default=None, help='Maximum number of batches to process')
    parser.add_argument('--max-chunks', type=int, default=None, help='Maximum number of chunks to read')
    parser.add_argument('--test-sample-size', type=int, default=100000, help='Samples for test evaluation')
    # ---- NEW ARGUMENT ----
    parser.add_argument('--pca', action='store_true', help='Use PCA mode: PC1, PC2, ... as features')
    parser.add_argument('--feature-profile', choices=('clinvar', 'screen'), default='clinvar')
    parser.add_argument('--model-dir', type=Path, help='Directory for saved codebooks')
    args = parser.parse_args()
    
    # Set global PCA_MODE
    global PCA_MODE, FEATURE_PROFILE, MODEL_OUTPUT_DIR
    PCA_MODE = args.pca
    FEATURE_PROFILE = args.feature_profile
    MODEL_OUTPUT_DIR = args.model_dir
    if FEATURE_PROFILE == 'screen' and PCA_MODE:
        parser.error('SCREEN uses its configured features directly; omit --pca')

    if args.target_batch_size <= 0:
        parser.error("--target-batch-size must be positive")
    if args.eval_every <= 0:
        parser.error("--eval-every must be positive")
    if args.metric_sample_size <= 1:
        parser.error("--metric-sample-size must be at least 2")
    
    input_path = Path(args.input_path).expanduser()
    if FEATURE_PROFILE == 'screen' and not input_path.is_dir():
        parser.error('SCREEN input must be a directory of CADD Parquet chunks')
    
    if not input_path.exists():
        print(f"Error: Path {input_path} not found.")
        sys.exit(1)
    
    print("="*70)
    print("Optimized MiniBatch K-means Clustering with Dynamic Batching")
    print("="*70)
    print(f"Input: {input_path}")
    print(f"PCA Mode: {'ON' if PCA_MODE else 'OFF'}")
    print(f"Feature profile: {FEATURE_PROFILE}")
    if FEATURE_PROFILE == 'screen':
        print(f"Features ({len(config.SCREEN_NUMERICAL_COLS)}): {config.SCREEN_NUMERICAL_COLS}")
    print(f"Num clusters: {args.num_clusters}")
    print(f"Target batch size: {args.target_batch_size:,} samples")
    print(f"Max iterations: {args.max_iter}")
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
        
        # Tuning selects shared hyperparameters; each base still gets its own fitted model.
        if not args.no_autotune and len(val_chunks) > 0:
            best_params = tune_kmeans_hyperparameters_chunked(
                train_chunks, val_chunks, max_trials=args.max_trials
            )
            num_clusters = best_params['num_clusters']
            target_batch_size = best_params['batch_size']
            max_iter = best_params['max_iter']
        else:
            num_clusters = args.num_clusters
            target_batch_size = args.target_batch_size
            max_iter = args.max_iter

        models = train_nucleotide_kmeans_chunked(
            train_chunks, num_clusters=num_clusters,
            target_batch_size=target_batch_size, max_iter=max_iter,
            random_state=args.random_state,
            metric_sample_size=args.metric_sample_size,
            max_batches=args.max_batches,
        )
        print("\nSaving nucleotide-specific models")
        for nucleotide_type, clusterer in models.items():
            model_path = get_model_path(
                input_path, num_clusters, mode='chunked', nucleotide_type=nucleotide_type
            )
            clusterer.save_model(model_path)
        if test_chunks:
            evaluate_nucleotide_models_chunked(
                test_chunks, models, sample_size=args.test_sample_size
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
        
        if not args.no_autotune and len(val_df) > 0:
            best_params = tune_kmeans_hyperparameters_single(
                train_df, val_df, max_trials=args.max_trials
            )
            num_clusters = best_params['num_clusters']
            target_batch_size = best_params['batch_size']
            max_iter = best_params['max_iter']
        else:
            num_clusters = args.num_clusters
            target_batch_size = args.target_batch_size
            max_iter = args.max_iter

        if 'Ref' not in train_df.columns:
            raise ValueError("Input TSV must contain a 'Ref' column for nucleotide-specific training")
        for nucleotide_type in ('A', 'T', 'G', 'C'):
            print(f"\n{'='*70}\nTRAINING REFERENCE BASE {nucleotide_type}\n{'='*70}")
            model_path = get_model_path(
                input_path, num_clusters, mode='single', nucleotide_type=nucleotide_type
            )
            clusterer = None
            if not args.force_retrain and model_path.exists():
                clusterer = MiniBatchKMeansClusterer.load_model(model_path)
            train_base = train_df.loc[
                normalize_reference_bases(train_df['Ref']) == nucleotide_type
            ]
            test_base = test_df.loc[
                normalize_reference_bases(test_df['Ref']) == nucleotide_type
            ]
            if clusterer is None:
                if train_base.empty:
                    print(f"Skipping {nucleotide_type}: no training rows found")
                    continue
                clusterer = MiniBatchKMeansClusterer(
                    num_clusters=num_clusters, target_batch_size=target_batch_size,
                    max_iter=max_iter, random_state=args.random_state,
                    metric_sample_size=args.metric_sample_size,
                )
                clusterer.fit_from_dataframe(train_base)
                clusterer.save_model(model_path)
            if not test_base.empty:
                evaluate_on_test_single(test_base, clusterer)
        if test_df.empty:
            print("\nNo test data available for evaluation.")
    
    print("\n" + "="*70)
    print("Done!")
    print("="*70)


if __name__ == "__main__":
    main()
