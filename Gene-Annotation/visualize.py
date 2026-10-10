"""
DBSCAN Visualization Module
Usage: from visualize_dbscan import visualize_dbscan_results
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Try importing UMAP (optional)
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False

# ========================
# CORE VISUALIZATION FUNCTION
# ========================

def visualize_dbscan_results(test_df, test_clusters, model=None, 
                            method='umap', sample_size=10000, 
                            save_dir='./visualizations', show_plots=True):
    """
    Visualize DBSCAN clustering results on test data.
    
    Parameters:
    -----------
    test_df : pandas.DataFrame
        Test data with features
    test_clusters : numpy.ndarray
        Cluster labels from DBSCAN (-1 for noise)
    model : object, optional
        DBSCAN model (for metadata like eps, min_samples)
    method : str
        Dimensionality reduction method: 'umap', 'tsne', or 'pca'
    sample_size : int
        Maximum number of points to plot (for large datasets)
    save_dir : str
        Directory to save figures
    show_plots : bool
        Whether to display plots inline
    
    Returns:
    --------
    coords : numpy.ndarray
        2D coordinates of the reduced data
    clusters_sampled : numpy.ndarray
        Cluster labels for the sampled points
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("VISUALIZING DBSCAN RESULTS")
    print("="*70)
    
    # Prepare features
    features = _prepare_features(test_df)
    print(f"Feature shape: {features.shape}")
    
    # Sample if dataset is too large
    if len(features) > sample_size:
        print(f"Sampling {sample_size} points from {len(features)}...")
        rng = np.random.RandomState(42)
        indices = rng.choice(len(features), sample_size, replace=False)
        features_sampled = features[indices]
        clusters_sampled = test_clusters[indices]
        df_sampled = test_df.iloc[indices]
    else:
        features_sampled = features
        clusters_sampled = test_clusters
        df_sampled = test_df
    
    # 1. Dimensionality Reduction
    print(f"\nPerforming {method.upper()} dimensionality reduction...")
    coords = _reduce_dimensions(features_sampled, method)
    print(f"✓ Dimensionality reduction complete")
    
    # Create visualizations
    _plot_cluster_visualization(coords, clusters_sampled, method, 
                                save_dir, show_plots)
    _plot_metrics_dashboard(features_sampled, clusters_sampled, model,
                           save_dir, show_plots)
    _plot_cluster_statistics(clusters_sampled, save_dir, show_plots)
    
    print(f"\n✓ Visualizations saved to: {save_dir}")
    print("="*70)
    
    return coords, clusters_sampled


# ========================
# HELPER FUNCTIONS
# ========================

def _prepare_features(df):
    """Prepare features from DataFrame"""
    # Use all numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0:
        # If no numeric columns, try to convert all
        features = df.values
    else:
        features = df[numeric_cols].values
    
    # Handle NaN values
    if np.any(np.isnan(features)):
        col_means = np.nanmean(features, axis=0)
        for i in range(features.shape[1]):
            features[:, i] = np.where(np.isnan(features[:, i]), col_means[i], features[:, i])
    
    return features.astype(np.float32)


def _reduce_dimensions(features, method):
    """Apply dimensionality reduction"""
    if method.lower() == 'tsne':
        reducer = TSNE(n_components=2, random_state=42, perplexity=30, 
                       n_iter=1000, verbose=0)
        coords = reducer.fit_transform(features)
    elif method.lower() == 'umap' and UMAP_AVAILABLE:
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15,
                           min_dist=0.1, verbose=0)
        coords = reducer.fit_transform(features)
    else:
        reducer = PCA(n_components=2, random_state=42)
        coords = reducer.fit_transform(features)
        if method.lower() == 'umap' and not UMAP_AVAILABLE:
            print("UMAP not installed. Using PCA instead.")
    
    return coords


def _plot_cluster_visualization(coords, clusters, method, save_dir, show_plots):
    """Plot 2D cluster visualization"""
    method_name = method.upper()
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    # Plot 1: Clusters colored by cluster ID
    scatter1 = axes[0, 0].scatter(coords[:, 0], coords[:, 1], 
                                  c=clusters, cmap='tab20', 
                                  s=15, alpha=0.7, edgecolors='black', linewidth=0.1)
    axes[0, 0].set_title(f'DBSCAN Clusters ({method_name})', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel(f'{method_name} Component 1')
    axes[0, 0].set_ylabel(f'{method_name} Component 2')
    cbar1 = plt.colorbar(scatter1, ax=axes[0, 0])
    cbar1.set_label('Cluster ID')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Noise vs Clusters
    noise_mask = clusters == -1
    colors = ['#1f77b4' if not noise_mask[i] else '#d62728' for i in range(len(clusters))]
    scatter2 = axes[0, 1].scatter(coords[:, 0], coords[:, 1], 
                                  c=colors, s=15, alpha=0.7, edgecolors='black', linewidth=0.1)
    from matplotlib.patches import Patch
    n_clusters = len(set(clusters)) - (1 if -1 in set(clusters) else 0)
    n_noise = np.sum(clusters == -1)
    legend_elements = [
        Patch(facecolor='#1f77b4', alpha=0.7, label=f'Clustered ({len(clusters) - n_noise})'),
        Patch(facecolor='#d62728', alpha=0.7, label=f'Noise ({n_noise})')
    ]
    axes[0, 1].legend(handles=legend_elements, fontsize=11)
    axes[0, 1].set_title(f'Clusters vs Noise ({method_name})', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel(f'{method_name} Component 1')
    axes[0, 1].set_ylabel(f'{method_name} Component 2')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Density heatmap
    if len(coords) > 100:
        try:
            from scipy.stats import gaussian_kde
            kde = gaussian_kde(coords.T)
            x_grid = np.linspace(coords[:, 0].min(), coords[:, 0].max(), 50)
            y_grid = np.linspace(coords[:, 1].min(), coords[:, 1].max(), 50)
            xx, yy = np.meshgrid(x_grid, y_grid)
            positions = np.vstack([xx.ravel(), yy.ravel()])
            density = kde(positions).reshape(xx.shape)
            
            contour = axes[1, 0].contourf(xx, yy, density, levels=20, cmap='viridis', alpha=0.8)
            axes[1, 0].scatter(coords[:, 0], coords[:, 1], c='white', s=5, alpha=0.3)
            axes[1, 0].set_title(f'Density Heatmap ({method_name})', fontsize=14, fontweight='bold')
            axes[1, 0].set_xlabel(f'{method_name} Component 1')
            axes[1, 0].set_ylabel(f'{method_name} Component 2')
            plt.colorbar(contour, ax=axes[1, 0], label='Density')
        except:
            axes[1, 0].text(0.5, 0.5, 'Density plot not available', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Density Heatmap (unavailable)')
    else:
        axes[1, 0].text(0.5, 0.5, 'Not enough points for density plot', 
                       ha='center', va='center', transform=axes[1, 0].transAxes)
        axes[1, 0].set_title('Density Heatmap (insufficient data)')
    
    # Plot 4: Cluster size distribution
    cluster_sizes = pd.Series(clusters).value_counts()
    cluster_sizes = cluster_sizes[cluster_sizes.index != -1].sort_index()
    
    if len(cluster_sizes) > 0:
        axes[1, 1].bar(cluster_sizes.index, cluster_sizes.values, 
                      color='steelblue', alpha=0.7, edgecolor='black')
        axes[1, 1].set_xlabel('Cluster ID')
        axes[1, 1].set_ylabel('Number of Samples')
        axes[1, 1].set_title(f'Cluster Size Distribution\n({len(cluster_sizes)} clusters)', 
                            fontsize=14, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for i, (cluster_id, size) in enumerate(cluster_sizes.items()):
            axes[1, 1].text(cluster_id, size + 0.5, str(size), 
                           ha='center', va='bottom', fontsize=9)
        
        # Add statistics box
        stats_text = (f'Total samples: {len(clusters)}\n'
                     f'Clusters: {len(cluster_sizes)}\n'
                     f'Noise points: {n_noise} ({n_noise/len(clusters)*100:.1f}%)\n'
                     f'Mean cluster size: {cluster_sizes.mean():.1f}\n'
                     f'Median cluster size: {cluster_sizes.median():.0f}')
        axes[1, 1].text(0.98, 0.98, stats_text, transform=axes[1, 1].transAxes,
                       verticalalignment='top', horizontalalignment='right',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
                       fontsize=10)
    else:
        axes[1, 1].text(0.5, 0.5, 'No clusters found (all noise)', 
                       ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Cluster Size Distribution (No Clusters)')
    
    plt.suptitle('DBSCAN Clustering Results', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    fig_path = f'{save_dir}/dbscan_clusters_{method_name.lower()}.png'
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved cluster visualization to {fig_path}")
    
    if show_plots:
        plt.show()
    else:
        plt.close()


def _plot_metrics_dashboard(features, clusters, model, save_dir, show_plots):
    """Plot metrics dashboard"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Get cluster statistics
    unique_clusters = np.unique(clusters)
    n_clusters = len(unique_clusters[unique_clusters != -1])
    n_noise = np.sum(clusters == -1)
    print(f"Checkpoint 1")
    # Metric 1: Cluster sizes histogram
    if n_clusters > 0:
        sizes = [np.sum(clusters == c) for c in unique_clusters if c != -1]
        axes[0, 0].hist(sizes, bins=min(20, len(sizes)), color='steelblue', 
                       alpha=0.7, edgecolor='black')
        axes[0, 0].axvline(np.mean(sizes), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(sizes):.1f}')
        axes[0, 0].axvline(np.median(sizes), color='green', linestyle='--', 
                          label=f'Median: {np.median(sizes):.0f}')
        axes[0, 0].set_xlabel('Cluster Size')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Cluster Sizes')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    else:
        axes[0, 0].text(0.5, 0.5, 'No clusters found', ha='center', va='center')
        axes[0, 0].set_title('No clusters to analyze')
    
    # Metric 2: Silhouette score
    if n_clusters >= 2 and len(features) > 0:
        try:
            from sklearn.metrics import silhouette_score
            score = silhouette_score(features, clusters)
            axes[0, 1].text(0.5, 0.7, f'Silhouette Score: {score:.3f}', 
                           ha='center', va='center', fontsize=16, fontweight='bold')
            axes[0, 1].text(0.5, 0.5, f'Range: [-1, 1]\nHigher is better', 
                           ha='center', va='center', fontsize=12)
            axes[0, 1].set_title('Silhouette Score')
            
            # Plot silhouette by cluster
            if len(features) < 5000:
                from sklearn.metrics import silhouette_samples
                sample_silhouette = silhouette_samples(features, clusters)
                cluster_ids = np.unique(clusters[clusters != -1])
                for c in cluster_ids[:10]:
                    mask = clusters == c
                    axes[1, 0].hist(sample_silhouette[mask], alpha=0.5, label=f'Cluster {c}')
                axes[1, 0].set_xlabel('Silhouette Coefficient')
                axes[1, 0].set_ylabel('Frequency')
                axes[1, 0].set_title('Silhouette Values by Cluster')
                axes[1, 0].legend(loc='upper right', fontsize=8)
                axes[1, 0].grid(True, alpha=0.3)
            else:
                axes[1, 0].text(0.5, 0.5, 'Too many points\nshowing aggregate only', 
                               ha='center', va='center')
                axes[1, 0].set_title('Silhouette Values (aggregate)')
        except:
            axes[0, 1].text(0.5, 0.5, 'Silhouette score\ncould not be calculated', 
                           ha='center', va='center')
            axes[0, 1].set_title('Silhouette Score')
    else:
        axes[0, 1].text(0.5, 0.5, 'Need at least 2 clusters\nfor silhouette analysis', 
                       ha='center', va='center')
        axes[0, 1].set_title('Silhouette Score')
    print(f"Checkpoint 3")
    # Metric 3: Summary statistics
    eps = model.eps if model and hasattr(model, 'eps') else 'N/A'
    min_samples = model.min_samples if model and hasattr(model, 'min_samples') else 'N/A'
    
    stats_text = (f'{"="*30}\n'
                  f'DBSCAN RESULTS SUMMARY\n'
                  f'{"="*30}\n\n'
                  f'Total samples: {len(clusters):,}\n'
                  f'Number of clusters: {n_clusters}\n'
                  f'Noise points: {n_noise:,} ({n_noise/len(clusters)*100:.1f}%)\n'
                  f'Clustered points: {len(clusters)-n_noise:,}\n\n'
                  f'Cluster size stats:\n'
                  f'  Min: {np.min(sizes) if n_clusters>0 else 0}\n'
                  f'  Max: {np.max(sizes) if n_clusters>0 else 0}\n'
                  f'  Mean: {np.mean(sizes) if n_clusters>0 else 0:.1f}\n'
                  f'  Median: {np.median(sizes) if n_clusters>0 else 0:.0f}\n\n'
                  f'DBSCAN parameters:\n'
                  f'  eps: {eps}\n'
                  f'  min_samples: {min_samples}')
    
    axes[1, 1].text(0.5, 0.5, stats_text, transform=axes[1, 1].transAxes,
                   va='center', ha='center', fontsize=11, 
                   bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
    axes[1, 1].set_title('Summary Statistics')
    axes[1, 1].axis('off')
    
    plt.suptitle('DBSCAN Results Dashboard', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    fig_path = f'{save_dir}/dbscan_dashboard.png'
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved dashboard to {fig_path}")
    
    if show_plots:
        plt.show()
    else:
        plt.close()


def _plot_cluster_statistics(clusters, save_dir, show_plots):
    """Plot cluster statistics"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Get cluster statistics
    cluster_sizes = pd.Series(clusters).value_counts()
    cluster_sizes = cluster_sizes[cluster_sizes.index != -1].sort_index()
    
    if len(cluster_sizes) > 0:
        # Bar plot
        axes[0].bar(cluster_sizes.index, cluster_sizes.values, 
                   color='steelblue', alpha=0.7, edgecolor='black')
        axes[0].set_xlabel('Cluster ID')
        axes[0].set_ylabel('Number of Samples')
        axes[0].set_title('Cluster Size Distribution')
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for i, (cluster_id, size) in enumerate(cluster_sizes.items()):
            axes[0].text(cluster_id, size + 0.5, str(size), 
                        ha='center', va='bottom', fontsize=9)
        
        # Box plot
        axes[1].boxplot(cluster_sizes.values)
        axes[1].set_ylabel('Cluster Size')
        axes[1].set_title('Cluster Size Statistics')
        axes[1].grid(True, alpha=0.3)
        
        # Add statistics
        stats_text = (f'Mean: {cluster_sizes.mean():.1f}\n'
                     f'Median: {cluster_sizes.median():.0f}\n'
                     f'Std: {cluster_sizes.std():.1f}\n'
                     f'Min: {cluster_sizes.min()}\n'
                     f'Max: {cluster_sizes.max()}')
        axes[1].text(0.1, 0.95, stats_text, transform=axes[1].transAxes, 
                    verticalalignment='top', 
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    else:
        axes[0].text(0.5, 0.5, 'No clusters found', ha='center', va='center')
        axes[0].set_title('Cluster Size Distribution (No Clusters)')
        axes[1].text(0.5, 0.5, 'No clusters found', ha='center', va='center')
        axes[1].set_title('Cluster Size Statistics (No Clusters)')
    
    plt.suptitle('Cluster Statistics', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    fig_path = f'{save_dir}/cluster_statistics.png'
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved cluster statistics to {fig_path}")
    
    if show_plots:
        plt.show()
    else:
        plt.close()


# ========================
# SIMPLE VERSION FOR QUICK USE
# ========================

def quick_visualize(test_df, test_clusters, method='umap'):
    """
    Quick visualization with default settings.
    
    Parameters:
    -----------
    test_df : pandas.DataFrame
        Test data
    test_clusters : numpy.ndarray
        Cluster labels
    method : str
        'umap', 'tsne', or 'pca'
    """
    visualize_dbscan_results(
        test_df=test_df,
        test_clusters=test_clusters,
        model=None,
        method=method,
        sample_size=5000,
        save_dir='./visualizations',
        show_plots=True
    )