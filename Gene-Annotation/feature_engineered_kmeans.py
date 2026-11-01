"""
MiniBatch K-means with Feature Engineering for Linear Separability
Generates polynomial and interaction features to make data more linearly separable
"""

from pathlib import Path
from itertools import product
import random
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import evaluate
import argparse
import sys
import config
import matplotlib.pyplot as plt
import pickle
import json
from scipy.stats import skew, kurtosis
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineeredKMeansClusterer:
    """
    MiniBatch K-means clustering with feature engineering.
    Generates polynomial and interaction features to improve linear separability.
    """
    
    def __init__(self, num_clusters=64, batch_size=1000, max_iter=100, 
                 random_state=42, degree=2, use_interactions=True,
                 use_polynomial=True, use_sqrt=True, use_log=True,
                 n_top_features=None):
        """
        Args:
            num_clusters: Number of clusters
            batch_size: Batch size for MiniBatchKMeans
            max_iter: Maximum iterations for clustering
            random_state: Random seed for reproducibility
            degree: Degree for polynomial features
            use_interactions: Whether to generate interaction features
            use_polynomial: Whether to generate polynomial features
            use_sqrt: Whether to add square root transformations
            use_log: Whether to add log transformations
            n_top_features: Number of top features to select (None = keep all)
        """
        self.num_clusters = num_clusters
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.random_state = random_state
        self.degree = degree
        self.use_interactions = use_interactions
        self.use_polynomial = use_polynomial
        self.use_sqrt = use_sqrt
        self.use_log = use_log
        self.n_top_features = n_top_features
        
        self.kmeans = None
        self.scaler = StandardScaler()
        self.poly = None
        self.feature_selector = None
        self.selected_features = None
        self.feature_names = None
        self.fit_time = 0
        self.n_features_original = None
        self.n_features_engineered = None
        
    def engineer_features(self, X):
        """
        Generate engineered features for better linear separability.
        
        Args:
            X: numpy array of shape (n_samples, n_features)
            
        Returns:
            X_engineered: Feature-engineered matrix
        """
        print("\n" + "="*70)
        print("ENGINEERING FEATURES FOR LINEAR SEPARABILITY")
        print("="*70)
        
        self.n_features_original = X.shape[1]
        print(f"Original features: {self.n_features_original}")
        
        X_engineered = X.copy()
        feature_list = []
        
        # 1. Original features
        feature_list.append(X)
        print(f"  - Added original features: {X.shape[1]}")
        
        # 2. Polynomial features (x^2, x^3, etc.)
        if self.use_polynomial and self.degree >= 2:
            poly_features = []
            for d in range(2, self.degree + 1):
                X_poly = X ** d
                poly_features.append(X_poly)
                print(f"  - Added degree {d} polynomial features: {X.shape[1]}")
            if poly_features:
                feature_list.append(np.concatenate(poly_features, axis=1))
        
        # 3. Interaction features (x_i * x_j)
        if self.use_interactions and X.shape[1] > 1:
            interactions = []
            n_features = X.shape[1]
            # Limit interactions to avoid explosion
            max_interactions = min(n_features * (n_features - 1) // 2, 100)
            
            # Select top features for interactions based on variance
            var = np.var(X, axis=0)
            top_feature_indices = np.argsort(var)[-min(n_features, 20):]
            
            interaction_count = 0
            for i in range(len(top_feature_indices)):
                for j in range(i + 1, len(top_feature_indices)):
                    if interaction_count >= max_interactions:
                        break
                    idx_i = top_feature_indices[i]
                    idx_j = top_feature_indices[j]
                    interaction = X[:, idx_i] * X[:, idx_j]
                    interactions.append(interaction.reshape(-1, 1))
                    interaction_count += 1
                if interaction_count >= max_interactions:
                    break
            
            if interactions:
                X_interactions = np.concatenate(interactions, axis=1)
                feature_list.append(X_interactions)
                print(f"  - Added interaction features: {X_interactions.shape[1]}")
        
        # 4. Square root transformations
        if self.use_sqrt:
            # Handle negative values by shifting
            X_shifted = X - np.min(X, axis=0, keepdims=True) + 1e-6
            X_sqrt = np.sqrt(X_shifted)
            feature_list.append(X_sqrt)
            print(f"  - Added square root features: {X_sqrt.shape[1]}")
        
        # 5. Log transformations
        if self.use_log:
            # Handle negative values by shifting
            X_shifted = X - np.min(X, axis=0, keepdims=True) + 1e-6
            X_log = np.log1p(X_shifted)  # log(1 + x) to handle zeros
            feature_list.append(X_log)
            print(f"  - Added log features: {X_log.shape[1]}")
        
        # 6. Absolute values (for symmetry)
        X_abs = np.abs(X)
        feature_list.append(X_abs)
        print(f"  - Added absolute value features: {X_abs.shape[1]}")
        
        # 7. Reciprocal transformations (1/(x+epsilon))
        X_shifted = X - np.min(X, axis=0, keepdims=True) + 1e-6
        X_recip = 1.0 / (X_shifted + 1e-6)
        feature_list.append(X_recip)
        print(f"  - Added reciprocal features: {X_recip.shape[1]}")
        
        # Combine all features
        X_combined = np.concatenate(feature_list, axis=1)
        self.n_features_engineered = X_combined.shape[1]
        
        print(f"\nTotal engineered features: {self.n_features_engineered}")
        print(f"Feature expansion factor: {self.n_features_engineered / self.n_features_original:.1f}x")
        
        return X_combined
    
    def select_top_features(self, X, y=None):
        """
        Select top features using variance or ANOVA F-test.
        
        Args:
            X: Feature matrix
            y: Target labels (optional, for supervised selection)
            
        Returns:
            X_selected: Selected feature matrix
        """
        if self.n_top_features is None or self.n_top_features >= X.shape[1]:
            print(f"\nKeeping all {X.shape[1]} features")
            return X
        
        print(f"\nSelecting top {self.n_top_features} features...")
        
        if y is not None and len(np.unique(y)) > 1:
            # Supervised selection using ANOVA F-test
            self.feature_selector = SelectKBest(f_classif, k=self.n_top_features)
            X_selected = self.feature_selector.fit_transform(X, y)
            self.selected_features = self.feature_selector.get_support(indices=True)
            print(f"  Using supervised selection (ANOVA F-test)")
        else:
            # Unsupervised selection using variance
            variances = np.var(X, axis=0)
            self.selected_features = np.argsort(variances)[-self.n_top_features:]
            X_selected = X[:, self.selected_features]
            print(f"  Using unsupervised selection (variance)")
        
        print(f"  Selected {X_selected.shape[1]} features out of {X.shape[1]}")
        return X_selected
    
    def fit(self, X):
        """
        Fit Feature-Engineered MiniBatch K-means on the data.
        
        Args:
            X: numpy array of shape (n_samples, n_features)
        """
        print("\n" + "="*70)
        print("TRAINING FEATURE-ENGINEERED K-MEANS")
        print("="*70)
        print(f"Target clusters: {self.num_clusters}")
        print(f"Original data shape: {X.shape}")
        
        # Step 1: Engineer features
        X_engineered = self.engineer_features(X)
        
        # Step 2: Scale the engineered features
        X_scaled = self.scaler.fit_transform(X_engineered)
        
        # Step 3: Select top features (using cluster pseudo-labels if needed)
        # For unsupervised selection, we can use k-means++ initialization
        # to get initial pseudo-labels
        if self.n_top_features is not None:
            print("\nPerforming initial clustering for feature selection...")
            temp_kmeans = MiniBatchKMeans(
                n_clusters=min(self.num_clusters, 10),
                random_state=self.random_state,
                n_init=1
            )
            pseudo_labels = temp_kmeans.fit_predict(X_scaled)
            X_scaled = self.select_top_features(X_scaled, pseudo_labels)
        
        # Step 4: Fit MiniBatch K-means
        import time
        start_time = time.time()
        
        self.kmeans = MiniBatchKMeans(
            n_clusters=self.num_clusters,
            batch_size=min(self.batch_size, len(X_scaled)),
            max_iter=self.max_iter,
            random_state=self.random_state,
            n_init=3,
            reassignment_ratio=0.01,
            max_no_improvement=10,
            verbose=0
        )
        self.kmeans.fit(X_scaled)
        
        self.fit_time = time.time() - start_time
        print(f"\nClustering completed in {self.fit_time:.2f} seconds")
        
        # Step 5: Report cluster usage
        labels = self.kmeans.labels_
        unique, counts = np.unique(labels, return_counts=True)
        print(f"Used clusters: {len(unique)} / {self.num_clusters}")
        
        # Step 6: Analyze cluster separation
        self.analyze_separability(X_scaled, labels)
        
        return self
    
    def analyze_separability(self, X, labels):
        """
        Analyze how well-separated the clusters are.
        """
        print("\n" + "="*70)
        print("CLUSTER SEPARABILITY ANALYSIS")
        print("="*70)
        
        n_clusters = len(np.unique(labels))
        if n_clusters < 2:
            print("Only one cluster found. Skipping analysis.")
            return
        
        # Calculate within-cluster and between-cluster distances
        centroids = []
        for i in range(n_clusters):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                centroids.append(np.mean(cluster_points, axis=0))
        
        centroids = np.array(centroids)
        
        # Calculate average within-cluster distance
        within_distances = []
        for i in range(n_clusters):
            cluster_points = X[labels == i]
            if len(cluster_points) > 1:
                centroid = centroids[i]
                dists = np.linalg.norm(cluster_points - centroid, axis=1)
                within_distances.append(np.mean(dists))
        
        avg_within = np.mean(within_distances) if within_distances else 0
        
        # Calculate between-cluster distances
        between_distances = []
        for i in range(n_clusters):
            for j in range(i + 1, n_clusters):
                dist = np.linalg.norm(centroids[i] - centroids[j])
                between_distances.append(dist)
        
        avg_between = np.mean(between_distances) if between_distances else 0
        
        # Separation ratio (higher is better)
        separation_ratio = avg_between / (avg_within + 1e-10)
        
        print(f"Number of clusters: {n_clusters}")
        print(f"Average within-cluster distance: {avg_within:.4f}")
        print(f"Average between-cluster distance: {avg_between:.4f}")
        print(f"Separation ratio (between/within): {separation_ratio:.4f}")
        
        if separation_ratio > 3:
            print("  ✓ Excellent cluster separation")
        elif separation_ratio > 2:
            print("  ✓ Good cluster separation")
        elif separation_ratio > 1:
            print("  - Moderate cluster separation")
        else:
            print("  ✗ Poor cluster separation - consider more feature engineering")
    
    def predict(self, X):
        """
        Predict cluster labels for data.
        
        Args:
            X: numpy array of shape (n_samples, n_features)
            
        Returns:
            cluster_labels: numpy array of cluster indices
        """
        # Engineer features
        X_engineered = self.engineer_features(X)
        
        # Scale
        X_scaled = self.scaler.transform(X_engineered)
        
        # Select features if needed
        if self.selected_features is not None:
            X_scaled = X_scaled[:, self.selected_features]
        
        return self.kmeans.predict(X_scaled)
    
    def get_cluster_centers(self):
        """Get cluster centers"""
        if self.kmeans is None:
            return None
        return self.kmeans.cluster_centers_
    
    def get_cluster_sizes(self, labels):
        """Get sizes of each cluster"""
        unique, counts = np.unique(labels, return_counts=True)
        sizes = np.zeros(self.num_clusters)
        sizes[unique] = counts
        return sizes
    
    def compute_clustering_metrics(self, X, labels):
        """
        Compute clustering quality metrics.
        
        Args:
            X: Original data
            labels: Cluster labels
            
        Returns:
            dict: Dictionary of metrics
        """
        # Engineer and scale
        X_engineered = self.engineer_features(X)
        X_scaled = self.scaler.transform(X_engineered)
        
        if self.selected_features is not None:
            X_scaled = X_scaled[:, self.selected_features]
        
        metrics = {}
        
        try:
            if len(np.unique(labels)) >= 2:
                metrics['silhouette'] = silhouette_score(X_scaled, labels)
            else:
                metrics['silhouette'] = None
                
            metrics['calinski_harabasz'] = calinski_harabasz_score(X_scaled, labels)
            metrics['davies_bouldin'] = davies_bouldin_score(X_scaled, labels)
            
            unique, counts = np.unique(labels, return_counts=True)
            metrics['used_clusters'] = len(unique)
            metrics['cluster_sizes'] = dict(zip(unique, counts))
            metrics['min_cluster_size'] = counts.min() if len(counts) > 0 else 0
            metrics['max_cluster_size'] = counts.max() if len(counts) > 0 else 0
            metrics['avg_cluster_size'] = counts.mean() if len(counts) > 0 else 0
            
        except Exception as e:
            print(f"Warning: Could not compute some metrics: {e}")
            
        return metrics
    
    def save_model(self, save_path):
        """
        Save the trained model to disk.
        """
        if self.kmeans is None:
            print("Error: Model not trained yet. Cannot save.")
            return False
        
        try:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            
            model_data = {
                'num_clusters': self.num_clusters,
                'batch_size': self.batch_size,
                'max_iter': self.max_iter,
                'random_state': self.random_state,
                'degree': self.degree,
                'use_interactions': self.use_interactions,
                'use_polynomial': self.use_polynomial,
                'use_sqrt': self.use_sqrt,
                'use_log': self.use_log,
                'n_top_features': self.n_top_features,
                'kmeans': self.kmeans,
                'scaler_mean': self.scaler.mean_,
                'scaler_scale': self.scaler.scale_,
                'selected_features': self.selected_features,
                'fit_time': self.fit_time,
                'n_features_original': self.n_features_original,
                'n_features_engineered': self.n_features_engineered,
                'model_type': 'FeatureEngineeredKMeansClusterer',
                'version': '1.0'
            }
            
            with open(save_path, 'wb') as f:
                pickle.dump(model_data, f)
            
            metadata_path = save_path.parent / f"{save_path.stem}_metadata.json"
            metadata = {
                'num_clusters': self.num_clusters,
                'degree': self.degree,
                'n_features_original': self.n_features_original,
                'n_features_engineered': self.n_features_engineered,
                'feature_expansion': self.n_features_engineered / self.n_features_original if self.n_features_original else 0,
                'n_top_features': self.n_top_features,
                'fit_time': self.fit_time,
                'model_type': 'FeatureEngineeredKMeansClusterer',
                'version': '1.0'
            }
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            print(f"Model saved to: {save_path}")
            print(f"Metadata saved to: {metadata_path}")
            return True
            
        except Exception as e:
            print(f"Error saving model: {e}")
            return False
    
    @classmethod
    def load_model(cls, load_path):
        """
        Load a trained model from disk.
        """
        load_path = Path(load_path)
        
        if not load_path.exists():
            print(f"Error: Model file {load_path} not found.")
            return None
        
        try:
            with open(load_path, 'rb') as f:
                model_data = pickle.load(f)
            
            instance = cls(
                num_clusters=model_data['num_clusters'],
                batch_size=model_data['batch_size'],
                max_iter=model_data['max_iter'],
                random_state=model_data['random_state'],
                degree=model_data.get('degree', 2),
                use_interactions=model_data.get('use_interactions', True),
                use_polynomial=model_data.get('use_polynomial', True),
                use_sqrt=model_data.get('use_sqrt', True),
                use_log=model_data.get('use_log', True),
                n_top_features=model_data.get('n_top_features')
            )
            
            instance.kmeans = model_data['kmeans']
            instance.scaler.mean_ = model_data['scaler_mean']
            instance.scaler.scale_ = model_data['scaler_scale']
            instance.selected_features = model_data.get('selected_features')
            instance.fit_time = model_data['fit_time']
            instance.n_features_original = model_data.get('n_features_original')
            instance.n_features_engineered = model_data.get('n_features_engineered')
            
            print(f"Model loaded from: {load_path}")
            print(f"  - Clusters: {instance.num_clusters}")
            print(f"  - Feature expansion: {instance.n_features_engineered/instance.n_features_original:.1f}x")
            print(f"  - Fit time: {instance.fit_time:.2f}s")
            return instance
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return None


def prepare_pca_data(filepath, train_ratio=0.8, random_state=42):
    """
    Prepare PCA data directly from the cleaned file
    """
    print("\n" + "="*70)
    print("PREPARING PCA DATA")
    print("="*70)
    
    print(f"Reading data from: {filepath}")
    
    df = pd.read_csv(filepath, sep='\t', low_memory=False)
    print(f"Total rows: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")

    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    pca_cols = [col for col in df.columns if col.startswith('PC')]
    print(f"PCA components found: {len(pca_cols)}")
    
    if not pca_cols:
        print("ERROR: No PCA columns found")
        sys.exit(1)
    
    group_cols = ['#Chrom', 'Pos']
    group_cols_exist = [col for col in group_cols if col in df.columns]
    
    categorical_cols = [col for col in config.CLINVAR_CATEGORICAL_COLS if col in df.columns]
    
    other_cols = [col for col in df.columns if col not in pca_cols and col not in group_cols_exist]
    if other_cols:
        for col in other_cols:
            if df[col].dtype == 'object' or df[col].nunique() < 20:
                if col not in categorical_cols:
                    categorical_cols.append(col)
    
    for col in categorical_cols:
        if col in df.columns:
            if df[col].dtype == 'object':
                df[col] = df[col].astype('category').cat.codes
            elif df[col].dtype == 'float':
                df[col] = df[col].fillna(-1).astype(int)
    
    print(f"Categorical columns: {len(categorical_cols)}")
    
    X = df[pca_cols].values
    print(f"PCA feature matrix shape: {X.shape}")
    
    if np.isnan(X).any():
        print("Warning: NaN values found. Filling with 0...")
        X = np.nan_to_num(X, nan=0.0)
    
    if categorical_cols:
        cat_data = df[categorical_cols].values
        if np.isnan(cat_data).any():
            cat_data = np.nan_to_num(cat_data, nan=-1).astype(int)
    else:
        cat_data = None
    
    np.random.seed(random_state)
    indices = np.random.permutation(len(X))
    train_size = int(len(X) * train_ratio)
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]
    
    X_train = X[train_indices]
    X_test = X[test_indices]
    
    cat_train = cat_data[train_indices] if cat_data is not None else None
    cat_test = cat_data[test_indices] if cat_data is not None else None
    
    print(f"\nTrain samples: {len(X_train):,}")
    print(f"Test samples: {len(X_test):,}")
    print(f"PCA components: {X_train.shape[1]}")
    
    return X_train, X_test, categorical_cols, cat_train, cat_test, len(pca_cols)


def evaluate_with_categorical(clusters, categorical_df, categorical_cols):
    """Evaluate clustering using categorical columns"""
    print("\n" + "="*70)
    print("EVALUATING WITH CATEGORICAL COLUMNS")
    print("="*70)
    
    if categorical_df is None or len(categorical_cols) == 0:
        print("No categorical columns available for evaluation.")
        return
    
    print(f"Evaluating on {len(categorical_cols)} categorical columns")
    
    if isinstance(categorical_df, np.ndarray) and categorical_df.ndim == 2:
        all_purities = []
        all_entropies = []
        valid_cols = []
        
        for idx, col_name in enumerate(categorical_cols[:10]):
            try:
                col_data = categorical_df[:, idx]
                if len(np.unique(col_data)) <= 1:
                    continue
                
                temp_df = pd.DataFrame({col_name: col_data})
                result = evaluate.evaluate_clusters(clusters, temp_df, [col_name])
                
                if result is not None and not result.empty:
                    all_purities.append(result['mean_purity'].iloc[0])
                    all_entropies.append(result['mean_entropy'].iloc[0])
                    valid_cols.append(col_name)
                    print(f"\n{col_name}:")
                    print(f"  Purity: {result['mean_purity'].iloc[0]:.4f}")
                    print(f"  Entropy: {result['mean_entropy'].iloc[0]:.4f}")
            except:
                pass
        
        if all_purities:
            print("\n" + "="*50)
            print(f"Average Purity: {np.mean(all_purities):.4f}")
            print(f"Average Entropy: {np.mean(all_entropies):.4f}")


def get_model_path(input_file, num_clusters=None):
    """Generate a model save path"""
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    model_dir = repo_root / "models" / "FeatureEngineeredKmeans"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    base_name = Path(input_file).stem
    if num_clusters:
        model_name = f"{base_name}_fe_kmeans_{num_clusters}clusters.pkl"
    else:
        model_name = f"{base_name}_fe_kmeans.pkl"
    
    return model_dir / model_name


def main():
    parser = argparse.ArgumentParser(description='Feature-Engineered K-means on PCA Data')
    parser.add_argument('input_file', type=str, help='Path to the input TSV file')
    parser.add_argument('--num-clusters', type=int, default=64, help='Number of clusters')
    parser.add_argument('--batch-size', type=int, default=1000, help='Batch size')
    parser.add_argument('--max-iter', type=int, default=100, help='Maximum iterations')
    parser.add_argument('--degree', type=int, default=2, help='Polynomial degree')
    parser.add_argument('--no-interactions', action='store_true', help='Disable interaction features')
    parser.add_argument('--no-polynomial', action='store_true', help='Disable polynomial features')
    parser.add_argument('--no-sqrt', action='store_true', help='Disable sqrt features')
    parser.add_argument('--no-log', action='store_true', help='Disable log features')
    parser.add_argument('--n-top-features', type=int, default=None, help='Number of top features to select')
    parser.add_argument('--train-ratio', type=float, default=0.8, help='Training set ratio')
    parser.add_argument('--random-state', type=int, default=42, help='Random seed')
    parser.add_argument('--force-retrain', action='store_true', help='Force retraining')
    args = parser.parse_args()
    
    input_path = Path(args.input_file)
    
    if not input_path.exists():
        print(f"Error: Input file {input_path} not found.")
        sys.exit(1)
    
    print("="*70)
    print("FEATURE-ENGINEERED K-MEANS CLUSTERING")
    print("="*70)
    print(f"Input file: {input_path}")
    print(f"Num clusters: {args.num_clusters}")
    print(f"Polynomial degree: {args.degree}")
    print(f"Features: Polynomial={not args.no_polynomial}, Interactions={not args.no_interactions}")
    print(f"Transformations: Sqrt={not args.no_sqrt}, Log={not args.no_log}")
    print("="*70)
    
    # Prepare data
    X_train, X_test, categorical_cols, cat_train, cat_test, _ = prepare_pca_data(
        input_path, train_ratio=args.train_ratio, random_state=args.random_state
    )
    
    print(f"\nData statistics:")
    print(f"  Train samples: {len(X_train):,}")
    print(f"  Test samples: {len(X_test):,}")
    print(f"  PCA components: {X_train.shape[1]}")
    
    # Determine model path
    model_path = get_model_path(input_path, args.num_clusters)
    
    # Try to load existing model
    clusterer = None
    if not args.force_retrain and model_path.exists():
        print("\n" + "="*70)
        print("LOADING EXISTING MODEL")
        print("="*70)
        clusterer = FeatureEngineeredKMeansClusterer.load_model(model_path)
    
    # Train new model if not loaded
    if clusterer is None:
        clusterer = FeatureEngineeredKMeansClusterer(
            num_clusters=args.num_clusters,
            batch_size=args.batch_size,
            max_iter=args.max_iter,
            random_state=args.random_state,
            degree=args.degree,
            use_interactions=not args.no_interactions,
            use_polynomial=not args.no_polynomial,
            use_sqrt=not args.no_sqrt,
            use_log=not args.no_log,
            n_top_features=args.n_top_features
        )
        clusterer.fit(X_train)
        clusterer.save_model(model_path)
    
    # Predict
    print("\nPredicting on train data...")
    train_clusters = clusterer.predict(X_train)
    print("Predicting on test data...")
    test_clusters = clusterer.predict(X_test)
    
    # Metrics
    print("\n" + "="*70)
    print("CLUSTERING METRICS")
    print("="*70)
    
    metrics = clusterer.compute_clustering_metrics(X_test, test_clusters)
    
    print(f"Used clusters: {metrics['used_clusters']} / {args.num_clusters}")
    print(f"Silhouette score: {metrics['silhouette']:.4f}" if metrics['silhouette'] else "Silhouette: N/A")
    print(f"Calinski-Harabasz: {metrics['calinski_harabasz']:.2f}")
    print(f"Davies-Bouldin: {metrics['davies_bouldin']:.4f}")
    
    # Cluster sizes
    unique, counts = np.unique(train_clusters, return_counts=True)
    print(f"\nUsed clusters: {len(unique)} / {args.num_clusters}")
    print("\nCluster usage (top 20):")
    sorted_indices = np.argsort(counts)[::-1]
    for i in range(min(20, len(sorted_indices))):
        idx = sorted_indices[i]
        cluster_id = unique[idx]
        count = counts[idx]
        percentage = count / len(train_clusters) * 100
        bar = '█' * int(percentage / 2)
        print(f"Cluster {cluster_id:3d}: {count:6d} ({percentage:5.1f}%) {bar}")
    
    # Evaluate with categorical columns
    evaluate_with_categorical(test_clusters, cat_test, categorical_cols)
    
    print("\n" + "="*70)
    print("Done!")
    print("="*70)


if __name__ == "__main__":
    main()