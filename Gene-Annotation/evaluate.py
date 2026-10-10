from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import entropy
import config

################################################################################
# Metrics
################################################################################


def cluster_entropy(labels):
    """
    Shannon entropy of a label distribution.
    """
    counts = labels.value_counts()
    p = counts / counts.sum()
    return entropy(p, base=2)


def cluster_purity(labels):
    """
    Majority class fraction.
    """
    counts = labels.value_counts()
    return counts.max() / counts.sum()


def evaluate_column(cluster_ids, values):
    """
    Evaluate clustering quality for a single categorical column.
    Handles edge cases like single-point clusters and empty clusters.
    """
    df = pd.DataFrame({
        "cluster": cluster_ids,
        "label": values
    })
    
    df = df.dropna()
    
    # Skip if no data
    if df.empty:
        return {
            "clusters": 0,
            "mean_entropy": np.nan,
            "std_entropy": np.nan,
            "mean_purity": np.nan,
            "std_purity": np.nan,
            "mean_classes": np.nan,
            "std_classes": np.nan,
        }
    
    entropies = []
    purities = []
    class_counts = []
    cluster_sizes_for_weighted = []  # Track cluster sizes for weighted average
    
    for cluster_id, group in df.groupby("cluster"):
        # Skip clusters with only 1 sample (entropy is undefined)
        if len(group) <= 1:
            continue
            
        label_counts = group["label"].value_counts()
        cluster_size = len(group)
        
        # Only compute entropy if there's more than 1 unique label
        if len(label_counts) > 1:
            p = label_counts / label_counts.sum()
            entropies.append(entropy(p, base=2))
        else:
            # Perfect purity, entropy = 0
            entropies.append(0.0)
        
        # Purity is always defined
        purities.append(label_counts.max() / label_counts.sum())
        class_counts.append(len(label_counts))
        cluster_sizes_for_weighted.append(cluster_size)  # Track size for this cluster
    
    # If all clusters were skipped (all clusters had 1 sample)
    if not entropies:
        return {
            "clusters": df["cluster"].nunique(),
            "mean_entropy": np.nan,
            "std_entropy": np.nan,
            "mean_purity": np.nan,
            "std_purity": np.nan,
            "mean_classes": np.nan,
            "std_classes": np.nan,
        }
    
    entropies = np.array(entropies)
    purities = np.array(purities)
    class_counts = np.array(class_counts)
    cluster_sizes_for_weighted = np.array(cluster_sizes_for_weighted)
    
    # Get mean_entropy as weighted mean of entropies by cluster size
    # FIXED: Use cluster_sizes_for_weighted instead of all cluster sizes
    if len(entropies) > 0 and len(cluster_sizes_for_weighted) > 0:
        mean_entropy = np.average(entropies, weights=cluster_sizes_for_weighted)
    else:
        mean_entropy = np.nan
    
    return {
        "clusters": len(entropies),
        "mean_entropy": mean_entropy,
        "std_entropy": np.nanstd(entropies) if len(entropies) > 1 else 0.0,
        "mean_purity": np.nanmean(purities),
        "std_purity": np.nanstd(purities) if len(purities) > 1 else 0.0,
        "mean_classes": np.nanmean(class_counts),
        "std_classes": np.nanstd(class_counts) if len(class_counts) > 1 else 0.0,
    }


def evaluate_clusters(cluster_ids, df, categorical_columns):
    """
    Evaluate clustering quality for multiple categorical columns.
    """
    print("=" * 70)
    print("Evaluation")
    print("=" * 70)
    
    results = []
    
    for column in categorical_columns:
        if column not in df.columns:
            continue
        
        stats = evaluate_column(cluster_ids, df[column])
        stats["column"] = column
        results.append(stats)
        
        print(f"\n{column}")
        print("-" * 40)
        print(f"Clusters        : {stats['clusters']}")
        
        # Handle NaN values in output
        mean_entropy = stats['mean_entropy']
        std_entropy = stats['std_entropy']
        mean_purity = stats['mean_purity']
        std_purity = stats['std_purity']
        mean_classes = stats['mean_classes']
        std_classes = stats['std_classes']
        
        if np.isnan(mean_entropy):
            print(f"Mean entropy    : N/A (all clusters have 1 sample)")
        else:
            print(f"Mean entropy    : {mean_entropy:.4f}")
            print(f"Entropy std     : {std_entropy:.4f}")
        
        if np.isnan(mean_purity):
            print(f"Mean purity     : N/A")
        else:
            print(f"Mean purity     : {mean_purity:.4f}")
            print(f"Purity std      : {std_purity:.4f}")
        
        if np.isnan(mean_classes):
            print(f"Mean #classes   : N/A")
        else:
            print(f"Mean #classes   : {mean_classes:.2f}")
            print(f"Std #classes    : {std_classes:.2f}")
    
    results = pd.DataFrame(results)
    return results


################################################################################
# Main
################################################################################

def main():
    # Example usage - you would need to define cluster_ids and data
    # results = evaluate_clusters(
    #     cluster_ids,
    #     data,
    #     CATEGORICAL_COLUMNS,
    # )
    # results.to_csv("evaluation_results.csv", index=False)
    # print("\nSaved evaluation_results.csv")
    pass


if __name__ == "__main__":
    main()