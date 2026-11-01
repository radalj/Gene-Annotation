import config
import pandas as pd
import numpy as np
import sys
import argparse
from pathlib import Path
from collections import Counter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import joblib

# Parse command line arguments
parser = argparse.ArgumentParser(description='Clean and process CADD data')
parser.add_argument('input_path', type=str, help='Path to input TSV file')
parser.add_argument('--fill-defaults', action='store_true', 
                    help='Fill NaN values with defaults from annotation file. If not set, keep as NaN.')
parser.add_argument('--output-path', type=str, default=None,
                    help='Output path for cleaned file (default: input_path with _Cleaned suffix)')
parser.add_argument('--n-components', type=int, default=None,
                    help='Number of PCA components to keep. If set, runs PCA and saves reduced data.')
parser.add_argument('--pca-model-path', type=str, default=None,
                    help='Path to save PCA model (default: same directory as output with _pca_model.joblib)')
args = parser.parse_args()

# Convert input path to Path object
input_path = Path(args.input_path)

# Generate output path
if args.output_path:
    output_path = Path(args.output_path)
else:
    if input_path.suffix == '.tsv':
        output_path = input_path.parent / f"{input_path.stem}_Cleaned.tsv"
    else:
        output_path = input_path.parent / f"{input_path.stem}_Cleaned{input_path.suffix}"

# Generate PCA model path
if args.n_components:
    if args.pca_model_path:
        pca_model_path = Path(args.pca_model_path)
    else:
        pca_model_path = output_path.parent / f"{output_path.stem}_pca_model.joblib"

# Get the directory containing the script for annotation CSV
BASE_DIR = Path(__file__).resolve().parent
annotation_csv_path = BASE_DIR / 'CADD_Annotation - CADD Annotations.csv'

# Check if annotation CSV exists
if not annotation_csv_path.exists():
    print(f"Warning: Annotation CSV not found at {annotation_csv_path}")
    print("Will use column means/modes for filling instead.")

# Read the annotation CSV to get column types and default values
if annotation_csv_path.exists():
    annotation_df = pd.read_csv(annotation_csv_path)
else:
    annotation_df = pd.DataFrame()

# Create dictionaries for column types and default values
column_types = {}
default_values = {}

if not annotation_df.empty:
    for _, row in annotation_df.iterrows():
        col_name = row['Column Name'].strip()
        # Clean up column name (remove parentheses)
        col_name = col_name.replace('(', '').replace(')', '').strip()
        data_type = row['Data Type'].strip().lower()
        # Extract default value from description if available
        desc = str(row['Description']) if pd.notna(row['Description']) else ''
        default_val = None
        if 'default:' in desc:
            try:
                default_str = desc.split('default:')[1].split(')')[0].strip()
                if default_str == '0*':
                    default_val = 0
                elif default_str == 'na':
                    default_val = np.nan
                else:
                    try:
                        default_val = float(default_str)
                    except:
                        default_val = default_str
            except:
                default_val = np.nan
        
        column_types[col_name] = data_type
        default_values[col_name] = default_val

# Grouping columns
GROUP_COLS = ['#Chrom', 'Pos']

print(f"Reading data from: {input_path}")
print(f"Fill defaults: {args.fill_defaults}")
print(f"Output path: {output_path}")
if args.n_components:
    print(f"PCA components: {args.n_components}")
    print(f"PCA model path: {pca_model_path}")
print("="*70)

# Read the main data
try:
    df = pd.read_csv(input_path, sep='\t', low_memory=False)
except Exception as e:
    print(f"Error reading file: {e}")
    sys.exit(1)

# Ensure grouping columns exist
for col in GROUP_COLS:
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found in the data")

# Save grouping columns
group_data = df[GROUP_COLS].copy()

# Filter to keep only columns from config
feature_cols = [col for col in df.columns if col in config.CLINVAR_NUMERICAL_COLS or col in config.CLINVAR_CATEGORICAL_COLS]
df = df[feature_cols]

# Convert NA to numpy.nan
df = df.replace('NA', np.nan)

# Force numeric columns to numeric dtype
for col in config.CLINVAR_NUMERICAL_COLS:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Remove columns that became completely empty
df = df.dropna(axis=1, how='all')
# Drop std=0 columns (before normalization)
for col in df.columns:
    if col in config.CLINVAR_NUMERICAL_COLS:
        if df[col].std() == 0:
            df = df.drop(columns=[col])
            print(f"Dropped column '{col}' because it has std=0.")

# Add grouping columns back for aggregation
df[GROUP_COLS] = group_data

print(f"Before aggregation: {df.shape}")
print(f"Unique variants: {df.groupby(GROUP_COLS).ngroups}")

# FIRST: Normalize numerical columns (z-score standardization)
print("\nNormalizing numerical columns...")
for col in df.columns:
    if col in config.CLINVAR_NUMERICAL_COLS and col not in GROUP_COLS:
        mean = df[col].mean()
        std = df[col].std()
        if std > 0:
            df[col] = (df[col] - mean) / std
        else:
            df[col] = 0
            print(f"Column '{col}' has std=0, set to 0")

# Create aggregation dictionary
agg_dict = {}

for col in df.columns:
    if col in GROUP_COLS:
        continue
    
    col_clean = col.replace('(', '').replace(')', '').strip()
    
    if col in config.CLINVAR_NUMERICAL_COLS:
        # For numeric columns: take mean after normalization
        agg_dict[col] = 'mean'
    elif col in config.CLINVAR_CATEGORICAL_COLS:
        # For categorical columns: take mode (most frequent)
        def mode_aggregator(series):
            # Remove NaN
            values = [x for x in series if pd.notna(x)]
            if not values:
                return np.nan
            
            # Count frequencies
            counter = Counter(values)
            max_count = max(counter.values())
            
            # Get all values with max count (ties)
            modes = [val for val, count in counter.items() if count == max_count]
            
            # If tie, take the first one
            return modes[0]
        
        agg_dict[col] = mode_aggregator

# Perform aggregation
print(f"{len(df)} unique variants before aggregation")

df = df.groupby(GROUP_COLS).agg(agg_dict).reset_index()
print(f"After aggregation: {df.shape}")

# Fill NaN values after aggregation
print("\nFilling NaN values...")
total_missing = df.isna().sum().sum()
total_cells = df.shape[0] * df.shape[1]
print(f"Missing percentage before filling: {total_missing / total_cells * 100:.2f}%")

default_missing = 0
mean_missing = 0
mode_missing = 0
kept_nan = 0

for col in df.columns:
    if col in GROUP_COLS:
        continue
    
    col_clean = col.replace('(', '').replace(')', '').strip()
    default_val = default_values.get(col_clean)
    
    if df[col].isna().any():
        missing_count = df[col].isna().sum()
        
        if col in config.CLINVAR_NUMERICAL_COLS:
            if args.fill_defaults and default_val is not None and not pd.isna(default_val):
                # Fill with default value
                default_missing += missing_count
                df[col] = df[col].fillna(default_val)
                print(f"Filled {missing_count} NaN in '{col}' with default value: {default_val}")
            elif args.fill_defaults:
                # Fill with mean if no default
                mean_val = df[col].mean()
                if not pd.isna(mean_val):
                    mean_missing += missing_count
                    df[col] = df[col].fillna(mean_val)
                    print(f"Filled {missing_count} NaN in '{col}' with mean: {mean_val:.4f}")
                else:
                    kept_nan += missing_count
                    print(f"Warning: Could not fill NaN in '{col}' - all values are NaN")
            else:
                # Keep as NaN (don't fill)
                kept_nan += missing_count
                print(f"Keeping {missing_count} NaN values in '{col}' (fill defaults disabled)")
        
        elif col in config.CLINVAR_CATEGORICAL_COLS:
            if args.fill_defaults:
                # For categorical: use mode
                mode_val = df[col].mode()
                if len(mode_val) > 0 and not pd.isna(mode_val[0]):
                    mode_missing += missing_count
                    df[col] = df[col].fillna(mode_val[0])
                    print(f"Filled {missing_count} NaN in '{col}' with mode: {mode_val[0]}")
                elif default_val is not None and not pd.isna(default_val):
                    default_missing += missing_count
                    df[col] = df[col].fillna(default_val)
                    print(f"Filled {missing_count} NaN in '{col}' with default: {default_val}")
                else:
                    kept_nan += missing_count
                    print(f"Warning: Could not fill NaN in '{col}' - no mode or default")
            else:
                # Keep as NaN
                kept_nan += missing_count
                print(f"Keeping {missing_count} NaN values in '{col}' (fill defaults disabled)")

print("\n" + "="*70)
print("FILLING SUMMARY")
print("="*70)
total_filled = default_missing + mean_missing + mode_missing
print(f"Total NaN values: {total_missing}")
print(f"Filled with defaults: {default_missing} ({default_missing/total_cells*100:.2f}% of total cells)")
print(f"Filled with means: {mean_missing} ({mean_missing/total_cells*100:.2f}% of total cells)")
print(f"Filled with modes: {mode_missing} ({mode_missing/total_cells*100:.2f}% of total cells)")
print(f"Kept as NaN: {kept_nan} ({kept_nan/total_cells*100:.2f}% of total cells)")
print(f"Fill defaults setting: {'ENABLED' if args.fill_defaults else 'DISABLED'}")

# Encode categorical columns to integers
print("\nEncoding categorical columns...")
for col in df.columns:
    if col in config.CLINVAR_CATEGORICAL_COLS and col not in GROUP_COLS and col != 'Ref':
        if df[col].isna().any() and not args.fill_defaults:
            # If we're keeping NaN, we need to handle it for encoding
            # Replace NaN with a special value (-1) before encoding
            df[col] = df[col].fillna(-1)
            print(f"Replaced NaN in '{col}' with -1 for encoding")
        df[col] = df[col].astype('category').cat.codes
        print(f"Encoded '{col}' to categorical codes")

# ============================================
# PCA Section
# ============================================
pca_applied = False
if args.n_components:
    print("\n" + "="*70)
    print("APPLYING PCA")
    print("="*70)
    
    # Separate grouping columns from feature columns
    grouping_cols = [col for col in df.columns if col in GROUP_COLS]
    feature_cols = [col for col in df.columns if col not in GROUP_COLS]
    
    print(f"Original features: {len(feature_cols)}")
    print(f"Target components: {args.n_components}")
    
    # Get feature data
    X = df[feature_cols].values
    
    # Handle any remaining NaN values (shouldn't happen but just in case)
    if np.isnan(X).any():
        print("Warning: Found NaN values in feature matrix. Filling with column means...")
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy='mean')
        X = imputer.fit_transform(X)
    
    # Standardize features
    print("Standardizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Determine number of components
    n_features = X_scaled.shape[1]
    n_components = min(args.n_components, n_features)
    
    if n_components < args.n_components:
        print(f"Warning: Requested {args.n_components} components but only {n_features} features available.")
        print(f"Using {n_components} components instead.")
    
    # Fit PCA
    print(f"Fitting PCA with {n_components} components...")
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    # Calculate explained variance
    explained_variance_ratio = pca.explained_variance_ratio_
    cumsum_explained_variance = np.cumsum(explained_variance_ratio)
    
    print(f"\nExplained variance:")
    print(f"  Total explained: {cumsum_explained_variance[-1]:.2%}")
    print(f"  Per component:")
    for i, (ev, cum) in enumerate(zip(explained_variance_ratio[:10], cumsum_explained_variance[:10]), 1):
        print(f"    PC{i:02d}: {ev:.2%} (cumulative: {cum:.2%})")
    
    if len(explained_variance_ratio) > 10:
        print(f"    ... and {len(explained_variance_ratio) - 10} more components")
    
    # Create PCA feature names
    pca_columns = [f'PC{i+1:02d}' for i in range(n_components)]
    
    # Create PCA dataframe
    df_pca = pd.DataFrame(X_pca, columns=pca_columns)
    
    # Add grouping columns back
    df_pca[GROUP_COLS] = df[GROUP_COLS].values

    # Add categorical columns back (if any)
    categorical_cols = [col for col in df.columns if col in config.CLINVAR_CATEGORICAL_COLS and col not in GROUP_COLS]
    if categorical_cols:
        df_pca[categorical_cols] = df[categorical_cols].values
    
    # Save PCA model components
    pca_model = {
        'pca': pca,
        'scaler': scaler,
        'feature_columns': feature_cols,
        'n_components': n_components,
        'explained_variance_ratio': explained_variance_ratio,
        'cumsum_explained_variance': cumsum_explained_variance,
        'mean': pca.mean_,
        'components': pca.components_
    }
    
    # Save PCA model
    print(f"\nSaving PCA model to: {pca_model_path}")
    joblib.dump(pca_model, pca_model_path)
    
    # Replace df with PCA version for saving
    df_original = df.copy()
    df = df_pca
    pca_applied = True
    
    print(f"PCA completed: {len(feature_cols)} features -> {n_components} components")
    print("="*70)

# ============================================
# Save the cleaned data
# ============================================

print(f"\nSaving cleaned data to: {output_path}")
df.to_csv(output_path, sep='\t', index=False)

print(f"Final output: {len(df)} rows, {len(df.columns)} columns")
if pca_applied:
    print(f"  - {len([c for c in df.columns if c.startswith('PC')])} PCA components")
    print(f"  - {len(GROUP_COLS)} grouping columns: {GROUP_COLS}")
else:
    print(f"  - {len([c for c in df.columns if c not in GROUP_COLS])} feature columns")
print(f"Columns: {df.columns.tolist()}")

# Optional: Save feature metadata for PCA
if pca_applied:
    metadata_path = output_path.parent / f"{output_path.stem}_pca_metadata.txt"
    with open(metadata_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("PCA METADATA\n")
        f.write("="*70 + "\n\n")
        f.write(f"Original features: {len(feature_cols)}\n")
        f.write(f"PCA components: {n_components}\n")
        f.write(f"Total explained variance: {cumsum_explained_variance[-1]:.2%}\n\n")
        f.write("Explained variance per component:\n")
        for i, (ev, cum) in enumerate(zip(explained_variance_ratio, cumsum_explained_variance), 1):
            f.write(f"  PC{i:02d}: {ev:.2%} (cumulative: {cum:.2%})\n")
        f.write("\nTop 10 feature loadings per component:\n")
        for i in range(min(10, n_components)):
            f.write(f"\nPC{i+1:02d}:\n")
            loadings = pca.components_[i]
            top_features = np.argsort(np.abs(loadings))[-5:][::-1]
            for idx in top_features:
                f.write(f"  {feature_cols[idx]}: {loadings[idx]:.4f}\n")
    
    print(f"PCA metadata saved to: {metadata_path}")

print("\n" + "="*70)
print("Done!")
print("="*70)
