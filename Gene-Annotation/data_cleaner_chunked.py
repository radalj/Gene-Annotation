import config
import pandas as pd
import numpy as np
import sys
import argparse
from pathlib import Path
from collections import Counter

# Parse command line arguments
parser = argparse.ArgumentParser(description='Clean and process CADD data')
parser.add_argument('input_path', type=str, help='Path to input TSV file')
args = parser.parse_args()

# Convert input path to Path object
input_path = Path(args.input_path)

# Generate output path by adding "Cleaned" before the extension
if input_path.suffix == '.tsv':
    output_path = input_path.parent / f"{input_path.stem}_Cleaned.tsv"
else:
    output_path = input_path.parent / f"{input_path.stem}_Cleaned{input_path.suffix}"

# Get the directory containing the script for annotation CSV
BASE_DIR = Path(__file__).resolve().parent
annotation_csv_path = BASE_DIR / 'CADD_Annotation - CADD Annotations.csv'

# Read the annotation CSV to get column types and default values
annotation_df = pd.read_csv(annotation_csv_path)

# Create dictionaries for column types and default values
column_types = {}
default_values = {}

for _, row in annotation_df.iterrows():
    col_name = row['Column Name'].strip()
    col_name = col_name.replace('(', '').replace(')', '').strip()
    data_type = row['Data Type'].strip().lower()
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

# Process in chunks to save memory
chunk_size = 500000  # Process 500k rows at a time
chunks = []
total_rows = 0

# First, determine which columns to keep
# Read a small sample to get column names
sample_df = pd.read_csv(input_path, sep='\t', nrows=5)
feature_cols = [col for col in sample_df.columns if col in config.CLINVAR_NUMERICAL_COLS or col in config.CLINVAR_CATEGORICAL_COLS]

print(f"Processing {len(feature_cols)} feature columns")

# Process chunks
for chunk_idx, chunk in enumerate(pd.read_csv(input_path, sep='\t', chunksize=chunk_size, low_memory=False)):
    # Filter to keep only feature columns
    chunk = chunk[feature_cols]
    
    # Convert NA to numpy.nan
    chunk = chunk.replace('NA', np.nan)
    
    # Force numeric columns to numeric dtype
    for col in config.CLINVAR_NUMERICAL_COLS:
        if col in chunk.columns:
            chunk[col] = pd.to_numeric(chunk[col], errors='coerce')
    
    # Remove columns that became completely empty in this chunk (will handle globally later)
    chunk = chunk.dropna(axis=1, how='all')
    
    chunks.append(chunk)
    total_rows += len(chunk)
    print(f"Processed chunk {chunk_idx + 1}: {len(chunk)} rows, total so far: {total_rows}")
    
    # Free memory
    del chunk

print(f"Total rows processed: {total_rows}")

# Concatenate all chunks
print("Concatenating chunks...")
df = pd.concat(chunks, ignore_index=True)
del chunks
print(f"Final dataframe shape: {df.shape}")

# Add grouping columns back
print("Adding grouping columns...")
group_data = pd.read_csv(input_path, sep='\t', usecols=GROUP_COLS, low_memory=False)
df[GROUP_COLS] = group_data

# Drop std=0 columns (before normalization)
print("Checking for zero-variance columns...")
cols_to_drop = []
for col in df.columns:
    if col in config.CLINVAR_NUMERICAL_COLS and col not in GROUP_COLS:
        if df[col].std() == 0:
            cols_to_drop.append(col)
            print(f"Dropping column '{col}' because it has std=0.")

if cols_to_drop:
    df = df.drop(columns=cols_to_drop)

print(f"Before aggregation: {df.shape}")
print(f"Unique variants: {df.groupby(GROUP_COLS).ngroups}")

# Normalize numerical columns (z-score standardization)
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
    
    if col in config.CLINVAR_NUMERICAL_COLS:
        agg_dict[col] = 'mean'
    elif col in config.CLINVAR_CATEGORICAL_COLS:
        def mode_aggregator(series):
            values = [x for x in series if pd.notna(x)]
            if not values:
                return np.nan
            counter = Counter(values)
            max_count = max(counter.values())
            modes = [val for val, count in counter.items() if count == max_count]
            return modes[0]
        agg_dict[col] = mode_aggregator

# Perform aggregation
print(f"Aggregating {len(df)} rows by {GROUP_COLS}...")
df = df.groupby(GROUP_COLS).agg(agg_dict).reset_index()
print(f"After aggregation: {df.shape}")

# Fill NaN values after aggregation
print("\nFilling NaN values...")
total_missing = df.isna().sum().sum()
total_cells = df.shape[0] * df.shape[1]
print(f"Missing percentage before filling: {total_missing / total_cells * 100:.2f}%")
default_missing = 0

for col in df.columns:
    if col in GROUP_COLS:
        continue
    
    col_clean = col.replace('(', '').replace(')', '').strip()
    default_val = default_values.get(col_clean)
    
    if col in config.CLINVAR_NUMERICAL_COLS:
        if df[col].isna().any():
            if default_val is not None and not pd.isna(default_val):
                default_missing += df[col].isna().sum()
                df[col] = df[col].fillna(default_val)
                print(f"Filled NaN in '{col}' with default value: {default_val}")
            else:
                mean_val = df[col].mean()
                df[col] = df[col].fillna(mean_val)
                print(f"Filled NaN in '{col}' with mean: {mean_val:.4f}")
    
    elif col in config.CLINVAR_CATEGORICAL_COLS:
        if df[col].isna().any():
            mode_val = df[col].mode()
            if len(mode_val) > 0:
                df[col] = df[col].fillna(mode_val[0])
                print(f"Filled NaN in '{col}' with mode: {mode_val[0]}")
            elif default_val is not None and not pd.isna(default_val):
                df[col] = df[col].fillna(default_val)
                print(f"Filled NaN in '{col}' with default: {default_val}")

print(f"Default values used for filling percentage: {default_missing / total_cells * 100:.2f}%")

# Encode categorical columns to integers
print("\nEncoding categorical columns...")
for col in df.columns:
    if col in config.CLINVAR_CATEGORICAL_COLS and col not in GROUP_COLS and col != 'Ref':
        df[col] = df[col].astype('category').cat.codes
        print(f"Encoded '{col}' to categorical codes")

# Save the cleaned data
print(f"\nSaving cleaned data to: {output_path}")
df.to_csv(output_path, sep='\t', index=False)
print(f"Final output: {len(df)} rows, {len(df.columns)} columns")
print(f"Columns: {df.columns.tolist()}")
