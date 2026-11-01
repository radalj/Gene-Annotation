import os
import pandas as pd
import numpy as np
from pathlib import Path
import gc
import pickle
import config
import argparse
from multiprocessing import Pool, cpu_count
from functools import partial
import time
import warnings
warnings.filterwarnings('ignore')

# Columns to preserve as-is (not normalized or encoded)
PRESERVE_COLS = ['#Chrom', 'Pos']

def normalize_and_shuffle_parallel(data_dir='full_data', stats_dir='stats', output_dir='cleaned_data', 
                                   num_workers=None, chunk_size=100000, shuffle_seed=42):
    """
    Normalize numerical columns to 0 mean and 1 std, encode categorical columns,
    shuffle rows across parquet files, and save in parallel chunks.
    Memory-friendly: shuffles indices, then fetches rows in blocks.
    '#Chrom' and 'Pos' columns are preserved as-is.
    """
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load statistics
    print("Loading statistics...")
    with open(f'{stats_dir}/stats_final.pkl', 'rb') as f:
        stats = pickle.load(f)
    
    mean = stats['mean']
    std = stats['std']
    n = stats['n']
    
    print(f"Loaded statistics for {len(mean)} numerical columns")
    print(f"Total rows in original data: {stats['total_rows']:,}")
    print(f"Preserving columns: {PRESERVE_COLS}")
    
    # Get all parquet files
    parquet_files = sorted(Path(data_dir).glob('*.parquet'))
    print(f"Found {len(parquet_files)} parquet files")
    
    # Determine number of workers
    if num_workers is None:
        num_workers = min(cpu_count(), 8)
    print(f"Using {num_workers} workers")
    
    # Split files into chunks for each worker
    file_chunks = []
    chunk_size_files = max(1, len(parquet_files) // num_workers)
    
    for i in range(0, len(parquet_files), chunk_size_files):
        file_chunks.append(parquet_files[i:i+chunk_size_files])
    
    print(f"Split into {len(file_chunks)} chunks")
    
    # First, find all categorical columns by reading one file
    print("Identifying categorical columns...")
    categorical_cols = []
    try:
        first_file = parquet_files[0]
        df_first = pd.read_parquet(first_file)
        # Exclude preserved columns from categorical processing
        all_cols = [col for col in df_first.columns if col not in PRESERVE_COLS]
        categorical_cols = [col for col in all_cols if col not in config.CLINVAR_NUMERICAL_COLS]
        print(f"Found {len(categorical_cols)} categorical columns: {categorical_cols[:5]}{'...' if len(categorical_cols) > 5 else ''}")
        print(f"Preserved columns: {[col for col in PRESERVE_COLS if col in df_first.columns]}")
        del df_first
        gc.collect()
    except Exception as e:
        print(f"Error identifying columns: {e}")
        return None
    
    # Build categorical mappings by scanning all files
    print("Building categorical mappings...")
    categorical_mappings = {}
    for col in categorical_cols:
        unique_values = set()
        for file_path in parquet_files:
            try:
                df = pd.read_parquet(file_path, columns=[col])
                unique_values.update(df[col].dropna().unique())
                del df
                gc.collect()
            except Exception as e:
                continue
        mapping = {val: idx for idx, val in enumerate(sorted(unique_values))}
        categorical_mappings[col] = mapping
        print(f"  {col}: {len(mapping)} unique values")
    
    # Save categorical mappings
    with open(f'{output_dir}/categorical_mappings.pkl', 'wb') as f:
        pickle.dump(categorical_mappings, f)
    
    # Process chunks in parallel and save with row tracking
    print("\nProcessing data in parallel with row tracking...")
    start_time = time.time()
    
    temp_dir = f'{output_dir}/temp_chunks'
    os.makedirs(temp_dir, exist_ok=True)
    
    chunk_args = [(i, file_chunks[i]) for i in range(len(file_chunks))]
    
    with Pool(processes=num_workers) as pool:
        process_func = partial(
            process_and_save_chunk_with_tracking,
            numerical_cols=config.CLINVAR_NUMERICAL_COLS,
            categorical_cols=categorical_cols,
            categorical_mappings=categorical_mappings,
            mean=mean,
            std=std,
            preserve_cols=PRESERVE_COLS,
            temp_dir=temp_dir
        )
        
        temp_files = []
        for result in pool.imap_unordered(process_func, chunk_args):
            if result is not None:
                temp_files.append(result)
                print(f"  Completed chunk: {result['rows']:,} rows -> {result['file']}")
    
    elapsed_time = time.time() - start_time
    print(f"Processing completed in {elapsed_time:.2f} seconds")
    print(f"Created {len(temp_files)} temporary files")
    
    # Calculate total rows and track cumulative offsets
    total_rows = 0
    for temp_file_info in temp_files:
        temp_file_info['start_row'] = total_rows
        total_rows += temp_file_info['rows']
    
    print(f"\nTotal rows: {total_rows:,}")
    
    # SHUFFLE INDICES ONLY (memory efficient)
    print("\nShuffling indices...")
    np.random.seed(shuffle_seed)
    
    # Create array of indices (0 to total_rows-1)
    all_indices = np.arange(total_rows, dtype=np.int64)
    shuffled_indices = np.random.permutation(all_indices)
    
    # Free original indices
    del all_indices
    gc.collect()
    
    print(f"Shuffled {len(shuffled_indices):,} indices")
    
    # Now fetch rows in blocks using the shuffled indices
    print(f"\nFetching rows in blocks and saving...")
    
    # Process in blocks to avoid loading all data
    block_size = min(1000000, total_rows)  # 1M rows per block
    num_blocks = max(1, total_rows // block_size)
    if total_rows % block_size != 0:
        num_blocks += 1
    
    print(f"Processing in {num_blocks} blocks of ~{block_size:,} rows")
    
    # Build a mapping from temp file to its data (load on demand)
    temp_file_data = {}
    
    output_chunk_idx = 0
    rows_saved = 0
    
    for block_idx in range(num_blocks):
        start_idx = block_idx * block_size
        end_idx = min((block_idx + 1) * block_size, total_rows)
        block_indices = shuffled_indices[start_idx:end_idx]
        
        print(f"  Block {block_idx+1}/{num_blocks}: fetching rows {start_idx:,}-{end_idx:,}...")
        
        # Collect rows for this block
        block_rows = []
        
        # Group indices by temp file for efficient loading
        indices_by_file = {}
        for global_idx in block_indices:
            # Find which temp file contains this row
            for temp_info in temp_files:
                if temp_info['start_row'] <= global_idx < temp_info['start_row'] + temp_info['rows']:
                    local_idx = global_idx - temp_info['start_row']
                    file_key = temp_info['file']
                    if file_key not in indices_by_file:
                        indices_by_file[file_key] = []
                    indices_by_file[file_key].append(local_idx)
                    break
        
        # Load each temp file once and extract the needed rows
        for file_path, local_indices in indices_by_file.items():
            # Load the temp file if not already loaded
            if file_path not in temp_file_data:
                temp_file_data[file_path] = pd.read_parquet(file_path)
            
            # Extract rows
            df_temp = temp_file_data[file_path]
            chunk_subset = df_temp.iloc[local_indices]
            block_rows.append(chunk_subset)
        
        if block_rows:
            # Combine rows for this block
            block_df = pd.concat(block_rows, ignore_index=True)
            
            # Save this block to output chunks
            num_output_chunks_in_block = max(1, len(block_df) // chunk_size)
            if len(block_df) % chunk_size != 0:
                num_output_chunks_in_block += 1
            
            for i in range(num_output_chunks_in_block):
                chunk_start = i * chunk_size
                chunk_end = min((i + 1) * chunk_size, len(block_df))
                output_chunk = block_df.iloc[chunk_start:chunk_end]
                
                output_file = f'{output_dir}/cleaned_data_chunk_{output_chunk_idx+1:04d}.parquet'
                output_chunk.to_parquet(output_file, index=False, engine='pyarrow', compression='snappy')
                rows_saved += len(output_chunk)
                output_chunk_idx += 1
                print(f"    Saved chunk {output_chunk_idx}: {len(output_chunk):,} rows")
            
            # Free memory
            del block_df, block_rows
            gc.collect()
        
        # Unload temp files to free memory
        if len(temp_file_data) > 2:  # Keep 2 files loaded at a time
            for file_path in list(temp_file_data.keys())[:-2]:
                del temp_file_data[file_path]
                gc.collect()
    
    # Clean up temp files
    print("\nCleaning up temporary files...")
    for temp_file_info in temp_files:
        try:
            os.remove(temp_file_info['file'])
        except:
            pass
    try:
        os.rmdir(temp_dir)
    except:
        pass
    
    # Save metadata
    num_output_chunks = output_chunk_idx
    metadata = {
        'total_rows': total_rows,
        'num_chunks': num_output_chunks,
        'chunk_size': chunk_size,
        'numerical_columns': config.CLINVAR_NUMERICAL_COLS,
        'categorical_columns': categorical_cols,
        'preserved_columns': PRESERVE_COLS,
        'shuffle_seed': shuffle_seed,
        'normalization_stats': stats
    }
    
    with open(f'{output_dir}/cleaned_metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)
    
    # Save summaries
    summary_df = pd.DataFrame({
        'column': config.CLINVAR_NUMERICAL_COLS,
        'original_mean': [mean.get(col, 0) for col in config.CLINVAR_NUMERICAL_COLS],
        'original_std': [std.get(col, 1) for col in config.CLINVAR_NUMERICAL_COLS],
        'count': [n.get(col, 0) for col in config.CLINVAR_NUMERICAL_COLS]
    })
    summary_df.to_csv(f'{output_dir}/normalization_summary.csv', index=False)
    
    if categorical_cols:
        cat_summary = pd.DataFrame({
            'categorical_column': categorical_cols,
            'unique_values': [len(categorical_mappings[col]) for col in categorical_cols]
        })
        cat_summary.to_csv(f'{output_dir}/categorical_summary.csv', index=False)
    
    print(f"\n✓ Cleaning complete!")
    print(f"  - Total rows: {total_rows:,}")
    print(f"  - Numerical columns: {len(config.CLINVAR_NUMERICAL_COLS)}")
    print(f"  - Categorical columns: {len(categorical_cols)}")
    print(f"  - Preserved columns: {PRESERVE_COLS}")
    print(f"  - Output chunks: {num_output_chunks}")
    print(f"  - Rows saved: {rows_saved:,}")
    print(f"  - Output directory: {output_dir}/")
    
    # Free memory
    del shuffled_indices
    gc.collect()
    
    return metadata

def process_and_save_chunk_with_tracking(args, numerical_cols, categorical_cols, 
                                         categorical_mappings, mean, std, preserve_cols, temp_dir):
    """
    Process a chunk of files and save to a temporary file with row tracking.
    args: (chunk_idx, file_paths)
    Preserved columns are left as-is.
    """
    chunk_idx, file_paths = args
    chunk_data = []
    total_rows = 0
    
    for file_path in file_paths:
        try:
            df = pd.read_parquet(file_path)
            
            # Normalize numerical columns (skip preserved columns)
            for col in numerical_cols:
                if col in df.columns and col not in preserve_cols:
                    if df[col].dtype == 'object':
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                    
                    if std.get(col, 0) > 0:
                        df[col] = (df[col] - mean.get(col, 0)) / std.get(col, 1)
                    else:
                        df[col] = 0.0
            
            # Encode categorical columns (skip preserved columns)
            for col in categorical_cols:
                if col in df.columns and col not in preserve_cols:
                    mapping = categorical_mappings.get(col, {})
                    df[col] = df[col].map(lambda x: mapping.get(x, -1)).astype(np.int32)
            
            # Preserve '#Chrom' and 'Pos' columns as-is (no changes)
            # They remain in their original format
            
            chunk_data.append(df)
            total_rows += len(df)
            
            del df
            gc.collect()
            
        except Exception as e:
            print(f"  Error processing {file_path.name}: {e}")
            continue
    
    if chunk_data:
        combined = pd.concat(chunk_data, ignore_index=True)
        
        temp_file = f'{temp_dir}/temp_chunk_{chunk_idx:04d}.parquet'
        combined.to_parquet(temp_file, index=False, engine='pyarrow', compression='snappy')
        
        rows = len(combined)
        del combined
        gc.collect()
        
        return {
            'file': temp_file,
            'rows': rows,
            'chunk_idx': chunk_idx
        }
    else:
        return None

def load_cleaned_data(data_dir='cleaned_data', chunk_pattern='cleaned_data_chunk_*.parquet'):
    """Load all cleaned data chunks."""
    chunk_files = sorted(Path(data_dir).glob(chunk_pattern))
    if not chunk_files:
        raise ValueError(f"No cleaned data chunks found in {data_dir}")
    
    print(f"Loading {len(chunk_files)} chunks...")
    dataframes = []
    for file in chunk_files:
        df = pd.read_parquet(file)
        dataframes.append(df)
    
    return pd.concat(dataframes, ignore_index=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='../../full_data', 
                       help='Directory containing original parquet files')
    parser.add_argument('--stats_dir', default='../stats',
                       help='Directory containing computed statistics')
    parser.add_argument('--output_dir', default='../../cleaned_data',
                       help='Directory to save cleaned data')
    parser.add_argument('--workers', type=int, default=None,
                       help='Number of parallel workers (default: CPU count)')
    parser.add_argument('--chunk_size', type=int, default=100000,
                       help='Number of rows per output chunk')
    parser.add_argument('--shuffle_seed', type=int, default=42,
                       help='Random seed for shuffling')
    args = parser.parse_args()
    
    if args.workers is None:
        args.workers = min(cpu_count(), 8)
    else:
        args.workers = min(args.workers, 8)
    
    results = normalize_and_shuffle_parallel(
        data_dir=args.data_dir,
        stats_dir=args.stats_dir,
        output_dir=args.output_dir,
        num_workers=args.workers,
        chunk_size=args.chunk_size,
        shuffle_seed=args.shuffle_seed
    )
    
    if results:
        print("\n" + "="*50)
        print("FINAL SUMMARY")
        print("="*50)
        print(f"Total rows processed: {results['total_rows']:,}")
        print(f"Chunks saved: {results['num_chunks']}")
        print(f"Numerical columns: {len(results['numerical_columns'])}")
        print(f"Categorical columns: {len(results['categorical_columns'])}")
        print(f"Preserved columns: {results['preserved_columns']}")
        print("="*50)

if __name__ == "__main__":
    main()