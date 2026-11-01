import os
import pandas as pd
import numpy as np
from pathlib import Path
import gc
import pickle
import config 
import argparse
from multiprocessing import Pool, Manager, cpu_count
from functools import partial
import time
import warnings
warnings.filterwarnings('ignore')

def process_file_chunk(file_paths, numerical_cols):
    """
    Process a chunk of parquet files and return aggregate statistics.
    """
    # Initialize statistics for this chunk
    n = {col: 0 for col in numerical_cols}
    mean = {col: 0.0 for col in numerical_cols}
    M2 = {col: 0.0 for col in numerical_cols}
    total_rows = 0
    processed_files = 0
    
    for file_path in file_paths:
        try:
            # Read only numerical columns to save memory
            df = pd.read_parquet(file_path, columns=numerical_cols)
            
            # Convert to float32 to save memory
            df = df.astype(np.float32)
            
            # Process each column
            for col in numerical_cols:
                # Get non-null values
                values = df[col].dropna().values
                
                if len(values) == 0:
                    continue
                
                # Update statistics using Welford's algorithm
                for x in values:
                    n[col] += 1
                    delta = x - mean[col]
                    mean[col] += delta / n[col]
                    delta2 = x - mean[col]
                    M2[col] += delta * delta2
            
            total_rows += len(df)
            processed_files += 1
            
            # Free memory
            del df
            gc.collect()
            
        except Exception as e:
            print(f"  Error processing {file_path.name}: {e}")
            continue
    
    return {
        'n': n,
        'mean': mean,
        'M2': M2,
        'total_rows': total_rows,
        'processed_files': processed_files
    }

def merge_stats(stat_list):
    """
    Merge statistics from multiple workers using Welford's algorithm.
    """
    # Initialize merged statistics
    merged_n = {col: 0 for col in stat_list[0]['n'].keys()}
    merged_mean = {col: 0.0 for col in stat_list[0]['mean'].keys()}
    merged_M2 = {col: 0.0 for col in stat_list[0]['M2'].keys()}
    total_rows = 0
    total_files = 0
    
    for stats in stat_list:
        total_rows += stats['total_rows']
        total_files += stats['processed_files']
        
        for col in merged_n.keys():
            if stats['n'][col] == 0:
                continue
                
            if merged_n[col] == 0:
                # First contribution
                merged_n[col] = stats['n'][col]
                merged_mean[col] = stats['mean'][col]
                merged_M2[col] = stats['M2'][col]
            else:
                # Merge two sets of statistics
                n_a, mean_a, M2_a = merged_n[col], merged_mean[col], merged_M2[col]
                n_b, mean_b, M2_b = stats['n'][col], stats['mean'][col], stats['M2'][col]
                
                # Combined n
                n_combined = n_a + n_b
                
                # Combined mean
                mean_combined = (n_a * mean_a + n_b * mean_b) / n_combined
                
                # Combined M2
                delta = mean_b - mean_a
                M2_combined = M2_a + M2_b + delta * delta * (n_a * n_b) / n_combined
                
                merged_n[col] = n_combined
                merged_mean[col] = mean_combined
                merged_M2[col] = M2_combined
    
    return {
        'n': merged_n,
        'mean': merged_mean,
        'M2': merged_M2,
        'total_rows': total_rows,
        'processed_files': total_files
    }

def compute_stats_parallel(data_dir='full_data', output_dir='stats', num_workers=None):
    """
    Compute mean and std for numerical columns in parallel across parquet files.
    
    Uses Welford's online algorithm with parallel processing to compute 
    mean and variance in one pass without storing all data in memory.
    """
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all parquet files
    parquet_files = sorted(Path(data_dir).glob('*.parquet'))
    print(f"Found {len(parquet_files)} parquet files")
    
    if len(parquet_files) == 0:
        print("No parquet files found!")
        return None
    
    # Determine number of workers
    if num_workers is None:
        num_workers = min(cpu_count(), len(parquet_files), 16)  # Limit to 16 to avoid memory issues
    print(f"Using {num_workers} workers")
    
    # Split files into chunks for each worker
    file_chunks = []
    chunk_size = max(1, len(parquet_files) // num_workers)
    
    for i in range(0, len(parquet_files), chunk_size):
        file_chunks.append(parquet_files[i:i+chunk_size])
    
    print(f"Split into {len(file_chunks)} chunks")
    
    # Process chunks in parallel
    start_time = time.time()
    
    with Pool(processes=num_workers) as pool:
        # Create partial function with fixed parameters
        process_func = partial(process_file_chunk, numerical_cols=config.CLINVAR_NUMERICAL_COLS)
        
        # Process chunks in parallel with progress indicator
        results = []
        for i, result in enumerate(pool.imap_unordered(process_func, file_chunks)):
            results.append(result)
            print(f"  Completed chunk {i+1}/{len(file_chunks)}")
    
    elapsed_time = time.time() - start_time
    print(f"Parallel processing completed in {elapsed_time:.2f} seconds")
    
    # Merge results from all workers
    print("Merging statistics from all workers...")
    merged_stats = merge_stats(results)
    
    # Calculate final standard deviation
    std = {}
    for col in config.CLINVAR_NUMERICAL_COLS:
        n = merged_stats['n'][col]
        if n > 1:
            std[col] = np.sqrt(merged_stats['M2'][col] / n)  # population std
            # For sample std use: np.sqrt(merged_stats['M2'][col] / (n - 1))
        else:
            std[col] = np.nan
    
    # Save final results
    final_results = {
        'n': merged_stats['n'],
        'mean': merged_stats['mean'],
        'std': std,
        'M2': merged_stats['M2'],
        'processed_files': merged_stats['processed_files'],
        'total_rows': merged_stats['total_rows']
    }
    
    # Save as pickle
    with open(f'{output_dir}/stats_final.pkl', 'wb') as f:
        pickle.dump(final_results, f)
    
    # Save as CSV for easy viewing
    stats_df = pd.DataFrame({
        'column': config.CLINVAR_NUMERICAL_COLS,
        'count': [merged_stats['n'][col] for col in config.CLINVAR_NUMERICAL_COLS],
        'mean': [merged_stats['mean'][col] for col in config.CLINVAR_NUMERICAL_COLS],
        'std': [std[col] for col in config.CLINVAR_NUMERICAL_COLS]
    })
    stats_df.to_csv(f'{output_dir}/stats_summary.csv', index=False)
    
    # Also save mean and std as separate files for easy loading
    mean_df = pd.DataFrame.from_dict(merged_stats['mean'], orient='index', columns=['mean'])
    mean_df.to_csv(f'{output_dir}/means.csv')
    
    std_df = pd.DataFrame.from_dict(std, orient='index', columns=['std'])
    std_df.to_csv(f'{output_dir}/stds.csv')
    
    print(f"\nProcessing complete!")
    print(f"Processed {merged_stats['processed_files']} files with {merged_stats['total_rows']:,} total rows")
    print(f"Results saved to {output_dir}/")
    print(f"  - stats_final.pkl: full statistics")
    print(f"  - stats_summary.csv: summary table")
    print(f"  - means.csv: just means")
    print(f"  - stds.csv: just standard deviations")
    
    return final_results

def load_stats(stats_dir='stats'):
    """Helper function to load saved statistics"""
    with open(f'{stats_dir}/stats_final.pkl', 'rb') as f:
        return pickle.load(f)

def compute_stats_incremental(data_dir='full_data', output_dir='stats'):
    """
    Compute mean and std for numerical columns incrementally across parquet files.
    
    Uses Welford's online algorithm to compute mean and variance in one pass
    without storing all data in memory.
    """
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all parquet files
    parquet_files = sorted(Path(data_dir).glob('*.parquet'))
    print(f"Found {len(parquet_files)} parquet files")
    
    # Initialize statistics dictionaries
    n = {col: 0 for col in config.CLINVAR_NUMERICAL_COLS}
    mean = {col: 0.0 for col in config.CLINVAR_NUMERICAL_COLS}
    M2 = {col: 0.0 for col in config.CLINVAR_NUMERICAL_COLS}  # sum of squared differences
    
    processed_files = 0
    total_rows = 0
    
    for file_path in parquet_files:
        print(f"Processing {file_path.name}...")
        
        try:
            # Read only numerical columns to save memory
            df = pd.read_parquet(file_path, columns=config.CLINVAR_NUMERICAL_COLS)
            
            # Convert to float32 to save memory
            df = df.astype(np.float32)
            
            # Process each column
            for col in config.CLINVAR_NUMERICAL_COLS:
                # Get non-null values
                values = df[col].dropna().values
                
                if len(values) == 0:
                    continue
                
                # Update statistics using Welford's algorithm
                for x in values:
                    n[col] += 1
                    delta = x - mean[col]
                    mean[col] += delta / n[col]
                    delta2 = x - mean[col]
                    M2[col] += delta * delta2
            
            total_rows += len(df)
            processed_files += 1
            
            # Free memory
            del df
            gc.collect()
            
            # Save checkpoint every 5 files
            if processed_files % 5 == 0:
                checkpoint = {
                    'n': n,
                    'mean': mean,
                    'M2': M2,
                    'processed_files': processed_files,
                    'total_rows': total_rows
                }
                with open(f'{output_dir}/stats_checkpoint_{processed_files}.pkl', 'wb') as f:
                    pickle.dump(checkpoint, f)
                print(f"  Checkpoint saved after {processed_files} files")
                
        except Exception as e:
            print(f"  Error processing {file_path.name}: {e}")
            continue
    
    # Calculate final standard deviation
    std = {}
    for col in config.CLINVAR_NUMERICAL_COLS:
        if n[col] > 1:
            std[col] = np.sqrt(M2[col] / n[col])  # population std
            # For sample std use: np.sqrt(M2[col] / (n[col] - 1))
        else:
            std[col] = np.nan
    
    # Save final results
    results = {
        'n': n,
        'mean': mean,
        'std': std,
        'M2': M2,
        'processed_files': processed_files,
        'total_rows': total_rows
    }
    
    # Save as pickle
    with open(f'{output_dir}/stats_final.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    # Save as CSV for easy viewing
    stats_df = pd.DataFrame({
        'column': config.CLINVAR_NUMERICAL_COLS,
        'count': [n[col] for col in config.CLINVAR_NUMERICAL_COLS],
        'mean': [mean[col] for col in config.CLINVAR_NUMERICAL_COLS],
        'std': [std[col] for col in config.CLINVAR_NUMERICAL_COLS]
    })
    stats_df.to_csv(f'{output_dir}/stats_summary.csv', index=False)
    
    # Also save mean and std as separate files for easy loading
    mean_df = pd.DataFrame.from_dict(mean, orient='index', columns=['mean'])
    mean_df.to_csv(f'{output_dir}/means.csv')
    
    std_df = pd.DataFrame.from_dict(std, orient='index', columns=['std'])
    std_df.to_csv(f'{output_dir}/stds.csv')
    
    print(f"\nProcessing complete!")
    print(f"Processed {processed_files} files with {total_rows:,} total rows")
    print(f"Results saved to {output_dir}/")
    print(f"  - stats_final.pkl: full statistics")
    print(f"  - stats_summary.csv: summary table")
    print(f"  - means.csv: just means")
    print(f"  - stds.csv: just standard deviations")
    
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='../../full_data', 
                       help='Directory containing parquet files')
    parser.add_argument('--output_dir', default='../stats',
                       help='Directory to save statistics')
    parser.add_argument('--workers', type=int, default=None,
                       help='Number of parallel workers (default: CPU count)')
    parser.add_argument('--sequential', action='store_true',
                       help='Use sequential processing instead of parallel')
    args = parser.parse_args()
    
    if args.sequential:
        results = compute_stats_incremental(args.data_dir, args.output_dir)
    else:
        results = compute_stats_parallel(args.data_dir, args.output_dir, args.workers)
    
if __name__ == "__main__":
    main()