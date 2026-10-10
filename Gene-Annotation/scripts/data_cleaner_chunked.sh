#!/bin/bash
#SBATCH --job-name=cadd_clinad
#SBATCH --account=adelab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=genomics
#SBATCH --qos=adelab
#SBATCH --time=200:00:00
#SBATCH --output=chunked_data_stats.out
#SBATCH --error=chunked_data_stats.err
#SBATCH --mem=100G

cd $SLURM_SUBMIT_DIR

echo "========================================="
echo "Starting Parallel Statistics Computation at $(date)"
echo "========================================="
echo "Host: $(hostname)"
echo "CPU Cores Available: $(nproc)"
echo "Memory Available: $(free -h | grep Mem | awk '{print $2}')"
echo "========================================="

export PYTHONUNBUFFERED=1

# Load Python module (try multiple versions if needed)
module load python/3.12 2>/dev/null || module load python/3.11 2>/dev/null || module load python/3.9 2>/dev/null

# Check if config.py exists
if [ ! -f "../config.py" ]; then
    echo "ERROR: config.py not found in ../"
    echo "Please ensure config.py is in the parent directory"
    exit 1
fi

# Run parallel statistics computation
echo "Starting computation at $(date)"
echo "Using ${SLURM_CPUS_PER_TASK} workers"

python3 -u ../data_cleaner_chunked.py \
    --data_dir ../../full_data_pos12 \
    --output_dir ../stats \
    --workers ${SLURM_CPUS_PER_TASK}

# Check exit status
if [ $? -eq 0 ]; then
    echo "========================================="
    echo "Statistics computation completed successfully at $(date)"
    echo "========================================="
    
    # Verify output files were created
    if [ -f "../stats/stats_final.pkl" ]; then
        echo "✓ stats_final.pkl created"
        echo "✓ stats_summary.csv created"
        echo "✓ means.csv created"
        echo "✓ stds.csv created"
        
        # Show summary statistics
        echo "========================================="
        echo "Summary of computed statistics:"
        python3 -c "
import pandas as pd
import pickle
try:
    with open('../stats/stats_final.pkl', 'rb') as f:
        stats = pickle.load(f)
    print(f\"  Total files processed: {stats['processed_files']}\")
    print(f\"  Total rows processed: {stats['total_rows']:,}\")
    print(f\"  Columns processed: {len(stats['mean'])}\")
    print(\"  First few columns:\")
    for i, (col, mean) in enumerate(list(stats['mean'].items())[:5]):
        print(f\"    {col}: mean={mean:.4f}, std={stats['std'][col]:.4f}, n={stats['n'][col]:,}\")
except Exception as e:
    print(f\"  Could not read stats file: {e}\")
"
    else:
        echo "WARNING: stats_final.pkl not found - computation may have failed"
    fi
else
    echo "========================================="
    echo "ERROR: Job failed at $(date)"
    echo "Check stats_parallel.err for details"
    echo "========================================="
    exit 1
fi

echo "========================================="
echo "Job finished at $(date)"
echo "========================================="