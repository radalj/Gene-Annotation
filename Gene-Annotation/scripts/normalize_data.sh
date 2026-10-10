#!/bin/bash
#SBATCH --job-name=normalize_clean
#SBATCH --account=adelab
#SBATCH --output=normalize_clean.out
#SBATCH --error=normalize_clean.err
#SBATCH --time=12:00:00
#SBATCH --mem=512G
#SBATCH --cpus-per-task=32
#SBATCH --partition=genomics
#SBATCH --qos=adelab

cd $SLURM_SUBMIT_DIR

echo "========================================="
echo "Starting Data Normalization and Cleaning at $(date)"
echo "========================================="
echo "Host: $(hostname)"
echo "CPU Cores Available: $(nproc)"
echo "Memory Available: $(free -h | grep Mem | awk '{print $2}')"
echo "========================================="

export PYTHONUNBUFFERED=1

# Load Python module
module load python/3.12 2>/dev/null || module load python/3.11 2>/dev/null || module load python/3.9 2>/dev/null

# Check if config.py exists
if [ ! -f "../config.py" ]; then
    echo "ERROR: config.py not found in ../"
    echo "Please ensure config.py is in the parent directory"
    exit 1
fi

# Check if stats exist
if [ ! -f "../stats/stats_final.pkl" ]; then
    echo "ERROR: stats_final.pkl not found in ../stats/"
    echo "Please run the statistics computation first"
    exit 1
fi

echo "Starting normalization at $(date)"

python3 -u ../normalize_data.py \
    --data_dir ../../full_data_pos12 \
    --stats_dir ../stats \
    --output_dir ../../cleaned_data \
    --workers ${SLURM_CPUS_PER_TASK} \
    --chunk_size 100000 \
    --shuffle_seed 42

if [ $? -eq 0 ]; then
    echo "========================================="
    echo "Data normalization completed successfully at $(date)"
    echo "========================================="
    
    # Verify output
    if [ -f "../../cleaned_data/cleaned_metadata.pkl" ]; then
        echo "✓ cleaned_metadata.pkl created"
        echo "✓ normalization_summary.csv created"
        
        # Count chunks
        num_chunks=$(ls -1 ../../cleaned_data/cleaned_data_chunk_*.parquet 2>/dev/null | wc -l)
        echo "✓ Created ${num_chunks} data chunks"
        
        # Show summary
        echo "========================================="
        echo "Summary of cleaned data:"
        python3 -c "
import pickle
try:
    with open('../../cleaned_data/cleaned_metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)
    print(f\"  Total rows: {metadata['total_rows']:,}\")
    print(f\"  Number of chunks: {metadata['num_chunks']}\")
    print(f\"  Chunk size: {metadata['chunk_size']:,}\")
    print(f\"  Numerical columns: {len(metadata['numerical_columns'])}\")
    print(f\"  Shuffle seed: {metadata['shuffle_seed']}\")
except Exception as e:
    print(f\"  Could not read metadata: {e}\")
"
    else
        echo "WARNING: cleaned_metadata.pkl not found - normalization may have failed"
    fi
else
    echo "========================================="
    echo "ERROR: Job failed at $(date)"
    echo "Check normalize_clean.err for details"
    echo "========================================="
    exit 1
fi

echo "========================================="
echo "Job finished at $(date)"
echo "========================================="    