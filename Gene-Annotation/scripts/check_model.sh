#!/bin/bash
#SBATCH --job-name=check_model
#SBATCH --account=adelab
#SBATCH --output=check_model%j.out
#SBATCH --error=check_model%j.err
#SBATCH --time=05:00:00
#SBATCH --mem=255G
#SBATCH --cpus-per-task=32
#SBATCH --partition=genomics
#SBATCH --qos=adelab


cd $SLURM_SUBMIT_DIR

echo "Starting Token Generation at $(date)"
export PYTHONUNBUFFERED=1

module load python/3.12 2>/dev/null || module load python/3.11 2>/dev/null || module load python/3.10 2>/dev/null

# Set paths
INPUT_DIR="~/Gene-Annotation/cleaned_data"
MODEL_PATH="~/Gene-Annotation/Gene-Annotation/models/Kmeans/cleaned_data_kmeans_chunked_optimized.pkl"
OUTPUT_DIR="~/Gene-Annotation/Gene-Annotation/tokens/"

# Run the token generation script
python ../model_check.py \
    "$INPUT_DIR" \
    "$MODEL_PATH" \
    --pattern "cleaned_data_chunk_*.parquet" \
    

echo "Token generation completed at $(date)"