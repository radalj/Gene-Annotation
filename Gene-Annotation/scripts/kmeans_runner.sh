#!/bin/bash
#SBATCH --job-name=kmeans_optimized
#SBATCH --account=adelab
#SBATCH --output=kmeans_opt%j.out
#SBATCH --error=kmeans_opt%j.err
#SBATCH --time=96:00:00
#SBATCH --mem=255G
#SBATCH --cpus-per-task=32
#SBATCH --partition=genomics
#SBATCH --qos=adelab

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

echo "Starting Optimized KMEANS at $(date)"
export PYTHONUNBUFFERED=1

module load python/3.12 2>/dev/null || module load python/3.11 2>/dev/null || module load python/3.10 2>/dev/null

# CADD PCA parquet chunks (override with CADD_PCA_DIR if stored elsewhere).
INPUT_DIR="${CADD_PCA_DIR:-$HOME/datasets/cadd_pca}"

# Run with optimized parameters
python ../minibatch_Kmeans.py "$INPUT_DIR" \
    --pca \
    --num-clusters 256 \
    --target-batch-size 2000000 \
    --max-iter 50 \
    --eval-every 2 \
    --no-autotune

echo "Completed at $(date)"
