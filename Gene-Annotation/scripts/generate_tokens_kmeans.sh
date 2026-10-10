#!/bin/bash
#SBATCH --job-name=tokens_kmeans
#SBATCH --account=adelab
#SBATCH --output=tokens%j.out
#SBATCH --error=tokens%j.err
#SBATCH --time=25:00:00
#SBATCH --mem=412G
#SBATCH --cpus-per-task=8
#SBATCH --partition=genomics
#SBATCH --qos=adelab

set -euo pipefail

echo "Starting Token Generation at $(date)"
export PYTHONUNBUFFERED=1

module load python/3.12 2>/dev/null || module load python/3.11 2>/dev/null || module load python/3.10 2>/dev/null

# Use the same CADD PCA chunks as the current K-means training run.
PROJECT_DIR="${GENE_ANNOTATION_DIR:-$HOME/Gene-Annotation/Gene-Annotation}"
INPUT_DIR="${CADD_PCA_DIR:-$HOME/datasets/cadd_pca}"
MODEL_PATH="${KMEANS_MODEL_DIR:-$PROJECT_DIR/models/Kmeans}"
OUTPUT_DIR="${KMEANS_TOKEN_DIR:-$PROJECT_DIR/tokens/Kmeans}"

echo "Input: $INPUT_DIR"
echo "Models: $MODEL_PATH"
echo "Output: $OUTPUT_DIR"

# Run the token generation script
python -u "$PROJECT_DIR/predict_minibatch_kmeans_chunks.py" \
    "$INPUT_DIR" \
    "$MODEL_PATH" \
    "$OUTPUT_DIR" \
    --pattern "*_pca.parquet" \
    --compression "snappy" \
    --num-workers 6

echo "Token generation completed at $(date)"
