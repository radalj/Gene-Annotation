#!/usr/bin/env bash
#SBATCH --job-name=hyena_motif_eval
#SBATCH --account=cuda
#SBATCH --output=hyena_motif_%j.out
#SBATCH --error=hyena_motif_%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
: "${MOTIFS_FILE:?Set MOTIFS_FILE to a labeled JASPAR PFM file}"
: "${DATASET_DIR:?Set DATASET_DIR to the original GLRB DatasetDict for genomic block bootstrap}"

# HYENA_DIR is explicit under Slurm because sbatch may copy this script.
if [[ -z "${HYENA_DIR:-}" ]]; then
    HYENA_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
fi
cd "$HYENA_DIR"
[[ -f evaluate_motif_predictions.py ]] || { echo "Set HYENA_DIR to the repository directory" >&2; exit 1; }
if type module >/dev/null 2>&1; then
    module load cuda/12.8
    module load python/3.12.9
fi
PYTHON="${HYENA_PYTHON:-${VQVAE_VENV:-$HOME/vqvae-gpu}/bin/python}"
RUN_ROOT="${RUN_ROOT:-$HYENA_DIR/rf_tokenized_checkpoints}"
OUTPUT_DIR="${OUTPUT_DIR:-$HYENA_DIR/motif_evaluation_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}"
"$PYTHON" -u evaluate_motif_predictions.py \
    --run "base_only=${BASE_ONLY_RUN:-$RUN_ROOT/base_only_glrb_4040905}" \
    --run "vqvae=${VQVAE_RUN:-$RUN_ROOT/vqvae_glrb_4040906}" \
    --run "kmeans=${KMEANS_RUN:-$RUN_ROOT/kmeans_glrb_4040907}" \
    --motifs "$MOTIFS_FILE" \
    --dataset_dir "$DATASET_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --device cuda --batch_size "${BATCH_SIZE:-4}" "$@"
