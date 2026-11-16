#!/usr/bin/env bash
#SBATCH --account=cuda
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00

set -euo pipefail
codebook_run=$1
export HYENA_DIR="$2"
method=$3
output="$codebook_run/hyena/$method"
for encoder in kmeans vqvae; do
    test -s "$codebook_run/tokens/$encoder/cohn.parquet"
    test -s "$codebook_run/tokens/$encoder/manifest.json"
done
bash "$HYENA_DIR/scripts/run_cohn_hyena.sh" train \
    --annotation "$method" --codebook-run "$codebook_run" --run-dir "$output"
bash "$HYENA_DIR/scripts/run_cohn_hyena.sh" evaluate --run-dir "$output"
