#!/usr/bin/env bash
# Run inference only with the selected final checkpoints for the three methods.
#SBATCH --job-name=humanreg_full_metrics
#SBATCH --account=cuda
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
# The installed PyTorch uses CUDA 12.8; the K80 nodes have an older driver.
# Keep this inference job on the newer GPU nodes.
#SBATCH --exclude=cn05,cn06
#SBATCH --output=humanreg_full_metrics_%j.out
#SBATCH --error=humanreg_full_metrics_%j.err
set -eo pipefail
if ! type module >/dev/null 2>&1; then source /etc/profile; fi
set -u
module load cuda/12.8 python/3.12.9
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
project=${GENE_ANNOTATION_DIR:-"$HOME/Gene-Annotation"}
python=${HYENA_PYTHON:-"$HOME/vqvae-gpu/bin/python"}
trainer="$project/hyena-dna/train_human_regulatory.py"
run="$project/regulatory-runs/run_SKYqEq"
[[ -s "$trainer" ]]
[[ -s "$project/hyena-dna/cohn_annotation_inputs.py" ]]
export PYTHONPATH="$run/code:$project/hyena-dna:${PYTHONPATH:-}"

# Existing completed arrays: each evaluator reselects the validation winner,
# loads that checkpoint, then saves probabilities and all test metrics.
"$python" "$trainer" evaluate "$run" --annotation base_only
"$python" "$trainer" evaluate "$run/annotations_19col_g41HFX" --annotation kmeans
"$python" "$trainer" evaluate "$run/annotations_19col_g41HFX" --annotation vqvae
