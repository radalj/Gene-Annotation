#!/usr/bin/env bash
#SBATCH --job-name=hyena_cohn
#SBATCH --account=cuda
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=hyena_cohn_%j.out
#SBATCH --error=hyena_cohn_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
cd "${HYENA_DIR:-$HOME/Gene-Annotation/hyena-dna}"
if type module >/dev/null 2>&1; then
    module load cuda/12.8
    module load python/3.12.9
fi
python="${HYENA_PYTHON:-$HOME/vqvae-gpu/bin/python}"
mode="${1:?Usage: sbatch scripts/run_cohn_hyena.sh train|evaluate --run-dir PATH}"
shift
exec "$python" -u train_cohn_hyena.py "$mode" \
    --data-dir "${COHN_DATA_DIR:-$HOME/datasets/hyenadna-cohn}" "$@"
