#!/usr/bin/env bash
#SBATCH --account=cuda
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=4-00:00:00

set -eo pipefail
mode=${1:?Expected smoke, train, or evaluate}
run=${2:?Expected the absolute run directory}
if ! type module >/dev/null 2>&1; then
    source /etc/profile
fi
module load cuda/12.8 python/3.12.9
set -u
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
python=${HYENA_PYTHON:-"$HOME/vqvae-gpu/bin/python"}
args=()
if [[ "$mode" == train ]]; then
    rates=(1e-4 3e-4 6e-4)
    args=(--rate "${rates[${SLURM_ARRAY_TASK_ID:?Run this stage as a job array}]}")
fi
exec "$python" "$run/code/train_human_regulatory.py" "$mode" "$run" "${args[@]}"
