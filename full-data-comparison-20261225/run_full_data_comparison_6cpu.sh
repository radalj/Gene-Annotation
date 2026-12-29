#!/usr/bin/env bash
#SBATCH --partition=cuda
#SBATCH --account=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --ntasks=1
#SBATCH --time=3-00:00:00
#SBATCH --exclude=cn04,cn05,cn11,gpu01
#SBATCH --signal=B:USR1@600
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
run=$1
stage=$2
source_run=$3
export PYTHONPATH="$source_run/parallel_code/Gene-Annotation:$source_run/parallel_code/hyena-dna"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
if type module >/dev/null 2>&1; then
    module load python/3.12.9 cuda/12.8
fi
worker=
trap 'if [[ -n "$worker" ]]; then kill -USR1 "$worker" 2>/dev/null || true; fi' USR1
"$HOME/vqvae-gpu/bin/python" "$run/full_data_comparison.py" "$run" "$stage" --task "$SLURM_ARRAY_TASK_ID" &
worker=$!
while true; do
    if wait "$worker"; then status=0; else status=$?; fi
    if ! kill -0 "$worker" 2>/dev/null; then break; fi
done
if [[ "$status" == 75 ]]; then
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit 0
fi
exit "$status"
