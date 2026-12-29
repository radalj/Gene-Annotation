#!/usr/bin/env bash
#SBATCH --partition=genomics
#SBATCH --account=adelab
#SBATCH --qos=adelab
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
run=$1
source_run=$2
stage=$3
export PYTHONPATH="$source_run/parallel_code/Gene-Annotation:$source_run/parallel_code/hyena-dna"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
if type module >/dev/null 2>&1; then module load python/3.12.9 cuda/12.8; fi
args=()
if [[ "$stage" == shard ]]; then args=(--index "${SLURM_ARRAY_TASK_ID:?}"); fi
worker=
trap 'if [[ -n "$worker" ]]; then kill -USR1 "$worker" 2>/dev/null || true; fi' USR1
"$HOME/vqvae-gpu/bin/python" "$run/full_vqvae_cpu.py" "$run" "$stage" "${args[@]}" &
worker=$!
while true; do
    if wait "$worker"; then status=0; else status=$?; fi
    if ! kill -0 "$worker" 2>/dev/null; then break; fi
done
if [[ "$status" == 75 ]]; then
    id="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
    if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then id="${id}_${SLURM_ARRAY_TASK_ID}"; fi
    scontrol requeue "$id"
    exit 0
fi
exit "$status"
