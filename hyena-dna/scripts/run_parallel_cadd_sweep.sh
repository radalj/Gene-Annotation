#!/usr/bin/env bash
#SBATCH --account=cuda
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --cpus-per-task=8
#SBATCH --time=15-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH --exclude=cn04,cn05,cn06,cn11,gpu01

set -euo pipefail
run=${1:?Expected run directory}
dataset=${2:?Expected dataset}
stage=${3:?Expected stage}
shards=${4:?Expected shard count}
shift 4
index=${SLURM_ARRAY_TASK_ID:-0}
code=${CADD_SWEEP_CODE:-"$run/parallel_code"}
export PYTHONPATH="$code/hyena-dna" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
if type module >/dev/null 2>&1; then
    module load python/3.12.9 cuda/12.8
fi

# Exclude the old serial worker and a duplicate of this specific array task.
exec 9>"$run/worker.lock"
if [[ "$stage" == prepare || "$stage" == finalize ]]; then
    flock -n -x 9
else
    flock -n -s 9
fi
exec 8>"$run/parallel_${stage}_${index}.lock"
flock -n -x 8
python=${HYENA_PYTHON:-$HOME/vqvae-gpu/bin/python}
if [[ "$dataset" == clinvar ]]; then
    entry="$code/Gene-Annotation/clinvar_subset_sweep.py"
    inputs=("$run" "$@")
else
    entry="$code/Gene-Annotation/sequence_cadd_sweep.py"
    inputs=("$dataset" "$run" "$@")
fi
worker=
trap 'if [[ -n "$worker" ]]; then kill -USR1 "$worker" 2>/dev/null || true; fi' USR1
"$python" "$entry" "${inputs[@]}" --stage "$stage" --shards "$shards" --shard-index "$index" &
worker=$!
set +e
while true; do
    wait "$worker"
    status=$?
    if ! kill -0 "$worker" 2>/dev/null; then break; fi
done
set -e
if [[ "$status" == 75 ]]; then
    job=${SLURM_JOB_ID:?Expected Slurm job ID}
    if [[ -n "${SLURM_ARRAY_JOB_ID:-}" ]]; then
        job="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    fi
    printf 'Checkpoint boundary reached. Requeueing %s.\n' "$job"
    scontrol requeue "$job"
    exit 0
fi
exit "$status"
