#!/usr/bin/env bash
#SBATCH --job-name=clinvar_all_columns
#SBATCH --account=cuda
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH --exclude=cn04,cn05,cn06,cn11,gpu01

set -euo pipefail
run=${1:?Specify the absolute run directory}
dna_run=${2:?Specify the DNA-only ClinVar run directory}
cadd=${3:?Specify the CADD shards directory}
export PYTHONPATH="$run/code/hyena-dna"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
if type module >/dev/null 2>&1; then
    module load python/3.12.9 cuda/12.8
fi
exec 9>"$run/worker.lock"
flock -n 9
python=${HYENA_PYTHON:-$HOME/vqvae-gpu/bin/python}
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$python" "$run/code/Gene-Annotation/test_clinvar_subset_sweep.py"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$python" "$run/code/Gene-Annotation/test_complete_cadd_sweep.py"
worker=
trap 'if [[ -n "$worker" ]]; then kill -USR1 "$worker" 2>/dev/null || true; fi' USR1
"$python" "$run/code/Gene-Annotation/clinvar_subset_sweep.py" "$run" "$dna_run" "$cadd" &
worker=$!
set +e
while true; do
    wait "$worker"
    status=$?
    if ! kill -0 "$worker" 2>/dev/null; then break; fi
done
set -e
if [[ "$status" == 75 && -n "${SLURM_JOB_ID:-}" ]]; then
    printf 'Checkpoint saved; continuing Slurm job %s in its next allocation.\n' "$SLURM_JOB_ID"
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi
exit "$status"
