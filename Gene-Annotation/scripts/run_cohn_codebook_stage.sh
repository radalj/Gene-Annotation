#!/usr/bin/env bash
set -euo pipefail
stage=$1
run_dir=$2
method=${3:-}
code_dir="$run_dir/code/Gene-Annotation"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
if type module >/dev/null 2>&1; then
    module load python/3.12.9
    if [[ "$method" == vqvae ]]; then module load cuda/12.8; fi
fi
python="${HYENA_PYTHON:-$HOME/vqvae-gpu/bin/python}"
if [[ "$stage" == extract ]]; then
    exec "$python" "$code_dir/prepare_cohn_cadd.py" extract \
        --benchmark-dir "$HOME/datasets/hyenadna-cohn" \
        --reference "$HOME/datasets/reference/hg38.fa" \
        --cadd-dir "$HOME/datasets/cadd" --output "$run_dir/data"
fi
exec "$python" "$code_dir/cohn_codebooks.py" "$stage" "$method" --run-dir "$run_dir"
