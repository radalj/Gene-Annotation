#!/usr/bin/env bash
set -eo pipefail
stage=${1:?Specify stage}
run=${2:?Specify absolute run directory}
method=${3:-}
if ! type module >/dev/null 2>&1; then source /etc/profile; fi
module load python/3.12.9
if [[ "$stage" != map && "$stage" != extract && "$method" != kmeans ]] || [[ "$stage" == hyena* ]]; then
    module load cuda/12.8
fi
set -u
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$run/code"
python=${HYENA_PYTHON:-"$HOME/vqvae-gpu/bin/python"}
cd "$run/code"
case "$stage" in
    map|extract)
        exec "$python" prepare_regulatory_cadd.py "$stage" --run "$run"
        ;;
    fit)
        exec "$python" cohn_codebooks.py train "$method" --benchmark regulatory \
            --run-dir "$run" --max-fit-per-base 1000000 --epochs 5
        ;;
    generate)
        "$python" cohn_codebooks.py generate "$method" --benchmark regulatory --run-dir "$run"
        exec "$python" prepare_regulatory_cadd.py pack --run "$run" --method "$method"
        ;;
    hyena_smoke)
        exec "$python" train_human_regulatory.py smoke "$run" --annotation "$method" --rate 3e-4
        ;;
    hyena_train)
        rates=(1e-4 3e-4 6e-4)
        exec "$python" train_human_regulatory.py train "$run" --annotation "$method" \
            --rate "${rates[${SLURM_ARRAY_TASK_ID:?}]}"
        ;;
    hyena_test)
        exec "$python" train_human_regulatory.py evaluate "$run" --annotation "$method"
        ;;
    *) exit 2 ;;
esac
