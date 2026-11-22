#!/usr/bin/env bash
set -euo pipefail
stage=${1:?Specify map, extract, train, or generate}
run=${2:?Specify the absolute run directory}
method=${3:-}
root=${ENHANCER_REPO:-$HOME/Gene-Annotation}
data=${ENSEMBL_DATA_DIR:-$HOME/datasets/hyenadna-ensembl}
ref=${ENSEMBL_REFERENCE:-$HOME/datasets/reference/hg38.fa}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONPATH="$root/hyena-dna"
if type module >/dev/null 2>&1; then
    module load python/3.12.9
    if [[ "$method" == vqvae ]]; then module load cuda/12.8; fi
fi
python=${HYENA_PYTHON:-$HOME/vqvae-gpu/bin/python}
case "$stage" in
    map|extract)
        exec "$python" "$root/Gene-Annotation/prepare_cohn_cadd.py" "$stage" \
            --benchmark ensembl --benchmark-dir "$data" --coordinates "$data/coordinates" \
            --reference "$ref" --cadd-dir "${CADD_DATA_DIR:-$HOME/datasets/cadd}" --output "$run/data"
        ;;
    train|generate)
        exec "$python" "$root/Gene-Annotation/cohn_codebooks.py" "$stage" "$method" \
            --benchmark ensembl --run-dir "$run"
        ;;
    *)
        echo "Unknown stage: $stage" >&2
        exit 2
        ;;
esac
