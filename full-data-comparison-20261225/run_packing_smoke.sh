#!/usr/bin/env bash
#SBATCH --partition=genomics
#SBATCH --account=adelab
#SBATCH --qos=adelab
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
set -euo pipefail
run=$1
source_run=$2
clinvar=$3
export PYTHONPATH="$source_run/parallel_code/Gene-Annotation:$source_run/parallel_code/hyena-dna"
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
if type module >/dev/null 2>&1; then module load python/3.12.9 cuda/12.8; fi
"$HOME/vqvae-gpu/bin/python" "$run/smoke_full_token_packing.py" "$run" "$clinvar"
