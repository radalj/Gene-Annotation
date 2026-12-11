#!/usr/bin/env bash
# Run from the local checkout with SSH access to Tosun.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
bundle=$(mktemp)
trap 'rm -f -- "$bundle"' EXIT
tar -cf "$bundle" -C "$root" -- \
    Gene-Annotation/cohn_ablation.py Gene-Annotation/cohn_codebooks.py \
    Gene-Annotation/prepare_cohn_cadd.py Gene-Annotation/config.py \
    Gene-Annotation/feature_profiles.py Gene-Annotation/predict_vqvae.py \
    hyena-dna/train_cohn_hyena.py hyena-dna/cohn_annotation_inputs.py \
    hyena-dna/genome_pretraining.py hyena-dna/standalone_hyenadna.py \
    hyena-dna/scripts/run_cohn_hyena.sh hyena-dna/scripts/run_cohn_subset_sweep.sh

ssh -F "$HOME/.ssh/config" -o BatchMode=yes -o ConnectTimeout=12 "$@" \
    rad.jar83@tosun.sabanciuniv.edu '
set -euo pipefail
base="$HOME/Gene-Annotation/cohn-codebooks"
source_run="$base/run_15col_vmFx9q"
test -s "$source_run/data/manifest.json"
run=$(mktemp -d "$base/subset_sweep_$(TZ=Asia/Tehran date +%Y%m%d)_XXXXXX")
printf "RUN_DIR=%s\n" "$run"
mkdir -p "$run/code" "$run/logs"
tar -xf - -C "$run/code"
cd "$run/code"
sha256sum Gene-Annotation/*.py hyena-dna/*.py hyena-dna/scripts/*.sh > "$run/code_sha256sums.txt"
job=$(timeout 90s sbatch --parsable --output="$run/logs/%x-%j.out" --error="$run/logs/%x-%j.err" \
    "$run/code/hyena-dna/scripts/run_cohn_subset_sweep.sh" "$run" "$source_run")
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]]
printf "stage\tjob_id\nsubset_sweep\t%s\n" "$job" > "$run/jobs.tsv"
printf "JOB_ID=%s\n" "$job"
' < "$bundle"
