#!/usr/bin/env bash
# Run from the local checkout with SSH access to Tosun.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
bundle=$(mktemp)
trap 'rm -f -- "$bundle"' EXIT
tar -cf "$bundle" -C "$root" -- \
    Gene-Annotation/{clinvar_subset_data,clinvar_subset_sweep,test_complete_cadd_sweep,test_clinvar_subset_sweep,cohn_ablation,cohn_codebooks,prepare_cohn_cadd,config,feature_profiles,predict_vqvae}.py \
    hyena-dna/{train_tokenized_hyena_rf,standalone_hyenadna,binary_metrics,kmeans_context_data,genome_token_data,genome_pretraining}.py \
    hyena-dna/scripts/run_clinvar_subset_sweep.sh

ssh -F "$HOME/.ssh/config" -o BatchMode=yes -o ConnectTimeout=12 "$@" \
    rad.jar83@tosun.sabanciuniv.edu '
set -euo pipefail
project="$HOME/Gene-Annotation"
dna_run="$project/hyena-dna/rf_tokenized_checkpoints/base_only_glrb_4255049"
cadd="$HOME/datasets/cadd"
test -s "$dna_run/pretrain_best.pt" && test -s "$dna_run/data/manifest.json" && test -d "$cadd"
mkdir -p "$project/clinvar-runs"
run=$(mktemp -d "$project/clinvar-runs/complete_columns_$(TZ=Asia/Tehran date +%Y%m%d)_XXXXXX")
printf "RUN_DIR=%s\n" "$run"
mkdir -p "$run/code" "$run/logs"
tar -xf - -C "$run/code"
cd "$run/code"
sha256sum Gene-Annotation/*.py hyena-dna/*.py hyena-dna/scripts/*.sh > "$run/code_sha256sums.txt"
job=$(timeout 90s sbatch --parsable --output="$run/logs/%x-%j.out" --error="$run/logs/%x-%j.err" \
    "$run/code/hyena-dna/scripts/run_clinvar_subset_sweep.sh" "$run" "$dna_run" "$cadd")
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]]
printf "stage\tjob_id\nsubset_sweep\t%s\n" "$job" > "$run/jobs.tsv"
printf "JOB_ID=%s\n" "$job"
' < "$bundle"
