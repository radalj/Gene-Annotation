#!/usr/bin/env bash
# Submit score-only jobs for completed runs and inference jobs for HumanReg.
set -euo pipefail
project=${GENE_ANNOTATION_DIR:-"$HOME/Gene-Annotation"}
manifest="$project/hyena-dna/scripts/missing_metrics_jobs.tsv"
[[ -s "$project/hyena-dna/scripts/recompute_saved_test_metrics.sh" ]]
[[ -s "$project/hyena-dna/scripts/evaluate_human_regulatory_saved_models.sh" ]]
[[ -s "$project/hyena-dna/paper_reproduction/evaluate_candidate.py" ]]
[[ -s "$project/hyena-dna/paper_reproduction/evaluate_sweep_candidate.sh" ]]
[[ -s "$project/hyena-dna/paper_reproduction/evaluate_sweep_candidate_cpu.sh" ]]
[[ -s "$project/hyena-dna/cohn_annotation_inputs.py" ]]
if [[ -s "$manifest" ]]; then
  echo "Metric jobs already recorded in $manifest; inspect their status before submitting again." >&2
  exit 1
fi

metrics=$(sbatch --parsable "$project/hyena-dna/scripts/recompute_saved_test_metrics.sh")
metrics=${metrics%%;*}
[[ "$metrics" =~ ^[0-9]+$ ]]

# The evaluator reuses the completed baseline and annotation checkpoints.
# Pass HUMANREG_TRAIN_JOB_IDS as a colon-separated Slurm dependency list only
# when submitting before those training arrays finish.
training_dependencies=${HUMANREG_TRAIN_JOB_IDS:-}
dependency_args=()
if [[ -n "$training_dependencies" ]]; then
  [[ "$training_dependencies" =~ ^[0-9]+(:[0-9]+)*$ ]]
  dependency_args+=(--dependency="afterok:$training_dependencies" --kill-on-invalid-dep=yes)
else
  base="$project/regulatory-runs/run_SKYqEq"
  for method in base_only kmeans vqvae; do
    if [[ "$method" == base_only ]]; then root="$base"; else root="$base/annotations_19col_g41HFX/hyena/$method"; fi
    for rate in 1e-4 3e-4 6e-4; do
      [[ $(wc -l < "$root/$rate/history.jsonl") -eq 100 && -s "$root/$rate/best.pt" ]]
    done
  done
fi
regulatory=$(sbatch --parsable "${dependency_args[@]}" \
  "$project/hyena-dna/scripts/evaluate_human_regulatory_saved_models.sh")
regulatory=${regulatory%%;*}
[[ "$regulatory" =~ ^[0-9]+$ ]]

# Run one GPU evaluation per full-sweep checkpoint only after its training
# array finishes successfully. The upstream monitor selects checkpoints on
# the official test split, so those metrics are recorded as test-monitored.
paper_run="$project/paper-reproduction/run_20261122_upstream"
install -D "$project/hyena-dna/paper_reproduction/evaluate_candidate.py" \
  "$paper_run/code/evaluate_candidate.py"
paper_cohn=$(sbatch --parsable --array=0-11%1 --kill-on-invalid-dep=yes \
  --dependency='afterok:4295575' \
  --output="$paper_run/logs/paper_metrics_cohn_cpu_%A_%a.out" \
  --error="$paper_run/logs/paper_metrics_cohn_cpu_%A_%a.err" \
  "$project/hyena-dna/paper_reproduction/evaluate_sweep_candidate_cpu.sh" "$paper_run" cohn)
paper_cohn=${paper_cohn%%;*}
[[ "$paper_cohn" =~ ^[0-9]+$ ]]
paper_ensembl=$(sbatch --parsable --array=0-11%1 --kill-on-invalid-dep=yes \
  --dependency='afterok:4295578' \
  --output="$paper_run/logs/paper_metrics_ensembl_cpu_%A_%a.out" \
  --error="$paper_run/logs/paper_metrics_ensembl_cpu_%A_%a.err" \
  "$project/hyena-dna/paper_reproduction/evaluate_sweep_candidate_cpu.sh" "$paper_run" ensembl)
paper_ensembl=${paper_ensembl%%;*}
[[ "$paper_ensembl" =~ ^[0-9]+$ ]]

printf 'stage\tjob_id\tdependency\nscore_saved_predictions\t%s\tnone\nhuman_regulatory_inference\t%s\t%s\ncohn_paper_sweep_metrics\t%s\tafterok:4295575\nensembl_paper_sweep_metrics\t%s\tafterok:4295578\n' \
  "$metrics" "$regulatory" "${training_dependencies:+afterok:$training_dependencies}" "$paper_cohn" "$paper_ensembl" > "$manifest"
printf 'Saved-prediction metrics job: %s\nHuman Regulatory inference job: %s\nCohn sweep metric array: %s (afterok:4295575)\nEnsembl sweep metric array: %s (afterok:4295578)\n' \
  "$metrics" "$regulatory" "$paper_cohn" "$paper_ensembl"
squeue -j "$metrics,$regulatory,$paper_cohn,$paper_ensembl"
