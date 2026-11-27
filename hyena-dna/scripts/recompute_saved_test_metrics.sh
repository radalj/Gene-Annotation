#!/usr/bin/env bash
# Recompute reported classification metrics from saved test predictions only.
# No checkpoint is loaded and no model is trained in this job.
#SBATCH --job-name=complete_test_metrics
#SBATCH --account=cuda
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=complete_test_metrics_%j.out
#SBATCH --error=complete_test_metrics_%j.err
set -eo pipefail
if ! type module >/dev/null 2>&1; then source /etc/profile; fi
set -u
module load cuda/12.8 python/3.12.9
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
project=${GENE_ANNOTATION_DIR:-"$HOME/Gene-Annotation"}
python=${HYENA_PYTHON:-"$HOME/vqvae-gpu/bin/python"}
script="$project/hyena-dna/complete_saved_metrics.py"
[[ -s "$script" ]]

for run in \
  "$project/hyena-dna/rf_tokenized_checkpoints/base_only_glrb_4255049" \
  "$project/hyena-dna/rf_tokenized_checkpoints/kmeans_glrb_4043548" \
  "$project/hyena-dna/rf_tokenized_checkpoints/vqvae_glrb_4043550"; do
  "$python" "$script" clinvar --predictions "$run/test_predictions.npz" --results "$run/evaluation_metrics.json"
done

for run in \
  "$project/hyena-dna/screen_checkpoints/base_only/run_4255376_0" \
  "$project/hyena-dna/screen_checkpoints/kmeans/run_4256767_single" \
  "$project/hyena-dna/screen_checkpoints/vqvae/run_4256768_single"; do
  "$python" "$script" screen --predictions "$run/screen_test_predictions.parquet" --results "$run/screen_results.json"
done

for pair in \
  "$project/cohn-codebooks/run_25col_yRsEvV/hyena/base_only" \
  "$project/cohn-codebooks/run_15col_vmFx9q/hyena/kmeans/3e-4" \
  "$project/cohn-codebooks/run_15col_vmFx9q/hyena/vqvae/6e-4" \
  "$project/ensembl-runs/run_0ijcMS/schedule_sweep/base_1e-4"; do
  "$python" "$script" binary --predictions "$pair/test_predictions.csv" --results "$pair/test_results.json"
done
echo "All saved test-prediction metrics recomputed successfully."
