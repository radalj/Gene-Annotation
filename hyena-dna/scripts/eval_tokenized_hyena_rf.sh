#!/usr/bin/env bash
# Evaluation metrics are calculated and saved at the end of training. This
# helper prints that saved report without retraining or touching checkpoints.
# Submit with: CHECKPOINT_DIR=/path/to/run sbatch eval_tokenized_hyena_rf.sh
#SBATCH --job-name=show_hyena_token_metrics
#SBATCH --account=cuda
#SBATCH --output=hyena_token_metrics_%j.out
#SBATCH --error=hyena_token_metrics_%j.err
#SBATCH --time=00:10:00
#SBATCH --mem=2G
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1

set -euo pipefail
: "${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to a tokenized training run directory}"
METRICS_FILE="$CHECKPOINT_DIR/evaluation_metrics.json"
[[ -f "$METRICS_FILE" ]] || { echo "Metrics report not found: $METRICS_FILE" >&2; exit 1; }
python3 -m json.tool "$METRICS_FILE"
