#!/bin/bash
#SBATCH --job-name=validate_tokens
#SBATCH --account=adelab
#SBATCH --output=tokens_validate%j.out
#SBATCH --error=tokens_validate%j.err
#SBATCH --time=05:00:00
#SBATCH --mem=255G
#SBATCH --cpus-per-task=32
#SBATCH --partition=genomics
#SBATCH --qos=adelab


set -euo pipefail

echo "Starting Token Validation at $(date)"
export PYTHONUNBUFFERED=1

module load python/3.12 2>/dev/null || module load python/3.11 2>/dev/null || module load python/3.10 2>/dev/null

# Validate nucleotide/cluster pairs produced by the current VQ-VAE token run.
PROJECT_DIR="${GENE_ANNOTATION_DIR:-$HOME/Gene-Annotation/Gene-Annotation}"
source "$PROJECT_DIR/scripts/feature_profile.sh"
TOKEN_DIR="$VQVAE_TOKEN_PATH"
python -u "$PROJECT_DIR/validate_tokens.py" "$TOKEN_DIR" --feature-profile "$FEATURE_PROFILE"

echo "Token validation completed at $(date)"
