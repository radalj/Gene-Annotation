#!/usr/bin/env bash
#SBATCH --job-name=reconstruct_token_genome
#SBATCH --account=adelab
#SBATCH --output=reconstruct_token_genome_%j.out
#SBATCH --error=reconstruct_token_genome_%j.err
#SBATCH --time=24:00:00
#SBATCH --mem=86G
#SBATCH --cpus-per-task=4
#SBATCH --partition=genomics
#SBATCH --qos=adelab
set -euo pipefail
export PYTHONUNBUFFERED=1
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ANNOTATION_DIR="${ANNOTATION_DIR:-$(cd -- "$SCRIPT_DIR/.." && pwd)}"
TOKENS_DIR="${TOKENS_DIR:-$ANNOTATION_DIR/tokens/VQVAE}"
OUTPUT_DIR="${OUTPUT_DIR:-$ANNOTATION_DIR/reconstructed_genome_from_tokens}"
PYTHON="${HYENA_PYTHON:-$HOME/vqvae-gpu/bin/python}"
[[ -x "$PYTHON" ]] || { echo "Set HYENA_PYTHON to a Python with numpy and pyarrow" >&2; exit 1; }
"$PYTHON" "$ANNOTATION_DIR/reconstruct_hg38.py" \
    --tokens_dir "$TOKENS_DIR" --output_dir "$OUTPUT_DIR" "$@"
