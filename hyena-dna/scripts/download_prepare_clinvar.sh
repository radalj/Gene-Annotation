#!/usr/bin/env bash
#SBATCH --job-name=clinvar_grch38
#SBATCH --account=adelab
#SBATCH --partition=genomics
#SBATCH --qos=adelab
#SBATCH --time=48:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=4
#SBATCH --output=clinvar_grch38_%j.out
#SBATCH --error=clinvar_grch38_%j.err

# Download a pinned NCBI ClinVar GRCh38 VCF, verify it, then build disjoint
# train/val/test SNV windows for train_tokenized_hyena_rf.py. Also retain the
# comprehensive ClinVar VCV XML release, which includes records outside VCF.
# Submit from any directory with: sbatch /path/to/download_prepare_clinvar.sh
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
if type module >/dev/null 2>&1; then
    module load python/3.12.9
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${HYENA_DIR:-}" ]]; then
    SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
    for candidate in "$SUBMIT_DIR" "$SUBMIT_DIR/hyena-dna" "$SUBMIT_DIR/.." "$SCRIPT_DIR/.."; do
        if [[ -f "$candidate/prepare_full_clinvar.py" ]]; then
            HYENA_DIR="$(cd -- "$candidate" && pwd)"
            break
        fi
    done
fi
: "${HYENA_DIR:?Set HYENA_DIR to the directory containing prepare_full_clinvar.py}"
GENOME_PATH="${GENOME_PATH:-$HOME/datasets/reference/hg38.fa}"
CLINVAR_RELEASE="${CLINVAR_RELEASE:-20261004}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$HOME/datasets/clinvar_grch38_${CLINVAR_RELEASE}}"
DATASET_DIR="${DATASET_DIR:-$OUTPUT_ROOT/hyena_snv_window_2048}"
HYENA_PYTHON="${HYENA_PYTHON:-$HOME/vqvae-gpu/bin/python}"

[[ "$CLINVAR_RELEASE" =~ ^[0-9]{8}$ ]] || { echo 'CLINVAR_RELEASE must be YYYYMMDD' >&2; exit 1; }
[[ -f "$GENOME_PATH" ]] || { echo "Missing reference FASTA: $GENOME_PATH" >&2; exit 1; }
[[ -f "$HYENA_DIR/prepare_full_clinvar.py" ]] || { echo "Missing prepare_full_clinvar.py in $HYENA_DIR" >&2; exit 1; }
[[ -x "$HYENA_PYTHON" ]] || { echo "Missing Python: $HYENA_PYTHON" >&2; exit 1; }
"$HYENA_PYTHON" -c 'import datasets, pyarrow' || { echo 'Python needs datasets and pyarrow' >&2; exit 1; }
command -v curl >/dev/null || { echo 'curl is required' >&2; exit 1; }

mkdir -p "$OUTPUT_ROOT"
BASE_URL="https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38"
VCF_NAME="clinvar_${CLINVAR_RELEASE}.vcf.gz"
VCF="$OUTPUT_ROOT/$VCF_NAME"
for suffix in '.md5' '.tbi'; do
    name="${VCF_NAME}${suffix}"
    if [[ ! -f "$OUTPUT_ROOT/$name" ]]; then
        curl --fail --location --retry 5 --retry-delay 10 \
            --output "$OUTPUT_ROOT/$name" "$BASE_URL/$name"
    fi
done
if [[ ! -f "$VCF" ]]; then
    curl --fail --location --retry 5 --retry-delay 10 --continue-at - \
        --output "$VCF.partial" "$BASE_URL/$VCF_NAME"
    mv "$VCF.partial" "$VCF"
fi

"$HYENA_PYTHON" - "$VCF" "$VCF.md5" <<'PY'
import hashlib
import re
import sys
from pathlib import Path
vcf, checksum = map(Path, sys.argv[1:])
match = re.search(r'\b[0-9a-fA-F]{32}\b', checksum.read_text())
if not match:
    raise SystemExit(f'Cannot parse NCBI MD5 file: {checksum}')
with vcf.open('rb') as handle:
    actual = hashlib.file_digest(handle, 'md5').hexdigest()
if actual.lower() != match.group().lower():
    raise SystemExit(f'ClinVar VCF checksum mismatch: expected {match.group()}, got {actual}')
print(f'NCBI MD5 verified: {actual}', flush=True)
PY

# NCBI describes VCV XML as the comprehensive ClinVar release. Its "latest"
# file is not pinned to the VCF date; save a retrieval timestamp and SHA-256.
if [[ "${DOWNLOAD_FULL_XML:-1}" == 1 ]]; then
    XML_NAME="ClinVarVCVRelease_00-latest.xml.gz"
    XML="$OUTPUT_ROOT/$XML_NAME"
    if [[ ! -f "$XML" ]]; then
        curl --fail --location --retry 5 --retry-delay 10 --continue-at - \
            --output "$XML.partial" \
            "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/xml/$XML_NAME"
        mv "$XML.partial" "$XML"
    fi
    gzip -t "$XML"
    sha256sum "$XML" > "$XML.sha256"
    date -u '+%Y-%m-%dT%H:%M:%SZ' > "$XML.retrieved_utc.txt"
fi

if [[ -e "$DATASET_DIR" ]]; then
    echo "Prepared dataset already exists: $DATASET_DIR" >&2
    echo 'Set DATASET_DIR to a new output directory to prepare again.' >&2
    exit 1
fi
"$HYENA_PYTHON" -u "$HYENA_DIR/prepare_full_clinvar.py" \
    --vcf "$VCF" \
    --fasta "$GENOME_PATH" \
    --output "$DATASET_DIR" \
    --window 2048 \
    --block-size 1048576 \
    --val-frac 0.1 \
    --test-frac 0.1 \
    --min-review-stars "${MIN_REVIEW_STARS:-1}" \
    --seed "${SEED:-42}"
printf 'Ready for training: DATASET_DIR=%s GENOME_PATH=%s\n' "$DATASET_DIR" "$GENOME_PATH"
