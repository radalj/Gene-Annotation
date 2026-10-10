#!/usr/bin/env bash
#SBATCH --job-name=clinvar_context
#SBATCH --account=adelab
#SBATCH --partition=genomics
#SBATCH --qos=adelab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=clinvar_context_%j.out
#SBATCH --error=clinvar_context_%j.err

# Submit from any directory: sbatch /path/to/check_clinvar_context.sh
# Optional overrides: DATASET_DIR and CLINVAR_PYTHON.
set -euo pipefail
export PYTHONUNBUFFERED=1
DATASET_DIR="${DATASET_DIR:-$HOME/datasets/datasets_by_task/variant_effect_prediction/glrb/variant_effect_pathogenic_clinvar}"

if [[ ! -f "$DATASET_DIR/dataset_dict.json" ]]; then
    echo "ERROR: saved dataset not found at $DATASET_DIR" >&2
    exit 1
fi

if [[ -z "${CLINVAR_PYTHON:-}" ]]; then
    for candidate in "$HOME/Gene-Annotation/venv/bin/python" "$HOME/.clinvar-inspect-venv/bin/python" python3 python; do
        if "$candidate" -c 'from datasets import load_from_disk' >/dev/null 2>&1; then
            CLINVAR_PYTHON="$candidate"
            break
        fi
    done
fi

# If needed, install the inspection dependency on this compute node in a
# separate environment, leaving the training environment unchanged.
if [[ -z "${CLINVAR_PYTHON:-}" ]]; then
    if type module >/dev/null 2>&1; then
        module load python/3.12 2>/dev/null || module load python/3.11
    fi
    python3 -m venv "$HOME/.clinvar-inspect-venv"
    CLINVAR_PYTHON="$HOME/.clinvar-inspect-venv/bin/python"
    "$CLINVAR_PYTHON" -m pip install datasets
fi

printf 'Dataset: %s\nPython: %s\nNode: %s\n' \
    "$DATASET_DIR" "$CLINVAR_PYTHON" "${SLURMD_NODENAME:-local}"

"$CLINVAR_PYTHON" -u - "$DATASET_DIR" <<'PY'
import sys
from collections import Counter
from datasets import DatasetDict, load_from_disk

dataset = load_from_disk(sys.argv[1])
if not isinstance(dataset, DatasetDict):
    raise ValueError("Expected a saved DatasetDict with train/test splits")
columns = ("ref_forward_sequence", "alt_forward_sequence")
for split_name in ("train", "test"):
    split = dataset[split_name].select_columns(list(columns))
    counts = {column: Counter() for column in columns}
    if len(split) == 0:
        raise ValueError(f"{split_name} split is empty")
    # Read bounded batches instead of collecting all DNA strings in memory.
    for start in range(0, len(split), 512):
        batch = split[start:start + 512]
        for column in columns:
            for offset, sequence in enumerate(batch[column]):
                if not isinstance(sequence, str) or not sequence:
                    raise ValueError(f"Invalid sequence: {split_name}.{column}, row {start + offset}")
                counts[column][len(sequence)] += 1
    print(f"\n{split_name}: {len(split):,} variants")
    for column, lengths in counts.items():
        print(f"  {column}")
        print(f"    Minimum: {min(lengths):,} bp")
        print(f"    Maximum: {max(lengths):,} bp")
        print(f"    Distinct lengths: {len(lengths):,}")
        print(f"    Most common (length, count): {lengths.most_common(5)}")

print("\nLengths are total sequence-window sizes, including the variant.")
print("Inspection completed; dataset files were not modified.")
PY
