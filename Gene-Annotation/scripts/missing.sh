#!/bin/bash
#SBATCH --job-name=compare_rows
#SBATCH --account=adelab
#SBATCH --output=compare_rows_%j.out
#SBATCH --error=compare_rows_%j.err
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=1
#SBATCH --partition=genomics
#SBATCH --qos=adelab

cd $SLURM_SUBMIT_DIR
echo "Starting row count comparison at $(date)"
export PYTHONUNBUFFERED=1

module load python/3.12 2>/dev/null || module load python/3.11 2>/dev/null || module load python/3.10 2>/dev/null

PCA_DIR="${1:-$HOME/Gene-Annotation/full_data_pca}"
TOKENS_DIR="${2:-$HOME/Gene-Annotation/Gene-Annotation/tokens_new}"
THRESHOLD="${3:-0.05}"

echo "PCA dir:     $PCA_DIR"
echo "Tokens dir:  $TOKENS_DIR"
echo "Threshold:   $THRESHOLD"
echo

python3 - "$PCA_DIR" "$TOKENS_DIR" "$THRESHOLD" << 'PYEOF'
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

PCA_RE = re.compile(r"^chr([0-9XY]+)__chunk(\d+)_pca\.parquet$")
TOK_RE = re.compile(r"^chr([0-9XY]+)_chunk(\d+)\.parquet$")


def index_dir(dir_path: Path, pattern: re.Pattern):
    """Return dict: key -> (filename, num_rows)"""
    index = {}
    files = sorted(dir_path.glob("*.parquet"))
    if not files:
        print(f"WARNING: no .parquet files found in {dir_path}", file=sys.stderr)
    for f in files:
        m = pattern.match(f.name)
        if not m:
            continue
        chr_, chunk = m.group(1), m.group(2)
        key = f"chr{chr_}_chunk{int(chunk)}"
        try:
            num_rows = pq.ParquetFile(f).metadata.num_rows
        except Exception as e:
            print(f"ERROR reading {f}: {e}", file=sys.stderr)
            num_rows = None
        index[key] = (f.name, num_rows)
    return index


def sort_key(k):
    m = re.match(r"chr([0-9XY]+)_chunk(\d+)", k)
    chr_, chunk = m.group(1), int(m.group(2))
    chr_sort = int(chr_) if chr_.isdigit() else {"X": 100, "Y": 101}.get(chr_, 999)
    return (chr_sort, chunk)


def main():
    pca_dir = Path(sys.argv[1])
    tok_dir = Path(sys.argv[2])
    threshold = float(sys.argv[3])

    pca_idx = index_dir(pca_dir, PCA_RE)
    tok_idx = index_dir(tok_dir, TOK_RE)

    print(f"PCA files indexed:    {len(pca_idx)}")
    print(f"Token files indexed:  {len(tok_idx)}")
    print()

    all_keys = sorted(set(pca_idx) | set(tok_idx), key=sort_key)

    print("=== Per-pair row count comparison ===")
    header = f"{'KEY':<14}{'PCA_FILE':<32}{'PCA_ROWS':>14}{'TOKEN_FILE':<26}{'TOK_ROWS':>14}{'RATIO':>10}"
    print(header)

    mismatches = []
    pca_only = []
    tok_only = []
    both = []

    for key in all_keys:
        pca_name, pca_rows = pca_idx.get(key, (None, None))
        tok_name, tok_rows = tok_idx.get(key, (None, None))

        if pca_name is None:
            print(f"{key:<14}{'MISSING':<32}{'-':>14}{tok_name:<26}{tok_rows!s:>14}{'N/A':>10}")
            tok_only.append(key)
            continue
        if tok_name is None:
            print(f"{key:<14}{pca_name:<32}{pca_rows!s:>14}{'MISSING':<26}{'-':>14}{'N/A':>10}")
            pca_only.append(key)
            continue

        both.append(key)
        if pca_rows is None or tok_rows is None:
            ratio_str = "ERR"
        else:
            ratio = tok_rows / pca_rows if pca_rows else float("inf")
            ratio_str = f"{ratio:.3f}"
            if pca_rows != tok_rows:
                diff_frac = abs(ratio - 1)
                if diff_frac > threshold:
                    mismatches.append((key, pca_name, pca_rows, tok_name, tok_rows, ratio))
        print(f"{key:<14}{pca_name:<32}{pca_rows!s:>14}{tok_name:<26}{tok_rows!s:>14}{ratio_str:>10}")

    print()
    print(f"=== Pairs with row-count mismatch beyond {threshold:.0%} ===")
    if not mismatches:
        print("(none)")
    else:
        for key, pn, pr, tn, tr, ratio in mismatches:
            print(f"{key}: {pn} ({pr} rows) vs {tn} ({tr} rows)  ratio={ratio:.3f}")

    print()
    print("=== Exact row-count mismatches (any difference, even 1 row) ===")
    exact_mismatch_count = 0
    for key in both:
        _, pr = pca_idx[key]
        _, tr = tok_idx[key]
        if pr is not None and tr is not None and pr != tr:
            exact_mismatch_count += 1
    print(f"{exact_mismatch_count} of {len(both)} matched pairs have non-identical row counts")

    print()
    print("=== Summary ===")
    print(f"Total unique keys (union): {len(all_keys)}")
    print(f"Present in PCA only:       {len(pca_only)}  -> {pca_only}")
    print(f"Present in tokens only:    {len(tok_only)}  -> {tok_only}")
    print(f"Present in both:           {len(both)}")


main()
PYEOF

echo "Completed at $(date)"
