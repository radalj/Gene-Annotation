#!/usr/bin/env python3
"""
prepare_data.py

Builds a train/test split of DNA sequence windows + binary labels from the
ClinVar-style variant TSV, using per-chromosome reference FASTA files to pull
real flanking sequence around each variant position.

This version saves mismatched variants for manual inspection.
"""
import argparse
import csv
import os
import random
import sys
from collections import Counter


def load_fasta(path):
    """Load a single-sequence FASTA file into one uppercase string (0-indexed)."""
    seq_chunks = []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                continue
            seq_chunks.append(line.strip())
    return "".join(seq_chunks).upper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default="../Gene-Annotation/test_data/clinAD_0p1_301225.tsv")
    ap.add_argument("--genome_dir", default="../Gene-Annotation/reconstructed_genome")
    ap.add_argument("--window", type=int, default=500, help="total window size (bp) centered on the variant")
    ap.add_argument("--out_dir", default="./data/clinvar")
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_mismatches", action="store_true", default=True, 
                    help="Save mismatched variants to a file for inspection")
    args = ap.parse_args()

    random.seed(args.seed)
    half = args.window // 2

    # discover which chromosomes we actually have reference sequence for
    available_chroms = {}
    for fname in os.listdir(args.genome_dir):
        if fname.endswith(".fa") or fname.endswith(".fasta"):
            chrom_name = os.path.splitext(fname)[0]  # e.g. "chr1"
            available_chroms[chrom_name] = os.path.join(args.genome_dir, fname)

    print(f"Found reference FASTA for: {sorted(available_chroms.keys())}")

    genome_cache = {}

    def get_chrom_seq(chrom):
        if chrom not in genome_cache:
            print(f"Loading {chrom} ...")
            genome_cache[chrom] = load_fasta(available_chroms[chrom])
        return genome_cache[chrom]

    rows = []          # each element: (window_seq, label, chrom, pos)
    mismatches = []    # store mismatched variants for inspection
    n_total = 0
    n_skipped_chrom = 0
    n_skipped_mismatch = 0
    n_skipped_bounds = 0
    n_skipped_toomanyN = 0

    previously_context = ""

    with open(args.tsv) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            n_total += 1
            chrom = row["Chromosome"]
            if chrom not in available_chroms:
                n_skipped_chrom += 1
                continue

            pos = int(float(row["Position"]))  # 1-based position
            ref = row["REF"].strip().upper()
            previously_context = previously_context[-10:] + ref  # keep last 10 bases of context
            label = row["BinarySignificance"].strip()

            seq = get_chrom_seq(chrom)
            idx0 = pos - 1  # convert to 0-based index

            start = idx0 - half
            end = idx0 + (args.window - half)
            if start < 0 or end > len(seq):
                n_skipped_bounds += 1
                continue

            # sanity check: reference base(s) at this position should match REF
            observed = seq[idx0:idx0 + len(ref)]
            if observed != ref:
                n_skipped_mismatch += 1
                # Save mismatch details for inspection
                mismatches.append({
                    'chrom': chrom,
                    'position': pos,
                    'ref_expected': ref,
                    'ref_observed': observed,
                    'label': label,
                    #compare previous context for debugging
                    'previous_context_ref': previously_context,
                    'previous_context_obs': seq[max(0, idx0-len(previously_context)):idx0] + observed,
                })
                continue

            window_seq = seq[start:end]
            if len(window_seq) != args.window:
                n_skipped_bounds += 1
                continue

            # Check for N bases if needed
            n_count = window_seq.count('N')
            if n_count > args.window * 0.1:  # Example: skip if >10% N
                n_skipped_toomanyN += 1
                continue

            # Store the usable row with chrom and pos
            rows.append((window_seq, label, chrom, pos))

    print(f"Total rows in TSV: {n_total}")
    print(f"Skipped (chromosome not available): {n_skipped_chrom}")
    print(f"Skipped (REF mismatch vs reference genome): {n_skipped_mismatch}")
    print(f"Skipped (window out of chromosome bounds): {n_skipped_bounds}")
    print(f"Skipped (too many N bases): {n_skipped_toomanyN}")
    print(f"Usable rows: {len(rows)}")

    # Save mismatches for inspection
    if args.save_mismatches and mismatches:
        mismatch_file = os.path.join(args.out_dir, "mismatched_variants.csv")
        os.makedirs(args.out_dir, exist_ok=True)
        with open(mismatch_file, 'w', newline='') as f:
            fieldnames = ['chrom', 'position', 'ref_expected', 'ref_observed', 
                         'label', 'previous_context_ref', 'previous_context_obs', 'full_ref_10bp']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(mismatches)
        print(f"Saved {len(mismatches)} mismatched variants to {mismatch_file}")
        
        # Also save a summary of mismatch types
        mismatch_summary = Counter()
        for m in mismatches:
            # For multi-base refs, show the full comparison
            if len(m['ref_expected']) != len(m['ref_observed']):
                key = f"{m['ref_expected']}->{m['ref_observed']} (len diff)"
            else:
                # Show which positions differ
                diffs = []
                for i, (exp, obs) in enumerate(zip(m['ref_expected'], m['ref_observed'])):
                    if exp != obs:
                        diffs.append(f"{i}:{exp}->{obs}")
                key = f"{m['ref_expected']}->{m['ref_observed']} ({', '.join(diffs)})"
            mismatch_summary[key] += 1
        
        summary_file = os.path.join(args.out_dir, "mismatch_summary.txt")
        with open(summary_file, 'w') as f:
            f.write("Mismatch Type Summary\n")
            f.write("=" * 50 + "\n")
            for mismatch_type, count in mismatch_summary.most_common():
                f.write(f"{count:>8}: {mismatch_type}\n")
        print(f"Saved mismatch summary to {summary_file}")

    if len(rows) == 0:
        print("No usable rows -- check your --tsv / --genome_dir paths and column names.", file=sys.stderr)
        sys.exit(1)

    # Label distribution from the stored rows
    print("Label distribution:", Counter(l for _, l, _, _ in rows))

    random.shuffle(rows)
    n_test = int(len(rows) * args.test_frac)
    test_rows = rows[:n_test]
    train_rows = rows[n_test:]

    os.makedirs(args.out_dir, exist_ok=True)
    for name, split_rows in [("train", train_rows), ("test", test_rows)]:
        out_path = os.path.join(args.out_dir, f"{name}.csv")
        with open(out_path, "w", newline="") as f:
            w = csv.writer(f)
            # New header: sequence, label, chromosome, position
            w.writerow(["sequence", "label", "chromosome", "position"])
            for seq, lbl, chrom, pos in split_rows:
                w.writerow([seq, lbl, chrom, pos])
        print(f"Wrote {len(split_rows)} rows to {out_path}  (labels: {Counter(l for _, l, _, _ in split_rows)})")


if __name__ == "__main__":
    main()