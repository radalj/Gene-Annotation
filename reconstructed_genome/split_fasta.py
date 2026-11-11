#!/usr/bin/env python3
import os
import re
import sys
from collections import defaultdict

def split_fasta(combined_file, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # Store sequences as list of fragments per chromosome
    chrom_fragments = defaultdict(list)

    current_chrom = None
    current_fragment = []

    print(f"Reading {combined_file}...")

    with open(combined_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith('>'):
                # Save previous fragment if we have one
                if current_chrom is not None and current_fragment:
                    chrom_fragments[current_chrom].append(''.join(current_fragment))
                    print(f"  Added fragment to {current_chrom}: {len(''.join(current_fragment)):,} bp")
                    current_fragment = []

                # Parse new chromosome name
                header = line[1:]
                current_chrom = extract_chromosome(header)
                if current_chrom:
                    print(f"  Processing {current_chrom}...")
                else:
                    print(f"  Skipping: {header[:50]}...")

            else:
                # Accumulate sequence
                if current_chrom is not None:
                    current_fragment.append(line)

        # Save the last fragment
        if current_chrom is not None and current_fragment:
            chrom_fragments[current_chrom].append(''.join(current_fragment))
            print(f"  Added fragment to {current_chrom}: {len(''.join(current_fragment)):,} bp")

    # Write each chromosome (concatenating all fragments)
    print(f"\nWriting {len(chrom_fragments)} chromosome files...")
    for chrom, fragments in sorted(chrom_fragments.items()):
        # Concatenate all fragments in order
        full_sequence = ''.join(fragments)
        out_path = os.path.join(output_dir, f"{chrom}.fa")
        with open(out_path, 'w') as f:
            f.write(f">{chrom}\n")
            for i in range(0, len(full_sequence), 60):
                f.write(full_sequence[i:i+60] + '\n')
        print(f"  Wrote {chrom}.fa ({len(full_sequence):,} bp)")

def extract_chromosome(header):
    """Extract chromosome name from header."""
    # Strategy 1: Look for "chromosome X"
    match = re.search(r'chromosome\s+([0-9XY]+)', header, re.IGNORECASE)
    if match:
        return f"chr{match.group(1)}"

    # Strategy 2: Map NC_ accession
    match = re.search(r'NC_([0-9]+)\.', header)
    if match:
        nc_num = int(match.group(1))
        chrom_map = {
            1: "chr1", 2: "chr2", 3: "chr3", 4: "chr4", 5: "chr5",
            6: "chr6", 7: "chr7", 8: "chr8", 9: "chr9", 10: "chr10",
            11: "chr11", 12: "chr12", 13: "chr13", 14: "chr14", 15: "chr15",
            16: "chr16", 17: "chr17", 18: "chr18", 19: "chr19", 20: "chr20",
            21: "chr21", 22: "chr22", 23: "chrX", 24: "chrY"
        }
        return chrom_map.get(nc_num)

    return None

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python split_fasta.py <combined.fa> <output_dir>")
        sys.exit(1)

    split_fasta(sys.argv[1], sys.argv[2])