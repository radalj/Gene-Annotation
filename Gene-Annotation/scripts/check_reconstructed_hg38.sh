#!/usr/bin/env bash
# Compare FASTA sequences, ignoring wrapping, header descriptions and letter case.
# Requires Python 3 + numpy. Scratch space: approximately 6.2 GB for chr1-22,X,Y.
# Use TMPDIR for scratch location; inputs are never modified.
# Exit: 0 exact match; 1 differences/missing chromosomes; 2 invalid input/error.
set -euo pipefail
PYTHON="${HYENA_PYTHON:-python3}"
exec "$PYTHON" - "$@" <<'PY'
import argparse
import gzip
import sys
import tempfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description='Compare reconstructed FASTA with a trusted hg38 FASTA (file or directory, optionally gzipped).')
    p.add_argument('--reconstructed', required=True)
    p.add_argument('--reference', required=True)
    p.add_argument('--chromosomes', default=','.join(map(str, range(1, 23))) + ',X,Y',
                   help='Comma-separated chromosomes; default: 1-22,X,Y. chr prefixes accepted.')
    p.add_argument('--allow-missing-bases', action='store_true',
                   help='Exit 0 for a partial reconstruction when every supplied A/C/G/T agrees; N gaps remain reported.')
    p.add_argument('--examples', type=int, default=10, help='Maximum differing coordinates printed per chromosome')
    args = p.parse_args()
    import numpy as np

    def canonical(name):
        name = name.upper()
        if name.startswith('CHR'):
            name = name[3:]
        return {'M': 'MT', '23': 'X', '24': 'Y'}.get(name, name)

    chroms = list(dict.fromkeys(canonical(x.strip()) for x in args.chromosomes.split(',')))
    if not all(x.isalnum() for x in chroms) or args.examples < 0:
        p.error('Invalid chromosome list or example count')

    def fasta_files(source):
        source = Path(source).expanduser()
        if source.is_file():
            return [source]
        if source.is_dir():
            paths = sorted(x for x in source.iterdir() if x.is_file() and
                           x.name.lower().endswith(('.fa', '.fasta', '.fna', '.fa.gz', '.fasta.gz', '.fna.gz')))
            if paths:
                return paths
        raise ValueError(f'No FASTA input found: {source}')

    def normalize(source, target):
        found = {}
        handle = None
        try:
            for file in fasta_files(source):
                print(f'Reading {file}', file=sys.stderr, flush=True)
                opener = gzip.open if file.suffix.lower() == '.gz' else open
                seen_header = False
                with opener(file, 'rb') as stream:
                    for raw in stream:
                        line = raw.strip()
                        if not line:
                            continue
                        if line.startswith(b'>'):
                            if handle is not None:
                                handle.close()
                                handle = None
                            fields = line[1:].split()
                            if not fields:
                                raise ValueError(f'Empty FASTA header in {file}')
                            chrom = canonical(fields[0].decode('ascii'))
                            seen_header = True
                            if chrom in chroms:
                                if chrom in found:
                                    raise ValueError(f'Duplicate chromosome {chrom} in {source}')
                                found[chrom] = target / chrom
                                handle = found[chrom].open('wb')
                        else:
                            if not seen_header:
                                raise ValueError(f'Sequence before FASTA header in {file}')
                            if handle is not None:
                                seq = b''.join(line.split()).upper()
                                if seq.translate(None, b'ACGTRYSWKMBDHVN'):
                                    raise ValueError(f'Invalid DNA characters in {file}')
                                handle.write(seq)
                if handle is not None:
                    handle.close()
                    handle = None
        finally:
            if handle is not None:
                handle.close()
        return found

    exact_all = compatible_all = True
    totals = dict(compared=0, exact_differences=0, acgt_conflicts=0, missing_acgt=0, unverified_acgt=0)
    with tempfile.TemporaryDirectory(prefix='check-hg38-') as tmp:
        root = Path(tmp)
        (root / 'reconstructed').mkdir()
        (root / 'reference').mkdir()
        rec = normalize(args.reconstructed, root / 'reconstructed')
        ref = normalize(args.reference, root / 'reference')
        print('chrom\treconstructed_length\treference_length\texact_differences\tACGT_conflicts\tmissing_ACGT\tunverified_ACGT\tstatus', flush=True)
        for chrom in chroms:
            if chrom not in rec or chrom not in ref:
                print(f'chr{chrom}\tMISSING: reconstructed={chrom in rec}, reference={chrom in ref}', flush=True)
                exact_all = compatible_all = False
                continue
            nr, nh = rec[chrom].stat().st_size, ref[chrom].stat().st_size
            counts = dict(exact_differences=0, acgt_conflicts=0, missing_acgt=0, unverified_acgt=0)
            known_total = unsupported = shown = 0
            with rec[chrom].open('rb') as r, ref[chrom].open('rb') as h:
                position = 0
                while position < min(nr, nh):
                    size = min(1048576, min(nr, nh) - position)
                    a = np.frombuffer(r.read(size), dtype=np.uint8)
                    b = np.frombuffer(h.read(size), dtype=np.uint8)
                    ak = (a == 65) | (a == 67) | (a == 71) | (a == 84)
                    bk = (b == 65) | (b == 67) | (b == 71) | (b == 84)
                    different = a != b
                    counts['exact_differences'] += int(different.sum())
                    counts['acgt_conflicts'] += int((different & ak & bk).sum())
                    counts['missing_acgt'] += int((~ak & bk).sum())
                    counts['unverified_acgt'] += int((ak & ~bk).sum())
                    known_total += int(ak.sum())
                    unsupported += int((~ak & (a != 78)).sum())
                    if shown < args.examples:
                        for i in np.flatnonzero(different)[:args.examples - shown]:
                            print(f'  chr{chrom}:{position + int(i) + 1} reconstructed={chr(a[i])} hg38={chr(b[i])}', file=sys.stderr)
                            shown += 1
                    position += size
            exact = nr == nh and nr > 0 and counts['exact_differences'] == 0
            compatible = (nr == nh and known_total > 0 and unsupported == 0 and
                          counts['acgt_conflicts'] == 0 and counts['unverified_acgt'] == 0)
            status = 'EXACT' if exact else 'CONSISTENT_PARTIAL' if compatible else 'FAIL'
            print('\t'.join(map(str, [f'chr{chrom}', nr, nh, *counts.values(), status])), flush=True)
            exact_all &= exact
            compatible_all &= (exact or compatible)
            totals['compared'] += min(nr, nh)
            for key, value in counts.items():
                totals[key] += value
        print('\nTotals over shared positions:', totals)
        print('Missing ACGT = reference A/C/G/T absent or ambiguous in reconstruction.')
        print('Unverified ACGT = reconstructed A/C/G/T where reference is ambiguous.')
        print('Extra unrequested reference contigs are ignored; coordinates are one-based.')
        if exact_all:
            print('PASS: exact sequence match across all requested chromosomes.')
            return 0
        if compatible_all:
            print('PARTIAL: supplied bases agree, but reconstruction is NOT an exact hg38 match.')
            return 0 if args.allow_missing_bases else 1
        print('FAIL: sequence conflicts, unverifiable bases, empty/missing chromosomes, or unequal lengths.')
        return 1

try:
    sys.exit(main())
except (OSError, ValueError, ImportError, EOFError) as exc:
    print(f'ERROR: {exc}', file=sys.stderr)
    sys.exit(2)
PY
