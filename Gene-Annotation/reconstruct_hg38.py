#!/usr/bin/env python3
"""Reconstruct coordinate-aligned hg38 FASTAs from CADD token Parquets.

The filename follows the requested name; the existing project uses hg38,
whose chromosome lengths are the default. This does not convert genome builds.
Missing reference bases remain N, including uncovered chromosome ends.
Only chromosome, position and Ref are read; cluster IDs and labels are unused.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HG38_CHROM_LENGTHS = dict(zip(
    [f'chr{i}' for i in range(1, 23)] + ['chrX', 'chrY'],
    [248956422, 242193529, 198295559, 190214555, 181538259, 170805979,
     159345973, 145138636, 138394717, 133797422, 135086622, 133275309,
     114364328, 107043718, 101991189, 90338345, 83257441, 80373285,
     58617616, 64444167, 46709983, 50818468, 156040895, 57227415]))


def canonical_chrom(value):
    if isinstance(value, bytes):
        value = value.decode()
    value = str(value).upper().removeprefix('CHR').removesuffix('.0')
    return {'23': 'X', '24': 'Y', 'M': 'MT'}.get(value, value)


def reconstruct(tokens_dirs, output_dir, lengths):
    output = Path(output_dir).expanduser()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty output directory; existing FASTAs are protected')
    files = sorted({file for directory in tokens_dirs
                    for file in Path(directory).expanduser().glob('*.parquet')})
    if not files:
        raise FileNotFoundError('No token Parquets found')
    output.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for chrom, length in lengths.items():
        array = np.memmap(output / f'chr{chrom}.bases.tmp', mode='w+', dtype=np.uint8, shape=(length,))
        array[:] = ord('N')
        arrays[chrom] = array
    ignored = 0
    for number, file in enumerate(files, 1):
        parquet = pq.ParquetFile(file)
        names = {name.lower().lstrip('#'): name for name in parquet.schema.names}
        aliases = {'chrom': ('chromosome', 'chrom'), 'pos': ('pos', 'position'), 'ref': ('ref',)}
        columns = {key: next((names[name] for name in options if name in names), None)
                   for key, options in aliases.items()}
        if not all(columns.values()):
            raise ValueError(f'{file}: expected chromosome, Pos and Ref columns')
        for batch in parquet.iter_batches(batch_size=131072, columns=list(columns.values())):
            data = batch.to_pydict()
            chromosomes = np.array([canonical_chrom(c) for c in data[columns['chrom']]])
            positions = np.asarray(data[columns['pos']], dtype=float)
            if not np.isfinite(positions).all() or (positions % 1 != 0).any() or (positions < 1).any():
                raise ValueError(f'{file}: positions must be positive one-based integers')
            positions = positions.astype(np.int64) - 1
            refs = [str({0: 'A', 1: 'C', 2: 'G', 3: 'T'}.get(v, v)).strip().upper()
                    for v in data[columns['ref']]]
            if any(base not in ('A', 'C', 'G', 'T') for base in refs):
                raise ValueError(f'{file}: Ref must be a single A/C/G/T base')
            bases = np.frombuffer(''.join(refs).encode('ascii'), dtype=np.uint8)
            for chrom in np.unique(chromosomes):
                select = chromosomes == chrom
                if chrom not in arrays:
                    ignored += int(select.sum())
                    continue
                pos, ref = positions[select], bases[select]
                if (pos >= lengths[chrom]).any():
                    raise ValueError(f'{file}: coordinate exceeds chr{chrom} length; check genome build')
                order = np.argsort(pos, kind='stable')
                pos, ref = pos[order], ref[order]
                conflict = (pos[1:] == pos[:-1]) & (ref[1:] != ref[:-1])
                if conflict.any():
                    raise ValueError(f'{file}: conflicting Ref bases at chr{chrom}:{pos[1:][conflict][0] + 1}')
                old = arrays[chrom][pos]
                if ((old != ord('N')) & (old != ref)).any():
                    raise ValueError(f'{file}: conflicting Ref bases across files on chr{chrom}')
                arrays[chrom][pos] = ref
        print(f'Reconstructed token file {number}/{len(files)}: {file.name}', flush=True)
    report = {'genome_build': 'hg38 unless custom chromosome lengths were supplied',
              'coordinate_system': 'one-based; missing positions retained as N',
              'token_files': [str(file.resolve()) for file in files],
              'ignored_rows_outside_selected_chromosomes': ignored, 'chromosomes': {}}
    for chrom, array in arrays.items():
        array.flush()
        known = 0
        with (output / f'chr{chrom}.fa').open('wb') as handle:
            handle.write(f'>chr{chrom}\n'.encode())
            # Bounded memory, including for chr1; writes 80 bases per line.
            for start in range(0, len(array), 80 * 16384):
                chunk = np.asarray(array[start:start + 80 * 16384])
                known += int(np.count_nonzero(chunk != ord('N')))
                full = len(chunk) // 80 * 80
                if full:
                    lines = np.empty((full // 80, 81), dtype=np.uint8)
                    lines[:, :80] = chunk[:full].reshape(-1, 80)
                    lines[:, 80] = ord('\n')
                    handle.write(lines.tobytes())
                if full < len(chunk):
                    handle.write(chunk[full:].tobytes() + b'\n')
        report['chromosomes'][chrom] = {'length': len(array), 'known_bases': known,
                                        'unknown_bases': len(array) - known,
                                        'known_fraction': known / len(array)}
        print(f'chr{chrom}: {known:,}/{len(array):,} known bases', flush=True)
        array._mmap.close()
        (output / f'chr{chrom}.bases.tmp').unlink()
    (output / 'reconstruction_manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens_dir', '--tokens-dir', action='append', required=True,
                        help='Token directory; repeat to combine directories with consistent Ref bases')
    parser.add_argument('--output_dir', '--output-dir', default='reconstructed_genome_from_tokens')
    parser.add_argument('--chrom_lengths_file', help='Optional two-column chromosome/length file for another build')
    args = parser.parse_args()
    lengths = {canonical_chrom(chrom): size for chrom, size in HG38_CHROM_LENGTHS.items()}
    if args.chrom_lengths_file:
        lengths = {}
        for line in Path(args.chrom_lengths_file).read_text().splitlines():
            if line.strip() and not line.startswith('#'):
                chrom, size = line.split()
                lengths[canonical_chrom(chrom)] = int(size)
    if not lengths or any(size <= 0 for size in lengths.values()):
        parser.error('Chromosome lengths must be positive')
    reconstruct(args.tokens_dir, args.output_dir, lengths)


if __name__ == '__main__':
    main()
