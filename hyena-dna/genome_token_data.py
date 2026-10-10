"""Disk-backed genome tokens and disjoint genome windows for Hyena pretraining.

FASTA coordinates are authoritative. CADD annotations are optional at each
position: cluster zero preserves the actual base when annotation is absent.
"""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from kmeans_context_data import UNKNOWN, base_codes, chrom_name

PRIMARY = {str(i) for i in range(1, 23)} | {'X', 'Y', 'MT'}


def fasta_files(path):
    path = Path(path).expanduser()
    if path.is_file():
        return [path]
    files = sorted(file for file in path.glob('*')
                   if any(file.name.lower().endswith(suffix)
                          for suffix in ('.fa', '.fasta', '.fna', '.fa.gz', '.fasta.gz', '.fna.gz')))
    # Reconstruction directories can contain BOTH chromosome files and a combined FASTA.
    individual = [file for file in files if chrom_name(file.name.split('.')[0]) in PRIMARY]
    files = individual or files
    if not files:
        raise FileNotFoundError(f'No FASTA files at {path}')
    return files


def fingerprint(files):
    return [{'path': str(file.resolve()), 'size': file.stat().st_size,
             'mtime_ns': file.stat().st_mtime_ns} for file in files]


def encode_reference(files, output, clusters):
    chromosomes, handle, current, chunks, buffered = {}, None, None, [], 0
    digest = hashlib.sha256()
    length = known = 0

    def flush():
        nonlocal chunks, buffered, length, known
        if not chunks:
            return
        sequence = ''.join(chunks)
        codes = base_codes(sequence)
        ids = np.where(codes >= 0, 3 + np.maximum(codes, 0) * (clusters + 1), UNKNOWN).astype(np.uint16)
        ids.tofile(handle)
        digest.update(np.where(codes >= 0, codes, 4).astype(np.uint8).tobytes())
        length += len(ids)
        known += int((codes >= 0).sum())
        chunks, buffered = [], 0

    def finish():
        if handle is not None:
            flush()
            handle.close()
            chromosomes[current] = {'file': f'chr{current}.tokens.bin', 'length': length,
                                     'known_bases': known, 'reference_sha256': digest.hexdigest()}
            print(f'Genome chr{current}: {length:,} positions, {known:,} known DNA bases', flush=True)

    try:
        for file in files:
            opener = gzip.open if file.name.endswith('.gz') else open
            with opener(file, 'rt', encoding='ascii') as source:
                for line in source:
                    if line.startswith('>'):
                        finish()
                        handle, current = None, None
                        fields = line[1:].split()
                        chrom = chrom_name(fields[0]) if fields else ''
                        if chrom not in PRIMARY:
                            continue
                        if chrom in chromosomes:
                            raise ValueError(f'Duplicate FASTA record chr{chrom}; use chromosome files or one combined FASTA')
                        current, length, known = chrom, 0, 0
                        digest = hashlib.sha256()
                        handle = (output / f'chr{chrom}.tokens.bin').open('wb')
                    elif handle is not None:
                        sequence = line.strip().upper()
                        if not set(sequence) <= set('ACGTNRYKMSWBDHV'):
                            raise ValueError(f'{file}: invalid FASTA DNA characters')
                        chunks.append(sequence)
                        buffered += len(sequence)
                        if buffered >= 1048576:
                            flush()
            finish()
            handle, current = None, None
    finally:
        if handle is not None and not handle.closed:
            handle.close()
    if not chromosomes or not any(info['known_bases'] for info in chromosomes.values()):
        raise ValueError('FASTA has no known A/C/G/T bases on primary chromosomes')
    return chromosomes


def open_chromosomes(directory, chromosomes, mode='r'):
    return {chrom: np.memmap(Path(directory) / info['file'], dtype=np.uint16,
                            mode=mode, shape=(info['length'],))
            for chrom, info in chromosomes.items() if info['length']}


def overlay_annotations(files, arrays, clusters, output, conflict_policy):
    stride = clusters + 1
    ignored = 0
    # CADD can contain several alternate alleles for a reference position.
    # A separate disk-backed flag prevents a later row from restoring an
    # arbitrary annotation after contradictory cluster IDs were observed.
    ambiguous = {chrom: np.memmap(output / f'chr{chrom}.ambiguous.tmp', dtype=np.uint8,
                                  mode='w+', shape=(len(array),)) for chrom, array in arrays.items()}
    for flags in ambiguous.values():
        flags[:] = 0
    for number, file in enumerate(files, 1):
        parquet = pq.ParquetFile(file)
        names = {name.lower().lstrip('#'): name for name in parquet.schema.names}
        aliases = {'chrom': ('chromosome', 'chrom'), 'pos': ('pos', 'position'),
                   'ref': ('ref',), 'cluster': ('cluster_id',)}
        columns = {key: next((names[name] for name in options if name in names), None)
                   for key, options in aliases.items()}
        if not all(columns.values()):
            raise ValueError(f'{file}: expected chromosome, Pos, Ref, cluster_id')
        for batch in parquet.iter_batches(batch_size=131072, columns=list(columns.values())):
            data = batch.to_pydict()
            chroms = np.asarray([chrom_name(c) for c in data[columns['chrom']]])
            positions = np.asarray(data[columns['pos']], dtype=float)
            cluster_ids = np.asarray(data[columns['cluster']], dtype=float)
            if (not np.isfinite(positions).all() or (positions < 1).any() or (positions % 1 != 0).any()
                    or not np.isfinite(cluster_ids).all() or (cluster_ids % 1 != 0).any()
                    or ((cluster_ids < 1) | (cluster_ids > clusters)).any()):
                raise ValueError(f'{file}: expected positive one-based coordinates and cluster IDs 1..{clusters}')
            positions = positions.astype(np.int64) - 1
            refs = [str({0: 'A', 1: 'C', 2: 'G', 3: 'T'}.get(v, v)).strip().upper()
                    for v in data[columns['ref']]]
            if any(base not in ('A', 'C', 'G', 'T') for base in refs):
                raise ValueError(f'{file}: expected single A/C/G/T reference bases')
            codes = base_codes(''.join(refs)).astype(np.int64)
            values = (3 + codes * stride + cluster_ids.astype(np.int64)).astype(np.uint16)
            for chrom in np.unique(chroms):
                select = chroms == chrom
                if chrom not in arrays:
                    ignored += int(select.sum())
                    continue
                pos, ids = positions[select], values[select]
                if (pos >= len(arrays[chrom])).any():
                    raise ValueError(f'{file}: coordinate exceeds chr{chrom}; check FASTA genome build')
                order = np.argsort(pos, kind='stable')
                pos, ids = pos[order], ids[order]
                old = arrays[chrom][pos].astype(np.int64)
                if np.any((old < 3) | ((old - 3) // stride != (ids.astype(np.int64) - 3) // stride)):
                    raise ValueError(f'{file}: Ref disagrees with FASTA on chr{chrom}; check coordinates/build')
                unique, first = np.unique(pos, return_index=True)
                low, high = np.minimum.reduceat(ids, first), np.maximum.reduceat(ids, first)
                old = arrays[chrom][unique].astype(np.int64)
                conflict = (low != high) | (((old - 3) % stride != 0) & (old != low))
                if conflict_policy == 'error' and conflict.any():
                    raise ValueError(f'{file}: conflicting cluster tokens at chr{chrom}:{unique[conflict][0] + 1}; '
                                     'resolve allele-specific annotations or use --annotation_conflicts missing')
                flags = (ambiguous[chrom][unique] != 0) | conflict
                ambiguous[chrom][unique] = flags
                base_only = 3 + ((low.astype(np.int64) - 3) // stride) * stride
                arrays[chrom][unique] = np.where(flags, base_only, low)
        print(f'Genome token scan {number}/{len(files)}: {file.name}', flush=True)
    for array in arrays.values():
        array.flush()
    counts = {}
    for chrom, flags in ambiguous.items():
        counts[chrom] = int(np.count_nonzero(flags))
        flags._mmap.close()
        (output / f'chr{chrom}.ambiguous.tmp').unlink()
    return ignored, counts


def subtract_intervals(start, end, excluded):
    cursor = start
    for left, right in excluded:
        if right <= cursor:
            continue
        if left >= end:
            break
        if left > cursor:
            yield cursor, min(left, end)
        cursor = max(cursor, right)
        if cursor >= end:
            return
    if cursor < end:
        yield cursor, end


def build_window_indices(output, arrays, length, block_size, val_frac, test_frac, seed,
                         max_unknown_fraction, excluded):
    names = list(arrays)
    entries = {split: [] for split in ('train', 'val', 'test')}
    rejected = {split: 0 for split in entries}
    for chrom_index, chrom in enumerate(names):
        array = arrays[chrom]
        for block_start in range(0, len(array), block_size):
            block_end = min(block_start + block_size, len(array))
            value = int.from_bytes(hashlib.sha256(f'{seed}:{chrom}:{block_start}'.encode()).digest()[:8], 'big') / 2**64
            split = 'val' if value < val_frac else 'test' if value < val_frac + test_frac else 'train'
            for left, right in subtract_intervals(block_start, block_end, excluded.get(chrom, [])):
                count = max(0, (right - left - 1) // length)
                # Process bounded chunks even if a user chooses very large genome blocks.
                for first in range(0, count, 4096):
                    n = min(4096, count - first)
                    start = left + first * length
                    known = np.asarray(array[start:start + n * length + 1]) >= 3
                    prefix = np.r_[0, np.cumsum(known, dtype=np.int64)]
                    offsets = np.arange(n) * length
                    good = prefix[offsets + length + 1] - prefix[offsets] >= (length + 1) * (1 - max_unknown_fraction)
                    good &= prefix[offsets + length + 1] - prefix[offsets + 1] > 0
                    starts = start + offsets[good]
                    entries[split].append(np.column_stack((np.full(len(starts), chrom_index), starts)))
                    rejected[split] += int((~good).sum())
    splits = {}
    for split, chunks in entries.items():
        index = np.concatenate(chunks).astype(np.int64) if chunks else np.empty((0, 2), dtype=np.int64)
        if not len(index):
            raise ValueError(f'Genome {split} has no eligible windows; supply more DNA or adjust genome block/fraction settings')
        np.save(output / f'{split}_windows.npy', index)
        splits[split] = {'windows': len(index), 'rejected_unknown_windows': rejected[split],
                         'window_index_sha256': hashlib.sha256(index.tobytes()).hexdigest()}
    return names, splits


def heldout_intervals(parts):
    intervals = {}
    for split in ('val', 'test'):
        for row in parts[split].itertuples():
            intervals.setdefault(row.chromosome, []).append((max(0, int(row.start) - 1), int(row.end) - 1))
    for chrom, spans in intervals.items():
        merged = []
        for left, right in sorted(spans):
            if merged and left <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], right)
            else:
                merged.append([left, right])
        intervals[chrom] = merged
    return intervals


def prepare_genome(args, parts, output_dir):
    output = Path(output_dir).expanduser()
    fasta = fasta_files(args.genome_path)
    tokens = sorted(Path(args.tokens_dir).expanduser().glob('*.parquet')) if args.token_mode != 'base_only' else []
    if args.token_mode != 'base_only' and not tokens:
        raise FileNotFoundError(f'No token Parquets in {args.tokens_dir}')
    excluded = heldout_intervals(parts)
    conflict_policy = getattr(args, 'annotation_conflicts', 'missing')
    settings = {'format_version': 2, 'fasta': fingerprint(fasta), 'tokens': fingerprint(tokens),
                'token_mode': args.token_mode, 'clusters': args.clusters, 'length': args.pretrain_length,
                'block_size': args.genome_block_size, 'val_frac': args.genome_val_frac,
                'test_frac': args.genome_test_frac, 'seed': args.seed,
                'max_unknown_fraction': args.max_unknown_fraction,
                'annotation_conflicts': conflict_policy,
                'excluded_clinvar_val_test_intervals': excluded}
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['settings'] != settings:
            raise ValueError(f'{output}: genome cache settings/sources changed; choose a fresh --genome_cache')
        for split in ('train', 'val', 'test'):
            if not (output / f'{split}_windows.npy').is_file():
                raise FileNotFoundError(f'{output}: incomplete genome cache')
        for info in manifest['chromosomes'].values():
            if not (output / info['file']).is_file() or (output / info['file']).stat().st_size != info['length'] * 2:
                raise ValueError(f'{output}: missing/truncated chromosome token file')
        return manifest
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'{output}: incomplete/nonempty genome cache; choose a fresh directory')
    output.mkdir(parents=True, exist_ok=True)
    chromosomes = encode_reference(fasta, output, args.clusters)
    arrays = open_chromosomes(output, chromosomes, 'r+')
    ignored, ambiguous = overlay_annotations(tokens, arrays, args.clusters, output, conflict_policy) if tokens else (0, {})
    for chrom, array in arrays.items():
        annotated = 0
        for start in range(0, len(array), 1048576):
            chunk = np.asarray(array[start:start + 1048576], dtype=np.int64)
            annotated += int(np.count_nonzero((chunk[chunk >= 3] - 3) % (args.clusters + 1)))
        chromosomes[chrom]['annotated_bases'] = annotated
        chromosomes[chrom]['ambiguous_annotation_bases'] = ambiguous.get(chrom, 0)
        print(f'chr{chrom}: {annotated:,} annotated bases; {ambiguous.get(chrom, 0):,} conflicting positions use cluster 0', flush=True)
    if tokens and not any(info['annotated_bases'] for info in chromosomes.values()):
        raise ValueError('No unambiguous CADD annotations remain; check token coordinates and allele-specific cluster conflicts')
    names, splits = build_window_indices(output, arrays, args.pretrain_length, args.genome_block_size,
                                         args.genome_val_frac, args.genome_test_frac, args.seed,
                                         args.max_unknown_fraction, excluded)
    manifest = {'settings': settings, 'chromosomes': chromosomes, 'chromosome_order': names,
                'splits': splits, 'ignored_token_rows_outside_reference': ignored,
                'missing_annotation_policy': 'Known DNA retains its base with cluster 0; ambiguous DNA is UNKNOWN',
                'pretraining_objective': 'causal next-nucleotide prediction, A/C/G/T targets only'}
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def prepare_clinvar(parts, dropped, args, genome_manifest, genome_dir, output_dir):
    """Use the SAME genome token map for reference pretraining and fine-tuning."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    arrays = open_chromosomes(genome_dir, genome_manifest['chromosomes'])
    length = len(parts['train'].iloc[0].ref_forward_sequence)
    stride = args.clusters + 1
    manifest = {'window': length, 'clusters_per_base': args.clusters, 'token_mode': args.token_mode,
                'dataset_dir': args.dataset_dir, 'tokens_dir': args.tokens_dir,
                'dropped_train_test_overlap': dropped,
                'coordinate_system': 'one-based; variant at index length//2', 'splits': {}}
    for split, frame in parts.items():
        ids = np.lib.format.open_memmap(output / f'{split}_tokens.npy', mode='w+', dtype=np.uint16,
                                       shape=(len(frame), 2, length))
        covered = eligible = alt_missing = 0
        for i, row in enumerate(frame.itertuples()):
            start, end = int(row.start) - 1, int(row.end) - 1
            if row.chromosome not in arrays or start < 0 or end > len(arrays[row.chromosome]):
                raise ValueError(f'ClinVar window chr{row.chromosome}:{row.start}-{row.end} is outside FASTA')
            genome_ids = np.asarray(arrays[row.chromosome][start:end], dtype=np.int64)
            ref, alt = base_codes(row.ref_forward_sequence), base_codes(row.alt_forward_sequence)
            known = (genome_ids >= 3) & (ref >= 0)
            if np.any(known & ((genome_ids - 3) // stride != ref)):
                raise ValueError(f'ClinVar/FASTA reference mismatch at chr{row.chromosome}:{row.position}; check genome build')
            annotated = known & ((genome_ids - 3) % stride != 0)
            ref_ids = np.where(ref >= 0, 3 + np.maximum(ref, 0) * stride, UNKNOWN)
            ref_ids[annotated] = genome_ids[annotated]
            alt_ids = np.where(alt == ref, ref_ids,
                               np.where(alt >= 0, 3 + np.maximum(alt, 0) * stride, UNKNOWN))
            ids[i, 0], ids[i, 1] = ref_ids, alt_ids
            covered += int(annotated.sum())
            eligible += int((ref >= 0).sum())
            alt_missing += int(((alt != ref) & (alt >= 0)).sum())
        ids.flush()
        np.save(output / f'{split}_labels.npy', frame.label.to_numpy(dtype=np.int64))
        manifest['splits'][split] = {'rows': len(frame), 'source_rows': frame.source_row.tolist(),
                                    'annotated_reference_bases': covered, 'eligible_reference_bases': eligible,
                                    'reference_annotation_coverage': covered / max(1, eligible),
                                    'alternate_changed_bases_without_annotation': alt_missing}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest
