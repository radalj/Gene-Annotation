"""Position-aligned k-means tokens for GLRB reference/alternate windows.

Coordinates are one-based; GLRB places the variant at len(sequence)//2.
Cluster 0 explicitly means annotation unavailable, never an inferred cluster.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from datasets import DatasetDict, load_from_disk
from sklearn.model_selection import GroupShuffleSplit

BASES = 'ACGT'
PAD, MASK, UNKNOWN = 0, 1, 2


def chrom_name(value):
    text = str(value).upper().removeprefix('CHR')
    if text.endswith('.0'):
        text = text[:-2]
    return {'23': 'X', '24': 'Y', 'M': 'MT'}.get(text, text)


def base_codes(sequence):
    lookup = np.full(256, -1, dtype=np.int16)
    for i, base in enumerate(BASES):
        lookup[ord(base)] = i
    return lookup[np.frombuffer(sequence.upper().encode('ascii'), dtype=np.uint8)]


class Regions:
    """Merged half-open genomic intervals and compact per-position storage."""
    def __init__(self, intervals):
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        self.starts, self.ends = np.asarray(merged, dtype=np.int64).T
        self.offsets = np.r_[0, np.cumsum(self.ends - self.starts)[:-1]]
        self.values = np.zeros(int(np.sum(self.ends - self.starts)), dtype=np.uint16)

    def locate(self, positions):
        index = np.searchsorted(self.starts, positions, side='right') - 1
        valid = (index >= 0) & (positions < self.ends[np.maximum(index, 0)])
        return valid, self.offsets[np.maximum(index, 0)] + positions - self.starts[np.maximum(index, 0)]

    def overlaps(self, start, end):
        index = np.searchsorted(self.starts, end, side='left') - 1
        return index >= 0 and self.ends[index] > start

    def assign(self, positions, tokens, chrom, source):
        valid, offsets = self.locate(positions)
        positions, offsets, tokens = positions[valid], offsets[valid], tokens[valid]
        if not len(offsets):
            return
        order = np.argsort(offsets, kind='stable')
        offsets, positions, tokens = offsets[order], positions[order], tokens[order]
        conflict = (offsets[1:] == offsets[:-1]) & (tokens[1:] != tokens[:-1])
        if conflict.any():
            i = np.flatnonzero(conflict)[0]
            raise ValueError(f'Conflicting nucleotide/cluster tokens at chr{chrom}:{positions[i]} in {source}. '
                             'CADD rows may describe different alternate alleles; resolve the position-to-cluster mapping first.')
        old = self.values[offsets]
        conflict = (old != 0) & (old != tokens)
        if conflict.any():
            i = np.flatnonzero(conflict)[0]
            raise ValueError(f'Conflicting token across batches/files at chr{chrom}:{positions[i]} in {source}')
        self.values[offsets] = tokens


def read_windows(dataset_dir):
    saved = load_from_disk(str(Path(dataset_dir).expanduser()))
    if not isinstance(saved, DatasetDict) or not {'train', 'test'} <= set(saved):
        raise ValueError('Expected a saved train/test DatasetDict')
    frames = {}
    columns = ['ref_forward_sequence', 'alt_forward_sequence', 'chromosome', 'position', 'label']
    for name in ('train', 'val', 'test'):
        if name not in saved:
            continue
        frame = saved[name].select_columns(columns).to_pandas()
        if frame.empty:
            raise ValueError(f'{name}: split is empty')
        frame['source_row'] = np.arange(len(frame))
        frame['chromosome'] = frame.chromosome.map(chrom_name)
        pos = pd.to_numeric(frame.position, errors='raise')
        if pos.isna().any() or (pos <= 0).any() or (pos % 1 != 0).any():
            raise ValueError(f'{name}: positions must be positive one-based integers')
        frame['position'] = pos.astype(np.int64)
        if not frame.label.isin([0, 1]).all() or frame.label.nunique() != 2:
            raise ValueError(f'{name}: expected both ClinVar label classes 0 and 1')
        for col in columns[:2]:
            if not frame[col].map(lambda x: isinstance(x, str) and len(x) > 0 and set(x.upper()) <= set('ACGTN')).all():
                raise ValueError(f'{name}.{col}: invalid DNA sequence')
            frame[col] = frame[col].str.upper()
        lengths = frame.ref_forward_sequence.str.len()
        if not lengths.equals(frame.alt_forward_sequence.str.len()):
            raise ValueError('This GLRB alignment supports equal-length reference/alternate windows only')
        # The reference windows are centered on position by the GLRB builder.
        frame['start'] = frame.position - lengths // 2
        frame['end'] = frame.start + lengths
        frames[name] = frame
    sizes = pd.concat([frame.ref_forward_sequence.str.len() for frame in frames.values()]).unique()
    if len(sizes) != 1 or not 1 <= sizes[0] <= 32768:
        raise ValueError('Expected fixed-length windows of 1..32768 bases')
    return frames, int(sizes[0])


def split_windows(frames, val_frac, seed):
    """Preserve benchmark test membership; prevent nucleotide overlap leakage."""
    if 'val' in frames:
        # Prepared ClinVar releases assign whole genomic blocks to all three
        # splits. Check the actual intervals before trusting that assignment.
        for left_name, right_name in (('train', 'val'), ('train', 'test'), ('val', 'test')):
            for chrom in set(frames[left_name].chromosome) & set(frames[right_name].chromosome):
                left = frames[left_name].loc[frames[left_name].chromosome == chrom]
                right = frames[right_name].loc[frames[right_name].chromosome == chrom]
                right = right.sort_values('start')
                starts = right.start.to_numpy(dtype=np.int64)
                ends = np.maximum.accumulate(right.end.to_numpy(dtype=np.int64))
                indexes = np.searchsorted(starts, left.end.to_numpy(dtype=np.int64), side='left') - 1
                valid = indexes >= 0
                if np.any(ends[indexes[valid]] > left.start.to_numpy(dtype=np.int64)[valid]):
                    raise ValueError(f'Overlapping chr{chrom} windows in {left_name} and {right_name}')
        print('Using supplied train/val/test splits; verified no cross-split window overlap.', flush=True)
        return frames, 0
    train, test = frames['train'].copy(), frames['test'].copy()
    test_regions = {chrom: Regions(list(zip(group.start, group.end)))
                    for chrom, group in test.groupby('chromosome')}
    overlaps = [row.chromosome in test_regions and test_regions[row.chromosome].overlaps(row.start, row.end)
                for row in train.itertuples()]
    dropped = int(sum(overlaps))
    train = train.loc[~np.asarray(overlaps)].reset_index(drop=True)
    groups = np.zeros(len(train), dtype=np.int64)
    group_id = -1
    for chrom, group in train.groupby('chromosome'):
        end = -1
        for row in group.sort_values('start').itertuples():
            if row.start >= end:
                group_id += 1
            groups[row.Index] = group_id
            end = max(end, row.end)
    if len(np.unique(groups)) < 2:
        raise ValueError('Too few independent genomic regions remain for train/validation splitting')
    # Choose a reproducible grouped split with both downstream label classes.
    splitter = GroupShuffleSplit(n_splits=100, test_size=val_frac, random_state=seed)
    for ti, vi in splitter.split(train, groups=groups):
        if train.iloc[ti].label.nunique() == 2 and train.iloc[vi].label.nunique() == 2:
            parts = {'train': train.iloc[ti].reset_index(drop=True),
                     'val': train.iloc[vi].reset_index(drop=True), 'test': test.reset_index(drop=True)}
            print(f'Split by overlapping genomic regions; removed {dropped} training windows overlapping test.', flush=True)
            return parts, dropped
    raise ValueError('Cannot make a grouped validation split containing both label classes')


def load_position_tokens(parts, tokens_dir, clusters):
    all_rows = pd.concat(parts.values(), ignore_index=True)
    regions = {chrom: Regions(list(zip(group.start, group.end)))
               for chrom, group in all_rows.groupby('chromosome')}
    files = sorted(Path(tokens_dir).expanduser().glob('*.parquet'))
    if not files:
        raise FileNotFoundError(f'No Parquet token files in {tokens_dir}')
    aliases = {'chromosome': ('chromosome', 'chrom'), 'position': ('pos', 'position'),
               'base': ('ref',), 'cluster': ('cluster_id',)}
    for number, file in enumerate(files, 1):
        parquet = pq.ParquetFile(file)
        normalized = {name.lower().lstrip('#'): name for name in parquet.schema.names}
        columns = {key: next((normalized[a] for a in options if a in normalized), None)
                   for key, options in aliases.items()}
        if not all(columns.values()):
            raise ValueError(f'{file}: expected chromosome, Pos, Ref, cluster_id columns; found {parquet.schema.names}')
        # Use row-group statistics to avoid reading genomic regions we do not need.
        selected_groups = []
        for rg in range(parquet.num_row_groups):
            meta = parquet.metadata.row_group(rg)
            cstats = meta.column(parquet.schema.names.index(columns['chromosome'])).statistics
            pstats = meta.column(parquet.schema.names.index(columns['position'])).statistics
            if cstats and cstats.has_min_max and cstats.min == cstats.max:
                chrom = chrom_name(cstats.min.decode() if isinstance(cstats.min, bytes) else cstats.min)
                if chrom not in regions:
                    continue
                if pstats and pstats.has_min_max and not regions[chrom].overlaps(int(pstats.min), int(pstats.max) + 1):
                    continue
            selected_groups.append(rg)
        for batch in parquet.iter_batches(batch_size=131072, row_groups=selected_groups, columns=list(columns.values())):
            frame = batch.to_pandas().rename(columns={value: key for key, value in columns.items()})
            frame['chromosome'] = frame.chromosome.map(chrom_name)
            for chrom, chunk in frame.groupby('chromosome'):
                if chrom not in regions:
                    continue
                positions = pd.to_numeric(chunk.position, errors='raise').to_numpy()
                if not np.isfinite(positions).all() or (positions % 1 != 0).any():
                    raise ValueError(f'{file}: invalid coordinates')
                positions = positions.astype(np.int64)
                valid, _ = regions[chrom].locate(positions)
                chunk, positions = chunk.loc[valid], positions[valid]
                if chunk.empty:
                    continue
                bases = chunk.base.map(lambda b: {0:'A', 1:'C', 2:'G', 3:'T'}.get(b, str(b).upper()))
                codes = bases.map({base: i for i, base in enumerate(BASES)}).to_numpy()
                cluster_ids = pd.to_numeric(chunk.cluster, errors='raise').to_numpy()
                if pd.isna(codes).any() or not np.isfinite(cluster_ids).all() or (cluster_ids % 1 != 0).any() or ((cluster_ids < 1) | (cluster_ids > clusters)).any():
                    raise ValueError(f'{file}: Ref must be A/C/G/T and cluster_id must be 1..{clusters}')
                tokens = (3 + codes * (clusters + 1) + cluster_ids).astype(np.uint16)
                regions[chrom].assign(positions, tokens, chrom, file.name)
        print(f'Token scan {number}/{len(files)}: {file.name} ({len(selected_groups)} row groups)', flush=True)
    return regions


def prepare_data(dataset_dir, tokens_dir, output_dir, clusters, val_frac, seed):
    frames, length = read_windows(dataset_dir)
    parts, dropped = split_windows(frames, val_frac, seed)
    regions = load_position_tokens(parts, tokens_dir, clusters)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'window': length, 'clusters_per_base': clusters, 'dataset_dir': str(dataset_dir),
                'tokens_dir': str(tokens_dir), 'dropped_train_test_overlap': dropped,
                'coordinate_system': 'one-based; variant at index length//2', 'splits': {}}
    for split, frame in parts.items():
        ids = np.lib.format.open_memmap(output / f'{split}_tokens.npy', mode='w+', dtype=np.uint16,
                                       shape=(len(frame), 2, length))
        covered = eligible = alt_missing = 0
        for i, row in enumerate(frame.itertuples()):
            positions = np.arange(row.start, row.end)
            valid, offsets = regions[row.chromosome].locate(positions)
            if not valid.all():
                raise AssertionError('Internal interval lookup mismatch')
            annotation = regions[row.chromosome].values[offsets].astype(np.int64)
            ref_bases = base_codes(row.ref_forward_sequence)
            alt_bases = base_codes(row.alt_forward_sequence)
            annotated = annotation != 0
            if np.any(annotated & (((annotation - 3) // (clusters + 1)) != ref_bases)):
                bad = np.flatnonzero(annotated & (((annotation - 3) // (clusters + 1)) != ref_bases))[0]
                raise ValueError(f'Reference mismatch at chr{row.chromosome}:{positions[bad]}; check genome build/coordinates')
            ref_ids = np.where(ref_bases >= 0, 3 + np.maximum(ref_bases, 0) * (clusters + 1), UNKNOWN)
            ref_ids[annotated] = annotation[annotated]
            # A changed allele has no matching reference-derived annotation.
            # Never transfer a numeric cluster between separate nucleotide models.
            alt_ids = np.where(alt_bases == ref_bases, ref_ids,
                               np.where(alt_bases >= 0, 3 + np.maximum(alt_bases, 0) * (clusters + 1), UNKNOWN))
            ids[i, 0], ids[i, 1] = ref_ids, alt_ids
            covered += int(annotated.sum())
            eligible += int((ref_bases >= 0).sum())
            alt_missing += int(((alt_bases != ref_bases) & (alt_bases >= 0)).sum())
        ids.flush()
        np.save(output / f'{split}_labels.npy', frame.label.to_numpy(dtype=np.int64))
        if covered == 0:
            raise ValueError(f'{split}: no matching k-means annotations; check paths, coordinates and genome build')
        manifest['splits'][split] = {'rows': len(frame), 'source_rows': frame.source_row.tolist(),
                                    'annotated_reference_bases': covered, 'eligible_reference_bases': eligible,
                                    'reference_annotation_coverage': covered / max(1, eligible),
                                    'alternate_changed_bases_without_annotation': alt_missing}
        print(f'{split}: {len(frame)} windows, annotation coverage {covered / max(1, eligible):.2%}', flush=True)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest
