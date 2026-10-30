#!/usr/bin/env python3
"""Convert a pinned GRCh38 ClinVar VCF into disjoint Hyena train/val/test windows.

The complete VCF is retained separately. This dataset contains reviewed,
precisely positioned biallelic SNVs that the current equal-length model supports.
Whole 1-Mb genomic blocks are assigned to one split and boundary-crossing windows
are excluded, so no nucleotide can occur in different splits.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

CHROMS = {str(i) for i in range(1, 23)} | {'X', 'Y'}
LABELS = {
    'Benign': 0, 'Likely_benign': 0, 'Benign/Likely_benign': 0,
    'Pathogenic': 1, 'Likely_pathogenic': 1, 'Pathogenic/Likely_pathogenic': 1,
}


def chrom_name(text):
    text = text.upper().removeprefix('CHR')
    return {'23': 'X', '24': 'Y'}.get(text, text)


def review_stars(status):
    if 'practice_guideline' in status:
        return 4
    if 'reviewed_by_expert_panel' in status:
        return 3
    if 'multiple_submitters' in status and 'no_conflicts' in status:
        return 2
    if 'criteria_provided' in status:
        return 1
    return 0


def fasta_index(path):
    """Read a .fai when present; otherwise index a plain, fixed-width FASTA."""
    path = Path(path)
    if path.suffix == '.gz':
        raise ValueError('Reference FASTA must be uncompressed for random access')
    fai = Path(str(path) + '.fai')
    records = {}
    if fai.is_file():
        for line in fai.read_text().splitlines():
            name, length, offset, bases_per_line, bytes_per_line, *_ = line.split('\t')
            chrom = chrom_name(name)
            if chrom in CHROMS:
                if chrom in records:
                    raise ValueError(f'Duplicate FASTA chromosome {chrom}')
                records[chrom] = tuple(map(int, (length, offset, bases_per_line, bytes_per_line)))
    else:
        with path.open('rb') as handle:
            current = None
            length = first_offset = bases_per_line = bytes_per_line = 0
            short_line = False
            def finish():
                if current in CHROMS:
                    if current in records:
                        raise ValueError(f'Duplicate FASTA chromosome {current}')
                    records[current] = (length, first_offset, bases_per_line, bytes_per_line)
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    finish()
                    break
                if line.startswith(b'>'):
                    finish()
                    current = chrom_name(line[1:].split()[0].decode('ascii'))
                    length = bases_per_line = bytes_per_line = 0
                    short_line = False
                elif current is not None:
                    sequence = line.rstrip(b'\r\n')
                    if not sequence:
                        continue
                    if short_line:
                        raise ValueError(f'FASTA chr{current} has variable interior line widths; create a .fai')
                    if not bases_per_line:
                        bases_per_line, bytes_per_line = len(sequence), len(line)
                        first_offset = offset
                    elif len(sequence) != bases_per_line or len(line) != bytes_per_line:
                        short_line = True
                    length += len(sequence)
    if not records:
        raise ValueError('No primary chromosomes in reference FASTA')
    return records


def fetch(handle, index, chrom, start, length):
    chrom_length, offset, bases_per_line, bytes_per_line = index[chrom]
    if start < 0 or start + length > chrom_length:
        return None
    first = offset + (start // bases_per_line) * bytes_per_line + start % bases_per_line
    last_base = start + length - 1
    last = offset + (last_base // bases_per_line) * bytes_per_line + last_base % bases_per_line
    handle.seek(first)
    result = handle.read(last - first + 1).replace(b'\n', b'').replace(b'\r', b'').upper()
    if len(result) != length:
        raise ValueError(f'FASTA random access failed at chr{chrom}:{start + 1}')
    return result.decode('ascii')


def vcf_rows(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        for line in handle:
            if line.startswith('#'):
                continue
            fields = line.rstrip('\n').split('\t', 8)
            if len(fields) < 8:
                raise ValueError('Malformed VCF record')
            yield fields


def block_split(seed, chrom, block, val_frac, test_frac):
    value = int.from_bytes(hashlib.sha256(f'{seed}:{chrom}:{block}'.encode()).digest()[:8], 'big') / 2**64
    return 'test' if value < test_frac else 'val' if value < test_frac + val_frac else 'train'


def iter_dataset(rows_path, fasta_path, index, window, max_unknown_fraction):
    with open(fasta_path, 'rb') as fasta, open(rows_path, encoding='utf-8') as rows:
        for line in rows:
            chrom, pos, ref, alt, label, clinvar_id, review_status = json.loads(line)
            start = pos - 1 - window // 2
            sequence = fetch(fasta, index, chrom, start, window)
            if sequence is None or sequence[window // 2] != ref:
                raise ValueError(f'FASTA reference changed at chr{chrom}:{pos} ({ref})')
            sequence = ''.join(base if base in 'ACGT' else 'N' for base in sequence)
            if sequence.count('N') > window * max_unknown_fraction:
                continue
            alternate = sequence[:window // 2] + alt + sequence[window // 2 + 1:]
            yield {'ref_forward_sequence': sequence, 'alt_forward_sequence': alternate,
                   'chromosome': chrom, 'position': pos, 'label': label,
                   'ref': ref, 'alt': alt, 'clinvar_id': clinvar_id,
                   'review_status': review_status}


def main():
    from datasets import Dataset, DatasetDict, Features, Value

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vcf', required=True)
    p.add_argument('--fasta', required=True, help='Uncompressed GRCh38/hg38 reference FASTA')
    p.add_argument('--output', required=True, help='New Hugging Face DatasetDict directory')
    p.add_argument('--window', type=int, default=2048)
    p.add_argument('--block-size', type=int, default=1048576)
    p.add_argument('--val-frac', type=float, default=.1)
    p.add_argument('--test-frac', type=float, default=.1)
    p.add_argument('--min-review-stars', type=int, default=1, choices=range(5))
    p.add_argument('--max-unknown-fraction', type=float, default=.1)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if (args.window < 2 or args.window > 32768 or args.block_size < args.window or
            args.val_frac <= 0 or args.test_frac <= 0 or args.val_frac + args.test_frac >= 1 or
            not 0 <= args.max_unknown_fraction < 1):
        p.error('Invalid window, block, split fractions, or unknown-base fraction')
    output = Path(args.output).expanduser()
    if output.exists():
        p.error(f'Output already exists: {output}; choose a new directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    fasta_path = Path(args.fasta).expanduser().resolve()
    index = fasta_index(fasta_path)
    print(f'Indexed {len(index)} hg38 chromosomes', flush=True)
    counts = Counter()
    with tempfile.TemporaryDirectory(prefix='clinvar-prepare-', dir=output.parent) as temporary:
        temporary = Path(temporary)
        # Eligible ClinVar SNVs fit comfortably in the requested 96-GB job.
        # Keep one record per allele, marking contradictory duplicate labels.
        variants = {}
        with fasta_path.open('rb') as fasta:
            for fields in vcf_rows(args.vcf):
                counts['vcf_records'] += 1
                chrom, pos_text, clinvar_id, ref, alt = fields[:5]
                chrom = chrom_name(chrom)
                ref, alt = ref.upper(), alt.upper()
                if chrom not in index or chrom not in CHROMS:
                    counts['excluded_chromosome'] += 1
                    continue
                if len(ref) != 1 or len(alt) != 1 or ref not in 'ACGT' or alt not in 'ACGT' or ref == alt:
                    counts['excluded_non_snv_or_multiallelic'] += 1
                    continue
                info = dict(item.split('=', 1) if '=' in item else (item, '')
                            for item in fields[7].split(';'))
                significance = info.get('CLNSIG', '')
                if significance not in LABELS:
                    counts['excluded_unclear_label'] += 1
                    continue
                review = info.get('CLNREVSTAT', '')
                if review_stars(review) < args.min_review_stars:
                    counts['excluded_review_status'] += 1
                    continue
                pos = int(pos_text)
                start = pos - 1 - args.window // 2
                end = start + args.window
                if start < 0 or end > index[chrom][0]:
                    counts['excluded_chromosome_end'] += 1
                    continue
                if start // args.block_size != (end - 1) // args.block_size:
                    counts['excluded_block_boundary'] += 1
                    continue
                observed = fetch(fasta, index, chrom, pos - 1, 1)
                if observed != ref:
                    counts['excluded_reference_mismatch'] += 1
                    continue
                block = start // args.block_size
                split = block_split(args.seed, chrom, block, args.val_frac, args.test_frac)
                key = (chrom, pos, ref, alt)
                label = LABELS[significance]
                previous = variants.get(key)
                if previous is None:
                    variants[key] = (label, clinvar_id, review, split)
                elif previous[0] != label:
                    variants[key] = (-1, previous[1], previous[2], previous[3])
                if counts['vcf_records'] % 250000 == 0:
                    print(f"Scanned {counts['vcf_records']:,} VCF records", flush=True)
        counts['excluded_duplicate_label_conflict'] = sum(value[0] < 0 for value in variants.values())
        candidates = {split: 0 for split in ('train', 'val', 'test')}
        rows_paths = {split: temporary / f'{split}_candidates.jsonl' for split in candidates}
        from contextlib import ExitStack
        with ExitStack() as stack:
            handles = {split: stack.enter_context(path.open('w', encoding='utf-8'))
                       for split, path in rows_paths.items()}
            for (chrom, pos, ref, alt), (label, clinvar_id, review, split) in sorted(variants.items()):
                if label < 0:
                    continue
                handles[split].write(json.dumps([chrom, pos, ref, alt, label, clinvar_id, review]) + '\n')
                candidates[split] += 1
        del variants
        schema = Features({'ref_forward_sequence': Value('string'), 'alt_forward_sequence': Value('string'),
                           'chromosome': Value('string'), 'position': Value('int64'),
                           'label': Value('int64'), 'ref': Value('string'), 'alt': Value('string'),
                           'clinvar_id': Value('string'), 'review_status': Value('string')})
        datasets = {}
        for split in ('train', 'val', 'test'):
            datasets[split] = Dataset.from_generator(
                iter_dataset,
                gen_kwargs={'rows_path': str(rows_paths[split]), 'fasta_path': str(fasta_path),
                            'index': index, 'window': args.window,
                            'max_unknown_fraction': args.max_unknown_fraction},
                features=schema, cache_dir=str(temporary / 'hf_cache'))
            if not len(datasets[split]) or len(set(datasets[split]['label'])) != 2:
                raise ValueError(f'{split} is empty or lacks a label class; choose another seed/fraction')
            counts[f'{split}_rows'] = len(datasets[split])
            counts[f'{split}_excluded_ambiguous_window'] = candidates[split] - len(datasets[split])
            print(f'{split}: {len(datasets[split]):,} variants', flush=True)
        staged_output = temporary / 'dataset'
        DatasetDict(datasets).save_to_disk(str(staged_output))
        with open(args.vcf, 'rb') as source:
            source_sha256 = hashlib.file_digest(source, 'sha256').hexdigest()
        manifest = {'source_vcf': str(Path(args.vcf).expanduser().resolve()),
                    'source_vcf_sha256': source_sha256,
                    'reference_fasta': str(fasta_path), 'filters': vars(args), 'counts': dict(counts),
                    'split_protocol': 'Whole genomic blocks assigned by deterministic hash; windows crossing blocks removed; no cross-split nucleotide overlap'}
        (staged_output / 'preparation_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        staged_output.rename(output)
    print(f'Prepared dataset: {output}', flush=True)


if __name__ == '__main__':
    main()
