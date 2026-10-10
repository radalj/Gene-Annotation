#!/usr/bin/env python3
"""Compare tokenized Hyena nucleotide predictions at JASPAR motif occurrences.

Uses causal next-nucleotide predictions for genome-pretrained checkpoints,
or fixed, fully masked reference tokens for legacy masked-LM checkpoints. Model
imports are lazy so motif scanning and metric utilities only require NumPy.
See MOTIF_EVALUATION.md for the protocol, assumptions, and cluster commands.
"""
import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


@dataclass
class Motif:
    identifier: str
    name: str
    probabilities: np.ndarray  # (width, A/C/G/T)

    @property
    def weights(self):
        return np.log2(self.probabilities / .25)

    @property
    def information(self):
        return (self.probabilities * self.weights).sum(axis=1)


def read_jaspar(path, pseudocount=.5):
    """Read labeled JASPAR PFMs; pseudocount is added to each base count."""
    motifs, header, rows = [], None, {}

    def finish():
        if header is None:
            return
        if set(rows) != set('ACGT') or len({len(v) for v in rows.values()}) != 1:
            raise ValueError(f'{header[0]}: expected four equal-length A/C/G/T rows')
        counts = np.array([rows[b] for b in 'ACGT'], dtype=float).T
        if not counts.size or not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError(f'{header[0]}: invalid motif counts')
        probabilities = counts + pseudocount
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        if np.ptp(np.log2(probabilities / .25), axis=1).sum() <= 1e-12:
            raise ValueError(f'{header[0]}: motif has no sequence preference')
        motifs.append(Motif(header[0], header[1], probabilities))

    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('>'):
            finish()
            fields = line[1:].split(maxsplit=1)
            if not fields:
                raise ValueError(f'Line {number}: empty motif header')
            header = (fields[0], fields[1] if len(fields) == 2 else fields[0])
            rows = {}
        else:
            fields = line.replace('[', ' ').replace(']', ' ').split()
            if header is None or fields[0] not in 'ACGT' or len(fields[0]) != 1:
                raise ValueError(f'Line {number}: use labeled JASPAR format')
            if fields[0] in rows:
                raise ValueError(f'Line {number}: duplicate base row')
            rows[fields[0]] = [float(x) for x in fields[1:]]
    finish()
    if not motifs or len({m.identifier for m in motifs}) != len(motifs):
        raise ValueError('Motif file is empty or contains duplicate identifiers')
    return motifs


def decode_tokens(ids, clusters):
    ids = np.asarray(ids, dtype=np.int64)
    if ((ids < 0) | (ids >= 3 + 4 * (clusters + 1))).any():
        raise ValueError('Token IDs are outside the checkpoint vocabulary')
    return np.where(ids >= 3, (ids - 3) // (clusters + 1), -1)


def scan_motif(bases, motif, threshold=.85, core_bits=1.):
    """Return union masks and (start, strand) hits; coordinates are zero-based.

    Relative PWM score = (score - minimum) / (maximum - minimum), using a
    uniform background. Ambiguous/padded bases cannot produce a hit.
    """
    width = len(motif.probabilities)
    mask, core = np.zeros(len(bases), bool), np.zeros(len(bases), bool)
    hits = []
    if width > len(bases):
        return mask, core, hits
    windows = np.lib.stride_tricks.sliding_window_view(bases, width)
    valid = (windows >= 0).all(axis=1)
    safe = np.maximum(windows, 0)
    for strand, weights, information in (
        ('+', motif.weights, motif.information),
        ('-', motif.weights[::-1, ::-1], motif.information[::-1]),
    ):
        lower, upper = weights.min(axis=1).sum(), weights.max(axis=1).sum()
        scores = weights[np.arange(width), safe].sum(axis=1)
        starts = np.flatnonzero(valid & (scores >= lower + threshold * (upper - lower)))
        core_offsets = np.flatnonzero(information >= core_bits)
        for start in starts:
            mask[start:start + width] = True
            core[start + core_offsets] = True
            hits.append((int(start), strand))
    return mask, core, hits


def matched_controls(bases, selected, motif_mask, seed, gc_radius=25):
    """Match masked motif/background positions within each row by true base
    and local GC quintile. No replacement; discard excess in either stratum.
    Ambiguous bases are excluded from the local GC denominator.
    """
    valid = bases >= 0
    kernel = np.ones(2 * gc_radius + 1)
    # np.convolve(mode='same') is too long if the sequence is shorter than kernel.
    gc = np.convolve(np.isin(bases, [1, 2]), kernel, 'full')[gc_radius:gc_radius + len(bases)]
    count = np.convolve(valid, kernel, 'full')[gc_radius:gc_radius + len(bases)]
    bins = np.minimum((5 * gc / np.maximum(count, 1)).astype(int), 4)
    inside, outside = np.zeros(len(bases), bool), np.zeros(len(bases), bool)
    rng = np.random.default_rng(seed)
    for base in range(4):
        for gc_bin in range(5):
            pool = selected & (bases == base) & (bins == gc_bin)
            a, b = np.flatnonzero(pool & motif_mask), np.flatnonzero(pool & ~motif_mask)
            n = min(len(a), len(b))
            if n:
                inside[rng.choice(a, n, replace=False)] = True
                outside[rng.choice(b, n, replace=False)] = True
    return inside, outside


def sufficient_stats(truth, log_probs, selection):
    """16 confusion cells, summed negative log likelihood, summed P(true)."""
    y, lp = truth[selection], log_probs[selection]
    if not len(y):
        return np.zeros(18)
    true_lp = lp[np.arange(len(y)), y]
    return np.r_[np.bincount(4 * y + lp.argmax(axis=1), minlength=16),
                 -true_lp.sum(), np.exp(true_lp).sum()]


def summarize(stats):
    total = np.asarray(stats).reshape(-1, 18).sum(axis=0)
    confusion = total[:16].reshape(4, 4)
    n = int(confusion.sum())
    if not n:
        return dict(n=0, accuracy=None, macro_f1=None, nll=None, true_probability=None)
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * confusion.diagonal(), denominator,
                   out=np.zeros(4), where=denominator > 0)
    return dict(n=n, accuracy=float(confusion.trace() / n), macro_f1=float(f1.mean()),
                nll=float(total[16] / n), true_probability=float(total[17] / n))


def contrast(candidate, baseline, metric, matched=False):
    """Positive always means better; matched tests motif-specific improvement."""
    sign = -1 if metric == 'nll' else 1
    groups = ['matched_motif', 'matched_background'] if matched else ['motif', 'overall']
    values = {}
    for group in groups:
        a, b = summarize(candidate[group])[metric], summarize(baseline[group])[metric]
        values[group] = None if a is None or b is None else sign * (a - b)
    if matched:
        return (None if any(v is None for v in values.values()) else
                values['matched_motif'] - values['matched_background'])
    return values


def paired_comparison(candidate, baseline, repeats, seed):
    """Resample paired units, keeping motif/control predictions together."""
    result = {}
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(candidate['overall']), size=(repeats, len(candidate['overall'])))
    for metric in ('accuracy', 'nll', 'true_probability'):
        deltas = contrast(candidate, baseline, metric)
        deltas['motif_specific_gain'] = contrast(candidate, baseline, metric, matched=True)
        distributions = {key: [] for key in deltas}
        for index in indices:
            a = {g: v[index] for g, v in candidate.items() if g in
                 ('overall', 'motif', 'matched_motif', 'matched_background')}
            b = {g: v[index] for g, v in baseline.items() if g in a}
            sample = contrast(a, b, metric)
            sample['motif_specific_gain'] = contrast(a, b, metric, matched=True)
            for key, value in sample.items():
                if value is not None:
                    distributions[key].append(value)
        result[metric] = {
            key: {'gain': value,
                  'paired_bootstrap_95ci': (np.quantile(distributions[key], [.025, .975]).tolist()
                                            if distributions[key] else None),
                  'valid_bootstrap_replicates': len(distributions[key])}
            for key, value in deltas.items()
        }
    return result


def overlap_blocks(chromosomes, starts, ends):
    """Keep connected, overlapping genomic windows in the same bootstrap unit."""
    blocks = np.empty(len(starts), dtype=int)
    block, last_chromosome, last_end = -1, None, -1
    for i in sorted(range(len(starts)), key=lambda j: (str(chromosomes[j]), starts[j])):
        chrom = str(chromosomes[i])
        if chrom != last_chromosome or starts[i] >= last_end:
            block += 1
            last_end = ends[i]
        else:
            last_end = max(last_end, ends[i])
        blocks[i], last_chromosome = block, chrom
    return blocks


def aggregate_blocks(stats, blocks):
    aggregated = {}
    for group, values in stats.items():
        total = np.zeros((int(blocks.max()) + 1, 18))
        np.add.at(total, blocks, values)
        aggregated[group] = total
    return aggregated


def language_checkpoint(path):
    for name in ('pretrain_best.pt', 'mlm_best.pt'):
        candidate = path / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'{path}: missing pretrain_best.pt (or legacy mlm_best.pt)')


def load_run(spec, split, limit):
    name, separator, raw_path = spec.partition('=')
    if not separator or not name:
        raise ValueError('--run must have the form NAME=/path/to/checkpoint_directory')
    path = Path(raw_path).expanduser()
    required = [language_checkpoint(path), path / 'data' / f'{split}_tokens.npy',
                path / 'data' / 'manifest.json']
    for file in required:
        if not file.is_file():
            raise FileNotFoundError(f'Missing {file}; run where trained weights and prepared tokens are stored')
    manifest = json.loads(required[2].read_text())
    ids = np.load(required[1], mmap_mode='r')
    if ids.ndim != 3 or ids.shape[1] != 2 or not len(ids):
        raise ValueError(f'{required[1]}: expected nonempty (rows, 2 alleles, length)')
    rows = manifest['splits'][split]['source_rows']
    if len(rows) != len(ids):
        raise ValueError(f'{name}: manifest and token row counts disagree')
    n = min(len(ids), limit) if limit else len(ids)
    return name, path, manifest, ids[:n], rows[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', action='append', required=True, help='NAME=checkpoint_directory; repeat for each model')
    ap.add_argument('--baseline', default='base_only', help='Name supplied through --run')
    ap.add_argument('--motifs', required=True, help='Curated motifs in labeled JASPAR PFM format')
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--split', choices=['test', 'val'], default='test')
    ap.add_argument('--relative_threshold', type=float, default=.85)
    ap.add_argument('--core_bits', type=float, default=1.)
    ap.add_argument('--pseudocount', type=float, default=.5)
    ap.add_argument('--mask_rate', type=float, default=.15)
    ap.add_argument('--seed', type=int, default=200042, help='Matches training test masks: training seed + 200000')
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--dataset_dir', help='Original GLRB DatasetDict; groups overlapping genomic windows for bootstrap CIs')
    ap.add_argument('--max_windows', type=int, default=0, help='First N rows; 0 means all (use only for smoke runs)')
    args = ap.parse_args()
    if not 0 < args.relative_threshold <= 1 or not 0 < args.mask_rate <= 1:
        ap.error('Threshold and mask_rate must be in (0, 1]')
    if (not np.isfinite([args.pseudocount, args.core_bits]).all() or
            args.pseudocount <= 0 or args.core_bits < 0 or args.batch_size < 1 or
            args.bootstrap < 0 or args.max_windows < 0 or args.seed < 0):
        ap.error('Invalid pseudocount, core_bits, batch_size, bootstrap, max_windows, or seed')
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        ap.error('Use an empty output_dir to protect existing results')
    motifs = read_jaspar(args.motifs, args.pseudocount)
    runs = [load_run(spec, args.split, args.max_windows) for spec in args.run]
    names = [r[0] for r in runs]
    if len(set(names)) != len(names) or args.baseline not in names:
        ap.error('Run names must be unique and include --baseline')
    _, _, manifest, reference, source_rows = runs[0]
    bases = decode_tokens(reference[:, 0], manifest['clusters_per_base'])
    for name, _, other_manifest, ids, rows in runs[1:]:
        other = decode_tokens(ids[:, 0], other_manifest['clusters_per_base'])
        if rows != source_rows or not np.array_equal(bases, other):
            raise ValueError(f'{name}: reference sequences/row identities differ; paired comparison is invalid')

    # Import the exact model and corruption routine used in the training script.
    import torch
    from train_tokenized_hyena_rf import SmallJointHyena, corrupt_tokens
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use --device cpu or a GPU allocation')
    torch.manual_seed(args.seed)
    objectives = set()
    for _, path, _, _, _ in runs:
        checkpoint = torch.load(language_checkpoint(path), map_location='cpu', weights_only=True)
        objectives.add(checkpoint['model_config'].get('pretraining_objective', 'masked_nucleotide'))
        del checkpoint
    if len(objectives) != 1:
        raise ValueError('Compare models trained with the same nucleotide objective; causal and masked scores differ')
    objective = objectives.pop()
    causal = objective == 'causal_next_nucleotide'
    if causal:
        masks = bases >= 0
        masks[:, 0] = False  # No preceding token inside this window.
    else:
        masks = []
        for i, ids in enumerate(reference[:, 0]):
            _, labels = corrupt_tokens(torch.tensor(np.array(ids), dtype=torch.long),
                                       manifest['clusters_per_base'], args.mask_rate,
                                       torch.Generator().manual_seed(args.seed + i), training=False)
            masks.append(labels.numpy() != -100)
        masks = np.stack(masks)
    n, length = bases.shape
    blocks = np.arange(n)
    bootstrap_unit = 'window (overlap dependence is not accounted for)'
    if args.dataset_dir:
        from datasets import load_from_disk
        from kmeans_context_data import base_codes, chrom_name
        dataset = load_from_disk(str(Path(args.dataset_dir).expanduser()))
        source_split = 'test' if args.split == 'test' else 'train'
        frame = dataset[source_split].select(source_rows).select_columns(
            ['chromosome', 'position', 'ref_forward_sequence']).to_pandas()
        for i, sequence in enumerate(frame.ref_forward_sequence):
            if not np.array_equal(base_codes(sequence), bases[i]):
                raise ValueError('Original dataset does not match the prepared token sequences')
        starts = frame.position.to_numpy(dtype=np.int64) - length // 2
        blocks = overlap_blocks(frame.chromosome.map(chrom_name).tolist(), starts, starts + length)
        bootstrap_unit = 'connected component of overlapping genomic windows'
    groups = {key: np.zeros((n, length), bool) for key in
              ('motif', 'core', 'matched_motif', 'matched_background')}
    motif_selections, hit_counts = {}, {}
    for motif in motifs:
        selection = np.zeros((n, length), bool)
        hits_total = 0
        for i, sequence in enumerate(bases):
            mask, core, hits = scan_motif(sequence, motif, args.relative_threshold, args.core_bits)
            selection[i] = mask & masks[i]
            groups['motif'][i] |= mask
            groups['core'][i] |= core
            hits_total += len(hits)
        motif_selections[motif.identifier] = selection
        hit_counts[motif.identifier] = hits_total
        print(f'{motif.identifier} {motif.name}: {hits_total} strand-specific hits', flush=True)
    if not groups['motif'].any():
        raise ValueError('No motif hits; check motif choice and threshold')
    for i in range(n):
        a, b = matched_controls(bases[i], masks[i], groups['motif'][i], args.seed + i)
        groups['matched_motif'][i], groups['matched_background'][i] = a, b
    groups['background'] = ~groups['motif'] & (bases >= 0)
    groups['overall'] = masks.copy()
    groups = {key: value & masks for key, value in groups.items()}
    groups.update({f'motif:{key}': value for key, value in motif_selections.items()})
    output.mkdir(parents=True, exist_ok=True)
    all_stats, model_reports = {}, {}
    for name, path, run_manifest, ids, _ in runs:
        checkpoint = torch.load(language_checkpoint(path), map_location='cpu', weights_only=True)
        config = checkpoint['model_config']
        if config['clusters'] != run_manifest['clusters_per_base'] or config['length'] < length:
            raise ValueError(f'{name}: checkpoint configuration disagrees with token data')
        model = SmallJointHyena(**config).to(args.device)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        stats = {key: np.zeros((n, 18)) for key in groups}
        with torch.inference_mode():
            for start in range(0, n, args.batch_size):
                end = min(start + args.batch_size, n)
                inputs = torch.tensor(np.array(ids[start:end, 0]), dtype=torch.long)
                if causal:
                    lp = np.zeros((end - start, length, 4), dtype=np.float32)
                    lp[:, 1:] = model.next_token_logits(inputs[:, :-1].to(args.device)).float().log_softmax(-1).cpu().numpy()
                else:
                    inputs[torch.from_numpy(masks[start:end])] = 1  # Entire base/cluster pair hidden.
                    lp = model.masked_logits(inputs.to(args.device)).float().log_softmax(-1).cpu().numpy()
                if not np.isfinite(lp).all():
                    raise RuntimeError(f'{name}: nonfinite model probabilities')
                for offset, i in enumerate(range(start, end)):
                    for key, selection in groups.items():
                        stats[key][i] = sufficient_stats(bases[i], lp[offset], selection[i])
                if start % (args.batch_size * 25) == 0:
                    print(f'{name}: {end}/{n} windows', flush=True)
        all_stats[name] = stats
        model_reports[name] = {key: summarize(value) for key, value in stats.items()}
        # Save enough data to audit uncertainty without storing huge probability tensors.
        np.savez_compressed(output / f'window_stats_{names.index(name)}.npz', **stats)
        del model, checkpoint
        if args.device.startswith('cuda'):
            torch.cuda.empty_cache()
    block_stats = {name: aggregate_blocks(stats, blocks) for name, stats in all_stats.items()}
    comparisons = {name: paired_comparison(stats, block_stats[args.baseline], args.bootstrap, args.seed)
                   for name, stats in block_stats.items() if name != args.baseline}
    report = {
        'protocol': vars(args),
        'prediction_objective': objective,
        'motif_file_sha256': hashlib.sha256(Path(args.motifs).read_bytes()).hexdigest(),
        'n_windows': n, 'source_rows': source_rows,
        'bootstrap_unit': bootstrap_unit, 'n_bootstrap_units': int(blocks.max()) + 1,
        'motifs': [{'id': m.identifier, 'name': m.name, 'width': len(m.probabilities),
                    'strand_specific_hits': hit_counts[m.identifier]} for m in motifs],
        'models': model_reports, 'comparisons_to_baseline': comparisons,
        'notes': [
            'Positive gain means improvement, including NLL where baseline minus candidate is used.',
            'Motif-specific gain = improvement on matched motif positions minus improvement on matched background.',
            'Controls match true base and local GC quintile within the same window, without replacement.',
            'Union motif metrics count each position once; different per-motif rows may overlap.',
            'Motif hits are sequence predictions, not evidence of in vivo binding.',
            'Bootstrap resamples paired units specified by bootstrap_unit; CIs are exploratory.',
            'Per-motif results are descriptive; no multiple-testing adjusted significance is reported.',
            'Nucleotide prediction at motif occurrences does not establish motif generation or a causal mechanism.',
            'Unmasked annotation tokens may carry contextual information; results compare full input representations.',
        ],
    }
    (output / 'motif_metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    with (output / 'motif_metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['model', 'group', 'n', 'accuracy', 'macro_f1', 'nll', 'true_probability'])
        writer.writeheader()
        for name, metrics in model_reports.items():
            for group, values in metrics.items():
                writer.writerow(dict(model=name, group=group, **values))
    print(json.dumps(comparisons, indent=2), flush=True)
    print(f'Report: {output / "motif_metrics.json"}', flush=True)


if __name__ == '__main__':
    main()
