"""Matched base-only/annotation Hyena runs for eight-class SCREEN region classification."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             average_precision_score, roc_auc_score, confusion_matrix,
                             precision_score, recall_score)

from kmeans_context_data import chrom_name
from genome_token_data import prepare_genome, open_chromosomes
from genome_pretraining import pretrain_genome, make_optimizer, cosine_scheduler
from train_tokenized_hyena_rf import SmallJointHyena

CLASSES = ['PLS', 'pELS', 'dELS', 'CA-CTCF', 'CA-H3K4me3', 'CA-TF', 'CA', 'TF']


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


class ScreenHyena(SmallJointHyena):
    def __init__(self, args):
        super().__init__(max(args.length, args.pretrain_length), args.clusters,
                         args.d_model, args.n_layer, args.d_inner, args.token_mode,
                         pretraining_objective='causal_next_nucleotide')
        self.classifier = nn.Linear(2 * args.d_model, len(CLASSES))
        nn.init.normal_(self.classifier.weight, std=.02)
        nn.init.zeros_(self.classifier.bias)

    def region_logits(self, ids):
        hidden = self.encode(ids)
        valid = (ids >= 3).unsqueeze(-1)
        pooled = (hidden * valid).sum(1) / valid.sum(1).clamp(min=1)
        return self.classifier(pooled)


class ScreenWindows(Dataset):
    def __init__(self, frame, directory, manifest, length):
        self.chroms = frame.chromosome.to_numpy()
        self.starts = frame.window_start.to_numpy(dtype=np.int64)
        self.labels = frame.label.to_numpy(dtype=np.int64)
        self.directory, self.manifest, self.length = Path(directory), manifest, length
        self.arrays = {}

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        chrom = self.chroms[index]
        if chrom not in self.arrays:
            info = self.manifest['chromosomes'][chrom]
            self.arrays[chrom] = np.memmap(self.directory / info['file'], mode='r',
                                         dtype=np.uint16, shape=(info['length'],))
        start = self.starts[index]
        ids = np.array(self.arrays[chrom][start:start + self.length], dtype=np.int64)
        return torch.from_numpy(ids), int(self.labels[index])

    def __getstate__(self):
        state = self.__dict__.copy()
        state['arrays'] = {}
        return state


def read_regions(args):
    # SCREEN BED uses zero-based, half-open coordinates and the class in column 6.
    frame = pd.read_csv(args.screen_bed, sep='\t', header=None, usecols=[0, 1, 2, 4, 5],
                        names=['chromosome', 'start', 'end', 'anchor_id', 'region_id', 'class'])
    frame.chromosome = frame.chromosome.map(chrom_name)
    if not frame['class'].isin(CLASSES).all():
        raise ValueError(f'Unknown SCREEN classes: {sorted(set(frame["class"]) - set(CLASSES))}')
    if (frame.start < 0).any() or (frame.end <= frame.start).any():
        raise ValueError('Invalid BED coordinates')
    if frame.region_id.duplicated().any():
        raise ValueError('SCREEN BED contains duplicate region IDs')
    frame['label'] = frame['class'].map({name: i for i, name in enumerate(CLASSES)})
    frame['window_start'] = (frame.start + frame.end) // 2 - args.length // 2
    frame['split'] = 'train'
    frame.loc[frame.chromosome.isin(args.val_chromosomes), 'split'] = 'val'
    frame.loc[frame.chromosome.isin(args.test_chromosomes), 'split'] = 'test'
    return frame


def filter_regions(frame, directory, manifest, args):
    # Read only token-map validity, without loading a large matrix of sequences.
    arrays = open_chromosomes(directory, manifest['chromosomes'])
    keep = np.zeros(len(frame), dtype=bool)
    for chrom, group in frame.groupby('chromosome', sort=False):
        if chrom not in arrays:
            continue
        array = arrays[chrom]
        starts = group.window_start.to_numpy(dtype=np.int64)
        valid = (starts >= 0) & (starts + args.length <= len(array))
        indices = group.index.to_numpy()[valid]
        starts = starts[valid]
        prefix = np.empty(len(array) + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(array >= 3, dtype=np.int64, out=prefix[1:])
        good = prefix[starts + args.length] - prefix[starts] >= args.length * (1 - args.max_unknown_fraction)
        keep[indices[good]] = True
        del prefix
    print(f'SCREEN: retained {int(keep.sum()):,}/{len(frame):,} regions with valid reference windows', flush=True)
    return frame.loc[keep].reset_index(drop=True)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    labels, probabilities = [], []
    total_loss, count = 0., 0
    for ids, targets in loader:
        logits = model.region_logits(ids.to(device))
        total_loss += nn.functional.cross_entropy(logits, targets.to(device), reduction='sum').item()
        count += len(targets)
        labels.append(targets.numpy())
        probabilities.append(logits.softmax(-1).cpu().numpy())
    y, prob = np.concatenate(labels), np.concatenate(probabilities)
    predicted = prob.argmax(1)
    one_hot = np.eye(len(CLASSES), dtype=np.int8)[y]
    metrics = {'loss': total_loss / count, 'rows': count,
               'accuracy': float(accuracy_score(y, predicted)),
               'balanced_accuracy': float(balanced_accuracy_score(y, predicted)),
               'macro_f1': float(f1_score(y, predicted, labels=range(len(CLASSES)), average='macro', zero_division=0)),
               'macro_precision': float(precision_score(y, predicted, labels=range(len(CLASSES)), average='macro', zero_division=0)),
               'macro_recall': float(recall_score(y, predicted, labels=range(len(CLASSES)), average='macro', zero_division=0)),
               'macro_auprc': float(average_precision_score(one_hot, prob, average='macro')),
               'macro_auroc': float(roc_auc_score(one_hot, prob, average='macro')),
               'confusion_matrix': confusion_matrix(y, predicted, labels=range(len(CLASSES))).tolist(),
               'per_class': {name: {'rows': int((y == i).sum()),
                                   'precision': float(precision_score(y == i, predicted == i, zero_division=0)),
                                   'recall': float(recall_score(y == i, predicted == i, zero_division=0)),
                                   'f1': float(f1_score(y == i, predicted == i, zero_division=0)),
                                   'auroc': float(roc_auc_score(y == i, prob[:, i])),
                                   'auprc': float(average_precision_score(one_hot[:, i], prob[:, i]))}
                             for i, name in enumerate(CLASSES)}}
    return metrics, y, prob


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen_bed', required=True)
    parser.add_argument('--genome_path', required=True)
    parser.add_argument('--tokens_dir', default='')
    parser.add_argument('--token_mode', choices=['base_only', 'kmeans', 'vqvae'], required=True)
    parser.add_argument('--checkpoint_dir', required=True)
    parser.add_argument('--val_chromosomes', nargs='+', default=['8'])
    parser.add_argument('--test_chromosomes', nargs='+', default=['9'])
    parser.add_argument('--length', type=int, default=512)
    parser.add_argument('--clusters', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--n_layer', type=int, default=4)
    parser.add_argument('--d_inner', type=int, default=1024)
    parser.add_argument('--weight_decay', type=float, default=.1)
    parser.add_argument('--warmup_fraction', type=float, default=.1)
    parser.add_argument('--grad_clip', type=float, default=1.)
    parser.add_argument('--pretrain_epochs', type=int, default=1)
    parser.add_argument('--pretrain_steps', type=int, default=0)
    parser.add_argument('--pretrain_length', type=int, default=32768)
    parser.add_argument('--pretrain_batch_size', type=int, default=1)
    parser.add_argument('--pretrain_lr', type=float, default=6e-4)
    parser.add_argument('--grad_accum_steps', type=int, default=64)
    parser.add_argument('--pretrain_eval_every', type=int, default=1000)
    parser.add_argument('--pretrain_eval_windows', type=int, default=2048)
    parser.add_argument('--genome_block_size', type=int, default=1048576)
    parser.add_argument('--genome_val_frac', type=float, default=.01)
    parser.add_argument('--genome_test_frac', type=float, default=.01)
    parser.add_argument('--max_unknown_fraction', type=float, default=.1)
    parser.add_argument('--annotation_conflicts', choices=['missing', 'error'], default='missing')
    parser.add_argument('--prepare_only', action='store_true')
    args = parser.parse_args()
    args.val_chromosomes = list(map(chrom_name, args.val_chromosomes))
    args.test_chromosomes = list(map(chrom_name, args.test_chromosomes))
    if set(args.val_chromosomes) & set(args.test_chromosomes):
        parser.error('Validation and test chromosomes must be disjoint')
    if not (0 < args.length <= args.pretrain_length <= 32768 and args.genome_block_size > args.pretrain_length):
        parser.error('Require 0 < length <= pretrain_length <= 32768 and larger genome blocks')
    if (min(args.batch_size, args.pretrain_batch_size, args.epochs, args.patience, args.pretrain_epochs,
            args.grad_accum_steps, args.pretrain_eval_every, args.lr, args.pretrain_lr, args.grad_clip,
            args.d_model, args.n_layer, args.d_inner) <= 0 or not 1 <= args.clusters <= 16000
            or args.num_workers < 0 or args.seed < 0 or args.pretrain_steps < 0 or args.pretrain_eval_windows < 0
            or not 0 <= args.max_unknown_fraction < 1 or not 0 < args.warmup_fraction < 1
            or args.weight_decay < 0 or min(args.genome_val_frac, args.genome_test_frac) <= 0
            or args.genome_val_frac + args.genome_test_frac >= 1):
        parser.error('Invalid training parameters')
    return args


def main():
    args = parse_args()
    output = Path(args.checkpoint_dir).expanduser()
    # Each invocation owns a new directory. Even an empty existing directory is refused.
    output.mkdir(parents=True, exist_ok=False)
    frame = read_regions(args)
    # Exclude entire downstream validation/test chromosomes from genome pretraining.
    # prepare_genome expects one-based, half-open exclusion coordinates.
    exclusions = {split: pd.DataFrame({'chromosome': chroms, 'start': 1, 'end': 10**12})
                  for split, chroms in [('val', args.val_chromosomes), ('test', args.test_chromosomes)]}
    genome_dir = output / 'genome_data'
    manifest = prepare_genome(args, exclusions, genome_dir)
    frame = filter_regions(frame, genome_dir, manifest, args)
    parts = {split: frame.loc[frame.split == split].reset_index(drop=True) for split in ['train', 'val', 'test']}
    for split, part in parts.items():
        counts = np.bincount(part.label.to_numpy(dtype=int), minlength=len(CLASSES))
        if (counts == 0).any():
            raise ValueError(f'{split} must contain every class; counts={counts.tolist()}')
    frame.to_parquet(output / 'screen_windows.parquet', index=False)
    splits = {split: {'rows': len(part), 'class_counts': part['class'].value_counts().to_dict(),
                      'regions_sha256': hashlib.sha256('\n'.join(part.region_id).encode()).hexdigest()}
              for split, part in parts.items()}
    dump(output / 'split_manifest.json', {'classes': CLASSES, 'splits': splits,
         'coordinates': 'zero-based half-open BED; fixed centered windows',
         'genome_pretraining_excluded_chromosomes': args.val_chromosomes + args.test_chromosomes})
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    model = ScreenHyena(args).to(args.device)
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode()); digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    dump(output / 'training_config.json', {'args': vars(args), 'model_config': model.config,
         'classes': CLASSES, 'initial_state_sha256': digest.hexdigest(),
         'caution': 'Existing annotation codebooks used random chunk splits; their held-out chromosome independence is not established. Causal safety of annotation sources also needs audit.'})
    print(f'SCREEN splits: {splits}', flush=True)
    if args.prepare_only:
        return
    genome_metrics = pretrain_genome(model, genome_dir, manifest, args, output)
    loaders = {split: DataLoader(ScreenWindows(part, genome_dir, manifest, args.length),
                                batch_size=args.batch_size, shuffle=split == 'train',
                                num_workers=args.num_workers,
                                generator=torch.Generator().manual_seed(args.seed))
               for split, part in parts.items()}
    counts = np.bincount(parts['train'].label, minlength=len(CLASSES))
    weights = torch.tensor(len(parts['train']) / (len(CLASSES) * counts), dtype=torch.float32, device=args.device)
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    scheduler = cosine_scheduler(optimizer, args.epochs * len(loaders['train']), args.warmup_fraction)
    best, stale, history = -1., 0, []
    for epoch in range(args.epochs):
        model.train()
        total, denominator = 0., 0.
        for step, (ids, targets) in enumerate(loaders['train']):
            optimizer.zero_grad(set_to_none=True)
            targets = targets.to(args.device)
            logits = model.region_logits(ids.to(args.device))
            loss_sum = nn.functional.cross_entropy(logits, targets, weight=weights, reduction='sum')
            scale = weights[targets].sum()
            loss = loss_sum / scale
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite SCREEN training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step(); scheduler.step()
            total += loss_sum.item(); denominator += scale.item()
            if step % 1000 == 0:
                print(f'SCREEN epoch {epoch+1}/{args.epochs} batch {step}/{len(loaders["train"])} loss={loss.item():.5f}', flush=True)
        metrics, _, _ = evaluate(model, loaders['val'], args.device)
        history.append({'epoch': epoch + 1, 'train_weighted_loss': total / denominator, 'validation': metrics})
        dump(output / 'screen_history.json', history)
        print(f'SCREEN epoch {epoch+1}: val macro AP={metrics["macro_auprc"]:.5f}, macro F1={metrics["macro_f1"]:.5f}', flush=True)
        if metrics['macro_auprc'] > best:
            best, stale = metrics['macro_auprc'], 0
            torch.save({'state_dict': model.state_dict(), 'model_config': model.config, 'classes': CLASSES,
                        'args': vars(args), 'epoch': epoch + 1, 'validation': metrics,
                        'selection': 'maximum validation macro one-vs-rest average precision'}, output / 'screen_best.pt')
        else:
            stale += 1
        if stale >= args.patience:
            break
    checkpoint = torch.load(output / 'screen_best.pt', map_location=args.device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    test_metrics, y, prob = evaluate(model, loaders['test'], args.device)
    dump(output / 'screen_results.json', {'test': test_metrics, 'classes': CLASSES,
         'best_epoch': checkpoint['epoch'], 'best_validation': checkpoint['validation'],
         'genome_pretraining': genome_metrics})
    predictions = parts['test'][['region_id', 'chromosome', 'start', 'end', 'class']].copy()
    for index, name in enumerate(CLASSES):
        predictions[f'prob_{name}'] = prob[:, index]
    predictions.to_parquet(output / 'screen_test_predictions.parquet', index=False)
    print(f'SCREEN test results: {test_metrics}', flush=True)


if __name__ == '__main__':
    main()
