#!/usr/bin/env python3
"""Scratch HyenaDNA genome pretraining and ClinVar variant classification.

The genome cache is FASTA-derived; its compact disk codes are converted to
single-character DNA IDs immediately before the backbone embedding layer.
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from binary_metrics import ranking_metrics
from genome_pretraining import make_optimizer, cosine_scheduler, pretrain_genome
from genome_token_data import prepare_clinvar, prepare_genome
from kmeans_context_data import read_windows, split_windows
from standalone_hyenadna import HyenaDNAModel


PAD, A, C, G, T, N, SEP = range(7)
DNA_IDS = {'A': A, 'C': C, 'G': G, 'T': T, 'N': N}
COMPLEMENT = torch.tensor([PAD, T, G, C, A, N, SEP], dtype=torch.long)


def disk_to_dna(ids):
    """Convert the existing base-only FASTA cache (3,5,7,9,2) to DNA IDs."""
    if torch.any((ids != 2) & ~((ids >= 3) & (ids <= 9) & (ids % 2 == 1))):
        raise ValueError('Expected base-only FASTA codes; annotation tokens are unsupported')
    return torch.where(ids == 2, N, (ids - 3) // 2 + 1).long()


class ClinVarPairs(Dataset):
    def __init__(self, directory, split, context_length, rc_aug=False, seed=42):
        directory = Path(directory)
        self.ids = np.load(directory / f'{split}_tokens.npy', mmap_mode='r')
        self.labels = np.load(directory / f'{split}_labels.npy')
        if context_length > self.ids.shape[-1] or context_length < 1:
            raise ValueError('Context length must fit within the centered ClinVar windows')
        self.start = self.ids.shape[-1] // 2 - context_length // 2
        self.length = context_length
        self.rc_aug = rc_aug and split == 'train'
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        ids = disk_to_dna(torch.from_numpy(np.array(
            self.ids[index, :, self.start:self.start + self.length], dtype=np.int64)))
        if self.rc_aug:
            # Deterministic per row/epoch, even with multiple loader workers.
            if random.Random(self.seed + self.epoch * len(self) + index).random() < .5:
                ids = COMPLEMENT[ids.flip(-1)]
        return ids, int(self.labels[index])


class ScratchHyenaDNA(nn.Module):
    def __init__(self, max_length=32768, d_model=256, n_layer=4, d_inner=1024,
                 pooling='mean', num_classes=2):
        super().__init__()
        self.config = dict(max_length=max_length, d_model=d_model, n_layer=n_layer,
                           d_inner=d_inner, pooling=pooling, num_classes=num_classes,
                           clusters=1,
                           tokenizer={'PAD': PAD, 'A': A, 'C': C, 'G': G, 'T': T,
                                      'N': N, 'SEP': SEP})
        self.backbone = HyenaDNAModel(
            d_model=d_model, n_layer=n_layer, d_inner=d_inner, vocab_size=7,
            use_head=False, pad_vocab_size_multiple=8, residual_in_fp32=True,
            layer=dict(l_max=max_length, emb_dim=5, filter_order=64,
                       local_order=3, modulate=True, w=10, lr=6e-4,
                       wd=0., lr_pos_emb=0.),
        )
        self.nucleotide_head = nn.Linear(d_model, 4)
        self.classifier = nn.Linear(3 * d_model, num_classes)
        self.soft_prompt = None

    def enable_soft_prompt(self, length):
        if length < 1:
            raise ValueError('Soft prompting needs at least one prompt token')
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        for parameter in self.nucleotide_head.parameters():
            parameter.requires_grad_(False)
        prompt = torch.empty(length, self.config['d_model'],
                             device=self.classifier.weight.device)
        nn.init.normal_(prompt, std=.02)
        self.soft_prompt = nn.Parameter(prompt)

    def _with_prompt(self, ids):
        if self.soft_prompt is None:
            return self.backbone(ids)
        if ids.shape[1] + len(self.soft_prompt) > self.config['max_length']:
            raise ValueError('DNA plus soft prompt exceeds Hyena context length')
        core = self.backbone.backbone
        embedded = core.embeddings(ids)
        hidden = torch.cat((self.soft_prompt.unsqueeze(0).expand(len(ids), -1, -1),
                            embedded), dim=1)
        residual = None
        for layer in core.layers:
            hidden, residual = layer(hidden, residual)
        dropped = core.drop_f(hidden)
        residual = dropped + residual if residual is not None else dropped
        return core.ln_f(residual.to(core.ln_f.weight.dtype))

    def next_token_logits(self, disk_ids):
        # pretrain_genome supplies input positions 0..L-1, with next-base targets.
        return self.nucleotide_head(self.backbone(disk_to_dna(disk_ids)))

    def variant_features(self, ids):
        batch, alleles, length = ids.shape
        if length + (0 if self.soft_prompt is None else len(self.soft_prompt)) > self.config['max_length']:
            raise ValueError('Variant sequence plus prompt exceeds Hyena context length')
        hidden = self._with_prompt(ids.reshape(batch * alleles, length))
        # For mean pooling, exclude learned prompt vectors and any padding.
        dna_hidden = hidden[:, -length:]
        if self.config['pooling'] == 'last':
            last = (ids.reshape(batch * alleles, length) != PAD).sum(1).clamp(min=1) - 1
            pooled = dna_hidden[torch.arange(len(dna_hidden), device=ids.device), last]
        else:
            mask = (ids.reshape(batch * alleles, length) != PAD).unsqueeze(-1)
            pooled = (dna_hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        ref, alt = pooled.reshape(batch, alleles, -1).unbind(1)
        return torch.cat((ref, alt, alt - ref), dim=-1)

    def variant_logits(self, ids):
        return self.classifier(self.variant_features(ids))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    labels, probabilities = [], []
    for ids, target in loader:
        logits = model.variant_logits(ids.to(device))
        labels.extend(target.tolist())
        probabilities.extend(logits.softmax(-1)[:, 1].cpu().tolist())
    return np.asarray(labels), np.asarray(probabilities)


def train_classifier(model, loaders, args, output):
    if args.mode == 'prompt':
        model.enable_soft_prompt(args.prompt_tokens)
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    scheduler = cosine_scheduler(optimizer, args.epochs * len(loaders['train']), args.warmup_fraction)
    counts = np.bincount(loaders['train'].dataset.labels, minlength=2)
    if np.any(counts == 0):
        raise ValueError('Both ClinVar classes are required in training')
    weights = torch.tensor(len(loaders['train'].dataset) / (2 * counts),
                           dtype=torch.float32, device=args.device)
    best, stale, history = -math.inf, 0, []
    for epoch in range(args.epochs):
        loaders['train'].dataset.epoch = epoch
        model.train()
        if args.mode == 'prompt':
            model.backbone.eval()  # frozen backbone dropout must stay disabled
        losses, seen = 0., 0
        for ids, target in loaders['train']:
            ids, target = ids.to(args.device), target.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model.variant_logits(ids), target, weight=weights)
            loss.backward()
            nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), args.grad_clip)
            optimizer.step()
            scheduler.step()
            losses += loss.item() * len(target)
            seen += len(target)
        truth, probability = predict(model, loaders['val'], args.device)
        metrics = ranking_metrics(truth, probability)
        entry = dict(epoch=epoch + 1, train_loss=losses / seen, **{f'val_{k}': v for k, v in metrics.items()})
        history.append(entry)
        (output / 'clinvar_history.json').write_text(json.dumps(history, indent=2) + '\n')
        print(f'ClinVar {args.mode}: {entry}', flush=True)
        if metrics['auprc'] is not None and metrics['auprc'] > best:
            best, stale = metrics['auprc'], 0
            torch.save({'state_dict': model.state_dict(), 'model_config': model.config,
                        'mode': args.mode, 'prompt_tokens': args.prompt_tokens}, output / 'clinvar_best.pt')
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(torch.load(output / 'clinvar_best.pt', map_location=args.device,
                                     weights_only=True)['state_dict'])


@torch.no_grad()
def extract_features(model, loader, device):
    model.eval()
    features, labels = [], []
    for ids, target in loader:
        features.append(model.variant_features(ids.to(device)).cpu().numpy())
        labels.append(target.numpy())
    return np.concatenate(features), np.concatenate(labels)


def run_probe(model, loaders, args, output):
    try:
        from xgboost import XGBClassifier
        import joblib
    except ImportError as exc:
        raise RuntimeError('Frozen probe mode requires xgboost and joblib') from exc
    arrays = {split: extract_features(model, loader, args.device)
              for split, loader in loaders.items()}
    x_train, y_train = arrays['train']
    counts = np.bincount(y_train, minlength=2)
    probe = XGBClassifier(n_estimators=args.probe_trees, max_depth=4, learning_rate=.05,
                          subsample=.8, colsample_bytree=.8, tree_method='hist',
                          eval_metric='logloss', random_state=args.seed,
                          scale_pos_weight=float(counts[0] / counts[1]), n_jobs=args.num_workers or 1)
    probe.fit(x_train, y_train)
    joblib.dump(probe, output / 'xgboost_probe.joblib')
    return {split: ranking_metrics(y, probe.predict_proba(x)[:, 1])
            for split, (x, y) in arrays.items() if split != 'train'}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset_dir', required=True)
    ap.add_argument('--genome_path', required=True)
    ap.add_argument('--checkpoint_dir', required=True)
    ap.add_argument('--genome_cache', default='')
    ap.add_argument('--pretrain_checkpoint', default='', help='Own scratch-pretrained checkpoint; skips genome pretraining')
    ap.add_argument('--mode', choices=('finetune', 'prompt', 'probe'), default='finetune')
    ap.add_argument('--context_length', type=int, default=2048)
    ap.add_argument('--pooling', choices=('auto', 'mean', 'last'), default='auto')
    ap.add_argument('--rc_aug', action='store_true')
    ap.add_argument('--prompt_tokens', type=int, default=100)
    ap.add_argument('--max_length', type=int, default=32768)
    ap.add_argument('--d_model', type=int, default=256)
    ap.add_argument('--n_layer', type=int, default=4)
    ap.add_argument('--d_inner', type=int, default=1024)
    ap.add_argument('--pretrain_length', type=int, default=32768)
    ap.add_argument('--pretrain_epochs', type=int, default=1)
    ap.add_argument('--pretrain_steps', type=int, default=0)
    ap.add_argument('--pretrain_batch_size', type=int, default=1)
    ap.add_argument('--pretrain_lr', type=float, default=6e-4)
    ap.add_argument('--pretrain_eval_every', type=int, default=1000)
    ap.add_argument('--pretrain_eval_windows', type=int, default=2048)
    ap.add_argument('--grad_accum_steps', type=int, default=64)
    ap.add_argument('--genome_block_size', type=int, default=1048576)
    ap.add_argument('--genome_val_frac', type=float, default=.01)
    ap.add_argument('--genome_test_frac', type=float, default=.01)
    ap.add_argument('--max_unknown_fraction', type=float, default=.1)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--weight_decay', type=float, default=.1)
    ap.add_argument('--warmup_fraction', type=float, default=.1)
    ap.add_argument('--grad_clip', type=float, default=1.)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--probe_trees', type=int, default=300)
    ap.add_argument('--val_frac', type=float, default=.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--num_workers', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pretrain_only', action='store_true')
    args = ap.parse_args()
    if (min(args.context_length, args.max_length, args.d_model,
            args.n_layer, args.d_inner, args.pretrain_length, args.pretrain_epochs,
            args.pretrain_batch_size, args.pretrain_eval_every, args.grad_accum_steps,
            args.epochs, args.batch_size, args.lr, args.pretrain_lr, args.grad_clip,
            args.patience, args.probe_trees) <= 0
            or args.context_length > args.max_length or args.pretrain_length > args.max_length
            or args.genome_block_size <= args.pretrain_length or args.seed < 0
            or args.pretrain_steps < 0 or args.prompt_tokens < 0
            or args.mode == 'prompt' and args.context_length + args.prompt_tokens > args.max_length
            or not 0 < args.val_frac < 1 or not 0 < args.genome_val_frac < 1
            or not 0 < args.genome_test_frac < 1
            or args.genome_val_frac + args.genome_test_frac >= 1
            or not 0 <= args.max_unknown_fraction < 1 or not 0 < args.warmup_fraction < 1):
        ap.error('Invalid length, optimization, split, or prompt settings')
    return args


def main():
    args = parse_args()
    output = Path(args.checkpoint_dir).expanduser()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Output directory is not empty: {output}')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    frames, window = read_windows(args.dataset_dir)
    parts, dropped = split_windows(frames, args.val_frac, args.seed)
    if args.context_length > window:
        raise ValueError(f'Context {args.context_length} exceeds ClinVar window {window}')
    output.mkdir(parents=True, exist_ok=True)
    args.token_mode, args.tokens_dir, args.clusters = 'base_only', '', 1
    args.annotation_conflicts = 'missing'
    genome_dir = Path(args.genome_cache).expanduser() if args.genome_cache else output / 'genome_data'
    # This verifies FASTA identity, split exclusions, and cache settings on reuse.
    genome_manifest = prepare_genome(args, parts, genome_dir)
    genome_metrics = None
    prepare_clinvar(parts, dropped, args, genome_manifest, genome_dir, output / 'data')
    pooling = ('last' if args.context_length >= 8000 else 'mean') if args.pooling == 'auto' else args.pooling
    model = ScratchHyenaDNA(args.max_length, args.d_model, args.n_layer,
                            args.d_inner, pooling).to(args.device)
    if args.pretrain_checkpoint:
        checkpoint = torch.load(args.pretrain_checkpoint, map_location=args.device, weights_only=True)
        for key in ('dataset_dir', 'genome_path', 'seed', 'val_frac', 'pretrain_length',
                    'genome_block_size', 'genome_val_frac', 'genome_test_frac',
                    'max_unknown_fraction'):
            if checkpoint['args'][key] != getattr(args, key):
                raise ValueError(f'Pretraining checkpoint used a different {key}')
        expected = {k: v for k, v in model.config.items() if k != 'pooling'}
        observed = {k: v for k, v in checkpoint['model_config'].items() if k != 'pooling'}
        if observed != expected:
            raise ValueError('Pretraining checkpoint model configuration does not match this run')
        model.load_state_dict(checkpoint['state_dict'])
    else:
        genome_metrics = pretrain_genome(model, genome_dir, genome_manifest, args, output)
    if args.pretrain_only:
        return
    datasets = {split: ClinVarPairs(output / 'data', split, args.context_length,
                                   args.rc_aug and args.mode != 'probe', args.seed)
                for split in ('train', 'val', 'test')}
    loaders = {split: DataLoader(dataset, batch_size=args.batch_size,
                                shuffle=split == 'train' and args.mode != 'probe',
                                num_workers=args.num_workers)
               for split, dataset in datasets.items()}
    if args.mode == 'probe':
        metrics = run_probe(model, loaders, args, output)
    else:
        train_classifier(model, loaders, args, output)
        metrics = {split: ranking_metrics(*predict(model, loaders[split], args.device))
                   for split in ('val', 'test')}
    report = dict(mode=args.mode, pooling=pooling, metrics=metrics,
                  genome_pretraining=genome_metrics, split_sizes={k: len(v) for k, v in datasets.items()},
                  dropped_train_test_overlap=dropped, args=vars(args))
    (output / 'evaluation_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
