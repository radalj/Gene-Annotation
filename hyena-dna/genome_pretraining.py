"""Genome-wide causal nucleotide pretraining, before any ClinVar optimization."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset


class GenomeWindows(Dataset):
    def __init__(self, directory, manifest, split):
        self.directory = Path(directory)
        self.manifest = manifest
        self.index = np.load(self.directory / f'{split}_windows.npy', mmap_mode='r')
        self.arrays = {}

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        chrom_index, start = map(int, self.index[index])
        chrom = self.manifest['chromosome_order'][chrom_index]
        if chrom not in self.arrays:
            info = self.manifest['chromosomes'][chrom]
            self.arrays[chrom] = np.memmap(self.directory / info['file'], dtype=np.uint16,
                                         mode='r', shape=(info['length'],))
        length = self.manifest['settings']['length']
        return torch.from_numpy(np.array(self.arrays[chrom][start:start + length + 1], dtype=np.int64))

    def __getstate__(self):
        state = self.__dict__.copy()
        state['arrays'] = {}
        return state


def make_optimizer(model, lr, weight_decay):
    # HyenaFilter parameters declare their decay exemptions through _optim.
    # Keep the stage learning rate common; do not let a filter's construction
    # learning rate silently override the ClinVar fine-tuning learning rate.
    groups = {}
    for parameter in model.parameters():
        if parameter.requires_grad:
            decay = getattr(parameter, '_optim', {}).get('weight_decay',
                                                       0. if parameter.ndim < 2 else weight_decay)
            groups.setdefault(decay, []).append(parameter)
    return torch.optim.AdamW([{'params': params, 'weight_decay': decay}
                              for decay, params in groups.items()], lr=lr, betas=(.9, .999))


def cosine_scheduler(optimizer, steps, warmup_fraction):
    warmup = max(1, int(steps * warmup_fraction))

    def scale(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1., (step - warmup) / max(1, steps - warmup))
        return .5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def next_targets(ids, clusters):
    following = ids[:, 1:]
    return ((following - 3) // (clusters + 1)).masked_fill(following < 3, -100)


@torch.no_grad()
def evaluate_next_token(model, loader, device):
    model.eval()
    confusion = torch.zeros(4, 4, dtype=torch.long)
    total_loss, count = 0., 0
    for ids in loader:
        ids = ids.to(device)
        targets = next_targets(ids, model.config['clusters'])
        selected = targets != -100
        if not selected.any():
            continue
        # No future base OR future annotation is supplied to the causal model.
        logits = model.next_token_logits(ids[:, :-1])
        scores, truth = logits[selected], targets[selected]
        total_loss += nn.functional.cross_entropy(scores, truth, reduction='sum').item()
        count += truth.numel()
        confusion += torch.bincount((truth * 4 + scores.argmax(-1)).cpu(), minlength=16).reshape(4, 4)
    if not count:
        raise ValueError('No known next-nucleotide targets in evaluation')
    tp = confusion.diag().double()
    denominator = confusion.sum(0) + confusion.sum(1)
    nll = total_loss / count
    return {'nll': nll, 'perplexity': math.exp(nll), 'accuracy': float(tp.sum() / count),
            'macro_f1': float(torch.where(denominator > 0, 2 * tp / denominator, 0.).mean()),
            'n_targets': count}


def evaluation_loader(dataset, args, offset):
    batch_size = getattr(args, 'pretrain_batch_size', args.batch_size)
    if args.pretrain_eval_windows and len(dataset) > args.pretrain_eval_windows:
        indices = np.random.default_rng(args.seed + offset).choice(len(dataset), args.pretrain_eval_windows, replace=False)
        dataset = Subset(dataset, np.sort(indices).tolist())
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=args.num_workers,
                      generator=torch.Generator().manual_seed(args.seed + offset))


def pretrain_genome(model, directory, manifest, args, output):
    output = Path(output)
    datasets = {split: GenomeWindows(directory, manifest, split) for split in ('train', 'val', 'test')}
    val_loader = evaluation_loader(datasets['val'], args, 100000)
    batch_size = getattr(args, 'pretrain_batch_size', args.batch_size)
    batches = math.ceil(len(datasets['train']) / batch_size)
    total_steps = math.ceil(batches / args.grad_accum_steps) * args.pretrain_epochs
    if args.pretrain_steps:
        total_steps = min(total_steps, args.pretrain_steps)
    optimizer = make_optimizer(model, args.pretrain_lr, args.weight_decay)
    scheduler = cosine_scheduler(optimizer, total_steps, args.warmup_fraction)
    best, step, seen_windows, seen_targets = float('inf'), 0, 0, 0
    history = []
    epoch, interval_loss, interval_targets = 0, 0., 0

    def validate():
        nonlocal best, interval_loss, interval_targets
        metrics = evaluate_next_token(model, val_loader, args.device)
        entry = {'epoch': epoch + 1, 'optimizer_step': step, 'seen_windows': seen_windows,
                 'seen_targets': seen_targets, 'train_loss': interval_loss / max(1, interval_targets),
                 **{f'val_{key}': value for key, value in metrics.items()}}
        history.append(entry)
        (output / 'pretraining_history.json').write_text(json.dumps(history, indent=2) + '\n')
        print(f'Genome pretraining: {entry}', flush=True)
        if metrics['nll'] < best:
            best = metrics['nll']
            torch.save({'state_dict': model.state_dict(), 'model_config': model.config,
                        'args': vars(args), 'pretraining_progress': entry,
                        'checkpoint_selection': 'minimum genome validation next-nucleotide NLL'},
                       output / 'pretrain_best.pt')
        interval_loss, interval_targets = 0., 0
        model.train()

    print(f'Genome pretraining: {len(datasets["train"]):,} windows; {total_steps:,} optimizer steps; '
          f'microbatch {batch_size}; effective batch {batch_size * args.grad_accum_steps}; '
          f'context {args.pretrain_length:,} bases', flush=True)
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.pretrain_epochs):
        loader = DataLoader(datasets['train'], batch_size=batch_size, shuffle=True,
                            num_workers=args.num_workers,
                            generator=torch.Generator().manual_seed(args.seed + epoch))
        model.train()
        accumulation_targets = 0
        for batch_index, ids in enumerate(loader):
            ids = ids.to(args.device)
            targets = next_targets(ids, args.clusters)
            selected = targets != -100
            logits = model.next_token_logits(ids[:, :-1])
            loss_sum = nn.functional.cross_entropy(logits[selected], targets[selected], reduction='sum')
            if not torch.isfinite(loss_sum):
                raise RuntimeError('Non-finite genome pretraining loss')
            loss_sum.backward()
            count = int(selected.sum())
            accumulation_targets += count
            interval_loss += loss_sum.item()
            interval_targets += count
            seen_windows += len(ids)
            seen_targets += count
            if (batch_index + 1) % args.grad_accum_steps == 0 or batch_index + 1 == len(loader):
                # Normalize over actual known targets, including a partial final batch.
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(max(1, accumulation_targets))
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accumulation_targets = 0
                step += 1
                if step == 1 or step % 100 == 0:
                    print(f'Genome step {step}/{total_steps}; windows={seen_windows:,}; '
                          f'train NLL={interval_loss / max(1, interval_targets):.5f}', flush=True)
                if step % args.pretrain_eval_every == 0 or step == total_steps:
                    validate()
                if step >= total_steps:
                    break
        if step >= total_steps:
            break
    checkpoint = torch.load(output / 'pretrain_best.pt', map_location=args.device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    metrics = evaluate_next_token(model, evaluation_loader(datasets['test'], args, 200000), args.device)
    report = {'objective': 'causal next-nucleotide prediction', 'genome_test': metrics,
              'total_optimizer_steps': step, 'total_seen_windows': seen_windows,
              'total_seen_targets': seen_targets, 'best_checkpoint_progress': checkpoint['pretraining_progress'],
              'genome_manifest': str(Path(directory) / 'manifest.json')}
    (output / 'genome_pretraining_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
