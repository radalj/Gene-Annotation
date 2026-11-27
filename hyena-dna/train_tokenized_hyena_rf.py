#!/usr/bin/env python3
"""Pretrain three matched HyenaDNA representations on the genome, then fine-tune on ClinVar."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from binary_metrics import ranking_metrics
import joblib

from standalone_hyenadna import HyenaDNAModel
from kmeans_context_data import MASK, UNKNOWN, base_codes, read_windows, split_windows
from genome_token_data import prepare_genome, prepare_clinvar
from genome_pretraining import pretrain_genome, make_optimizer, cosine_scheduler


class TokenWindows(Dataset):
    def __init__(self, path, split):
        self.ids = np.load(Path(path) / f'{split}_tokens.npy', mmap_mode='r')
        self.labels = np.load(Path(path) / f'{split}_labels.npy')

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return torch.tensor(self.ids[i].astype(np.int64)), int(self.labels[i]), i


def corrupt_tokens(ids, clusters, rate, generator, training=True, use_vqvae_tokens=True):
    """No side-channel carries original bases/clusters into the model."""
    stride = clusters + 1
    eligible = ids >= 3
    targets = ((ids - 3) // stride).long()
    selected = (torch.rand(ids.shape, generator=generator) < rate) & eligible
    if not selected.any() and eligible.any():
        locations = eligible.nonzero()
        pick = locations[torch.randint(len(locations), (1,), generator=generator).item()]
        selected[tuple(pick)] = True
    labels = targets.masked_fill(~selected, -100)
    inputs = ids.clone()
    if training:
        choice = torch.rand(ids.shape, generator=generator)
        inputs[selected & (choice < .8)] = MASK
        replace = selected & (choice >= .8) & (choice < .9)
        # Replace the whole pair, independently of the original base/cluster.
        bases = torch.randint(4, ids.shape, generator=generator)
        random_annotation = torch.randint(1, clusters + 1, ids.shape, generator=generator)
        annotation = random_annotation if use_vqvae_tokens else torch.zeros_like(random_annotation)
        inputs[replace] = (3 + bases * stride + annotation)[replace]
        # The last 10% deliberately retain the complete original token.
    else:
        inputs[selected] = MASK
    return inputs, labels


class SmallJointHyena(nn.Module):
    def __init__(self, length, clusters=256, d_model=256, n_layer=4, d_inner=1024,
                 token_mode='vqvae', pretraining_objective='masked_nucleotide'):
        super().__init__()
        self.config = dict(length=length, clusters=clusters, d_model=d_model,
                           n_layer=n_layer, d_inner=d_inner, token_mode=token_mode,
                           pretraining_objective=pretraining_objective)
        self.backbone = HyenaDNAModel(
            d_model=d_model, n_layer=n_layer, d_inner=d_inner, vocab_size=3 + 4 * (clusters + 1),
            use_head=False, pad_vocab_size_multiple=8, residual_in_fp32=True,
            layer=dict(l_max=length, emb_dim=5, filter_order=64, local_order=3,
                       modulate=True, w=10, lr=6e-4, wd=0., lr_pos_emb=0.),
        )
        # The default preserves loading old masked-LM checkpoints. New runs
        # explicitly select a causal head, pretrained without any future input.
        causal = pretraining_objective == 'causal_next_nucleotide'
        self.nucleotide_head = nn.Linear(d_model if causal else d_model * 2, 4)
        self.classifier = nn.Linear(d_model * 6, 2)
        if causal:
            for head in (self.nucleotide_head, self.classifier):
                nn.init.normal_(head.weight, std=.02)
                nn.init.zeros_(head.bias)

    def encode(self, ids):
        # Stock Hyena is causal. Shared weights in two directions expose both
        # flanks of a masked site without changing the Small backbone size.
        forward = self.backbone(ids)
        reverse = self.backbone(ids.flip(1)).flip(1)
        return torch.cat((forward, reverse), dim=-1)

    def masked_logits(self, ids):
        if self.config['pretraining_objective'] != 'masked_nucleotide':
            raise ValueError('This checkpoint predicts the next nucleotide; use next_token_logits')
        return self.nucleotide_head(self.encode(ids))

    def next_token_logits(self, ids):
        if self.config['pretraining_objective'] != 'causal_next_nucleotide':
            raise ValueError('This is a legacy masked-LM checkpoint')
        return self.nucleotide_head(self.backbone(ids))

    def variant_features(self, ids):
        batch, alleles, length = ids.shape
        hidden = self.encode(ids.reshape(batch * alleles, length))
        valid = (ids.reshape(batch * alleles, length) != 0).unsqueeze(-1)
        pooled = (hidden * valid).sum(1) / valid.sum(1).clamp(min=1)
        ref, alt = pooled.reshape(batch, alleles, -1).unbind(1)
        return torch.cat((ref, alt, alt - ref), dim=-1)

    def variant_logits(self, ids):
        return self.classifier(self.variant_features(ids))


def masked_scores(confusion):
    confusion = confusion.double()
    true_positive = confusion.diag()
    denominator = confusion.sum(0) + confusion.sum(1)
    f1 = torch.where(denominator > 0, 2 * true_positive / denominator, 0.)
    return {'accuracy': float(true_positive.sum() / confusion.sum().clamp(min=1)),
            'macro_f1': float(f1.mean())}


@torch.no_grad()
def evaluate_masked(model, loader, device, rate, seed):
    model.eval()
    confusion = torch.zeros(4, 4, dtype=torch.long)
    loss_sum, count = 0., 0
    for pairs, _, indexes in loader:
        corrupted, labels = [], []
        for ids, i in zip(pairs[:, 0], indexes):
            # Stable masks by row, independent of evaluation batch size.
            generator = torch.Generator().manual_seed(seed + int(i))
            x, y = corrupt_tokens(ids, model.config['clusters'], rate, generator,
                                  training=False, use_vqvae_tokens=model.config['token_mode'] != 'base_only')
            corrupted.append(x); labels.append(y)
        x, y = torch.stack(corrupted).to(device), torch.stack(labels).to(device)
        logits = model.masked_logits(x)
        select = y != -100
        if not select.any():
            continue
        scores, truth = logits[select], y[select]
        loss_sum += nn.functional.cross_entropy(scores, truth, reduction='sum').item()
        count += truth.numel()
        confusion += torch.bincount((truth * 4 + scores.argmax(-1)).cpu(), minlength=16).reshape(4, 4)
    if count == 0:
        raise ValueError('No eligible masked nucleotides in evaluation')
    return loss_sum / count, masked_scores(confusion)


def train_stage(model, loaders, args, stage, path):
    if stage != 'clinvar':
        raise ValueError('Pretraining must use the genome-wide causal training stage')
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    scheduler = cosine_scheduler(optimizer, args.epochs * len(loaders['train']), args.warmup_fraction)
    labels = loaders['train'].dataset.labels
    counts = np.bincount(labels, minlength=2)
    if len(counts) != 2 or np.any(counts == 0):
        raise ValueError('Training requires both binary classes 0 and 1 in the training split')
    weights = torch.tensor(len(labels) / (2 * counts), dtype=torch.float32, device=args.device)
    print(f'Training class counts: {counts.tolist()}; class weights: {weights.tolist()}', flush=True)
    best, stale, history = float('-inf'), 0, []
    print('ClinVar: selecting checkpoint by validation AUPRC', flush=True)
    for epoch in range(args.epochs):
        model.train()
        total, denominator = 0., 0.
        for step, (pairs, labels, _) in enumerate(loaders['train']):
            optimizer.zero_grad(set_to_none=True)
            labels = labels.to(args.device)
            logits = model.variant_logits(pairs.to(args.device))
            loss_sum = nn.functional.cross_entropy(logits, labels, weight=weights, reduction='sum')
            scale = weights[labels].sum()
            loss = loss_sum / scale
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite ClinVar loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            total += loss_sum.item()
            denominator += scale.item()
            if step % 100 == 0:
                print(f'ClinVar epoch {epoch+1}/{args.epochs} batch {step}/{len(loaders["train"])} loss={loss.item():.5f}', flush=True)
        model.eval()
        val_total, val_weight = 0., 0.
        val_labels, val_probabilities = [], []
        with torch.no_grad():
            for pairs, labels, _ in loaders['val']:
                labels = labels.to(args.device)
                logits = model.variant_logits(pairs.to(args.device))
                val_total += nn.functional.cross_entropy(logits, labels, weight=weights, reduction='sum').item()
                val_weight += weights[labels].sum().item()
                val_labels.extend(labels.cpu().tolist())
                val_probabilities.extend(logits.softmax(-1)[:, 1].cpu().tolist())
        metrics = {f'val_{key}': value for key, value in ranking_metrics(val_labels, val_probabilities).items()}
        history.append(dict(epoch=epoch+1, train_loss=total/denominator,
                            val_loss=val_total/val_weight, **metrics))
        print(f'ClinVar: {history[-1]}', flush=True)
        (path.parent / 'clinvar_history.json').write_text(json.dumps(history, indent=2))
        if metrics['val_auprc'] is not None and metrics['val_auprc'] > best:
            best, stale = metrics['val_auprc'], 0
            torch.save({'state_dict': model.state_dict(), 'model_config': model.config,
                        'args': vars(args), 'checkpoint_selection': 'maximum validation AUPRC'}, path)
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(torch.load(path, map_location=args.device, weights_only=True)['state_dict'])


@torch.no_grad()
def features(model, loader, device):
    model.eval()
    arrays, labels, scores = [], [], []
    for pairs, target, _ in loader:
        embedding = model.variant_features(pairs.to(device))
        arrays.append(embedding.cpu().numpy()); labels.append(target.numpy())
        scores.append(model.classifier(embedding).softmax(-1)[:, 1].cpu().numpy())
    return np.concatenate(arrays), np.concatenate(labels), np.concatenate(scores)


def classification_metrics(labels, probability):
    ranking = ranking_metrics(labels, probability)
    predicted = probability >= .5
    return dict(roc_auc=ranking['auroc'], **ranking,
                accuracy=float(accuracy_score(labels, predicted)),
                balanced_accuracy=float(balanced_accuracy_score(labels, predicted)),
                precision=float(precision_score(labels, predicted, zero_division=0)),
                recall=float(recall_score(labels, predicted, zero_division=0)),
                f1=float(f1_score(labels, predicted, zero_division=0)),
                confusion_matrix=confusion_matrix(labels, predicted, labels=[0, 1]).tolist())


def save_clinvar_plots(labels, rf_probability, neural_probability, output_dir):
    """Save test-set confusion, ROC/AUROC, and PR/AUPRC plots for both heads."""
    output_dir = Path(output_dir)
    classifiers = {
        'Random forest': np.asarray(rf_probability),
        'Neural head': np.asarray(neural_probability),
    }
    truth = np.asarray(labels).astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for axis, (name, probability) in zip(axes, classifiers.items()):
        matrix = confusion_matrix(truth, probability >= .5, labels=[0, 1])
        axis.imshow(matrix, cmap='Blues')
        axis.set_title(name)
        axis.set_xlabel('Predicted label')
        axis.set_ylabel('True label')
        axis.set_xticks([0, 1], labels=['Benign (0)', 'Pathogenic (1)'])
        axis.set_yticks([0, 1], labels=['Benign (0)', 'Pathogenic (1)'])
        for row in range(2):
            for column in range(2):
                axis.text(column, row, str(matrix[row, column]), ha='center', va='center',
                          color='white' if matrix[row, column] > matrix.max() / 2 else 'black')
    fig.suptitle('ClinVar test-set confusion matrices')
    path = output_dir / 'clinvar_confusion_matrix.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved ClinVar confusion matrix: {path}', flush=True)

    fig, axis = plt.subplots(figsize=(6, 6))
    for name, probability in classifiers.items():
        fpr, tpr, _ = roc_curve(truth, probability)
        score = roc_auc_score(truth, probability)
        axis.plot(fpr, tpr, lw=2, label=f'{name} (AUROC = {score:.4f})')
    axis.plot([0, 1], [0, 1], linestyle='--', color='gray')
    axis.set(xlim=(0, 1), ylim=(0, 1.05), xlabel='False positive rate',
             ylabel='True positive rate', title='ClinVar test-set AUROC')
    axis.legend(loc='lower right')
    axis.grid(alpha=.3)
    fig.tight_layout()
    path = output_dir / 'clinvar_auroc_roc_curve.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved ClinVar AUROC curve: {path}', flush=True)

    fig, axis = plt.subplots(figsize=(6, 6))
    for name, probability in classifiers.items():
        precision, recall, _ = precision_recall_curve(truth, probability)
        score = average_precision_score(truth, probability)
        axis.plot(recall, precision, lw=2, label=f'{name} (AUPRC = {score:.4f})')
    axis.set(xlim=(0, 1), ylim=(0, 1.05), xlabel='Recall', ylabel='Precision',
             title='ClinVar test-set AUPRC (average precision)')
    axis.legend(loc='lower left')
    axis.grid(alpha=.3)
    fig.tight_layout()
    path = output_dir / 'clinvar_auprc_precision_recall_curve.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved ClinVar AUPRC curve: {path}', flush=True)


def prepare_base_only_data(dataset_dir, output_dir, clusters, val_frac, seed):
    """Build the matched raw-base control without reading VQ-VAE Parquets."""
    frames, length = read_windows(dataset_dir)
    parts, dropped = split_windows(frames, val_frac, seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stride = clusters + 1
    manifest = {
        'window': length,
        'clusters_per_base': clusters,
        'token_mode': 'base_only',
        'dataset_dir': str(dataset_dir),
        'tokens_dir': None,
        'dropped_train_test_overlap': dropped,
        'coordinate_system': 'one-based; variant at index length//2',
        'splits': {},
    }
    for split, frame in parts.items():
        ids = np.lib.format.open_memmap(
            output / f'{split}_tokens.npy', mode='w+', dtype=np.uint16,
            shape=(len(frame), 2, length),
        )
        eligible = 0
        for i, row in enumerate(frame.itertuples()):
            ref_bases = base_codes(row.ref_forward_sequence)
            alt_bases = base_codes(row.alt_forward_sequence)
            ref_ids = np.where(ref_bases >= 0, 3 + np.maximum(ref_bases, 0) * stride, UNKNOWN)
            alt_ids = np.where(alt_bases >= 0, 3 + np.maximum(alt_bases, 0) * stride, UNKNOWN)
            ids[i, 0], ids[i, 1] = ref_ids, alt_ids
            eligible += int((ref_bases >= 0).sum())
        ids.flush()
        np.save(output / f'{split}_labels.npy', frame.label.to_numpy(dtype=np.int64))
        manifest['splits'][split] = {
            'rows': len(frame),
            'source_rows': frame.source_row.tolist(),
            'annotated_reference_bases': 0,
            'eligible_reference_bases': eligible,
            'reference_annotation_coverage': 0.0,
            'alternate_changed_bases_without_annotation': 0,
        }
        print(f'{split}: {len(frame)} windows, base-only tokens', flush=True)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset_dir', required=True)
    ap.add_argument('--genome_path', required=True, help='Human reference FASTA or directory of chromosome FASTAs')
    ap.add_argument('--genome_cache', default='', help='Reusable disk-backed genome cache; one directory per token mode')
    ap.add_argument('--tokens_dir', default='')
    ap.add_argument('--annotation_conflicts', choices=('missing', 'error'), default='missing',
                    help='Conflicting allele-derived clusters at a reference position: use cluster 0 or fail')
    ap.add_argument('--token_mode', choices=('vqvae', 'kmeans', 'base_only'), default='vqvae',
                    help='Use VQ-VAE, K-means, or base-only tokens for a matched ablation')
    ap.add_argument('--checkpoint_dir', required=True)
    ap.add_argument('--clusters', type=int, default=256)
    ap.add_argument('--pretrain_epochs', type=int, default=3, help='Complete shuffled passes over eligible genome windows')
    ap.add_argument('--pretrain_steps', type=int, default=0, help='Optional optimizer-step cap; 0 runs complete epochs')
    ap.add_argument('--pretrain_length', type=int, default=32768,
                    help='Genome context in bases (up to the Small model limit of 32768)')
    ap.add_argument('--pretrain_batch_size', type=int, default=1,
                    help='Genome microbatch; keep small for long contexts')
    ap.add_argument('--pretrain_lr', type=float, default=6e-4)
    ap.add_argument('--grad_accum_steps', type=int, default=64,
                    help='Genome accumulation; batch 1 gives effective batch 64')
    ap.add_argument('--pretrain_eval_every', type=int, default=1000, help='Genome validation interval in optimizer steps')
    ap.add_argument('--pretrain_eval_windows', type=int, default=2048, help='Fixed validation/test window cap; 0 evaluates all')
    ap.add_argument('--genome_block_size', type=int, default=1048576)
    ap.add_argument('--genome_val_frac', type=float, default=.01)
    ap.add_argument('--genome_test_frac', type=float, default=.01)
    ap.add_argument('--max_unknown_fraction', type=float, default=.1)
    ap.add_argument('--weight_decay', type=float, default=.1)
    ap.add_argument('--warmup_fraction', type=float, default=.1)
    ap.add_argument('--grad_clip', type=float, default=1.)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--val_frac', type=float, default=.1)
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--d_model', type=int, default=256, help='Small width')
    ap.add_argument('--n_layer', type=int, default=4, help='Small depth')
    ap.add_argument('--d_inner', type=int, default=1024, help='Small inner width')
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--n_estimators', type=int, default=100)
    ap.add_argument('--num_workers', type=int, default=0)
    ap.add_argument('--prepare_only', action='store_true')
    ap.add_argument('--pretrain_only', action='store_true', help='Stop after genome pretraining and nucleotide evaluation')
    args = ap.parse_args()
    if not (0 < args.val_frac < 1 and 0 < args.genome_val_frac < 1 and 0 < args.genome_test_frac < 1
            and args.genome_val_frac + args.genome_test_frac < 1 and 0 <= args.max_unknown_fraction < 1
            and 0 < args.warmup_fraction < 1 and args.weight_decay >= 0):
        ap.error('Invalid validation/test fractions, unknown fraction, warmup fraction, or weight decay')
    if min(args.clusters, args.pretrain_epochs, args.epochs, args.batch_size, args.pretrain_batch_size,
           args.patience, args.n_estimators,
           args.pretrain_lr, args.lr, args.d_model, args.n_layer, args.d_inner, args.pretrain_length,
           args.grad_accum_steps, args.pretrain_eval_every, args.grad_clip) <= 0 or args.clusters > 16000:
        ap.error('Training parameters must be positive; clusters must fit uint16 vocabulary')
    if (args.pretrain_steps < 0 or args.pretrain_eval_windows < 0 or args.num_workers < 0 or args.seed < 0
            or args.pretrain_length > 32768 or args.genome_block_size <= args.pretrain_length):
        ap.error('Invalid step/window/worker/seed settings; genome blocks must exceed context length (max 32768)')
    output = Path(args.checkpoint_dir)
    if output.exists() and any(output.iterdir()):
        ap.error('Use a fresh checkpoint_dir; existing results will not be overwritten')
    output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if not args.prepare_only and args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    frames, clinvar_length = read_windows(args.dataset_dir)
    parts, dropped = split_windows(frames, args.val_frac, args.seed)
    genome_dir = Path(args.genome_cache).expanduser() if args.genome_cache else output / 'genome_data'
    genome_manifest = prepare_genome(args, parts, genome_dir)
    manifest = prepare_clinvar(parts, dropped, args, genome_manifest, genome_dir, output / 'data')
    (output / 'genome_manifest.json').write_text(json.dumps(genome_manifest, indent=2) + '\n')
    if args.prepare_only:
        return
    datasets = {split: TokenWindows(output / 'data', split) for split in ('train', 'val', 'test')}
    loaders = {split: DataLoader(ds, batch_size=args.batch_size, shuffle=(split == 'train'),
                                num_workers=args.num_workers,
                                generator=torch.Generator().manual_seed(args.seed)) for split, ds in datasets.items()}
    # Reset after preparation so input-specific work cannot change initial weights.
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    model = SmallJointHyena(max(clinvar_length, args.pretrain_length), args.clusters,
                            args.d_model, args.n_layer, args.d_inner, args.token_mode,
                            pretraining_objective='causal_next_nucleotide').to(args.device)
    initial_state = hashlib.sha256()
    for name, value in model.state_dict().items():
        initial_state.update(name.encode())
        initial_state.update(value.detach().cpu().contiguous().numpy().tobytes())
    initialization_sha256 = initial_state.hexdigest()
    (output / 'training_config.json').write_text(json.dumps(
        {'args': vars(args), 'model_config': model.config, 'initial_state_sha256': initialization_sha256,
         'pretraining': 'genome-wide causal next-nucleotide prediction before ClinVar fine-tuning',
         'genome_dir': str(genome_dir.resolve()), 'genome_splits': genome_manifest['splits']}, indent=2) + '\n')
    print(f'HyenaDNA: {sum(p.numel() for p in model.parameters()):,} parameters; '
          'causal genome pretraining, shared bidirectional ClinVar encoding', flush=True)
    genome_metrics = pretrain_genome(model, genome_dir, genome_manifest, args, output)
    if args.pretrain_only:
        return
    train_stage(model, loaders, args, 'clinvar', output / 'clinvar_best.pt')
    x_train, y_train, _ = features(model, loaders['train'], args.device)
    rf = RandomForestClassifier(n_estimators=args.n_estimators, max_features='sqrt', class_weight='balanced',
                                min_samples_split=5, random_state=args.seed, n_jobs=-1)
    rf.fit(x_train, y_train)
    joblib.dump(rf, output / 'random_forest_model.joblib')
    results = {'genome_pretraining': genome_metrics, 'clinvar': {}, 'args': vars(args),
               'initial_state_sha256': initialization_sha256,
               'checkpoint_selection': {
                   'pretrain_best.pt': 'minimum genome validation next-nucleotide NLL',
                   'clinvar_best.pt': 'maximum validation AUPRC (average precision), label 1',
               },
               'rf_config': {'n_estimators': args.n_estimators, 'max_features': 'sqrt',
                             'max_depth': None, 'min_samples_split': 5,
                             'min_samples_leaf': 1, 'class_weight': 'balanced'},
               'model_config': model.config, 'splits': {s: len(ds) for s, ds in datasets.items()},
               'annotation_coverage': {s: manifest['splits'][s]['reference_annotation_coverage'] for s in datasets},
               'dropped_train_test_overlap': manifest['dropped_train_test_overlap'],
               'evaluation_protocol': 'Genome causal next-nucleotide evaluation before ClinVar fine-tuning; '
                                      'ClinVar validation/test loci excluded from all genome pretraining splits'}
    test_plot_data = None
    for split in ('val', 'test'):
        x, y, neural = features(model, loaders[split], args.device)
        probabilities = rf.predict_proba(x)[:, list(rf.classes_).index(1)]
        results['clinvar'][split] = {'random_forest': classification_metrics(y, probabilities),
                                     'neural_head': classification_metrics(y, neural)}
        np.savez(output / f'{split}_predictions.npz', labels=y, rf_probability=probabilities, neural_probability=neural)
        if split == 'test':
            test_plot_data = (y, probabilities, neural)
    save_clinvar_plots(*test_plot_data, output)
    (output / 'evaluation_metrics.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
