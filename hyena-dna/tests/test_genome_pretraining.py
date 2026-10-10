"""Check genome coordinates, held-out loci, causality and both training stages."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict

from genome_token_data import prepare_genome, open_chromosomes, heldout_intervals
from genome_pretraining import next_targets, make_optimizer
from kmeans_context_data import UNKNOWN
from train_tokenized_hyena_rf import SmallJointHyena

REPO = Path(__file__).resolve().parents[1]
RECONSTRUCTION = REPO.parent / 'Gene-Annotation' / 'reconstruct_hg38.py'


def fixtures(root):
    fasta = root / 'genome.fa'
    sequence = 'ACGT' * 1024
    fasta.write_text(f'>chr1\n{sequence}\n>chr2\n{sequence[:1024]}\n')
    directories = {}
    for mode, cluster in (('vqvae', 1), ('kmeans', 2)):
        directory = root / mode
        directory.mkdir()
        rows = []
        for chrom, dna in (('1', sequence), ('2', sequence[:1024])):
            for position in range(17, len(dna) - 15):
                if position == 100:
                    continue
                rows.append({'chromosome': chrom, 'Pos': position,
                             'Ref': dna[position - 1], 'cluster_id': cluster})
        pd.DataFrame(rows).to_parquet(directory / 'tokens.parquet', index=False)
        directories[mode] = directory
    return fasta, directories, sequence


def simple_parts():
    return {'val': pd.DataFrame([{'chromosome': '1', 'start': 301, 'end': 321}]),
            'test': pd.DataFrame([{'chromosome': '1', 'start': 1001, 'end': 1021}])}


def arguments(fasta, directory, mode):
    return SimpleNamespace(genome_path=str(fasta), tokens_dir=str(directory), token_mode=mode,
                           clusters=4, pretrain_length=16, genome_block_size=128,
                           genome_val_frac=.2, genome_test_frac=.2, seed=42, max_unknown_fraction=.1)


class GenomePretrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_reconstruction_preserves_gaps_and_chromosome_lengths(self):
        spec = importlib.util.spec_from_file_location('reconstruct_tokens', RECONSTRUCTION)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, tokens, sequence = fixtures(root)
            output = root / 'reconstructed'
            report = module.reconstruct([tokens['vqvae']], output, {'1': 4096, '2': 1024})
            dna = ''.join((output / 'chr1.fa').read_text().splitlines()[1:])
            self.assertEqual(len(dna), 4096)
            self.assertEqual(dna[:16], 'N' * 16)
            self.assertEqual(dna[-16:], 'N' * 16)
            self.assertEqual(dna[16:99], sequence[16:99])
            self.assertEqual(dna[99], 'N')
            self.assertEqual(dna[100], sequence[100])
            self.assertEqual(report['chromosomes']['1']['unknown_bases'], 33)
            self.assertFalse(list(output.glob('*.tmp')))

    def test_matched_windows_missing_annotations_and_no_heldout_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fasta, tokens, _ = fixtures(root)
            parts = simple_parts()
            exclusions = heldout_intervals(parts)
            previous = None
            for mode in ('base_only', 'vqvae', 'kmeans'):
                args = arguments(fasta, tokens.get(mode, ''), mode)
                cache = root / f'cache_{mode}'
                manifest = prepare_genome(args, parts, cache)
                self.assertEqual(prepare_genome(args, parts, cache), manifest)
                arrays = open_chromosomes(cache, manifest['chromosomes'])
                self.assertEqual(int(arrays['1'][0]), 3)  # Known A, missing annotation.
                self.assertEqual(int(arrays['1'][99]), 3 + 3 * 5)  # Known T, internal missing annotation.
                self.assertEqual(int(arrays['1'][16]), 3 + (0 if mode == 'base_only' else 1 if mode == 'vqvae' else 2))
                occupied = {}
                signatures = {}
                for split in ('train', 'val', 'test'):
                    index = np.load(cache / f'{split}_windows.npy')
                    signatures[split] = manifest['splits'][split]['window_index_sha256']
                    covered = set()
                    for chromosome, start in index:
                        chrom = manifest['chromosome_order'][chromosome]
                        self.assertLessEqual(start + 17, len(arrays[chrom]))
                        for left, right in exclusions.get(chrom, []):
                            self.assertFalse(start < right and left < start + 17)
                        covered.update((chrom, p) for p in range(start, start + 17))
                    occupied[split] = covered
                self.assertFalse(occupied['train'] & occupied['val'])
                self.assertFalse(occupied['train'] & occupied['test'])
                self.assertFalse(occupied['val'] & occupied['test'])
                self.assertEqual({chrom for chrom, _ in occupied['train']}, {'1', '2'})
                if previous:
                    self.assertEqual(signatures, previous)
                previous = signatures
                args.seed += 1
                with self.assertRaisesRegex(ValueError, 'cache settings/sources changed'):
                    prepare_genome(args, parts, cache)

    def test_causal_predictions_cannot_see_future_tokens(self):
        torch.manual_seed(42)
        model = SmallJointHyena(16, clusters=4, d_model=8, n_layer=1, d_inner=32,
                                pretraining_objective='causal_next_nucleotide').eval()
        ids = torch.tensor([[3, 8, 13, 18] * 4])
        changed = ids.clone()
        changed[:, 8:] = 22
        with torch.no_grad():
            a, b = model.next_token_logits(ids), model.next_token_logits(changed)
        torch.testing.assert_close(a[:, :8], b[:, :8], atol=1e-6, rtol=1e-5)
        targets = next_targets(torch.tensor([[3, 8, UNKNOWN, 18]]), 4)
        self.assertEqual(targets.tolist(), [[1, -100, 3]])
        with self.assertRaisesRegex(ValueError, 'next_token_logits'):
            model.masked_logits(ids)
        optimizer = make_optimizer(model, 5e-5, .1)
        for parameter in model.parameters():
            metadata = getattr(parameter, '_optim', {})
            if 'weight_decay' in metadata:
                group = next(group for group in optimizer.param_groups
                             if any(p is parameter for p in group['params']))
                self.assertEqual(group['weight_decay'], metadata['weight_decay'])
                self.assertEqual(group['lr'], 5e-5)

    def test_allele_specific_cluster_conflicts_never_choose_an_arbitrary_row(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fasta, tokens, _ = fixtures(root)
            # A later file contradicts one existing position, then another
            # agrees again. Once ambiguous, the position must remain cluster 0.
            for name, cluster in (('z_conflict.parquet', 2), ('zz_later.parquet', 1)):
                pd.DataFrame([{'chromosome': '1', 'Pos': 17, 'Ref': 'A', 'cluster_id': cluster}]).to_parquet(
                    tokens['vqvae'] / name, index=False)
            args = arguments(fasta, tokens['vqvae'], 'vqvae')
            cache = root / 'cache'
            manifest = prepare_genome(args, simple_parts(), cache)
            arrays = open_chromosomes(cache, manifest['chromosomes'])
            self.assertEqual(int(arrays['1'][16]), 3)
            self.assertEqual(manifest['chromosomes']['1']['ambiguous_annotation_bases'], 1)
            self.assertFalse(list(cache.glob('*.tmp')))
            args.annotation_conflicts = 'error'
            with self.assertRaisesRegex(ValueError, 'conflicting cluster tokens'):
                prepare_genome(args, simple_parts(), root / 'strict_cache')

    def test_three_models_pretrain_then_finetune_from_genome_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fasta, tokens, sequence = fixtures(root)

            def variant(position, label):
                start = position - 1 - 8
                ref = sequence[start:start + 16]
                alt = ref[:8] + ('C' if ref[8] != 'C' else 'A') + ref[9:]
                return {'chromosome': '1', 'position': position, 'label': label,
                        'ref_forward_sequence': ref, 'alt_forward_sequence': alt}

            clinical = DatasetDict(train=Dataset.from_list([variant(128 + 120 * i, i % 2) for i in range(24)]),
                                   test=Dataset.from_list([variant(3500, 0), variant(3800, 1)]))
            dataset_dir = root / 'clinvar'
            clinical.save_to_disk(dataset_dir)
            hashes, genome_signatures, source_rows = [], [], []
            for mode in ('base_only', 'vqvae', 'kmeans'):
                output = root / f'run_{mode}'
                command = [sys.executable, str(REPO / 'train_tokenized_hyena_rf.py'),
                           '--dataset_dir', str(dataset_dir), '--genome_path', str(fasta),
                           '--tokens_dir', str(tokens.get(mode, '')), '--token_mode', mode,
                           '--checkpoint_dir', str(output), '--clusters', '4', '--device', 'cpu',
                           '--pretrain_length', '16', '--genome_block_size', '128',
                           '--genome_val_frac', '.2', '--genome_test_frac', '.2',
                           '--pretrain_steps', '3', '--pretrain_eval_every', '2',
                           '--pretrain_eval_windows', '4', '--grad_accum_steps', '2',
                           '--batch_size', '2', '--epochs', '1', '--d_model', '8',
                           '--n_layer', '1', '--d_inner', '32', '--n_estimators', '3']
                result = subprocess.run(command, cwd=REPO, capture_output=True, text=True,
                                        env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}, timeout=90)
                self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-3000:])
                configuration = json.loads((output / 'training_config.json').read_text())
                hashes.append(configuration['initial_state_sha256'])
                genome_signatures.append(configuration['genome_splits'])
                source_rows.append(json.loads((output / 'data/manifest.json').read_text())['splits']['val']['source_rows'])
                report = json.loads((output / 'evaluation_metrics.json').read_text())
                self.assertEqual(report['genome_pretraining']['total_optimizer_steps'], 3)
                self.assertEqual(report['genome_pretraining']['total_seen_windows'], 12)
                self.assertIn('auprc', report['clinvar']['test']['neural_head'])
                self.assertFalse((output / 'mlm_best.pt').exists())
                pretrained = torch.load(output / 'pretrain_best.pt', weights_only=True, map_location='cpu')
                finetuned = torch.load(output / 'clinvar_best.pt', weights_only=True, map_location='cpu')
                self.assertEqual(pretrained['model_config']['pretraining_objective'], 'causal_next_nucleotide')
                self.assertTrue(any(not torch.equal(value, finetuned['state_dict'][key])
                                    for key, value in pretrained['state_dict'].items() if key.startswith('backbone.')))
            self.assertEqual(len(set(hashes)), 1)
            self.assertEqual(genome_signatures[0], genome_signatures[1])
            self.assertEqual(genome_signatures[0], genome_signatures[2])
            self.assertEqual(source_rows[0], source_rows[1])
            self.assertEqual(source_rows[0], source_rows[2])
            # The motif evaluator must consume the new causal checkpoint too.
            motifs = root / 'motifs.jaspar'
            motifs.write_text('>fixture ACG\nA [ 10 0 0 ]\nC [ 0 10 0 ]\nG [ 0 0 10 ]\nT [ 0 0 0 ]\n')
            command = [sys.executable, str(REPO / 'evaluate_motif_predictions.py'),
                       '--motifs', str(motifs), '--output_dir', str(root / 'motifs'),
                       '--device', 'cpu', '--bootstrap', '0', '--dataset_dir', str(dataset_dir)]
            for mode in ('base_only', 'vqvae', 'kmeans'):
                command.extend(['--run', f'{mode}={root / f"run_{mode}"}'])
            result = subprocess.run(command, cwd=REPO, capture_output=True, text=True,
                                    env={**os.environ, 'OMP_NUM_THREADS': '1'}, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-3000:])
            report = json.loads((root / 'motifs/motif_metrics.json').read_text())
            self.assertEqual(report['prediction_objective'], 'causal_next_nucleotide')
            self.assertEqual(report['models']['base_only']['overall']['n'], 2 * 15)


if __name__ == '__main__':
    unittest.main()
