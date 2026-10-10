import unittest
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from kmeans_context_data import Regions, split_windows, MASK
from train_tokenized_hyena_rf import corrupt_tokens, masked_scores, SmallJointHyena

class JointTokenTests(unittest.TestCase):
    def test_position_mapping_and_conflicts(self):
        region = Regions([(10, 15), (13, 18)])
        region.assign(np.array([10, 11, 12, 12]), np.array([4, 260, 519, 519]), '1', 'fixture')
        _, offsets = region.locate(np.array([10, 11, 12]))
        np.testing.assert_array_equal(region.values[offsets], [4, 260, 519])
        with self.assertRaisesRegex(ValueError, 'Conflicting token'):
            region.assign(np.array([12]), np.array([520]), '1', 'fixture2')
        with self.assertRaisesRegex(ValueError, 'Conflicting nucleotide'):
            region.assign(np.array([13, 13]), np.array([7, 8]), '1', 'fixture3')

    def test_no_genomic_overlap_between_splits(self):
        rows = [dict(chromosome='1', start=i*100, end=i*100+32, label=i%2, source_row=i) for i in range(24)]
        test = pd.DataFrame([rows[0], dict(chromosome='1', start=9000, end=9032, label=1, source_row=1)])
        parts, dropped = split_windows({'train': pd.DataFrame(rows), 'test': test}, .25, 42)
        self.assertEqual(dropped, 1)
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            for left in parts[a].itertuples():
                for right in parts[b].itertuples():
                    self.assertFalse(left.chromosome == right.chromosome and left.start < right.end and right.start < left.end)

    def test_corruption_fractions_and_hidden_cluster(self):
        ids = torch.full((100, 1000), 3 + 2*257 + 37, dtype=torch.long)
        inputs, labels = corrupt_tokens(ids, 256, .15, torch.Generator().manual_seed(42))
        selected = labels != -100
        self.assertAlmostEqual(selected.float().mean().item(), .15, delta=.005)
        self.assertAlmostEqual((inputs[selected] == MASK).float().mean().item(), .8, delta=.015)
        self.assertAlmostEqual((inputs[selected] == ids[selected]).float().mean().item(), .1, delta=.015)
        self.assertTrue(torch.all(labels[selected] == 2))
        self.assertTrue(torch.equal(inputs[~selected], ids[~selected]))
        inputs, labels = corrupt_tokens(ids, 256, .15, torch.Generator().manual_seed(42), training=False)
        self.assertTrue(torch.all(inputs[labels != -100] == MASK))

    def test_special_tokens_never_become_targets(self):
        ids = torch.tensor([[0, 1, 2, 3, 260, 517, 774]])
        _, labels = corrupt_tokens(ids, 256, 1., torch.Generator().manual_seed(1), training=False)
        self.assertEqual(labels.tolist(), [[-100, -100, -100, 0, 1, 2, 3]])

    def test_two_masked_metrics(self):
        truth = np.array([0, 0, 1, 1, 2, 2, 3, 3]); pred = np.array([0, 1, 1, 1, 2, 0, 3, 2])
        confusion = torch.bincount(torch.tensor(truth*4+pred), minlength=16).reshape(4, 4)
        scores = masked_scores(confusion)
        self.assertEqual(set(scores), {'accuracy', 'macro_f1'})
        self.assertAlmostEqual(scores['accuracy'], float(np.mean(truth == pred)))
        self.assertAlmostEqual(scores['macro_f1'], f1_score(truth, pred, average='macro'))

    def test_both_heads_backpropagate(self):
        torch.set_num_threads(2)
        model = SmallJointHyena(16, clusters=4, d_model=8, n_layer=1, d_inner=32)
        ids = torch.randint(3, 23, (2, 2, 16))
        corrupted, targets = corrupt_tokens(ids[:, 0], 4, .5, torch.Generator().manual_seed(42))
        logits = model.masked_logits(corrupted)
        self.assertEqual(tuple(logits.shape), (2, 16, 4))
        torch.nn.functional.cross_entropy(logits.reshape(-1, 4), targets.reshape(-1)).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.backbone.parameters()))
        model.zero_grad()
        downstream = model.variant_logits(ids)
        self.assertEqual(tuple(downstream.shape), (2, 2))
        torch.nn.functional.cross_entropy(downstream, torch.tensor([0, 1])).backward()
        self.assertTrue(torch.isfinite(model.classifier.weight.grad).all())

if __name__ == '__main__':
    unittest.main()
