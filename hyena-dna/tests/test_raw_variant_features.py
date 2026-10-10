"""Run with: python -m unittest discover -s tests -p 'test_raw_variant*.py'."""
import unittest
from types import SimpleNamespace

import torch

from raw_hyena_training import pooled_features
from standalone_hyenadna import CharacterTokenizer
from train_hyena_rf import EmbeddingDataset


class RawVariantFeaturesTests(unittest.TestCase):
    def test_reference_alternate_delta_order_and_padding(self):
        model = SimpleNamespace(backbone=lambda ids: ids.float().unsqueeze(-1))
        ids = torch.tensor([[[1, 3, 99], [5, 7, 9]], [[2, 4, 6], [8, 10, 99]]])
        mask = torch.tensor([[[1, 1, 0], [1, 1, 1]], [[1, 1, 1], [1, 1, 0]]])
        actual = pooled_features(model, ids, mask)
        torch.testing.assert_close(actual, torch.tensor([[2., 7., 5.], [4., 9., 5.]]))

    def test_pair_is_one_labeled_item_and_keeps_both_alleles(self):
        tokenizer = CharacterTokenizer(list('ACGTN'), model_max_length=10, padding_side='left')
        dataset = EmbeddingDataset([('acgt', 'atgt')], [1], tokenizer, 10)
        ids, mask, label = dataset[0]
        self.assertEqual(tuple(ids.shape), (2, 10))
        self.assertEqual(tuple(mask.shape), (2, 10))
        self.assertEqual(label.item(), 1)
        self.assertEqual(len(dataset), 1)
        self.assertFalse(torch.equal(ids[0], ids[1]))
        self.assertEqual(tokenizer.decode(ids[0][mask[0].bool()]), '[CLS]ACGT[SEP]')
        self.assertEqual(tokenizer.decode(ids[1][mask[1].bool()]), '[CLS]ATGT[SEP]')

    def test_single_sequence_still_pools_without_delta(self):
        model = SimpleNamespace(backbone=lambda ids: ids.float().unsqueeze(-1))
        features = pooled_features(model, torch.tensor([[99, 2, 4]]), torch.tensor([[0, 1, 1]]))
        torch.testing.assert_close(features, torch.tensor([[3.]]))


if __name__ == '__main__':
    unittest.main()
