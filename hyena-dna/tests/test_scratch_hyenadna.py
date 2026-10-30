"""Run with python -m unittest discover -s tests -p 'test_scratch_hyenadna.py'."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from train_scratch_hyenadna import ClinVarPairs, ScratchHyenaDNA, disk_to_dna


class ScratchHyenaTests(unittest.TestCase):
    def test_base_codes_and_centered_variant(self):
        torch.testing.assert_close(disk_to_dna(torch.tensor([2, 3, 5, 7, 9])),
                                   torch.tensor([5, 1, 2, 3, 4]))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            ids = np.array([[[3, 3, 3, 3, 3, 3, 3, 3],
                             [3, 3, 3, 3, 5, 3, 3, 3]]], dtype=np.uint16)
            np.save(path / 'train_tokens.npy', ids)
            np.save(path / 'train_labels.npy', np.array([1]))
            dataset = ClinVarPairs(path, 'train', 4)
            pair, label = dataset[0]
            self.assertEqual(label, 1)
            self.assertEqual(pair.tolist(), [[1, 1, 1, 1], [1, 1, 2, 1]])

    def test_causal_and_prompt_gradient(self):
        torch.set_num_threads(2)
        model = ScratchHyenaDNA(max_length=16, d_model=8, n_layer=1, d_inner=32)
        logits = model.next_token_logits(torch.tensor([[3, 5, 7, 9]]))
        self.assertEqual(tuple(logits.shape), (1, 4, 4))
        model.enable_soft_prompt(3)
        inputs = torch.tensor([[[1, 2, 3, 4], [1, 2, 3, 1]]])
        scores = model.variant_logits(inputs)
        self.assertEqual(tuple(scores.shape), (1, 2))
        scores.sum().backward()
        self.assertGreater(model.soft_prompt.grad.abs().sum().item(), 0)
        self.assertFalse(any(parameter.grad is not None for parameter in model.backbone.parameters()))


if __name__ == '__main__':
    unittest.main()
