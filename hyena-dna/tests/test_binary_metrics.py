"""Check shared binary metrics and the matched base-only token control."""
import json
import unittest

import numpy as np
import torch

from binary_metrics import ranking_metrics
from train_tokenized_hyena_rf import classification_metrics, corrupt_tokens


class BinaryMetricsTests(unittest.TestCase):
    def test_tokenized_evaluation_reports_same_auroc_and_auprc(self):
        labels = np.array([0, 0, 1, 1])
        probabilities = np.array([.1, .4, .35, .05])
        expected = {'auroc': .25, 'auprc': .5}
        self.assertEqual(ranking_metrics(labels, probabilities), expected)
        metrics = classification_metrics(labels, probabilities)
        self.assertEqual(metrics['auroc'], expected['auroc'])
        self.assertEqual(metrics['roc_auc'], expected['auroc'])
        self.assertEqual(metrics['auprc'], expected['auprc'])

    def test_single_class_metrics_are_json_safe(self):
        for labels in ([0, 0], [1, 1]):
            metrics = ranking_metrics(labels, [.2, .8])
            self.assertEqual(metrics, {'auroc': None, 'auprc': None})
            json.dumps(metrics, allow_nan=False)

    def test_base_only_mlm_replacements_keep_cluster_zero(self):
        clusters, stride = 8, 9
        ids = torch.tensor([[3, 3 + stride, 3 + 2 * stride, 3 + 3 * stride]] * 128)
        inputs, labels = corrupt_tokens(
            ids, clusters, 1., torch.Generator().manual_seed(42), use_vqvae_tokens=False,
        )
        changed = inputs != 1  # exclude [MASK]; all other tokens must stay cluster zero
        self.assertTrue(torch.all((inputs[changed] - 3) % stride == 0))
        self.assertTrue(torch.all(labels >= 0))


if __name__ == '__main__':
    unittest.main()
