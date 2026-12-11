"""Check that the additive ClinVar path preserves DNA IDs and fine-tunes both inputs."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import torch

import clinvar_subset_sweep as sweep
from train_tokenized_hyena_rf import SmallJointHyena


class ClinVarEarlyFusionTests(TestCase):
    def setUp(self):
        self.dna_model = SmallJointHyena(
            length=16, d_model=8, n_layer=1, d_inner=16,
            token_mode="base_only", pretraining_objective="causal_next_nucleotide",
        ).eval()
        self.pretrained = dict(model_config=self.dna_model.config, state_dict=self.dna_model.state_dict())
        self.ids = torch.full((4, 2, 16), 3)
        self.ids[:, 1, 8] = 260
        self.codes = torch.tensor([17, 529, 0, 17])

    def test_annotation_position_and_gradients(self):
        model = sweep.build_model(self.pretrained, 2222).eval()
        embeddings = model.backbone.backbone.embeddings
        packed = sweep.pack_centers(self.ids.clone(), self.codes, embeddings.stride)
        torch.testing.assert_close(packed.remainder(embeddings.stride), self.ids)
        torch.testing.assert_close(model.variant_features(packed), self.dna_model.variant_features(self.ids))
        with torch.no_grad():
            embeddings.annotation.weight[17].fill_(1)
            embeddings.annotation.weight[529].fill_(2)
        flattened = packed.flatten(0, 1)
        for position, tokens in ((8, flattened), (7, flattened.flip(-1))):
            correction = embeddings(tokens) - embeddings.dna(tokens.remainder(embeddings.stride))
            expected = torch.zeros_like(correction)
            expected[:, position] = embeddings.annotation(self.codes.repeat_interleave(2))
            torch.testing.assert_close(correction, expected)
        loss = torch.nn.functional.cross_entropy(model.variant_logits(packed), torch.tensor([0, 1, 0, 1]))
        loss.backward()
        self.assertTrue(embeddings.dna.word_embeddings.weight.grad.abs().sum() > 0)
        self.assertTrue(embeddings.annotation.weight.grad[17].abs().sum() > 0)
        self.assertTrue(embeddings.annotation.weight.grad[529].abs().sum() > 0)
        self.assertTrue(embeddings.annotation.weight.grad[0].eq(0).all())

    def test_validation_checkpoint_can_score_test(self):
        with TemporaryDirectory() as temp, patch.object(sweep, "DEVICE", "cpu"):
            run = Path(temp)
            ids = run / "dna.npy"
            np.save(ids, self.ids.numpy().astype(np.uint16))
            split = sweep.VariantSplit(ids, np.array([0, 1, 0, 1]), 4)
            codes = self.codes.numpy()
            parser = ArgumentParser()
            sweep.training_arguments(parser)
            args = parser.parse_args(["--epochs", "1", "--min-epochs", "1", "--batch-size", "2",
                                      "--effective-batch-size", "4", "--warmup-steps", "1",
                                      "--checkpoint-steps", "1"])
            args.run = run
            arm = run / "arm"
            result = sweep.train_variant(arm, 2222, self.pretrained, (split, split), (codes, codes), args, 3e-4)
            self.assertEqual(result["epoch"], 1)
            self.assertFalse((arm / "test_results.json").exists())
            sweep.score_test(arm, 2222, self.pretrained, split, codes, args, "test-digest")
            self.assertEqual(sweep.read(arm / "test_results.json")["test_sha256"], "test-digest")

    def test_shuffle_preserves_site_groups_and_missing_ids(self):
        codes = np.array([17, 18, 0, 529, 530, 19, 20])
        sites = dict(covered=codes > 0, site_ref=np.array(list("AAAGGAA")),
                     site_chrom=np.array(["chr1"] * 7), site_split=np.array([0, 0, 0, 0, 0, 1, 1]))
        shuffled = sweep.shuffle_sites(codes, sites)
        for group in ([0, 1], [2], [3, 4], [5, 6]):
            self.assertCountEqual(codes[group], shuffled[group])


if __name__ == "__main__":
    main()
