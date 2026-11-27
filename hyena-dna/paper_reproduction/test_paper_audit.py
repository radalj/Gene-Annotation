"""Regression checks for serializing the original optimizer's OmegaConf values."""
import json
from pathlib import Path
import tempfile
import unittest

from omegaconf import ListConfig, OmegaConf
import torch

from paper_audit import PaperAudit


class AuditSerializationTest(unittest.TestCase):
    def test_real_optimizer_config_is_serialized_without_mutation(self):
        parameter = torch.nn.Parameter(torch.ones(1))
        optimizer = torch.optim.AdamW([parameter], betas=OmegaConf.create([0.9, 0.999]))
        original_betas = optimizer.param_groups[0]["betas"]
        self.assertIsInstance(original_betas, ListConfig)
        hyperparameters = {key: value for key, value in optimizer.param_groups[0].items() if key != "params"}
        rng_state = torch.get_rng_state().clone()
        with tempfile.TemporaryDirectory() as directory:
            audit = PaperAudit(directory)
            audit.write("runtime_audit.json", {"optimizer_groups": [hyperparameters],
                "scheduler": OmegaConf.create({"warmup": 0.01}),
                "tensor": torch.tensor(3.0), "path": Path(directory), "dtype": torch.float32})
            saved = json.loads((Path(directory) / "runtime_audit.json").read_text())
            self.assertEqual(saved["optimizer_groups"][0]["betas"], [0.9, 0.999])
            self.assertEqual(saved["scheduler"], {"warmup": 0.01})
            self.assertEqual(saved["tensor"], 3.0)
            audit.append("history.jsonl", {"rates": OmegaConf.create([1e-6]), "step": torch.tensor(0)})
            self.assertEqual(json.loads((Path(directory) / "history.jsonl").read_text()),
                             {"rates": [1e-6], "step": 0})
        self.assertIs(optimizer.param_groups[0]["betas"], original_betas)
        self.assertTrue(torch.equal(parameter.detach(), torch.ones(1)))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))


if __name__ == "__main__":
    unittest.main()
