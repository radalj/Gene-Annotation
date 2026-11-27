"""Read-only instrumentation for the original trainer, without changing RNG state."""
import hashlib
import json
import math
import os
from pathlib import Path

from omegaconf import OmegaConf
import pytorch_lightning as pl
import torch


COUNTS = {"human_enhancers_cohn": (20843, 6948), "human_enhancers_ensembl": (123872, 30970)}


def json_default(value):
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item() if value.numel() == 1 else value.detach().cpu().tolist()
    if isinstance(value, (Path, torch.device, torch.dtype)):
        return str(value)
    raise TypeError(f"Cannot serialize audit value of type {type(value).__name__}")


def scalars(metrics):
    return {key: float(value) for key, value in metrics.items()
            if isinstance(value, (float, int)) or isinstance(value, torch.Tensor) and value.numel() == 1}


class PaperAudit(pl.Callback):
    def __init__(self, output):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)

    def write(self, name, value):
        (self.output / name).write_text(json.dumps(value, indent=2, default=json_default) + "\n")

    def append(self, name, value):
        with (self.output / name).open("a") as handle:
            handle.write(json.dumps(value, allow_nan=False, default=json_default) + "\n")

    def on_fit_start(self, trainer, module):
        ds = module.dataset
        expected = COUNTS[ds.dataset_name]
        assert (len(ds.dataset_train), len(ds.dataset_val)) == expected
        for split in ("train", "test"):
            assert [p.name for p in (Path(ds.dest_path) / ds.dataset_name / split).iterdir()] == ["negative", "positive"]
        assert ds.padding_side == "left" and ds.return_mask is False
        assert ds.add_eos is False
        assert any(getattr(layer, "mode", None) == "pool" for layer in module.decoder)
        assert module.model.backbone.fused_dropout_add_ln
        assert trainer.precision == 16
        assert all(p.requires_grad for p in module.model.parameters())
        # Reading lists avoids __getitem__, which consumes randomness for RC.
        assert max(map(len, ds.dataset_train.all_seqs)) <= ds.max_length
        assert max(map(len, ds.dataset_val.all_seqs)) <= ds.max_length
        names = {id(param): name for name, param in module.named_parameters()}
        groups = [{"hyperparameters": {k: v for k, v in group.items() if k != "params"},
                   "parameters": [names[id(p)] for p in group["params"]]}
                  for group in trainer.optimizers[0].param_groups]
        self.write("runtime_audit.json", {
            "protocol": "upstream official-test-as-validation",
            "independent_test_score": False,
            "train_rows": expected[0], "official_test_dataset_rows": expected[1],
            "validation_batch_limit": trainer.limit_val_batches,
            "smoke": trainer.max_epochs != 100,
            "torch": torch.__version__, "lightning": pl.__version__,
            "gpu": torch.cuda.get_device_name(), "precision": trainer.precision,
            "full_backbone_fine_tuning": True, "fused_dropout_add_ln": True,
            "optimizer_groups": groups, "seed": module.hparams.train.seed,
            "dataset_length": ds.max_length, "upstream_train_len_for_schedule": module.hparams.dataset.train_len,
            "scheduler": OmegaConf.to_container(module.hparams.scheduler, resolve=True),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "ordered_sequence_hashes": {split: hashlib.sha256("\0".join(data.all_seqs).encode()).hexdigest()
                for split, data in (("train", ds.dataset_train), ("test", ds.dataset_val))},
        })

    def on_train_batch_start(self, trainer, module, batch, batch_idx):
        if trainer.global_step < 5 or batch_idx == 0:
            self.append("learning_rates.jsonl", {"epoch": trainer.current_epoch + 1,
                "step": trainer.global_step, "rates": [g["lr"] for g in trainer.optimizers[0].param_groups]})

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        if isinstance(loss, torch.Tensor) and not torch.isfinite(loss).all():
            raise RuntimeError("Non-finite training loss")

    def on_validation_end(self, trainer, module):
        if trainer.sanity_checking:
            return
        metrics = scalars(trainer.callback_metrics)
        if any(not math.isfinite(v) for v in metrics.values()):
            raise RuntimeError("Non-finite validation metric")
        self.append("history.jsonl", {"epoch": trainer.current_epoch + 1,
            "step": trainer.global_step, "metrics": metrics})

    def on_fit_end(self, trainer, module):
        ckpt = trainer.checkpoint_callback
        self.write("result.json", {
            "completed": True, "epochs_completed": trainer.current_epoch,
            "smoke": trainer.max_epochs != 100,
            "global_steps": trainer.global_step,
            "best_official_test_accuracy_monitored_as_validation": float(ckpt.best_model_score),
            "best_checkpoint": ckpt.best_model_path,
            "independent_test_score": False,
            "protocol": "upstream official-test-as-validation",
        })
