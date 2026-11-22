"""Check every composed upstream recipe before requesting GPU training."""
import argparse
import json
import math
from pathlib import Path
import sys


def validate(run):
    sys.path.insert(0, str(run / "upstream"))
    import train  # Registers the original eval/div_up OmegaConf resolvers.
    from hydra import compose, initialize_config_dir

    candidates = json.loads((run / "code/candidates.json").read_text())
    checked = []
    with initialize_config_dir(version_base="1.1", config_dir=str(run / "upstream/configs")):
        for short, metadata_rows, input_length in (("cohn", 27791, 500), ("ensembl", 154842, 573)):
            for candidate in candidates:
                cfg = compose(config_name="config.yaml", overrides=[
                    "wandb=null", "experiment=hg38/genomic_benchmark",
                    f"dataset.dataset_name=human_enhancers_{short}",
                    f"dataset.max_length={input_length}", "model.layer.l_max=1026",
                    f"dataset.batch_size={candidate['batch']}",
                    f"optimizer.lr={candidate['lr']}", f"optimizer.weight_decay={candidate['weight_decay']}",
                    f"model.embed_dropout={candidate['embed_dropout']}",
                    f"model.resid_dropout={candidate['resid_dropout']}",
                    f"dataset.rc_aug={str(candidate['rc_aug']).lower()}",
                    "train.gpu_mem=0",  # Logging metadata only, to allow this CPU check.
                ])
                assert cfg.model.d_model == 128 and cfg.model.n_layer == 2
                assert cfg.model.fused_dropout_add_ln and cfg.model.residual_in_fp32
                assert cfg.model.layer.wd == 0 and cfg.model.layer.l_max == 1026
                assert cfg.trainer.precision == 16 and cfg.trainer.max_epochs == 100
                assert cfg.trainer.gradient_clip_val == 1 and cfg.trainer.accumulate_grad_batches == 1
                assert cfg.dataset.padding_side == "left" and cfg.dataset.return_mask is False
                assert cfg.dataset.add_eos is False and cfg.decoder.mode == "pool"
                assert cfg.dataset.train_len == metadata_rows and cfg.dataset.d_output == 2
                assert cfg.optimizer._name_ == "adamw" and list(cfg.optimizer.betas) == [.9, .999]
                assert cfg.train.pretrained_model_state_hook.freeze_backbone is False
                assert cfg.train.seed == 2222 and cfg.train.monitor == "val/accuracy"
                assert cfg.scheduler._name_ == "cosine_warmup_timm"
                horizon = math.ceil(metadata_rows / candidate["batch"]) * 100
                assert cfg.scheduler.t_initial == horizon and cfg.scheduler.warmup_t == .01 * horizon
                assert cfg.scheduler.warmup_lr_init == 1e-6
                assert math.isclose(cfg.scheduler.lr_min, .1 * candidate["lr"])
                checked.append({"benchmark": short, "candidate": candidate["name"], "scheduler_horizon": horizon})
    (run / "config_validation.json").write_text(json.dumps({"passed": True, "checked": checked}, indent=2) + "\n")
    print(f"Validated {len(checked)} composed recipes against the upstream defaults and sweep plan.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    validate(parser.parse_args().run.resolve())
