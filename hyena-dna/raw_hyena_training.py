"""Pretrained backbone loading and supervised fine-tuning for raw DNA."""

import copy
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from standalone_hyenadna import HyenaDNAModel
from binary_metrics import ranking_metrics


def pooled_features(model, ids, mask):
    """Pool raw sequences; pairs produce [reference, alternate, alternate-reference]."""
    paired = ids.ndim == 3
    if paired:
        batch_size, alleles, length = ids.shape
        if alleles != 2:
            raise ValueError("Expected reference and alternate sequences per variant")
        ids, mask = ids.reshape(-1, length), mask.reshape(-1, length)
    hidden = model.backbone(ids)
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
    if paired:
        paired_features = pooled.reshape(batch_size, 2, -1)
        ref, alt = paired_features[:, 0], paired_features[:, 1]
        pooled = torch.cat((ref, alt, alt - ref), dim=-1)
    return pooled


def load_raw_hyena(model_name, pretrained_dir, use_head, download=False):
    model_dir = Path(pretrained_dir) / model_name
    for filename in ("config.json", "weights.ckpt"):
        if not (model_dir / filename).is_file():
            if not download:
                raise FileNotFoundError(
                    f"Missing {model_dir / filename}; use --download_pretrained "
                    "to fetch the official LongSafari checkpoint."
                )
            from huggingface_hub import hf_hub_download
            hf_hub_download(
                repo_id=f"LongSafari/{model_name}", filename=filename,
                local_dir=str(model_dir),
            )

    with (model_dir / "config.json").open() as handle:
        config = json.load(handle)
    config.update(use_head=use_head, n_classes=2)
    model = HyenaDNAModel(**copy.deepcopy(config))
    # Official Lightning checkpoints include OmegaConf hyperparameters.
    checkpoint = torch.load(model_dir / "weights.ckpt", map_location="cpu", weights_only=False)
    backbone = {}
    for name, value in checkpoint["state_dict"].items():
        name = name.removeprefix("model.")
        # Small checkpoints wrap mixers/MLPs for gradient checkpointing.
        name = name.replace(".mixer.layer.", ".mixer.").replace(".mlp.layer.", ".mlp.")
        if name.startswith("backbone."):
            backbone[name.removeprefix("backbone.")] = value
    # Never silently train with a partially loaded/random backbone.
    model.backbone.load_state_dict(backbone, strict=True)
    return model, config


def finetune_raw_hyena(model, train_ds, val_ds, device, args):
    """Fine-tune on training data; select the checkpoint using validation only."""
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            num_workers=args.num_workers)
    counts = torch.bincount(torch.as_tensor(train_ds.labels), minlength=2).float()
    if torch.any(counts == 0):
        raise ValueError("Fine-tuning requires both binary classes in the training split")
    weights = (counts.sum() / (2 * counts)).to(device)
    print(f"Training class counts: {counts.tolist()}; class weights: {weights.tolist()}", flush=True)
    criterion = torch.nn.CrossEntropyLoss(weight=weights, reduction="sum")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    warmup = max(1, int(total_steps * 0.1))

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    best_loss, stale = float("inf"), 0
    checkpoint = Path(args.checkpoint_dir) / "hyena_finetuned.pt"
    history = []
    for epoch in range(args.epochs):
        epoch_losses = {}
        for phase, loader in (("train", train_loader), ("val", val_loader)):
            model.train(phase == "train")
            loss_sum, weight_sum = 0.0, 0.0
            val_labels, val_probabilities = [], []
            with torch.set_grad_enabled(phase == "train"):
                for batch_idx, (ids, mask, labels) in enumerate(loader):
                    ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
                    pooled = pooled_features(model, ids, mask)
                    logits = model.head(pooled.unsqueeze(1))
                    loss = criterion(logits, labels)
                    denominator = weights[labels].sum()
                    if phase == "train":
                        optimizer.zero_grad(set_to_none=True)
                        (loss / denominator).backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        scheduler.step()
                        if batch_idx % 100 == 0:
                            print(f"Epoch {epoch + 1} batch {batch_idx}/{len(loader)} "
                                  f"loss={loss.item() / denominator.item():.4f}", flush=True)
                    loss_sum += loss.item()
                    weight_sum += denominator.item()
                    if phase == "val":
                        val_labels.extend(labels.cpu().tolist())
                        val_probabilities.extend(logits.softmax(-1)[:, 1].cpu().tolist())
            epoch_losses[f"{phase}_loss"] = loss_sum / weight_sum
            if phase == "val":
                epoch_losses.update({f"val_{key}": value for key, value in
                                     ranking_metrics(val_labels, val_probabilities).items()})
        history.append({"epoch": epoch + 1, **epoch_losses})
        print(f"Epoch {epoch + 1}/{args.epochs}: {epoch_losses}", flush=True)
        with (checkpoint.parent / "finetuning_history.json").open("w") as handle:
            json.dump(history, handle, indent=2)
        if epoch_losses["val_loss"] < best_loss:
            best_loss, stale = epoch_losses["val_loss"], 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
