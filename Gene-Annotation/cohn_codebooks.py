#!/usr/bin/env python3
"""Fit enhancer codebooks on training loci and apply them to all mapped loci."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler

from config import enhancer_columns
from prepare_cohn_cadd import CHROMOSOME, FIT, POSITION, REFERENCE, sha256, write_json


BASES = "ACGT"
CODES = 256
VQ_PARAMS = dict(num_embeddings=CODES, embedding_dim=64, hidden_dim=128, commitment_cost=0.25)
TOKEN_SCHEMA = pa.schema([
    (CHROMOSOME, pa.string()), (POSITION, pa.int32()),
    (REFERENCE, pa.string()), ("cluster_id", pa.int16()),
])


def features(batch, columns):
    data = np.column_stack([batch[column].to_numpy() for column in columns])
    if not np.isfinite(data).all():
        raise ValueError("Prepared Cohn features must be finite")
    return data.astype(np.float32, copy=False)


def vq_device():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for Cohn VQ-VAE")
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()
    return torch.device("cuda")


def train_vqvae(data, seed, epochs, device):
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader

    from predict_vqvae import VQVAE

    torch.manual_seed(seed)
    model = VQVAE(data.shape[1], **VQ_PARAMS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loader = DataLoader(
        torch.from_numpy(data), batch_size=512, shuffle=True, drop_last=True,
        generator=torch.Generator().manual_seed(seed),
    )
    if not len(loader):
        raise ValueError("VQ-VAE requires at least one full training batch per base")
    for epoch in range(1, epochs + 1):
        total_loss = torch.zeros((), device=device)
        for batch in loader:
            x = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            z_e = model.encoder(x)
            z_q, z_st, _ = model.quantize(z_e)
            loss = (F.mse_loss(model.decoder(z_st), x) + F.mse_loss(z_q, z_e.detach())
                    + model.commitment_cost * F.mse_loss(z_e, z_q.detach())
                    + 1e-2 * z_e.abs().mean())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.detach()
        epoch_loss = float(total_loss / len(loader))
        if not np.isfinite(epoch_loss):
            raise ValueError(f"Non-finite VQ-VAE loss in epoch {epoch}")
        print(f"  epoch {epoch}/{epochs}: loss={epoch_loss:.6f}", flush=True)
    return model.cpu().state_dict()


def train(args, loci, manifest, columns):
    model_dir = args.run_dir / "models" / args.method
    model_dir.mkdir(parents=True, exist_ok=False)
    device = vq_device() if args.method == "vqvae" else None
    for base in BASES:
        if args.max_fit_per_base is not None:
            import pyarrow.dataset as ds

            rng = np.random.default_rng(args.seed)
            samples, priorities = [], []
            count = 0
            scanner = ds.dataset(loci).scanner(
                columns=columns, filter=(ds.field(FIT) == True) & (ds.field(REFERENCE) == base),
                batch_size=65536,
            )
            for batch in scanner.to_batches():
                count += len(batch)
                samples.append(features(batch, columns))
                priorities.append(rng.random(len(batch)))
                data = np.concatenate(samples)
                keys = np.concatenate(priorities)
                if len(keys) > args.max_fit_per_base:
                    keep = np.argpartition(keys, args.max_fit_per_base - 1)[:args.max_fit_per_base]
                    data, keys = data[keep], keys[keep]
                samples, priorities = [data], [keys]
            data = samples[0] if samples else np.empty((0, len(columns)), dtype=np.float32)
        else:
            table = pq.read_table(loci, columns=columns,
                              filters=[(FIT, "=", True), (REFERENCE, "=", base)])
            count = table.num_rows
            data = features(table, columns)
        if count != manifest["fit_counts"][base] or count < CODES:
            raise ValueError(f"{base}: unexpected eligible training row count {count}")
        print(f"{args.method} {base}: fitting on {count:,} unique training loci", flush=True)
        print(f"Using {len(data):,} sampled fit positions for {base}", flush=True)
        scaler = StandardScaler().fit(data)
        scaled = scaler.transform(data)
        if args.method == "kmeans":
            model = MiniBatchKMeans(n_clusters=CODES, batch_size=8192, n_init=3,
                                    max_iter=30, random_state=args.seed).fit(scaled)
            joblib.dump({"model": model, "scaler": scaler}, model_dir / f"{base}.joblib")
        else:
            import torch

            state = train_vqvae(scaled, args.seed, args.epochs, device)
            torch.save({
                "state_dict": state, "best_params": VQ_PARAMS,
                "input_dim": len(columns), "numerical_cols": columns,
                "feature_scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
                "model_specification": {"feature_profile": args.benchmark, "feature_mode": "numeric_columns"},
            }, model_dir / f"{base}.pt")
    write_json(model_dir / "manifest.json", {
        "feature_profile": args.benchmark, "features": columns, "method": args.method,
        "loci_sha256": manifest["loci_sha256"], "fit_counts": manifest["fit_counts"],
        "seed": args.seed, "vqvae_epochs": args.epochs if args.method == "vqvae" else None,
        "codes_per_base": CODES,
        "max_fit_per_base": args.max_fit_per_base,
    })


def tokenizer(method, model_dir):
    if method == "kmeans":
        models = {base: joblib.load(model_dir / f"{base}.joblib") for base in BASES}

        def encode(base, rows):
            model = models[base]
            return model["model"].predict(model["scaler"].transform(rows))

    else:
        from predict_vqvae import load_vqvae

        device = vq_device()
        models = {base: load_vqvae(model_dir / f"{base}.pt", device)[0] for base in BASES}

        def encode(base, rows):
            return models[base].encode_to_indices_batched(rows, batch_size=2048).numpy()

    return encode


def generate(args, loci, manifest, columns):
    model_dir = args.run_dir / "models" / args.method
    model_manifest = json.loads((model_dir / "manifest.json").read_text())
    if (model_manifest["loci_sha256"] != manifest["loci_sha256"]
            or model_manifest["feature_profile"] != args.benchmark
            or model_manifest["features"] != columns
            or model_manifest["method"] != args.method):
        raise ValueError("Codebooks do not match the prepared Cohn data")
    encode = tokenizer(args.method, model_dir)
    output = args.run_dir / "tokens" / args.method
    output.mkdir(parents=True, exist_ok=False)
    source = pq.ParquetFile(loci)
    counts = {base: np.zeros(CODES, dtype=np.int64) for base in BASES}
    temp = output / f"{args.benchmark}.parquet.tmp"
    total = 0
    with pq.ParquetWriter(temp, TOKEN_SCHEMA) as writer:
        for batch in source.iter_batches(batch_size=65536, columns=[
            CHROMOSOME, POSITION, REFERENCE, *columns,
        ]):
            refs = batch[REFERENCE].to_numpy(zero_copy_only=False)
            data = features(batch, columns)
            ids = np.zeros(batch.num_rows, dtype=np.int16)
            for base in BASES:
                mask = refs == base
                if mask.any():
                    codes = encode(base, data[mask])
                    if (codes < 0).any() or (codes >= CODES).any():
                        raise ValueError(f"{base}: token outside the codebook")
                    ids[mask] = codes + 1
                    counts[base] += np.bincount(codes, minlength=CODES)
            if not ids.all():
                raise ValueError("Missing code for at least one prepared locus")
            writer.write_batch(pa.RecordBatch.from_arrays(
                [batch[CHROMOSOME], batch[POSITION], batch[REFERENCE], pa.array(ids)],
                schema=TOKEN_SCHEMA,
            ))
            total += batch.num_rows
    if total != source.metadata.num_rows:
        raise ValueError("Token rows differ from prepared locus rows")
    path = output / f"{args.benchmark}.parquet"
    temp.replace(path)
    write_json(output / "manifest.json", {
        **model_manifest, "rows": total, "token_sha256": sha256(path),
        "used_codes": {base: int(np.count_nonzero(count)) for base, count in counts.items()},
        "code_usage": {base: count.tolist() for base, count in counts.items()},
        "windows_sha256": manifest["mapping"]["windows_sha256"],
    })
    print(f"Wrote {total:,} {args.method} locus tokens to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "generate"])
    parser.add_argument("method", choices=["kmeans", "vqvae"])
    parser.add_argument("--benchmark", choices=["cohn", "ensembl", "regulatory"], default="cohn")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-fit-per-base", type=int)
    parser.add_argument("--features", nargs="+", help="Ordered subset of the prepared Cohn features")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.max_fit_per_base is not None and args.max_fit_per_base < CODES:
        parser.error("--max-fit-per-base must be at least 256")
    columns = enhancer_columns(args.benchmark)
    directory = args.run_dir / "data"
    manifest = json.loads((directory / "manifest.json").read_text())
    loci = directory / "loci.parquet"
    if (manifest["feature_profile"] != args.benchmark or manifest["features"] != columns
            or sha256(loci) != manifest["loci_sha256"]):
        raise ValueError("Prepared Cohn data does not match its feature manifest")
    if args.features is not None:
        requested = set(args.features)
        if args.benchmark != "cohn" or args.features != [name for name in columns if name in requested]:
            parser.error("--features must be a unique, ordered subset of the corrected Cohn profile")
        columns = args.features
    if args.stage == "train":
        train(args, loci, manifest, columns)
    else:
        generate(args, loci, manifest, columns)


if __name__ == "__main__":
    main()
