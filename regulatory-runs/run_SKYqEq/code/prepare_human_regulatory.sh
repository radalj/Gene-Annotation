#!/usr/bin/env bash
#SBATCH --account=adelab
#SBATCH --partition=genomics
#SBATCH --qos=adelab
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -eo pipefail
if ! type module >/dev/null 2>&1; then
    source /etc/profile
fi
module load python/3.12.9
set -u

run=${1:?Usage: prepare_human_regulatory.sh RUN_DIRECTORY}
python=${HYENA_PYTHON:-"$HOME/vqvae-gpu/bin/python"}
mkdir -p "$run/data"
cd "$run/data"

checkpoint=https://huggingface.co/LongSafari/hyenadna-tiny-1k-seqlen/resolve/eed1f6737819a3f79b415a42fb1911fa61ef33e9

download() (
    url=$1
    file=$2
    hash=$3
    if [[ -f "$file" ]] && printf '%s  %s\n' "$hash" "$file" | sha256sum -c --status; then
        exit 0
    fi
    tmp=$(mktemp "$file.XXXXXX")
    trap 'rm -f -- "$tmp"' EXIT
    curl -fLsS --retry 2 --max-time 180 "$url" -o "$tmp"
    printf '%s  %s\n' "$hash" "$tmp" | sha256sum -c
    mv -- "$tmp" "$file"
)
archive=human_ensembl_regulatory_v0.zip
archive_hash=3db41171d1f67dd1459f07aabb95c4b3
if ! printf '%s  %s\n' "$archive_hash" "$archive" | md5sum -c --status; then
    tmp=$(mktemp "$archive.XXXXXX")
    trap 'rm -f -- "$tmp"' EXIT
    curl -fLsS --retry 2 --max-time 240 \
        "https://zenodo.org/records/16605299/files/$archive?download=1" -o "$tmp"
    printf '%s  %s\n' "$archive_hash" "$tmp" | md5sum -c
    mv -- "$tmp" "$archive"
fi
download "$checkpoint/config.json" pretrained_config.json 72207b69f882d47a0dcf1436d8769b57e1074a0c75468fa1e2fb83ffe822d246
download "$checkpoint/weights.ckpt" weights.ckpt 1aab9cfb42b3c8deb60dfec94cc8df9dcacbe3a23b8e346e3c18cec3b764b0ad

"$python" - <<'PY'
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq
import torch

with ZipFile(BytesIO(Path("human_ensembl_regulatory_v0.zip").read_bytes())) as dataset:
    splits = {"train": [], "test": []}
    for member in dataset.infolist():
        parts = Path(member.filename).parts
        if member.is_dir() or len(parts) < 3 or parts[-3] not in splits:
            continue
        splits[parts[-3]].append((parts[-2], member.filename))

    classes = sorted({label for label, _ in splits["train"]})
    expected_counts = {"train": 231348, "test": 57713}
    if len(classes) != 3:
        raise ValueError(f"Expected three classes, found {classes}")
    for split, members in splits.items():
        if len(members) != expected_counts[split] or {label for label, _ in members} != set(classes):
            raise ValueError(f"{split}: unexpected number of rows or classes")
        schema = pa.schema([("seq", pa.string()), ("label", pa.int64())])
        with pq.ParquetWriter(f"{split}.tmp", schema) as writer:
            members.sort()
            for start in range(0, len(members), 8192):
                batch = members[start:start + 8192]
                writer.write_table(pa.table({
                    "seq": [dataset.read(name).decode("ascii").strip() for _, name in batch],
                    "label": [classes.index(label) for label, _ in batch],
                }, schema=schema))
        Path(f"{split}.tmp").replace(f"{split}.parquet")
    Path("labels.txt").write_text("\n".join(classes) + "\n")

# The pinned authors' legacy Lightning checkpoint includes OmegaConf metadata.
# Export only the verified backbone tensors for the training jobs.
checkpoint = torch.load("weights.ckpt", map_location="cpu", weights_only=False)
prefix = "model.backbone."
state = {
    key.removeprefix(prefix): value for key, value in checkpoint["state_dict"].items()
    if key.startswith(prefix)
}
if not state or not all(isinstance(value, torch.Tensor) for value in state.values()):
    raise ValueError("Expected a backbone containing only tensors")
torch.save(state, "backbone.tmp")
Path("backbone.tmp").replace("backbone.pt")
PY
sha256sum "$archive" train.parquet test.parquet labels.txt pretrained_config.json weights.ckpt backbone.pt > sha256sums.txt
