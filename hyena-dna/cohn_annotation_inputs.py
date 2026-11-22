"""Join frozen Cohn code IDs to the published benchmark sequence rows."""

import hashlib
import json

import numpy as np
import pyarrow.parquet as pq
from torch import nn


DNA_STRIDE = 16
CODEBOOK_STRIDE = 256
BASES = "ACGT"
COMPLEMENT = str.maketrans("ACGT", "TGCA")


class JointEmbeddings(nn.Module):
    def __init__(self, dna):
        super().__init__()
        self.dna = dna
        self.annotations = nn.Embedding(1 + 4 * CODEBOOK_STRIDE, 128, padding_idx=0)
        nn.init.zeros_(self.annotations.weight)

    def forward(self, ids, position_ids=None):
        return self.dna(ids % DNA_STRIDE, position_ids) + self.annotations(ids // DNA_STRIDE)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def annotation_inputs(run, method, split, sequences, labels, data_dir, val_rows=None, benchmark="cohn"):
    mapping = json.loads((run / "data" / "mapping.json").read_text())
    windows_path = run / "data" / "windows.parquet"
    token_dir = run / "tokens" / method
    manifest = json.loads((token_dir / "manifest.json").read_text())
    token_path = token_dir / f"{benchmark}.parquet"
    if (manifest["method"] != method or manifest.get("feature_profile") != benchmark
            or mapping["benchmark_sha256"][split] != digest(data_dir / f"{split}.parquet")
            or manifest["windows_sha256"] != mapping["windows_sha256"]
            or digest(windows_path) != mapping["windows_sha256"]
            or digest(token_path) != manifest["token_sha256"]):
        raise ValueError("Cohn tokens, windows, or benchmark files differ from the run manifest")
    windows = pq.read_table(windows_path, filters=[("official_split", "=", split)])
    indices = np.asarray(windows["dataset_row"])
    if not np.array_equal(np.sort(indices), np.arange(len(sequences))):
        raise ValueError("Cohn window mapping must cover each benchmark row exactly once")
    if not np.array_equal(np.asarray(windows["label"]), labels[indices]):
        raise ValueError("Cohn window labels do not match the published split")
    if val_rows is not None:
        is_val = np.asarray(windows["split"]) == "validation"
        if not np.array_equal(np.sort(indices[is_val]), np.sort(val_rows)):
            raise ValueError("Cohn codebook and Hyena validation splits differ")

    encoded = np.zeros((len(sequences), max(map(len, sequences))), dtype=np.int16)
    for chrom in sorted(set(windows["chromosome"].to_pylist())):
        chrom_windows = windows.filter(np.asarray(windows["chromosome"]) == chrom)
        tokens = pq.read_table(token_path, filters=[("chromosome", "=", chrom)],
                               columns=["Pos", "Ref", "cluster_id"])
        if not len(tokens):
            continue
        positions = np.asarray(tokens["Pos"])
        refs = np.asarray(tokens["Ref"])
        ids = np.asarray(tokens["cluster_id"])
        if (np.any(positions[1:] <= positions[:-1]) or np.any((ids < 1) | (ids > 256))
                or not np.isin(refs, list(BASES)).all()):
            raise ValueError(f"Invalid or duplicate token coordinates on {chrom}")
        for row in chrom_windows.to_pylist():
            i = row["dataset_row"]
            if row["end"] - row["start"] != len(sequences[i]):
                raise ValueError(f"Interval length mismatch for {split} row {i}")
            left, right = np.searchsorted(positions, [row["start"] + 1, row["end"] + 1])
            offset = positions[left:right] - row["start"] - 1
            ref = "".join(refs[left:right])
            if row["strand"] == "-":
                offset = len(sequences[i]) - 1 - offset
                ref = ref.translate(COMPLEMENT)
            if ref != "".join(sequences[i][j] for j in offset):
                raise ValueError(f"Reference mismatch at Cohn {split} row {i}")
            base_ids = np.searchsorted(list(BASES), refs[left:right])
            encoded[i, offset] = ids[left:right] + CODEBOOK_STRIDE * base_ids
    if not encoded.any():
        raise ValueError(f"No annotations matched the Cohn {split} split")
    lengths = np.array(list(map(len, sequences)))
    for label in np.unique(labels):
        rows = labels == label
        coverage = np.count_nonzero(encoded[rows]) / lengths[rows].sum()
        print(f"{method} {split} label {label}: {coverage:.2%} token coverage", flush=True)
    return encoded, manifest["token_sha256"]
