"""Exercise the full-data SCREEN and ClinVar packing paths on real examples."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import sequence_cadd_sweep as seq
import clinvar_subset_sweep as cv

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
seq.DEVICE = cv.DEVICE = "cpu"
screen = Path(sys.argv[1])
clinvar = Path(sys.argv[2])
plan = json.loads((screen / "plan.json").read_text())
arrays = Path(plan["source"]) / "arrays"
dna = np.load(arrays / "dna.npy", mmap_mode="r")
loci = np.load(arrays / "offsets.npy", mmap_mode="r")
rows = np.linspace(0, len(dna)-1, 8, dtype=np.int64)
split = seq.WindowSplit(dna, loci, np.zeros(len(rows)), rows)
model = seq.build_sequence_model(("screen", Path(plan["dna_checkpoint"])), 2222).eval()
stride = model.annotation_stride


class PaddedCodes:
    def __init__(self, raw):
        self.raw = raw

    def __getitem__(self, indices):
        return np.where(indices > 0, self.raw[np.maximum(indices - 1, 0)], 0).astype(np.int16)


for method in ("kmeans", "vqvae"):
    raw = np.load(screen / "codebooks" / method / "full" / "site_codes.npy", mmap_mode="r")
    padded = PaddedCodes(raw)
    packed = split.batch(np.arange(len(rows)), padded, stride)
    expected_codes = padded[loci[rows]].astype(np.int64)
    expected = dna[rows].astype(np.int64) + stride * expected_codes
    assert np.array_equal(packed.numpy(), expected)
    assert int((packed // stride).min()) >= 0 and int((packed // stride).max()) <= 1024
    with torch.inference_mode():
        logits = model.variant_logits(packed[:2])
    assert torch.isfinite(logits).all()
    print("SCREEN", method, "packing and CPU forward OK", tuple(logits.shape), flush=True)
del model

plan = json.loads((clinvar / "plan.json").read_text())
assert all("phylop" not in c.lower() for c in plan["arms"]["full"])
pretrained = torch.load(plan["dna_checkpoint"], map_location="cpu", weights_only=True)
model = cv.build_model(pretrained, 2222).eval()
stride = cv.embedding_stride(model)
with np.load(Path(plan["source"]) / "sites.npz", allow_pickle=False) as sites:
    inverse, splits, labels = (sites[k] for k in ("inverse", "row_splits", "labels"))
train_rows = np.flatnonzero(splits == 0)
data = Path(plan["dna_checkpoint"]).parent / "data"
split = cv.VariantSplit(data / "train_tokens.npy", labels[train_rows], 0)
rows = np.array([0, 1], dtype=np.int64)
for method in ("kmeans", "vqvae"):
    raw = np.load(clinvar / "codebooks" / method / "full" / "site_codes.npy", mmap_mode="r")
    codes = np.asarray(raw[inverse[train_rows[rows]]], dtype=np.int16)
    packed = split.batch(rows, codes, stride)
    assert packed.dtype == torch.int64
    with torch.inference_mode():
        logits = model.variant_logits(packed)
    assert torch.isfinite(logits).all()
    print("ClinVar no-PhyloP", method, "packing and CPU forward OK", tuple(logits.shape), flush=True)
