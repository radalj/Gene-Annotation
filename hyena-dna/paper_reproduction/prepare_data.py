"""Download official v0 text files and verify membership against cached splits."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import urllib.request
import uuid
from zipfile import ZipFile

import pyarrow.parquet as pq


DATASETS = {
    "cohn": ("human_enhancers_cohn", "a5e78f0ee8553f1f966af04af352a34d", 20843, 6948, 500),
    "ensembl": ("human_enhancers_ensembl", "ea4351cc887838ba21254e03b8266cc7", 123872, 30970, 573),
}


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def align_label_order(base):
    """Arrange directory entries to satisfy the unmodified loader's label map.

    BeeGFS may enumerate the same two class names differently in two parent
    directories. Move the existing class directories into a parent with the
    required entry order. File contents and ordering within each class stay put.
    """
    labels = ["negative", "positive"]
    for split in ("train", "test"):
        folder = base / split
        if [p.name for p in folder.iterdir()] == labels:
            continue
        if {p.name for p in folder.iterdir()} != set(labels):
            raise ValueError(f"Unexpected class directories: {folder}")
        for _ in range(64):
            candidate = base / f".{split}-layout-{uuid.uuid4().hex}"
            candidate.mkdir()
            try:
                for label in labels:
                    (folder / label).rename(candidate / label)
                if [p.name for p in candidate.iterdir()] == labels:
                    folder.rmdir()  # Empty parent only; all sequence files stay in their class directories.
                    candidate.rename(folder)
                    break
            finally:
                if candidate.exists():
                    folder.mkdir(exist_ok=True)
                    for label in labels:
                        if (candidate / label).exists():
                            (candidate / label).rename(folder / label)
                    candidate.rmdir()
        else:
            raise ValueError(f"Cannot establish a consistent upstream class order: {folder}")
        if [p.name for p in folder.iterdir()] != labels:
            raise ValueError("Class order changed after aligning the input layout")


def prepare(run):
    manifest = {"source": "https://zenodo.org/records/16605299", "datasets": {}}
    for short, (name, md5, n_train, n_test, max_length) in DATASETS.items():
        archive = run / "data" / f"{name}_v0.zip"
        if not archive.exists() or digest(archive, "md5") != md5:
            url = f"https://zenodo.org/records/16605299/files/{archive.name}?download=1"
            with urllib.request.urlopen(url, timeout=240) as source, archive.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
        if digest(archive, "md5") != md5:
            raise ValueError(f"Official archive checksum mismatch: {name}")
        base = run / "data" / "genomic_benchmark" / name
        fresh = not base.exists()
        # Create both class directories in the same order in both splits. The
        # upstream loader enumerates directories rather than sorting labels.
        for split in ("train", "test"):
            for label in ("negative", "positive"):
                (base / split / label).mkdir(parents=True, exist_ok=True)
        with ZipFile(archive) as source:
            members = []
            for member in source.infolist():
                parts = Path(member.filename).parts
                if member.is_dir() or len(parts) != 4 or parts[0] != name:
                    continue
                _, split, label, filename = parts
                if split not in ("train", "test") or label not in ("negative", "positive") or filename in (".", ".."):
                    raise ValueError(f"Unexpected archive member: {member.filename}")
                members.append((split, label, filename, member))
            if len(members) != n_train + n_test:
                raise ValueError(f"Unexpected number of text files in {name}: {len(members)}")
            for split, label, filename, member in members:
                target = base / split / label / filename
                if fresh or not target.exists():
                    target.write_bytes(source.read(member))
                elif target.stat().st_size != member.file_size:
                    raise ValueError(f"Existing sequence file has the wrong size: {target}")
        align_label_order(base)
        entry = {"archive_md5": md5, "archive_sha256": digest(archive), "max_length": max_length,
                 "label_order_aligned_for_original_loader": True, "splits": {}}
        for split, expected in (("train", n_train), ("test", n_test)):
            labels = [p.name for p in (base / split).iterdir()]
            if labels != [p.name for p in (base / "train").iterdir()]:
                raise ValueError("Upstream directory-based label mapping differs across splits")
            actual = Counter()
            order_hash = hashlib.sha256()
            lengths = []
            for label in labels:
                for path in (base / split / label).iterdir():
                    raw = path.read_bytes()
                    seq = raw.decode("utf-8")
                    actual[(seq.strip(), ("negative", "positive").index(label))] += 1
                    order_hash.update(str(path.relative_to(base)).encode() + b"\0" + raw)
                    lengths.append(len(seq))
            cached = Path.home() / "datasets" / f"hyenadna-{short}" / f"{split}.parquet"
            table = pq.read_table(cached, columns=["seq", "label"])
            reference = Counter(zip(table["seq"].to_pylist(), table["label"].to_pylist()))
            if sum(actual.values()) != expected or actual != reference:
                raise ValueError(f"Official {name}/{split} differs from cached data")
            if max(lengths) > max_length:
                raise ValueError(f"Unexpected truncation in {name}/{split}")
            entry["splits"][split] = {
                "rows": expected, "labels_in_upstream_order": labels,
                "ordered_files_sha256": order_hash.hexdigest(),
                "cached_parquet_sha256": digest(cached), "membership_matches_cached_parquet": True,
                "raw_sequence_length_min": min(lengths), "raw_sequence_length_max": max(lengths),
            }
        manifest["datasets"][short] = entry
        print(json.dumps(entry), flush=True)
    (run / "official_dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    prepare(parser.parse_args().run)
