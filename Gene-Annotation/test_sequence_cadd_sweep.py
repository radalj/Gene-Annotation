"""Startup checks for genomic holdouts and position-level fusion."""

from unittest import TestCase, main
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from sequence_cadd_sweep import (
    SequenceClassifier, WindowSplit, get_windows, prepare_arrays, prepare_sampled_arrays, recover_chromosome_count,
    remove_overlap, scan_chromosome, sha256,
)
from standalone_hyenadna import HyenaDNAModel


class SequenceSweepTests(TestCase):
    def test_screen_packing_preserves_high_annotation_ids(self):
        dna = np.array([[3, 260, 517, 774]], dtype=np.uint16)
        loci = np.array([[0, 1, 2, 3]], dtype=np.int32)
        codes = np.array([0, 256, 513, 1024], dtype=np.int16)
        stride = 1032
        split = WindowSplit(dna, loci, np.array([0]), np.array([0]))
        with patch("sequence_cadd_sweep.DEVICE", "cpu"):
            packed = split.batch(np.array([0]), codes, stride).numpy()
        np.testing.assert_array_equal(packed % stride, dna)
        np.testing.assert_array_equal(packed // stride, codes.reshape(1, -1))

    def test_compact_arrays_keep_all_test_rows_and_remap_annotations(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, run = root / "source", root / "compact"
            arrays = source / "arrays"
            arrays.mkdir(parents=True)
            run.mkdir()
            windows = root / "windows.parquet"
            windows.write_bytes(b"fixture")
            source_manifest = dict(
                inputs=dict(dataset="screen", columns=["feature"], window_sha256=sha256(windows)),
                splits=dict(train=8, validation=8, test=4), test_sha256="test-row-fingerprint",
                chromosome_names=["chr1"])
            (source / "data_manifest.json").write_text(json.dumps(source_manifest))
            row_ids = np.arange(20, dtype=np.int32)
            offsets = np.column_stack((row_ids + 1, np.zeros(20, dtype=np.int32), row_ids + 1))
            labels = row_ids % 2
            split = np.repeat([0, 1, 2], [8, 8, 4])
            fixture = dict(dna=offsets.astype(np.uint16), offsets=offsets, labels=labels, split=split,
                           blocks=row_ids.astype(str), features=row_ids[:, None].astype(np.float32),
                           site_ref=np.repeat("A", 20), site_chrom=np.zeros(20), site_split=split)
            for name, array in fixture.items():
                np.save(arrays / f"{name}.npy", array)
            args = SimpleNamespace(dataset="screen", windows=windows, run=run, prepared_arrays_from=source,
                                   train_rows=4, val_rows=4)
            prepare_sampled_arrays(args, ("feature",))
            manifest = json.loads((run / "data_manifest.json").read_text())
            self.assertEqual(manifest["splits"], dict(train=4, validation=4, test=4))
            self.assertEqual(manifest["test_sha256"], source_manifest["test_sha256"])
            compact = run / "arrays"
            source_rows = np.load(compact / "source_rows.npy")
            np.testing.assert_array_equal(source_rows[-4:], row_ids[-4:])
            np.testing.assert_array_equal(np.load(compact / "labels.npy"), labels[source_rows])
            remapped = np.load(compact / "offsets.npy")
            np.testing.assert_array_equal(remapped[:, 1], 0)
            features = np.load(compact / "features.npy")
            np.testing.assert_array_equal(features[remapped[:, 0] - 1, 0], source_rows)
            prepare_sampled_arrays(args, ("feature",))

    def test_memmapped_full_data_preserves_positions_labels_and_splits(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, cadd = root / "run", root / "cadd"
            run.mkdir()
            cadd.mkdir()
            reference = root / "hg38.fa"
            rng = np.random.default_rng(42)
            sequences = {f"chr{i}": bytes(rng.choice(list(b"ACGT"), 64).astype(np.uint8)) for i in (1, 2)}
            payload, index = b"", []
            rows = []
            for label, (chrom, seq) in enumerate(sequences.items()):
                payload += f">{chrom}\n".encode()
                index.append(f"{chrom}\t64\t{len(payload)}\t64\t65\n")
                payload += seq + b"\n"
                pd.DataFrame(dict(Chrom=chrom, Pos=np.arange(1, 65), Ref=list(seq.decode()),
                                  feature=100 * label + np.arange(1, 65))).to_parquet(cadd / f"{chrom}_0.parquet")
                for part, split in enumerate(("train", "validation", "test")):
                    rows.append(dict(dataset_id=f"{chrom}_{split}", chromosome=chrom,
                                     start=8 * part, end=8 * (part + 1), strand="-" if label else "+",
                                     label=label, split=split))
            reference.write_bytes(payload)
            Path(f"{reference}.fai").write_text("".join(index))
            windows = root / "windows.parquet"
            pd.DataFrame(rows).to_parquet(windows)
            (root / "mapping.json").write_text(json.dumps(dict(reference=str(reference), windows_sha256=sha256(windows))))
            args = SimpleNamespace(run=run, cadd=cadd, reference=reference, windows=windows,
                                   dataset="cohn", train_rows=0, val_rows=0)
            def stop_before_second(shards, positions, refs, chrom, columns):
                if chrom == "chr2":
                    raise SystemExit(75)
                return scan_chromosome(shards, positions, refs, chrom, columns)

            with patch("sequence_cadd_sweep.scan_chromosome", side_effect=stop_before_second):
                with self.assertRaises(SystemExit):
                    prepare_arrays(args, ("feature",))
            self.assertFalse((run / "data_manifest.json").is_file())
            with patch("sequence_cadd_sweep.scan_chromosome", wraps=scan_chromosome) as scan:
                prepare_arrays(args, ("feature",))
            self.assertEqual([call.args[3] for call in scan.call_args_list], ["chr2"])
            arrays = {key: np.load(run / "arrays" / f"{key}.npy", mmap_mode="r")
                      for key in ("features", "dna", "offsets", "labels", "split", "site_split")}
            manifest = json.loads((run / "data_manifest.json").read_text())
            self.assertEqual(manifest["splits"], dict(train=2, validation=2, test=2))
            saved = pd.read_csv(run / "example_splits.csv")
            for label, chrom in enumerate(("chr1", "chr2")):
                archive = run / "arrays" / f"{chrom}.npz"
                group = saved[saved.chromosome == chrom]
                self.assertEqual(recover_chromosome_count(
                    archive, arrays["offsets"], group, 1 + 24 * label), 24)
                corrupted = arrays["offsets"].copy()
                corrupted[group.index[0]] = 0
                self.assertIsNone(recover_chromosome_count(archive, corrupted, group, 1 + 24 * label))
            for row in saved.itertuples():
                positions = np.arange(row.start + 1, row.end + 1)
                if row.strand == "-":
                    positions = positions[::-1]
                sites = arrays["offsets"][row.Index] - 1
                np.testing.assert_array_equal(arrays["features"][sites, 0], 100 * row.label + positions)
                np.testing.assert_array_equal(arrays["site_split"][sites], arrays["split"][row.Index])
                self.assertEqual(arrays["labels"][row.Index], row.label)
            rows = np.flatnonzero(arrays["split"] == 1)
            split = WindowSplit(arrays["dna"], arrays["offsets"], arrays["labels"][rows], rows)
            codes = np.arange(len(arrays["features"]) + 1)
            with patch("sequence_cadd_sweep.DEVICE", "cpu"):
                batch = split.batch(np.array([1, 0]), codes, 12).numpy()
            source = rows[[1, 0]]
            np.testing.assert_array_equal(batch, arrays["dna"][source] + 12 * codes[arrays["offsets"][source]])
            prepare_arrays(args, ("feature",))
            args.train_rows = 1
            with self.assertRaisesRegex(ValueError, "Cached sequence"):
                prepare_arrays(args, ("feature",))

    def test_legacy_cohn_manifest_and_screen_chromosomes(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            path = folder / "windows.parquet"
            frame = pd.DataFrame(dict(dataset_id=["a", "b", "c"], chromosome=["chr1"] * 3,
                                      start=[0, 10, 20], end=[5, 15, 25], strand=["+"] * 3,
                                      label=[0, 1, 0], split=["train", "validation", "test"]))
            frame.to_parquet(path, index=False)
            reference = folder / "hg38.fa"
            (folder / "mapping.json").write_text(json.dumps(dict(
                windows_sha256=sha256(path), reference=str(reference))))
            self.assertEqual(len(get_windows(SimpleNamespace(
                dataset="cohn", windows=path, reference=reference))), 3)
            frame["chromosome"] = ["9", "chr8", "1"]
            frame["region_id"] = frame.dataset_id
            frame["window_start"] = frame.start
            frame.to_parquet(path, index=False)
            result = get_windows(SimpleNamespace(dataset="screen", windows=path))
            self.assertEqual(result.chromosome.tolist(), ["chr9", "chr8", "chr1"])

    def test_cross_split_overlap_is_half_open_and_chromosome_specific(self):
        candidates = pd.DataFrame({"chromosome": ["chr1", "chr1", "chr1", "chr2"],
                                   "start": [0, 4, 8, 4], "end": [4, 9, 10, 9]})
        heldout = pd.DataFrame({"chromosome": ["chr1"], "start": [4], "end": [8]})
        self.assertEqual(remove_overlap(candidates, heldout).index.to_list(), [0, 2, 3])

    def test_zero_start_and_position_specific_gradient(self):
        dna = HyenaDNAModel(d_model=8, n_layer=1, d_inner=16, vocab_size=12, use_head=True,
                            n_classes=2, layer=dict(l_max=16, emb_dim=5, filter_order=16)).eval()
        base = torch.full((2, 16), 7)
        baseline = dna(base)
        model = SequenceClassifier(dna, False).eval()
        packed = base.clone()
        packed[0, 4] += 17 * model.annotation_stride
        packed[1, 4] += 529 * model.annotation_stride
        torch.testing.assert_close(model.variant_logits(packed), baseline)
        loss = torch.nn.functional.cross_entropy(model.variant_logits(packed), torch.tensor([0, 1]))
        loss.backward()
        embedding = model.model.backbone.embeddings
        self.assertTrue(embedding.dna.word_embeddings.weight.grad[7].abs().sum() > 0)
        for row in (17, 529):
            self.assertTrue(embedding.annotation.weight.grad[row].abs().sum() > 0)
        self.assertTrue(embedding.annotation.weight.grad[0].eq(0).all())


if __name__ == "__main__":
    main()
