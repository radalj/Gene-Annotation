"""Regression tests for complete coverage, stable effective batches and interrupted fits."""

from argparse import ArgumentParser
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import clinvar_subset_sweep as sweep


def settings(run, **overrides):
    parser = ArgumentParser()
    sweep.training_arguments(parser)
    args = parser.parse_args([])
    args.run = run
    args.epochs = 2
    args.min_epochs = 1
    args.patience = 2
    args.batch_size = 2
    args.effective_batch_size = 8
    args.warmup_steps = 1
    args.checkpoint_steps = 1
    for name, value in overrides.items():
        setattr(args, name, value)
    return args


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.annotation_stride = 16
        self.backbone = nn.Linear(3, 4)
        self.classifier = nn.Linear(4, 2)

    def variant_logits(self, inputs):
        return self.classifier(self.backbone(inputs).tanh())


def factory(pretrained, seed):
    torch.manual_seed(seed)
    return TinyModel()


class TinySplit:
    def __init__(self):
        self.features = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 24
        self.labels = np.array([0, 0, 0, 0, 0, 0, 1, 1])
        self.indices = np.arange(8)

    def batch(self, rows, codes, stride):
        return self.features[rows]


class CompleteSweepTests(TestCase):
    def test_clinvar_family_scope_scores_only_full_and_family_removals(self):
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            families = sweep.FEATURE_FAMILIES
            arms, contrasts, interactions = sweep.full_subset_design(families)
            plan = dict(arms=arms, families=families, controls=["dna", "coverage"], test_sha256="fixture",
                        test_rows=1, contrasts=contrasts, interactions=interactions)
            sweep.write(run / "plan.json", plan)
            scored = set()
            pilot_fits = []
            diagnostics = dict(stop_reason="validation_plateau", epochs_trained=8,
                               diagnostics={}, quality_flags=[])

            def fake_train(directory, seed, *positional, **kwargs):
                directory.mkdir(parents=True)
                result = dict(auprc=.7, **diagnostics)
                sweep.write(directory / "validation.json", result)
                if "lr_pilot" in directory.parts:
                    pilot_fits.append((directory.parent.name, seed))
                return result

            def fake_test(directory, seed, *positional, **kwargs):
                key = (*directory.parts[-3:-1], seed)
                self.assertNotIn(key, scored)
                scored.add(key)
                sweep.write(directory / "test_results.json", dict(
                    rows=1, test_sha256="fixture", best_epoch=8, accuracy=.5,
                    auroc=.5, auprc_average_precision=.5, f1=.5))

            with patch.object(sweep, "train_variant", side_effect=fake_train), patch.object(
                    sweep, "score_test", side_effect=fake_test):
                for index in range(2):
                    args = settings(run, stage="pilot", scope="family-removals", pilot_seeds=1,
                                    shards=2, shard_index=index)
                    sweep.run_comparisons(args, plan, None, [None] * 3, lambda *args: [None] * 3)
                for index in range(4):
                    args = settings(run, stage="sweep", scope="family-removals", pilot_seeds=1,
                                    shards=4, shard_index=index)
                    sweep.run_comparisons(args, plan, None, [None] * 3, lambda *args: [None] * 3)
            self.assertEqual(pilot_fits, [(str(rate), sweep.SEEDS[0]) for rate in sweep.LEARNING_RATES])
            expected = {(method, arm, seed) for method in sweep.METHODS
                        for arm in ("full", *(f"drop_{family}" for family in families))
                        for seed in sweep.SEEDS}
            self.assertEqual(scored, expected)
            sweep.run_comparisons(settings(run, stage="finalize", scope="family-removals"), plan, None, None, None)
            self.assertEqual(sweep.read(run / "sweep_progress.json"), {
                "saved_evaluations": 42, "planned_evaluations": 42, "complete": True,
            })
            self.assertEqual(len((run / "subset_effects.csv").read_text().splitlines()), 13)

    def test_parallel_stages_preserve_completed_rows_and_assign_each_fit_once(self):
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            families = {"one": ["a"], "related": ["b", "c"], "other": ["d"]}
            arms, contrasts, interactions = sweep.full_subset_design(families)
            plan = dict(arms=arms, controls=["dna", "coverage"], test_sha256="fixture",
                        test_rows=1, contrasts=contrasts, interactions=interactions)
            sweep.write(run / "plan.json", plan)
            calls = Counter()
            codes_by_worker = {}
            diagnostics = {"stop_reason": "validation_plateau", "epochs_trained": 8,
                           "diagnostics": {}, "quality_flags": []}

            def fake_train(directory, seed, *positional, **kwargs):
                if (directory / "validation.json").exists():
                    return sweep.read(directory / "validation.json")
                calls[directory.relative_to(run).as_posix()] += 1
                directory.mkdir(parents=True, exist_ok=True)
                result = dict(auprc=.5, **diagnostics)
                sweep.write(directory / "validation.json", result)
                for name in ("best.pt", "history.json", "training_config.json"):
                    (directory / name).write_text("{}")
                return result

            def fake_test(directory, seed, *positional, **kwargs):
                self.assertFalse((directory / "test_results.json").exists())
                metrics = dict(accuracy=.5, auroc=.5, auprc_average_precision=.5, f1=.5)
                sweep.write(directory / "test_results.json",
                            dict(rows=1, test_sha256="fixture", best_epoch=8, **metrics))

            args = settings(run, stage="prepare")
            sweep.run_comparisons(args, plan, None, None, None)
            with patch.object(sweep, "train_variant", side_effect=fake_train), patch.object(
                    sweep, "score_test", side_effect=fake_test):
                for index in range(6):
                    args = settings(run, stage="pilot", shards=6, shard_index=index)
                    sweep.run_comparisons(args, plan, None, [None] * 3, lambda *args: [None] * 3)
                for index in (0, 1, 2, 3, 0):
                    args = settings(run, stage="sweep", shards=4, shard_index=index)

                    def codes(method, arm):
                        codes_by_worker[method, arm] = index
                        return [None] * 3

                    sweep.run_comparisons(args, plan, None, [None] * 3, codes)
            for method in sweep.METHODS:
                self.assertEqual(codes_by_worker[method, "full"], codes_by_worker[method, "shuffled"])
            self.assertTrue(all(count == 1 for count in calls.values()))
            sweep.run_comparisons(settings(run, stage="finalize"), plan, None, None, None)
            result = sweep.read(run / "sweep_progress.json")
            self.assertEqual(result["saved_evaluations"], 3 * (2 + 2 * len(arms)))
            self.assertTrue(result["complete"])

    def test_every_column_has_removal_and_family_conditioned_addback(self):
        for families in (sweep.FEATURE_FAMILIES, {"single": ["a"], "related": ["b", "c"], "other": ["d", "e"]}):
            arms, contrasts, pairs = sweep.full_subset_design(families)
            columns = {column for group in families.values() for column in group}
            for kind in ("column_removal", "column_restore"):
                self.assertEqual({row["feature"] for row in contrasts if row["kind"] == kind}, columns)
            for row in contrasts:
                if row["kind"] == "column_removal":
                    self.assertEqual(set(arms[row["without"]]), columns - {row["feature"]})
                if row["kind"] == "column_restore":
                    absent = set(families[row["family"]])
                    self.assertEqual(set(arms[row["with"]]), (columns - absent) | {row["feature"]})
            self.assertEqual(len(pairs), len(families) * (len(families) - 1) // 2)

    def test_full_data_is_default_and_all_arms_reach_test(self):
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            args = settings(run)
            self.assertEqual((args.train_rows, args.val_rows), (0, 0))
            families = {"one": ["a"], "related": ["b", "c"]}
            arms, _, pairs = sweep.full_subset_design(families)
            plan = dict(arms=arms, controls=["dna", "coverage"], test_sha256="fixture")
            called = []
            def fake_train(directory, seed, *positional, **kwargs):
                directory.mkdir(parents=True, exist_ok=True)
                for name in ("best.pt", "history.json", "training_config.json"):
                    (directory / name).write_text("{}")
                result = dict(auprc=.5, stop_reason="validation_plateau", epochs_trained=8,
                              diagnostics={}, quality_flags=[])
                sweep.write(directory / "validation.json", result)
                return result
            def fake_test(directory, seed, *positional, **kwargs):
                fixed = sweep.read(run / "test_plan.json")
                self.assertEqual(set(fixed["arms"]["kmeans"]), set(arms))
                called.append((directory.parent.name, seed))
            with patch.object(sweep, "train_variant", side_effect=fake_train), patch.object(
                    sweep, "score_test", side_effect=fake_test), patch.object(sweep, "report_sweep"):
                sweep.run_comparisons(args, plan, None, [None] * 3, lambda *args: [None] * 3)
            self.assertEqual(len(called), 3 * (2 + 2 * len(arms)))
            self.assertTrue(all(sum(arm == name for name, _ in called) == 6 for arm in arms))

    def test_microbatch_loss_matches_effective_batch_and_resume(self):
        split = TinySplit()
        with TemporaryDirectory() as temporary, patch.object(sweep, "DEVICE", "cpu"):
            run = Path(temporary)
            codes = [None] * 3
            args = settings(run)
            sweep.train_variant(run / "small", 17, None, (split, split), codes, args, 1e-3, factory=factory)
            large_args = settings(run, batch_size=8)
            sweep.train_variant(run / "large", 17, None, (split, split), codes, large_args, 1e-3, factory=factory)
            small = torch.load(run / "small/latest.pt", weights_only=True)
            large = torch.load(run / "large/latest.pt", weights_only=True)
            for name in small["model"]:
                torch.testing.assert_close(small["model"][name], large["model"][name])
            save = sweep.save_checkpoint
            def interrupted(path, state):
                save(path, state)
                if path.name == "latest.pt":
                    raise SystemExit(75)
            with patch.object(sweep, "save_checkpoint", side_effect=interrupted):
                with self.assertRaises(SystemExit):
                    sweep.train_variant(run / "resume", 17, None, (split, split), codes, args, 1e-3, factory=factory)
            sweep.write(run / "checkpoint_policy.json", {"optimizer_steps": 2})
            sweep.train_variant(run / "resume", 17, None, (split, split), codes, args, 1e-3, factory=factory)
            self.assertEqual(sweep.read(run / "resume/training_config.json")["checkpoint_steps"], 1)
            self.assertEqual(sweep.read(run / "resume/live_progress.json")["checkpoint_interval_steps"], 2)
            resumed = torch.load(run / "resume/latest.pt", weights_only=True)
            self.assertEqual(small["progress"], resumed["progress"])
            for name in small["model"]:
                torch.testing.assert_close(small["model"][name], resumed["model"][name], rtol=0, atol=0)
            result = sweep.read(run / "resume/validation.json")
            self.assertEqual(result["epochs_trained"], 2)
            self.assertIn("diagnostics", result)

    def test_completed_base_tokens_are_reused_on_resume(self):
        rng = np.random.default_rng(42)
        values = rng.normal(size=(64, 1)).astype(np.float32)
        sites = dict(features=values, site_ref=np.repeat(list(sweep.BASES), 16),
                     covered=np.ones(len(values), dtype=bool))
        fit = np.arange(len(values)).reshape(4, 16)
        with TemporaryDirectory() as temporary, patch.object(sweep, "CODES", 2):
            run = Path(temporary)
            reference = sweep.encode_subset(run, "reference", "kmeans", ["feature"], sites, fit, ["feature"])
            persist = sweep.write

            def interrupt(path, data):
                persist(path, data)
                if path.name == "encoding_progress.json" and data["base_index"] == 2:
                    raise SystemExit(75)

            with patch.object(sweep, "write", side_effect=interrupt), self.assertRaises(SystemExit):
                sweep.encode_subset(run, "resume", "kmeans", ["feature"], sites, fit, ["feature"])
            with patch.object(sweep, "MiniBatchKMeans", wraps=sweep.MiniBatchKMeans) as fit_model:
                resumed = sweep.encode_subset(run, "resume", "kmeans", ["feature"], sites, fit, ["feature"])
            self.assertEqual(fit_model.call_count, 2)
            np.testing.assert_array_equal(reference, resumed)


if __name__ == "__main__":
    main()
