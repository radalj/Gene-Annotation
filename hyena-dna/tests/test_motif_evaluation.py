"""Scientific accounting checks; independent of PyTorch/GPU dependencies."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate_motif_predictions import (
    Motif, aggregate_blocks, decode_tokens, matched_controls, overlap_blocks,
    paired_comparison, read_jaspar, scan_motif, sufficient_stats, summarize,
)


class MotifEvaluationTests(unittest.TestCase):
    def test_scan_both_strands_and_exclude_unknown_bases(self):
        # Nonpalindromic ACG motif and its reverse complement CGT.
        p = np.full((3, 4), .01)
        p[np.arange(3), [0, 1, 2]] = .97
        motif = Motif('fixture', 'ACG', p)
        bases = np.array([0, 1, 2, -1, 1, 2, 3])
        mask, core, hits = scan_motif(bases, motif, threshold=.99)
        self.assertEqual(hits, [(0, '+'), (4, '-')])
        np.testing.assert_array_equal(mask, [True, True, True, False, True, True, True])
        np.testing.assert_array_equal(core, mask)
        self.assertEqual(scan_motif(bases[:2], motif)[2], [])

    def test_overlapping_hits_count_positions_once(self):
        p = np.array([[.97, .01, .01, .01]] * 3)
        mask, _, hits = scan_motif(np.zeros(4, int), Motif('fixture', 'AAA', p), .99)
        self.assertEqual(len(hits), 2)
        self.assertEqual(mask.sum(), 4)

    def test_jaspar_parsing_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'motifs.jaspar'
            path.write_text('>M1 name\nA [ 10 0 ]\nC [ 0 10 ]\nG [ 0 0 ]\nT [ 0 0 ]\n')
            motif, = read_jaspar(path)
            self.assertEqual(motif.name, 'name')
            np.testing.assert_allclose(motif.probabilities.sum(axis=1), 1)
            path.write_text('>broken\nA [ 1 2 ]\n')
            with self.assertRaises(ValueError):
                read_jaspar(path)

    def test_controls_same_true_base_and_no_replacement(self):
        bases = np.tile(np.arange(4), 40)
        motif = np.zeros(len(bases), bool)
        motif[40:80] = True
        selected = np.ones(len(bases), bool)
        inside, outside = matched_controls(bases, selected, motif, 42)
        self.assertGreater(inside.sum(), 0)
        self.assertFalse((inside & outside).any())
        self.assertFalse((inside & ~motif).any())
        self.assertFalse((outside & motif).any())
        np.testing.assert_array_equal(np.bincount(bases[inside], minlength=4),
                                      np.bincount(bases[outside], minlength=4))
        a, b = matched_controls(bases, selected, motif, 42)
        np.testing.assert_array_equal(a, inside)
        np.testing.assert_array_equal(b, outside)
        # Even short windows must preserve the input shape.
        a, b = matched_controls(bases[:4], selected[:4], motif[:4], 42)
        self.assertEqual(len(a), 4)
        self.assertFalse(b.any())

    def test_metrics_use_only_scored_positions(self):
        truth = np.array([0, 1, -1])
        probabilities = np.array([[.7, .1, .1, .1], [.6, .2, .1, .1], [.25] * 4])
        result = summarize(sufficient_stats(truth, np.log(probabilities), np.array([True, True, False])))
        self.assertEqual(result['n'], 2)
        self.assertEqual(result['accuracy'], .5)
        self.assertAlmostEqual(result['true_probability'], .45)
        self.assertAlmostEqual(result['nll'], -np.log(.7 * .2) / 2)
        self.assertIsNone(summarize(np.zeros(18))['accuracy'])

    def test_difference_in_differences_and_nll_direction(self):
        def make(prob):
            return np.tile(sufficient_stats(np.array([0]), np.log([[prob, (1-prob)/3,
                            (1-prob)/3, (1-prob)/3]]), np.array([True])), (3, 1))
        baseline = {key: make(.4) for key in ('overall', 'motif', 'matched_motif', 'matched_background')}
        candidate = {key: make(.6 if key != 'matched_background' else .4) for key in baseline}
        report = paired_comparison(candidate, baseline, 20, 42)
        gain = report['true_probability']['motif_specific_gain']
        self.assertAlmostEqual(gain['gain'], .2)
        np.testing.assert_allclose(gain['paired_bootstrap_95ci'], [.2, .2])
        self.assertGreater(report['nll']['motif_specific_gain']['gain'], 0)
        null = paired_comparison(baseline, baseline, 20, 42)
        self.assertEqual(null['nll']['motif_specific_gain']['gain'], 0)
        self.assertIsNone(paired_comparison(candidate, baseline, 0, 42)
                          ['nll']['motif']['paired_bootstrap_95ci'])

    def test_overlapping_regions_are_bootstrapped_together(self):
        blocks = overlap_blocks(['1', '1', '1', '2', '1'],
                                [20, 0, 10, 0, 30], [31, 11, 21, 50, 40])
        self.assertEqual(len(set(blocks[:3])), 1)
        self.assertEqual(blocks[4], blocks[0])  # Transitive overlap.
        self.assertNotEqual(blocks[3], blocks[0])
        values = np.arange(5 * 18).reshape(5, 18)
        total = aggregate_blocks({'motif': values}, blocks)['motif']
        np.testing.assert_array_equal(total.sum(axis=0), values.sum(axis=0))

    def test_decode_annotation_independent_base_identity(self):
        np.testing.assert_array_equal(decode_tokens([0, 1, 2, 3, 7, 8, 22], 4),
                                      [-1, -1, -1, 0, 0, 1, 3])
        with self.assertRaises(ValueError):
            decode_tokens([23], 4)


if __name__ == '__main__':
    unittest.main()
