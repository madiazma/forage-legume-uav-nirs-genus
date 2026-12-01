from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genus_analysis import sets, batch, preprocessing


class TestsBatch(unittest.TestCase):
    def test_each_batch_stays_with_mean_0_and_deviation_1(self):
        generator = np.random.default_rng(0)
        batch_ = np.repeat(["a", "b", "c"], [20, 35, 15])
        X = generator.normal(size=(70, 4)) + np.repeat([[0.0], [5.0], [-3.0]], [20, 35, 15], axis=0)
        Z = batch.correct_per_batch(X, batch_)
        for value in ("a", "b", "c"):
            self.assertTrue(np.allclose(Z[batch_ == value].mean(axis=0), 0, atol=1e-12))
            self.assertTrue(np.allclose(Z[batch_ == value].std(axis=0), 1))

    def test_removes_a_effect_pure_of_batch(self):
        batch_ = np.repeat([0, 1], 50)
        X = np.random.default_rng(1).normal(size=(100, 3)) + batch_[:, None] * 10
        Z = batch.correct_per_batch(X, batch_)
        self.assertLess(abs(Z[batch_ == 0].mean() - Z[batch_ == 1].mean()), 1e-10)

    def test_not_modifies_the_inputs_and_tolerates_variables_constant(self):
        X = np.ones((6, 2))
        X[:, 1] = np.arange(6)
        dup = X.copy()
        Z = batch.correct_per_batch(X, np.array([0, 0, 0, 1, 1, 1]))
        self.assertTrue(np.array_equal(X, dup))
        self.assertTrue(np.isfinite(Z).all())


class TestsPreprocessing(unittest.TestCase):
    def test_snv_leaves_each_spectrum_with_mean_0_and_deviation_1(self):
        X = np.random.default_rng(2).normal(loc=3, scale=2, size=(5, 200))
        Z = preprocessing.snv(X)
        self.assertTrue(np.allclose(Z.mean(axis=1), 0))
        self.assertTrue(np.allclose(Z.std(axis=1, ddof=1), 1))

    def test_snv_removes_effects_multiplicative_and_additive(self):
        base = np.sin(np.linspace(0, 6, 300))
        X = np.vstack([base, 2.5 * base + 4.0])
        Z = preprocessing.snv(X)
        self.assertTrue(np.allclose(Z[0], Z[1]))

    def test_derivative_removes_shift_of_baseline(self):
        base = np.sin(np.linspace(0, 6, 300))
        X = np.vstack([base, base + 7.0])
        D = preprocessing.derivative_sg(X)
        self.assertTrue(np.allclose(D[0], D[1]))


class TestsSets(unittest.TestCase):
    def test_metrics_perfect_and_to_chance(self):
        y = np.repeat(["A", "B", "C"], 10)
        perfect = sets.metrics_subset(y, y)
        self.assertEqual(perfect["accuracy"], 1.0)
        self.assertEqual(perfect["mcc"], 1.0)
        constant = sets.metrics_subset(y, np.repeat("A", 30))
        self.assertAlmostEqual(constant["kappa_cohen"], 0.0)
        self.assertAlmostEqual(constant["balanced_accuracy"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
