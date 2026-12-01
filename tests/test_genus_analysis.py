from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genus_analysis import metrics, models, robustness


def data_with_classes(n_classes: int = 8, per_category: int = 15, n_variables: int = 30, signal_: float = 0.0,
                     seed: int = 0):
    generator = np.random.default_rng(seed)
    y = np.repeat([f"G{i}" for i in range(n_classes)], per_category).astype(object)
    X = generator.normal(size=(len(y), n_variables))
    for i in range(n_classes):
        X[y == f"G{i}", i % n_variables] += signal_
    return X, y


class TestsPLSDA(unittest.TestCase):
    def test_prefix_of_components_equals_to_fitted_direct(self):
        X, y = data_with_classes(signal_=3.0)
        full = models.PLSDA(12).fit(X, y)
        for n in (1, 4, 9):
            direct = models.PLSDA(n).fit(X, y).predict(X)
            self.assertTrue(np.array_equal(full.predict(X, n), direct), f"n={n}")

    def test_predict_multiple_clips_n_larger_to_available(self):
        X, y = data_with_classes(n_variables=5, signal_=3.0)
        model = models.PLSDA(50).fit(X, y)
        output = model.predict_multiple(X, [1, 5, 40])
        self.assertTrue(np.array_equal(output[5], output[40]))


class TestsLeakageOfInformation(unittest.TestCase):
    def test_standardization_not_uses_statistics_of_test(self):
        X, _ = data_with_classes()
        tr, te = np.arange(0, 90), np.arange(90, 120)
        base_tr, _ = models.standardize_blocks([X], tr, te)
        X_altered = X.copy()
        X_altered[te] += 1000.0
        altered_tr, _ = models.standardize_blocks([X_altered], tr, te)
        self.assertTrue(np.allclose(base_tr, altered_tr))

    def test_without_signal_the_accuracy_is_nearest_to_chance(self):
        X, y = data_with_classes(signal_=0.0)
        result = models.cross_validation_plsda([X], y, grid=range(1, 11))
        chance = 1 / 8
        self.assertLess(np.mean(result.predicted == y), chance + 0.15)

    def test_with_signal_the_accuracy_is_high(self):
        X, y = data_with_classes(signal_=6.0)
        result = models.cross_validation_plsda([X], y, grid=range(1, 11))
        self.assertGreater(np.mean(result.predicted == y), 0.85)
        self.assertEqual(len(result.components_per_fold), 5)

    def test_random_forest_without_signal_close_of_chance(self):
        X, y = data_with_classes(signal_=0.0)
        result = models.cross_validation_rf([X], y, n_trees=50)
        self.assertLess(np.mean(result.predicted == y), 1 / 8 + 0.15)


class TestsAssignmentClusterGenus(unittest.TestCase):
    def test_correspondence_perfect(self):
        genus = np.repeat(["A", "B", "C"], 20).astype(object)
        labels = np.repeat([2, 0, 1], 20)
        _, predicted, _ = metrics.assign_genus_to_clusters(labels, genus)
        self.assertTrue(np.array_equal(predicted, genus))

    def test_clusters_leftover_remain_unassigned(self):
        genus = np.repeat(["A", "B"], 30).astype(object)
        labels = np.tile([0, 1, 2], 20)
        _, predicted, _ = metrics.assign_genus_to_clusters(labels, genus)
        self.assertIn(metrics.UNASSIGNED, set(predicted))

    def test_permutation_detects_structure_and_not_invents_chance(self):
        generator = np.random.default_rng(1)
        genus = np.repeat([f"G{i}" for i in range(6)], 25).astype(object)
        aligned = metrics.permutation_test_assignment(np.repeat(np.arange(6), 25), genus, n_permutations=200)
        random = metrics.permutation_test_assignment(generator.integers(0, 6, len(genus)), genus,
                                                           n_permutations=200)
        self.assertLess(aligned["p_permutation"], 0.02)
        self.assertGreater(random["p_permutation"], 0.05)
        self.assertGreater(random["accuracy_null_mean"], 1 / 6)

    def test_metrics_vs_genus_with_partition_identical(self):
        X, y = data_with_classes(signal_=6.0)
        labels = np.array([int(g[1:]) for g in y])
        m = metrics.metrics_vs_genus(X, labels, y)
        self.assertAlmostEqual(m["ari_vs_genus"], 1.0)
        self.assertAlmostEqual(m["nmi_vs_genus"], 1.0)


class TestsEnrichmentAndSummary(unittest.TestCase):
    def test_fisher_detects_genus_concentrated(self):
        genus = np.array(["A"] * 20 + ["B"] * 40 + ["C"] * 40, dtype=object)
        labels = np.array([0] * 20 + [0] * 5 + [1] * 35 + [1] * 40)
        table = metrics.enrichment_fisher(labels, genus)
        row = table[(table["cluster"] == 0) & (table["genus"] == "A")].iloc[0]
        self.assertTrue(row["significant"])
        self.assertEqual((row["n_cluster"], row["N_total"]), (20, 20))
        self.assertTrue(np.isinf(row["odds_ratio"]) or row["odds_ratio"] > 10)

    def test_baselines(self):
        base = metrics.baseline(np.array(["A"] * 6 + ["B"] * 3 + ["C"] * 1, dtype=object))
        self.assertAlmostEqual(base["baseline_majority"], 0.6)
        self.assertAlmostEqual(base["baseline_chance_proportional"], 0.36 + 0.09 + 0.01)

    def test_recall_per_genus_not_groups_genera(self):
        true = np.array(["A", "A", "B", "C"], dtype=object)
        pred = np.array(["A", "B", "B", "A"], dtype=object)
        table = metrics.recall_per_genus(true, pred).set_index("genus")
        self.assertEqual(list(table.index), ["A", "B", "C"])
        self.assertAlmostEqual(table.loc["A", "recall"], 0.5)
        self.assertAlmostEqual(table.loc["C", "recall"], 0.0)


class TestsRobustness(unittest.TestCase):
    @staticmethod
    def two_groups(n=80, separation=6.0, seed=0):
        generator = np.random.default_rng(seed)
        X = np.vstack([generator.normal(0, 0.3, (n, 3)), generator.normal(separation, 0.3, (n, 3))])
        return X, np.repeat([0, 1], n)

    def test_cramers_v_association_perfect_e_independence(self):
        self.assertGreater(robustness.cramers_v_corrected(np.array([[50, 0], [0, 50]])), 0.95)
        self.assertAlmostEqual(robustness.cramers_v_corrected(np.array([[25, 25], [25, 25]])), 0.0, places=6)

    def test_bootstrap_with_groups_separate_is_stable_and_persists(self):
        X, reference = self.two_groups()
        genus = np.array(["A"] * 80 + ["B"] * 80, dtype=object)
        aris, persistence = robustness.bootstrap_stability(X, reference, genus, k=2, n_iterations=30, n_init=3)
        self.assertGreater(np.median(aris), 0.95)
        self.assertGreaterEqual(persistence["n_iterations_significant"].min(), 27)

    def test_bootstrap_without_relation_with_the_genus_not_persists(self):
        X, reference = self.two_groups()
        genus = np.random.default_rng(3).choice([f"G{i}" for i in range(6)], size=len(X)).astype(object)
        _, persistence = robustness.bootstrap_stability(X, reference, genus, k=2, n_iterations=30, n_init=3)
        maximum = persistence["n_iterations_significant"].max() if len(persistence) else 0
        self.assertLessEqual(maximum, 6)

    def test_bootstrap_is_reproducible_with_seed(self):
        X, reference = self.two_groups(n=40)
        genus = np.array(["A"] * 40 + ["B"] * 40, dtype=object)
        a1, _ = robustness.bootstrap_stability(X, reference, genus, k=2, n_iterations=10, n_init=2, seed=5)
        a2, _ = robustness.bootstrap_stability(X, reference, genus, k=2, n_iterations=10, n_init=2, seed=5)
        self.assertTrue(np.array_equal(a1, a2))

    def test_mahalanobis_mark_the_accession_outlier_and_silhouette_negative_detects_mixture(self):
        X, labels = self.two_groups()
        X[0] = [12.0, -12.0, 12.0]
        table, threshold = robustness.silhouette_and_outliers(X, labels)
        self.assertTrue(table["outlier_mahalanobis"].iloc[0])
        self.assertLess(table["outlier_mahalanobis"].iloc[1:].mean(), 0.08)
        mixed = np.random.default_rng(1).integers(0, 2, len(X))
        self.assertGreater(robustness.silhouette_and_outliers(X, mixed)[0]["silhouette_negative"].mean(), 0.3)

    def test_confusion_temporal_detects_clusters_that_are_the_date(self):
        labels = np.repeat([0, 1], 50)
        dates = np.array(["2024-08-29"] * 50 + ["2024-12-12"] * 50, dtype=object)
        metrics_date, table = robustness.confusion_temporal(labels, dates)
        self.assertGreater(metrics_date["cramers_v"], 0.95)
        self.assertAlmostEqual(metrics_date["ari_cluster_date"], 1.0)
        self.assertEqual(table.shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
