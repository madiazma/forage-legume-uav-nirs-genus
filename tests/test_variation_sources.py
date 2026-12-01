from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genus_analysis import config, variation_sources, logistic, sensitivity

config.N_JOBS = 1


def data_with_classes(n_classes: int = 6, per_category: int = 15, n_variables: int = 20, signal_: float = 0.0,
                     seed: int = 0):
    generator = np.random.default_rng(seed)
    y = np.repeat([f"G{i}" for i in range(n_classes)], per_category).astype(object)
    X = generator.normal(size=(len(y), n_variables))
    for i in range(n_classes):
        X[y == f"G{i}", i % n_variables] += signal_
    return X, y


class TestsLogistic(unittest.TestCase):
    GRIDS = {"grid_pc": (2, 5, 10), "grid_c": (0.1, 1.0)}

    def test_with_signal_hits_and_without_signal_stays_close_of_chance(self):
        X, y = data_with_classes(signal_=6.0)
        con = logistic.cross_validation_logistic([X], y, **self.GRIDS)
        self.assertGreater(np.mean(con.predicted == y), 0.7)
        X0, y0 = data_with_classes(signal_=0.0, seed=1)
        sin = logistic.cross_validation_logistic([X0], y0, **self.GRIDS)
        self.assertLess(np.mean(sin.predicted == y0), 1 / 6 + 0.2)

    def test_the_test_not_affects_in_the_fitted(self):
        X, y = data_with_classes(signal_=3.0)
        tr, te = np.arange(0, 70), np.arange(70, 90)
        base = logistic._components([X], tr, te, 5)[0]
        X2 = X.copy()
        X2[te] += 1000
        self.assertTrue(np.allclose(base, logistic._components([X2], tr, te, 5)[0]))

    def test_mcnemar_counts_discordant(self):
        a = np.array([True] * 10 + [False] * 5 + [True] * 5)
        b = np.array([False] * 10 + [True] * 5 + [True] * 5)
        r = logistic.mcnemar_exact(a, b)
        self.assertEqual((r["only_hits_a"], r["only_hits_b"]), (10, 5))

    def test_bootstrap_stratified_keeps_all_items_the_genera(self):
        y = np.array(["A"] * 20 + ["B"] * 2 + ["C"], dtype=object)
        pred = y.copy()
        pred[:5] = "B"
        samples = logistic.interval_bootstrap(y, {"m": pred}, n_resamples=200)["m"]
        self.assertTrue(np.all(samples[:, 1] >= (0.0 + 2) / 3 - 1e-9))

    def test_bootstrap_per_groups_resamples_groups_complete(self):
        y = np.repeat(["A", "B"], 6).astype(object)
        groups = np.repeat(np.arange(4), 3)
        pred = y.copy()
        pred[:3] = "B"
        samples = logistic.interval_bootstrap(y, {"m": pred}, n_resamples=300, groups=groups)["m"]
        self.assertTrue(np.allclose((samples[:, 0] * 4) % 1, 0))


class TestsPartition(unittest.TestCase):
    def test_recovers_the_block_with_effect_and_calibrates_the_null(self):
        generator = np.random.default_rng(3)
        n = 150
        a = generator.normal(size=(n, 3))
        b = generator.normal(size=(n, 2))
        Y = generator.normal(size=(n, 25))
        Y[:, :3] += 2 * a
        table = variation_sources.variance_partition(Y, {"a": a, "b": b}, n_permutations=199).set_index("block")
        self.assertGreater(table.loc["a", "r2_adjusted_unique"], 0.1)
        self.assertLess(table.loc["a", "p_unique"], 0.01)
        self.assertLess(abs(table.loc["b", "r2_adjusted_unique"]), 0.02)
        self.assertGreater(table.loc["b", "p_unique"], 0.05)

    def test_fraction_shared_with_blocks_collinear(self):
        generator = np.random.default_rng(4)
        n = 150
        a = generator.normal(size=(n, 1))
        b = a + generator.normal(scale=0.05, size=(n, 1))
        Y = 3 * a + generator.normal(size=(n, 1))
        table = variation_sources.variance_partition(Y, {"a": a, "b": b}, n_permutations=99).set_index("block")
        self.assertGreater(table.loc["shared", "r2_adjusted_unique"], 0.5)

    def test_sequential_total_sum_one(self):
        generator = np.random.default_rng(5)
        n = 80
        blocks = [("x", generator.normal(size=(n, 2))), ("z", generator.normal(size=(n, 3)))]
        Y = generator.normal(size=(n, 10))
        table = variation_sources.partition_sequential(Y, blocks)
        self.assertAlmostEqual(table["eta2"].sum(), 1.0)

    def test_omega2_not_rewards_factors_of_many_dof_without_effect(self):
        generator = np.random.default_rng(9)
        n = 600
        noise = pd.get_dummies(pd.Series(generator.integers(0, 200, n))).to_numpy(float)[:, 1:]
        x = generator.normal(size=(n, 1))
        Y = x @ generator.normal(size=(1, 8)) + generator.normal(size=(n, 8))
        table = variation_sources.partition_sequential(Y, [("x", x), ("noise", noise)]).set_index("block")
        self.assertGreater(table.loc["noise", "eta2"], 0.15)
        self.assertLess(abs(table.loc["noise", "omega2"]), 0.05)


class TestsGAM(unittest.TestCase):
    def test_the_term_that_genera_the_accuracy_explains_more_deviance(self):
        generator = np.random.default_rng(6)
        genera = [f"G{i}" for i in range(12)]
        rows = []
        for g_i, g in enumerate(genera):
            for _ in range(20):
                day = generator.uniform(0, 200)
                rows.append({"genus": g, "sampling_day": day, "days_to_flowering": generator.uniform(40, 200),
                              "days_since_flowering": generator.uniform(-20, 150),
                              "functional_group": ["herbaceous", "climber", "shrub"][g_i % 3],
                              "taxonomic_group": ["T1", "T2"][g_i % 2], "n_genus": 20,
                              "accuracy": int(generator.random() < 1 / (1 + np.exp(-(day - 100) / 20)))})
        data_gam = pd.DataFrame(rows)
        data_gam["n_genus"] = data_gam["n_genus"] + np.arange(len(data_gam)) % 3
        terms, effects, curves = variation_sources.gam_accuracy(data_gam, n_bootstrap=30)
        terms = terms.set_index("term")
        self.assertEqual(terms["explained_deviance_unique_pct"].idxmax(), "timing")
        self.assertTrue((terms["explained_deviance_unique_pct"] < 100).all())
        timing = effects[effects["term"] == "timing"].iloc[0]
        self.assertGreater(timing["effect_pp"], 20)
        self.assertGreater(timing["ic95_inf_pp"], 0)
        self.assertEqual(set(curves["term"]), {"timing", "phenological_stage"})

    def test_genus_that_always_hits_not_breaks_the_fitted(self):
        generator = np.random.default_rng(10)
        rows = [{"genus": f"G{g}", "sampling_day": generator.uniform(0, 200),
                  "days_since_flowering": generator.uniform(-20, 150), "functional_group": ["a", "b"][g % 2],
                  "taxonomic_group": ["T1", "T2", "T3"][g % 3], "n_genus": 5 + g, "accuracy": int(g < 5)}
                 for g in range(10) for _ in range(12)]
        terms, effects, _ = variation_sources.gam_accuracy(pd.DataFrame(rows), n_bootstrap=20)
        self.assertTrue(np.isfinite(effects["effect_pp"]).all())
        self.assertTrue(((effects["effect_pp"].abs()) <= 100).all())


class TestsSensitivity(unittest.TestCase):
    def test_residualize_removes_the_effect_and_only_uses_the_training(self):
        generator = np.random.default_rng(7)
        n = 100
        W = generator.normal(size=(n, 2))
        X = 5 * W[:, :1] + generator.normal(size=(n, 4))
        tr, te = np.arange(80), np.arange(80, 100)
        residual = sensitivity.residualize([X], W, tr)[0]
        coef = np.linalg.lstsq(np.hstack([np.ones((80, 1)), W[tr]]), residual[tr], rcond=None)[0]
        self.assertTrue(np.allclose(coef[1:], 0, atol=1e-8))
        X2 = X.copy()
        X2[te] += 100
        self.assertTrue(np.allclose(sensitivity.residualize([X2], W, tr)[0][tr], residual[tr]))

    def test_correct_per_the_source_that_define_the_category_destroys_the_accuracy(self):
        generator = np.random.default_rng(8)
        y = np.repeat(["A", "B", "C"], 30).astype(object)
        W = pd.get_dummies(pd.Series(y)).to_numpy(float)[:, 1:]
        X = W @ generator.normal(scale=3, size=(2, 15)) + generator.normal(size=(90, 15))
        folds = sensitivity._folds_stratified(y)
        base = sensitivity.validate([X], y, "logistic", folds, n_pc=5)
        corrected = sensitivity.validate([X], y, "logistic", folds, n_pc=5, W=W)
        self.assertGreater(np.mean(base == y), 0.9)
        self.assertLess(np.mean(corrected == y), 0.6)


if __name__ == "__main__":
    unittest.main()
