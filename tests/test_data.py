from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genus_analysis import config, data


class TestSelectionUAV(unittest.TestCase):
    def test_reduce_variables_redundant(self):
        table = pd.DataFrame(columns=["NDVI", "NDVI_mean", "NDVI_entropy", "NDVI_asm", "canopy_height"])
        self.assertEqual(list(data.reduce_variables_redundant(table).columns),
                         ["NDVI_mean", "NDVI_asm", "canopy_height"])

    def test_filter_vif_removes_collinear(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=100), rng.normal(size=100)
        X = pd.DataFrame({"a": a, "b": b, "a2": a + 1e-3 * rng.normal(size=100)})
        self.assertEqual(data.filter_vif(X).shape[1], 2)


@unittest.skipUnless(config.PATH_PLOTS.exists(), "input data are missing")
class TestSyntheticData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.approaches = data.load_approach_data()

    def test_approaches_aligned(self):
        for d in self.approaches.values():
            self.assertEqual(len(d.accessions), len(d.genus))
            self.assertTrue(all(b.shape[0] == len(d.accessions) for b in d.blocks))
            self.assertFalse(pd.isna(d.genus).any())

    def test_genera_with_minimum_of_accessions(self):
        count = pd.Series(self.approaches["nirs"].genus).value_counts()
        self.assertTrue((count >= config.MIN_ACCESSIONS_INCLUDE).all())

    def test_matching_to_nearest_flight(self):
        emp = data.matching_temporal()
        self.assertTrue(emp["nearest_flight"].isin(config.DATES_FLIGHT).all())
        self.assertTrue((emp["days_difference"] >= 0).all())

    def test_covariates(self):
        cov = data.load_covariates()
        self.assertTrue(set(cov["functional_group"].dropna()) <= {"herbaceous", "climber", "shrub"})
        self.assertEqual(len(cov), len(self.approaches["nirs"].accessions))


if __name__ == "__main__":
    unittest.main()
