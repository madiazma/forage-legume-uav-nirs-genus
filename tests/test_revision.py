import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genus_analysis import revision


class TestsRevision(unittest.TestCase):
    def test_folds_per_species_not_share_species(self):
        generator = np.random.default_rng(0)
        species = np.repeat([f"sp{i}" for i in range(20)], 6)
        genus = np.array([f"g{int(s[2:]) % 4}" for s in species], dtype=object)
        for i_tr, i_te in revision.partitions(genus, species, "species", seed=1):
            self.assertFalse(set(species[i_tr]) & set(species[i_te]))
        self.assertEqual(len(revision.partitions(genus, species, "genus", seed=1)), 5)

    def test_selection_uav_in_fold_uses_only_training(self):
        generator = np.random.default_rng(1)
        base = generator.normal(size=(60, 3))
        table = pd.DataFrame(np.column_stack([base, base[:, 0] + 1e-3 * generator.normal(size=60),
                                              np.r_[np.full(40, 1.0), generator.normal(size=20)]]),
                             columns=["a", "b", "c", "a_dup", "constant_in_training"])
        table.iloc[45, 1] = np.nan
        X = revision.selection_uav_in_fold(table, np.arange(40))
        self.assertEqual(X.shape, (60, 3))
        self.assertFalse(np.isnan(X).any())

    def test_vip_average_squared_equal_to_one(self):
        from sklearn.cross_decomposition import PLSRegression
        generator = np.random.default_rng(2)
        X = generator.normal(size=(50, 12))
        Y = np.eye(3)[generator.integers(0, 3, 50)]
        vip = revision.vip_pls(PLSRegression(n_components=4, scale=False).fit(X, Y))
        self.assertAlmostEqual(float(np.mean(vip ** 2)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
