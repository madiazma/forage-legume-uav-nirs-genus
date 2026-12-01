from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genus_analysis import phylogeny

TREE = "((A_1:1,A_2:1):4,(B_1:2,(C_1:1,C_2:1)x:1):3);"


class TestsTree(unittest.TestCase):
    def test_reader_newick_and_patristic_distances(self):
        parent, length, leaves = phylogeny.read_newick(TREE)
        self.assertEqual(sorted(leaves.values()), ["A_1", "A_2", "B_1", "C_1", "C_2"])
        self.assertEqual(int(np.sum(parent == -1)), 1)
        node = {name: n for n, name in leaves.items()}
        order = np.array([node[h] for h in ("A_1", "A_2", "B_1", "C_1")])
        D = phylogeny.patristic_distances(parent, phylogeny._depths(parent, length), order)
        expected = np.array([[0, 2, 10, 10], [2, 0, 10, 10], [10, 10, 0, 4], [10, 10, 4, 0]])
        self.assertTrue(np.allclose(D, expected))

    def test_distance_between_genera_is_the_median_between_species(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tree.tre"
            path.write_text(TREE, encoding="utf-8")
            matrix, sampling = phylogeny.phylogenetic_distance_genera(path, ["A", "B", "C"])
        self.assertAlmostEqual(matrix.loc["A", "C"], 10)
        self.assertAlmostEqual(matrix.loc["B", "C"], 4)
        self.assertEqual(sampling.set_index("genus").loc["C", "species_used"], 2)

    def test_genus_absent_of_tree_gives_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tree.tre"
            path.write_text(TREE, encoding="utf-8")
            with self.assertRaises(ValueError):
                phylogeny.phylogenetic_distance_genera(path, ["A", "Z"])


def _random_matrix(n: int, seed: int) -> np.ndarray:
    points = np.random.default_rng(seed).normal(size=(n, 3))
    return np.linalg.norm(points[:, None] - points[None, :], axis=2)


class TestsMantel(unittest.TestCase):
    def test_matrices_identical_give_r_1_and_p_small(self):
        X = _random_matrix(12, 0)
        result = phylogeny.mantel(X, X, n_permutations=199)
        self.assertAlmostEqual(result["r_mantel"], 1.0)
        self.assertLess(result["p_mantel"], 0.02)

    def test_matrices_independent_not_are_significant(self):
        result = phylogeny.mantel(_random_matrix(15, 1), _random_matrix(15, 2), n_permutations=499)
        self.assertGreater(result["p_mantel"], 0.05)

    def test_partial_removes_one_association_explained_per_the_covariate(self):
        Z = _random_matrix(20, 3)
        X = Z + 0.4 * _random_matrix(20, 4)
        Y = Z + 0.4 * _random_matrix(20, 5)
        simple = phylogeny.mantel(X, Y, n_permutations=199)
        partial = phylogeny.mantel(X, Y, Z=Z, n_permutations=199)
        self.assertGreater(simple["r_mantel"], 0.5)
        self.assertLess(partial["r_mantel"], simple["r_mantel"] / 2)


class TestsContrastAndErrors(unittest.TestCase):
    def test_group_compact_gives_ratio_smaller_that_1(self):
        genera = [f"G{i}" for i in range(10)]
        points = np.r_[np.zeros((4, 2)) + np.random.default_rng(0).normal(scale=0.1, size=(4, 2)),
                       np.random.default_rng(1).normal(scale=5, size=(6, 2))]
        D = pd.DataFrame(np.linalg.norm(points[:, None] - points[None, :], axis=2), index=genera, columns=genera)
        group = pd.Series(["T"] * 4 + [f"other{i}" for i in range(6)], index=genera)
        row = phylogeny.contrast_per_group(D, group, n_permutations=199).set_index("group").loc["T"]
        self.assertLess(row["ratio_within_out"], 0.2)
        self.assertLess(row["p_permutation"], 0.05)

    def test_errors_between_relatives_are_closer_that_the_null(self):
        genera = ["Desmodium", "Uraria", "Tadehagi", "Bauhinia", "Mimosa", "Crotalaria"]
        M = np.full((6, 6), 168.0)
        M[:3, :3] = 25.0
        M[3:5, 3:5] = 150.0
        np.fill_diagonal(M, 0.0)
        D = pd.DataFrame(M, index=genera, columns=genera)
        true = np.array(["Desmodium", "Uraria", "Tadehagi", "Bauhinia", "Mimosa"] * 8, dtype=object)
        nearest = np.array(["Uraria", "Tadehagi", "Desmodium", "Mimosa", "Bauhinia"] * 8, dtype=object)
        result = phylogeny.errors_phylogenetic(true, nearest, D, n_permutations=499)
        self.assertEqual(result["n_errors"], 40)
        self.assertLess(result["d_phylo_mean_errors_Ma"], result["d_phylo_mean_null_Ma"])
        self.assertLess(result["p_errors_closer"], 0.01)
        self.assertEqual(result["prop_errors_same_tribe"], 0.6)

    def test_breakdown_per_tribe_excludes_tribes_of_a_genus(self):
        genera = pd.Index(["Desmodium", "Uraria", "Tadehagi", "Centrosema", "Clitoria", "Crotalaria", "Bauhinia"])
        true = np.array(["Desmodium", "Uraria", "Tadehagi", "Centrosema", "Crotalaria"] * 6, dtype=object)
        predicted = np.array(["Uraria", "Tadehagi", "Desmodium", "Bauhinia", "Clitoria"] * 6, dtype=object)
        table = phylogeny.errors_per_tribe(true, predicted, genera, n_permutations=499).set_index("tribe")
        self.assertNotIn("Crotalarieae", table.index)
        self.assertEqual(table.loc["Desmodieae", "prop_within_tribe"], 1.0)
        self.assertLess(table.loc["Desmodieae", "p_permutation"], 0.01)
        self.assertEqual(table.loc["Phaseoleae s.l.", "prop_within_tribe"], 0.0)


class TestsConfusionMatrix(unittest.TestCase):
    def test_phylogenetic_order_leaves_each_tribe_in_a_block(self):
        genera = ["Desmodium", "Uraria", "Centrosema", "Clitoria", "Crotalaria", "Bauhinia", "Mimosa"]
        M = np.full((7, 7), 128.0)
        M[:2, :2], M[2:4, 2:4] = 25.0, 40.0
        M[:2, 2:4] = M[2:4, :2] = 90.0
        M[5, :], M[:, 5] = 168.0, 168.0
        M[6, :5] = M[:5, 6] = 156.0
        np.fill_diagonal(M, 0.0)
        order = phylogeny.phylogenetic_order(pd.DataFrame(M, index=genera, columns=genera))
        tribes = phylogeny.CLASSIFICATION["tribe"].reindex(order).tolist()
        blocks = [t for i, t in enumerate(tribes) if i == 0 or t != tribes[i - 1]]
        self.assertEqual(len(blocks), len(set(blocks)))
        self.assertEqual(abs(order.index("Desmodium") - order.index("Uraria")), 1)

    def test_rows_add_up_100(self):
        true = np.array(["A", "A", "A", "B", "B"], dtype=object)
        predicted = np.array(["A", "B", "B", "B", "A"], dtype=object)
        matrix = phylogeny.confusion_matrix_percent(true, predicted, ["A", "B", "C"])
        self.assertTrue(np.allclose(matrix.loc[["A", "B"]].sum(axis=1), 100))
        self.assertAlmostEqual(matrix.loc["A", "B"], 200 / 3)
        self.assertTrue(matrix.loc["C"].isna().all())


if __name__ == "__main__":
    unittest.main()
