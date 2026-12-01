"""Pruebas de los análisis de la revisión (``analisis_genero.revision``)."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analisis_genero import revision  # noqa: E402


class PruebasRevision(unittest.TestCase):
    def test_folds_por_especie_no_comparten_especie(self):
        generador = np.random.default_rng(0)
        especie = np.repeat([f"sp{i}" for i in range(20)], 6)
        genero = np.array([f"g{int(s[2:]) % 4}" for s in especie], dtype=object)
        for i_tr, i_te in revision.particiones(genero, especie, "especie", semilla=1):
            self.assertFalse(set(especie[i_tr]) & set(especie[i_te]))
        self.assertEqual(len(revision.particiones(genero, especie, "genero", semilla=1)), 5)

    def test_seleccion_uas_en_pliegue_usa_solo_entrenamiento(self):
        generador = np.random.default_rng(1)
        base = generador.normal(size=(60, 3))
        tabla = pd.DataFrame(np.column_stack([base, base[:, 0] + 1e-3 * generador.normal(size=60),
                                              np.r_[np.full(40, 1.0), generador.normal(size=20)]]),
                             columns=["a", "b", "c", "a_copia", "constante_en_entrenamiento"])
        tabla.iloc[45, 1] = np.nan
        X = revision.seleccion_uas_en_pliegue(tabla, np.arange(40))
        self.assertEqual(X.shape, (60, 3))          # se va la copia colineal y la constante en el entrenamiento
        self.assertFalse(np.isnan(X).any())         # imputación con medianas del entrenamiento

    def test_vip_promedio_cuadratico_igual_a_uno(self):
        from sklearn.cross_decomposition import PLSRegression
        generador = np.random.default_rng(2)
        X = generador.normal(size=(50, 12))
        Y = np.eye(3)[generador.integers(0, 3, 50)]
        vip = revision.vip_pls(PLSRegression(n_components=4, scale=False).fit(X, Y))
        self.assertAlmostEqual(float(np.mean(vip ** 2)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
