"""Pruebas de la corrección por lote (pipeline 59), el preprocesamiento NIRS (60) y las métricas por conjunto (61) con
datos sintéticos (no requieren los datos del proyecto).

Ejecutar desde la carpeta de scripts:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analisis_genero import conjuntos, lote, preprocesamiento  # noqa: E402


class PruebasLote(unittest.TestCase):
    def test_cada_lote_queda_con_media_0_y_desviacion_1(self):
        generador = np.random.default_rng(0)
        lote_ = np.repeat(["a", "b", "c"], [20, 35, 15])
        X = generador.normal(size=(70, 4)) + np.repeat([[0.0], [5.0], [-3.0]], [20, 35, 15], axis=0)
        Z = lote.corregir_por_lote(X, lote_)
        for valor in ("a", "b", "c"):
            self.assertTrue(np.allclose(Z[lote_ == valor].mean(axis=0), 0, atol=1e-12))
            self.assertTrue(np.allclose(Z[lote_ == valor].std(axis=0), 1))

    def test_elimina_un_efecto_puro_de_lote(self):
        # la única estructura es el lote: tras corregir, las medias por lote son idénticas
        lote_ = np.repeat([0, 1], 50)
        X = np.random.default_rng(1).normal(size=(100, 3)) + lote_[:, None] * 10
        Z = lote.corregir_por_lote(X, lote_)
        self.assertLess(abs(Z[lote_ == 0].mean() - Z[lote_ == 1].mean()), 1e-10)

    def test_no_modifica_la_entrada_y_tolera_variables_constantes(self):
        X = np.ones((6, 2))
        X[:, 1] = np.arange(6)
        copia = X.copy()
        Z = lote.corregir_por_lote(X, np.array([0, 0, 0, 1, 1, 1]))
        self.assertTrue(np.array_equal(X, copia))
        self.assertTrue(np.isfinite(Z).all())


class PruebasPreprocesamiento(unittest.TestCase):
    def test_snv_deja_cada_espectro_con_media_0_y_desviacion_1(self):
        X = np.random.default_rng(2).normal(loc=3, scale=2, size=(5, 200))
        Z = preprocesamiento.snv(X)
        self.assertTrue(np.allclose(Z.mean(axis=1), 0))
        self.assertTrue(np.allclose(Z.std(axis=1, ddof=1), 1))

    def test_snv_elimina_efectos_multiplicativos_y_aditivos(self):
        base = np.sin(np.linspace(0, 6, 300))
        X = np.vstack([base, 2.5 * base + 4.0])      # misma forma con dispersión y desplazamiento distintos
        Z = preprocesamiento.snv(X)
        self.assertTrue(np.allclose(Z[0], Z[1]))

    def test_derivada_elimina_desplazamiento_de_linea_base(self):
        base = np.sin(np.linspace(0, 6, 300))
        X = np.vstack([base, base + 7.0])
        D = preprocesamiento.derivada_sg(X)
        self.assertTrue(np.allclose(D[0], D[1]))


class PruebasConjuntos(unittest.TestCase):
    def test_metricas_perfectas_y_al_azar(self):
        y = np.repeat(["A", "B", "C"], 10)
        perfecto = conjuntos.metricas_conjunto(y, y)
        self.assertEqual(perfecto["accuracy"], 1.0)
        self.assertEqual(perfecto["mcc"], 1.0)
        constante = conjuntos.metricas_conjunto(y, np.repeat("A", 30))
        self.assertAlmostEqual(constante["kappa_cohen"], 0.0)
        self.assertAlmostEqual(constante["balanced_accuracy"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
