"""Pruebas de la carga de datos con los datos sintéticos del repositorio (data/synthetic/)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analisis_genero import config, datos  # noqa: E402


class TestSeleccionUAS(unittest.TestCase):
    def test_reducir_variables_redundantes(self):
        tabla = pd.DataFrame(columns=["NDVI", "NDVI_media", "NDVI_entropia", "NDVI_asm", "altura_dosel"])
        self.assertEqual(list(datos.reducir_variables_redundantes(tabla).columns),
                         ["NDVI_media", "NDVI_asm", "altura_dosel"])

    def test_filtrar_vif_quita_colineales(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=100), rng.normal(size=100)
        X = pd.DataFrame({"a": a, "b": b, "a2": a + 1e-3 * rng.normal(size=100)})
        self.assertEqual(datos.filtrar_vif(X).shape[1], 2)


@unittest.skipUnless(config.RUTA_PARCELAS.exists(), "faltan los datos de entrada")
class TestDatosSinteticos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enfoques = datos.cargar_datos_enfoques()

    def test_enfoques_alineados(self):
        for d in self.enfoques.values():
            self.assertEqual(len(d.accesiones), len(d.genero))
            self.assertTrue(all(b.shape[0] == len(d.accesiones) for b in d.bloques))
            self.assertFalse(pd.isna(d.genero).any())

    def test_generos_con_minimo_de_accesiones(self):
        conteo = pd.Series(self.enfoques["nirs"].genero).value_counts()
        self.assertTrue((conteo >= config.MIN_ACCESIONES_INCLUIR).all())

    def test_emparejamiento_al_vuelo_mas_cercano(self):
        emp = datos.emparejamiento_temporal()
        self.assertTrue(emp["vuelo_mas_cercano"].isin(config.FECHAS_VUELO).all())
        self.assertTrue((emp["dias_diferencia"] >= 0).all())

    def test_covariables(self):
        cov = datos.cargar_covariables()
        self.assertTrue(set(cov["grupo_funcional"].dropna()) <= {"herbácea", "trepadora", "arbustiva"})
        self.assertEqual(len(cov), len(self.enfoques["nirs"].accesiones))


if __name__ == "__main__":
    unittest.main()
