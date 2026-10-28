"""Pruebas de ``analisis_genero.filogenia`` con árboles y matrices sintéticos (no requieren los datos del proyecto).

Ejecutar desde la carpeta de scripts:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analisis_genero import filogenia  # noqa: E402

# ((A_1:1,A_2:1):4,(B_1:2,(C_1:1,C_2:1)x:1):3); -> ultramétrico de altura 5
ARBOL = "((A_1:1,A_2:1):4,(B_1:2,(C_1:1,C_2:1)x:1):3);"


class PruebasArbol(unittest.TestCase):
    def test_lector_newick_y_distancias_patristicas(self):
        padre, longitud, hojas = filogenia.leer_newick(ARBOL)
        self.assertEqual(sorted(hojas.values()), ["A_1", "A_2", "B_1", "C_1", "C_2"])
        self.assertEqual(int(np.sum(padre == -1)), 1)
        nodo = {nombre: n for n, nombre in hojas.items()}
        orden = np.array([nodo[h] for h in ("A_1", "A_2", "B_1", "C_1")])
        D = filogenia.distancias_patristicas(padre, filogenia._profundidades(padre, longitud), orden)
        esperada = np.array([[0, 2, 10, 10], [2, 0, 10, 10], [10, 10, 0, 4], [10, 10, 4, 0]])
        self.assertTrue(np.allclose(D, esperada))

    def test_distancia_entre_generos_es_la_mediana_entre_especies(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "arbol.tre"
            ruta.write_text(ARBOL, encoding="utf-8")
            matriz, muestreo = filogenia.distancia_filogenetica_generos(ruta, ["A", "B", "C"])
        self.assertAlmostEqual(matriz.loc["A", "C"], 10)
        self.assertAlmostEqual(matriz.loc["B", "C"], 4)
        self.assertEqual(muestreo.set_index("genero").loc["C", "especies_usadas"], 2)

    def test_genero_ausente_del_arbol_da_error(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "arbol.tre"
            ruta.write_text(ARBOL, encoding="utf-8")
            with self.assertRaises(ValueError):
                filogenia.distancia_filogenetica_generos(ruta, ["A", "Z"])


def _matriz_aleatoria(n: int, semilla: int) -> np.ndarray:
    puntos = np.random.default_rng(semilla).normal(size=(n, 3))
    return np.linalg.norm(puntos[:, None] - puntos[None, :], axis=2)


class PruebasMantel(unittest.TestCase):
    def test_matrices_identicas_dan_r_1_y_p_pequeno(self):
        X = _matriz_aleatoria(12, 0)
        resultado = filogenia.mantel(X, X, n_permutaciones=199)
        self.assertAlmostEqual(resultado["r_mantel"], 1.0)
        self.assertLess(resultado["p_mantel"], 0.02)

    def test_matrices_independientes_no_son_significativas(self):
        resultado = filogenia.mantel(_matriz_aleatoria(15, 1), _matriz_aleatoria(15, 2), n_permutaciones=499)
        self.assertGreater(resultado["p_mantel"], 0.05)

    def test_parcial_elimina_una_asociacion_explicada_por_la_covariable(self):
        Z = _matriz_aleatoria(20, 3)                   # X e Y dependen de Z, pero no entre sí
        X = Z + 0.4 * _matriz_aleatoria(20, 4)
        Y = Z + 0.4 * _matriz_aleatoria(20, 5)
        simple = filogenia.mantel(X, Y, n_permutaciones=199)
        parcial = filogenia.mantel(X, Y, Z=Z, n_permutaciones=199)
        self.assertGreater(simple["r_mantel"], 0.5)
        self.assertLess(parcial["r_mantel"], simple["r_mantel"] / 2)


class PruebasContrasteYErrores(unittest.TestCase):
    def test_grupo_compacto_da_razon_menor_que_1(self):
        generos = [f"G{i}" for i in range(10)]
        puntos = np.r_[np.zeros((4, 2)) + np.random.default_rng(0).normal(scale=0.1, size=(4, 2)),
                       np.random.default_rng(1).normal(scale=5, size=(6, 2))]
        D = pd.DataFrame(np.linalg.norm(puntos[:, None] - puntos[None, :], axis=2), index=generos, columns=generos)
        grupo = pd.Series(["T"] * 4 + [f"otro{i}" for i in range(6)], index=generos)
        fila = filogenia.contraste_por_grupo(D, grupo, n_permutaciones=199).set_index("grupo").loc["T"]
        self.assertLess(fila["razon_dentro_fuera"], 0.2)
        self.assertLess(fila["p_permutacion"], 0.05)

    def test_errores_entre_parientes_son_mas_cercanos_que_el_nulo(self):
        generos = ["Desmodium", "Uraria", "Tadehagi", "Bauhinia", "Mimosa", "Crotalaria"]
        M = np.full((6, 6), 168.0)
        M[:3, :3] = 25.0
        M[3:5, 3:5] = 150.0
        np.fill_diagonal(M, 0.0)
        D = pd.DataFrame(M, index=generos, columns=generos)
        real = np.array(["Desmodium", "Uraria", "Tadehagi", "Bauhinia", "Mimosa"] * 8, dtype=object)
        cercano = np.array(["Uraria", "Tadehagi", "Desmodium", "Mimosa", "Bauhinia"] * 8, dtype=object)
        resultado = filogenia.errores_filogeneticos(real, cercano, D, n_permutaciones=499)
        self.assertEqual(resultado["n_errores"], 40)
        self.assertLess(resultado["d_filo_media_errores_Ma"], resultado["d_filo_media_nula_Ma"])
        self.assertLess(resultado["p_errores_mas_cercanos"], 0.01)
        self.assertEqual(resultado["prop_errores_misma_tribu"], 0.6)   # Desmodieae 3/5; Bauhinia-Mimosa no

    def test_desglose_por_tribu_excluye_tribus_de_un_genero(self):
        generos = pd.Index(["Desmodium", "Uraria", "Tadehagi", "Centrosema", "Clitoria", "Crotalaria", "Bauhinia"])
        real = np.array(["Desmodium", "Uraria", "Tadehagi", "Centrosema", "Crotalaria"] * 6, dtype=object)
        predicho = np.array(["Uraria", "Tadehagi", "Desmodium", "Bauhinia", "Clitoria"] * 6, dtype=object)
        tabla = filogenia.errores_por_tribu(real, predicho, generos, n_permutaciones=499).set_index("tribu")
        self.assertNotIn("Crotalarieae", tabla.index)            # un solo género: imposible errar dentro
        self.assertEqual(tabla.loc["Desmodieae", "prop_dentro_tribu"], 1.0)
        self.assertLess(tabla.loc["Desmodieae", "p_permutacion"], 0.01)
        self.assertEqual(tabla.loc["Phaseoleae s.l.", "prop_dentro_tribu"], 0.0)



class PruebasMatrizConfusion(unittest.TestCase):
    def test_orden_filogenetico_deja_cada_tribu_en_un_bloque(self):
        generos = ["Desmodium", "Uraria", "Centrosema", "Clitoria", "Crotalaria", "Bauhinia", "Mimosa"]
        M = np.full((7, 7), 128.0)
        M[:2, :2], M[2:4, 2:4] = 25.0, 40.0
        M[:2, 2:4] = M[2:4, :2] = 90.0
        M[5, :], M[:, 5] = 168.0, 168.0
        M[6, :5] = M[:5, 6] = 156.0
        np.fill_diagonal(M, 0.0)
        orden = filogenia.orden_filogenetico(pd.DataFrame(M, index=generos, columns=generos))
        tribus = filogenia.CLASIFICACION["tribu"].reindex(orden).tolist()
        bloques = [t for i, t in enumerate(tribus) if i == 0 or t != tribus[i - 1]]
        self.assertEqual(len(bloques), len(set(bloques)))
        self.assertEqual(abs(orden.index("Desmodium") - orden.index("Uraria")), 1)

    def test_filas_suman_100(self):
        real = np.array(["A", "A", "A", "B", "B"], dtype=object)
        predicho = np.array(["A", "B", "B", "B", "A"], dtype=object)
        matriz = filogenia.matriz_confusion_porcentaje(real, predicho, ["A", "B", "C"])
        self.assertTrue(np.allclose(matriz.loc[["A", "B"]].sum(axis=1), 100))
        self.assertAlmostEqual(matriz.loc["A", "B"], 200 / 3)
        self.assertTrue(matriz.loc["C"].isna().all())         # género sin accesiones: fila vacía, no 0 %


if __name__ == "__main__":
    unittest.main()
