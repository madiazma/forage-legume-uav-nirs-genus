"""Pruebas del paquete ``analisis_genero`` con datos sintéticos (no requieren los datos del proyecto).

Ejecutar desde la carpeta de scripts:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analisis_genero import criterio_rf, metricas, modelos, robustez  # noqa: E402


def datos_con_clases(n_clases: int = 8, por_clase: int = 15, n_variables: int = 30, senal: float = 0.0,
                     semilla: int = 0):
    """Matriz con ``n_clases`` clases; ``senal`` desplaza la media de cada clase (0 = sin información)."""
    generador = np.random.default_rng(semilla)
    y = np.repeat([f"G{i}" for i in range(n_clases)], por_clase).astype(object)
    X = generador.normal(size=(len(y), n_variables))
    for i in range(n_clases):
        X[y == f"G{i}", i % n_variables] += senal
    return X, y


class PruebasPLSDA(unittest.TestCase):
    def test_prefijo_de_componentes_equivale_al_ajuste_directo(self):
        X, y = datos_con_clases(senal=3.0)
        completo = modelos.PLSDA(12).fit(X, y)
        for n in (1, 4, 9):
            directo = modelos.PLSDA(n).fit(X, y).predecir(X)
            self.assertTrue(np.array_equal(completo.predecir(X, n), directo), f"n={n}")

    def test_predecir_multiples_recorta_n_mayor_al_disponible(self):
        X, y = datos_con_clases(n_variables=5, senal=3.0)
        modelo = modelos.PLSDA(50).fit(X, y)
        salida = modelo.predecir_multiples(X, [1, 5, 40])
        self.assertTrue(np.array_equal(salida[5], salida[40]))


class PruebasFugaDeInformacion(unittest.TestCase):
    def test_estandarizacion_no_usa_estadisticas_de_prueba(self):
        X, _ = datos_con_clases()
        tr, te = np.arange(0, 90), np.arange(90, 120)
        base_tr, _ = modelos.estandarizar_bloques([X], tr, te)
        X_alterada = X.copy()
        X_alterada[te] += 1000.0                       # la prueba no debe influir en la transformación
        alterada_tr, _ = modelos.estandarizar_bloques([X_alterada], tr, te)
        self.assertTrue(np.allclose(base_tr, alterada_tr))

    def test_sin_senal_el_acierto_es_cercano_al_azar(self):
        X, y = datos_con_clases(senal=0.0)
        resultado = modelos.validacion_cruzada_plsda([X], y, grilla=range(1, 11))
        azar = 1 / 8
        self.assertLess(np.mean(resultado.predicho == y), azar + 0.15)

    def test_con_senal_el_acierto_es_alto(self):
        X, y = datos_con_clases(senal=6.0)
        resultado = modelos.validacion_cruzada_plsda([X], y, grilla=range(1, 11))
        self.assertGreater(np.mean(resultado.predicho == y), 0.85)
        self.assertEqual(len(resultado.componentes_por_fold), 5)

    def test_random_forest_sin_senal_cerca_del_azar(self):
        X, y = datos_con_clases(senal=0.0)
        resultado = modelos.validacion_cruzada_rf([X], y, n_arboles=50)
        self.assertLess(np.mean(resultado.predicho == y), 1 / 8 + 0.15)


class PruebasAsignacionClusterGenero(unittest.TestCase):
    def test_correspondencia_perfecta(self):
        genero = np.repeat(["A", "B", "C"], 20).astype(object)
        etiquetas = np.repeat([2, 0, 1], 20)            # numeración de clúster arbitraria
        _, predicho, _ = metricas.asignar_genero_a_clusters(etiquetas, genero)
        self.assertTrue(np.array_equal(predicho, genero))

    def test_clusters_sobrantes_quedan_sin_asignar(self):
        genero = np.repeat(["A", "B"], 30).astype(object)
        etiquetas = np.tile([0, 1, 2], 20)               # 3 clústeres, 2 géneros
        _, predicho, _ = metricas.asignar_genero_a_clusters(etiquetas, genero)
        self.assertIn(metricas.SIN_ASIGNAR, set(predicho))

    def test_permutacion_detecta_estructura_y_no_inventa_azar(self):
        generador = np.random.default_rng(1)
        genero = np.repeat([f"G{i}" for i in range(6)], 25).astype(object)
        alineado = metricas.prueba_permutacion_asignacion(np.repeat(np.arange(6), 25), genero, n_permutaciones=200)
        aleatorio = metricas.prueba_permutacion_asignacion(generador.integers(0, 6, len(genero)), genero,
                                                           n_permutaciones=200)
        self.assertLess(alineado["p_permutacion"], 0.02)
        self.assertGreater(aleatorio["p_permutacion"], 0.05)
        self.assertGreater(aleatorio["acierto_nulo_media"], 1 / 6)   # la asignación 1 a 1 infla el azar

    def test_metricas_vs_genero_con_particion_identica(self):
        X, y = datos_con_clases(senal=6.0)
        etiquetas = np.array([int(g[1:]) for g in y])
        m = metricas.metricas_vs_genero(X, etiquetas, y)
        self.assertAlmostEqual(m["ari_vs_genero"], 1.0)
        self.assertAlmostEqual(m["nmi_vs_genero"], 1.0)


class PruebasEnriquecimientoYResumen(unittest.TestCase):
    def test_fisher_detecta_genero_concentrado(self):
        genero = np.array(["A"] * 20 + ["B"] * 40 + ["C"] * 40, dtype=object)
        etiquetas = np.array([0] * 20 + [0] * 5 + [1] * 35 + [1] * 40)   # A completo en el clúster 0
        tabla = metricas.enriquecimiento_fisher(etiquetas, genero)
        fila = tabla[(tabla["cluster"] == 0) & (tabla["genero"] == "A")].iloc[0]
        self.assertTrue(fila["significativo"])
        self.assertEqual((fila["n_cluster"], fila["N_total"]), (20, 20))
        self.assertTrue(np.isinf(fila["odds_ratio"]) or fila["odds_ratio"] > 10)

    def test_lineas_base(self):
        base = metricas.linea_base(np.array(["A"] * 6 + ["B"] * 3 + ["C"] * 1, dtype=object))
        self.assertAlmostEqual(base["linea_base_mayoritaria"], 0.6)
        self.assertAlmostEqual(base["linea_base_azar_proporcional"], 0.36 + 0.09 + 0.01)

    def test_recall_por_genero_no_agrupa_generos(self):
        real = np.array(["A", "A", "B", "C"], dtype=object)
        pred = np.array(["A", "B", "B", "A"], dtype=object)
        tabla = metricas.recall_por_genero(real, pred).set_index("genero")
        self.assertEqual(list(tabla.index), ["A", "B", "C"])
        self.assertAlmostEqual(tabla.loc["A", "recall"], 0.5)
        self.assertAlmostEqual(tabla.loc["C", "recall"], 0.0)


class PruebasRobustez(unittest.TestCase):
    @staticmethod
    def dos_grupos(n=80, separacion=6.0, semilla=0):
        generador = np.random.default_rng(semilla)
        X = np.vstack([generador.normal(0, 0.3, (n, 3)), generador.normal(separacion, 0.3, (n, 3))])
        return X, np.repeat([0, 1], n)

    def test_cramers_v_asociacion_perfecta_e_independencia(self):
        self.assertGreater(robustez.cramers_v_corregida(np.array([[50, 0], [0, 50]])), 0.95)
        self.assertAlmostEqual(robustez.cramers_v_corregida(np.array([[25, 25], [25, 25]])), 0.0, places=6)

    def test_bootstrap_con_grupos_separados_es_estable_y_persiste(self):
        X, referencia = self.dos_grupos()
        genero = np.array(["A"] * 80 + ["B"] * 80, dtype=object)
        aris, persistencia = robustez.estabilidad_bootstrap(X, referencia, genero, k=2, n_iteraciones=30, n_init=3)
        self.assertGreater(np.median(aris), 0.95)
        self.assertGreaterEqual(persistencia["n_iteraciones_significativo"].min(), 27)

    def test_bootstrap_sin_relacion_con_el_genero_no_persiste(self):
        X, referencia = self.dos_grupos()
        genero = np.random.default_rng(3).choice([f"G{i}" for i in range(6)], size=len(X)).astype(object)
        _, persistencia = robustez.estabilidad_bootstrap(X, referencia, genero, k=2, n_iteraciones=30, n_init=3)
        maximo = persistencia["n_iteraciones_significativo"].max() if len(persistencia) else 0
        self.assertLessEqual(maximo, 6)

    def test_bootstrap_es_reproducible_con_semilla(self):
        X, referencia = self.dos_grupos(n=40)
        genero = np.array(["A"] * 40 + ["B"] * 40, dtype=object)
        a1, _ = robustez.estabilidad_bootstrap(X, referencia, genero, k=2, n_iteraciones=10, n_init=2, semilla=5)
        a2, _ = robustez.estabilidad_bootstrap(X, referencia, genero, k=2, n_iteraciones=10, n_init=2, semilla=5)
        self.assertTrue(np.array_equal(a1, a2))

    def test_mahalanobis_marca_la_accesion_atipica_y_silueta_negativa_detecta_mezcla(self):
        X, etiquetas = self.dos_grupos()
        X[0] = [12.0, -12.0, 12.0]                               # accesion atipica dentro del clúster 0
        tabla, umbral = robustez.silueta_y_atipicos(X, etiquetas)
        self.assertTrue(tabla["atipica_mahalanobis"].iloc[0])
        self.assertLess(tabla["atipica_mahalanobis"].iloc[1:].mean(), 0.08)
        mezcladas = np.random.default_rng(1).integers(0, 2, len(X))
        self.assertGreater(robustez.silueta_y_atipicos(X, mezcladas)[0]["silueta_negativa"].mean(), 0.3)

    def test_confusion_temporal_detecta_clusters_que_son_la_fecha(self):
        etiquetas = np.repeat([0, 1], 50)
        fechas = np.array(["2024-08-29"] * 50 + ["2024-12-12"] * 50, dtype=object)
        metricas_fecha, tabla = robustez.confusion_temporal(etiquetas, fechas)
        self.assertGreater(metricas_fecha["cramers_v"], 0.95)
        self.assertAlmostEqual(metricas_fecha["ari_cluster_fecha"], 1.0)
        self.assertEqual(tabla.shape, (2, 2))


class PruebasCriterioRF(unittest.TestCase):
    def test_ambos_criterios_ubican_la_variable_informativa_y_sus_rankings_coinciden(self):
        generador = np.random.default_rng(0)
        X = generador.normal(size=(200, 8))
        y = (X[:, 0] > 0).astype(int)
        nombres = [f"v{i}" for i in range(8)]
        imp = {c: criterio_rf.importancias(X, y, nombres, c, n_arboles=100) for c in criterio_rf.CRITERIOS}
        for criterio in criterio_rf.CRITERIOS:
            self.assertEqual(imp[criterio].idxmax(), "v0")
        comparacion = criterio_rf.comparar_rankings(imp["gini"], imp["entropy"], top_n=3)
        self.assertGreater(comparacion["spearman"], 0.5)
        self.assertGreaterEqual(comparacion["n_comunes_top"], 2)

    def test_random_forest_acepta_ambos_criterios(self):
        X, y = datos_con_clases(senal=6.0)
        for criterio in criterio_rf.CRITERIOS:
            resultado = modelos.validacion_cruzada_rf([X], y, n_arboles=30, criterio=criterio)
            self.assertGreater(np.mean(resultado.predicho == y), 0.8)


if __name__ == "__main__":
    unittest.main()
