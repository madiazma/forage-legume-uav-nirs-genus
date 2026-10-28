"""Pruebas de la línea base logística (56), las fuentes de variación (57) y la sensibilidad (58) con datos sintéticos
(no requieren los datos del proyecto).

Ejecutar desde la carpeta de scripts:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analisis_genero import config, fuentes_variacion, logistica, sensibilidad  # noqa: E402

config.N_JOBS = 1   # pruebas deterministas y livianas


def datos_con_clases(n_clases: int = 6, por_clase: int = 15, n_variables: int = 20, senal: float = 0.0,
                     semilla: int = 0):
    generador = np.random.default_rng(semilla)
    y = np.repeat([f"G{i}" for i in range(n_clases)], por_clase).astype(object)
    X = generador.normal(size=(len(y), n_variables))
    for i in range(n_clases):
        X[y == f"G{i}", i % n_variables] += senal
    return X, y


class PruebasLogistica(unittest.TestCase):
    GRILLAS = {"grilla_pc": (2, 5, 10), "grilla_c": (0.1, 1.0)}

    def test_con_senal_acierta_y_sin_senal_queda_cerca_del_azar(self):
        X, y = datos_con_clases(senal=6.0)
        con = logistica.validacion_cruzada_logistica([X], y, **self.GRILLAS)
        self.assertGreater(np.mean(con.predicho == y), 0.7)
        X0, y0 = datos_con_clases(senal=0.0, semilla=1)
        sin = logistica.validacion_cruzada_logistica([X0], y0, **self.GRILLAS)
        self.assertLess(np.mean(sin.predicho == y0), 1 / 6 + 0.2)

    def test_la_prueba_no_influye_en_el_ajuste(self):
        X, y = datos_con_clases(senal=3.0)
        tr, te = np.arange(0, 70), np.arange(70, 90)
        base = logistica._componentes([X], tr, te, 5)[0]
        X2 = X.copy()
        X2[te] += 1000
        self.assertTrue(np.allclose(base, logistica._componentes([X2], tr, te, 5)[0]))

    def test_mcnemar_cuenta_discordantes(self):
        a = np.array([True] * 10 + [False] * 5 + [True] * 5)
        b = np.array([False] * 10 + [True] * 5 + [True] * 5)
        r = logistica.mcnemar_exacto(a, b)
        self.assertEqual((r["solo_acierta_a"], r["solo_acierta_b"]), (10, 5))

    def test_bootstrap_estratificado_conserva_todos_los_generos(self):
        y = np.array(["A"] * 20 + ["B"] * 2 + ["C"], dtype=object)
        pred = y.copy()
        pred[:5] = "B"
        muestras = logistica.intervalo_bootstrap(y, {"m": pred}, n_remuestras=200)["m"]
        # con los 3 géneros siempre presentes, el acierto balanceado es siempre (recall_A + 1 + 1) / 3 <= 1
        self.assertTrue(np.all(muestras[:, 1] >= (0.0 + 2) / 3 - 1e-9))

    def test_bootstrap_por_grupos_remuestrea_grupos_completos(self):
        y = np.repeat(["A", "B"], 6).astype(object)
        grupos = np.repeat(np.arange(4), 3)                 # 4 accesiones con 3 réplicas cada una
        pred = y.copy()
        pred[:3] = "B"                                       # la accesión 0 falla en sus 3 réplicas
        muestras = logistica.intervalo_bootstrap(y, {"m": pred}, n_remuestras=300, grupos=grupos)["m"]
        # el acierto solo puede tomar valores múltiplos de 1/4 (grupos enteros), nunca fracciones de réplica
        self.assertTrue(np.allclose((muestras[:, 0] * 4) % 1, 0))


class PruebasParticion(unittest.TestCase):
    def test_recupera_el_bloque_con_efecto_y_calibra_el_nulo(self):
        generador = np.random.default_rng(3)
        n = 150
        a = generador.normal(size=(n, 3))
        b = generador.normal(size=(n, 2))
        Y = generador.normal(size=(n, 25))
        Y[:, :3] += 2 * a
        tabla = fuentes_variacion.particion_varianza(Y, {"a": a, "b": b}, n_permutaciones=199).set_index("bloque")
        self.assertGreater(tabla.loc["a", "r2_ajustado_unico"], 0.1)
        self.assertLess(tabla.loc["a", "p_unico"], 0.01)
        self.assertLess(abs(tabla.loc["b", "r2_ajustado_unico"]), 0.02)
        self.assertGreater(tabla.loc["b", "p_unico"], 0.05)

    def test_fraccion_compartida_con_bloques_colineales(self):
        generador = np.random.default_rng(4)
        n = 150
        a = generador.normal(size=(n, 1))
        b = a + generador.normal(scale=0.05, size=(n, 1))      # casi la misma variable
        Y = 3 * a + generador.normal(size=(n, 1))
        tabla = fuentes_variacion.particion_varianza(Y, {"a": a, "b": b}, n_permutaciones=99).set_index("bloque")
        self.assertGreater(tabla.loc["compartido", "r2_ajustado_unico"], 0.5)   # casi todo es compartido

    def test_secuencial_suma_uno(self):
        generador = np.random.default_rng(5)
        n = 80
        bloques = [("x", generador.normal(size=(n, 2))), ("z", generador.normal(size=(n, 3)))]
        Y = generador.normal(size=(n, 10))
        tabla = fuentes_variacion.particion_secuencial(Y, bloques)
        self.assertAlmostEqual(tabla["eta2"].sum(), 1.0)

    def test_omega2_no_premia_factores_de_muchos_gl_sin_efecto(self):
        generador = np.random.default_rng(9)
        n = 600
        ruido = pd.get_dummies(pd.Series(generador.integers(0, 200, n))).to_numpy(float)[:, 1:]  # ~200 gl, sin efecto
        x = generador.normal(size=(n, 1))
        Y = x @ generador.normal(size=(1, 8)) + generador.normal(size=(n, 8))
        tabla = fuentes_variacion.particion_secuencial(Y, [("x", x), ("ruido", ruido)]).set_index("bloque")
        self.assertGreater(tabla.loc["ruido", "eta2"], 0.15)           # η² se infla con ~200 gl
        self.assertLess(abs(tabla.loc["ruido", "omega2"]), 0.05)       # ω² no


class PruebasGAM(unittest.TestCase):
    def test_el_termino_que_genera_el_acierto_explica_mas_devianza(self):
        generador = np.random.default_rng(6)
        generos = [f"G{i}" for i in range(12)]
        filas = []
        for g_i, g in enumerate(generos):
            for _ in range(20):
                dia = generador.uniform(0, 200)
                filas.append({"genero": g, "dia_muestreo": dia, "dias_floracion": generador.uniform(40, 200),
                              "dias_desde_floracion": generador.uniform(-20, 150),
                              "grupo_funcional": ["herbácea", "trepadora", "arbustiva"][g_i % 3],
                              "grupo_taxonomico": ["T1", "T2"][g_i % 2], "n_genero": 20,
                              "acierto": int(generador.random() < 1 / (1 + np.exp(-(dia - 100) / 20)))})
        datos_gam = pd.DataFrame(filas)
        datos_gam["n_genero"] = datos_gam["n_genero"] + np.arange(len(datos_gam)) % 3   # evita columna constante
        terminos, efectos, curvas = fuentes_variacion.gam_acierto(datos_gam, n_bootstrap=30)
        terminos = terminos.set_index("termino")
        self.assertEqual(terminos["devianza_explicada_unica_pct"].idxmax(), "momento")
        self.assertTrue((terminos["devianza_explicada_unica_pct"] < 100).all())
        momento = efectos[efectos["termino"] == "momento"].iloc[0]
        self.assertGreater(momento["efecto_pp"], 20)                       # P75 vs. P25 del día de muestreo
        self.assertGreater(momento["ic95_inf_pp"], 0)
        self.assertEqual(set(curvas["termino"]), {"momento", "estado_fenologico"})

    def test_genero_que_siempre_acierta_no_rompe_el_ajuste(self):
        # separación: la mitad de los géneros acierta siempre y la otra nunca; la penalización mantiene todo finito
        generador = np.random.default_rng(10)
        filas = [{"genero": f"G{g}", "dia_muestreo": generador.uniform(0, 200),
                  "dias_desde_floracion": generador.uniform(-20, 150), "grupo_funcional": ["a", "b"][g % 2],
                  "grupo_taxonomico": ["T1", "T2", "T3"][g % 3], "n_genero": 5 + g, "acierto": int(g < 5)}
                 for g in range(10) for _ in range(12)]
        terminos, efectos, _ = fuentes_variacion.gam_acierto(pd.DataFrame(filas), n_bootstrap=20)
        self.assertTrue(np.isfinite(efectos["efecto_pp"]).all())
        self.assertTrue(((efectos["efecto_pp"].abs()) <= 100).all())


class PruebasSensibilidad(unittest.TestCase):
    def test_residualizar_quita_el_efecto_y_solo_usa_el_entrenamiento(self):
        generador = np.random.default_rng(7)
        n = 100
        W = generador.normal(size=(n, 2))
        X = 5 * W[:, :1] + generador.normal(size=(n, 4))
        tr, te = np.arange(80), np.arange(80, 100)
        residuo = sensibilidad.residualizar([X], W, tr)[0]
        coef = np.linalg.lstsq(np.hstack([np.ones((80, 1)), W[tr]]), residuo[tr], rcond=None)[0]
        self.assertTrue(np.allclose(coef[1:], 0, atol=1e-8))
        X2 = X.copy()
        X2[te] += 100
        self.assertTrue(np.allclose(sensibilidad.residualizar([X2], W, tr)[0][tr], residuo[tr]))

    def test_corregir_por_la_fuente_que_define_la_clase_destruye_el_acierto(self):
        # la única señal espectral es la fuente W: al corregir por W, el acierto debe caer al azar
        generador = np.random.default_rng(8)
        y = np.repeat(["A", "B", "C"], 30).astype(object)
        W = pd.get_dummies(pd.Series(y)).to_numpy(float)[:, 1:]
        X = W @ generador.normal(scale=3, size=(2, 15)) + generador.normal(size=(90, 15))
        folds = sensibilidad._folds_estratificados(y)
        base = sensibilidad.validar([X], y, "logistica", folds, n_pc=5)
        corregido = sensibilidad.validar([X], y, "logistica", folds, n_pc=5, W=W)
        self.assertGreater(np.mean(base == y), 0.9)
        self.assertLess(np.mean(corregido == y), 0.6)


if __name__ == "__main__":
    unittest.main()
