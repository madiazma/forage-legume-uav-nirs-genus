"""Pipeline 56 — línea base tradicional: regresión logística multinomial frente a PLS-DA y Random Forest.

La identificación del género es un problema de **clasificación multiclase**; el modelo de referencia clásico para
eso es la regresión logística multinomial. Aquí se usa como línea base con la que se comparan PLS-DA y Random Forest
(pipeline 41), con exactamente los mismos folds externos y sin fuga de información:

* **Modelo.** En cada fold externo: estandarización (con balanceo por bloques en el combinado, igual que PLS-DA),
  PCA ajustado solo con el entrenamiento, componentes reescalados a varianza 1 y regresión logística multinomial
  con penalización L2. Con más variables que accesiones (2151 bandas NIRS frente a ~226 de entrenamiento) la
  logística sin reducción ni penalización no tiene solución única; PCA + L2 es la forma estándar de ajustarla
  (p. ej. Hastie, Tibshirani & Friedman 2009, cap. 4 y 18).
* **Selección anidada.** El número de componentes (``config.GRILLA_PC_LOGISTICA``) y C (``config.GRILLA_C_LOGISTICA``)
  se eligen por acierto medio en un CV interno de 5 folds que solo ve el entrenamiento del fold externo, y la
  estandarización y el PCA se reajustan dentro de cada fold interno. Empates: menos componentes y menor C (modelo
  más simple).
* **Comparación pareada.** Como las tres técnicas predicen las mismas accesiones con los mismos folds, se comparan
  accesión por accesión: prueba exacta de McNemar (aciertos discordantes; McNemar 1947) con corrección de Holm, y
  bootstrap de accesiones estratificado por género (``config.N_BOOTSTRAP_COMPARACION`` remuestras) para el IC 95 % de
  la diferencia de acierto y de acierto balanceado. También se informan F1 macro y kappa de Cohen.

Salidas en ``config.CARPETA_SALIDA`` (prefijo ``56_``): ver ``README.md``.
"""

from __future__ import annotations

import argparse
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests

from . import config, datos, graficos, metricas, modelos

PREFIJO = "56_"
NOMBRES_MODELO = {"logistica": "Logística multinomial", "plsda": "PLS-DA", "rf": "Random Forest"}


@dataclass
class ResultadoLogistica(modelos.ResultadoCV):
    """Además de lo de ``ResultadoCV``: probabilidad asignada al género real y los hiperparámetros por fold."""

    prob_genero_real: np.ndarray = field(default_factory=lambda: np.array([]))
    pc_por_fold: list[int] = field(default_factory=list)
    c_por_fold: list[float] = field(default_factory=list)


# --------------------------------------------------------------------------------------
# Modelo
# --------------------------------------------------------------------------------------

def _componentes(bloques: list[np.ndarray], i_tr: np.ndarray, i_te: np.ndarray,
                 n_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Estandariza (estadísticas del entrenamiento), proyecta en hasta ``n_max`` componentes principales ajustados con
    el entrenamiento y reescala cada componente a varianza 1, para que la penalización L2 los trate por igual."""
    X_tr, X_te = modelos.estandarizar_bloques(bloques, i_tr, i_te)
    n = int(min(n_max, X_tr.shape[0] - 1, X_tr.shape[1]))
    pca = PCA(n_components=n, random_state=config.SEMILLA).fit(X_tr)
    Z_tr, Z_te = pca.transform(X_tr), pca.transform(X_te)
    escala = Z_tr.std(axis=0)
    escala[escala == 0] = 1.0
    return Z_tr / escala, Z_te / escala


def _logistica(C: float) -> LogisticRegression:
    # lbfgs con más de dos clases ajusta la versión multinomial (softmax), no uno-contra-todos
    return LogisticRegression(C=C, max_iter=5000, random_state=config.SEMILLA)


def _ajustar(Z_tr: np.ndarray, y_tr: np.ndarray, C: float) -> LogisticRegression:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        return _logistica(C).fit(Z_tr, y_tr)


def _aciertos_fold_interno(bloques: list[np.ndarray], y: np.ndarray, tr: np.ndarray, va: np.ndarray,
                           n_pc: int, grilla_c: tuple[float, ...]) -> dict[tuple[int, float], float]:
    """Acierto de cada C con ``n_pc`` componentes en un fold interno (una tarea paralela)."""
    Z_tr, Z_va = _componentes(bloques, tr, va, n_pc)
    return {(n_pc, C): float(np.mean(_ajustar(Z_tr, y[tr], C).predict(Z_va) == y[va])) for C in grilla_c}


def _elegir_hiperparametros(bloques: list[np.ndarray], y: np.ndarray, i_tr: np.ndarray,
                            grilla_pc: tuple[int, ...], grilla_c: tuple[float, ...], semilla: int) -> tuple[int, float]:
    """CV interno solo con ``i_tr``: la combinación (nº de componentes, C) con mayor acierto medio. Cada par
    (fold interno, nº de componentes) es una tarea en paralelo (``config.N_JOBS``). Los valores de la grilla mayores
    que los componentes disponibles se recortan (y se descartan si repiten un valor ya evaluado). Empates: menos
    componentes y menor C (modelo más simple)."""
    interno = StratifiedKFold(n_splits=config.N_FOLDS_INTERNOS, shuffle=True, random_state=semilla)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        particiones = list(interno.split(i_tr, y[i_tr]))
    tope = min(min(len(a) for a, _ in particiones) - 1, sum(b.shape[1] for b in bloques))
    grilla_pc = tuple(sorted({min(n, tope) for n in grilla_pc}))
    por_tarea = Parallel(n_jobs=config.N_JOBS)(
        delayed(_aciertos_fold_interno)(bloques, y, i_tr[a], i_tr[b], n_pc, grilla_c)
        for a, b in particiones for n_pc in grilla_pc)
    aciertos: dict[tuple[int, float], list[float]] = {}
    for resultado in por_tarea:
        for clave, valor in resultado.items():
            aciertos.setdefault(clave, []).append(valor)
    return max(aciertos, key=lambda clave: (np.mean(aciertos[clave]), -clave[0], -clave[1]))


def ajustar_predecir_logistica(bloques: list[np.ndarray], y: np.ndarray, i_tr: np.ndarray, i_te: np.ndarray,
                               grilla_pc: tuple[int, ...] = config.GRILLA_PC_LOGISTICA,
                               grilla_c: tuple[float, ...] = config.GRILLA_C_LOGISTICA,
                               semilla: int = config.SEMILLA) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Un fold externo: elige (componentes, C) en CV interno, ajusta con ``i_tr`` y predice ``i_te``.
    Devuelve ``(predicho, probabilidad del género real, nº de componentes, C)``; la probabilidad es 0 si el
    género real no estaba en el entrenamiento (no se puede predecir)."""
    y = np.asarray(y, dtype=object)
    n_pc, C = _elegir_hiperparametros(bloques, y, i_tr, grilla_pc, grilla_c, semilla)
    Z_tr, Z_te = _componentes(bloques, i_tr, i_te, n_pc)
    modelo = _ajustar(Z_tr, y[i_tr], C)
    probabilidades = modelo.predict_proba(Z_te)
    posicion = {clase: j for j, clase in enumerate(modelo.classes_)}
    prob_real = np.array([probabilidades[i, posicion[c]] if c in posicion else 0.0 for i, c in enumerate(y[i_te])])
    return modelo.predict(Z_te), prob_real, int(Z_tr.shape[1]), float(C)


def validacion_cruzada_logistica(bloques: list[np.ndarray], y: np.ndarray, semilla: int = config.SEMILLA,
                                 **kwargs) -> ResultadoLogistica:
    """Validación cruzada externa con los MISMOS folds que ``modelos.validacion_cruzada_plsda`` y ``_rf``."""
    y = np.asarray(y, dtype=object)
    resultado = ResultadoLogistica(predicho=np.empty(len(y), dtype=object), prob_genero_real=np.zeros(len(y)))
    externo = StratifiedKFold(n_splits=config.N_FOLDS_EXTERNOS, shuffle=True, random_state=semilla)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        particiones = list(externo.split(np.zeros(len(y)), y))
    for i_tr, i_te in particiones:
        predicho, prob, n_pc, C = ajustar_predecir_logistica(bloques, y, i_tr, i_te, semilla=semilla, **kwargs)
        resultado.predicho[i_te], resultado.prob_genero_real[i_te] = predicho, prob
        resultado.pc_por_fold.append(n_pc)
        resultado.c_por_fold.append(C)
        resultado.accuracy_por_fold.append(float(np.mean(predicho == y[i_te])))
    return resultado


# --------------------------------------------------------------------------------------
# Métricas y comparación pareada
# --------------------------------------------------------------------------------------

def metricas_extendidas(y_real: np.ndarray, y_predicho: np.ndarray) -> dict[str, float]:
    """``metricas.resumen_clasificacion`` más F1 macro (promedio por género, sin pesar por tamaño) y kappa de Cohen
    (acierto corregido por el esperado al azar con las frecuencias observadas)."""
    real, predicho = np.asarray(y_real).astype(str), np.asarray(y_predicho).astype(str)
    return {**metricas.resumen_clasificacion(y_real, y_predicho),
            "f1_macro": float(f1_score(real, predicho, average="macro", labels=np.unique(real), zero_division=0)),
            "kappa_cohen": float(cohen_kappa_score(real, predicho))}


def intervalo_bootstrap(y_real: np.ndarray, predicciones: dict[str, np.ndarray],
                        n_remuestras: int = config.N_BOOTSTRAP_COMPARACION, semilla: int = config.SEMILLA,
                        grupos: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Bootstrap **estratificado por género** (se remuestrea con reemplazo dentro de cada género, así todos los géneros
    siguen presentes y el acierto balanceado se promedia siempre sobre los mismos géneros; sin estratificar, las
    remuestras pierden géneros raros y el acierto balanceado se sesga hacia arriba). Con ``grupos`` (p. ej. la
    accesión de cada parcela) se remuestrean grupos completos, porque las réplicas de un grupo no son independientes.
    El mismo índice se usa para todos los modelos, así que las diferencias son pareadas. Devuelve, por modelo, una
    matriz ``(n_remuestras, 2)`` con acierto y acierto balanceado."""
    y_real = np.asarray(y_real).astype(str)
    generador = np.random.default_rng(semilla)
    grupos = np.arange(len(y_real)) if grupos is None else np.asarray(grupos)
    filas_de = pd.Series(np.arange(len(y_real))).groupby(grupos).apply(np.asarray)
    genero_de = pd.Series(y_real).groupby(grupos).first()
    estratos = [genero_de.index[genero_de == g].to_numpy() for g in np.unique(genero_de)]
    salida = {m: np.empty((n_remuestras, 2)) for m in predicciones}
    predicciones = {m: np.asarray(p).astype(str) for m, p in predicciones.items()}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        for b in range(n_remuestras):
            elegidos = np.concatenate([generador.choice(e, len(e), replace=True) for e in estratos])
            idx = np.concatenate([filas_de[g] for g in elegidos])
            for m, p in predicciones.items():
                salida[m][b] = (np.mean(y_real[idx] == p[idx]), balanced_accuracy_score(y_real[idx], p[idx]))
    return salida


def mcnemar_exacto(acierto_a: np.ndarray, acierto_b: np.ndarray) -> dict[str, float]:
    """Prueba exacta de McNemar sobre los pares discordantes (bilateral)."""
    solo_a = int(np.sum(acierto_a & ~acierto_b))
    solo_b = int(np.sum(~acierto_a & acierto_b))
    p = binomtest(solo_a, solo_a + solo_b, 0.5).pvalue if solo_a + solo_b else 1.0
    return {"solo_acierta_a": solo_a, "solo_acierta_b": solo_b, "p_mcnemar": float(p)}


def comparar_pareado(y_real: np.ndarray, predicciones: dict[str, np.ndarray], referencia: str,
                     remuestras: dict[str, np.ndarray]) -> pd.DataFrame:
    """Cada modelo frente a ``referencia``: diferencia de acierto y de acierto balanceado (IC 95 % bootstrap
    pareado) y McNemar exacto. La corrección de Holm se aplica fuera, sobre todas las comparaciones."""
    y_real = np.asarray(y_real).astype(str)
    base = np.asarray(predicciones[referencia]).astype(str) == y_real
    filas = []
    for modelo, predicho in predicciones.items():
        if modelo == referencia:
            continue
        acierto = np.asarray(predicho).astype(str) == y_real
        diferencia = remuestras[modelo] - remuestras[referencia]
        filas.append({
            "modelo": modelo, "referencia": referencia,
            "dif_accuracy": float(acierto.mean() - base.mean()),
            "dif_accuracy_ic95_inf": float(np.quantile(diferencia[:, 0], 0.025)),
            "dif_accuracy_ic95_sup": float(np.quantile(diferencia[:, 0], 0.975)),
            "dif_balanced_accuracy": float(balanced_accuracy_score(y_real, np.asarray(predicho).astype(str))
                                           - balanced_accuracy_score(y_real, np.asarray(predicciones[referencia]).astype(str))),
            "dif_balanced_ic95_inf": float(np.quantile(diferencia[:, 1], 0.025)),
            "dif_balanced_ic95_sup": float(np.quantile(diferencia[:, 1], 0.975)),
            **mcnemar_exacto(acierto, base),
        })
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------

def _leer_41(carpeta: Path) -> pd.DataFrame:
    ruta = carpeta / "41_predicciones_por_accesion.csv"
    if not ruta.exists():
        raise FileNotFoundError(f"Falta '{ruta.name}'. Ejecuta primero el pipeline 41 (clasificación supervisada).")
    return pd.read_csv(ruta, encoding="utf-8-sig").set_index("accesion")


def ejecutar(salida: str | Path | None = None, verbose: bool = False) -> dict[str, pd.DataFrame]:
    carpeta = datos.asegurar_carpeta_salida(salida)
    print("Cargando datos y construyendo los tres enfoques...", flush=True)
    enfoques = datos.cargar_datos_enfoques(verbose=verbose)
    previas = _leer_41(carpeta)

    filas_metricas, filas_comparacion, filas_recall, predicciones_tabla = [], [], [], []
    print("\nRegresión logística multinomial (PCA + L2, CV anidada) por enfoque...", flush=True)
    for enfoque in config.ENFOQUES:
        d = enfoques[enfoque.clave]
        inicio = time.time()
        resultado = validacion_cruzada_logistica(d.bloques, d.genero)
        y = d.genero
        predicciones = {"logistica": resultado.predicho,
                        "plsda": previas.loc[d.accesiones, f"plsda_{enfoque.clave}"].to_numpy(dtype=object),
                        "rf": previas.loc[d.accesiones, f"rf_{enfoque.clave}"].to_numpy(dtype=object)}
        remuestras = intervalo_bootstrap(y, predicciones)
        for modelo, predicho in predicciones.items():
            fila = {"enfoque": enfoque.clave, "modelo": modelo, **metricas_extendidas(y, predicho),
                    "accuracy_ic95_inf": float(np.quantile(remuestras[modelo][:, 0], 0.025)),
                    "accuracy_ic95_sup": float(np.quantile(remuestras[modelo][:, 0], 0.975)),
                    "balanced_ic95_inf": float(np.quantile(remuestras[modelo][:, 1], 0.025)),
                    "balanced_ic95_sup": float(np.quantile(remuestras[modelo][:, 1], 0.975))}
            if modelo == "logistica":
                fila.update({"prob_media_genero_real": float(resultado.prob_genero_real.mean()),
                             "componentes_por_fold": str(resultado.pc_por_fold),
                             "C_por_fold": str(resultado.c_por_fold),
                             "accuracy_por_fold": str([round(a, 3) for a in resultado.accuracy_por_fold])})
            filas_metricas.append(fila)
            filas_recall.append(metricas.recall_por_genero(y, predicho).assign(enfoque=enfoque.clave, modelo=modelo))
        filas_comparacion.append(comparar_pareado(y, predicciones, "logistica", remuestras)
                                 .assign(enfoque=enfoque.clave))
        predicciones_tabla.append(pd.DataFrame({"accesion": d.accesiones, "enfoque": enfoque.clave,
                                                "genero_real": y, "logistica": resultado.predicho,
                                                "prob_genero_real_logistica": resultado.prob_genero_real}))
        print(f"  {enfoque.nombre_corto:10s}: acierto {np.mean(resultado.predicho == y):.1%}, balanceado "
              f"{balanced_accuracy_score(y.astype(str), resultado.predicho.astype(str)):.1%}  "
              f"(componentes por fold {resultado.pc_por_fold}, C {resultado.c_por_fold})  "
              f"[{time.time() - inicio:.0f} s]", flush=True)

    tabla_metricas = pd.DataFrame(filas_metricas)
    tabla_metricas = tabla_metricas[["enfoque", "modelo"] + [c for c in tabla_metricas.columns
                                                             if c not in ("enfoque", "modelo")]]
    tabla_comparacion = pd.concat(filas_comparacion, ignore_index=True)
    tabla_comparacion["p_mcnemar_holm"] = multipletests(tabla_comparacion["p_mcnemar"], method="holm")[1]
    tabla_comparacion = tabla_comparacion[["enfoque"] + [c for c in tabla_comparacion.columns if c != "enfoque"]]
    tabla_recall = pd.concat(filas_recall, ignore_index=True)

    for tabla, nombre in ((tabla_metricas, "metricas_modelos"), (tabla_comparacion, "comparacion_pareada"),
                          (tabla_recall, "recall_por_genero"),
                          (pd.concat(predicciones_tabla, ignore_index=True), "predicciones_logistica")):
        tabla.to_csv(carpeta / f"{PREFIJO}{nombre}.csv", index=False, encoding="utf-8-sig")

    # tabla para el artículo (encabezados en inglés, como el resto del manuscrito)
    nombres_en = {"logistica": "Multinomial logistic regression (PCA + L2)", "plsda": "PLS-DA", "rf": "Random Forest"}
    articulo = pd.DataFrame({
        "Approach": tabla_metricas["enfoque"].map({e.clave: e.nombre_corto for e in config.ENFOQUES}),
        "Model": tabla_metricas["modelo"].map(nombres_en),
        "Accuracy (%) [95% CI]": [f"{a:.1f} [{i:.1f}, {s:.1f}]" for a, i, s in
                                  zip(tabla_metricas["accuracy"] * 100, tabla_metricas["accuracy_ic95_inf"] * 100,
                                      tabla_metricas["accuracy_ic95_sup"] * 100)],
        "Balanced accuracy (%) [95% CI]": [f"{a:.1f} [{i:.1f}, {s:.1f}]" for a, i, s in
                                           zip(tabla_metricas["balanced_accuracy"] * 100,
                                               tabla_metricas["balanced_ic95_inf"] * 100,
                                               tabla_metricas["balanced_ic95_sup"] * 100)],
        "Macro F1": tabla_metricas["f1_macro"].round(3),
        "Cohen's kappa": tabla_metricas["kappa_cohen"].round(3),
        "Majority baseline (%)": (tabla_metricas["linea_base_mayoritaria"] * 100).round(1),
    })
    articulo.to_csv(carpeta / f"{PREFIJO}tabla_articulo.csv", index=False, encoding="utf-8-sig")

    graficos.figura_linea_base_logistica(tabla_metricas, tabla_comparacion, NOMBRES_MODELO,
                                         carpeta / f"{PREFIJO}comparacion_linea_base")
    print("\n" + articulo.to_string(index=False))
    print("\nComparación pareada frente a la logística (Δ = modelo - logística):")
    print(tabla_comparacion[["enfoque", "modelo", "dif_accuracy", "dif_accuracy_ic95_inf", "dif_accuracy_ic95_sup",
                             "dif_balanced_accuracy", "solo_acierta_a", "solo_acierta_b", "p_mcnemar_holm"]]
          .round(3).to_string(index=False))
    print(f"\nListo. Resultados en: {carpeta}", flush=True)
    return {"metricas": tabla_metricas, "comparacion": tabla_comparacion, "articulo": articulo}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--salida", default=None, help="Carpeta de salida (por defecto config.CARPETA_SALIDA).")
    parser.add_argument("--verbose", action="store_true", help="Muestra el resumen de la carga de datos.")
    argumentos = parser.parse_args(argv)
    ejecutar(argumentos.salida, argumentos.verbose)


if __name__ == "__main__":
    main()
