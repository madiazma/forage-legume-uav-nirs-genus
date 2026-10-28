"""Pipeline 61 — métricas de clasificación en entrenamiento, validación y prueba.

Los aciertos que se reportan (pipelines 41 y 56) son de PRUEBA. Para mostrar el diseño completo de la validación cruzada
anidada (5 folds externos × 5 internos, estratificados por género) se calculan, con los mismos folds y semillas, las
métricas de los tres conjuntos:

* **Entrenamiento (80 %, 226-227 accesiones por fold):** el modelo final de cada fold predice sus propias accesiones de
  entrenamiento. Mide cuánto memoriza el modelo; no se reporta como resultado.
* **Validación (16 % en cada fold interno; juntando los 5 cubren el 80 % de entrenamiento una vez):** predicciones del CV
  interno con los hiperparámetros que se eligieron (componentes de PLS-DA; componentes y C de la logística). Random Forest
  no ajusta hiperparámetros: su "validación" es la predicción fuera de bolsa (OOB).
* **Prueba (20 %, 56-57 accesiones por fold; juntando los 5, todas una vez):** el resultado que se reporta.

Métricas: acierto, acierto balanceado, F1 macro y ponderado, precisión y exhaustividad macro, kappa de Cohen y MCC. Las
macro se promedian sobre los géneros presentes en cada conjunto; un fold de prueba (~56 accesiones) no contiene todos los
géneros raros, así que su media por fold sale más alta que la de todas juntas: para prueba, usar la tabla agrupada.

Salidas en ``config.CARPETA_SALIDA`` (prefijo ``61_``): ver ``README.md``.
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold

from . import config, datos, graficos, logistica, modelos

PREFIJO = "61_"
CONJUNTOS = ("entrenamiento", "validacion", "prueba")
GRILLA_PLS = tuple(range(1, config.MAX_COMPONENTES_PLS + 1))


def metricas_conjunto(y, p) -> dict[str, float]:
    """Métricas de clasificación multiclase; las macro, sobre los géneros presentes en ``y``."""
    y, p = np.asarray(y).astype(str), np.asarray(p).astype(str)
    etiquetas = np.unique(y)
    return {"n": len(y), "n_generos": len(etiquetas),
            "accuracy": accuracy_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, p),
            "f1_macro": f1_score(y, p, labels=etiquetas, average="macro", zero_division=0),
            "f1_ponderado": f1_score(y, p, labels=etiquetas, average="weighted", zero_division=0),
            "precision_macro": precision_score(y, p, labels=etiquetas, average="macro", zero_division=0),
            "recall_macro": recall_score(y, p, labels=etiquetas, average="macro", zero_division=0),
            "kappa_cohen": cohen_kappa_score(y, p), "mcc": matthews_corrcoef(y, p)}


def _interno(tr: np.ndarray, y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        return list(StratifiedKFold(config.N_FOLDS_INTERNOS, shuffle=True, random_state=config.SEMILLA).split(tr, y[tr]))


def plsda_fold(bloques, y, tr, te):
    """Mismo criterio que ``modelos.ajustar_predecir_plsda``; devuelve también las predicciones de validación."""
    particiones = _interno(tr, y)
    pred_val = {n: np.empty(len(tr), dtype=object) for n in GRILLA_PLS}
    for a, b in particiones:
        X_a, X_b = modelos.estandarizar_bloques(bloques, tr[a], tr[b])
        pred = modelos.PLSDA(max(GRILLA_PLS)).fit(X_a, y[tr[a]]).predecir_multiples(X_b, GRILLA_PLS)
        for n in GRILLA_PLS:
            pred_val[n][b] = pred[n]
    medias = {n: np.mean([np.mean(pred_val[n][b] == y[tr[b]]) for _, b in particiones]) for n in GRILLA_PLS}
    n = max(GRILLA_PLS, key=lambda k: (medias[k], -k))
    X_tr, X_te = modelos.estandarizar_bloques(bloques, tr, te)
    m = modelos.PLSDA(n).fit(X_tr, y[tr])
    return m.predecir(X_tr), pred_val[n], m.predecir(X_te), f"{n} componentes"


def _logistica_interno(bloques, y, tr, a, b, n):
    Z_a, Z_b = logistica._componentes(bloques, tr[a], tr[b], n)
    return {(n, C): logistica._ajustar(Z_a, y[tr[a]], C).predict(Z_b) for C in config.GRILLA_C_LOGISTICA}


def logistica_fold(bloques, y, tr, te):
    """Mismo criterio que ``logistica.ajustar_predecir_logistica``; devuelve también las predicciones de validación."""
    particiones = _interno(tr, y)
    tope = min(min(len(a) for a, _ in particiones) - 1, sum(bl.shape[1] for bl in bloques))
    grilla = tuple(sorted({min(n, tope) for n in config.GRILLA_PC_LOGISTICA}))
    tareas = [(i, n) for i in range(len(particiones)) for n in grilla]
    resultados = Parallel(n_jobs=config.N_JOBS)(
        delayed(_logistica_interno)(bloques, y, tr, *particiones[i], n) for i, n in tareas)
    pred_val: dict[tuple[int, float], np.ndarray] = {}
    for (i, _), res in zip(tareas, resultados):
        b = particiones[i][1]
        for clave, pred in res.items():
            pred_val.setdefault(clave, np.empty(len(tr), dtype=object))[b] = pred
    medias = {k: np.mean([np.mean(v[b] == y[tr[b]]) for _, b in particiones]) for k, v in pred_val.items()}
    n, C = max(medias, key=lambda k: (medias[k], -k[0], -k[1]))
    Z_tr, Z_te = logistica._componentes(bloques, tr, te, n)
    m = logistica._ajustar(Z_tr, y[tr], C)
    return m.predict(Z_tr), pred_val[(n, C)], m.predict(Z_te), f"{n} componentes, C = {C:g}"


def rf_fold(bloques, y, tr, te):
    X = np.hstack(bloques)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = RandomForestClassifier(n_estimators=config.RF_N_ARBOLES, class_weight="balanced", random_state=config.SEMILLA,
                                   n_jobs=-1, oob_score=True).fit(X[tr], y[tr])
    oob = m.oob_decision_function_
    pred_oob = np.where(np.isnan(oob).any(axis=1), None, m.classes_[np.nan_to_num(oob).argmax(axis=1)])
    return m.predict(X[tr]), pred_oob, m.predict(X[te]), "sin ajuste (validación = fuera de bolsa)"


MODELOS_FOLD = {"logistica": logistica_fold, "plsda": plsda_fold, "rf": rf_fold}


def ejecutar(salida: str | Path | None = None, verbose: bool = False) -> dict[str, pd.DataFrame]:
    carpeta = datos.asegurar_carpeta_salida(salida)
    print("Cargando datos y construyendo los tres enfoques...", flush=True)
    enfoques = datos.cargar_datos_enfoques(verbose=verbose)
    filas, agrupadas = [], []
    print("\nEntrenamiento / validación / prueba por fold externo...", flush=True)
    for enfoque in config.ENFOQUES:
        d = enfoques[enfoque.clave]
        y = np.asarray(d.genero, dtype=object)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The least populated class")
            externos = list(StratifiedKFold(config.N_FOLDS_EXTERNOS, shuffle=True, random_state=config.SEMILLA)
                            .split(np.zeros(len(y)), y))
        prueba_total = {m: np.empty(len(y), dtype=object) for m in MODELOS_FOLD}
        inicio = time.time()
        for k, (tr, te) in enumerate(externos, 1):
            for modelo, funcion in MODELOS_FOLD.items():
                p_tr, p_val, p_te, hiper = funcion(d.bloques, y, tr, te)
                prueba_total[modelo][te] = p_te
                validos = np.array([v is not None for v in p_val])
                for conjunto, (yy, pp) in {"entrenamiento": (y[tr], p_tr), "validacion": (y[tr][validos], p_val[validos]),
                                           "prueba": (y[te], p_te)}.items():
                    filas.append({"enfoque": enfoque.clave, "modelo": modelo, "fold": k, "conjunto": conjunto,
                                  "hiperparametros": hiper, **metricas_conjunto(yy, pp)})
        for modelo, pred in prueba_total.items():
            agrupadas.append({"enfoque": enfoque.clave, "modelo": modelo, **metricas_conjunto(y, pred)})
        print(f"  {enfoque.nombre_corto}: listo [{time.time() - inicio:.0f} s]", flush=True)

    por_fold = pd.DataFrame(filas)
    agrupada = pd.DataFrame(agrupadas)
    metricas_cols = [c for c in por_fold.columns if c not in ("enfoque", "modelo", "fold", "conjunto", "hiperparametros",
                                                              "n", "n_generos")]
    resumen = (por_fold.groupby(["enfoque", "modelo", "conjunto"], sort=False)[metricas_cols]
               .agg(["mean", "std"]))
    resumen.columns = [f"{m}_{e}" for m, e in resumen.columns]
    resumen = resumen.reset_index()
    for tabla, nombre in ((por_fold, "metricas_por_conjunto_por_fold"), (agrupada, "metricas_prueba_agrupada"),
                          (resumen, "resumen_por_conjunto")):
        tabla.to_csv(carpeta / f"{PREFIJO}{nombre}.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(carpeta / f"{PREFIJO}metricas_por_conjunto.xlsx") as libro:
        resumen.to_excel(libro, sheet_name="Resumen (media y DE)", index=False)
        agrupada.to_excel(libro, sheet_name="Prueba (todas juntas)", index=False)
        por_fold.to_excel(libro, sheet_name="Por fold", index=False)

    vista = resumen.pivot_table(index=["enfoque", "modelo"], columns="conjunto", values="accuracy_mean", sort=False)
    print("\nAcierto medio por conjunto (%):")
    print((vista[list(CONJUNTOS)] * 100).round(1).to_string())
    graficos.figura_conjuntos(resumen, carpeta / f"{PREFIJO}acierto_por_conjunto")
    print(f"\nListo. Resultados en: {carpeta}", flush=True)
    return {"por_fold": por_fold, "agrupada": agrupada, "resumen": resumen}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--salida", default=None, help="Carpeta de salida (por defecto config.CARPETA_SALIDA).")
    parser.add_argument("--verbose", action="store_true", help="Muestra el resumen de la carga de datos.")
    argumentos = parser.parse_args(argv)
    ejecutar(argumentos.salida, argumentos.verbose)


if __name__ == "__main__":
    main()
