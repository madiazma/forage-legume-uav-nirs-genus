"""Pipeline 44 — criterio de partición del Random Forest: Gini frente a entropía.

Un Random Forest divide cada nodo con un criterio de impureza: la **impureza de Gini** (por defecto) o la
**entropía** (ganancia de información). El resultado puede depender de esa elección, así que se comprueba en los
tres lugares donde el artículo usa Random Forest:

1. **Importancia de variables que discriminan los clústeres** (sección 2.7): ¿el ranking de variables cambia con el
   criterio? Se compara con la correlación de Spearman de todas las importancias y la coincidencia del top-N.
2. **Poder predictivo del clúster** (validación cruzada estratificada): acierto con cada criterio.
3. **Clasificación del género** (sección 2.9): acierto y acierto balanceado con cada criterio y los mismos folds.

Salidas en ``config.CARPETA_SALIDA`` (prefijo ``44_``): ver ``README.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from . import config, datos, graficos, metricas, modelos

PREFIJO = "44_"
CRITERIOS = ("gini", "entropy")
NOMBRE_CRITERIO = {"gini": "Gini", "entropy": "Entropía"}


def _bosque(criterio: str, semilla: int, n_arboles: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=n_arboles, class_weight="balanced", criterion=criterio,
                                  random_state=semilla, n_jobs=-1)


def importancias(X: np.ndarray, etiquetas: np.ndarray, nombres: list[str], criterio: str,
                 semilla: int = config.SEMILLA, n_arboles: int = config.RF_N_ARBOLES) -> pd.Series:
    """Importancia de cada variable (disminución media de impureza) de un Random Forest ajustado con todos los datos."""
    bosque = _bosque(criterio, semilla, n_arboles).fit(X, etiquetas)
    return pd.Series(bosque.feature_importances_, index=nombres, name=criterio)


def acierto_cv(X: np.ndarray, etiquetas: np.ndarray, criterio: str, semilla: int = config.SEMILLA,
               n_arboles: int = config.RF_N_ARBOLES) -> tuple[float, float]:
    """Acierto medio y desviación entre los pliegues de una validación cruzada estratificada de 5 pliegues."""
    pliegues = StratifiedKFold(n_splits=config.N_FOLDS_EXTERNOS, shuffle=True, random_state=semilla)
    puntajes = cross_val_score(_bosque(criterio, semilla, n_arboles), X, etiquetas, cv=pliegues, scoring="accuracy")
    return float(puntajes.mean()), float(puntajes.std())


def comparar_rankings(imp_gini: pd.Series, imp_entropia: pd.Series, top_n: int = config.TOP_N_VARIABLES) -> dict:
    """Coincidencia entre los dos rankings de importancia: Spearman de todas las variables, y cuántas
    variables comparten los ``top_n`` de cada criterio (más el índice de Jaccard)."""
    rho, p = spearmanr(imp_gini, imp_entropia.reindex(imp_gini.index))
    top_g, top_e = set(imp_gini.nlargest(top_n).index), set(imp_entropia.nlargest(top_n).index)
    return {"n_variables": int(len(imp_gini)), "spearman": float(rho), "p_spearman": float(p), "top_n": top_n,
            "n_comunes_top": len(top_g & top_e), "jaccard_top": len(top_g & top_e) / len(top_g | top_e)}


def _guardar(tabla: pd.DataFrame, carpeta: Path, nombre: str) -> None:
    tabla.to_csv(carpeta / f"{PREFIJO}{nombre}.csv", index=False, encoding="utf-8-sig")


def ejecutar(salida: str | Path | None = None, verbose: bool = False) -> dict[str, pd.DataFrame]:
    carpeta = datos.asegurar_carpeta_salida(salida)
    print("Cargando datos y construyendo los tres enfoques...", flush=True)
    enfoques = datos.cargar_datos_enfoques(verbose=verbose)

    filas_cluster, filas_genero, filas_rankings, filas_top, importancias_por_enfoque = [], [], [], [], {}
    for enfoque in config.ENFOQUES:
        d = enfoques[enfoque.clave]
        X, nombres = np.hstack(d.bloques), d.nombres_variables
        k = metricas.k_optimo(metricas.seleccionar_k(d.X_pca), config.K_MAX_ANALISIS)
        etiquetas = metricas.particionar(d.X_pca, k)[0]
        print(f"\n[{enfoque.nombre_corto}] k* = {k}, {X.shape[1]} variables", flush=True)

        imp = {c: importancias(X, etiquetas, nombres, c) for c in CRITERIOS}
        tabla_imp = pd.DataFrame(imp)
        importancias_por_enfoque[enfoque.clave] = tabla_imp
        rankings = comparar_rankings(imp["gini"], imp["entropy"])
        filas_rankings.append({"enfoque": enfoque.clave, "k": k, **rankings})
        for criterio in CRITERIOS:
            top = imp[criterio].nlargest(config.TOP_N_VARIABLES)
            filas_top.append(pd.DataFrame({"enfoque": enfoque.clave, "criterio": criterio,
                                           "rango": np.arange(1, len(top) + 1), "variable": top.index,
                                           "importancia": top.to_numpy()}))
            media, sd = acierto_cv(X, etiquetas, criterio)
            filas_cluster.append({"enfoque": enfoque.clave, "k": k, "criterio": criterio,
                                  "accuracy_cv_cluster": media, "sd_entre_folds": sd})
            resultado = modelos.validacion_cruzada_rf(d.bloques, d.genero, criterio=criterio)
            filas_genero.append({"enfoque": enfoque.clave, "criterio": criterio,
                                 **metricas.resumen_clasificacion(d.genero, resultado.predicho)})
        print(f"  Spearman de las importancias: {rankings['spearman']:.3f} | variables comunes en el top "
              f"{rankings['top_n']}: {rankings['n_comunes_top']}", flush=True)

    tabla_rankings = pd.DataFrame(filas_rankings)
    tabla_cluster = pd.DataFrame(filas_cluster)
    tabla_genero = pd.DataFrame(filas_genero)
    largas = [t.rename_axis("variable").reset_index().assign(enfoque=clave)
              .assign(rango_gini=lambda x: x["gini"].rank(ascending=False, method="min").astype(int),
                      rango_entropia=lambda x: x["entropy"].rank(ascending=False, method="min").astype(int))
              for clave, t in importancias_por_enfoque.items()]
    _guardar(pd.concat(largas, ignore_index=True).rename(columns={"gini": "importancia_gini",
                                                                   "entropy": "importancia_entropia"}),
             carpeta, "importancias_por_variable")
    _guardar(tabla_rankings, carpeta, "comparacion_rankings")
    _guardar(pd.concat(filas_top, ignore_index=True), carpeta, "top_variables")
    _guardar(tabla_cluster, carpeta, "acierto_cluster_por_criterio")
    _guardar(tabla_genero, carpeta, "acierto_genero_por_criterio")

    print("\nAcierto según el criterio de partición:", flush=True)
    print(tabla_cluster.pivot(index="enfoque", columns="criterio", values="accuracy_cv_cluster").round(3).to_string())
    print(tabla_genero.pivot(index="enfoque", columns="criterio", values="accuracy").round(3).to_string())

    graficos.figura_gini_vs_entropia(importancias_por_enfoque, tabla_rankings, carpeta / f"{PREFIJO}gini_vs_entropia")
    print(f"\nListo. Resultados en: {carpeta}", flush=True)
    return {"rankings": tabla_rankings, "cluster": tabla_cluster, "genero": tabla_genero}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--salida", default=None, help="Carpeta de salida (por defecto config.CARPETA_SALIDA).")
    parser.add_argument("--verbose", action="store_true", help="Muestra el resumen de la carga de datos.")
    argumentos = parser.parse_args(argv)
    ejecutar(argumentos.salida, argumentos.verbose)


if __name__ == "__main__":
    main()
