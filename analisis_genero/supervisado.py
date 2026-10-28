"""Pipeline 41 — clasificación supervisada del género (PLS-DA y Random Forest) por enfoque.

A diferencia del pipeline 40, aquí el género SÍ se usa como etiqueta de entrenamiento. Para no inflar los
resultados, cada accesión se predice con un modelo que no la vio (validación cruzada estratificada de 5 folds;
en PLS-DA la elección del número de componentes y la estandarización son anidadas, solo con datos de
entrenamiento). El acierto se reporta por género, sin agrupar géneros, junto con dos líneas base sin información.

Entradas de cada enfoque: variables originales (UAS tras VIF; 2151 bandas NIRS; ambos bloques balanceados).

Salidas en ``config.CARPETA_SALIDA`` (prefijo ``41_``): ver ``README.md``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, datos, graficos, metricas, modelos

PREFIJO = "41_"
MODELOS = {"plsda": "PLS-DA (CV anidada)", "rf": "Random Forest (CV)"}


def _guardar(tabla: pd.DataFrame, carpeta: Path, nombre: str) -> None:
    tabla.to_csv(carpeta / f"{PREFIJO}{nombre}.csv", index=False, encoding="utf-8-sig")


def _validar(modelo: str, d: datos.DatosEnfoque) -> modelos.ResultadoCV:
    if modelo == "plsda":
        return modelos.validacion_cruzada_plsda(d.bloques, d.genero)
    if modelo == "rf":
        return modelos.validacion_cruzada_rf(d.bloques, d.genero)
    raise ValueError(f"Modelo desconocido: {modelo!r}")


def ejecutar(salida: str | Path | None = None, verbose: bool = False,
             lista_modelos: tuple[str, ...] = tuple(MODELOS)) -> dict[str, pd.DataFrame]:
    """Corre la clasificación supervisada de los tres enfoques y guarda tablas y figuras."""
    carpeta = datos.asegurar_carpeta_salida(salida)
    print("Cargando datos y construyendo los tres enfoques...", flush=True)
    enfoques = datos.cargar_datos_enfoques(verbose=verbose)
    coordenadas = datos.cargar_coordenadas()
    estilo = graficos.estilo_por_genero(coordenadas["genero"].dropna().unique())

    filas_metricas, filas_recall, filas_conf = [], [], []
    predicciones = pd.DataFrame(index=coordenadas.index)
    predicciones["genero_real"] = coordenadas["genero"]
    predicho_por = {}          # (modelo, enfoque) -> Serie con el género predicho por accesión

    print("\nValidación cruzada por enfoque y modelo...", flush=True)
    for modelo in lista_modelos:
        for enfoque in config.ENFOQUES:
            d = enfoques[enfoque.clave]
            inicio = time.time()
            resultado = _validar(modelo, d)
            resumen = metricas.resumen_clasificacion(d.genero, resultado.predicho)
            clave = {"modelo": modelo, "enfoque": enfoque.clave}
            filas_metricas.append({
                **clave, "n_variables_entrada": d.n_variables_entrada, **resumen,
                "accuracy_sd_entre_folds": float(np.std(resultado.accuracy_por_fold)),
                "accuracy_por_fold": str([round(a, 3) for a in resultado.accuracy_por_fold]),
                "componentes_pls_por_fold": str(resultado.componentes_por_fold) if modelo == "plsda" else "",
            })
            filas_recall.append(metricas.recall_por_genero(d.genero, resultado.predicho).assign(**clave))
            filas_conf.append(metricas.confusiones(d.genero, resultado.predicho).assign(**clave))
            predicciones.loc[d.accesiones, f"{modelo}_{enfoque.clave}"] = resultado.predicho
            predicho_por[(modelo, enfoque.clave)] = pd.Series(resultado.predicho, index=d.accesiones)
            print(f"  {MODELOS[modelo]:20s} {enfoque.nombre_corto:10s}: {resumen['n_aciertos']:3d}/{resumen['n_accesiones']}"
                  f" = {resumen['accuracy'] * 100:5.1f} %  (balanceado {resumen['balanced_accuracy'] * 100:4.1f} %, "
                  f"línea base {resumen['linea_base_mayoritaria'] * 100:4.1f} %)  [{time.time() - inicio:4.0f} s]",
                  flush=True)

    tabla_metricas = pd.DataFrame(filas_metricas)
    tabla_recall = pd.concat(filas_recall, ignore_index=True)
    predicciones.index.name = "accesion"
    _guardar(tabla_metricas, carpeta, "metricas_clasificacion_supervisada")
    _guardar(tabla_recall, carpeta, "recall_por_genero")
    _guardar(pd.concat(filas_conf, ignore_index=True), carpeta, "confusiones")
    _guardar(predicciones.reset_index(), carpeta, "predicciones_por_accesion")

    print("\nFiguras...", flush=True)
    modelos_a_comparar = [m for m in ("rf", "plsda") if m in lista_modelos]   # RF a la izquierda, PLS-DA a la derecha
    if len(modelos_a_comparar) == 2:
        # un solo mapa con el género real compartido y ambos modelos lado a lado, para compararlos gráficamente
        columnas = [(MODELOS[m], {e.clave: predicho_por[(m, e.clave)] for e in config.ENFOQUES})
                    for m in modelos_a_comparar]
        graficos.figura_mapas_genero_modelos(
            coordenadas, columnas, estilo,
            "Lote O3 — clasificación supervisada del género: Random Forest vs. PLS-DA",
            carpeta / f"{PREFIJO}mapa_genero_predicho_modelos")
    for modelo in lista_modelos:
        if len(modelos_a_comparar) < 2:
            paneles = [(f"Género predicho ({MODELOS[modelo]}) — {e.nombre}", predicho_por[(modelo, e.clave)])
                       for e in config.ENFOQUES]
            graficos.figura_mapas_genero(
                coordenadas, paneles, estilo,
                f"Lote O3 — clasificación supervisada del género ({MODELOS[modelo]})",
                carpeta / f"{PREFIJO}mapa_genero_predicho_{modelo}")
        ancho =(tabla_recall[tabla_recall["modelo"] == modelo].pivot(index="genero", columns="enfoque", values="recall")
                 .add_prefix("recall_").reset_index())
        n_por_genero = (tabla_recall[(tabla_recall["modelo"] == modelo) & (tabla_recall["enfoque"] == "uas")]
                        [["genero", "n_accesiones"]])
        graficos.figura_recall(n_por_genero.merge(ancho, on="genero"), config.ENFOQUES,
                               f"Acierto por género según el enfoque ({MODELOS[modelo]})",
                               carpeta / f"{PREFIJO}recall_por_genero_{modelo}")
    print(f"\nListo. Resultados en: {carpeta}", flush=True)
    return {"metricas": tabla_metricas, "recall_por_genero": tabla_recall}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--salida", default=None, help="Carpeta de salida (por defecto config.CARPETA_SALIDA).")
    parser.add_argument("--modelos", nargs="+", choices=list(MODELOS), default=list(MODELOS),
                        help="Modelos a evaluar (por defecto: plsda rf).")
    parser.add_argument("--verbose", action="store_true", help="Muestra el resumen de la carga de datos.")
    argumentos = parser.parse_args(argv)
    ejecutar(argumentos.salida, argumentos.verbose, tuple(argumentos.modelos))


if __name__ == "__main__":
    main()
