"""Figuras del artículo, redibujadas a partir de las tablas ya guardadas (sin recalcular nada).

Sirve para cambiar idioma, tipografía o estilo de las figuras sin volver a correr los análisis largos
(bootstrap, permutaciones, validación cruzada anidada). Lee los CSV de los pipelines 40, 41, 43, 55, 57 y 58 y
escribe las mismas figuras con el idioma de ``config.IDIOMA_FIGURAS`` (inglés por defecto) y la tipografía de
``config.FUENTE_FIGURAS`` (Times New Roman).

Correspondencia con el manuscrito:

=========  ==================================  ===================================================
Artículo   Archivo (prefijo del pipeline)      Contenido
=========  ==================================  ===================================================
Fig. 2     40_seleccion_k                      Silueta y WCSS para elegir k
Fig. 3     43_robustez                         Estabilidad bootstrap, silueta, persistencia
Fig. 4     43_cluster_vs_fecha                 Clúster x fecha de vuelo y V de Cramér
Fig. 5     55_matriz_confusion_plsda_nirs      Matriz de confusión PLS-DA con NIRS (orden filogenético)
Fig. 6     57_fuentes_variacion                Fuentes de variación
Fig. 7     58_sensibilidad                     Sensibilidad de la clasificación
Fig. S1    55_filogenia_vs_espectro            Distancia filogenética vs. espectral y errores
Fig. S2    57_gam_acierto                      GAM del acierto
Fig. S3    55_matriz_confusion_plsda / _rf     Matrices de confusión, tres enfoques
=========  ==================================  ===================================================

Uso:  python 62_figuras_articulo.py            (o ``figuras_articulo.ejecutar()`` desde el notebook)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, datos, filogenia, fuentes_variacion, graficos, sensibilidad

FIGURAS = {
    "Fig. 2": "40_seleccion_k", "Fig. 3": "43_robustez", "Fig. 4": "43_cluster_vs_fecha",
    "Fig. 5": "55_matriz_confusion_plsda_nirs", "Fig. 6": "57_fuentes_variacion", "Fig. 7": "58_sensibilidad",
    "Fig. S1": "55_filogenia_vs_espectro", "Fig. S2": "57_gam_acierto",
    "Fig. S3": "55_matriz_confusion_plsda, 55_matriz_confusion_rf",
}


def _leer(carpeta: Path, nombre: str) -> pd.DataFrame:
    ruta = carpeta / f"{nombre}.csv"
    if not ruta.exists():
        raise FileNotFoundError(f"Falta {ruta.name}: corre antes el pipeline {nombre[:2]}.")
    return pd.read_csv(ruta, encoding="utf-8-sig")


def seleccion_k(carpeta: Path) -> None:
    tabla = _leer(carpeta, "40_seleccion_k")
    elegido = tabla[tabla["seleccionado"]].set_index("enfoque")["k"].astype(int).to_dict()
    graficos.figura_seleccion_k({e.clave: tabla[tabla["enfoque"] == e.clave] for e in config.ENFOQUES}, elegido,
                                carpeta / "40_seleccion_k")


def robustez(carpeta: Path) -> None:
    aris = _leer(carpeta, "43_estabilidad_bootstrap_ari")
    siluetas = _leer(carpeta, "43_silueta_y_atipicos_por_accesion")
    persistencia = _leer(carpeta, "43_persistencia_generos_enriquecidos")
    graficos.figura_robustez({e.clave: aris.loc[aris["enfoque"] == e.clave, "ari"].to_numpy() for e in config.ENFOQUES},
                             {e.clave: siluetas.loc[siluetas["enfoque"] == e.clave, "silueta_individual"].to_numpy()
                              for e in config.ENFOQUES},
                             persistencia, carpeta / "43_robustez")
    contingencia = _leer(carpeta, "43_contingencia_cluster_fecha")
    v = _leer(carpeta, "43_resumen_robustez").set_index("enfoque")["cramers_v"]
    tablas = {}
    for e in config.ENFOQUES:
        sub = contingencia[contingencia["enfoque"] == e.clave]
        tabla = sub.pivot(index="cluster", columns="fecha_vuelo", values="n_accesiones").fillna(0).astype(int)
        tablas[e.clave] = (tabla.sort_index().sort_index(axis=1), float(v[e.clave]))
    graficos.figura_cluster_fecha(tablas, carpeta / "43_cluster_vs_fecha")


def matrices_confusion(carpeta: Path) -> None:
    """Fig. 5 (solo NIRS con PLS-DA) y Fig. S3 (tres enfoques, PLS-DA y RF), con el orden filogenético del pipeline 55."""
    distancias = _leer(carpeta, "55_distancia_filogenetica_generos").set_index("genero")
    D_filo = distancias[list(distancias.index)]
    orden = filogenia.orden_filogenetico(D_filo)
    for metodo in ("plsda", "rf"):
        paneles, n_por_genero = {}, pd.Series(dtype=int)
        for m, enfoque, real, predicho in filogenia._leer_predicciones(carpeta):
            if m != metodo:
                continue
            presentes = predicho.notna()
            r, p = real[presentes].to_numpy(), predicho[presentes].to_numpy()
            paneles[enfoque] = (filogenia.matriz_confusion_porcentaje(r, p, orden), float(np.mean(r == p)))
            n_por_genero = pd.Series(r).value_counts()
        if not paneles:
            continue
        tribu = filogenia.CLASIFICACION["tribu"]
        graficos.figura_matrices_confusion(paneles, tribu, n_por_genero, metodo, carpeta / f"55_matriz_confusion_{metodo}")
        if metodo == "plsda" and "nirs" in paneles:
            graficos.figura_matrices_confusion({"nirs": paneles["nirs"]}, tribu, n_por_genero, metodo,
                                               carpeta / "55_matriz_confusion_plsda_nirs")


def filogenia_vs_espectro(carpeta: Path) -> None:
    graficos.figura_filogenia_vs_espectro(_leer(carpeta, "55_pares_generos"), _leer(carpeta, "55_mantel"),
                                          _leer(carpeta, "55_errores_distancia_filogenetica"),
                                          f"min{config.MIN_ACCESIONES_DISTANCIA}", carpeta / "55_filogenia_vs_espectro")


def fuentes(carpeta: Path) -> None:
    fv = fuentes_variacion
    graficos.figura_fuentes_variacion(
        _leer(carpeta, "57_particion_varianza_accesion"), _leer(carpeta, "57_multinomial_modelos"),
        fv.leer_conteos_parcela(_leer(carpeta, "57_particion_varianza_parcela_uas")),
        _leer(carpeta, "57_multinomial_contribucion_unica"),
        graficos.segun_idioma(fv.NOMBRE_BLOQUE, fv.NOMBRE_BLOQUE_EN), carpeta / "57_fuentes_variacion")
    graficos.figura_gam_acierto(
        _leer(carpeta, "57_gam_acierto_terminos"), _leer(carpeta, "57_gam_acierto_curvas"),
        _leer(carpeta, "57_gam_acierto_efectos_marginales"),
        graficos.segun_idioma(fv.NOMBRE_TERMINO, fv.NOMBRE_TERMINO_EN), carpeta / "57_gam_acierto")


def sensibilidad_fig(carpeta: Path) -> None:
    graficos.figura_sensibilidad(_leer(carpeta, "58_escenarios_sensibilidad"),
                                 graficos.segun_idioma(sensibilidad.ESCENARIOS, sensibilidad.ESCENARIOS_EN),
                                 carpeta / "58_sensibilidad")


def ejecutar(salida: str | Path | None = None, idioma: str | None = None) -> dict[str, str]:
    """Redibuja todas las figuras del artículo. ``idioma`` ("en"/"es") sobrescribe ``config.IDIOMA_FIGURAS``."""
    carpeta = datos.asegurar_carpeta_salida(salida)
    anterior = config.IDIOMA_FIGURAS
    if idioma:
        config.IDIOMA_FIGURAS = idioma
    try:
        pasos = (("Fig. 2", seleccion_k), ("Fig. 3-4", robustez), ("Fig. 5 y S3", matrices_confusion),
                 ("Fig. S1", filogenia_vs_espectro), ("Fig. 6 y S2", fuentes), ("Fig. 7", sensibilidad_fig))
        for nombre, funcion in pasos:
            funcion(carpeta)
            print(f"  {nombre}: listo", flush=True)
    finally:
        config.IDIOMA_FIGURAS = anterior
    print(f"\nFiguras ({idioma or anterior}, {config.FUENTE_FIGURAS}) en: {carpeta}")
    for figura, archivo in FIGURAS.items():
        print(f"  {figura:8s} {archivo}")
    return FIGURAS


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--salida", default=None, help="Carpeta de resultados (por defecto config.CARPETA_SALIDA).")
    parser.add_argument("--idioma", choices=("en", "es"), default=None, help="Idioma de las figuras.")
    argumentos = parser.parse_args(argv)
    ejecutar(argumentos.salida, argumentos.idioma)


if __name__ == "__main__":
    main()
