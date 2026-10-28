"""Pipeline 60 — sensibilidad de los resultados NIRS al preprocesamiento espectral.

Los análisis principales usan la reflectancia NIRS sin preprocesar (así los tres enfoques parten de datos comparables).
Aquí se repiten con los preprocesamientos quimiométricos estándar (Rinnan, van den Berg & Engelsen 2009):

* **SNV** (Standard Normal Variate; Barnes, Dhanoa & Lister 1989): resta a cada espectro su media y lo divide por su
  desviación estándar; corrige la dispersión multiplicativa de la luz.
* **Primera derivada de Savitzky-Golay** (Savitzky & Golay 1964; ventana ``config.VENTANA_SAVGOL`` nm, polinomio de grado
  ``config.ORDEN_SAVGOL``): elimina desplazamientos de línea base y realza bandas solapadas.
* **SNV seguida de la primera derivada.**

Las tres transformaciones son POR ESPECTRO (no usan información de otras accesiones), así que se aplican una sola vez antes
de la validación cruzada sin fuga de información. Para cada versión se repiten:

* **Clasificación supervisada del género:** PLS-DA (CV anidada) y logística multinomial (PCA + L2, CV anidada), con los
  mismos folds externos de los pipelines 41 y 56.
* **Agrupamiento no supervisado:** estandarizar → PCA 95 % → k-means (k = 2..``config.K_MAX_ANALISIS``, silueta) y su
  correspondencia con el género.

Salidas en ``config.CARPETA_SALIDA`` (prefijo ``60_``): ver ``README.md``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
from sklearn.preprocessing import StandardScaler

from . import config, datos, graficos, logistica, metricas, modelos

PREFIJO = "60_"


def snv(X: np.ndarray) -> np.ndarray:
    """Standard Normal Variate por espectro (fila), con desviación estándar muestral."""
    X = np.asarray(X, dtype=float)
    desv = X.std(axis=1, ddof=1, keepdims=True)
    desv[desv == 0] = 1.0
    return (X - X.mean(axis=1, keepdims=True)) / desv


def derivada_sg(X: np.ndarray, ventana: int = config.VENTANA_SAVGOL, orden: int = config.ORDEN_SAVGOL) -> np.ndarray:
    """Primera derivada de Savitzky-Golay por espectro (las bandas deben estar en orden de longitud de onda)."""
    return savgol_filter(np.asarray(X, dtype=float), window_length=ventana, polyorder=orden, deriv=1, axis=1)


VERSIONES = {
    "crudo": ("Reflectancia sin preprocesar", lambda X: X),
    "snv": ("SNV", snv),
    "savgol_d1": ("1.ª derivada SG", derivada_sg),
    "snv_savgol_d1": ("SNV + 1.ª derivada SG", lambda X: derivada_sg(snv(X))),
}


def ejecutar(salida: str | Path | None = None, verbose: bool = False) -> pd.DataFrame:
    carpeta = datos.asegurar_carpeta_salida(salida)
    print("Cargando el enfoque NIRS...", flush=True)
    d = datos.cargar_datos_enfoques(verbose=verbose)["nirs"]
    orden = np.argsort([int(b) for b in d.nombres_bloques[0]])          # bandas en orden de longitud de onda
    X_crudo = d.bloques[0][:, orden]
    y = np.asarray(d.genero, dtype=object)
    print("\nPreprocesamiento → agrupamiento y clasificación (CV anidada)...", flush=True)
    filas = []
    for clave, (nombre, funcion) in VERSIONES.items():
        inicio = time.time()
        X = funcion(X_crudo)
        Z = PCA(n_components=config.VARIANZA_PCA["nirs"], random_state=config.SEMILLA).fit_transform(
            StandardScaler().fit_transform(X))
        k = metricas.k_optimo(metricas.seleccionar_k(Z, k_max=config.K_MAX_ANALISIS), config.K_MAX_ANALISIS)
        km, ward = metricas.particionar(Z, k)
        fila = {"preprocesamiento": clave, "nombre": nombre, "n_pcs": Z.shape[1], "k_optimo": k,
                **metricas.metricas_internas(Z, km, ward), **metricas.metricas_vs_genero(Z, km, y)}
        for modelo, validacion in (("plsda", modelos.validacion_cruzada_plsda),
                                   ("logistica", logistica.validacion_cruzada_logistica)):
            predicho = validacion([X], y).predicho.astype(str)
            fila.update({f"{modelo}_accuracy": float(np.mean(predicho == y.astype(str))),
                         f"{modelo}_balanced_accuracy": float(balanced_accuracy_score(y.astype(str), predicho)),
                         f"{modelo}_kappa": float(cohen_kappa_score(y.astype(str), predicho))})
        filas.append(fila)
        print(f"  {nombre:24s} PCs={fila['n_pcs']:3d} k*={k} silueta={fila['silueta']:.3f} "
              f"NMI(género)={fila['nmi_vs_genero']:.3f} | PLS-DA {fila['plsda_accuracy']:.1%} "
              f"(bal. {fila['plsda_balanced_accuracy']:.1%}) | logística {fila['logistica_accuracy']:.1%} "
              f"(bal. {fila['logistica_balanced_accuracy']:.1%})  [{time.time() - inicio:.0f} s]", flush=True)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(carpeta / f"{PREFIJO}preprocesamiento_nirs.csv", index=False, encoding="utf-8-sig")
    graficos.figura_preprocesamiento(tabla, carpeta / f"{PREFIJO}preprocesamiento_nirs")
    print(f"\nListo. Resultados en: {carpeta}", flush=True)
    return tabla


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--salida", default=None, help="Carpeta de salida (por defecto config.CARPETA_SALIDA).")
    parser.add_argument("--verbose", action="store_true", help="Muestra el resumen de la carga de datos.")
    argumentos = parser.parse_args(argv)
    ejecutar(argumentos.salida, argumentos.verbose)


if __name__ == "__main__":
    main()
