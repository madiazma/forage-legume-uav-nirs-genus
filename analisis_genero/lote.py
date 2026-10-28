"""Pipeline 59 — corrección del efecto de lote (fecha de adquisición) antes del agrupamiento.

Los clústeres UAV coinciden casi por completo con la fecha de vuelo (V de Cramér = 0.927, pipeline 43). Para saber si la
estructura no supervisada refleja a la planta o al momento de adquisición, se corrige la fecha ANTES de agrupar y se rehace
el análisis completo de cada enfoque:

* **Corrección:** cada variable se estandariza dentro de su lote (media 0, desviación 1 por lote). Es el ajuste de ubicación
  y escala en que se basa ComBat (Johnson, Li & Rabinovic 2007), sin la contracción empírica bayesiana (con lotes de 16 a
  130 accesiones esa contracción cambia poco). Lote: fecha de vuelo emparejada en UAV; fecha de muestreo en NIRS (las
  muestras compuestas se leyeron frescas el día de colecta); en el combinado, cada bloque con su lote y luego el mismo
  balanceo por bloques (PCA por fuente → estandarizar → PCA 90 %).
* **Se repite**, sin corregir y corregido: k = 2..``config.K_MAX_ANALISIS`` con silueta, k-means/Ward, índices internos,
  correspondencia con el género (ARI, NMI, silueta con el género, enriquecimiento de Fisher-FDR, asignación 1 a 1 con
  k = nº de géneros con >= 5 accesiones y prueba de permutación) y asociación con la fecha de vuelo (V de Cramér corregida
  por sesgo, ARI).

**Interpretación.** La fecha está confundida con el genotipo (cada accesión se muestreó al 50 % de floración, que es un
rasgo del genotipo). Corregir por fecha también quita la parte de la señal biológica que va con la fecha: el resultado
corregido es una cota conservadora, no "la señal sin lote".

Salidas en ``config.CARPETA_SALIDA`` (prefijo ``59_``): ver ``README.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from . import config, datos, graficos, metricas, robustez

PREFIJO = "59_"


def corregir_por_lote(X: np.ndarray, lote: np.ndarray) -> np.ndarray:
    """Estandariza cada variable dentro de cada lote (media 0, desviación 1 por lote)."""
    X = np.asarray(X, dtype=float).copy()
    lote = np.asarray(lote)
    for valor in pd.unique(lote):
        filas = lote == valor
        media, desv = X[filas].mean(axis=0), X[filas].std(axis=0)
        desv[desv == 0] = 1.0
        X[filas] = (X[filas] - media) / desv
    return X


def _pca(X: np.ndarray, varianza: float) -> np.ndarray:
    return PCA(n_components=varianza, random_state=config.SEMILLA).fit_transform(X)


def espacios(enfoques: dict, vuelo: pd.Series, muestreo: pd.Series) -> dict[tuple[str, str], tuple[np.ndarray, pd.Index]]:
    """Espacio PCA de cada enfoque, ``"sin_corregir"`` (el del artículo) y ``"corregido"`` por lote."""
    uas, nirs, comb = enfoques["uas"], enfoques["nirs"], enfoques["combinado"]
    salida = {(e, "sin_corregir"): (enfoques[e].X_pca, enfoques[e].accesiones) for e in ("uas", "nirs", "combinado")}
    salida[("uas", "corregido")] = (
        _pca(corregir_por_lote(uas.bloques[0], vuelo.reindex(uas.accesiones).to_numpy()), config.VARIANZA_PCA["uas"]),
        uas.accesiones)
    nirs_est = StandardScaler().fit_transform(nirs.bloques[0])
    salida[("nirs", "corregido")] = (
        _pca(corregir_por_lote(nirs_est, muestreo.reindex(nirs.accesiones).to_numpy()), config.VARIANZA_PCA["nirs"]),
        nirs.accesiones)
    acc = comb.accesiones
    b_uas = corregir_por_lote(comb.bloques[0], vuelo.reindex(acc).to_numpy())
    b_nirs = corregir_por_lote(StandardScaler().fit_transform(comb.bloques[1]), muestreo.reindex(acc).to_numpy())
    bloques = np.hstack([StandardScaler().fit_transform(_pca(b_uas, config.VARIANZA_PCA["uas"])),
                         StandardScaler().fit_transform(_pca(b_nirs, config.VARIANZA_PCA["nirs"]))])
    salida[("combinado", "corregido")] = (_pca(bloques, config.VARIANZA_PCA["combinado"]), acc)
    return salida


def evaluar(X: np.ndarray, genero: np.ndarray, fechas: np.ndarray) -> dict:
    """Agrupamiento completo en ``X`` y su relación con el género y con la fecha."""
    tabla_k = metricas.seleccionar_k(X, k_max=config.K_MAX_ANALISIS)
    k = metricas.k_optimo(tabla_k, config.K_MAX_ANALISIS)
    km, ward = metricas.particionar(X, k)
    fila = {"k_optimo": k, "n_pcs": X.shape[1], **metricas.metricas_internas(X, km, ward),
            **metricas.metricas_vs_genero(X, km, genero)}
    fila["pares_enriquecidos_fdr"] = int(metricas.enriquecimiento_fisher(km, genero)["significativo"].sum())
    temporal, _ = robustez.confusion_temporal(km, fechas)
    fila.update({"cramers_v_fecha": temporal["cramers_v"], "ari_cluster_fecha": temporal["ari_cluster_fecha"]})
    k_genero = int((pd.Series(genero).value_counts() >= config.MIN_ACCESIONES_GENERO).sum())
    km_g, _ = metricas.particionar(X, k_genero)
    perm = metricas.prueba_permutacion_asignacion(km_g, genero)
    fila.update({"k_nivel_genero": k_genero, "acierto_1a1": perm["acierto_observado"],
                 "acierto_azar_p95": perm["acierto_nulo_p95"], "p_permutacion": perm["p_permutacion"]})
    return fila


def ejecutar(salida: str | Path | None = None, verbose: bool = False) -> pd.DataFrame:
    carpeta = datos.asegurar_carpeta_salida(salida)
    print("Cargando datos y construyendo los tres enfoques...", flush=True)
    enfoques = datos.cargar_datos_enfoques(verbose=verbose)
    vuelo = datos.cargar_fecha_vuelo()
    muestreo = datos.cargar_covariables()["fecha_muestreo"].dt.strftime("%Y-%m-%d")
    print("\nAgrupamiento sin corregir y corregido por lote (fecha)...", flush=True)
    filas = []
    for (enfoque, version), (X, acc) in espacios(enfoques, vuelo, muestreo).items():
        fila = {"enfoque": enfoque, "version": version,
                **evaluar(X, enfoques[enfoque].genero, vuelo.reindex(acc).to_numpy())}
        filas.append(fila)
        print(f"  {enfoque:10s} {version:13s} k*={fila['k_optimo']}  silueta={fila['silueta']:.3f}  "
              f"V(fecha)={fila['cramers_v_fecha']:.3f}  ARI(género)={fila['ari_vs_genero']:.3f}  "
              f"NMI(género)={fila['nmi_vs_genero']:.3f}  pares Fisher={fila['pares_enriquecidos_fdr']}  "
              f"1 a 1={fila['acierto_1a1']:.1%} (azar p95 {fila['acierto_azar_p95']:.1%}, p={fila['p_permutacion']:.3f})",
              flush=True)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(carpeta / f"{PREFIJO}correccion_lote_fecha.csv", index=False, encoding="utf-8-sig")
    graficos.figura_correccion_lote(tabla, carpeta / f"{PREFIJO}correccion_lote_fecha")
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
