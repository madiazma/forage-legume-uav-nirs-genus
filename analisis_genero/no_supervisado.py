"""Pipeline 40 — clústeres no supervisados y su correspondencia con el género.

Para cada enfoque (UAS solo emparejado, NIRS solo, combinado):

1. Selección de k (silueta y WCSS de k = 2..10) y partición k-means / Ward con el k* elegido
   (artículo, secciones 2.6 y 2.7).
2. Validez externa contra género en el k* óptimo (sección 2.8): silueta contra género, ARI, NMI,
   homogeneidad / completitud / V-measure y enriquecimiento de Fisher con FDR (Tabla 3.5).
3. Nivel género: agrupar con k = nº de géneros con >= 5 accesiones (y con k = nº total de géneros) y nombrar
   cada clúster con el género con el que más coincide (asignación 1 a 1). El género se usa SOLO después de
   agrupar. El acierto se compara con el azar mediante una prueba de permutación, porque la asignación 1 a 1
   siempre da un acierto positivo aunque los clústeres no tengan relación con el género.

Salidas en ``config.CARPETA_SALIDA`` (prefijo ``40_``): ver ``README.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import config, datos, graficos, metricas

PREFIJO = "40_"
ALGORITMOS = ("kmeans", "ward")


def _guardar(tabla: pd.DataFrame, carpeta: Path, nombre: str) -> None:
    tabla.to_csv(carpeta / f"{PREFIJO}{nombre}.csv", index=False, encoding="utf-8-sig")


def _particion_optima(enfoques: dict[str, datos.DatosEnfoque]):
    """k*, métricas internas/externas y enriquecimiento de cada enfoque en su k óptimo."""
    tablas_k, k_elegido, filas_metricas, filas_enriquecimiento, etiquetas_por_enfoque = {}, {}, [], [], {}
    for enfoque in config.ENFOQUES:
        d = enfoques[enfoque.clave]
        tabla_k = metricas.seleccionar_k(d.X_pca)
        k = metricas.k_optimo(tabla_k, config.K_MAX_ANALISIS)
        k_articulo = metricas.k_optimo(tabla_k, config.K_MAX_EXPLORADO)
        etiquetas_kmeans, etiquetas_ward = metricas.particionar(d.X_pca, k)

        tablas_k[enfoque.clave] = tabla_k.assign(enfoque=enfoque.clave, seleccionado=tabla_k["k"] == k)
        k_elegido[enfoque.clave] = k
        etiquetas_por_enfoque[enfoque.clave] = etiquetas_kmeans
        if k_articulo != k:
            print(f"  AVISO [{enfoque.nombre_corto}]: con k = 2..{config.K_MAX_EXPLORADO} (rango que declara el "
                  f"artículo) k* sería {k_articulo}, no {k} (rango 2..{config.K_MAX_ANALISIS}).")

        filas_metricas.append({
            "enfoque": enfoque.clave, "n_accesiones": len(d.accesiones),
            "n_variables_entrada": d.n_variables_entrada, "n_componentes_pca": d.X_pca.shape[1],
            "varianza_explicada_pca": d.varianza_explicada_pca, "k_optimo": k,
            "k_optimo_rango_articulo_2_10": k_articulo,
            **metricas.metricas_internas(d.X_pca, etiquetas_kmeans, etiquetas_ward),
            **metricas.metricas_vs_genero(d.X_pca, etiquetas_kmeans, d.genero),
        })

        fisher = metricas.enriquecimiento_fisher(etiquetas_kmeans, d.genero)
        fisher["cluster"] += 1                     # numeración 1..k, como en la Tabla 3.5 del artículo
        filas_enriquecimiento.append(fisher.assign(enfoque=enfoque.clave, k=k))
    return (pd.concat(tablas_k.values(), ignore_index=True), k_elegido, pd.DataFrame(filas_metricas),
            pd.concat(filas_enriquecimiento, ignore_index=True), etiquetas_por_enfoque)


def _nivel_genero(enfoques: dict[str, datos.DatosEnfoque], verbose: bool):
    """Asignación clúster -> género con k = nº de géneros (>= 5 accesiones y todos)."""
    filas_metricas, filas_recall, filas_conf, filas_asignacion = [], [], [], []
    predicciones_mapa: dict[str, pd.Series] = {}
    k_mapa: dict[str, int] = {}
    for enfoque in config.ENFOQUES:
        d = enfoques[enfoque.clave]
        conteo = pd.Series(d.genero).value_counts()
        niveles = {"min5": int((conteo >= config.MIN_ACCESIONES_GENERO).sum()), "todos": int(len(conteo))}
        for nivel, k in niveles.items():
            for algoritmo in ALGORITMOS:
                kmeans, ward = metricas.particionar(d.X_pca, k)
                etiquetas = kmeans if algoritmo == "kmeans" else ward
                asignacion, predicho, tabla = metricas.asignar_genero_a_clusters(etiquetas, d.genero)
                permutacion = metricas.prueba_permutacion_asignacion(etiquetas, d.genero)
                concordancia = metricas.metricas_vs_genero(d.X_pca, etiquetas, d.genero)
                resumen = metricas.resumen_clasificacion(d.genero, predicho)
                filas_metricas.append({
                    "enfoque": enfoque.clave, "algoritmo": algoritmo, "nivel_k": nivel, "k": k,
                    "n_generos_nombrados": len(asignacion),
                    **resumen, **{c: permutacion[c] for c in ("acierto_nulo_media", "acierto_nulo_p95", "p_permutacion")},
                    "ari_vs_genero": concordancia["ari_vs_genero"], "nmi_vs_genero": concordancia["nmi_vs_genero"],
                })
                clave = {"enfoque": enfoque.clave, "algoritmo": algoritmo, "nivel_k": nivel, "k": k}
                filas_recall.append(metricas.recall_por_genero(d.genero, predicho).assign(**clave))
                filas_conf.append(metricas.confusiones(d.genero, predicho).assign(**clave))
                filas_asignacion.append(pd.DataFrame(
                    [{**clave, "cluster": int(c) + 1, "genero_asignado": g, "n_cluster": int(tabla.loc[c].sum()),
                      "n_genero_en_cluster": int(tabla.loc[c, g]), "N_total_genero": int(tabla[g].sum())}
                     for c, g in asignacion.items()]))
                if verbose:
                    print(f"  {enfoque.nombre_corto:9s} {algoritmo:6s} k={k:2d} ({nivel:5s}): acierto "
                          f"{resumen['accuracy'] * 100:5.1f} %  |  azar p95 {permutacion['acierto_nulo_p95'] * 100:5.1f} %"
                          f"  |  p = {permutacion['p_permutacion']:.3f}")
                if algoritmo == "kmeans" and nivel == "min5":
                    predicciones_mapa[enfoque.clave] = pd.Series(predicho, index=d.accesiones, name="predicho")
                    k_mapa[enfoque.clave] = k
    return (pd.DataFrame(filas_metricas), pd.concat(filas_recall, ignore_index=True),
            pd.concat(filas_conf, ignore_index=True), pd.concat(filas_asignacion, ignore_index=True),
            predicciones_mapa, k_mapa)


def ejecutar(salida: str | Path | None = None, verbose: bool = False) -> dict[str, pd.DataFrame]:
    """Corre el pipeline completo y guarda tablas y figuras. Devuelve las tablas principales."""
    carpeta = datos.asegurar_carpeta_salida(salida)
    print("Cargando datos y construyendo los tres enfoques...", flush=True)
    enfoques = datos.cargar_datos_enfoques(verbose=verbose)
    coordenadas = datos.cargar_coordenadas()
    estilo = graficos.estilo_por_genero(coordenadas["genero"].dropna().unique())

    print("\n[1/3] Selección de k y validez externa en el k óptimo...", flush=True)
    tabla_k, k_elegido, tabla_optima, enriquecimiento, etiquetas = _particion_optima(enfoques)
    _guardar(tabla_k, carpeta, "seleccion_k")
    _guardar(tabla_optima, carpeta, "metricas_particion_optima")
    _guardar(enriquecimiento, carpeta, "enriquecimiento_taxonomico")
    significativos = enriquecimiento[enriquecimiento["significativo"]]
    _guardar(significativos, carpeta, "enriquecimiento_taxonomico_significativo")
    print(tabla_optima[["enfoque", "k_optimo", "silueta", "ari_vs_genero", "nmi_vs_genero", "silueta_vs_genero"]]
          .round(3).to_string(index=False))
    print(f"  Enriquecimiento de Fisher: {len(enriquecimiento)} comparaciones evaluadas, "
          f"{len(significativos)} significativas (FDR < {config.ALFA}).")

    print("\n[2/3] Nivel género (clúster -> género, con prueba de permutación)...", flush=True)
    metricas_genero, recall, conf, asignacion, predicciones, k_mapa = _nivel_genero(enfoques, verbose=True)
    _guardar(metricas_genero, carpeta, "metricas_asignacion_genero")
    _guardar(recall, carpeta, "recall_por_genero")
    _guardar(conf, carpeta, "confusiones")
    _guardar(asignacion, carpeta, "asignacion_genero_por_cluster")

    columnas = pd.DataFrame(index=coordenadas.index)
    columnas["genero_real"] = coordenadas["genero"]
    for enfoque in config.ENFOQUES:
        d = enfoques[enfoque.clave]
        columnas.loc[d.accesiones, f"cluster_k_optimo_{enfoque.clave}"] = etiquetas[enfoque.clave] + 1
        columnas.loc[d.accesiones, f"genero_asignado_{enfoque.clave}"] = predicciones[enfoque.clave].to_numpy()
    columnas.index.name = "accesion"
    _guardar(columnas.reset_index(), carpeta, "predicciones_por_accesion")

    print("\n[3/3] Figuras...", flush=True)
    graficos.figura_seleccion_k({e.clave: tabla_k[tabla_k["enfoque"] == e.clave] for e in config.ENFOQUES},
                                k_elegido, carpeta / f"{PREFIJO}seleccion_k")
    paneles = [(f"Género asignado a los clústeres no supervisados — {e.nombre} (k = {k_mapa[e.clave]})",
                predicciones[e.clave]) for e in config.ENFOQUES]
    graficos.figura_mapas_genero(coordenadas, paneles, estilo,
                                 "Lote O3 — género asignado a clústeres no supervisados (k-means, asignación 1 a 1)",
                                 carpeta / f"{PREFIJO}mapa_genero_asignado", etiqueta_acierto="Coincide")
    fila_recall = recall[(recall["algoritmo"] == "kmeans") & (recall["nivel_k"] == "min5")]
    ancho = fila_recall.pivot(index="genero", columns="enfoque", values="recall")
    tabla_recall = (fila_recall[fila_recall["enfoque"] == "uas"][["genero", "n_accesiones"]]
                    .merge(ancho.add_prefix("recall_").reset_index(), on="genero"))
    graficos.figura_recall(tabla_recall, config.ENFOQUES, "Género recuperado por los clústeres no supervisados (k = "
                           f"{k_mapa['uas']}, por género)", carpeta / f"{PREFIJO}recall_por_genero")
    print(f"\nListo. Resultados en: {carpeta}", flush=True)
    return {"metricas_particion_optima": tabla_optima, "metricas_asignacion_genero": metricas_genero,
            "enriquecimiento": enriquecimiento}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--salida", default=None, help="Carpeta de salida (por defecto config.CARPETA_SALIDA).")
    parser.add_argument("--verbose", action="store_true", help="Muestra el resumen de la carga de datos.")
    argumentos = parser.parse_args(argv)
    ejecutar(argumentos.salida, argumentos.verbose)


if __name__ == "__main__":
    main()
