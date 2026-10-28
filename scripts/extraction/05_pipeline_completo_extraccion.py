"""
Objetivo Específico 1 - Pipeline de extracción MEJORADO (v2)
=======================================================================
Versión revisada de 05_pipeline_completo_extraccion.py que resuelve tres
puntos de control de calidad detectados al auditar la extracción:

  MEJORA 1 - FILTRO DE SUELO (el más importante):
    En la versión original, los índices espectrales (NDVI, GNDVI, etc.)
    y sus texturas se promediaban sobre TODOS los píxeles del polígono de
    la parcela, incluyendo suelo desnudo entre plantas. Con una cobertura
    vegetal media de solo ~20% por parcela (mediana 14%), esto significa
    que el promedio estaba dominado por reflectancia de suelo, no de la
    planta. Aquí se aplica una máscara de vegetación (NDVI > UMBRAL_NDVI_SUELO)
    ANTES de promediar índices y calcular texturas -> la señal queda
    representada por la vegetación, no por el suelo.

  MEJORA 2 - BUFFER NEGATIVO (erosión hacia adentro):
    Los píxeles del borde del polígono suelen tener mezcla espectral
    (parte planta, parte suelo/vecino). Un buffer negativo opcional
    (BUFFER_NEGATIVO_M metros) recorta el borde y se queda con el
    "corazón" de cada parcela. Se puede desactivar poniéndolo en 0.

  MEJORA 3 - Silenciado de RuntimeWarning de nanmean sobre recortes vacíos
    (no afecta resultados, solo limpia la salida).

IMPORTANTE - decisiones a validar con tus directores:
  - UMBRAL_NDVI_SUELO = 0.25 es un valor típico para separar vegetación de
    suelo, pero el umbral óptimo depende de tu cultivo/suelo. Considera
    probar 0.2-0.3 y ver la sensibilidad.
  - Si una parcela queda con MUY pocos píxeles de vegetación tras el filtro
    (parcela casi sin planta), sus variables saldrán NaN o inestables ->
    se registra el conteo de píxeles válidos por parcela para diagnóstico.
  - Este cambio hace la señal más "de planta", pero también reduce el N de
    píxeles por parcela -> las texturas GLCM pueden ser más ruidosas en
    parcelas de baja cobertura. Es un compromiso a discutir.

Salida: variables_espectrales_texturales_por_parcela_v2.csv
    (misma estructura que la v1, + columna 'n_pixeles_vegetacion' por diagnóstico)
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd

from descubrir_ortomosaicos import descubrir_ortomosaicos
from calcular_indices_bandas import calcular_indices_espectrales
from variables_texturales import calcular_variables_texturales
from variables_geometricas import calcular_chm, calcular_variables_geometricas

# The raw UAV imagery (orthomosaics ~27 GB, DSM and DTM) is not stored in the repository. Point the environment
# variable UAV_IMAGERY_DIR to a folder with the subfolders Ortomosaicos/, DSM/ and DTM/ (see data/README.md).
_RAIZ_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
_IMAGENES = os.environ.get("UAV_IMAGERY_DIR", os.path.join(_RAIZ_REPO, "data", "imagery"))
RUTA_ORTOMOSAICOS = os.path.join(_IMAGENES, "Ortomosaicos")
RUTA_DSM = os.path.join(_IMAGENES, "DSM")
RUTA_DTM = os.path.join(_IMAGENES, "DTM")
RUTA_PARCELAS = os.path.join(_RAIZ_REPO, "data", "plots", "parcelas_O3_WGS84.shp")
COLUMNA_ID_PARCELA = "Plot_NO"

# --- parámetros de las mejoras (AJUSTAR / discutir con directores) ---
UMBRAL_NDVI_SUELO = 0.25     # píxeles con NDVI <= este valor se tratan como suelo y se excluyen
BUFFER_NEGATIVO_M = 0.0      # metros de erosión del borde de la parcela (0 = desactivado). Ej: 0.05
APLICAR_FILTRO_SUELO = True  # False -> replica exactamente el comportamiento original (v1)


def calcular_indices_para_ortomosaico(ruta_raster):
    with rasterio.open(ruta_raster) as src:
        array_5bandas = src.read()
        perfil = src.profile
    indices = calcular_indices_espectrales(array_5bandas)
    return indices, perfil


def recortar_indice_a_parcela(array_indice, perfil_original, geometria_parcela):
    """Recorte por bounding box (eficiencia) + máscara de polígono exacto.
    Idéntico a la v1: los píxeles fuera del polígono real quedan excluidos."""
    from rasterio.features import geometry_mask
    from rasterio.windows import from_bounds, transform as transform_de_ventana, Window

    transform = perfil_original["transform"]
    alto_total, ancho_total = perfil_original["height"], perfil_original["width"]

    minx, miny, maxx, maxy = geometria_parcela.bounds
    ventana = from_bounds(minx, miny, maxx, maxy, transform=transform).round_offsets().round_lengths()

    fila_inicio = max(int(ventana.row_off), 0)
    columna_inicio = max(int(ventana.col_off), 0)
    fila_fin = min(fila_inicio + int(ventana.height), alto_total)
    columna_fin = min(columna_inicio + int(ventana.width), ancho_total)

    if fila_fin <= fila_inicio or columna_fin <= columna_inicio:
        return np.empty((0, 0)), np.empty((0, 0), dtype=bool)

    recorte = array_indice[fila_inicio:fila_fin, columna_inicio:columna_fin]
    transform_recorte = transform_de_ventana(
        Window(columna_inicio, fila_inicio, columna_fin - columna_inicio, fila_fin - fila_inicio),
        transform,
    )
    mascara_poligono = geometry_mask(
        [geometria_parcela], transform=transform_recorte, invert=True, out_shape=recorte.shape
    )
    mascara_valida = mascara_poligono & np.isfinite(recorte)
    return recorte, mascara_valida


def procesar_pipeline_completo(ruta_ortomosaicos=RUTA_ORTOMOSAICOS, ruta_parcelas=RUTA_PARCELAS):
    import time
    t_inicio = time.time()

    ortomosaicos = descubrir_ortomosaicos(ruta_ortomosaicos)
    print(f"Ortomosaicos O3Multi encontrados: {len(ortomosaicos)}", flush=True)
    if len(ortomosaicos) == 0:
        print(f"ADVERTENCIA: no se encontró 'O3Multi...' en '{ruta_ortomosaicos}'.", flush=True)
        return pd.DataFrame()

    dsm_por_fecha = descubrir_ortomosaicos(RUTA_DSM)
    dtm_por_fecha = descubrir_ortomosaicos(RUTA_DTM)

    gdf_parcelas = gpd.read_file(ruta_parcelas)
    print(f"Parcelas cargadas: {len(gdf_parcelas)}", flush=True)
    print(f"Filtro de suelo: {'ACTIVADO (NDVI>' + str(UMBRAL_NDVI_SUELO) + ')' if APLICAR_FILTRO_SUELO else 'DESACTIVADO (= v1)'}"
          f" | Buffer negativo: {BUFFER_NEGATIVO_M} m", flush=True)

    filas_resultado = []

    for i_fecha, (fecha, ruta_raster) in enumerate(ortomosaicos.items(), start=1):
        print(f"\n[{i_fecha}/{len(ortomosaicos)}] {fecha} ({ruta_raster.name})...", flush=True)
        indices, perfil = calcular_indices_para_ortomosaico(ruta_raster)

        hay_chm = fecha in dsm_por_fecha and fecha in dtm_por_fecha
        if hay_chm:
            chm, perfil_chm = calcular_chm(dsm_por_fecha[fecha], dtm_por_fecha[fecha])
            area_pixel_m2 = abs(perfil_chm["transform"].a * perfil_chm["transform"].e)
        else:
            chm, perfil_chm, area_pixel_m2 = None, None, None

        with rasterio.open(ruta_raster) as src:
            crs_raster = src.crs
        gdf_parcelas_reproyectado = gdf_parcelas.to_crs(crs_raster)

        # buffer negativo: erosiona el borde de cada parcela (en el CRS métrico
        # del CHM si existe, o reproyectando a un CRS métrico temporal)
        if BUFFER_NEGATIVO_M > 0:
            crs_metrico = perfil_chm["crs"] if hay_chm and not perfil_chm["crs"].is_geographic else gdf_parcelas.estimate_utm_crs()
            geoms_metricas = gdf_parcelas_reproyectado.to_crs(crs_metrico).geometry.buffer(-BUFFER_NEGATIVO_M)
            gdf_parcelas_reproyectado = gdf_parcelas_reproyectado.copy()
            gdf_parcelas_reproyectado["geometry"] = geoms_metricas.to_crs(crs_raster)

        gdf_parcelas_chm = gdf_parcelas.to_crs(perfil_chm["crs"]) if hay_chm else None

        # el NDVI de esta fecha se usa como capa de referencia para el filtro de suelo
        ndvi_referencia = indices["NDVI"]

        for i_parcela, (_, parcela) in enumerate(gdf_parcelas_reproyectado.iterrows(), start=1):
            fila = {"plot_no": parcela[COLUMNA_ID_PARCELA], "fecha_vuelo": fecha}

            # máscara de vegetación de la parcela (a partir del NDVI recortado)
            recorte_ndvi, mascara_geom = recortar_indice_a_parcela(ndvi_referencia, perfil, parcela["geometry"])
            if APLICAR_FILTRO_SUELO and mascara_geom.any():
                mascara_vegetacion = mascara_geom & (recorte_ndvi > UMBRAL_NDVI_SUELO)
            else:
                mascara_vegetacion = mascara_geom
            fila["n_pixeles_vegetacion"] = int(mascara_vegetacion.sum())

            for nombre_indice, array_indice in indices.items():
                recorte, mascara_geom_idx = recortar_indice_a_parcela(array_indice, perfil, parcela["geometry"])
                # combinar máscara geométrica del índice con la máscara de vegetación
                mascara_final = mascara_geom_idx & mascara_vegetacion if mascara_vegetacion.shape == mascara_geom_idx.shape else mascara_geom_idx

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    fila[nombre_indice] = float(np.nanmean(recorte[mascara_final])) if mascara_final.any() else np.nan

                variables_textura = calcular_variables_texturales(recorte, mascara=mascara_final)
                fila.update({f"{nombre_indice}_{k}": v for k, v in variables_textura.items()})

            if hay_chm:
                parcela_chm = gdf_parcelas_chm.iloc[i_parcela - 1]
                recorte_chm, mascara_chm = recortar_indice_a_parcela(chm, perfil_chm, parcela_chm["geometry"])
                variables_geometricas = calcular_variables_geometricas(recorte_chm, mascara_chm, area_pixel_m2)
            else:
                variables_geometricas = {k: np.nan for k in
                    ["altura_dosel", "fvc", "rugosidad_dosel", "lai_estimado", "volumen_dosel"]}
            fila.update(variables_geometricas)
            filas_resultado.append(fila)

            if i_parcela % 100 == 0:
                print(f"  -> {i_parcela}/{len(gdf_parcelas_reproyectado)} parcelas", flush=True)

    tabla_final = pd.DataFrame(filas_resultado)
    print(f"\nTiempo total: {time.time()-t_inicio:.1f} s", flush=True)
    return tabla_final


if __name__ == "__main__":
    try:
        carpeta_script = Path(__file__).resolve().parent
    except NameError:
        carpeta_script = Path.cwd()
    carpeta_salida = carpeta_script / "resultados"
    carpeta_salida.mkdir(exist_ok=True)
    ruta_salida = carpeta_salida / "variables_espectrales_texturales_por_parcela_v2.csv"

    tabla = procesar_pipeline_completo()
    tabla.to_csv(ruta_salida, index=False)
    print(f"\nListo: {tabla.shape[0]} filas, {tabla.shape[1]} columnas")
    print(f"Guardado en: {ruta_salida.resolve()}")
