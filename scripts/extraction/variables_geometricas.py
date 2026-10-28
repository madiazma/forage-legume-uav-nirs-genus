"""
Variables geométricas (Tabla 3): CHM, altura del dosel, cobertura vegetal
fraccionada (FVC), rugosidad, LAI estimado y volumen del dosel.
=============================================================================
El CHM (Modelo de Altura del Dosel) se calcula como DSM - DTM. Si ambos
rasters no comparten exactamente la misma grilla (resolución/extent),
el DTM se remuestrea a la grilla del DSM antes de restar.

Supuesto a validar con tus directores: un píxel se considera "vegetación"
(para FVC, LAI y volumen) si su altura en el CHM supera UMBRAL_ALTURA_VEGETACION
metros (por defecto 5 cm) -- separa dosel de suelo desnudo/sombra rasante.
El coeficiente de extinción k para el LAI usa el valor típico de literatura
(k=0.5, Beer-Lambert); ajústalo si tu protocolo define otro valor.
"""

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

UMBRAL_ALTURA_VEGETACION = 0.05  # metros
K_EXTINCION_LAI = 0.5


ALTURA_MAXIMA_PLAUSIBLE = 3.0  # metros; alturas de CHM por encima de esto se tratan como ruido/artefacto


def calcular_chm(ruta_dsm, ruta_dtm, crs_destino=None):
    """
    Calcula el CHM = DSM - DTM.

    Si el CRS de origen es geográfico (grados, ej. EPSG:4326), se
    reproyecta automáticamente a un CRS métrico ANTES de restar, para
    que el tamaño de píxel quede en metros y las variables derivadas
    (volumen del dosel, área) tengan unidades correctas. Si crs_destino
    es None y el CRS de origen es geográfico, se usa la zona UTM que
    corresponde al centro del raster.

    Retorna (array_chm, perfil_en_crs_metrico).
    """
    with rasterio.open(ruta_dsm) as src_dsm:
        perfil_dsm = src_dsm.profile
        nodata_dsm = src_dsm.nodata

        if perfil_dsm["crs"].is_geographic:
            if crs_destino is None:
                # UTM automático según el centro del raster (funciona para Colombia, zona 17-19N)
                lon_centro = (src_dsm.bounds.left + src_dsm.bounds.right) / 2
                zona_utm = int((lon_centro + 180) / 6) + 1
                crs_destino = rasterio.crs.CRS.from_epsg(32600 + zona_utm)  # hemisferio norte
            else:
                crs_destino = rasterio.crs.CRS.from_user_input(crs_destino)

            from rasterio.warp import calculate_default_transform
            transform_dst, ancho_dst, alto_dst = calculate_default_transform(
                src_dsm.crs, crs_destino, src_dsm.width, src_dsm.height, *src_dsm.bounds
            )
            perfil_destino = perfil_dsm.copy()
            perfil_destino.update(crs=crs_destino, transform=transform_dst,
                                   width=ancho_dst, height=alto_dst)

            dsm = np.full((alto_dst, ancho_dst), np.nan, dtype=float)
            reproject(
                source=rasterio.band(src_dsm, 1), destination=dsm,
                src_transform=src_dsm.transform, src_crs=src_dsm.crs,
                dst_transform=transform_dst, dst_crs=crs_destino,
                resampling=Resampling.bilinear, src_nodata=nodata_dsm, dst_nodata=np.nan,
            )
            perfil_dsm = perfil_destino
        else:
            dsm = src_dsm.read(1).astype(float)
            if nodata_dsm is not None:
                dsm[dsm == nodata_dsm] = np.nan

    with rasterio.open(ruta_dtm) as src_dtm:
        mismo_grid = (
            not perfil_dsm["crs"].is_geographic
            and src_dtm.transform == perfil_dsm["transform"]
            and src_dtm.width == perfil_dsm["width"]
            and src_dtm.height == perfil_dsm["height"]
            and src_dtm.crs == perfil_dsm["crs"]
        )

        if mismo_grid:
            dtm = src_dtm.read(1).astype(float)
            if src_dtm.nodata is not None:
                dtm[dtm == src_dtm.nodata] = np.nan
        else:
            dtm = np.full((perfil_dsm["height"], perfil_dsm["width"]), np.nan, dtype=float)
            reproject(
                source=rasterio.band(src_dtm, 1), destination=dtm,
                src_transform=src_dtm.transform, src_crs=src_dtm.crs,
                dst_transform=perfil_dsm["transform"], dst_crs=perfil_dsm["crs"],
                resampling=Resampling.bilinear, src_nodata=src_dtm.nodata, dst_nodata=np.nan,
            )

    chm = dsm - dtm

    # descartar alturas físicamente implausibles (artefactos puntuales del DSM:
    # ruido fotogramétrico, aves, nubes, etc.)
    chm[(chm < -0.5) | (chm > ALTURA_MAXIMA_PLAUSIBLE)] = np.nan

    return chm, perfil_dsm


def calcular_variables_geometricas(
    chm_recorte,
    mascara_parcela,
    area_pixel_m2,
    umbral_vegetacion=UMBRAL_ALTURA_VEGETACION,
    k_lai=K_EXTINCION_LAI,
):
    """
    Calcula las 5 variables geométricas de la Tabla 3 para el CHM
    recortado de una parcela.

    chm_recorte      : array 2D de alturas de dosel (metros) recortado a la parcela
    mascara_parcela  : array 2D booleano, True donde el píxel pertenece a la parcela
    area_pixel_m2    : área de un píxel en m² (para el volumen del dosel)
    """
    claves = ["altura_dosel", "fvc", "rugosidad_dosel", "lai_estimado", "volumen_dosel"]

    mascara_valida = mascara_parcela & np.isfinite(chm_recorte)
    if mascara_valida.sum() < 4:
        return {k: np.nan for k in claves}

    alturas = chm_recorte[mascara_valida]
    # alturas negativas pequeñas (ruido del DSM/DTM) se truncan a 0
    alturas = np.clip(alturas, 0, None)

    mascara_vegetacion = alturas > umbral_vegetacion
    fvc = float(mascara_vegetacion.mean())

    altura_dosel = float(np.mean(alturas))
    rugosidad_dosel = float(np.std(alturas, ddof=0))

    if fvc >= 1.0:
        lai_estimado = np.nan  # -ln(0) indeterminado; cobertura total
    else:
        lai_estimado = float(-np.log(1 - fvc) / k_lai)

    volumen_dosel = float(np.sum(alturas[mascara_vegetacion]) * area_pixel_m2)

    return {
        "altura_dosel": altura_dosel,
        "fvc": fvc,
        "rugosidad_dosel": rugosidad_dosel,
        "lai_estimado": lai_estimado,
        "volumen_dosel": volumen_dosel,
    }


if __name__ == "__main__":
    # --- prueba de humo con un CHM sintético ---
    np.random.seed(0)
    alto, ancho = 30, 20
    y, x = np.ogrid[:alto, :ancho]
    mascara_parcela = ((y - alto/2)**2/(alto/2)**2 + (x - ancho/2)**2/(ancho/2)**2) <= 1

    # dosel entre 0.1 y 0.6 m con algo de suelo desnudo (alturas ~0)
    chm_sintetico = np.random.uniform(0.1, 0.6, (alto, ancho))
    chm_sintetico[::5, ::5] = 0.01  # algunos píxeles de "suelo"

    area_pixel = 0.015 * 0.015  # 1.5 cm de GSD
    resultado = calcular_variables_geometricas(chm_sintetico, mascara_parcela, area_pixel)

    print("Prueba de humo - variables geométricas (CHM sintético):")
    for k, v in resultado.items():
        print(f"  {k:18s}: {v:.4f}")
