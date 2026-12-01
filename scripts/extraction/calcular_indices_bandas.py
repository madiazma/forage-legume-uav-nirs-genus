"""
Índices espectrales y ópticos a partir de las bandas del DJI Phantom 4 Multispectral (P4M)
==========================================================================================
Orden de bandas asumido en los ortomosaicos O3Multi (DJI Phantom 4 Multispectral: B 450, G 560, R 650, RE 730, NIR 840 nm):
    banda 1 = Blue
    banda 2 = Green
    banda 3 = Red
    banda 4 = RedEdge
    banda 5 = NIR

Todas las funciones reciben y devuelven arrays float, con np.nan donde
la operación es indeterminada (evita división por cero).
"""

import numpy as np

ORDEN_BANDAS = ["Blue", "Green", "Red", "RedEdge", "NIR"]


def _dividir_seguro(numerador, denominador):
    with np.errstate(divide="ignore", invalid="ignore"):
        resultado = numerador / denominador
    resultado[~np.isfinite(resultado)] = np.nan
    return resultado


def leer_bandas(array_5bandas):
    """array_5bandas: array de forma (5, alto, ancho), orden ORDEN_BANDAS."""
    blue, green, red, red_edge, nir = [array_5bandas[i].astype(float) for i in range(5)]
    return blue, green, red, red_edge, nir


def calcular_indices_espectrales(array_5bandas):
    """
    Calcula los 8 índices espectrales/ópticos de la Tabla 3.
    Retorna un dict {nombre_indice: array 2D}.

    NOTA: ExG, ExR y ExGR se calculan sobre coordenadas de cromaticidad
    normalizadas (r=R/(R+G+B), g=G/(R+G+B), b=B/(R+G+B)), siguiendo la
    definición original de Woebbecke et al. (1995) y Meyer & Neto (2008).
    Esto es necesario porque, a diferencia de NDVI/NDRE/GNDVI/NDREI/MGRVI
    (que son razones y por eso son insensibles a la escala de las bandas),
    ExG/ExR/ExGR son combinaciones LINEALES: si se calculan directamente
    sobre reflectancia cruda sin normalizar, su magnitud depende
    completamente de la escala/calibración del sensor y pierden sentido
    comparativo entre fechas o estudios.
    """
    blue, green, red, red_edge, nir = leer_bandas(array_5bandas)

    ndvi = _dividir_seguro(nir - red, nir + red)
    ndre = _dividir_seguro(nir - red_edge, nir + red_edge)
    gndvi = _dividir_seguro(nir - green, nir + green)
    ndrei = _dividir_seguro(red_edge - green, red_edge + green)

    suma_rgb = red + green + blue
    r_norm = _dividir_seguro(red, suma_rgb)
    g_norm = _dividir_seguro(green, suma_rgb)
    b_norm = _dividir_seguro(blue, suma_rgb)

    exg = 2 * g_norm - r_norm - b_norm
    exr = 1.4 * r_norm - g_norm
    exgr = exg - exr
    mgrvi = _dividir_seguro(green ** 2 - red ** 2, green ** 2 + red ** 2)

    return {
        "NDVI": ndvi,
        "NDRE": ndre,
        "GNDVI": gndvi,
        "NDREI": ndrei,
        "ExG": exg,
        "ExR": exr,
        "ExGR": exgr,
        "MGRVI": mgrvi,
    }


if __name__ == "__main__":
    # --- prueba de humo con un array 5-bandas sintético (valores tipo reflectancia 0-1) ---
    np.random.seed(0)
    alto, ancho = 10, 10
    bandas_sinteticas = np.stack([
        np.random.uniform(0.02, 0.08, (alto, ancho)),   # Blue
        np.random.uniform(0.04, 0.10, (alto, ancho)),   # Green
        np.random.uniform(0.03, 0.09, (alto, ancho)),   # Red
        np.random.uniform(0.20, 0.35, (alto, ancho)),   # RedEdge
        np.random.uniform(0.35, 0.55, (alto, ancho)),   # NIR
    ])

    indices = calcular_indices_espectrales(bandas_sinteticas)

    print("Prueba de humo - índices espectrales (medias sobre la parcela sintética):")
    for nombre, array_indice in indices.items():
        print(f"  {nombre:6s}: media={np.nanmean(array_indice):.4f}  "
              f"rango=[{np.nanmin(array_indice):.4f}, {np.nanmax(array_indice):.4f}]")
