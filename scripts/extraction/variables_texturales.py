"""
Objetivo Específico 1 - Variables texturales (Tabla 3)
========================================================
Calcula, para el recorte raster de UNA parcela (un array 2D ya extraído
con tu pipeline_parcelas_O3_multifecha.py), las variables texturales
GLCM y las estadísticas de primer orden definidas en la Tabla 3 de la
propuesta de tesis:

    Primer orden: media, desviación estándar, skewness, kurtosis
    GLCM:         contraste, disimilaridad, homogeneidad, energía,
                  entropía, correlación, segundo momento angular (ASM)

Diseñado para integrarse dentro del bucle de extracción por parcela que
ya tienes funcionando (una llamada por parcela x fecha x banda/índice).

Dependencias:
    pip install scikit-image scipy numpy --break-system-packages
"""

import numpy as np
from scipy import stats
from skimage.feature import graycomatrix, graycoprops

NIVELES_GRIS = 32
DISTANCIAS_GLCM = [1]
ANGULOS_GLCM = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]  # 0°, 45°, 90°, 135°


def _cuantizar(array_banda, mascara=None, niveles=NIVELES_GRIS):
    """
    Normaliza un array continuo (reflectancia o índice) a enteros
    en el rango [0, niveles-1] para poder calcular la GLCM.

    array_banda : np.ndarray 2D, valores continuos (float)
    mascara     : np.ndarray booleano 2D, True donde hay dato válido
                  dentro del polígono de la parcela. Si es None, se
                  asume que todo el array es válido.
    """
    array_banda = np.asarray(array_banda, dtype=float)

    if mascara is None:
        mascara = np.ones_like(array_banda, dtype=bool)
    mascara = mascara & np.isfinite(array_banda)

    if mascara.sum() < 4:
        return None, None  # parcela sin suficientes píxeles válidos

    valores = array_banda[mascara]
    vmin, vmax = valores.min(), valores.max()

    if vmax == vmin:
        # parcela perfectamente homogénea: evita división por cero
        cuantizado = np.zeros_like(array_banda, dtype=np.uint8)
    else:
        normalizado = (array_banda - vmin) / (vmax - vmin)
        cuantizado = np.clip(normalizado * (niveles - 1), 0, niveles - 1)
        cuantizado = np.nan_to_num(cuantizado, nan=0).astype(np.uint8)

    return cuantizado, mascara


def _entropia_glcm(matriz_glcm):
    """Entropía de Shannon de la GLCM, promediada sobre distancias/ángulos.
    skimage.feature.graycoprops no incluye entropía nativamente."""
    p = matriz_glcm.astype(float)
    p = p / p.sum(axis=(0, 1), keepdims=True)  # normaliza cada submatriz [d, theta]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p > 0, np.log2(p), 0)
    entropia_por_dir = -np.sum(p * log_p, axis=(0, 1))  # una por (distancia, ángulo)
    return float(np.mean(entropia_por_dir))


def calcular_variables_texturales(array_banda, mascara=None, niveles=NIVELES_GRIS):
    """
    Calcula el set completo de variables texturales (Tabla 3) para el
    recorte raster de una parcela.

    Retorna un dict con: media, desv_std, skewness, kurtosis, contraste,
    disimilaridad, homogeneidad, energia, entropia, correlacion, asm.
    Si la parcela no tiene suficientes píxeles válidos, retorna todo NaN.
    """
    claves = ["media", "desv_std", "skewness", "kurtosis", "contraste",
              "disimilaridad", "homogeneidad", "energia", "entropia",
              "correlacion", "asm"]

    cuantizado, mascara_valida = _cuantizar(array_banda, mascara, niveles)
    if cuantizado is None:
        return {k: np.nan for k in claves}

    valores_originales = np.asarray(array_banda, dtype=float)[mascara_valida]

    # --- estadísticas de primer orden (sobre los valores continuos originales) ---
    resultado = {
        "media": float(np.mean(valores_originales)),
        "desv_std": float(np.std(valores_originales, ddof=0)),
        "skewness": float(stats.skew(valores_originales)),
        "kurtosis": float(stats.kurtosis(valores_originales, fisher=False)),
    }

    # --- GLCM sobre la imagen cuantizada ---
    # los píxeles fuera de la parcela se fuerzan a 0 y luego se excluyen
    # del cómputo de la GLCM restringiendo simetria/normed; para mayor
    # limpieza se recorta el bounding box de la máscara antes de calcular.
    filas, columnas = np.where(mascara_valida)
    recorte = cuantizado[filas.min():filas.max() + 1, columnas.min():columnas.max() + 1]

    glcm = graycomatrix(
        recorte,
        distances=DISTANCIAS_GLCM,
        angles=ANGULOS_GLCM,
        levels=niveles,
        symmetric=True,
        normed=True,
    )

    for prop, clave in [
        ("contrast", "contraste"),
        ("dissimilarity", "disimilaridad"),
        ("homogeneity", "homogeneidad"),
        ("energy", "energia"),
        ("correlation", "correlacion"),
        ("ASM", "asm"),
    ]:
        resultado[clave] = float(np.mean(graycoprops(glcm, prop)))

    resultado["entropia"] = _entropia_glcm(glcm)

    return resultado


if __name__ == "__main__":
    # --- prueba de humo con una parcela sintética ---
    # simula un índice tipo NDVI (0.2 - 0.8) recortado a una parcela ovalada
    np.random.seed(42)
    alto, ancho = 25, 15
    y, x = np.ogrid[:alto, :ancho]
    centro_y, centro_x = alto / 2, ancho / 2
    mascara_parcela = ((y - centro_y) ** 2 / (alto / 2) ** 2
                        + (x - centro_x) ** 2 / (ancho / 2) ** 2) <= 1

    ndvi_sintetico = 0.5 + 0.15 * np.random.randn(alto, ancho)
    ndvi_sintetico[~mascara_parcela] = np.nan

    variables = calcular_variables_texturales(ndvi_sintetico, mascara=mascara_parcela)

    print("Prueba de humo - parcela sintética (NDVI):")
    for k, v in variables.items():
        print(f"  {k:15s}: {v:.4f}")
