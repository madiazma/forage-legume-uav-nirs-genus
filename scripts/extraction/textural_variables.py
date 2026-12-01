import numpy as np
from scipy import stats
from skimage.feature import graycomatrix, graycoprops

LEVELS_GRAY = 32
DISTANCES_GLCM = [1]
ANGLES_GLCM = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]


def _quantize(array_band, mask=None, levels=LEVELS_GRAY):
    array_band = np.asarray(array_band, dtype=float)

    if mask is None:
        mask = np.ones_like(array_band, dtype=bool)
    mask = mask & np.isfinite(array_band)

    if mask.sum() < 4:
        return None, None

    values = array_band[mask]
    vmin, vmax = values.min(), values.max()

    if vmax == vmin:
        quantized = np.zeros_like(array_band, dtype=np.uint8)
    else:
        normalized = (array_band - vmin) / (vmax - vmin)
        quantized = np.clip(normalized * (levels - 1), 0, levels - 1)
        quantized = np.nan_to_num(quantized, nan=0).astype(np.uint8)

    return quantized, mask


def _entropy_glcm(matriz_glcm):
    p = matriz_glcm.astype(float)
    p = p / p.sum(axis=(0, 1), keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p > 0, np.log2(p), 0)
    entropy_per_dir = -np.sum(p * log_p, axis=(0, 1))
    return float(np.mean(entropy_per_dir))


def compute_textural_variables(array_band, mask=None, levels=LEVELS_GRAY):
    keys = ["mean", "std", "skewness", "kurtosis", "contrast",
              "dissimilarity", "homogeneity", "energy", "entropy",
              "correlation", "asm"]

    quantized, mask_valid = _quantize(array_band, mask, levels)
    if quantized is None:
        return {k: np.nan for k in keys}

    values_original = np.asarray(array_band, dtype=float)[mask_valid]

    result = {
        "mean": float(np.mean(values_original)),
        "std": float(np.std(values_original, ddof=0)),
        "skewness": float(stats.skew(values_original)),
        "kurtosis": float(stats.kurtosis(values_original, fisher=False)),
    }

    rows, n_cols = np.where(mask_valid)
    crop = quantized[rows.min():rows.max() + 1, n_cols.min():n_cols.max() + 1]

    glcm = graycomatrix(
        crop,
        distances=DISTANCES_GLCM,
        angles=ANGLES_GLCM,
        levels=levels,
        symmetric=True,
        normed=True,
    )

    for prop, key in [
        ("contrast", "contrast"),
        ("dissimilarity", "dissimilarity"),
        ("homogeneity", "homogeneity"),
        ("energy", "energy"),
        ("correlation", "correlation"),
        ("ASM", "asm"),
    ]:
        result[key] = float(np.mean(graycoprops(glcm, prop)))

    result["entropy"] = _entropy_glcm(glcm)

    return result


if __name__ == "__main__":
    np.random.seed(42)
    height, width = 25, 15
    y, x = np.ogrid[:height, :width]
    center_y, center_x = height / 2, width / 2
    mask_plot = ((y - center_y) ** 2 / (height / 2) ** 2
                        + (x - center_x) ** 2 / (width / 2) ** 2) <= 1

    ndvi_synthetic = 0.5 + 0.15 * np.random.randn(height, width)
    ndvi_synthetic[~mask_plot] = np.nan

    variables = compute_textural_variables(ndvi_synthetic, mask=mask_plot)

    print("Smoke test - synthetic plot (NDVI):")
    for k, v in variables.items():
        print(f"  {k:15s}: {v:.4f}")
