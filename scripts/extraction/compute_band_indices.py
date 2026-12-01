import numpy as np

ORDER_BANDS = ["Blue", "Green", "Red", "RedEdge", "NIR"]


def _divide_safe(numerator, denominator):
    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / denominator
    result[~np.isfinite(result)] = np.nan
    return result


def read_bands(array_5bands):
    blue, green, red, red_edge, nir = [array_5bands[i].astype(float) for i in range(5)]
    return blue, green, red, red_edge, nir


def compute_spectral_indices(array_5bands):
    blue, green, red, red_edge, nir = read_bands(array_5bands)

    ndvi = _divide_safe(nir - red, nir + red)
    ndre = _divide_safe(nir - red_edge, nir + red_edge)
    gndvi = _divide_safe(nir - green, nir + green)
    ndrei = _divide_safe(red_edge - green, red_edge + green)

    total_sum_rgb = red + green + blue
    r_norm = _divide_safe(red, total_sum_rgb)
    g_norm = _divide_safe(green, total_sum_rgb)
    b_norm = _divide_safe(blue, total_sum_rgb)

    exg = 2 * g_norm - r_norm - b_norm
    exr = 1.4 * r_norm - g_norm
    exgr = exg - exr
    mgrvi = _divide_safe(green ** 2 - red ** 2, green ** 2 + red ** 2)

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
    np.random.seed(0)
    height, width = 10, 10
    bands_synthetic = np.stack([
        np.random.uniform(0.02, 0.08, (height, width)),
        np.random.uniform(0.04, 0.10, (height, width)),
        np.random.uniform(0.03, 0.09, (height, width)),
        np.random.uniform(0.20, 0.35, (height, width)),
        np.random.uniform(0.35, 0.55, (height, width)),
    ])

    indices = compute_spectral_indices(bands_synthetic)

    print("Smoke test - spectral indices (means over the synthetic plot):")
    for name, array_index in indices.items():
        print(f"  {name:6s}: mean={np.nanmean(array_index):.4f}  "
              f"range=[{np.nanmin(array_index):.4f}, {np.nanmax(array_index):.4f}]")
