import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

THRESHOLD_HEIGHT_VEGETATION = 0.05
K_EXTINCTION_LAI = 0.5


HEIGHT_MAXIMUM_PLAUSIBLE = 3.0


def compute_chm(path_dsm, path_dtm, crs_target=None):
    with rasterio.open(path_dsm) as src_dsm:
        profile_dsm = src_dsm.profile
        nodata_dsm = src_dsm.nodata

        if profile_dsm["crs"].is_geographic:
            if crs_target is None:
                lon_center = (src_dsm.bounds.left + src_dsm.bounds.right) / 2
                zone_utm = int((lon_center + 180) / 6) + 1
                crs_target = rasterio.crs.CRS.from_epsg(32600 + zone_utm)
            else:
                crs_target = rasterio.crs.CRS.from_user_input(crs_target)

            from rasterio.warp import calculate_default_transform
            transform_dst, width_dst, height_dst = calculate_default_transform(
                src_dsm.crs, crs_target, src_dsm.width, src_dsm.height, *src_dsm.bounds
            )
            profile_target = profile_dsm.copy()
            profile_target.update(crs=crs_target, transform=transform_dst,
                                   width=width_dst, height=height_dst)

            dsm = np.full((height_dst, width_dst), np.nan, dtype=float)
            reproject(
                source=rasterio.band(src_dsm, 1), destination=dsm,
                src_transform=src_dsm.transform, src_crs=src_dsm.crs,
                dst_transform=transform_dst, dst_crs=crs_target,
                resampling=Resampling.bilinear, src_nodata=nodata_dsm, dst_nodata=np.nan,
            )
            profile_dsm = profile_target
        else:
            dsm = src_dsm.read(1).astype(float)
            if nodata_dsm is not None:
                dsm[dsm == nodata_dsm] = np.nan

    with rasterio.open(path_dtm) as src_dtm:
        same_grid = (
            not profile_dsm["crs"].is_geographic
            and src_dtm.transform == profile_dsm["transform"]
            and src_dtm.width == profile_dsm["width"]
            and src_dtm.height == profile_dsm["height"]
            and src_dtm.crs == profile_dsm["crs"]
        )

        if same_grid:
            dtm = src_dtm.read(1).astype(float)
            if src_dtm.nodata is not None:
                dtm[dtm == src_dtm.nodata] = np.nan
        else:
            dtm = np.full((profile_dsm["height"], profile_dsm["width"]), np.nan, dtype=float)
            reproject(
                source=rasterio.band(src_dtm, 1), destination=dtm,
                src_transform=src_dtm.transform, src_crs=src_dtm.crs,
                dst_transform=profile_dsm["transform"], dst_crs=profile_dsm["crs"],
                resampling=Resampling.bilinear, src_nodata=src_dtm.nodata, dst_nodata=np.nan,
            )

    chm = dsm - dtm

    chm[(chm < -0.5) | (chm > HEIGHT_MAXIMUM_PLAUSIBLE)] = np.nan

    return chm, profile_dsm


def compute_geometric_variables(
    chm_crop,
    mask_plot,
    area_pixel_m2,
    threshold_vegetation=THRESHOLD_HEIGHT_VEGETATION,
    k_lai=K_EXTINCTION_LAI,
):
    keys = ["canopy_height", "fvc", "canopy_roughness", "estimated_lai", "canopy_volume"]

    mask_valid = mask_plot & np.isfinite(chm_crop)
    if mask_valid.sum() < 4:
        return {k: np.nan for k in keys}

    heights = chm_crop[mask_valid]
    heights = np.clip(heights, 0, None)

    mask_vegetation = heights > threshold_vegetation
    fvc = float(mask_vegetation.mean())

    canopy_height = float(np.mean(heights))
    canopy_roughness = float(np.std(heights, ddof=0))

    if fvc >= 1.0:
        estimated_lai = np.nan
    else:
        estimated_lai = float(-np.log(1 - fvc) / k_lai)

    canopy_volume = float(np.sum(heights[mask_vegetation]) * area_pixel_m2)

    return {
        "canopy_height": canopy_height,
        "fvc": fvc,
        "canopy_roughness": canopy_roughness,
        "estimated_lai": estimated_lai,
        "canopy_volume": canopy_volume,
    }


if __name__ == "__main__":
    np.random.seed(0)
    height, width = 30, 20
    y, x = np.ogrid[:height, :width]
    mask_plot = ((y - height/2)**2/(height/2)**2 + (x - width/2)**2/(width/2)**2) <= 1

    chm_synthetic = np.random.uniform(0.1, 0.6, (height, width))
    chm_synthetic[::5, ::5] = 0.01

    area_pixel = 0.015 * 0.015
    result = compute_geometric_variables(chm_synthetic, mask_plot, area_pixel)

    print("Smoke test - geometric variables (synthetic CHM):")
    for k, v in result.items():
        print(f"  {k:18s}: {v:.4f}")
