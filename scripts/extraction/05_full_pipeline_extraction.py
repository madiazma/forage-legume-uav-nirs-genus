import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd

from discover_orthomosaics import discover_orthomosaics
from compute_band_indices import compute_spectral_indices
from textural_variables import compute_textural_variables
from geometric_variables import compute_chm, compute_geometric_variables

_ROOT_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
_IMAGES = os.environ.get("UAV_IMAGERY_DIR", os.path.join(_ROOT_REPO, "data", "imagery"))
PATH_ORTHOMOSAICS = os.path.join(_IMAGES, "Ortomosaicos")
PATH_DSM = os.path.join(_IMAGES, "DSM")
PATH_DTM = os.path.join(_IMAGES, "DTM")
PATH_PLOTS = os.path.join(_ROOT_REPO, "data", "plots", "parcelas_O3_WGS84.shp")
PLOT_ID_COLUMN = "Plot_NO"

THRESHOLD_NDVI_SOIL = 0.25
BUFFER_NEGATIVE_M = 0.0
APPLY_FILT_SOIL = True


def compute_indices_for_orthomosaic(path_raster):
    with rasterio.open(path_raster) as src:
        array_5bands = src.read()
        profile = src.profile
    indices = compute_spectral_indices(array_5bands)
    return indices, profile


def clip_index_to_plot(array_index, profile_original, geometry_plot):
    from rasterio.features import geometry_mask
    from rasterio.windows import from_bounds, transform as transform_of_window, Window

    transform = profile_original["transform"]
    height_total, width_total = profile_original["height"], profile_original["width"]

    minx, miny, maxx, maxy = geometry_plot.bounds
    window = from_bounds(minx, miny, maxx, maxy, transform=transform).round_offsets().round_lengths()

    row_start = max(int(window.row_off), 0)
    column_start = max(int(window.col_off), 0)
    row_end = min(row_start + int(window.height), height_total)
    column_end = min(column_start + int(window.width), width_total)

    if row_end <= row_start or column_end <= column_start:
        return np.empty((0, 0)), np.empty((0, 0), dtype=bool)

    crop = array_index[row_start:row_end, column_start:column_end]
    transform_crop = transform_of_window(
        Window(column_start, row_start, column_end - column_start, row_end - row_start),
        transform,
    )
    mask_polygon = geometry_mask(
        [geometry_plot], transform=transform_crop, invert=True, out_shape=crop.shape
    )
    mask_valid = mask_polygon & np.isfinite(crop)
    return crop, mask_valid


def process_full_pipeline(path_orthomosaics=PATH_ORTHOMOSAICS, path_plots=PATH_PLOTS):
    import time
    t_start = time.time()

    orthomosaics = discover_orthomosaics(path_orthomosaics)
    print(f"O3Multi orthomosaics found: {len(orthomosaics)}", flush=True)
    if len(orthomosaics) == 0:
        print(f"WARNING: no 'O3Multi...' found in '{path_orthomosaics}'.", flush=True)
        return pd.DataFrame()

    dsm_per_date = discover_orthomosaics(PATH_DSM)
    dtm_per_date = discover_orthomosaics(PATH_DTM)

    gdf_plots = gpd.read_file(path_plots)
    print(f"Plots loaded: {len(gdf_plots)}", flush=True)
    print(f"Soil filter: {'ON (NDVI>' + str(THRESHOLD_NDVI_SOIL) + ')' if APPLY_FILT_SOIL else 'OFF (= v1)'}"
          f" | Negative buffer: {BUFFER_NEGATIVE_M} m", flush=True)

    rows_result = []

    for i_date, (date, path_raster) in enumerate(orthomosaics.items(), start=1):
        print(f"\n[{i_date}/{len(orthomosaics)}] {date} ({path_raster.name})...", flush=True)
        indices, profile = compute_indices_for_orthomosaic(path_raster)

        has_chm = date in dsm_per_date and date in dtm_per_date
        if has_chm:
            chm, profile_chm = compute_chm(dsm_per_date[date], dtm_per_date[date])
            area_pixel_m2 = abs(profile_chm["transform"].a * profile_chm["transform"].e)
        else:
            chm, profile_chm, area_pixel_m2 = None, None, None

        with rasterio.open(path_raster) as src:
            crs_raster = src.crs
        gdf_plots_reprojected = gdf_plots.to_crs(crs_raster)

        if BUFFER_NEGATIVE_M > 0:
            crs_metric = profile_chm["crs"] if has_chm and not profile_chm["crs"].is_geographic else gdf_plots.estimate_utm_crs()
            geoms_metrics = gdf_plots_reprojected.to_crs(crs_metric).geometry.buffer(-BUFFER_NEGATIVE_M)
            gdf_plots_reprojected = gdf_plots_reprojected.copy()
            gdf_plots_reprojected["geometry"] = geoms_metrics.to_crs(crs_raster)

        gdf_plots_chm = gdf_plots.to_crs(profile_chm["crs"]) if has_chm else None

        ndvi_reference = indices["NDVI"]

        for i_plot, (_, plot) in enumerate(gdf_plots_reprojected.iterrows(), start=1):
            row = {"plot_no": plot[PLOT_ID_COLUMN], "flight_date": date}

            crop_ndvi, mask_geom = clip_index_to_plot(ndvi_reference, profile, plot["geometry"])
            if APPLY_FILT_SOIL and mask_geom.any():
                mask_vegetation = mask_geom & (crop_ndvi > THRESHOLD_NDVI_SOIL)
            else:
                mask_vegetation = mask_geom
            row["n_pixels_vegetation"] = int(mask_vegetation.sum())

            for name_index, array_index in indices.items():
                crop, mask_geom_idx = clip_index_to_plot(array_index, profile, plot["geometry"])
                mask_final = mask_geom_idx & mask_vegetation if mask_vegetation.shape == mask_geom_idx.shape else mask_geom_idx

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    row[name_index] = float(np.nanmean(crop[mask_final])) if mask_final.any() else np.nan

                variables_texture = compute_textural_variables(crop, mask=mask_final)
                row.update({f"{name_index}_{k}": v for k, v in variables_texture.items()})

            if has_chm:
                plot_chm = gdf_plots_chm.iloc[i_plot - 1]
                crop_chm, mask_chm = clip_index_to_plot(chm, profile_chm, plot_chm["geometry"])
                geometric_variables = compute_geometric_variables(crop_chm, mask_chm, area_pixel_m2)
            else:
                geometric_variables = {k: np.nan for k in
                    ["canopy_height", "fvc", "canopy_roughness", "estimated_lai", "canopy_volume"]}
            row.update(geometric_variables)
            rows_result.append(row)

            if i_plot % 100 == 0:
                print(f"  -> {i_plot}/{len(gdf_plots_reprojected)} plots", flush=True)

    table_final = pd.DataFrame(rows_result)
    print(f"\nTotal time: {time.time()-t_start:.1f} s", flush=True)
    return table_final


if __name__ == "__main__":
    try:
        folder_script = Path(__file__).resolve().parent
    except NameError:
        folder_script = Path.cwd()
    output_folder = folder_script / "results"
    output_folder.mkdir(exist_ok=True)
    output_path = output_folder / "spectral_variables_textural_per_plot_v2.csv"

    table = process_full_pipeline()
    table.to_csv(output_path, index=False)
    print(f"\nDone: {table.shape[0]} rows, {table.shape[1]} columns")
    print(f"Saved to: {output_path.resolve()}")
