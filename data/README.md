# Data

The original data come from a field trial of the CIAT Genetic Resources Program (Palmira, Valle del Cauca, Colombia,
2024–2025) and **are not included**: CIAT does not allow their redistribution. They are available from CIAT on
reasonable request. This folder holds a **synthetic** version with the same structure, so the code can be run end
to end, plus the genus-level phylogenetic distances.

## `synthetic/`

Simulated collection: 231 accessions of the 15 genera with ≥ 5 accessions (same number of accessions per genus as
the article), three plots per accession (693 plots) and eight UAV flights (Jun–Dec 2024). Generated with
`scripts/00_datos_sinteticos.py sintetizar` (seed 2024) from a model fitted to the original data:

- **Design.** Each synthetic accession takes the plant type, growth habit, species and sampling date of a randomly
  chosen original accession of the same genus; sowing date follows the plant type (three sowing dates); days to 50 %
  flowering are perturbed with noise; plot positions in the field are shuffled; dead plots occur at the original rate.
- **NIRS (per accession).** Linear model in principal-component space: genus means + species effect (shrunk towards
  the genus mean, so that species with one accession are not reproduced) + natural spline of the sampling day +
  multivariate normal residual (shrunk covariance of the first 60 components; the rest as independent noise).
- **UAV (per plot × flight).** For each flight: mean of genus × plant type + accession deviation (between-accession
  covariance; the accession effect persists across flights with the correlation estimated from the original data) +
  plot deviation (between-replicate covariance). Values are clipped to the original range and missing values occur at
  the original rate per flight and variable.

Identifiers (`accesion` 1001–1231, `plot_no` `S<row>-<cell>`) are new. No synthetic spectrum or UAV record is closer
to an original one than the original records are to each other (nearest-neighbour check on standardized data).
Because the data are simulated, results differ somewhat from the article.

The analysis reads three tables. Any folder with the same three files and columns can be used instead (environment
variable `TESIS_DRON_DATOS`); `scripts/00_datos_sinteticos.py exportar` writes the original CIAT files in this format.

### `parcelas.csv` — one row per plot

| Column | Content |
|---|---|
| `plot_no` | plot identifier |
| `accesion` | accession identifier (integer) |
| `genero`, `especie` | genus and specific epithet |
| `replica`, `surco`, `celda` | replicate (1–3) and position in the field (row × cell) |
| `tipo_planta` | plant type recorded in the field: `Climber`, `Shrub`, `Herbaceous` |
| `habito` | growth habit (`Erect`, `Semi-erect`, `Creeping`, `Prostrate`, `Determinate twining`, `Indeterminate twining`) |
| `fecha_siembra` | sowing date |
| `fecha_floracion`, `dias_floracion` | date and days from sowing to 50 % flowering |
| `fecha_muestreo` | sampling date (field NIRS) |
| `estado` | plot condition at sampling: `Alive` / `Dead` |
| `muestra_nirs` | 1 if the plot contributed to the accession's NIRS sample |

### `uav_parcela_vuelo.csv` — one row per plot × flight

`plot_no`, `fecha_vuelo` (YYYY-MM-DD) and 101 variables from the DJI Phantom 4 Multispectral (P4M) orthomosaics and the canopy height
model. For each of eight indices (NDVI, NDRE, GNDVI, NDREI, ExG, ExR, ExGR, MGRVI): the index value, first-order
statistics within the plot (`_media`, `_desv_std`, `_skewness`, `_kurtosis`) and GLCM texture (`_contraste`,
`_disimilaridad`, `_homogeneidad`, `_energia`, `_correlacion`, `_asm`, `_entropia`); plus `altura_dosel`, `fvc`
(fractional vegetation cover), `rugosidad_dosel`, `lai_estimado` and `volumen_dosel`. The original variables were
extracted with `scripts/extraction/05_pipeline_completo_extraccion.py`.

### `nirs_accesion.csv` — one row per accession

`accesion`, `genero`, `especie`, `n_replicas_nirs` (plots in the composite sample) and reflectance at 350–2500 nm in
1 nm steps (columns `350` … `2500`). The original spectra (ASD QualitySpec Trek, absorbance) were converted to
reflectance and averaged with `scripts/extraction/08_procesar_nirs.py`.

## `phylogeny/`

| File | Content |
|---|---|
| `distancia_filogenetica_generos_ALLMB.csv` | Genus × genus phylogenetic distance (Ma): median patristic distance between species of each pair of genera (up to 50 species per genus). |
| `distancia_filogenetica_generos_ALLMB_muestreo.csv` | Number of species of each genus found in the tree and used for the distances. |

Both were computed from the dated seed-plant megatree ALLMB v0.1 (Smith & Brown 2018, *Am. J. Bot.* 105: 302–314).
To recompute them, download the ALLMB tree (v0.1) from https://github.com/FePhyFoFum/big_seed_plant_trees/releases, save it
as `data/phylogeny/ALLMB_SmithBrown2018_v0.1.tre` and run `filogenia.ejecutar(reconstruir=True)`.

## Not included

- **Original field, NIRS and UAV data** (CIAT): available from CIAT on reasonable request.
- **UAV imagery** (~28 GB): multispectral orthomosaics (eight flights), DSM and DTM processed in Agisoft Metashape.
  To rerun the extraction, set `UAV_IMAGERY_DIR` to a folder with `Ortomosaicos/`, `DSM/` and `DTM/`.
- **Laboratory data** (in vitro gas production, methane, forage quality): part of Specific Objective 2.
