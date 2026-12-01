# Data

The original data come from a field trial of the CIAT Genetic Resources Program (Palmira, Valle del Cauca, Colombia,
2024–2025) and **are not included**: CIAT does not allow their redistribution. They are available from CIAT on
reasonable request. This folder holds a **synthetic** version with the same structure, so the code can be run end
to end, plus the genus-level phylogenetic distances.

## `synthetic/`

Simulated collection: 231 accessions of the 15 genera with ≥ 5 accessions (same number of accessions per genus as
the article), three plots per accession (693 plots) and eight UAV flights (Jun–Dec 2024). Generated with
`scripts/00_synthetic_data.py synthesize` (seed 2024) from a model fitted to the original data:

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

Identifiers (`accession` 1001–1231, `plot_no` `S<row>-<cell>`) are new. No synthetic spectrum or UAV record is closer
to an original one than the original records are to each other (nearest-neighbour check on standardized data).
Because the data are simulated, results differ somewhat from the article.

The analysis reads three tables. Any folder with the same three files and columns can be used instead (environment
variable `THESIS_DRONE_DATA`); `scripts/00_synthetic_data.py export` writes the original CIAT files in this format.

### `plots.csv` — one row per plot

| Column | Content |
|---|---|
| `plot_no` | plot identifier |
| `accession` | accession identifier (integer) |
| `genus`, `species` | genus and specific epithet |
| `replicate`, `field_row`, `cell` | replicate (1–3) and position in the field (row × cell) |
| `plant_type` | plant type recorded in the field: `Climber`, `Shrub`, `Herbaceous` |
| `habit` | growth habit (`Erect`, `Semi-erect`, `Creeping`, `Prostrate`, `Determinate twining`, `Indeterminate twining`) |
| `sowing_date` | sowing date |
| `flowering_date`, `days_to_flowering` | date and days from sowing to 50 % flowering |
| `sampling_date` | sampling date (field NIRS) |
| `status` | plot condition at sampling: `Alive` / `Dead` |
| `nirs_sample` | 1 if the plot contributed to the accession's NIRS sample |

### `uav_plot_flight.csv` — one row per plot × flight

`plot_no`, `flight_date` (YYYY-MM-DD) and 101 variables from the DJI Phantom 4 Multispectral (P4M) orthomosaics and the canopy height
model. For each of eight indices (NDVI, NDRE, GNDVI, NDREI, ExG, ExR, ExGR, MGRVI): the index value, first-order
statistics within the plot (`_mean`, `_std`, `_skewness`, `_kurtosis`) and GLCM texture (`_contrast`,
`_dissimilarity`, `_homogeneity`, `_energy`, `_correlation`, `_asm`, `_entropy`); plus `canopy_height`, `fvc`
(fractional vegetation cover), `canopy_roughness`, `estimated_lai` and `canopy_volume`. The original variables were
extracted with `scripts/extraction/05_full_pipeline_extraction.py`.

### `nirs_accession.csv` — one row per accession

`accession`, `genus`, `species`, `n_replicates_nirs` (plots in the composite sample) and reflectance at 350–2500 nm in
1 nm steps (columns `350` … `2500`). The original spectra (ASD QualitySpec Trek, absorbance) were converted to
reflectance and averaged with `scripts/extraction/08_process_nirs.py`.

## `phylogeny/`

| File | Content |
|---|---|
| `phylogenetic_distance_genera_ALLMB.csv` | Genus × genus phylogenetic distance (Ma): median patristic distance between species of each pair of genera (up to 50 species per genus). |
| `phylogenetic_distance_genera_ALLMB_sampling.csv` | Number of species of each genus found in the tree and used for the distances. |

Both were computed from the dated seed-plant megatree ALLMB v0.1 (Smith & Brown 2018, *Am. J. Bot.* 105: 302–314).
To recompute them, download the ALLMB tree (v0.1) from https://github.com/FePhyFoFum/big_seed_plant_trees/releases, save it
as `data/phylogeny/ALLMB_SmithBrown2018_v0.1.tre` and run `phylogeny.execute(rebuild=True)`.

## Not included

- **Original field, NIRS and UAV data** (CIAT): available from CIAT on reasonable request.
- **UAV imagery** (~28 GB): multispectral orthomosaics (eight flights), DSM and DTM processed in Agisoft Metashape.
  To rerun the extraction, set `UAV_IMAGERY_DIR` to a folder with `Ortomosaicos/`, `DSM/` and `DTM/`.
- **Laboratory data** (in vitro gas production, methane, forage quality): part of Specific Objective 2.
