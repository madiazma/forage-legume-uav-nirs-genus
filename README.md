# Genus classification of tropical forage legumes from UAV multispectral imagery and field NIRS

Analysis code for:

> Diaz Manjarres, M. A., González Guzmán, J. J., & Ramírez Gil, J. G. *Phenotypic structure captured by UAV
> multispectral and field NIRS only partially aligns with taxonomic identity in a tropical forage legume
> collection.* (manuscript submitted to *The Plant Phenome Journal*).

This work is Specific Objective 1 of an MSc thesis at the Universidad Nacional de Colombia (Bogotá) in collaboration
with the International Center for Tropical Agriculture (CIAT), within the *Low-Methane Forages* project.

**In brief.** 231 accessions of the 15 genera with at least five accessions were characterized with eight UAV
multispectral flights and a field spectroradiometer (ASD QualitySpec Trek, 350–2500 nm). Three feature sets (UAV,
NIRS and both combined) were compared with unsupervised clustering (k-means, Ward) and supervised classification of
the genus (PLS-DA, Random Forest and a multinomial logistic baseline, nested cross-validation).

## Data: synthetic, not the original field data

The field data belong to CIAT and **cannot be redistributed**. So that the code can be read and run end to end, the
repository includes a **synthetic collection** in `data/synthetic/` with the same design and file structure as the
original: 231 accessions of the same 15 genera (same number of accessions per genus), three plots per accession, eight
UAV flights and field NIRS spectra at 1 nm. The synthetic data are simulated from a statistical model fitted to the
original data (genus and species means, sampling-date effect, covariance between variables, variation between
replicate plots); no synthetic record corresponds to a real accession or plot. How they were generated is documented
in `scripts/00_datos_sinteticos.py` and [`data/README.md`](data/README.md).

**Results obtained with the synthetic data are similar to, but not the same as, those in the article.** To reproduce
the article exactly, request the original data from CIAT (Genetic Resources Program) and point the code to them:

```bash
python scripts/00_datos_sinteticos.py exportar --datafield DataField.xlsx \
    --nirs tabla_accesion_NIRS_reflectancia.csv --uas variables_espectrales_texturales_por_parcela.csv \
    --salida <folder>
export TESIS_DRON_DATOS=<folder>        # Windows PowerShell: $env:TESIS_DRON_DATOS = "<folder>"
```

## Repository structure

```
├── analisis_genero/          Python package with all the analysis logic (one module per pipeline)
├── scripts/
│   ├── 00_datos_sinteticos.py   how the synthetic data were generated (needs the original data; not needed to run)
│   ├── 40_…62_*.py           one script per pipeline (thin wrappers around analisis_genero)
│   └── extraction/           feature extraction from orthomosaics and NIRS spectra (need the raw imagery)
├── data/
│   ├── synthetic/            synthetic plots, UAV features per plot × flight and NIRS spectra per accession
│   └── phylogeny/            genus-level phylogenetic distances from the Smith & Brown (2018) megatree
├── notebooks/                ObjetivoEspecifico1.ipynb: every pipeline with its log, tables and figures
└── tests/                    unit tests
```

Pipeline outputs are written to `results/`, which is not versioned. **To see the outputs without running anything,
open `notebooks/ObjetivoEspecifico1.ipynb`**: it stores the log, main table and figures of every pipeline, run on the
synthetic data. Code comments and console logs are in Spanish (thesis language); see `analisis_genero/README_es.md`
for a module-by-module description. The article figures are produced in English.

## Installation

Python 3.11 or newer (developed with 3.14).

```bash
git clone https://github.com/madiazma/forage-legume-uav-nirs-genus.git
cd forage-legume-uav-nirs-genus
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m unittest discover -s tests
```

`rasterio`, `geopandas` and `scikit-image` are only needed for `scripts/extraction/` (see `requirements.txt`).

## Running the analysis

Run the notebook from `notebooks/`, or the scripts from the repository root in this order (later pipelines read the
predictions of earlier ones). A full run takes about 45 minutes.

| Script | What it does | Approx. time |
|---|---|---|
| `scripts/40_clasificacion_no_supervisada_genero.py` | k selection, clustering quality, enrichment, one-to-one genus assignment | ~1 min |
| `scripts/41_clasificacion_supervisada_genero.py` | PLS-DA and Random Forest with nested 5 × 5 CV | ~2 min |
| `scripts/42_comparacion_final_genero.py` | unsupervised vs. supervised comparison | < 1 min |
| `scripts/43_robustez_agrupamiento.py` | bootstrap stability (500), silhouette, cluster × flight date | ~4 min |
| `scripts/44_gini_vs_entropia.py` | Random Forest split criterion | ~1 min |
| `scripts/55_filogenia_vs_espectro.py` | phylogenetic vs. spectral distance (Mantel), errors vs. permutation null | ~1 min |
| `scripts/56_linea_base_logistica.py` | multinomial logistic baseline, bootstrap CI, McNemar–Holm | ~3 min |
| `scripts/57_fuentes_variacion.py` | variance partitioning, penalized GAM, multinomial decomposition | ~7 min |
| `scripts/58_sensibilidad_clasificacion.py` | sensitivity scenarios | ~20 min |
| `scripts/59_correccion_lote_fecha.py` | batch (acquisition date) correction before clustering | < 1 min |
| `scripts/60_preprocesamiento_nirs.py` | NIRS preprocessing (SNV, Savitzky–Golay) | ~2 min |
| `scripts/61_metricas_por_conjunto.py` | training / validation / test metrics | ~1 min |
| `scripts/62_figuras_articulo.py` | redraws the article figures from the saved tables (English, Times New Roman) | < 1 min |

Seeds are fixed (`config.SEMILLA = 42`), so the results are reproducible. Every parameter (cross-validation folds,
grids, number of permutations and bootstrap resamples) lives in `analisis_genero/config.py`. Environment variables:
`TESIS_DRON_DATOS` (input folder), `TESIS_DRON_SALIDA` (output folder), `TESIS_DRON_MIN_ACCESIONES` (minimum
accessions per genus, 5 by default as in the article) and `TESIS_DRON_IDIOMA_FIGURAS` (`en`/`es`).

## Where each article result comes from

| Article | File in `results/` | Script |
|---|---|---|
| Table 1 | `40_metricas_particion_optima.csv` | 40 |
| Fig. 2 | `40_seleccion_k.png` | 40 / 62 |
| Fig. 3 | `43_robustez.png` | 43 / 62 |
| Fig. 4 | `43_cluster_vs_fecha.png` | 43 / 62 |
| Table 3 | `59_correccion_lote_fecha.csv` | 59 |
| Table 4 | `40_enriquecimiento_taxonomico_significativo.csv` | 40 |
| Table 5 | `56_tabla_articulo.csv`, `56_metricas_modelos.csv`, `56_comparacion_pareada.csv` | 41, 56 |
| Fig. 5 | `55_matriz_confusion_plsda_nirs.png` | 55 / 62 |
| Table 6, Table S3 | `61_metricas_por_conjunto.xlsx`, `61_resumen_por_conjunto.csv` | 61 |
| Fig. 6 | `57_fuentes_variacion.png` | 57 / 62 |
| Fig. 7 | `58_sensibilidad.png` | 58 / 62 |
| Table S4 | `60_preprocesamiento_nirs.csv` | 60 |
| Fig. S1 | `55_filogenia_vs_espectro.png` | 55 / 62 |
| Fig. S2 | `57_gam_acierto.png` | 57 / 62 |
| Fig. S3 | `55_matriz_confusion_plsda.png`, `55_matriz_confusion_rf.png` | 55 / 62 |

## Citation

If you use this code, please cite the article above and this repository (see `CITATION.cff`).

## License

Code: MIT License (`LICENSE`). Synthetic data in `data/synthetic/`: CC BY 4.0. The phylogenetic distances in
`data/phylogeny/` are derived from the Smith & Brown (2018) megatree.

## Acknowledgments

CIAT collected the field data and provided the UAV imagery. This research was conducted as part of the
*Low-Methane Forages* project funded by the Gates Foundation and the Bezos Earth Fund. Claude (Anthropic) was used
to assist in writing and debugging the analysis code; the authors reviewed all code and results.
