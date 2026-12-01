from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from . import config


@dataclass
class DataApproach:

    key: str
    accessions: pd.Index
    genus: np.ndarray
    blocks: list[np.ndarray]
    names_blocks: list[list[str]]
    X_pca: np.ndarray
    explained_variance_pca: float
    n_variables_inputs: int = field(init=False)

    def __post_init__(self) -> None:
        self.n_variables_inputs = int(sum(b.shape[1] for b in self.blocks))

    @property
    def names_variables(self) -> list[str]:
        return [name for block in self.names_blocks for name in block]


def _pca(X: np.ndarray, variance: float) -> tuple[np.ndarray, float]:
    model = PCA(n_components=variance, random_state=config.SEED)
    components = model.fit_transform(X)
    return components, float(model.explained_variance_ratio_.sum())


@lru_cache(maxsize=1)
def load_plots() -> pd.DataFrame:
    table = pd.read_csv(config.PATH_PLOTS, dtype={"plot_no": str})
    for col_i in ("sowing_date", "flowering_date", "sampling_date"):
        table[col_i] = pd.to_datetime(table[col_i], errors="coerce")
    return table


@lru_cache(maxsize=1)
def _uav_plot_flight() -> pd.DataFrame:
    table = pd.read_csv(config.PATH_UAV, dtype={"plot_no": str, "flight_date": str})
    return table.merge(load_plots()[["plot_no", "accession"]], on="plot_no", how="inner").copy()


def load_uav_plot_flight() -> pd.DataFrame:
    return _uav_plot_flight().copy()


def variables_uav(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c not in ("plot_no", "flight_date", "accession")]


@lru_cache(maxsize=1)
def _nirs() -> pd.DataFrame:
    table = pd.read_csv(config.PATH_NIRS).set_index("accession")
    table.index = table.index.astype(int)
    return table


@lru_cache(maxsize=1)
def _coordinates_complete() -> pd.DataFrame:
    table = load_plots().dropna(subset=["field_row", "cell"])
    return table.groupby("accession").first()[["genus", "field_row", "cell"]]


@lru_cache(maxsize=1)
def accessions_included() -> frozenset[int] | None:
    if config.MIN_ACCESSIONS_INCLUDE <= 1:
        return None
    accessions = _nirs().index.to_series()
    genus = _coordinates_complete()["genus"].reindex(accessions)
    size = genus.map(genus.value_counts())
    return frozenset(accessions[(size >= config.MIN_ACCESSIONS_INCLUDE).to_numpy()])


def filter_accessions(table: pd.DataFrame, col_i: str | None = None) -> pd.DataFrame:
    included = accessions_included()
    if included is None:
        return table
    keys = table.index if col_i is None else table[col_i]
    return table[np.isin(np.asarray(keys, dtype=int), list(included))]


def load_coordinates() -> pd.DataFrame:
    return filter_accessions(_coordinates_complete()).copy()


FUNCTIONAL_GROUP = {"Herbaceous": "herbaceous", "Climber": "climber", "Shrub": "shrub"}


def load_covariates() -> pd.DataFrame:
    groups = load_plots().groupby("accession")
    table = pd.DataFrame({
        "sampling_date": groups["sampling_date"].median(),
        "sowing_date": groups["sowing_date"].median(),
        "days_to_flowering": groups["days_to_flowering"].mean(),
        "flowering_date": groups["flowering_date"].apply(lambda s: s.dropna().mean() if s.notna().any()
                                                           else pd.NaT),
        "functional_group": groups["plant_type"].agg(lambda s: s.dropna().mode().iloc[0]).map(FUNCTIONAL_GROUP),
        "habit": groups["habit"].agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else pd.NA),
        "species": groups.apply(lambda g: f"{g['genus'].iloc[0]} {g['species'].iloc[0]}", include_groups=False),
    })
    table["sampling_day"] = (table["sampling_date"] - table["sampling_date"].min()).dt.days
    table["days_since_flowering"] = (table["sampling_date"] - table["flowering_date"]).dt.days
    table = filter_accessions(table).join(load_coordinates()["genus"])
    table["n_genus"] = table.groupby("genus")["genus"].transform("size")
    table.index.name = "accession"
    return table


@lru_cache(maxsize=1)
def matching_temporal() -> pd.DataFrame:
    plots = load_plots()
    valid = plots[(plots["nirs_sample"] == 1) & plots["sampling_date"].notna()]
    date = valid.groupby("accession")["sampling_date"].median()
    flights = pd.to_datetime(list(config.DATES_FLIGHT))
    days = np.abs((flights.to_numpy()[None, :] - date.to_numpy()[:, None]) / np.timedelta64(1, "D"))
    nearest = days.argmin(axis=1)
    return pd.DataFrame({"nearest_flight": flights[nearest].strftime("%Y-%m-%d"),
                         "days_difference": days[np.arange(len(date)), nearest]},
                        index=pd.Index(date.index.astype(int), name="accession"))


def load_flight_date() -> pd.Series:
    return filter_accessions(matching_temporal())["nearest_flight"].rename("flight_date")


def matched_uav_table() -> pd.DataFrame:
    uav = _uav_plot_flight()
    n_cols = variables_uav(uav)
    aggregated = uav.groupby(["accession", "flight_date"])[n_cols].mean().reset_index()
    emp = matching_temporal().reset_index()
    table = aggregated.merge(emp[["accession", "nearest_flight"]], left_on=["accession", "flight_date"],
                           right_on=["accession", "nearest_flight"], how="inner")
    table = table.set_index("accession")[n_cols]
    table.index = pd.Index(table.index.astype(int), name="accession")
    return table


SPECTRAL_INDICES = ("NDVI", "NDRE", "GNDVI", "NDREI", "ExG", "ExR", "ExGR", "MGRVI")
TEXTURES_CORE = ("mean", "std", "skewness", "kurtosis", "contrast", "asm", "correlation")
THRESHOLD_NAN_COLUMN = 0.30
THRESHOLD_VIF = 10


def reduce_variables_redundant(table: pd.DataFrame) -> pd.DataFrame:
    keep = []
    for col in table.columns:
        if col in SPECTRAL_INDICES:
            continue
        if any(col.startswith(f"{idx}_") for idx in SPECTRAL_INDICES):
            if col.split("_", 1)[1] in TEXTURES_CORE:
                keep.append(col)
        else:
            keep.append(col)
    return table[keep]


def clean_and_standardize(table: pd.DataFrame) -> pd.DataFrame:
    table = table.loc[:, table.isna().mean() <= THRESHOLD_NAN_COLUMN]
    table = table.fillna(table.median())
    table = table.loc[:, table.std() > 1e-10]
    return pd.DataFrame(StandardScaler().fit_transform(table), columns=table.columns, index=table.index)


def filter_vif(X: pd.DataFrame, threshold: float = THRESHOLD_VIF) -> pd.DataFrame:
    X = X.copy()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        while X.shape[1] > 1:
            vifs = pd.Series([variance_inflation_factor(X.values, i) for i in range(X.shape[1])], index=X.columns)
            if vifs.max() <= threshold:
                break
            X = X.drop(columns=[vifs.idxmax()])
    return X


def _select_uav(table_uav: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    filtered = filter_vif(clean_and_standardize(reduce_variables_redundant(table_uav)))
    return filtered.to_numpy(dtype=float), [str(c) for c in filtered.columns]


def load_approach_data(verbose: bool = False) -> dict[str, DataApproach]:
    coordinates = load_coordinates()

    table_uav = filter_accessions(matched_uav_table())
    idx_uav = table_uav.index
    variables_uav_, names_uav = _select_uav(table_uav)

    table_nirs = filter_accessions(_nirs())
    bands = [c for c in table_nirs.columns if str(c).isdigit()]
    variables_nirs = table_nirs[bands].to_numpy(dtype=float)

    common_items = idx_uav.intersection(table_nirs.index)
    uav_common, names_uav_common = _select_uav(table_uav.loc[common_items])
    nirs_common = table_nirs.loc[common_items, bands].to_numpy(dtype=float)
    if verbose:
        emp = load_flight_date()
        print(f"Accessions: UAV {len(idx_uav)}, NIRS {len(table_nirs)}, common {len(common_items)}; "
              f"{len(names_uav)} UAV variables after VIF")
        print("Accessions per assigned UAV flight:", emp.value_counts().sort_index().to_dict())

    def genus_of(accessions: pd.Index) -> np.ndarray:
        return coordinates["genus"].reindex(accessions).to_numpy(dtype=object)

    pca_uav, var_uav = _pca(variables_uav_, config.VARIANCE_PCA["uav"])
    pca_nirs, var_nirs = _pca(StandardScaler().fit_transform(variables_nirs), config.VARIANCE_PCA["nirs"])
    comp_uav, _ = _pca(uav_common, config.VARIANCE_PCA["uav"])
    comp_nirs, _ = _pca(StandardScaler().fit_transform(nirs_common), config.VARIANCE_PCA["nirs"])
    balanced = np.hstack([StandardScaler().fit_transform(comp_uav), StandardScaler().fit_transform(comp_nirs)])
    pca_comb, var_comb = _pca(balanced, config.VARIANCE_PCA["combined"])

    names_bands = [str(b) for b in bands]
    return {
        "uav": DataApproach(key="uav", accessions=idx_uav, genus=genus_of(idx_uav),
                            blocks=[variables_uav_], names_blocks=[names_uav],
                            X_pca=pca_uav, explained_variance_pca=var_uav),
        "nirs": DataApproach(key="nirs", accessions=table_nirs.index, genus=genus_of(table_nirs.index),
                             blocks=[variables_nirs], names_blocks=[names_bands],
                             X_pca=pca_nirs, explained_variance_pca=var_nirs),
        "combined": DataApproach(key="combined", accessions=common_items, genus=genus_of(common_items),
                                  blocks=[uav_common, nirs_common],
                                  names_blocks=[names_uav_common, names_bands],
                                  X_pca=pca_comb, explained_variance_pca=var_comb),
    }


def ensure_output_folder(folder: os.PathLike | str | None = None) -> Path:
    path = config.OUTPUT_FOLDER if folder is None else Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    return path
