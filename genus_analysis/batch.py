from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from . import config, data, charts, metrics, robustness

PREFIX = "59_"


def correct_per_batch(X: np.ndarray, batch: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float).copy()
    batch = np.asarray(batch)
    for value in pd.unique(batch):
        rows = batch == value
        mean, sd = X[rows].mean(axis=0), X[rows].std(axis=0)
        sd[sd == 0] = 1.0
        X[rows] = (X[rows] - mean) / sd
    return X


def _pca(X: np.ndarray, variance: float) -> np.ndarray:
    return PCA(n_components=variance, random_state=config.SEED).fit_transform(X)


def spaces(approaches: dict, flight: pd.Series, sampling: pd.Series) -> dict[tuple[str, str], tuple[np.ndarray, pd.Index]]:
    uav, nirs, comb = approaches["uav"], approaches["nirs"], approaches["combined"]
    output = {(e, "uncorrected"): (approaches[e].X_pca, approaches[e].accessions) for e in ("uav", "nirs", "combined")}
    output[("uav", "corrected")] = (
        _pca(correct_per_batch(uav.blocks[0], flight.reindex(uav.accessions).to_numpy()), config.VARIANCE_PCA["uav"]),
        uav.accessions)
    nirs_std = StandardScaler().fit_transform(nirs.blocks[0])
    output[("nirs", "corrected")] = (
        _pca(correct_per_batch(nirs_std, sampling.reindex(nirs.accessions).to_numpy()), config.VARIANCE_PCA["nirs"]),
        nirs.accessions)
    acc = comb.accessions
    b_uav = correct_per_batch(comb.blocks[0], flight.reindex(acc).to_numpy())
    b_nirs = correct_per_batch(StandardScaler().fit_transform(comb.blocks[1]), sampling.reindex(acc).to_numpy())
    blocks = np.hstack([StandardScaler().fit_transform(_pca(b_uav, config.VARIANCE_PCA["uav"])),
                         StandardScaler().fit_transform(_pca(b_nirs, config.VARIANCE_PCA["nirs"]))])
    output[("combined", "corrected")] = (_pca(blocks, config.VARIANCE_PCA["combined"]), acc)
    return output


def evaluate(X: np.ndarray, genus: np.ndarray, dates: np.ndarray) -> dict:
    table_k = metrics.select_k(X, k_max=config.K_MAX_ANALYSIS)
    k = metrics.k_optimal(table_k, config.K_MAX_ANALYSIS)
    km, ward = metrics.make_partition(X, k)
    row = {"k_optimal": k, "n_pcs": X.shape[1], **metrics.metrics_internal(X, km, ward),
            **metrics.metrics_vs_genus(X, km, genus)}
    row["pairs_enriched_fdr"] = int(metrics.enrichment_fisher(km, genus)["significant"].sum())
    temporal, _ = robustness.confusion_temporal(km, dates)
    row.update({"cramers_v_date": temporal["cramers_v"], "ari_cluster_date": temporal["ari_cluster_date"]})
    k_genus = int((pd.Series(genus).value_counts() >= config.MIN_ACCESSIONS_GENUS).sum())
    km_g, _ = metrics.make_partition(X, k_genus)
    perm = metrics.permutation_test_assignment(km_g, genus)
    row.update({"k_level_genus": k_genus, "accuracy_1a1": perm["accuracy_observed"],
                 "accuracy_chance_p95": perm["accuracy_null_p95"], "p_permutation": perm["p_permutation"]})
    return row


def execute(output: str | Path | None = None, verbose: bool = False) -> pd.DataFrame:
    folder = data.ensure_output_folder(output)
    print("Loading data and building the three approaches...", flush=True)
    approaches = data.load_approach_data(verbose=verbose)
    flight = data.load_flight_date()
    sampling = data.load_covariates()["sampling_date"].dt.strftime("%Y-%m-%d")
    print("\nClustering uncorrected and batch-corrected (date)...", flush=True)
    rows = []
    for (approach, version), (X, acc) in spaces(approaches, flight, sampling).items():
        row = {"approach": approach, "version": version,
                **evaluate(X, approaches[approach].genus, flight.reindex(acc).to_numpy())}
        rows.append(row)
        print(f"  {approach:10s} {version:13s} k*={row['k_optimal']}  silhouette={row['silhouette']:.3f}  "
              f"V(date)={row['cramers_v_date']:.3f}  ARI(genus)={row['ari_vs_genus']:.3f}  "
              f"NMI(genus)={row['nmi_vs_genus']:.3f}  Fisher pairs={row['pairs_enriched_fdr']}  "
              f"1-to-1={row['accuracy_1a1']:.1%} (chance p95 {row['accuracy_chance_p95']:.1%}, p={row['p_permutation']:.3f})",
              flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(folder / f"{PREFIX}batch_date_correction.csv", index=False, encoding="utf-8-sig")
    charts.figure_correction_batch(table, folder / f"{PREFIX}batch_date_correction")
    print(f"\nDone. Results in: {folder}", flush=True)
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline 59: batch (acquisition date) correction before clustering.")
    parser.add_argument("--output", default=None, help="Output folder (default config.OUTPUT_FOLDER).")
    parser.add_argument("--verbose", action="store_true", help="Print the data loading summary.")
    arguments = parser.parse_args(argv)
    execute(arguments.output, arguments.verbose)


if __name__ == "__main__":
    main()
