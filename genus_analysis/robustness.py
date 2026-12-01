from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2, chi2_contingency
from sklearn.cluster import KMeans
from sklearn.covariance import EmpiricalCovariance
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_samples

from . import config, data, charts, metrics

PREFIX = "43_"


def _align_clusters(reference: np.ndarray, resample: np.ndarray, k: int) -> np.ndarray:
    table = np.zeros((k, k))
    for r, b in zip(reference, resample):
        table[r, b] += 1
    rows, n_cols = linear_sum_assignment(-table)
    mapping = dict(zip(n_cols, rows))
    return np.array([mapping[b] for b in resample])


def bootstrap_stability(X: np.ndarray, reference: np.ndarray, genus: np.ndarray, k: int,
                          n_iterations: int = config.N_BOOTSTRAP, seed: int = config.SEED,
                          n_init: int = config.N_INIT_KMEANS) -> tuple[np.ndarray, pd.DataFrame]:
    generator = np.random.default_rng(seed)
    n = len(X)
    aris = np.empty(n_iterations)
    count: dict[tuple[int, str], int] = {}
    for i in range(n_iterations):
        sample = generator.integers(0, n, size=n)
        seed_kmeans = int(generator.integers(2**31 - 1))
        labels = KMeans(n_clusters=k, n_init=n_init, random_state=seed_kmeans).fit_predict(X[sample])
        distinct, first = np.unique(sample, return_index=True)
        resample, ref = labels[first], reference[distinct]
        aris[i] = adjusted_rand_score(ref, resample)
        table = metrics.enrichment_fisher(_align_clusters(ref, resample, k), genus[distinct])
        if table.empty:
            continue
        for cluster, g in table.loc[table["significant"], ["cluster", "genus"]].itertuples(index=False):
            count[(int(cluster), g)] = count.get((int(cluster), g), 0) + 1
    persistence = pd.DataFrame([{"cluster": c, "genus": g, "n_iterations_significant": v}
                                 for (c, g), v in count.items()],
                                columns=["cluster", "genus", "n_iterations_significant"])
    return aris, persistence


def summary_ari(aris: np.ndarray) -> dict[str, float]:
    q = np.quantile(aris, [0.025, 0.25, 0.5, 0.75, 0.975])
    return {"ari_p2_5": float(q[0]), "ari_q25": float(q[1]), "ari_median": float(q[2]),
            "ari_q75": float(q[3]), "ari_p97_5": float(q[4]), "ari_mean": float(aris.mean())}


def silhouette_and_outliers(X: np.ndarray, labels: np.ndarray,
                       quantile: float = config.THRESHOLD_OUTLIER_MAHALANOBIS) -> tuple[pd.DataFrame, float]:
    silhouette = silhouette_samples(X, labels)
    d2 = np.empty(len(X))
    for cluster in np.unique(labels):
        belongs = labels == cluster
        d2[belongs] = EmpiricalCovariance().fit(X[belongs]).mahalanobis(X[belongs])
    threshold = float(chi2.ppf(quantile, df=X.shape[1]))
    table = pd.DataFrame({"cluster": labels + 1, "silhouette_individual": silhouette, "silhouette_negative": silhouette < 0,
                          "distance_mahalanobis2": d2, "outlier_mahalanobis": d2 > threshold})
    return table, threshold


def cramers_v_corrected(table: np.ndarray) -> float:
    table = np.asarray(table, dtype=float)
    if min(table.shape) < 2:
        return float("nan")
    n = table.sum()
    phi2 = chi2_contingency(table, correction=False)[0] / n
    rows, n_cols = table.shape
    phi2_corrected = max(0.0, phi2 - ((n_cols - 1) * (rows - 1)) / (n - 1))
    rows_c = rows - ((rows - 1) ** 2) / (n - 1)
    columnas_c = n_cols - ((n_cols - 1) ** 2) / (n - 1)
    denominator = min(columnas_c - 1, rows_c - 1)
    return float(np.sqrt(phi2_corrected / denominator)) if denominator > 0 else float("nan")


def confusion_temporal(labels: np.ndarray, dates: np.ndarray) -> tuple[dict[str, float], pd.DataFrame]:
    dates = np.asarray(dates, dtype=object)
    table = pd.crosstab(pd.Series(labels + 1, name="cluster"), pd.Series(dates, name="flight_date"))
    chi2_value, p, degrees, _ = chi2_contingency(table.to_numpy(), correction=False)
    two_dates = pd.Series(dates).value_counts().index[:2]
    mask = pd.Series(dates).isin(two_dates).to_numpy()
    table_two = pd.crosstab(labels[mask], dates[mask])
    return ({"n_dates": int(table.shape[1]), "chi2": float(chi2_value), "dof": int(degrees), "p_chi2": float(p),
             "cramers_v": cramers_v_corrected(table.to_numpy()),
             "ari_cluster_date": float(adjusted_rand_score(dates, labels)),
             "ami_cluster_date": float(adjusted_mutual_info_score(dates, labels)),
             "ari_two_dates_dominant": float(adjusted_rand_score(dates[mask], labels[mask])),
             "cramers_v_two_dates": cramers_v_corrected(table_two.to_numpy())}, table)


def _save(table: pd.DataFrame, folder: Path, name: str) -> None:
    table.to_csv(folder / f"{PREFIX}{name}.csv", index=False, encoding="utf-8-sig")


def execute(output: str | Path | None = None, verbose: bool = False) -> dict[str, pd.DataFrame]:
    folder = data.ensure_output_folder(output)
    print("Loading data and building the three approaches...", flush=True)
    approaches = data.load_approach_data(verbose=verbose)
    flight_date = data.load_flight_date()

    summaries, iterations, persistences, per_accession, contingencies = [], [], [], [], {}
    aris_per_approach, silhouettes_per_approach = {}, {}
    for approach in config.APPROACHES:
        d = approaches[approach.key]
        k = metrics.k_optimal(metrics.select_k(d.X_pca), config.K_MAX_ANALYSIS)
        reference, _ = metrics.make_partition(d.X_pca, k)
        print(f"\n[{approach.name_short}] k* = {k}: bootstrap of {config.N_BOOTSTRAP} iterations...", flush=True)

        aris, count = bootstrap_stability(d.X_pca, reference, d.genus, k)
        aris_per_approach[approach.key] = aris
        iterations.append(pd.DataFrame({"approach": approach.key, "iteration": np.arange(1, len(aris) + 1),
                                         "ari": aris}))

        fisher = metrics.enrichment_fisher(reference, d.genus)
        significant_set = fisher[fisher["significant"]].merge(count, on=["cluster", "genus"], how="left")
        significant_set["n_iterations_significant"] = significant_set["n_iterations_significant"].fillna(0).astype(int)
        significant_set["pct_iterations_significant"] = 100 * significant_set["n_iterations_significant"] / config.N_BOOTSTRAP
        significant_set["cluster"] += 1
        persistences.append(significant_set.assign(approach=approach.key, k=k))

        table_accessions, threshold = silhouette_and_outliers(d.X_pca, reference)
        silhouettes_per_approach[approach.key] = table_accessions["silhouette_individual"].to_numpy()
        per_accession.append(table_accessions.assign(approach=approach.key, accession=d.accessions.to_numpy()))

        dates = flight_date.reindex(d.accessions).to_numpy()
        temporal, contingency = confusion_temporal(reference, dates)
        contingencies[approach.key] = (contingency, temporal["cramers_v"])

        summaries.append({
            "approach": approach.key, "k": k, "n_accessions": len(d.accessions), "n_iterations_bootstrap": config.N_BOOTSTRAP,
            **summary_ari(aris),
            "n_silhouette_negative": int(table_accessions["silhouette_negative"].sum()),
            "pct_silhouette_negative": float(100 * table_accessions["silhouette_negative"].mean()),
            "n_outliers_mahalanobis": int(table_accessions["outlier_mahalanobis"].sum()),
            "threshold_mahalanobis2": threshold, **temporal,
            "n_pairs_enriched": len(significant_set),
            "persistence_median_pct": float(significant_set["pct_iterations_significant"].median())
            if len(significant_set) else float("nan"),
        })
        r = summaries[-1]
        print(f"  ARI bootstrap: median {r['ari_median']:.3f} (IQR {r['ari_q25']:.3f}-{r['ari_q75']:.3f}) | "
              f"negative silhouette: {r['n_silhouette_negative']} ({r['pct_silhouette_negative']:.1f} %) | "
              f"outliers: {r['n_outliers_mahalanobis']} | Cramér’s V with flight date: {r['cramers_v']:.3f}",
              flush=True)

    summary = pd.DataFrame(summaries)
    persistence = pd.concat(persistences, ignore_index=True)
    _save(summary, folder, "summary_robustness")
    _save(pd.concat(iterations, ignore_index=True), folder, "bootstrap_stability_ari")
    _save(persistence, folder, "persistence_enriched_genera")
    _save(pd.concat(per_accession, ignore_index=True), folder, "silhouette_and_outliers_per_accession")
    _save(pd.concat([c.reset_index().melt(id_vars="cluster", var_name="flight_date", value_name="n_accessions")
                        .assign(approach=key) for key, (c, _) in contingencies.items()], ignore_index=True),
             folder, "contingency_cluster_date")

    print("\nFigures...", flush=True)
    charts.figure_robustness(aris_per_approach, silhouettes_per_approach, persistence, folder / f"{PREFIX}robustness")
    charts.figure_cluster_date(contingencies, folder / f"{PREFIX}cluster_vs_date")
    print(f"\nDone. Results in: {folder}", flush=True)
    return {"summary": summary, "persistence": persistence}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline 43: clustering robustness.")
    parser.add_argument("--output", default=None, help="Output folder (default config.OUTPUT_FOLDER).")
    parser.add_argument("--verbose", action="store_true", help="Print the data loading summary.")
    arguments = parser.parse_args(argv)
    execute(arguments.output, arguments.verbose)


if __name__ == "__main__":
    main()
