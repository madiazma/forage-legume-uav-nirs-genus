from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.stats import fisher_exact
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    completeness_score,
    davies_bouldin_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from statsmodels.stats.multitest import multipletests

from . import config

UNASSIGNED = "unassigned"


def select_k(X: np.ndarray, k_max: int = config.K_MAX_EXPLORED, n_init: int = config.N_INIT_KMEANS,
                  seed: int = config.SEED) -> pd.DataFrame:
    rows = []
    for k in range(2, k_max + 1):
        model = KMeans(n_clusters=k, random_state=seed, n_init=n_init).fit(X)
        rows.append({"k": k, "silhouette": silhouette_score(X, model.labels_), "wcss": model.inertia_})
    return pd.DataFrame(rows)


def k_optimal(table_k: pd.DataFrame, k_max: int) -> int:
    candidates = table_k[table_k["k"] <= k_max]
    return int(candidates.loc[candidates["silhouette"].idxmax(), "k"])


def make_partition(X: np.ndarray, k: int, n_init: int = config.N_INIT_KMEANS,
                seed: int = config.SEED) -> tuple[np.ndarray, np.ndarray]:
    kmeans = KMeans(n_clusters=k, random_state=seed, n_init=n_init).fit_predict(X)
    ward = fcluster(linkage(X, method="ward", metric="euclidean"), t=k, criterion="maxclust") - 1
    return kmeans, ward


def metrics_internal(X: np.ndarray, labels_kmeans: np.ndarray, labels_ward: np.ndarray) -> dict[str, float]:
    return {
        "silhouette": float(silhouette_score(X, labels_kmeans)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels_kmeans)),
        "davies_bouldin": float(davies_bouldin_score(X, labels_kmeans)),
        "ari_kmeans_vs_ward": float(adjusted_rand_score(labels_kmeans, labels_ward)),
    }


def metrics_vs_genus(X: np.ndarray, labels: np.ndarray, genus: np.ndarray,
                       min_per_genus: int = config.THRESHOLD_SILHOUETTE_GENUS) -> dict[str, float]:
    curve = pd.Series(genus)
    valid_mask = curve.value_counts()
    valid_mask = valid_mask[valid_mask >= min_per_genus].index
    mask = curve.isin(valid_mask).to_numpy()
    silhouette = (float(silhouette_score(X[mask], genus[mask]))
               if mask.sum() > 3 and len(valid_mask) > 1 else float("nan"))
    return {
        "silhouette_vs_genus": silhouette,
        "ari_vs_genus": float(adjusted_rand_score(genus, labels)),
        "nmi_vs_genus": float(normalized_mutual_info_score(genus, labels)),
        "homogeneity": float(homogeneity_score(genus, labels)),
        "completeness": float(completeness_score(genus, labels)),
        "v_measure": float(v_measure_score(genus, labels)),
    }


def enrichment_fisher(labels: np.ndarray, genus: np.ndarray, alpha: float = config.ALPHA) -> pd.DataFrame:
    labels = np.asarray(labels)
    genus = np.asarray(genus, dtype=object)
    n_total = len(genus)
    count = pd.Series(genus).value_counts()
    rows = []
    for cluster in np.unique(labels):
        in_cluster = labels == cluster
        n_cluster = int(in_cluster.sum())
        for g, n_genus in count.items():
            a = int((in_cluster & (genus == g)).sum())
            if a < 2:
                continue
            table = [[a, n_cluster - a], [int(n_genus) - a, n_total - n_cluster - (int(n_genus) - a)]]
            odds, p = fisher_exact(table, alternative="greater")
            rows.append({"cluster": int(cluster), "genus": g, "n_cluster": a, "N_total": int(n_genus),
                          "odds_ratio": float(odds), "p": float(p)})
    table_result = pd.DataFrame(rows, columns=["cluster", "genus", "n_cluster", "N_total", "odds_ratio", "p"])
    if table_result.empty:
        return table_result.assign(p_fdr=[], significant=[])
    table_result["p_fdr"] = multipletests(table_result["p"], method="fdr_bh")[1]
    table_result["significant"] = table_result["p_fdr"] < alpha
    return table_result


def _contingency(codes_cluster: np.ndarray, codes_genus: np.ndarray, n_clusters: int, n_genera: int) -> np.ndarray:
    flat = np.bincount(codes_cluster * n_genera + codes_genus, minlength=n_clusters * n_genera)
    return flat.reshape(n_clusters, n_genera)


def assign_genus_to_clusters(labels: np.ndarray, genus: np.ndarray):
    table = pd.crosstab(pd.Series(labels, name="cluster"), pd.Series(genus, name="genus"))
    rows, n_cols = linear_sum_assignment(-table.to_numpy())
    assignment = {table.index[i]: table.columns[j] for i, j in zip(rows, n_cols)}
    predicted = np.array([assignment.get(c, UNASSIGNED) for c in labels], dtype=object)
    return assignment, predicted, table


def permutation_test_assignment(labels: np.ndarray, genus: np.ndarray,
                                  n_permutations: int = config.N_PERMUTATIONS,
                                  seed: int = config.SEED) -> dict[str, float]:
    codes_cluster, _ = pd.factorize(pd.Series(labels))
    codes_genus, _ = pd.factorize(pd.Series(genus))
    k, g, n = codes_cluster.max() + 1, codes_genus.max() + 1, len(genus)

    def accuracy(codes: np.ndarray) -> float:
        table = _contingency(codes_cluster, codes, k, g)
        rows, n_cols = linear_sum_assignment(-table)
        return table[rows, n_cols].sum() / n

    observed = accuracy(codes_genus)
    generator = np.random.default_rng(seed)
    null = np.array([accuracy(generator.permutation(codes_genus)) for _ in range(n_permutations)])
    return {
        "accuracy_observed": float(observed),
        "accuracy_null_mean": float(null.mean()),
        "accuracy_null_p95": float(np.quantile(null, 0.95)),
        "p_permutation": float((1 + np.sum(null >= observed)) / (n_permutations + 1)),
    }


def baseline(y: np.ndarray) -> dict[str, float]:
    p = pd.Series(y).value_counts(normalize=True)
    return {"baseline_majority": float(p.max()), "baseline_chance_proportional": float((p ** 2).sum())}


def summary_classification(y_true: np.ndarray, y_predicted: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=object)
    y_predicted = np.asarray(y_predicted, dtype=object)
    accuracy = y_true == y_predicted
    return {
        "n_accessions": int(len(y_true)),
        "n_genera": int(pd.Series(y_true).nunique()),
        "n_hits": int(accuracy.sum()),
        "accuracy": float(accuracy.mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true.astype(str), y_predicted.astype(str))),
        "n_genera_with_any_accuracy": int(pd.Series(y_true[accuracy]).nunique()),
        **baseline(y_true),
    }


def recall_per_genus(y_true: np.ndarray, y_predicted: np.ndarray) -> pd.DataFrame:
    y_true = np.asarray(y_true, dtype=object)
    accuracy = y_true == np.asarray(y_predicted, dtype=object)
    table = (pd.DataFrame({"genus": y_true, "accuracy": accuracy}).groupby("genus")["accuracy"]
             .agg(n_hits="sum", recall="mean").reset_index())
    table.insert(1, "n_accessions", pd.Series(y_true).value_counts().reindex(table["genus"]).to_numpy())
    return table.sort_values(["n_accessions", "genus"], ascending=[False, True], ignore_index=True)


def confusions(y_true: np.ndarray, y_predicted: np.ndarray) -> pd.DataFrame:
    table = pd.DataFrame({"true_genus": np.asarray(y_true, dtype=object),
                          "predicted_genus": np.asarray(y_predicted, dtype=object)})
    return table.value_counts().reset_index(name="n").sort_values("n", ascending=False, ignore_index=True)
