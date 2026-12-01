from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import config, data, charts, metrics

PREFIX = "40_"
ALGORITHMS = ("kmeans", "ward")


def _save(table: pd.DataFrame, folder: Path, name: str) -> None:
    table.to_csv(folder / f"{PREFIX}{name}.csv", index=False, encoding="utf-8-sig")


def _optimal_partition(approaches: dict[str, data.DataApproach]):
    tables_k, k_chosen, rows_metrics, rows_enrichment, labels_per_approach = {}, {}, [], [], {}
    for approach in config.APPROACHES:
        d = approaches[approach.key]
        table_k = metrics.select_k(d.X_pca)
        k = metrics.k_optimal(table_k, config.K_MAX_ANALYSIS)
        k_article = metrics.k_optimal(table_k, config.K_MAX_EXPLORED)
        labels_kmeans, labels_ward = metrics.make_partition(d.X_pca, k)

        tables_k[approach.key] = table_k.assign(approach=approach.key, selected=table_k["k"] == k)
        k_chosen[approach.key] = k
        labels_per_approach[approach.key] = labels_kmeans
        if k_article != k:
            print(f"  WARNING [{approach.name_short}]: with k = 2..{config.K_MAX_EXPLORED} (range stated in the "
                  f"article) k* would be {k_article}, not {k} (range 2..{config.K_MAX_ANALYSIS}).")

        rows_metrics.append({
            "approach": approach.key, "n_accessions": len(d.accessions),
            "n_variables_inputs": d.n_variables_inputs, "n_components_pca": d.X_pca.shape[1],
            "explained_variance_pca": d.explained_variance_pca, "k_optimal": k,
            "k_optimal_span_article_2_10": k_article,
            **metrics.metrics_internal(d.X_pca, labels_kmeans, labels_ward),
            **metrics.metrics_vs_genus(d.X_pca, labels_kmeans, d.genus),
        })

        fisher = metrics.enrichment_fisher(labels_kmeans, d.genus)
        fisher["cluster"] += 1
        rows_enrichment.append(fisher.assign(approach=approach.key, k=k))
    return (pd.concat(tables_k.values(), ignore_index=True), k_chosen, pd.DataFrame(rows_metrics),
            pd.concat(rows_enrichment, ignore_index=True), labels_per_approach)


def _level_genus(approaches: dict[str, data.DataApproach], verbose: bool):
    rows_metrics, rows_recall, rows_conf, rows_assignment = [], [], [], []
    predictions_mapping: dict[str, pd.Series] = {}
    k_mapping: dict[str, int] = {}
    for approach in config.APPROACHES:
        d = approaches[approach.key]
        count = pd.Series(d.genus).value_counts()
        levels = {"min5": int((count >= config.MIN_ACCESSIONS_GENUS).sum()), "all_items": int(len(count))}
        for level, k in levels.items():
            for algorithm in ALGORITHMS:
                kmeans, ward = metrics.make_partition(d.X_pca, k)
                labels = kmeans if algorithm == "kmeans" else ward
                assignment, predicted, table = metrics.assign_genus_to_clusters(labels, d.genus)
                permutation = metrics.permutation_test_assignment(labels, d.genus)
                agreement = metrics.metrics_vs_genus(d.X_pca, labels, d.genus)
                summary = metrics.summary_classification(d.genus, predicted)
                rows_metrics.append({
                    "approach": approach.key, "algorithm": algorithm, "level_k": level, "k": k,
                    "n_genera_named": len(assignment),
                    **summary, **{c: permutation[c] for c in ("accuracy_null_mean", "accuracy_null_p95", "p_permutation")},
                    "ari_vs_genus": agreement["ari_vs_genus"], "nmi_vs_genus": agreement["nmi_vs_genus"],
                })
                key = {"approach": approach.key, "algorithm": algorithm, "level_k": level, "k": k}
                rows_recall.append(metrics.recall_per_genus(d.genus, predicted).assign(**key))
                rows_conf.append(metrics.confusions(d.genus, predicted).assign(**key))
                rows_assignment.append(pd.DataFrame(
                    [{**key, "cluster": int(c) + 1, "assigned_genus": g, "n_cluster": int(table.loc[c].sum()),
                      "n_genus_in_cluster": int(table.loc[c, g]), "N_total_genus": int(table[g].sum())}
                     for c, g in assignment.items()]))
                if verbose:
                    print(f"  {approach.name_short:9s} {algorithm:6s} k={k:2d} ({level:5s}): accuracy "
                          f"{summary['accuracy'] * 100:5.1f} %  |  chance p95 {permutation['accuracy_null_p95'] * 100:5.1f} %"
                          f"  |  p = {permutation['p_permutation']:.3f}")
                if algorithm == "kmeans" and level == "min5":
                    predictions_mapping[approach.key] = pd.Series(predicted, index=d.accessions, name="predicted")
                    k_mapping[approach.key] = k
    return (pd.DataFrame(rows_metrics), pd.concat(rows_recall, ignore_index=True),
            pd.concat(rows_conf, ignore_index=True), pd.concat(rows_assignment, ignore_index=True),
            predictions_mapping, k_mapping)


def execute(output: str | Path | None = None, verbose: bool = False) -> dict[str, pd.DataFrame]:
    folder = data.ensure_output_folder(output)
    print("Loading data and building the three approaches...", flush=True)
    approaches = data.load_approach_data(verbose=verbose)
    coordinates = data.load_coordinates()
    style = charts.style_per_genus(coordinates["genus"].dropna().unique())

    print("\n[1/3] k selection and external validity at the optimal k...", flush=True)
    table_k, k_chosen, table_optimal, enrichment, labels = _optimal_partition(approaches)
    _save(table_k, folder, "k_selection")
    _save(table_optimal, folder, "metrics_optimal_partition")
    _save(enrichment, folder, "taxonomic_enrichment")
    significant_set = enrichment[enrichment["significant"]]
    _save(significant_set, folder, "taxonomic_enrichment_significant")
    print(table_optimal[["approach", "k_optimal", "silhouette", "ari_vs_genus", "nmi_vs_genus", "silhouette_vs_genus"]]
          .round(3).to_string(index=False))
    print(f"  Fisher enrichment: {len(enrichment)} comparisons evaluated, "
          f"{len(significant_set)} significant (FDR < {config.ALPHA}).")

    print("\n[2/3] Genus level (cluster -> genus, with permutation test)...", flush=True)
    metrics_genus, recall, conf, assignment, predictions, k_mapping = _level_genus(approaches, verbose=True)
    _save(metrics_genus, folder, "metrics_assignment_genus")
    _save(recall, folder, "recall_per_genus")
    _save(conf, folder, "confusions")
    _save(assignment, folder, "assignment_genus_per_cluster")

    n_cols = pd.DataFrame(index=coordinates.index)
    n_cols["true_genus"] = coordinates["genus"]
    for approach in config.APPROACHES:
        d = approaches[approach.key]
        n_cols.loc[d.accessions, f"cluster_k_optimal_{approach.key}"] = labels[approach.key] + 1
        n_cols.loc[d.accessions, f"assigned_genus_{approach.key}"] = predictions[approach.key].to_numpy()
    n_cols.index.name = "accession"
    _save(n_cols.reset_index(), folder, "predictions_per_accession")

    print("\n[3/3] Figures...", flush=True)
    charts.figure_k_selection({e.key: table_k[table_k["approach"] == e.key] for e in config.APPROACHES},
                                k_chosen, folder / f"{PREFIX}k_selection")
    panels = [(f"Genus assigned to unsupervised clusters — {e.name} (k = {k_mapping[e.key]})",
                predictions[e.key]) for e in config.APPROACHES]
    charts.figure_maps_genus(coordinates, panels, style,
                                 "Batch O3 — genus assigned to unsupervised clusters (k-means, one-to-one assignment)",
                                 folder / f"{PREFIX}mapping_assigned_genus", label_accuracy="Matches")
    row_recall = recall[(recall["algorithm"] == "kmeans") & (recall["level_k"] == "min5")]
    width = row_recall.pivot(index="genus", columns="approach", values="recall")
    table_recall = (row_recall[row_recall["approach"] == "uav"][["genus", "n_accessions"]]
                    .merge(width.add_prefix("recall_").reset_index(), on="genus"))
    charts.figure_recall(table_recall, config.APPROACHES, "Genus recovered by unsupervised clusters (k = "
                           f"{k_mapping['uav']}, per genus)", folder / f"{PREFIX}recall_per_genus")
    print(f"\nDone. Results in: {folder}", flush=True)
    return {"metrics_optimal_partition": table_optimal, "metrics_assignment_genus": metrics_genus,
            "enrichment": enrichment}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline 40: unsupervised genus classification.")
    parser.add_argument("--output", default=None, help="Output folder (default config.OUTPUT_FOLDER).")
    parser.add_argument("--verbose", action="store_true", help="Print the data loading summary.")
    arguments = parser.parse_args(argv)
    execute(arguments.output, arguments.verbose)


if __name__ == "__main__":
    main()
