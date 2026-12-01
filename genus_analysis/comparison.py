from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from . import config, data, charts

PREFIX = "42_"
METHODS = (
    ("unsupervised", "Unsupervised\n(k = no. of genera, 1-to-1)"),
    ("plsda", "Supervised:\nPLS-DA (nested CV)"),
    ("rf", "Supervised:\nRandom Forest (CV)"),
)
NAME_METHOD_EN = {
    "unsupervised": "Unsupervised (k = no. of genera, 1-to-1 assignment)",
    "plsda": "Supervised: PLS-DA (nested CV)",
    "rf": "Supervised: Random Forest (CV)",
}


def _read(folder: Path, name: str) -> pd.DataFrame:
    path = folder / name
    if not path.exists():
        raise FileNotFoundError(f"Missing '{path.name}' in {folder}. Run pipelines 40 and 41 first.")
    return pd.read_csv(path, encoding="utf-8-sig")


def _agreement(true: pd.Series, predicted: pd.Series) -> tuple[float, float]:
    true, predicted = true.astype(str).to_numpy(), predicted.fillna("unassigned").astype(str).to_numpy()
    return float(adjusted_rand_score(true, predicted)), float(normalized_mutual_info_score(true, predicted))


def execute(output: str | Path | None = None) -> dict[str, pd.DataFrame]:
    folder = data.ensure_output_folder(output)
    m40 = _read(folder, "40_metrics_assignment_genus.csv")
    m41 = _read(folder, "41_metrics_supervised_classification.csv")
    p40 = _read(folder, "40_predictions_per_accession.csv")
    p41 = _read(folder, "41_predictions_per_accession.csv")
    r40 = _read(folder, "40_recall_per_genus.csv")
    r41 = _read(folder, "41_recall_per_genus.csv")
    optimal = _read(folder, "40_metrics_optimal_partition.csv")
    fisher = _read(folder, "40_taxonomic_enrichment.csv")

    unsup = m40[(m40["algorithm"] == "kmeans") & (m40["level_k"] == "min5")].assign(method="unsupervised")
    sup = m41.rename(columns={"model": "method"})
    common_items = ["method", "approach", "n_accessions", "n_genera", "n_hits", "accuracy", "balanced_accuracy",
               "n_genera_with_any_accuracy", "baseline_majority", "baseline_chance_proportional"]
    summary = pd.concat([unsup[common_items + ["accuracy_null_p95", "p_permutation"]],
                         sup[common_items]], ignore_index=True)
    ari_nmi = []
    for method, approach in summary[["method", "approach"]].itertuples(index=False):
        if method == "unsupervised":
            true, predicted = p40["true_genus"], p40[f"assigned_genus_{approach}"]
        else:
            true, predicted = p41["true_genus"], p41[f"{method}_{approach}"]
        valid_mask = predicted.notna() | (method == "unsupervised")
        ari, nmi = _agreement(true[valid_mask], predicted[valid_mask])
        ari_nmi.append({"ari_predicted_genus_vs_true": ari, "nmi_predicted_genus_vs_true": nmi})
    summary = pd.concat([summary, pd.DataFrame(ari_nmi)], axis=1)
    order_method = {key: i for i, (key, _) in enumerate(METHODS)}
    order_approach = {e.key: i for i, e in enumerate(config.APPROACHES)}
    summary = summary.sort_values(["method", "approach"], key=lambda c: c.map({**order_method, **order_approach}),
                                  ignore_index=True)
    summary.to_csv(folder / f"{PREFIX}table_comparison.csv", index=False, encoding="utf-8-sig")

    n_sig = (fisher[fisher["significant"]].groupby("approach").size().rename("n_pairs_enriched"))
    n_cmp = fisher.groupby("approach").size().rename("n_comparisons_fisher")
    table_31 = optimal.merge(n_sig, on="approach", how="left").merge(n_cmp, on="approach", how="left")
    table_31["n_pairs_enriched"] = table_31["n_pairs_enriched"].fillna(0).astype(int)
    table_31.to_csv(folder / f"{PREFIX}table_31_extended.csv", index=False, encoding="utf-8-sig")

    r_unsup = r40[(r40["algorithm"] == "kmeans") & (r40["level_k"] == "min5")].assign(method="unsupervised")
    long = pd.concat([r_unsup[["method", "approach", "genus", "n_accessions", "recall"]],
                       r41.rename(columns={"model": "method"})[["method", "approach", "genus", "n_accessions", "recall"]]])
    long["col_i"] = long["method"] + "|" + long["approach"]
    width = long.pivot(index="genus", columns="col_i", values="recall")
    n_genus = long.drop_duplicates("genus").set_index("genus")["n_accessions"]
    recall_genera = width.join(n_genus.rename("n_accessions"))
    recall_genera = recall_genera.sort_values("n_accessions", ascending=False)
    recall_genera.reset_index().to_csv(folder / f"{PREFIX}recall_per_genus_all_items.csv", index=False,
                                        encoding="utf-8-sig")

    names_approach = {e.key: e.name_short for e in config.APPROACHES}
    article = pd.DataFrame({
        "Approach": summary["approach"].map(names_approach),
        "Method": summary["method"].map(NAME_METHOD_EN),
        "Accessions correctly assigned (n)": summary["n_hits"],
        "Accuracy (%)": (summary["accuracy"] * 100).round(1),
        "Balanced accuracy (%)": (summary["balanced_accuracy"] * 100).round(1),
        "Majority-genus baseline (%)": (summary["baseline_majority"] * 100).round(1),
        "Chance p95, permutation (%)": (summary["accuracy_null_p95"] * 100).round(1),
        "ARI vs. genus": summary["ari_predicted_genus_vs_true"].round(3),
        "NMI vs. genus": summary["nmi_predicted_genus_vs_true"].round(3),
        "Genera with >= 1 hit": summary["n_genera_with_any_accuracy"],
    })
    article.to_csv(folder / f"{PREFIX}table_article.csv", index=False, encoding="utf-8-sig")

    recall_15 = recall_genera[recall_genera["n_accessions"] >= config.MIN_ACCESSIONS_GENUS]
    n_cols = [(key, e.key) for key, _ in METHODS for e in config.APPROACHES]
    charts.figure_comparison(summary, METHODS, recall_15, n_cols, folder / f"{PREFIX}comparison_methods")

    print(article.to_string(index=False))
    print(f"\nDone. Results in: {folder}", flush=True)
    return {"comparison": summary, "table_31": table_31, "recall_genera": recall_genera}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline 42: unsupervised vs. supervised comparison.")
    parser.add_argument("--output", default=None, help="Output folder (default config.OUTPUT_FOLDER).")
    execute(parser.parse_args(argv).output)


if __name__ == "__main__":
    main()
