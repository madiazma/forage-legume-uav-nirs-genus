from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, data, phylogeny, variation_sources, charts, sensitivity

FIGURES = {
    "Fig. 2": "40_k_selection", "Fig. 3": "43_robustness", "Fig. 4": "43_cluster_vs_date",
    "Fig. 5": "55_confusion_matrix_plsda_nirs", "Fig. 6": "57_variation_sources", "Fig. 7": "58_sensitivity",
    "Fig. S1": "55_phylogeny_vs_spectrum", "Fig. S2": "57_gam_accuracy",
    "Fig. S3": "55_confusion_matrix_plsda, 55_confusion_matrix_rf",
}


def _read(folder: Path, name: str) -> pd.DataFrame:
    path = folder / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}: run pipeline {name[:2]}.")
    return pd.read_csv(path, encoding="utf-8-sig")


def k_selection(folder: Path) -> None:
    table = _read(folder, "40_k_selection")
    chosen = table[table["selected"]].set_index("approach")["k"].astype(int).to_dict()
    charts.figure_k_selection({e.key: table[table["approach"] == e.key] for e in config.APPROACHES}, chosen,
                                folder / "40_k_selection")


def robustness(folder: Path) -> None:
    aris = _read(folder, "43_bootstrap_stability_ari")
    silhouettes = _read(folder, "43_silhouette_and_outliers_per_accession")
    persistence = _read(folder, "43_persistence_enriched_genera")
    charts.figure_robustness({e.key: aris.loc[aris["approach"] == e.key, "ari"].to_numpy() for e in config.APPROACHES},
                             {e.key: silhouettes.loc[silhouettes["approach"] == e.key, "silhouette_individual"].to_numpy()
                              for e in config.APPROACHES},
                             persistence, folder / "43_robustness")
    contingency = _read(folder, "43_contingency_cluster_date")
    v = _read(folder, "43_summary_robustness").set_index("approach")["cramers_v"]
    tables = {}
    for e in config.APPROACHES:
        sub = contingency[contingency["approach"] == e.key]
        table = sub.pivot(index="cluster", columns="flight_date", values="n_accessions").fillna(0).astype(int)
        tables[e.key] = (table.sort_index().sort_index(axis=1), float(v[e.key]))
    charts.figure_cluster_date(tables, folder / "43_cluster_vs_date")


def confusion_matrices(folder: Path) -> None:
    distances = _read(folder, "55_phylogenetic_distance_genera").set_index("genus")
    D_phylo = distances[list(distances.index)]
    order = phylogeny.phylogenetic_order(D_phylo)
    for method in ("plsda", "rf"):
        panels, n_per_genus = {}, pd.Series(dtype=int)
        for m, approach, true, predicted in phylogeny._read_predictions(folder):
            if m != method:
                continue
            present = predicted.notna()
            r, p = true[present].to_numpy(), predicted[present].to_numpy()
            panels[approach] = (phylogeny.confusion_matrix_percent(r, p, order), float(np.mean(r == p)))
            n_per_genus = pd.Series(r).value_counts()
        if not panels:
            continue
        tribe = phylogeny.CLASSIFICATION["tribe"]
        charts.figure_confusion_matrices(panels, tribe, n_per_genus, method, folder / f"55_confusion_matrix_{method}")
        if method == "plsda" and "nirs" in panels:
            charts.figure_confusion_matrices({"nirs": panels["nirs"]}, tribe, n_per_genus, method,
                                               folder / "55_confusion_matrix_plsda_nirs")


def phylogeny_vs_spectrum(folder: Path) -> None:
    charts.figure_phylogeny_vs_spectrum(_read(folder, "55_pairs_genera"), _read(folder, "55_mantel"),
                                          _read(folder, "55_errors_phylogenetic_distance"),
                                          f"min{config.MIN_ACCESSIONS_DISTANCE}", folder / "55_phylogeny_vs_spectrum")


def sources(folder: Path) -> None:
    fv = variation_sources
    charts.figure_variation_sources(
        _read(folder, "57_variance_partition_accession"), _read(folder, "57_multinomial_models"),
        fv.read_counts_plot(_read(folder, "57_variance_partition_plot_uav")),
        _read(folder, "57_multinomial_unique_contribution"),
        charts.by_language(fv.NAME_BLOCK, fv.NAME_BLOCK_EN), folder / "57_variation_sources")
    charts.figure_gam_accuracy(
        _read(folder, "57_gam_accuracy_terms"), _read(folder, "57_gam_accuracy_curves"),
        _read(folder, "57_gam_accuracy_marginal_effects"),
        charts.by_language(fv.NAME_TERM, fv.NAME_TERM_EN), folder / "57_gam_accuracy")


def sensitivity_fig(folder: Path) -> None:
    charts.figure_sensitivity(_read(folder, "58_scenarios_sensitivity"),
                                 charts.by_language(sensitivity.SCENARIOS, sensitivity.SCENARIOS_EN),
                                 folder / "58_sensitivity")


def execute(output: str | Path | None = None, language: str | None = None) -> dict[str, str]:
    folder = data.ensure_output_folder(output)
    previous = config.LANGUAGE_FIGURES
    if language:
        config.LANGUAGE_FIGURES = language
    try:
        steps = (("Fig. 2", k_selection), ("Fig. 3-4", robustness), ("Fig. 5 and S3", confusion_matrices),
                 ("Fig. S1", phylogeny_vs_spectrum), ("Fig. 6 and S2", sources), ("Fig. 7", sensitivity_fig))
        for name, function in steps:
            function(folder)
            print(f"  {name}: done", flush=True)
    finally:
        config.LANGUAGE_FIGURES = previous
    print(f"\nFigures ({language or previous}, {config.SOURCE_FIGURES}) in: {folder}")
    for figure, file in FIGURES.items():
        print(f"  {figure:8s} {file}")
    return FIGURES


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Redraw the article figures from the saved tables.")
    parser.add_argument("--output", default=None, help="Results folder (default config.OUTPUT_FOLDER).")
    parser.add_argument("--language", choices=("en", "es"), default=None, help="Figure language.")
    arguments = parser.parse_args(argv)
    execute(arguments.output, arguments.language)


if __name__ == "__main__":
    main()
