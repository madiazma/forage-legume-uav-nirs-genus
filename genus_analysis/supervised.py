from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, data, charts, metrics, models

PREFIX = "41_"
MODELS = {"plsda": "PLS-DA (nested CV)", "rf": "Random Forest (CV)"}


def _save(table: pd.DataFrame, folder: Path, name: str) -> None:
    table.to_csv(folder / f"{PREFIX}{name}.csv", index=False, encoding="utf-8-sig")


def _validate(model: str, d: data.DataApproach) -> models.ResultCV:
    if model == "plsda":
        return models.cross_validation_plsda(d.blocks, d.genus)
    if model == "rf":
        return models.cross_validation_rf(d.blocks, d.genus)
    raise ValueError(f"Unknown model: {model!r}")


def execute(output: str | Path | None = None, verbose: bool = False,
             items_models: tuple[str, ...] = tuple(MODELS)) -> dict[str, pd.DataFrame]:
    folder = data.ensure_output_folder(output)
    print("Loading data and building the three approaches...", flush=True)
    approaches = data.load_approach_data(verbose=verbose)
    coordinates = data.load_coordinates()
    style = charts.style_per_genus(coordinates["genus"].dropna().unique())

    rows_metrics, rows_recall, rows_conf = [], [], []
    predictions = pd.DataFrame(index=coordinates.index)
    predictions["true_genus"] = coordinates["genus"]
    predicted_per = {}

    print("\nCross-validation per approach and model...", flush=True)
    for model in items_models:
        for approach in config.APPROACHES:
            d = approaches[approach.key]
            start = time.time()
            result = _validate(model, d)
            summary = metrics.summary_classification(d.genus, result.predicted)
            key = {"model": model, "approach": approach.key}
            rows_metrics.append({
                **key, "n_variables_inputs": d.n_variables_inputs, **summary,
                "accuracy_sd_between_folds": float(np.std(result.accuracy_per_fold)),
                "accuracy_per_fold": str([round(a, 3) for a in result.accuracy_per_fold]),
                "components_pls_per_fold": str(result.components_per_fold) if model == "plsda" else "",
            })
            rows_recall.append(metrics.recall_per_genus(d.genus, result.predicted).assign(**key))
            rows_conf.append(metrics.confusions(d.genus, result.predicted).assign(**key))
            predictions.loc[d.accessions, f"{model}_{approach.key}"] = result.predicted
            predicted_per[(model, approach.key)] = pd.Series(result.predicted, index=d.accessions)
            print(f"  {MODELS[model]:20s} {approach.name_short:10s}: {summary['n_hits']:3d}/{summary['n_accessions']}"
                  f" = {summary['accuracy'] * 100:5.1f} %  (balanced {summary['balanced_accuracy'] * 100:4.1f} %, "
                  f"baseline {summary['baseline_majority'] * 100:4.1f} %)  [{time.time() - start:4.0f} s]",
                  flush=True)

    table_metrics = pd.DataFrame(rows_metrics)
    table_recall = pd.concat(rows_recall, ignore_index=True)
    predictions.index.name = "accession"
    _save(table_metrics, folder, "metrics_supervised_classification")
    _save(table_recall, folder, "recall_per_genus")
    _save(pd.concat(rows_conf, ignore_index=True), folder, "confusions")
    _save(predictions.reset_index(), folder, "predictions_per_accession")

    print("\nFigures...", flush=True)
    models_to_compare = [m for m in ("rf", "plsda") if m in items_models]
    if len(models_to_compare) == 2:
        n_cols = [(MODELS[m], {e.key: predicted_per[(m, e.key)] for e in config.APPROACHES})
                    for m in models_to_compare]
        charts.figure_maps_genus_models(
            coordinates, n_cols, style,
            "Batch O3 — supervised genus classification: Random Forest vs. PLS-DA",
            folder / f"{PREFIX}mapping_predicted_genus_models")
    for model in items_models:
        if len(models_to_compare) < 2:
            panels = [(f"Predicted genus ({MODELS[model]}) — {e.name}", predicted_per[(model, e.key)])
                       for e in config.APPROACHES]
            charts.figure_maps_genus(
                coordinates, panels, style,
                f"Batch O3 — supervised genus classification ({MODELS[model]})",
                folder / f"{PREFIX}mapping_predicted_genus_{model}")
        width =(table_recall[table_recall["model"] == model].pivot(index="genus", columns="approach", values="recall")
                 .add_prefix("recall_").reset_index())
        n_per_genus = (table_recall[(table_recall["model"] == model) & (table_recall["approach"] == "uav")]
                        [["genus", "n_accessions"]])
        charts.figure_recall(n_per_genus.merge(width, on="genus"), config.APPROACHES,
                               f"Accuracy per genus by approach ({MODELS[model]})",
                               folder / f"{PREFIX}recall_per_genus_{model}")
    print(f"\nDone. Results in: {folder}", flush=True)
    return {"metrics": table_metrics, "recall_per_genus": table_recall}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline 41: supervised genus classification.")
    parser.add_argument("--output", default=None, help="Output folder (default config.OUTPUT_FOLDER).")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS),
                        help="Models to evaluate (default: plsda rf).")
    parser.add_argument("--verbose", action="store_true", help="Print the data loading summary.")
    arguments = parser.parse_args(argv)
    execute(arguments.output, arguments.verbose, tuple(arguments.models))


if __name__ == "__main__":
    main()
