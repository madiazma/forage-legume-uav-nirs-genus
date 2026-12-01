from __future__ import annotations

import argparse
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests

from . import config, data, charts, metrics, models

PREFIX = "56_"
NAMES_MODEL = {"logistic": "Multinomial logistic", "plsda": "PLS-DA", "rf": "Random Forest"}


@dataclass
class ResultLogistic(models.ResultCV):

    prob_true_genus: np.ndarray = field(default_factory=lambda: np.array([]))
    pc_per_fold: list[int] = field(default_factory=list)
    c_per_fold: list[float] = field(default_factory=list)


def _components(blocks: list[np.ndarray], i_tr: np.ndarray, i_te: np.ndarray,
                 n_max: int) -> tuple[np.ndarray, np.ndarray]:
    X_tr, X_te = models.standardize_blocks(blocks, i_tr, i_te)
    n = int(min(n_max, X_tr.shape[0] - 1, X_tr.shape[1]))
    pca = PCA(n_components=n, random_state=config.SEED).fit(X_tr)
    Z_tr, Z_te = pca.transform(X_tr), pca.transform(X_te)
    scale = Z_tr.std(axis=0)
    scale[scale == 0] = 1.0
    return Z_tr / scale, Z_te / scale


def _logistic(C: float) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=5000, random_state=config.SEED)


def _fit(Z_tr: np.ndarray, y_tr: np.ndarray, C: float) -> LogisticRegression:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        return _logistic(C).fit(Z_tr, y_tr)


def _hits_fold_inner(blocks: list[np.ndarray], y: np.ndarray, tr: np.ndarray, va: np.ndarray,
                           n_pc: int, grid_c: tuple[float, ...]) -> dict[tuple[int, float], float]:
    Z_tr, Z_va = _components(blocks, tr, va, n_pc)
    return {(n_pc, C): float(np.mean(_fit(Z_tr, y[tr], C).predict(Z_va) == y[va])) for C in grid_c}


def _choose_hyperparameters(blocks: list[np.ndarray], y: np.ndarray, i_tr: np.ndarray,
                            grid_pc: tuple[int, ...], grid_c: tuple[float, ...], seed: int) -> tuple[int, float]:
    inner = StratifiedKFold(n_splits=config.N_FOLDS_INNER, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        partitions = list(inner.split(i_tr, y[i_tr]))
    cap = min(min(len(a) for a, _ in partitions) - 1, sum(b.shape[1] for b in blocks))
    grid_pc = tuple(sorted({min(n, cap) for n in grid_pc}))
    per_task = Parallel(n_jobs=config.N_JOBS)(
        delayed(_hits_fold_inner)(blocks, y, i_tr[a], i_tr[b], n_pc, grid_c)
        for a, b in partitions for n_pc in grid_pc)
    hits: dict[tuple[int, float], list[float]] = {}
    for result in per_task:
        for key, value in result.items():
            hits.setdefault(key, []).append(value)
    return max(hits, key=lambda key: (np.mean(hits[key]), -key[0], -key[1]))


def fit_predict_logistic(blocks: list[np.ndarray], y: np.ndarray, i_tr: np.ndarray, i_te: np.ndarray,
                               grid_pc: tuple[int, ...] = config.GRID_PC_LOGISTIC,
                               grid_c: tuple[float, ...] = config.GRID_C_LOGISTIC,
                               seed: int = config.SEED) -> tuple[np.ndarray, np.ndarray, int, float]:
    y = np.asarray(y, dtype=object)
    n_pc, C = _choose_hyperparameters(blocks, y, i_tr, grid_pc, grid_c, seed)
    Z_tr, Z_te = _components(blocks, i_tr, i_te, n_pc)
    model = _fit(Z_tr, y[i_tr], C)
    probabilities = model.predict_proba(Z_te)
    position = {category: j for j, category in enumerate(model.classes_)}
    prob_true = np.array([probabilities[i, position[c]] if c in position else 0.0 for i, c in enumerate(y[i_te])])
    return model.predict(Z_te), prob_true, int(Z_tr.shape[1]), float(C)


def cross_validation_logistic(blocks: list[np.ndarray], y: np.ndarray, seed: int = config.SEED,
                                 **kwargs) -> ResultLogistic:
    y = np.asarray(y, dtype=object)
    result = ResultLogistic(predicted=np.empty(len(y), dtype=object), prob_true_genus=np.zeros(len(y)))
    outer_fold = StratifiedKFold(n_splits=config.N_FOLDS_OUTER, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        partitions = list(outer_fold.split(np.zeros(len(y)), y))
    for i_tr, i_te in partitions:
        predicted, prob, n_pc, C = fit_predict_logistic(blocks, y, i_tr, i_te, seed=seed, **kwargs)
        result.predicted[i_te], result.prob_true_genus[i_te] = predicted, prob
        result.pc_per_fold.append(n_pc)
        result.c_per_fold.append(C)
        result.accuracy_per_fold.append(float(np.mean(predicted == y[i_te])))
    return result


def metrics_extended(y_true: np.ndarray, y_predicted: np.ndarray) -> dict[str, float]:
    true, predicted = np.asarray(y_true).astype(str), np.asarray(y_predicted).astype(str)
    return {**metrics.summary_classification(y_true, y_predicted),
            "f1_macro": float(f1_score(true, predicted, average="macro", labels=np.unique(true), zero_division=0)),
            "kappa_cohen": float(cohen_kappa_score(true, predicted))}


def interval_bootstrap(y_true: np.ndarray, predictions: dict[str, np.ndarray],
                        n_resamples: int = config.N_BOOTSTRAP_COMPARISON, seed: int = config.SEED,
                        groups: np.ndarray | None = None) -> dict[str, np.ndarray]:
    y_true = np.asarray(y_true).astype(str)
    generator = np.random.default_rng(seed)
    groups = np.arange(len(y_true)) if groups is None else np.asarray(groups)
    rows_of = pd.Series(np.arange(len(y_true))).groupby(groups).apply(np.asarray)
    genus_of = pd.Series(y_true).groupby(groups).first()
    strata = [genus_of.index[genus_of == g].to_numpy() for g in np.unique(genus_of)]
    output = {m: np.empty((n_resamples, 2)) for m in predictions}
    predictions = {m: np.asarray(p).astype(str) for m, p in predictions.items()}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        for b in range(n_resamples):
            chosen_items = np.concatenate([generator.choice(e, len(e), replace=True) for e in strata])
            idx = np.concatenate([rows_of[g] for g in chosen_items])
            for m, p in predictions.items():
                output[m][b] = (np.mean(y_true[idx] == p[idx]), balanced_accuracy_score(y_true[idx], p[idx]))
    return output


def mcnemar_exact(accuracy_a: np.ndarray, accuracy_b: np.ndarray) -> dict[str, float]:
    only_a = int(np.sum(accuracy_a & ~accuracy_b))
    only_b = int(np.sum(~accuracy_a & accuracy_b))
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"only_hits_a": only_a, "only_hits_b": only_b, "p_mcnemar": float(p)}


def compare_paired(y_true: np.ndarray, predictions: dict[str, np.ndarray], reference: str,
                     resamples: dict[str, np.ndarray]) -> pd.DataFrame:
    y_true = np.asarray(y_true).astype(str)
    base = np.asarray(predictions[reference]).astype(str) == y_true
    rows = []
    for model, predicted in predictions.items():
        if model == reference:
            continue
        accuracy = np.asarray(predicted).astype(str) == y_true
        difference = resamples[model] - resamples[reference]
        rows.append({
            "model": model, "reference": reference,
            "diff_accuracy": float(accuracy.mean() - base.mean()),
            "diff_accuracy_ic95_inf": float(np.quantile(difference[:, 0], 0.025)),
            "diff_accuracy_ic95_sup": float(np.quantile(difference[:, 0], 0.975)),
            "diff_balanced_accuracy": float(balanced_accuracy_score(y_true, np.asarray(predicted).astype(str))
                                           - balanced_accuracy_score(y_true, np.asarray(predictions[reference]).astype(str))),
            "diff_balanced_ic95_inf": float(np.quantile(difference[:, 1], 0.025)),
            "diff_balanced_ic95_sup": float(np.quantile(difference[:, 1], 0.975)),
            **mcnemar_exact(accuracy, base),
        })
    return pd.DataFrame(rows)


def _read_41(folder: Path) -> pd.DataFrame:
    path = folder / "41_predictions_per_accession.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing '{path.name}'. Run pipeline 41 (supervised classification) first.")
    return pd.read_csv(path, encoding="utf-8-sig").set_index("accession")


def execute(output: str | Path | None = None, verbose: bool = False) -> dict[str, pd.DataFrame]:
    folder = data.ensure_output_folder(output)
    print("Loading data and building the three approaches...", flush=True)
    approaches = data.load_approach_data(verbose=verbose)
    priors = _read_41(folder)

    rows_metrics, rows_comparison, rows_recall, predictions_table = [], [], [], []
    print("\nMultinomial logistic regression (PCA + L2, nested CV) per approach...", flush=True)
    for approach in config.APPROACHES:
        d = approaches[approach.key]
        start = time.time()
        result = cross_validation_logistic(d.blocks, d.genus)
        y = d.genus
        predictions = {"logistic": result.predicted,
                        "plsda": priors.loc[d.accessions, f"plsda_{approach.key}"].to_numpy(dtype=object),
                        "rf": priors.loc[d.accessions, f"rf_{approach.key}"].to_numpy(dtype=object)}
        resamples = interval_bootstrap(y, predictions)
        for model, predicted in predictions.items():
            row = {"approach": approach.key, "model": model, **metrics_extended(y, predicted),
                    "accuracy_ic95_inf": float(np.quantile(resamples[model][:, 0], 0.025)),
                    "accuracy_ic95_sup": float(np.quantile(resamples[model][:, 0], 0.975)),
                    "balanced_ic95_inf": float(np.quantile(resamples[model][:, 1], 0.025)),
                    "balanced_ic95_sup": float(np.quantile(resamples[model][:, 1], 0.975))}
            if model == "logistic":
                row.update({"prob_mean_true_genus": float(result.prob_true_genus.mean()),
                             "components_per_fold": str(result.pc_per_fold),
                             "C_per_fold": str(result.c_per_fold),
                             "accuracy_per_fold": str([round(a, 3) for a in result.accuracy_per_fold])})
            rows_metrics.append(row)
            rows_recall.append(metrics.recall_per_genus(y, predicted).assign(approach=approach.key, model=model))
        rows_comparison.append(compare_paired(y, predictions, "logistic", resamples)
                                 .assign(approach=approach.key))
        predictions_table.append(pd.DataFrame({"accession": d.accessions, "approach": approach.key,
                                                "true_genus": y, "logistic": result.predicted,
                                                "prob_true_genus_logistic": result.prob_true_genus}))
        print(f"  {approach.name_short:10s}: accuracy {np.mean(result.predicted == y):.1%}, balanced "
              f"{balanced_accuracy_score(y.astype(str), result.predicted.astype(str)):.1%}  "
              f"(components per fold {result.pc_per_fold}, C {result.c_per_fold})  "
              f"[{time.time() - start:.0f} s]", flush=True)

    table_metrics = pd.DataFrame(rows_metrics)
    table_metrics = table_metrics[["approach", "model"] + [c for c in table_metrics.columns
                                                             if c not in ("approach", "model")]]
    table_comparison = pd.concat(rows_comparison, ignore_index=True)
    table_comparison["p_mcnemar_holm"] = multipletests(table_comparison["p_mcnemar"], method="holm")[1]
    table_comparison = table_comparison[["approach"] + [c for c in table_comparison.columns if c != "approach"]]
    table_recall = pd.concat(rows_recall, ignore_index=True)

    for table, name in ((table_metrics, "metrics_models"), (table_comparison, "comparison_paired"),
                          (table_recall, "recall_per_genus"),
                          (pd.concat(predictions_table, ignore_index=True), "predictions_logistic")):
        table.to_csv(folder / f"{PREFIX}{name}.csv", index=False, encoding="utf-8-sig")

    names_en = {"logistic": "Multinomial logistic regression (PCA + L2)", "plsda": "PLS-DA", "rf": "Random Forest"}
    article = pd.DataFrame({
        "Approach": table_metrics["approach"].map({e.key: e.name_short for e in config.APPROACHES}),
        "Model": table_metrics["model"].map(names_en),
        "Accuracy (%) [95% CI]": [f"{a:.1f} [{i:.1f}, {s:.1f}]" for a, i, s in
                                  zip(table_metrics["accuracy"] * 100, table_metrics["accuracy_ic95_inf"] * 100,
                                      table_metrics["accuracy_ic95_sup"] * 100)],
        "Balanced accuracy (%) [95% CI]": [f"{a:.1f} [{i:.1f}, {s:.1f}]" for a, i, s in
                                           zip(table_metrics["balanced_accuracy"] * 100,
                                               table_metrics["balanced_ic95_inf"] * 100,
                                               table_metrics["balanced_ic95_sup"] * 100)],
        "Macro F1": table_metrics["f1_macro"].round(3),
        "Cohen's kappa": table_metrics["kappa_cohen"].round(3),
        "Majority baseline (%)": (table_metrics["baseline_majority"] * 100).round(1),
    })
    article.to_csv(folder / f"{PREFIX}table_article.csv", index=False, encoding="utf-8-sig")

    charts.figure_baseline_logistic(table_metrics, table_comparison, NAMES_MODEL,
                                         folder / f"{PREFIX}comparison_baseline")
    print("\n" + article.to_string(index=False))
    print("\nPaired comparison against the logistic model (Δ = model - logistic):")
    print(table_comparison[["approach", "model", "diff_accuracy", "diff_accuracy_ic95_inf", "diff_accuracy_ic95_sup",
                             "diff_balanced_accuracy", "only_hits_a", "only_hits_b", "p_mcnemar_holm"]]
          .round(3).to_string(index=False))
    print(f"\nDone. Results in: {folder}", flush=True)
    return {"metrics": table_metrics, "comparison": table_comparison, "article": article}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline 56: multinomial logistic baseline.")
    parser.add_argument("--output", default=None, help="Output folder (default config.OUTPUT_FOLDER).")
    parser.add_argument("--verbose", action="store_true", help="Print the data loading summary.")
    arguments = parser.parse_args(argv)
    execute(arguments.output, arguments.verbose)


if __name__ == "__main__":
    main()
