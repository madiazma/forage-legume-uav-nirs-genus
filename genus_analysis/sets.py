from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold

from . import config, data, charts, logistic, models

PREFIX = "61_"
SETS = ("training", "validation", "test")
GRID_PLS = tuple(range(1, config.MAX_COMPONENTS_PLS + 1))


def metrics_subset(y, p) -> dict[str, float]:
    y, p = np.asarray(y).astype(str), np.asarray(p).astype(str)
    labels = np.unique(y)
    return {"n": len(y), "n_genera": len(labels),
            "accuracy": accuracy_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, p),
            "f1_macro": f1_score(y, p, labels=labels, average="macro", zero_division=0),
            "f1_weighted": f1_score(y, p, labels=labels, average="weighted", zero_division=0),
            "precision_macro": precision_score(y, p, labels=labels, average="macro", zero_division=0),
            "recall_macro": recall_score(y, p, labels=labels, average="macro", zero_division=0),
            "kappa_cohen": cohen_kappa_score(y, p), "mcc": matthews_corrcoef(y, p)}


def _inner(tr: np.ndarray, y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        return list(StratifiedKFold(config.N_FOLDS_INNER, shuffle=True, random_state=config.SEED).split(tr, y[tr]))


def plsda_fold(blocks, y, tr, te):
    partitions = _inner(tr, y)
    pred_val = {n: np.empty(len(tr), dtype=object) for n in GRID_PLS}
    for a, b in partitions:
        X_a, X_b = models.standardize_blocks(blocks, tr[a], tr[b])
        pred = models.PLSDA(max(GRID_PLS)).fit(X_a, y[tr[a]]).predict_multiple(X_b, GRID_PLS)
        for n in GRID_PLS:
            pred_val[n][b] = pred[n]
    means = {n: np.mean([np.mean(pred_val[n][b] == y[tr[b]]) for _, b in partitions]) for n in GRID_PLS}
    n = max(GRID_PLS, key=lambda k: (means[k], -k))
    X_tr, X_te = models.standardize_blocks(blocks, tr, te)
    m = models.PLSDA(n).fit(X_tr, y[tr])
    return m.predict(X_tr), pred_val[n], m.predict(X_te), f"{n} components"


def _logistic_inner(blocks, y, tr, a, b, n):
    Z_a, Z_b = logistic._components(blocks, tr[a], tr[b], n)
    return {(n, C): logistic._fit(Z_a, y[tr[a]], C).predict(Z_b) for C in config.GRID_C_LOGISTIC}


def logistic_fold(blocks, y, tr, te):
    partitions = _inner(tr, y)
    cap = min(min(len(a) for a, _ in partitions) - 1, sum(bl.shape[1] for bl in blocks))
    grid = tuple(sorted({min(n, cap) for n in config.GRID_PC_LOGISTIC}))
    tasks = [(i, n) for i in range(len(partitions)) for n in grid]
    results = Parallel(n_jobs=config.N_JOBS)(
        delayed(_logistic_inner)(blocks, y, tr, *partitions[i], n) for i, n in tasks)
    pred_val: dict[tuple[int, float], np.ndarray] = {}
    for (i, _), res in zip(tasks, results):
        b = partitions[i][1]
        for key, pred in res.items():
            pred_val.setdefault(key, np.empty(len(tr), dtype=object))[b] = pred
    means = {k: np.mean([np.mean(v[b] == y[tr[b]]) for _, b in partitions]) for k, v in pred_val.items()}
    n, C = max(means, key=lambda k: (means[k], -k[0], -k[1]))
    Z_tr, Z_te = logistic._components(blocks, tr, te, n)
    m = logistic._fit(Z_tr, y[tr], C)
    return m.predict(Z_tr), pred_val[(n, C)], m.predict(Z_te), f"{n} components, C = {C:g}"


def rf_fold(blocks, y, tr, te):
    X = np.hstack(blocks)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = RandomForestClassifier(n_estimators=config.RF_N_TREES, class_weight="balanced", random_state=config.SEED,
                                   n_jobs=-1, oob_score=True).fit(X[tr], y[tr])
    oob = m.oob_decision_function_
    pred_oob = np.where(np.isnan(oob).any(axis=1), None, m.classes_[np.nan_to_num(oob).argmax(axis=1)])
    return m.predict(X[tr]), pred_oob, m.predict(X[te]), "no tuning (validation = out-of-bag)"


MODELS_FOLD = {"logistic": logistic_fold, "plsda": plsda_fold, "rf": rf_fold}


def execute(output: str | Path | None = None, verbose: bool = False) -> dict[str, pd.DataFrame]:
    folder = data.ensure_output_folder(output)
    print("Loading data and building the three approaches...", flush=True)
    approaches = data.load_approach_data(verbose=verbose)
    rows, grouped_sets = [], []
    print("\nTraining / validation / test per outer fold...", flush=True)
    for approach in config.APPROACHES:
        d = approaches[approach.key]
        y = np.asarray(d.genus, dtype=object)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The least populated class")
            outer = list(StratifiedKFold(config.N_FOLDS_OUTER, shuffle=True, random_state=config.SEED)
                            .split(np.zeros(len(y)), y))
        test_total = {m: np.empty(len(y), dtype=object) for m in MODELS_FOLD}
        start = time.time()
        for k, (tr, te) in enumerate(outer, 1):
            for model, function in MODELS_FOLD.items():
                p_tr, p_val, p_te, hyper = function(d.blocks, y, tr, te)
                test_total[model][te] = p_te
                valid_mask = np.array([v is not None for v in p_val])
                for subset, (yy, pp) in {"training": (y[tr], p_tr), "validation": (y[tr][valid_mask], p_val[valid_mask]),
                                           "test": (y[te], p_te)}.items():
                    rows.append({"approach": approach.key, "model": model, "fold": k, "subset": subset,
                                  "hyperparameters": hyper, **metrics_subset(yy, pp)})
        for model, pred in test_total.items():
            grouped_sets.append({"approach": approach.key, "model": model, **metrics_subset(y, pred)})
        print(f"  {approach.name_short}: done [{time.time() - start:.0f} s]", flush=True)

    per_fold = pd.DataFrame(rows)
    grouped = pd.DataFrame(grouped_sets)
    metrics_cols = [c for c in per_fold.columns if c not in ("approach", "model", "fold", "subset", "hyperparameters",
                                                              "n", "n_genera")]
    summary = (per_fold.groupby(["approach", "model", "subset"], sort=False)[metrics_cols]
               .agg(["mean", "std"]))
    summary.columns = [f"{m}_{e}" for m, e in summary.columns]
    summary = summary.reset_index()
    for table, name in ((per_fold, "metrics_per_set_per_fold"), (grouped, "metrics_test_grouped"),
                          (summary, "summary_per_subset")):
        table.to_csv(folder / f"{PREFIX}{name}.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(folder / f"{PREFIX}metrics_per_set.xlsx") as workbook:
        summary.to_excel(workbook, sheet_name="Summary (mean and SD)", index=False)
        grouped.to_excel(workbook, sheet_name="Test (pooled)", index=False)
        per_fold.to_excel(workbook, sheet_name="Per fold", index=False)

    view = summary.pivot_table(index=["approach", "model"], columns="subset", values="accuracy_mean", sort=False)
    print("\nMean accuracy per set (%):")
    print((view[list(SETS)] * 100).round(1).to_string())
    charts.figure_sets(summary, folder / f"{PREFIX}accuracy_per_subset")
    print(f"\nDone. Results in: {folder}", flush=True)
    return {"per_fold": per_fold, "grouped": grouped, "summary": summary}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline 61: training, validation and test metrics.")
    parser.add_argument("--output", default=None, help="Output folder (default config.OUTPUT_FOLDER).")
    parser.add_argument("--verbose", action="store_true", help="Print the data loading summary.")
    arguments = parser.parse_args(argv)
    execute(arguments.output, arguments.verbose)


if __name__ == "__main__":
    main()
