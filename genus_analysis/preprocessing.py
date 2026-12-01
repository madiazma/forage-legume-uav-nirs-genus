from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
from sklearn.preprocessing import StandardScaler

from . import config, data, charts, logistic, metrics, models

PREFIX = "60_"


def snv(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    sd = X.std(axis=1, ddof=1, keepdims=True)
    sd[sd == 0] = 1.0
    return (X - X.mean(axis=1, keepdims=True)) / sd


def derivative_sg(X: np.ndarray, window: int = config.WINDOW_SAVGOL, order: int = config.ORDER_SAVGOL) -> np.ndarray:
    return savgol_filter(np.asarray(X, dtype=float), window_length=window, polyorder=order, deriv=1, axis=1)


VERSIONS = {
    "raw": ("Raw reflectance", lambda X: X),
    "snv": ("SNV", snv),
    "savgol_d1": ("SG 1st derivative", derivative_sg),
    "snv_savgol_d1": ("SNV + SG 1st derivative", lambda X: derivative_sg(snv(X))),
}


def execute(output: str | Path | None = None, verbose: bool = False) -> pd.DataFrame:
    folder = data.ensure_output_folder(output)
    print("Loading the NIRS approach...", flush=True)
    d = data.load_approach_data(verbose=verbose)["nirs"]
    order = np.argsort([int(b) for b in d.names_blocks[0]])
    X_raw = d.blocks[0][:, order]
    y = np.asarray(d.genus, dtype=object)
    print("\nPreprocessing → clustering and classification (nested CV)...", flush=True)
    rows = []
    for key, (name, function) in VERSIONS.items():
        start = time.time()
        X = function(X_raw)
        Z = PCA(n_components=config.VARIANCE_PCA["nirs"], random_state=config.SEED).fit_transform(
            StandardScaler().fit_transform(X))
        k = metrics.k_optimal(metrics.select_k(Z, k_max=config.K_MAX_ANALYSIS), config.K_MAX_ANALYSIS)
        km, ward = metrics.make_partition(Z, k)
        row = {"preprocessing": key, "name": name, "n_pcs": Z.shape[1], "k_optimal": k,
                **metrics.metrics_internal(Z, km, ward), **metrics.metrics_vs_genus(Z, km, y)}
        for model, validation in (("plsda", models.cross_validation_plsda),
                                   ("logistic", logistic.cross_validation_logistic)):
            predicted = validation([X], y).predicted.astype(str)
            row.update({f"{model}_accuracy": float(np.mean(predicted == y.astype(str))),
                         f"{model}_balanced_accuracy": float(balanced_accuracy_score(y.astype(str), predicted)),
                         f"{model}_kappa": float(cohen_kappa_score(y.astype(str), predicted))})
        rows.append(row)
        print(f"  {name:24s} PCs={row['n_pcs']:3d} k*={k} silhouette={row['silhouette']:.3f} "
              f"NMI(genus)={row['nmi_vs_genus']:.3f} | PLS-DA {row['plsda_accuracy']:.1%} "
              f"(bal. {row['plsda_balanced_accuracy']:.1%}) | logistic {row['logistic_accuracy']:.1%} "
              f"(bal. {row['logistic_balanced_accuracy']:.1%})  [{time.time() - start:.0f} s]", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(folder / f"{PREFIX}preprocessing_nirs.csv", index=False, encoding="utf-8-sig")
    charts.figure_preprocessing(table, folder / f"{PREFIX}preprocessing_nirs")
    print(f"\nDone. Results in: {folder}", flush=True)
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline 60: NIRS preprocessing sensitivity.")
    parser.add_argument("--output", default=None, help="Output folder (default config.OUTPUT_FOLDER).")
    parser.add_argument("--verbose", action="store_true", help="Print the data loading summary.")
    arguments = parser.parse_args(argv)
    execute(arguments.output, arguments.verbose)


if __name__ == "__main__":
    main()
