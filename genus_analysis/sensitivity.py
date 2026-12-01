from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from . import config, data, phylogeny, variation_sources, charts, logistic, models

PREFIX = "58_"
SCENARIOS = {
    "base": "Baseline (pipelines 41 and 56)",
    "corrects_timing": "Adjusted for sampling date",
    "corrects_phenology": "Adjusted for phenology",
    "corrects_timing_phenology": "Adjusted for sampling date + phenology",
    "corrects_functional_group": "Adjusted for functional group",
    "corrects_tribe": "Adjusted for tribe (within-tribe only)",
    "response_tribe": "Response: tribe",
    "response_functional_group": "Response: functional group",
    "genotype_replicates_separate": "UAV plots: replicates split across folds",
    "genotype_grouped": "UAV plots: CV grouped by accession",
}


def residualize(blocks: list[np.ndarray], W: np.ndarray, i_tr: np.ndarray) -> list[np.ndarray]:
    X = np.hstack([np.ones((W.shape[0], 1)), W])
    output = []
    for block in blocks:
        coef, *_ = np.linalg.lstsq(X[i_tr], block[i_tr], rcond=None)
        output.append(block - X[:, 1:] @ coef[1:])
    return output


def designs_correction(cov: pd.DataFrame) -> dict[str, np.ndarray]:
    b = variation_sources.blocks_accession(cov)
    return {"corrects_timing": b["timing"], "corrects_phenology": b["phenology"],
            "corrects_timing_phenology": np.hstack([b["timing"], b["phenology"]]),
            "corrects_functional_group": b["functional_group"],
            "corrects_tribe": variation_sources.dummies(cov["genus"].map(phylogeny.CLASSIFICATION["tribe"]))}


def _folds_stratified(y: np.ndarray, seed: int = config.SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    outer_fold = StratifiedKFold(n_splits=config.N_FOLDS_OUTER, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        return list(outer_fold.split(np.zeros(len(y)), y))


def validate(blocks: list[np.ndarray], y: np.ndarray, model: str, folds: list[tuple[np.ndarray, np.ndarray]],
            n_pc: int, W: np.ndarray | None = None) -> np.ndarray:
    y = np.asarray(y, dtype=object)
    predicted = np.empty(len(y), dtype=object)
    for i_tr, i_te in folds:
        b = residualize(blocks, W, i_tr) if W is not None else blocks
        if model == "logistic":
            predicted[i_te] = logistic.fit_predict_logistic(b, y, i_tr, i_te, grid_pc=(n_pc,))[0]
        elif model == "plsda":
            predicted[i_te] = models.fit_predict_plsda(b, y, i_tr, i_te)[0]
        else:
            raise ValueError(f"Unknown model: {model!r}")
    return predicted


def summarize(y: np.ndarray, predicted: np.ndarray, base: np.ndarray | None,
            n_resamples: int = config.N_BOOTSTRAP_COMPARISON, groups: np.ndarray | None = None) -> dict[str, float]:
    y = np.asarray(y).astype(str)
    predictions = {"scenario": np.asarray(predicted).astype(str)}
    if base is not None:
        predictions["base"] = np.asarray(base).astype(str)
    resamples = logistic.interval_bootstrap(y, predictions, n_resamples=n_resamples, groups=groups)
    row = {"n_accessions": len(y), "n_classes": int(pd.Series(y).nunique()),
            "accuracy": float(np.mean(predictions["scenario"] == y)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predictions["scenario"])),
            "accuracy_ic95_inf": float(np.quantile(resamples["scenario"][:, 0], 0.025)),
            "accuracy_ic95_sup": float(np.quantile(resamples["scenario"][:, 0], 0.975)),
            "balanced_ic95_inf": float(np.quantile(resamples["scenario"][:, 1], 0.025)),
            "balanced_ic95_sup": float(np.quantile(resamples["scenario"][:, 1], 0.975)),
            "baseline_majority": float(pd.Series(y).value_counts(normalize=True).max())}
    if base is not None:
        diff = resamples["scenario"] - resamples["base"]
        row.update({"diff_accuracy_vs_base": row["accuracy"] - float(np.mean(predictions["base"] == y)),
                     "diff_accuracy_ic95_inf": float(np.quantile(diff[:, 0], 0.025)),
                     "diff_accuracy_ic95_sup": float(np.quantile(diff[:, 0], 0.975)),
                     "diff_balanced_vs_base": row["balanced_accuracy"]
                     - float(balanced_accuracy_score(y, predictions["base"])),
                     "diff_balanced_ic95_inf": float(np.quantile(diff[:, 1], 0.025)),
                     "diff_balanced_ic95_sup": float(np.quantile(diff[:, 1], 0.975))})
    return row


def table_plots_matched(names_uav: list[str], verbose: bool = False) -> pd.DataFrame:
    plots = variation_sources.load_uav_per_plot(names_uav, verbose=verbose)
    flight = data.load_flight_date()
    plots = plots[plots["flight_date"].to_numpy() == flight.reindex(plots["accession"]).to_numpy()]
    genus = data.load_coordinates()["genus"]
    return plots.assign(genus=genus.reindex(plots["accession"]).to_numpy()).dropna(subset=["genus"])


def scenario_genotype(plots: pd.DataFrame, names_uav: list[str], model: str, n_pc: int,
                       seed: int = config.SEED) -> dict[str, np.ndarray]:
    X = [plots[names_uav].to_numpy(float)]
    y = plots["genus"].to_numpy(dtype=object)
    groups = plots["accession"].to_numpy()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        separate = list(StratifiedKFold(config.N_FOLDS_OUTER, shuffle=True, random_state=seed).split(X[0], y))
        grouped_sets = list(StratifiedGroupKFold(config.N_FOLDS_OUTER, shuffle=True, random_state=seed)
                         .split(X[0], y, groups))
    return {"genotype_replicates_separate": validate(X, y, model, separate, n_pc),
            "genotype_grouped": validate(X, y, model, grouped_sets, n_pc)}


def _bases(folder: Path) -> dict[tuple[str, str], pd.Series]:
    for name in ("41_predictions_per_accession.csv", "56_predictions_logistic.csv"):
        if not (folder / name).exists():
            raise FileNotFoundError(f"Missing {name}: run pipelines 41 and 56 first.")
    p41 = pd.read_csv(folder / "41_predictions_per_accession.csv", encoding="utf-8-sig").set_index("accession")
    p56 = pd.read_csv(folder / "56_predictions_logistic.csv", encoding="utf-8-sig")
    output = {}
    for approach in config.APPROACHES:
        output[("plsda", approach.key)] = p41[f"plsda_{approach.key}"]
        output[("logistic", approach.key)] = p56[p56["approach"] == approach.key].set_index("accession")["logistic"]
    return output


def execute(output: str | Path | None = None, verbose: bool = False,
             items_models: tuple[str, ...] = ("logistic", "plsda")) -> dict[str, pd.DataFrame]:
    folder = data.ensure_output_folder(output)
    print("Loading data, approaches and covariates...", flush=True)
    approaches = data.load_approach_data(verbose=verbose)
    cov = data.load_covariates()
    bases = _bases(folder)
    n_pc = variation_sources.components_logistic(folder)

    rows, predictions_long = [], []

    def register(scenario: str, model: str, approach: str, accessions, y, predicted, base, extra=None,
                  per_group: bool = False) -> None:
        groups = np.asarray(accessions) if per_group else None
        row = {"scenario": scenario, "model": model, "approach": approach,
                **summarize(y, predicted, base, groups=groups), **(extra or {})}
        rows.append(row)
        predictions_long.append(pd.DataFrame({"scenario": scenario, "model": model, "approach": approach,
                                                "accession": np.asarray(accessions), "true": np.asarray(y),
                                                "predicted": np.asarray(predicted)}))
        print(f"  {model:9s} {approach:9s} {scenario:28s}: accuracy {row['accuracy']:.1%} "
              f"(balanced {row['balanced_accuracy']:.1%})"
              + (f"  Δ {row['diff_accuracy_vs_base'] * 100:+.1f} pp" if "diff_accuracy_vs_base" in row else ""),
              flush=True)

    for approach in config.APPROACHES:
        d = approaches[approach.key]
        c = cov.reindex(d.accessions)
        y = d.genus
        folds = _folds_stratified(y)
        corrections = designs_correction(c)
        for model in items_models:
            start = time.time()
            base = bases[(model, approach.key)].reindex(d.accessions).to_numpy(dtype=object)
            register("base", model, approach.key, d.accessions, y, base, None)
            for scenario, W in corrections.items():
                register(scenario, model, approach.key, d.accessions, y,
                          validate(d.blocks, y, model, folds, n_pc[approach.key], W), base)

            for scenario, response in (("response_tribe", c["genus"].map(phylogeny.CLASSIFICATION["tribe"])),
                                         ("response_functional_group", c["functional_group"])):
                y_alt = response.to_numpy(dtype=object)
                predicted = validate(d.blocks, y_alt, model, _folds_stratified(y_alt), n_pc[approach.key])
                base_alt = (pd.Series(base).map(phylogeny.CLASSIFICATION["tribe"]).to_numpy(dtype=object)
                            if scenario == "response_tribe" else None)
                register(scenario, model, approach.key, d.accessions, y_alt, predicted, base_alt)
            print(f"    [{time.time() - start:.0f} s]", flush=True)

    print("\nGenotype: UAV per plot (field replicates at the matched date)...", flush=True)
    names_uav = approaches["uav"].names_blocks[0]
    plots = table_plots_matched(names_uav, verbose=verbose)
    for model in items_models:
        result = scenario_genotype(plots, names_uav, model, n_pc["uav"])
        y_p = plots["genus"].to_numpy(dtype=object)
        register("genotype_replicates_separate", model, "uav", plots["accession"], y_p,
                  result["genotype_replicates_separate"], None, per_group=True)
        register("genotype_grouped", model, "uav", plots["accession"], y_p, result["genotype_grouped"],
                  result["genotype_replicates_separate"], per_group=True)

    table = pd.DataFrame(rows)
    table.insert(1, "description", table["scenario"].map(SCENARIOS))
    table.to_csv(folder / f"{PREFIX}scenarios_sensitivity.csv", index=False, encoding="utf-8-sig")
    pd.concat(predictions_long, ignore_index=True).to_csv(folder / f"{PREFIX}predictions_scenarios.csv",
                                                            index=False, encoding="utf-8-sig")
    table_article(table).to_csv(folder / f"{PREFIX}table_article.csv", index=False, encoding="utf-8-sig")
    charts.figure_sensitivity(table, charts.by_language(SCENARIOS, SCENARIOS_EN), folder / f"{PREFIX}sensitivity")
    print(f"\nDone. Results in: {folder}", flush=True)
    return {"scenarios": table}


SCENARIOS_EN = {
    "base": "Baseline", "corrects_timing": "Adjusted for sampling date", "corrects_phenology": "Adjusted for phenology",
    "corrects_timing_phenology": "Adjusted for sampling date + phenology",
    "corrects_functional_group": "Adjusted for functional group", "corrects_tribe": "Adjusted for tribe (within-tribe only)",
    "response_tribe": "Response: tribe", "response_functional_group": "Response: functional group",
    "genotype_replicates_separate": "UAV plots: replicates split across folds",
    "genotype_grouped": "UAV plots: CV grouped by accession"}


def table_article(table: pd.DataFrame) -> pd.DataFrame:
    def with_ci(v, i, s):
        return "" if pd.isna(v) else f"{v * 100:.1f} [{i * 100:.1f}, {s * 100:.1f}]"
    return pd.DataFrame({
        "Scenario": table["scenario"].map(SCENARIOS_EN),
        "Approach": table["approach"].map(config.NAME_APPROACH_EN),
        "Model": table["model"].map({"logistic": "Multinomial logistic", "plsda": "PLS-DA"}),
        "n": table["n_accessions"], "Classes": table["n_classes"],
        "Accuracy (%) [95% CI]": [with_ci(*v) for v in table[["accuracy", "accuracy_ic95_inf", "accuracy_ic95_sup"]].to_numpy()],
        "Balanced accuracy (%) [95% CI]": [with_ci(*v) for v in
                                           table[["balanced_accuracy", "balanced_ic95_inf", "balanced_ic95_sup"]].to_numpy()],
        "Δ accuracy vs. baseline (pp) [95% CI]": [with_ci(*v) for v in table.reindex(
            columns=["diff_accuracy_vs_base", "diff_accuracy_ic95_inf", "diff_accuracy_ic95_sup"]).to_numpy()],
        "Majority class (%)": (table["baseline_majority"] * 100).round(1),
    })


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline 58: classification sensitivity to each source of variation.")
    parser.add_argument("--output", default=None, help="Output folder (default config.OUTPUT_FOLDER).")
    parser.add_argument("--verbose", action="store_true", help="Print the data loading summary.")
    arguments = parser.parse_args(argv)
    execute(arguments.output, arguments.verbose)


if __name__ == "__main__":
    main()
