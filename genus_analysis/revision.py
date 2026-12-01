from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from statsmodels.stats.multitest import multipletests

from . import config, data

N_SEEDS = 10
MODELS = ("plsda", "logistic", "rf")
SCHEMES = ("genus", "species")
THRESHOLD_NAN = 0.30
THRESHOLD_VIF = 10.0
TRAITS_FIELD = {"days_to_flowering": "Days to 50% flowering", "plant_height": "Plant height", "cover": "Canopy",
                "dry_weight": "Dry weight", "pod_weight": "Weight of all pods", "plant_yield": "Yield / plant"}


def load() -> dict:
    approaches = data.load_approach_data()
    uav = data.filter_accessions(data.matched_uav_table())
    return {"approaches": approaches, "uav_raw": uav, "uav_reduced": data.reduce_variables_redundant(uav),
            "species": data.load_covariates()["species"]}


def selection_uav_in_fold(reduced: pd.DataFrame, i_tr: np.ndarray) -> np.ndarray:
    tr = reduced.iloc[i_tr]
    n_cols = tr.columns[tr.isna().mean() <= THRESHOLD_NAN]
    complete = reduced[n_cols].fillna(tr[n_cols].median())
    tr = complete.iloc[i_tr]
    tr = tr[tr.columns[tr.std() > 1e-10]]
    chosen_cols = data.filter_vif((tr - tr.mean()) / tr.std(), THRESHOLD_VIF).columns
    return complete[chosen_cols].to_numpy(dtype=float)


def partitions(y: np.ndarray, groups: np.ndarray, scheme: str, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        if scheme == "species":
            cv = StratifiedGroupKFold(n_splits=config.N_FOLDS_OUTER, shuffle=True, random_state=seed)
            return list(cv.split(np.zeros(len(y)), y, groups))
        cv = StratifiedKFold(n_splits=config.N_FOLDS_OUTER, shuffle=True, random_state=seed)
        return list(cv.split(np.zeros(len(y)), y))


def _one_task(task: dict, approach: str, scheme: str, variant: str, seed: int) -> tuple[list, list]:
    config.N_JOBS = 1
    from . import logistic, models
    y, blocks, reduced = task["y"], task["blocks"], task["reduced"]
    predicted = {m: np.empty(len(y), dtype=object) for m in MODELS}
    n_vars, n_comp = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i_tr, i_te in partitions(y, task["species"], scheme, seed):
            if variant == "fold":
                uav = selection_uav_in_fold(reduced, i_tr)
                b = [uav] if approach == "uav" else [uav, blocks[1]]
                n_vars.append(uav.shape[1])
            else:
                b = blocks
            predicted["plsda"][i_te], nc = models.fit_predict_plsda(b, y, i_tr, i_te, seed=seed)
            n_comp.append(nc)
            predicted["logistic"][i_te] = logistic.fit_predict_logistic(b, y, i_tr, i_te, seed=seed)[0]
            X = np.hstack(b)
            forest = RandomForestClassifier(n_estimators=config.RF_N_TREES, class_weight="balanced",
                                            random_state=seed, n_jobs=1).fit(X[i_tr], y[i_tr])
            predicted["rf"][i_te] = forest.predict(X[i_te])
    base = {"approach": approach, "scheme": scheme, "variant": variant, "seed": seed}
    summary = [{**base, "model": m, "accuracy": float(np.mean(predicted[m] == y)),
                "balanced_accuracy": float(balanced_accuracy_score(y, predicted[m])),
                "n_hits": int(np.sum(predicted[m] == y)),
                "components_plsda": ";".join(map(str, n_comp)) if m == "plsda" else "",
                "n_vars_uav_per_fold": ";".join(map(str, n_vars))} for m in MODELS]
    rows = [{**base, "model": m, "accession": int(a), "true_genus": r, "predicted": p}
             for m in MODELS for a, r, p in zip(task["accessions"], y, predicted[m])]
    return summary, rows


def execute_cv(output: str | Path | None = None, n_seeds: int = N_SEEDS, n_processes: int = 5) -> pd.DataFrame:
    folder = data.ensure_output_folder(output)
    path_res, path_pred = folder / "66_cv_summary.csv", folder / "66_cv_predictions.csv"
    done = set()
    if path_res.exists():
        prior = pd.read_csv(path_res)
        done = set(zip(prior.approach, prior.scheme, prior.variant, prior.seed))
    base = load()
    tasks_data = {}
    for key in ("uav", "nirs", "combined"):
        d = base["approaches"][key]
        tasks_data[key] = {"y": np.asarray(d.genus, dtype=object), "blocks": d.blocks,
                               "accessions": np.asarray(d.accessions),
                               "species": base["species"].reindex(d.accessions).to_numpy(dtype=object),
                               "reduced": base["uav_reduced"].reindex(d.accessions)}
    tasks = [(e, q, v, s) for s in range(config.SEED, config.SEED + n_seeds)
              for e in ("nirs", "uav", "combined") for q in SCHEMES
              for v in (("global",) if e == "nirs" else ("global", "fold"))
              if (e, q, v, s) not in done]
    print(f"[66] {len(tasks)} pending tasks with {n_processes} processes", flush=True)
    start = time.time()
    outputs = Parallel(n_jobs=n_processes, return_as="generator_unordered")(
        delayed(_one_task)(tasks_data[e], e, q, v, s) for e, q, v, s in tasks)
    for k, (summary, rows) in enumerate(outputs, 1):
        pd.DataFrame(summary).to_csv(path_res, mode="a", header=not path_res.exists(), index=False)
        pd.DataFrame(rows).to_csv(path_pred, mode="a", header=not path_pred.exists(), index=False)
        r = summary[0]
        print(f"  {k}/{len(tasks)} {r['approach']}-{r['scheme']}-{r['variant']}-s{r['seed']}: "
              + " ".join(f"{x['model']} {x['accuracy']:.1%}" for x in summary)
              + f"  [{(time.time() - start) / 60:.1f} min]", flush=True)
    table = pd.read_csv(path_res)
    summary = (table.groupby(["approach", "model", "scheme", "variant"])
               .agg(accuracy_mean=("accuracy", "mean"), accuracy_of=("accuracy", "std"),
                    balanced_mean=("balanced_accuracy", "mean"), n_seeds=("seed", "nunique")).reset_index())
    summary.to_csv(folder / "66_cv_table.csv", index=False)
    _accuracy_per_genus(folder, base["species"])
    return summary


def _accuracy_per_genus(folder: Path, species: pd.Series) -> None:
    p = pd.read_csv(folder / "66_cv_predictions.csv")
    p = p[(p.approach == "nirs") & (p.model == "plsda") & (p.variant == "global")]
    p["accuracy"] = p.true_genus == p.predicted
    table = p.groupby(["true_genus", "scheme"]).accuracy.mean().unstack() * 100
    acc = p.drop_duplicates("accession").set_index("accession")
    table["n_accessions"] = acc.true_genus.value_counts()
    table["n_species"] = species.reindex(acc.index).groupby(acc.true_genus).nunique()
    table.round(1).sort_values("species").to_csv(folder / "66_accuracy_per_genus_nirs.csv")


def vip_pls(pls) -> np.ndarray:
    T, W, Q = pls.x_scores_, pls.x_weights_, pls.y_loadings_
    ss = (Q ** 2).sum(axis=0) * (T ** 2).sum(axis=0)
    return np.sqrt(W.shape[0] * (((W / np.linalg.norm(W, axis=0)) ** 2) @ ss) / ss.sum())


def _ranges(lengths: np.ndarray, mask: np.ndarray, minimum: int = 5) -> list[tuple[int, int]]:
    ranges, start, prior = [], None, None
    for lon, m in zip(lengths, mask):
        if m and start is None:
            start = lon
        if not m and start is not None:
            ranges.append((start, prior)); start = None
        prior = lon
    if start is not None:
        ranges.append((start, prior))
    return [(a, b) for a, b in ranges if b - a >= minimum]


def _name_variable(v: str) -> str:
    geometric = {"canopy_height": "Canopy height", "fvc": "Fractional vegetation cover",
                   "canopy_roughness": "Canopy roughness", "estimated_lai": "Estimated LAI", "canopy_volume": "Canopy volume"}
    descriptors = {"mean": "mean", "std": "SD", "skewness": "skewness", "kurtosis": "kurtosis",
                    "contrast": "contrast", "asm": "ASM", "correlation": "correlation"}
    if v in geometric:
        return geometric[v]
    index, suffix = v.split("_", 1) if "_" in v else (v, "")
    return f"{index}_{descriptors.get(suffix, suffix)}" if suffix else v


def execute_supplements(output: str | Path | None = None) -> None:
    config.N_JOBS = 4
    from . import logistic, models
    folder = data.ensure_output_folder(output)
    base = load()
    nirs = base["approaches"]["nirs"]
    y = np.asarray(nirs.genus, dtype=object)
    lengths = np.array([int(n) for n in nirs.names_blocks[0]])
    report = []

    r = models.cross_validation_plsda(nirs.blocks, y)
    n_comp = int(np.median(r.components_per_fold))
    X = nirs.blocks[0]
    pls = models.PLSDA(n_comp).fit((X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0)), y).pls_
    vip = vip_pls(pls)
    pd.DataFrame({"wavelength_nm": lengths, "vip": vip}).to_csv(folder / "66_vip_plsda_nirs.csv", index=False)
    peaks = []
    for a, b in _ranges(lengths, vip > 1.0):
        m = (lengths >= a) & (lengths <= b)
        peaks.append((a, b, int(lengths[m][np.argmax(vip[m])]), float(vip[m].max())))
    pd.DataFrame(peaks, columns=["from_nm", "to_nm", "peak_nm", "vip_max"]).to_csv(
        folder / "66_vip_ranges.csv", index=False)
    report.append(f"PLS-DA NIRS: {np.mean(r.predicted == y):.1%}; VIP with {n_comp} components: "
                   f"{int((vip > 1).sum())} of {len(vip)} bands with VIP > 1")

    X_log = [np.log10(1.0 / np.clip(X, 1e-6, None))]
    rows = []
    for name, res in (("plsda", models.cross_validation_plsda(X_log, y)),
                        ("logistic", logistic.cross_validation_logistic(X_log, y))):
        rows.append({"transformation": "log10(1/R)", "model": name, "accuracy": float(np.mean(res.predicted == y)),
                      "balanced_accuracy": float(balanced_accuracy_score(y, res.predicted))})
    pd.DataFrame(rows).to_csv(folder / "66_nirs_log1R.csv", index=False)
    report.append("log(1/R): " + "; ".join(f"{f['model']} {f['accuracy']:.1%}" for f in rows))

    p41 = pd.read_csv(folder / "41_predictions_per_accession.csv").set_index("accession")
    p56 = pd.read_csv(folder / "56_predictions_logistic.csv")
    lag = data.filter_accessions(data.matching_temporal())["days_difference"]
    import statsmodels.api as sm
    rows = []
    for approach in ("uav", "combined", "nirs"):
        log_ = p56[p56.approach == approach].set_index("accession")
        for model, accuracy in (("plsda", p41[f"plsda_{approach}"] == p41["true_genus"]),
                                ("logistic", log_["logistic"] == log_["true_genus"])):
            df = pd.DataFrame({"accuracy": accuracy.astype(int), "lag": lag}).dropna()
            fitted = sm.Logit(df.accuracy, sm.add_constant(df.lag / 30)).fit(disp=0)
            rows.append({"approach": approach, "model": model, "n": len(df),
                          "OR_per_30_days": float(np.exp(fitted.params.iloc[1])), "p": float(fitted.pvalues.iloc[1])})
    pd.DataFrame(rows).to_csv(folder / "66_accuracy_vs_lag.csv", index=False)
    report.append(f"Lag: median {lag.median():.0f} d, maximum {lag.max():.0f} d")

    uav = base["approaches"]["uav"]
    plots = data.load_plots()
    traits = {c: n for c, n in TRAITS_FIELD.items() if c in plots.columns}
    field = plots.groupby("accession")[list(traits)].mean()
    raw = base["uav_raw"]
    rows = []
    for v in uav.names_blocks[0]:
        for col_i, name in traits.items():
            df = pd.concat([raw[v], field[col_i]], axis=1).dropna()
            rho, p = stats.spearmanr(df.iloc[:, 0], df.iloc[:, 1])
            rows.append({"variable": _name_variable(v), "trait": name, "n": len(df), "rho": rho, "p": p})
    t = pd.DataFrame(rows)
    t["p_fdr"] = multipletests(t.p, method="fdr_bh")[1]
    mark = lambda q: "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "ns"
    t["cell"] = [f"{r_:.2f} {mark(q)}" for r_, q in zip(t.rho, t.p_fdr)]
    t.to_csv(folder / "66_uav_vs_traits_long.csv", index=False)
    order = t.groupby("variable").rho.apply(lambda s: s.abs().max()).sort_values(ascending=False).index
    wide = t.pivot(index="variable", columns="trait", values="cell").reindex(index=order, columns=list(traits.values()))
    wide.to_csv(folder / "66_table_S3_uav_vs_traits.csv")
    wide.head(15).to_csv(folder / "66_table_2_uav_vs_traits.csv")
    report.append(f"UAV vs traits: {len(uav.names_blocks[0])} variables × {len(traits)} traits "
                   f"({', '.join(traits.values())})")

    log_n = p56[p56.approach == "nirs"].set_index("accession")
    df = pd.DataFrame({"recorded_genus": p41["true_genus"], "plsda": p41["plsda_nirs"],
                       "logistic": log_n["logistic"],
                       "prob_recorded_genus_logistic": log_n["prob_true_genus_logistic"]}).dropna(
        subset=["plsda", "logistic"])
    df["species"] = base["species"].reindex(df.index)
    suspect = df[(df.plsda != df.recorded_genus) & (df.plsda == df.logistic)]
    suspect.sort_values("prob_recorded_genus_logistic").to_csv(folder / "66_accessions_to_verify.csv")
    report.append(f"Accessions to verify: {len(suspect)}")

    (folder / "66_supplements_report.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline 66: analyses added in the revision.")
    parser.add_argument("part", choices=["cv", "supplements"])
    parser.add_argument("--output", default=None, help="Output folder (default config.OUTPUT_FOLDER).")
    parser.add_argument("--seeds", type=int, default=N_SEEDS, help="Partitions per scheme (cv part).")
    parser.add_argument("--processes", type=int, default=5, help="Parallel tasks (cv part).")
    a = parser.parse_args(argv)
    if a.part == "cv":
        execute_cv(a.output, a.seeds, a.processes)
    else:
        execute_supplements(a.output)
