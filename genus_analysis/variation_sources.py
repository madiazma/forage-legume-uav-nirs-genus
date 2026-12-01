from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from . import config, data, phylogeny, charts, logistic, models

PREFIX = "57_"
BLOCKS_ACCESSION = ("timing", "phenology", "functional_group", "taxonomy")
NAME_BLOCK = {"timing": "Sampling date", "phenology": "Phenology", "functional_group": "Functional group",
                 "taxonomy": "Taxonomy (genus)", "tribe": "Tribe", "genus": "Genus | tribe",
                 "flight_date": "Flight date", "phenological_stage": "Phenological stage at flight",
                 "genotype": "Genotype | genus", "date_x_genotype": "Date × genotype",
                 "spectrum": "Spectrum", "covariates": "Covariates (date + phenology + functional group)"}
NAME_BLOCK_EN = {"timing": "Sampling date", "phenology": "Phenology", "functional_group": "Functional group",
                    "taxonomy": "Taxonomy (genus)", "tribe": "Tribe", "genus": "Genus | tribe",
                    "flight_date": "Flight date", "phenological_stage": "Phenological stage at flight",
                    "genotype": "Genotype | genus", "date_x_genotype": "Date × genotype",
                    "spectrum": "Spectrum", "covariates": "Covariates (date + phenology + functional group)"}


def dummies(values) -> np.ndarray:
    return pd.get_dummies(pd.Series(np.asarray(values, dtype=object)).astype(str), drop_first=True).to_numpy(float)


def spline(x, dof: int = config.DOF_SPLINE) -> np.ndarray:
    return np.asarray(patsy.dmatrix(f"cr(x, df={dof}, constraints='center') - 1", {"x": np.asarray(x, float)}))


def taxonomic_group(genus: pd.Series) -> pd.Series:
    tribe = genus.map(phylogeny.CLASSIFICATION["tribe"])
    clade = genus.map(phylogeny.CLASSIFICATION["clade"])
    subfamily = genus.map(phylogeny.CLASSIFICATION["subfamily"])
    group = np.where(tribe.isin(["Desmodieae", "Phaseoleae s.l."]), tribe,
                     np.where(clade == "Dalbergioid", "Dalbergioid",
                              np.where(subfamily == "Papilionoideae", "Other Papilionoideae", "Caesalpinioideae and Cercidoideae")))
    return pd.Series(group, index=genus.index)


def blocks_accession(cov: pd.DataFrame) -> dict[str, np.ndarray]:
    return {"timing": dummies(cov["sampling_date"].dt.strftime("%Y-%m-%d")),
            "phenology": np.hstack([spline(cov["days_to_flowering"]), spline(cov["days_since_flowering"])]),
            "functional_group": dummies(cov["functional_group"]),
            "taxonomy": dummies(cov["genus"])}


def _reduce_response(Y: np.ndarray) -> np.ndarray:
    Yc = Y - Y.mean(axis=0)
    U, S, _ = np.linalg.svd(Yc, full_matrices=False)
    keep = S > S.max() * 1e-10
    return U[:, keep] * S[keep]


def _with_intercept(X: np.ndarray | None, n: int) -> np.ndarray:
    return np.ones((n, 1)) if X is None or X.shape[1] == 0 else np.hstack([np.ones((n, 1)), X])


def _base_orthonormal(X: np.ndarray) -> np.ndarray:
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, S > S.max() * 1e-10]


def _fitted(Y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, int]:
    Q = _base_orthonormal(X)
    return Q @ (Q.T @ Y), Q.shape[1]


def r2_adjusted(r2: float, n: int, p: int) -> float:
    return 1 - (1 - r2) * (n - 1) / (n - p - 1) if n - p - 1 > 0 else np.nan


def _r2(Y: np.ndarray, X: np.ndarray | None) -> tuple[float, float, int]:
    n = Y.shape[0]
    total = float(np.sum((Y - Y.mean(axis=0)) ** 2))
    adjusted, span = _fitted(Y, _with_intercept(X, n))
    r2 = 1 - float(np.sum((Y - adjusted) ** 2)) / total
    return r2, r2_adjusted(r2, n, span - 1), span - 1


def _stack(blocks: dict[str, np.ndarray], names) -> np.ndarray | None:
    chosen_items = [blocks[b] for b in names]
    return np.hstack(chosen_items) if chosen_items else None


def variance_partition(Y: np.ndarray, blocks: dict[str, np.ndarray],
                       n_permutations: int = config.N_PERMUTATIONS_PARTITION,
                       seed: int = config.SEED) -> pd.DataFrame:
    Y = _reduce_response(Y)
    n = Y.shape[0]
    names = list(blocks)
    r2_total, r2a_total, p_total = _r2(Y, _stack(blocks, names))
    generator = np.random.default_rng(seed)
    rows = []
    for b in names:
        others = [o for o in names if o != b]
        _, r2a_only, dof_only = _r2(Y, blocks[b])
        Q_red = _base_orthonormal(_with_intercept(_stack(blocks, others), n))
        Q_comp = _base_orthonormal(_with_intercept(_stack(blocks, names), n))
        span_red, span_c = Q_red.shape[1], Q_comp.shape[1]
        dof = max(span_c - span_red, 1)
        adjusted_red = Q_red @ (Q_red.T @ Y)
        _, r2a_red, _ = _r2(Y, _stack(blocks, others))
        residual_red = Y - adjusted_red

        def pseudo_f(Yp: np.ndarray) -> float:
            scr_r = np.sum(Yp ** 2) - np.sum((Q_red.T @ Yp) ** 2)
            scr_c = np.sum(Yp ** 2) - np.sum((Q_comp.T @ Yp) ** 2)
            return float(((scr_r - scr_c) / dof) / (scr_c / (n - span_c)))

        observed = pseudo_f(Y)
        nulls = np.array([pseudo_f(adjusted_red + residual_red[generator.permutation(n)])
                          for _ in range(n_permutations)])
        rows.append({"block": b, "dof": dof_only, "r2_adjusted_only": r2a_only,
                      "r2_adjusted_unique": r2a_total - r2a_red, "pseudo_F_unique": observed,
                      "p_unique": float((np.sum(nulls >= observed) + 1) / (n_permutations + 1))})
    table = pd.DataFrame(rows)
    shared = r2a_total - table["r2_adjusted_unique"].sum()
    table = pd.concat([table, pd.DataFrame([
        {"block": "shared", "r2_adjusted_unique": shared},
        {"block": "total", "dof": p_total, "r2_adjusted_only": r2a_total, "r2_adjusted_unique": r2a_total,
         "r2_total_unadjusted": r2_total},
        {"block": "residual", "r2_adjusted_unique": 1 - r2a_total}])], ignore_index=True)
    return table


def partition_sequential(Y: np.ndarray, blocks: list[tuple[str, np.ndarray]]) -> pd.DataFrame:
    Y = _reduce_response(Y)
    n = Y.shape[0]
    total = float(np.sum(Y ** 2))
    rows, cumulative, prior_r2, prior_r2a, prior_dof = [], None, 0.0, 0.0, 0
    for name, X in blocks:
        cumulative = X if cumulative is None else np.hstack([cumulative, X])
        r2, r2a, dof = _r2(Y, cumulative)
        rows.append({"block": name, "dof_block": dof - prior_dof, "sc_block": (r2 - prior_r2) * total,
                      "eta2": r2 - prior_r2, "increment_r2_adjusted": r2a - prior_r2a,
                      "r2_cumulative": r2, "r2_adjusted_cumulative": r2a})
        prior_r2, prior_r2a, prior_dof = r2, r2a, dof
    dof_res = n - prior_dof - 1
    cm_res = (1 - prior_r2) * total / dof_res
    for row in rows:
        row["omega2"] = (row["sc_block"] - row["dof_block"] * cm_res) / (total + cm_res)
    table = pd.DataFrame(rows)
    residual = {"block": "residual", "dof_block": dof_res, "sc_block": (1 - prior_r2) * total, "eta2": 1 - prior_r2,
               "increment_r2_adjusted": 1 - prior_r2a,
               "omega2": 1 - table["omega2"].clip(lower=0).sum()}
    return pd.concat([table, pd.DataFrame([residual])], ignore_index=True).drop(columns="sc_block")


def _response_standardized(d: data.DataApproach) -> np.ndarray:
    all_items = np.arange(len(d.accessions))
    return models.standardize_blocks(d.blocks, all_items, all_items)[0]


def load_uav_per_plot(names_variables: list[str], verbose: bool = False) -> pd.DataFrame:
    table = data.load_uav_plot_flight()
    plots = data.load_plots()
    dead = set(plots.loc[plots["status"] == "Dead", "plot_no"])
    table = table[(table["flight_date"] >= config.DATE_MIN_FLIGHT_PLOT) & ~table["plot_no"].isin(dead)]
    table = data.filter_accessions(table, "accession")
    table = table.dropna(subset=names_variables)
    table["accession"] = pd.to_numeric(table["accession"], errors="coerce").astype(int)
    return table[["plot_no", "flight_date", "accession"] + names_variables].reset_index(drop=True)


def partition_plots(table: pd.DataFrame, names_variables: list[str], cov: pd.DataFrame) -> pd.DataFrame:
    Y = table[names_variables].to_numpy(float)
    Y = (Y - Y.mean(axis=0)) / np.where(Y.std(axis=0) > 0, Y.std(axis=0), 1)
    c = cov.reindex(table["accession"].to_numpy())
    date = pd.to_datetime(table["flight_date"]).to_numpy()
    status = (pd.Series(date) - c["flowering_date"].reset_index(drop=True)).dt.days.to_numpy(float)
    genus = c["genus"].to_numpy(dtype=object)
    design = {"flight_date": dummies(table["flight_date"]),
              "phenological_stage": spline(status),
              "functional_group": dummies(c["functional_group"]),
              "tribe": dummies(pd.Series(genus).map(phylogeny.CLASSIFICATION["tribe"])),
              "genus": dummies(genus),
              "genotype": dummies(table["accession"]),
              "date_x_genotype": dummies(table["flight_date"].astype(str) + "|" + table["accession"].astype(str))}
    orders = {"timing_first": ["flight_date", "phenological_stage", "functional_group", "tribe", "genus",
                                   "genotype", "date_x_genotype"],
               "genotype_first": ["functional_group", "tribe", "genus", "genotype", "flight_date",
                                    "phenological_stage", "date_x_genotype"]}
    output = []
    for name_order, order in orders.items():
        output.append(partition_sequential(Y, [(b, design[b]) for b in order]).assign(order=name_order))
    table_output = pd.concat(output, ignore_index=True)
    table_output.attrs.update({"n_plots_flight": len(table), "n_plots": table["plot_no"].nunique(),
                               "n_flights": table["flight_date"].nunique(), "n_accessions": table["accession"].nunique()})
    return table_output


TERMS_GAM = {
    "timing": "cr(sampling_day, df={dof}, constraints='center')",
    "phenological_stage": "cr(days_since_flowering, df={dof}, constraints='center')",
    "functional_group": "C(functional_group)",
    "taxonomic_group": "C(taxonomic_group)",
    "genus_size": "np.log(n_genus)",
}
VARIABLE_TERM = {"timing": "sampling_day", "phenological_stage": "days_since_flowering",
                    "functional_group": "functional_group", "taxonomic_group": "taxonomic_group",
                    "genus_size": "n_genus"}
NAME_TERM = {"timing": "Sampling date", "phenological_stage": "Phenology: days since flowering",
                  "functional_group": "Functional group", "taxonomic_group": "Tribe / taxonomic group",
                  "genus_size": "No. of accessions of the genus"}
NAME_TERM_EN = {"timing": "Sampling date", "phenological_stage": "Phenology: days since flowering",
                     "functional_group": "Functional group", "taxonomic_group": "Tribe / taxonomic group",
                     "genus_size": "No. of accessions of the genus"}


class _DesignGAM:

    def __init__(self, data_gam: pd.DataFrame, n_rejilla: int = 40):
        formula = " + ".join(TERMS_GAM[t].format(dof=config.DOF_SPLINE) for t in TERMS_GAM)
        self.X = patsy.dmatrix(formula, data_gam, return_type="dataframe")
        self.info = self.X.design_info
        self.y = data_gam["accuracy"].to_numpy(float)
        self.genus = data_gam["genus"].to_numpy()
        self.n_cols = {t: np.r_[self.info.term_name_slices[TERMS_GAM[t].format(dof=config.DOF_SPLINE)]]
                         for t in TERMS_GAM}
        self.contrasts: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        for t in TERMS_GAM:
            variable = VARIABLE_TERM[t]
            for label, (a, b) in self._values_contrast(data_gam, variable).items():
                self.contrasts[(t, label)] = (self._scenario(data_gam, variable, a),
                                                  self._scenario(data_gam, variable, b))
        self.rejillas: dict[str, tuple[np.ndarray, list[np.ndarray]]] = {}
        for t in ("timing", "phenological_stage"):
            variable = VARIABLE_TERM[t]
            values = np.linspace(*data_gam[variable].quantile([0.05, 0.95]), n_rejilla)
            self.rejillas[t] = (values, [self._scenario(data_gam, variable, v) for v in values])

    def _scenario(self, data_gam: pd.DataFrame, variable: str, value) -> np.ndarray:
        return np.asarray(patsy.build_design_matrices([self.info], data_gam.assign(**{variable: value}))[0])

    @staticmethod
    def _values_contrast(data_gam: pd.DataFrame, variable: str) -> dict[str, tuple]:
        if not pd.api.types.is_numeric_dtype(data_gam[variable]):
            levels = sorted(data_gam[variable].unique())
            return {f"{level} vs. {levels[0]}": (levels[0], level) for level in levels[1:]}
        low, height = data_gam[variable].quantile([0.25, 0.75])
        return {f"P75 ({height:.0f}) vs. P25 ({low:.0f})": (low, height)}


def _fit_penalized(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    alpha = np.full(X.shape[1], 1 / (len(y) * config.SCALE_PRIOR_GAM ** 2))
    alpha[0] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(sm.GLM(y, X, family=sm.families.Binomial()).fit_regularized(alpha=alpha, L1_wt=0.0).params)


def _deviance(X: np.ndarray, y: np.ndarray, beta: np.ndarray) -> float:
    p = np.clip(1 / (1 + np.exp(-(X @ beta))), 1e-12, 1 - 1e-12)
    return float(-2 * np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _probability(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(X @ beta)))


def gam_accuracy(data_gam: pd.DataFrame, n_bootstrap: int = config.N_BOOTSTRAP_GAM,
                seed: int = config.SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    design = _DesignGAM(data_gam)
    X, y = design.X.to_numpy(), design.y
    beta = _fit_penalized(X, y)
    d_full = _deviance(X, y, beta)
    p0 = np.clip(y.mean(), 1e-12, 1 - 1e-12)
    d_null = float(-2 * np.sum(y * np.log(p0) + (1 - y) * np.log(1 - p0)))
    rows = []
    for t, n_cols in design.n_cols.items():
        rest = np.setdiff1d(np.arange(X.shape[1]), n_cols)
        d_without = _deviance(X[:, rest], y, _fit_penalized(X[:, rest], y))
        rows.append({"term": t, "dof": len(n_cols),
                      "explained_deviance_unique_pct": 100 * (d_without - d_full) / d_null})
    terms = pd.DataFrame(rows)
    terms.attrs["explained_deviance_total_pct"] = 100 * (1 - d_full / d_null)

    def effects(b: np.ndarray, idx: np.ndarray) -> tuple[dict, dict]:
        ame = {c: float(np.mean(_probability(x1[idx], b) - _probability(x0[idx], b)))
               for c, (x0, x1) in design.contrasts.items()}
        curves = {t: np.array([np.mean(_probability(x[idx], b)) for x in scenarios])
                  for t, (_, scenarios) in design.rejillas.items()}
        return ame, curves

    all_items = np.arange(len(y))
    ame_obs, curves_obs = effects(beta, all_items)
    rows_genus = pd.Series(all_items).groupby(design.genus).apply(np.asarray)
    genera = rows_genus.index.to_numpy()
    generator = np.random.default_rng(seed)
    ame_boot = {c: [] for c in ame_obs}
    curves_boot = {t: [] for t in curves_obs}
    for _ in range(n_bootstrap):
        idx = np.concatenate([rows_genus[g] for g in generator.choice(genera, len(genera), replace=True)])
        if y[idx].min() == y[idx].max():
            continue
        b = _fit_penalized(X[idx], y[idx])
        ame, curves = effects(b, idx)
        for c, v in ame.items():
            ame_boot[c].append(v)
        for t, v in curves.items():
            curves_boot[t].append(v)

    table_effects = pd.DataFrame([{"term": t, "contrast": label, "effect_pp": 100 * v,
                                   "ic95_inf_pp": 100 * np.quantile(ame_boot[(t, label)], 0.025),
                                   "ic95_sup_pp": 100 * np.quantile(ame_boot[(t, label)], 0.975),
                                   "n_bootstrap": len(ame_boot[(t, label)])}
                                  for (t, label), v in ame_obs.items()])
    table_curves = pd.concat([pd.DataFrame({"term": t, "x": design.rejillas[t][0], "p_accuracy": curves_obs[t],
                                            "ic95_inf": np.quantile(np.vstack(curves_boot[t]), 0.025, axis=0),
                                            "ic95_sup": np.quantile(np.vstack(curves_boot[t]), 0.975, axis=0)})
                              for t in curves_obs], ignore_index=True)
    return terms, table_effects, table_curves


def table_for_gam(predictions: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    table = predictions.join(cov, on="accession")
    table = table[table["n_genus"] >= config.MIN_ACCESSIONS_GENUS].copy()
    table["accuracy"] = (table["predicted"].astype(str) == table["true_genus"].astype(str)).astype(int)
    table["taxonomic_group"] = taxonomic_group(table["genus"]).astype(object)
    table["functional_group"] = table["functional_group"].astype(object)
    return table.reset_index(drop=True)


def _cv_multinomial(Z_spectrum: np.ndarray | None, W: np.ndarray | None, y: np.ndarray,
                    seed: int = config.SEED) -> np.ndarray:
    y = np.asarray(y, dtype=object)
    predicted = np.empty(len(y), dtype=object)
    outer_fold = StratifiedKFold(n_splits=config.N_FOLDS_OUTER, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        partitions = list(outer_fold.split(np.zeros(len(y)), y))

        def matrix(tr, te):
            parts_tr, parts_te = [], []
            if Z_spectrum is not None:
                blocks, n_pc = Z_spectrum
                a, b = logistic._components(blocks, tr, te, n_pc)
                parts_tr.append(a)
                parts_te.append(b)
            if W is not None:
                mean, sd = W[tr].mean(axis=0), W[tr].std(axis=0)
                sd[sd == 0] = 1.0
                parts_tr.append((W[tr] - mean) / sd)
                parts_te.append((W[te] - mean) / sd)
            return np.hstack(parts_tr), np.hstack(parts_te)

        for i_tr, i_te in partitions:
            inner = StratifiedKFold(n_splits=config.N_FOLDS_INNER, shuffle=True, random_state=seed)
            hits = {C: [] for C in config.GRID_C_LOGISTIC}
            for a, b in inner.split(i_tr, y[i_tr]):
                X_a, X_b = matrix(i_tr[a], i_tr[b])
                for C in config.GRID_C_LOGISTIC:
                    hits[C].append(np.mean(logistic._fit(X_a, y[i_tr[a]], C).predict(X_b) == y[i_tr[b]]))
            C = max(hits, key=lambda c: (np.mean(hits[c]), -c))
            X_tr, X_te = matrix(i_tr, i_te)
            predicted[i_te] = logistic._fit(X_tr, y[i_tr], C).predict(X_te)
    return predicted


def decomposition_multinomial(d: data.DataApproach, cov: pd.DataFrame, n_pc: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    c = cov.reindex(d.accessions)
    b = blocks_accession(c)
    covariates = {"timing": b["timing"], "phenology": b["phenology"], "functional_group": b["functional_group"]}
    spectrum = (d.blocks, n_pc)
    y = d.genus
    models_cv = {"spectrum": (spectrum, None),
                  **{k: (None, v) for k, v in covariates.items()},
                  "covariates": (None, np.hstack(list(covariates.values()))),
                  "full": (spectrum, np.hstack(list(covariates.values())))}
    for k in covariates:
        models_cv[f"full_without_{k}"] = (spectrum, np.hstack([v for o, v in covariates.items() if o != k]))
    results = Parallel(n_jobs=config.N_JOBS)(delayed(_cv_multinomial)(Z, W, y) for Z, W in models_cv.values())
    predictions = dict(zip(models_cv, results))
    resamples = logistic.interval_bootstrap(y, predictions)
    rows = []
    for name, predicted in predictions.items():
        rows.append({"model": name, "accuracy": float(np.mean(predicted == y)),
                      "balanced_accuracy": float(balanced_accuracy_score(y.astype(str), predicted.astype(str))),
                      "accuracy_ic95_inf": float(np.quantile(resamples[name][:, 0], 0.025)),
                      "accuracy_ic95_sup": float(np.quantile(resamples[name][:, 0], 0.975))})
    table = pd.DataFrame(rows)
    unique = []
    reduced_all = {"spectrum": "covariates", **{k: f"full_without_{k}" for k in covariates}}
    for block, reduced_model in reduced_all.items():
        diff = resamples["full"] - resamples[reduced_model]
        unique.append({"block": block,
                       "unique_contribution_accuracy": float(np.mean(predictions["full"] == y)
                                                            - np.mean(predictions[reduced_model] == y)),
                       "ic95_inf": float(np.quantile(diff[:, 0], 0.025)), "ic95_sup": float(np.quantile(diff[:, 0], 0.975)),
                       "unique_contribution_balanced": float(
                           balanced_accuracy_score(y.astype(str), predictions["full"].astype(str))
                           - balanced_accuracy_score(y.astype(str), predictions[reduced_model].astype(str))),
                       "balanced_ic95_inf": float(np.quantile(diff[:, 1], 0.025)),
                       "balanced_ic95_sup": float(np.quantile(diff[:, 1], 0.975))})
    return table, pd.DataFrame(unique)


def components_logistic(folder: Path) -> dict[str, int]:
    path = folder / "56_metrics_models.csv"
    if not path.exists():
        raise FileNotFoundError("Missing 56_metrics_models.csv: run pipeline 56 (logistic baseline) first.")
    table = pd.read_csv(path, encoding="utf-8-sig")
    table = table[table["model"] == "logistic"].set_index("approach")
    return {e: int(np.median(eval(v))) for e, v in table["components_per_fold"].items()}


def _read_predictions(folder: Path) -> dict[tuple[str, str], pd.DataFrame]:
    output = {}
    p41 = pd.read_csv(folder / "41_predictions_per_accession.csv", encoding="utf-8-sig")
    p56 = pd.read_csv(folder / "56_predictions_logistic.csv", encoding="utf-8-sig")
    for approach in config.APPROACHES:
        sub = p56[p56["approach"] == approach.key]
        output[("logistic", approach.key)] = sub.rename(columns={"logistic": "predicted"})[
            ["accession", "true_genus", "predicted"]]
        for model in ("plsda", "rf"):
            output[(model, approach.key)] = p41.rename(columns={f"{model}_{approach.key}": "predicted"})[
                ["accession", "true_genus", "predicted"]].dropna()
    return output


SOURCE_EN = {"timing": "Sampling date", "phenology": "Phenology", "functional_group": "Functional group",
             "taxonomy": "Taxonomy (genus)", "shared": "Shared (confounded)", "total": "Total explained",
             "residual": "Residual", "flight_date": "Flight date", "phenological_stage": "Phenological stage at flight",
             "tribe": "Tribe", "genus": "Genus within tribe", "genotype": "Genotype within genus",
             "date_x_genotype": "Flight date × genotype"}


def table_article_partition(partition: pd.DataFrame, plot: pd.DataFrame) -> pd.DataFrame:
    a = partition[partition["functional_group_as"] == "plant type"]
    rows = [{"Level": "Accession", "Approach": config.APPROACH_PER_KEY[r.approach].name_short,
              "Source": SOURCE_EN.get(r.block, r.block),
              "Alone (adj. R², %)": "" if pd.isna(r.r2_adjusted_only) else f"{r.r2_adjusted_only * 100:.1f}",
              "Unique / increment (%)": f"{r.r2_adjusted_unique * 100:.1f}",
              "p (permutation)": "" if pd.isna(getattr(r, "p_unique", np.nan)) else
              ("< 0.001" if r.p_unique < 0.001 else f"{r.p_unique:.3f}")}
             for r in a.itertuples()]
    b = plot[plot["order"] == "timing_first"]
    rows += [{"Level": "UAV plot × flight (ω²)", "Approach": "UAV only", "Source": SOURCE_EN.get(r.block, r.block),
               "Alone (adj. R², %)": "", "Unique / increment (%)": f"{max(r.omega2, 0) * 100:.1f}",
               "p (permutation)": ""} for r in b.itertuples()]
    return pd.DataFrame(rows)


def _save(table: pd.DataFrame, folder: Path, name: str) -> None:
    table.to_csv(folder / f"{PREFIX}{name}.csv", index=False, encoding="utf-8-sig")


_COUNTS_PLOT = ("n_plots_flight", "n_plots", "n_flights", "n_accessions")


def save_counts_plot(table: pd.DataFrame) -> pd.DataFrame:
    return table.assign(**{k: table.attrs[k] for k in _COUNTS_PLOT if k in table.attrs})


def read_counts_plot(table: pd.DataFrame) -> pd.DataFrame:
    present = [k for k in _COUNTS_PLOT if k in table.columns]
    output = table.drop(columns=present)
    output.attrs.update({k: int(table[k].iloc[0]) for k in present})
    return output


def _read(folder: Path, name: str) -> pd.DataFrame:
    path = folder / f"{PREFIX}{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}: run the part that generates it first (without --parts).")
    return pd.read_csv(path, encoding="utf-8-sig")


def _first(table: pd.DataFrame, n_cols: tuple[str, ...]) -> pd.DataFrame:
    return table[list(n_cols) + [c for c in table.columns if c not in n_cols]]


def part_a(approaches: dict, cov: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows_a, rows_sec = [], []
    for approach in config.APPROACHES:
        d = approaches[approach.key]
        c = cov.reindex(d.accessions)
        Y = _response_standardized(d)
        blocks = blocks_accession(c)
        start = time.time()
        rows_a.append(variance_partition(Y, blocks).assign(approach=approach.key, functional_group_as="plant type"))
        alternative = {**blocks, "functional_group": dummies(c["habit"])}
        rows_a.append(variance_partition(Y, alternative).assign(approach=approach.key,
                                                                 functional_group_as="growth habit"))
        sequence = [("timing", blocks["timing"]), ("phenology", blocks["phenology"]),
                     ("functional_group", blocks["functional_group"]),
                     ("tribe", dummies(c["genus"].map(phylogeny.CLASSIFICATION["tribe"]))),
                     ("genus", blocks["taxonomy"])]
        rows_sec.append(partition_sequential(Y, sequence).assign(approach=approach.key))
        print(f"  {approach.name_short}: done [{time.time() - start:.0f} s]", flush=True)
    return (_first(pd.concat(rows_a, ignore_index=True), ("approach", "functional_group_as")),
            _first(pd.concat(rows_sec, ignore_index=True), ("approach",)))


def part_c(folder: Path, cov: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows_t, rows_e, rows_c = [], [], []
    for (model, approach), pred in _read_predictions(folder).items():
        start = time.time()
        data_gam = table_for_gam(pred, cov)
        terms, effects, curves = gam_accuracy(data_gam)
        key = {"model": model, "approach": approach, "n_accessions": len(data_gam),
                 "n_genera": data_gam["genus"].nunique(), "accuracy_mid": data_gam["accuracy"].mean(),
                 "explained_deviance_total_pct": terms.attrs["explained_deviance_total_pct"]}
        rows_t.append(terms.assign(**key))
        rows_e.append(effects.assign(model=model, approach=approach))
        rows_c.append(curves.assign(model=model, approach=approach))
        print(f"  {model:9s} {approach:9s}: n = {len(data_gam)}, explained deviance "
              f"{key['explained_deviance_total_pct']:.1f} %  [{time.time() - start:.0f} s]", flush=True)
    return (_first(pd.concat(rows_t, ignore_index=True), ("model", "approach")),
            _first(pd.concat(rows_e, ignore_index=True), ("model", "approach")),
            pd.concat(rows_c, ignore_index=True))


def part_d(folder: Path, approaches: dict, cov: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_pc = components_logistic(folder)
    rows_m, rows_u = [], []
    for approach in config.APPROACHES:
        start = time.time()
        table_m, table_u = decomposition_multinomial(approaches[approach.key], cov, n_pc[approach.key])
        rows_m.append(table_m.assign(approach=approach.key, n_components_spectrum=n_pc[approach.key]))
        rows_u.append(table_u.assign(approach=approach.key))
        print(f"  {approach.name_short}: done [{time.time() - start:.0f} s]", flush=True)
    return (_first(pd.concat(rows_m, ignore_index=True), ("approach",)),
            _first(pd.concat(rows_u, ignore_index=True), ("approach",)))


def execute(output: str | Path | None = None, verbose: bool = False, parts: str = "ABCD") -> dict[str, pd.DataFrame]:
    folder = data.ensure_output_folder(output)
    parts = parts.upper()
    print("Loading data, approaches and covariates...", flush=True)
    approaches = data.load_approach_data(verbose=verbose) if set(parts) & set("ABD") else None
    cov = data.load_covariates()
    _save(cov.reset_index(), folder, "covariates_per_accession")

    if "A" in parts:
        print("\n[A] Partitioning of spectral variance per accession...", flush=True)
        table_a, table_sec = part_a(approaches, cov)
        _save(table_a, folder, "variance_partition_accession")
        _save(table_sec, folder, "partition_sequential_accession")
        view = table_a[table_a["functional_group_as"] == "plant type"]
        print(view[["approach", "block", "r2_adjusted_only", "r2_adjusted_unique", "p_unique"]].round(3)
              .to_string(index=False))
    else:
        table_a = _read(folder, "variance_partition_accession")
        table_sec = _read(folder, "partition_sequential_accession")

    if "B" in parts:
        print("\n[B] Plot-level partitioning (UAV: replicates and flights)...", flush=True)
        names_uav = approaches["uav"].names_blocks[0]
        table_b = partition_plots(load_uav_per_plot(names_uav, verbose=verbose), names_uav, cov)
        _save(save_counts_plot(table_b), folder, "variance_partition_plot_uav")
        print(f"  {table_b.attrs['n_plots_flight']} plot×flight ({table_b.attrs['n_plots']} plots, "
              f"{table_b.attrs['n_flights']} flights, {table_b.attrs['n_accessions']} accessions)")
        print(table_b[["order", "block", "dof_block", "eta2", "omega2"]].round(3).to_string(index=False))
    else:
        table_b = read_counts_plot(_read(folder, "variance_partition_plot_uav"))

    if "C" in parts:
        print("\n[C] Penalized binomial GAM of classification accuracy...", flush=True)
        table_t, table_e, table_curves = part_c(folder, cov)
        _save(table_t, folder, "gam_accuracy_terms")
        _save(table_e, folder, "gam_accuracy_marginal_effects")
        _save(table_curves, folder, "gam_accuracy_curves")
        view = table_e[table_e["model"] == "plsda"]
        print(view[["approach", "term", "contrast", "effect_pp", "ic95_inf_pp", "ic95_sup_pp"]].round(1)
              .to_string(index=False))
    else:
        table_t = _read(folder, "gam_accuracy_terms")
        table_e = _read(folder, "gam_accuracy_marginal_effects")
        table_curves = _read(folder, "gam_accuracy_curves")

    if "D" in parts:
        print("\n[D] Multinomial decomposition of predictive ability...", flush=True)
        table_m, table_u = part_d(folder, approaches, cov)
        _save(table_m, folder, "multinomial_models")
        _save(table_u, folder, "multinomial_unique_contribution")
        print(table_m[["approach", "model", "accuracy", "balanced_accuracy"]].round(3).to_string(index=False))
        print(table_u[["approach", "block", "unique_contribution_accuracy", "ic95_inf", "ic95_sup"]].round(3)
              .to_string(index=False))
    else:
        table_m = _read(folder, "multinomial_models")
        table_u = _read(folder, "multinomial_unique_contribution")

    _save(table_article_partition(table_a, table_b), folder, "table_article_partition")
    charts.figure_variation_sources(table_a, table_m, table_b, table_u,
                                      charts.by_language(NAME_BLOCK, NAME_BLOCK_EN),
                                      folder / f"{PREFIX}variation_sources")
    charts.figure_gam_accuracy(table_t, table_curves, table_e, charts.by_language(NAME_TERM, NAME_TERM_EN),
                                folder / f"{PREFIX}gam_accuracy")
    print(f"\nDone. Results in: {folder}", flush=True)
    return {"partition": table_a, "sequential": table_sec, "plot": table_b, "gam_terms": table_t,
            "gam_effects": table_e, "multinomial": table_m, "multinomial_unique": table_u}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline 57: sources of variation.")
    parser.add_argument("--output", default=None, help="Output folder (default config.OUTPUT_FOLDER).")
    parser.add_argument("--verbose", action="store_true", help="Print the data loading summary.")
    parser.add_argument("--parts", default="ABCD",
                        help="Parts to run (A, B, C, D; e.g. C); the others are read from their CSV.")
    arguments = parser.parse_args(argv)
    execute(arguments.output, arguments.verbose, arguments.parts)


if __name__ == "__main__":
    main()
