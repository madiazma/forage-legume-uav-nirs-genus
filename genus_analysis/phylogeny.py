from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

from . import config, data, charts, metrics

PREFIX = "55_"

_CLASSIFICATION = {
    "Bauhinia": ("Cercidoideae", "Cercidoideae", "Cercideae"),
    "Chamaecrista": ("Caesalpinioideae", "Cassieae", "Cassieae"),
    "Desmanthus": ("Caesalpinioideae", "Mimosoid", "Mimoseae"),
    "Mimosa": ("Caesalpinioideae", "Mimosoid", "Mimoseae"),
    "Zapoteca": ("Caesalpinioideae", "Mimosoid", "Ingeae"),
    "Crotalaria": ("Papilionoideae", "Genistoid", "Crotalarieae"),
    "Aeschynomene": ("Papilionoideae", "Dalbergioid", "Dalbergieae"),
    "Arachis": ("Papilionoideae", "Dalbergioid", "Dalbergieae"),
    "Stylosanthes": ("Papilionoideae", "Dalbergioid", "Dalbergieae"),
    "Dalea": ("Papilionoideae", "Dalbergioid", "Amorpheae"),
    "Indigofera": ("Papilionoideae", "NPAAA", "Indigofereae"),
    "Coursetia": ("Papilionoideae", "Robinioid", "Robinieae"),
    "Sesbania": ("Papilionoideae", "Robinioid", "Sesbanieae"),
    "Tephrosia": ("Papilionoideae", "Millettioid", "Millettieae"),
    **{g: ("Papilionoideae", "Millettioid", "Desmodieae")
       for g in ("Desmodium", "Alysicarpus", "Codariocalyx", "Christia", "Uraria", "Tadehagi", "Dendrolobium")},
    **{g: ("Papilionoideae", "Millettioid", "Phaseoleae s.l.")
       for g in ("Centrosema", "Clitoria", "Canavalia", "Dioclea", "Cratylia", "Galactia", "Lablab", "Vigna",
                 "Macroptilium", "Cajanus", "Eriosema", "Flemingia", "Calopogonium", "Pachyrhizus", "Pueraria",
                 "Mucuna")},
}
CLASSIFICATION = pd.DataFrame.from_dict(_CLASSIFICATION, orient="index", columns=["subfamily", "clade", "tribe"])
CLASSIFICATION.index.name = "genus"


_TOKENS_NEWICK = re.compile(r"\(|\)|,|;|:[^,();\[]+|\[[^\]]*\]|[^,();:\[]+")


def read_newick(text: str) -> tuple[np.ndarray, np.ndarray, dict[int, str]]:
    parent: list[int] = []
    length: list[float] = []
    leaves: dict[int, str] = {}
    actual, last, prior = -1, -1, ""

    def new(p: int) -> int:
        parent.append(p)
        length.append(0.0)
        return len(parent) - 1

    for token in _TOKENS_NEWICK.findall(text):
        if token == "(":
            actual = last = new(actual)
        elif token == ")":
            last, actual = actual, parent[actual]
        elif token == ",":
            last = -1
        elif token == ";":
            break
        elif token.startswith(":"):
            length[last] = float(token[1:])
        elif token.startswith("["):
            continue
        elif prior != ")":
            last = new(actual)
            leaves[last] = token.strip().strip("'")
        prior = token
    return np.asarray(parent), np.asarray(length), leaves


def _depths(parent: np.ndarray, length: np.ndarray) -> np.ndarray:
    depth = np.zeros(len(parent))
    for node in range(1, len(parent)):
        depth[node] = depth[parent[node]] + length[node]
    return depth


def patristic_distances(parent: np.ndarray, depth: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    paths = []
    for node in nodes:
        route = [node]
        while parent[route[-1]] >= 0:
            route.append(parent[route[-1]])
        paths.append(route[::-1])
    long = max(map(len, paths))
    P = np.full((len(nodes), long), -1)
    for i, route in enumerate(paths):
        P[i, :len(route)] = route
    D = np.zeros((len(nodes), len(nodes)))
    for i in range(len(nodes)):
        common = np.cumprod((P == P[i]) & (P >= 0), axis=1).sum(axis=1)
        mrca = P[i, common - 1]
        D[i] = depth[nodes[i]] + depth[nodes] - 2 * depth[mrca]
    return D


def phylogenetic_distance_genera(path_tree: str | Path, genera: list[str],
                                   max_species: int = config.MAX_SPECIES_PER_GENUS,
                                   seed: int = config.SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    parent, length, leaves = read_newick(Path(path_tree).read_text(encoding="utf-8"))
    depth = _depths(parent, length)
    per_genus: dict[str, list[int]] = {g: [] for g in genera}
    for node, name in leaves.items():
        genus = name.split("_")[0]
        if genus in per_genus:
            per_genus[genus].append(node)
    absent = [g for g, nodes in per_genus.items() if not nodes]
    if absent:
        raise ValueError(f"Genera missing from the tree: {absent}")

    generator = np.random.default_rng(seed)
    chosen_items, labels, sampling = [], [], []
    for g in genera:
        nodes = np.sort(per_genus[g])
        use = nodes if len(nodes) <= max_species else np.sort(generator.choice(nodes, max_species, replace=False))
        chosen_items.extend(use)
        labels.extend([g] * len(use))
        sampling.append({"genus": g, "species_in_tree": len(nodes), "species_used": len(use)})
    D = patristic_distances(parent, depth, np.asarray(chosen_items))
    labels = np.asarray(labels)

    matrix = pd.DataFrame(0.0, index=genera, columns=genera)
    for i, a in enumerate(genera):
        for b in genera[i + 1:]:
            value = float(np.median(D[np.ix_(labels == a, labels == b)]))
            matrix.loc[a, b] = matrix.loc[b, a] = value
    matrix.index.name = "genus"
    return matrix, pd.DataFrame(sampling)


def load_phylogenetic_distance(genera: list[str], rebuild: bool = False) -> pd.DataFrame:
    path = config.PATH_PHYLOGENETIC_DISTANCE
    if path.exists() and not rebuild:
        matrix = pd.read_csv(path, index_col=0, encoding="utf-8-sig")
        if set(genera) <= set(matrix.index):
            return matrix.loc[genera, genera]
    if not config.PATH_MEGATREE.exists():
        raise FileNotFoundError(f"Megatree not found '{config.PATH_MEGATREE}'. Download it from "
                                "https://github.com/FePhyFoFum/big_seed_plant_trees/releases (v0.1, ALLMB.tre).")
    print(f"  Computing D_phylo from {config.PATH_MEGATREE.name} (~1 min)...", flush=True)
    matrix, sampling = phylogenetic_distance_genera(config.PATH_MEGATREE, sorted(genera))
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix.round(4).to_csv(path, encoding="utf-8-sig")
    sampling.to_csv(path.with_name(path.stem + "_sampling.csv"), index=False, encoding="utf-8-sig")
    return matrix.loc[genera, genera]


def distance_spectral_genera(X: np.ndarray, genus: np.ndarray, genera: list[str]) -> pd.DataFrame:
    centroids = np.vstack([X[genus == g].mean(axis=0) for g in genera])
    return pd.DataFrame(squareform(pdist(centroids)), index=genera, columns=genera)


def difference_date_genera(date: pd.Series, genus: pd.Series, genera: list[str]) -> pd.DataFrame:
    days = pd.to_datetime(date, errors="coerce")
    mean = (days - days.min()).dt.days.groupby(genus).mean().reindex(genera).to_numpy()
    return pd.DataFrame(np.abs(mean[:, None] - mean[None, :]), index=genera, columns=genera)


def _triangle(M: np.ndarray) -> np.ndarray:
    return M[np.triu_indices_from(M, k=1)]


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def _ranges(M: np.ndarray) -> np.ndarray:
    R = np.zeros_like(M, dtype=float)
    R[np.triu_indices_from(M, k=1)] = rankdata(_triangle(M))
    return R + R.T


def mantel(X: np.ndarray, Y: np.ndarray, Z: np.ndarray | None = None,
           n_permutations: int = config.N_PERMUTATIONS_MANTEL, seed: int = config.SEED) -> dict[str, float]:
    RX, RY = _ranges(X), _ranges(Y)
    y = _triangle(RY)
    z = _triangle(_ranges(Z)) if Z is not None else None
    r_yz = _pearson(y, z) if z is not None else 0.0

    def statistic(x: np.ndarray) -> float:
        r_xy = _pearson(x, y)
        if z is None:
            return r_xy
        r_xz = _pearson(x, z)
        return (r_xy - r_xz * r_yz) / np.sqrt((1 - r_xz ** 2) * (1 - r_yz ** 2))

    observed = statistic(_triangle(RX))
    generator = np.random.default_rng(seed)
    nulls = np.empty(n_permutations)
    for i in range(n_permutations):
        p = generator.permutation(len(X))
        nulls[i] = statistic(_triangle(RX[np.ix_(p, p)]))
    return {"r_mantel": observed, "p_mantel": float((np.sum(nulls >= observed) + 1) / (n_permutations + 1)),
            "null_p95": float(np.quantile(nulls, 0.95))}


def contrast_per_group(D: pd.DataFrame, group: pd.Series, n_permutations: int = config.N_PERMUTATIONS_MANTEL,
                        seed: int = config.SEED) -> pd.DataFrame:
    M = D.to_numpy()
    labels = group.reindex(D.index).to_numpy()
    generator = np.random.default_rng(seed)
    permutations = [generator.permutation(labels) for _ in range(n_permutations)]

    def difference(lab: np.ndarray, g: str) -> tuple[float, float]:
        within = lab == g
        block = M[np.ix_(within, within)]
        return float(block[np.triu_indices_from(block, k=1)].mean()), float(M[np.ix_(within, ~within)].mean())

    rows = []
    for g, n in pd.Series(labels).value_counts().items():
        if n < 2 or n == len(labels):
            continue
        within, out = difference(labels, g)
        nulls = np.array([np.subtract(*difference(p, g)) for p in permutations])
        rows.append({"group": g, "n_genera": int(n), "d_mean_within": within, "d_mean_toward_out": out,
                      "ratio_within_out": within / out,
                      "p_permutation": float((np.sum(nulls <= within - out) + 1) / (n_permutations + 1))})
    return pd.DataFrame(rows)


def comparison_focal(D_sp: pd.DataFrame, D_phylo: pd.DataFrame, focal: tuple[str, ...],
                      contrast: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    for f in (g for g in focal if g in D_sp.index):
        span = D_sp.loc[f].drop(f).rank(method="min")
        for other in (g for g in (*focal, *contrast) if g != f and g in D_sp.index):
            rows.append({"genus": f, "compared_with": other,
                          "kind": "focal" if other in focal else "contrast",
                          "d_spectral": D_sp.loc[f, other], "d_phylogenetic_Ma": D_phylo.loc[f, other],
                          "span_spectral": int(span[other]), "n_genera_compared": len(span)})
    return pd.DataFrame(rows)


def _read_predictions(folder: Path) -> list[tuple[str, str, pd.Series, pd.Series]]:
    output = []
    for name, n_cols in (("40_predictions_per_accession.csv", {"unsupervised": "assigned_genus_{}"}),
                             ("41_predictions_per_accession.csv", {"plsda": "plsda_{}", "rf": "rf_{}"})):
        path = folder / name
        if not path.exists():
            print(f"  Warning: missing {name}; skipped (run pipeline {name[:2]}).", flush=True)
            continue
        table = pd.read_csv(path, encoding="utf-8-sig")
        for method, pattern in n_cols.items():
            for approach in config.APPROACHES:
                output.append((method, approach.key, table["true_genus"], table[pattern.format(approach.key)]))
    return output


def errors_phylogenetic(true: np.ndarray, predicted: np.ndarray, D_phylo: pd.DataFrame,
                          n_permutations: int = config.N_PERMUTATIONS_MANTEL,
                          seed: int = config.SEED) -> dict[str, float]:
    idx = pd.Index(D_phylo.index)
    valid_mask = np.isin(true, idx) & np.isin(predicted, idx)
    true, predicted = np.asarray(true)[valid_mask], np.asarray(predicted)[valid_mask]
    errors = true != predicted
    r, p = idx.get_indexer(true[errors]), idx.get_indexer(predicted[errors])
    M = D_phylo.to_numpy()
    tribe = CLASSIFICATION["tribe"].reindex(idx).to_numpy()
    subfamily = CLASSIFICATION["subfamily"].reindex(idx).to_numpy()
    if len(r) == 0:
        return {"n_evaluated": int(valid_mask.sum()), "n_errors": 0}

    generator = np.random.default_rng(seed)
    null_mean, null_tribe = np.empty(n_permutations), np.empty(n_permutations)
    for i in range(n_permutations):
        q = generator.permutation(p)
        keeps_error = q != r
        null_mean[i] = M[r[keeps_error], q[keeps_error]].mean()
        null_tribe[i] = np.mean(tribe[r[keeps_error]] == tribe[q[keeps_error]])
    d = M[r, p]
    return {
        "n_evaluated": int(len(true)), "n_errors": int(len(r)),
        "d_phylo_mean_errors_Ma": float(d.mean()), "d_phylo_median_errors_Ma": float(np.median(d)),
        "d_phylo_mean_null_Ma": float(null_mean.mean()), "null_p05_Ma": float(np.quantile(null_mean, 0.05)), "null_p95_Ma": float(np.quantile(null_mean, 0.95)),
        "p_errors_closer": float((np.sum(null_mean <= d.mean()) + 1) / (n_permutations + 1)),
        "prop_errors_same_tribe": float(np.mean(tribe[r] == tribe[p])),
        "prop_same_tribe_null": float(null_tribe.mean()),
        "prop_errors_same_subfamily": float(np.mean(subfamily[r] == subfamily[p])),
    }


def errors_per_tribe(true: np.ndarray, predicted: np.ndarray, genera: pd.Index,
                      min_errors: int = config.MIN_ERRORS_TRIBE,
                      n_permutations: int = config.N_PERMUTATIONS_MANTEL,
                      seed: int = config.SEED) -> pd.DataFrame:
    tribe = CLASSIFICATION["tribe"]
    tribes_valid = set(tribe.reindex(genera).value_counts().loc[lambda s: s >= 2].index)
    valid_mask = np.isin(true, genera) & np.isin(predicted, genera)
    true, predicted = np.asarray(true)[valid_mask], np.asarray(predicted)[valid_mask]
    errors = true != predicted
    true, predicted = true[errors], predicted[errors]
    t_true, t_pred = tribe.reindex(true).to_numpy(), tribe.reindex(predicted).to_numpy()
    evaluated = [t for t in pd.unique(t_true) if t in tribes_valid and np.sum(t_true == t) >= min_errors]
    if not evaluated:
        return pd.DataFrame()

    generator = np.random.default_rng(seed)
    nulls = {t: np.full(n_permutations, np.nan) for t in evaluated}
    for i in range(n_permutations):
        order = generator.permutation(len(predicted))
        keeps_error = predicted[order] != true
        t_shuffled = t_pred[order]
        for t in evaluated:
            filt = (t_true == t) & keeps_error
            if filt.any():
                nulls[t][i] = np.mean(t_shuffled[filt] == t)
    rows = []
    for t in evaluated:
        of_the_tribe = t_true == t
        observed = float(np.mean(t_pred[of_the_tribe] == t))
        null = nulls[t][~np.isnan(nulls[t])]
        rows.append({"tribe": t, "n_genera_tribe": int(np.sum(tribe.reindex(genera) == t)),
                      "n_errors": int(of_the_tribe.sum()), "n_errors_within_tribe": int(np.sum(t_pred[of_the_tribe] == t)),
                      "prop_within_tribe": observed, "prop_within_tribe_null": float(null.mean()),
                      "p_permutation": float((np.sum(null >= observed) + 1) / (len(null) + 1))})
    return pd.DataFrame(rows)


def phylogenetic_order(D_phylo: pd.DataFrame) -> list[str]:
    condensed = squareform(D_phylo.to_numpy(), checks=False)
    tree = optimal_leaf_ordering(linkage(condensed, method="average"), condensed)
    leaves = list(D_phylo.index[leaves_list(tree)])
    position = pd.Series(range(len(leaves)), index=leaves)
    table = CLASSIFICATION.reindex(leaves).assign(position=position)
    for level in ("subfamily", "clade", "tribe"):
        table[f"order_{level}"] = table.groupby(level)["position"].transform("min")
    return list(table.sort_values(["order_subfamily", "order_clade", "order_tribe", "position"]).index)


def confusion_matrix_percent(true: np.ndarray, predicted: np.ndarray, order: list[str]) -> pd.DataFrame:
    table = pd.crosstab(pd.Series(true, name="true_genus"), pd.Series(predicted, name="predicted_genus"))
    table = table.reindex(index=order, columns=order, fill_value=0)
    return table.div(table.sum(axis=1).replace(0, np.nan), axis=0) * 100


def detail_confusions(true: pd.Series, predicted: pd.Series, D_phylo: pd.DataFrame) -> pd.DataFrame:
    table = metrics.confusions(true.astype(str).to_numpy(), predicted.astype(str).to_numpy())
    table = table[(table["true_genus"] != table["predicted_genus"])
                  & table["true_genus"].isin(D_phylo.index) & table["predicted_genus"].isin(D_phylo.index)].copy()
    table["d_phylogenetic_Ma"] = [D_phylo.loc[a, b] for a, b in zip(table["true_genus"], table["predicted_genus"])]
    for level in ("tribe", "subfamily"):
        table[f"same_{level}"] = (table["true_genus"].map(CLASSIFICATION[level])
                                   == table["predicted_genus"].map(CLASSIFICATION[level]))
    return table


def _pairs_long(D_phylo: pd.DataFrame, D_sp: pd.DataFrame, D_date: pd.DataFrame, approach: str,
                 subset: str, n_acc: pd.Series) -> pd.DataFrame:
    genera = list(D_sp.index)
    i, j = np.triu_indices(len(genera), k=1)
    a, b = np.asarray(genera)[i], np.asarray(genera)[j]
    table = pd.DataFrame({"approach": approach, "subset": subset, "genus_a": a, "genus_b": b,
                          "n_acc_a": n_acc.reindex(a).to_numpy(), "n_acc_b": n_acc.reindex(b).to_numpy(),
                          "d_phylogenetic_Ma": D_phylo.to_numpy()[i, j], "d_spectral": D_sp.to_numpy()[i, j],
                          "d_date_days": D_date.to_numpy()[i, j]})
    for level in ("tribe", "subfamily"):
        table[f"same_{level}"] = (table["genus_a"].map(CLASSIFICATION[level])
                                   == table["genus_b"].map(CLASSIFICATION[level]))
    return table


def execute(output: str | Path | None = None, verbose: bool = False, rebuild: bool = False) -> dict[str, pd.DataFrame]:
    folder = data.ensure_output_folder(output)
    print("Loading data and building the three approaches...", flush=True)
    approaches = data.load_approach_data(verbose=verbose)
    date = data.load_flight_date()
    all_items = sorted({g for d in approaches.values() for g in d.genus if isinstance(g, str)})
    unclassified = sorted(set(all_items) - set(CLASSIFICATION.index))
    if unclassified:
        raise ValueError(f"Genera without classification in phylogeny.CLASSIFICATION: {unclassified}")

    print("\n[1/4] Phylogenetic distance between genera...", flush=True)
    D_phylo_all_items = load_phylogenetic_distance(all_items, rebuild=rebuild)
    D_phylo_all_items.join(CLASSIFICATION).to_csv(folder / f"{PREFIX}phylogenetic_distance_genera.csv",
                                            encoding="utf-8-sig")

    print("\n[2/4] Mantel D_phylo vs. D_spectral per approach...", flush=True)
    rows_mantel, pairs, contrasts, focal = [], [], [], []
    for approach in config.APPROACHES:
        d = approaches[approach.key]
        genus = pd.Series(d.genus, index=d.accessions)
        valid_mask = genus.notna().to_numpy()
        n_acc = genus[valid_mask].value_counts()
        sets = {f"min{config.MIN_ACCESSIONS_DISTANCE}":
                     sorted(n_acc[n_acc >= config.MIN_ACCESSIONS_DISTANCE].index), "all_items": sorted(n_acc.index)}
        for name, genera in sets.items():
            D_sp = distance_spectral_genera(d.X_pca[valid_mask], d.genus[valid_mask], genera)
            D_phylo = D_phylo_all_items.loc[genera, genera]
            D_date = difference_date_genera(date.reindex(genus.index[valid_mask]), genus[valid_mask], genera)
            simple = mantel(D_phylo.to_numpy(), D_sp.to_numpy())
            partial = mantel(D_phylo.to_numpy(), D_sp.to_numpy(), Z=D_date.to_numpy())
            date_phylo = mantel(D_phylo.to_numpy(), D_date.to_numpy())
            rows_mantel.append({
                "approach": approach.key, "subset": name, "n_genera": len(genera),
                "n_pairs": len(genera) * (len(genera) - 1) // 2,
                **simple,
                "r_mantel_partial_date": partial["r_mantel"], "p_mantel_partial_date": partial["p_mantel"],
                "r_mantel_phylo_vs_date": date_phylo["r_mantel"], "p_mantel_phylo_vs_date": date_phylo["p_mantel"],
            })
            pairs.append(_pairs_long(D_phylo, D_sp, D_date, approach.key, name, n_acc))
            for level in ("tribe", "subfamily"):
                c = contrast_per_group(D_sp, CLASSIFICATION[level])
                contrasts.append(c.assign(approach=approach.key, subset=name, level=level))
            if name == "all_items":
                focal.append(comparison_focal(D_sp, D_phylo, config.GENERA_FOCAL, config.GENERA_CONTRAST)
                               .assign(approach=approach.key))
    table_mantel = pd.DataFrame(rows_mantel)
    table_pairs = pd.concat(pairs, ignore_index=True)
    table_contrast = pd.concat(contrasts, ignore_index=True)
    n_cols = ["approach", "subset", "level"]
    table_contrast = table_contrast[n_cols + [c for c in table_contrast.columns if c not in n_cols]]
    table_focal = pd.concat(focal, ignore_index=True)
    table_focal = table_focal[["approach"] + [c for c in table_focal.columns if c != "approach"]]
    for table, name in ((table_mantel, "mantel"), (table_pairs, "pairs_genera"),
                          (table_contrast, "contrast_tribe"), (table_focal, "comparison_focal")):
        table.to_csv(folder / f"{PREFIX}{name}.csv", index=False, encoding="utf-8-sig")
    print(table_mantel.round(3).to_string(index=False))

    print("\n[3/4] Contrast per tribe (genera with all their accessions)...", flush=True)
    view = table_contrast[(table_contrast["subset"] == "all_items") & (table_contrast["level"] == "tribe")]
    print(view[["approach", "group", "n_genera", "ratio_within_out", "p_permutation"]].round(3).to_string(index=False))
    print("\n  Focal (rank 1 = spectrally closest genus):")
    print(table_focal[["approach", "genus", "compared_with", "d_spectral", "d_phylogenetic_Ma", "span_spectral",
                       "n_genera_compared"]].round(2).to_string(index=False))

    print("\n[4/4] Phylogenetic distance of misclassifications (pipelines 40 and 41)...", flush=True)
    rows_err, detail, per_tribe = [], [], []
    for method, approach, true, predicted in _read_predictions(folder):
        present = predicted.notna() & (predicted != metrics.UNASSIGNED)
        r, p = true[present], predicted[present]
        rows_err.append({"method": method, "approach": approach,
                          **errors_phylogenetic(r.to_numpy(), p.to_numpy(), D_phylo_all_items)})
        detail.append(detail_confusions(r, p, D_phylo_all_items).assign(method=method, approach=approach))
        per_tribe.append(errors_per_tribe(r.to_numpy(), p.to_numpy(), D_phylo_all_items.index)
                         .assign(method=method, approach=approach))
    table_err = pd.DataFrame(rows_err)
    table_detail = pd.concat(detail, ignore_index=True) if detail else pd.DataFrame()
    table_tribe = pd.concat(per_tribe, ignore_index=True) if per_tribe else pd.DataFrame()
    if not table_tribe.empty:
        table_tribe["p_fdr"] = multipletests(table_tribe["p_permutation"], method="fdr_bh")[1]
        table_tribe["significant"] = table_tribe["p_fdr"] < config.ALPHA
        table_tribe = table_tribe[["method", "approach"] + [c for c in table_tribe.columns
                                                           if c not in ("method", "approach")]]
    table_err.to_csv(folder / f"{PREFIX}errors_phylogenetic_distance.csv", index=False, encoding="utf-8-sig")
    table_detail.to_csv(folder / f"{PREFIX}confusions_with_distance.csv", index=False, encoding="utf-8-sig")
    table_tribe.to_csv(folder / f"{PREFIX}errors_per_tribe.csv", index=False, encoding="utf-8-sig")
    if not table_err.empty:
        print(table_err[["method", "approach", "n_errors", "d_phylo_mean_errors_Ma", "d_phylo_mean_null_Ma",
                         "p_errors_closer", "prop_errors_same_tribe", "prop_same_tribe_null"]]
              .round(3).to_string(index=False))
    if not table_tribe.empty:
        print(f"\n  By tribe of the true genus (tribes with >= 2 genera and >= {config.MIN_ERRORS_TRIBE} errors; "
              f"FDR over {len(table_tribe)} tests):")
        print(table_tribe[["method", "approach", "tribe", "n_errors", "prop_within_tribe", "prop_within_tribe_null",
                           "p_permutation", "p_fdr"]].round(3).to_string(index=False))

    print("\n  Confusion matrices (%) of supervised classification, genera in phylogenetic order...", flush=True)
    order = phylogenetic_order(D_phylo_all_items)
    n_per_genus = pd.Series(dtype=int)
    matrices_long = []
    for method in ("plsda", "rf"):
        panels = {}
        for m, approach, true, predicted in _read_predictions(folder):
            if m != method:
                continue
            present = predicted.notna()
            r, p = true[present].to_numpy(), predicted[present].to_numpy()
            matrix = confusion_matrix_percent(r, p, order)
            panels[approach] = (matrix, float(np.mean(r == p)))
            n_per_genus = pd.Series(r).value_counts()
            long = matrix.stack().rename("percent").reset_index()
            matrices_long.append(long[long["percent"] > 0].assign(method=method, approach=approach))
        if panels:
            charts.figure_confusion_matrices(panels, CLASSIFICATION["tribe"], n_per_genus, method,
                                               folder / f"{PREFIX}confusion_matrix_{method}")
            if method == "plsda" and "nirs" in panels:
                charts.figure_confusion_matrices({"nirs": panels["nirs"]}, CLASSIFICATION["tribe"], n_per_genus,
                                                   method, folder / f"{PREFIX}confusion_matrix_plsda_nirs")
    if matrices_long:
        table_matrices = pd.concat(matrices_long, ignore_index=True)
        table_matrices["order_true"] = table_matrices["true_genus"].map({g: i for i, g in enumerate(order)})
        table_matrices["order_predicted"] = table_matrices["predicted_genus"].map({g: i for i, g in enumerate(order)})
        table_matrices[["method", "approach", "true_genus", "predicted_genus", "percent", "order_true",
                        "order_predicted"]].to_csv(folder / f"{PREFIX}confusion_matrix_percent.csv",
                                                  index=False, encoding="utf-8-sig")

    charts.figure_phylogeny_vs_spectrum(table_pairs, table_mantel, table_err,
                                          f"min{config.MIN_ACCESSIONS_DISTANCE}",
                                          folder / f"{PREFIX}phylogeny_vs_spectrum")
    print(f"\nDone. Results in: {folder}", flush=True)
    return {"mantel": table_mantel, "pairs": table_pairs, "contrast": table_contrast, "focal": table_focal,
            "errors": table_err, "errors_per_tribe": table_tribe, "confusions": table_detail}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline 55: phylogenetic vs. spectral distance between genera.")
    parser.add_argument("--output", default=None, help="Output folder (default config.OUTPUT_FOLDER).")
    parser.add_argument("--verbose", action="store_true", help="Print the data loading summary.")
    parser.add_argument("--rebuild", action="store_true",
                        help="Recompute D_phylo from the megatree even if the saved matrix exists.")
    arguments = parser.parse_args(argv)
    execute(arguments.output, arguments.verbose, arguments.rebuild)


if __name__ == "__main__":
    main()
