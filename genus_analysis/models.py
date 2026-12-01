from __future__ import annotations

import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from . import config


@dataclass
class ResultCV:

    predicted: np.ndarray
    accuracy_per_fold: list[float] = field(default_factory=list)
    components_per_fold: list[int] = field(default_factory=list)


class PLSDA:

    def __init__(self, max_components: int = config.MAX_COMPONENTS_PLS) -> None:
        self.max_components = max_components

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PLSDA":
        y = np.asarray(y, dtype=object)
        self.classes_ = np.unique(y)
        Y = (y[:, None] == self.classes_[None, :]).astype(float)
        n_max = max(1, min(self.max_components, X.shape[1], X.shape[0] - 1))
        self.pls_ = PLSRegression(n_components=n_max, scale=False).fit(X, Y)
        return self

    @property
    def n_available(self) -> int:
        return int(self.pls_.x_rotations_.shape[1])

    def _predictions_cumulative(self, X: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
        pls = self.pls_
        scores = (X - pls._x_mean) @ pls.x_rotations_
        cumulative = np.tile(pls._y_mean, (X.shape[0], 1))
        for j in range(scores.shape[1]):
            cumulative = cumulative + np.outer(scores[:, j], pls.y_loadings_[:, j])
            yield j + 1, cumulative

    def predict_multiple(self, X: np.ndarray, items_n: Iterable[int]) -> dict[int, np.ndarray]:
        available = self.n_available
        requested: dict[int, list[int]] = {}
        for n in items_n:
            requested.setdefault(max(1, min(int(n), available)), []).append(int(n))
        output: dict[int, np.ndarray] = {}
        for n_effective, y_hat in self._predictions_cumulative(X):
            if n_effective in requested:
                labels = self.classes_[np.argmax(y_hat, axis=1)]
                for n_requested in requested[n_effective]:
                    output[n_requested] = labels
        return output

    def predict(self, X: np.ndarray, n_components: int | None = None) -> np.ndarray:
        n = self.n_available if n_components is None else int(n_components)
        return self.predict_multiple(X, [n])[n]


def standardize_blocks(blocks: list[np.ndarray], idx_training: np.ndarray,
                         idx_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    training, test = [], []
    for block in blocks:
        mean = block[idx_training].mean(axis=0)
        deviation = block[idx_training].std(axis=0)
        deviation[deviation == 0] = 1.0
        weight = 1.0 / np.sqrt(block.shape[1]) if len(blocks) > 1 else 1.0
        training.append((block[idx_training] - mean) / deviation * weight)
        test.append((block[idx_test] - mean) / deviation * weight)
    return np.hstack(training), np.hstack(test)


def _choose_components(blocks: list[np.ndarray], y: np.ndarray, idx_training: np.ndarray,
                        grid: tuple[int, ...], seed: int) -> int:
    inner = StratifiedKFold(n_splits=config.N_FOLDS_INNER, shuffle=True, random_state=seed)
    hits: dict[int, list[float]] = {n: [] for n in grid}
    for i_tr, i_va in inner.split(idx_training, y[idx_training]):
        tr, va = idx_training[i_tr], idx_training[i_va]
        X_tr, X_va = standardize_blocks(blocks, tr, va)
        predictions = PLSDA(max(grid)).fit(X_tr, y[tr]).predict_multiple(X_va, grid)
        for n in grid:
            hits[n].append(float(np.mean(predictions[n] == y[va])))
    return max(grid, key=lambda n: (np.mean(hits[n]), -n))


def cross_validation_plsda(blocks: list[np.ndarray], y: np.ndarray, grid: Iterable[int] | None = None,
                             seed: int = config.SEED) -> ResultCV:
    y = np.asarray(y, dtype=object)
    grid = tuple(grid) if grid is not None else tuple(range(1, config.MAX_COMPONENTS_PLS + 1))
    result = ResultCV(predicted=np.empty(len(y), dtype=object))
    outer_fold = StratifiedKFold(n_splits=config.N_FOLDS_OUTER, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        for i_tr, i_te in outer_fold.split(np.zeros(len(y)), y):
            result.predicted[i_te], n_components = fit_predict_plsda(blocks, y, i_tr, i_te, grid, seed)
            result.components_per_fold.append(n_components)
            result.accuracy_per_fold.append(float(np.mean(result.predicted[i_te] == y[i_te])))
    return result


def fit_predict_plsda(blocks: list[np.ndarray], y: np.ndarray, i_tr: np.ndarray, i_te: np.ndarray,
                           grid: Iterable[int] | None = None, seed: int = config.SEED) -> tuple[np.ndarray, int]:
    y = np.asarray(y, dtype=object)
    grid = tuple(grid) if grid is not None else tuple(range(1, config.MAX_COMPONENTS_PLS + 1))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        n_components = _choose_components(blocks, y, i_tr, grid, seed)
    X_tr, X_te = standardize_blocks(blocks, i_tr, i_te)
    return PLSDA(n_components).fit(X_tr, y[i_tr]).predict(X_te), n_components


def cross_validation_rf(blocks: list[np.ndarray], y: np.ndarray, seed: int = config.SEED,
                          n_trees: int = config.RF_N_TREES, criterion_name: str = "gini") -> ResultCV:
    y = np.asarray(y, dtype=object)
    X = np.hstack(blocks)
    result = ResultCV(predicted=np.empty(len(y), dtype=object))
    outer_fold = StratifiedKFold(n_splits=config.N_FOLDS_OUTER, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        for i_tr, i_te in outer_fold.split(np.zeros(len(y)), y):
            forest = RandomForestClassifier(n_estimators=n_trees, class_weight="balanced", criterion=criterion_name,
                                            random_state=seed, n_jobs=-1)
            forest.fit(X[i_tr], y[i_tr])
            result.predicted[i_te] = forest.predict(X[i_te])
            result.accuracy_per_fold.append(float(np.mean(result.predicted[i_te] == y[i_te])))
    return result
