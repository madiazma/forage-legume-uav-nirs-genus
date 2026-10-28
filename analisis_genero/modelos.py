"""Clasificadores supervisados del género con validación cruzada sin fuga de información.

* ``PLSDA``: PLS-DA (PLSRegression sobre el género codificado one-hot + argmax), el mismo método de
  ``Objetivo 1-2/plsda_clasificacion.py``. Como NIPALS extrae los componentes en secuencia, un modelo con
  ``n`` componentes es exactamente el prefijo de uno con más: se ajusta una vez y se evalúan todos los ``n``.
* ``validacion_cruzada_plsda``: validación anidada. El número de componentes se elige en un CV interno que
  solo ve los datos de entrenamiento del fold externo; la estandarización también se ajusta solo con ellos.
* ``validacion_cruzada_rf``: Random Forest (200 árboles, clases balanceadas; artículo, sección 2.7) con los
  mismos folds externos, como comprobación de que el resultado no depende de un solo tipo de modelo.

Cada accesión se predice con un modelo que NO la vio.
"""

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
class ResultadoCV:
    """Predicción fuera de muestra de cada accesión y detalle por fold externo."""

    predicho: np.ndarray
    accuracy_por_fold: list[float] = field(default_factory=list)
    componentes_por_fold: list[int] = field(default_factory=list)   # solo PLS-DA


# --------------------------------------------------------------------------------------
# PLS-DA
# --------------------------------------------------------------------------------------

class PLSDA:
    """PLS-DA con predicción para cualquier número de componentes sin reajustar."""

    def __init__(self, max_componentes: int = config.MAX_COMPONENTES_PLS) -> None:
        self.max_componentes = max_componentes

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PLSDA":
        y = np.asarray(y, dtype=object)
        self.clases_ = np.unique(y)
        Y = (y[:, None] == self.clases_[None, :]).astype(float)
        n_max = max(1, min(self.max_componentes, X.shape[1], X.shape[0] - 1))
        self.pls_ = PLSRegression(n_components=n_max, scale=False).fit(X, Y)
        return self

    @property
    def n_disponibles(self) -> int:
        return int(self.pls_.x_rotations_.shape[1])

    def _predicciones_acumuladas(self, X: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
        """Rinde ``(n, Y_hat con los primeros n componentes)`` para n = 1..n_disponibles."""
        pls = self.pls_
        puntajes = (X - pls._x_mean) @ pls.x_rotations_
        acumulado = np.tile(pls._y_mean, (X.shape[0], 1))
        for j in range(puntajes.shape[1]):
            acumulado = acumulado + np.outer(puntajes[:, j], pls.y_loadings_[:, j])
            yield j + 1, acumulado

    def predecir_multiples(self, X: np.ndarray, lista_n: Iterable[int]) -> dict[int, np.ndarray]:
        """Clases predichas para cada ``n`` de ``lista_n`` (los n mayores que los disponibles se recortan).
        La clave del diccionario es el ``n`` solicitado."""
        disponible = self.n_disponibles
        pedidos: dict[int, list[int]] = {}
        for n in lista_n:
            pedidos.setdefault(max(1, min(int(n), disponible)), []).append(int(n))
        salida: dict[int, np.ndarray] = {}
        for n_efectivo, Y_hat in self._predicciones_acumuladas(X):
            if n_efectivo in pedidos:
                etiquetas = self.clases_[np.argmax(Y_hat, axis=1)]
                for n_pedido in pedidos[n_efectivo]:
                    salida[n_pedido] = etiquetas
        return salida

    def predecir(self, X: np.ndarray, n_componentes: int | None = None) -> np.ndarray:
        n = self.n_disponibles if n_componentes is None else int(n_componentes)
        return self.predecir_multiples(X, [n])[n]


def estandarizar_bloques(bloques: list[np.ndarray], idx_entrenamiento: np.ndarray,
                         idx_prueba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estandariza cada bloque con las estadísticas del ENTRENAMIENTO. Con dos bloques (combinado), cada
    uno se divide por la raíz de su número de variables para que aporten la misma varianza total
    (mismo criterio de balanceo por bloques de la sección 2.5.2)."""
    entrenamiento, prueba = [], []
    for bloque in bloques:
        media = bloque[idx_entrenamiento].mean(axis=0)
        desviacion = bloque[idx_entrenamiento].std(axis=0)
        desviacion[desviacion == 0] = 1.0
        peso = 1.0 / np.sqrt(bloque.shape[1]) if len(bloques) > 1 else 1.0
        entrenamiento.append((bloque[idx_entrenamiento] - media) / desviacion * peso)
        prueba.append((bloque[idx_prueba] - media) / desviacion * peso)
    return np.hstack(entrenamiento), np.hstack(prueba)


def _elegir_componentes(bloques: list[np.ndarray], y: np.ndarray, idx_entrenamiento: np.ndarray,
                        grilla: tuple[int, ...], semilla: int) -> int:
    """CV interno (solo con datos de entrenamiento): el n con mayor acierto medio; en empate, el menor."""
    interno = StratifiedKFold(n_splits=config.N_FOLDS_INTERNOS, shuffle=True, random_state=semilla)
    aciertos: dict[int, list[float]] = {n: [] for n in grilla}
    for i_tr, i_va in interno.split(idx_entrenamiento, y[idx_entrenamiento]):
        tr, va = idx_entrenamiento[i_tr], idx_entrenamiento[i_va]
        X_tr, X_va = estandarizar_bloques(bloques, tr, va)
        predicciones = PLSDA(max(grilla)).fit(X_tr, y[tr]).predecir_multiples(X_va, grilla)
        for n in grilla:
            aciertos[n].append(float(np.mean(predicciones[n] == y[va])))
    return max(grilla, key=lambda n: (np.mean(aciertos[n]), -n))


def validacion_cruzada_plsda(bloques: list[np.ndarray], y: np.ndarray, grilla: Iterable[int] | None = None,
                             semilla: int = config.SEMILLA) -> ResultadoCV:
    """Validación cruzada estratificada externa con selección de componentes interna (anidada)."""
    y = np.asarray(y, dtype=object)
    grilla = tuple(grilla) if grilla is not None else tuple(range(1, config.MAX_COMPONENTES_PLS + 1))
    resultado = ResultadoCV(predicho=np.empty(len(y), dtype=object))
    externo = StratifiedKFold(n_splits=config.N_FOLDS_EXTERNOS, shuffle=True, random_state=semilla)
    with warnings.catch_warnings():
        # los géneros con 1-2 accesiones no llenan todos los folds; se deja tal cual, no se excluyen
        warnings.filterwarnings("ignore", message="The least populated class")
        for i_tr, i_te in externo.split(np.zeros(len(y)), y):
            resultado.predicho[i_te], n_componentes = ajustar_predecir_plsda(bloques, y, i_tr, i_te, grilla, semilla)
            resultado.componentes_por_fold.append(n_componentes)
            resultado.accuracy_por_fold.append(float(np.mean(resultado.predicho[i_te] == y[i_te])))
    return resultado


def ajustar_predecir_plsda(bloques: list[np.ndarray], y: np.ndarray, i_tr: np.ndarray, i_te: np.ndarray,
                           grilla: Iterable[int] | None = None, semilla: int = config.SEMILLA) -> tuple[np.ndarray, int]:
    """Un fold externo de PLS-DA: elige los componentes con CV interno sobre ``i_tr``, ajusta con ``i_tr`` y predice
    ``i_te``. Devuelve ``(predicho, n_componentes)``. Lo reutilizan la validación de este módulo y la sensibilidad."""
    y = np.asarray(y, dtype=object)
    grilla = tuple(grilla) if grilla is not None else tuple(range(1, config.MAX_COMPONENTES_PLS + 1))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        n_componentes = _elegir_componentes(bloques, y, i_tr, grilla, semilla)
    X_tr, X_te = estandarizar_bloques(bloques, i_tr, i_te)
    return PLSDA(n_componentes).fit(X_tr, y[i_tr]).predecir(X_te), n_componentes


# --------------------------------------------------------------------------------------
# Random Forest
# --------------------------------------------------------------------------------------

def validacion_cruzada_rf(bloques: list[np.ndarray], y: np.ndarray, semilla: int = config.SEMILLA,
                          n_arboles: int = config.RF_N_ARBOLES, criterio: str = "gini") -> ResultadoCV:
    """Random Forest con los mismos folds externos que el PLS-DA (los árboles no requieren estandarizar).
    ``criterio``: criterio de partición de los árboles, ``"gini"`` (impureza de Gini) o ``"entropy"``."""
    y = np.asarray(y, dtype=object)
    X = np.hstack(bloques)
    resultado = ResultadoCV(predicho=np.empty(len(y), dtype=object))
    externo = StratifiedKFold(n_splits=config.N_FOLDS_EXTERNOS, shuffle=True, random_state=semilla)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        for i_tr, i_te in externo.split(np.zeros(len(y)), y):
            bosque = RandomForestClassifier(n_estimators=n_arboles, class_weight="balanced", criterion=criterio,
                                            random_state=semilla, n_jobs=-1)
            bosque.fit(X[i_tr], y[i_tr])
            resultado.predicho[i_te] = bosque.predict(X[i_te])
            resultado.accuracy_por_fold.append(float(np.mean(resultado.predicho[i_te] == y[i_te])))
    return resultado
