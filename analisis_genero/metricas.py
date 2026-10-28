"""Métricas de agrupamiento, validez externa contra género y calidad de la clasificación.

Todas las funciones son puras (no leen ni escriben archivos) para poder probarlas con datos sintéticos.
Las etiquetas de género se reciben como arreglos de objetos/cadenas; las de clúster, como enteros.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.stats import fisher_exact
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    completeness_score,
    davies_bouldin_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from statsmodels.stats.multitest import multipletests

from . import config

SIN_ASIGNAR = "sin_asignar"


# --------------------------------------------------------------------------------------
# Selección de k y partición (artículo, sección 2.6)
# --------------------------------------------------------------------------------------

def seleccionar_k(X: np.ndarray, k_max: int = config.K_MAX_EXPLORADO, n_init: int = config.N_INIT_KMEANS,
                  semilla: int = config.SEMILLA) -> pd.DataFrame:
    """Silueta promedio y WCSS de k-means para k = 2..k_max."""
    filas = []
    for k in range(2, k_max + 1):
        modelo = KMeans(n_clusters=k, random_state=semilla, n_init=n_init).fit(X)
        filas.append({"k": k, "silueta": silhouette_score(X, modelo.labels_), "wcss": modelo.inertia_})
    return pd.DataFrame(filas)


def k_optimo(tabla_k: pd.DataFrame, k_max: int) -> int:
    """k con mayor silueta dentro de k <= k_max (el artículo prioriza la silueta sobre el WCSS)."""
    candidatos = tabla_k[tabla_k["k"] <= k_max]
    return int(candidatos.loc[candidatos["silueta"].idxmax(), "k"])


def particionar(X: np.ndarray, k: int, n_init: int = config.N_INIT_KMEANS,
                semilla: int = config.SEMILLA) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve las etiquetas de k-means y de Ward (0..k-1) para el mismo k."""
    kmeans = KMeans(n_clusters=k, random_state=semilla, n_init=n_init).fit_predict(X)
    ward = fcluster(linkage(X, method="ward", metric="euclidean"), t=k, criterion="maxclust") - 1
    return kmeans, ward


def metricas_internas(X: np.ndarray, etiquetas_kmeans: np.ndarray, etiquetas_ward: np.ndarray) -> dict[str, float]:
    """Índices internos (sección 2.7) y concordancia k-means vs. Ward."""
    return {
        "silueta": float(silhouette_score(X, etiquetas_kmeans)),
        "calinski_harabasz": float(calinski_harabasz_score(X, etiquetas_kmeans)),
        "davies_bouldin": float(davies_bouldin_score(X, etiquetas_kmeans)),
        "ari_kmeans_vs_ward": float(adjusted_rand_score(etiquetas_kmeans, etiquetas_ward)),
    }


# --------------------------------------------------------------------------------------
# Validez externa contra género (sección 2.8)
# --------------------------------------------------------------------------------------

def metricas_vs_genero(X: np.ndarray, etiquetas: np.ndarray, genero: np.ndarray,
                       min_por_genero: int = config.UMBRAL_SILUETA_GENERO) -> dict[str, float]:
    """Correspondencia global entre una partición y el género.

    ``silueta_vs_genero`` usa el género como etiqueta (solo géneros con >= ``min_por_genero`` accesiones,
    como en la Tabla 3.1). El resto son índices de concordancia corregidos o no por azar:
    ARI y NMI (0 = azar, 1 = coincidencia perfecta), y homogeneidad / completitud / V-measure.
    """
    serie = pd.Series(genero)
    validos = serie.value_counts()
    validos = validos[validos >= min_por_genero].index
    mascara = serie.isin(validos).to_numpy()
    silueta = (float(silhouette_score(X[mascara], genero[mascara]))
               if mascara.sum() > 3 and len(validos) > 1 else float("nan"))
    return {
        "silueta_vs_genero": silueta,
        "ari_vs_genero": float(adjusted_rand_score(genero, etiquetas)),
        "nmi_vs_genero": float(normalized_mutual_info_score(genero, etiquetas)),
        "homogeneidad": float(homogeneity_score(genero, etiquetas)),
        "completitud": float(completeness_score(genero, etiquetas)),
        "v_measure": float(v_measure_score(genero, etiquetas)),
    }


def enriquecimiento_fisher(etiquetas: np.ndarray, genero: np.ndarray, alfa: float = config.ALFA) -> pd.DataFrame:
    """Prueba exacta de Fisher unilateral (enriquecimiento) para cada par clúster x género con >= 2
    accesiones del género en el clúster, con corrección FDR de Benjamini-Hochberg sobre TODAS las
    comparaciones evaluadas (como en la Tabla 3.5 del artículo). Devuelve una fila por comparación."""
    etiquetas = np.asarray(etiquetas)
    genero = np.asarray(genero, dtype=object)
    n_total = len(genero)
    conteo = pd.Series(genero).value_counts()
    filas = []
    for cluster in np.unique(etiquetas):
        en_cluster = etiquetas == cluster
        n_cluster = int(en_cluster.sum())
        for g, n_genero in conteo.items():
            a = int((en_cluster & (genero == g)).sum())
            if a < 2:
                continue
            tabla = [[a, n_cluster - a], [int(n_genero) - a, n_total - n_cluster - (int(n_genero) - a)]]
            odds, p = fisher_exact(tabla, alternative="greater")
            filas.append({"cluster": int(cluster), "genero": g, "n_cluster": a, "N_total": int(n_genero),
                          "odds_ratio": float(odds), "p": float(p)})
    tabla_resultado = pd.DataFrame(filas, columns=["cluster", "genero", "n_cluster", "N_total", "odds_ratio", "p"])
    if tabla_resultado.empty:
        return tabla_resultado.assign(p_fdr=[], significativo=[])
    tabla_resultado["p_fdr"] = multipletests(tabla_resultado["p"], method="fdr_bh")[1]
    tabla_resultado["significativo"] = tabla_resultado["p_fdr"] < alfa
    return tabla_resultado


# --------------------------------------------------------------------------------------
# Asignación clúster -> género (no supervisado a nivel de género)
# --------------------------------------------------------------------------------------

def _contingencia(codigos_cluster: np.ndarray, codigos_genero: np.ndarray, n_clusters: int, n_generos: int) -> np.ndarray:
    plano = np.bincount(codigos_cluster * n_generos + codigos_genero, minlength=n_clusters * n_generos)
    return plano.reshape(n_clusters, n_generos)


def asignar_genero_a_clusters(etiquetas: np.ndarray, genero: np.ndarray):
    """Asigna a cada clúster, a lo sumo, un género distinto (asignación húngara: maximiza las
    accesiones coincidentes con correspondencia 1 a 1). El género se usa SOLO para nombrar los clústeres
    después de agrupar; los clústeres se formaron sin verlo.

    Devuelve ``(asignacion, predicho, tabla)``: ``asignacion`` = {cluster: género}, ``predicho`` = género
    asignado a cada accesión (``SIN_ASIGNAR`` si su clúster quedó sin género, p. ej. si k > nº de géneros)
    y ``tabla`` = contingencia clúster x género."""
    tabla = pd.crosstab(pd.Series(etiquetas, name="cluster"), pd.Series(genero, name="genero"))
    filas, columnas = linear_sum_assignment(-tabla.to_numpy())
    asignacion = {tabla.index[i]: tabla.columns[j] for i, j in zip(filas, columnas)}
    predicho = np.array([asignacion.get(c, SIN_ASIGNAR) for c in etiquetas], dtype=object)
    return asignacion, predicho, tabla


def prueba_permutacion_asignacion(etiquetas: np.ndarray, genero: np.ndarray,
                                  n_permutaciones: int = config.N_PERMUTACIONES,
                                  semilla: int = config.SEMILLA) -> dict[str, float]:
    """Acierto esperado por azar de la asignación húngara.

    La asignación 1 a 1 SIEMPRE arroja un acierto positivo, incluso con clústeres sin relación con el
    género, porque escoge la mejor coincidencia. Por eso el acierto observado se compara con la
    distribución que se obtiene permutando los géneros entre accesiones (misma estructura de clústeres)."""
    codigos_cluster, _ = pd.factorize(pd.Series(etiquetas))
    codigos_genero, _ = pd.factorize(pd.Series(genero))
    k, g, n = codigos_cluster.max() + 1, codigos_genero.max() + 1, len(genero)

    def acierto(codigos: np.ndarray) -> float:
        tabla = _contingencia(codigos_cluster, codigos, k, g)
        filas, columnas = linear_sum_assignment(-tabla)
        return tabla[filas, columnas].sum() / n

    observado = acierto(codigos_genero)
    generador = np.random.default_rng(semilla)
    nulo = np.array([acierto(generador.permutation(codigos_genero)) for _ in range(n_permutaciones)])
    return {
        "acierto_observado": float(observado),
        "acierto_nulo_media": float(nulo.mean()),
        "acierto_nulo_p95": float(np.quantile(nulo, 0.95)),
        "p_permutacion": float((1 + np.sum(nulo >= observado)) / (n_permutaciones + 1)),
    }


# --------------------------------------------------------------------------------------
# Calidad de una clasificación de género (supervisada o asignada)
# --------------------------------------------------------------------------------------

def linea_base(y: np.ndarray) -> dict[str, float]:
    """Dos referencias de acierto sin información: predecir siempre el género más frecuente, y predecir
    al azar según las frecuencias de los géneros (sum p_i^2)."""
    p = pd.Series(y).value_counts(normalize=True)
    return {"linea_base_mayoritaria": float(p.max()), "linea_base_azar_proporcional": float((p ** 2).sum())}


def resumen_clasificacion(y_real: np.ndarray, y_predicho: np.ndarray) -> dict[str, float]:
    """Acierto global, acierto balanceado (promedio del recall de cada género: no lo domina la clase
    mayoritaria) y cuántos géneros se aciertan al menos una vez."""
    y_real = np.asarray(y_real, dtype=object)
    y_predicho = np.asarray(y_predicho, dtype=object)
    acierto = y_real == y_predicho
    return {
        "n_accesiones": int(len(y_real)),
        "n_generos": int(pd.Series(y_real).nunique()),
        "n_aciertos": int(acierto.sum()),
        "accuracy": float(acierto.mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_real.astype(str), y_predicho.astype(str))),
        "n_generos_con_algun_acierto": int(pd.Series(y_real[acierto]).nunique()),
        **linea_base(y_real),
    }


def recall_por_genero(y_real: np.ndarray, y_predicho: np.ndarray) -> pd.DataFrame:
    """Aciertos y recall de cada género (sin agrupar géneros), ordenado de más a menos accesiones."""
    y_real = np.asarray(y_real, dtype=object)
    acierto = y_real == np.asarray(y_predicho, dtype=object)
    tabla = (pd.DataFrame({"genero": y_real, "acierto": acierto}).groupby("genero")["acierto"]
             .agg(n_aciertos="sum", recall="mean").reset_index())
    tabla.insert(1, "n_accesiones", pd.Series(y_real).value_counts().reindex(tabla["genero"]).to_numpy())
    return tabla.sort_values(["n_accesiones", "genero"], ascending=[False, True], ignore_index=True)


def confusiones(y_real: np.ndarray, y_predicho: np.ndarray) -> pd.DataFrame:
    """Matriz de confusión en formato largo (solo celdas con al menos una accesión)."""
    tabla = pd.DataFrame({"genero_real": np.asarray(y_real, dtype=object),
                          "genero_predicho": np.asarray(y_predicho, dtype=object)})
    return tabla.value_counts().reset_index(name="n").sort_values("n", ascending=False, ignore_index=True)
