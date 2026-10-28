"""Pipeline 43 — robustez y estabilidad del agrupamiento (artículo, secciones 2.7 y 3.4).

Para cada enfoque, en su k óptimo (el de la sección 2.6):

1. **Estabilidad por remuestreo.** Bootstrap con reemplazo (``config.N_BOOTSTRAP`` iteraciones, semilla fija): en cada
   iteración se reagrupa la remuestra y se calcula el ARI entre su partición y la de referencia.
2. **Persistencia de la alineación taxonómica.** Proporción de iteraciones en que cada par clúster × género enriquecido
   en la partición de referencia vuelve a ser significativo (Fisher con FDR). Es una medida de robustez de la
   correspondencia con el género, sin usar variables de laboratorio.
3. **Asignación ambigua y atípicos.** Silueta individual (proporción negativa) y distancia de Mahalanobis de cada
   accesión al centroide de su clúster.
4. **Confusión con la fecha de vuelo.** V de Cramér (corregida por sesgo), ARI y AMI entre clúster y fecha de vuelo
   asignada: mide si los clústeres reflejan la fecha de adquisición y no una estructura de la colección.

Salidas en ``config.CARPETA_SALIDA`` (prefijo ``43_``): ver ``README.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2, chi2_contingency
from sklearn.cluster import KMeans
from sklearn.covariance import EmpiricalCovariance
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_samples

from . import config, datos, graficos, metricas

PREFIJO = "43_"


# --------------------------------------------------------------------------------------
# 1 y 2. Estabilidad por remuestreo y persistencia de géneros enriquecidos
# --------------------------------------------------------------------------------------

def _alinear_clusters(referencia: np.ndarray, remuestra: np.ndarray, k: int) -> np.ndarray:
    """Renombra los clústeres de la remuestra para que coincidan con los de la referencia (asignación húngara
    sobre su contingencia), porque la numeración de k-means es arbitraria entre corridas."""
    tabla = np.zeros((k, k))
    for r, b in zip(referencia, remuestra):
        tabla[r, b] += 1
    filas, columnas = linear_sum_assignment(-tabla)
    mapa = dict(zip(columnas, filas))
    return np.array([mapa[b] for b in remuestra])


def estabilidad_bootstrap(X: np.ndarray, referencia: np.ndarray, genero: np.ndarray, k: int,
                          n_iteraciones: int = config.N_BOOTSTRAP, semilla: int = config.SEMILLA,
                          n_init: int = config.N_INIT_KMEANS) -> tuple[np.ndarray, pd.DataFrame]:
    """Bootstrap con reemplazo de las accesiones. Devuelve ``(aris, persistencia)``: el ARI de cada iteración y,
    por cada par (clúster de referencia, género) que fue significativo en alguna iteración, cuántas veces lo fue.

    En cada iteración se reagrupa la remuestra completa (con duplicados, como en el artículo); el ARI y el
    enriquecimiento se evalúan sobre las accesiones distintas de la remuestra (~63 % de la colección), porque
    los duplicados violarían la independencia que supone la prueba de Fisher. Por eso la persistencia es una
    estimación conservadora (menor potencia que con todas las accesiones)."""
    generador = np.random.default_rng(semilla)
    n = len(X)
    aris = np.empty(n_iteraciones)
    conteo: dict[tuple[int, str], int] = {}
    for i in range(n_iteraciones):
        muestra = generador.integers(0, n, size=n)
        semilla_kmeans = int(generador.integers(2**31 - 1))
        etiquetas = KMeans(n_clusters=k, n_init=n_init, random_state=semilla_kmeans).fit_predict(X[muestra])
        distintas, primera = np.unique(muestra, return_index=True)
        remuestra, ref = etiquetas[primera], referencia[distintas]
        aris[i] = adjusted_rand_score(ref, remuestra)
        tabla = metricas.enriquecimiento_fisher(_alinear_clusters(ref, remuestra, k), genero[distintas])
        if tabla.empty:
            continue
        for cluster, g in tabla.loc[tabla["significativo"], ["cluster", "genero"]].itertuples(index=False):
            conteo[(int(cluster), g)] = conteo.get((int(cluster), g), 0) + 1
    persistencia = pd.DataFrame([{"cluster": c, "genero": g, "n_iteraciones_significativo": v}
                                 for (c, g), v in conteo.items()],
                                columns=["cluster", "genero", "n_iteraciones_significativo"])
    return aris, persistencia


def resumen_ari(aris: np.ndarray) -> dict[str, float]:
    q = np.quantile(aris, [0.025, 0.25, 0.5, 0.75, 0.975])
    return {"ari_p2_5": float(q[0]), "ari_q25": float(q[1]), "ari_mediana": float(q[2]),
            "ari_q75": float(q[3]), "ari_p97_5": float(q[4]), "ari_media": float(aris.mean())}


# --------------------------------------------------------------------------------------
# 3. Silueta individual y atípicos
# --------------------------------------------------------------------------------------

def silueta_y_atipicos(X: np.ndarray, etiquetas: np.ndarray,
                       cuantil: float = config.UMBRAL_OUTLIER_MAHALANOBIS) -> tuple[pd.DataFrame, float]:
    """Silueta de cada accesión y su distancia de Mahalanobis (al cuadrado) al centroide de su clúster, con la
    covarianza de ese clúster. Es atípica la que supera el ``cuantil`` de una chi-cuadrado con tantos grados de
    libertad como componentes. Devuelve la tabla por accesión y el umbral usado."""
    silueta = silhouette_samples(X, etiquetas)
    d2 = np.empty(len(X))
    for cluster in np.unique(etiquetas):
        pertenece = etiquetas == cluster
        d2[pertenece] = EmpiricalCovariance().fit(X[pertenece]).mahalanobis(X[pertenece])
    umbral = float(chi2.ppf(cuantil, df=X.shape[1]))
    tabla = pd.DataFrame({"cluster": etiquetas + 1, "silueta_individual": silueta, "silueta_negativa": silueta < 0,
                          "distancia_mahalanobis2": d2, "atipica_mahalanobis": d2 > umbral})
    return tabla, umbral


# --------------------------------------------------------------------------------------
# 4. Confusión con la fecha de vuelo
# --------------------------------------------------------------------------------------

def cramers_v_corregida(tabla: np.ndarray) -> float:
    """V de Cramér con corrección de sesgo (Bergsma, 2013). 0 = independencia, 1 = asociación perfecta."""
    tabla = np.asarray(tabla, dtype=float)
    if min(tabla.shape) < 2:
        return float("nan")
    n = tabla.sum()
    phi2 = chi2_contingency(tabla, correction=False)[0] / n
    filas, columnas = tabla.shape
    phi2_corregida = max(0.0, phi2 - ((columnas - 1) * (filas - 1)) / (n - 1))
    filas_c = filas - ((filas - 1) ** 2) / (n - 1)
    columnas_c = columnas - ((columnas - 1) ** 2) / (n - 1)
    denominador = min(columnas_c - 1, filas_c - 1)
    return float(np.sqrt(phi2_corregida / denominador)) if denominador > 0 else float("nan")


def confusion_temporal(etiquetas: np.ndarray, fechas: np.ndarray) -> tuple[dict[str, float], pd.DataFrame]:
    """Asociación entre clúster y fecha de vuelo asignada. Devuelve las métricas y la tabla de contingencia
    (clúster 1..k x fecha). Se reporta también la asociación restringida a las dos fechas más frecuentes."""
    fechas = np.asarray(fechas, dtype=object)
    tabla = pd.crosstab(pd.Series(etiquetas + 1, name="cluster"), pd.Series(fechas, name="fecha_vuelo"))
    chi2_valor, p, grados, _ = chi2_contingency(tabla.to_numpy(), correction=False)
    dos_fechas = pd.Series(fechas).value_counts().index[:2]
    mascara = pd.Series(fechas).isin(dos_fechas).to_numpy()
    tabla_dos = pd.crosstab(etiquetas[mascara], fechas[mascara])
    return ({"n_fechas": int(tabla.shape[1]), "chi2": float(chi2_valor), "gl": int(grados), "p_chi2": float(p),
             "cramers_v": cramers_v_corregida(tabla.to_numpy()),
             "ari_cluster_fecha": float(adjusted_rand_score(fechas, etiquetas)),
             "ami_cluster_fecha": float(adjusted_mutual_info_score(fechas, etiquetas)),
             "ari_dos_fechas_dominantes": float(adjusted_rand_score(fechas[mascara], etiquetas[mascara])),
             "cramers_v_dos_fechas": cramers_v_corregida(tabla_dos.to_numpy())}, tabla)


# --------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------

def _guardar(tabla: pd.DataFrame, carpeta: Path, nombre: str) -> None:
    tabla.to_csv(carpeta / f"{PREFIJO}{nombre}.csv", index=False, encoding="utf-8-sig")


def ejecutar(salida: str | Path | None = None, verbose: bool = False) -> dict[str, pd.DataFrame]:
    """Corre los cuatro análisis de robustez para los tres enfoques y guarda tablas y figuras."""
    carpeta = datos.asegurar_carpeta_salida(salida)
    print("Cargando datos y construyendo los tres enfoques...", flush=True)
    enfoques = datos.cargar_datos_enfoques(verbose=verbose)
    fecha_vuelo = datos.cargar_fecha_vuelo()

    resumenes, iteraciones, persistencias, por_accesion, contingencias = [], [], [], [], {}
    aris_por_enfoque, siluetas_por_enfoque = {}, {}
    for enfoque in config.ENFOQUES:
        d = enfoques[enfoque.clave]
        k = metricas.k_optimo(metricas.seleccionar_k(d.X_pca), config.K_MAX_ANALISIS)
        referencia, _ = metricas.particionar(d.X_pca, k)
        print(f"\n[{enfoque.nombre_corto}] k* = {k}: bootstrap de {config.N_BOOTSTRAP} iteraciones...", flush=True)

        aris, conteo = estabilidad_bootstrap(d.X_pca, referencia, d.genero, k)
        aris_por_enfoque[enfoque.clave] = aris
        iteraciones.append(pd.DataFrame({"enfoque": enfoque.clave, "iteracion": np.arange(1, len(aris) + 1),
                                         "ari": aris}))

        # persistencia solo de los pares enriquecidos en la partición de referencia
        fisher = metricas.enriquecimiento_fisher(referencia, d.genero)
        significativos = fisher[fisher["significativo"]].merge(conteo, on=["cluster", "genero"], how="left")
        significativos["n_iteraciones_significativo"] = significativos["n_iteraciones_significativo"].fillna(0).astype(int)
        significativos["pct_iteraciones_significativo"] = 100 * significativos["n_iteraciones_significativo"] / config.N_BOOTSTRAP
        significativos["cluster"] += 1
        persistencias.append(significativos.assign(enfoque=enfoque.clave, k=k))

        tabla_accesiones, umbral = silueta_y_atipicos(d.X_pca, referencia)
        siluetas_por_enfoque[enfoque.clave] = tabla_accesiones["silueta_individual"].to_numpy()
        por_accesion.append(tabla_accesiones.assign(enfoque=enfoque.clave, accesion=d.accesiones.to_numpy()))

        fechas = fecha_vuelo.reindex(d.accesiones).to_numpy()
        temporal, contingencia = confusion_temporal(referencia, fechas)
        contingencias[enfoque.clave] = (contingencia, temporal["cramers_v"])

        resumenes.append({
            "enfoque": enfoque.clave, "k": k, "n_accesiones": len(d.accesiones), "n_iteraciones_bootstrap": config.N_BOOTSTRAP,
            **resumen_ari(aris),
            "n_silueta_negativa": int(tabla_accesiones["silueta_negativa"].sum()),
            "pct_silueta_negativa": float(100 * tabla_accesiones["silueta_negativa"].mean()),
            "n_atipicas_mahalanobis": int(tabla_accesiones["atipica_mahalanobis"].sum()),
            "umbral_mahalanobis2": umbral, **temporal,
            "n_pares_enriquecidos": len(significativos),
            "persistencia_mediana_pct": float(significativos["pct_iteraciones_significativo"].median())
            if len(significativos) else float("nan"),
        })
        r = resumenes[-1]
        print(f"  ARI bootstrap: mediana {r['ari_mediana']:.3f} (IQR {r['ari_q25']:.3f}-{r['ari_q75']:.3f}) | "
              f"silueta negativa: {r['n_silueta_negativa']} ({r['pct_silueta_negativa']:.1f} %) | "
              f"atípicas: {r['n_atipicas_mahalanobis']} | V de Cramér con la fecha de vuelo: {r['cramers_v']:.3f}",
              flush=True)

    resumen = pd.DataFrame(resumenes)
    persistencia = pd.concat(persistencias, ignore_index=True)
    _guardar(resumen, carpeta, "resumen_robustez")
    _guardar(pd.concat(iteraciones, ignore_index=True), carpeta, "estabilidad_bootstrap_ari")
    _guardar(persistencia, carpeta, "persistencia_generos_enriquecidos")
    _guardar(pd.concat(por_accesion, ignore_index=True), carpeta, "silueta_y_atipicos_por_accesion")
    _guardar(pd.concat([c.reset_index().melt(id_vars="cluster", var_name="fecha_vuelo", value_name="n_accesiones")
                        .assign(enfoque=clave) for clave, (c, _) in contingencias.items()], ignore_index=True),
             carpeta, "contingencia_cluster_fecha")

    print("\nFiguras...", flush=True)
    graficos.figura_robustez(aris_por_enfoque, siluetas_por_enfoque, persistencia, carpeta / f"{PREFIJO}robustez")
    graficos.figura_cluster_fecha(contingencias, carpeta / f"{PREFIJO}cluster_vs_fecha")
    print(f"\nListo. Resultados en: {carpeta}", flush=True)
    return {"resumen": resumen, "persistencia": persistencia}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--salida", default=None, help="Carpeta de salida (por defecto config.CARPETA_SALIDA).")
    parser.add_argument("--verbose", action="store_true", help="Muestra el resumen de la carga de datos.")
    argumentos = parser.parse_args(argv)
    ejecutar(argumentos.salida, argumentos.verbose)


if __name__ == "__main__":
    main()
