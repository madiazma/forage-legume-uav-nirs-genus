"""Pipeline 42 — comparación final de todos los métodos y enfoques frente al género.

Lee las salidas de los pipelines 40 (no supervisado) y 41 (supervisado) y las expresa con la misma vara:
qué proporción de las accesiones recupera correctamente su género, cuánto se aleja del azar y en qué
géneros acierta cada combinación método x enfoque. No recalcula ningún modelo.

Métodos comparados
------------------
* ``no_supervisado``: k-means con k = nº de géneros con >= 5 accesiones; cada clúster se nombra con el género
  con el que más coincide (asignación 1 a 1). Referencia de azar: percentil 95 de la prueba de permutación.
* ``plsda`` y ``rf``: clasificadores supervisados con validación cruzada (sin fuga de información).

Salidas en ``config.CARPETA_SALIDA`` (prefijo ``42_``): ver ``README.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from . import config, datos, graficos

PREFIJO = "42_"
METODOS = (
    ("no_supervisado", "No supervisado\n(k = nº de géneros, 1 a 1)"),
    ("plsda", "Supervisado:\nPLS-DA (CV anidada)"),
    ("rf", "Supervisado:\nRandom Forest (CV)"),
)
# nombres para la tabla del artículo (sus tablas están en inglés)
NOMBRE_METODO_EN = {
    "no_supervisado": "Unsupervised (k = no. of genera, 1-to-1 assignment)",
    "plsda": "Supervised: PLS-DA (nested CV)",
    "rf": "Supervised: Random Forest (CV)",
}


def _leer(carpeta: Path, nombre: str) -> pd.DataFrame:
    ruta = carpeta / nombre
    if not ruta.exists():
        raise FileNotFoundError(f"Falta '{ruta.name}' en {carpeta}. Ejecuta primero los pipelines 40 y 41.")
    return pd.read_csv(ruta, encoding="utf-8-sig")


def _concordancia(real: pd.Series, predicho: pd.Series) -> tuple[float, float]:
    """ARI y NMI entre el género real y el predicho/asignado (0 = azar, 1 = coincidencia perfecta)."""
    real, predicho = real.astype(str).to_numpy(), predicho.fillna("sin_asignar").astype(str).to_numpy()
    return float(adjusted_rand_score(real, predicho)), float(normalized_mutual_info_score(real, predicho))


def ejecutar(salida: str | Path | None = None) -> dict[str, pd.DataFrame]:
    carpeta = datos.asegurar_carpeta_salida(salida)
    m40 = _leer(carpeta, "40_metricas_asignacion_genero.csv")
    m41 = _leer(carpeta, "41_metricas_clasificacion_supervisada.csv")
    p40 = _leer(carpeta, "40_predicciones_por_accesion.csv")
    p41 = _leer(carpeta, "41_predicciones_por_accesion.csv")
    r40 = _leer(carpeta, "40_recall_por_genero.csv")
    r41 = _leer(carpeta, "41_recall_por_genero.csv")
    optima = _leer(carpeta, "40_metricas_particion_optima.csv")
    fisher = _leer(carpeta, "40_enriquecimiento_taxonomico.csv")

    # ---- Tabla comparativa: mismas columnas para los tres métodos ----
    no_sup = m40[(m40["algoritmo"] == "kmeans") & (m40["nivel_k"] == "min5")].assign(metodo="no_supervisado")
    sup = m41.rename(columns={"modelo": "metodo"})
    comunes = ["metodo", "enfoque", "n_accesiones", "n_generos", "n_aciertos", "accuracy", "balanced_accuracy",
               "n_generos_con_algun_acierto", "linea_base_mayoritaria", "linea_base_azar_proporcional"]
    resumen = pd.concat([no_sup[comunes + ["acierto_nulo_p95", "p_permutacion"]],
                         sup[comunes]], ignore_index=True)
    ari_nmi = []
    for metodo, enfoque in resumen[["metodo", "enfoque"]].itertuples(index=False):
        if metodo == "no_supervisado":
            real, predicho = p40["genero_real"], p40[f"genero_asignado_{enfoque}"]
        else:
            real, predicho = p41["genero_real"], p41[f"{metodo}_{enfoque}"]
        validos = predicho.notna() | (metodo == "no_supervisado")
        ari, nmi = _concordancia(real[validos], predicho[validos])
        ari_nmi.append({"ari_genero_predicho_vs_real": ari, "nmi_genero_predicho_vs_real": nmi})
    resumen = pd.concat([resumen, pd.DataFrame(ari_nmi)], axis=1)
    orden_metodo = {clave: i for i, (clave, _) in enumerate(METODOS)}
    orden_enfoque = {e.clave: i for i, e in enumerate(config.ENFOQUES)}
    resumen = resumen.sort_values(["metodo", "enfoque"], key=lambda c: c.map({**orden_metodo, **orden_enfoque}),
                                  ignore_index=True)
    resumen.to_csv(carpeta / f"{PREFIJO}tabla_comparacion.csv", index=False, encoding="utf-8-sig")

    # ---- Tabla 3.1 ampliada (partición óptima no supervisada) ----
    n_sig = (fisher[fisher["significativo"]].groupby("enfoque").size().rename("n_pares_enriquecidos"))
    n_cmp = fisher.groupby("enfoque").size().rename("n_comparaciones_fisher")
    tabla_31 = optima.merge(n_sig, on="enfoque", how="left").merge(n_cmp, on="enfoque", how="left")
    tabla_31["n_pares_enriquecidos"] = tabla_31["n_pares_enriquecidos"].fillna(0).astype(int)
    tabla_31.to_csv(carpeta / f"{PREFIJO}tabla_31_ampliada.csv", index=False, encoding="utf-8-sig")

    # ---- Acierto por género de todas las combinaciones ----
    r_no_sup = r40[(r40["algoritmo"] == "kmeans") & (r40["nivel_k"] == "min5")].assign(metodo="no_supervisado")
    largo = pd.concat([r_no_sup[["metodo", "enfoque", "genero", "n_accesiones", "recall"]],
                       r41.rename(columns={"modelo": "metodo"})[["metodo", "enfoque", "genero", "n_accesiones", "recall"]]])
    largo["columna"] = largo["metodo"] + "|" + largo["enfoque"]
    ancho = largo.pivot(index="genero", columns="columna", values="recall")
    n_genero = largo.drop_duplicates("genero").set_index("genero")["n_accesiones"]
    recall_generos = ancho.join(n_genero.rename("n_accesiones"))
    recall_generos = recall_generos.sort_values("n_accesiones", ascending=False)
    recall_generos.reset_index().to_csv(carpeta / f"{PREFIJO}recall_por_genero_todos.csv", index=False,
                                        encoding="utf-8-sig")

    # ---- Tabla para el artículo (encabezados en inglés, como el resto de tablas del manuscrito) ----
    nombres_enfoque = {e.clave: e.nombre_corto for e in config.ENFOQUES}
    articulo = pd.DataFrame({
        "Approach": resumen["enfoque"].map(nombres_enfoque),
        "Method": resumen["metodo"].map(NOMBRE_METODO_EN),
        "Accessions correctly assigned (n)": resumen["n_aciertos"],
        "Accuracy (%)": (resumen["accuracy"] * 100).round(1),
        "Balanced accuracy (%)": (resumen["balanced_accuracy"] * 100).round(1),
        "Majority-genus baseline (%)": (resumen["linea_base_mayoritaria"] * 100).round(1),
        "Chance p95, permutation (%)": (resumen["acierto_nulo_p95"] * 100).round(1),
        "ARI vs. genus": resumen["ari_genero_predicho_vs_real"].round(3),
        "NMI vs. genus": resumen["nmi_genero_predicho_vs_real"].round(3),
        "Genera with >= 1 hit": resumen["n_generos_con_algun_acierto"],
    })
    articulo.to_csv(carpeta / f"{PREFIJO}tabla_articulo.csv", index=False, encoding="utf-8-sig")

    # ---- Figura ----
    recall_15 = recall_generos[recall_generos["n_accesiones"] >= config.MIN_ACCESIONES_GENERO]
    columnas = [(clave, e.clave) for clave, _ in METODOS for e in config.ENFOQUES]
    graficos.figura_comparacion(resumen, METODOS, recall_15, columnas, carpeta / f"{PREFIJO}comparacion_metodos")

    print(articulo.to_string(index=False))
    print(f"\nListo. Resultados en: {carpeta}", flush=True)
    return {"comparacion": resumen, "tabla_31": tabla_31, "recall_generos": recall_generos}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--salida", default=None, help="Carpeta de salida (por defecto config.CARPETA_SALIDA).")
    ejecutar(parser.parse_args(argv).salida)


if __name__ == "__main__":
    main()
