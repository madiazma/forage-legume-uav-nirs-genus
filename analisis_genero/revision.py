"""Pipeline 66 — análisis añadidos en la revisión del artículo.

Parte ``cv``:

* **Validación cruzada agrupada por especie.** Los folds externos se forman con ``StratifiedGroupKFold`` (grupo =
  especie, estratificado por género), de modo que todas las accesiones de una especie quedan juntas en prueba. El CV
  interno (selección de hiperparámetros) sigue estratificado por género dentro del entrenamiento.
* **Filtros UAS dentro del pliegue.** Para UAS y combinado, el filtro de faltantes (> 30 %), la imputación por mediana,
  la varianza cero y el VIF < 10 se ajustan solo con las accesiones de entrenamiento de cada fold externo (la reducción
  por nombre de ``datos.reducir_variables_redundantes`` no mira los datos y se mantiene).
* **Repeticiones.** Cada combinación se repite con ``N_SEMILLAS`` particiones distintas.

Parte ``complementos`` (requiere las salidas de los pipelines 41 y 56):

* VIP del PLS-DA NIRS por longitud de onda.
* NIRS en pseudoabsorbancia, log10(1/R), en lugar de reflectancia.
* Acierto frente al desfase entre el vuelo emparejado y el muestreo.
* Correlación de Spearman (FDR de Benjamini-Hochberg) entre las variables UAS retenidas por el VIF y los rasgos de
  campo disponibles en ``parcelas.csv`` (Tabla 2 y Tabla S3 del artículo).
* Accesiones cuyo género predicho por PLS-DA y por la logística coincide y difiere del registrado.

Salidas en ``config.CARPETA_SALIDA`` (prefijo ``66_``). La parte ``cv`` se reanuda si se interrumpe.
"""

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

from . import config, datos

N_SEMILLAS = 10
MODELOS = ("plsda", "logistica", "rf")
ESQUEMAS = ("genero", "especie")
UMBRAL_NAN = 0.30
UMBRAL_VIF = 10.0
# Rasgos de campo que se correlacionan con las variables UAS, si existen en parcelas.csv (columna -> nombre)
RASGOS_CAMPO = {"dias_floracion": "Days to 50% flowering", "altura_planta": "Plant height", "cobertura": "Canopy",
                "peso_seco": "Dry weight", "peso_vainas": "Weight of all pods", "rendimiento_planta": "Yield / plant"}


# --------------------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------------------

def cargar() -> dict:
    """Enfoques del artículo, tabla UAS emparejada (antes de faltantes/VIF) y especie de cada accesión."""
    enfoques = datos.cargar_datos_enfoques()
    uas = datos.filtrar_accesiones(datos.tabla_uas_emparejada())
    return {"enfoques": enfoques, "uas_cruda": uas, "uas_reducida": datos.reducir_variables_redundantes(uas),
            "especie": datos.cargar_covariables()["especie"]}


def seleccion_uas_en_pliegue(reducida: pd.DataFrame, i_tr: np.ndarray) -> np.ndarray:
    """``limpiar_y_estandarizar`` + ``filtrar_vif`` ajustados SOLO con las filas de entrenamiento. Devuelve la matriz
    completa (entrenamiento y prueba) con las columnas elegidas, imputada con las medianas del entrenamiento; la
    estandarización la hace después cada modelo con el entrenamiento."""
    tr = reducida.iloc[i_tr]
    columnas = tr.columns[tr.isna().mean() <= UMBRAL_NAN]
    completa = reducida[columnas].fillna(tr[columnas].median())
    tr = completa.iloc[i_tr]
    tr = tr[tr.columns[tr.std() > 1e-10]]
    elegidas = datos.filtrar_vif((tr - tr.mean()) / tr.std(), UMBRAL_VIF).columns
    return completa[elegidas].to_numpy(dtype=float)


# --------------------------------------------------------------------------------------
# Parte cv
# --------------------------------------------------------------------------------------

def particiones(y: np.ndarray, grupos: np.ndarray, esquema: str, semilla: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds externos estratificados por género (``esquema="genero"``) o agrupados por especie (``"especie"``)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        if esquema == "especie":
            cv = StratifiedGroupKFold(n_splits=config.N_FOLDS_EXTERNOS, shuffle=True, random_state=semilla)
            return list(cv.split(np.zeros(len(y)), y, grupos))
        cv = StratifiedKFold(n_splits=config.N_FOLDS_EXTERNOS, shuffle=True, random_state=semilla)
        return list(cv.split(np.zeros(len(y)), y))


def _una_tarea(tarea: dict, enfoque: str, esquema: str, variante: str, semilla: int) -> tuple[list, list]:
    config.N_JOBS = 1
    from . import logistica, modelos
    y, bloques, reducida = tarea["y"], tarea["bloques"], tarea["reducida"]
    predicho = {m: np.empty(len(y), dtype=object) for m in MODELOS}
    n_vars, n_comp = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i_tr, i_te in particiones(y, tarea["especie"], esquema, semilla):
            if variante == "pliegue":
                uas = seleccion_uas_en_pliegue(reducida, i_tr)
                b = [uas] if enfoque == "uas" else [uas, bloques[1]]
                n_vars.append(uas.shape[1])
            else:
                b = bloques
            predicho["plsda"][i_te], nc = modelos.ajustar_predecir_plsda(b, y, i_tr, i_te, semilla=semilla)
            n_comp.append(nc)
            predicho["logistica"][i_te] = logistica.ajustar_predecir_logistica(b, y, i_tr, i_te, semilla=semilla)[0]
            X = np.hstack(b)
            bosque = RandomForestClassifier(n_estimators=config.RF_N_ARBOLES, class_weight="balanced",
                                            random_state=semilla, n_jobs=1).fit(X[i_tr], y[i_tr])
            predicho["rf"][i_te] = bosque.predict(X[i_te])
    base = {"enfoque": enfoque, "esquema": esquema, "variante": variante, "semilla": semilla}
    resumen = [{**base, "modelo": m, "accuracy": float(np.mean(predicho[m] == y)),
                "balanced_accuracy": float(balanced_accuracy_score(y, predicho[m])),
                "n_aciertos": int(np.sum(predicho[m] == y)),
                "componentes_plsda": ";".join(map(str, n_comp)) if m == "plsda" else "",
                "n_vars_uas_por_fold": ";".join(map(str, n_vars))} for m in MODELOS]
    filas = [{**base, "modelo": m, "accesion": int(a), "genero_real": r, "predicho": p}
             for m in MODELOS for a, r, p in zip(tarea["accesiones"], y, predicho[m])]
    return resumen, filas


def ejecutar_cv(salida: str | Path | None = None, n_semillas: int = N_SEMILLAS, n_procesos: int = 5) -> pd.DataFrame:
    carpeta = datos.asegurar_carpeta_salida(salida)
    ruta_res, ruta_pred = carpeta / "66_cv_resumen.csv", carpeta / "66_cv_predicciones.csv"
    hechas = set()
    if ruta_res.exists():
        previo = pd.read_csv(ruta_res)
        hechas = set(zip(previo.enfoque, previo.esquema, previo.variante, previo.semilla))
    base = cargar()
    tareas_datos = {}
    for clave in ("uas", "nirs", "combinado"):
        d = base["enfoques"][clave]
        tareas_datos[clave] = {"y": np.asarray(d.genero, dtype=object), "bloques": d.bloques,
                               "accesiones": np.asarray(d.accesiones),
                               "especie": base["especie"].reindex(d.accesiones).to_numpy(dtype=object),
                               "reducida": base["uas_reducida"].reindex(d.accesiones)}
    tareas = [(e, q, v, s) for s in range(config.SEMILLA, config.SEMILLA + n_semillas)
              for e in ("nirs", "uas", "combinado") for q in ESQUEMAS
              for v in (("global",) if e == "nirs" else ("global", "pliegue"))
              if (e, q, v, s) not in hechas]
    print(f"[66] {len(tareas)} tareas pendientes con {n_procesos} procesos", flush=True)
    inicio = time.time()
    salidas = Parallel(n_jobs=n_procesos, return_as="generator_unordered")(
        delayed(_una_tarea)(tareas_datos[e], e, q, v, s) for e, q, v, s in tareas)
    for k, (resumen, filas) in enumerate(salidas, 1):
        pd.DataFrame(resumen).to_csv(ruta_res, mode="a", header=not ruta_res.exists(), index=False)
        pd.DataFrame(filas).to_csv(ruta_pred, mode="a", header=not ruta_pred.exists(), index=False)
        r = resumen[0]
        print(f"  {k}/{len(tareas)} {r['enfoque']}-{r['esquema']}-{r['variante']}-s{r['semilla']}: "
              + " ".join(f"{x['modelo']} {x['accuracy']:.1%}" for x in resumen)
              + f"  [{(time.time() - inicio) / 60:.1f} min]", flush=True)
    tabla = pd.read_csv(ruta_res)
    resumen = (tabla.groupby(["enfoque", "modelo", "esquema", "variante"])
               .agg(accuracy_media=("accuracy", "mean"), accuracy_de=("accuracy", "std"),
                    balanced_media=("balanced_accuracy", "mean"), n_semillas=("semilla", "nunique")).reset_index())
    resumen.to_csv(carpeta / "66_cv_tabla.csv", index=False)
    _acierto_por_genero(carpeta, base["especie"])
    return resumen


def _acierto_por_genero(carpeta: Path, especie: pd.Series) -> None:
    """Acierto por género de NIRS PLS-DA en los dos esquemas, con el número de especies de cada género."""
    p = pd.read_csv(carpeta / "66_cv_predicciones.csv")
    p = p[(p.enfoque == "nirs") & (p.modelo == "plsda") & (p.variante == "global")]
    p["acierto"] = p.genero_real == p.predicho
    tabla = p.groupby(["genero_real", "esquema"]).acierto.mean().unstack() * 100
    acc = p.drop_duplicates("accesion").set_index("accesion")
    tabla["n_accesiones"] = acc.genero_real.value_counts()
    tabla["n_especies"] = especie.reindex(acc.index).groupby(acc.genero_real).nunique()
    tabla.round(1).sort_values("especie").to_csv(carpeta / "66_acierto_por_genero_nirs.csv")


# --------------------------------------------------------------------------------------
# Parte complementos
# --------------------------------------------------------------------------------------

def vip_pls(pls) -> np.ndarray:
    """VIP (Variable Importance in Projection) de un ``PLSRegression`` ajustado con respuesta multivariada."""
    T, W, Q = pls.x_scores_, pls.x_weights_, pls.y_loadings_
    ss = (Q ** 2).sum(axis=0) * (T ** 2).sum(axis=0)
    return np.sqrt(W.shape[0] * (((W / np.linalg.norm(W, axis=0)) ** 2) @ ss) / ss.sum())


def _rangos(longitudes: np.ndarray, mascara: np.ndarray, minimo: int = 5) -> list[tuple[int, int]]:
    rangos, inicio, previo = [], None, None
    for lon, m in zip(longitudes, mascara):
        if m and inicio is None:
            inicio = lon
        if not m and inicio is not None:
            rangos.append((inicio, previo)); inicio = None
        previo = lon
    if inicio is not None:
        rangos.append((inicio, previo))
    return [(a, b) for a, b in rangos if b - a >= minimo]


def _nombre_variable(v: str) -> str:
    geometricas = {"altura_dosel": "Canopy height", "fvc": "Fractional vegetation cover",
                   "rugosidad_dosel": "Canopy roughness", "lai_estimado": "Estimated LAI", "volumen_dosel": "Canopy volume"}
    descriptores = {"media": "mean", "desv_std": "SD", "skewness": "skewness", "kurtosis": "kurtosis",
                    "contraste": "contrast", "asm": "ASM", "correlacion": "correlation"}
    if v in geometricas:
        return geometricas[v]
    indice, sufijo = v.split("_", 1) if "_" in v else (v, "")
    return f"{indice}_{descriptores.get(sufijo, sufijo)}" if sufijo else v


def ejecutar_complementos(salida: str | Path | None = None) -> None:
    config.N_JOBS = 4
    from . import logistica, modelos
    carpeta = datos.asegurar_carpeta_salida(salida)
    base = cargar()
    nirs = base["enfoques"]["nirs"]
    y = np.asarray(nirs.genero, dtype=object)
    longitudes = np.array([int(n) for n in nirs.nombres_bloques[0]])
    informe = []

    # VIP con el número mediano de componentes elegido en la CV anidada (semilla del artículo)
    r = modelos.validacion_cruzada_plsda(nirs.bloques, y)
    n_comp = int(np.median(r.componentes_por_fold))
    X = nirs.bloques[0]
    pls = modelos.PLSDA(n_comp).fit((X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0)), y).pls_
    vip = vip_pls(pls)
    pd.DataFrame({"longitud_onda_nm": longitudes, "vip": vip}).to_csv(carpeta / "66_vip_plsda_nirs.csv", index=False)
    picos = []
    for a, b in _rangos(longitudes, vip > 1.0):
        m = (longitudes >= a) & (longitudes <= b)
        picos.append((a, b, int(longitudes[m][np.argmax(vip[m])]), float(vip[m].max())))
    pd.DataFrame(picos, columns=["desde_nm", "hasta_nm", "pico_nm", "vip_max"]).to_csv(
        carpeta / "66_vip_rangos.csv", index=False)
    informe.append(f"PLS-DA NIRS: {np.mean(r.predicho == y):.1%}; VIP con {n_comp} componentes: "
                   f"{int((vip > 1).sum())} de {len(vip)} bandas con VIP > 1")

    # NIRS en log10(1/R)
    X_log = [np.log10(1.0 / np.clip(X, 1e-6, None))]
    filas = []
    for nombre, res in (("plsda", modelos.validacion_cruzada_plsda(X_log, y)),
                        ("logistica", logistica.validacion_cruzada_logistica(X_log, y))):
        filas.append({"transformacion": "log10(1/R)", "modelo": nombre, "accuracy": float(np.mean(res.predicho == y)),
                      "balanced_accuracy": float(balanced_accuracy_score(y, res.predicho))})
    pd.DataFrame(filas).to_csv(carpeta / "66_nirs_log1R.csv", index=False)
    informe.append("log(1/R): " + "; ".join(f"{f['modelo']} {f['accuracy']:.1%}" for f in filas))

    # Acierto frente al desfase vuelo-muestreo (con las predicciones de los pipelines 41 y 56)
    p41 = pd.read_csv(carpeta / "41_predicciones_por_accesion.csv").set_index("accesion")
    p56 = pd.read_csv(carpeta / "56_predicciones_logistica.csv")
    desfase = datos.filtrar_accesiones(datos.emparejamiento_temporal())["dias_diferencia"]
    import statsmodels.api as sm
    filas = []
    for enfoque in ("uas", "combinado", "nirs"):
        log_ = p56[p56.enfoque == enfoque].set_index("accesion")
        for modelo, acierto in (("plsda", p41[f"plsda_{enfoque}"] == p41["genero_real"]),
                                ("logistica", log_["logistica"] == log_["genero_real"])):
            df = pd.DataFrame({"acierto": acierto.astype(int), "desfase": desfase}).dropna()
            ajuste = sm.Logit(df.acierto, sm.add_constant(df.desfase / 30)).fit(disp=0)
            filas.append({"enfoque": enfoque, "modelo": modelo, "n": len(df),
                          "OR_por_30_dias": float(np.exp(ajuste.params.iloc[1])), "p": float(ajuste.pvalues.iloc[1])})
    pd.DataFrame(filas).to_csv(carpeta / "66_acierto_vs_desfase.csv", index=False)
    informe.append(f"Desfase: mediana {desfase.median():.0f} d, máximo {desfase.max():.0f} d")

    # Variables UAS retenidas por el VIF frente a rasgos de campo (Tabla 2 / Tabla S3)
    uas = base["enfoques"]["uas"]
    parcelas = datos.cargar_parcelas()
    rasgos = {c: n for c, n in RASGOS_CAMPO.items() if c in parcelas.columns}
    campo = parcelas.groupby("accesion")[list(rasgos)].mean()
    cruda = base["uas_cruda"]
    filas = []
    for v in uas.nombres_bloques[0]:
        for columna, nombre in rasgos.items():
            df = pd.concat([cruda[v], campo[columna]], axis=1).dropna()
            rho, p = stats.spearmanr(df.iloc[:, 0], df.iloc[:, 1])
            filas.append({"variable": _nombre_variable(v), "rasgo": nombre, "n": len(df), "rho": rho, "p": p})
    t = pd.DataFrame(filas)
    t["p_fdr"] = multipletests(t.p, method="fdr_bh")[1]
    marca = lambda q: "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "ns"
    t["celda"] = [f"{r_:.2f} {marca(q)}" for r_, q in zip(t.rho, t.p_fdr)]
    t.to_csv(carpeta / "66_uas_vs_rasgos_larga.csv", index=False)
    orden = t.groupby("variable").rho.apply(lambda s: s.abs().max()).sort_values(ascending=False).index
    ancha = t.pivot(index="variable", columns="rasgo", values="celda").reindex(index=orden, columns=list(rasgos.values()))
    ancha.to_csv(carpeta / "66_tabla_S3_uas_vs_rasgos.csv")
    ancha.head(15).to_csv(carpeta / "66_tabla_2_uas_vs_rasgos.csv")
    informe.append(f"UAS vs rasgos: {len(uas.nombres_bloques[0])} variables × {len(rasgos)} rasgos "
                   f"({', '.join(rasgos.values())})")

    # Accesiones a verificar
    log_n = p56[p56.enfoque == "nirs"].set_index("accesion")
    df = pd.DataFrame({"genero_registrado": p41["genero_real"], "plsda": p41["plsda_nirs"],
                       "logistica": log_n["logistica"],
                       "prob_genero_registrado_logistica": log_n["prob_genero_real_logistica"]}).dropna(
        subset=["plsda", "logistica"])
    df["especie"] = base["especie"].reindex(df.index)
    sospechosas = df[(df.plsda != df.genero_registrado) & (df.plsda == df.logistica)]
    sospechosas.sort_values("prob_genero_registrado_logistica").to_csv(carpeta / "66_accesiones_a_verificar.csv")
    informe.append(f"Accesiones a verificar: {len(sospechosas)}")

    (carpeta / "66_complementos_informe.txt").write_text("\n".join(informe), encoding="utf-8")
    print("\n".join(informe))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("parte", choices=["cv", "complementos"])
    parser.add_argument("--salida", default=None, help="Carpeta de salida (por defecto config.CARPETA_SALIDA).")
    parser.add_argument("--semillas", type=int, default=N_SEMILLAS, help="Particiones por esquema (parte cv).")
    parser.add_argument("--procesos", type=int, default=5, help="Tareas en paralelo (parte cv).")
    a = parser.parse_args(argv)
    if a.parte == "cv":
        ejecutar_cv(a.salida, a.semillas, a.procesos)
    else:
        ejecutar_complementos(a.salida)
