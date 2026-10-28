"""Pipeline 58 — análisis de sensibilidad de la clasificación del género a cada fuente de variación.

¿Cuánto depende el acierto de cada fuente de variación? Se repite la clasificación supervisada (logística multinomial,
la línea base del pipeline 56, y PLS-DA, el mejor modelo del 41) cambiando una cosa a la vez, y se compara con el
escenario base accesión por accesión (mismas accesiones; IC 95 % bootstrap pareado, estratificado por género):

* **Corregir por una fuente** (momento de muestreo, fenología, momento + fenología, grupo funcional, tribu): dentro de
  cada fold, se ajusta con el ENTRENAMIENTO una regresión de cada variable espectral sobre esa fuente y se usan los
  residuos (en entrenamiento y prueba, con los coeficientes del entrenamiento). Si el acierto cae mucho, el
  clasificador se apoyaba en la señal asociada a esa fuente. Corregir por tribu deja solo diferencias DENTRO de tribu:
  mide si el espectro distingue géneros emparentados.
* **Otro nivel de la respuesta**: tribu (en vez de género) y grupo funcional.
* **Genotipo (solo UAS, por parcela)**: con las 3 réplicas de campo de cada accesión en su fecha emparejada, se compara
  un CV que separa las réplicas de una accesión entre entrenamiento y prueba (el modelo puede "reconocer al genotipo")
  con uno agrupado por accesión (todas sus réplicas en el mismo fold). La diferencia es cuánto del acierto viene de
  memorizar genotipos y no de generalizar al género. NIRS no tiene réplicas (muestra compuesta por accesión).

Para aislar el efecto de cada escenario, la logística usa en todos el número de componentes que eligió el CV anidado
del pipeline 56 (mediana de los folds) y solo reajusta C en el CV interno; PLS-DA conserva su selección anidada de
componentes. El escenario base se toma de los pipelines 41 y 56 (mismos folds).

Salidas en ``config.CARPETA_SALIDA`` (prefijo ``58_``): ver ``README.md``.
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from . import config, datos, filogenia, fuentes_variacion, graficos, logistica, modelos

PREFIJO = "58_"
ESCENARIOS = {
    "base": "Base (pipelines 41 y 56)",
    "corrige_momento": "Corregido por momento de muestreo",
    "corrige_fenologia": "Corregido por fenología",
    "corrige_momento_fenologia": "Corregido por momento + fenología",
    "corrige_grupo_funcional": "Corregido por grupo funcional",
    "corrige_tribu": "Corregido por tribu (solo diferencias dentro de tribu)",
    "respuesta_tribu": "Respuesta: tribu (en vez de género)",
    "respuesta_grupo_funcional": "Respuesta: grupo funcional",
    "genotipo_replicas_separadas": "UAS por parcela: réplicas de una accesión en folds distintos",
    "genotipo_agrupado": "UAS por parcela: CV agrupado por accesión",
}


# --------------------------------------------------------------------------------------
# Corrección por una fuente (residuos ajustados solo con el entrenamiento)
# --------------------------------------------------------------------------------------

def residualizar(bloques: list[np.ndarray], W: np.ndarray, i_tr: np.ndarray) -> list[np.ndarray]:
    """Reemplaza cada variable por su residuo de la regresión sobre ``W`` (con intercepto) ajustada SOLO con las
    filas ``i_tr``; la prueba se corrige con esos mismos coeficientes. Niveles de un factor ausentes del
    entrenamiento quedan con coeficiente 0 (solución de norma mínima)."""
    X = np.hstack([np.ones((W.shape[0], 1)), W])
    salida = []
    for bloque in bloques:
        coef, *_ = np.linalg.lstsq(X[i_tr], bloque[i_tr], rcond=None)
        # se conserva la media del entrenamiento (solo se quita la parte explicada por W, no el nivel general)
        salida.append(bloque - X[:, 1:] @ coef[1:])
    return salida


def disenos_correccion(cov: pd.DataFrame) -> dict[str, np.ndarray]:
    b = fuentes_variacion.bloques_accesion(cov)
    return {"corrige_momento": b["momento"], "corrige_fenologia": b["fenologia"],
            "corrige_momento_fenologia": np.hstack([b["momento"], b["fenologia"]]),
            "corrige_grupo_funcional": b["grupo_funcional"],
            "corrige_tribu": fuentes_variacion.dummies(cov["genero"].map(filogenia.CLASIFICACION["tribu"]))}


# --------------------------------------------------------------------------------------
# Validación cruzada genérica
# --------------------------------------------------------------------------------------

def _folds_estratificados(y: np.ndarray, semilla: int = config.SEMILLA) -> list[tuple[np.ndarray, np.ndarray]]:
    externo = StratifiedKFold(n_splits=config.N_FOLDS_EXTERNOS, shuffle=True, random_state=semilla)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        return list(externo.split(np.zeros(len(y)), y))


def validar(bloques: list[np.ndarray], y: np.ndarray, modelo: str, folds: list[tuple[np.ndarray, np.ndarray]],
            n_pc: int, W: np.ndarray | None = None) -> np.ndarray:
    """Predicción fuera de muestra con los ``folds`` dados; si hay ``W``, el espectro se corrige por ``W`` dentro de
    cada fold. ``modelo``: ``"logistica"`` (componentes fijos ``n_pc``, C en CV interno) o ``"plsda"`` (anidado)."""
    y = np.asarray(y, dtype=object)
    predicho = np.empty(len(y), dtype=object)
    for i_tr, i_te in folds:
        b = residualizar(bloques, W, i_tr) if W is not None else bloques
        if modelo == "logistica":
            predicho[i_te] = logistica.ajustar_predecir_logistica(b, y, i_tr, i_te, grilla_pc=(n_pc,))[0]
        elif modelo == "plsda":
            predicho[i_te] = modelos.ajustar_predecir_plsda(b, y, i_tr, i_te)[0]
        else:
            raise ValueError(f"Modelo desconocido: {modelo!r}")
    return predicho


# --------------------------------------------------------------------------------------
# Resumen de un escenario
# --------------------------------------------------------------------------------------

def resumir(y: np.ndarray, predicho: np.ndarray, base: np.ndarray | None,
            n_remuestras: int = config.N_BOOTSTRAP_COMPARACION, grupos: np.ndarray | None = None) -> dict[str, float]:
    """Acierto y acierto balanceado con IC 95 % y, si hay ``base`` (mismas accesiones), la diferencia pareada.
    ``grupos``: remuestrear grupos completos (accesiones, cuando las filas son réplicas)."""
    y = np.asarray(y).astype(str)
    predicciones = {"escenario": np.asarray(predicho).astype(str)}
    if base is not None:
        predicciones["base"] = np.asarray(base).astype(str)
    remuestras = logistica.intervalo_bootstrap(y, predicciones, n_remuestras=n_remuestras, grupos=grupos)
    fila = {"n_accesiones": len(y), "n_clases": int(pd.Series(y).nunique()),
            "accuracy": float(np.mean(predicciones["escenario"] == y)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predicciones["escenario"])),
            "accuracy_ic95_inf": float(np.quantile(remuestras["escenario"][:, 0], 0.025)),
            "accuracy_ic95_sup": float(np.quantile(remuestras["escenario"][:, 0], 0.975)),
            "balanced_ic95_inf": float(np.quantile(remuestras["escenario"][:, 1], 0.025)),
            "balanced_ic95_sup": float(np.quantile(remuestras["escenario"][:, 1], 0.975)),
            "linea_base_mayoritaria": float(pd.Series(y).value_counts(normalize=True).max())}
    if base is not None:
        dif = remuestras["escenario"] - remuestras["base"]
        fila.update({"dif_accuracy_vs_base": fila["accuracy"] - float(np.mean(predicciones["base"] == y)),
                     "dif_accuracy_ic95_inf": float(np.quantile(dif[:, 0], 0.025)),
                     "dif_accuracy_ic95_sup": float(np.quantile(dif[:, 0], 0.975)),
                     "dif_balanced_vs_base": fila["balanced_accuracy"]
                     - float(balanced_accuracy_score(y, predicciones["base"])),
                     "dif_balanced_ic95_inf": float(np.quantile(dif[:, 1], 0.025)),
                     "dif_balanced_ic95_sup": float(np.quantile(dif[:, 1], 0.975))})
    return fila


# --------------------------------------------------------------------------------------
# Genotipo: UAS por parcela en la fecha emparejada
# --------------------------------------------------------------------------------------

def tabla_parcelas_emparejadas(nombres_uas: list[str], verbose: bool = False) -> pd.DataFrame:
    """Réplicas de campo (parcelas) de cada accesión en SU fecha de vuelo emparejada (la misma que usa el enfoque UAS)."""
    parcelas = fuentes_variacion.cargar_uas_por_parcela(nombres_uas, verbose=verbose)
    vuelo = datos.cargar_fecha_vuelo()
    parcelas = parcelas[parcelas["fecha_vuelo"].to_numpy() == vuelo.reindex(parcelas["accesion"]).to_numpy()]
    genero = datos.cargar_coordenadas()["genero"]
    return parcelas.assign(genero=genero.reindex(parcelas["accesion"]).to_numpy()).dropna(subset=["genero"])


def escenario_genotipo(parcelas: pd.DataFrame, nombres_uas: list[str], modelo: str, n_pc: int,
                       semilla: int = config.SEMILLA) -> dict[str, np.ndarray]:
    """Predicciones por parcela con réplicas separadas (StratifiedKFold sobre parcelas) y agrupadas por accesión
    (StratifiedGroupKFold), con los mismos modelos."""
    X = [parcelas[nombres_uas].to_numpy(float)]
    y = parcelas["genero"].to_numpy(dtype=object)
    grupos = parcelas["accesion"].to_numpy()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        separadas = list(StratifiedKFold(config.N_FOLDS_EXTERNOS, shuffle=True, random_state=semilla).split(X[0], y))
        agrupadas = list(StratifiedGroupKFold(config.N_FOLDS_EXTERNOS, shuffle=True, random_state=semilla)
                         .split(X[0], y, grupos))
    return {"genotipo_replicas_separadas": validar(X, y, modelo, separadas, n_pc),
            "genotipo_agrupado": validar(X, y, modelo, agrupadas, n_pc)}


# --------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------

def _bases(carpeta: Path) -> dict[tuple[str, str], pd.Series]:
    """Predicciones del escenario base: PLS-DA del pipeline 41 y logística del 56 (mismos folds)."""
    for nombre in ("41_predicciones_por_accesion.csv", "56_predicciones_logistica.csv"):
        if not (carpeta / nombre).exists():
            raise FileNotFoundError(f"Falta {nombre}: ejecuta antes los pipelines 41 y 56.")
    p41 = pd.read_csv(carpeta / "41_predicciones_por_accesion.csv", encoding="utf-8-sig").set_index("accesion")
    p56 = pd.read_csv(carpeta / "56_predicciones_logistica.csv", encoding="utf-8-sig")
    salida = {}
    for enfoque in config.ENFOQUES:
        salida[("plsda", enfoque.clave)] = p41[f"plsda_{enfoque.clave}"]
        salida[("logistica", enfoque.clave)] = p56[p56["enfoque"] == enfoque.clave].set_index("accesion")["logistica"]
    return salida


def ejecutar(salida: str | Path | None = None, verbose: bool = False,
             lista_modelos: tuple[str, ...] = ("logistica", "plsda")) -> dict[str, pd.DataFrame]:
    carpeta = datos.asegurar_carpeta_salida(salida)
    print("Cargando datos, enfoques y covariables...", flush=True)
    enfoques = datos.cargar_datos_enfoques(verbose=verbose)
    cov = datos.cargar_covariables()
    bases = _bases(carpeta)
    n_pc = fuentes_variacion.componentes_logistica(carpeta)

    filas, predicciones_largo = [], []

    def registrar(escenario: str, modelo: str, enfoque: str, accesiones, y, predicho, base, extra=None,
                  por_grupo: bool = False) -> None:
        grupos = np.asarray(accesiones) if por_grupo else None
        fila = {"escenario": escenario, "modelo": modelo, "enfoque": enfoque,
                **resumir(y, predicho, base, grupos=grupos), **(extra or {})}
        filas.append(fila)
        predicciones_largo.append(pd.DataFrame({"escenario": escenario, "modelo": modelo, "enfoque": enfoque,
                                                "accesion": np.asarray(accesiones), "real": np.asarray(y),
                                                "predicho": np.asarray(predicho)}))
        print(f"  {modelo:9s} {enfoque:9s} {escenario:28s}: acierto {fila['accuracy']:.1%} "
              f"(balanceado {fila['balanced_accuracy']:.1%})"
              + (f"  Δ {fila['dif_accuracy_vs_base'] * 100:+.1f} pp" if "dif_accuracy_vs_base" in fila else ""),
              flush=True)

    for enfoque in config.ENFOQUES:
        d = enfoques[enfoque.clave]
        c = cov.reindex(d.accesiones)
        y = d.genero
        folds = _folds_estratificados(y)
        correcciones = disenos_correccion(c)
        for modelo in lista_modelos:
            inicio = time.time()
            base = bases[(modelo, enfoque.clave)].reindex(d.accesiones).to_numpy(dtype=object)
            registrar("base", modelo, enfoque.clave, d.accesiones, y, base, None)
            for escenario, W in correcciones.items():
                registrar(escenario, modelo, enfoque.clave, d.accesiones, y,
                          validar(d.bloques, y, modelo, folds, n_pc[enfoque.clave], W), base)

            # otro nivel de respuesta
            for escenario, respuesta in (("respuesta_tribu", c["genero"].map(filogenia.CLASIFICACION["tribu"])),
                                         ("respuesta_grupo_funcional", c["grupo_funcional"])):
                y_alt = respuesta.to_numpy(dtype=object)
                predicho = validar(d.bloques, y_alt, modelo, _folds_estratificados(y_alt), n_pc[enfoque.clave])
                # referencia para la tribu: la predicción de GÉNERO del escenario base llevada a su tribu (¿clasificar
                # directamente la tribu acierta más que deducirla del género predicho?)
                base_alt = (pd.Series(base).map(filogenia.CLASIFICACION["tribu"]).to_numpy(dtype=object)
                            if escenario == "respuesta_tribu" else None)
                registrar(escenario, modelo, enfoque.clave, d.accesiones, y_alt, predicho, base_alt)
            print(f"    [{time.time() - inicio:.0f} s]", flush=True)

    # genotipo: UAS por parcela
    print("\nGenotipo: UAS por parcela (réplicas de campo en la fecha emparejada)...", flush=True)
    nombres_uas = enfoques["uas"].nombres_bloques[0]
    parcelas = tabla_parcelas_emparejadas(nombres_uas, verbose=verbose)
    for modelo in lista_modelos:
        resultado = escenario_genotipo(parcelas, nombres_uas, modelo, n_pc["uas"])
        y_p = parcelas["genero"].to_numpy(dtype=object)
        registrar("genotipo_replicas_separadas", modelo, "uas", parcelas["accesion"], y_p,
                  resultado["genotipo_replicas_separadas"], None, por_grupo=True)
        registrar("genotipo_agrupado", modelo, "uas", parcelas["accesion"], y_p, resultado["genotipo_agrupado"],
                  resultado["genotipo_replicas_separadas"], por_grupo=True)

    tabla = pd.DataFrame(filas)
    tabla.insert(1, "descripcion", tabla["escenario"].map(ESCENARIOS))
    tabla.to_csv(carpeta / f"{PREFIJO}escenarios_sensibilidad.csv", index=False, encoding="utf-8-sig")
    pd.concat(predicciones_largo, ignore_index=True).to_csv(carpeta / f"{PREFIJO}predicciones_escenarios.csv",
                                                            index=False, encoding="utf-8-sig")
    tabla_articulo(tabla).to_csv(carpeta / f"{PREFIJO}tabla_articulo.csv", index=False, encoding="utf-8-sig")
    graficos.figura_sensibilidad(tabla, graficos.segun_idioma(ESCENARIOS, ESCENARIOS_EN), carpeta / f"{PREFIJO}sensibilidad")
    print(f"\nListo. Resultados en: {carpeta}", flush=True)
    return {"escenarios": tabla}


ESCENARIOS_EN = {
    "base": "Baseline", "corrige_momento": "Adjusted for sampling date", "corrige_fenologia": "Adjusted for phenology",
    "corrige_momento_fenologia": "Adjusted for sampling date + phenology",
    "corrige_grupo_funcional": "Adjusted for functional group", "corrige_tribu": "Adjusted for tribe (within-tribe only)",
    "respuesta_tribu": "Response: tribe", "respuesta_grupo_funcional": "Response: functional group",
    "genotipo_replicas_separadas": "UAV plots: replicates split across folds",
    "genotipo_agrupado": "UAV plots: CV grouped by accession"}


def tabla_articulo(tabla: pd.DataFrame) -> pd.DataFrame:
    """Tabla de sensibilidad para el manuscrito (encabezados en inglés)."""
    def con_ic(v, i, s):
        return "" if pd.isna(v) else f"{v * 100:.1f} [{i * 100:.1f}, {s * 100:.1f}]"
    return pd.DataFrame({
        "Scenario": tabla["escenario"].map(ESCENARIOS_EN),
        "Approach": tabla["enfoque"].map(config.NOMBRE_ENFOQUE_EN),
        "Model": tabla["modelo"].map({"logistica": "Multinomial logistic", "plsda": "PLS-DA"}),
        "n": tabla["n_accesiones"], "Classes": tabla["n_clases"],
        "Accuracy (%) [95% CI]": [con_ic(*v) for v in tabla[["accuracy", "accuracy_ic95_inf", "accuracy_ic95_sup"]].to_numpy()],
        "Balanced accuracy (%) [95% CI]": [con_ic(*v) for v in
                                           tabla[["balanced_accuracy", "balanced_ic95_inf", "balanced_ic95_sup"]].to_numpy()],
        "Δ accuracy vs. baseline (pp) [95% CI]": [con_ic(*v) for v in tabla.reindex(
            columns=["dif_accuracy_vs_base", "dif_accuracy_ic95_inf", "dif_accuracy_ic95_sup"]).to_numpy()],
        "Majority class (%)": (tabla["linea_base_mayoritaria"] * 100).round(1),
    })


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--salida", default=None, help="Carpeta de salida (por defecto config.CARPETA_SALIDA).")
    parser.add_argument("--verbose", action="store_true", help="Muestra el resumen de la carga de datos.")
    argumentos = parser.parse_args(argv)
    ejecutar(argumentos.salida, argumentos.verbose)


if __name__ == "__main__":
    main()
