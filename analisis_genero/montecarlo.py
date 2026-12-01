"""Pipeline 63 — convergencia Monte Carlo de la clasificación supervisada de género (p >> n).

El acierto de la CV anidada (pipelines 41 y 56) se obtuvo con UNA partición aleatoria (``config.SEMILLA``). Con
231 accesiones, 2151 bandas y géneros con 5 accesiones, el resultado podría depender de la partición. Aquí se
repite toda la CV anidada (folds externos e internos, selección de hiperparámetros incluida) con ``R`` semillas
distintas y se estudia si el estimador converge:

* **Monte Carlo de particiones.** Iteración ``r`` = CV anidada 5x5 con ``semilla = r`` para PLS-DA, logística
  (PCA + L2) y Random Forest, en los tres enfoques. Las iteraciones son independientes dado los datos, así que la media
  acumulada converge (ley de los grandes números); lo que se evalúa es **qué tan rápido** y **con qué precisión**:
  error estándar Monte Carlo ``EEMC = DE / sqrt(r)`` y la iteración desde la cual la media acumulada queda dentro de
  ``TOLERANCIA`` del valor final. Criterio de convergencia (fijado antes de correr): ``EEMC < TOLERANCIA`` y la media
  acumulada de las últimas ``VENTANA`` iteraciones no se aleja más de ``TOLERANCIA`` del valor final.
* **Monte Carlo nulo (y-randomization).** Igual, pero con los géneros permutados al azar antes de la CV. Si el
  procedimiento no tiene fuga de información, la distribución nula converge al acierto del azar; el valor p es
  ``(1 + #{nulo >= observado}) / (R + 1)``.

Salidas en ``config.CARPETA_SALIDA`` (prefijo ``63_``). Cada iteración se guarda al terminar, así que una corrida
interrumpida se reanuda donde quedó.
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score

from . import config, datos

N_ITERACIONES = 100      # semillas por experimento (particiones y nulo)
TOLERANCIA = 0.005       # 0.5 puntos porcentuales de acierto
VENTANA = 20             # últimas iteraciones que deben quedar dentro de la tolerancia
MODELOS = ("plsda", "logistica", "rf")
COLUMNAS = ["experimento", "enfoque", "modelo", "iteracion", "accuracy", "balanced_accuracy"]


def _una_iteracion(bloques: list[np.ndarray], genero: np.ndarray, enfoque: str, experimento: str,
                   iteracion: int) -> list[dict]:
    """Una CV anidada completa de los tres modelos con ``semilla = iteracion`` (y géneros permutados si es nulo)."""
    # cada proceso corre un solo hilo: el paralelismo es entre iteraciones
    config.N_JOBS = 1
    from . import logistica, modelos   # importados en el proceso hijo, después de fijar N_JOBS

    y = np.asarray(genero, dtype=object)
    if experimento == "nulo":
        y = np.random.default_rng(10_000 + iteracion).permutation(y)
    funciones = {"plsda": modelos.validacion_cruzada_plsda, "logistica": logistica.validacion_cruzada_logistica,
                 "rf": lambda b, yy, semilla: modelos.validacion_cruzada_rf(b, yy, semilla=semilla)}
    filas = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for modelo in MODELOS:
            r = funciones[modelo](bloques, y, semilla=iteracion)
            real, pred = y.astype(str), r.predicho.astype(str)
            filas.append({"experimento": experimento, "enfoque": enfoque, "modelo": modelo, "iteracion": iteracion,
                          "accuracy": float(np.mean(real == pred)),
                          "balanced_accuracy": float(balanced_accuracy_score(real, pred))})
    return filas


def correr(salida: Path, n_iteraciones: int = N_ITERACIONES, n_procesos: int = 15, verbose: bool = False) -> pd.DataFrame:
    """Corre (o reanuda) las iteraciones que falten y devuelve la tabla completa."""
    ruta = salida / "63_montecarlo_iteraciones.csv"
    hechas = pd.read_csv(ruta) if ruta.exists() else pd.DataFrame(columns=COLUMNAS)
    listas = set(zip(hechas["experimento"], hechas["enfoque"], hechas["iteracion"]))
    d = datos.cargar_datos_enfoques(verbose)
    tareas = [(e.clave, exp, r) for exp in ("particiones", "nulo") for r in range(1, n_iteraciones + 1)
              for e in config.ENFOQUES if (exp, e.clave, r) not in listas]
    print(f"Iteraciones pendientes: {len(tareas)} (enfoque x experimento x semilla)", flush=True)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    inicio = time.time()
    generador = Parallel(n_jobs=n_procesos, return_as="generator_unordered")(
        delayed(_una_iteracion)(d[k].bloques, d[k].genero, k, exp, r) for k, exp, r in tareas)
    for i, filas in enumerate(generador, 1):
        pd.DataFrame(filas, columns=COLUMNAS).to_csv(ruta, mode="a", header=not ruta.exists(), index=False)
        if i % 15 == 0 or i == len(tareas):
            print(f"  {i}/{len(tareas)}  ({(time.time() - inicio) / 60:.1f} min)", flush=True)
    return pd.read_csv(ruta)


def trayectorias(tabla: pd.DataFrame) -> pd.DataFrame:
    """Media acumulada, EEMC y percentiles 2.5/97.5 acumulados por (experimento, enfoque, modelo, métrica)."""
    partes = []
    for (exp, enf, mod), g in tabla.groupby(["experimento", "enfoque", "modelo"]):
        g = g.sort_values("iteracion")
        for metrica in ("accuracy", "balanced_accuracy"):
            v = g[metrica].to_numpy()
            r = np.arange(1, len(v) + 1)
            media = np.cumsum(v) / r
            de = np.array([v[:k].std(ddof=1) if k > 1 else np.nan for k in r])
            partes.append(pd.DataFrame({
                "experimento": exp, "enfoque": enf, "modelo": mod, "metrica": metrica, "r": r, "valor": v,
                "media_acumulada": media, "eemc": de / np.sqrt(r),
                "p025_acumulado": [np.percentile(v[:k], 2.5) for k in r],
                "p975_acumulado": [np.percentile(v[:k], 97.5) for k in r]}))
    return pd.concat(partes, ignore_index=True)


def diagnostico(tray: pd.DataFrame, original: pd.DataFrame | None) -> pd.DataFrame:
    """Una fila por (enfoque, modelo, métrica): valor final, EEMC, iteración de estabilización y veredicto."""
    filas = []
    for (enf, mod, met), g in tray[tray["experimento"] == "particiones"].groupby(["enfoque", "modelo", "metrica"]):
        g = g.sort_values("r")
        media, final, R = g["media_acumulada"].to_numpy(), g["media_acumulada"].iloc[-1], len(g)
        fuera = np.flatnonzero(np.abs(media - final) > TOLERANCIA)
        estabiliza = int(fuera[-1] + 2) if len(fuera) else 1
        eemc = float(g["eemc"].iloc[-1])
        de = float(g["valor"].std(ddof=1))
        estable_ventana = bool(np.all(np.abs(media[-VENTANA:] - final) <= TOLERANCIA))
        nulo = tray[(tray["experimento"] == "nulo") & (tray["enfoque"] == enf) & (tray["modelo"] == mod)
                    & (tray["metrica"] == met)]["valor"].to_numpy()
        fila = {"enfoque": enf, "modelo": mod, "metrica": met, "iteraciones": R, "media": final, "de": de,
                "eemc": eemc, "p025": float(g["valor"].quantile(0.025)), "p975": float(g["valor"].quantile(0.975)),
                "minimo": float(g["valor"].min()), "maximo": float(g["valor"].max()),
                "iteracion_estabilizacion": estabiliza,
                # iteraciones necesarias para EEMC < tolerancia con la DE observada
                "iteraciones_necesarias": int(np.ceil((de / TOLERANCIA) ** 2)),
                "converge": bool(eemc < TOLERANCIA and estable_ventana),
                "nulo_media": float(nulo.mean()) if len(nulo) else np.nan,
                "nulo_p975": float(np.percentile(nulo, 97.5)) if len(nulo) else np.nan,
                "nulo_maximo": float(nulo.max()) if len(nulo) else np.nan,
                "p_permutacion": float((1 + np.sum(nulo >= final)) / (len(nulo) + 1)) if len(nulo) else np.nan}
        if original is not None:
            o = original[(original["enfoque"] == enf) & (original["modelo"] == mod)]
            fila["semilla_42"] = float(o[met].iloc[0]) if len(o) else np.nan
            fila["percentil_semilla_42"] = float(np.mean(g["valor"].to_numpy() <= fila["semilla_42"]) * 100)
        filas.append(fila)
    return pd.DataFrame(filas)


def figuras(tray: pd.DataFrame, diag: pd.DataFrame, salida: Path) -> None:
    """63_montecarlo_convergencia: media acumulada (banda ±1.96 EEMC) de particiones y nulo, por enfoque y métrica.
    63_montecarlo_distribucion: distribución de las R iteraciones observadas frente al nulo, con la semilla 42."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from . import graficos as gr

    t = gr._t
    nombre_m = {"logistica": t("Logística", "Logistic"), "plsda": "PLS-DA", "rf": "Random Forest"}
    nombre_met = {"accuracy": t("Acierto", "Accuracy"), "balanced_accuracy": t("Acierto balanceado", "Balanced accuracy")}
    enfoques = [e.clave for e in config.ENFOQUES]
    with plt.rc_context(gr._RC):
        fig, ejes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True)
        for i, met in enumerate(("accuracy", "balanced_accuracy")):
            for j, enf in enumerate(enfoques):
                ax = ejes[i, j]
                for mod in MODELOS:
                    color, _ = gr.ESTILO_MODELO[mod]
                    for exp, estilo in (("particiones", "-"), ("nulo", ":")):
                        g = tray[(tray["experimento"] == exp) & (tray["enfoque"] == enf) & (tray["modelo"] == mod)
                                 & (tray["metrica"] == met)].sort_values("r")
                        m, e = g["media_acumulada"].to_numpy() * 100, g["eemc"].to_numpy() * 196
                        ax.plot(g["r"], m, ls=estilo, color=color, lw=1.0)
                        ax.fill_between(g["r"], m - e, m + e, color=color, alpha=0.18, lw=0)
                ax.set_title(config.nombre_enfoque(enf), fontsize=9, loc="left")
                if j == 0:
                    ax.set_ylabel(f"{nombre_met[met]} (%)", fontsize=8.5)
                if i == 1:
                    ax.set_xlabel(t("Iteraciones Monte Carlo (semillas)", "Monte Carlo iterations (seeds)"), fontsize=8)
                ax.set_ylim(0, 75 if met == "accuracy" else 45)
                ax.grid(axis="y", color=gr.COLOR_GRILLA, linewidth=0.5, zorder=0)
                gr._estilizar_ejes(ax)
        manejadores = [Line2D([], [], color=gr.ESTILO_MODELO[m][0], lw=1.4, label=nombre_m[m]) for m in MODELOS] + [
            Line2D([], [], color=gr.TINTA_2, lw=1.0, ls="-", label=t("Géneros reales", "True genera")),
            Line2D([], [], color=gr.TINTA_2, lw=1.0, ls=":", label=t("Géneros permutados (nulo)",
                                                                       "Permuted genera (null)"))]
        fig.legend(handles=manejadores, loc="lower center", ncol=5, frameon=False, fontsize=7.5,
                   bbox_to_anchor=(0.5, -0.04))
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        gr.guardar_figura(fig, salida / "63_montecarlo_convergencia")

        fig, ejes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
        for ax, met in zip(ejes, ("accuracy", "balanced_accuracy")):
            etiquetas = []
            for k, (enf, mod) in enumerate((e, m) for e in enfoques for m in MODELOS):
                color, forma = gr.ESTILO_MODELO[mod]
                for exp, alfa in (("particiones", 0.55), ("nulo", 0.6)):
                    v = tray[(tray["experimento"] == exp) & (tray["enfoque"] == enf) & (tray["modelo"] == mod)
                             & (tray["metrica"] == met)]["valor"].to_numpy() * 100
                    jit = np.random.default_rng(k).uniform(-0.18, 0.18, len(v))
                    ax.scatter(v, k + jit, s=4, color=color if exp == "particiones" else gr.COLOR_EJE, alpha=alfa,
                               lw=0, zorder=2)
                f = diag[(diag["enfoque"] == enf) & (diag["modelo"] == mod) & (diag["metrica"] == met)].iloc[0]
                ax.scatter(f["semilla_42"] * 100, k, marker="|", s=90, color=gr.TINTA, lw=1.2, zorder=3)
                etiquetas.append(f"{config.nombre_enfoque(enf)} · {nombre_m[mod]}")
            ax.set_yticks(range(len(etiquetas)), etiquetas, fontsize=7.5)
            ax.invert_yaxis()
            ax.set_xlabel(f"{nombre_met[met]} (%)", fontsize=8.5)
            ax.grid(axis="x", color=gr.COLOR_GRILLA, linewidth=0.5, zorder=0)
            gr._estilizar_ejes(ax)
        manejadores = [Line2D([], [], marker="o", ls="", color=gr.TINTA_2, ms=3, label=t("Particiones (R semillas)",
                                                                                         "Partitions (R seeds)")),
                       Line2D([], [], marker="o", ls="", color=gr.COLOR_EJE, ms=3, label=t("Nulo (géneros permutados)",
                                                                                           "Null (permuted genera)")),
                       Line2D([], [], marker="|", ls="", color=gr.TINTA, ms=8, label=t("Semilla del artículo (42)",
                                                                                       "Article seed (42)"))]
        fig.legend(handles=manejadores, loc="lower center", ncol=3, frameon=False, fontsize=7.5,
                   bbox_to_anchor=(0.5, -0.05))
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        gr.guardar_figura(fig, salida / "63_montecarlo_distribucion")


def _semilla_original(d: dict) -> pd.DataFrame:
    """Acierto con la semilla del artículo (``config.SEMILLA``), para ubicarla dentro de la distribución."""
    return pd.DataFrame([f for e in config.ENFOQUES
                         for f in _una_iteracion(d[e.clave].bloques, d[e.clave].genero, e.clave, "particiones",
                                                 config.SEMILLA)])


def ejecutar(salida: str | Path | None = None, n_iteraciones: int = N_ITERACIONES, n_procesos: int = 15,
             verbose: bool = False) -> pd.DataFrame:
    salida = datos.asegurar_carpeta_salida(salida)
    tabla = correr(salida, n_iteraciones, n_procesos, verbose)
    ruta_42 = salida / "63_montecarlo_semilla_42.csv"
    if not ruta_42.exists():
        _semilla_original(datos.cargar_datos_enfoques(verbose)).to_csv(ruta_42, index=False)
    tray = trayectorias(tabla)
    tray.to_csv(salida / "63_montecarlo_trayectorias.csv", index=False)
    diag = diagnostico(tray, pd.read_csv(ruta_42))
    diag.to_csv(salida / "63_montecarlo_convergencia.csv", index=False)
    figuras(tray, diag, salida)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(diag[["enfoque", "modelo", "metrica", "media", "de", "eemc", "iteracion_estabilizacion",
                    "converge", "nulo_media", "nulo_maximo", "p_permutacion"]].round(4).to_string(index=False))
    return diag


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--salida", default=None, help="Carpeta de salida (por defecto config.CARPETA_SALIDA).")
    parser.add_argument("--iteraciones", type=int, default=N_ITERACIONES, help="Semillas por experimento.")
    parser.add_argument("--procesos", type=int, default=15, help="Iteraciones en paralelo.")
    parser.add_argument("--verbose", action="store_true", help="Muestra también la salida del pipeline heredado.")
    a = parser.parse_args(argv)
    ejecutar(a.salida, a.iteraciones, a.procesos, a.verbose)


if __name__ == "__main__":
    main()
