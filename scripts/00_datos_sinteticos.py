"""Script 00 - Datos sintéticos con la misma estructura que los datos de campo de CIAT.

Los datos originales del ensayo (CIAT, Palmira 2024-2025) no se pueden publicar. Este script documenta cómo se
generaron los datos sintéticos de ``data/synthetic/`` y permite regenerarlos a quien tenga acceso a los originales.
Los pipelines 40-62 no lo necesitan: leen directamente ``data/synthetic/``.

Dos pasos:

``exportar``  Convierte los archivos crudos de CIAT (``DataField.xlsx``, espectros NIRS por accesión y variables UAS
              por parcela x vuelo) al esquema de tres tablas que leen los pipelines (``data/README.md``). Con
              ``TESIS_DRON_DATOS=<carpeta exportada>`` los pipelines reproducen los resultados del artículo.
``sintetizar`` Genera una colección sintética a partir de la exportada. Se conserva:
              * los géneros con >= 5 accesiones y su número de accesiones (231 accesiones, 15 géneros), 3 parcelas por
                accesión;
              * el diseño de campo: tipo de planta, fecha de siembra según el tipo, fechas de muestreo y vuelos,
                ciclo a floración y parcelas muertas;
              * NIRS (por accesión): medias por género, efecto de la especie (contraído hacia la media del género),
                efecto del momento de muestreo (spline) y covarianza residual entre bandas (modelo lineal en el
                espacio de componentes principales);
              * UAS (por parcela x vuelo): media por género x tipo de planta en cada vuelo, covarianza entre
                accesiones dentro del grupo y entre réplicas de una accesión, y la persistencia del efecto de la
                accesión entre vuelos.
              Ninguna fila sintética corresponde a una accesión o parcela real: los identificadores son nuevos, las
              posiciones en el lote se barajan y cada espectro y variable UAS es una realización nueva del modelo.

Uso:
    python 00_datos_sinteticos.py exportar --datafield DataField.xlsx --nirs tabla_accesion_NIRS_reflectancia.csv \
        --uas variables_espectrales_texturales_por_parcela.csv --salida <carpeta_privada>
    python 00_datos_sinteticos.py sintetizar --entrada <carpeta_privada> [--salida ../data/synthetic] [--semilla 2024]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from patsy import dmatrix
from sklearn.covariance import LedoitWolf

MIN_ACCESIONES = 5
N_COMPONENTES_NIRS = 60         # componentes con efecto de género, especie y momento; el resto, ruido con su varianza
CONTRACCION_ESPECIE = 3.0       # efecto de especie = n / (n + c) x desvío medio: una especie con 1 accesión aporta 25 %
CIFRAS = 6                      # cifras significativas al escribir


# --------------------------------------------------------------------------------------
# exportar: archivos crudos de CIAT -> esquema de tres tablas
# --------------------------------------------------------------------------------------

def _leer_uas_crudo(ruta: Path) -> pd.DataFrame:
    """El CSV de extracción tiene el encabezado separado por ';' y las filas por ',' (artefacto de Excel)."""
    lineas = ruta.read_text(encoding="utf-8").splitlines()
    columnas = lineas[0].split(";" if lineas[0].count(";") > lineas[0].count(",") else ",")
    filas = []
    for linea in lineas[1:]:
        for sep in (",", ";"):
            campos = linea.split(sep)
            if len(campos) >= len(columnas):
                filas.append([c.strip().rstrip(";") for c in campos[:len(columnas)]])
                break
    tabla = pd.DataFrame(filas, columns=columnas)
    for col in tabla.columns.difference(["plot_no", "fecha_vuelo"]):
        tabla[col] = pd.to_numeric(tabla[col], errors="coerce")
    return tabla


def exportar(datafield: Path, nirs: Path, uas: Path, salida: Path) -> None:
    campo = pd.read_excel(datafield, sheet_name="Accesiones")
    campo.columns = [str(c).strip() for c in campo.columns]
    campo["accesion"] = pd.to_numeric(campo["ACCESSION"], errors="coerce")
    campo = campo.dropna(subset=["accesion"])
    estado = next(c for c in campo.columns if c.startswith("SurAlivel"))
    texto = lambda s: s.astype("string").str.strip()          # noqa: E731
    parcelas = pd.DataFrame({
        "plot_no": campo["Plot_NO"].astype(str),
        "accesion": campo["accesion"].astype(int),
        "genero": campo["GENUS"], "especie": texto(campo["SPECIES"]),
        "replica": campo["REPLICATE"], "surco": campo["Row_(SURCO)"], "celda": campo["Cell_No"],
        "tipo_planta": texto(campo["Kind_Plot"]), "habito": texto(campo["growth_habit"]),
        "fecha_siembra": pd.to_datetime(campo["Date_Sown"], errors="coerce"),
        "fecha_floracion": pd.to_datetime(campo["Date_to_50%_flowering"], errors="coerce"),
        "dias_floracion": campo["Days_to_50%_flowering"],
        "fecha_muestreo": pd.to_datetime(campo["Sampling_Date"], errors="coerce"),
        "estado": texto(campo[estado]),
        "muestra_nirs": campo["NIRS_sample_ID"].notna().astype(int),
    })
    salida.mkdir(parents=True, exist_ok=True)
    parcelas.to_csv(salida / "parcelas.csv", index=False, date_format="%Y-%m-%d")
    _leer_uas_crudo(uas).to_csv(salida / "uav_parcela_vuelo.csv", index=False)
    pd.read_csv(nirs).to_csv(salida / "nirs_accesion.csv", index=False)
    print(f"Exportado a {salida}: {len(parcelas)} parcelas")


# --------------------------------------------------------------------------------------
# sintetizar
# --------------------------------------------------------------------------------------

def _cov_contraida(R: np.ndarray) -> np.ndarray:
    """Covarianza Ledoit-Wolf sobre las variables estandarizadas (contrae las correlaciones, no las varianzas)."""
    sd = R.std(axis=0, ddof=1)
    sd = np.where(sd > 0, sd, 1.0)
    return LedoitWolf().fit(R / sd).covariance_ * np.outer(sd, sd)


def _mvn(rng, cov: np.ndarray, n: int) -> np.ndarray:
    return rng.multivariate_normal(np.zeros(len(cov)), cov, size=n, method="cholesky")


def _accesiones_reales(entrada: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    parcelas = pd.read_csv(entrada / "parcelas.csv", dtype={"plot_no": str})
    for c in ("fecha_siembra", "fecha_floracion", "fecha_muestreo"):
        parcelas[c] = pd.to_datetime(parcelas[c])
    nirs = pd.read_csv(entrada / "nirs_accesion.csv").set_index("accesion")
    genero = parcelas.dropna(subset=["surco", "celda"]).groupby("accesion")["genero"].first().reindex(nirs.index)
    incluidas = genero[genero.map(genero.value_counts()) >= MIN_ACCESIONES].index
    parcelas = parcelas[parcelas["accesion"].isin(incluidas)]
    g = parcelas.groupby("accesion")
    acc = pd.DataFrame({"genero": genero.reindex(incluidas),
                        "especie": g["especie"].first(),
                        "tipo_planta": g["tipo_planta"].agg(lambda s: s.dropna().mode().iloc[0]),
                        "habito": g["habito"].agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else np.nan),
                        "fecha_muestreo": g["fecha_muestreo"].median().dt.normalize(),
                        "dias_floracion": g["dias_floracion"].mean()}).loc[incluidas]
    return parcelas, nirs.loc[incluidas], acc


def _diseno_accesion(acc: pd.DataFrame, generos: list[str], dia0: pd.Timestamp, limites) -> np.ndarray:
    """Género (dummies) + spline natural del día de muestreo: el modelo de medias de NIRS."""
    dia = (acc["fecha_muestreo"] - dia0).dt.days.to_numpy(float)
    spline = dmatrix("cr(x, df=4, constraints='center') - 1", {"x": np.clip(dia, *limites)}, return_type="dataframe")
    dummies = pd.get_dummies(pd.Categorical(acc["genero"], categories=generos)).to_numpy(float)
    return np.hstack([dummies, spline.to_numpy()])


def _sintetizar_nirs(rng, nirs: pd.DataFrame, acc: pd.DataFrame, acc_s: pd.DataFrame) -> pd.DataFrame:
    bandas = [c for c in nirs.columns if c.isdigit()]
    X = nirs[bandas].to_numpy(float)
    media = X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X - media, full_matrices=False)
    puntajes = U * s
    generos = sorted(acc["genero"].unique())
    dia0 = acc["fecha_muestreo"].min()
    dias = (acc["fecha_muestreo"] - dia0).dt.days
    limites = (dias.min(), dias.max())
    D = _diseno_accesion(acc, generos, dia0, limites)
    D_s = _diseno_accesion(acc_s, generos, dia0, limites)
    k = N_COMPONENTES_NIRS
    B, *_ = np.linalg.lstsq(D, puntajes[:, :k], rcond=None)
    residuo = pd.DataFrame(puntajes[:, :k] - D @ B, index=acc.index)
    # efecto de especie (dentro del género), contraído hacia 0 para no reproducir accesiones individuales
    especie = acc["genero"] + " " + acc["especie"].astype(str)
    n = especie.map(especie.value_counts()).to_numpy()[:, None]
    efecto = residuo.groupby(especie.to_numpy()).transform("mean").to_numpy() * n / (n + CONTRACCION_ESPECIE)
    efecto_especie = pd.DataFrame(efecto, index=especie.to_numpy()).groupby(level=0).first()
    cov = _cov_contraida(residuo.to_numpy() - efecto)
    resto = puntajes[:, k:].std(axis=0, ddof=1)
    especie_s = (acc_s["genero"] + " " + acc_s["especie"].astype(str)).to_numpy()
    puntajes_s = np.hstack([D_s @ B + efecto_especie.loc[especie_s].to_numpy() + _mvn(rng, cov, len(acc_s)),
                            rng.normal(0, 1, (len(acc_s), len(resto))) * resto])
    X_s = np.clip(media + puntajes_s @ Vt, 1e-4, 1.0)
    tabla = pd.DataFrame(X_s, columns=bandas, index=acc_s.index)
    return pd.concat([acc_s[["genero", "especie", "n_replicas_nirs"]], tabla], axis=1).reset_index()


def _sintetizar_uas(rng, uas: pd.DataFrame, parcelas: pd.DataFrame, acc: pd.DataFrame,
                    parcelas_s: pd.DataFrame, acc_s: pd.DataFrame) -> pd.DataFrame:
    variables = [c for c in uas.columns if c not in ("plot_no", "fecha_vuelo")]
    uas = uas.merge(parcelas[["plot_no", "accesion"]], on="plot_no", how="inner")

    def grupo(tabla):           # género x tipo de planta (Desmodium es herbáceo y arbustivo)
        return tabla["genero"].astype(str) + "|" + tabla["tipo_planta"].astype(str)
    acc = acc.assign(grupo=grupo(acc))
    acc_s = acc_s.assign(grupo=grupo(acc_s))
    vuelos = sorted(uas["fecha_vuelo"].unique())

    modelos, desvios = {}, {}
    for vuelo in vuelos:
        t = uas[uas["fecha_vuelo"] == vuelo]
        Y = t[variables]
        centro, escala = Y.median(), Y.std().replace(0, 1).fillna(1)
        Z = ((Y - centro) / escala).fillna(0.0).copy()
        medias_acc = Z.groupby(t["accesion"].to_numpy())[variables].mean().loc[acc.index]
        medias_grupo = medias_acc.groupby(acc["grupo"]).mean()
        dev_acc = medias_acc - medias_grupo.loc[acc["grupo"]].to_numpy()
        dev_parcela = Z[variables].to_numpy() - medias_acc.loc[t["accesion"]].to_numpy()
        modelos[vuelo] = dict(centro=centro, escala=escala, medias_grupo=medias_grupo,
                              cov_acc=_cov_contraida(dev_acc.to_numpy()),
                              cov_parcela=_cov_contraida(dev_parcela),
                              faltantes=Y.isna().mean(), minimo=Y.min(), maximo=Y.max())
        desvios[vuelo] = dev_acc
    # persistencia del efecto de la accesión entre vuelos: correlación media de sus desvíos en vuelos consecutivos
    r = [np.nanmedian([np.corrcoef(desvios[a][v], desvios[b][v])[0, 1] for v in variables
                       if desvios[a][v].std() > 0 and desvios[b][v].std() > 0])
         for a, b in zip(vuelos[:-1], vuelos[1:])]
    rho = float(np.clip(np.nanmean(r), 0.0, 0.9))
    print(f"  UAS: correlación del efecto de la accesión entre vuelos consecutivos = {rho:.2f}")

    comun = rng.normal(size=(len(acc_s), len(variables)))
    filas = []
    for vuelo in vuelos:
        m = modelos[vuelo]
        L = np.linalg.cholesky(m["cov_acc"])
        propio = rng.normal(size=comun.shape)
        dev = (np.sqrt(rho) * comun + np.sqrt(1 - rho) * propio) @ L.T
        medias = m["medias_grupo"].reindex(acc_s["grupo"]).to_numpy()
        # un grupo sintético siempre existe en los datos reales (se muestrea de ellos)
        z_acc = pd.DataFrame(medias + dev, index=acc_s.index, columns=variables)
        z = z_acc.loc[parcelas_s["accesion"]].to_numpy() + _mvn(rng, m["cov_parcela"], len(parcelas_s))
        Y = z * m["escala"].to_numpy() + m["centro"].to_numpy()
        Y = np.clip(Y, m["minimo"].to_numpy(), m["maximo"].to_numpy())
        Y[rng.random(Y.shape) < m["faltantes"].to_numpy()] = np.nan
        tabla = pd.DataFrame(Y, columns=variables)
        tabla.insert(0, "fecha_vuelo", vuelo)
        tabla.insert(0, "plot_no", parcelas_s["plot_no"].to_numpy())
        filas.append(tabla)
    return pd.concat(filas, ignore_index=True)


def sintetizar(entrada: Path, salida: Path, semilla: int) -> None:
    rng = np.random.default_rng(semilla)
    parcelas, nirs, acc = _accesiones_reales(entrada)
    uas = pd.read_csv(entrada / "uav_parcela_vuelo.csv", dtype={"plot_no": str, "fecha_vuelo": str})

    # --- accesiones sintéticas: mismo número por género; cada una toma el diseño (tipo de planta, hábito, fecha de
    #     muestreo) de una accesión real del mismo género elegida al azar (con su especie), con el ciclo a floración perturbado
    filas = []
    for genero, n in acc["genero"].value_counts().sort_index().items():
        reales = acc[acc["genero"] == genero]
        sd = max(float(reales["dias_floracion"].std(ddof=1)) if len(reales) > 1 else 0.0, 5.0)
        plantilla = reales.iloc[rng.integers(0, len(reales), n)]
        for _, f in plantilla.iterrows():
            filas.append({"genero": genero, "especie": f["especie"],
                          "tipo_planta": f["tipo_planta"], "habito": f["habito"], "fecha_muestreo": f["fecha_muestreo"],
                          "dias_floracion": f["dias_floracion"] + rng.normal(0, 0.5 * sd)})
    acc_s = pd.DataFrame(filas).sample(frac=1, random_state=semilla).reset_index(drop=True)
    acc_s.index = pd.Index(1001 + np.arange(len(acc_s)), name="accesion")

    # --- parcelas: 3 réplicas por accesión en posiciones reales barajadas; parcelas muertas con la misma frecuencia
    siembra = parcelas.groupby("tipo_planta")["fecha_siembra"].first()
    posiciones = parcelas[["surco", "celda"]].sample(frac=1, random_state=semilla).to_numpy()
    p_muerta = float((parcelas["estado"] == "Dead").mean())
    sd_parcela = float(parcelas.groupby("accesion")["dias_floracion"].std().median())
    filas = []
    for i, (accesion, f) in enumerate(acc_s.iterrows()):
        muertas = rng.random(3) < p_muerta
        muertas[rng.integers(0, 3)] = False                       # al menos una réplica viva
        for r in range(3):
            surco, celda = posiciones[3 * i + r]
            dias = np.nan if muertas[r] else max(30.0, round(f["dias_floracion"] + rng.normal(0, sd_parcela)))
            filas.append({"plot_no": f"S{int(surco)}-{int(celda)}", "accesion": accesion, "genero": f["genero"],
                          "especie": f["especie"], "replica": r + 1, "surco": int(surco), "celda": int(celda),
                          "tipo_planta": f["tipo_planta"], "habito": np.nan if muertas[r] else f["habito"],
                          "fecha_siembra": siembra[f["tipo_planta"]],
                          "fecha_floracion": siembra[f["tipo_planta"]] + pd.Timedelta(days=dias) if not muertas[r]
                          else pd.NaT,
                          "dias_floracion": dias, "fecha_muestreo": f["fecha_muestreo"],
                          "estado": "Dead" if muertas[r] else "Alive", "muestra_nirs": int(not muertas[r])})
    parcelas_s = pd.DataFrame(filas)
    acc_s["n_replicas_nirs"] = parcelas_s.groupby("accesion")["muestra_nirs"].sum()

    print("Sintetizando NIRS...", flush=True)
    nirs_s = _sintetizar_nirs(rng, nirs, acc, acc_s)
    print("Sintetizando UAS...", flush=True)
    uas_s = _sintetizar_uas(rng, uas, parcelas, acc, parcelas_s, acc_s)

    salida.mkdir(parents=True, exist_ok=True)
    parcelas_s.to_csv(salida / "parcelas.csv", index=False, date_format="%Y-%m-%d")
    nirs_s.to_csv(salida / "nirs_accesion.csv", index=False, float_format=f"%.{CIFRAS}g")
    uas_s.to_csv(salida / "uav_parcela_vuelo.csv", index=False, float_format=f"%.{CIFRAS}g")
    print(f"Listo: {len(acc_s)} accesiones, {acc_s['genero'].nunique()} géneros, {len(parcelas_s)} parcelas, "
          f"{uas_s['fecha_vuelo'].nunique()} vuelos -> {salida}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="paso", required=True)
    e = sub.add_parser("exportar", help="Archivos crudos de CIAT -> esquema de tres tablas")
    e.add_argument("--datafield", type=Path, required=True)
    e.add_argument("--nirs", type=Path, required=True)
    e.add_argument("--uas", type=Path, required=True)
    e.add_argument("--salida", type=Path, required=True)
    s = sub.add_parser("sintetizar", help="Tablas exportadas -> datos sintéticos")
    s.add_argument("--entrada", type=Path, required=True)
    s.add_argument("--salida", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "synthetic")
    s.add_argument("--semilla", type=int, default=2024)
    a = parser.parse_args()
    if a.paso == "exportar":
        exportar(a.datafield, a.nirs, a.uas, a.salida)
    else:
        sintetizar(a.entrada, a.salida, a.semilla)


if __name__ == "__main__":
    main()
