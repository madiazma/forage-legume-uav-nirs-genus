"""Carga de datos y construcción de los tres enfoques.

Cada enfoque queda representado por:
  * las variables originales (uno o dos bloques) -> entrada de los modelos supervisados, y
  * su espacio PCA -> entrada del agrupamiento no supervisado (artículo, secciones 2.5 y 2.6).

Los datos se leen de tres tablas con un esquema fijo (ver ``data/README.md``): parcelas, variables UAS por
parcela x vuelo y espectros NIRS por accesión. El repositorio trae una versión sintética de las tres; con
``TESIS_DRON_DATOS`` se apunta a otra carpeta con el mismo esquema (p. ej. los datos reales, bajo acuerdo con CIAT).
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from . import config


@dataclass
class DatosEnfoque:
    """Datos de un enfoque, alineados por accesión."""

    clave: str
    accesiones: pd.Index                      # ids de accesión (int), en el orden de las filas
    genero: np.ndarray                        # género real de cada accesión (dtype object)
    bloques: list[np.ndarray]                 # variables originales; 1 bloque (UAS o NIRS) o 2 (combinado)
    nombres_bloques: list[list[str]]          # nombre de cada variable de cada bloque (UAS: índice; NIRS: nm)
    X_pca: np.ndarray                         # espacio PCA sobre el que se agrupa
    varianza_explicada_pca: float
    n_variables_entrada: int = field(init=False)

    def __post_init__(self) -> None:
        self.n_variables_entrada = int(sum(b.shape[1] for b in self.bloques))

    @property
    def nombres_variables(self) -> list[str]:
        """Nombres de todas las variables de entrada, en el orden de las columnas de ``np.hstack(bloques)``."""
        return [nombre for bloque in self.nombres_bloques for nombre in bloque]


def _pca(X: np.ndarray, varianza: float) -> tuple[np.ndarray, float]:
    modelo = PCA(n_components=varianza, random_state=config.SEMILLA)
    componentes = modelo.fit_transform(X)
    return componentes, float(modelo.explained_variance_ratio_.sum())


# --------------------------------------------------------------------------------------
# Lectura de las tablas
# --------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def cargar_parcelas() -> pd.DataFrame:
    """Tabla de parcelas (una fila por parcela, tres réplicas por accesión), con fechas ya convertidas."""
    tabla = pd.read_csv(config.RUTA_PARCELAS, dtype={"plot_no": str})
    for columna in ("fecha_siembra", "fecha_floracion", "fecha_muestreo"):
        tabla[columna] = pd.to_datetime(tabla[columna], errors="coerce")
    return tabla


@lru_cache(maxsize=1)
def _uas_parcela_vuelo() -> pd.DataFrame:
    tabla = pd.read_csv(config.RUTA_UAS, dtype={"plot_no": str, "fecha_vuelo": str})
    return tabla.merge(cargar_parcelas()[["plot_no", "accesion"]], on="plot_no", how="inner").copy()


def cargar_uas_parcela_vuelo() -> pd.DataFrame:
    """Variables UAS por parcela y fecha de vuelo, con la accesión de cada parcela."""
    return _uas_parcela_vuelo().copy()


def variables_uas(tabla: pd.DataFrame) -> list[str]:
    """Columnas de variables de una tabla UAS (todo lo que no es identificador)."""
    return [c for c in tabla.columns if c not in ("plot_no", "fecha_vuelo", "accesion")]


@lru_cache(maxsize=1)
def _nirs() -> pd.DataFrame:
    tabla = pd.read_csv(config.RUTA_NIRS).set_index("accesion")
    tabla.index = tabla.index.astype(int)
    return tabla


# --------------------------------------------------------------------------------------
# Accesiones incluidas (géneros con >= config.MIN_ACCESIONES_INCLUIR accesiones)
# --------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _coordenadas_completas() -> pd.DataFrame:
    tabla = cargar_parcelas().dropna(subset=["surco", "celda"])
    # una fila por accesión (se toma la primera posición registrada)
    return tabla.groupby("accesion").first()[["genero", "surco", "celda"]]


@lru_cache(maxsize=1)
def accesiones_incluidas() -> frozenset[int] | None:
    """Accesiones que entran al análisis según ``config.MIN_ACCESIONES_INCLUIR`` (``None`` = todas). Las accesiones de
    cada género se cuentan sobre las accesiones con NIRS."""
    if config.MIN_ACCESIONES_INCLUIR <= 1:
        return None
    accesiones = _nirs().index.to_series()
    genero = _coordenadas_completas()["genero"].reindex(accesiones)
    tamano = genero.map(genero.value_counts())
    return frozenset(accesiones[(tamano >= config.MIN_ACCESIONES_INCLUIR).to_numpy()])


def filtrar_accesiones(tabla: pd.DataFrame, columna: str | None = None) -> pd.DataFrame:
    """Deja solo las accesiones incluidas (por índice, o por ``columna`` si se indica)."""
    incluidas = accesiones_incluidas()
    if incluidas is None:
        return tabla
    claves = tabla.index if columna is None else tabla[columna]
    return tabla[np.isin(np.asarray(claves, dtype=int), list(incluidas))]


def cargar_coordenadas() -> pd.DataFrame:
    """Género y posición en el Lote O3 (surco x celda) de cada accesión. Índice: ``accesion`` (int)."""
    return filtrar_accesiones(_coordenadas_completas()).copy()


GRUPO_FUNCIONAL = {"Herbaceous": "herbácea", "Climber": "trepadora", "Shrub": "arbustiva"}


def cargar_covariables() -> pd.DataFrame:
    """Covariables de cada accesión para descomponer las fuentes de variación (pipelines 56-58).
    Índice: ``accesion`` (int). Columnas:

    * ``fecha_muestreo`` (Timestamp) y ``dia_muestreo`` (días desde el primer muestreo): momento de muestreo;
      mediana entre réplicas (mismo criterio que el emparejamiento UAS-NIRS).
    * ``fecha_siembra``: fecha de siembra (hay 3 en el lote).
    * ``dias_floracion``: ciclo a 50 % de floración (días desde la siembra; media de las réplicas). Rasgo del genotipo.
    * ``dias_desde_floracion``: estado fenológico al muestreo = fecha de muestreo - fecha media de 50 % de floración
      (negativo = muestreada antes de florecer).
    * ``grupo_funcional``: tipo de planta registrado en campo (herbácea, trepadora, arbustiva).
    * ``habito``: hábito de crecimiento (6 niveles), alternativa más fina al grupo funcional.
    * ``genero``, ``especie`` (género + epíteto) y ``n_genero`` (accesiones del género en la colección).

    OJO: fecha de muestreo ≈ siembra + ciclo + días desde floración, y solo hay 3 fechas de siembra: el momento de
    muestreo y la fenología están fuertemente confundidos por diseño (se reporta como varianza compartida)."""
    grupos = cargar_parcelas().groupby("accesion")
    tabla = pd.DataFrame({
        "fecha_muestreo": grupos["fecha_muestreo"].median(),
        "fecha_siembra": grupos["fecha_siembra"].median(),
        "dias_floracion": grupos["dias_floracion"].mean(),
        "fecha_floracion": grupos["fecha_floracion"].apply(lambda s: s.dropna().mean() if s.notna().any()
                                                           else pd.NaT),
        "grupo_funcional": grupos["tipo_planta"].agg(lambda s: s.dropna().mode().iloc[0]).map(GRUPO_FUNCIONAL),
        "habito": grupos["habito"].agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else pd.NA),
        "especie": grupos.apply(lambda g: f"{g['genero'].iloc[0]} {g['especie'].iloc[0]}", include_groups=False),
    })
    tabla["dia_muestreo"] = (tabla["fecha_muestreo"] - tabla["fecha_muestreo"].min()).dt.days
    tabla["dias_desde_floracion"] = (tabla["fecha_muestreo"] - tabla["fecha_floracion"]).dt.days
    tabla = filtrar_accesiones(tabla).join(cargar_coordenadas()["genero"])
    tabla["n_genero"] = tabla.groupby("genero")["genero"].transform("size")
    tabla.index.name = "accesion"
    return tabla


# --------------------------------------------------------------------------------------
# Emparejamiento temporal UAS-NIRS (sección 2.4)
# --------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def emparejamiento_temporal() -> pd.DataFrame:
    """Para cada accesión, el vuelo UAS más cercano a su fecha de muestreo NIRS (mediana entre las réplicas con
    muestra NIRS). Índice: ``accesion``; columnas ``vuelo_mas_cercano`` (str) y ``dias_diferencia``."""
    parcelas = cargar_parcelas()
    validas = parcelas[(parcelas["muestra_nirs"] == 1) & parcelas["fecha_muestreo"].notna()]
    fecha = validas.groupby("accesion")["fecha_muestreo"].median()
    vuelos = pd.to_datetime(list(config.FECHAS_VUELO))
    dias = np.abs((vuelos.to_numpy()[None, :] - fecha.to_numpy()[:, None]) / np.timedelta64(1, "D"))
    cercano = dias.argmin(axis=1)
    return pd.DataFrame({"vuelo_mas_cercano": vuelos[cercano].strftime("%Y-%m-%d"),
                         "dias_diferencia": dias[np.arange(len(fecha)), cercano]},
                        index=pd.Index(fecha.index.astype(int), name="accesion"))


def cargar_fecha_vuelo() -> pd.Series:
    """Fecha de vuelo UAS asignada a cada accesión por el emparejamiento temporal (sección 2.4)."""
    return filtrar_accesiones(emparejamiento_temporal())["vuelo_mas_cercano"].rename("fecha_vuelo")


def tabla_uas_emparejada() -> pd.DataFrame:
    """Variables UAS de cada accesión en SU vuelo emparejado (media de las réplicas de campo de ese vuelo)."""
    uas = _uas_parcela_vuelo()
    columnas = variables_uas(uas)
    agregado = uas.groupby(["accesion", "fecha_vuelo"])[columnas].mean().reset_index()
    emp = emparejamiento_temporal().reset_index()
    tabla = agregado.merge(emp[["accesion", "vuelo_mas_cercano"]], left_on=["accesion", "fecha_vuelo"],
                           right_on=["accesion", "vuelo_mas_cercano"], how="inner")
    tabla = tabla.set_index("accesion")[columnas]
    tabla.index = pd.Index(tabla.index.astype(int), name="accesion")
    return tabla


# --------------------------------------------------------------------------------------
# Selección de variables UAS (sección 2.5.1)
# --------------------------------------------------------------------------------------

INDICES_ESPECTRALES = ("NDVI", "NDRE", "GNDVI", "NDREI", "ExG", "ExR", "ExGR", "MGRVI")
TEXTURAS_NUCLEO = ("media", "desv_std", "skewness", "kurtosis", "contraste", "asm", "correlacion")
UMBRAL_NAN_COLUMNA = 0.30
UMBRAL_VIF = 10


def reducir_variables_redundantes(tabla: pd.DataFrame) -> pd.DataFrame:
    """Quita el valor crudo de cada índice y las texturas GLCM redundantes; deja el núcleo de 7 estadísticos por
    índice y las variables estructurales."""
    mantener = []
    for col in tabla.columns:
        if col in INDICES_ESPECTRALES:
            continue
        if any(col.startswith(f"{idx}_") for idx in INDICES_ESPECTRALES):
            if col.split("_", 1)[1] in TEXTURAS_NUCLEO:
                mantener.append(col)
        else:
            mantener.append(col)
    return tabla[mantener]


def limpiar_y_estandarizar(tabla: pd.DataFrame) -> pd.DataFrame:
    """Quita columnas con > 30 % de faltantes o varianza nula, imputa la mediana y estandariza."""
    tabla = tabla.loc[:, tabla.isna().mean() <= UMBRAL_NAN_COLUMNA]
    tabla = tabla.fillna(tabla.median())
    tabla = tabla.loc[:, tabla.std() > 1e-10]
    return pd.DataFrame(StandardScaler().fit_transform(tabla), columns=tabla.columns, index=tabla.index)


def filtrar_vif(X: pd.DataFrame, umbral: float = UMBRAL_VIF) -> pd.DataFrame:
    """Elimina de a una la variable de mayor VIF hasta que todas queden por debajo de ``umbral``."""
    X = X.copy()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        while X.shape[1] > 1:
            vifs = pd.Series([variance_inflation_factor(X.values, i) for i in range(X.shape[1])], index=X.columns)
            if vifs.max() <= umbral:
                break
            X = X.drop(columns=[vifs.idxmax()])
    return X


def _seleccionar_uas(tabla_uas: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Variables UAS tras la reducción de redundancia, la limpieza y el filtro VIF < 10, con sus nombres."""
    filtrada = filtrar_vif(limpiar_y_estandarizar(reducir_variables_redundantes(tabla_uas)))
    return filtrada.to_numpy(dtype=float), [str(c) for c in filtrada.columns]


# --------------------------------------------------------------------------------------
# Enfoques
# --------------------------------------------------------------------------------------

def cargar_datos_enfoques(verbose: bool = False) -> dict[str, DatosEnfoque]:
    """Construye los tres enfoques. Devuelve ``{clave: DatosEnfoque}`` con claves de ``config.ENFOQUES``."""
    coordenadas = cargar_coordenadas()

    tabla_uas = filtrar_accesiones(tabla_uas_emparejada())
    idx_uas = tabla_uas.index
    variables_uas_, nombres_uas = _seleccionar_uas(tabla_uas)

    tabla_nirs = filtrar_accesiones(_nirs())
    bandas = [c for c in tabla_nirs.columns if str(c).isdigit()]
    variables_nirs = tabla_nirs[bandas].to_numpy(dtype=float)

    comunes = idx_uas.intersection(tabla_nirs.index)
    uas_comun, nombres_uas_comun = _seleccionar_uas(tabla_uas.loc[comunes])
    nirs_comun = tabla_nirs.loc[comunes, bandas].to_numpy(dtype=float)
    if verbose:
        emp = cargar_fecha_vuelo()
        print(f"Accesiones: UAS {len(idx_uas)}, NIRS {len(tabla_nirs)}, comunes {len(comunes)}; "
              f"{len(nombres_uas)} variables UAS tras VIF")
        print("Accesiones por vuelo UAS asignado:", emp.value_counts().sort_index().to_dict())

    def genero_de(accesiones: pd.Index) -> np.ndarray:
        return coordenadas["genero"].reindex(accesiones).to_numpy(dtype=object)

    # Enfoque 1: solo UAS (VIF -> PCA 90 %)
    pca_uas, var_uas = _pca(variables_uas_, config.VARIANZA_PCA["uas"])
    # Enfoque 2: solo NIRS (estandarizar -> PCA 95 %; sin VIF por la colinealidad intrínseca del espectro)
    pca_nirs, var_nirs = _pca(StandardScaler().fit_transform(variables_nirs), config.VARIANZA_PCA["nirs"])
    # Enfoque 3: combinado con balanceo por bloques: PCA por fuente -> estandarizar cada bloque -> PCA 90 %
    comp_uas, _ = _pca(uas_comun, config.VARIANZA_PCA["uas"])
    comp_nirs, _ = _pca(StandardScaler().fit_transform(nirs_comun), config.VARIANZA_PCA["nirs"])
    balanceado = np.hstack([StandardScaler().fit_transform(comp_uas), StandardScaler().fit_transform(comp_nirs)])
    pca_comb, var_comb = _pca(balanceado, config.VARIANZA_PCA["combinado"])

    nombres_bandas = [str(b) for b in bandas]
    return {
        "uas": DatosEnfoque(clave="uas", accesiones=idx_uas, genero=genero_de(idx_uas),
                            bloques=[variables_uas_], nombres_bloques=[nombres_uas],
                            X_pca=pca_uas, varianza_explicada_pca=var_uas),
        "nirs": DatosEnfoque(clave="nirs", accesiones=tabla_nirs.index, genero=genero_de(tabla_nirs.index),
                             bloques=[variables_nirs], nombres_bloques=[nombres_bandas],
                             X_pca=pca_nirs, varianza_explicada_pca=var_nirs),
        "combinado": DatosEnfoque(clave="combinado", accesiones=comunes, genero=genero_de(comunes),
                                  bloques=[uas_comun, nirs_comun],
                                  nombres_bloques=[nombres_uas_comun, nombres_bandas],
                                  X_pca=pca_comb, varianza_explicada_pca=var_comb),
    }


def asegurar_carpeta_salida(carpeta: os.PathLike | str | None = None) -> Path:
    """Crea (si hace falta) y devuelve la carpeta de salida."""
    ruta = config.CARPETA_SALIDA if carpeta is None else Path(carpeta)
    ruta.mkdir(parents=True, exist_ok=True)
    return ruta
