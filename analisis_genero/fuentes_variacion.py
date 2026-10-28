"""Pipeline 57 — descomposición de las fuentes de variación y su tamaño de efecto.

La clasificación del género se apoya en la señal espectral, pero esa señal no solo depende del género: también del
**momento de muestreo**, de la **fenología** (ciclo a floración y estado fenológico al muestrear), del **grupo
funcional** (herbácea, trepadora, arbustiva), de la **tribu** y del **genotipo** (accesión). Este pipeline cuantifica
cuánto aporta cada fuente, con cuatro análisis complementarios:

A. **Partición de la varianza espectral por accesión** (los mismos datos que ven los clasificadores; RDA / regresión
   multivariada, Borcard et al. 1992; Peres-Neto et al. 2006). Respuesta: todas las variables del enfoque
   estandarizadas (UAS tras VIF, 2151 bandas NIRS, o ambos bloques balanceados). Bloques: momento de muestreo (fecha,
   factor), fenología (splines cúbicos naturales, 3 gl, del ciclo a floración y de los días desde floración),
   grupo funcional y taxonomía (género, que contiene a la tribu). Se informa, con R² ajustado: la fracción de cada
   bloque solo, su fracción **única** (dado el resto; permutación de residuos de Freedman & Lane 1983) y la
   **compartida**; y una descomposición **secuencial** momento → fenología → grupo funcional → tribu → género.
   Con una muestra por accesión el genotipo queda en el residuo.

B. **Partición a nivel de parcela (UAS, con las 3 réplicas de campo y varios vuelos)**: aquí sí se separa el genotipo
   (accesión) del error entre réplicas. Secuencia: fecha de vuelo → estado fenológico al vuelo → grupo funcional →
   tribu → género → genotipo → fecha × genotipo → residuo (réplicas), como ω² parcial secuencial (descuenta lo que
   explicaría el azar con los cientos de gl del genotipo y de la interacción). Se repite con el genotipo antes que la
   fecha para mostrar cuánto depende del orden. Solo vuelos posteriores al establecimiento (``config.FECHA_MIN_VUELO_PARCELA``),
   que incluyen todos los que asigna el emparejamiento temporal; se excluyen parcelas registradas como muertas.

C. **GAM binomial del acierto de clasificación** (¿qué hace que una accesión se clasifique bien?). Para cada modelo
   (logística, PLS-DA, RF) y enfoque: ``logit P(acierto) = s(día de muestreo) + s(días desde floración) + grupo
   funcional + grupo taxonómico + log(nº de accesiones del género)``, con splines cúbicos naturales centrados (3 gl;
   Wood 2017). El ciclo a floración no entra: fecha de muestreo ≈ siembra + ciclo + días desde floración, así que con
   el momento y el estado fenológico en el modelo el ciclo es redundante. Solo géneros con >= 
   ``config.MIN_ACCESIONES_GENERO`` accesiones (los de 1-2 no se pueden aprender en CV). Con ~15 géneros, las variables
   de nivel género separan el modelo (géneros que siempre aciertan o fallan) y un intercepto aleatorio por género
   colapsa a 0 en su moda; por eso el modelo es una logística con **penalización L2** equivalente a una previa
   N(0, 2.5²) por coeficiente (Gelman et al. 2008) y la incertidumbre se obtiene por **bootstrap de géneros
   completos** (respeta la agrupación). Tamaño de efecto: devianza explicada única de cada término y efecto marginal
   medio en la probabilidad de acierto (P75 frente a P25 en continuas; cada nivel frente a la referencia en factores).

D. **Descomposición multinomial de la capacidad predictiva** (CV con los mismos folds). Regresión logística multinomial
   del género con: solo espectro; solo cada covariable; solo covariables (momento + fenología + grupo funcional);
   modelo completo (espectro + covariables) y el completo sin cada bloque. Contribución **única** de un bloque =
   acierto del completo − acierto sin ese bloque (IC 95 % bootstrap pareado). Si las covariables solas predicen el
   género, el espectro podría estar identificando el momento de muestreo y no la planta: es la prueba directa de
   confusión.

Salidas en ``config.CARPETA_SALIDA`` (prefijo ``57_``): ver ``README.md``.
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from . import config, datos, filogenia, graficos, logistica, modelos

PREFIJO = "57_"
BLOQUES_ACCESION = ("momento", "fenologia", "grupo_funcional", "taxonomia")
NOMBRE_BLOQUE = {"momento": "Momento de muestreo", "fenologia": "Fenología", "grupo_funcional": "Grupo funcional",
                 "taxonomia": "Taxonomía (género)", "tribu": "Tribu", "genero": "Género | tribu",
                 "fecha_vuelo": "Fecha de vuelo", "estado_fenologico": "Estado fenológico al vuelo",
                 "genotipo": "Genotipo | género", "fecha_x_genotipo": "Fecha × genotipo",
                 "espectro": "Espectro", "covariables": "Covariables (momento + fenología + grupo funcional)"}
NOMBRE_BLOQUE_EN = {"momento": "Sampling date", "fenologia": "Phenology", "grupo_funcional": "Functional group",
                    "taxonomia": "Taxonomy (genus)", "tribu": "Tribe", "genero": "Genus | tribe",
                    "fecha_vuelo": "Flight date", "estado_fenologico": "Phenological stage at flight",
                    "genotipo": "Genotype | genus", "fecha_x_genotipo": "Date × genotype",
                    "espectro": "Spectrum", "covariables": "Covariates (date + phenology + functional group)"}


# --------------------------------------------------------------------------------------
# Matrices de diseño
# --------------------------------------------------------------------------------------

def dummies(valores) -> np.ndarray:
    """Variables indicadoras (se omite el primer nivel: el intercepto va aparte)."""
    return pd.get_dummies(pd.Series(np.asarray(valores, dtype=object)).astype(str), drop_first=True).to_numpy(float)


def spline(x, gl: int = config.GL_SPLINE) -> np.ndarray:
    """Base de spline cúbico natural centrada (sin columna constante), ``gl`` grados de libertad."""
    return np.asarray(patsy.dmatrix(f"cr(x, df={gl}, constraints='center') - 1", {"x": np.asarray(x, float)}))


def grupo_taxonomico(genero: pd.Series) -> pd.Series:
    """Tribus agrupadas para el GAM (con pocos géneros por tribu el modelo se separa): las dos tribus grandes,
    el clado dalbergioide, las Caesalpinioideae (incl. mimosoides) y el resto de Papilionoideae."""
    tribu = genero.map(filogenia.CLASIFICACION["tribu"])
    clado = genero.map(filogenia.CLASIFICACION["clado"])
    subfamilia = genero.map(filogenia.CLASIFICACION["subfamilia"])
    grupo = np.where(tribu.isin(["Desmodieae", "Phaseoleae s.l."]), tribu,
                     np.where(clado == "Dalbergioide", "Dalbergioide",
                              np.where(subfamilia == "Papilionoideae", "Otras Papilionoideae", "Caesalpinioideae y Cercidoideae")))
    return pd.Series(grupo, index=genero.index)


def bloques_accesion(cov: pd.DataFrame) -> dict[str, np.ndarray]:
    """Diseño de cada bloque de covariables por accesión (filas en el orden de ``cov``)."""
    return {"momento": dummies(cov["fecha_muestreo"].dt.strftime("%Y-%m-%d")),
            "fenologia": np.hstack([spline(cov["dias_floracion"]), spline(cov["dias_desde_floracion"])]),
            "grupo_funcional": dummies(cov["grupo_funcional"]),
            "taxonomia": dummies(cov["genero"])}


# --------------------------------------------------------------------------------------
# A y B. Partición de la varianza (regresión multivariada, R² ajustado)
# --------------------------------------------------------------------------------------

def _reducir_respuesta(Y: np.ndarray) -> np.ndarray:
    """Centra ``Y`` y la reemplaza por sus coordenadas principales (U·S, rango completo): conserva exactamente las
    sumas de cuadrados y los ajustes de cualquier regresión lineal, pero con a lo sumo n columnas."""
    Yc = Y - Y.mean(axis=0)
    U, S, _ = np.linalg.svd(Yc, full_matrices=False)
    mantener = S > S.max() * 1e-10
    return U[:, mantener] * S[mantener]


def _con_intercepto(X: np.ndarray | None, n: int) -> np.ndarray:
    return np.ones((n, 1)) if X is None or X.shape[1] == 0 else np.hstack([np.ones((n, 1)), X])


def _base_ortonormal(X: np.ndarray) -> np.ndarray:
    """Base ortonormal del espacio columna de ``X`` (QR con pivoteo vía SVD, tolera columnas colineales)."""
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, S > S.max() * 1e-10]


def _ajuste(Y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, int]:
    """Valores ajustados por mínimos cuadrados y rango de ``X`` (grados de libertad efectivos, con intercepto)."""
    Q = _base_ortonormal(X)
    return Q @ (Q.T @ Y), Q.shape[1]


def r2_ajustado(r2: float, n: int, p: int) -> float:
    """R² ajustado de Ezekiel; ``p`` = nº de predictores sin contar el intercepto."""
    return 1 - (1 - r2) * (n - 1) / (n - p - 1) if n - p - 1 > 0 else np.nan


def _r2(Y: np.ndarray, X: np.ndarray | None) -> tuple[float, float, int]:
    n = Y.shape[0]
    total = float(np.sum((Y - Y.mean(axis=0)) ** 2))
    ajustado, rango = _ajuste(Y, _con_intercepto(X, n))
    r2 = 1 - float(np.sum((Y - ajustado) ** 2)) / total
    return r2, r2_ajustado(r2, n, rango - 1), rango - 1


def _apilar(bloques: dict[str, np.ndarray], nombres) -> np.ndarray | None:
    elegidos = [bloques[b] for b in nombres]
    return np.hstack(elegidos) if elegidos else None


def particion_varianza(Y: np.ndarray, bloques: dict[str, np.ndarray],
                       n_permutaciones: int = config.N_PERMUTACIONES_PARTICION,
                       semilla: int = config.SEMILLA) -> pd.DataFrame:
    """Fracción de varianza (R² ajustado) de cada bloque solo, única (dado el resto) y compartida.

    La prueba de la fracción única es la permutación de residuos del modelo reducido (Freedman & Lane 1983) con el
    pseudo-F multivariado ``[(SCR_red - SCR_comp)/gl] / [SCR_comp/gl_res]`` (traza, como en RDA/PERMANOVA)."""
    Y = _reducir_respuesta(Y)
    n = Y.shape[0]
    nombres = list(bloques)
    r2_total, r2a_total, p_total = _r2(Y, _apilar(bloques, nombres))
    generador = np.random.default_rng(semilla)
    filas = []
    for b in nombres:
        otros = [o for o in nombres if o != b]
        _, r2a_solo, gl_solo = _r2(Y, bloques[b])
        Q_red = _base_ortonormal(_con_intercepto(_apilar(bloques, otros), n))
        Q_comp = _base_ortonormal(_con_intercepto(_apilar(bloques, nombres), n))
        rango_red, rango_c = Q_red.shape[1], Q_comp.shape[1]
        gl = max(rango_c - rango_red, 1)
        ajustado_red = Q_red @ (Q_red.T @ Y)
        _, r2a_red, _ = _r2(Y, _apilar(bloques, otros))
        residuo_red = Y - ajustado_red

        def pseudo_f(Yp: np.ndarray) -> float:
            # las bases se calculan una sola vez: cada permutación cuesta dos productos de matrices
            scr_r = np.sum(Yp ** 2) - np.sum((Q_red.T @ Yp) ** 2)
            scr_c = np.sum(Yp ** 2) - np.sum((Q_comp.T @ Yp) ** 2)
            return float(((scr_r - scr_c) / gl) / (scr_c / (n - rango_c)))

        observado = pseudo_f(Y)
        nulos = np.array([pseudo_f(ajustado_red + residuo_red[generador.permutation(n)])
                          for _ in range(n_permutaciones)])
        filas.append({"bloque": b, "gl": gl_solo, "r2_ajustado_solo": r2a_solo,
                      "r2_ajustado_unico": r2a_total - r2a_red, "pseudo_F_unico": observado,
                      "p_unico": float((np.sum(nulos >= observado) + 1) / (n_permutaciones + 1))})
    tabla = pd.DataFrame(filas)
    compartido = r2a_total - tabla["r2_ajustado_unico"].sum()
    tabla = pd.concat([tabla, pd.DataFrame([
        {"bloque": "compartido", "r2_ajustado_unico": compartido},
        {"bloque": "total", "gl": p_total, "r2_ajustado_solo": r2a_total, "r2_ajustado_unico": r2a_total,
         "r2_total_sin_ajustar": r2_total},
        {"bloque": "residuo", "r2_ajustado_unico": 1 - r2a_total}])], ignore_index=True)
    return tabla


def particion_secuencial(Y: np.ndarray, bloques: list[tuple[str, np.ndarray]]) -> pd.DataFrame:
    """Descomposición secuencial (tipo I) de la suma de cuadrados multivariada (traza), agregando cada bloque en orden.

    Para cada bloque: ``eta2`` = proporción de la suma de cuadrados total que agrega (η², suma 1 con el residuo) y
    ``omega2`` = ω² parcial secuencial, ``(SC_bloque - gl·CM_res) / (SC_total + CM_res)`` (Olejnik & Algina 2003), que
    descuenta lo que un factor sin efecto explicaría por azar con esos grados de libertad: con bloques de cientos de
    gl (genotipo, fecha × genotipo) η² sobrestima mucho su efecto y ω² no. ``CM_res`` es el cuadrado medio residual del
    modelo completo. También se informa el incremento de R² ajustado (útil con pocos gl)."""
    Y = _reducir_respuesta(Y)
    n = Y.shape[0]
    total = float(np.sum(Y ** 2))
    filas, acumulado, previo_r2, previo_r2a, previo_gl = [], None, 0.0, 0.0, 0
    for nombre, X in bloques:
        acumulado = X if acumulado is None else np.hstack([acumulado, X])
        r2, r2a, gl = _r2(Y, acumulado)
        filas.append({"bloque": nombre, "gl_bloque": gl - previo_gl, "sc_bloque": (r2 - previo_r2) * total,
                      "eta2": r2 - previo_r2, "incremento_r2_ajustado": r2a - previo_r2a,
                      "r2_acumulado": r2, "r2_ajustado_acumulado": r2a})
        previo_r2, previo_r2a, previo_gl = r2, r2a, gl
    gl_res = n - previo_gl - 1
    cm_res = (1 - previo_r2) * total / gl_res
    for fila in filas:
        fila["omega2"] = (fila["sc_bloque"] - fila["gl_bloque"] * cm_res) / (total + cm_res)
    tabla = pd.DataFrame(filas)
    residuo = {"bloque": "residuo", "gl_bloque": gl_res, "sc_bloque": (1 - previo_r2) * total, "eta2": 1 - previo_r2,
               "incremento_r2_ajustado": 1 - previo_r2a,
               # lo que no explica ningún bloque más allá del azar (los ω² negativos cuentan como 0)
               "omega2": 1 - tabla["omega2"].clip(lower=0).sum()}
    return pd.concat([tabla, pd.DataFrame([residuo])], ignore_index=True).drop(columns="sc_bloque")


def _respuesta_estandarizada(d: datos.DatosEnfoque) -> np.ndarray:
    todos = np.arange(len(d.accesiones))
    return modelos.estandarizar_bloques(d.bloques, todos, todos)[0]


def cargar_uas_por_parcela(nombres_variables: list[str], verbose: bool = False) -> pd.DataFrame:
    """Variables UAS (las mismas que usa el enfoque UAS) por parcela y fecha de vuelo, con la accesión y la réplica.
    Solo vuelos desde ``config.FECHA_MIN_VUELO_PARCELA`` y parcelas vivas al muestreo."""
    tabla = datos.cargar_uas_parcela_vuelo()
    parcelas = datos.cargar_parcelas()
    muertas = set(parcelas.loc[parcelas["estado"] == "Dead", "plot_no"])
    tabla = tabla[(tabla["fecha_vuelo"] >= config.FECHA_MIN_VUELO_PARCELA) & ~tabla["plot_no"].isin(muertas)]
    tabla = datos.filtrar_accesiones(tabla, "accesion")
    tabla = tabla.dropna(subset=nombres_variables)
    tabla["accesion"] = pd.to_numeric(tabla["accesion"], errors="coerce").astype(int)
    return tabla[["plot_no", "fecha_vuelo", "accesion"] + nombres_variables].reset_index(drop=True)


def particion_parcelas(tabla: pd.DataFrame, nombres_variables: list[str], cov: pd.DataFrame) -> pd.DataFrame:
    """Descomposición secuencial a nivel de parcela × vuelo (UAS), en dos órdenes (momento primero / genotipo
    primero), para separar el genotipo del error entre réplicas."""
    Y = tabla[nombres_variables].to_numpy(float)
    Y = (Y - Y.mean(axis=0)) / np.where(Y.std(axis=0) > 0, Y.std(axis=0), 1)
    c = cov.reindex(tabla["accesion"].to_numpy())
    fecha = pd.to_datetime(tabla["fecha_vuelo"]).to_numpy()
    estado = (pd.Series(fecha) - c["fecha_floracion"].reset_index(drop=True)).dt.days.to_numpy(float)
    genero = c["genero"].to_numpy(dtype=object)
    diseno = {"fecha_vuelo": dummies(tabla["fecha_vuelo"]),
              "estado_fenologico": spline(estado),
              "grupo_funcional": dummies(c["grupo_funcional"]),
              "tribu": dummies(pd.Series(genero).map(filogenia.CLASIFICACION["tribu"])),
              "genero": dummies(genero),
              "genotipo": dummies(tabla["accesion"]),
              "fecha_x_genotipo": dummies(tabla["fecha_vuelo"].astype(str) + "|" + tabla["accesion"].astype(str))}
    ordenes = {"momento_primero": ["fecha_vuelo", "estado_fenologico", "grupo_funcional", "tribu", "genero",
                                   "genotipo", "fecha_x_genotipo"],
               "genotipo_primero": ["grupo_funcional", "tribu", "genero", "genotipo", "fecha_vuelo",
                                    "estado_fenologico", "fecha_x_genotipo"]}
    salida = []
    for nombre_orden, orden in ordenes.items():
        # cada bloque se agrega completo; como los niveles superiores están anidados en los inferiores, el
        # incremento de 'genero' es 'género dentro de tribu', el de 'genotipo' es 'genotipo dentro de género', etc.
        salida.append(particion_secuencial(Y, [(b, diseno[b]) for b in orden]).assign(orden=nombre_orden))
    tabla_salida = pd.concat(salida, ignore_index=True)
    tabla_salida.attrs.update({"n_parcelas_vuelo": len(tabla), "n_parcelas": tabla["plot_no"].nunique(),
                               "n_vuelos": tabla["fecha_vuelo"].nunique(), "n_accesiones": tabla["accesion"].nunique()})
    return tabla_salida


# --------------------------------------------------------------------------------------
# C. GAM binomial del acierto
# --------------------------------------------------------------------------------------

TERMINOS_GAM = {
    "momento": "cr(dia_muestreo, df={gl}, constraints='center')",
    "estado_fenologico": "cr(dias_desde_floracion, df={gl}, constraints='center')",
    "grupo_funcional": "C(grupo_funcional)",
    "grupo_taxonomico": "C(grupo_taxonomico)",
    "tamano_genero": "np.log(n_genero)",
}
VARIABLE_TERMINO = {"momento": "dia_muestreo", "estado_fenologico": "dias_desde_floracion",
                    "grupo_funcional": "grupo_funcional", "grupo_taxonomico": "grupo_taxonomico",
                    "tamano_genero": "n_genero"}
NOMBRE_TERMINO = {"momento": "Momento de muestreo", "estado_fenologico": "Fenología: días desde floración",
                  "grupo_funcional": "Grupo funcional", "grupo_taxonomico": "Tribu / grupo taxonómico",
                  "tamano_genero": "Nº de accesiones del género"}
NOMBRE_TERMINO_EN = {"momento": "Sampling date", "estado_fenologico": "Phenology: days since flowering",
                     "grupo_funcional": "Functional group", "grupo_taxonomico": "Tribe / taxonomic group",
                     "tamano_genero": "No. of accessions of the genus"}


class _DisenoGAM:
    """Matriz de diseño del GAM y sus escenarios contrafactuales, construidos UNA vez con los nudos de los datos
    completos: el bootstrap solo reindexa filas, así que todas las remuestras usan la misma base de splines."""

    def __init__(self, datos_gam: pd.DataFrame, n_rejilla: int = 40):
        formula = " + ".join(TERMINOS_GAM[t].format(gl=config.GL_SPLINE) for t in TERMINOS_GAM)
        self.X = patsy.dmatrix(formula, datos_gam, return_type="dataframe")
        self.info = self.X.design_info
        self.y = datos_gam["acierto"].to_numpy(float)
        self.genero = datos_gam["genero"].to_numpy()
        self.columnas = {t: np.r_[self.info.term_name_slices[TERMINOS_GAM[t].format(gl=config.GL_SPLINE)]]
                         for t in TERMINOS_GAM}
        self.contrastes: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        for t in TERMINOS_GAM:
            variable = VARIABLE_TERMINO[t]
            for etiqueta, (a, b) in self._valores_contraste(datos_gam, variable).items():
                self.contrastes[(t, etiqueta)] = (self._escenario(datos_gam, variable, a),
                                                  self._escenario(datos_gam, variable, b))
        self.rejillas: dict[str, tuple[np.ndarray, list[np.ndarray]]] = {}
        for t in ("momento", "estado_fenologico"):
            variable = VARIABLE_TERMINO[t]
            valores = np.linspace(*datos_gam[variable].quantile([0.05, 0.95]), n_rejilla)
            self.rejillas[t] = (valores, [self._escenario(datos_gam, variable, v) for v in valores])

    def _escenario(self, datos_gam: pd.DataFrame, variable: str, valor) -> np.ndarray:
        return np.asarray(patsy.build_design_matrices([self.info], datos_gam.assign(**{variable: valor}))[0])

    @staticmethod
    def _valores_contraste(datos_gam: pd.DataFrame, variable: str) -> dict[str, tuple]:
        """Continuas: percentil 75 frente a 25 (P90/P10 obligaría a combinaciones imposibles, porque momento y
        fenología están correlacionados). Factores: cada nivel frente al de referencia (primero alfabético)."""
        if not pd.api.types.is_numeric_dtype(datos_gam[variable]):
            niveles = sorted(datos_gam[variable].unique())
            return {f"{nivel} vs. {niveles[0]}": (niveles[0], nivel) for nivel in niveles[1:]}
        bajo, alto = datos_gam[variable].quantile([0.25, 0.75])
        return {f"P75 ({alto:.0f}) vs. P25 ({bajo:.0f})": (bajo, alto)}


def _ajustar_penalizado(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Logística con penalización L2 equivalente a una previa N(0, ``config.ESCALA_PREVIA_GAM``²) en cada coeficiente
    (sin penalizar el intercepto): evita la separación de géneros que siempre aciertan o fallan (Gelman et al. 2008)."""
    alfa = np.full(X.shape[1], 1 / (len(y) * config.ESCALA_PREVIA_GAM ** 2))
    alfa[0] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(sm.GLM(y, X, family=sm.families.Binomial()).fit_regularized(alpha=alfa, L1_wt=0.0).params)


def _devianza(X: np.ndarray, y: np.ndarray, beta: np.ndarray) -> float:
    p = np.clip(1 / (1 + np.exp(-(X @ beta))), 1e-12, 1 - 1e-12)
    return float(-2 * np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _probabilidad(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(X @ beta)))


def gam_acierto(datos_gam: pd.DataFrame, n_bootstrap: int = config.N_BOOTSTRAP_GAM,
                semilla: int = config.SEMILLA) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """GAM logístico penalizado del acierto. Devuelve ``(terminos, efectos_marginales, curvas)``.

    * Importancia de cada término: devianza explicada única (% de la devianza nula) = aumento de la devianza al
      quitarlo del modelo completo.
    * Efecto marginal medio (puntos porcentuales de probabilidad de acierto) de cada contraste y curvas parciales
      promedio, con IC 95 % por bootstrap de GÉNEROS completos (las accesiones de un género no son independientes)."""
    diseno = _DisenoGAM(datos_gam)
    X, y = diseno.X.to_numpy(), diseno.y
    beta = _ajustar_penalizado(X, y)
    d_completo = _devianza(X, y, beta)
    p0 = np.clip(y.mean(), 1e-12, 1 - 1e-12)
    d_nulo = float(-2 * np.sum(y * np.log(p0) + (1 - y) * np.log(1 - p0)))
    filas = []
    for t, columnas in diseno.columnas.items():
        resto = np.setdiff1d(np.arange(X.shape[1]), columnas)
        d_sin = _devianza(X[:, resto], y, _ajustar_penalizado(X[:, resto], y))
        filas.append({"termino": t, "gl": len(columnas),
                      "devianza_explicada_unica_pct": 100 * (d_sin - d_completo) / d_nulo})
    terminos = pd.DataFrame(filas)
    terminos.attrs["devianza_explicada_total_pct"] = 100 * (1 - d_completo / d_nulo)

    def efectos(b: np.ndarray, idx: np.ndarray) -> tuple[dict, dict]:
        ame = {c: float(np.mean(_probabilidad(x1[idx], b) - _probabilidad(x0[idx], b)))
               for c, (x0, x1) in diseno.contrastes.items()}
        curvas = {t: np.array([np.mean(_probabilidad(x[idx], b)) for x in escenarios])
                  for t, (_, escenarios) in diseno.rejillas.items()}
        return ame, curvas

    todos = np.arange(len(y))
    ame_obs, curvas_obs = efectos(beta, todos)
    filas_genero = pd.Series(todos).groupby(diseno.genero).apply(np.asarray)
    generos = filas_genero.index.to_numpy()
    generador = np.random.default_rng(semilla)
    ame_boot = {c: [] for c in ame_obs}
    curvas_boot = {t: [] for t in curvas_obs}
    for _ in range(n_bootstrap):
        idx = np.concatenate([filas_genero[g] for g in generador.choice(generos, len(generos), replace=True)])
        if y[idx].min() == y[idx].max():
            continue
        b = _ajustar_penalizado(X[idx], y[idx])
        ame, curvas = efectos(b, idx)
        for c, v in ame.items():
            ame_boot[c].append(v)
        for t, v in curvas.items():
            curvas_boot[t].append(v)

    tabla_efectos = pd.DataFrame([{"termino": t, "contraste": etiqueta, "efecto_pp": 100 * v,
                                   "ic95_inf_pp": 100 * np.quantile(ame_boot[(t, etiqueta)], 0.025),
                                   "ic95_sup_pp": 100 * np.quantile(ame_boot[(t, etiqueta)], 0.975),
                                   "n_bootstrap": len(ame_boot[(t, etiqueta)])}
                                  for (t, etiqueta), v in ame_obs.items()])
    tabla_curvas = pd.concat([pd.DataFrame({"termino": t, "x": diseno.rejillas[t][0], "p_acierto": curvas_obs[t],
                                            "ic95_inf": np.quantile(np.vstack(curvas_boot[t]), 0.025, axis=0),
                                            "ic95_sup": np.quantile(np.vstack(curvas_boot[t]), 0.975, axis=0)})
                              for t in curvas_obs], ignore_index=True)
    return terminos, tabla_efectos, tabla_curvas


def tabla_para_gam(predicciones: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    """Une las predicciones fuera de muestra (``accesion``, ``genero_real``, ``predicho``) con las covariables y
    deja solo géneros aprendibles (>= ``config.MIN_ACCESIONES_GENERO`` accesiones)."""
    tabla = predicciones.join(cov, on="accesion")
    tabla = tabla[tabla["n_genero"] >= config.MIN_ACCESIONES_GENERO].copy()
    tabla["acierto"] = (tabla["predicho"].astype(str) == tabla["genero_real"].astype(str)).astype(int)
    tabla["grupo_taxonomico"] = grupo_taxonomico(tabla["genero"]).astype(object)
    tabla["grupo_funcional"] = tabla["grupo_funcional"].astype(object)
    return tabla.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# D. Descomposición multinomial de la capacidad predictiva
# --------------------------------------------------------------------------------------

def _cv_multinomial(Z_espectro: np.ndarray | None, W: np.ndarray | None, y: np.ndarray,
                    semilla: int = config.SEMILLA) -> np.ndarray:
    """Logística multinomial L2 con los mismos folds externos del pipeline 41. ``Z_espectro``: bloques espectrales
    originales (se estandarizan y proyectan en ``n_pc`` componentes dentro del fold); ``W``: covariables. C se
    elige en CV interno. Devuelve el género predicho fuera de muestra."""
    y = np.asarray(y, dtype=object)
    predicho = np.empty(len(y), dtype=object)
    externo = StratifiedKFold(n_splits=config.N_FOLDS_EXTERNOS, shuffle=True, random_state=semilla)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        particiones = list(externo.split(np.zeros(len(y)), y))

        def matriz(tr, te):
            partes_tr, partes_te = [], []
            if Z_espectro is not None:
                bloques, n_pc = Z_espectro
                a, b = logistica._componentes(bloques, tr, te, n_pc)
                partes_tr.append(a)
                partes_te.append(b)
            if W is not None:
                media, desv = W[tr].mean(axis=0), W[tr].std(axis=0)
                desv[desv == 0] = 1.0
                partes_tr.append((W[tr] - media) / desv)
                partes_te.append((W[te] - media) / desv)
            return np.hstack(partes_tr), np.hstack(partes_te)

        for i_tr, i_te in particiones:
            interno = StratifiedKFold(n_splits=config.N_FOLDS_INTERNOS, shuffle=True, random_state=semilla)
            aciertos = {C: [] for C in config.GRILLA_C_LOGISTICA}
            for a, b in interno.split(i_tr, y[i_tr]):
                X_a, X_b = matriz(i_tr[a], i_tr[b])
                for C in config.GRILLA_C_LOGISTICA:
                    aciertos[C].append(np.mean(logistica._ajustar(X_a, y[i_tr[a]], C).predict(X_b) == y[i_tr[b]]))
            C = max(aciertos, key=lambda c: (np.mean(aciertos[c]), -c))
            X_tr, X_te = matriz(i_tr, i_te)
            predicho[i_te] = logistica._ajustar(X_tr, y[i_tr], C).predict(X_te)
    return predicho


def descomposicion_multinomial(d: datos.DatosEnfoque, cov: pd.DataFrame, n_pc: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Acierto fuera de muestra de cada combinación de bloques y contribución única de cada bloque."""
    c = cov.reindex(d.accesiones)
    b = bloques_accesion(c)
    covariables = {"momento": b["momento"], "fenologia": b["fenologia"], "grupo_funcional": b["grupo_funcional"]}
    espectro = (d.bloques, n_pc)
    y = d.genero
    modelos_cv = {"espectro": (espectro, None),
                  **{k: (None, v) for k, v in covariables.items()},
                  "covariables": (None, np.hstack(list(covariables.values()))),
                  "completo": (espectro, np.hstack(list(covariables.values())))}
    for k in covariables:
        modelos_cv[f"completo_sin_{k}"] = (espectro, np.hstack([v for o, v in covariables.items() if o != k]))
    resultados = Parallel(n_jobs=config.N_JOBS)(delayed(_cv_multinomial)(Z, W, y) for Z, W in modelos_cv.values())
    predicciones = dict(zip(modelos_cv, resultados))
    remuestras = logistica.intervalo_bootstrap(y, predicciones)
    filas = []
    for nombre, predicho in predicciones.items():
        filas.append({"modelo": nombre, "accuracy": float(np.mean(predicho == y)),
                      "balanced_accuracy": float(balanced_accuracy_score(y.astype(str), predicho.astype(str))),
                      "accuracy_ic95_inf": float(np.quantile(remuestras[nombre][:, 0], 0.025)),
                      "accuracy_ic95_sup": float(np.quantile(remuestras[nombre][:, 0], 0.975))})
    tabla = pd.DataFrame(filas)
    unicos = []
    reducidos = {"espectro": "covariables", **{k: f"completo_sin_{k}" for k in covariables}}
    for bloque, reducido in reducidos.items():
        dif = remuestras["completo"] - remuestras[reducido]
        unicos.append({"bloque": bloque,
                       "contribucion_unica_accuracy": float(np.mean(predicciones["completo"] == y)
                                                            - np.mean(predicciones[reducido] == y)),
                       "ic95_inf": float(np.quantile(dif[:, 0], 0.025)), "ic95_sup": float(np.quantile(dif[:, 0], 0.975)),
                       "contribucion_unica_balanced": float(
                           balanced_accuracy_score(y.astype(str), predicciones["completo"].astype(str))
                           - balanced_accuracy_score(y.astype(str), predicciones[reducido].astype(str))),
                       "balanced_ic95_inf": float(np.quantile(dif[:, 1], 0.025)),
                       "balanced_ic95_sup": float(np.quantile(dif[:, 1], 0.975))})
    return tabla, pd.DataFrame(unicos)


def componentes_logistica(carpeta: Path) -> dict[str, int]:
    """Nº de componentes para el espectro en D: la mediana de los elegidos por el CV anidado del pipeline 56."""
    ruta = carpeta / "56_metricas_modelos.csv"
    if not ruta.exists():
        raise FileNotFoundError("Falta 56_metricas_modelos.csv: ejecuta antes el pipeline 56 (línea base logística).")
    tabla = pd.read_csv(ruta, encoding="utf-8-sig")
    tabla = tabla[tabla["modelo"] == "logistica"].set_index("enfoque")
    return {e: int(np.median(eval(v))) for e, v in tabla["componentes_por_fold"].items()}  # noqa: S307 (lista literal propia)


# --------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------

def _leer_predicciones(carpeta: Path) -> dict[tuple[str, str], pd.DataFrame]:
    """Predicciones fuera de muestra de los pipelines 41 (PLS-DA, RF) y 56 (logística)."""
    salida = {}
    p41 = pd.read_csv(carpeta / "41_predicciones_por_accesion.csv", encoding="utf-8-sig")
    p56 = pd.read_csv(carpeta / "56_predicciones_logistica.csv", encoding="utf-8-sig")
    for enfoque in config.ENFOQUES:
        sub = p56[p56["enfoque"] == enfoque.clave]
        salida[("logistica", enfoque.clave)] = sub.rename(columns={"logistica": "predicho"})[
            ["accesion", "genero_real", "predicho"]]
        for modelo in ("plsda", "rf"):
            salida[(modelo, enfoque.clave)] = p41.rename(columns={f"{modelo}_{enfoque.clave}": "predicho"})[
                ["accesion", "genero_real", "predicho"]].dropna()
    return salida


FUENTE_EN = {"momento": "Sampling date", "fenologia": "Phenology", "grupo_funcional": "Functional group",
             "taxonomia": "Taxonomy (genus)", "compartido": "Shared (confounded)", "total": "Total explained",
             "residuo": "Residual", "fecha_vuelo": "Flight date", "estado_fenologico": "Phenological stage at flight",
             "tribu": "Tribe", "genero": "Genus within tribe", "genotipo": "Genotype within genus",
             "fecha_x_genotipo": "Flight date × genotype"}


def tabla_articulo_particion(particion: pd.DataFrame, parcela: pd.DataFrame) -> pd.DataFrame:
    """Partición de varianza para el manuscrito (encabezados en inglés): por accesión (R² ajustado único) y UAS por
    parcela (ω² parcial, momento primero)."""
    a = particion[particion["grupo_funcional_como"] == "tipo de planta"]
    filas = [{"Level": "Accession", "Approach": config.ENFOQUE_POR_CLAVE[r.enfoque].nombre_corto,
              "Source": FUENTE_EN.get(r.bloque, r.bloque),
              "Alone (adj. R², %)": "" if pd.isna(r.r2_ajustado_solo) else f"{r.r2_ajustado_solo * 100:.1f}",
              "Unique / increment (%)": f"{r.r2_ajustado_unico * 100:.1f}",
              "p (permutation)": "" if pd.isna(getattr(r, "p_unico", np.nan)) else
              ("< 0.001" if r.p_unico < 0.001 else f"{r.p_unico:.3f}")}
             for r in a.itertuples()]
    b = parcela[parcela["orden"] == "momento_primero"]
    filas += [{"Level": "UAV plot × flight (ω²)", "Approach": "UAV only", "Source": FUENTE_EN.get(r.bloque, r.bloque),
               "Alone (adj. R², %)": "", "Unique / increment (%)": f"{max(r.omega2, 0) * 100:.1f}",
               "p (permutation)": ""} for r in b.itertuples()]
    return pd.DataFrame(filas)


def _guardar(tabla: pd.DataFrame, carpeta: Path, nombre: str) -> None:
    tabla.to_csv(carpeta / f"{PREFIJO}{nombre}.csv", index=False, encoding="utf-8-sig")


_CONTEOS_PARCELA = ("n_parcelas_vuelo", "n_parcelas", "n_vuelos", "n_accesiones")


def guardar_conteos_parcela(tabla: pd.DataFrame) -> pd.DataFrame:
    """Copia los conteos de ``tabla.attrs`` (parcelas, vuelos...) a columnas, para que sobrevivan al CSV."""
    return tabla.assign(**{k: tabla.attrs[k] for k in _CONTEOS_PARCELA if k in tabla.attrs})


def leer_conteos_parcela(tabla: pd.DataFrame) -> pd.DataFrame:
    """Inverso de ``guardar_conteos_parcela``: devuelve los conteos a ``attrs`` (los usa la figura del panel B)."""
    presentes = [k for k in _CONTEOS_PARCELA if k in tabla.columns]
    salida = tabla.drop(columns=presentes)
    salida.attrs.update({k: int(tabla[k].iloc[0]) for k in presentes})
    return salida


def _leer(carpeta: Path, nombre: str) -> pd.DataFrame:
    ruta = carpeta / f"{PREFIJO}{nombre}.csv"
    if not ruta.exists():
        raise FileNotFoundError(f"Falta {ruta.name}: corre antes la parte que lo genera (sin --partes).")
    return pd.read_csv(ruta, encoding="utf-8-sig")


def _primero(tabla: pd.DataFrame, columnas: tuple[str, ...]) -> pd.DataFrame:
    return tabla[list(columnas) + [c for c in tabla.columns if c not in columnas]]


def parte_a(enfoques: dict, cov: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partición de la varianza espectral por accesión (única/compartida y secuencial), por enfoque."""
    filas_a, filas_sec = [], []
    for enfoque in config.ENFOQUES:
        d = enfoques[enfoque.clave]
        c = cov.reindex(d.accesiones)
        Y = _respuesta_estandarizada(d)
        bloques = bloques_accesion(c)
        inicio = time.time()
        filas_a.append(particion_varianza(Y, bloques).assign(enfoque=enfoque.clave, grupo_funcional_como="tipo de planta"))
        alternativo = {**bloques, "grupo_funcional": dummies(c["habito"])}
        filas_a.append(particion_varianza(Y, alternativo).assign(enfoque=enfoque.clave,
                                                                 grupo_funcional_como="hábito de crecimiento"))
        secuencia = [("momento", bloques["momento"]), ("fenologia", bloques["fenologia"]),
                     ("grupo_funcional", bloques["grupo_funcional"]),
                     ("tribu", dummies(c["genero"].map(filogenia.CLASIFICACION["tribu"]))),
                     ("genero", bloques["taxonomia"])]
        filas_sec.append(particion_secuencial(Y, secuencia).assign(enfoque=enfoque.clave))
        print(f"  {enfoque.nombre_corto}: listo [{time.time() - inicio:.0f} s]", flush=True)
    return (_primero(pd.concat(filas_a, ignore_index=True), ("enfoque", "grupo_funcional_como")),
            _primero(pd.concat(filas_sec, ignore_index=True), ("enfoque",)))


def parte_c(carpeta: Path, cov: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """GAM penalizado del acierto para cada modelo (logística, PLS-DA, RF) y enfoque."""
    filas_t, filas_e, filas_c = [], [], []
    for (modelo, enfoque), pred in _leer_predicciones(carpeta).items():
        inicio = time.time()
        datos_gam = tabla_para_gam(pred, cov)
        terminos, efectos, curvas = gam_acierto(datos_gam)
        clave = {"modelo": modelo, "enfoque": enfoque, "n_accesiones": len(datos_gam),
                 "n_generos": datos_gam["genero"].nunique(), "acierto_medio": datos_gam["acierto"].mean(),
                 "devianza_explicada_total_pct": terminos.attrs["devianza_explicada_total_pct"]}
        filas_t.append(terminos.assign(**clave))
        filas_e.append(efectos.assign(modelo=modelo, enfoque=enfoque))
        filas_c.append(curvas.assign(modelo=modelo, enfoque=enfoque))
        print(f"  {modelo:9s} {enfoque:9s}: n = {len(datos_gam)}, devianza explicada "
              f"{clave['devianza_explicada_total_pct']:.1f} %  [{time.time() - inicio:.0f} s]", flush=True)
    return (_primero(pd.concat(filas_t, ignore_index=True), ("modelo", "enfoque")),
            _primero(pd.concat(filas_e, ignore_index=True), ("modelo", "enfoque")),
            pd.concat(filas_c, ignore_index=True))


def parte_d(carpeta: Path, enfoques: dict, cov: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Descomposición multinomial de la capacidad predictiva, por enfoque."""
    n_pc = componentes_logistica(carpeta)
    filas_m, filas_u = [], []
    for enfoque in config.ENFOQUES:
        inicio = time.time()
        tabla_m, tabla_u = descomposicion_multinomial(enfoques[enfoque.clave], cov, n_pc[enfoque.clave])
        filas_m.append(tabla_m.assign(enfoque=enfoque.clave, n_componentes_espectro=n_pc[enfoque.clave]))
        filas_u.append(tabla_u.assign(enfoque=enfoque.clave))
        print(f"  {enfoque.nombre_corto}: listo [{time.time() - inicio:.0f} s]", flush=True)
    return (_primero(pd.concat(filas_m, ignore_index=True), ("enfoque",)),
            _primero(pd.concat(filas_u, ignore_index=True), ("enfoque",)))


def ejecutar(salida: str | Path | None = None, verbose: bool = False, partes: str = "ABCD") -> dict[str, pd.DataFrame]:
    """Corre las partes pedidas (``partes``, p. ej. ``"C"``); las demás se leen de sus CSV ya generados para armar
    las figuras y la tabla del artículo."""
    carpeta = datos.asegurar_carpeta_salida(salida)
    partes = partes.upper()
    print("Cargando datos, enfoques y covariables...", flush=True)
    enfoques = datos.cargar_datos_enfoques(verbose=verbose) if set(partes) & set("ABD") else None
    cov = datos.cargar_covariables()
    _guardar(cov.reset_index(), carpeta, "covariables_por_accesion")

    if "A" in partes:
        print("\n[A] Partición de la varianza espectral por accesión...", flush=True)
        tabla_a, tabla_sec = parte_a(enfoques, cov)
        _guardar(tabla_a, carpeta, "particion_varianza_accesion")
        _guardar(tabla_sec, carpeta, "particion_secuencial_accesion")
        vista = tabla_a[tabla_a["grupo_funcional_como"] == "tipo de planta"]
        print(vista[["enfoque", "bloque", "r2_ajustado_solo", "r2_ajustado_unico", "p_unico"]].round(3)
              .to_string(index=False))
    else:
        tabla_a = _leer(carpeta, "particion_varianza_accesion")
        tabla_sec = _leer(carpeta, "particion_secuencial_accesion")

    if "B" in partes:
        print("\n[B] Partición a nivel de parcela (UAS: réplicas y vuelos)...", flush=True)
        nombres_uas = enfoques["uas"].nombres_bloques[0]
        tabla_b = particion_parcelas(cargar_uas_por_parcela(nombres_uas, verbose=verbose), nombres_uas, cov)
        _guardar(guardar_conteos_parcela(tabla_b), carpeta, "particion_varianza_parcela_uas")
        print(f"  {tabla_b.attrs['n_parcelas_vuelo']} parcela×vuelo ({tabla_b.attrs['n_parcelas']} parcelas, "
              f"{tabla_b.attrs['n_vuelos']} vuelos, {tabla_b.attrs['n_accesiones']} accesiones)")
        print(tabla_b[["orden", "bloque", "gl_bloque", "eta2", "omega2"]].round(3).to_string(index=False))
    else:
        tabla_b = leer_conteos_parcela(_leer(carpeta, "particion_varianza_parcela_uas"))

    if "C" in partes:
        print("\n[C] GAM binomial (penalizado) del acierto de clasificación...", flush=True)
        tabla_t, tabla_e, tabla_curvas = parte_c(carpeta, cov)
        _guardar(tabla_t, carpeta, "gam_acierto_terminos")
        _guardar(tabla_e, carpeta, "gam_acierto_efectos_marginales")
        _guardar(tabla_curvas, carpeta, "gam_acierto_curvas")
        vista = tabla_e[tabla_e["modelo"] == "plsda"]
        print(vista[["enfoque", "termino", "contraste", "efecto_pp", "ic95_inf_pp", "ic95_sup_pp"]].round(1)
              .to_string(index=False))
    else:
        tabla_t = _leer(carpeta, "gam_acierto_terminos")
        tabla_e = _leer(carpeta, "gam_acierto_efectos_marginales")
        tabla_curvas = _leer(carpeta, "gam_acierto_curvas")

    if "D" in partes:
        print("\n[D] Descomposición multinomial de la capacidad predictiva...", flush=True)
        tabla_m, tabla_u = parte_d(carpeta, enfoques, cov)
        _guardar(tabla_m, carpeta, "multinomial_modelos")
        _guardar(tabla_u, carpeta, "multinomial_contribucion_unica")
        print(tabla_m[["enfoque", "modelo", "accuracy", "balanced_accuracy"]].round(3).to_string(index=False))
        print(tabla_u[["enfoque", "bloque", "contribucion_unica_accuracy", "ic95_inf", "ic95_sup"]].round(3)
              .to_string(index=False))
    else:
        tabla_m = _leer(carpeta, "multinomial_modelos")
        tabla_u = _leer(carpeta, "multinomial_contribucion_unica")

    _guardar(tabla_articulo_particion(tabla_a, tabla_b), carpeta, "tabla_articulo_particion")
    graficos.figura_fuentes_variacion(tabla_a, tabla_m, tabla_b, tabla_u,
                                      graficos.segun_idioma(NOMBRE_BLOQUE, NOMBRE_BLOQUE_EN),
                                      carpeta / f"{PREFIJO}fuentes_variacion")
    graficos.figura_gam_acierto(tabla_t, tabla_curvas, tabla_e, graficos.segun_idioma(NOMBRE_TERMINO, NOMBRE_TERMINO_EN),
                                carpeta / f"{PREFIJO}gam_acierto")
    print(f"\nListo. Resultados en: {carpeta}", flush=True)
    return {"particion": tabla_a, "secuencial": tabla_sec, "parcela": tabla_b, "gam_terminos": tabla_t,
            "gam_efectos": tabla_e, "multinomial": tabla_m, "multinomial_unica": tabla_u}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--salida", default=None, help="Carpeta de salida (por defecto config.CARPETA_SALIDA).")
    parser.add_argument("--verbose", action="store_true", help="Muestra el resumen de la carga de datos.")
    parser.add_argument("--partes", default="ABCD",
                        help="Partes a correr (A, B, C, D; por ejemplo C); las demás se leen de sus CSV.")
    argumentos = parser.parse_args(argv)
    ejecutar(argumentos.salida, argumentos.verbose, argumentos.partes)


if __name__ == "__main__":
    main()
