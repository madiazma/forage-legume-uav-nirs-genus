"""Pipeline 55 — ¿la distancia espectral entre géneros sigue la distancia filogenética?

Similitud morfológica/espectral y parentesco no tienen por qué coincidir: dos géneros lejanos pueden parecerse por
convergencia (hábito, fenología, ambiente) y dos géneros hermanos pueden verse distintos. Este pipeline lo mide de
forma explícita, sin volver a entrenar ningún modelo:

1. **Distancia filogenética entre géneros** (``D_filo``, millones de años). Se toma del megaárbol fechado de plantas
   con semilla de Smith & Brown (2018, *Am. J. Bot.* 105: 302-314; versión ALLMB v0.1). Para cada par de géneros es la
   **mediana** de la distancia patrística entre sus especies (hasta ``config.MAX_ESPECIES_POR_GENERO`` por género,
   semilla fija). La mediana entre especies, y no la edad del ancestro común de los géneros completos, hace que un
   género parafilético (p. ej. *Desmodium* s.l.) no quede artificialmente a la distancia de la tribu entera. La
   matriz se guarda en ``data/phylogeny/`` y solo se recalcula con ``--reconstruir``.
2. **Distancia espectral entre géneros** (``D_espectral``). Distancia euclidiana entre los centroides de cada género
   en el mismo espacio PCA que usa el agrupamiento (sección 2.6), para cada enfoque (UAS, NIRS, combinado).
3. **Test de Mantel** (Spearman, permutación de géneros) entre ``D_filo`` y ``D_espectral``, con los géneros con
   >= ``config.MIN_ACCESIONES_DISTANCIA`` accesiones (análisis principal: su centroide es estable) y con todos los
   géneros (sensibilidad). **Mantel parcial** controlando la diferencia de fecha de vuelo media entre géneros, porque
   la fecha de muestreo depende del ciclo a floración (rasgo con señal filogenética) y ya se sabe que los clústeres
   UAS están confundidos con la fecha (pipeline 43).
4. **Contraste por tribu**: ¿los géneros de una misma tribu (p. ej. Desmodieae: *Desmodium*, *Tadehagi*, *Uraria*…)
   están espectralmente más cerca entre sí que del resto? Permutación de las etiquetas de tribu entre géneros.
   Además, tabla focal *Desmodium*–*Tadehagi*–*Uraria* frente a *Bauhinia* y *Crotalaria*.
5. **Errores filogenéticamente informados**: para cada error de asignación (40: no supervisado 1 a 1; 41: PLS-DA y
   Random Forest) se mide ``D_filo(género real, género predicho)``. Si los errores caen entre parientes cercanos
   (*Desmodium* → *Tadehagi*) más de lo esperado al azar, el espectro guarda información filogenética aunque no
   alcance a separar géneros; si caen entre linajes lejanos (*Desmodium* → *Bauhinia*), la confusión es por
   convergencia/fecha. Complementa el ARI/NMI, que tratan todos los errores por igual. Se desglosa además por tribu
   del género real (solo tribus con >= 2 géneros en la colección), con FDR sobre todas las pruebas.

Salidas en ``config.CARPETA_SALIDA`` (prefijo ``55_``): ver ``README.md``.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

from . import config, datos, graficos, metricas

PREFIJO = "55_"

# --------------------------------------------------------------------------------------
# Clasificación de los 37 géneros de la colección (LPWG 2017, Taxon 66: 44-77; Phaseoleae s.l. incluye
# Diocleae de Queiroz et al. 2015). Solo se usa para agrupar pares y errores; las distancias salen del árbol.
# --------------------------------------------------------------------------------------
_CLASIFICACION = {
    # género: (subfamilia, clado, tribu)
    "Bauhinia": ("Cercidoideae", "Cercidoideae", "Cercideae"),
    "Chamaecrista": ("Caesalpinioideae", "Cassieae", "Cassieae"),
    "Desmanthus": ("Caesalpinioideae", "Mimosoide", "Mimoseae"),
    "Mimosa": ("Caesalpinioideae", "Mimosoide", "Mimoseae"),
    "Zapoteca": ("Caesalpinioideae", "Mimosoide", "Ingeae"),
    "Crotalaria": ("Papilionoideae", "Genistoide", "Crotalarieae"),
    "Aeschynomene": ("Papilionoideae", "Dalbergioide", "Dalbergieae"),
    "Arachis": ("Papilionoideae", "Dalbergioide", "Dalbergieae"),
    "Stylosanthes": ("Papilionoideae", "Dalbergioide", "Dalbergieae"),
    "Dalea": ("Papilionoideae", "Dalbergioide", "Amorpheae"),
    "Indigofera": ("Papilionoideae", "NPAAA", "Indigofereae"),
    "Coursetia": ("Papilionoideae", "Robinioide", "Robinieae"),
    "Sesbania": ("Papilionoideae", "Robinioide", "Sesbanieae"),
    "Tephrosia": ("Papilionoideae", "Milletioide", "Millettieae"),
    **{g: ("Papilionoideae", "Milletioide", "Desmodieae")
       for g in ("Desmodium", "Alysicarpus", "Codariocalyx", "Christia", "Uraria", "Tadehagi", "Dendrolobium")},
    **{g: ("Papilionoideae", "Milletioide", "Phaseoleae s.l.")
       for g in ("Centrosema", "Clitoria", "Canavalia", "Dioclea", "Cratylia", "Galactia", "Lablab", "Vigna",
                 "Macroptilium", "Cajanus", "Eriosema", "Flemingia", "Calopogonium", "Pachyrhizus", "Pueraria",
                 "Mucuna")},
}
CLASIFICACION = pd.DataFrame.from_dict(_CLASIFICACION, orient="index", columns=["subfamilia", "clado", "tribu"])
CLASIFICACION.index.name = "genero"


# --------------------------------------------------------------------------------------
# 1. Distancia filogenética entre géneros a partir del megaárbol
# --------------------------------------------------------------------------------------

_TOKENS_NEWICK = re.compile(r"\(|\)|,|;|:[^,();\[]+|\[[^\]]*\]|[^,();:\[]+")


def leer_newick(texto: str) -> tuple[np.ndarray, np.ndarray, dict[int, str]]:
    """Lector Newick mínimo y rápido (el megaárbol tiene ~350 000 hojas; dendropy tarda varios minutos).

    Devuelve ``(padre, longitud, hojas)``: para cada nodo, el índice de su padre (-1 en la raíz) y la longitud de la
    rama que lo une a él; ``hojas`` = ``{nodo: nombre}``. Los nodos quedan en preorden (el padre antes que el hijo)."""
    padre: list[int] = []
    longitud: list[float] = []
    hojas: dict[int, str] = {}
    actual, ultimo, previo = -1, -1, ""

    def nuevo(p: int) -> int:
        padre.append(p)
        longitud.append(0.0)
        return len(padre) - 1

    for token in _TOKENS_NEWICK.findall(texto):
        if token == "(":
            actual = ultimo = nuevo(actual)
        elif token == ")":
            ultimo, actual = actual, padre[actual]
        elif token == ",":
            ultimo = -1
        elif token == ";":
            break
        elif token.startswith(":"):
            longitud[ultimo] = float(token[1:])
        elif token.startswith("["):
            continue                                   # comentarios Newick
        elif previo != ")":                            # tras ")" el nombre es la etiqueta de un nodo interno
            ultimo = nuevo(actual)
            hojas[ultimo] = token.strip().strip("'")
        previo = token
    return np.asarray(padre), np.asarray(longitud), hojas


def _profundidades(padre: np.ndarray, longitud: np.ndarray) -> np.ndarray:
    profundidad = np.zeros(len(padre))
    for nodo in range(1, len(padre)):                  # preorden: el padre ya tiene su profundidad
        profundidad[nodo] = profundidad[padre[nodo]] + longitud[nodo]
    return profundidad


def distancias_patristicas(padre: np.ndarray, profundidad: np.ndarray, nodos: np.ndarray) -> np.ndarray:
    """Matriz de distancias patrísticas entre ``nodos`` (hojas): d(a, b) = prof(a) + prof(b) - 2·prof(MRCA)."""
    caminos = []
    for nodo in nodos:
        camino = [nodo]
        while padre[camino[-1]] >= 0:
            camino.append(padre[camino[-1]])
        caminos.append(camino[::-1])                   # de la raíz a la hoja
    largo = max(map(len, caminos))
    P = np.full((len(nodos), largo), -1)
    for i, camino in enumerate(caminos):
        P[i, :len(camino)] = camino
    D = np.zeros((len(nodos), len(nodos)))
    for i in range(len(nodos)):
        comun = np.cumprod((P == P[i]) & (P >= 0), axis=1).sum(axis=1)   # largo del prefijo común = MRCA
        mrca = P[i, comun - 1]
        D[i] = profundidad[nodos[i]] + profundidad[nodos] - 2 * profundidad[mrca]
    return D


def distancia_filogenetica_generos(ruta_arbol: str | Path, generos: list[str],
                                   max_especies: int = config.MAX_ESPECIES_POR_GENERO,
                                   semilla: int = config.SEMILLA) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``D_filo`` entre géneros (Ma): mediana de la distancia patrística entre sus especies en el árbol.

    Devuelve ``(matriz, muestreo)``; ``muestreo`` indica cuántas especies había y cuántas se usaron por género."""
    padre, longitud, hojas = leer_newick(Path(ruta_arbol).read_text(encoding="utf-8"))
    profundidad = _profundidades(padre, longitud)
    por_genero: dict[str, list[int]] = {g: [] for g in generos}
    for nodo, nombre in hojas.items():
        genero = nombre.split("_")[0]
        if genero in por_genero:
            por_genero[genero].append(nodo)
    faltan = [g for g, nodos in por_genero.items() if not nodos]
    if faltan:
        raise ValueError(f"Géneros ausentes del árbol: {faltan}")

    generador = np.random.default_rng(semilla)
    elegidos, etiquetas, muestreo = [], [], []
    for g in generos:
        nodos = np.sort(por_genero[g])
        usar = nodos if len(nodos) <= max_especies else np.sort(generador.choice(nodos, max_especies, replace=False))
        elegidos.extend(usar)
        etiquetas.extend([g] * len(usar))
        muestreo.append({"genero": g, "especies_en_arbol": len(nodos), "especies_usadas": len(usar)})
    D = distancias_patristicas(padre, profundidad, np.asarray(elegidos))
    etiquetas = np.asarray(etiquetas)

    matriz = pd.DataFrame(0.0, index=generos, columns=generos)
    for i, a in enumerate(generos):
        for b in generos[i + 1:]:
            valor = float(np.median(D[np.ix_(etiquetas == a, etiquetas == b)]))
            matriz.loc[a, b] = matriz.loc[b, a] = valor
    matriz.index.name = "genero"
    return matriz, pd.DataFrame(muestreo)


def cargar_distancia_filogenetica(generos: list[str], reconstruir: bool = False) -> pd.DataFrame:
    """Lee ``D_filo`` de ``config.RUTA_DISTANCIA_FILOGENETICA``; la calcula desde el megaárbol si no existe, si falta
    algún género o si se pide ``reconstruir``."""
    ruta = config.RUTA_DISTANCIA_FILOGENETICA
    if ruta.exists() and not reconstruir:
        matriz = pd.read_csv(ruta, index_col=0, encoding="utf-8-sig")
        if set(generos) <= set(matriz.index):
            return matriz.loc[generos, generos]
    if not config.RUTA_MEGAARBOL.exists():
        raise FileNotFoundError(f"No se encontró el megaárbol '{config.RUTA_MEGAARBOL}'. Descárgalo de "
                                "https://github.com/FePhyFoFum/big_seed_plant_trees/releases (v0.1, ALLMB.tre).")
    print(f"  Calculando D_filo desde {config.RUTA_MEGAARBOL.name} (~1 min)...", flush=True)
    matriz, muestreo = distancia_filogenetica_generos(config.RUTA_MEGAARBOL, sorted(generos))
    ruta.parent.mkdir(parents=True, exist_ok=True)
    matriz.round(4).to_csv(ruta, encoding="utf-8-sig")
    muestreo.to_csv(ruta.with_name(ruta.stem + "_muestreo.csv"), index=False, encoding="utf-8-sig")
    return matriz.loc[generos, generos]


# --------------------------------------------------------------------------------------
# 2. Distancia espectral y diferencia de fecha entre géneros
# --------------------------------------------------------------------------------------

def distancia_espectral_generos(X: np.ndarray, genero: np.ndarray, generos: list[str]) -> pd.DataFrame:
    """Distancia euclidiana entre los centroides de cada género en el espacio ``X`` (PCA del enfoque)."""
    centroides = np.vstack([X[genero == g].mean(axis=0) for g in generos])
    return pd.DataFrame(squareform(pdist(centroides)), index=generos, columns=generos)


def diferencia_fecha_generos(fecha: pd.Series, genero: pd.Series, generos: list[str]) -> pd.DataFrame:
    """|diferencia| (días) entre las fechas de vuelo medias de cada género."""
    dias = pd.to_datetime(fecha, errors="coerce")
    media = (dias - dias.min()).dt.days.groupby(genero).mean().reindex(generos).to_numpy()
    return pd.DataFrame(np.abs(media[:, None] - media[None, :]), index=generos, columns=generos)


# --------------------------------------------------------------------------------------
# 3. Mantel (Spearman) simple y parcial
# --------------------------------------------------------------------------------------

def _triangulo(M: np.ndarray) -> np.ndarray:
    return M[np.triu_indices_from(M, k=1)]


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def _rangos(M: np.ndarray) -> np.ndarray:
    """Matriz cuyo triángulo superior son los rangos de las distancias (Mantel de Spearman). Al permutar filas y
    columnas, los rangos se mueven con sus pares, así que basta calcularlos una vez."""
    R = np.zeros_like(M, dtype=float)
    R[np.triu_indices_from(M, k=1)] = rankdata(_triangulo(M))
    return R + R.T


def mantel(X: np.ndarray, Y: np.ndarray, Z: np.ndarray | None = None,
           n_permutaciones: int = config.N_PERMUTACIONES_MANTEL, semilla: int = config.SEMILLA) -> dict[str, float]:
    """Mantel de Spearman entre dos matrices de distancia (unilateral: H1 r > 0). Con ``Z``, Mantel parcial
    (correlación parcial de rangos r_XY·Z; se permuta ``X``, Legendre & Legendre 2012, sec. 10.5.2)."""
    RX, RY = _rangos(X), _rangos(Y)
    y = _triangulo(RY)
    z = _triangulo(_rangos(Z)) if Z is not None else None
    r_yz = _pearson(y, z) if z is not None else 0.0

    def estadistico(x: np.ndarray) -> float:
        r_xy = _pearson(x, y)
        if z is None:
            return r_xy
        r_xz = _pearson(x, z)
        return (r_xy - r_xz * r_yz) / np.sqrt((1 - r_xz ** 2) * (1 - r_yz ** 2))

    observado = estadistico(_triangulo(RX))
    generador = np.random.default_rng(semilla)
    nulos = np.empty(n_permutaciones)
    for i in range(n_permutaciones):
        p = generador.permutation(len(X))
        nulos[i] = estadistico(_triangulo(RX[np.ix_(p, p)]))
    return {"r_mantel": observado, "p_mantel": float((np.sum(nulos >= observado) + 1) / (n_permutaciones + 1)),
            "nulo_p95": float(np.quantile(nulos, 0.95))}


# --------------------------------------------------------------------------------------
# 4. Contraste por tribu y comparación focal
# --------------------------------------------------------------------------------------

def contraste_por_grupo(D: pd.DataFrame, grupo: pd.Series, n_permutaciones: int = config.N_PERMUTACIONES_MANTEL,
                        semilla: int = config.SEMILLA) -> pd.DataFrame:
    """Para cada grupo (tribu) con >= 2 géneros: distancia media dentro del grupo frente a la distancia media entre
    sus géneros y los de fuera. p unilateral (H1: dentro < fuera) permutando las etiquetas de grupo entre géneros."""
    M = D.to_numpy()
    etiquetas = grupo.reindex(D.index).to_numpy()
    generador = np.random.default_rng(semilla)
    permutaciones = [generador.permutation(etiquetas) for _ in range(n_permutaciones)]

    def diferencia(etiq: np.ndarray, g: str) -> tuple[float, float]:
        dentro = etiq == g
        bloque = M[np.ix_(dentro, dentro)]
        return float(bloque[np.triu_indices_from(bloque, k=1)].mean()), float(M[np.ix_(dentro, ~dentro)].mean())

    filas = []
    for g, n in pd.Series(etiquetas).value_counts().items():
        if n < 2 or n == len(etiquetas):
            continue
        dentro, fuera = diferencia(etiquetas, g)
        nulos = np.array([np.subtract(*diferencia(p, g)) for p in permutaciones])   # dentro - fuera
        filas.append({"grupo": g, "n_generos": int(n), "d_media_dentro": dentro, "d_media_hacia_fuera": fuera,
                      "razon_dentro_fuera": dentro / fuera,
                      "p_permutacion": float((np.sum(nulos <= dentro - fuera) + 1) / (n_permutaciones + 1))})
    return pd.DataFrame(filas)


def comparacion_focal(D_esp: pd.DataFrame, D_filo: pd.DataFrame, focales: tuple[str, ...],
                      contraste: tuple[str, ...]) -> pd.DataFrame:
    """Para cada género focal: distancia espectral y filogenética a los otros focales y a los de contraste, y el
    rango de esa distancia espectral entre todos los géneros (1 = el género espectralmente más cercano)."""
    filas = []
    for f in (g for g in focales if g in D_esp.index):
        rango = D_esp.loc[f].drop(f).rank(method="min")
        for otro in (g for g in (*focales, *contraste) if g != f and g in D_esp.index):
            filas.append({"genero": f, "comparado_con": otro,
                          "tipo": "focal" if otro in focales else "contraste",
                          "d_espectral": D_esp.loc[f, otro], "d_filogenetica_Ma": D_filo.loc[f, otro],
                          "rango_espectral": int(rango[otro]), "n_generos_comparados": len(rango)})
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------------------
# 5. Distancia filogenética de los errores de asignación
# --------------------------------------------------------------------------------------

def _leer_predicciones(carpeta: Path) -> list[tuple[str, str, pd.Series, pd.Series]]:
    """``[(método, enfoque, real, predicho)]`` a partir de las salidas de los pipelines 40 y 41."""
    salida = []
    for nombre, columnas in (("40_predicciones_por_accesion.csv", {"no_supervisado": "genero_asignado_{}"}),
                             ("41_predicciones_por_accesion.csv", {"plsda": "plsda_{}", "rf": "rf_{}"})):
        ruta = carpeta / nombre
        if not ruta.exists():
            print(f"  Aviso: falta {nombre}; se omite (corre antes el pipeline {nombre[:2]}).", flush=True)
            continue
        tabla = pd.read_csv(ruta, encoding="utf-8-sig")
        for metodo, patron in columnas.items():
            for enfoque in config.ENFOQUES:
                salida.append((metodo, enfoque.clave, tabla["genero_real"], tabla[patron.format(enfoque.clave)]))
    return salida


def errores_filogeneticos(real: np.ndarray, predicho: np.ndarray, D_filo: pd.DataFrame,
                          n_permutaciones: int = config.N_PERMUTACIONES_MANTEL,
                          semilla: int = config.SEMILLA) -> dict[str, float]:
    """``D_filo`` media de los errores (real != predicho) frente a un nulo que baraja los géneros predichos entre los
    errores (mismo número de errores y misma frecuencia de cada género predicho, pero sin relación con el real). Las
    parejas barajadas que resultan aciertos se descartan del nulo. p unilateral (H1: errores más cercanos)."""
    idx = pd.Index(D_filo.index)
    validos = np.isin(real, idx) & np.isin(predicho, idx)
    real, predicho = np.asarray(real)[validos], np.asarray(predicho)[validos]
    errores = real != predicho
    r, p = idx.get_indexer(real[errores]), idx.get_indexer(predicho[errores])
    M = D_filo.to_numpy()
    tribu = CLASIFICACION["tribu"].reindex(idx).to_numpy()
    subfamilia = CLASIFICACION["subfamilia"].reindex(idx).to_numpy()
    if len(r) == 0:
        return {"n_evaluadas": int(validos.sum()), "n_errores": 0}

    generador = np.random.default_rng(semilla)
    nulo_media, nulo_tribu = np.empty(n_permutaciones), np.empty(n_permutaciones)
    for i in range(n_permutaciones):
        q = generador.permutation(p)
        sigue_error = q != r
        nulo_media[i] = M[r[sigue_error], q[sigue_error]].mean()
        nulo_tribu[i] = np.mean(tribu[r[sigue_error]] == tribu[q[sigue_error]])
    d = M[r, p]
    return {
        "n_evaluadas": int(len(real)), "n_errores": int(len(r)),
        "d_filo_media_errores_Ma": float(d.mean()), "d_filo_mediana_errores_Ma": float(np.median(d)),
        "d_filo_media_nula_Ma": float(nulo_media.mean()), "nulo_p05_Ma": float(np.quantile(nulo_media, 0.05)), "nulo_p95_Ma": float(np.quantile(nulo_media, 0.95)),
        "p_errores_mas_cercanos": float((np.sum(nulo_media <= d.mean()) + 1) / (n_permutaciones + 1)),
        "prop_errores_misma_tribu": float(np.mean(tribu[r] == tribu[p])),
        "prop_misma_tribu_nula": float(nulo_tribu.mean()),
        "prop_errores_misma_subfamilia": float(np.mean(subfamilia[r] == subfamilia[p])),
    }


def errores_por_tribu(real: np.ndarray, predicho: np.ndarray, generos: pd.Index,
                      min_errores: int = config.MIN_ERRORES_TRIBU,
                      n_permutaciones: int = config.N_PERMUTACIONES_MANTEL,
                      semilla: int = config.SEMILLA) -> pd.DataFrame:
    """Desglose de ``prop_errores_misma_tribu`` por tribu del género real: de los errores de los géneros de cada
    tribu, qué proporción se queda dentro de la tribu, frente al mismo nulo de ``errores_filogeneticos`` (barajar los
    géneros predichos entre todos los errores). Solo tribus con >= 2 géneros en ``generos`` (en una tribu de un
    género es imposible equivocarse dentro de ella) y con >= ``min_errores`` errores. p unilateral sin corregir;
    la corrección FDR se aplica sobre la tabla completa en ``ejecutar``."""
    tribu = CLASIFICACION["tribu"]
    tribus_validas = set(tribu.reindex(generos).value_counts().loc[lambda s: s >= 2].index)
    validos = np.isin(real, generos) & np.isin(predicho, generos)
    real, predicho = np.asarray(real)[validos], np.asarray(predicho)[validos]
    errores = real != predicho
    real, predicho = real[errores], predicho[errores]
    t_real, t_pred = tribu.reindex(real).to_numpy(), tribu.reindex(predicho).to_numpy()
    evaluadas = [t for t in pd.unique(t_real) if t in tribus_validas and np.sum(t_real == t) >= min_errores]
    if not evaluadas:
        return pd.DataFrame()

    generador = np.random.default_rng(semilla)
    nulos = {t: np.full(n_permutaciones, np.nan) for t in evaluadas}
    for i in range(n_permutaciones):
        orden = generador.permutation(len(predicho))
        sigue_error = predicho[orden] != real
        t_barajada = t_pred[orden]
        for t in evaluadas:
            filtro = (t_real == t) & sigue_error
            if filtro.any():
                nulos[t][i] = np.mean(t_barajada[filtro] == t)
    filas = []
    for t in evaluadas:
        de_la_tribu = t_real == t
        observado = float(np.mean(t_pred[de_la_tribu] == t))
        nulo = nulos[t][~np.isnan(nulos[t])]
        filas.append({"tribu": t, "n_generos_tribu": int(np.sum(tribu.reindex(generos) == t)),
                      "n_errores": int(de_la_tribu.sum()), "n_errores_dentro_tribu": int(np.sum(t_pred[de_la_tribu] == t)),
                      "prop_dentro_tribu": observado, "prop_dentro_tribu_nula": float(nulo.mean()),
                      "p_permutacion": float((np.sum(nulo >= observado) + 1) / (len(nulo) + 1))})
    return pd.DataFrame(filas)


def orden_filogenetico(D_filo: pd.DataFrame) -> list[str]:
    """Géneros en orden filogenético para las matrices de confusión.

    Primero, orden de las hojas del árbol: UPGMA sobre ``D_filo`` (con distancias ultramétricas recupera la topología)
    con orden óptimo de hojas. Luego se agrupa de forma anidada por subfamilia -> clado -> tribu, cada grupo en la
    posición de su primer género en el árbol. Así cada tribu queda en un solo bloque (Phaseoleae s.l. es parafilética
    respecto a Desmodieae y quedaría partida) y los géneros de una politomía profunda (p. ej. la base de
    Papilionoideae) no quedan contiguos por azar del orden de hojas."""
    condensada = squareform(D_filo.to_numpy(), checks=False)
    arbol = optimal_leaf_ordering(linkage(condensada, method="average"), condensada)
    hojas = list(D_filo.index[leaves_list(arbol)])
    posicion = pd.Series(range(len(hojas)), index=hojas)
    tabla = CLASIFICACION.reindex(hojas).assign(posicion=posicion)
    for nivel in ("subfamilia", "clado", "tribu"):
        tabla[f"orden_{nivel}"] = tabla.groupby(nivel)["posicion"].transform("min")
    return list(tabla.sort_values(["orden_subfamilia", "orden_clado", "orden_tribu", "posicion"]).index)


def matriz_confusion_porcentaje(real: np.ndarray, predicho: np.ndarray, orden: list[str]) -> pd.DataFrame:
    """Matriz de confusión con filas = género real (referencia) y columnas = género predicho, en % de las accesiones de
    cada fila (cada fila suma 100). Filas y columnas en ``orden``."""
    tabla = pd.crosstab(pd.Series(real, name="genero_real"), pd.Series(predicho, name="genero_predicho"))
    tabla = tabla.reindex(index=orden, columns=orden, fill_value=0)
    return tabla.div(tabla.sum(axis=1).replace(0, np.nan), axis=0) * 100


def detalle_confusiones(real: pd.Series, predicho: pd.Series, D_filo: pd.DataFrame) -> pd.DataFrame:
    """Cada confusión real -> predicho con su frecuencia, ``D_filo`` y si comparten tribu/subfamilia."""
    tabla = metricas.confusiones(real.astype(str).to_numpy(), predicho.astype(str).to_numpy())
    tabla = tabla[(tabla["genero_real"] != tabla["genero_predicho"])
                  & tabla["genero_real"].isin(D_filo.index) & tabla["genero_predicho"].isin(D_filo.index)].copy()
    tabla["d_filogenetica_Ma"] = [D_filo.loc[a, b] for a, b in zip(tabla["genero_real"], tabla["genero_predicho"])]
    for nivel in ("tribu", "subfamilia"):
        tabla[f"misma_{nivel}"] = (tabla["genero_real"].map(CLASIFICACION[nivel])
                                   == tabla["genero_predicho"].map(CLASIFICACION[nivel]))
    return tabla


# --------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------

def _pares_largo(D_filo: pd.DataFrame, D_esp: pd.DataFrame, D_fecha: pd.DataFrame, enfoque: str,
                 conjunto: str, n_acc: pd.Series) -> pd.DataFrame:
    generos = list(D_esp.index)
    i, j = np.triu_indices(len(generos), k=1)
    a, b = np.asarray(generos)[i], np.asarray(generos)[j]
    tabla = pd.DataFrame({"enfoque": enfoque, "conjunto": conjunto, "genero_a": a, "genero_b": b,
                          "n_acc_a": n_acc.reindex(a).to_numpy(), "n_acc_b": n_acc.reindex(b).to_numpy(),
                          "d_filogenetica_Ma": D_filo.to_numpy()[i, j], "d_espectral": D_esp.to_numpy()[i, j],
                          "d_fecha_dias": D_fecha.to_numpy()[i, j]})
    for nivel in ("tribu", "subfamilia"):
        tabla[f"misma_{nivel}"] = (tabla["genero_a"].map(CLASIFICACION[nivel])
                                   == tabla["genero_b"].map(CLASIFICACION[nivel]))
    return tabla


def ejecutar(salida: str | Path | None = None, verbose: bool = False, reconstruir: bool = False) -> dict[str, pd.DataFrame]:
    carpeta = datos.asegurar_carpeta_salida(salida)
    print("Cargando datos y construyendo los tres enfoques...", flush=True)
    enfoques = datos.cargar_datos_enfoques(verbose=verbose)
    fecha = datos.cargar_fecha_vuelo()
    todos = sorted({g for d in enfoques.values() for g in d.genero if isinstance(g, str)})
    sin_clasificar = sorted(set(todos) - set(CLASIFICACION.index))
    if sin_clasificar:
        raise ValueError(f"Géneros sin clasificación en filogenia.CLASIFICACION: {sin_clasificar}")

    print("\n[1/4] Distancia filogenética entre géneros...", flush=True)
    D_filo_todos = cargar_distancia_filogenetica(todos, reconstruir=reconstruir)
    D_filo_todos.join(CLASIFICACION).to_csv(carpeta / f"{PREFIJO}distancia_filogenetica_generos.csv",
                                            encoding="utf-8-sig")

    print("\n[2/4] Mantel D_filo vs. D_espectral por enfoque...", flush=True)
    filas_mantel, pares, contrastes, focales = [], [], [], []
    for enfoque in config.ENFOQUES:
        d = enfoques[enfoque.clave]
        genero = pd.Series(d.genero, index=d.accesiones)
        validos = genero.notna().to_numpy()
        n_acc = genero[validos].value_counts()
        conjuntos = {f"min{config.MIN_ACCESIONES_DISTANCIA}":
                     sorted(n_acc[n_acc >= config.MIN_ACCESIONES_DISTANCIA].index), "todos": sorted(n_acc.index)}
        for nombre, generos in conjuntos.items():
            D_esp = distancia_espectral_generos(d.X_pca[validos], d.genero[validos], generos)
            D_filo = D_filo_todos.loc[generos, generos]
            D_fecha = diferencia_fecha_generos(fecha.reindex(genero.index[validos]), genero[validos], generos)
            simple = mantel(D_filo.to_numpy(), D_esp.to_numpy())
            parcial = mantel(D_filo.to_numpy(), D_esp.to_numpy(), Z=D_fecha.to_numpy())
            fecha_filo = mantel(D_filo.to_numpy(), D_fecha.to_numpy())
            filas_mantel.append({
                "enfoque": enfoque.clave, "conjunto": nombre, "n_generos": len(generos),
                "n_pares": len(generos) * (len(generos) - 1) // 2,
                **simple,
                "r_mantel_parcial_fecha": parcial["r_mantel"], "p_mantel_parcial_fecha": parcial["p_mantel"],
                "r_mantel_filo_vs_fecha": fecha_filo["r_mantel"], "p_mantel_filo_vs_fecha": fecha_filo["p_mantel"],
            })
            pares.append(_pares_largo(D_filo, D_esp, D_fecha, enfoque.clave, nombre, n_acc))
            for nivel in ("tribu", "subfamilia"):
                c = contraste_por_grupo(D_esp, CLASIFICACION[nivel])
                contrastes.append(c.assign(enfoque=enfoque.clave, conjunto=nombre, nivel=nivel))
            if nombre == "todos":
                focales.append(comparacion_focal(D_esp, D_filo, config.GENEROS_FOCALES, config.GENEROS_CONTRASTE)
                               .assign(enfoque=enfoque.clave))
    tabla_mantel = pd.DataFrame(filas_mantel)
    tabla_pares = pd.concat(pares, ignore_index=True)
    tabla_contraste = pd.concat(contrastes, ignore_index=True)
    columnas = ["enfoque", "conjunto", "nivel"]
    tabla_contraste = tabla_contraste[columnas + [c for c in tabla_contraste.columns if c not in columnas]]
    tabla_focal = pd.concat(focales, ignore_index=True)
    tabla_focal = tabla_focal[["enfoque"] + [c for c in tabla_focal.columns if c != "enfoque"]]
    for tabla, nombre in ((tabla_mantel, "mantel"), (tabla_pares, "pares_generos"),
                          (tabla_contraste, "contraste_tribu"), (tabla_focal, "comparacion_focal")):
        tabla.to_csv(carpeta / f"{PREFIJO}{nombre}.csv", index=False, encoding="utf-8-sig")
    print(tabla_mantel.round(3).to_string(index=False))

    print("\n[3/4] Contraste por tribu (géneros con todas sus accesiones)...", flush=True)
    vista = tabla_contraste[(tabla_contraste["conjunto"] == "todos") & (tabla_contraste["nivel"] == "tribu")]
    print(vista[["enfoque", "grupo", "n_generos", "razon_dentro_fuera", "p_permutacion"]].round(3).to_string(index=False))
    print("\n  Focal (rango 1 = género espectralmente más cercano):")
    print(tabla_focal[["enfoque", "genero", "comparado_con", "d_espectral", "d_filogenetica_Ma", "rango_espectral",
                       "n_generos_comparados"]].round(2).to_string(index=False))

    print("\n[4/4] Distancia filogenética de los errores de asignación (pipelines 40 y 41)...", flush=True)
    filas_err, detalle, por_tribu = [], [], []
    for metodo, enfoque, real, predicho in _leer_predicciones(carpeta):
        presentes = predicho.notna() & (predicho != metricas.SIN_ASIGNAR)
        r, p = real[presentes], predicho[presentes]
        filas_err.append({"metodo": metodo, "enfoque": enfoque,
                          **errores_filogeneticos(r.to_numpy(), p.to_numpy(), D_filo_todos)})
        detalle.append(detalle_confusiones(r, p, D_filo_todos).assign(metodo=metodo, enfoque=enfoque))
        por_tribu.append(errores_por_tribu(r.to_numpy(), p.to_numpy(), D_filo_todos.index)
                         .assign(metodo=metodo, enfoque=enfoque))
    tabla_err = pd.DataFrame(filas_err)
    tabla_detalle = pd.concat(detalle, ignore_index=True) if detalle else pd.DataFrame()
    tabla_tribu = pd.concat(por_tribu, ignore_index=True) if por_tribu else pd.DataFrame()
    if not tabla_tribu.empty:
        # una sola familia de pruebas: todas las combinaciones método x enfoque x tribu
        tabla_tribu["p_fdr"] = multipletests(tabla_tribu["p_permutacion"], method="fdr_bh")[1]
        tabla_tribu["significativo"] = tabla_tribu["p_fdr"] < config.ALFA
        tabla_tribu = tabla_tribu[["metodo", "enfoque"] + [c for c in tabla_tribu.columns
                                                           if c not in ("metodo", "enfoque")]]
    tabla_err.to_csv(carpeta / f"{PREFIJO}errores_distancia_filogenetica.csv", index=False, encoding="utf-8-sig")
    tabla_detalle.to_csv(carpeta / f"{PREFIJO}confusiones_con_distancia.csv", index=False, encoding="utf-8-sig")
    tabla_tribu.to_csv(carpeta / f"{PREFIJO}errores_por_tribu.csv", index=False, encoding="utf-8-sig")
    if not tabla_err.empty:
        print(tabla_err[["metodo", "enfoque", "n_errores", "d_filo_media_errores_Ma", "d_filo_media_nula_Ma",
                         "p_errores_mas_cercanos", "prop_errores_misma_tribu", "prop_misma_tribu_nula"]]
              .round(3).to_string(index=False))
    if not tabla_tribu.empty:
        print(f"\n  Por tribu del género real (tribus con >= 2 géneros y >= {config.MIN_ERRORES_TRIBU} errores; "
              f"FDR sobre {len(tabla_tribu)} pruebas):")
        print(tabla_tribu[["metodo", "enfoque", "tribu", "n_errores", "prop_dentro_tribu", "prop_dentro_tribu_nula",
                           "p_permutacion", "p_fdr"]].round(3).to_string(index=False))

    print("\n  Matrices de confusión (%) de la clasificación supervisada, géneros en orden filogenético...", flush=True)
    orden = orden_filogenetico(D_filo_todos)
    n_por_genero = pd.Series(dtype=int)
    matrices_largo = []
    for metodo in ("plsda", "rf"):
        paneles = {}
        for m, enfoque, real, predicho in _leer_predicciones(carpeta):
            if m != metodo:
                continue
            presentes = predicho.notna()
            r, p = real[presentes].to_numpy(), predicho[presentes].to_numpy()
            matriz = matriz_confusion_porcentaje(r, p, orden)
            paneles[enfoque] = (matriz, float(np.mean(r == p)))
            n_por_genero = pd.Series(r).value_counts()
            largo = matriz.stack().rename("porcentaje").reset_index()
            matrices_largo.append(largo[largo["porcentaje"] > 0].assign(metodo=metodo, enfoque=enfoque))
        if paneles:
            graficos.figura_matrices_confusion(paneles, CLASIFICACION["tribu"], n_por_genero, metodo,
                                               carpeta / f"{PREFIJO}matriz_confusion_{metodo}")
            if metodo == "plsda" and "nirs" in paneles:           # Figura 5 del artículo: solo NIRS con PLS-DA
                graficos.figura_matrices_confusion({"nirs": paneles["nirs"]}, CLASIFICACION["tribu"], n_por_genero,
                                                   metodo, carpeta / f"{PREFIJO}matriz_confusion_plsda_nirs")
    if matrices_largo:
        tabla_matrices = pd.concat(matrices_largo, ignore_index=True)
        tabla_matrices["orden_real"] = tabla_matrices["genero_real"].map({g: i for i, g in enumerate(orden)})
        tabla_matrices["orden_predicho"] = tabla_matrices["genero_predicho"].map({g: i for i, g in enumerate(orden)})
        tabla_matrices[["metodo", "enfoque", "genero_real", "genero_predicho", "porcentaje", "orden_real",
                        "orden_predicho"]].to_csv(carpeta / f"{PREFIJO}matriz_confusion_porcentaje.csv",
                                                  index=False, encoding="utf-8-sig")

    graficos.figura_filogenia_vs_espectro(tabla_pares, tabla_mantel, tabla_err,
                                          f"min{config.MIN_ACCESIONES_DISTANCIA}",
                                          carpeta / f"{PREFIJO}filogenia_vs_espectro")
    print(f"\nListo. Resultados en: {carpeta}", flush=True)
    return {"mantel": tabla_mantel, "pares": tabla_pares, "contraste": tabla_contraste, "focal": tabla_focal,
            "errores": tabla_err, "errores_por_tribu": tabla_tribu, "confusiones": tabla_detalle}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--salida", default=None, help="Carpeta de salida (por defecto config.CARPETA_SALIDA).")
    parser.add_argument("--verbose", action="store_true", help="Muestra el resumen de la carga de datos.")
    parser.add_argument("--reconstruir", action="store_true",
                        help="Recalcula D_filo desde el megaárbol aunque ya exista la matriz guardada.")
    argumentos = parser.parse_args(argv)
    ejecutar(argumentos.salida, argumentos.verbose, argumentos.reconstruir)


if __name__ == "__main__":
    main()
