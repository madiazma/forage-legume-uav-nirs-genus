"""Configuración central del análisis de correspondencia clúster/clasificación vs. género.

Todo lo que puede cambiar entre máquinas o entre corridas (rutas, semillas, rangos, umbrales)
vive aquí, para que los demás módulos no tengan valores "mágicos" hardcodeados.

All paths are relative to the repository root (the folder that contains ``analisis_genero/``), so the code
runs on any machine without editing. The root can be overridden with the environment variable ``TESIS_DRON_RAIZ``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------------------
# Rutas
# --------------------------------------------------------------------------------------
RAIZ_PROYECTO = Path(os.environ.get("TESIS_DRON_RAIZ", Path(__file__).resolve().parents[1]))
# Carpeta con las tres tablas de entrada (esquema en data/README.md). Por defecto, los datos SINTÉTICOS del
# repositorio; con TESIS_DRON_DATOS se apunta a otra carpeta con el mismo esquema (p. ej. los datos reales de CIAT).
CARPETA_DATOS = Path(os.environ.get("TESIS_DRON_DATOS", RAIZ_PROYECTO / "data" / "synthetic"))
RUTA_PARCELAS = CARPETA_DATOS / "parcelas.csv"
RUTA_UAS = CARPETA_DATOS / "uav_parcela_vuelo.csv"
RUTA_NIRS = CARPETA_DATOS / "nirs_accesion.csv"
FECHAS_VUELO = ("2024-06-07", "2024-06-27", "2024-07-25", "2024-08-29",
                "2024-10-21", "2024-11-06", "2024-11-27", "2024-12-12")   # ocho vuelos UAS (sección 2.3)

# Solo entran las accesiones de géneros con al menos este número de accesiones con NIRS (artículo: 5 -> 231
# accesiones, 15 géneros). 1 = colección completa. Se cambia sin editar el código con TESIS_DRON_MIN_ACCESIONES.
MIN_ACCESIONES_INCLUIR = int(os.environ.get("TESIS_DRON_MIN_ACCESIONES", "5"))

CARPETA_SALIDA = Path(os.environ.get("TESIS_DRON_SALIDA", RAIZ_PROYECTO / "results"))

# --------------------------------------------------------------------------------------
# Reproducibilidad y estadística general
# --------------------------------------------------------------------------------------
SEMILLA = 42
ALFA = 0.05

# --------------------------------------------------------------------------------------
# Agrupamiento no supervisado (artículo, sección 2.6)
# --------------------------------------------------------------------------------------
N_INIT_KMEANS = 25            # el artículo declara 25 inicializaciones por configuración
K_MAX_EXPLORADO = 10          # se calculan silueta y WCSS de k = 2 hasta este valor (rango del artículo)
K_MAX_ANALISIS = 7            # rango con el que se obtuvieron k* = 2, 3 y 2 de la Tabla 3.1.
#                               OJO: el artículo dice k = 2..10; con ese rango el enfoque combinado
#                               elegiría k = 10. Ver README (sección "Discrepancia de rango de k").
VARIANZA_PCA = {"uas": 0.90, "nirs": 0.95, "combinado": 0.90}   # artículo, secciones 2.5.1 y 2.5.2
UMBRAL_SILUETA_GENERO = 3     # la silueta contra género solo usa géneros con >= 3 accesiones

# Nivel género: número de clústeres = género(s) que se quieren poder nombrar
MIN_ACCESIONES_GENERO = 5     # k = nº de géneros con al menos esta cantidad de accesiones
N_PERMUTACIONES = 1000        # prueba de permutación del acierto de la asignación clúster -> género

# --------------------------------------------------------------------------------------
# Robustez del agrupamiento (artículo, sección 2.7)
# --------------------------------------------------------------------------------------
N_BOOTSTRAP = 500             # iteraciones de remuestreo con reemplazo (semilla fija: reproducible)
UMBRAL_OUTLIER_MAHALANOBIS = 0.975   # cuantil de la chi-cuadrado para marcar accesiones atípicas
TOP_N_VARIABLES = 15          # variables que se listan en la comparación Gini vs. entropía

# --------------------------------------------------------------------------------------
# Clasificación supervisada
# --------------------------------------------------------------------------------------
N_FOLDS_EXTERNOS = 5
N_FOLDS_INTERNOS = 5
MAX_COMPONENTES_PLS = 160     # se evalúan todos los n = 1..MAX en validación interna (sin costo extra)
RF_N_ARBOLES = 200            # artículo, sección 2.7 (Random Forest de 200 árboles, clases balanceadas)

# Línea base tradicional (pipeline 56): regresión logística multinomial sobre componentes principales, con el
# número de componentes y la regularización L2 (C) elegidos en un CV interno (misma lógica anidada que PLS-DA)
GRILLA_PC_LOGISTICA = (2, 3, 5, 10, 20, 40, 80, 120, 160)  # se recorta a los componentes disponibles
GRILLA_C_LOGISTICA = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)  # C = 1 / fuerza de la penalización L2
N_BOOTSTRAP_COMPARACION = 2000   # remuestreo de accesiones (estratificado por género) para IC 95 %
# Fuentes de variación (pipeline 57) y sensibilidad (pipeline 58)
GL_SPLINE = 3                    # grados de libertad de cada spline cúbico natural (fenología, momento)
N_PERMUTACIONES_PARTICION = 999  # prueba de las fracciones únicas de la partición de varianza (Freedman-Lane)
N_BOOTSTRAP_GAM = 500            # bootstrap de géneros para el IC de los efectos marginales del GAM
ESCALA_PREVIA_GAM = 2.5          # penalización L2 del GAM ≡ previa N(0, 2.5²) por coeficiente (Gelman et al. 2008)
FECHA_MIN_VUELO_PARCELA = "2024-08-29"   # partición por parcela: vuelos posteriores al establecimiento del lote
# Sensibilidad al preprocesamiento NIRS (pipeline 60)
VENTANA_SAVGOL = 17              # ventana de Savitzky-Golay en nm (bandas a 1 nm; debe ser impar)
ORDEN_SAVGOL = 2                 # grado del polinomio local
N_JOBS = -1                      # núcleos para paralelizar el CV interno de la logística (-1 = todos)

# --------------------------------------------------------------------------------------
# Distancia filogenética vs. distancia espectral (pipeline 55)
# --------------------------------------------------------------------------------------
CARPETA_FILOGENIA = RAIZ_PROYECTO / "data" / "phylogeny"
# Megaárbol fechado de plantas con semilla (Smith & Brown 2018, Am. J. Bot. 105: 302-314), versión ALLMB v0.1:
# https://github.com/FePhyFoFum/big_seed_plant_trees/releases. Solo se lee si hay que (re)calcular D_filo.
RUTA_MEGAARBOL = CARPETA_FILOGENIA / "ALLMB_SmithBrown2018_v0.1.tre"
RUTA_DISTANCIA_FILOGENETICA = CARPETA_FILOGENIA / "distancia_filogenetica_generos_ALLMB.csv"
MAX_ESPECIES_POR_GENERO = 50  # especies del árbol por género para la mediana de distancias patrísticas
MIN_ACCESIONES_DISTANCIA = 3  # análisis principal: géneros con centroide espectral estimado con >= 3 accesiones
N_PERMUTACIONES_MANTEL = 9999
MIN_ERRORES_TRIBU = 5         # desglose de errores por tribu: tribus con al menos esta cantidad de errores
GENEROS_FOCALES = ("Desmodium", "Tadehagi", "Uraria")       # Desmodieae
GENEROS_CONTRASTE = ("Bauhinia", "Crotalaria")              # Cercidoideae y Papilionoideae genistoide


@dataclass(frozen=True)
class Enfoque:
    """Un enfoque de extracción de variables y su estilo gráfico (paleta validada para 3 series)."""

    clave: str
    nombre: str
    nombre_corto: str
    color: str
    marcador: str


ENFOQUES: tuple[Enfoque, ...] = (
    Enfoque("uas", "UAS solo (emparejado)", "UAS solo", "#2a78d6", "o"),
    Enfoque("nirs", "NIRS solo", "NIRS solo", "#eb6834", "s"),
    Enfoque("combinado", "Combinado UAS + NIRS (balanceado, emparejado)", "Combinado", "#1baf7a", "^"),
)
ENFOQUE_POR_CLAVE = {e.clave: e for e in ENFOQUES}

# --------------------------------------------------------------------------------------
# Figuras: idioma, tipografía y títulos
# --------------------------------------------------------------------------------------
# "en" = inglés (artículo y repositorio); "es" = español (tesis). Se puede cambiar sin editar el código con la
# variable de entorno TESIS_DRON_IDIOMA_FIGURAS.
IDIOMA_FIGURAS = os.environ.get("TESIS_DRON_IDIOMA_FIGURAS", "en")
FUENTE_FIGURAS = "Times New Roman"          # misma tipografía que el manuscrito, en todas las figuras
# El título general (suptitle) repite el pie de figura del artículo: por defecto no se dibuja.
TITULO_GENERAL_FIGURAS = False
NOMBRE_ENFOQUE_EN = {"uas": "UAV", "nirs": "NIRS", "combinado": "Combined"}


def nombre_enfoque(clave: str) -> str:
    """Nombre corto del enfoque en el idioma de las figuras."""
    if IDIOMA_FIGURAS == "en":
        return NOMBRE_ENFOQUE_EN[clave]
    return ENFOQUE_POR_CLAVE[clave].nombre_corto
