"""Estilo común y figuras del análisis (mapas del Lote O3, selección de k, acierto por género, comparación).

Criterios de diseño
-------------------
* Las tres series de enfoque usan la paleta validada de ``config.ENFOQUES`` (azul, naranja, aqua) y además
  una forma de marcador distinta, para que se lean también en escala de grises o con daltonismo.
* Con muchos géneros el color solo no alcanza: cada género recibe color + forma (alternando la forma entre
  géneros consecutivos) y el mismo estilo se usa en TODAS las figuras.
* Ninguna figura oculta errores: donde el modelo se equivoca se marca con un anillo negro.
* Cada figura se guarda en PNG (300 dpi) y PDF (vectorial).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from . import config, metricas  # noqa: E402

TINTA, TINTA_2, COLOR_EJE, COLOR_GRILLA = "#0b0b0b", "#52514e", "#b8b7b0", "#e4e3dd"
# Tipografía única en todas las figuras (la del manuscrito). mathtext "stix" es la versión tipo Times de los
# símbolos (R², ω², Δ); pdf.fonttype 42 incrusta la fuente como TrueType para que el PDF sea editable.
_RC = {"font.family": "serif", "font.serif": [config.FUENTE_FIGURAS, "Times", "DejaVu Serif"],
       "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
       "font.size": 9, "axes.linewidth": 0.6, "axes.unicode_minus": True}
_FORMAS = ("o", "s", "^", "D")


def _t(espanol: str, ingles: str) -> str:
    """Devuelve el texto en el idioma de las figuras (``config.IDIOMA_FIGURAS``)."""
    return ingles if config.IDIOMA_FIGURAS == "en" else espanol


def segun_idioma(espanol: dict, ingles: dict) -> dict:
    """Elige entre dos diccionarios de etiquetas según ``config.IDIOMA_FIGURAS``."""
    return ingles if config.IDIOMA_FIGURAS == "en" else espanol


def _titulo_general(fig: plt.Figure, texto: str, **kwargs) -> None:
    """Título general de la figura; solo si ``config.TITULO_GENERAL_FIGURAS`` (en el artículo lo lleva el pie)."""
    if config.TITULO_GENERAL_FIGURAS:
        fig.suptitle(texto, **kwargs)


_nombre = config.nombre_enfoque


# --------------------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------------------

def estilo_por_genero(generos: Sequence[str]) -> dict[str, tuple[tuple, str]]:
    """``{género: (color, forma)}`` estable (orden alfabético) para usar en todas las figuras."""
    paleta = list(plt.cm.tab20.colors) + list(plt.cm.tab20b.colors)
    return {g: (paleta[i % len(paleta)], _FORMAS[i % len(_FORMAS)]) for i, g in enumerate(sorted(generos))}


def guardar_figura(fig: plt.Figure, ruta_base: Path) -> None:
    """Guarda ``ruta_base``.png (300 dpi) y ``ruta_base``.pdf (vectorial) y cierra la figura."""
    fig.savefig(f"{ruta_base}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{ruta_base}.pdf", bbox_inches="tight")
    plt.close(fig)


def formato_p(p: float) -> str:
    """'p < 0.001' en vez de 'p = 0.000'."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _estilizar_ejes(ax: plt.Axes) -> None:
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(COLOR_EJE)
    ax.tick_params(colors=TINTA_2, labelsize=7.5, length=2.5, width=0.6, color=COLOR_EJE)


def _dibujar_generos(ax: plt.Axes, df: pd.DataFrame, columna: str, estilo: dict) -> None:
    """Un punto por accesión (celda, surco) coloreado según el género de ``columna``."""
    for g, (color, forma) in estilo.items():
        sub = df[df[columna] == g]
        if not sub.empty:
            ax.scatter(sub["celda"], sub["surco"], s=30, color=color, marker=forma,
                       edgecolors="white", linewidths=0.4, zorder=2)
    sin_asignar = df[df[columna] == metricas.SIN_ASIGNAR]
    if not sin_asignar.empty:
        ax.scatter(sin_asignar["celda"], sin_asignar["surco"], s=22, color="#8a8a85", marker="x",
                   linewidths=0.9, zorder=2)


# --------------------------------------------------------------------------------------
# Mapas del Lote O3: género real vs. género predicho/asignado por enfoque
# --------------------------------------------------------------------------------------

def _pintar_prediccion(ax: plt.Axes, base: pd.DataFrame, predicho: pd.Series, estilo: dict) -> tuple[int, int]:
    """Dibuja el género predicho (color y forma) y un anillo negro en cada error. Devuelve (aciertos, errores)."""
    df = base.join(predicho.rename("predicho"), how="inner")
    _dibujar_generos(ax, df, "predicho", estilo)
    errores = df[df["predicho"] != df["genero"]]
    ax.scatter(errores["celda"], errores["surco"], s=80, facecolors="none", edgecolors="black",
               linewidths=0.9, zorder=3)
    return len(df) - len(errores), len(errores)


def _ajustar_ejes_lote(ejes: Sequence[plt.Axes]) -> None:
    """Misma rejilla del Lote O3 en todos los paneles (ejes compartidos, surco 1 arriba). El primer eje debe ser
    aquel con el que comparten x e y los demás."""
    for ax in ejes:
        ax.set_aspect("equal", adjustable="box")
        ax.set_yticks(range(1, 13))
        ax.set_xticks(range(1, 40, 2))
        _estilizar_ejes(ax)
    ejes[0].invert_yaxis()


def _manejador_error() -> Line2D:
    return Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="black",
                  markeredgewidth=0.9, markersize=8, label="Clasificación incorrecta (anillo negro)")


def _leyenda_generos(fig: plt.Figure, estilo: dict, x_centro: float, columnas: int) -> None:
    """Una sola leyenda de géneros para toda la figura (mismo color y forma en todos los paneles)."""
    elementos = [Line2D([0], [0], marker=forma, color="w", markerfacecolor=color, markersize=6, label=g)
                 for g, (color, forma) in estilo.items()]
    fig.legend(handles=elementos, loc="lower center", bbox_to_anchor=(x_centro, 0.004), ncol=columnas, fontsize=7,
               title="Género (mismo color y forma en todos los paneles)", title_fontsize=8, frameon=False,
               columnspacing=0.9, handletextpad=0.15, labelspacing=0.3, labelcolor=TINTA)


def figura_mapas_genero(coordenadas: pd.DataFrame, paneles: Sequence[tuple[str, pd.Series]], estilo: dict,
                        titulo: str, ruta_base: Path, etiqueta_acierto: str = "Acierto") -> None:
    """Panel superior con el género real y un panel por enfoque con el género predicho (color y forma);
    un anillo negro marca cada accesión mal clasificada. ``paneles`` = [(título, Serie predicho por accesión)]."""
    n_paneles = len(paneles) + 1
    alto = 2.25 * n_paneles + 2.1
    with plt.rc_context(_RC):
        fig = plt.figure(figsize=(9.0, alto))
        gs = fig.add_gridspec(n_paneles, 1, hspace=0.42, left=0.07, right=0.69,
                              top=1 - 0.6 / alto, bottom=1.75 / alto)
        ax_real = fig.add_subplot(gs[0])
        ejes = [ax_real] + [fig.add_subplot(gs[i], sharex=ax_real, sharey=ax_real) for i in range(1, n_paneles)]

        base = coordenadas.dropna(subset=["genero"])
        _dibujar_generos(ax_real, base, "genero", estilo)
        ax_real.set_title("A. Género real (taxonomía)", loc="left", fontsize=9.5, color=TINTA)

        for ax, letra, (titulo_panel, predicho) in zip(ejes[1:], "BCDEFGH", paneles):
            aciertos, errores = _pintar_prediccion(ax, base, predicho, estilo)
            ax.set_title(f"{letra}. {titulo_panel}", loc="left", fontsize=9.5, color=TINTA)
            manejadores = [
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#8a8a85", markersize=6,
                       label=f"{etiqueta_acierto} (n={aciertos})"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="black",
                       markeredgewidth=0.9, markersize=8, label=f"Error (n={errores}, anillo negro)"),
            ]
            ax.legend(handles=manejadores, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
                      fontsize=8, handletextpad=0.3, labelcolor=TINTA)

        _ajustar_ejes_lote(ejes)
        for ax in ejes:
            ax.set_ylabel("Surco", color=TINTA_2)
        for ax in ejes[:-1]:
            ax.tick_params(labelbottom=False)
        ejes[-1].set_xlabel("Celda", color=TINTA_2)
        _leyenda_generos(fig, estilo, x_centro=0.45, columnas=7)
        fig.suptitle(titulo, fontsize=12.5, fontweight="bold", color=TINTA, x=0.07, ha="left", y=0.997)
        guardar_figura(fig, ruta_base)


def figura_mapas_genero_modelos(coordenadas: pd.DataFrame, columnas: Sequence[tuple[str, dict[str, pd.Series]]],
                                estilo: dict, titulo: str, ruta_base: Path) -> None:
    """Comparación de modelos lado a lado: el género real (común a todos) arriba y, debajo, una columna por
    modelo con una fila por enfoque, para comparar gráficamente. ``columnas`` = [(nombre del modelo,
    {clave de enfoque: Serie con el género predicho})], de izquierda a derecha."""
    n_columnas, n_filas = len(columnas), len(config.ENFOQUES)
    # medidas en pulgadas: margen superior, panel del género real, zona de encabezados, alto de cada fila,
    # separación entre filas y margen inferior (eje x + leyenda de géneros)
    m_sup, h_real, h_encabezados, h_fila, h_sep, m_inf = 0.75, 1.85, 0.95, 1.85, 0.55, 1.95
    ancho = 6.6 * n_columnas
    alto = m_sup + h_real + h_encabezados + h_fila * n_filas + h_sep * (n_filas - 1) + m_inf
    with plt.rc_context(_RC):
        fig = plt.figure(figsize=(ancho, alto))
        margenes = {"left": 0.055, "right": 0.985}
        gs_real = fig.add_gridspec(1, 1, top=1 - m_sup / alto, bottom=1 - (m_sup + h_real) / alto, **margenes)
        gs = fig.add_gridspec(n_filas, n_columnas, hspace=h_sep / h_fila, wspace=0.10,
                              top=1 - (m_sup + h_real + h_encabezados) / alto, bottom=m_inf / alto, **margenes)
        ax_real = fig.add_subplot(gs_real[0, 0])
        base = coordenadas.dropna(subset=["genero"])
        _dibujar_generos(ax_real, base, "genero", estilo)
        ax_real.set_title("A. Género real (taxonomía), común a todos los modelos", loc="left", fontsize=9.5,
                          color=TINTA)
        ax_real.legend(handles=[_manejador_error()], loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
                       fontsize=8, handletextpad=0.3, labelcolor=TINTA)

        letras = iter("BCDEFGHIJKLM")
        ejes = [ax_real]
        for i, enfoque in enumerate(config.ENFOQUES, start=1):
            for j, (nombre_modelo, por_enfoque) in enumerate(columnas):
                ax = fig.add_subplot(gs[i - 1, j], sharex=ax_real, sharey=ax_real)
                aciertos, errores = _pintar_prediccion(ax, base, por_enfoque[enfoque.clave], estilo)
                ax.set_title(f"{next(letras)}. {enfoque.nombre_corto}: {aciertos} aciertos, {errores} errores",
                             loc="left", fontsize=9, color=TINTA)
                if i == 1:
                    ax.annotate(nombre_modelo, xy=(0.5, 1.24), xycoords="axes fraction", ha="center", va="bottom",
                                fontsize=10.5, fontweight="bold", color=TINTA)
                ejes.append(ax)

        _ajustar_ejes_lote(ejes)
        for ax in ejes:
            ax.set_ylabel("Surco", color=TINTA_2)
        for ax in ejes[1:]:
            if ax.get_subplotspec().colspan.start > 0:      # columnas de la derecha: sin etiquetas del eje y
                ax.tick_params(labelleft=False)
                ax.set_ylabel("")
            if ax.get_subplotspec().rowspan.start < n_filas - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Celda", color=TINTA_2)
        ax_real.tick_params(labelbottom=False)
        _leyenda_generos(fig, estilo, x_centro=0.5, columnas=9)
        fig.suptitle(titulo, fontsize=12.5, fontweight="bold", color=TINTA, x=0.055, ha="left", y=0.997)
        guardar_figura(fig, ruta_base)


# --------------------------------------------------------------------------------------
# Selección de k (silueta y WCSS)
# --------------------------------------------------------------------------------------

def figura_seleccion_k(tablas_k: dict[str, pd.DataFrame], k_elegido: dict[str, int], ruta_base: Path) -> None:
    """Silueta (arriba) y WCSS (abajo) de k = 2..K_MAX_EXPLORADO por enfoque. La zona sombreada es el
    rango con el que se eligió k*; el marcador relleno es el k* elegido."""
    with plt.rc_context(_RC):
        fig, ejes = plt.subplots(2, len(tablas_k), figsize=(9.6, 5.4), sharex=True)
        for j, enfoque in enumerate(config.ENFOQUES):
            tabla = tablas_k[enfoque.clave]
            for i, (columna, etiqueta) in enumerate((("silueta", _t("Silueta promedio", "Mean silhouette")), ("wcss", "WCSS"))):
                ax = ejes[i, j]
                ax.axvspan(1.6, config.K_MAX_ANALISIS + 0.4, color=COLOR_GRILLA, alpha=0.55, zorder=0)
                ax.plot(tabla["k"], tabla[columna], color=enfoque.color, linewidth=1.4, marker=enfoque.marcador,
                        markersize=5, markerfacecolor="white", zorder=2)
                elegido = tabla[tabla["k"] == k_elegido[enfoque.clave]]
                ax.plot(elegido["k"], elegido[columna], linestyle="none", marker=enfoque.marcador, markersize=7,
                        color=enfoque.color, zorder=3)
                ax.set_xticks(tabla["k"])
                _estilizar_ejes(ax)
                if j == 0:
                    ax.set_ylabel(etiqueta, color=TINTA_2)
                if i == 0:
                    ax.set_title(f"{'ABC'[j]}. {_nombre(enfoque.clave)} (k* = {k_elegido[enfoque.clave]})", fontsize=9.5,
                                 color=TINTA, loc="left")
            ejes[1, j].set_xlabel("k", color=TINTA_2)
        fig.text(0.01, -0.02, _t(f"Zona sombreada: rango con el que se eligió k* (2..{config.K_MAX_ANALISIS}). "
                                 f"Marcador relleno: k* (mayor silueta).",
                                 f"Shaded area: range used to select k* (2–{config.K_MAX_ANALISIS}). "
                                 f"Filled marker: selected k* (highest silhouette)."), fontsize=7, color=TINTA_2)
        fig.tight_layout()
        guardar_figura(fig, ruta_base)


# --------------------------------------------------------------------------------------
# Acierto por género
# --------------------------------------------------------------------------------------

def figura_recall(tabla: pd.DataFrame, series: Sequence[config.Enfoque], titulo: str, ruta_base: Path,
                  prefijo_columna: str = "recall_") -> None:
    """Porcentaje de accesiones de cada género clasificadas correctamente, por enfoque.
    ``tabla`` necesita ``genero``, ``n_accesiones`` y una columna ``{prefijo}{clave}`` por serie."""
    orden = tabla.sort_values(["n_accesiones", "genero"], ascending=[False, True]).reset_index(drop=True)
    y = np.arange(len(orden))[::-1]
    desplazamientos = np.linspace(0.24, -0.24, len(series))
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(7.2, 9.0))
        for serie, dy in zip(series, desplazamientos):
            ax.scatter(orden[f"{prefijo_columna}{serie.clave}"] * 100, y + dy, s=34, color=serie.color,
                       marker=serie.marcador, edgecolors="white", linewidths=0.4, zorder=3, label=serie.nombre_corto)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{g} (n={n})" for g, n in zip(orden["genero"], orden["n_accesiones"])],
                           fontsize=7.5, color=TINTA)
        ax.set_xlim(-3, 103)
        ax.set_ylim(-0.8, len(orden) - 0.2)
        ax.set_xlabel("Accesiones del género clasificadas correctamente (%)", color=TINTA_2)
        ax.grid(axis="x", color=COLOR_GRILLA, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        _estilizar_ejes(ax)
        ax.tick_params(axis="y", length=0)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(series), frameon=False, fontsize=8.5,
                  labelcolor=TINTA)
        fig.suptitle(titulo, fontsize=11.5, fontweight="bold", color=TINTA, x=0.02, ha="left", y=1.0)
        fig.tight_layout()
        guardar_figura(fig, ruta_base)


# --------------------------------------------------------------------------------------
# Comparación final
# --------------------------------------------------------------------------------------

def figura_comparacion(resumen: pd.DataFrame, metodos: Sequence[tuple[str, str]], recall_generos: pd.DataFrame,
                       columnas_heatmap: Sequence[tuple[str, str]], ruta_base: Path) -> None:
    """Panel A: acierto global de cada método por enfoque, con las referencias de azar. Panel B: acierto por
    género (géneros con >= MIN_ACCESIONES_GENERO accesiones) de cada combinación método x enfoque.

    ``resumen``: columnas ``metodo``, ``enfoque``, ``accuracy``, ``linea_base_mayoritaria`` y, solo para el
    método no supervisado, ``acierto_nulo_p95``. ``metodos``: [(clave, etiqueta)] de arriba hacia abajo.
    ``recall_generos``: índice = género, columnas ``n_accesiones`` y ``{metodo}|{enfoque}``.
    ``columnas_heatmap``: [(metodo, enfoque)] en el orden de las columnas."""
    with plt.rc_context(_RC):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.6, 6.6), gridspec_kw={"width_ratios": [1, 1.3]})

        # ---- Panel A ----
        y_base = np.arange(len(metodos))[::-1]
        desplazamientos = np.linspace(0.24, -0.24, len(config.ENFOQUES))
        for enfoque, dy in zip(config.ENFOQUES, desplazamientos):
            for (clave, _), yy in zip(metodos, y_base):
                fila = resumen[(resumen["metodo"] == clave) & (resumen["enfoque"] == enfoque.clave)]
                if fila.empty:
                    continue
                ax_a.scatter(fila["accuracy"].iloc[0] * 100, yy + dy, s=52, color=enfoque.color,
                             marker=enfoque.marcador, edgecolors="white", linewidths=0.5, zorder=3)
                nulo = fila.get("acierto_nulo_p95")
                if nulo is not None and pd.notna(nulo.iloc[0]):
                    ax_a.scatter(nulo.iloc[0] * 100, yy + dy, s=60, color="black", marker="|", linewidths=1.3, zorder=4)
        base = float(resumen["linea_base_mayoritaria"].iloc[0]) * 100
        ax_a.axvline(base, color="#8a8a85", linestyle="--", linewidth=0.9, zorder=1)
        ax_a.set_yticks(y_base)
        ax_a.set_yticklabels([etiqueta for _, etiqueta in metodos], fontsize=8.5, color=TINTA)
        ax_a.set_xlim(0, 100)
        ax_a.set_ylim(-0.7, len(metodos) - 0.3)
        ax_a.set_xlabel("Accesiones cuyo género se recupera correctamente (%)", color=TINTA_2)
        ax_a.set_title("A. Acierto global", loc="left", fontsize=10, color=TINTA)
        ax_a.grid(axis="x", color=COLOR_GRILLA, linewidth=0.6, zorder=0)
        ax_a.set_axisbelow(True)
        _estilizar_ejes(ax_a)
        ax_a.tick_params(axis="y", length=0)
        manejadores = [Line2D([0], [0], marker=e.marcador, color="w", markerfacecolor=e.color, markersize=7,
                              label=e.nombre_corto) for e in config.ENFOQUES]
        manejadores += [Line2D([0], [0], color="#8a8a85", linestyle="--", linewidth=0.9,
                               label=f"Siempre el género más frecuente ({base:.1f} %)"),
                        Line2D([0], [0], color="black", marker="|", linestyle="none", markersize=9,
                               label="Percentil 95 del azar (permutación)")]
        ax_a.legend(handles=manejadores, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False,
                    fontsize=7.5, labelcolor=TINTA)

        # ---- Panel B ----
        matriz = np.column_stack([recall_generos[f"{m}|{e}"].to_numpy() for m, e in columnas_heatmap]) * 100
        imagen = ax_b.imshow(matriz, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(matriz.shape[0]):
            for j in range(matriz.shape[1]):
                ax_b.text(j, i, f"{matriz[i, j]:.0f}", ha="center", va="center", fontsize=7,
                          color="white" if matriz[i, j] > 60 else TINTA)
        ax_b.set_yticks(range(len(recall_generos)))
        ax_b.set_yticklabels([f"{g} (n={n})" for g, n in zip(recall_generos.index, recall_generos["n_accesiones"])],
                             fontsize=7.5, color=TINTA)
        nombres_corto = {e.clave: e.nombre_corto for e in config.ENFOQUES}
        ax_b.set_xticks(range(len(columnas_heatmap)))
        ax_b.set_xticklabels([nombres_corto[e] for _, e in columnas_heatmap], rotation=40, ha="right",
                             fontsize=7.5, color=TINTA)
        etiquetas_metodo = dict(metodos)
        metodos_en_orden = list(dict.fromkeys(m for m, _ in columnas_heatmap))
        for m in metodos_en_orden:
            columnas = [j for j, (mm, _) in enumerate(columnas_heatmap) if mm == m]
            ax_b.text(np.mean(columnas), -0.9, etiquetas_metodo[m], ha="center", va="bottom", fontsize=8, color=TINTA)
            if columnas[0] > 0:
                ax_b.axvline(columnas[0] - 0.5, color="white", linewidth=3)
        ax_b.set_title("B. Acierto por género (%)", loc="left", fontsize=10, color=TINTA, pad=46)
        for lado in ax_b.spines.values():
            lado.set_visible(False)
        ax_b.tick_params(length=0)
        fig.colorbar(imagen, ax=ax_b, fraction=0.03, pad=0.02).ax.tick_params(labelsize=7, colors=TINTA_2)
        fig.suptitle("Comparación de la correspondencia con el género: no supervisado vs. supervisado",
                     fontsize=12.5, fontweight="bold", color=TINTA, x=0.01, ha="left", y=1.0)
        fig.tight_layout()
        guardar_figura(fig, ruta_base)


# --------------------------------------------------------------------------------------
# Robustez
# --------------------------------------------------------------------------------------

def _caja_con_puntos(ax: plt.Axes, valores: np.ndarray, posicion: int, color: str, semilla: int = 0) -> None:
    """Caja (mediana y cuartiles) con todos los puntos superpuestos, para no ocultar la distribución."""
    generador = np.random.default_rng(semilla + posicion)
    ax.scatter(posicion + generador.uniform(-0.18, 0.18, len(valores)), valores, s=7, color=color, alpha=0.30,
               linewidths=0, zorder=2)
    ax.boxplot(valores, positions=[posicion], widths=0.5, showfliers=False, patch_artist=True, zorder=3,
               boxprops={"facecolor": "none", "edgecolor": TINTA_2, "linewidth": 1.0},
               whiskerprops={"color": TINTA_2, "linewidth": 1.0}, capprops={"color": TINTA_2, "linewidth": 1.0},
               medianprops={"color": TINTA, "linewidth": 1.8})


def figura_robustez(aris: dict[str, np.ndarray], siluetas: dict[str, np.ndarray], persistencia: pd.DataFrame,
                    ruta_base: Path) -> None:
    """A: distribución del ARI bootstrap por enfoque. B: silueta individual de cada accesión (con el % negativo).
    C: persistencia de cada par clúster x género enriquecido (% de remuestras en que vuelve a ser significativo)."""
    nombres = [_nombre(e.clave) for e in config.ENFOQUES]
    with plt.rc_context(_RC):
        fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(14.6, 5.8), gridspec_kw={"width_ratios": [1, 1, 1.55]})
        for j, enfoque in enumerate(config.ENFOQUES):
            _caja_con_puntos(ax_a, aris[enfoque.clave], j, enfoque.color)
            _caja_con_puntos(ax_b, siluetas[enfoque.clave], j, enfoque.color)
            ax_a.text(j, 1.045, f"{np.median(aris[enfoque.clave]):.3f}", ha="center", va="bottom", fontsize=8.5,
                      fontweight="bold", color=TINTA)
            ax_b.text(j, 1.03, f"{100 * np.mean(siluetas[enfoque.clave] < 0):.1f}{_t(' %', '%')} < 0", ha="center",
                      va="bottom", fontsize=8.5, fontweight="bold", color=TINTA)
        ax_a.set_ylim(-0.05, 1.12)
        ax_a.set_ylabel(_t("ARI (remuestra vs. partición de referencia)", "ARI (resample vs. reference partition)"),
                        color=TINTA_2)
        n_iteraciones = len(next(iter(aris.values())))
        ax_a.set_title(_t(f"A. Estabilidad por bootstrap ({n_iteraciones} iteraciones)\nmediana sobre la caja",
                          f"A. Bootstrap stability ({n_iteraciones} iterations)\nmedian above each box"),
                       loc="left", fontsize=9.5, color=TINTA)
        ax_b.axhline(0, color="#8a8a85", linestyle="--", linewidth=0.9, zorder=1)
        ax_b.set_ylim(-1.0, 1.15)
        ax_b.set_ylabel(_t("Silueta individual", "Individual silhouette"), color=TINTA_2)
        ax_b.set_title(_t("B. Asignación ambigua\n% de accesiones con silueta negativa",
                          "B. Ambiguous assignment\n% of accessions with negative silhouette"), loc="left",
                       fontsize=9.5, color=TINTA)
        for ax in (ax_a, ax_b):
            ax.set_xticks(range(len(nombres)))
            ax.set_xticklabels(nombres, color=TINTA_2)
            ax.set_xlim(-0.6, len(nombres) - 0.4)
            ax.grid(axis="y", color=COLOR_GRILLA, linewidth=0.6, zorder=0)
            ax.set_axisbelow(True)
            _estilizar_ejes(ax)

        # ---- C: persistencia de los géneros enriquecidos ----
        orden = {e.clave: i for i, e in enumerate(config.ENFOQUES)}
        p = persistencia.assign(_o=persistencia["enfoque"].map(orden)).sort_values(
            ["_o", "pct_iteraciones_significativo"], ascending=[True, False]).reset_index(drop=True)
        y = np.arange(len(p))[::-1]
        colores = [config.ENFOQUE_POR_CLAVE[c].color for c in p["enfoque"]]
        ax_c.barh(y, p["pct_iteraciones_significativo"], color=colores, height=0.72, zorder=2)
        for yy, pct in zip(y, p["pct_iteraciones_significativo"]):
            ax_c.text(pct + 1.2, yy, f"{pct:.0f}{_t(' %', '%')}", va="center", fontsize=7.5, color=TINTA)
        ax_c.set_yticks(y)
        ax_c.set_yticklabels([f"{_nombre(e)} · C{c} · $\\it{{{g}}}$ ({n}/{N})"
                              for e, c, g, n, N in zip(p["enfoque"], p["cluster"], p["genero"], p["n_cluster"],
                                                       p["N_total"])], fontsize=7.5, color=TINTA)
        ax_c.set_xlim(0, 112)
        ax_c.set_xlabel(_t("Remuestras en que el par vuelve a ser significativo (%)",
                           "Resamples in which the pair is significant again (%)"), color=TINTA_2)
        ax_c.set_title(_t("C. Persistencia de los géneros enriquecidos\n(clúster · género · accesiones en el clúster / total)",
                          "C. Persistence of enriched genera\n(cluster · genus · accessions in cluster / total)"),
                       loc="left", fontsize=9.5, color=TINTA)
        ax_c.grid(axis="x", color=COLOR_GRILLA, linewidth=0.6, zorder=0)
        ax_c.set_axisbelow(True)
        _estilizar_ejes(ax_c)
        ax_c.tick_params(axis="y", length=0)
        fig.text(0.01, -0.03, _t("Bootstrap con reemplazo; ARI y enriquecimiento se evalúan sobre las accesiones "
                                 "distintas de cada remuestra (~63 % de la colección), por lo que la persistencia es "
                                 "una estimación conservadora.",
                                 "Bootstrap with replacement; ARI and enrichment are computed on the distinct accessions "
                                 "of each resample (~63% of the collection), so persistence is a conservative estimate."),
                 fontsize=7, color=TINTA_2)
        fig.tight_layout()
        guardar_figura(fig, ruta_base)


def figura_cluster_fecha(contingencias: dict[str, tuple[pd.DataFrame, float]], ruta_base: Path) -> None:
    """Mapa de calor clúster x fecha de vuelo asignada: color = % del clúster en cada fecha; número = accesiones."""
    with plt.rc_context(_RC):
        fig, ejes = plt.subplots(1, len(config.ENFOQUES), figsize=(13.4, 3.9))
        for ax, enfoque in zip(ejes, config.ENFOQUES):
            tabla, v = contingencias[enfoque.clave]
            proporcion = tabla.div(tabla.sum(axis=1), axis=0).to_numpy() * 100
            ax.imshow(proporcion, cmap="Blues", vmin=0, vmax=100, aspect="auto")
            for i in range(tabla.shape[0]):
                for j in range(tabla.shape[1]):
                    ax.text(j, i, f"{int(tabla.iat[i, j])}", ha="center", va="center", fontsize=9,
                            color="white" if proporcion[i, j] > 55 else TINTA)
            ax.set_xticks(range(tabla.shape[1]))
            ax.set_xticklabels([str(c) for c in tabla.columns], rotation=30, ha="right", fontsize=8, color=TINTA)
            ax.set_yticks(range(tabla.shape[0]))
            ax.set_yticklabels([f"{_t('Clúster', 'Cluster')} {c}" for c in tabla.index], fontsize=8.5, color=TINTA)
            letra = "ABC"[config.ENFOQUES.index(enfoque)]
            ax.set_title(f"{letra}. {_nombre(enfoque.clave)}  ({_t('V de Cramér', 'Cramér’s V')} = {v:.2f})",
                         loc="left", fontsize=9.5, color=TINTA)
            for lado in ax.spines.values():
                lado.set_visible(False)
            ax.tick_params(length=0)
        fig.text(0.01, -0.04, _t("Color: % de las accesiones de cada clúster en cada fecha de vuelo asignada; número: "
                                 "accesiones. V de Cramér corregida por sesgo (0 = independiente, 1 = clúster y fecha "
                                 "coinciden).",
                                 "Colour: % of each cluster’s accessions in each assigned flight date; number: accessions. "
                                 "Bias-corrected Cramér’s V (0 = independent, 1 = cluster and date coincide)."),
                 fontsize=7, color=TINTA_2)
        fig.tight_layout()
        guardar_figura(fig, ruta_base)


def figura_gini_vs_entropia(importancias: dict[str, pd.DataFrame], rankings: pd.DataFrame, ruta_base: Path) -> None:
    """Importancia de cada variable con el criterio de Gini (x) frente a la de entropía (y), por enfoque, en escala
    logarítmica. Sobre la diagonal punteada ambos criterios darían la misma importancia; se rotulan las 3 variables
    más importantes. Se indica la correlación de Spearman y cuántas variables comparten el top-N."""
    with plt.rc_context(_RC):
        fig, ejes = plt.subplots(1, len(config.ENFOQUES), figsize=(13.4, 4.9))
        for ax, enfoque in zip(ejes, config.ENFOQUES):
            tabla = importancias[enfoque.clave]
            x, y = tabla["gini"], tabla["entropy"]
            valido = (x > 0) & (y > 0)
            ax.scatter(x[valido], y[valido], s=14, color=enfoque.color, marker=enfoque.marcador, alpha=0.55,
                       linewidths=0, zorder=2)
            limites = [min(x[valido].min(), y[valido].min()) * 0.7, max(x.max(), y.max()) * 1.4]
            ax.plot(limites, limites, color="#8a8a85", linestyle="--", linewidth=0.9, zorder=1)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(limites)
            ax.set_ylim(limites)
            ax.set_aspect("equal", adjustable="box")
            for i, nombre in enumerate((x + y).nlargest(3).index):     # etiquetas escalonadas para que no se encimen
                etiqueta = f"{nombre} nm" if str(nombre).isdigit() else str(nombre)
                ax.annotate(etiqueta, (x[nombre], y[nombre]), xytext=(-62 - 4 * i, 12 - 15 * i), textcoords="offset points",
                            fontsize=7.5, color=TINTA, arrowprops={"arrowstyle": "-", "color": "#8a8a85", "lw": 0.6})
            r = rankings[rankings["enfoque"] == enfoque.clave].iloc[0]
            ax.set_title(f"{enfoque.nombre_corto} ({int(r['n_variables'])} variables)\n"
                         f"Spearman = {r['spearman']:.3f}; {int(r['n_comunes_top'])}/{int(r['top_n'])} variables "
                         f"comunes en el top {int(r['top_n'])}", loc="left", fontsize=9, color=TINTA)
            ax.set_xlabel("Importancia con Gini", color=TINTA_2)
            ax.set_ylabel("Importancia con entropía", color=TINTA_2)
            ax.grid(color=COLOR_GRILLA, linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)
            _estilizar_ejes(ax)
        fig.tight_layout()
        guardar_figura(fig, ruta_base)


def figura_filogenia_vs_espectro(pares: pd.DataFrame, mantel: pd.DataFrame, errores: pd.DataFrame, conjunto: str,
                                 ruta_base: Path) -> None:
    """Arriba, un panel por enfoque: distancia filogenética (x, Ma) frente a distancia espectral entre centroides de
    género (y), un punto por par de géneros. Solo se colorean los pares dentro de Desmodieae (con el color del
    enfoque); el resto queda en gris, con forma distinta si los géneros son de distinta subfamilia. Como el árbol
    tiene politomías profundas, muchos pares comparten distancia; se añade un pequeño desplazamiento horizontal
    (semilla fija) para que no se encimen. Abajo: distancia filogenética media de los errores de asignación de cada
    método × enfoque (marcador) frente al intervalo 5-95 % del nulo por permutación (barra gris)."""
    generador = np.random.default_rng(config.SEMILLA)
    gris_claro, gris_medio = "#b8b7b0", "#76756f"
    with plt.rc_context(_RC):
        fig = plt.figure(figsize=(13.4, 8.6))
        rejilla = fig.add_gridspec(2, len(config.ENFOQUES), height_ratios=[1.15, 1], hspace=0.42, wspace=0.22)
        for columna, enfoque in enumerate(config.ENFOQUES):
            ax = fig.add_subplot(rejilla[0, columna])
            tabla = pares[(pares["enfoque"] == enfoque.clave) & (pares["conjunto"] == conjunto)]
            desmodieae = ((tabla["genero_a"].map(_tribu_de) == "Desmodieae")
                          & (tabla["genero_b"].map(_tribu_de) == "Desmodieae"))
            x = tabla["d_filogenetica_Ma"] + generador.uniform(-2.0, 2.0, len(tabla))
            grupos = ((~desmodieae & ~tabla["misma_subfamilia"], gris_medio, "D", 16,
                       _t("Distinta subfamilia", "Different subfamily")),
                      (~desmodieae & tabla["misma_subfamilia"], gris_claro, "o", 16,
                       _t("Misma subfamilia", "Same subfamily")),
                      (desmodieae, enfoque.color, enfoque.marcador, 40,
                       _t("Ambos en Desmodieae", "Both in $\\it{Desmodieae}$")))
            for filtro, color, forma, tamano, etiqueta in grupos:
                ax.scatter(x[filtro], tabla.loc[filtro, "d_espectral"], s=tamano, color=color, marker=forma,
                           edgecolors="white", linewidths=0.5, zorder=3 if color == enfoque.color else 2,
                           label=etiqueta)
            fila = mantel[(mantel["enfoque"] == enfoque.clave) & (mantel["conjunto"] == conjunto)].iloc[0]
            ax.set_title(f"{'ABC'[columna]}. {_nombre(enfoque.clave)} ({int(fila['n_generos'])} "
                         f"{_t('géneros', 'genera')}, {int(fila['n_pares'])} {_t('pares', 'pairs')})\n"
                         f"Mantel (Spearman) $r$ = {fila['r_mantel']:.2f}, $p$ = {fila['p_mantel']:.3f}\n"
                         f"{_t('Mantel parcial | fecha de vuelo', 'Partial Mantel | flight date')} "
                         f"$r$ = {fila['r_mantel_parcial_fecha']:.2f}, $p$ = {fila['p_mantel_parcial_fecha']:.3f}",
                         loc="left", fontsize=8.5, color=TINTA)
            ax.set_xlabel(_t("Distancia filogenética (Ma, patrística)", "Phylogenetic distance (Ma, patristic)"),
                          color=TINTA_2)
            if columna == 0:
                ax.set_ylabel(_t("Distancia espectral entre centroides (PCA)",
                                 "Spectral distance between centroids (PCA)"), color=TINTA_2)
            ax.legend(loc="upper left", fontsize=7, frameon=False, handletextpad=0.2, labelcolor=TINTA)
            ax.grid(color=COLOR_GRILLA, linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)
            _estilizar_ejes(ax)

        ax = fig.add_subplot(rejilla[1, :])
        if not errores.empty:
            nombres_metodo = {"no_supervisado": _t("No supervisado (1 a 1)", "Unsupervised (one-to-one)"),
                              "plsda": "PLS-DA", "rf": "Random Forest"}
            filas = list(errores.itertuples(index=False))
            for i, fila in enumerate(filas):
                enfoque = config.ENFOQUE_POR_CLAVE[fila.enfoque]
                ax.plot([fila.nulo_p05_Ma, fila.nulo_p95_Ma], [i, i], color=gris_claro, linewidth=5,
                        solid_capstyle="round", zorder=1)
                ax.scatter(fila.d_filo_media_errores_Ma, i, s=46, color=enfoque.color, marker=enfoque.marcador,
                           edgecolors="white", linewidths=0.6, zorder=3)
                ax.text(max(fila.nulo_p95_Ma, fila.d_filo_media_errores_Ma) + 1.5, i,
                        f"$p$ = {fila.p_errores_mas_cercanos:.3f} · "
                        f"{_t('misma tribu', 'same tribe')} {fila.prop_errores_misma_tribu:.0%} "
                        f"({_t('azar', 'chance')} {fila.prop_misma_tribu_nula:.0%}) · "
                        f"{fila.n_errores} {_t('errores', 'errors')}",
                        va="center", fontsize=7.2, color=TINTA_2)
            ax.set_yticks(range(len(filas)))
            ax.set_yticklabels([f"{nombres_metodo.get(f.metodo, f.metodo)} · "
                                f"{_nombre(f.enfoque)}" for f in filas],
                               fontsize=8, color=TINTA)
            ax.invert_yaxis()
            izquierda = min(errores["d_filo_media_errores_Ma"].min(), errores["nulo_p05_Ma"].min())
            derecha = max(errores["d_filo_media_errores_Ma"].max(), errores["nulo_p95_Ma"].max())
            ax.set_xlim(izquierda - 5, derecha + 62)
            elementos = [Line2D([], [], color=gris_claro, linewidth=5,
                                label=_t("Nulo por permutación (5-95 %)", "Permutation null (5–95%)"))]
            elementos += [Line2D([], [], color=e.color, marker=e.marcador, linestyle="", markersize=7,
                                 label=f"{_t('Errores observados', 'Observed errors')} · {_nombre(e.clave)}")
                          for e in config.ENFOQUES]
            ax.legend(handles=elementos, loc="lower right", fontsize=7.2, frameon=False, labelcolor=TINTA)
        ax.set_xlabel(_t("Distancia filogenética media entre el género real y el predicho en los errores (Ma)",
                         "Mean phylogenetic distance between true and predicted genus in errors (Ma)"),
                      color=TINTA_2)
        ax.set_title(_t("D. Errores de asignación: ¿caen entre géneros emparentados? (a la izquierda del nulo = "
                        "errores más cercanos filogenéticamente que al azar)",
                        "D. Misclassifications: do they fall between related genera? (left of the null = errors "
                        "phylogenetically closer than expected by chance)"), loc="left", fontsize=9, color=TINTA)
        ax.grid(axis="x", color=COLOR_GRILLA, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        _estilizar_ejes(ax)
        _titulo_general(fig, _t("Distancia filogenética vs. distancia espectral entre géneros",
                                "Phylogenetic vs. spectral distance between genera"), fontsize=12.5,
                     fontweight="bold", color=TINTA, x=0.07, ha="left", y=0.995)
        guardar_figura(fig, ruta_base)


def _tribu_de(genero: str) -> str:
    from .filogenia import CLASIFICACION   # import diferido: filogenia importa graficos
    return CLASIFICACION["tribu"].get(genero, "")


def figura_matrices_confusion(paneles: dict[str, tuple[pd.DataFrame, float]], tribu: pd.Series,
                              n_por_genero: pd.Series, metodo: str, ruta_base: Path) -> None:
    """Matrices de confusión en % por fila (filas = género real, columnas = género predicho), un panel por enfoque,
    con los géneros en orden filogenético: lo que cae junto a la diagonal es una confusión entre parientes. Los
    recuadros sobre la diagonal marcan las tribus con >= 2 géneros contiguos. Escala secuencial de un solo tono
    (0 = blanco); cada celda con valor lleva su número para no depender solo del color."""
    nombres = {"plsda": _t("PLS-DA (validación cruzada anidada)", "PLS-DA (nested cross-validation)"),
               "rf": _t("Random Forest (validación cruzada)", "Random Forest (cross-validation)")}
    mapa = plt.cm.Blues.copy()
    mapa.set_bad("white")
    with plt.rc_context(_RC):
        fig, ejes = plt.subplots(1, len(paneles), figsize=(7.4 * len(paneles) + 1.2, 7.9))
        ejes = np.atleast_1d(ejes)
        for i, (ax, (enfoque_clave, (matriz, acierto))) in enumerate(zip(ejes, paneles.items())):
            valores = matriz.to_numpy(dtype=float)
            generos = list(matriz.index)
            imagen = ax.imshow(np.ma.masked_where(~(valores > 0), valores), cmap=mapa, vmin=0, vmax=100,
                               interpolation="nearest")
            for fila, columna in zip(*np.nonzero(valores > 0)):
                v = valores[fila, columna]
                ax.text(columna, fila, f"{v:.0f}", ha="center", va="center", fontsize=4.3,
                        color="white" if v >= 55 else TINTA)
            inicio = 0
            for j in range(1, len(generos) + 1):                   # recuadro por tramo contiguo de una tribu
                if j == len(generos) or tribu.get(generos[j]) != tribu.get(generos[inicio]):
                    if j - inicio >= 2:
                        ax.add_patch(plt.Rectangle((inicio - 0.5, inicio - 0.5), j - inicio, j - inicio,
                                                   fill=False, edgecolor=TINTA, linewidth=0.9, zorder=3))
                        ax.text(j - 0.3, inicio - 0.7, tribu.get(generos[inicio]), fontsize=6, color=TINTA_2,
                                ha="left", va="bottom", style="italic")
                    inicio = j
            etiquetas = [f"{g} ({int(n_por_genero.get(g, 0))})" for g in generos]
            ax.set_xticks(range(len(generos)))
            ax.set_xticklabels(generos, rotation=90, fontsize=6, style="italic", color=TINTA)
            ax.set_yticks(range(len(generos)))
            ax.set_yticklabels(etiquetas if i == 0 else [], fontsize=6, style="italic", color=TINTA)
            ax.set_xticks(np.arange(-0.5, len(generos)), minor=True)
            ax.set_yticks(np.arange(-0.5, len(generos)), minor=True)
            ax.grid(which="minor", color=COLOR_GRILLA, linewidth=0.3)
            ax.tick_params(which="both", length=0)
            for lado in ax.spines.values():
                lado.set_color(COLOR_EJE)
                lado.set_linewidth(0.6)
            diagonal = np.diag(valores)
            enfoque = config.ENFOQUE_POR_CLAVE[enfoque_clave]
            prefijo = f"{'ABC'[i]}. " if len(paneles) > 1 else ""
            ax.set_title(_t(f"{prefijo}{_nombre(enfoque_clave)}: acierto global {acierto:.1%}\n"
                            f"media de la diagonal (acierto balanceado) {np.nanmean(diagonal):.1f} %",
                            f"{prefijo}{_nombre(enfoque_clave)}: overall accuracy {acierto:.1%}\n"
                            f"mean of the diagonal (balanced accuracy) {np.nanmean(diagonal):.1f}%"),
                         loc="left", fontsize=9.5, color=TINTA)
            ax.set_xlabel(_t("Género predicho (prueba)", "Predicted genus (test)"), color=TINTA_2)
            if i == 0:
                ax.set_ylabel(_t("Género real (referencia) y nº de accesiones",
                                 "True genus (reference) and no. of accessions"), color=TINTA_2)
        barra = fig.colorbar(imagen, ax=list(ejes), fraction=0.012 if len(paneles) > 1 else 0.035, pad=0.01)
        barra.set_label(_t("% de las accesiones del género real", "% of accessions of the true genus"),
                        color=TINTA_2)
        barra.outline.set_visible(False)
        barra.ax.tick_params(labelsize=7, colors=TINTA_2)
        _titulo_general(fig, _t(f"Matrices de confusión de {nombres.get(metodo, metodo)}: géneros en orden "
                                f"filogenético (recuadros = tribus)",
                                f"Confusion matrices of {nombres.get(metodo, metodo)}: genera in phylogenetic order "
                                f"(boxes = tribes)"), fontsize=12.5, fontweight="bold", color=TINTA, x=0.02, ha="left",
                     y=0.93)
        guardar_figura(fig, ruta_base)


# Series de MODELO (logística, PLS-DA, RF): paleta propia, validada para daltonismo (ΔE CVD >= 13.7), distinta de la
# de los enfoques para no confundir las dos codificaciones. El ocre no llega a 3:1 de contraste con el fondo, así que
# cada modelo lleva además forma propia y su valor rotulado.
ESTILO_MODELO = {"logistica": ("#8a4fd1", "o"), "plsda": ("#c28a00", "s"), "rf": ("#d1497b", "D")}


def figura_linea_base_logistica(metricas_tabla: pd.DataFrame, comparacion: pd.DataFrame, nombres: dict[str, str],
                                ruta_base: Path) -> None:
    """Acierto (A) y acierto balanceado (B) con IC 95 % bootstrap de cada modelo, agrupados por enfoque; la marca
    gris vertical es predecir siempre el género más frecuente. Junto a PLS-DA y RF, la diferencia frente a la
    logística y su p de McNemar (Holm)."""
    desplazamiento = {"logistica": -0.24, "plsda": 0.0, "rf": 0.24}
    paneles = (("accuracy", "accuracy_ic95_inf", "accuracy_ic95_sup", "A. Acierto global (%)", "dif_accuracy"),
               ("balanced_accuracy", "balanced_ic95_inf", "balanced_ic95_sup",
                "B. Acierto balanceado (%, media del acierto por género)", "dif_balanced_accuracy"))
    with plt.rc_context(_RC):
        fig, ejes = plt.subplots(1, 2, figsize=(13.4, 4.9), sharey=True)
        for ax, (col, inf, sup, titulo, dif) in zip(ejes, paneles):
            for i, enfoque in enumerate(config.ENFOQUES):
                sub = metricas_tabla[metricas_tabla["enfoque"] == enfoque.clave].set_index("modelo")
                if col == "accuracy":
                    base = sub["linea_base_mayoritaria"].iloc[0] * 100
                    ax.plot([base, base], [i - 0.38, i + 0.38], color="#8a8a85", linewidth=2.2, zorder=1)
                for modelo, (color, forma) in ESTILO_MODELO.items():
                    if modelo not in sub.index:
                        continue
                    y = i + desplazamiento[modelo]
                    valor, bajo, alto = sub.loc[modelo, [col, inf, sup]] * 100
                    ax.plot([bajo, alto], [y, y], color=color, linewidth=1.6, zorder=2)
                    ax.scatter(valor, y, s=46, color=color, marker=forma, edgecolors="white", linewidths=0.8, zorder=3)
                    texto = f"{valor:.1f}"
                    if modelo != "logistica":
                        c = comparacion[(comparacion["enfoque"] == enfoque.clave) & (comparacion["modelo"] == modelo)]
                        if not c.empty:
                            p = c["p_mcnemar_holm"].iloc[0]
                            texto += f"  (Δ {c[dif].iloc[0] * 100:+.1f}" + (f"; {formato_p(p)})" if col == "accuracy" else ")")
                    ax.text(alto + 1.0, y, texto, va="center", fontsize=7, color=TINTA_2)
            ax.set_yticks(range(len(config.ENFOQUES)))
            ax.set_yticklabels([e.nombre_corto for e in config.ENFOQUES], fontsize=9, color=TINTA)
            ax.set_xlim(0, 100)
            ax.set_title(titulo, loc="left", fontsize=9.5, color=TINTA)
            ax.grid(axis="x", color=COLOR_GRILLA, linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)
            _estilizar_ejes(ax)
        ejes[0].invert_yaxis()
        elementos = [Line2D([], [], color=c, marker=f, linestyle="-", markersize=7, label=nombres[m])
                     for m, (c, f) in ESTILO_MODELO.items()]
        elementos.append(Line2D([], [], color="#8a8a85", linewidth=2.2, label="Línea base: género más frecuente"))
        fig.legend(handles=elementos, loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=4, frameon=False,
                   fontsize=8.5, labelcolor=TINTA)
        fig.suptitle("Línea base tradicional (logística multinomial) frente a PLS-DA y Random Forest — mismos folds, "
                     "IC 95 % bootstrap; Δ = modelo − logística", fontsize=11, fontweight="bold", color=TINTA,
                     x=0.01, ha="left", y=1.0)
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        guardar_figura(fig, ruta_base)


def _barras_por_enfoque(ax: plt.Axes, tabla: pd.DataFrame, filas: Sequence[str], etiquetas: Sequence[str],
                        columna: str, inf: str | None = None, sup: str | None = None) -> None:
    """Barras horizontales agrupadas: una fila por cada valor de ``filas`` (columna ``clave`` de ``tabla``) y una barra
    por enfoque (su color), en %, con el valor rotulado y, si se dan ``inf``/``sup``, el IC 95 %."""
    alto = 0.26
    for j, enfoque in enumerate(config.ENFOQUES):
        sub = tabla[tabla["enfoque"] == enfoque.clave].set_index("clave")
        for i, fila in enumerate(filas):
            if fila not in sub.index or pd.isna(sub.loc[fila, columna]):
                continue
            y = i + (j - 1) * alto
            v = sub.loc[fila, columna] * 100
            ax.barh(y, v, height=alto * 0.9, color=enfoque.color, zorder=2)
            extremo = max(v, 0)
            if inf is not None and not pd.isna(sub.loc[fila, inf]):
                ax.plot([sub.loc[fila, inf] * 100, sub.loc[fila, sup] * 100], [y, y], color=TINTA, linewidth=0.8,
                        zorder=3)
                extremo = max(extremo, sub.loc[fila, sup] * 100)
            ax.text(extremo + 0.6, y, f"{v:.1f}", va="center", fontsize=6.5, color=TINTA_2)
    ax.set_yticks(range(len(filas)))
    ax.set_yticklabels(etiquetas, fontsize=8, color=TINTA)
    ax.invert_yaxis()
    ax.axvline(0, color=COLOR_EJE, linewidth=0.6)
    ax.grid(axis="x", color=COLOR_GRILLA, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    _estilizar_ejes(ax)


def figura_fuentes_variacion(particion: pd.DataFrame, multinomial: pd.DataFrame, parcela: pd.DataFrame,
                             unica_multinomial: pd.DataFrame, nombres: dict[str, str], ruta_base: Path) -> None:
    """A: fracción ÚNICA de varianza espectral (R² ajustado, %) de cada fuente por enfoque, más la compartida y la
    total. B: descomposición secuencial por parcela en UAS (con réplicas): barras = momento primero; rombo hueco =
    el mismo bloque cuando el genotipo entra primero. C: acierto de la logística multinomial con cada conjunto de
    predictores. D: contribución única de cada bloque al acierto (completo − completo sin el bloque), IC 95 %."""
    extra = {"compartido": _t("Compartida (confundida)", "Shared (confounded)"),
             "total": _t("Total explicada", "Total explained")}
    residuo = _t("Residuo (entre réplicas)", "Residual (between replicates)")
    with plt.rc_context(_RC):
        fig, ejes = plt.subplots(2, 2, figsize=(13.4, 10.2))

        ax = ejes[0, 0]
        base = particion[particion["grupo_funcional_como"] == "tipo de planta"].rename(columns={"bloque": "clave"})
        filas = ["momento", "fenologia", "grupo_funcional", "taxonomia", "compartido", "total"]
        _barras_por_enfoque(ax, base, filas, [extra.get(f, nombres.get(f, f)) for f in filas], "r2_ajustado_unico")
        ax.set_xlabel(_t("Varianza espectral (R² ajustado, %): fracción única de cada fuente",
                         "Spectral variance (adjusted R², %): unique fraction of each source"), color=TINTA_2)
        ax.set_title(_t("A. Partición de la varianza espectral por accesión",
                        "A. Partitioning of spectral variance per accession"), loc="left", fontsize=10, color=TINTA)

        ax = ejes[0, 1]
        orden = parcela[parcela["orden"] == "momento_primero"]
        otro = parcela[parcela["orden"] == "genotipo_primero"].set_index("bloque")
        bloques = list(orden["bloque"])
        valores = orden["omega2"].to_numpy() * 100
        color_uas = config.ENFOQUE_POR_CLAVE["uas"].color
        ax.barh(range(len(bloques)), valores, height=0.6, color=color_uas, zorder=2)
        for i, (b, v) in enumerate(zip(bloques, valores)):
            marca = otro.loc[b, "omega2"] * 100 if b in otro.index and b != "residuo" else v
            ax.text(max(v, marca, 0) + 1.5, i, f"{v:.1f}", va="center", fontsize=7, color=TINTA_2)
            if b in otro.index and b != "residuo":
                ax.scatter(otro.loc[b, "omega2"] * 100, i, marker="D", s=30, facecolors="white",
                           edgecolors=TINTA, linewidths=0.9, zorder=3)
        ax.set_yticks(range(len(bloques)))
        ax.set_yticklabels([nombres.get(b, residuo) for b in bloques], fontsize=8, color=TINTA)
        ax.invert_yaxis()
        ax.set_xlabel(_t("ω² parcial secuencial (%), en el orden de las filas",
                         "Sequential partial ω² (%), in row order"), color=TINTA_2)
        n = parcela.attrs
        detalle = ((_t(f"\n    {n['n_parcelas_vuelo']} observaciones, {n['n_parcelas']} parcelas, "
                       f"{n['n_vuelos']} vuelos",
                       f"\n    {n['n_parcelas_vuelo']} observations, {n['n_parcelas']} plots, {n['n_vuelos']} flights"))
                   if "n_parcelas_vuelo" in n else "")
        ax.set_title(_t("B. UAS por parcela × vuelo (3 réplicas de campo): separa el genotipo",
                        "B. UAV per plot × flight (3 field replicates): isolates the genotype") + detalle,
                     loc="left", fontsize=10, color=TINTA)
        ax.scatter([], [], marker="D", s=30, facecolors="white", edgecolors=TINTA,
                   label=_t("mismo bloque si el genotipo entra primero", "same block if genotype enters first"))
        ax.legend(loc="upper right", fontsize=7.5, frameon=False, labelcolor=TINTA)
        ax.grid(axis="x", color=COLOR_GRILLA, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        _estilizar_ejes(ax)

        ax = ejes[1, 0]
        modelos_m = ["espectro", "momento", "fenologia", "grupo_funcional", "covariables", "completo"]
        etiquetas = (["Solo espectro", "Solo momento de muestreo", "Solo fenología", "Solo grupo funcional",
                      "Solo covariables (las 3)", "Espectro + covariables"] if config.IDIOMA_FIGURAS != "en" else
                     ["Spectrum only", "Sampling date only", "Phenology only", "Functional group only",
                      "Covariates only (all 3)", "Spectrum + covariates"])
        _barras_por_enfoque(ax, multinomial.rename(columns={"modelo": "clave"}), modelos_m, etiquetas, "accuracy",
                            "accuracy_ic95_inf", "accuracy_ic95_sup")
        ax.set_xlabel(_t("Acierto fuera de muestra (%), IC 95 %", "Out-of-sample accuracy (%), 95% CI"),
                      color=TINTA_2)
        ax.set_title(_t("C. Logística multinomial del género: ¿qué lo predice?",
                        "C. Multinomial logistic model of genus: what predicts it?"), loc="left", fontsize=10,
                     color=TINTA)

        ax = ejes[1, 1]
        filas_u = ["espectro", "momento", "fenologia", "grupo_funcional"]
        _barras_por_enfoque(ax, unica_multinomial.rename(columns={"bloque": "clave"}), filas_u,
                            [nombres.get(f, f) for f in filas_u], "contribucion_unica_accuracy", "ic95_inf", "ic95_sup")
        ax.set_xlabel(_t("Contribución única al acierto (puntos porcentuales), IC 95 %",
                         "Unique contribution to accuracy (percentage points), 95% CI"), color=TINTA_2)
        ax.set_title(_t("D. Contribución única de cada bloque (completo − completo sin el bloque)",
                        "D. Unique contribution of each block (full − full without the block)"), loc="left",
                     fontsize=10, color=TINTA)

        elementos = [Line2D([], [], color=e.color, linewidth=6, label=_nombre(e.clave)) for e in config.ENFOQUES]
        fig.legend(handles=elementos, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False,
                   fontsize=9, labelcolor=TINTA)
        _titulo_general(fig, _t("Fuentes de variación de la señal espectral y de la clasificación del género",
                                "Sources of variation in the spectral signal and in genus classification"),
                        fontsize=12.5,
                     fontweight="bold", color=TINTA, x=0.01, ha="left", y=1.0)
        fig.tight_layout(rect=(0, 0.03, 1, 0.98))
        guardar_figura(fig, ruta_base)


_CONTRASTES_EN = {"herbácea": "Herbaceous", "trepadora": "Climbing", "arbustiva": "Shrub",
                  "Dalbergioide": "Dalbergioid", "Otras Papilionoideae": "Other Papilionoideae",
                  "Caesalpinioideae y Cercidoideae": "Caesalpinioideae and Cercidoideae"}


def _traducir_contraste(nivel: str) -> str:
    """Nivel de un factor del GAM en el idioma de las figuras (los CSV guardan los niveles en español)."""
    return _CONTRASTES_EN.get(nivel, nivel) if config.IDIOMA_FIGURAS == "en" else nivel


def figura_gam_acierto(terminos: pd.DataFrame, curvas: pd.DataFrame, efectos: pd.DataFrame,
                       nombres: dict[str, str], ruta_base: Path, modelo_detalle: str = "plsda") -> None:
    """A: devianza explicada única (%) de cada término del GAM del acierto, por modelo × enfoque (escala secuencial de
    un solo tono, con el valor en cada celda). B-C: efecto parcial promedio del momento de muestreo y del estado
    fenológico en la probabilidad de acierto (modelo ``modelo_detalle``), una línea por enfoque con banda 95 %
    (bootstrap de géneros). D: efecto marginal medio (pp) de los factores y del tamaño del género, con IC 95 %."""
    orden_t = list(nombres)
    filas = [(m, e.clave) for m in ("logistica", "plsda", "rf") for e in config.ENFOQUES]
    nombre_m = {"logistica": _t("Logística", "Logistic"), "plsda": "PLS-DA", "rf": "RF"}
    matriz = np.full((len(filas), len(orden_t)), np.nan)
    total = []
    for i, (m, e) in enumerate(filas):
        sub = terminos[(terminos["modelo"] == m) & (terminos["enfoque"] == e)].set_index("termino")
        for j, t in enumerate(orden_t):
            if t in sub.index:
                matriz[i, j] = sub.loc[t, "devianza_explicada_unica_pct"]
        total.append(sub["devianza_explicada_total_pct"].iloc[0] if len(sub) else np.nan)
    maximo = max(float(np.nanmax(matriz)), 1.0)
    with plt.rc_context(_RC):
        fig = plt.figure(figsize=(13.4, 9.2))
        rejilla = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], width_ratios=[1, 1, 1.15], hspace=0.42,
                                   wspace=0.45)
        ax = fig.add_subplot(rejilla[0, :])
        imagen = ax.imshow(matriz.T, cmap="Blues", vmin=0, vmax=maximo, aspect="auto")
        for i in range(matriz.shape[0]):
            for j in range(matriz.shape[1]):
                if not np.isnan(matriz[i, j]):
                    ax.text(i, j, f"{matriz[i, j]:.1f}", ha="center", va="center", fontsize=7.5,
                            color="white" if matriz[i, j] > maximo * 0.6 else TINTA)
        ax.set_yticks(range(len(orden_t)))
        ax.set_yticklabels([nombres[t] for t in orden_t], fontsize=8.5, color=TINTA)
        ax.set_xticks(range(len(filas)))
        ax.set_xticklabels([f"{nombre_m[m]}\n{_nombre(e)}\n(total {t:.0f}{_t(' %', '%')})"
                            for (m, e), t in zip(filas, total)], fontsize=7.5, color=TINTA)
        ax.tick_params(length=0)
        for lado in ax.spines.values():
            lado.set_visible(False)
        barra = fig.colorbar(imagen, ax=ax, fraction=0.02, pad=0.01)
        barra.set_label(_t("% de la devianza nula", "% of null deviance"), color=TINTA_2, fontsize=8)
        barra.outline.set_visible(False)
        ax.set_title(_t("A. Devianza explicada única de cada término (lo que se pierde al quitarlo del modelo)",
                        "A. Unique deviance explained by each term (lost when it is dropped from the model)"),
                     loc="left", fontsize=10, color=TINTA)

        paneles = (("momento", _t("Día de muestreo (desde el primero)", "Sampling day (since the first)")),
                   ("estado_fenologico", _t("Días desde floración al muestreo", "Days from flowering to sampling")))
        for k, (termino, etiqueta) in enumerate(paneles):
            ax = fig.add_subplot(rejilla[1, k])
            for enfoque in config.ENFOQUES:
                sub = curvas[(curvas["modelo"] == modelo_detalle) & (curvas["enfoque"] == enfoque.clave)
                             & (curvas["termino"] == termino)]
                if sub.empty:
                    continue
                ax.fill_between(sub["x"], sub["ic95_inf"] * 100, sub["ic95_sup"] * 100, color=enfoque.color,
                                alpha=0.13, linewidth=0)
                ax.plot(sub["x"], sub["p_acierto"] * 100, color=enfoque.color, linewidth=2,
                        label=_nombre(enfoque.clave))
            ax.set_ylim(0, 100)
            ax.set_xlabel(etiqueta, color=TINTA_2)
            if k == 0:
                ax.set_ylabel(f"{_t('P(acierto)', 'P(correct)')}, {nombre_m[modelo_detalle]} (%)", color=TINTA_2)
                ax.legend(fontsize=7.5, frameon=False, labelcolor=TINTA, loc="upper left")
            ax.set_title(f"{'BC'[k]}. {nombres[termino]}", loc="left", fontsize=9.5, color=TINTA)
            ax.grid(color=COLOR_GRILLA, linewidth=0.5)
            ax.set_axisbelow(True)
            _estilizar_ejes(ax)

        ax = fig.add_subplot(rejilla[1, 2])
        sub = efectos[(efectos["modelo"] == modelo_detalle)
                      & efectos["termino"].isin(["grupo_funcional", "grupo_taxonomico", "tamano_genero"])]
        contrastes = list(dict.fromkeys(sub["contraste"]))
        for j, enfoque in enumerate(config.ENFOQUES):
            fila_e = sub[sub["enfoque"] == enfoque.clave].set_index("contraste")
            for i, c in enumerate(contrastes):
                if c not in fila_e.index:
                    continue
                y = i + (j - 1) * 0.25
                ax.plot([fila_e.loc[c, "ic95_inf_pp"], fila_e.loc[c, "ic95_sup_pp"]], [y, y], color=enfoque.color,
                        linewidth=1.3)
                ax.scatter(fila_e.loc[c, "efecto_pp"], y, s=22, color=enfoque.color, marker=enfoque.marcador,
                           edgecolors="white", linewidths=0.5, zorder=3)
        ax.axvline(0, color=COLOR_EJE, linewidth=0.8)
        ax.set_yticks(range(len(contrastes)))
        # el nivel de referencia va en el título; la etiqueta queda corta para no invadir el panel vecino
        ax.set_yticklabels([f"{_t('Nº accesiones del género', 'No. of accessions of the genus')}\n{c}"
                            if c.startswith("P75") else _traducir_contraste(c.split(" vs. ")[0])
                            for c in contrastes], fontsize=7.2, color=TINTA)
        ax.invert_yaxis()
        ax.set_xlabel(_t("Efecto en P(acierto), puntos porcentuales", "Effect on P(correct), percentage points"),
                      color=TINTA_2)
        ax.set_title(_t(f"D. Factores y tamaño del género ({nombre_m[modelo_detalle]})\n    referencia: arbustiva; "
                        "Caesalpinioideae + Cercidoideae",
                        f"D. Factors and genus size ({nombre_m[modelo_detalle]})\n    reference: shrub; "
                        "Caesalpinioideae + Cercidoideae"), loc="left", fontsize=9.5, color=TINTA)
        ax.grid(axis="x", color=COLOR_GRILLA, linewidth=0.5)
        ax.set_axisbelow(True)
        _estilizar_ejes(ax)
        _titulo_general(fig, _t("¿Qué hace que una accesión se clasifique bien? GAM logístico penalizado del "
                                "acierto (géneros con ≥ 5 accesiones; IC 95 % por bootstrap de géneros)",
                                "What makes an accession correctly classified? Penalized logistic GAM of accuracy "
                                "(genera with ≥ 5 accessions; 95% CI from genus bootstrap)"), fontsize=12, fontweight="bold",
                     color=TINTA, x=0.01, ha="left", y=0.995)
        guardar_figura(fig, ruta_base)


def figura_sensibilidad(tabla: pd.DataFrame, escenarios: dict[str, str], ruta_base: Path) -> None:
    """Análisis de sensibilidad: una columna por enfoque; filas = escenarios; punto = acierto (arriba) o acierto
    balanceado (abajo) con IC 95 %, color/forma por modelo. La línea discontinua de cada color es el escenario base de
    ese modelo; junto a cada punto, la diferencia frente a la base (pp) cuando es comparable (mismas accesiones).
    Los escenarios de respuesta distinta (tribu, grupo funcional) y los de genotipo no se comparan con la base de
    género: su marca gris es predecir siempre la clase más frecuente."""
    modelos_fig = [m for m in ("logistica", "plsda") if m in set(tabla["modelo"])]
    orden = [e for e in escenarios if e in set(tabla["escenario"])]
    metricas_fig = (("accuracy", "accuracy_ic95_inf", "accuracy_ic95_sup", "dif_accuracy_vs_base",
                     _t("Acierto (%)", "Accuracy (%)")),
                    ("balanced_accuracy", "balanced_ic95_inf", "balanced_ic95_sup", "dif_balanced_vs_base",
                     _t("Acierto balanceado (%)", "Balanced accuracy (%)")))
    desplazamiento = {"logistica": -0.17, "plsda": 0.17}
    nombre_m = {"logistica": _t("Logística multinomial", "Multinomial logistic"), "plsda": "PLS-DA"}
    with plt.rc_context(_RC):
        fig, ejes = plt.subplots(2, len(config.ENFOQUES), figsize=(15.5, 12.5), sharey=True)
        for fila_eje, (col, inf, sup, dif, etiqueta) in enumerate(metricas_fig):
            for k, enfoque in enumerate(config.ENFOQUES):
                ax = ejes[fila_eje, k]
                sub = tabla[tabla["enfoque"] == enfoque.clave]
                for modelo in modelos_fig:
                    color, forma = ESTILO_MODELO[modelo]
                    base = sub[(sub["modelo"] == modelo) & (sub["escenario"] == "base")]
                    if not base.empty:
                        ax.axvline(base[col].iloc[0] * 100, color=color, linestyle="--", linewidth=0.9, zorder=1)
                    for i, escenario in enumerate(orden):
                        f = sub[(sub["modelo"] == modelo) & (sub["escenario"] == escenario)]
                        if f.empty:
                            continue
                        f = f.iloc[0]
                        y = i + desplazamiento[modelo]
                        # la clase más frecuente es referencia del acierto global, no del balanceado (ahí sería 1/k)
                        if col == "accuracy" and (escenario.startswith("respuesta") or escenario.startswith("genotipo")):
                            ax.plot([f["linea_base_mayoritaria"] * 100] * 2, [y - 0.14, y + 0.14], color="#8a8a85",
                                    linewidth=2, zorder=1)
                        ax.plot([f[inf] * 100, f[sup] * 100], [y, y], color=color, linewidth=1.4, zorder=2)
                        ax.scatter(f[col] * 100, y, s=34, color=color, marker=forma, edgecolors="white",
                                   linewidths=0.7, zorder=3)
                        texto = f"{f[col] * 100:.1f}"
                        if dif in f and not pd.isna(f[dif]) and escenario != "base":
                            texto += f" ({f[dif] * 100:+.1f})"
                        ax.text(f[sup] * 100 + 1.2, y, texto, va="center", fontsize=6.3, color=TINTA_2)
                ax.set_xlim(0, 105)
                ax.set_yticks(range(len(orden)))
                ax.set_yticklabels([escenarios[e] for e in orden], fontsize=7.5, color=TINTA)
                ax.set_xlabel(etiqueta, color=TINTA_2)
                if fila_eje == 0:
                    ax.set_title(f"{'ABC'[k]}. {_nombre(enfoque.clave)}", loc="left", fontsize=10.5, color=TINTA)
                ax.grid(axis="x", color=COLOR_GRILLA, linewidth=0.5, zorder=0)
                ax.set_axisbelow(True)
                _estilizar_ejes(ax)
        ejes[0, 0].invert_yaxis()
        elementos = [Line2D([], [], color=ESTILO_MODELO[m][0], marker=ESTILO_MODELO[m][1], linestyle="-",
                            markersize=7, label=nombre_m[m]) for m in modelos_fig]
        elementos += [Line2D([], [], color=TINTA_2, linestyle="--", linewidth=0.9,
                             label=_t("Escenario base del modelo", "Model baseline scenario")),
                      Line2D([], [], color="#8a8a85", linewidth=2,
                             label=_t("Clase más frecuente (otra respuesta)", "Most frequent class (other response)"))]
        fig.legend(handles=elementos, loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=4, frameon=False,
                   fontsize=8.5, labelcolor=TINTA)
        _titulo_general(fig, _t("Sensibilidad de la clasificación del género a cada fuente de variación "
                                "(IC 95 % bootstrap; entre paréntesis, Δ frente a la base en pp)",
                                "Sensitivity of genus classification to each source of variation "
                                "(95% bootstrap CI; in parentheses, Δ vs. baseline in pp)"), fontsize=12, fontweight="bold",
                     color=TINTA, x=0.01, ha="left", y=1.0)
        fig.tight_layout(rect=(0, 0.025, 1, 0.985))
        guardar_figura(fig, ruta_base)


def figura_correccion_lote(tabla: pd.DataFrame, ruta_base: Path) -> None:
    """Agrupamiento sin corregir (barra clara) y corregido por la fecha (barra sólida), por enfoque: asociación con la
    fecha (V de Cramér), silueta, NMI con el género y acierto de la asignación 1 a 1 (con el percentil 95 del azar)."""
    paneles = (("cramers_v_fecha", "A. V de Cramér con la fecha de vuelo", "{:.2f}", None),
               ("silueta", "B. Silueta del agrupamiento", "{:.2f}", None),
               ("nmi_vs_genero", "C. NMI con el género", "{:.2f}", None),
               ("acierto_1a1", "D. Asignación 1 a 1 (k = 15), %", "{:.1f}", "acierto_azar_p95"))
    with plt.rc_context(_RC):
        fig, ejes = plt.subplots(1, 4, figsize=(15, 4.4))
        for ax, (col, titulo, fmt, azar) in zip(ejes, paneles):
            escala = 100 if col == "acierto_1a1" else 1
            for i, enfoque in enumerate(config.ENFOQUES):
                sub = tabla[tabla["enfoque"] == enfoque.clave].set_index("version")
                for j, (version, alfa) in enumerate((("sin_corregir", 0.38), ("corregido", 1.0))):
                    v = sub.loc[version, col] * escala
                    x = i + (j - 0.5) * 0.38
                    ax.bar(x, v, width=0.36, color=enfoque.color, alpha=alfa, zorder=2)
                    ax.text(x, v, fmt.format(v), ha="center", va="bottom", fontsize=7, color=TINTA_2)
                    if azar:
                        ax.plot([x - 0.17, x + 0.17], [sub.loc[version, azar] * 100] * 2, color=TINTA, linewidth=1.4,
                                zorder=3)
            ax.set_xticks(range(len(config.ENFOQUES)))
            ax.set_xticklabels([e.nombre_corto for e in config.ENFOQUES], fontsize=8.5, color=TINTA)
            ax.set_title(titulo, loc="left", fontsize=9.5, color=TINTA)
            ax.grid(axis="y", color=COLOR_GRILLA, linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)
            _estilizar_ejes(ax)
        elementos = [plt.Rectangle((0, 0), 1, 1, color="#76756f", alpha=0.38, label="Sin corregir"),
                     plt.Rectangle((0, 0), 1, 1, color="#76756f", label="Corregido por la fecha (lote)"),
                     Line2D([], [], color=TINTA, linewidth=1.4, label="Azar: percentil 95 (panel D)")]
        fig.legend(handles=elementos, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False,
                   fontsize=8.5, labelcolor=TINTA)
        fig.suptitle("Efecto de corregir la fecha de adquisición antes de agrupar (color = enfoque)", fontsize=12,
                     fontweight="bold", color=TINTA, x=0.01, ha="left", y=1.02)
        fig.tight_layout()
        guardar_figura(fig, ruta_base)


def figura_preprocesamiento(tabla: pd.DataFrame, ruta_base: Path) -> None:
    """A: acierto (sólido) y acierto balanceado (hueco) de PLS-DA y la logística con cada preprocesamiento NIRS.
    B: silueta del agrupamiento y NMI con el género."""
    nombres = list(tabla["nombre"])
    y = np.arange(len(nombres))
    with plt.rc_context(_RC):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.4, 3.9), sharey=True)
        for modelo, desplazamiento, etiqueta in (("logistica", -0.14, "Logística multinomial"), ("plsda", 0.14, "PLS-DA")):
            color, forma = ESTILO_MODELO[modelo]
            ac, bal = tabla[f"{modelo}_accuracy"] * 100, tabla[f"{modelo}_balanced_accuracy"] * 100
            ax_a.scatter(ac, y + desplazamiento, s=46, color=color, marker=forma, zorder=3, label=f"{etiqueta}: acierto")
            ax_a.scatter(bal, y + desplazamiento, s=46, facecolors="white", edgecolors=color, marker=forma, linewidths=1.3,
                         zorder=3, label=f"{etiqueta}: acierto balanceado")
            for v, yy in zip(ac, y + desplazamiento):
                ax_a.text(v + 1, yy, f"{v:.1f}", va="center", fontsize=7, color=TINTA_2)
        ax_a.set_xlim(0, 100)
        ax_a.set_xlabel("%", color=TINTA_2, labelpad=1)
        ax_a.set_title("A. Clasificación del género (CV anidada)", loc="left", fontsize=9.5, color=TINTA)
        ax_a.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
                    labelcolor=TINTA)
        for col, forma, etiqueta, color in (("silueta", "o", "Silueta", TINTA), ("nmi_vs_genero", "s", "NMI con el género",
                                                                                  "#76756f")):
            ax_b.scatter(tabla[col], y, s=46, marker=forma, color=color, zorder=3, label=etiqueta)
            for v, yy in zip(tabla[col], y):
                ax_b.text(v + 0.012, yy, f"{v:.3f}", va="center", fontsize=7, color=TINTA_2)
        ax_b.set_xlim(0, 0.6)
        ax_b.set_title("B. Agrupamiento no supervisado (k-means sobre PCA 95 %)", loc="left", fontsize=9.5, color=TINTA)
        ax_b.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
                    labelcolor=TINTA)
        for ax in (ax_a, ax_b):
            ax.set_yticks(y)
            ax.set_yticklabels(nombres, fontsize=8.5, color=TINTA)
            ax.grid(axis="x", color=COLOR_GRILLA, linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)
            _estilizar_ejes(ax)
        ax_a.invert_yaxis()
        fig.suptitle("NIRS: sensibilidad al preprocesamiento espectral", fontsize=12, fontweight="bold", color=TINTA,
                     x=0.01, ha="left", y=1.02)
        fig.tight_layout()
        guardar_figura(fig, ruta_base)


def figura_conjuntos(resumen: pd.DataFrame, ruta_base: Path) -> None:
    """Acierto medio ± DE entre folds en entrenamiento, validación y prueba, por modelo (un panel por enfoque). Los
    tres conjuntos son ordinales (del más optimista al reportado), así que usan una escala de un solo tono."""
    colores = {"entrenamiento": "#b7d3f6", "validacion": "#5598e7", "prueba": "#1c5cab"}
    etiquetas = {"entrenamiento": "Entrenamiento (80 %)", "validacion": "Validación (16 % × 5)", "prueba": "Prueba (20 %)"}
    modelos_orden = ("logistica", "plsda", "rf")
    nombre_m = {"logistica": "Logística", "plsda": "PLS-DA", "rf": "Random Forest"}
    with plt.rc_context(_RC):
        fig, ejes = plt.subplots(1, len(config.ENFOQUES), figsize=(14, 4.2), sharey=True)
        for ax, enfoque in zip(ejes, config.ENFOQUES):
            sub = resumen[resumen["enfoque"] == enfoque.clave].set_index(["modelo", "conjunto"])
            for i, modelo in enumerate(modelos_orden):
                for j, conjunto in enumerate(colores):
                    media = sub.loc[(modelo, conjunto), "accuracy_mean"] * 100
                    de = sub.loc[(modelo, conjunto), "accuracy_std"] * 100
                    x = i + (j - 1) * 0.27
                    ax.bar(x, media, width=0.25, color=colores[conjunto], zorder=2)
                    ax.errorbar(x, media, yerr=de, color=TINTA, linewidth=0.8, capsize=2, zorder=3)
                    ax.text(x, media + de + 1.5, f"{media:.0f}", ha="center", fontsize=7, color=TINTA_2)
            ax.set_xticks(range(len(modelos_orden)))
            ax.set_xticklabels([nombre_m[m] for m in modelos_orden], fontsize=8.5, color=TINTA)
            ax.set_ylim(0, 110)
            ax.set_title(enfoque.nombre_corto, loc="left", fontsize=10, color=TINTA)
            ax.grid(axis="y", color=COLOR_GRILLA, linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)
            _estilizar_ejes(ax)
        ejes[0].set_ylabel("Acierto (%), media ± DE de 5 folds", color=TINTA_2)
        elementos = [plt.Rectangle((0, 0), 1, 1, color=c, label=etiquetas[k]) for k, c in colores.items()]
        fig.legend(handles=elementos, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False,
                   fontsize=8.5, labelcolor=TINTA)
        fig.suptitle("Acierto en entrenamiento, validación y prueba (validación cruzada anidada 5 × 5)", fontsize=12,
                     fontweight="bold", color=TINTA, x=0.01, ha="left", y=1.02)
        fig.tight_layout()
        guardar_figura(fig, ruta_base)
