from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from . import config, metrics

INK, INK_2, COLOR_AXIS, COLOR_GRID = "#0b0b0b", "#52514e", "#b8b7b0", "#e4e3dd"
_RC = {"font.family": "serif", "font.serif": [config.SOURCE_FIGURES, "Times", "DejaVu Serif"],
       "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
       "font.size": 9, "axes.linewidth": 0.6, "axes.unicode_minus": True}
_SHAPES = ("o", "s", "^", "D")


def _t(spanish: str, english: str) -> str:
    return english if config.LANGUAGE_FIGURES == "en" else spanish


def by_language(spanish: dict, english: dict) -> dict:
    return english if config.LANGUAGE_FIGURES == "en" else spanish


def _title_general(fig: plt.Figure, text: str, **kwargs) -> None:
    if config.TITLE_GENERAL_FIGURES:
        fig.suptitle(text, **kwargs)


_name = config.name_approach


def style_per_genus(genera: Sequence[str]) -> dict[str, tuple[tuple, str]]:
    palette = list(plt.cm.tab20.colors) + list(plt.cm.tab20b.colors)
    return {g: (palette[i % len(palette)], _SHAPES[i % len(_SHAPES)]) for i, g in enumerate(sorted(genera))}


def save_figure(fig: plt.Figure, path_base: Path) -> None:
    fig.savefig(f"{path_base}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{path_base}.pdf", bbox_inches="tight")
    plt.close(fig)


def fmt_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _style_axes(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLOR_AXIS)
    ax.tick_params(colors=INK_2, labelsize=7.5, length=2.5, width=0.6, color=COLOR_AXIS)


def _draw_genera(ax: plt.Axes, df: pd.DataFrame, col_i: str, style: dict) -> None:
    for g, (color, shape) in style.items():
        sub = df[df[col_i] == g]
        if not sub.empty:
            ax.scatter(sub["cell"], sub["field_row"], s=30, color=color, marker=shape,
                       edgecolors="white", linewidths=0.4, zorder=2)
    unassigned = df[df[col_i] == metrics.UNASSIGNED]
    if not unassigned.empty:
        ax.scatter(unassigned["cell"], unassigned["field_row"], s=22, color="#8a8a85", marker="x",
                   linewidths=0.9, zorder=2)


def _paint_prediction(ax: plt.Axes, base: pd.DataFrame, predicted: pd.Series, style: dict) -> tuple[int, int]:
    df = base.join(predicted.rename("predicted"), how="inner")
    _draw_genera(ax, df, "predicted", style)
    errors = df[df["predicted"] != df["genus"]]
    ax.scatter(errors["cell"], errors["field_row"], s=80, facecolors="none", edgecolors="black",
               linewidths=0.9, zorder=3)
    return len(df) - len(errors), len(errors)


def _fit_axes_batch(axes: Sequence[plt.Axes]) -> None:
    for ax in axes:
        ax.set_aspect("equal", adjustable="box")
        ax.set_yticks(range(1, 13))
        ax.set_xticks(range(1, 40, 2))
        _style_axes(ax)
    axes[0].invert_yaxis()


def _handler_error() -> Line2D:
    return Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="black",
                  markeredgewidth=0.9, markersize=8, label="Misclassified (black ring)")


def _legend_genera(fig: plt.Figure, style: dict, x_center: float, n_cols: int) -> None:
    elements = [Line2D([0], [0], marker=shape, color="w", markerfacecolor=color, markersize=6, label=g)
                 for g, (color, shape) in style.items()]
    fig.legend(handles=elements, loc="lower center", bbox_to_anchor=(x_center, 0.004), ncol=n_cols, fontsize=7,
               title="Genus (same colour and shape in all panels)", title_fontsize=8, frameon=False,
               columnspacing=0.9, handletextpad=0.15, labelspacing=0.3, labelcolor=INK)


def figure_maps_genus(coordinates: pd.DataFrame, panels: Sequence[tuple[str, pd.Series]], style: dict,
                        title: str, path_base: Path, label_accuracy: str = "Accuracy") -> None:
    n_panels = len(panels) + 1
    height = 2.25 * n_panels + 2.1
    with plt.rc_context(_RC):
        fig = plt.figure(figsize=(9.0, height))
        gs = fig.add_gridspec(n_panels, 1, hspace=0.42, left=0.07, right=0.69,
                              top=1 - 0.6 / height, bottom=1.75 / height)
        ax_true = fig.add_subplot(gs[0])
        axes = [ax_true] + [fig.add_subplot(gs[i], sharex=ax_true, sharey=ax_true) for i in range(1, n_panels)]

        base = coordinates.dropna(subset=["genus"])
        _draw_genera(ax_true, base, "genus", style)
        ax_true.set_title("A. True genus (taxonomy)", loc="left", fontsize=9.5, color=INK)

        for ax, letter, (title_panel, predicted) in zip(axes[1:], "BCDEFGH", panels):
            hits, errors = _paint_prediction(ax, base, predicted, style)
            ax.set_title(f"{letter}. {title_panel}", loc="left", fontsize=9.5, color=INK)
            handlers = [
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#8a8a85", markersize=6,
                       label=f"{label_accuracy} (n={hits})"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="black",
                       markeredgewidth=0.9, markersize=8, label=f"Error (n={errors}, black ring)"),
            ]
            ax.legend(handles=handlers, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
                      fontsize=8, handletextpad=0.3, labelcolor=INK)

        _fit_axes_batch(axes)
        for ax in axes:
            ax.set_ylabel("Field_row", color=INK_2)
        for ax in axes[:-1]:
            ax.tick_params(labelbottom=False)
        axes[-1].set_xlabel("Cell", color=INK_2)
        _legend_genera(fig, style, x_center=0.45, n_cols=7)
        fig.suptitle(title, fontsize=12.5, fontweight="bold", color=INK, x=0.07, ha="left", y=0.997)
        save_figure(fig, path_base)


def figure_maps_genus_models(coordinates: pd.DataFrame, n_cols: Sequence[tuple[str, dict[str, pd.Series]]],
                                style: dict, title: str, path_base: Path) -> None:
    n_legend_cols, n_rows = len(n_cols), len(config.APPROACHES)
    m_sup, h_true, h_headers, h_row, h_sep, m_inf = 0.75, 1.85, 0.95, 1.85, 0.55, 1.95
    width = 6.6 * n_legend_cols
    height = m_sup + h_true + h_headers + h_row * n_rows + h_sep * (n_rows - 1) + m_inf
    with plt.rc_context(_RC):
        fig = plt.figure(figsize=(width, height))
        margins = {"left": 0.055, "right": 0.985}
        gs_true = fig.add_gridspec(1, 1, top=1 - m_sup / height, bottom=1 - (m_sup + h_true) / height, **margins)
        gs = fig.add_gridspec(n_rows, n_legend_cols, hspace=h_sep / h_row, wspace=0.10,
                              top=1 - (m_sup + h_true + h_headers) / height, bottom=m_inf / height, **margins)
        ax_true = fig.add_subplot(gs_true[0, 0])
        base = coordinates.dropna(subset=["genus"])
        _draw_genera(ax_true, base, "genus", style)
        ax_true.set_title("A. True genus (taxonomy), common to all models", loc="left", fontsize=9.5,
                          color=INK)
        ax_true.legend(handles=[_handler_error()], loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
                       fontsize=8, handletextpad=0.3, labelcolor=INK)

        letters = iter("BCDEFGHIJKLM")
        axes = [ax_true]
        for i, approach in enumerate(config.APPROACHES, start=1):
            for j, (name_model, per_approach) in enumerate(n_cols):
                ax = fig.add_subplot(gs[i - 1, j], sharex=ax_true, sharey=ax_true)
                hits, errors = _paint_prediction(ax, base, per_approach[approach.key], style)
                ax.set_title(f"{next(letters)}. {approach.name_short}: {hits} hits, {errors} errors",
                             loc="left", fontsize=9, color=INK)
                if i == 1:
                    ax.annotate(name_model, xy=(0.5, 1.24), xycoords="axes fraction", ha="center", va="bottom",
                                fontsize=10.5, fontweight="bold", color=INK)
                axes.append(ax)

        _fit_axes_batch(axes)
        for ax in axes:
            ax.set_ylabel("Field_row", color=INK_2)
        for ax in axes[1:]:
            if ax.get_subplotspec().colspan.start > 0:
                ax.tick_params(labelleft=False)
                ax.set_ylabel("")
            if ax.get_subplotspec().rowspan.start < n_rows - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Cell", color=INK_2)
        ax_true.tick_params(labelbottom=False)
        _legend_genera(fig, style, x_center=0.5, n_cols=9)
        fig.suptitle(title, fontsize=12.5, fontweight="bold", color=INK, x=0.055, ha="left", y=0.997)
        save_figure(fig, path_base)


def figure_k_selection(tables_k: dict[str, pd.DataFrame], k_chosen: dict[str, int], path_base: Path) -> None:
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(2, len(tables_k), figsize=(9.6, 5.4), sharex=True)
        for j, approach in enumerate(config.APPROACHES):
            table = tables_k[approach.key]
            for i, (col_i, label) in enumerate((("silhouette", _t("Mean silhouette", "Mean silhouette")), ("wcss", "WCSS"))):
                ax = axes[i, j]
                ax.axvspan(1.6, config.K_MAX_ANALYSIS + 0.4, color=COLOR_GRID, alpha=0.55, zorder=0)
                ax.plot(table["k"], table[col_i], color=approach.color, linewidth=1.4, marker=approach.marker,
                        markersize=5, markerfacecolor="white", zorder=2)
                chosen = table[table["k"] == k_chosen[approach.key]]
                ax.plot(chosen["k"], chosen[col_i], linestyle="none", marker=approach.marker, markersize=7,
                        color=approach.color, zorder=3)
                ax.set_xticks(table["k"])
                _style_axes(ax)
                if j == 0:
                    ax.set_ylabel(label, color=INK_2)
                if i == 0:
                    ax.set_title(f"{'ABC'[j]}. {_name(approach.key)} (k* = {k_chosen[approach.key]})", fontsize=9.5,
                                 color=INK, loc="left")
            axes[1, j].set_xlabel("k", color=INK_2)
        fig.text(0.01, -0.02, _t(f"Shaded area: range used to select k* (2..{config.K_MAX_ANALYSIS}). "
                                 f"Filled marker: selected k* (highest silhouette).",
                                 f"Shaded area: range used to select k* (2–{config.K_MAX_ANALYSIS}). "
                                 f"Filled marker: selected k* (highest silhouette)."), fontsize=7, color=INK_2)
        fig.tight_layout()
        save_figure(fig, path_base)


def figure_recall(table: pd.DataFrame, series: Sequence[config.Approach], title: str, path_base: Path,
                  column_prefix: str = "recall_") -> None:
    order = table.sort_values(["n_accessions", "genus"], ascending=[False, True]).reset_index(drop=True)
    y = np.arange(len(order))[::-1]
    shifts = np.linspace(0.24, -0.24, len(series))
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(7.2, 9.0))
        for curve, dy in zip(series, shifts):
            ax.scatter(order[f"{column_prefix}{curve.key}"] * 100, y + dy, s=34, color=curve.color,
                       marker=curve.marker, edgecolors="white", linewidths=0.4, zorder=3, label=curve.name_short)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{g} (n={n})" for g, n in zip(order["genus"], order["n_accessions"])],
                           fontsize=7.5, color=INK)
        ax.set_xlim(-3, 103)
        ax.set_ylim(-0.8, len(order) - 0.2)
        ax.set_xlabel("Accessions of the genus classified correctly (%)", color=INK_2)
        ax.grid(axis="x", color=COLOR_GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        _style_axes(ax)
        ax.tick_params(axis="y", length=0)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(series), frameon=False, fontsize=8.5,
                  labelcolor=INK)
        fig.suptitle(title, fontsize=11.5, fontweight="bold", color=INK, x=0.02, ha="left", y=1.0)
        fig.tight_layout()
        save_figure(fig, path_base)


def figure_comparison(summary: pd.DataFrame, methods: Sequence[tuple[str, str]], recall_genera: pd.DataFrame,
                       columnas_heatmap: Sequence[tuple[str, str]], path_base: Path) -> None:
    with plt.rc_context(_RC):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.6, 6.6), gridspec_kw={"width_ratios": [1, 1.3]})

        y_base = np.arange(len(methods))[::-1]
        shifts = np.linspace(0.24, -0.24, len(config.APPROACHES))
        for approach, dy in zip(config.APPROACHES, shifts):
            for (key, _), yy in zip(methods, y_base):
                row = summary[(summary["method"] == key) & (summary["approach"] == approach.key)]
                if row.empty:
                    continue
                ax_a.scatter(row["accuracy"].iloc[0] * 100, yy + dy, s=52, color=approach.color,
                             marker=approach.marker, edgecolors="white", linewidths=0.5, zorder=3)
                null = row.get("accuracy_null_p95")
                if null is not None and pd.notna(null.iloc[0]):
                    ax_a.scatter(null.iloc[0] * 100, yy + dy, s=60, color="black", marker="|", linewidths=1.3, zorder=4)
        base = float(summary["baseline_majority"].iloc[0]) * 100
        ax_a.axvline(base, color="#8a8a85", linestyle="--", linewidth=0.9, zorder=1)
        ax_a.set_yticks(y_base)
        ax_a.set_yticklabels([label for _, label in methods], fontsize=8.5, color=INK)
        ax_a.set_xlim(0, 100)
        ax_a.set_ylim(-0.7, len(methods) - 0.3)
        ax_a.set_xlabel("Accessions whose genus is recovered correctly (%)", color=INK_2)
        ax_a.set_title("A. Overall accuracy", loc="left", fontsize=10, color=INK)
        ax_a.grid(axis="x", color=COLOR_GRID, linewidth=0.6, zorder=0)
        ax_a.set_axisbelow(True)
        _style_axes(ax_a)
        ax_a.tick_params(axis="y", length=0)
        handlers = [Line2D([0], [0], marker=e.marker, color="w", markerfacecolor=e.color, markersize=7,
                              label=e.name_short) for e in config.APPROACHES]
        handlers += [Line2D([0], [0], color="#8a8a85", linestyle="--", linewidth=0.9,
                               label=f"Always the most frequent genus ({base:.1f} %)"),
                        Line2D([0], [0], color="black", marker="|", linestyle="none", markersize=9,
                               label="Chance p95, permutation (%)")]
        ax_a.legend(handles=handlers, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False,
                    fontsize=7.5, labelcolor=INK)

        matrix = np.column_stack([recall_genera[f"{m}|{e}"].to_numpy() for m, e in columnas_heatmap]) * 100
        image = ax_b.imshow(matrix, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax_b.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center", fontsize=7,
                          color="white" if matrix[i, j] > 60 else INK)
        ax_b.set_yticks(range(len(recall_genera)))
        ax_b.set_yticklabels([f"{g} (n={n})" for g, n in zip(recall_genera.index, recall_genera["n_accessions"])],
                             fontsize=7.5, color=INK)
        names_short = {e.key: e.name_short for e in config.APPROACHES}
        ax_b.set_xticks(range(len(columnas_heatmap)))
        ax_b.set_xticklabels([names_short[e] for _, e in columnas_heatmap], rotation=40, ha="right",
                             fontsize=7.5, color=INK)
        labels_method = dict(methods)
        methods_in_order = list(dict.fromkeys(m for m, _ in columnas_heatmap))
        for m in methods_in_order:
            n_cols = [j for j, (mm, _) in enumerate(columnas_heatmap) if mm == m]
            ax_b.text(np.mean(n_cols), -0.9, labels_method[m], ha="center", va="bottom", fontsize=8, color=INK)
            if n_cols[0] > 0:
                ax_b.axvline(n_cols[0] - 0.5, color="white", linewidth=3)
        ax_b.set_title("B. Accuracy per genus (%)", loc="left", fontsize=10, color=INK, pad=46)
        for side in ax_b.spines.values():
            side.set_visible(False)
        ax_b.tick_params(length=0)
        fig.colorbar(image, ax=ax_b, fraction=0.03, pad=0.02).ax.tick_params(labelsize=7, colors=INK_2)
        fig.suptitle("Correspondence with genus: unsupervised vs. supervised",
                     fontsize=12.5, fontweight="bold", color=INK, x=0.01, ha="left", y=1.0)
        fig.tight_layout()
        save_figure(fig, path_base)


def _box_with_points(ax: plt.Axes, values: np.ndarray, position: int, color: str, seed: int = 0) -> None:
    generator = np.random.default_rng(seed + position)
    ax.scatter(position + generator.uniform(-0.18, 0.18, len(values)), values, s=7, color=color, alpha=0.30,
               linewidths=0, zorder=2)
    ax.boxplot(values, positions=[position], widths=0.5, showfliers=False, patch_artist=True, zorder=3,
               boxprops={"facecolor": "none", "edgecolor": INK_2, "linewidth": 1.0},
               whiskerprops={"color": INK_2, "linewidth": 1.0}, capprops={"color": INK_2, "linewidth": 1.0},
               medianprops={"color": INK, "linewidth": 1.8})


def figure_robustness(aris: dict[str, np.ndarray], silhouettes: dict[str, np.ndarray], persistence: pd.DataFrame,
                    path_base: Path) -> None:
    names = [_name(e.key) for e in config.APPROACHES]
    with plt.rc_context(_RC):
        fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(14.6, 5.8), gridspec_kw={"width_ratios": [1, 1, 1.55]})
        for j, approach in enumerate(config.APPROACHES):
            _box_with_points(ax_a, aris[approach.key], j, approach.color)
            _box_with_points(ax_b, silhouettes[approach.key], j, approach.color)
            ax_a.text(j, 1.045, f"{np.median(aris[approach.key]):.3f}", ha="center", va="bottom", fontsize=8.5,
                      fontweight="bold", color=INK)
            ax_b.text(j, 1.03, f"{100 * np.mean(silhouettes[approach.key] < 0):.1f}{_t(' %', '%')} < 0", ha="center",
                      va="bottom", fontsize=8.5, fontweight="bold", color=INK)
        ax_a.set_ylim(-0.05, 1.12)
        ax_a.set_ylabel(_t("ARI (resample vs. reference partition)", "ARI (resample vs. reference partition)"),
                        color=INK_2)
        n_iterations = len(next(iter(aris.values())))
        ax_a.set_title(_t(f"A. Bootstrap stability ({n_iterations} iterations)\nmedian above each box",
                          f"A. Bootstrap stability ({n_iterations} iterations)\nmedian above each box"),
                       loc="left", fontsize=9.5, color=INK)
        ax_b.axhline(0, color="#8a8a85", linestyle="--", linewidth=0.9, zorder=1)
        ax_b.set_ylim(-1.0, 1.15)
        ax_b.set_ylabel(_t("Individual silhouette", "Individual silhouette"), color=INK_2)
        ax_b.set_title(_t("B. Ambiguous assignment\n% of accessions with negative silhouette",
                          "B. Ambiguous assignment\n% of accessions with negative silhouette"), loc="left",
                       fontsize=9.5, color=INK)
        for ax in (ax_a, ax_b):
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, color=INK_2)
            ax.set_xlim(-0.6, len(names) - 0.4)
            ax.grid(axis="y", color=COLOR_GRID, linewidth=0.6, zorder=0)
            ax.set_axisbelow(True)
            _style_axes(ax)

        order = {e.key: i for i, e in enumerate(config.APPROACHES)}
        p = persistence.assign(_o=persistence["approach"].map(order)).sort_values(
            ["_o", "pct_iterations_significant"], ascending=[True, False]).reset_index(drop=True)
        y = np.arange(len(p))[::-1]
        colors = [config.APPROACH_PER_KEY[c].color for c in p["approach"]]
        ax_c.barh(y, p["pct_iterations_significant"], color=colors, height=0.72, zorder=2)
        for yy, pct in zip(y, p["pct_iterations_significant"]):
            ax_c.text(pct + 1.2, yy, f"{pct:.0f}{_t(' %', '%')}", va="center", fontsize=7.5, color=INK)
        ax_c.set_yticks(y)
        ax_c.set_yticklabels([f"{_name(e)} · C{c} · $\\it{{{g}}}$ ({n}/{N})"
                              for e, c, g, n, N in zip(p["approach"], p["cluster"], p["genus"], p["n_cluster"],
                                                       p["N_total"])], fontsize=7.5, color=INK)
        ax_c.set_xlim(0, 112)
        ax_c.set_xlabel(_t("Resamples in which the pair is significant again (%)",
                           "Resamples in which the pair is significant again (%)"), color=INK_2)
        ax_c.set_title(_t("C. Persistence of enriched genera\n(cluster · genus · accessions in cluster / total)",
                          "C. Persistence of enriched genera\n(cluster · genus · accessions in cluster / total)"),
                       loc="left", fontsize=9.5, color=INK)
        ax_c.grid(axis="x", color=COLOR_GRID, linewidth=0.6, zorder=0)
        ax_c.set_axisbelow(True)
        _style_axes(ax_c)
        ax_c.tick_params(axis="y", length=0)
        fig.text(0.01, -0.03, _t("Bootstrap with replacement; ARI and enrichment are computed on the distinct accessions "
                                 "of each resample (~63% of the collection), so persistence is "
                                 "a conservative estimate.",
                                 "Bootstrap with replacement; ARI and enrichment are computed on the distinct accessions "
                                 "of each resample (~63% of the collection), so persistence is a conservative estimate."),
                 fontsize=7, color=INK_2)
        fig.tight_layout()
        save_figure(fig, path_base)


def figure_cluster_date(contingencies: dict[str, tuple[pd.DataFrame, float]], path_base: Path) -> None:
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, len(config.APPROACHES), figsize=(13.4, 3.9))
        for ax, approach in zip(axes, config.APPROACHES):
            table, v = contingencies[approach.key]
            proportion = table.div(table.sum(axis=1), axis=0).to_numpy() * 100
            ax.imshow(proportion, cmap="Blues", vmin=0, vmax=100, aspect="auto")
            for i in range(table.shape[0]):
                for j in range(table.shape[1]):
                    ax.text(j, i, f"{int(table.iat[i, j])}", ha="center", va="center", fontsize=9,
                            color="white" if proportion[i, j] > 55 else INK)
            ax.set_xticks(range(table.shape[1]))
            ax.set_xticklabels([str(c) for c in table.columns], rotation=30, ha="right", fontsize=8, color=INK)
            ax.set_yticks(range(table.shape[0]))
            ax.set_yticklabels([f"{_t('Cluster', 'Cluster')} {c}" for c in table.index], fontsize=8.5, color=INK)
            letter = "ABC"[config.APPROACHES.index(approach)]
            ax.set_title(f"{letter}. {_name(approach.key)}  ({_t('Cramér’s V', 'Cramér’s V')} = {v:.2f})",
                         loc="left", fontsize=9.5, color=INK)
            for side in ax.spines.values():
                side.set_visible(False)
            ax.tick_params(length=0)
        fig.text(0.01, -0.04, _t("Colour: % of each cluster’s accessions in each assigned flight date; number: "
                                 "accessions. Bias-corrected Cramér’s V (0 = independent, 1 = cluster and date "
                                 "coincide).",
                                 "Colour: % of each cluster’s accessions in each assigned flight date; number: accessions. "
                                 "Bias-corrected Cramér’s V (0 = independent, 1 = cluster and date coincide)."),
                 fontsize=7, color=INK_2)
        fig.tight_layout()
        save_figure(fig, path_base)


def figure_phylogeny_vs_spectrum(pairs: pd.DataFrame, mantel: pd.DataFrame, errors: pd.DataFrame, subset: str,
                                 path_base: Path) -> None:
    generator = np.random.default_rng(config.SEED)
    gray_light, gray_mid = "#b8b7b0", "#76756f"
    with plt.rc_context(_RC):
        fig = plt.figure(figsize=(13.4, 8.6))
        layout = fig.add_gridspec(2, len(config.APPROACHES), height_ratios=[1.15, 1], hspace=0.42, wspace=0.22)
        for col_i, approach in enumerate(config.APPROACHES):
            ax = fig.add_subplot(layout[0, col_i])
            table = pairs[(pairs["approach"] == approach.key) & (pairs["subset"] == subset)]
            desmodieae = ((table["genus_a"].map(_tribe_of) == "Desmodieae")
                          & (table["genus_b"].map(_tribe_of) == "Desmodieae"))
            x = table["d_phylogenetic_Ma"] + generator.uniform(-2.0, 2.0, len(table))
            groups = ((~desmodieae & ~table["same_subfamily"], gray_mid, "D", 16,
                       _t("Different subfamily", "Different subfamily")),
                      (~desmodieae & table["same_subfamily"], gray_light, "o", 16,
                       _t("Same subfamily", "Same subfamily")),
                      (desmodieae, approach.color, approach.marker, 40,
                       _t("Both in Desmodieae", "Both in $\\it{Desmodieae}$")))
            for filt, color, shape, size, label in groups:
                ax.scatter(x[filt], table.loc[filt, "d_spectral"], s=size, color=color, marker=shape,
                           edgecolors="white", linewidths=0.5, zorder=3 if color == approach.color else 2,
                           label=label)
            row = mantel[(mantel["approach"] == approach.key) & (mantel["subset"] == subset)].iloc[0]
            ax.set_title(f"{'ABC'[col_i]}. {_name(approach.key)} ({int(row['n_genera'])} "
                         f"{_t('genera', 'genera')}, {int(row['n_pairs'])} {_t('pairs', 'pairs')})\n"
                         f"Mantel (Spearman) $r$ = {row['r_mantel']:.2f}, $p$ = {row['p_mantel']:.3f}\n"
                         f"{_t('Partial Mantel | flight date', 'Partial Mantel | flight date')} "
                         f"$r$ = {row['r_mantel_partial_date']:.2f}, $p$ = {row['p_mantel_partial_date']:.3f}",
                         loc="left", fontsize=8.5, color=INK)
            ax.set_xlabel(_t("Phylogenetic distance (Ma, patristic)", "Phylogenetic distance (Ma, patristic)"),
                          color=INK_2)
            if col_i == 0:
                ax.set_ylabel(_t("Spectral distance between centroids (PCA)",
                                 "Spectral distance between centroids (PCA)"), color=INK_2)
            ax.legend(loc="upper left", fontsize=7, frameon=False, handletextpad=0.2, labelcolor=INK)
            ax.grid(color=COLOR_GRID, linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)
            _style_axes(ax)

        ax = fig.add_subplot(layout[1, :])
        if not errors.empty:
            names_method = {"unsupervised": _t("Unsupervised (one-to-one)", "Unsupervised (one-to-one)"),
                              "plsda": "PLS-DA", "rf": "Random Forest"}
            rows = list(errors.itertuples(index=False))
            for i, row in enumerate(rows):
                approach = config.APPROACH_PER_KEY[row.approach]
                ax.plot([row.null_p05_Ma, row.null_p95_Ma], [i, i], color=gray_light, linewidth=5,
                        solid_capstyle="round", zorder=1)
                ax.scatter(row.d_phylo_mean_errors_Ma, i, s=46, color=approach.color, marker=approach.marker,
                           edgecolors="white", linewidths=0.6, zorder=3)
                ax.text(max(row.null_p95_Ma, row.d_phylo_mean_errors_Ma) + 1.5, i,
                        f"$p$ = {row.p_errors_closer:.3f} · "
                        f"{_t('same tribe', 'same tribe')} {row.prop_errors_same_tribe:.0%} "
                        f"({_t('chance', 'chance')} {row.prop_same_tribe_null:.0%}) · "
                        f"{row.n_errors} {_t('errors', 'errors')}",
                        va="center", fontsize=7.2, color=INK_2)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([f"{names_method.get(f.method, f.method)} · "
                                f"{_name(f.approach)}" for f in rows],
                               fontsize=8, color=INK)
            ax.invert_yaxis()
            left = min(errors["d_phylo_mean_errors_Ma"].min(), errors["null_p05_Ma"].min())
            right = max(errors["d_phylo_mean_errors_Ma"].max(), errors["null_p95_Ma"].max())
            ax.set_xlim(left - 5, right + 62)
            elements = [Line2D([], [], color=gray_light, linewidth=5,
                                label=_t("Permutation null (5–95%)", "Permutation null (5–95%)"))]
            elements += [Line2D([], [], color=e.color, marker=e.marker, linestyle="", markersize=7,
                                 label=f"{_t('Observed errors', 'Observed errors')} · {_name(e.key)}")
                          for e in config.APPROACHES]
            ax.legend(handles=elements, loc="lower right", fontsize=7.2, frameon=False, labelcolor=INK)
        ax.set_xlabel(_t("Mean phylogenetic distance between true and predicted genus in errors (Ma)",
                         "Mean phylogenetic distance between true and predicted genus in errors (Ma)"),
                      color=INK_2)
        ax.set_title(_t("D. Misclassifications: do they fall between related genera? (left of the null = errors "
                        "phylogenetically closer than expected by chance)",
                        "D. Misclassifications: do they fall between related genera? (left of the null = errors "
                        "phylogenetically closer than expected by chance)"), loc="left", fontsize=9, color=INK)
        ax.grid(axis="x", color=COLOR_GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        _style_axes(ax)
        _title_general(fig, _t("Phylogenetic vs. spectral distance between genera",
                                "Phylogenetic vs. spectral distance between genera"), fontsize=12.5,
                     fontweight="bold", color=INK, x=0.07, ha="left", y=0.995)
        save_figure(fig, path_base)


def _tribe_of(genus: str) -> str:
    from .phylogeny import CLASSIFICATION
    return CLASSIFICATION["tribe"].get(genus, "")


def figure_confusion_matrices(panels: dict[str, tuple[pd.DataFrame, float]], tribe: pd.Series,
                              n_per_genus: pd.Series, method: str, path_base: Path) -> None:
    names = {"plsda": _t("PLS-DA (nested cross-validation)", "PLS-DA (nested cross-validation)"),
               "rf": _t("Random Forest (cross-validation)", "Random Forest (cross-validation)")}
    mapping = plt.cm.Blues.copy()
    mapping.set_bad("white")
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, len(panels), figsize=(7.4 * len(panels) + 1.2, 7.9))
        axes = np.atleast_1d(axes)
        for i, (ax, (approach_key, (matrix, accuracy))) in enumerate(zip(axes, panels.items())):
            values = matrix.to_numpy(dtype=float)
            genera = list(matrix.index)
            image = ax.imshow(np.ma.masked_where(~(values > 0), values), cmap=mapping, vmin=0, vmax=100,
                               interpolation="nearest")
            for row, col_i in zip(*np.nonzero(values > 0)):
                v = values[row, col_i]
                ax.text(col_i, row, f"{v:.0f}", ha="center", va="center", fontsize=4.3,
                        color="white" if v >= 55 else INK)
            start = 0
            for j in range(1, len(genera) + 1):
                if j == len(genera) or tribe.get(genera[j]) != tribe.get(genera[start]):
                    if j - start >= 2:
                        ax.add_patch(plt.Rectangle((start - 0.5, start - 0.5), j - start, j - start,
                                                   fill=False, edgecolor=INK, linewidth=0.9, zorder=3))
                        ax.text(j - 0.3, start - 0.7, tribe.get(genera[start]), fontsize=6, color=INK_2,
                                ha="left", va="bottom", style="italic")
                    start = j
            labels = [f"{g} ({int(n_per_genus.get(g, 0))})" for g in genera]
            ax.set_xticks(range(len(genera)))
            ax.set_xticklabels(genera, rotation=90, fontsize=6, style="italic", color=INK)
            ax.set_yticks(range(len(genera)))
            ax.set_yticklabels(labels if i == 0 else [], fontsize=6, style="italic", color=INK)
            ax.set_xticks(np.arange(-0.5, len(genera)), minor=True)
            ax.set_yticks(np.arange(-0.5, len(genera)), minor=True)
            ax.grid(which="minor", color=COLOR_GRID, linewidth=0.3)
            ax.tick_params(which="both", length=0)
            for side in ax.spines.values():
                side.set_color(COLOR_AXIS)
                side.set_linewidth(0.6)
            diagonal = np.diag(values)
            approach = config.APPROACH_PER_KEY[approach_key]
            prefix = f"{'ABC'[i]}. " if len(panels) > 1 else ""
            ax.set_title(_t(f"{prefix}{_name(approach_key)}: overall accuracy {accuracy:.1%}\n"
                            f"mean of the diagonal (balanced accuracy) {np.nanmean(diagonal):.1f} %",
                            f"{prefix}{_name(approach_key)}: overall accuracy {accuracy:.1%}\n"
                            f"mean of the diagonal (balanced accuracy) {np.nanmean(diagonal):.1f}%"),
                         loc="left", fontsize=9.5, color=INK)
            ax.set_xlabel(_t("Predicted genus (test)", "Predicted genus (test)"), color=INK_2)
            if i == 0:
                ax.set_ylabel(_t("True genus (reference) and no. of accessions",
                                 "True genus (reference) and no. of accessions"), color=INK_2)
        bar = fig.colorbar(image, ax=list(axes), fraction=0.012 if len(panels) > 1 else 0.035, pad=0.01)
        bar.set_label(_t("% of accessions of the true genus", "% of accessions of the true genus"),
                        color=INK_2)
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=7, colors=INK_2)
        _title_general(fig, _t(f"Confusion matrices of {names.get(method, method)}: genera in phylogenetic order "
                                f"(boxes = tribes)",
                                f"Confusion matrices of {names.get(method, method)}: genera in phylogenetic order "
                                f"(boxes = tribes)"), fontsize=12.5, fontweight="bold", color=INK, x=0.02, ha="left",
                     y=0.93)
        save_figure(fig, path_base)


STYLE_MODEL = {"logistic": ("#8a4fd1", "o"), "plsda": ("#c28a00", "s"), "rf": ("#d1497b", "D")}


def figure_baseline_logistic(metrics_table: pd.DataFrame, comparison: pd.DataFrame, names: dict[str, str],
                                path_base: Path) -> None:
    shift = {"logistic": -0.24, "plsda": 0.0, "rf": 0.24}
    panels = (("accuracy", "accuracy_ic95_inf", "accuracy_ic95_sup", "A. Overall accuracy (%)", "diff_accuracy"),
               ("balanced_accuracy", "balanced_ic95_inf", "balanced_ic95_sup",
                "B. Balanced accuracy (%, mean of per-genus accuracy)", "diff_balanced_accuracy"))
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9), sharey=True)
        for ax, (col, inf, sup, title, diff) in zip(axes, panels):
            for i, approach in enumerate(config.APPROACHES):
                sub = metrics_table[metrics_table["approach"] == approach.key].set_index("model")
                if col == "accuracy":
                    base = sub["baseline_majority"].iloc[0] * 100
                    ax.plot([base, base], [i - 0.38, i + 0.38], color="#8a8a85", linewidth=2.2, zorder=1)
                for model, (color, shape) in STYLE_MODEL.items():
                    if model not in sub.index:
                        continue
                    y = i + shift[model]
                    value, low, height = sub.loc[model, [col, inf, sup]] * 100
                    ax.plot([low, height], [y, y], color=color, linewidth=1.6, zorder=2)
                    ax.scatter(value, y, s=46, color=color, marker=shape, edgecolors="white", linewidths=0.8, zorder=3)
                    text = f"{value:.1f}"
                    if model != "logistic":
                        c = comparison[(comparison["approach"] == approach.key) & (comparison["model"] == model)]
                        if not c.empty:
                            p = c["p_mcnemar_holm"].iloc[0]
                            text += f"  (Δ {c[diff].iloc[0] * 100:+.1f}" + (f"; {fmt_p(p)})" if col == "accuracy" else ")")
                    ax.text(height + 1.0, y, text, va="center", fontsize=7, color=INK_2)
            ax.set_yticks(range(len(config.APPROACHES)))
            ax.set_yticklabels([e.name_short for e in config.APPROACHES], fontsize=9, color=INK)
            ax.set_xlim(0, 100)
            ax.set_title(title, loc="left", fontsize=9.5, color=INK)
            ax.grid(axis="x", color=COLOR_GRID, linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)
            _style_axes(ax)
        axes[0].invert_yaxis()
        elements = [Line2D([], [], color=c, marker=f, linestyle="-", markersize=7, label=names[m])
                     for m, (c, f) in STYLE_MODEL.items()]
        elements.append(Line2D([], [], color="#8a8a85", linewidth=2.2, label="Baseline: most frequent genus"))
        fig.legend(handles=elements, loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=4, frameon=False,
                   fontsize=8.5, labelcolor=INK)
        fig.suptitle("Traditional baseline (multinomial logistic) vs. PLS-DA and Random Forest — same folds, "
                     "95% bootstrap CI; Δ = model − logistic", fontsize=11, fontweight="bold", color=INK,
                     x=0.01, ha="left", y=1.0)
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        save_figure(fig, path_base)


def _bars_per_approach(ax: plt.Axes, table: pd.DataFrame, rows: Sequence[str], labels: Sequence[str],
                        col_i: str, inf: str | None = None, sup: str | None = None) -> None:
    height = 0.26
    for j, approach in enumerate(config.APPROACHES):
        sub = table[table["approach"] == approach.key].set_index("key")
        for i, row in enumerate(rows):
            if row not in sub.index or pd.isna(sub.loc[row, col_i]):
                continue
            y = i + (j - 1) * height
            v = sub.loc[row, col_i] * 100
            ax.barh(y, v, height=height * 0.9, color=approach.color, zorder=2)
            extreme = max(v, 0)
            if inf is not None and not pd.isna(sub.loc[row, inf]):
                ax.plot([sub.loc[row, inf] * 100, sub.loc[row, sup] * 100], [y, y], color=INK, linewidth=0.8,
                        zorder=3)
                extreme = max(extreme, sub.loc[row, sup] * 100)
            ax.text(extreme + 0.6, y, f"{v:.1f}", va="center", fontsize=6.5, color=INK_2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.axvline(0, color=COLOR_AXIS, linewidth=0.6)
    ax.grid(axis="x", color=COLOR_GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    _style_axes(ax)


def figure_variation_sources(partition: pd.DataFrame, multinomial: pd.DataFrame, plot: pd.DataFrame,
                             unique_multinomial: pd.DataFrame, names: dict[str, str], path_base: Path) -> None:
    extra = {"shared": _t("Shared (confounded)", "Shared (confounded)"),
             "total": _t("Total explained", "Total explained")}
    residual = _t("Residual (between replicates)", "Residual (between replicates)")
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(2, 2, figsize=(13.4, 10.2))

        ax = axes[0, 0]
        base = partition[partition["functional_group_as"] == "plant type"].rename(columns={"block": "key"})
        rows = ["timing", "phenology", "functional_group", "taxonomy", "shared", "total"]
        _bars_per_approach(ax, base, rows, [extra.get(f, names.get(f, f)) for f in rows], "r2_adjusted_unique")
        ax.set_xlabel(_t("Spectral variance (adjusted R², %): unique fraction of each source",
                         "Spectral variance (adjusted R², %): unique fraction of each source"), color=INK_2)
        ax.set_title(_t("A. Partitioning of spectral variance per accession",
                        "A. Partitioning of spectral variance per accession"), loc="left", fontsize=10, color=INK)

        ax = axes[0, 1]
        order = plot[plot["order"] == "timing_first"]
        other = plot[plot["order"] == "genotype_first"].set_index("block")
        blocks = list(order["block"])
        values = order["omega2"].to_numpy() * 100
        color_uav = config.APPROACH_PER_KEY["uav"].color
        ax.barh(range(len(blocks)), values, height=0.6, color=color_uav, zorder=2)
        for i, (b, v) in enumerate(zip(blocks, values)):
            mark = other.loc[b, "omega2"] * 100 if b in other.index and b != "residual" else v
            ax.text(max(v, mark, 0) + 1.5, i, f"{v:.1f}", va="center", fontsize=7, color=INK_2)
            if b in other.index and b != "residual":
                ax.scatter(other.loc[b, "omega2"] * 100, i, marker="D", s=30, facecolors="white",
                           edgecolors=INK, linewidths=0.9, zorder=3)
        ax.set_yticks(range(len(blocks)))
        ax.set_yticklabels([names.get(b, residual) for b in blocks], fontsize=8, color=INK)
        ax.invert_yaxis()
        ax.set_xlabel(_t("Sequential partial ω² (%), in row order",
                         "Sequential partial ω² (%), in row order"), color=INK_2)
        n = plot.attrs
        detail = ((_t(f"\n    {n['n_plots_flight']} observations, {n['n_plots']} plots, "
                       f"{n['n_flights']} flights",
                       f"\n    {n['n_plots_flight']} observations, {n['n_plots']} plots, {n['n_flights']} flights"))
                   if "n_plots_flight" in n else "")
        ax.set_title(_t("B. UAV per plot × flight (3 field replicates): isolates the genotype",
                        "B. UAV per plot × flight (3 field replicates): isolates the genotype") + detail,
                     loc="left", fontsize=10, color=INK)
        ax.scatter([], [], marker="D", s=30, facecolors="white", edgecolors=INK,
                   label=_t("same block if genotype enters first", "same block if genotype enters first"))
        ax.legend(loc="upper right", fontsize=7.5, frameon=False, labelcolor=INK)
        ax.grid(axis="x", color=COLOR_GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        _style_axes(ax)

        ax = axes[1, 0]
        models_m = ["spectrum", "timing", "phenology", "functional_group", "covariates", "full"]
        labels = (["Spectrum only", "Sampling date only", "Phenology only", "Functional group only",
                      "Covariates only (all 3)", "Spectrum + covariates"] if config.LANGUAGE_FIGURES != "en" else
                     ["Spectrum only", "Sampling date only", "Phenology only", "Functional group only",
                      "Covariates only (all 3)", "Spectrum + covariates"])
        _bars_per_approach(ax, multinomial.rename(columns={"model": "key"}), models_m, labels, "accuracy",
                            "accuracy_ic95_inf", "accuracy_ic95_sup")
        ax.set_xlabel(_t("Out-of-sample accuracy (%), 95% CI", "Out-of-sample accuracy (%), 95% CI"),
                      color=INK_2)
        ax.set_title(_t("C. Multinomial logistic model of genus: what predicts it?",
                        "C. Multinomial logistic model of genus: what predicts it?"), loc="left", fontsize=10,
                     color=INK)

        ax = axes[1, 1]
        rows_u = ["spectrum", "timing", "phenology", "functional_group"]
        _bars_per_approach(ax, unique_multinomial.rename(columns={"block": "key"}), rows_u,
                            [names.get(f, f) for f in rows_u], "unique_contribution_accuracy", "ic95_inf", "ic95_sup")
        ax.set_xlabel(_t("Unique contribution to accuracy (percentage points), 95% CI",
                         "Unique contribution to accuracy (percentage points), 95% CI"), color=INK_2)
        ax.set_title(_t("D. Unique contribution of each block (full − full without the block)",
                        "D. Unique contribution of each block (full − full without the block)"), loc="left",
                     fontsize=10, color=INK)

        elements = [Line2D([], [], color=e.color, linewidth=6, label=_name(e.key)) for e in config.APPROACHES]
        fig.legend(handles=elements, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False,
                   fontsize=9, labelcolor=INK)
        _title_general(fig, _t("Sources of variation in the spectral signal and in genus classification",
                                "Sources of variation in the spectral signal and in genus classification"),
                        fontsize=12.5,
                     fontweight="bold", color=INK, x=0.01, ha="left", y=1.0)
        fig.tight_layout(rect=(0, 0.03, 1, 0.98))
        save_figure(fig, path_base)


_CONTRASTS_EN = {"herbaceous": "Herbaceous", "climber": "Climbing", "shrub": "Shrub",
                  "Dalbergioid": "Dalbergioid", "Other Papilionoideae": "Other Papilionoideae",
                  "Caesalpinioideae and Cercidoideae": "Caesalpinioideae and Cercidoideae"}


def _translate_contrast(level: str) -> str:
    return _CONTRASTS_EN.get(level, level) if config.LANGUAGE_FIGURES == "en" else level


def figure_gam_accuracy(terms: pd.DataFrame, curves: pd.DataFrame, effects: pd.DataFrame,
                       names: dict[str, str], path_base: Path, model_detail: str = "plsda") -> None:
    order_t = list(names)
    rows = [(m, e.key) for m in ("logistic", "plsda", "rf") for e in config.APPROACHES]
    name_m = {"logistic": _t("Logistic", "Logistic"), "plsda": "PLS-DA", "rf": "RF"}
    matrix = np.full((len(rows), len(order_t)), np.nan)
    total = []
    for i, (m, e) in enumerate(rows):
        sub = terms[(terms["model"] == m) & (terms["approach"] == e)].set_index("term")
        for j, t in enumerate(order_t):
            if t in sub.index:
                matrix[i, j] = sub.loc[t, "explained_deviance_unique_pct"]
        total.append(sub["explained_deviance_total_pct"].iloc[0] if len(sub) else np.nan)
    maximum = max(float(np.nanmax(matrix)), 1.0)
    with plt.rc_context(_RC):
        fig = plt.figure(figsize=(13.4, 9.2))
        layout = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], width_ratios=[1, 1, 1.15], hspace=0.42,
                                   wspace=0.45)
        ax = fig.add_subplot(layout[0, :])
        image = ax.imshow(matrix.T, cmap="Blues", vmin=0, vmax=maximum, aspect="auto")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if not np.isnan(matrix[i, j]):
                    ax.text(i, j, f"{matrix[i, j]:.1f}", ha="center", va="center", fontsize=7.5,
                            color="white" if matrix[i, j] > maximum * 0.6 else INK)
        ax.set_yticks(range(len(order_t)))
        ax.set_yticklabels([names[t] for t in order_t], fontsize=8.5, color=INK)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([f"{name_m[m]}\n{_name(e)}\n(total {t:.0f}{_t(' %', '%')})"
                            for (m, e), t in zip(rows, total)], fontsize=7.5, color=INK)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        bar = fig.colorbar(image, ax=ax, fraction=0.02, pad=0.01)
        bar.set_label(_t("% of null deviance", "% of null deviance"), color=INK_2, fontsize=8)
        bar.outline.set_visible(False)
        ax.set_title(_t("A. Unique deviance explained by each term (lost when it is dropped from the model)",
                        "A. Unique deviance explained by each term (lost when it is dropped from the model)"),
                     loc="left", fontsize=10, color=INK)

        panels = (("timing", _t("Sampling day (since the first)", "Sampling day (since the first)")),
                   ("phenological_stage", _t("Days from flowering to sampling", "Days from flowering to sampling")))
        for k, (term, label) in enumerate(panels):
            ax = fig.add_subplot(layout[1, k])
            for approach in config.APPROACHES:
                sub = curves[(curves["model"] == model_detail) & (curves["approach"] == approach.key)
                             & (curves["term"] == term)]
                if sub.empty:
                    continue
                ax.fill_between(sub["x"], sub["ic95_inf"] * 100, sub["ic95_sup"] * 100, color=approach.color,
                                alpha=0.13, linewidth=0)
                ax.plot(sub["x"], sub["p_accuracy"] * 100, color=approach.color, linewidth=2,
                        label=_name(approach.key))
            ax.set_ylim(0, 100)
            ax.set_xlabel(label, color=INK_2)
            if k == 0:
                ax.set_ylabel(f"{_t('P(correct)', 'P(correct)')}, {name_m[model_detail]} (%)", color=INK_2)
                ax.legend(fontsize=7.5, frameon=False, labelcolor=INK, loc="upper left")
            ax.set_title(f"{'BC'[k]}. {names[term]}", loc="left", fontsize=9.5, color=INK)
            ax.grid(color=COLOR_GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            _style_axes(ax)

        ax = fig.add_subplot(layout[1, 2])
        sub = effects[(effects["model"] == model_detail)
                      & effects["term"].isin(["functional_group", "taxonomic_group", "genus_size"])]
        contrasts = list(dict.fromkeys(sub["contrast"]))
        for j, approach in enumerate(config.APPROACHES):
            row_e = sub[sub["approach"] == approach.key].set_index("contrast")
            for i, c in enumerate(contrasts):
                if c not in row_e.index:
                    continue
                y = i + (j - 1) * 0.25
                ax.plot([row_e.loc[c, "ic95_inf_pp"], row_e.loc[c, "ic95_sup_pp"]], [y, y], color=approach.color,
                        linewidth=1.3)
                ax.scatter(row_e.loc[c, "effect_pp"], y, s=22, color=approach.color, marker=approach.marker,
                           edgecolors="white", linewidths=0.5, zorder=3)
        ax.axvline(0, color=COLOR_AXIS, linewidth=0.8)
        ax.set_yticks(range(len(contrasts)))
        ax.set_yticklabels([f"{_t('No. of accessions of the genus', 'No. of accessions of the genus')}\n{c}"
                            if c.startswith("P75") else _translate_contrast(c.split(" vs. ")[0])
                            for c in contrasts], fontsize=7.2, color=INK)
        ax.invert_yaxis()
        ax.set_xlabel(_t("Effect on P(correct), percentage points", "Effect on P(correct), percentage points"),
                      color=INK_2)
        ax.set_title(_t(f"D. Factors and genus size ({name_m[model_detail]})\n    reference: shrub; "
                        "Caesalpinioideae + Cercidoideae",
                        f"D. Factors and genus size ({name_m[model_detail]})\n    reference: shrub; "
                        "Caesalpinioideae + Cercidoideae"), loc="left", fontsize=9.5, color=INK)
        ax.grid(axis="x", color=COLOR_GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        _style_axes(ax)
        _title_general(fig, _t("What makes an accession correctly classified? Penalized logistic GAM of "
                                "accuracy (genera with ≥ 5 accessions; 95% CI from genus bootstrap)",
                                "What makes an accession correctly classified? Penalized logistic GAM of accuracy "
                                "(genera with ≥ 5 accessions; 95% CI from genus bootstrap)"), fontsize=12, fontweight="bold",
                     color=INK, x=0.01, ha="left", y=0.995)
        save_figure(fig, path_base)


def figure_sensitivity(table: pd.DataFrame, scenarios: dict[str, str], path_base: Path) -> None:
    models_fig = [m for m in ("logistic", "plsda") if m in set(table["model"])]
    order = [e for e in scenarios if e in set(table["scenario"])]
    metrics_fig = (("accuracy", "accuracy_ic95_inf", "accuracy_ic95_sup", "diff_accuracy_vs_base",
                     _t("Accuracy (%)", "Accuracy (%)")),
                    ("balanced_accuracy", "balanced_ic95_inf", "balanced_ic95_sup", "diff_balanced_vs_base",
                     _t("Balanced accuracy (%)", "Balanced accuracy (%)")))
    shift = {"logistic": -0.17, "plsda": 0.17}
    name_m = {"logistic": _t("Multinomial logistic", "Multinomial logistic"), "plsda": "PLS-DA"}
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(2, len(config.APPROACHES), figsize=(15.5, 12.5), sharey=True)
        for row_axis, (col, inf, sup, diff, label) in enumerate(metrics_fig):
            for k, approach in enumerate(config.APPROACHES):
                ax = axes[row_axis, k]
                sub = table[table["approach"] == approach.key]
                for model in models_fig:
                    color, shape = STYLE_MODEL[model]
                    base = sub[(sub["model"] == model) & (sub["scenario"] == "base")]
                    if not base.empty:
                        ax.axvline(base[col].iloc[0] * 100, color=color, linestyle="--", linewidth=0.9, zorder=1)
                    for i, scenario in enumerate(order):
                        f = sub[(sub["model"] == model) & (sub["scenario"] == scenario)]
                        if f.empty:
                            continue
                        f = f.iloc[0]
                        y = i + shift[model]
                        if col == "accuracy" and (scenario.startswith("response") or scenario.startswith("genotype")):
                            ax.plot([f["baseline_majority"] * 100] * 2, [y - 0.14, y + 0.14], color="#8a8a85",
                                    linewidth=2, zorder=1)
                        ax.plot([f[inf] * 100, f[sup] * 100], [y, y], color=color, linewidth=1.4, zorder=2)
                        ax.scatter(f[col] * 100, y, s=34, color=color, marker=shape, edgecolors="white",
                                   linewidths=0.7, zorder=3)
                        text = f"{f[col] * 100:.1f}"
                        if diff in f and not pd.isna(f[diff]) and scenario != "base":
                            text += f" ({f[diff] * 100:+.1f})"
                        ax.text(f[sup] * 100 + 1.2, y, text, va="center", fontsize=6.3, color=INK_2)
                ax.set_xlim(0, 105)
                ax.set_yticks(range(len(order)))
                ax.set_yticklabels([scenarios[e] for e in order], fontsize=7.5, color=INK)
                ax.set_xlabel(label, color=INK_2)
                if row_axis == 0:
                    ax.set_title(f"{'ABC'[k]}. {_name(approach.key)}", loc="left", fontsize=10.5, color=INK)
                ax.grid(axis="x", color=COLOR_GRID, linewidth=0.5, zorder=0)
                ax.set_axisbelow(True)
                _style_axes(ax)
        axes[0, 0].invert_yaxis()
        elements = [Line2D([], [], color=STYLE_MODEL[m][0], marker=STYLE_MODEL[m][1], linestyle="-",
                            markersize=7, label=name_m[m]) for m in models_fig]
        elements += [Line2D([], [], color=INK_2, linestyle="--", linewidth=0.9,
                             label=_t("Model baseline scenario", "Model baseline scenario")),
                      Line2D([], [], color="#8a8a85", linewidth=2,
                             label=_t("Most frequent class (other response)", "Most frequent class (other response)"))]
        fig.legend(handles=elements, loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=4, frameon=False,
                   fontsize=8.5, labelcolor=INK)
        _title_general(fig, _t("Sensitivity of genus classification to each source of variation "
                                "(95% bootstrap CI; in parentheses, Δ vs. baseline in pp)",
                                "Sensitivity of genus classification to each source of variation "
                                "(95% bootstrap CI; in parentheses, Δ vs. baseline in pp)"), fontsize=12, fontweight="bold",
                     color=INK, x=0.01, ha="left", y=1.0)
        fig.tight_layout(rect=(0, 0.025, 1, 0.985))
        save_figure(fig, path_base)


def figure_correction_batch(table: pd.DataFrame, path_base: Path) -> None:
    panels = (("cramers_v_date", "A. Cramér’s V with flight date", "{:.2f}", None),
               ("silhouette", "B. Clustering silhouette", "{:.2f}", None),
               ("nmi_vs_genus", "C. NMI vs. genus", "{:.2f}", None),
               ("accuracy_1a1", "D. One-to-one assignment (k = 15), %", "{:.1f}", "accuracy_chance_p95"))
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, 4, figsize=(15, 4.4))
        for ax, (col, title, fmt, chance) in zip(axes, panels):
            scale = 100 if col == "accuracy_1a1" else 1
            for i, approach in enumerate(config.APPROACHES):
                sub = table[table["approach"] == approach.key].set_index("version")
                for j, (version, alpha) in enumerate((("uncorrected", 0.38), ("corrected", 1.0))):
                    v = sub.loc[version, col] * scale
                    x = i + (j - 0.5) * 0.38
                    ax.bar(x, v, width=0.36, color=approach.color, alpha=alpha, zorder=2)
                    ax.text(x, v, fmt.format(v), ha="center", va="bottom", fontsize=7, color=INK_2)
                    if chance:
                        ax.plot([x - 0.17, x + 0.17], [sub.loc[version, chance] * 100] * 2, color=INK, linewidth=1.4,
                                zorder=3)
            ax.set_xticks(range(len(config.APPROACHES)))
            ax.set_xticklabels([e.name_short for e in config.APPROACHES], fontsize=8.5, color=INK)
            ax.set_title(title, loc="left", fontsize=9.5, color=INK)
            ax.grid(axis="y", color=COLOR_GRID, linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)
            _style_axes(ax)
        elements = [plt.Rectangle((0, 0), 1, 1, color="#76756f", alpha=0.38, label="Uncorrected"),
                     plt.Rectangle((0, 0), 1, 1, color="#76756f", label="Corrected for date (batch)"),
                     Line2D([], [], color=INK, linewidth=1.4, label="Chance: 95th percentile (panel D)")]
        fig.legend(handles=elements, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False,
                   fontsize=8.5, labelcolor=INK)
        fig.suptitle("Effect of correcting the acquisition date before clustering (colour = approach)", fontsize=12,
                     fontweight="bold", color=INK, x=0.01, ha="left", y=1.02)
        fig.tight_layout()
        save_figure(fig, path_base)


def figure_preprocessing(table: pd.DataFrame, path_base: Path) -> None:
    names = list(table["name"])
    y = np.arange(len(names))
    with plt.rc_context(_RC):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.4, 3.9), sharey=True)
        for model, shift, label in (("logistic", -0.14, "Multinomial logistic"), ("plsda", 0.14, "PLS-DA")):
            color, shape = STYLE_MODEL[model]
            ac, bal = table[f"{model}_accuracy"] * 100, table[f"{model}_balanced_accuracy"] * 100
            ax_a.scatter(ac, y + shift, s=46, color=color, marker=shape, zorder=3, label=f"{label}: accuracy")
            ax_a.scatter(bal, y + shift, s=46, facecolors="white", edgecolors=color, marker=shape, linewidths=1.3,
                         zorder=3, label=f"{label}: balanced accuracy")
            for v, yy in zip(ac, y + shift):
                ax_a.text(v + 1, yy, f"{v:.1f}", va="center", fontsize=7, color=INK_2)
        ax_a.set_xlim(0, 100)
        ax_a.set_xlabel("%", color=INK_2, labelpad=1)
        ax_a.set_title("A. Genus classification (nested CV)", loc="left", fontsize=9.5, color=INK)
        ax_a.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
                    labelcolor=INK)
        for col, shape, label, color in (("silhouette", "o", "Silhouette", INK), ("nmi_vs_genus", "s", "NMI vs. genus",
                                                                                  "#76756f")):
            ax_b.scatter(table[col], y, s=46, marker=shape, color=color, zorder=3, label=label)
            for v, yy in zip(table[col], y):
                ax_b.text(v + 0.012, yy, f"{v:.3f}", va="center", fontsize=7, color=INK_2)
        ax_b.set_xlim(0, 0.6)
        ax_b.set_title("B. Unsupervised clustering (k-means on 95% PCA)", loc="left", fontsize=9.5, color=INK)
        ax_b.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
                    labelcolor=INK)
        for ax in (ax_a, ax_b):
            ax.set_yticks(y)
            ax.set_yticklabels(names, fontsize=8.5, color=INK)
            ax.grid(axis="x", color=COLOR_GRID, linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)
            _style_axes(ax)
        ax_a.invert_yaxis()
        fig.suptitle("NIRS: sensitivity to spectral preprocessing", fontsize=12, fontweight="bold", color=INK,
                     x=0.01, ha="left", y=1.02)
        fig.tight_layout()
        save_figure(fig, path_base)


def figure_sets(summary: pd.DataFrame, path_base: Path) -> None:
    colors = {"training": "#b7d3f6", "validation": "#5598e7", "test": "#1c5cab"}
    labels = {"training": "Training (80%)", "validation": "Validation (16% × 5)", "test": "Test (20%)"}
    models_order = ("logistic", "plsda", "rf")
    name_m = {"logistic": "Logistic", "plsda": "PLS-DA", "rf": "Random Forest"}
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, len(config.APPROACHES), figsize=(14, 4.2), sharey=True)
        for ax, approach in zip(axes, config.APPROACHES):
            sub = summary[summary["approach"] == approach.key].set_index(["model", "subset"])
            for i, model in enumerate(models_order):
                for j, subset in enumerate(colors):
                    mean = sub.loc[(model, subset), "accuracy_mean"] * 100
                    sd = sub.loc[(model, subset), "accuracy_std"] * 100
                    x = i + (j - 1) * 0.27
                    ax.bar(x, mean, width=0.25, color=colors[subset], zorder=2)
                    ax.errorbar(x, mean, yerr=sd, color=INK, linewidth=0.8, capsize=2, zorder=3)
                    ax.text(x, mean + sd + 1.5, f"{mean:.0f}", ha="center", fontsize=7, color=INK_2)
            ax.set_xticks(range(len(models_order)))
            ax.set_xticklabels([name_m[m] for m in models_order], fontsize=8.5, color=INK)
            ax.set_ylim(0, 110)
            ax.set_title(approach.name_short, loc="left", fontsize=10, color=INK)
            ax.grid(axis="y", color=COLOR_GRID, linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)
            _style_axes(ax)
        axes[0].set_ylabel("Accuracy (%), mean ± SD over 5 folds", color=INK_2)
        elements = [plt.Rectangle((0, 0), 1, 1, color=c, label=labels[k]) for k, c in colors.items()]
        fig.legend(handles=elements, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False,
                   fontsize=8.5, labelcolor=INK)
        fig.suptitle("Training, validation and test accuracy (nested 5 × 5 cross-validation)", fontsize=12,
                     fontweight="bold", color=INK, x=0.01, ha="left", y=1.02)
        fig.tight_layout()
        save_figure(fig, path_base)
