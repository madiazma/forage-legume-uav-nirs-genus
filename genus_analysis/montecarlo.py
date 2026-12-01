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

from . import config, data

N_ITERATIONS = 100
TOLERANCE = 0.005
WINDOW = 20
MODELS = ("plsda", "logistic", "rf")
COLUMNAS = ["experiment", "approach", "model", "iteration", "accuracy", "balanced_accuracy"]


def _one_iteration(blocks: list[np.ndarray], genus: np.ndarray, approach: str, experiment: str,
                   iteration: int) -> list[dict]:
    config.N_JOBS = 1
    from . import logistic, models

    y = np.asarray(genus, dtype=object)
    if experiment == "null":
        y = np.random.default_rng(10_000 + iteration).permutation(y)
    functions = {"plsda": models.cross_validation_plsda, "logistic": logistic.cross_validation_logistic,
                 "rf": lambda b, yy, seed: models.cross_validation_rf(b, yy, seed=seed)}
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for model in MODELS:
            r = functions[model](blocks, y, seed=iteration)
            true, pred = y.astype(str), r.predicted.astype(str)
            rows.append({"experiment": experiment, "approach": approach, "model": model, "iteration": iteration,
                          "accuracy": float(np.mean(true == pred)),
                          "balanced_accuracy": float(balanced_accuracy_score(true, pred))})
    return rows


def run(output: Path, n_iterations: int = N_ITERATIONS, n_processes: int = 15, verbose: bool = False) -> pd.DataFrame:
    path = output / "63_montecarlo_iterations.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNAS)
    lists = set(zip(done["experiment"], done["approach"], done["iteration"]))
    d = data.load_approach_data(verbose)
    tasks = [(e.key, exp, r) for exp in ("partitions", "null") for r in range(1, n_iterations + 1)
              for e in config.APPROACHES if (exp, e.key, r) not in lists]
    print(f"Pending iterations: {len(tasks)} (approach x experiment x seed)", flush=True)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    start = time.time()
    generator = Parallel(n_jobs=n_processes, return_as="generator_unordered")(
        delayed(_one_iteration)(d[k].blocks, d[k].genus, k, exp, r) for k, exp, r in tasks)
    for i, rows in enumerate(generator, 1):
        pd.DataFrame(rows, columns=COLUMNAS).to_csv(path, mode="a", header=not path.exists(), index=False)
        if i % 15 == 0 or i == len(tasks):
            print(f"  {i}/{len(tasks)}  ({(time.time() - start) / 60:.1f} min)", flush=True)
    return pd.read_csv(path)


def trajectories(table: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for (exp, appr, mod), g in table.groupby(["experiment", "approach", "model"]):
        g = g.sort_values("iteration")
        for metric in ("accuracy", "balanced_accuracy"):
            v = g[metric].to_numpy()
            r = np.arange(1, len(v) + 1)
            mean = np.cumsum(v) / r
            sd = np.array([v[:k].std(ddof=1) if k > 1 else np.nan for k in r])
            parts.append(pd.DataFrame({
                "experiment": exp, "approach": appr, "model": mod, "metric": metric, "r": r, "value": v,
                "mean_cumulative": mean, "mcse": sd / np.sqrt(r),
                "p025_cumulative": [np.percentile(v[:k], 2.5) for k in r],
                "p975_cumulative": [np.percentile(v[:k], 97.5) for k in r]}))
    return pd.concat(parts, ignore_index=True)


def diagnostic(traj: pd.DataFrame, original: pd.DataFrame | None) -> pd.DataFrame:
    rows = []
    for (appr, mod, met), g in traj[traj["experiment"] == "partitions"].groupby(["approach", "model", "metric"]):
        g = g.sort_values("r")
        mean, final, R = g["mean_cumulative"].to_numpy(), g["mean_cumulative"].iloc[-1], len(g)
        out = np.flatnonzero(np.abs(mean - final) > TOLERANCE)
        stabilizes = int(out[-1] + 2) if len(out) else 1
        mcse = float(g["mcse"].iloc[-1])
        sd = float(g["value"].std(ddof=1))
        stable_window = bool(np.all(np.abs(mean[-WINDOW:] - final) <= TOLERANCE))
        null = traj[(traj["experiment"] == "null") & (traj["approach"] == appr) & (traj["model"] == mod)
                    & (traj["metric"] == met)]["value"].to_numpy()
        row = {"approach": appr, "model": mod, "metric": met, "iterations": R, "mean": final, "sd": sd,
                "mcse": mcse, "p025": float(g["value"].quantile(0.025)), "p975": float(g["value"].quantile(0.975)),
                "minimum": float(g["value"].min()), "maximum": float(g["value"].max()),
                "iteration_stabilization": stabilizes,
                "iterations_needed": int(np.ceil((sd / TOLERANCE) ** 2)),
                "converge": bool(mcse < TOLERANCE and stable_window),
                "null_mean": float(null.mean()) if len(null) else np.nan,
                "null_p975": float(np.percentile(null, 97.5)) if len(null) else np.nan,
                "null_maximum": float(null.max()) if len(null) else np.nan,
                "p_permutation": float((1 + np.sum(null >= final)) / (len(null) + 1)) if len(null) else np.nan}
        if original is not None:
            o = original[(original["approach"] == appr) & (original["model"] == mod)]
            row["seed_42"] = float(o[met].iloc[0]) if len(o) else np.nan
            row["percentile_seed_42"] = float(np.mean(g["value"].to_numpy() <= row["seed_42"]) * 100)
        rows.append(row)
    return pd.DataFrame(rows)


def figures(traj: pd.DataFrame, diag: pd.DataFrame, output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from . import charts as gr

    t = gr._t
    name_m = {"logistic": t("Logistic", "Logistic"), "plsda": "PLS-DA", "rf": "Random Forest"}
    name_met = {"accuracy": t("Accuracy", "Accuracy"), "balanced_accuracy": t("Balanced accuracy", "Balanced accuracy")}
    approaches = [e.key for e in config.APPROACHES]
    with plt.rc_context(gr._RC):
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True)
        for i, met in enumerate(("accuracy", "balanced_accuracy")):
            for j, appr in enumerate(approaches):
                ax = axes[i, j]
                for mod in MODELS:
                    color, _ = gr.STYLE_MODEL[mod]
                    for exp, style in (("partitions", "-"), ("null", ":")):
                        g = traj[(traj["experiment"] == exp) & (traj["approach"] == appr) & (traj["model"] == mod)
                                 & (traj["metric"] == met)].sort_values("r")
                        m, e = g["mean_cumulative"].to_numpy() * 100, g["mcse"].to_numpy() * 196
                        ax.plot(g["r"], m, ls=style, color=color, lw=1.0)
                        ax.fill_between(g["r"], m - e, m + e, color=color, alpha=0.18, lw=0)
                ax.set_title(config.name_approach(appr), fontsize=9, loc="left")
                if j == 0:
                    ax.set_ylabel(f"{name_met[met]} (%)", fontsize=8.5)
                if i == 1:
                    ax.set_xlabel(t("Monte Carlo iterations (seeds)", "Monte Carlo iterations (seeds)"), fontsize=8)
                ax.set_ylim(0, 75 if met == "accuracy" else 45)
                ax.grid(axis="y", color=gr.COLOR_GRID, linewidth=0.5, zorder=0)
                gr._style_axes(ax)
        handlers = [Line2D([], [], color=gr.STYLE_MODEL[m][0], lw=1.4, label=name_m[m]) for m in MODELS] + [
            Line2D([], [], color=gr.INK_2, lw=1.0, ls="-", label=t("True genera", "True genera")),
            Line2D([], [], color=gr.INK_2, lw=1.0, ls=":", label=t("Permuted genera (null)",
                                                                       "Permuted genera (null)"))]
        fig.legend(handles=handlers, loc="lower center", ncol=5, frameon=False, fontsize=7.5,
                   bbox_to_anchor=(0.5, -0.04))
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        gr.save_figure(fig, output / "63_montecarlo_convergence")

        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
        for ax, met in zip(axes, ("accuracy", "balanced_accuracy")):
            labels = []
            for k, (appr, mod) in enumerate((e, m) for e in approaches for m in MODELS):
                color, shape = gr.STYLE_MODEL[mod]
                for exp, alpha in (("partitions", 0.55), ("null", 0.6)):
                    v = traj[(traj["experiment"] == exp) & (traj["approach"] == appr) & (traj["model"] == mod)
                             & (traj["metric"] == met)]["value"].to_numpy() * 100
                    jit = np.random.default_rng(k).uniform(-0.18, 0.18, len(v))
                    ax.scatter(v, k + jit, s=4, color=color if exp == "partitions" else gr.COLOR_AXIS, alpha=alpha,
                               lw=0, zorder=2)
                f = diag[(diag["approach"] == appr) & (diag["model"] == mod) & (diag["metric"] == met)].iloc[0]
                ax.scatter(f["seed_42"] * 100, k, marker="|", s=90, color=gr.INK, lw=1.2, zorder=3)
                labels.append(f"{config.name_approach(appr)} · {name_m[mod]}")
            ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
            ax.invert_yaxis()
            ax.set_xlabel(f"{name_met[met]} (%)", fontsize=8.5)
            ax.grid(axis="x", color=gr.COLOR_GRID, linewidth=0.5, zorder=0)
            gr._style_axes(ax)
        handlers = [Line2D([], [], marker="o", ls="", color=gr.INK_2, ms=3, label=t("Partitions (R seeds)",
                                                                                         "Partitions (R seeds)")),
                       Line2D([], [], marker="o", ls="", color=gr.COLOR_AXIS, ms=3, label=t("Null (permuted genera)",
                                                                                           "Null (permuted genera)")),
                       Line2D([], [], marker="|", ls="", color=gr.INK, ms=8, label=t("Article seed (42)",
                                                                                       "Article seed (42)"))]
        fig.legend(handles=handlers, loc="lower center", ncol=3, frameon=False, fontsize=7.5,
                   bbox_to_anchor=(0.5, -0.05))
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        gr.save_figure(fig, output / "63_montecarlo_distribution")


def _seed_original(d: dict) -> pd.DataFrame:
    return pd.DataFrame([f for e in config.APPROACHES
                         for f in _one_iteration(d[e.key].blocks, d[e.key].genus, e.key, "partitions",
                                                 config.SEED)])


def execute(output: str | Path | None = None, n_iterations: int = N_ITERATIONS, n_processes: int = 15,
             verbose: bool = False) -> pd.DataFrame:
    output = data.ensure_output_folder(output)
    table = run(output, n_iterations, n_processes, verbose)
    path_42 = output / "63_montecarlo_seed_42.csv"
    if not path_42.exists():
        _seed_original(data.load_approach_data(verbose)).to_csv(path_42, index=False)
    traj = trajectories(table)
    traj.to_csv(output / "63_montecarlo_trajectories.csv", index=False)
    diag = diagnostic(traj, pd.read_csv(path_42))
    diag.to_csv(output / "63_montecarlo_convergence.csv", index=False)
    figures(traj, diag, output)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(diag[["approach", "model", "metric", "mean", "sd", "mcse", "iteration_stabilization",
                    "converge", "null_mean", "null_maximum", "p_permutation"]].round(4).to_string(index=False))
    return diag


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline 63: repeated partitions and label permutations.")
    parser.add_argument("--output", default=None, help="Output folder (default config.OUTPUT_FOLDER).")
    parser.add_argument("--iterations", type=int, default=N_ITERATIONS, help="Seeds per experiment.")
    parser.add_argument("--processes", type=int, default=15, help="Parallel iterations.")
    parser.add_argument("--verbose", action="store_true", help="Also print the legacy pipeline output.")
    a = parser.parse_args(argv)
    execute(a.output, a.iterations, a.processes, a.verbose)


if __name__ == "__main__":
    main()
