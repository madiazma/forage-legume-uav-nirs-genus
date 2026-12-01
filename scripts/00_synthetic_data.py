from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from patsy import dmatrix
from sklearn.covariance import LedoitWolf

MIN_ACCESSIONS = 5
N_COMPONENTS_NIRS = 60
SHRINKAGE_SPECIES = 3.0
DIGITS = 6


def _read_uav_raw(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8").splitlines()
    n_cols = lines[0].split(";" if lines[0].count(";") > lines[0].count(",") else ",")
    rows = []
    for line in lines[1:]:
        for sep in (",", ";"):
            fields = line.split(sep)
            if len(fields) >= len(n_cols):
                rows.append([c.strip().rstrip(";") for c in fields[:len(n_cols)]])
                break
    table = pd.DataFrame(rows, columns=n_cols)
    for col in table.columns.difference(["plot_no", "flight_date"]):
        table[col] = pd.to_numeric(table[col], errors="coerce")
    return table


def export(datafield: Path, nirs: Path, uav: Path, output: Path) -> None:
    field = pd.read_excel(datafield, sheet_name="Accesiones")
    field.columns = [str(c).strip() for c in field.columns]
    field["accession"] = pd.to_numeric(field["ACCESSION"], errors="coerce")
    field = field.dropna(subset=["accession"])
    status = next(c for c in field.columns if c.startswith("SurAlivel"))
    text = lambda s: s.astype("string").str.strip()
    plots = pd.DataFrame({
        "plot_no": field["Plot_NO"].astype(str),
        "accession": field["accession"].astype(int),
        "genus": field["GENUS"], "species": text(field["SPECIES"]),
        "replicate": field["REPLICATE"], "field_row": field["Row_(SURCO)"], "cell": field["Cell_No"],
        "plant_type": text(field["Kind_Plot"]), "habit": text(field["growth_habit"]),
        "sowing_date": pd.to_datetime(field["Date_Sown"], errors="coerce"),
        "flowering_date": pd.to_datetime(field["Date_to_50%_flowering"], errors="coerce"),
        "days_to_flowering": field["Days_to_50%_flowering"],
        "sampling_date": pd.to_datetime(field["Sampling_Date"], errors="coerce"),
        "status": text(field[status]),
        "nirs_sample": field["NIRS_sample_ID"].notna().astype(int),
    })
    output.mkdir(parents=True, exist_ok=True)
    plots.to_csv(output / "plots.csv", index=False, date_format="%Y-%m-%d")
    _read_uav_raw(uav).to_csv(output / "uav_plot_flight.csv", index=False)
    pd.read_csv(nirs).to_csv(output / "nirs_accession.csv", index=False)
    print(f"Exported to {output}: {len(plots)} plots")


def _cov_shrunk(R: np.ndarray) -> np.ndarray:
    sd = R.std(axis=0, ddof=1)
    sd = np.where(sd > 0, sd, 1.0)
    return LedoitWolf().fit(R / sd).covariance_ * np.outer(sd, sd)


def _mvn(rng, cov: np.ndarray, n: int) -> np.ndarray:
    return rng.multivariate_normal(np.zeros(len(cov)), cov, size=n, method="cholesky")


def _accessions_true_values(inputs: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    plots = pd.read_csv(inputs / "plots.csv", dtype={"plot_no": str})
    for c in ("sowing_date", "flowering_date", "sampling_date"):
        plots[c] = pd.to_datetime(plots[c])
    nirs = pd.read_csv(inputs / "nirs_accession.csv").set_index("accession")
    genus = plots.dropna(subset=["field_row", "cell"]).groupby("accession")["genus"].first().reindex(nirs.index)
    included = genus[genus.map(genus.value_counts()) >= MIN_ACCESSIONS].index
    plots = plots[plots["accession"].isin(included)]
    g = plots.groupby("accession")
    acc = pd.DataFrame({"genus": genus.reindex(included),
                        "species": g["species"].first(),
                        "plant_type": g["plant_type"].agg(lambda s: s.dropna().mode().iloc[0]),
                        "habit": g["habit"].agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else np.nan),
                        "sampling_date": g["sampling_date"].median().dt.normalize(),
                        "days_to_flowering": g["days_to_flowering"].mean()}).loc[included]
    return plots, nirs.loc[included], acc


def _design_accession(acc: pd.DataFrame, genera: list[str], day0: pd.Timestamp, limits) -> np.ndarray:
    day = (acc["sampling_date"] - day0).dt.days.to_numpy(float)
    spline = dmatrix("cr(x, df=4, constraints='center') - 1", {"x": np.clip(day, *limits)}, return_type="dataframe")
    dummies = pd.get_dummies(pd.Categorical(acc["genus"], categories=genera)).to_numpy(float)
    return np.hstack([dummies, spline.to_numpy()])


def _synthesize_nirs(rng, nirs: pd.DataFrame, acc: pd.DataFrame, acc_s: pd.DataFrame) -> pd.DataFrame:
    bands = [c for c in nirs.columns if c.isdigit()]
    X = nirs[bands].to_numpy(float)
    mean = X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X - mean, full_matrices=False)
    scores = U * s
    genera = sorted(acc["genus"].unique())
    day0 = acc["sampling_date"].min()
    days = (acc["sampling_date"] - day0).dt.days
    limits = (days.min(), days.max())
    D = _design_accession(acc, genera, day0, limits)
    D_s = _design_accession(acc_s, genera, day0, limits)
    k = N_COMPONENTS_NIRS
    B, *_ = np.linalg.lstsq(D, scores[:, :k], rcond=None)
    residual = pd.DataFrame(scores[:, :k] - D @ B, index=acc.index)
    species = acc["genus"] + " " + acc["species"].astype(str)
    n = species.map(species.value_counts()).to_numpy()[:, None]
    effect = residual.groupby(species.to_numpy()).transform("mean").to_numpy() * n / (n + SHRINKAGE_SPECIES)
    effect_species = pd.DataFrame(effect, index=species.to_numpy()).groupby(level=0).first()
    cov = _cov_shrunk(residual.to_numpy() - effect)
    rest = scores[:, k:].std(axis=0, ddof=1)
    species_s = (acc_s["genus"] + " " + acc_s["species"].astype(str)).to_numpy()
    scores_s = np.hstack([D_s @ B + effect_species.loc[species_s].to_numpy() + _mvn(rng, cov, len(acc_s)),
                            rng.normal(0, 1, (len(acc_s), len(rest))) * rest])
    X_s = np.clip(mean + scores_s @ Vt, 1e-4, 1.0)
    table = pd.DataFrame(X_s, columns=bands, index=acc_s.index)
    return pd.concat([acc_s[["genus", "species", "n_replicates_nirs"]], table], axis=1).reset_index()


def _synthesize_uav(rng, uav: pd.DataFrame, plots: pd.DataFrame, acc: pd.DataFrame,
                    plots_s: pd.DataFrame, acc_s: pd.DataFrame) -> pd.DataFrame:
    variables = [c for c in uav.columns if c not in ("plot_no", "flight_date")]
    uav = uav.merge(plots[["plot_no", "accession"]], on="plot_no", how="inner")

    def group(table):
        return table["genus"].astype(str) + "|" + table["plant_type"].astype(str)
    acc = acc.assign(group=group(acc))
    acc_s = acc_s.assign(group=group(acc_s))
    flights = sorted(uav["flight_date"].unique())

    models, deviations = {}, {}
    for flight in flights:
        t = uav[uav["flight_date"] == flight]
        Y = t[variables]
        center, scale = Y.median(), Y.std().replace(0, 1).fillna(1)
        Z = ((Y - center) / scale).fillna(0.0).copy()
        means_acc = Z.groupby(t["accession"].to_numpy())[variables].mean().loc[acc.index]
        means_group = means_acc.groupby(acc["group"]).mean()
        dev_acc = means_acc - means_group.loc[acc["group"]].to_numpy()
        dev_plot = Z[variables].to_numpy() - means_acc.loc[t["accession"]].to_numpy()
        models[flight] = dict(center=center, scale=scale, means_group=means_group,
                              cov_acc=_cov_shrunk(dev_acc.to_numpy()),
                              cov_plot=_cov_shrunk(dev_plot),
                              missing=Y.isna().mean(), minimum=Y.min(), maximum=Y.max())
        deviations[flight] = dev_acc
    r = [np.nanmedian([np.corrcoef(deviations[a][v], deviations[b][v])[0, 1] for v in variables
                       if deviations[a][v].std() > 0 and deviations[b][v].std() > 0])
         for a, b in zip(flights[:-1], flights[1:])]
    rho = float(np.clip(np.nanmean(r), 0.0, 0.9))
    print(f"  UAV: correlation of the accession effect between consecutive flights = {rho:.2f}")

    common = rng.normal(size=(len(acc_s), len(variables)))
    rows = []
    for flight in flights:
        m = models[flight]
        L = np.linalg.cholesky(m["cov_acc"])
        own = rng.normal(size=common.shape)
        dev = (np.sqrt(rho) * common + np.sqrt(1 - rho) * own) @ L.T
        means = m["means_group"].reindex(acc_s["group"]).to_numpy()
        z_acc = pd.DataFrame(means + dev, index=acc_s.index, columns=variables)
        z = z_acc.loc[plots_s["accession"]].to_numpy() + _mvn(rng, m["cov_plot"], len(plots_s))
        Y = z * m["scale"].to_numpy() + m["center"].to_numpy()
        Y = np.clip(Y, m["minimum"].to_numpy(), m["maximum"].to_numpy())
        Y[rng.random(Y.shape) < m["missing"].to_numpy()] = np.nan
        table = pd.DataFrame(Y, columns=variables)
        table.insert(0, "flight_date", flight)
        table.insert(0, "plot_no", plots_s["plot_no"].to_numpy())
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def synthesize(inputs: Path, output: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    plots, nirs, acc = _accessions_true_values(inputs)
    uav = pd.read_csv(inputs / "uav_plot_flight.csv", dtype={"plot_no": str, "flight_date": str})

    rows = []
    for genus, n in acc["genus"].value_counts().sort_index().items():
        true_values = acc[acc["genus"] == genus]
        sd = max(float(true_values["days_to_flowering"].std(ddof=1)) if len(true_values) > 1 else 0.0, 5.0)
        template = true_values.iloc[rng.integers(0, len(true_values), n)]
        for _, f in template.iterrows():
            rows.append({"genus": genus, "species": f["species"],
                          "plant_type": f["plant_type"], "habit": f["habit"], "sampling_date": f["sampling_date"],
                          "days_to_flowering": f["days_to_flowering"] + rng.normal(0, 0.5 * sd)})
    acc_s = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    acc_s.index = pd.Index(1001 + np.arange(len(acc_s)), name="accession")

    sowing = plots.groupby("plant_type")["sowing_date"].first()
    positions = plots[["field_row", "cell"]].sample(frac=1, random_state=seed).to_numpy()
    p_dead = float((plots["status"] == "Dead").mean())
    sd_plot = float(plots.groupby("accession")["days_to_flowering"].std().median())
    rows = []
    for i, (accession, f) in enumerate(acc_s.iterrows()):
        dead = rng.random(3) < p_dead
        dead[rng.integers(0, 3)] = False
        for r in range(3):
            field_row, cell = positions[3 * i + r]
            days = np.nan if dead[r] else max(30.0, round(f["days_to_flowering"] + rng.normal(0, sd_plot)))
            rows.append({"plot_no": f"S{int(field_row)}-{int(cell)}", "accession": accession, "genus": f["genus"],
                          "species": f["species"], "replicate": r + 1, "field_row": int(field_row), "cell": int(cell),
                          "plant_type": f["plant_type"], "habit": np.nan if dead[r] else f["habit"],
                          "sowing_date": sowing[f["plant_type"]],
                          "flowering_date": sowing[f["plant_type"]] + pd.Timedelta(days=days) if not dead[r]
                          else pd.NaT,
                          "days_to_flowering": days, "sampling_date": f["sampling_date"],
                          "status": "Dead" if dead[r] else "Alive", "nirs_sample": int(not dead[r])})
    plots_s = pd.DataFrame(rows)
    acc_s["n_replicates_nirs"] = plots_s.groupby("accession")["nirs_sample"].sum()

    print("Synthesizing NIRS...", flush=True)
    nirs_s = _synthesize_nirs(rng, nirs, acc, acc_s)
    print("Synthesizing UAV...", flush=True)
    uav_s = _synthesize_uav(rng, uav, plots, acc, plots_s, acc_s)

    output.mkdir(parents=True, exist_ok=True)
    plots_s.to_csv(output / "plots.csv", index=False, date_format="%Y-%m-%d")
    nirs_s.to_csv(output / "nirs_accession.csv", index=False, float_format=f"%.{DIGITS}g")
    uav_s.to_csv(output / "uav_plot_flight.csv", index=False, float_format=f"%.{DIGITS}g")
    print(f"Done: {len(acc_s)} accessions, {acc_s['genus'].nunique()} genera, {len(plots_s)} plots, "
          f"{uav_s['flight_date'].nunique()} flights -> {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the original CIAT data and generate the synthetic data.")
    sub = parser.add_subparsers(dest="step", required=True)
    e = sub.add_parser("export", help="Raw CIAT files -> three-table schema")
    e.add_argument("--datafield", type=Path, required=True)
    e.add_argument("--nirs", type=Path, required=True)
    e.add_argument("--uav", type=Path, required=True)
    e.add_argument("--output", type=Path, required=True)
    s = sub.add_parser("synthesize", help="Exported tables -> synthetic data")
    s.add_argument("--inputs", type=Path, required=True)
    s.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "synthetic")
    s.add_argument("--seed", type=int, default=2024)
    a = parser.parse_args()
    if a.step == "export":
        export(a.datafield, a.nirs, a.uav, a.output)
    else:
        synthesize(a.inputs, a.output, a.seed)


if __name__ == "__main__":
    main()
