import re
import pandas as pd
import numpy as np

ABSORBANCE_PATH = "../../data/raw/NIRS_absorbance_QualitySpec.txt"
PATH_DATAFIELD = "../../data/raw/DataField.xlsx"


def load_reflectance():
    absorbance = pd.read_csv(ABSORBANCE_PATH, sep="\t", index_col=0)
    valid_columns = [c for c in absorbance.columns if str(c).strip().lstrip("-").isdigit()]
    absorbance = absorbance[valid_columns]
    absorbance.columns = absorbance.columns.astype(int)
    return 10 ** (-absorbance)


def extract_nirs_sample_id(name_row):
    m = re.search(r"_(\d+)\.ASD\.abs", str(name_row))
    return int(m.group(1)) if m else None


def load_crosswalk_accession():
    df = pd.read_excel(PATH_DATAFIELD, sheet_name="Accesiones")
    df["nirs_sample_id"] = pd.to_numeric(df["NIRS_sample_ID"], errors="coerce")
    df = df.dropna(subset=["nirs_sample_id"])
    df["nirs_sample_id"] = df["nirs_sample_id"].astype(int)
    return df[["ACCESSION", "GENUS", "SPECIES", "nirs_sample_id"]].rename(
        columns={"ACCESSION": "accession", "GENUS": "genus", "SPECIES": "species"})


def main():
    reflectance = load_reflectance()
    reflectance = reflectance.copy()
    reflectance["nirs_sample_id"] = [extract_nirs_sample_id(i) for i in reflectance.index]
    reflectance = reflectance.dropna(subset=["nirs_sample_id"])
    reflectance["nirs_sample_id"] = reflectance["nirs_sample_id"].astype(int)

    crosswalk = load_crosswalk_accession()
    band_columns = [c for c in reflectance.columns if c != "nirs_sample_id"]
    joined = reflectance.merge(crosswalk, on="nirs_sample_id", how="inner")

    profile_accession = joined.groupby("accession")[band_columns].mean()
    n_replicates = joined.groupby("accession").size().rename("n_replicates_nirs")
    genus_species = joined[["accession", "genus", "species"]].drop_duplicates(subset="accession").set_index("accession")

    table_final = pd.concat([genus_species, n_replicates, profile_accession], axis=1).reset_index()
    table_final.to_csv("table_accession_NIRS_reflectance.csv", index=False)
    print(f"table_accession_NIRS_reflectance.csv -> {table_final.shape}")


if __name__ == "__main__":
    main()
