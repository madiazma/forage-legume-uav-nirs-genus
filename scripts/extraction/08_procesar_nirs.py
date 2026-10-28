import re
import pandas as pd
import numpy as np

RUTA_ABSORBANCIA = "../../data/raw/NIRS_absorbance_QualitySpec.txt"   # run from scripts/extraction
RUTA_DATAFIELD = "../../data/raw/DataField.xlsx"


def cargar_reflectancia():
    absorbancia = pd.read_csv(RUTA_ABSORBANCIA, sep="\t", index_col=0)
    columnas_validas = [c for c in absorbancia.columns if str(c).strip().lstrip("-").isdigit()]
    absorbancia = absorbancia[columnas_validas]
    absorbancia.columns = absorbancia.columns.astype(int)
    return 10 ** (-absorbancia)


def extraer_nirs_sample_id(nombre_fila):
    m = re.search(r"_(\d+)\.ASD\.abs", str(nombre_fila))
    return int(m.group(1)) if m else None


def cargar_crosswalk_accesion():
    df = pd.read_excel(RUTA_DATAFIELD, sheet_name="Accesiones")
    df["nirs_sample_id"] = pd.to_numeric(df["NIRS_sample_ID"], errors="coerce")
    df = df.dropna(subset=["nirs_sample_id"])
    df["nirs_sample_id"] = df["nirs_sample_id"].astype(int)
    return df[["ACCESSION", "GENUS", "SPECIES", "nirs_sample_id"]].rename(
        columns={"ACCESSION": "accesion", "GENUS": "genero", "SPECIES": "especie"})


def main():
    reflectancia = cargar_reflectancia()
    reflectancia = reflectancia.copy()
    reflectancia["nirs_sample_id"] = [extraer_nirs_sample_id(i) for i in reflectancia.index]
    reflectancia = reflectancia.dropna(subset=["nirs_sample_id"])
    reflectancia["nirs_sample_id"] = reflectancia["nirs_sample_id"].astype(int)

    crosswalk = cargar_crosswalk_accesion()
    columnas_bandas = [c for c in reflectancia.columns if c != "nirs_sample_id"]
    unido = reflectancia.merge(crosswalk, on="nirs_sample_id", how="inner")

    perfil_accesion = unido.groupby("accesion")[columnas_bandas].mean()
    n_replicas = unido.groupby("accesion").size().rename("n_replicas_nirs")
    genero_especie = unido[["accesion", "genero", "especie"]].drop_duplicates(subset="accesion").set_index("accesion")

    tabla_final = pd.concat([genero_especie, n_replicas, perfil_accesion], axis=1).reset_index()
    tabla_final.to_csv("tabla_accesion_NIRS_reflectancia.csv", index=False)
    print(f"tabla_accesion_NIRS_reflectancia.csv -> {tabla_final.shape}")


if __name__ == "__main__":
    main()
