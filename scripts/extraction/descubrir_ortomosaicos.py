"""
Descubrimiento de ortomosaicos O3Multi
=========================================
Escanea la carpeta de ortomosaicos y arma un diccionario {fecha_iso: ruta}
a partir de archivos nombrados 'O3MultiDDMMAAAA...' (ej. O3Multi15092024.tif).

Solo se consideran archivos cuyo nombre empieza con 'O3Multi'; cualquier
otro archivo en la carpeta se ignora.
"""

import re
from pathlib import Path

PATRON_NOMBRE = re.compile(r"^O3Multi(\d{2})(\d{2})(\d{4})", re.IGNORECASE)


def descubrir_ortomosaicos(carpeta, extensiones=(".tif", ".tiff")):
    """
    carpeta      : ruta a la carpeta de ortomosaicos (str o Path)
    extensiones  : extensiones de archivo raster a considerar

    Retorna un dict {fecha_iso ('YYYY-MM-DD'): ruta_completa}, ordenado
    cronológicamente. Lanza un aviso si dos archivos caen en la misma fecha.
    """
    carpeta = Path(carpeta)
    encontrados = {}

    for archivo in sorted(carpeta.iterdir()):
        if archivo.suffix.lower() not in extensiones:
            continue

        coincidencia = PATRON_NOMBRE.match(archivo.stem)
        if not coincidencia:
            continue  # no es un O3Multi... -> se ignora

        dia, mes, anio = coincidencia.groups()
        fecha_iso = f"{anio}-{mes}-{dia}"

        if fecha_iso in encontrados:
            print(f"AVISO: fecha duplicada {fecha_iso} -> "
                  f"'{encontrados[fecha_iso].name}' y '{archivo.name}'. "
                  f"Se conserva el primero encontrado.")
            continue

        encontrados[fecha_iso] = archivo

    # ordenar cronológicamente
    return dict(sorted(encontrados.items(), key=lambda kv: kv[0]))


if __name__ == "__main__":
    # --- prueba de humo con nombres de archivo simulados ---
    import tempfile

    nombres_prueba = [
        "O3Multi15092024_transparent_mosaic_group1.tif",
        "O3Multi01072024.tif",
        "O3Multi20112024.tif",
        "otra_cosa_no_relacionada.tif",
        "O3RGB15092024.tif",  # no debe coincidir (no es Multi)
    ]

    with tempfile.TemporaryDirectory() as tmp:
        carpeta_tmp = Path(tmp)
        for nombre in nombres_prueba:
            (carpeta_tmp / nombre).touch()

        resultado = descubrir_ortomosaicos(carpeta_tmp)

        print("Ortomosaicos O3Multi encontrados (orden cronológico):")
        for fecha, ruta in resultado.items():
            print(f"  {fecha} -> {ruta.name}")
