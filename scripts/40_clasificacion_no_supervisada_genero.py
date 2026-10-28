"""Script 40 - Clústeres no supervisados y su correspondencia con el género.

Selección de k, métricas internas, validez externa contra género (silueta, ARI, NMI, Fisher/FDR) y
asignación clúster -> género con prueba de permutación, para UAS solo, NIRS solo y combinado.
La lógica vive en el paquete ``analisis_genero``; este archivo solo lo ejecuta.

Uso:   python 40_clasificacion_no_supervisada_genero.py [--salida CARPETA] [--verbose]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root (analisis_genero package)

from analisis_genero.no_supervisado import main

if __name__ == "__main__":
    main()
