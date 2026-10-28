"""Script 61 - Métricas de clasificación en entrenamiento, validación y prueba (CV anidada 5 x 5).

La lógica vive en ``analisis_genero.conjuntos``; este archivo solo la ejecuta.

Uso:   python 61_metricas_por_conjunto.py [--salida CARPETA] [--verbose]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root (analisis_genero package)

from analisis_genero.conjuntos import main

if __name__ == "__main__":
    main()
