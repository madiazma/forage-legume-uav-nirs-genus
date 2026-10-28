"""Script 60 - Sensibilidad de los resultados NIRS al preprocesamiento espectral (SNV, derivada de Savitzky-Golay).

La lógica vive en ``analisis_genero.preprocesamiento``; este archivo solo la ejecuta.

Uso:   python 60_preprocesamiento_nirs.py [--salida CARPETA] [--verbose]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root (analisis_genero package)

from analisis_genero.preprocesamiento import main

if __name__ == "__main__":
    main()
