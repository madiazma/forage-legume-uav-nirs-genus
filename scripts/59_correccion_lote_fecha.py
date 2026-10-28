"""Script 59 - Corrección del efecto de lote (fecha de adquisición) antes del agrupamiento.

La lógica vive en ``analisis_genero.lote``; este archivo solo la ejecuta.

Uso:   python 59_correccion_lote_fecha.py [--salida CARPETA] [--verbose]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root (analisis_genero package)

from analisis_genero.lote import main

if __name__ == "__main__":
    main()
