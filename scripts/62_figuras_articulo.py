"""Script 62 - Figuras del artículo (en inglés y en Times New Roman) redibujadas desde las tablas ya guardadas.

La lógica vive en ``analisis_genero.figuras_articulo``; este archivo solo la ejecuta. Requiere haber corrido antes
los pipelines 40, 41, 43, 55, 57 y 58.

Uso:   python 62_figuras_articulo.py [--salida CARPETA] [--idioma en|es]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root (analisis_genero package)

from analisis_genero.figuras_articulo import main

if __name__ == "__main__":
    main()
