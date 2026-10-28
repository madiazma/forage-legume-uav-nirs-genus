"""Script 55 - Distancia filogenética vs. distancia espectral (UAS, NIRS, combinado) entre géneros.

Mantel (simple y parcial por fecha de vuelo) entre la distancia filogenética del megaárbol fechado de Smith & Brown
(2018) y la distancia entre centroides espectrales de género; contraste por tribu (p. ej. Desmodieae); y distancia
filogenética de los errores de asignación de los pipelines 40 y 41. La lógica vive en ``analisis_genero.filogenia``.

Uso:   python 55_filogenia_vs_espectro.py [--salida CARPETA] [--verbose] [--reconstruir]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root (analisis_genero package)

from analisis_genero.filogenia import main

if __name__ == "__main__":
    main()
