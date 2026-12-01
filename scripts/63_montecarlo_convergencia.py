"""Script 63 - Particiones repetidas y prueba de permutación de etiquetas (y-randomization).

Repite la CV anidada 5 x 5 de PLS-DA, logística (PCA + L2) y Random Forest con R semillas distintas y con los géneros
permutados al azar, para ver si el acierto depende de la partición y si el pipeline completo puede producirlo por azar.
La lógica vive en ``analisis_genero.montecarlo``. Se reanuda si se interrumpe.

Uso:   python 63_montecarlo_convergencia.py [--iteraciones 100] [--procesos 15] [--salida CARPETA] [--verbose]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root (analisis_genero package)

from analisis_genero.montecarlo import main

if __name__ == "__main__":
    main()
