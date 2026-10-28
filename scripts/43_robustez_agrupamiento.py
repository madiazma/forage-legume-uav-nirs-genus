"""Script 43 - Robustez y estabilidad del agrupamiento.

Bootstrap con semilla fija (estabilidad del ARI), persistencia de los géneros enriquecidos, silueta individual y
atípicos (Mahalanobis) y confusión entre clúster y fecha de vuelo, para UAS solo, NIRS solo y combinado.
La lógica vive en el paquete ``analisis_genero``; este archivo solo lo ejecuta.

Uso:   python 43_robustez_agrupamiento.py [--salida CARPETA] [--verbose]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root (analisis_genero package)

from analisis_genero.robustez import main

if __name__ == "__main__":
    main()
