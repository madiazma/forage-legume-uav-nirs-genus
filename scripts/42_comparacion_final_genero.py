"""Script 42 - Comparación final de métodos y enfoques frente al género.

Une los resultados de los scripts 40 (no supervisado) y 41 (supervisado) en una sola tabla y una sola figura.
Requiere haber corrido antes 40 y 41. La lógica vive en el paquete ``analisis_genero``.

Uso:   python 42_comparacion_final_genero.py [--salida CARPETA]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root (analisis_genero package)

from analisis_genero.comparacion import main

if __name__ == "__main__":
    main()
