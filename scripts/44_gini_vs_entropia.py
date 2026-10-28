"""Script 44 - Random Forest: criterio de partición Gini frente a entropía.

Compara ambos criterios en la importancia de variables que discriminan los clústeres, en el acierto al predecir
el clúster y en la clasificación del género, para UAS solo, NIRS solo y combinado.
La lógica vive en el paquete ``analisis_genero``; este archivo solo lo ejecuta.

Uso:   python 44_gini_vs_entropia.py [--salida CARPETA] [--verbose]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root (analisis_genero package)

from analisis_genero.criterio_rf import main

if __name__ == "__main__":
    main()
