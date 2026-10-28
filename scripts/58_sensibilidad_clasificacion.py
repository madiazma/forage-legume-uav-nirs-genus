"""Script 58 - Análisis de sensibilidad de la clasificación del género a cada fuente de variación.

Repite la clasificación (logística multinomial y PLS-DA) corrigiendo el espectro por momento de muestreo, fenología,
grupo funcional o tribu; validando por fecha; con otro nivel de respuesta (tribu, grupo funcional); y separando o
agrupando las réplicas de campo de cada genotipo (UAS). Requiere 41 y 56. Lógica en ``analisis_genero.sensibilidad``.

Uso:   python 58_sensibilidad_clasificacion.py [--salida CARPETA] [--verbose]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root (analisis_genero package)

from analisis_genero.sensibilidad import main

if __name__ == "__main__":
    main()
