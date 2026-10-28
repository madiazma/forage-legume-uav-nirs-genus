"""Script 57 - Fuentes de variación: momento de muestreo, fenología, grupo funcional, tribu, género y genotipo.

A. Partición de la varianza espectral por accesión (R² ajustado: fracción única y compartida, Freedman-Lane).
B. Partición por parcela en UAS (réplicas de campo): separa el genotipo del error entre réplicas.
C. GAM binomial del acierto de clasificación (tamaño de efecto de cada fuente, IC por bootstrap de géneros).
D. Descomposición multinomial de la capacidad predictiva (contribución única de cada bloque).
Requiere haber corrido 41 y 56. La lógica vive en ``analisis_genero.fuentes_variacion``.

Uso:   python 57_fuentes_variacion.py [--salida CARPETA] [--verbose]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root (analisis_genero package)

from analisis_genero.fuentes_variacion import main

if __name__ == "__main__":
    main()
