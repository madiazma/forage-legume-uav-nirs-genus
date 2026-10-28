"""Script 56 - Línea base tradicional: regresión logística multinomial vs. PLS-DA y Random Forest.

Regresión logística multinomial (PCA + L2, número de componentes y C elegidos en CV anidada) con los mismos folds
externos del script 41, comparada accesión por accesión con PLS-DA y Random Forest (McNemar exacto con Holm e
IC 95 % bootstrap pareado). Requiere haber corrido antes el 41. La lógica vive en ``analisis_genero.logistica``.

Uso:   python 56_linea_base_logistica.py [--salida CARPETA] [--verbose]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root (analisis_genero package)

from analisis_genero.logistica import main

if __name__ == "__main__":
    main()
