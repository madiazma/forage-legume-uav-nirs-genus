"""Script 66 - Análisis añadidos en la revisión del artículo.

* ``cv``: validación cruzada agrupada por especie, filtros UAS (faltantes, imputación, VIF) ajustados dentro de cada
  fold y repetición con varias particiones.
* ``complementos``: VIP del PLS-DA NIRS, NIRS en log10(1/R), acierto frente al desfase vuelo-muestreo, correlación de
  las variables UAS retenidas por el VIF con los rasgos de campo (Tablas 2 y S3) y accesiones a verificar. Requiere
  haber corrido antes los scripts 41 y 56.

La lógica vive en ``analisis_genero.revision``.

Uso:   python 66_analisis_revision.py cv [--semillas 10] [--procesos 5] [--salida CARPETA]
       python 66_analisis_revision.py complementos [--salida CARPETA]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root (analisis_genero package)

from analisis_genero.revision import main

if __name__ == "__main__":
    main()
