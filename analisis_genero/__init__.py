"""Correspondencia entre clasificación espectral (UAS, NIRS, combinado) e identidad taxonómica (género).

Módulos
-------
config          Rutas, semillas, rangos y umbrales (un solo lugar).
datos           Carga de datos y construcción de los tres enfoques (variables originales y espacio PCA).
metricas        Métricas de agrupamiento, validez externa, enriquecimiento taxonómico y clasificación.
modelos         PLS-DA y Random Forest con validación cruzada anidada (sin fuga de información).
graficos        Estilo común y figuras (mapas del Lote O3, acierto por género, comparación).
no_supervisado  Pipeline 40: clústeres no supervisados y su correspondencia con el género.
supervisado     Pipeline 41: clasificación supervisada del género.
comparacion     Pipeline 42: comparación final de todos los métodos y enfoques.
filogenia       Pipeline 55: distancia filogenética vs. distancia espectral entre géneros (Mantel, errores).
logistica       Pipeline 56: línea base de regresión logística multinomial frente a PLS-DA y RF.
fuentes_variacion Pipeline 57: partición de varianza, GAM del acierto y descomposición multinomial.
sensibilidad    Pipeline 58: sensibilidad del acierto a cada fuente de variación.
lote            Pipeline 59: agrupamiento corregido por el efecto de lote (fecha de adquisición).
preprocesamiento Pipeline 60: sensibilidad de NIRS al preprocesamiento espectral (SNV, Savitzky-Golay).
conjuntos       Pipeline 61: métricas en entrenamiento, validación y prueba.
"""

__all__ = ["config", "datos", "metricas", "modelos", "graficos", "no_supervisado", "supervisado", "comparacion",
           "filogenia", "logistica", "fuentes_variacion", "sensibilidad", "lote", "preprocesamiento", "conjuntos", "figuras_articulo"]
