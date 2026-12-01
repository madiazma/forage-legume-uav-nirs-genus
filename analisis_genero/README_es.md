# `analisis_genero` — correspondencia entre la clasificación espectral y el género

> Los datos incluidos en el repositorio son **sintéticos** (ver `data/README.md`): los resultados que producen se
> parecen a los del artículo, pero no son los mismos.

Paquete que responde: **¿en qué medida los tres enfoques (UAS solo emparejado, NIRS solo, combinado)
recuperan la identidad taxonómica (género) de las 231 accesiones de los 15 géneros con ≥ 5 accesiones?** Lo hace de
dos maneras y las compara:

| Script | Pregunta | El género se usa… |
|---|---|---|
| `40_clasificacion_no_supervisada_genero.py` | ¿Los clústeres formados **sin** ver el género corresponden a géneros? | solo después de agrupar, para nombrar y evaluar |
| `41_clasificacion_supervisada_genero.py` | ¿Un clasificador entrenado con género lo predice en accesiones que no vio? | como etiqueta de entrenamiento |
| `42_comparacion_final_genero.py` | ¿Cómo se comparan todos los métodos y enfoques? | — (lee 40 y 41) |
| `43_robustez_agrupamiento.py` | ¿Son estables los clústeres y la alineación taxonómica? ¿Reflejan la fecha de vuelo? | solo para evaluar la persistencia |
| `56_linea_base_logistica.py` | ¿Rinden PLS-DA y RF más que una logística multinomial tradicional? | como etiqueta |
| `57_fuentes_variacion.py` | ¿Cuánto de la señal y del acierto se debe al momento, la fenología, el grupo funcional, la tribu y el genotipo? | como factor a descomponer y como etiqueta |
| `58_sensibilidad_clasificacion.py` | ¿Cuánto cambia el acierto si se corrige o se aísla cada fuente de variación? | como etiqueta |
| `59_correccion_lote_fecha.py` | ¿El agrupamiento refleja a la planta o a la fecha de adquisición (efecto de lote)? | solo para evaluar |
| `60_preprocesamiento_nirs.py` | ¿Cambian los resultados NIRS con SNV o derivadas de Savitzky-Golay? | como etiqueta y para evaluar |
| `61_metricas_por_conjunto.py` | ¿Cuánto aciertan los modelos en entrenamiento, validación y prueba? | como etiqueta |
| `62_figuras_articulo.py` | Figuras del artículo (Fig. 2-7 y S1-S3) en inglés y Times New Roman, desde los CSV ya guardados | — |
| `55_filogenia_vs_espectro.py` | ¿La distancia espectral entre géneros sigue la distancia filogenética? ¿Los errores caen entre parientes? | para calcular centroides y evaluar errores (lee 40 y 41) |
| `63_montecarlo_convergencia.py` | ¿El acierto depende de la partición? ¿Puede el pipeline completo producirlo por azar (permutación de etiquetas)? | como etiqueta (real y permutada) |
| `66_analisis_revision.py` | ¿Se mantiene el acierto con especies no vistas (CV agrupada por especie) y con los filtros UAS dentro del fold? VIP, log(1/R), desfase, Tablas 2 y S3 | como etiqueta |

## Requisitos

Python 3.11+, `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `patsy`, `matplotlib`, `openpyxl`.
Los datos de entrada son tres tablas (parcelas, UAS por parcela x vuelo, NIRS por accesión; esquema en
`data/README.md`). El repositorio trae una versión **sintética** (`data/synthetic/`), porque los datos originales de
CIAT no se pueden publicar; con la variable de entorno `TESIS_DRON_DATOS` se apunta a otra carpeta con el mismo esquema.

## Uso

```
python scripts/40_clasificacion_no_supervisada_genero.py   # ~1 min
python scripts/41_clasificacion_supervisada_genero.py      # ~2 min (validación cruzada anidada)
python scripts/42_comparacion_final_genero.py              # requiere 40 y 41
python scripts/43_robustez_agrupamiento.py                 # ~4 min (bootstrap de 500 iteraciones)
python scripts/55_filogenia_vs_espectro.py                 # ~1 min; requiere 40 y 41 (--reconstruir recalcula D_filo)
python scripts/56_linea_base_logistica.py                  # ~3 min; requiere 41 (logística multinomial de referencia)
python scripts/57_fuentes_variacion.py                     # ~7 min; requiere 41 y 56 (--partes C corre solo el GAM)
python scripts/58_sensibilidad_clasificacion.py            # ~20 min; requiere 41 y 56 (escenarios de sensibilidad)
python scripts/59_correccion_lote_fecha.py                 # < 1 min (agrupamiento corregido por fecha)
python scripts/60_preprocesamiento_nirs.py                 # ~2 min (SNV y derivada de Savitzky-Golay)
python scripts/61_metricas_por_conjunto.py                 # ~1 min (entrenamiento / validación / prueba)
python scripts/62_figuras_articulo.py                      # < 1 min (figuras del artículo; --idioma es para la tesis)
python scripts/63_montecarlo_convergencia.py              # ~2 h con 10 núcleos (100 particiones + 100 permutaciones)
python scripts/66_analisis_revision.py cv                 # ~1 h con 5 núcleos (CV por género vs. por especie, 10 particiones)
python scripts/66_analisis_revision.py complementos       # ~5 min; requiere 41 y 56
python -m unittest discover -s tests -v              # pruebas del paquete
```

Las rutas se definen en `config.py` (variables de entorno `TESIS_DRON_RAIZ`, `TESIS_DRON_DATOS` y `TESIS_DRON_SALIDA`).
Todas las salidas van a `results/` (no versionada). Solo entran las accesiones de géneros con ≥ 5 accesiones
(`config.MIN_ACCESIONES_INCLUIR`, variable `TESIS_DRON_MIN_ACCESIONES`).

## Metodología (alineada con el artículo)

* **Emparejamiento temporal** (`datos.py`, sección 2.4): cada accesión usa el vuelo UAS más cercano a su fecha de
  muestreo NIRS (mediana entre réplicas) y la media de sus réplicas de campo en ese vuelo.
* **Espacios de entrada** (`datos.py`, secciones 2.5.1–2.5.2): UAS → reducción de redundancia → VIF < 10 → PCA 90 %;
  NIRS → estandarizar → PCA 95 %; combinado → PCA por fuente → estandarizar cada bloque → PCA 90 %.
* **Agrupamiento** (sección 2.6): k-means con 25 inicializaciones y semilla fija; Ward para comparar; k* = mayor silueta.
* **Validez externa** (sección 2.8): silueta contra género (géneros con ≥ 3 accesiones), ARI, NMI,
  homogeneidad/completitud/V-measure y enriquecimiento de Fisher unilateral con FDR (Benjamini-Hochberg) sobre
  **todas** las comparaciones clúster × género con ≥ 2 accesiones.
* **Nivel género no supervisado:** k = nº de géneros con ≥ 5 accesiones (15; con la colección filtrada coincide con el
  nº total de géneros). Cada clúster
  se nombra con el género con el que más coincide (asignación húngara 1 a 1). Como esa asignación **siempre** da
  un acierto positivo, se compara con una **prueba de permutación** (1000 barajados del género): se reporta el
  percentil 95 del azar y el valor p.
* **Supervisado:** PLS-DA y Random Forest (200 árboles,
  clases balanceadas). Validación cruzada estratificada de 5 folds; en PLS-DA, el número de componentes (1–160) se
  elige en un CV interno **solo con datos de entrenamiento** y la estandarización también se ajusta solo con ellos.
  Cada accesión se predice con un modelo que no la vio.
* **Referencias de azar:** predecir siempre el género más frecuente, y predecir al azar según las frecuencias
  (Σ pᵢ²). El acierto se reporta **por género**, sin agrupar géneros, y como acierto balanceado.

## Salidas (`results/`)

| Prefijo | Archivo | Contenido |
|---|---|---|
| 40 | `seleccion_k` (csv, png/pdf) | Silueta y WCSS de k = 2..10 por enfoque |
| 40 | `metricas_particion_optima.csv` | Tabla 3.1 ampliada: métricas internas y externas en k* |
| 40 | `enriquecimiento_taxonomico[_significativo].csv` | Tabla 3.5 (Fisher/FDR): todas las comparaciones y las significativas |
| 40 | `metricas_asignacion_genero.csv` | Acierto de la asignación clúster → género, azar por permutación, ARI/NMI |
| 40 | `asignacion_genero_por_cluster.csv`, `recall_por_genero.csv`, `confusiones.csv`, `predicciones_por_accesion.csv` | Detalle |
| 40 | `mapa_genero_asignado`, `recall_por_genero` (png/pdf) | Figuras |
| 41 | `metricas_clasificacion_supervisada.csv` | Acierto, acierto balanceado, líneas base, acierto por fold, componentes PLS |
| 41 | `recall_por_genero.csv`, `confusiones.csv`, `predicciones_por_accesion.csv` | Detalle |
| 41 | `mapa_genero_predicho_modelos` (png/pdf) | Un solo mapa: género real compartido arriba y, debajo, Random Forest (izquierda) y PLS-DA (derecha), una fila por enfoque |
| 41 | `recall_por_genero_{plsda,rf}` (png/pdf) | Acierto por género |
| 42 | `tabla_comparacion.csv`, `tabla_articulo.csv`, `tabla_31_ampliada.csv`, `recall_por_genero_todos.csv` | Comparación final |
| 42 | `comparacion_metodos` (png/pdf) | Figura comparativa |
| 43 | `resumen_robustez.csv` | ARI bootstrap (mediana, cuartiles, IC 95 %), silueta negativa, atípicos y asociación con la fecha de vuelo |
| 43 | `estabilidad_bootstrap_ari.csv`, `persistencia_generos_enriquecidos.csv`, `silueta_y_atipicos_por_accesion.csv`, `contingencia_cluster_fecha.csv` | Detalle |
| 43 | `robustez`, `cluster_vs_fecha` (png/pdf) | Figuras |
| 55 | `mantel.csv` | Mantel (Spearman) D_filo vs. D_espectral por enfoque, simple y parcial por fecha de vuelo; conjuntos `min3` y `todos` |
| 55 | `pares_generos.csv`, `distancia_filogenetica_generos.csv` | Cada par de géneros con D_filo (Ma), D_espectral, diferencia de fecha y si comparten tribu/subfamilia |
| 55 | `contraste_tribu.csv`, `comparacion_focal.csv` | Distancia espectral dentro vs. fuera de cada tribu/subfamilia (permutación); Desmodium–Tadehagi–Uraria vs. Bauhinia y Crotalaria (los géneros focales que estén en los datos) |
| 55 | `errores_distancia_filogenetica.csv`, `confusiones_con_distancia.csv` | Distancia filogenética de los errores de 40/41 frente al nulo por permutación |
| 55 | `errores_por_tribu.csv` | % de errores que quedan dentro de la tribu del género real, por tribu (solo tribus con >= 2 géneros y >= 5 errores), con p de permutación y FDR (BH) sobre todas las filas |
| 55 | `filogenia_vs_espectro` (png/pdf) | Figura |
| 55 | `matriz_confusion_plsda`, `matriz_confusion_rf` (png/pdf), `matriz_confusion_porcentaje.csv` | Matrices de confusión (% por fila = género real) de la clasificación supervisada (41), géneros en orden filogenético (subfamilia → clado → tribu según el árbol) con recuadros por tribu |
| 56 | `metricas_modelos.csv`, `tabla_articulo.csv` | Logística multinomial (PCA + L2, CV anidada), PLS-DA y RF con los mismos folds: acierto y acierto balanceado (IC 95 % bootstrap estratificado por género), F1 macro, kappa |
| 56 | `comparacion_pareada.csv` | PLS-DA y RF frente a la logística: Δ acierto (IC 95 % pareado) y McNemar exacto con Holm |
| 56 | `predicciones_logistica.csv`, `recall_por_genero.csv`, `comparacion_linea_base` (png/pdf) | Detalle y figura |
| 57 | `particion_varianza_accesion.csv`, `particion_secuencial_accesion.csv` | Varianza espectral (R² ajustado) de momento, fenología, grupo funcional y taxonomía: fracción sola, única (Freedman-Lane) y compartida; y secuencial momento → fenología → grupo funcional → tribu → género |
| 57 | `particion_varianza_parcela_uas.csv` | UAS por parcela × vuelo (réplicas): fecha, estado fenológico, grupo funcional, tribu, género, genotipo, fecha × genotipo y residuo entre réplicas, en dos órdenes |
| 57 | `gam_acierto_terminos.csv`, `gam_acierto_efectos_marginales.csv`, `gam_acierto_curvas.csv` | GAM logístico penalizado (previa N(0, 2.5²)) del acierto: devianza explicada única por término, efectos marginales medios P75 vs. P25 / nivel vs. referencia y curvas parciales, con IC 95 % por bootstrap de géneros |
| 57 | `multinomial_modelos.csv`, `multinomial_contribucion_unica.csv` | Logística multinomial del género con espectro, covariables o ambos: acierto y contribución única de cada bloque |
| 57 | `covariables_por_accesion.csv`, `tabla_articulo_particion.csv`, `fuentes_variacion`, `gam_acierto` (png/pdf) | Covariables usadas, tabla para el artículo (en inglés) y figuras |
| 58 | `escenarios_sensibilidad.csv`, `tabla_articulo.csv`, `predicciones_escenarios.csv`, `sensibilidad` (png/pdf) | Acierto de logística y PLS-DA en cada escenario (corrección por cada fuente, respuesta tribu / grupo funcional, genotipo) y Δ frente a la base |
| 59 | `correccion_lote_fecha.csv`, `correccion_lote_fecha` (png/pdf) | Agrupamiento sin corregir y corregido por lote (ajuste de ubicación y escala por fecha, base de ComBat): k*, índices internos, ARI/NMI con el género, pares Fisher, asignación 1 a 1 con permutación y V de Cramér con la fecha |
| 60 | `preprocesamiento_nirs.csv`, `preprocesamiento_nirs` (png/pdf) | NIRS crudo, SNV, 1.ª derivada SG (17 nm, grado 2) y SNV + derivada: agrupamiento (silueta, NMI) y clasificación (PLS-DA y logística, CV anidada) |
| 63 | `63_montecarlo_iteraciones.csv`, `63_montecarlo_convergencia.csv`, `63_montecarlo_distribucion` (png/pdf) | Acierto en 100 particiones distintas y con los géneros permutados (y-randomization); p = (1 + #nulo ≥ observado) / (R + 1) |
| 66 | `66_cv_resumen.csv`, `66_cv_tabla.csv`, `66_cv_predicciones.csv`, `66_acierto_por_genero_nirs.csv` | Acierto con folds estratificados por género frente a agrupados por especie, con los filtros UAS globales o ajustados dentro del fold |
| 66 | `66_vip_plsda_nirs.csv`, `66_vip_rangos.csv`, `66_nirs_log1R.csv`, `66_acierto_vs_desfase.csv` | VIP por longitud de onda, NIRS en log(1/R) y acierto frente al desfase vuelo-muestreo |
| 66 | `66_tabla_2_uas_vs_rasgos.csv`, `66_tabla_S3_uas_vs_rasgos.csv`, `66_accesiones_a_verificar.csv` | Spearman (FDR) entre las variables UAS retenidas por el VIF y los rasgos de campo; accesiones con género predicho distinto del registrado |
| 61 | `metricas_por_conjunto_por_fold.csv`, `metricas_prueba_agrupada.csv`, `resumen_por_conjunto.csv`, `metricas_por_conjunto.xlsx`, `acierto_por_conjunto` (png/pdf) | Acierto, acierto balanceado, F1, precisión, exhaustividad, kappa y MCC en entrenamiento (80 %), validación (16 % × 5) y prueba (20 %) |

La distancia filogenética sale del megaárbol fechado de Smith & Brown (2018, *Am. J. Bot.* 105: 302-314; ALLMB v0.1,
`data/phylogeny/ALLMB_SmithBrown2018_v0.1.tre`, no incluido; se descarga del repositorio de los autores): mediana de la distancia patrística entre especies de cada par de
géneros (hasta 50 por género, semilla fija; cambiar la semilla altera la matriz en < 0.001 Ma). La matriz derivada
(`data/phylogeny/distancia_filogenetica_generos_ALLMB.csv`) se reutiliza en cada corrida. La clasificación en tribus
(solo para agrupar pares y errores) sigue LPWG (2017, *Taxon* 66: 44-77).

## Línea base, fuentes de variación y sensibilidad (scripts 56-58)

* **56 — línea base tradicional.** La identificación del género es un problema de clasificación multiclase; su modelo
  de referencia es la **regresión logística multinomial**. Con 2151 bandas y ~185 accesiones de entrenamiento no tiene
  solución sin regularizar, así que se ajusta sobre componentes principales con penalización L2; el número de
  componentes y C se eligen en un CV interno anidado (igual que los componentes de PLS-DA) y los folds externos son los
  mismos del 41, lo que permite comparar accesión por accesión (McNemar exacto + Holm, bootstrap pareado).
* **57 — fuentes de variación.** Covariables por accesión (`datos.cargar_covariables`): momento de muestreo
  (`fecha_muestreo`), fenología (ciclo a 50 % de floración y días desde floración al muestreo), grupo funcional
  (`tipo_planta`: herbácea / trepadora / arbustiva; alternativa: `habito`), tribu (LPWG 2017) y género. El genotipo
  solo se separa del error con las réplicas de campo (UAS por parcela); NIRS es una muestra compuesta por accesión.
  **Importante:** fecha de muestreo ≈ siembra + ciclo + días desde floración y hay solo 3 fechas de siembra, así que
  momento y fenología están confundidos por diseño: gran parte de su efecto
  aparece como varianza **compartida**, no única. Esto es un resultado, no un error del análisis.
* **58 — sensibilidad.** Cada fuente se "apaga" corrigiendo el espectro por ella (residuos ajustados solo con el
  entrenamiento de cada fold) y se mide cuánto cae el acierto; además, otros niveles de respuesta y el efecto de
  memorizar genotipos (réplicas en folds distintos frente a CV agrupado por accesión).

* **59 — efecto de lote.** Si los clústeres reproducen la fecha de vuelo (V de Cramér alta), al estandarizar cada
  variable dentro de su fecha antes de agrupar la V cae y se ve cuánto de la correspondencia con el género sobrevive.
  Como la fecha está confundida con el genotipo, el resultado corregido es una cota conservadora.
* **60 — preprocesamiento NIRS.** Los análisis principales usan reflectancia sin preprocesar; aquí se repiten agrupamiento y
  clasificación con SNV, 1.ª derivada de Savitzky-Golay y ambas. Si la silueta baja con el preprocesamiento, parte de la
  separabilidad del espectro crudo venía de la línea base y la dispersión de luz.
* **61 — métricas por conjunto.** Solo se reporta el acierto de prueba; validación ≈ prueba indica que la selección de
  hiperparámetros no infló el resultado, y el entrenamiento cercano al 100 % es memorización esperable.

Referencias de método: Borcard, Legendre & Drapeau (1992) *Ecology* 73: 1045-1055 y Peres-Neto et al. (2006) *Ecology*
87: 2614-2625 (partición de varianza con R² ajustado); Freedman & Lane (1983) *J. Bus. Econ. Stat.* 1: 292-298
(permutación de residuos); Wood (2017) *Generalized Additive Models*, 2.ª ed. (GAM); Gelman et al. (2008) *Ann. Appl. Stat.* 2: 1360-1383 (previa débil contra la separación); Olejnik & Algina (2003) *Psychol. Methods* 8: 434-447 (ω²); McNemar (1947) *Psychometrika*
12: 153-157; Holm (1979) *Scand. J. Stat.* 6: 65-70; Hastie, Tibshirani & Friedman (2009) *The Elements of Statistical
Learning*, 2.ª ed. (logística multinomial regularizada); Johnson, Li & Rabinovic (2007) *Biostatistics* 8: 118-127
(ComBat); Barnes, Dhanoa & Lister (1989) *Appl. Spectrosc.* 43: 772-777 (SNV); Savitzky & Golay (1964) *Anal. Chem.* 36:
1627-1639; Rinnan, van den Berg & Engelsen (2009) *TrAC* 28: 1201-1222 (preprocesamiento NIRS).

## Rango de k

k* se elige con k = 2 a 7 (`config.K_MAX_ANALISIS`); las siluetas de k = 2 a 10 se guardan en `40_seleccion_k.csv` y el
pipeline avisa por pantalla si con k = 2 a 10 cambiaría el k* de algún enfoque.

## Cómo interpretar las métricas

* `n_variables_entrada` es lo que entra a cada modelo (UAS: las variables que quedan tras el VIF, 30 con los datos
  originales; NIRS: 2151 bandas; combinado: ambas), no las 101 variables UAS crudas.
* **Acierto (`accuracy`)**: proporción de accesiones cuyo género se recupera; la clase mayoritaria es *Desmodium*
  (38 de 231, 16.5 %).
  **Acierto balanceado**: promedio del recall de cada género; no lo domina la clase mayoritaria y por eso es mucho menor.
* **ARI** corrige por azar (≈ 0 sin relación con el género). **NMI** no lo hace del todo: tiende a subir cuando el método
  usa muchos grupos/géneros distintos, así que conviene apoyarse en ARI, acierto y acierto balanceado.
* El acierto de la asignación clúster → género se compara con el **percentil 95 del azar por permutación**; el de los modelos
  supervisados, con las líneas base (género más frecuente, y azar proporcional Σ pᵢ²).

## Robustez (script 43)

* El bootstrap tiene semilla fija (`config.SEMILLA`): los resultados se reproducen exactamente. ARI y enriquecimiento se evalúan
  sobre las accesiones distintas de cada remuestra (~63 % de la colección), así que la **persistencia de los géneros es conservadora**.
* **Estabilidad ≠ estructura biológica.** Una mediana de ARI alta puede deberse a que los clústeres siguen la fecha de vuelo: la
  V de Cramér entre clúster y fecha asignada la cuantifica.

## Gini frente a entropía (script 44)

Ambos son criterios de partición de los árboles. Se comparan la importancia de variables (Spearman de todas las variables y coincidencia del top-15), el acierto al predecir el clúster y el acierto al clasificar el género. Con variables muy correlacionadas (bandas NIRS contiguas) los rankings pueden diferir aunque el acierto sea igual: conviene reportar el criterio usado.

## Limitaciones que conviene declarar

* Solo entran los géneros con ≥ 5 accesiones: los resultados no dicen nada de los géneros raros de la colección, que
  no se pueden aprender en validación cruzada.
* En UAS la fecha de vuelo asignada depende del ciclo hasta floración (rasgo genotípico): parte de lo que aprende
  un modelo UAS puede ser la fecha de adquisición y no una firma espectral del género (scripts 43, 57 y 59).
* Es una sola partición de validación cruzada con semilla fija; con tan pocas accesiones por género, los
  porcentajes de cada género individual son inestables.
* La asignación clúster → género usa el género para nombrar los clústeres, así que su acierto es algo optimista
  incluso descontando el azar; la prueba de permutación lo acota pero no lo elimina.

## Idioma y tipografía de las figuras

Todas las figuras usan Times New Roman (`config.FUENTE_FIGURAS`). Las del artículo salen en inglés por defecto
(`config.IDIOMA_FIGURAS = "en"`); para la tesis, `python 62_figuras_articulo.py --idioma es` o la variable de entorno
`TESIS_DRON_IDIOMA_FIGURAS=es`. El título general de cada figura no se dibuja (`config.TITULO_GENERAL_FIGURAS = False`)
porque en el artículo lo lleva el pie de figura.
