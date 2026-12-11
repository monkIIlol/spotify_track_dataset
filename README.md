# Spotify Tracks · ¿Qué canciones conviene revisar para promoción?

**MLY1101 · Machine Learning · Evaluación Final Transversal · Caso C · Grupo 5**  
Vicente Tapia · Diego Torres · Cristian Urcullú

[Notebook ejecutado](notebooks/Spotify_EFT_G5.ipynb) · [Resultados](models/comparacion_global.csv) · [Repositorio del proyecto](https://github.com/monkIIlol/spotify_track_dataset)

## 1. Resumen ejecutivo

**Referencia de resultados.** Este documento, las tablas CSV y las salidas visibles del notebook describen la misma ejecución local completa (incluido el ranking). Al volver a ejecutar en otro entorno, pueden cambiar ligeramente las métricas; el notebook muestra las cifras de la ejecución actual. Las mediciones de búsqueda recuperadas conservan su procedencia. No se deben mezclar cifras de ejecuciones distintas en una misma comparación.

**Recomendamos conservar Random Forest para analizar la popularidad observada y mantener la revisión editorial antes de descartar canciones.** El bosque reduce el error absoluto medio (MAE) de 17,117 a 9,636 puntos frente a predecir siempre la mediana. La mejora es de un 43,7 % en las 17.948 pistas de prueba. Su utilidad cambia cuando la decisión exige detectar canciones de alta popularidad.

En una simulación retrospectiva, 203 de las 263 pistas que el modelo situó sobre 60 puntos realmente superaban ese nivel. Sin embargo, otras 1.530 también lo superaban y quedaron fuera. La selección resulta precisa entre las canciones que marca, pero pierde casi nueve de cada diez casos buscados. El equipo editorial necesita evaluar ese costo antes de usar una regla de exclusión.

Al revisar el 5 % mejor puntuado, XGBoost de 450 rondas identifica 465 canciones sobre 60 frente a 440 de Random Forest y 86,6 esperadas al azar. Al 20 % el bosque recupera más. La elección para priorizar depende del cupo editorial.

La fuente describe una fotografía del catálogo. Para saber qué canciones destacarán después de una decisión, proponemos registrar qué datos estaban disponibles al decidir, qué exposición recibió cada pista y cómo evolucionó después.

## 2. Problema, objetivos e indicadores

El equipo editorial dispone de espacios limitados en playlists. Quiere priorizar canciones con buen desempeño y revisar la diversidad de su selección. Distinguimos tres objetivos.

1. Estimar la popularidad observada de una pista con atributos musicales y de contexto. Medir la mejora frente a una referencia simple.
2. Comprender el aporte del audio y del género y describir perfiles sonoros sin utilizar la popularidad para formarlos.
3. Determinar qué evidencia falta para recomendar una política de promoción.

Antes de un piloto habría que fijar el universo elegible, el cupo K, la fecha de decisión, el horizonte de seguimiento y qué desempeño posterior cuenta como éxito. Con esas condiciones se podrían calcular los siguientes indicadores.

| Indicador propuesto | Cálculo | Decisión que orienta |
|---|---|---|
| Precisión entre las K seleccionadas | Éxitos posteriores seleccionados / K | Cuánto se aprovecha el cupo |
| Cobertura de éxitos | Éxitos posteriores seleccionados / todos los éxitos posteriores elegibles | Cuántas oportunidades se pierden |
| Diferencia frente a selección editorial | Precisión del modelo menos precisión editorial, con igual cupo y horizonte | Si conviene ensayar otra priorización |

El archivo carece de decisiones, cupos y mediciones posteriores. Los tres indicadores quedan propuestos. Una diferencia observada entre listas tampoco identifica por sí sola el efecto causal de promocionar una canción.

## 3. Fuente y trabajo colaborativo

Usamos [Spotify Tracks Dataset de maharshipandya en Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset/data). El [CSV incluido](data/Spotify_Tracks_Dataset.csv) contiene las 114.000 filas originales. Las 21 columnas del archivo incluyen un índice exportado. Hay exactamente 1.000 filas por cada uno de los 114 géneros. Esa composición condiciona las comparaciones con el catálogo comercial.

GitHub permite mantener una versión común del código, los datos y el informe, revisar diferencias y asociar los resultados a una versión concreta. El notebook conserva código, figuras e interpretación juntos para facilitar la revisión cruzada. Los registros de Colab permiten recuperar mediciones de la búsqueda inicial. Las tablas distinguen su procedencia de los cálculos locales.

## 4. Calidad, preparación y exploración

La unidad original es una relación pista–género. Eliminar identificadores repetidos desde el inicio habría descartado etiquetas válidas. La preparación se realizó en tres etapas.

| Etapa | Filas | Decisión |
|---|---:|---|
| Archivo original | 114.000 | Conservar una copia sin cambios y excluir el índice de la comparación |
| Relaciones válidas | 113.549 | Retirar 450 duplicados de contenido y una fila de duración cero con tres campos faltantes |
| Base analítica | 89.740 | Una fila por `track_id`, con todos sus géneros y la mediana de popularidad |

En 720 identificadores aparecieron valores diferentes de popularidad. En 673 la diferencia máxima era un punto. Sin fechas que permitan identificar la medición más reciente, la mediana resume las observaciones. Se conservaron los rangos para auditoría y se excluyeron de los predictores.

![Distribución de popularidad por pista](images/01_distribucion_popularity.png)

- **Extremos.** Hay 9.393 pistas con popularidad cero y solo 501 sobre 80. Se mantuvieron los ceros por falta de evidencia de error. Las 4.225 duraciones fuera del intervalo intercuartílico ampliado también se conservaron porque pueden corresponder a grabaciones válidas.
- **Audio.** La mayor correlación lineal en magnitud entre los atributos de audio y la popularidad corresponde a la instrumentalidad y es débil. Esto motivó contrastar modelos lineales con árboles que permiten interacciones.
- **Género.** Los promedios difieren entre etiquetas. Para estudiar el género sin sobreponderar canciones multigénero se conservaron 114 indicadores binarios en una sola fila por pista. Su suma revela el número de etiquetas incluso al excluir el conteo explícito.

Convertimos la duración a minutos, representamos tonalidad y modo mediante categorías y tratamos el compás cero como desconocido. El tempo cero se considera faltante y se imputa con la mediana. Excluimos identificadores y textos libres para limitar la memorización. La imputación, la codificación de categorías y el escalamiento cuando corresponde se ajustan dentro de los pipelines. El vocabulario de géneros se fijó con entrenamiento y se comprobó la presencia de todas las etiquetas en cada pliegue de ajuste de ensambles.

## 5. Metodología CRISP-DM

| Fase | Decisión y evidencia en el notebook |
|---|---|
| Comprensión del negocio | Separar la estimación actual de la selección editorial futura (§0 y §9) |
| Comprensión de datos | Examinar calidad, relaciones multigénero, distribución y sesgos (§1–3 y §6–8) |
| Preparación | Consolidar pistas y construir vistas específicas para cada tarea (§4–5 y §9) |
| Modelamiento | Comparar regresiones, árboles y ensambles. Explorar perfiles con K-Means (§10–14) |
| Evaluación | Contrastar protocolos, errores por tramo, filtro y aporte de variables (§14–16) |
| Despliegue propuesto | Verificar la recarga del modelo y diseñar una validación temporal antes de decidir su uso (§17–18) |

La revisión de los primeros resultados motivó una nueva fase de modelamiento. Ampliamos la búsqueda y, al detectar coincidencias de perfiles, revisamos la estrategia de evaluación. El despliegue en producción queda pendiente.

## 6. Modelos y validación

La variable objetivo es numérica. Elegimos MAE porque expresa cuánto se desvía una estimación en puntos de popularidad y penaliza linealmente los errores. La mediana de entrenamiento, 33, es la constante que minimiza esta pérdida. Usamos R² para medir qué proporción de la variación se explica respecto de la media. Un R² de 0,502 no representa un porcentaje de canciones acertadas.

La partición con semilla 29 conserva 71.792 pistas para entrenamiento y 17.948 para prueba. Regresión Lineal permite comparar bloques de información. El árbol permite divisiones no lineales y se eligió entre seis configuraciones, con hoja mínima 30 y sin profundidad máxima explícita. Random Forest promedia árboles entrenados con muestras con reemplazo. La selección aleatoria de variables ayuda a que sus errores no coincidan del todo, lo que permite reducir la varianza al promediar. XGBoost agrega árboles secuencialmente para corregir el ajuste acumulado.

**Dos escenarios de validación.** K-Fold barajado evalúa nuevas filas del mismo conjunto de referencia. Encontramos 1.600 pistas de prueba cuyo perfil coincide con algún perfil de entrenamiento y 1.447 con todos los predictores iguales. GroupKFold mantiene juntos los perfiles idénticos en los 14 atributos de audio, estructura y contenido explícito dentro del entrenamiento. Esto limita una forma de solapamiento. Todavía pueden coincidir artistas y grabaciones similares.

La prueba histórica ya se consultó durante el desarrollo. Además, el control agrupado influyó en la elección final. Los resultados ofrecen evidencia interna y requieren confirmación con datos independientes.

### 6.1. Optimización y comparación justa

En la búsqueda inicial se evaluaron cuatro candidatos por familia. El mejor bosque alcanzó el mínimo de hoja explorado y el mejor XGBoost alcanzó los máximos de rondas y profundidad. Ampliamos en esas direcciones y medimos si la mejora persistía.

| Familia | K-Fold acumulado | GroupKFold | Cambio analizado |
|---|---:|---:|---|
| Random Forest | 10 | 8 | Hasta 160 árboles, hojas de 1 a 30 y fracciones de variables de 0,3, 0,7 y 1 en el control |
| XGBoost | 13 | 10 | Hasta 900 rondas y profundidad 8. Tasas 0,3 y 0,1 en candidatos específicos |

Dentro de cada protocolo compartimos datos, variables, preparación, pliegues y MAE. Las búsquedas fueron adaptativas y tuvieron presupuestos diferentes. La igualdad de evaluación permite comparar los candidatos medidos. El distinto número de oportunidades de búsqueda limita lo que podemos concluir sobre cada familia. Para estudiar el cambio de protocolo usamos las [13 configuraciones presentes en ambos](models/comparacion_pareada.csv).

Con tres pliegues, cada candidato se valida sobre aproximadamente 24.000 pistas por turno. Las 41 evaluaciones de configuración y protocolo requieren 123 ajustes frente a 205 con cinco pliegues. Este ahorro permite explorar más alternativas, a cambio de menos mediciones de variabilidad. Los tres pliegues no bastan para declarar concluyentes diferencias de centésimas.

| Comparación dentro de cada familia | MAE K-Fold inicial | MAE K-Fold ampliado | Reducción |
|---|---:|---:|---:|
| RF de 80 árboles y hoja 10 a 160 y hoja 2 | 10,554 | 9,969 | 0,585 |
| XGBoost de 300 rondas y profundidad 5 a 450 y profundidad 7, tasa 0,3 | 10,452 | 10,271 | 0,181 |

Las referencias históricas de Colab están redondeadas. La tabla muestra la mejora de cada búsqueda respecto de su referencia. Para aislar el cambio de hiperparámetros con idénticas versiones se puede recalcular la búsqueda completa.

![Error de ajuste y validación a medida que disminuye el mínimo por hoja](images/18_complejidad_random_forest.png)

Con 160 árboles, la hoja 1 obtuvo el menor MAE aleatorio (9,871). Pasar a hoja 2 costó 0,098 puntos en K-Fold, redujo la brecha de validación de 6,119 a 5,353 y mejoró el MAE agrupado de 11,102 a 11,075. La hoja 1 permite aislar casos individuales. Con hoja 2 ambos hijos necesitan al menos dos observaciones, aunque el mínimo para considerar una división se mantenga en 2. Elegimos hoja 2 como compromiso. El bosque conserva muestreo con reemplazo y considera una fracción de 0,7 de las variables en cada división. Con fracción 1 el MAE agrupado fue prácticamente igual (11,078).

En XGBoost, a profundidad 7 y tasa 0,3, aumentar de 450 a 600 rondas bajó el error de ajuste pero el MAE de validación pasó de 10,271 a 10,275. La configuración de 600 rondas, profundidad 6 y tasa 0,1 obtuvo el mejor resultado agrupado.

## 7. Evaluación y selección

| Modelo | MAE entrenamiento | MAE K-Fold | MAE agrupado | MAE prueba | R² prueba |
|---|---:|---:|---:|---:|---:|
| Mediana | 17,257 | — | — | 17,117 | ≈0 |
| Regresión Lineal combinada | 11,811 | — | — | 11,833 | 0,351 |
| Árbol de Decisión | 9,730 | 11,471 | 11,924 | 11,157 | 0,368 |
| **Random Forest elegido** | **4,488** | **9,969** | **11,075** | **9,636** | **0,502** |
| XGBoost 450 / 7 / 0,3 | 5,267 | 10,271 | 11,444 | 9,974 | 0,467 |
| XGBoost 600 / 6 / 0,1 | 8,749 | 10,438 | **11,040** | 10,327 | 0,469 |

Los guiones indican métricas que no se calcularon en esos protocolos. Las cifras del árbol corresponden a la reevaluación de su configuración con los pliegues de los ensambles.

**Elección para el catálogo actual.** Entre los finalistas, RF tiene el menor error en K-Fold y reduce el MAE de prueba en 1,521 puntos respecto del árbol. Su brecha de 5,148 puntos entre entrenamiento y prueba indica sobreajuste apreciable. XGBoost con tasa 0,1 tiene una brecha menor (1,578) y gana por 0,035 en el control agrupado. Si el interés principal fueran perfiles inéditos, ese XGBoost sería el primer candidato para una validación externa. La brecha por sí sola no determina cuál tiene menor error fuera del entrenamiento.

El XGBoost de 300 rondas y profundidad 5 obtuvo MAE de prueba 10,301 y R² de 0,465. Frente a esa referencia histórica, el error de RF baja aproximadamente 6,46 %. Cambiaron tanto el algoritmo como la configuración. La comparación dentro de cada familia de la sección anterior permite distinguir mejor el aporte de la optimización.

### 7.1. Qué información merece conservarse

| Predictores | MAE lineal | MAE Random Forest |
|---|---:|---:|
| Audio y estructura | 16,516 | 13,584 |
| Género | 11,887 | 10,918 |
| Ambos | 11,833 | 9,636 |

Añadir audio al género reduce el MAE en 0,054 puntos con la regresión lineal y en 1,282 con el bosque. Por eso conservamos ambos bloques. Este ensayo mantuvo los hiperparámetros del bosque combinado y volvió a entrenar cada variante.

![Deterioro del MAE al permutar bloques de variables](images/20_importancia_permutacion.png)

La permutación responde otra pregunta. ¿Cuánto depende el bosque entrenado de cada fuente? Alterar conjuntamente los géneros elevó el MAE en 8,822 puntos, frente a 3,528 con audio y estructura. Al intercambiar etiquetas solo entre pistas con igual cantidad de géneros, el incremento siguió siendo de 8,559. Importa la identidad de las etiquetas. Estos efectos no se suman ni prueban causalidad. Antes de usar el modelo para lanzamientos hay que verificar cuándo se asignaron los géneros.

### 7.2. Qué oculta el error promedio

![Error absoluto de la mediana y del bosque según popularidad real](images/19_error_por_popularidad.png)

El 91,8 % de la mejora frente al árbol proviene de pistas con popularidad de hasta 60, que representan el 90,3 % de la prueba. El tramo se conoce después de observar la respuesta. Por ello, 60 no sirve como límite anticipado de fiabilidad. En cero, RF se equivoca por 16,021 puntos en promedio. Entre más de 20 y hasta 40 la mediana incluso obtiene un error ligeramente menor que RF (5,949 frente a 6,075). Por encima de 80, las 114 pistas presentan una subestimación media de 43,718 puntos.

Para estudiar una posible exclusión simulamos un filtro que marca estimaciones superiores a 60. El umbral es exploratorio y se aplicó después del ajuste.

| Popularidad real | Marcada | Omitida |
|---|---:|---:|
| Mayor que 60 | 203 | 1.530 |
| Hasta 60 | 60 | 16.155 |

La precisión es 203/263 = 77,2 % y la cobertura es 203/1.733 = 11,7 %. Hay una restricción importante. **Incluso una selección perfecta de 263 pistas solo podría cubrir el 15,2 % de las 1.733 positivas**. La cobertura baja refleja en parte cuántas pistas deja pasar el umbral. No permite descartar la utilidad del ordenamiento bajo otro cupo. Para evaluar una política real haría falta comparar listas del mismo tamaño y medir resultados posteriores.

### 7.3 ¿Qué ocurre si el equipo solo puede revisar una fracción de las canciones?

El filtro anterior deja pasar 263 pistas. Incluso si todas superaran 60, el máximo de cobertura sería 263 / 1.733 = 15,2 %. Para comparar los modelos en igualdad de condiciones, ordenamos las mismas 17.948 pistas de mayor a menor estimación y entregamos a cada modelo el mismo cupo K. Redondeamos al entero más cercano. Los cuatro porcentajes son escenarios de análisis, sin asumir que Spotify tenga esos cupos.

- **Precisión** mide qué fracción de la lista supera 60. **Cobertura** mide qué fracción de las 1.733 pistas sobre 60 logramos recuperar.
- Una lista uniforme al azar de tamaño K recuperaría en promedio K × 1.733 / 17.948 pistas sobre 60. El **lift** divide los aciertos por esa esperanza. No requiere simulaciones.
- **XGB-K** y **XGB-G** distinguen las configuraciones seleccionadas con K-Fold y GroupKFold. Todos los modelos se ajustaron con el mismo entrenamiento. Los empates se resuelven con un orden aleatorio común de semilla 29.

| Cupo | Pistas | Azar esperado | Lineal | Árbol | RF | XGB-K | XGB-G |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 % | 179 | 17,3 | 85 | 149 | 149 | 141 | 148 |
| 5 % | 897 | 86,6 | 312 | 418 | 440 | 465 | 434 |
| 10 % | 1795 | 173,3 | 490 | 608 | 707 | 711 | 642 |
| 20 % | 3590 | 346,6 | 759 | 899 | 1002 | 985 | 908 |

La tabla cuenta canciones con popularidad observada superior a 60. La columna de azar expresa una esperanza matemática.

![Precisión y cobertura por cupo](images/22_ranking_cupos.png)

**Con un cupo del 5 %**, XGB-K recupera 465 pistas sobre 60 entre 897, frente a 440 de RF y 86,6 esperadas al azar. Su precisión es del 51,8 % y su cobertura del 26,8 %. La lista concentra 5,37 veces la proporción de pistas relevantes de una selección aleatoria. Ambos modelos comparten 542 pistas, de las cuales 310 superan 60. De las 355 exclusivas de cada lista, XGB-K acierta en 155 y RF en 130. Ahí se originan los 25 aciertos adicionales.

**La elección depende del cupo.** Al 1 %, RF y el árbol recuperan 149 de 179. Al 10 % la diferencia entre XGB-K y RF es de apenas cuatro aciertos. Al 20 % RF recupera 1.002 frente a 985 de XGB-K. En los cuatro cupos el bosque supera la referencia aleatoria. Un error grande en puntos puede coexistir con una buena posición relativa, porque una canción subestimada aún puede quedar por encima de otras.

**Controles.** Al retirar las 1.600 pistas con perfil coincidente, el 5 % corresponde a 817 pistas. XGB-K recupera 418 frente a 395 de RF. Al exigir más de 80 en la prueba completa, ambos recuperan 35 y 33 de las 114 positivas con el cupo del 5 %. La escasez de estos casos aconseja cautela al interpretar diferencias pequeñas.

Mantenemos RF para estimar el valor observado y proponemos contrastar XGB-K y RF en un piloto de priorización con cupo definido de antemano. Los resultados son exploratorios sobre una prueba ya consultada. El azar sirve como referencia mínima. Falta comprobar si el ordenamiento mejora una selección editorial real y si se sostiene en lanzamientos posteriores.


[Resultados por cupo y controles](models/ranking_por_cupo.csv) · [Predicciones de prueba por pista](models/predicciones_prueba.csv)

## 8. Perfiles sonoros y diversidad editorial

Aplicamos K-Means al catálogo completo con nueve atributos de audio estandarizados. Excluimos género y popularidad de la formación de grupos. La mayor silueta se obtuvo con dos grupos. El codo de inercia sugirió cuatro, opción elegida para ofrecer una descripción más detallada. La silueta de 0,173 indica fronteras difusas. La proyección PCA conserva cerca del 48 % de la variación.

![Perfiles sonoros proyectados en dos componentes](images/15_clusters_pca.png)

Los perfiles son bailable y positivo (36.819), suave y acústico (18.601), en vivo y hablado (7.003) e intenso y rápido (27.317). Sus medianas de popularidad están entre 29 y 35. Una aplicación editorial sería revisar la mezcla de perfiles de una lista frente a su catálogo elegible para detectar concentraciones inesperadas. Las etiquetas describen tendencias y no deberían decidir por sí solas la inclusión. Los grupos no entran en la regresión.

## 9. Límites, ética y siguiente decisión

**Riesgo de exclusión.** La popularidad observada puede reflejar visibilidad previa. Usarla como sinónimo de calidad podría reforzar la ventaja de artistas ya promocionados. Conviene auditar error y cobertura por género y disponibilidad de etiquetas, y mantener revisión humana de pistas omitidas. En un análisis multigénero una pista puede contar en varios grupos. Sus totales no se deben sumar como si fueran independientes.

**Privacidad.** La fuente utilizada contiene metadatos de pistas y nombres artísticos, sin historiales individuales de oyentes. Excluimos los nombres del entrenamiento, aunque siguen en la fuente. En un piloto, limitar la recolección a lo necesario, agregar escuchas por pista y período, restringir accesos y fijar la conservación antes de recolectar datos. Revisar las condiciones de uso y redistribución antes de publicar nuevas fuentes.

**Próxima validación.** Proponemos decidir al día 7 y medir al día 28 de cada lanzamiento. Registrar la versión de las etiquetas, trayectoria previa y grabación estable al corte. Guardar candidatos, cupo y selección al decidir. Después registrar fechas de exposición, posición, impresiones, escuchas y guardados agregados. Entrenar con cohortes anteriores y evaluar en lanzamientos posteriores una vez cerrada su ventana. Para una decisión previa al estreno habría que excluir las señales de la primera semana.

**Recomendación.** Mantener RF para análisis exploratorio y contrastar ambos ensambles en el piloto. Comparar la lista sugerida con la editorial al mismo cupo. Para estimar el efecto de la promoción se necesita además una comparación controlada de la exposición.

## 10. Reproducción y mapa de evidencias

Con Python 3.12, abrir una terminal en la raíz que contiene este archivo y ejecutar en un entorno virtual limpio.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Abrir [el notebook](notebooks/Spotify_EFT_G5.ipynb) y ejecutar las celdas en orden con un kernel nuevo. Conservar la estructura de carpetas. El CSV local evita depender de una descarga. El modo habitual rehace los ajustes finales y lee las mediciones de búsqueda en data/validacion/. Para recalcular también los 123 ajustes de ensambles desde las grillas explícitas, cambiar `REPETIR_BUSQUEDAS` a `True` en §13.1. El proceso se detiene si cambia el orden de ganadores para evitar una interpretación desactualizada. Las tablas y figuras se sobrescriben al ejecutar. Los modelos binarios se regeneran en §17 y se verifica la recarga con 20 pistas.

| Indicador | Secciones del notebook | Evidencia |
|---|---|---|
| IE1 · Fuentes y colaboración | 0–2 | Fuente, repositorio y herramientas en §3 de este informe |
| IE2 · Preparación | 3–5 y 9 | Consolidación, transformaciones y partición |
| IE3 · EDA y calidad | 2–8 | [Correlaciones](images/03_matriz_correlacion_pearson.png) y distribución |
| IE4 · Ética y privacidad | 8 y 18 | Sesgos, exclusión y medidas de minimización |
| IE5 · CRISP-DM | 0–18 | Mapa de fases en §5 de este informe |
| IE6 · Supervisado | 9–10 y 13 | [Comparación global](models/comparacion_global.csv) |
| IE7 · No supervisado | 11 | [Selección de K](images/14_kmeans_seleccion_k.png) y perfiles |
| IE8 · Interpretación | 15–16 | [Errores por tramo](models/mae_por_popularidad.csv) |
| IE9 · Optimización | 13–14 | [K-Fold](models/optimizacion_kfold.csv) y [GroupKFold](models/optimizacion_groupkfold.csv) |
| IE10 · Ensambles | 12–15 | [Comparación con el árbol](models/generalizacion_final.csv) |
| IE11 · Generalización | 14–15 | [Configuraciones comunes](models/comparacion_pareada.csv) |
| IE12 · Solución | 14–18 | [Filtro editorial](models/diagnostico_corte_60.csv) y recomendación |

Los [resultados y versiones](models/metricas_eft.json) incluyen la huella SHA-256 del CSV. Las celdas de métricas históricas sin desglose por pliegue indican información no registrada.
