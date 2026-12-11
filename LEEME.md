# Spotify · Evaluación Final Transversal · MLY1101

## Abrir los resultados

El archivo notebooks/Spotify_EFT_G5.ipynb incluye las tablas y figuras de la ejecución. Se puede leer directamente. La carpeta models contiene las comparaciones en CSV y las métricas en JSON. Las figuras se encuentran también en images.

## Reproducir con Python 3.12

Descomprimir el ZIP y abrir una terminal en la carpeta que contiene README.md. Se recomienda un entorno virtual vacío.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Abrir el notebook y ejecutar todas las celdas en orden con un kernel nuevo. Conservar las carpetas data y notebooks en la raíz del proyecto. El CSV es la fuente original utilizada en el proyecto. La ejecución de referencia utilizó XGBoost 3.1.3 para CPU. Los resultados pueden variar ligeramente con la plataforma. Las salidas iniciales y el informe corresponden a la misma ejecución local completa. Al ejecutar, los resúmenes se calculan desde los resultados actuales; el informe sigue documentando la ejecución de referencia.

## Dos formas de ejecutar

- **Predeterminada**. Rehace la preparación, las regresiones iniciales, la búsqueda del árbol, el clustering y los ajustes finales, incluidos los dos bosques por bloque. Recupera las mediciones de búsqueda de ensambles en los CSV de data/validacion/. Los registros históricos de Colab tienen promedios redondeados. El guion largo de las tablas representa información no registrada.
- **Completa**. Cambiar REPETIR_BUSQUEDAS a True en 13.1 antes de ejecutar. Añade 69 ajustes en K-Fold y 54 en GroupKFold. Puede tardar bastante. Si cambia la selección, la sección 14.1 detiene la ejecución para revisar la interpretación. Al cambiar las grillas, activar el cálculo completo y revisar los textos.

Las tablas y figuras se regeneran con los mismos nombres. Los archivos binarios de regresión y perfiles se crean al ejecutar la sección 17 y se omiten del ZIP por tamaño. No se necesitan modelos preentrenados para reproducir el flujo.

La prueba se reutilizó durante el desarrollo para mantener la comparabilidad. Los resultados no estiman la popularidad futura ni el efecto causal de una campaña.


## Google Colab

Subir el ZIP completo a Colab, descomprimirlo y conservar data/validacion/ junto con data/Spotify_Tracks_Dataset.csv. Para extraerlo, ejecutar `!unzip -o /content/Spotify_G5_Proyecto_Consistente.zip -d /content`. Abrir el notebook incluido en notebooks o utilizar el notebook descargado por separado. Si el directorio de trabajo es /content, ejecutar primero `%cd /content/Spotify_EFT_G5` en una celda. De ese modo los dos CSV de validación se encuentran sin repetir las búsquedas. Si falta el registro, el notebook indica qué archivo falta; también permite calcularlo de nuevo con la opción REPETIR_BUSQUEDAS.
