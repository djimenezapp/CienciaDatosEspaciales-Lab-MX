# Modelos de Ciencia de Datos Espaciales

**Detectar, explicar y predecir en el territorio, con Python y datos de México**

Daniel Jiménez Alcantar · Versión 1.3 · Diciembre de 2026

Libro completo: `pdf/Modelos_de_Ciencia_de_Datos_Espaciales.pdf`

| Cap. | Tema |
|---|---|
| 1 | Qué es un modelo de ciencia de datos espaciales |
| 2 | Datos espaciales y la base municipal de México |
| 3 | Vecindad: la matriz de pesos espaciales |
| 4 | Autocorrelación global: el índice de Moran |
| 5 | Autocorrelación local: LISA y puntos calientes |
| 6 | Tasas y riesgo en áreas pequeñas |
| 7 | Regresión y residuos: cuándo hace falta un modelo espacial |
| 8 | Modelos SAR, SEM y Durbin |
| 9 | Coeficientes que cambian en el territorio: GWR y MGWR |
| 10 | Modelos bayesianos de riesgo: BYM2 |
| 11 | Personas dentro de territorios: modelos multinivel |
| 12 | Semivariograma y kriging |
| 13 | Patrones de puntos y detección de conglomerados |
| 14 | Voronoi, redes y accesibilidad a servicios de salud |
| 15 | Validación espacial |
| 16 | Árboles y ensambles con variables espaciales |
| 17 | Agrupamiento de pacientes y de territorios |
| 18 | GeoAI: imágenes de satélite y redes de grafos |
| 19 | Modelos espacio-temporales |
| 20 | Modelos SEIRD con territorio y movilidad |
| 21 | Casos integradores en la Ciudad de México |
| 22 | Del modelo al sistema: la arquitectura de SIGES |

## Carpetas

- `libro/`: fuente LaTeX. Se compila con `latexmk -pdf main.tex`, que también genera el índice alfabético.
- `notebooks/`: un notebook ejecutado por capítulo.
- `codigo/capitulos/`: código de cada capítulo; `python codigo/build_nb.py ch04` lo ejecuta y actualiza libro y notebook.
- `codigo/figs.py`: figuras del libro. Antes de usarlo, ejecute `python codigo/build_nb.py`, que genera los resultados intermedios.
- Apéndices: respuestas, instalación y glosario; el libro incluye tabla de notación e índice alfabético.
- `datos/municipios_mx.gpkg`: base municipal. `datos/preparar.py` la reconstruye desde el repositorio Clustering_COVID26.

- `datos/casos_edad.csv.gz`: casos y defunciones por municipio, año y grupo de edad.
- `datos/preparar_parte4.py`: genera `altitudes.csv`, `sismos.csv`, `hospitales.csv`, `metro_estaciones.csv` y `metro_tramos.csv`; indica la fuente de cada uno.
- `datos/preparar_parte6.py`: genera las series mensuales, las de Oaxaca y la afluencia del Metro.
- `datos/descargar_leon.py`: descarga las imágenes del capítulo 18 (GPL-3.0, no incluidas aquí). Ejecútelo antes de ese capítulo.

Los capítulos 5, 9 y 18 tardan de 5 a 10 minutos en ejecutarse; los demás, 4 minutos o menos.

## Fuentes de los datos

DGE, datos abiertos de COVID-19 (2020–2022); INEGI, Censo 2020 y Marco Geoestadístico 2020 (contornos simplificados); CONAPO, índice de marginación 2020. Parte IV: OurAirports (dominio público); catálogo de sismos del USGS; CLUES de la Secretaría de Salud, corte de 2018; red del Metro de MetroResilience-Lab-MX, con coordenadas aproximadas.

## Requisitos

`pip install -r requirements.txt`

Texto: CC BY-NC-SA 4.0. Código: MIT.
