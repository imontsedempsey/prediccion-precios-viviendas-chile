# 🏠 Análisis y predicción de precios de propiedades en Chile

Proyecto de **Ciencia de Datos** que recorre el ciclo completo de análisis sobre un dataset de **10.000 propiedades en venta** en **6 regiones de Chile**: limpieza, análisis exploratorio, modelos predictivos, reducción de dimensionalidad y un dashboard interactivo.

![Comparación de modelos](images/comparacion_modelos.png)

## Objetivo
Identificar qué factores influyen en el precio de una propiedad y evaluar si técnicas de aprendizaje automático permiten estimarlo o clasificarlo.

## Contenido del notebook
1. **Carga y exploración** de tipos de datos y valores faltantes.
2. **Limpieza** por región y tipo de propiedad: duplicados, imputación local y outliers con IQR en escala logarítmica.
3. **Estandarización** de variables numéricas (`StandardScaler`).
4. **EDA**: distribuciones de precio, boxplots por tipo de propiedad, precio vs. metros útiles, precio por década de construcción y matrices de correlación.
5. **Modelos predictivos**
   - Regresión: Regresión Lineal y KNN.
   - Clasificación de rango de precio (Bajo / Medio / Alto): Regresión Logística y KNN.
6. **Reducción de dimensionalidad**: PCA, LDA y CCA.
7. **Dashboard interactivo** con `ipywidgets`.
8. **Exportación** de un resumen de métricas (CSV) y de los gráficos (ZIP).

## Resultados

| Modelo | Tarea | Métrica |
|---|---|---|
| Regresión Lineal | Precio | MAE 104,7 M$ · RMSE 122,0 M$ · R² ≈ 0,00 |
| KNN Regresión (k=20) | Precio | MAE 107,3 M$ · RMSE 125,3 M$ · R² ≈ −0,06 |
| Regresión Logística | Categoría de precio | Accuracy 0,319 |
| KNN Clasificación (k=17) | Categoría de precio | Accuracy 0,345 |

**Lectura honesta:** con las variables disponibles, los modelos casi no superan a un predictor trivial (R² cercano a 0; accuracy cercana al azar en 3 clases). El análisis de correlación canónica (CC1 ≈ 0,04) apunta en la misma dirección: las variables físicas y las de localización aparecen prácticamente independientes entre sí. Posibles mejoras: más variables, datos de mercado reales y modelos no lineales.

| Precio por tipo de propiedad | PCA |
|---|---|
| ![Boxplots](images/precio_tipo_region.png) | ![PCA](images/pca_varianza_biplot.png) |

## Estructura
```
├── data/viviendas_chile.csv
├── notebooks/analisis_inmobiliario.ipynb
├── images/               # gráficos usados en este README
└── requirements.txt
```

## Cómo ejecutarlo
```bash
git clone https://github.com/imontsedempsey/prediccion-precios-viviendas-chile.git
cd prediccion-precios-viviendas-chile
python -m venv .venv && source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd notebooks && jupyter notebook analisis_inmobiliario.ipynb
```
Ejecuta las celdas en orden (el notebook lee `../data/viviendas_chile.csv`).

## Tecnologías
Python · pandas · NumPy · scikit-learn · seaborn · Matplotlib · ipywidgets · Jupyter
