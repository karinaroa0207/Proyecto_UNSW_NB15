# Detección de intrusiones con PCA en UNSW-NB15

Este proyecto compara un IDS binario y multiclase con las 42 variables predictoras del conjunto UNSW-NB15. Mantiene el árbol de decisión `max_depth=15` de la prueba de concepto y compara también Random Forest, KNN y XGBoost opcional. El análisis registra sensibilidad a componentes PCA, métricas de detección, recursos, umbrales y resultados por categoría.

## Cambios metodológicos

- Usa el split oficial: 175.341 filas de entrenamiento y 82.332 de prueba. En la copia local actual los contenidos están bajo nombres cruzados; el cargador los identifica por los conteos oficiales, los asigna correctamente y registra esa corrección. No concatena los archivos ni vuelve a dividir el test.
- Reserva una partición estratificada del entrenamiento para validación. Imputación, escalado, One-Hot Encoding y PCA se ajustan solo con los datos de entrenamiento de cada etapa. El test oficial se usa una sola vez para el informe final.
- Excluye `id`, `label` y `attack_cat` de las variables de entrada. Verifica que `label=0` corresponda a `Normal`; conserva registros duplicados y los reporta, en lugar de eliminarlos.
- Usa One-Hot Encoding con `handle_unknown='ignore'` para variables nominales. Las matrices originales se mantienen dispersas. El PCA centrado requiere una matriz densa, por lo que solo ese paso densifica explícitamente a `float32`; la memoria adicional depende de las columnas después de OHE.
- Evalúa `k=10, 15, 17, 20, 25, 30, 35` y componentes automáticos para 90%, 95% y 99% de varianza. El árbol actual mide la sensibilidad de todos esos k; los clasificadores se comparan con variables originales y con el mismo k seleccionado en validación para que la comparación sea manejable y justa.
- El k se escoge en validación maximizando F1 entre las configuraciones que retienen al menos 90% de varianza y satisfacen el FAR objetivo cuando existe una solución factible. El umbral binario se elige también en validación, maximizando recall sujeto al FAR objetivo. El barrido y las curvas del test son solo descriptivos; no seleccionan umbrales.
- En binario, Normal es negativa y Ataque es positiva; `FAR = FP / (FP + TN)`. En multiclase, el FAR por categoría se calcula One-vs-Rest y se informa aparte de la tasa de clasificación errónea global.

Los datos usados como referencia en la versión anterior no se fuerzan ni se reproducen artificialmente. La evaluación debe interpretar conjuntamente detección, FAR, varianza, reconstrucción, tiempos y RAM.

## Estructura

```text
prueba_PCA2/
  data_loader.py
  preprocessing.py
  dimensionality_reduction.py
  classifiers.py
  evaluation.py
  visualization.py
  experiment.py
  main.py
  prueba_concepto.py
  UNSW_NB15_training-set.csv
  UNSW_NB15_testing-set.csv
requirements.txt
requirements-xgboost.txt   # instalación opcional
```

## Instalación y ejecución

Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m prueba_PCA2.main --verbose
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m prueba_PCA2.main --verbose
```

Los dos CSV oficiales deben estar en `prueba_PCA2/` o se puede indicar otra carpeta con `--data-dir`. Para intentar incluir XGBoost, instalar además `python -m pip install -r requirements-xgboost.txt`; el paquete es opcional debido a sus dependencias binarias y de memoria. El helper `python prueba_PCA2/descargar.py` descarga desde Kaggle y requiere `python -m pip install kagglehub` y acceso configurado a Kaggle.

Parámetros habituales:

```bash
python -m prueba_PCA2.main --data-dir prueba_PCA2 --output-dir prueba_PCA2/results \
  --seed 42 --target-far 0.05 --inference-repeats 3
python -m prueba_PCA2.main --models DecisionTree RandomForest
```

KNN tiene coste de predicción cuadrático en el número de registros y Random Forest/XGBoost pueden requerir bastante RAM/CPU. Para limitar el coste, `--models` permite ejecutar una selección de clasificadores; el protocolo de comparación no submuestrea el test.

## Artefactos

La ejecución crea `prueba_PCA2/results/` (o `--output-dir`) con:

- `validation_sensitivity.csv` y `validation_thresholds.csv`: resultados que gobiernan k y umbral.
- `pca_sensitivity.csv`: métricas binarias y multiclase por k/umbral del árbol base, con varianza y error de reconstrucción.
- `model_comparison.csv`: métricas y tiempos para cada clasificador, con variables originales y el PCA seleccionado.
- `per_class_metrics.csv`: precision, recall, F1 y FAR One-vs-Rest para cada categoría.
- `threshold_sweep_test.csv`: barrido descriptivo de umbrales fijos sobre el test, sin elegir el umbral operativo.
- Matrices de confusión CSV/PNG, curvas ROC y Precision-Recall, varianza acumulada, sensibilidad, tiempos y RAM en `figures/`.
- `data_quality.json`, `experiment_metadata.json`, `model_status.json` y modelos serializados en `models/`.

Pruebas unitarias:

```bash
python -m unittest discover -s prueba_PCA2/tests -v
```

Los CSV de resultados y gráficas son generados por la ejecución y no se presentan aquí como resultados medidos hasta que el experimento termine correctamente.
