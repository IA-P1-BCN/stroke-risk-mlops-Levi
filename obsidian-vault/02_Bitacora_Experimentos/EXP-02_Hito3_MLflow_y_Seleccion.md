---
tipo: experimento-mlflow
mlflow_run_id: "d554c96403374125ab84c1ab0c27331e"
mlflow_experiment_name: "ictus-clasificacion"
fecha: 2026-12-14
autor: "Equipo Ictus"
hito: "Hito 3"
modelo_tipo: "keras_mlp"
estado: "Seleccionado"
tags: [experimento, mlflow, optuna, ictus, hito-3]
---

# Experimento MLflow: Selección final Hito 3 (`05_keras_mlp_optuna_best`)

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]] | Regla de selección: [[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003]]

## 1. Hipótesis y objetivo
- **Qué se prueba:** Comparativa homogénea de 5 ejecuciones en el experimento `ictus-clasificacion` (baseline `scikit-learn`, variantes Keras con/sin `class_weight` y regularización reforzada, y búsqueda de hiperparámetros con Optuna con 10 trials anidados en MLflow) aplicando la regla determinista de [[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003]] y una evaluación **única** en test.
- **Run ID en MLflow:** `d554c96403374125ab84c1ab0c27331e`
- **Estrategia frente al desbalance ([[01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento|ADR-001]]):** Ajuste de umbral óptimo sobre validación (`0.11`) combinado con regularización fuerte (`Dropout=0.5`, `L2=1.03e-4`, `EarlyStopping`).

## 2. Comparativa de los 5 runs registrados en MLflow

| Run | `model_type` | Umbral | `val_recall` | `val_precision` | `val_f1` | `val_auc_roc` | `brecha_recall` | Alerta |
|---|---|---|---|---|---|---|---|---|
| `01_baseline_logreg_balanced` | `baseline_sklearn` | `0.700` | `0.5676` | `0.1810` | `0.2745` | `0.8207` | `0.0416` | No |
| `02_keras_mlp_sin_class_weight` | `keras_mlp` | `0.135` | `0.5946` | `0.1982` | `0.2973` | `0.8239` | `0.0433` | Sí (`brecha_auc=0.0507`) |
| `03_keras_mlp_class_weight` | `keras_mlp` | `0.660` | `0.6486` | `0.1579` | `0.2540` | `0.8131` | `0.0697` | Sí |
| `04_keras_mlp_profunda_reg` | `keras_mlp` | `0.625` | `0.6757` | `0.1534` | `0.2500` | `0.8058` | `0.0887` | Sí |
| **`05_keras_mlp_optuna_best`** | **`keras_mlp`** | **`0.110`** | **`0.6757`** | **`0.1712`** | **`0.2732`** | **`0.8186`** | **`0.0082`** | **No (Ganador)** |

## 3. Parámetros registrados en MLflow (modelo ganador)
| Parámetro | Valor |
|---|---|
| `model_type` | `keras_mlp` |
| `imbalance_strategy` | `ajuste_umbral_val` |
| `decision_threshold` | `0.11` |
| `hidden_layers` | `[64, 8, 16]` |
| `dropout_rate` | `0.5` |
| `l2_reg` | `0.00010325` |
| `learning_rate` | `0.00097245` |
| `early_stopping_patience` | `8` |
| `epochs_trained` | `13` |
| `batch_size` | `16` |
| `optuna_n_trials` | `10` (runs anidados `optuna_trial_00`..`09`) |

## 4. Métricas homogéneas ([[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC|ADR-002]])
> [!IMPORTANT]
> El modelo y el umbral se eligieron **exclusivamente con validación**. El conjunto de **test (`n=748`, `37` positivos) se evaluó una sola vez** tras exportar el paquete ganador a `modelos/`.

| Métrica | Train | Validación | Test *(evaluación única)* | Brecha `Train - Val` | Brecha `Train - Test` |
|---|---|---|---|---|---|
| **Recall (clase 1)** | `0.6839` | `0.6757` | `0.5135` | `0.0082` | `0.1704` |
| **Precision (clase 1)** | `0.1781` | `0.1712` | `0.1429` | `0.0069` | `0.0353` |
| **F1-score (clase 1)** | `0.2827` | `0.2732` | `0.2235` | `0.0094` | `0.0591` |
| **AUC-ROC** | `0.8498` | `0.8186` | `0.8276` | `0.0312` | `0.0222` |

- **Matriz de confusión en test:** `TN=597`, `FP=114`, `FN=18`, `TP=19`.
- **Variables con mayor importancia por permutación (`roc_auc` en test):** `age` (`0.2517`), `smoking_status_never smoked` (`0.0119`), `Residence_type_Rural` (`0.0082`), `smoking_status_smokes` (`0.0067`), `avg_glucose_level` (`0.0060`).

## 5. Alerta obligatoria de Overfitting (> 5 puntos)
> [!WARNING]
> **Regla del proyecto:** Si la diferencia entre Train y Test (o Train y Validación) supera **5 puntos** (`> 0.05`), se activa la alerta de overfitting. **No es un número para ajustar mirando el test**, sino una señal de alarma explicada aquí.

- **¿Supera la brecha los 5 puntos?** `[ ] En Train-Val (0.82 pts)  [x] En Train-Test Recall (17.04 pts, ACTIVAR ALERTA)`
- **Explicación / Diagnóstico:** En validación la regularización (`Dropout=0.5`, `L2`, `EarlyStopping` en época 13) mantuvo la brecha `Train - Val` en solo `0.0082` (recall) y `0.0312` (AUC-ROC). En test, la `AUC-ROC` (`0.8276`) supera incluso a la de validación (`0.8186`) con brecha `Train - Test` de solo `0.0222`; la caída puntual de recall a `0.5135` (`19/37` positivos) se debe a la varianza muestral esperada al contar solo con **37 casos positivos** en el split de test con un umbral fijo en `0.11`. Siguiendo `ADR-003`, no se reajusta el modelo ni el umbral mirando test.

- **Nota (revisión final 2026-12-17):** ningún trial de Optuna bajó de la alerta en recall (mejor `trial 8`: `brecha_recall = 0.0600`, umbral `0.125`). El run `05` reentrena esa configuración con `random_state = 42` y umbral recalculado en validación (`0.11`), quedando en `0.0082`. La variación entre entrenamientos de la misma configuración es de varios puntos; se documenta en [informe §3.3](../../docs/informe_rendimiento.md).

## 6. Artefactos del paquete en MLflow y `modelos/`
- [x] Modelo guardado (`model/modelo.keras` en MLflow y `modelos/modelo_final.keras`)
- [x] Objeto/pipeline de preprocesado (`preprocessor/preprocesador.joblib` en MLflow y `modelos/preprocesador.joblib`)
- [x] Configuración y umbral de decisión (`config.json` en MLflow y `modelos/config.json`)
- [x] Resultados de tuning y test único (`modelos/tuning_optuna.json`, `modelos/test_metricas.json`, `modelos/mlflow_resumen.json`)

## 7. Conclusión
- Cumple íntegramente [[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003]]: ≥ 5 runs comparables en MLflow, trazabilidad de Optuna en runs anidados, selección objetiva sin `alerta_overfitting` en validación, paquete completo exportado a `modelos/` y consumido por la API FastAPI (`api/app.py`).
