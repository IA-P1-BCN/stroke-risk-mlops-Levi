---
tipo: experimento-hito2
mlflow_run_id: "c9e330be2cf748c29d46e8a7db0491b9" # run 03_keras_mlp_class_weight (Hito 3)
mlflow_experiment_name: "ictus-clasificacion"
fecha: 2026-12-10
autor: "Equipo Ictus"
hito: "Hito 2"
modelo_tipo: "keras_mlp"
estado: "Superado por EXP-02"
tags: [experimento, hito-2, keras, desbalance, ictus]
---

# EXP-01: Primera Red Neuronal Densa (Keras) y Tratamiento del Desbalance (Hito 2)

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]] | Regla de selección: [[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003]]

> [!NOTE]
> **Estado final: experimento cerrado y superado por [[02_Bitacora_Experimentos/EXP-02_Hito3_MLflow_y_Seleccion|EXP-02]].**
> Esta red (`class_weight`, `umbral = 0.66`) se registró en MLflow como el run `03_keras_mlp_class_weight` (`c9e330be2cf748c29d46e8a7db0491b9`). La regla de [[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003]] la descartó por `alerta_overfitting` (`brecha_recall = 0.0697 > 0.05`) y seleccionó `05_keras_mlp_optuna_best`. Por eso **nunca se evaluó en test**: el test se reserva a una única evaluación del modelo ganador.

> [!IMPORTANT]
> **Regla metodológica estricta ([[01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento|ADR-001]], [[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC|ADR-002]], [[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003]]):**
> El modelo y el umbral se evalúan y eligen **exclusivamente sobre validación** (`n_val = 747`, `37` positivos) tras entrenar sobre `train` (`n_train = 3.486`, `174` positivos). El conjunto de **test (`n_test_reservado = 748`) permanece completamente intacto** hasta la evaluación única del modelo final en el Hito 3.

## 1. Hipótesis y objetivo
- **Qué se prueba:**
  1. Comparar una primera red neuronal densa (`Sequential` MLP en Keras, `src/red_neuronal.py`) con regularización `L2`, `Dropout` y `EarlyStopping` frente al baseline de `LogisticRegression` (`src/baseline.py`) bajo el mismo split estratificado `70 / 15 / 15` (`random_state=42`).
  2. Evaluar de forma homogénea cuatro estrategias frente al desbalance (~4,98 % de positivos) en `src/desbalance.py`: `sin_tratamiento`, `class_weight`, `sobremuestreo_train` y `ajuste_umbral_val`.
- **Artefactos fuente generados:**
  - `modelos/keras_baseline_metricas.json`
  - `modelos/desbalance_comparativa.json`
  - `notebooks/01_eda_y_modelos.ipynb` (Sección 7)
- **Estrategia frente al desbalance ([[01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento|ADR-001]]):** `class_weight` balanceado (`{0: 0.5263, 1: 10.0172}`) + optimización del umbral de decisión exclusivamente sobre `val` (`precision_minima >= 0.15`).

## 2. Parámetros de la red neuronal densa (`keras_baseline_metricas.json`)
| Parámetro | Valor |
|---|---|
| `model_type` | `keras.Sequential` (MLP) |
| `imbalance_strategy` | `class_weight` (`{0: 0.5263, 1: 10.0172}`) |
| `decision_threshold` | `0.50` (default) / **`0.66`** (óptimo en `val`) |
| `hidden_layers` | `(32, 16)` (ReLU) + salida `Dense(1, sigmoid)` |
| `dropout_rate` | `0.3` |
| `l2_reg` | `0.001` |
| `learning_rate` | `0.001` (`Adam`) |
| `early_stopping_patience` | `10` (`monitor="val_loss"`, `restore_best_weights=True`) |
| `epochs_trained` | `21` (de `60` máx.; mejor `val_loss = 0.5240` en época `11`) |
| `batch_size` | `32` |

## 3. Comparativa Baseline `scikit-learn` vs. Red Neuronal Densa Keras ([[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC|ADR-002]])

### 3.1 Tabla comparativa en validación (`n_val = 747`)
| Modelo y umbral | Umbral | Val Recall | Val Precision | Val F1 | Val AUC-ROC | Brecha Recall (`Train - Val`) | Brecha AUC-ROC (`Train - Val`) | Alerta overfitting (`> 0.05`) |
|---|---|---|---|---|---|---|---|---|
| **Baseline (`LogisticRegression`) — default** | `0.50` | `0.7297` | `0.1268` | `0.2160` | `0.8207` | `0.0921` | `0.0302` | Sí |
| **Baseline (`LogisticRegression`) — óptimo `val`** | `0.70` | `0.5676` | `0.1810` | `0.2745` | `0.8207` | `0.0416` | `0.0302` | No |
| **Red Neuronal Keras — default** | `0.50` | `0.8108` | `0.1195` | `0.2083` | `0.8131` | `0.0685` | `0.0484` | Sí |
| **Red Neuronal Keras — óptimo `val`** | `0.66` | **`0.6486`** | `0.1579` | `0.2540` | `0.8131` | `0.0697` | `0.0484` | Sí |

### 3.2 Métricas detalladas de la Red Neuronal Keras (`umbral = 0.66`)
| Métrica | Train (`n = 3.486`) | Validación (`n = 747`) | Test *(solo evaluación única Hito 3)* | Brecha `Train - Val` | Brecha `Train - Test` |
|---|---|---|---|---|---|
| **Recall (clase 1)** | `0.7184` (`TP=125, FN=49`) | `0.6486` (`TP=24, FN=13`) | *No evaluado (no seleccionado)* | **`0.0697`** | *No aplica* |
| **Precision (clase 1)** | `0.1771` (`FP=581`) | `0.1579` (`FP=128`) | *No evaluado (no seleccionado)* | `0.0192` | *No aplica* |
| **F1-score (clase 1)** | `0.2841` | `0.2540` | *No evaluado (no seleccionado)* | `0.0301` | *No aplica* |
| **AUC-ROC** | `0.8615` | `0.8131` | *No evaluado (no seleccionado)* | `0.0484` | *No aplica* |

**Lectura comparativa:**
- Bajo la restricción de precisión mínima (`>= 0.15`), la Red Neuronal Keras (`umbral = 0.66`) mejora el **`val_recall` en +8,11 puntos porcentuales** respecto al baseline (`0.6486` vs. `0.5676`), manteniendo `val_precision = 0.1579` y un `val_auc_roc` cercano (`0.8131` vs. `0.8207`).

## 4. Comparativa de las 4 estrategias frente al desbalance (`desbalance_comparativa.json`)

Todas las estrategias utilizan la arquitectura `(32, 16)` con `Dropout(0.3)`, `L2 = 1e-3`, `Adam(lr=1e-3)`, `epochs = 50` máx., `EarlyStopping(patience=10)` y el mismo split (`n_train_original = 3.486`, `n_val = 747`, `n_test_reservado = 748`).

| Estrategia | `n_train` efectivo (`positivos`) | Épocas | Umbral | Val Recall | Val Precision | Val F1 | Val AUC-ROC | Brecha Recall | Brecha AUC-ROC | Alerta `> 0.05` |
|---|---|---|---|---|---|---|---|---|---|---|
| `sin_tratamiento` | `3.486` (`174`) | `50` | `0.500` | `0.0000` | `0.0000` | `0.0000` | `0.8239` | `0.0000` | `0.0507` | Sí |
| **`class_weight`** *(recomendada)* | `3.486` (`174`) | `21` | `0.660` | **`0.6486`** | `0.1579` | `0.2540` | `0.8131` | `0.0697` | **`0.0484`** | Sí |
| `sobremuestreo_train` | `6.624` (`3.312`) | `34` | `0.705` | `0.4595` | `0.1589` | `0.2361` | `0.7709` | `0.3221` | `0.1469` | Sí |
| `ajuste_umbral_val` | `3.486` (`174`) | `50` | `0.135` | `0.5946` | **`0.1982`** | **`0.2973`** | **`0.8239`** | **`0.0433`** | `0.0507` | Sí |

### Justificación técnica de la estrategia recomendada (`class_weight`)
1. **`sin_tratamiento` es inutilizable clínicamente:** colapsa a la clase negativa (`TP = 0`, `val_recall = 0.0000`, `val_precision = 0.0000`) porque el ~95 % de casos negativos domina la función de pérdida binaria.
2. **`sobremuestreo_train` provoca sobreajuste severo:** duplicar `19×` los `174` positivos de `train` hasta `3.312` lleva a memorizar patrones del entrenamiento (`train_auc_roc = 0.9179`, `train_recall = 0.7816`), disparando la brecha (`brecha_recall = 0.3221`, `brecha_auc_roc = 0.1469`) y reduciendo `val_recall` a `0.4595` y `val_auc_roc` a `0.7709`.
3. **`ajuste_umbral_val` obtiene buen equilibrio (`val_f1 = 0.2973`, `val_auc_roc = 0.8239`, `brecha_recall = 0.0433`):** sin embargo, su `brecha_auc_roc = 0.0507` supera ligeramente el umbral de 5 puntos (`0.05`) y alcanza menor sensibilidad (`val_recall = 0.5946`) que `class_weight` (`0.6486`).
4. **Elección de `class_weight` (criterio [[01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento|ADR-001]] / [[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003]]):** al no evitar ninguna variante la alerta de overfitting, la regla determinista de `src/desbalance.py` aplica el fallback priorizando `val_precision >= 0.15` (`0.1579`) y maximizando `val_recall` (`0.6486`). Además, es la estrategia con menor `brecha_auc_roc` (`0.0484 <= 0.05`) y no distorsiona la distribución de entrenamiento ni genera duplicados.

## 5. Alerta obligatoria de Overfitting (> 5 puntos)
> [!WARNING]
> **Regla del proyecto:** Si la diferencia entre Train y Validación (o Train y Test en la evaluación única) supera **5 puntos** (`> 0.05` en escala 0-1), se activa la alerta de overfitting.

- **¿Supera la brecha los 5 puntos?** `[x] Sí (ACTIVAR ALERTA)  [ ] No`
- **Explicación / Diagnóstico:**
  - En la red Keras con `class_weight` (`umbral = 0.66`), **`brecha_auc_roc = 0.0484`** queda por debajo del límite de `0.05`, pero **`brecha_recall = 0.0697`** (`0.7184` en train vs. `0.6486` en val) supera los 5 puntos.
  - `EarlyStopping` frenó el entrenamiento en la **época 21** y restauró los pesos de la **época 11** (`val_loss = 0.5240`), evitando que la pérdida en validación siguiera subiendo, aunque el reducido número de positivos en validación (`37` casos; cada caso equivale a ~`2,7` puntos porcentuales de Recall) hace más sensible la métrica.
  - Acción prevista para el cierre del Hito 2 (`#8` y `#9`): ajustar regularización (`Dropout`, `L2`, arquitectura) mediante búsqueda de hiperparámetros sobre validación para intentar situar `brecha_recall <= 0.05` antes de registrar los runs en MLflow (Hito 3).
  - **Resolución:** la búsqueda con Optuna (`#9`) obtuvo `05_keras_mlp_optuna_best` con `brecha_recall = 0.0082` y `brecha_auc_roc = 0.0312` en `Train - Val`, sin alerta de overfitting (ver [[02_Bitacora_Experimentos/EXP-02_Hito3_MLflow_y_Seleccion|EXP-02]]).

## 6. Conclusión y siguiente paso
- Los issues **#6** (primera red densa Keras vs. baseline) y **#7** (comparativa y justificación del tratamiento del desbalance) quedan completados y documentados en `notebooks/01_eda_y_modelos.ipynb` y `modelos/`.
- ~~**Próximo paso:** Completar el control fino de overfitting (`#8`) y la búsqueda de hiperparámetros (`#9`) en validación para cerrar la Puerta Gate 1 del Hito 2, manteniendo intacto `X_test`/`y_test` hasta el Hito 3.~~
- ✅ **Cerrado:** `#8` y `#9` completados y Gate 1 superada. La continuación y la evaluación única en test del modelo seleccionado están en [[02_Bitacora_Experimentos/EXP-02_Hito3_MLflow_y_Seleccion|EXP-02]].
