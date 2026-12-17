# Informe de Rendimiento — Clasificación de Ictus (Hospital F5)

> [!WARNING]
> **Limitación clínica ([ADR-004](../obsidian-vault/01_ADR/ADR-004_Limitacion_Clinica_Clasificacion_vs_Riesgo.md)):** El conjunto de datos registra de forma **retrospectiva** si cada paciente **tuvo** o no un ictus (`stroke = 1`), no su evolución longitudinal posterior. Este prototipo realiza una **clasificación binaria de apoyo previo a consulta**: **no estima el riesgo futuro** ni sustituye el criterio diagnóstico del personal sanitario. Estimar riesgo futuro exigiría cohortes longitudinales y validación clínica prospectiva.

---

## 1. Resumen Ejecutivo

- **Modelo seleccionado (`ADR-003`):** Red neuronal densa en Keras (`05_keras_mlp_optuna_best`, `run_id = d554c96403374125ab84c1ab0c27331e`) con arquitectura `[64, 8, 16]`, regularización `Dropout = 0.5`, `L2 = 1.03e-4`, `EarlyStopping(patience = 8)` y umbral de decisión calibrado exclusivamente sobre validación en **`0.11`**.
- **Rendimiento en evaluación única sobre test (`n = 748`, `37` positivos):**
  - **Recall (clase 1):** `0.5135` (`19` de `37` casos detectados)
  - **Precision (clase 1):** `0.1429` (`19` verdaderos positivos de `133` alertas)
  - **F1-score (clase 1):** `0.2235`
  - **AUC-ROC:** `0.8276` *(superior al `0.8186` obtenido en validación)*
- **Control de generalización:** La brecha `Train - Val` quedó controlada en `0.82` puntos porcentuales en recall (`0.0082`) y `3.12` puntos en AUC-ROC (`0.0312`). En la evaluación única en test se activa la **alerta de brecha `Train - Test` > 5 puntos** en recall (`17.04` puntos, `0.6839` vs. `0.5135`), explicada por la varianza muestral sobre `37` casos positivos en test, mientras que la capacidad discriminativa global (`AUC-ROC`) se mantiene estable con brecha de solo `2.22` puntos (`0.0222`). Siguiendo la metodología del proyecto, **no se reajusta el modelo ni el umbral mirando test**.

---

## 2. Datos, Preprocesado y Metodología de Evaluación

### 2.1. Perfil del dataset (`data/stroke_dataset.csv`)
- **Dimensiones:** `4.981` pacientes × `11` columnas (`10` predictoras + target binario `stroke`), sin columna `id` y con `0` valores nulos explícitos.
- **Desbalance severo (~5 %):** `248` pacientes con ictus (`4,98 %`) frente a `4.733` sin ictus (`95,02 %`, ratio aproximado `19:1`).
- **Nulos implícitos:** `smoking_status == "Unknown"` aparece en `1.500` registros (`30,11 %`); se conserva como categoría informativa propia (`never smoked`: `1.838`, `formerly smoked`: `867`, `smokes`: `776`).
- **Señales exploratorias iniciales:** los pacientes con `stroke = 1` presentan una edad media de `67,82` años frente a `42,14` años en `stroke = 0`; la prevalencia de ictus sube del `4,04 %` al `13,78 %` con hipertensión y del `4,27 %` al `17,09 %` con cardiopatía.

![Distribución del target: 4,98 % de positivos](figuras/01_distribucion_target.png)

### 2.2. Split estratificado y preprocesado sin *data leakage*
Implementado en [src/preprocesado.py](../src/preprocesado.py) (`random_state = 42`):
- **División estratificada `70 / 15 / 15`:**
  - `Train`: `3.486` filas (`174` positivos, `4,99 %`)
  - `Validación`: `747` filas (`37` positivos, `4,95 %`)
  - `Test` *(reservado para evaluación única)*: `748` filas (`37` positivos, `4,95 %`)
- **Transformaciones ajustadas exclusivamente sobre `train`:** imputación de mediana y `StandardScaler` en variables numéricas continuas (`age`, `avg_glucose_level`, `bmi`), imputación por moda en binarias (`hypertension`, `heart_disease`) y moda + `OneHotEncoder(handle_unknown="ignore")` en categóricas (`gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status`), generando **`19` variables** de entrada.

---

## 3. Evolución Experimental: Baseline, Keras, Desbalance y MLflow

### 3.1. Baseline `scikit-learn` y Validación Cruzada Estratificada (Hito 1)
Fuente: [modelos/baseline_metricas.json](../modelos/baseline_metricas.json) y [modelos/baseline_cv_metricas.json](../modelos/baseline_cv_metricas.json).

- **Validación cruzada (`StratifiedKFold`, `k = 5` sobre `4.233` muestras de desarrollo, umbral `0.50`):**
  - `Recall`: `0.8063 ± 0.0699` (brecha media train-val: `0.0029`)
  - `Precision`: `0.1369 ± 0.0054`
  - `F1-score`: `0.2340 ± 0.0107`
  - `AUC-ROC`: `0.8345 ± 0.0144` (brecha media train-val: `0.0130`)
- **Baseline `LogisticRegression(class_weight="balanced")` en split fijo (validación):**
  - Umbral `0.50`: `val_recall = 0.7297`, `val_precision = 0.1268`, `val_f1 = 0.2160`, `val_auc_roc = 0.8207`, `brecha_recall = 0.0921` (alerta).
  - Umbral óptimo `0.70` (`precision >= 0.15`): `val_recall = 0.5676`, `val_precision = 0.1810`, `val_f1 = 0.2745`, `val_auc_roc = 0.8207`, `brecha_recall = 0.0416` (sin alerta).

![Baseline: coeficientes, curva ROC y curva Precision-Recall en validación](figuras/02_baseline_roc_pr.png)

![Primera red Keras: curvas de pérdida y AUC-ROC en train y validación (EarlyStopping)](figuras/03_keras_curvas_perdida.png)

### 3.2. Comparativa de estrategias frente al desbalance en validación (Hito 2)
Fuente: [modelos/desbalance_comparativa.json](../modelos/desbalance_comparativa.json) y [EXP-01](../obsidian-vault/02_Bitacora_Experimentos/EXP-01_Hito2_Keras_y_Desbalance.md).

| Estrategia (`Sequential (32, 16)`) | `n_train` efectivo (`pos`) | Umbral | Val Recall | Val Precision | Val F1 | Val AUC-ROC | Brecha Recall | Brecha AUC-ROC |
|---|---|---|---|---|---|---|---|---|
| `sin_tratamiento` | `3.486` (`174`) | `0.500` | `0.0000` | `0.0000` | `0.0000` | `0.8239` | `0.0000` | `0.0507` |
| `class_weight` | `3.486` (`174`) | `0.660` | `0.6486` | `0.1579` | `0.2540` | `0.8131` | `0.0697` | `0.0484` |
| `sobremuestreo_train` | `6.624` (`3.312`) | `0.705` | `0.4595` | `0.1589` | `0.2361` | `0.7709` | `0.3221` | `0.1469` |
| `ajuste_umbral_val` | `3.486` (`174`) | `0.135` | `0.5946` | `0.1982` | `0.2973` | `0.8239` | `0.0433` | `0.0507` |

- **Conclusión técnica ([ADR-001](../obsidian-vault/01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento.md)):** sin tratamiento, la red colapsa a predecir siempre «no» (`recall = 0.0000`); el sobremuestreo en `train` provoca memorización severa (`brecha_recall = 0.3221`); `class_weight` y `ajuste_umbral_val` mantienen la distribución real y permiten alcanzar sensibilidad útil, requiriendo ajustar la regularización mediante Optuna para eliminar la alerta `> 0.05`.

![Estrategias frente al desbalance: métricas en validación y brecha train - val](figuras/04_estrategias_desbalance.png)

![Modelo Optuna regularizado: curvas de pérdida con EarlyStopping y trials de Optuna](figuras/05_optuna_curvas_regularizadas.png)

### 3.3. Comparativa de los 5 experimentos en MLflow y selección final (`ADR-003`)
Fuente: [modelos/mlflow_resumen.json](../modelos/mlflow_resumen.json), [modelos/tuning_optuna.json](../modelos/tuning_optuna.json) y [EXP-02](../obsidian-vault/02_Bitacora_Experimentos/EXP-02_Hito3_MLflow_y_Seleccion.md).

Todos los candidatos se registraron en el experimento MLflow `ictus-clasificacion` junto con `10` trials anidados de Optuna (`optuna_trial_00` a `optuna_trial_09`):

| Run MLflow | Modelo | Umbral | Val Recall | Val Precision | Val F1 | Val AUC-ROC | Brecha Recall | Brecha AUC-ROC | Alerta `> 0.05` |
|---|---|---|---|---|---|---|---|---|---|
| `01_baseline_logreg_balanced` | `baseline_sklearn` | `0.700` | `0.5676` | `0.1810` | `0.2745` | `0.8207` | `0.0416` | `0.0302` | No |
| `02_keras_mlp_sin_class_weight` | `keras_mlp` | `0.135` | `0.5946` | `0.1982` | `0.2973` | `0.8239` | `0.0433` | `0.0507` | Sí (`AUC`) |
| `03_keras_mlp_class_weight` | `keras_mlp` | `0.660` | `0.6486` | `0.1579` | `0.2540` | `0.8131` | `0.0697` | `0.0484` | Sí (`Recall`) |
| `04_keras_mlp_profunda_reg` | `keras_mlp` | `0.625` | `0.6757` | `0.1534` | `0.2500` | `0.8058` | `0.0887` | `0.0622` | Sí (ambas) |
| **`05_keras_mlp_optuna_best`** | **`keras_mlp`** | **`0.110`** | **`0.6757`** | **`0.1712`** | **`0.2732`** | **`0.8186`** | **`0.0082`** | **`0.0312`** | **No (Ganador)** |

**Aplicación determinista de la regla [ADR-003](../obsidian-vault/01_ADR/ADR-003_Regla_Seleccion_MLflow.md):**
1. Los 5 runs cumplen `val_precision >= 0.15`.
2. Al filtrar los modelos sin `alerta_overfitting` en validación (`brecha <= 0.05`), solo permanecen `01_baseline_logreg_balanced` y `05_keras_mlp_optuna_best`.
3. Gana `05_keras_mlp_optuna_best` porque maximiza **`val_recall`** (`0.6757` frente a `0.5676` del baseline, **+10,81 puntos porcentuales**) con una brecha mínima de `0.0082` en recall.

**Nota de transparencia sobre Optuna y el run `05`:** ninguno de los `10` trials de Optuna quedó por debajo de la alerta de brecha en recall; el mejor (`trial 8`, `[64, 8, 16]`) tenía `brecha_recall = 0.0600` con umbral `0.125` y `18` épocas (`modelos/tuning_optuna.json`). El run `05` **reentrena esa misma configuración** con la semilla fija del proyecto (`random_state = 42`) y recalcula el umbral sobre validación (`0.11`); `EarlyStopping` restaura los pesos de la época `5` (para en la `13`) y la brecha baja a `0.0082`. La diferencia se debe a la inicialización y al punto de parada, no a información de test, que en ese momento aún no se había usado. Es también una señal de que la brecha de un único entrenamiento varía varios puntos entre semillas, coherente con la caída de recall observada en test (§4.3).

![Métricas en validación y brecha de los 5 runs de MLflow](figuras/06_mlflow_runs_validacion.png)

---

## 4. Evaluación Única en Test (`n = 748`, `37` positivos)

Fuente: [modelos/test_metricas.json](../modelos/test_metricas.json).

### 4.1. Métricas en Train, Validación y Test y brechas de generalización

| Métrica (clase positiva `stroke = 1`, umbral `0.11`) | Train (`n = 3.486`) | Validación (`n = 747`) | Test (`n = 748`, evaluación única) | Brecha `Train - Val` | Brecha `Train - Test` |
|---|---|---|---|---|---|
| **Recall** | `0.6839` | `0.6757` | **`0.5135`** | `0.0082` (0,82 pts) | **`0.1704` (17,04 pts ⚠️)** |
| **Precision** | `0.1781` | `0.1712` | **`0.1429`** | `0.0069` (0,69 pts) | `0.0353` (3,53 pts) |
| **F1-score** | `0.2827` | `0.2732` | **`0.2235`** | `0.0094` (0,94 pts) | `0.0591` (5,91 pts ⚠️) |
| **AUC-ROC** | `0.8498` | `0.8186` | **`0.8276`** | `0.0312` (3,12 pts) | **`0.0222` (2,22 pts ✅)** |

### 4.2. Matriz de confusión en test (`n = 748`)

| Real \ Predicción | Predice No Ictus (`0`) | Predice Ictus (`1`) | Total real |
|---|---|---|---|
| **No Ictus (`0`)** | **TN = 597** | **FP = 114** | `711` |
| **Ictus (`1`)** | **FN = 18** | **TP = 19** | `37` |
| **Total predicho** | `615` | `133` | `748` |

**Lectura operativa para el Hospital F5:**
- De `748` pacientes evaluados en test, el modelo deriva a revisión prioritaria a `133` pacientes (`17,78 %` de la cohorte), capturando `19` de los `37` casos con antecedente de ictus (`51,35 %`) y descartando correctamente `597` de `711` casos negativos (`especificidad = 83,97 %`).
- Los `18` falsos negativos obligan a mantener siempre el mensaje clínico de apoyo previo a consulta: una predicción `bajo` **no** descarta patología ni sustituye la anamnesis médica.

![Matriz de confusión en test, métricas train/val/test e importancia por permutación](figuras/07_test_confusion_importancia.png)

### 4.3. Diagnóstico técnico de la brecha `Train - Test` (> 5 puntos)
- En **AUC-ROC** (métrica independiente del umbral), el modelo generaliza con gran solidez: pasa de `0.8498` en train a `0.8186` en validación y sube a **`0.8276` en test** (brecha `Train - Test` de apenas **`0.0222`**, muy por debajo del límite de `0.05`).
- En **Recall** al umbral fijo `0.11`, la caída desde `0.6839` (train) y `0.6757` (val) hasta `0.5135` (test) genera una brecha de **`0.1704`** (`alerta_overfitting = true`). Esta discrepancia responde a dos factores:
  1. **Tamaño muestral de positivos en test (`n = 37`):** cada paciente positivo equivale a `2,70` puntos porcentuales de recall (`6` casos de diferencia representan `16,2` puntos).
  2. **Sensibilidad del umbral bajo (`0.11`) sin calibración probabilística adicional:** pequeñas variaciones de probabilidad en torno a `0.11` desplazan varios casos límite.
- **Integridad metodológica:** conforme al briefing y a `ADR-003`, **no se modifica ni el modelo ni el umbral** después de observar test. Como mejora futura (con nuevos datos de validación o CV anidada), se recomienda calibración de probabilidades (*Platt scaling* / *isotonic*) o evaluar un *ensemble* calibrado sobre validación.

---

## 5. Variables Más Influyentes (Explicabilidad)

Importancia por permutación sobre el conjunto de test (`scoring = "roc_auc"`, `n_repeats = 5`, `random_state = 42`):

| Posición | Variable preprocesada | Importancia media (`Δ AUC-ROC`) | Desviación estándar | Coherencia clínica / EDA |
|---|---|---|---|---|
| 1 | `age` | **`0.2517`** | `± 0.0494` | Factor dominante en EDA (`67,82` vs. `42,14` años) y en baseline (`coef = +1.8349`) |
| 2 | `smoking_status_never smoked` | `0.0119` | `± 0.0027` | Aporta señal discriminativa frente a otros hábitos tabáquicos |
| 3 | `Residence_type_Rural` | `0.0082` | `± 0.0040` | Contribución menor de contexto residencial |
| 4 | `smoking_status_smokes` | `0.0067` | `± 0.0024` | Tabaquismo activo (coeficiente positivo en baseline `+0.2476`) |
| 5 | `avg_glucose_level` | `0.0060` | `± 0.0051` | Glucosa media elevada asociada a mayor probabilidad predicha |
| 6 | `bmi` | `0.0045` | `± 0.0058` | Contribución moderada y correlacionada con la edad |
| 7 | `heart_disease` | `0.0037` | `± 0.0014` | Prevalencia 4× superior en el dataset (`17,09 %` vs. `4,27 %`) |

La variable **`age`** concentra la mayor parte del poder discriminativo de la red neuronal (`0.2517`), seguida a distancia por el historial de tabaquismo, `avg_glucose_level`, `bmi` y `heart_disease`. En el modelo lineal baseline también destacan `age` (`+1.8349`), `hypertension` (`+0.6156`), `smoking_status_smokes` (`+0.2476`), `heart_disease` (`+0.1917`), `avg_glucose_level` (`+0.1869`) y `bmi` (`+0.1804`), mientras que `work_type_children` refleja colinealidad inversa con la edad juvenil en la regresión lineal.

---

## 6. Estado Operativo y Despliegue (MLOps)

- **Paquete productivo (`modelos/`):** `modelo_final.keras`, `preprocesador.joblib` y `config.json`.
- **API FastAPI ([api/app.py](../api/app.py)) y Persistencia ([api/database.py](../api/database.py)):** endpoints `GET /` (interfaz web), `GET /api/info`, `GET /health`, `POST /predict`, `GET /predictions` y documentación interactiva `/docs`, registrando cada consulta anonimizada en SQLite o PostgreSQL (`predicciones`).
- **Contenedor y despliegue público:** imagen Docker no-root validada por `hadolint` y `Trivy`, publicada y verificada en **`https://stroke-risk-mlops-levi.onrender.com`** mediante el pipeline de CI/CD (`.github/workflows/ci.yml` y `.github/workflows/cd.yml`).
