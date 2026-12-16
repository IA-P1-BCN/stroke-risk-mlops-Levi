# Presentación Técnica y Guion de Demo en Vivo — Proyecto Ictus (Hospital F5)

Guía completa para la defensa técnica y la demostración en vivo (Hito 5 — Issue `#20`), alineada con los criterios de evaluación de [briefing_ictus_alumnos.md](briefing_ictus_alumnos.md).

---

## 1. Arquitectura MLOps de Extremo a Extremo

```mermaid
flowchart LR
    A["Stroke Dataset (4.981 x 11)"] --> B["src/preprocesado.py (Split 70/15/15 sin leakage)"]
    B --> C["src/train.py (5 runs MLflow + 10 trials Optuna)"]
    C --> D["Regla ADR-003 (05_keras_mlp_optuna_best)"]
    D --> E["modelos/ (keras + joblib + config.json)"]
    E --> F["api/app.py + api/database.py (FastAPI + SQLAlchemy)"]
    F --> G["CI/CD GitHub Actions (ruff, mypy, pytest >=85%, bandit, hadolint, Trivy)"]
    G --> H["Render Cloud (https://stroke-risk-mlops-levi.onrender.com)"]
```

---

## 2. Estructura de la Presentación Técnica (10 Diapositivas)

| # | Diapositiva | Contenido clave y cifras exactas |
|---|---|---|
| **1** | **Contexto y Limitación Clínica (`ADR-004`)** | Prototipo de apoyo previo a consulta para el Hospital F5. Dataset retrospectivo (`stroke = 1` indica si el paciente *tuvo* ictus): clasifica perfiles, **no predice riesgo futuro** ni sustituye al médico. |
| **2** | **EDA y Calidad de Datos** | `4.981` pacientes × `11` columnas; `248` positivos (**`4,98 %`**, ratio `19:1`); `0` nulos explícitos y `1.500` (`30,11 %`) `Unknown` en `smoking_status`. Edad media `67,82` vs. `42,14` años; cardiopatía `17,09 %` vs. `4,27 %`. |
| **3** | **Preprocesado sin *Data Leakage*** | Split estratificado `70/15/15` (`3.486` train / `747` val / `748` test). `ColumnTransformer` ajustado **solo con `train`**: mediana + `StandardScaler` en continuas, moda en binarias y `OneHotEncoder(handle_unknown="ignore")` en categóricas (`19` features). |
| **4** | **Baseline `scikit-learn` + CV** | `LogisticRegression(class_weight="balanced")`: en `StratifiedKFold (k=5)` alcanza `recall = 0.8063 ± 0.0699` y `AUC-ROC = 0.8345 ± 0.0144`. Con umbral óptimo en val (`0.70`), `val_recall = 0.5676`, `val_precision = 0.1810`, `val_auc_roc = 0.8207`. |
| **5** | **Tratamiento del Desbalance (`ADR-001`)** | Comparativa homogénea en validación de 4 estrategias: `sin_tratamiento` colapsa (`recall = 0.0000`); `sobremuestreo_train` sobreajusta (`brecha_recall = 0.3221`); `class_weight` y `ajuste_umbral_val` mantienen sensibilidad sin deformar la distribución. |
| **6** | **Red Keras, Regularización y Optuna** | `Dropout(0.5)` + `L2(1.03e-4)` + `EarlyStopping(patience=8)` + búsqueda Optuna (`10` trials anidados). Trial ganador (`[64, 8, 16]`, `lr=9.72e-4`, `batch_size=16`) logra `val_recall = 0.6757` (+10,81 pts sobre baseline) con `brecha_recall = 0.0082`. |
| **7** | **MLflow y Regla de Selección (`ADR-003`)** | 5 runs comparables en `ictus-clasificacion` + 10 trials anidados + paquete completo (`modelo.keras`, `preprocesador.joblib`, `config.json`). Filtro `val_precision >= 0.15`, control de overfitting (`<= 0.05`) y máximo `val_recall`. |
| **8** | **Evaluación Única en Test (`n = 748`)** | `Recall = 0.5135` (`19/37`), `Precision = 0.1429`, `F1 = 0.2235`, **`AUC-ROC = 0.8276`**. Matriz de confusión: `TN=597, FP=114, FN=18, TP=19`. Brecha `Train-Test` en recall (`17,04` pts) explicada por `n=37` positivos sin tocar test; `age` lidera la importancia (`0.2517`). |
| **9** | **Producto API, BD y Calidad (`pytest` + CI)** | FastAPI (`/`, `/health`, `/predict`, `/predictions`, `/docs`) con validación estricta de entrada (categorías no vistas → `422`), persistencia SQLAlchemy (SQLite o PostgreSQL con `psycopg`), `ruff`, `mypy`, `bandit`, `pip-audit` y `pytest --cov` (`103` tests, `~98 %` de cobertura). |
| **10** | **Docker, CD (`Trivy`) y Render en Vivo** | `Dockerfile` no-root con límites de memoria/hilos para TensorFlow (`python:3.12-slim-bookworm`), validado por `hadolint` y `Trivy` sin CVEs críticos/altos con parche, desplegado automáticamente en `https://stroke-risk-mlops-levi.onrender.com`. |

---

## 3. Guion Cronometrado de Demo en Vivo (6–8 minutos)

> Los comandos están en **PowerShell** (Windows), que es desde donde se presenta. Los equivalentes `bash`/`curl` están en el [README](../README.md).

### Paso 0: Checklist previo (30 min antes de presentar)

1. **Despertar Render y ensayar de extremo a extremo.** El plan gratuito suspende el servicio inactivo y la primera petición puede tardar más de un minuto. El script espera hasta 180 s a que responda `/health` y después ejecuta toda la demo (3 perfiles, rechazo `422` y `/predictions`):
   ```powershell
   python scripts/rehearse_demo.py --base-url https://stroke-risk-mlops-levi.onrender.com
   ```
   Debe terminar en `RESULTADO DEL ENSAYO: OK`. Repetirlo **5 minutos antes** de empezar para que Render no vuelva a dormirse.
2. **Ensayo local (plan B listo):**
   ```powershell
   python scripts/rehearse_demo.py
   ```
3. **Arrancar MLflow UI** en una terminal aparte y dejarla abierta:
   ```powershell
   mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```
4. **Pestañas abiertas en el navegador:**
   - MLflow: `http://127.0.0.1:5000` → experimento `ictus-clasificacion`.
   - Interfaz web clínica en Render: `https://stroke-risk-mlops-levi.onrender.com/` (y Swagger en `/docs`).
   - Notebook `notebooks/01_eda_y_modelos.ipynb` en la **sección 9** (gráficas finales).
   - `docs/informe_rendimiento.md` como apoyo para las cifras.
5. **Terminal PowerShell** con el entorno `mlops` activado y el cuerpo de la petición preparado (Paso 4).

### Paso 1: Trazabilidad de experimentos en MLflow (1 min)
- Mostrar el experimento `ictus-clasificacion`: los 5 runs comparables (`01_baseline_logreg_balanced` … `05_keras_mlp_optuna_best`) y los 10 trials de Optuna anidados.
- Ordenar por `val_recall` y explicar la regla `ADR-003`: `val_precision >= 0.15`, sin alerta de overfitting y máximo `val_recall` → gana `05` (`0.6757`, brecha `0.0082`).
- Abrir los artefactos del ganador: `model/`, `preprocessor/` y `config.json` (con el umbral `0.11`).

### Paso 2: Resultados en test (1 min) — notebook, sección 9
- **Comparativa de los 5 runs** y sus brechas `train - val` (barras naranjas = alerta > 5 puntos).
- **Matriz de confusión en test** (`TN=597`, `FP=114`, `FN=18`, `TP=19`), **train vs. val vs. test** y **top 10 variables** (`age` domina).
- Remarcar que estas gráficas **leen los JSON guardados**: el test se evaluó una sola vez.

### Paso 3: Servicio en vivo — Interfaz web `/` y Swagger `/docs` (1 min)
- Abrir `https://stroke-risk-mlops-levi.onrender.com/` para enseñar la interfaz web clínica del Hospital F5 (estado en vivo, precarga de perfiles, barra de probabilidad frente al umbral `0.11` e historial de BD) y mostrar `https://stroke-risk-mlops-levi.onrender.com/docs`.
- Ejecutar `GET /health`: `"status": "ok"`, `"model_loaded": true`, `"database_connected": true`, `"run_id": "d554c964…"`, `"decision_threshold": 0.11`.

### Paso 4: Inferencia clínica, validación y persistencia en BD (3 min)

```powershell
$api = "https://stroke-risk-mlops-levi.onrender.com"   # plan B: "http://127.0.0.1:8000"
$alto = @{ gender="Male"; age=67.0; hypertension=0; heart_disease=1; ever_married="Yes";
           work_type="Private"; Residence_type="Urban"; avg_glucose_level=228.69; bmi=36.6;
           smoking_status="formerly smoked" }
```

1. **Perfil alto** (67 años, cardiopatía, glucosa `228.69`):
   ```powershell
   Invoke-RestMethod "$api/predict" -Method Post -ContentType "application/json" -Body ($alto | ConvertTo-Json)
   ```
   Resultado ensayado: `stroke_prediction = 1`, `risk_level = "alto"`, `stroke_probability ≈ 0.18`. Señalar `prediction_id` y `clinical_disclaimer` (`ADR-004`).
2. **Perfil bajo** (28 años, sin comorbilidades):
   ```powershell
   $bajo = $alto.Clone(); $bajo.gender="Female"; $bajo.age=28.0; $bajo.heart_disease=0
   $bajo.ever_married="No"; $bajo.Residence_type="Rural"; $bajo.avg_glucose_level=84.5
   $bajo.bmi=22.1; $bajo.smoking_status="never smoked"
   Invoke-RestMethod "$api/predict" -Method Post -ContentType "application/json" -Body ($bajo | ConvertTo-Json)
   ```
   Resultado ensayado: `stroke_prediction = 0`, `risk_level = "bajo"`, `stroke_probability ≈ 0.0015`.
3. **`bmi` nulo** (72 años, hipertensión, tabaquismo `Unknown`): el preprocesador imputa la mediana de train sin error de esquema.
   ```powershell
   $sinBmi = $alto.Clone(); $sinBmi.age=72.0; $sinBmi.hypertension=1; $sinBmi.heart_disease=0
   $sinBmi.work_type="Self-employed"; $sinBmi.avg_glucose_level=175.4; $sinBmi.bmi=$null
   $sinBmi.smoking_status="Unknown"
   Invoke-RestMethod "$api/predict" -Method Post -ContentType "application/json" -Body ($sinBmi | ConvertTo-Json)
   ```
   Resultado ensayado: `stroke_prediction = 1`, `risk_level = "alto"`, `stroke_probability ≈ 0.17`.
4. **Entrada inválida → `422`** (una categoría no vista en entrenamiento no se ignora en silencio):
   ```powershell
   $malo = $alto.Clone(); $malo.gender = "hombre"
   try { Invoke-RestMethod "$api/predict" -Method Post -ContentType "application/json" -Body ($malo | ConvertTo-Json) }
   catch { $_.Exception.Response.StatusCode.value__; $_.ErrorDetails.Message }
   ```
   Muestra `422` y el detalle con los valores permitidos (`'Male'` o `'Female'`).
5. **Auditoría en BD (`GET /predictions`):**
   ```powershell
   Invoke-RestMethod "$api/predictions?limit=5" | Format-Table id, created_at, age, stroke_prediction, risk_level, stroke_probability
   ```
   Cada entrada anonimizada queda guardada con `created_at`, `model_run_id` y `decision_threshold`. La petición `422` **no** se guarda.

> [!NOTE]
> En Render la BD es SQLite en `/tmp`: el historial se vacía cuando el servicio se reinicia o se redespliega (los `id` vuelven a empezar en `1`). Para persistencia duradera basta con definir `DATABASE_URL` con una PostgreSQL gestionada; el driver `psycopg` ya está incluido.

### Plan B: si Render no responde

Levantar la API en local con el mismo paquete de `modelos/` y repetir el Paso 4 con `$api = "http://127.0.0.1:8000"`:

```powershell
uvicorn api.app:app --host 127.0.0.1 --port 8000 --env-file .env
```

O con Docker (persiste la BD en `./db_data`):

```powershell
docker compose up --build
```

---

## 3.1. Vistas de la demo (capturas reales)

Capturas tomadas el `2026-12-16` de la demo real: MLflow UI en local, el notebook y la API publicada en Render ejecutada desde Swagger (`/docs`). Sirven para las diapositivas y como **plan C** si no hay conexión: se puede contar la demo completa con ellas. Están en [`docs/demo/capturas/`](demo/capturas/).

### Paso 1 — MLflow

| Vista | Qué contar |
|---|---|
| ![Runs en MLflow](demo/capturas/01_mlflow_runs.png) | **Experimento `ictus-clasificacion`:** los 5 runs comparables; `05_keras_mlp_optuna_best` agrupa los 10 trials de Optuna (15 runs en total). |
| ![Métricas de validación por run](demo/capturas/02_mlflow_graficas_validacion.png) | **Métricas en validación (`val_*`) por run:** `05` y `04` empatan en `val_recall = 0.68`, pero `04` tiene alerta de overfitting; gana `05` (`ADR-003`). |
| ![Comparativa de parámetros](demo/capturas/03_mlflow_comparativa_parametros.png) | **Hiperparámetros comparados:** umbral, `dropout`, `EarlyStopping`, capas y estrategia de desbalance de cada run. |
| ![config.json del ganador](demo/capturas/04_mlflow_ganador_config.png) | **Paquete del ganador:** `model/`, `preprocessor/` y `config.json` con el umbral `0.11` y las 19 variables de entrada. |

### Paso 2 — Resultados (notebook, sección 9)

| Vista | Qué contar |
|---|---|
| ![Runs y brechas](demo/capturas/05_notebook_runs_y_brechas.png) | **Selección:** métricas de validación de los 5 runs y brecha `train - val`; naranja = alerta > 5 puntos. |
| ![Resultados en test](demo/capturas/06_notebook_resultados_test.png) | **Test (una sola vez):** matriz de confusión (`TN=597`, `FP=114`, `FN=18`, `TP=19`), train vs. val vs. test e importancia de variables (`age` domina). |

### Pasos 3 y 4 — API en Render (Swagger)

| Vista | Qué contar |
|---|---|
| ![Swagger](demo/capturas/07_swagger_docs.png) | **Swagger `/docs`:** endpoints de sistema, inferencia y auditoría. |
| ![GET /health](demo/capturas/08_api_health.png) | **`GET /health`:** servicio `ok`, modelo cargado, BD conectada, `run_id` del ganador y umbral `0.11`. |
| ![Perfil alto](demo/capturas/09_api_predict_alto.png) | **Perfil alto:** `stroke_prediction = 1`, `risk_level = "alto"`, probabilidad `0.1827` (> umbral `0.11`), `prediction_id` y aviso clínico `ADR-004`. |
| ![Perfil bajo](demo/capturas/10_api_predict_bajo.png) | **Perfil bajo:** `stroke_prediction = 0`, `risk_level = "bajo"`, probabilidad `0.0015`. |
| ![Entrada inválida](demo/capturas/11_api_predict_422.png) | **Entrada inválida (`gender = "hombre"`):** `422` con los valores permitidos; no se guarda en la BD. |
| ![GET /predictions](demo/capturas/12_api_predictions.png) | **`GET /predictions`:** historial anonimizado con `created_at`, probabilidad, umbral y `model_run_id`. |

---

## 4. Preguntas Frecuentes de Defensa Técnica (Rúbrica)

1. **¿Por qué no optimizasteis el modelo por *accuracy*?**  
   Con solo un `4,98 %` de positivos, predecir siempre `0` da `95,02 %` de accuracy y `0 %` de recall. Priorizamos **recall positivo** sujeto a `precision >= 0.15` y **AUC-ROC** ([ADR-002](../obsidian-vault/01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC.md)).
2. **¿Cómo evitasteis *data leakage*?**  
   El split estratificado `70/15/15` se realiza antes de cualquier imputación, escalado, codificación o búsqueda de umbral. El `ColumnTransformer` se ajusta únicamente con `X_train`, el umbral se fija solo en `val` y `test` se evalúa una sola vez al final.
3. **¿Cómo controlasteis el overfitting en Keras?**  
   Combinando `Dropout(0.5)`, regularización `L2(1.03e-4)`, `EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)` y selección en Optuna penalizando la brecha `train - val`. Así la brecha `Train - Val` bajó de `6,97` puntos a **`0,82` puntos** en recall.
4. **¿Por qué la brecha `Train - Test` en recall es de `17,04` puntos y por qué no reentrenasteis?**  
   En test solo hay `37` casos positivos (`1` caso = `2,70` puntos porcentuales) y el umbral fijo `0.11` es sensible en esa muestra, aunque `AUC-ROC` en test (`0.8276`) supera incluso a validación (`0.8186`, brecha `0.0222`). Reajustar mirando test invalidaría la evaluación por fuga de datos ([ADR-003](../obsidian-vault/01_ADR/ADR-003_Regla_Seleccion_MLflow.md)).
5. **¿Cómo garantizáis la reproducibilidad en producción?**  
   MLflow empaqueta juntos `modelo.keras`, `preprocesador.joblib` y `config.json` (con el umbral exacto). El contenedor Docker usa versiones fijadas (`requirements-api.txt`), supera `hadolint` y `Trivy` en CI/CD y se despliega en Render solo cuando `CI` y `Trivy` pasan en verde en `main`.
6. **¿Por qué sale riesgo «alto» con una probabilidad de solo `0.18`?**  
   Porque el umbral de decisión es `0.11`, elegido en validación para maximizar el recall con `precision >= 0.15` ([ADR-003](../obsidian-vault/01_ADR/ADR-003_Regla_Seleccion_MLflow.md)). Con un `5 %` de prevalencia, un umbral de `0.5` dejaría escapar la mayoría de los ictus. Además, la salida de la red no está calibrada: es una puntuación para ordenar pacientes, no un porcentaje de riesgo, y por eso la API devuelve una clase (`alto`/`bajo`) y no un «riesgo del 18 %».
7. **¿Qué pasa si llegan datos mal escritos (por ejemplo `"hombre"` o `"urban"`)?**  
   La API los rechaza con `422` y lista los valores válidos. Antes, el `OneHotEncoder(handle_unknown="ignore")` habría convertido esa categoría en ceros y la red habría devuelto una predicción sin sentido. Las variables numéricas también tienen rangos (`age` entre `0` y `120`, glucosa e IMC positivos).
8. **¿Influye el IMC? Con `bmi = null` y con `bmi = 36.6` el paciente de 67 años da la misma probabilidad.**  
   Sí influye, pero poco (importancia por permutación `0.0045 ± 0.0058`). Para ese paciente la red es plana entre IMC `25` y `36.6` (`0.1827`), y la mediana imputada cae en ese tramo; con IMC `15` baja a `0.155` y con `60` a `0.117`. La variable dominante es `age` (`0.2517`).
