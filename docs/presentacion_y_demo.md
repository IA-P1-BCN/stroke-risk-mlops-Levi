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
| **9** | **Producto API, BD y Calidad (`pytest` + CI)** | FastAPI (`/`, `/health`, `/predict`, `/predictions`, `/docs`), persistencia SQLAlchemy (SQLite/PostgreSQL), `ruff`, `mypy`, `bandit`, `pip-audit` y `pytest --cov` (> 96 % de cobertura). |
| **10** | **Docker, CD (`Trivy`) y Render en Vivo** | `Dockerfile` no-root con límites de memoria/hilos para TensorFlow (`python:3.12-slim-bookworm`), validado por `hadolint` y `Trivy` sin CVEs críticos/altos con parche, desplegado automáticamente en `https://stroke-risk-mlops-levi.onrender.com`. |

---

## 3. Guion Cronometrado de Demo en Vivo (5–7 minutos)

### Paso 0: Ensayo automático previo (antes de salir a presentar)
```bash
# Modo local (sin necesidad de levantar servidor previo)
python scripts/rehearse_demo.py

# Modo contra el despliegue público en Render
python scripts/rehearse_demo.py --base-url https://stroke-risk-mlops-levi.onrender.com
```

### Paso 1: Trazabilidad de experimentos en MLflow (1 min)
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
- Mostrar el experimento `ictus-clasificacion`, los 5 runs principales y los 10 trials anidados bajo `05_keras_mlp_optuna_best`.
- Abrir los artefactos del ganador (`model/modelo.keras`, `preprocessor/preprocesador.joblib`, `config.json`).

### Paso 2: Servicio en vivo (Swagger `/docs` o Render) (2 min)
- Abrir `https://stroke-risk-mlops-levi.onrender.com/docs` (o `http://127.0.0.1:8000/docs` en local).
- Ejecutar `GET /health` y mostrar `"status": "ok"`, `"model_loaded": true`, `"database_connected": true`, `"run_id": "d554c96403374125ab84c1ab0c27331e"`, `"decision_threshold": 0.11`.

### Paso 3: Inferencia clínica y persistencia en BD (2 min)
1. **Caso perfil alto** (`age=67`, `heart_disease=1`, `avg_glucose_level=228.69`, `bmi=36.6`):
   ```bash
   curl -s -X POST https://stroke-risk-mlops-levi.onrender.com/predict \
     -H "Content-Type: application/json" \
     -d '{"gender":"Male","age":67.0,"hypertension":0,"heart_disease":1,"ever_married":"Yes","work_type":"Private","Residence_type":"Urban","avg_glucose_level":228.69,"bmi":36.6,"smoking_status":"formerly smoked"}'
   ```
   - Señalar `stroke_prediction: 1`, `risk_level: "alto"`, `prediction_id` y `clinical_disclaimer` (`ADR-004`).
2. **Caso perfil bajo** (`age=28`, sin comorbilidades, `avg_glucose_level=84.5`, `bmi=22.1`): devuelve `stroke_prediction: 0`, `risk_level: "bajo"`.
3. **Caso robusto con `bmi: null`:** demuestra la imputación automática del preprocesador sin fallo de esquema.
4. **Auditoría en base de datos (`GET /predictions`):**
   ```bash
   curl -s "https://stroke-risk-mlops-levi.onrender.com/predictions?limit=5"
   ```
   - Verificar que todas las entradas anonimizadas y sus predicciones quedan persistidas con `created_at`, `model_run_id` y `decision_threshold`.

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
