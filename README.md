# Stroke Risk MLOps — Clasificación de ictus con redes neuronales y MLOps

Prototipo para el **Hospital F5** que recibe los datos clínicos de un paciente y lo clasifica según si ha sufrido un ictus (`stroke = 1`), acompañado de persistencia en base de datos, contenedor Docker, CI/CD, despliegue público en Render e informe completo de rendimiento. Proyecto guiado por el [briefing del curso](docs/briefing_ictus_alumnos.md).

- **Servicio desplegado en producción (Render):** https://stroke-risk-mlops-levi.onrender.com (interfaz web clínica en `/`, Swagger UI en `/docs`, resumen JSON en `/api/info` y salud en `/health`)

> [!WARNING]
> **Limitación clínica ([ADR-004](obsidian-vault/01_ADR/ADR-004_Limitacion_Clinica_Clasificacion_vs_Riesgo.md)):** el dataset indica si cada paciente **tuvo** un ictus, de forma retrospectiva. Es un ejercicio de **clasificación**: no estima el riesgo futuro ni sustituye el criterio médico.

## Estado del proyecto

Entrega oficial completada (**2026-12-17**, [ADR-006](obsidian-vault/01_ADR/ADR-006_Ajuste_Calendario_y_Rutinas_Entrega_2026-12-17.md)). Seguimiento completo en el [Kanban de Obsidian](obsidian-vault/03_Kanban_Obsidian.md) y en GitHub Project #76.

| Hito | Fecha | Contenido | Estado |
|---|---|---|---|
| 1 | 2026-12-10 | Repositorio, Kanban, EDA corto, preprocesado y baseline `scikit-learn` | ✅ Completado (EDA, preprocesado, baseline y CV) |
| 2 | 2026-12-12 | Red neuronal densa en Keras, desbalance y control de overfitting | ✅ Completado (red Keras, desbalance, regularización y Optuna — Gate 1) |
| 3 | 2026-12-13 | ≥ 5 experimentos en MLflow, regla de selección y evaluación única en test | ✅ Completado (5 runs + 10 trials Optuna en MLflow, selección ADR-003 y test único) |
| 4 | 2026-12-15 | API FastAPI, tests `pytest`, Docker, persistencia en BD y despliegue en Render | ✅ Completado (FastAPI + SQLAlchemy + Docker + Render `Live` — Gates 2 y 3) |
| 5 | 2026-12-17 | Informe de rendimiento en test, README final, presentación y demo ensayada | ✅ Completado (Informe en test, guion/script de demo y Kanban 100 % `Done`) |

## Datos

[Stroke Dataset](https://drive.google.com/drive/folders/1zIB19zr1TDA-iGN_KaxxA5owywWEL3Z2) (versión del curso: **4.981 filas × 11 columnas**, sin columna `id` y sin nulos explícitos). Descripción de las columnas en [Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).

- **Desbalance:** solo el **4,98 %** de los pacientes (`248` de `4.981`) tuvo un ictus (ratio `19:1`). Un modelo que siempre dice «no» acierta el `95,02 %` y no sirve: la métrica principal es el **recall** de la clase positiva, sin que la precisión se hunda ([ADR-001](obsidian-vault/01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento.md), [ADR-002](obsidian-vault/01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC.md)).
- **Nulos implícitos:** `smoking_status == "Unknown"` (`1.500` registros, `30,11 %`) se conserva como categoría propia.
- El CSV no se sube a Git (`data/*.csv` está en `.gitignore`).

## Estructura

```
├── data/                       # stroke_dataset.csv (no versionado)
├── notebooks/
│   └── 01_eda_y_modelos.ipynb  # EDA, baseline, CV, Keras, desbalance, Optuna, MLflow y test
├── src/
│   ├── preprocesado.py         # limpieza, split estratificado 70/15/15 y ColumnTransformer
│   ├── metricas.py             # métricas homogéneas, umbral óptimo en val y control de brecha
│   ├── baseline.py             # modelo baseline LogisticRegression (scikit-learn)
│   ├── validacion_cruzada.py   # StratifiedKFold (k=5) sin data leakage sobre desarrollo
│   ├── red_neuronal.py         # red neuronal densa en Keras (MLP) y comparativa con baseline
│   ├── desbalance.py           # comparativa de 4 estrategias frente al desbalance en validación
│   ├── tuning.py               # búsqueda de hiperparámetros con Optuna y control de overfitting
│   └── train.py                # pipeline MLflow (≥ 5 runs + Optuna anidado), selección ADR-003 y test único
├── api/
│   ├── app.py                  # API FastAPI (/, /api/info, /health, /predict, /predictions, /docs)
│   ├── database.py             # persistencia SQLAlchemy (SQLite local / PostgreSQL)
│   └── static/index.html       # interfaz web clínica interactiva servida en /
├── modelos/                    # modelo_final.keras, preprocesador.joblib, config.json y resúmenes JSON
├── scripts/
│   ├── download_data.py        # descarga reproducible del dataset
│   ├── rehearse_demo.py        # ensayo reproducible end-to-end de la demo en local o Render
│   └── bootstrap_*.{py,sh}     # creación de labels, milestones, backlog y Project
├── tests/                      # pytest (preprocesado, baseline, Keras, Optuna, MLflow, API, BD y demo)
├── docs/
│   ├── briefing_ictus_alumnos.md
│   ├── informe_rendimiento.md  # informe completo de resultados en test y explicabilidad
│   ├── figuras/                # gráficas del informe (exportadas del notebook)
│   └── presentacion_y_demo.md  # diapositivas, guion cronometrado de demo y defensa técnica
├── obsidian-vault/             # ADRs, Kanban, Daily Stand-ups y bitácora de experimentos
├── Dockerfile                  # imagen no-root python:3.12-slim-bookworm validada con hadolint y Trivy
├── docker-compose.yml          # ejecución local con persistencia de SQLite en volumen
├── render.yaml                 # Blueprint de despliegue web Docker en Render
├── requirements.txt            # dependencias completas fijadas (==)
├── requirements-api.txt        # dependencias mínimas de runtime para el contenedor Docker
└── .env.example
```

## Puesta en marcha

Requiere **Python 3.12** (la misma versión que usa CI).

```bash
# 1. Entorno virtual (la carpeta mlops/ está ignorada en Git)
python -m venv mlops
source mlops/bin/activate        # Windows: mlops\Scripts\activate

# 2. Dependencias
pip install -r requirements.txt

# 3. Variables de entorno (src.train carga .env; la API con --env-file .env)
cp .env.example .env

# 4. Dataset en data/stroke_dataset.csv
python scripts/download_data.py
```

### Preprocesado reproducible

`src/preprocesado.py` divide los datos de forma estratificada (`70 %` train / `15 %` validación / `15 %` test) y ajusta la imputación, el escalado y el one-hot **solo con train**, para que no haya *data leakage*:

```python
from src.preprocesado import cargar_dataset, guardar_preprocesador, preparar_splits

datos = preparar_splits(cargar_dataset())  # X_train, y_train, X_val, y_val, X_test, y_test
guardar_preprocesador(datos.preprocesador)  # modelos/preprocesador.joblib
```

### Entrenamiento, MLflow y selección del modelo (`src/train.py`)

```bash
# Ejecuta los 5 runs comparables + 10 trials Optuna anidados en MLflow,
# selecciona el ganador según ADR-003, exporta el paquete a modelos/ y evalúa test una sola vez:
python -m src.train

# Inspeccionar experimentos y artefactos en la interfaz de MLflow:
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Servicio con FastAPI y Persistencia en Base de Datos (`api/app.py`, `api/database.py`)

Cada llamada a `POST /predict` almacena de forma anonimizada las variables clínicas recibidas junto con la probabilidad, el umbral aplicado, el `risk_level` y el `model_run_id` en la base de datos configurada mediante `DATABASE_URL` (por defecto `sqlite:///./predictions.db`; admite también `postgresql://` o `postgres://`, que se conectan con el driver `psycopg` v3 incluido en las dependencias).

```bash
# Arrancar el servicio en local cargando modelos/ (y las variables de .env)
uvicorn api.app:app --host 127.0.0.1 --port 8000 --env-file .env

# Comprobar salud del servicio, modelo cargado y conexión a BD
curl http://127.0.0.1:8000/health

# Realizar una predicción de ejemplo (devuelve prediction_id persistido)
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Male","age":67.0,"hypertension":0,"heart_disease":1,"ever_married":"Yes","work_type":"Private","Residence_type":"Urban","avg_glucose_level":228.69,"bmi":36.6,"smoking_status":"formerly smoked"}'

# Consultar las últimas predicciones registradas en la base de datos
curl "http://127.0.0.1:8000/predictions?limit=10"
```

### Contenedor Docker y Despliegue en Render

```bash
# Construcción y arranque local con Docker
docker build -t stroke-risk-api:local .
docker run --rm -p 8000:8000 stroke-risk-api:local

# O mediante docker compose (persiste SQLite en ./db_data)
docker compose up --build
```

- **Servicio público en Render:** https://stroke-risk-mlops-levi.onrender.com (configurado mediante `render.yaml`, `HEALTH_CHECK_PATH=/health` y despliegue automático desde `.github/workflows/cd.yml` tras `CI` y `Trivy` en verde).
- **Variables en Render / `.env`:** `MODELOS_DIR=/app/modelos` y `DATABASE_URL=sqlite:////tmp/predictions.db` (o URL PostgreSQL gestionada).
- **Ensayo reproducible de la demo (local o Render):**

```bash
# Ensayo en local (en proceso con TestClient y SQLite temporal)
python scripts/rehearse_demo.py

# Ensayo contra el despliegue público en Render (espera hasta 180 s al arranque en frío
# del plan gratuito y comprueba también el rechazo 422 de entradas inválidas)
python scripts/rehearse_demo.py --base-url https://stroke-risk-mlops-levi.onrender.com
```

## Calidad y tests

```bash
ruff check .                                # lint (reglas en pyproject.toml)
ruff format --check .                       # formato
mypy                                        # tipos (src/, api/, scripts/)
bandit -c pyproject.toml -r src api scripts -ll   # seguridad
pytest --cov                                # tests con cobertura mínima del 85 %
```

El test con el dataset real se omite automáticamente si `data/stroke_dataset.csv` no existe (por ejemplo, en CI).

### CI/CD

- **CI** (`.github/workflows/ci.yml`), en cada PR y push a `main`, con cuatro jobs en paralelo:
  - **Lint, formato y tipos:** `ruff check`, `ruff format --check` y `mypy`.
  - **Tests y cobertura:** `pytest` con cobertura mínima del 85 % sobre `src/` y `api/`; publica `coverage.xml` y `junit.xml` como artefactos.
  - **Seguridad y dependencias:** `bandit`, `pip-audit` (vulnerabilidades conocidas), versiones exactas (`==`) en `requirements.txt` y sin secretos, datos ni ficheros de más de 5 MB en Git.
  - **Estructura, workflows y documentación:** carpetas obligatorias, YAML, `actionlint` + `shellcheck`, `hadolint` sobre `Dockerfile`, notebooks sin celdas con error y enlaces de Obsidian y de la documentación.
  - El check agregado **`Lint, formato, estructura y tests`** solo pasa si los cuatro jobs pasan; es el que exige la protección de `main`.
- **CD** (`.github/workflows/cd.yml`): solo se ejecuta tras un CI en verde en `main` (o a mano desde `main`).
  - Construye la imagen Docker con caché, ejecuta `GET /health` contra el contenedor en el puerto `8000` y escanea vulnerabilidades con Trivy (falla con `CRITICAL`/`HIGH` con solución disponible).
  - Despliega en Render mediante `RENDER_DEPLOY_HOOK` solo si el commit sigue siendo la cabeza de `main` y verifica `GET ${RENDER_SERVICE_URL}/health`.
- Flujo de trabajo, ramas y convenciones de commits: [CONTRIBUTING.md](CONTRIBUTING.md).

## Metodología de evaluación

- El modelo y el **umbral de decisión** se eligen con **validación**. El conjunto de **test se evalúa una sola vez**, tras aplicar la regla de selección (Hito 3); este informe reporta ese resultado sin reajustar nada.
- **Overfitting:** durante el desarrollo se vigila la brecha **train-val**; si supera **5 puntos**, se documenta y se mitiga (`Dropout`, `EarlyStopping`, `L2`). La brecha **train-test** se calcula una única vez, en la evaluación en test, y se explica en el informe final.
- **Métricas homogéneas** en todos los experimentos: recall, precisión, F1 y AUC-ROC (clase positiva). La accuracy no se usa como criterio.

### Regla de selección del modelo final (MLflow)

Según [ADR-003](obsidian-vault/01_ADR/ADR-003_Regla_Seleccion_MLflow.md):

1. Al menos **5 runs** en MLflow (baseline y variantes Keras) con el mismo split y las mismas métricas.
2. Se descartan los modelos con brecha `train - val` > 5 puntos sin mitigar.
3. Se filtran los candidatos con `val_precision >= 0.15`.
4. Gana el que maximiza **`val_recall`**. Si hay empate (`< 0.01`), decide el mayor `val_auc_roc` y, después, la menor brecha `train - val`.
5. El run ganador guarda el paquete completo: modelo, preprocesador y configuración (incluido el umbral).

**Modelo seleccionado sobre validación (Hito 3):** `05_keras_mlp_optuna_best` (`run_id = d554c96403374125ab84c1ab0c27331e`, capas `[64, 8, 16]`, `Dropout = 0.5`, `L2 = 1.03e-4`, `EarlyStopping` época `13`, `umbral = 0.11`, `val_recall = 0.6757`, `val_precision = 0.1712`, `val_auc_roc = 0.8186`, `brecha_recall = 0.0082`). Registro completo en [EXP-02](obsidian-vault/02_Bitacora_Experimentos/EXP-02_Hito3_MLflow_y_Seleccion.md) y `modelos/mlflow_resumen.json`.

## Resultados e informe de rendimiento

Informe técnico completo, con las gráficas de resultados (curvas de pérdida, ROC/PR, desbalance, runs MLflow, matriz de confusión e importancia de variables en [docs/figuras/](docs/figuras/)), en [docs/informe_rendimiento.md](docs/informe_rendimiento.md) y guía de defensa y demo en vivo (checklist previo, comandos PowerShell, plan B y capturas de cada paso en [docs/demo/capturas/](docs/demo/capturas/)) en [docs/presentacion_y_demo.md](docs/presentacion_y_demo.md).

### Comparativa en validación (Baseline `scikit-learn` vs. variantes Keras en MLflow)

| Run MLflow | Tipo | Umbral | Val Recall | Val Precision | Val F1 | Val AUC-ROC | Brecha Recall (`Train-Val`) | Alerta `> 0.05` |
|---|---|---|---|---|---|---|---|---|
| `01_baseline_logreg_balanced` | `baseline_sklearn` | `0.700` | `0.5676` | `0.1810` | `0.2745` | `0.8207` | `0.0416` | No |
| `02_keras_mlp_sin_class_weight` | `keras_mlp` | `0.135` | `0.5946` | `0.1982` | `0.2973` | `0.8239` | `0.0433` | Sí (`AUC = 0.0507`) |
| `03_keras_mlp_class_weight` | `keras_mlp` | `0.660` | `0.6486` | `0.1579` | `0.2540` | `0.8131` | `0.0697` | Sí |
| `04_keras_mlp_profunda_reg` | `keras_mlp` | `0.625` | `0.6757` | `0.1534` | `0.2500` | `0.8058` | `0.0887` | Sí |
| **`05_keras_mlp_optuna_best`** | **`keras_mlp`** | **`0.110`** | **`0.6757`** | **`0.1712`** | **`0.2732`** | **`0.8186`** | **`0.0082`** | **No (Ganador)** |

- Además, la validación cruzada `StratifiedKFold (k = 5)` del baseline a umbral `0.50` obtuvo `Recall = 0.8063 ± 0.0699` y `AUC-ROC = 0.8345 ± 0.0144` (`modelos/baseline_cv_metricas.json`).

### Evaluación única en test (`n = 748`, `37` positivos, umbral `0.11`)

| Métrica | Train (`n = 3.486`) | Validación (`n = 747`) | Test (`n = 748`) | Brecha `Train - Val` | Brecha `Train - Test` |
|---|---|---|---|---|---|
| **Recall (clase 1)** | `0.6839` | `0.6757` | **`0.5135`** | `0.0082` | **`0.1704` (⚠️ > 5 pts)** |
| **Precision (clase 1)** | `0.1781` | `0.1712` | **`0.1429`** | `0.0069` | `0.0353` |
| **F1-score (clase 1)** | `0.2827` | `0.2732` | **`0.2235`** | `0.0094` | `0.0591` (⚠️ > 5 pts) |
| **AUC-ROC** | `0.8498` | `0.8186` | **`0.8276`** | `0.0312` | **`0.0222` (✅ ≤ 5 pts)** |

![Matriz de confusión en test, métricas train/val/test e importancia por permutación](docs/figuras/07_test_confusion_importancia.png)

- **Matriz de confusión en test:** `TN = 597`, `FP = 114`, `FN = 18`, `TP = 19` (`133` alertas positivas de `748` pacientes; especificidad del `83,97 %`).
- **Explicación de la brecha `Train - Test` (`17,04` puntos en recall):** en `AUC-ROC` el modelo generaliza mejor en test (`0.8276`) que en validación (`0.8186`) con una brecha de solo `0.0222`. La variación puntual del recall al umbral fijo `0.11` responde a la varianza muestral al haber solo `37` casos positivos en test (cada caso representa `2,70` puntos porcentuales). Conforme a [ADR-003](obsidian-vault/01_ADR/ADR-003_Regla_Seleccion_MLflow.md), no se reajusta el modelo ni el umbral tras evaluar test.
- **Variables con mayor peso (importancia por permutación `roc_auc` en test):** `age` (`0.2517 ± 0.0494`), `smoking_status_never smoked` (`0.0119 ± 0.0027`), `Residence_type_Rural` (`0.0082 ± 0.0040`), `smoking_status_smokes` (`0.0067 ± 0.0024`), `avg_glucose_level` (`0.0060 ± 0.0051`), `bmi` (`0.0045 ± 0.0058`) y `heart_disease` (`0.0037 ± 0.0014`).

## Documentación del proyecto

- [Mapa del proyecto (MOC)](obsidian-vault/00_MOC_Proyecto_Ictus.md)
- [Informe completo de rendimiento](docs/informe_rendimiento.md) · [Presentación técnica y demo](docs/presentacion_y_demo.md)
- Decisiones de arquitectura (ADR): [ADR-001](obsidian-vault/01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento.md) · [ADR-002](obsidian-vault/01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC.md) · [ADR-003](obsidian-vault/01_ADR/ADR-003_Regla_Seleccion_MLflow.md) · [ADR-004](obsidian-vault/01_ADR/ADR-004_Limitacion_Clinica_Clasificacion_vs_Riesgo.md) · [ADR-005](obsidian-vault/01_ADR/ADR-005_Flujo_Trabajo_GitHub_Flow.md) · [ADR-006](obsidian-vault/01_ADR/ADR-006_Ajuste_Calendario_y_Rutinas_Entrega_2026-12-17.md)
- [Daily Stand-ups](obsidian-vault/04_Daily_Standups/)
