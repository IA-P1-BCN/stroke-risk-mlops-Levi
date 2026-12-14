# Stroke Risk MLOps — Clasificación de ictus con redes neuronales y MLOps

Prototipo para el **Hospital F5** que recibe los datos clínicos de un paciente y lo clasifica según si ha sufrido un ictus (`stroke = 1`), acompañado de un informe de rendimiento. Proyecto guiado por el [briefing del curso](docs/briefing_ictus_alumnos.md).

> [!WARNING]
> **Limitación clínica ([ADR-004](obsidian-vault/01_ADR/ADR-004_Limitacion_Clinica_Clasificacion_vs_Riesgo.md)):** el dataset indica si cada paciente **tuvo** un ictus, de forma retrospectiva. Es un ejercicio de **clasificación**: no estima el riesgo futuro ni sustituye el criterio médico.

## Estado del proyecto

Entrega final: **2026-12-17** ([ADR-006](obsidian-vault/01_ADR/ADR-006_Ajuste_Calendario_y_Rutinas_Entrega_2026-12-17.md)). Seguimiento en el [Kanban de Obsidian](obsidian-vault/03_Kanban_Obsidian.md) y en GitHub Project #76.

| Hito | Fecha | Contenido | Estado |
|---|---|---|---|
| 1 | 2026-12-10 | Repositorio, Kanban, EDA corto, preprocesado y baseline `scikit-learn` | ✅ Completado (EDA, preprocesado, baseline y CV) |
| 2 | 2026-12-12 | Red neuronal densa en Keras, desbalance y control de overfitting | ✅ Completado (red Keras, desbalance, regularización y Optuna — Gate 1) |
| 3 | 2026-12-13 | ≥ 5 experimentos en MLflow, regla de selección y evaluación única en test | ✅ Completado (5 runs + 10 trials Optuna en MLflow, selección ADR-003 y test único) |
| 4 | 2026-12-15 | API FastAPI (`/health`, `/predict`), tests, Docker, BD y Render | 🔄 En curso (API FastAPI y tests `pytest` completados — Gate 2; Docker/BD/Render el 2026-12-15) |
| 5 | 2026-12-17 | Informe de rendimiento en test, README final y demo | ⏳ Pendiente |

## Datos

[Stroke Dataset](https://drive.google.com/drive/folders/1zIB19zr1TDA-iGN_KaxxA5owywWEL3Z2) (versión del curso: **4.981 filas × 11 columnas**, sin columna `id` y sin nulos explícitos). Descripción de las columnas en [Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).

- **Desbalance:** solo el **4,98 %** de los pacientes tuvo un ictus (ratio 19:1). Un modelo que siempre dice «no» acierta el 95 % y no sirve: la métrica principal es el **recall** de la clase positiva, sin que la precisión se hunda ([ADR-001](obsidian-vault/01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento.md), [ADR-002](obsidian-vault/01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC.md)).
- **Nulos implícitos:** `smoking_status == "Unknown"` (30 %) se conserva como categoría propia.
- El CSV no se sube a Git (`data/*.csv` está en `.gitignore`).

## Estructura

```
├── data/                       # stroke_dataset.csv (no versionado)
├── notebooks/
│   └── 01_eda_y_modelos.ipynb  # EDA corto, baseline y CV (Hito 1)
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
│   └── app.py                  # API FastAPI (/health y /predict) consumiendo modelos/
├── modelos/                    # modelo_final.keras, preprocesador.joblib, config.json y resúmenes JSON
├── scripts/
│   ├── download_data.py        # descarga reproducible del dataset
│   └── bootstrap_*.{py,sh}     # creación de labels, milestones, backlog y Project
├── tests/                      # pytest (preprocesado, baseline, Keras, Optuna, MLflow y API)
├── obsidian-vault/             # ADRs, Kanban, Daily Stand-ups y bitácora de experimentos
├── docs/briefing_ictus_alumnos.md
├── requirements.txt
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

# 3. Variables de entorno
cp .env.example .env

# 4. Dataset en data/stroke_dataset.csv
python scripts/download_data.py
```

### Preprocesado reproducible

`src/preprocesado.py` divide los datos de forma estratificada (70 % train / 15 % validación / 15 % test) y ajusta la imputación, el escalado y el one-hot **solo con train**, para que no haya *data leakage*:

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

### Servicio local con FastAPI (`api/app.py`)

```bash
# Arrancar el servicio en local cargando modelos/
uvicorn api.app:app --host 127.0.0.1 --port 8000

# Comprobar salud del servicio y paquete cargado
curl http://127.0.0.1:8000/health

# Realizar una predicción de ejemplo
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Male","age":67.0,"hypertension":0,"heart_disease":1,"ever_married":"Yes","work_type":"Private","Residence_type":"Urban","avg_glucose_level":228.69,"bmi":36.6,"smoking_status":"formerly smoked"}'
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
  - **Estructura, workflows y documentación:** carpetas obligatorias, YAML, `actionlint` + `shellcheck`, `hadolint` (si hay `Dockerfile`), notebooks sin celdas con error y enlaces de Obsidian y de la documentación.
  - El check agregado **`Lint, formato, estructura y tests`** solo pasa si los cuatro jobs pasan; es el que exige la protección de `main`.
- **CD** (`.github/workflows/cd.yml`): solo se ejecuta tras un CI en verde en `main` (o a mano desde `main`).
  - Cuando exista el `Dockerfile`: construye la imagen con caché, arranca el contenedor y comprueba `GET /health` en el puerto 8000, y la escanea con Trivy (falla con vulnerabilidades CRITICAL/HIGH que tengan solución).
  - Despliega en Render solo si el commit sigue siendo la cabeza de `main`. Secretos y variables opcionales: `RENDER_DEPLOY_HOOK` (dispara el deploy), `RENDER_API_KEY` (espera a que el deploy quede `live`) y la variable `RENDER_SERVICE_URL` (verifica `/health` del servicio publicado).
- Flujo de trabajo, ramas y convenciones de commits: [CONTRIBUTING.md](CONTRIBUTING.md).

## Metodología de evaluación

- El modelo y el **umbral de decisión** se eligen con **validación**. El conjunto de **test se evalúa una sola vez**, tras aplicar la regla de selección (Hito 3); el informe del Hito 5 reporta ese resultado sin reajustar nada.
- **Overfitting:** durante el desarrollo se vigila la brecha **train-val**; si supera **5 puntos**, se documenta y se mitiga (Dropout, EarlyStopping, L2). La brecha **train-test** se calcula una única vez, en esa evaluación en test, y se explica en el informe final.
- **Métricas homogéneas** en todos los experimentos: recall, precisión, F1 y AUC-ROC (clase positiva). La accuracy no se usa como criterio.

### Regla de selección del modelo final (MLflow)

Según [ADR-003](obsidian-vault/01_ADR/ADR-003_Regla_Seleccion_MLflow.md):

1. Al menos **5 runs** en MLflow (baseline y variantes Keras) con el mismo split y las mismas métricas.
2. Se descartan los modelos con brecha `train - val` > 5 puntos sin mitigar.
3. Se filtran los candidatos con `val_precision >= 0.15`.
4. Gana el que maximiza **`val_recall`**. Si hay empate (< 0.01), decide el mayor `val_auc_roc` y, después, la menor brecha `train - val`.
5. El run ganador guarda el paquete completo: modelo, preprocesador y configuración (incluido el umbral).

**Modelo seleccionado sobre validación (Hito 3):** `05_keras_mlp_optuna_best` (`run_id = d554c96403374125ab84c1ab0c27331e`, `umbral = 0.11`, `val_recall = 0.6757`, `val_precision = 0.1712`, `val_auc_roc = 0.8186`, `brecha_recall = 0.0082`). Registro completo en [EXP-02](obsidian-vault/02_Bitacora_Experimentos/EXP-02_Hito3_MLflow_y_Seleccion.md) y `modelos/mlflow_resumen.json`.

## Resultados

*Pendiente (Hito 5):* tabla comparativa baseline vs. red neuronal, métricas en test (recall, precisión, F1, AUC-ROC), matriz de confusión, variables más influyentes y brecha train-test.

## Documentación del proyecto

- [Mapa del proyecto (MOC)](obsidian-vault/00_MOC_Proyecto_Ictus.md)
- Decisiones de arquitectura (ADR): [ADR-001](obsidian-vault/01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento.md) · [ADR-002](obsidian-vault/01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC.md) · [ADR-003](obsidian-vault/01_ADR/ADR-003_Regla_Seleccion_MLflow.md) · [ADR-004](obsidian-vault/01_ADR/ADR-004_Limitacion_Clinica_Clasificacion_vs_Riesgo.md) · [ADR-005](obsidian-vault/01_ADR/ADR-005_Flujo_Trabajo_GitHub_Flow.md) · [ADR-006](obsidian-vault/01_ADR/ADR-006_Ajuste_Calendario_y_Rutinas_Entrega_2026-12-17.md)
- [Daily Stand-ups](obsidian-vault/04_Daily_Standups/)
