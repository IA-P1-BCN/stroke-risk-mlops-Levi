---
tipo: daily-standup
fecha: 2026-12-10
hito: "Hito 1"
dias_restantes: 7
meta_final: 2026-12-17
tags: [daily-standup, agile, hito-1]
---

# Daily Stand-up — 2026-12-10

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]] · [[03_Kanban_Obsidian|Tablero Kanban]]

- **Meta global del proyecto:** `2026-12-17` (**7 días restantes**)
- **Hito activo:** Hito 1 — Repositorio, Kanban, EDA y Baseline (Fecha límite: `2026-12-10` — **✅ Completado**)

## 1. Qué completé ayer / hoy (Día 03/10)
- Implementado el módulo de métricas homogéneas [src/metricas.py](../../src/metricas.py) y el baseline `scikit-learn` (`LogisticRegression` con `class_weight="balanced"`, `C=1.0`, `max_iter=1000`, `random_state=42`) en [src/baseline.py](../../src/baseline.py) (Issue `#4`, sin evaluar `X_test`/`y_test` y con optimización de umbral exclusiva sobre `val` sujeta a `precision >= 0.15`, según [[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC|ADR-002]] y [[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003]]).
- Implementada la validación cruzada estratificada (`StratifiedKFold`, `k=5`) sin *data leakage* sobre `df_train + df_val` (`4.233` muestras) en [src/validacion_cruzada.py](../../src/validacion_cruzada.py) (Issue `#5`), manteniendo intactas las `748` muestras de test reservado.
- Ejecutados baseline y CV sobre el dataset oficial (`4.981` filas: `3.486` train / `747` val / `748` test reservado), generando [baseline_metricas.json](../../modelos/baseline_metricas.json) y [baseline_cv_metricas.json](../../modelos/baseline_cv_metricas.json):
  - **Baseline en validación (umbral por defecto `0.50`):** `Recall = 0.7297`, `Precision = 0.1268`, `F1 = 0.2160`, `AUC-ROC = 0.8207` (`TP=27, FP=186, FN=10, TN=524`; brecha `train - val` en Recall = `0.0921` > `0.05`, alerta activa).
  - **Baseline en validación (umbral optimizado `0.70`, `precision >= 0.15`):** `Recall = 0.5676`, `Precision = 0.1810`, `F1 = 0.2745`, `AUC-ROC = 0.8207` (`TP=21, FP=95, FN=16, TN=615`; brecha `train - val` en Recall = `0.0416` ≤ `0.05` y en AUC-ROC = `0.0302` ≤ `0.05`, sin alerta de overfitting).
  - **Validación cruzada (`StratifiedKFold`, `k=5`, umbral `0.50`):** `Recall = 0.8063 ± 0.0699`, `Precision = 0.1369 ± 0.0054`, `F1 = 0.2340 ± 0.0107`, `AUC-ROC = 0.8345 ± 0.0144` (brecha media `train - val`: `0.0029` en Recall y `0.0130` en AUC-ROC).
- Actualizado y ejecutado de principio a fin [01_eda_y_modelos.ipynb](../../notebooks/01_eda_y_modelos.ipynb) añadiendo la **Sección 6** (tabla comparativa `train` vs `val`, comprobación de brecha ≤ 5 puntos, top coeficientes, curvas ROC / Precision-Recall, matriz de confusión en validación y estabilidad por fold de CV).
- **Cierre oficial del Hito 1:** completadas en [[03_Kanban_Obsidian|Kanban Obsidian]] y en [README.md](../../README.md) todas las tareas esenciales y medias del Hito 1 dentro de plazo (`2026-12-10`).

## 2. Foco de mañana (Día 04/10 — `2026-12-11`)
- **Hito 2 (Red neuronal densa en Keras y desbalance):**
  - Construir la **primera red neuronal densa en Keras** sobre el mismo split reproducible (`src/preprocesado.py`) y compararla en tabla frente al baseline `scikit-learn` (Issue `#6`).
  - Aplicar y justificar el **tratamiento del desbalance (~5 %)** mediante `class_weight`, sobremuestreo en `train` o ajuste de umbral en validación según [[01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento|ADR-001]] (Issue `#7`).

## 3. Bloqueos / Riesgos
- Ninguno.

## 4. Trazabilidad Git / PRs
- Rama local `feat/hito1-baseline-sklearn` (Issue `#4`: `src/metricas.py`, `src/baseline.py`, `tests/test_baseline.py`).
- Rama local `feat/hito1-cv-baseline` (Issue `#5`: `src/validacion_cruzada.py`, `tests/test_validacion_cruzada.py`).
- Rama local `docs/daily-2026-12-10` (Issue `#26`: resúmenes JSON en `modelos/`, Sección 6 en `notebooks/01_eda_y_modelos.ipynb`, cierre de Hito 1 en bóveda Obsidian y `README.md`).
