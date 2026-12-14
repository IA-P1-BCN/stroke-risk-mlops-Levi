---
tipo: daily-standup
fecha: 2026-12-11
hito: "Hito 2"
dias_restantes: 6
meta_final: 2026-12-17
tags: [daily-standup, agile, hito-2]
---

# Daily Stand-up — 2026-12-11

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]] · [[03_Kanban_Obsidian|Tablero Kanban]]

- **Meta global del proyecto:** `2026-12-17` (**6 días restantes**)
- **Hito activo:** Hito 2 — Primera red neuronal con Keras y desbalance (Fecha límite: `2026-12-12`)

## 1. Qué completé ayer / hoy (Día 04/10)
- Implementada la primera red neuronal densa en Keras (`Sequential` `(32, 16)` con `Dropout=0.3`, `L2=1e-3`, `EarlyStopping`) en [src/red_neuronal.py](../../src/red_neuronal.py) y comparada en tabla contra el baseline `scikit-learn` (Issue `#6`).
- Implementada y ejecutada la comparativa de 4 estrategias frente al desbalance (`sin_tratamiento`, `class_weight`, `sobremuestreo_train`, `ajuste_umbral_val`) en [src/desbalance.py](../../src/desbalance.py) (Issue `#7`, [[01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento|ADR-001]]).
- Documentados los resultados en [[02_Bitacora_Experimentos/EXP-01_Hito2_Keras_y_Desbalance|EXP-01]] y ejecutada la Sección 7 en [01_eda_y_modelos.ipynb](../../notebooks/01_eda_y_modelos.ipynb), manteniendo intacto el conjunto de test reservado (`n_test_reservado = 748`).

## 2. Foco de mañana (Día 05/10 — `2026-12-12` · Gate 1)
- **Hito 2 (Control de overfitting y Optuna):**
  - Reforzar el control de overfitting (`brecha train - val <= 0.05`) y añadir ajuste de hiperparámetros con **Optuna** (`src/tuning.py`, Issues `#8`, `#9`).

## 3. Bloqueos / Riesgos
- Ninguno.

## 4. Trazabilidad Git / PRs
- `feat/hito2-red-neuronal-keras` (PR `#48`, Issue `#6`): `src/red_neuronal.py` y `tests/test_red_neuronal.py`.
- `feat/hito2-tratamiento-desbalance` (PR `#49`, Issue `#7`): `src/desbalance.py` y `tests/test_desbalance.py`.
- `docs/hito2-keras-desbalance` (PR `#50`): ejecución de Sección 7 en `notebooks/01_eda_y_modelos.ipynb`, `modelos/keras_baseline_metricas.json`, `modelos/desbalance_comparativa.json` y bitácora `EXP-01`.
