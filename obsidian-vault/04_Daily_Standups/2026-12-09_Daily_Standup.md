---
tipo: daily-standup
fecha: 2026-12-09
hito: "Hito 1"
dias_restantes: 8
meta_final: 2026-12-17
tags: [daily-standup, agile, hito-1]
---

# Daily Stand-up — 2026-12-09

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]] · [[03_Kanban_Obsidian|Tablero Kanban]]

- **Meta global del proyecto:** `2026-12-17` (**8 días restantes**)
- **Hito activo:** Hito 1 — Repositorio, Kanban, EDA y Baseline (Fecha límite: `2026-12-10`)

## 1. Qué completé ayer / hoy (Día 02/10)
- Descargado el Stroke Dataset oficial (`data/stroke_dataset.csv`, `4.981 × 11`, ignorado en Git) mediante `scripts/download_data.py` de forma idempotente y validada.
- Completado el **EDA corto** en [01_eda_y_modelos.ipynb](../../notebooks/01_eda_y_modelos.ipynb) (Issue `#2`, PR `#36`):
  - Confirmado desbalance del **4.98 %** positivos (`248` de `4.981`, ratio `19.08:1`), reforzando [[01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento|ADR-001]] y [[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC|ADR-002]].
  - Auditados nulos explícitos (`0` en el CSV oficial, sin columna `id`) y nulos implícitos (`smoking_status == "Unknown"` = `30.11 %`, edad media `30.3` frente a `49.1` en conocidos).
  - Identificados principales factores asociados al ictus: `age` (media `67.82` vs `42.14`), `avg_glucose_level` (`132.18` vs `104.57`), `hypertension`, `heart_disease`, `ever_married` y `work_type`.
- Implementado el módulo reproducible sin *data leakage* [src/preprocesado.py](../../src/preprocesado.py) junto a 10 tests unitarios en [tests/test_preprocesado.py](../../tests/test_preprocesado.py) y soporte de dependencias científicas en [ci.yml](../../.github/workflows/ci.yml) (Issue `#3`, PR `#37`, `14 passed` en `pytest`).
- Reescritas las rutinas de trabajo y replanificados los hitos, el backlog, los dailys, la bóveda Obsidian y GitHub Project `#76` para el adelanto de entrega oficial al **17 de diciembre de 2026 (`2026-12-17`)** ([[01_ADR/ADR-006_Ajuste_Calendario_y_Rutinas_Entrega_2026-12-17|ADR-006]]).

## 2. Foco de mañana (Día 03/10 — `2026-12-10`)
- Entrenar el **baseline con `scikit-learn`** (Regresión Logística con `class_weight="balanced"` y ajuste de umbral en validación) usando `src/preprocesado.py` (Issue `#4`).
- Aplicar **validación cruzada estratificada** (`StratifiedKFold`) sobre el baseline para medir media y desviación estándar de Recall, Precisión, F1 y AUC-ROC (Issue `#5`).

## 3. Bloqueos / Riesgos
- Ninguno.

## 4. Trazabilidad Git / PRs
- PR `#36` (`feat/hito1-eda-corto`, `Closes #2`) — fusionada en `main`.
- PR `#37` (`feat/hito1-preprocesado`, `Closes #3`) — fusionada en `main`.
- PR `#38` (`docs/daily-2026-12-09`, `Closes #25`) — fusionada en `main`.
- PR `#39` (`docs/ajuste-entrega-2026-12-17`) — fusionada: replanificación a `2026-12-17` ([[01_ADR/ADR-006_Ajuste_Calendario_y_Rutinas_Entrega_2026-12-17|ADR-006]]).
- PR `#40` (`fix/auditoria-config-ci-cd`) — fusionada: correcciones de la auditoría (CI/CD, dependencias, seguimiento y README).
- PR `#41` — fusionada: eliminadas las referencias a la fecha de entrega anterior (la única fecha de entrega vigente es `2026-12-17`).
- Ramas fusionadas borradas en local y remoto; `main` sincronizado.
- PR `ci/refinar-calidad-ci-cd`: CI en 4 jobs paralelos (lint/tipos con `mypy`, tests con cobertura ≥ 85 %, seguridad con `bandit` y `pip-audit`, `actionlint` y validación de notebooks y enlaces) y CD con prueba de humo del contenedor, escaneo Trivy y verificación del despliegue en Render.
- Revisión de coherencia: dependencias de Hitos 2–4 fijadas en `requirements.txt` y momento de la evaluación única en test unificado (Hito 3, `#11`; informe en Hito 5, `#18`) en README, MOC, Kanban y [[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC|ADR-002]].
