---
tipo: daily-standup
fecha: 2026-12-13
hito: "Hito 3"
dias_restantes: 4
meta_final: 2026-12-17
tags: [daily-standup, agile, hito-3]
---

# Daily Stand-up — 2026-12-13

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]] · [[03_Kanban_Obsidian|Tablero Kanban]]

- **Meta global del proyecto:** `2026-12-17` (**4 días restantes**)
- **Hito activo:** Hito 3 — MLflow, Regla de Selección y Test Único (**✅ Completado**)

## 1. Qué completé ayer / hoy (Día 06/10)
- Implementado [src/train.py](../../src/train.py) registrando **5 runs principales** en MLflow (`ictus-clasificacion`) + **10 runs anidados** de Optuna (`#10`, `#12`), con métricas homogéneas (`train_*`, `val_*`, `brecha_*`) y paquete completo (`model`, `preprocessor`, `config.json`).
- Aplicada la regla objetiva de [[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003]]: seleccionado `05_keras_mlp_optuna_best` (`run_id=d554c96403374125ab84c1ab0c27331e`, `val_recall=0.6757`, `val_precision=0.1712`, `val_auc_roc=0.8186`, `brecha_recall=0.0082`).
- Exportado el paquete ganador en `modelos/` y ejecutada la **evaluación única en test** (`#11`: `recall=0.5135`, `precision=0.1429`, `f1=0.2235`, `auc_roc=0.8276`) más importancia de variables por permutación, documentado en [[02_Bitacora_Experimentos/EXP-02_Hito3_MLflow_y_Seleccion|EXP-02]].

## 2. Foco de mañana (Día 07/10 — `2026-12-14` · Gate 2)
- **Hito 4 (FastAPI y tests `pytest` — cierre 100 % 🟢 Esencial y 🟡 Medio):**
  - Implementar `api/app.py` (`/health`, `/predict`) consumiendo `modelos/` y completar la suite `pytest` (`#13`, `#14`).

## 3. Bloqueos / Riesgos
- Ninguno.

## 4. Trazabilidad Git / PRs
- Rama `feat/hito3-mlflow-seleccion` (Issues `#10`, `#11`, `#12`, `#29`): `src/train.py`, `tests/test_train.py`, paquete exportado en `modelos/` (`modelo_final.keras`, `preprocesador.joblib`, `config.json`, `mlflow_resumen.json`, `test_metricas.json`) y bitácora `EXP-02`.
