---
tipo: daily-standup
fecha: 2026-12-16
hito: "Hito 5 (Gate 4 — Freeze)"
dias_restantes: 1
meta_final: 2026-12-17
tags: [daily-standup, agile, hito-5, gate-4, freeze, informe, readme]
---

# Daily Stand-up — 2026-12-16 (Día 09/10 · Gate 4 Freeze)

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]] · [[03_Kanban_Obsidian|Tablero Kanban]]

- **Meta global del proyecto:** `2026-12-17` (**1 día restante**)
- **Hito activo:** Hito 5 — Verificación del despliegue en Render, informe de rendimiento en test y `README.md` final (**✅ Gate 4 completado**)

## 1. Qué completé ayer / hoy (Día 09/10)
- Verificados en vivo los endpoints públicos de Render (`https://stroke-risk-mlops-levi.onrender.com/health`, `/predict` y `/predictions`) y añadido endpoint informativo `GET /` en [api/app.py](../../api/app.py) (Issue `#17`).
- Redactado el informe completo de rendimiento en [docs/informe_rendimiento.md](../../docs/informe_rendimiento.md) con comparativa Baseline vs. Keras/MLflow, evaluación única en test (`Recall=0.5135`, `Precision=0.1429`, `F1=0.2235`, `AUC-ROC=0.8276`), matriz de confusión (`TN=597, FP=114, FN=18, TP=19`), importancia de variables por permutación (`age=0.2517`), diagnóstico de brecha `Train - Test` y limitación clínica [[01_ADR/ADR-004_Limitacion_Clinica_Clasificacion_vs_Riesgo|ADR-004]] (Issue `#18`).
- Actualizado [README.md](../../README.md) con la regla de selección MLflow [[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003]], los resultados finales en test y la guía completa de reproducción local, Docker y Render (Issue `#19`).
- **Revisión final contra el briefing (sin tocar el paquete de `modelos/`, *freeze* respetado):**
  - `/predict` rechaza con `422` categorías no vistas en entrenamiento y SQLite en memoria ya conserva la tabla `predicciones` (PR `#57`).
  - Sección 9 del [notebook](../../notebooks/01_eda_y_modelos.ipynb): comparativa MLflow, matriz de confusión en test, train/val/test e importancia de variables (lee `modelos/*.json`, sin reevaluar test).
  - Dependencias completadas: driver PostgreSQL `psycopg` (URL normalizada a `postgresql+psycopg://`), `python-dotenv` para cargar `.env` en `src.train`, `ipykernel`/`nbconvert` para el notebook y `.env.example` alineado con las variables que lee el código.

## 2. Foco siguiente (Día 10/10 — `2026-12-17`)
- Auditoría final del tablero Kanban (100 % `Done` en Obsidian y GitHub Project `#76`), presentación técnica y ensayo reproducible de la demo en vivo (Issue `#20`).

## 3. Bloqueos / Riesgos
- Ninguno; *Code & Model Freeze* cumplido sin modificaciones posteriores al paquete ganador en `modelos/`.

## 4. Trazabilidad Git / PRs
- Rama `docs/hito5-informe-readme-demo-entrega` (Issues `#17`, `#18`, `#19`, `#32`).
- Ramas `fix/api-validacion-y-visualizaciones-finales` (PR `#57`) y `fix/dependencias-postgres-dotenv` (revisión final de dependencias y configuración).
