---
tipo: daily-standup
fecha: 2026-12-14
hito: "Hito 4 (Gate 2)"
dias_restantes: 3
meta_final: 2026-12-17
tags: [daily-standup, agile, hito-4, gate-2]
---

# Daily Stand-up — 2026-12-14 (Día 07/10 · Gate 2)

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]] · [[03_Kanban_Obsidian|Tablero Kanban]]

- **Meta global del proyecto:** `2026-12-17` (**3 días restantes**)
- **Hito activo:** Hito 4 — API FastAPI (`/health`, `/predict`) y tests `pytest` (**✅ Gate 2 completado: 100 % código 🟢 Esencial y 🟡 Medio cerrado en `main`**)

## 1. Qué completé ayer / hoy (Día 07/10)
- Implementada la API FastAPI en [api/app.py](../../api/app.py) con los endpoints `GET /health` y `POST /predict`, validación Pydantic (`PacienteInput`), carga dinámica desde `MODELOS_DIR` / `modelos/` (modelo Keras, `preprocesador.joblib` y `config.json`) y aviso clínico explícito ([[01_ADR/ADR-004_Limitacion_Clinica_Clasificacion_vs_Riesgo|ADR-004]]) (Issue `#13`).
- Completada la suite unitaria y de integración en [tests/test_api.py](../../tests/test_api.py) cubriendo arranque degradado (`503`), errores por artefactos faltantes, validación de esquema (`422`), inferencia con `bmi = None` y carga real de `modelos/modelo_final.keras` (Issue `#14`).
- Verificado el cumplimiento completo del **Gate 2 (`2026-12-14`)**: todo el código **🟢 Esencial** y **🟡 Medio** de los Hitos 1–4 queda integrado y validado en `main`.

## 2. Foco de mañana (Día 08/10 — `2026-12-15` · Gate 3 — 🟠 Avanzado)
- **Hito 4 (Timebox 1 día — Nivel 🟠 Avanzado):**
  - Crear `Dockerfile` validado por `cd.yml` (`#15`), añadir persistencia de entradas y predicciones en base de datos (`#16`) y desplegar la API en Render (`#17`).

## 3. Bloqueos / Riesgos
- Ninguno; la brecha `Train - Test` en recall detectada en la evaluación única del Hito 3 (`test_metricas.json`) queda explicada por el tamaño muestral de positivos en test (`n=37`) sin reajustar sobre test.

## 4. Trazabilidad Git / PRs
- Rama `feat/hito4-fastapi-tests` (Issues `#13`, `#14`, `#30`): `api/app.py`, `tests/test_api.py`, `.github/workflows/ci.yml`, `README.md` y bóveda Obsidian actualizada al cierre de **Gate 2**.
