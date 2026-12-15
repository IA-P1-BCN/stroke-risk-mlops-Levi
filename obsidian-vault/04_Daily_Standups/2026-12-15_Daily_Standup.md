---
tipo: daily-standup
fecha: 2026-12-15
hito: "Hito 4 (Gate 3 — Avanzado)"
dias_restantes: 2
meta_final: 2026-12-17
tags: [daily-standup, agile, hito-4, gate-3, docker, database]
---

# Daily Stand-up — 2026-12-15 (Día 08/10 · Gate 3)

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]] · [[03_Kanban_Obsidian|Tablero Kanban]]

- **Meta global del proyecto:** `2026-12-17` (**2 días restantes**)
- **Hito activo:** Hito 4 — Dockerización, persistencia en base de datos y despliegue en Render (**✅ Gate 3 completado: `https://stroke-risk-mlops-levi.onrender.com` en producción**)

## 1. Qué completé ayer / hoy (Día 08/10)
- Implementado el módulo de persistencia clínica en [api/database.py](../../api/database.py) con SQLAlchemy 2.0 (`RegistroPrediccion` y `RepositorioPredicciones`, compatible con SQLite y PostgreSQL `postgres://`/`postgresql://`) (Issue `#16`).
- Integrada la base de datos en [api/app.py](../../api/app.py): `GET /health` reporta `database_connected`, `POST /predict` persiste cada petición anonimizada devolviendo `prediction_id` y `GET /predictions` expone el historial auditable; validado con [tests/test_database.py](../../tests/test_database.py) y [tests/test_api.py](../../tests/test_api.py).
- Creados [Dockerfile](../../Dockerfile) (imagen `python:3.12-slim-bookworm` no-root validada con `hadolint` y `Trivy`), [requirements-api.txt](../../requirements-api.txt), [.dockerignore](../../.dockerignore), [docker-compose.yml](../../docker-compose.yml) y el Blueprint [render.yaml](../../render.yaml) (Issue `#15`).
- Desplegado y verificado el servicio público en Render (`https://stroke-risk-mlops-levi.onrender.com`, `HEALTH_CHECK_PATH=/health`) con `RENDER_DEPLOY_HOOK` y `RENDER_SERVICE_URL` configurados en GitHub Actions (Issue `#17`).

## 2. Foco siguiente (Despliegue público y cierre Hito 5)
- Conectar el servicio en Render usando `render.yaml`, configurar `RENDER_DEPLOY_HOOK` y `RENDER_SERVICE_URL` en GitHub y verificar `cd.yml` y los endpoints públicos (`/health`, `/predict`, `/predictions`) (Issue `#17`).
- Redactar el informe completo de rendimiento en test (`#18`), completar `README.md` (`#19`) y preparar la presentación técnica con ensayo de demo en vivo (`#20`).

## 3. Bloqueos / Riesgos
- Ninguno; la huella de memoria de TensorFlow en contenedor se acota mediante `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `TF_NUM_INTEROP_THREADS=1`, `TF_NUM_INTRAOP_THREADS=1`, `MALLOC_ARENA_MAX=2` y `--workers 1` en Uvicorn para respetar el plan gratuito de Render.

## 4. Trazabilidad Git / PRs
- Rama `feat/hito4-docker-db-render` (Issues `#15`, `#16`, `#31`).
