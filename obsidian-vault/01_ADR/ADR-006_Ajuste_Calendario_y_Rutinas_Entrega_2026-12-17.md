---
tipo: adr
id: ADR-006
titulo: "Ajuste de calendario y rutinas de trabajo por adelanto de entrega al 2026-12-17"
estado: Aceptada
fecha: 2026-12-09
autores: [Equipo Ictus]
hito: "Hito 1 - Hito 5"
tags: [adr, planificacion, calendario, rutinas, entrega]
---

# ADR-006: Ajuste de calendario y rutinas de trabajo por adelanto de entrega al 2026-12-17

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]]

## 1. Contexto
La fecha límite oficial de entrega del proyecto se adelantó del **18 de diciembre de 2026 (`2026-12-18`, sprint de 11 días)** al **17 de diciembre de 2026 (`2026-12-17`, sprint de 10 días: `2026-12-08` → `2026-12-17`)**.

Este ajuste se adopta en el Día 02 (`2026-12-09`), con las tareas iniciales de infraestructura, EDA corto y preprocesado (`#1`, `#2` y `#3`) ya integradas en `main`. Conservar el calendario previo de hitos obligaría a comprimir en una sola jornada final (`2026-12-17`) la verificación del despliegue en Render, el informe completo de rendimiento en test, el `README.md`, la auditoría del tablero Kanban y el ensayo de la demo en vivo.

## 2. Opciones consideradas
1. **Mantener las fechas de Hitos 1–4 y comprimir Hito 5 en un único día (`2026-12-17`):**
   - *Pros:* no modifica las fechas intermedias de MLflow ni API.
   - *Contras:* deja cero margen tras el despliegue en Render (`2026-12-16`) y concentra demasiados entregables obligatorios del **🟢 Nivel Esencial** en las últimas horas antes de la entrega.
2. **Rebalancear los Hitos 3, 4 y 5 a 10 días e implantar rutinas con *Scope & Code Freeze Gates*:**
   - *Pros:* protege los días 1–5 de exploración, baseline y regularización Keras, agrupa el cierre de MLflow en el Día 06 (`2026-12-13`), separa el código Esencial/Medio (`2026-12-14`) del timebox Avanzado (`2026-12-15`) y reserva un *Code Freeze* el `2026-12-16` para llegar al `2026-12-17` solo con auditoría Kanban, presentación y demo.
   - *Contras:* exige actualizar de forma sincronizada Obsidian, `CONTRIBUTING.md`, workflows `.github/`, `scripts/bootstrap_github_project.py`, Milestones, Backlog y Daily Stand-ups en GitHub Project `#76`.

## 3. Decisión
Se adopta la **Opción 2** con el siguiente calendario oficial y rutina operativa:

### 3.1. Nuevo calendario de 5 Hitos (Meta final: `2026-12-17`)
- **Hito 1 (`2026-12-10`):** Repositorio, Kanban, EDA corto y Baseline `scikit-learn` (`#1`–`#5`).
- **Hito 2 (`2026-12-12`):** Red neuronal densa en Keras, tratamiento de desbalance y control de overfitting (`#6`–`#9`).
- **Hito 3 (`2026-12-13`):** Experimentos en MLflow (≥ 5 runs), trazabilidad de tuning, regla de selección y evaluación única en test (`#10`–`#12`).
- **Hito 4 (`2026-12-15`):** API FastAPI (`/health`, `/predict`), tests `pytest`, Docker, persistencia en BD y despliegue en Render (`#13`–`#17`).
- **Hito 5 (`2026-12-17`):** Verificación end-to-end, informe de rendimiento en test, `README.md`, tablero Kanban y demo en vivo (`#18`–`#20`).

### 3.2. Rutina diaria en 3 bloques
1. **Apertura / Daily (`09:00 CET` / `08:00 UTC`, 10–15 min):** revisar el resumen de `daily-standup.yml`, actualizar la nota en `obsidian-vault/04_Daily_Standups/`, comprobar la cuenta atrás al `2026-12-17` y mover la tarjeta activa a `In Progress`.
2. **Ejecución atómica (GitHub Flow):** 1 Issue = 1 rama corta desde `main` (`feat/`, `exp/`, `fix/`, `docs/`, `ci/`), validación local obligatoria (`ruff check .`, `ruff format --check .`, `pytest -v`), control de brecha `train - val <= 5` puntos en experimentos y PR con `Closes #N`.
3. **Cierre / Sync Kanban:** squash merge tras CI en verde, verificación de paso a `Done` en Project `#76` y `03_Kanban_Obsidian.md`, y comprobación del *Gate* vigente.

### 3.3. Puertas de control (*Scope & Code Freeze Gates*)
- **Gate 1 (`2026-12-12`):** red neuronal regularizada (brecha `train - val <= 5` pts) antes de escalar experimentos en MLflow.
- **Gate 2 (`2026-12-14`):** **100 % del código 🟢 Esencial y 🟡 Medio** integrado en `main` (MLflow, evaluación única en test, FastAPI y `pytest`).
- **Gate 3 (`2026-12-15`):** timebox de 1 día para **🟠 Nivel Avanzado** (`Dockerfile`, BD y Render); si un extra compromete estabilidad, se prioriza proteger lo esencial/medio.
- **Gate 4 (`2026-12-16 23:59`):** ***Code & Model Freeze*** con informe en test y `README.md` terminados, dejando el **`2026-12-17`** exclusivamente para auditoría de Kanban, presentación técnica, ensayo de demo y entrega oficial.

## 4. Consecuencias
- **Positivas:** elimina el cuello de botella de última hora el `2026-12-17`, blinda el **🟢 Nivel Esencial** obligatorio y mantiene una única fuente de verdad entre Obsidian, GitHub Actions y Project `#76`.
- **Riesgos / Trade-offs:** exige disciplina estricta en los Días 06 (`2026-12-13`) y 08 (`2026-12-15`) para no arrastrar código pendiente al cierre.

## 5. Referencias
- [[00_MOC_Proyecto_Ictus]]
- [[03_Kanban_Obsidian]]
- [[04_Daily_Standups/00_Planificacion_Diaria_2026-12-08_a_2026-12-17]]
- [Briefing del proyecto](../../docs/briefing_ictus_alumnos.md)
- [Flujo GitHub Flow](../../CONTRIBUTING.md)
