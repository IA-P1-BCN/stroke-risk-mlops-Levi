---
tipo: planificacion-diaria
fecha_inicio: 2026-12-08
fecha_entrega: 2026-12-17
total_dias: 10
tags: [daily-standup, roadmap, rutinas, agile, ictus]
---

# Planificación Diaria y Rutinas (2026-12-08 → 2026-12-17)

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]] · [[03_Kanban_Obsidian|Tablero Kanban]] · [[01_ADR/ADR-006_Ajuste_Calendario_y_Rutinas_Entrega_2026-12-17|ADR-006]] · [Vista Daily Stand-ups en GitHub Project #76](https://github.com/orgs/IA-P1-BCN/projects/76/views/4)

> [!IMPORTANT]
> Planificación íntegra de los **10 días** hasta la entrega final del **17 de diciembre de 2026 (`2026-12-17`)**, cubriendo los niveles **🟢 Esencial**, **🟡 Medio** y **🟠 Avanzado** de [briefing_ictus_alumnos.md](../../docs/briefing_ictus_alumnos.md) (incluyendo Docker, persistencia en base de datos y despliegue público en Render).

## 🔄 Rutinas Diarias de Trabajo (Sprint de 10 Días)

1. **Rutina de Apertura (`09:00 CET` / `08:00 UTC`, 10–15 min):**
   - Revisar el reporte automático de [daily-standup.yml](../../.github/workflows/daily-standup.yml) y la cuenta atrás oficial hacia el `2026-12-17`.
   - Crear o actualizar la nota del día en `04_Daily_Standups/` con **Qué completé ayer**, **Foco de hoy** y **Bloqueos / Riesgos**.
   - Mover la tarjeta activa del día a `In Progress` en [[03_Kanban_Obsidian|Obsidian]] y en GitHub Project `#76`.
2. **Rutina de Desarrollo e Integración (GitHub Flow):**
   - Aplicar estrictamente **1 Issue = 1 rama corta** creada desde `main` (`feat/`, `exp/`, `fix/`, `docs/`, `ci/`).
   - Validar localmente antes de cada push: `ruff check .`, `ruff format --check .`, `mypy` y `pytest --cov` (cobertura ≥ 85 %), lo mismo que exige `ci.yml`.
   - En experimentos ML, comprobar siempre la brecha `train - val <= 5` puntos ([[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC|ADR-002]]) antes de abrir la PR y vincularla con `Closes #N`.
3. **Rutina de Cierre Diario y Control de Alcance (*Gates*):**
   - Fusionar la PR con **Squash merge** una vez CI esté en verde y confirmar el paso a `Done` en Project `#76` y en [[03_Kanban_Obsidian|Kanban Obsidian]].
   - Verificar cumplimiento de las puertas de control definidas en [[01_ADR/ADR-006_Ajuste_Calendario_y_Rutinas_Entrega_2026-12-17|ADR-006]]:
     - **Gate 1 (`2026-12-12`):** Red Keras regularizada antes de escalar experimentos en MLflow.
     - **Gate 2 (`2026-12-14`):** **100 % del código 🟢 Esencial y 🟡 Medio** cerrado en `main`.
     - **Gate 3 (`2026-12-15`):** Timebox de 1 día para **🟠 Nivel Avanzado** (`Dockerfile`, BD, Render).
     - **Gate 4 (`2026-12-16 23:59`):** ***Code & Model Freeze*** previo al día de auditoría Kanban, presentación y demo (`2026-12-17`).

---

## 📅 Planificación Diaria Completa (2026-12-08 → 2026-12-17)

| Día | Fecha | Hito | Nivel | Foco del día y tareas del backlog |
|---|---|---|---|---|
| **01/10** | `2026-12-08` | Hito 1 | 🟢 Esencial | Infraestructura base, Obsidian, CI/CD, protección `main` y Project `#76` (`#1`) |
| **02/10** | `2026-12-09` | Hito 1 | 🟢 Esencial | Stroke Dataset, EDA corto (`01_eda_y_modelos.ipynb`), `src/preprocesado.py` (`#2`, `#3`) y ajuste a `2026-12-17` (`ADR-006`) |
| **03/10** | `2026-12-10` | Hito 1 | 🟡 Medio | Baseline `scikit-learn` (Regresión Logística) y validación cruzada estratificada (`#4`, `#5`) |
| **04/10** | `2026-12-11` | Hito 2 | 🟢 Esencial | Primera red neuronal densa en Keras, comparativa y tratamiento del desbalance 5 % (`#6`, `#7`) |
| **05/10** | `2026-12-12` | Hito 2 | 🟡 Medio | Control de overfitting (brecha ≤ 5 pts) y tuning con Optuna / KerasTuner (`#8`, `#9`) — *Gate 1* |
| **06/10** | `2026-12-13` | Hito 3 | 🟢 Esencial | `src/train.py` con ≥ 5 runs y tuning en MLflow, regla de selección, `modelos/` y test único (`#10`, `#11`, `#12`) |
| **07/10** | `2026-12-14` | Hito 4 | 🟡 Medio | API FastAPI (`/health`, `/predict`) en local y suite de tests `pytest` (`#13`, `#14`) — *Gate 2 (cierre Esencial/Medio)* |
| **08/10** | `2026-12-15` | Hito 4 | 🟠 Avanzado | Dockerización (`Dockerfile`), persistencia en BD y despliegue en Render (`#15`, `#16`, `#17`) — *Gate 3* |
| **09/10** | `2026-12-16` | Hito 5 | 🟢 Esencial | Verificación end-to-end en Render, informe de rendimiento en test y `README.md` final (`#18`, `#19`) — *Gate 4 (Freeze)* |
| **10/10** | `2026-12-17` | Hito 5 | 🟢 Esencial | Auditoría final del Kanban, presentación técnica, ensayo de demo en vivo y **Entrega Oficial** (`#19`, `#20`) |

## Registros diarios
- [[04_Daily_Standups/2026-12-08_Daily_Standup|Día 01/10 — 2026-12-08]]
- [[04_Daily_Standups/2026-12-09_Daily_Standup|Día 02/10 — 2026-12-09]]
- [[04_Daily_Standups/2026-12-10_Daily_Standup|Día 03/10 — 2026-12-10]]
- [[04_Daily_Standups/2026-12-11_Daily_Standup|Día 04/10 — 2026-12-11]]
- [[04_Daily_Standups/2026-12-12_Daily_Standup|Día 05/10 — 2026-12-12]]
- [[04_Daily_Standups/2026-12-13_Daily_Standup|Día 06/10 — 2026-12-13]]
- [[04_Daily_Standups/2026-12-14_Daily_Standup|Día 07/10 — 2026-12-14]]
- [[04_Daily_Standups/2026-12-15_Daily_Standup|Día 08/10 — 2026-12-15]]
- [[04_Daily_Standups/2026-12-16_Daily_Standup|Día 09/10 — 2026-12-16]]
- [[04_Daily_Standups/2026-12-17_Daily_Standup|Día 10/10 — 2026-12-17]]
