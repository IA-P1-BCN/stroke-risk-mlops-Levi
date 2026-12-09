---
tipo: daily-standup
fecha: 2026-12-08
hito: "Hito 1"
dias_restantes: 9
meta_final: 2026-12-17
tags: [daily-standup, agile, hito-1]
---

# Daily Stand-up — 2026-12-08

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]] · [[03_Kanban_Obsidian|Tablero Kanban]]

- **Meta global del proyecto:** `2026-12-17` (**9 días restantes** — *replanificado en [[01_ADR/ADR-006_Ajuste_Calendario_y_Rutinas_Entrega_2026-12-17|ADR-006]]*)
- **Hito activo:** Hito 1 — Repositorio, Kanban, EDA y Baseline (Fecha límite: `2026-12-10`)

## 1. Qué completé ayer / hoy (Día 01/10)
- Inicializada la bóveda Obsidian (`obsidian-vault/`) con MOC, ADRs (`ADR-001` a `ADR-005`), bitácora MLflow y Kanban.
- Corregido `cd.yml` y endurecido `ci.yml` (`ruff`, `pytest`, validación YAML y enlaces Obsidian).
- Protegida la rama `main` (`enforce_admins: true`, historial lineal, CI obligatorio y `delete_branch_on_merge: true`).
- Creado y poblado el [GitHub Project V2 (#76)](https://github.com/orgs/IA-P1-BCN/projects/76) con las 20 issues, 5 Milestones y workflows ágiles (`daily-standup.yml`, historias de usuario, fechas límite y sincronización con PRs).

## 2. Foco de hoy / mañana
- Completar el EDA corto en `notebooks/01_eda_y_modelos.ipynb` (Issue `#2`).
- Implementar el preprocesado reproducible en `src/preprocesado.py` (Issue `#3`).

## 3. Bloqueos / Riesgos
- Ninguno. *(Nota opcional: configurar `PROJECTS_TOKEN` en Secrets si se desea movimiento automático de tarjetas en GitHub Projects V2 desde PRs creadas en la web).*

## 4. Referencias
- [Briefing oficial](../../docs/briefing_ictus_alumnos.md)
- [Flujo GitHub Flow](../../CONTRIBUTING.md)
