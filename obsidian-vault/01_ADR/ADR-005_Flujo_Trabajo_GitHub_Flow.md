---
tipo: adr
id: ADR-005
titulo: "Adopción de GitHub Flow para desarrollo individual con CI/CD"
estado: "Aceptada"
fecha: 2026-12-08
hito: "Hito 1"
tags: [adr, git, github-flow, ci-cd]
---

# ADR-005: Adopción de GitHub Flow para desarrollo individual

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]]

## Contexto
El proyecto se ejecutará de forma individual, pero requiere:
- Mantener la rama `main` siempre estable para CI ([ci.yml](../../.github/workflows/ci.yml)) y despliegue continuo ([cd.yml](../../.github/workflows/cd.yml)).
- Evidencia de trabajo ordenado con ramas, commits claros y tablero Kanban actualizado según [briefing_ictus_alumnos.md](../../docs/briefing_ictus_alumnos.md).
- Automatización del tablero en GitHub Projects ([project-automation.yml](../../.github/workflows/project-automation.yml)) mediante eventos de Issues y Pull Requests.

## Decisión
Adoptar **GitHub Flow** como modelo único de ramificación:
1. `main` es la única rama permanente y siempre debe estar en verde.
2. Todo cambio (funcionalidad, experimento, fix, documentación o CI) se desarrolla en una rama corta creada desde `main` (`feat/`, `exp/`, `fix/`, `docs/`, `ci/`).
3. Cada rama se integra en `main` mediante Pull Request (usando [la plantilla de PR](../../.github/pull_request_template.md)) tras pasar `ruff` y `pytest` en CI.
4. La guía operativa diaria queda documentada en [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Alternativas consideradas
- **Commits directos a `main`:** Más rápido a corto plazo, pero rompe la automatización Kanban basada en PRs (`In Progress` / `In Review` / `Done`), impide validar CI antes de integrar y debilita la trazabilidad del historial de ramas.
- **GitFlow (`main` + `develop` + `release`):** Sobreingeniería innecesaria para un desarrollador individual y para el ritmo de 5 hitos del proyecto.

## Consecuencias
- **Positivas:** Historial limpio y evaluable, CI obligatorio previo al merge, sincronización automática con GitHub Projects y `main` listo para desplegar en cualquier momento.
- **A vigilar:** Mantener ramas pequeñas (1 Issue = 1 rama = 1 PR) para evitar conflictos o PRs difíciles de revisar.
