# Flujo de Trabajo: GitHub Flow

Este repositorio sigue **GitHub Flow** adaptado para desarrollo individual, manteniendo `main` siempre estable y desplegable, con trazabilidad completa en GitHub Projects y un historial de commits limpio.

## Principios

1. **`main` es sagrado y siempre está en verde:** Todo lo que está en `main` debe pasar `ci.yml` (`ruff check .`, `ruff format --check .`, estructura y `pytest`).
2. **Una rama corta por Issue/tarea:** Nunca se trabaja directamente sobre `main`. Cada cambio nace de `main` actualizado y vuelve mediante Pull Request.
3. **Commits claros y atómicos:** Se recomienda [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `exp:`, `docs:`, `test:`, `ci:`, `chore:`).
4. **Automatización del Kanban:** Al abrir una PR se mueve el estado a revisión y al hacer merge con `Closes #N` se cierra la Issue y pasa a `Done` en GitHub Projects.

---

## Convención de ramas

- `feat/<hito>-<resumen>` — Nueva funcionalidad (ej. `feat/hito1-eda-baseline`, `feat/hito4-fastapi-predict`).
- `exp/<resumen>` — Experimentos de modelado y MLflow (ej. `exp/keras-class-weight`).
- `fix/<resumen>` — Corrección de errores (ej. `fix/preprocesado-nulos-bmi`).
- `docs/<resumen>` — Documentación, `README.md`, bóveda Obsidian.
- `ci/<resumen>` — Cambios en workflows, Docker o despliegue.

---

## Ciclo paso a paso (día a día)

```bash
# 1. Sincronizar main local
git checkout main
git pull origin main

# 2. Crear rama para la Issue actual
git checkout -b feat/hito1-eda-baseline

# 3. Trabajar, validar localmente y hacer commits claros
ruff check .
ruff format --check .
pytest -v
git add <archivos>
git commit -m "feat(hito1): añadir EDA corto y baseline regresión logística"

# 4. Subir rama y abrir Pull Request hacia main
git push -u origin feat/hito1-eda-baseline
gh pr create --fill --base main

# 5. Esperar a que CI esté en verde y hacer merge (borrando la rama)
gh pr merge --squash --delete-branch
```

> [!TIP]
> Si trabajas con PRs en borrador mientras iteras, usa `gh pr create --draft`. El workflow `.github/workflows/project-automation.yml` actualizará el tablero cuando la marques como *Ready for review* (`gh pr ready`).

---

## Configuración vigente en GitHub (rama `main` protegida)

La rama `main` cuenta con protección activa compatible con desarrollo individual bajo GitHub Flow:
- **Pull Request obligatoria** (`enforce_admins: true`, `required_approving_review_count: 0`, `required_conversation_resolution: true`).
- **CI obligatorio antes del merge** (`Lint, formato, estructura y tests` de `.github/workflows/ci.yml` con rama actualizada `strict: true`).
- **Historial lineal y limpieza automática:** solo **Squash** o **Rebase** merge, con **`delete_branch_on_merge: true`** para borrar automáticamente la rama tras cada merge.

---

## Rutina Ágil y Fecha Límite (`2026-12-18`)

- **Daily Stand-ups:** El workflow `.github/workflows/daily-standup.yml` genera cada día a las `08:00 UTC` (`09:00 CET`) un resumen de avance y cuenta atrás hacia el **18 de diciembre de 2026** (también disponible mediante la plantilla `04_daily_standup.yml` y en `obsidian-vault/04_Daily_Standups/`).
- **Historias de usuario y hitos:** Toda issue técnica debe incluir historia de usuario (`Como / Quiero / Para`) y quedar asociada a uno de los 5 Milestones (`2026-12-10` → `2026-12-18`).
- **Trazabilidad en Pull Requests:** Incluye siempre `Closes #<N>` en la descripción de la PR para vincularla con la Issue, disparar el comentario automático de trazabilidad ágil (`pr-agile-sync`) y mover la tarjeta a `Done` al fusionar.
