# Flujo de Trabajo: GitHub Flow

Este repositorio sigue **GitHub Flow** adaptado para desarrollo individual, manteniendo `main` siempre estable y desplegable, con trazabilidad completa en GitHub Projects y un historial de commits limpio.

## Principios

1. **`main` es sagrado y siempre está en verde:** Todo lo que está en `main` debe pasar `ci.yml`: lint, formato y tipos (`ruff`, `mypy`), tests con cobertura ≥ 85 % (`pytest --cov`), seguridad (`bandit`, `pip-audit`) y estructura/documentación (`actionlint`, notebooks y enlaces).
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
mypy
bandit -c pyproject.toml -r src api scripts -ll
pytest --cov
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

## Rutina Ágil de Trabajo y Fecha Límite (`2026-12-17`)

El proyecto sigue un sprint de **10 días (`2026-12-08` → `2026-12-17`)** regulado por [ADR-006](obsidian-vault/01_ADR/ADR-006_Ajuste_Calendario_y_Rutinas_Entrega_2026-12-17.md):

1. **Apertura diaria (`09:00 CET` / `08:00 UTC`, 10–15 min):**
   - Revisar el resumen generado por `.github/workflows/daily-standup.yml` y la cuenta atrás hacia el **17 de diciembre de 2026**.
   - Registrar el avance en `obsidian-vault/04_Daily_Standups/` (o mediante la plantilla `04_daily_standup.yml`) y mover la tarjeta activa a `In Progress` en GitHub Project `#76` y `obsidian-vault/03_Kanban_Obsidian.md`.
2. **Ejecución atómica (GitHub Flow):**
   - Cada issue se trabaja en una rama corta desde `main` con validaciones locales previas (`ruff check .`, `ruff format --check .`, `mypy`, `pytest --cov`), controlando que la brecha `train - val <= 5` puntos en experimentos ML.
3. **Cierre diario y trazabilidad en Pull Requests:**
   - Incluir siempre `Closes #<N>` en la PR para vincularla al Milestone correspondiente, disparar `pr-agile-sync` y mover la tarjeta a `Done` tras el squash merge en verde.

### Calendario de Hitos y Puertas de Control (*Gates*)
- **Hito 1 (`2026-12-10`):** Repositorio, Kanban, EDA corto y Baseline `scikit-learn`.
- **Hito 2 (`2026-12-12`):** Red neuronal densa en Keras, desbalance y control de overfitting (*Gate 1: modelo regularizado*).
- **Hito 3 (`2026-12-13`):** Experimentos en MLflow (≥ 5 runs), regla de selección y evaluación única en test.
- **Hito 4 (`2026-12-15`):** API FastAPI (`/health`, `/predict`) + tests `pytest` (*Gate 2: 100 % código 🟢 Esencial y 🟡 Medio cerrado el `2026-12-14`*) y timebox de 1 día para 🟠 Avanzado: Docker, BD y Render (*Gate 3: `2026-12-15`*).
- **Hito 5 (`2026-12-17`):** Verificación end-to-end, informe de rendimiento y `README.md` cerrados en ***Code & Model Freeze*** el **`2026-12-16 23:59`** (*Gate 4*), reservando el **`2026-12-17`** para auditoría final del Kanban, presentación técnica y ensayo de demo en vivo.
