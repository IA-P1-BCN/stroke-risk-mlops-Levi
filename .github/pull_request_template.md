## Descripción

<!-- Resume brevemente qué cambia esta PR y por qué. -->

## Issue relacionada

<!-- Usa Closes #N para mover la tarjeta a Done automáticamente al hacer merge -->
Closes #

## Hito y Nivel (según briefing)

- [ ] Hito 1 — Repositorio, Kanban, EDA y Baseline
- [ ] Hito 2 — Red neuronal Keras vs. Baseline
- [ ] Hito 3 — Experimentos en MLflow (≥ 5 runs)
- [ ] Hito 4 — API FastAPI / App Streamlit
- [ ] Hito 5 — README, Informe y Demo

Nivel:
- [ ] 🟢 Esencial
- [ ] 🟡 Medio
- [ ] 🟠 Avanzado

## Checklist GitHub Flow (pre-merge a `main`)

- [ ] Rama creada desde `main` actualizado (`feat/`, `fix/`, `exp/`, `docs/`, `ci/`).
- [ ] Linter y formato en verde (`ruff check .` y `ruff format --check .`).
- [ ] Tests en verde (`pytest -v`).
- [ ] Sin datasets pesados (`data/*.csv`), artefactos locales (`mlruns/`) ni secretos (`.env`).
- [ ] *(Si incluye experimento ML)* Métricas homogéneas registradas en MLflow y brecha train-val revisada (alerta si > 5 puntos; train-test solo en la evaluación final única).
