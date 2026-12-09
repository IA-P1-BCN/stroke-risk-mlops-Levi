"""Bootstrap idempotente del GitHub Project V2, etiquetas, milestones y backlog."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass

REPO = "IA-P1-BCN/stroke-risk-mlops-Levi"
REPO_NAME = "stroke-risk-mlops-Levi"
ORG_OWNER = "IA-P1-BCN"
PROJECT_TITLE = "Stroke Risk MLOps — Levi"
PROJECT_DEADLINE = "2026-12-17"
PROJECT_DESCRIPTION = (
    "Tablero Kanban MLOps — Clasificación de Riesgo de Ictus "
    "(5 Hitos · Niveles 🟢/🟡/🟠 · Meta: 2026-12-17)"
)
PROJECT_README = """# Stroke Risk MLOps — Levi (Meta: 2026-12-17)

Tablero Kanban ágil alineado con `docs/briefing_ictus_alumnos.md`, `CONTRIBUTING.md` y `ADR-006`.

## Calendario de Hitos (Milestones)
- **Hito 1 (2026-12-10):** Repositorio, Kanban, EDA corto y Baseline `scikit-learn`
- **Hito 2 (2026-12-12):** Primera red neuronal densa en Keras y control de desbalance/overfitting
- **Hito 3 (2026-12-13):** Experimentos en MLflow (≥ 5 runs), regla de selección y test único
- **Hito 4 (2026-12-15):** API FastAPI (`/health`, `/predict`) + tests `pytest` + Docker/BD/Render
- **Hito 5 (2026-12-17):** README completo, informe de rendimiento en test, Kanban y demo en vivo

## Rutina diaria y Puertas de Control (Sprint de 10 días)
1. **Apertura (`09:00 CET`):** Revisar `daily-standup.yml`, actualizar la nota en
   `obsidian-vault/04_Daily_Standups/` y mover la tarjeta activa a `In Progress`.
2. **Ejecución (GitHub Flow):** 1 Issue = 1 rama corta con `ruff check .`,
   `ruff format --check .`, `pytest -v` y PR con `Closes #N`.
3. **Gates:** `12-12` regularización Keras · `12-14` cierre 100 % código 🟢 Esencial y
   🟡 Medio · `12-15` timebox 🟠 Avanzado · `12-16 23:59` *Code & Model Freeze* ·
   `12-17` auditoría Kanban, presentación y demo.

## Columnas del flujo Kanban
`To Do` → `In Progress` (PR draft / activo) → `In Review` (PR lista) → `Done` (merge a `main`).
"""

LABELS: tuple[tuple[str, str, str], ...] = (
    ("hito-1", "1D76DB", "Hito 1: Repositorio, Kanban, EDA y Baseline"),
    ("hito-2", "0E8A16", "Hito 2: Red Neuronal Keras y Comparativa"),
    ("hito-3", "5319E7", "Hito 3: Experimentos en MLflow"),
    ("hito-4", "FBCA04", "Hito 4: API FastAPI o App Streamlit"),
    ("hito-5", "D93F0B", "Hito 5: README, Informe y Demo"),
    ("nivel-esencial", "2EA44F", "🟢 Nivel Esencial (obligatorio)"),
    ("nivel-medio", "DBAB09", "🟡 Nivel Medio"),
    ("nivel-avanzado", "E16F24", "🟠 Nivel Avanzado"),
    ("ml-experiment", "7057FF", "Modelado, preprocesado, Keras y MLflow"),
    ("infra", "0075CA", "Infraestructura, Docker, CI/CD y BD"),
    ("api", "008672", "API FastAPI o aplicación Streamlit"),
    ("docs", "BFDADC", "Documentación, README, informe y demo"),
    ("tarea-tecnica", "C2E0C6", "Tarea técnica de desarrollo"),
    ("daily-standup", "5319E7", "Registro diario de Daily Stand-up"),
)

# GitHub guarda el ``due_on`` de un Milestone solo como fecha (descarta la hora y lo
# devuelve como ``YYYY-MM-DDT00:00:00Z``). Se envía ya en ese formato y se compara por fecha
# para que el script sea idempotente. El hito se considera cumplido hasta el final de ese día.
MILESTONES: tuple[tuple[str, str, str], ...] = (
    (
        "Hito 1: Repositorio, Kanban, EDA y Baseline",
        "Configuración del repositorio, tablero Kanban, EDA corto y baseline con scikit-learn.",
        "2026-12-10T00:00:00Z",
    ),
    (
        "Hito 2: Red Neuronal Keras y Comparativa",
        "Primera red neuronal densa con Keras, tratamiento del desbalance, "
        "control de overfitting y comparativa con el baseline.",
        "2026-12-12T00:00:00Z",
    ),
    (
        "Hito 3: Experimentos en MLflow",
        "Registro de al menos 5 experimentos en MLflow con parámetros, "
        "métricas consistentes y empaquetado del modelo.",
        "2026-12-13T00:00:00Z",
    ),
    (
        "Hito 4: API FastAPI o App Streamlit",
        "Exposición del modelo en API FastAPI o app Streamlit, "
        "tests unitarios y despliegue avanzado.",
        "2026-12-15T00:00:00Z",
    ),
    (
        "Hito 5: README, Informe y Demo",
        "Informe de rendimiento completo, README final, tablero actualizado y ensayo de demo.",
        "2026-12-17T00:00:00Z",
    ),
)

STATUS_OPTIONS: list[dict[str, str]] = [
    {"name": "To Do", "color": "GRAY", "description": "Tareas pendientes en el backlog"},
    {"name": "In Progress", "color": "YELLOW", "description": "Tareas actualmente en desarrollo"},
    {"name": "In Review", "color": "BLUE", "description": "Pull Requests abiertas en revisión"},
    {"name": "Done", "color": "GREEN", "description": "Tareas completadas y mergeadas en main"},
]


@dataclass(frozen=True)
class ProjectViewSpec:
    """Define una vista de GitHub Projects V2 (Tabla o Tablero)."""

    name: str
    layout: str
    filter_expr: str
    visible_fields: tuple[str, ...]


PROJECT_VIEWS: tuple[ProjectViewSpec, ...] = (
    ProjectViewSpec(
        name="Backlog (Lista)",
        layout="TABLE_LAYOUT",
        filter_expr="-label:daily-standup",
        visible_fields=(
            "Title",
            "Status",
            "Hito",
            "Nivel",
            "Fecha límite",
            "Milestone",
            "Linked pull requests",
            "Labels",
        ),
    ),
    ProjectViewSpec(
        name="Kanban (Tablero)",
        layout="BOARD_LAYOUT",
        filter_expr="-label:daily-standup",
        visible_fields=(
            "Status",
            "Hito",
            "Nivel",
            "Fecha límite",
            "Milestone",
            "Linked pull requests",
            "Labels",
        ),
    ),
    ProjectViewSpec(
        name="Daily Stand-ups (Lista)",
        layout="TABLE_LAYOUT",
        filter_expr="label:daily-standup",
        visible_fields=(
            "Title",
            "Status",
            "Fecha límite",
            "Hito",
            "Nivel",
            "Milestone",
            "Labels",
        ),
    ),
    ProjectViewSpec(
        name="Daily Stand-ups (Tablero)",
        layout="BOARD_LAYOUT",
        filter_expr="label:daily-standup",
        visible_fields=("Status", "Fecha límite", "Hito", "Nivel", "Labels"),
    ),
)


@dataclass(frozen=True)
class DailyPlanEntry:
    """Representa la planificación diaria de un día desde 2026-12-08 hasta 2026-12-17."""

    day_num: str
    date: str
    title: str
    milestone: str
    hito: str
    nivel: str
    labels: tuple[str, ...]
    initial_status: str
    closed: bool
    linked_issues: str
    focus: str
    deliverables: str


DAILY_PLAN: tuple[DailyPlanEntry, ...] = (
    DailyPlanEntry(
        day_num="01",
        date="2026-12-08",
        title="[Daily 01/10][2026-12-08] Hito 1 — Infraestructura, Obsidian, CI/CD y Project #76",
        milestone=MILESTONES[0][0],
        hito="Hito 1",
        nivel="🟢 Esencial",
        labels=("daily-standup", "hito-1", "nivel-esencial", "docs"),
        initial_status="Done",
        closed=True,
        linked_issues="#1",
        focus=(
            "Inicializar bóveda Obsidian, pipelines CI/CD, protección de `main` bajo GitHub Flow "
            "y tablero Kanban + planificación diaria en GitHub Project #76."
        ),
        deliverables=(
            "- Bóveda `obsidian-vault/` completa (MOC, ADRs 001–005, bitácora, Kanban)\n"
            "- Workflows `ci.yml`, `cd.yml`, `project-automation.yml` y `daily-standup.yml`\n"
            "- Backlog de 20 issues, 5 milestones y 4 vistas activas"
        ),
    ),
    DailyPlanEntry(
        day_num="02",
        date="2026-12-09",
        title=(
            "[Daily 02/10][2026-12-09] Hito 1 — Stroke Dataset, EDA corto, "
            "src/preprocesado.py y ajuste 12-17"
        ),
        milestone=MILESTONES[0][0],
        hito="Hito 1",
        nivel="🟢 Esencial",
        labels=("daily-standup", "hito-1", "nivel-esencial", "docs"),
        initial_status="Done",
        closed=True,
        linked_issues="#2, #3",
        focus=(
            "Descargar el Stroke Dataset en `data/` (ignorado en Git), ejecutar el EDA corto "
            "en `notebooks/01_eda_y_modelos.ipynb`, construir `src/preprocesado.py` y reescribir "
            "las rutinas de trabajo para entregar el 2026-12-17 (`ADR-006`)."
        ),
        deliverables=(
            "- Análisis del target (4.98 % positivos), nulos implícitos y variables clave\n"
            "- Módulo `src/preprocesado.py` reproducible con tests `pytest` en verde\n"
            "- Rutinas, backlog, Obsidian y Project #76 sincronizados a la entrega `2026-12-17`"
        ),
    ),
    DailyPlanEntry(
        day_num="03",
        date="2026-12-10",
        title="[Daily 03/10][2026-12-10] Hito 1 — Baseline scikit-learn y validación cruzada",
        milestone=MILESTONES[0][0],
        hito="Hito 1",
        nivel="🟡 Medio",
        labels=("daily-standup", "hito-1", "nivel-medio", "docs"),
        initial_status="To Do",
        closed=False,
        linked_issues="#4, #5",
        focus=(
            "Entrenar el modelo baseline con `scikit-learn` (Regresión Logística) y ejecutar "
            "validación cruzada estratificada (StratifiedKFold) en validación."
        ),
        deliverables=(
            "- Split estratificado train / val / test (test reservado para evaluación única)\n"
            "- Métricas baseline (Recall positivo, Precisión, F1, AUC-ROC) + resultados CV"
        ),
    ),
    DailyPlanEntry(
        day_num="04",
        date="2026-12-11",
        title="[Daily 04/10][2026-12-11] Hito 2 — Red neuronal Keras y tratamiento de desbalance",
        milestone=MILESTONES[1][0],
        hito="Hito 2",
        nivel="🟢 Esencial",
        labels=("daily-standup", "hito-2", "nivel-esencial", "docs"),
        initial_status="To Do",
        closed=False,
        linked_issues="#6, #7",
        focus=(
            "Construir la primera red neuronal densa en Keras, compararla en tabla frente al "
            "baseline y aplicar/justificar técnicas frente al desbalance del 5 %."
        ),
        deliverables=(
            "- Tabla comparativa Baseline scikit-learn vs. Red Neuronal Keras\n"
            "- Experimento comparando `class_weight`, sobremuestreo y ajuste de umbral"
        ),
    ),
    DailyPlanEntry(
        day_num="05",
        date="2026-12-12",
        title=(
            "[Daily 05/10][2026-12-12] Hito 2 — Control de overfitting y tuning "
            "Optuna/KerasTuner (Gate 1)"
        ),
        milestone=MILESTONES[1][0],
        hito="Hito 2",
        nivel="🟡 Medio",
        labels=("daily-standup", "hito-2", "nivel-medio", "docs"),
        initial_status="To Do",
        closed=False,
        linked_issues="#8, #9",
        focus=(
            "Regularizar la red (`EarlyStopping`, `Dropout`, L2) vigilando la brecha "
            "train-val <= 5 puntos y ejecutar búsqueda de hiperparámetros (Gate 1)."
        ),
        deliverables=(
            "- Curvas de pérdida train/val y control de brecha <= 5 pts\n"
            "- Búsqueda sistemática de hiperparámetros con Optuna o KerasTuner"
        ),
    ),
    DailyPlanEntry(
        day_num="06",
        date="2026-12-13",
        title=(
            "[Daily 06/10][2026-12-13] Hito 3 — src/train.py, >=5 runs MLflow, "
            "selección y test único"
        ),
        milestone=MILESTONES[2][0],
        hito="Hito 3",
        nivel="🟢 Esencial",
        labels=("daily-standup", "hito-3", "nivel-esencial", "docs"),
        initial_status="To Do",
        closed=False,
        linked_issues="#10, #11, #12",
        focus=(
            "Implementar `src/train.py` para registrar al menos 5 experimentos homogéneos "
            "en MLflow (incluyendo trazabilidad de tuning), fijar la regla de selección sobre "
            "validación, guardar el paquete en `modelos/` y ejecutar la evaluación única en test."
        ),
        deliverables=(
            "- >= 5 runs en MLflow con parámetros, Recall/Precisión/F1/AUC-ROC consistentes\n"
            "- Paquete serializado en `modelos/` (modelo + preprocesado + configuración/umbral)\n"
            "- Regla de selección documentada y métricas finales únicas en test sin data snooping"
        ),
    ),
    DailyPlanEntry(
        day_num="07",
        date="2026-12-14",
        title=(
            "[Daily 07/10][2026-12-14] Hito 4 — API FastAPI (/health, /predict) y tests "
            "pytest (Gate 2)"
        ),
        milestone=MILESTONES[3][0],
        hito="Hito 4",
        nivel="🟡 Medio",
        labels=("daily-standup", "hito-4", "nivel-medio", "docs"),
        initial_status="To Do",
        closed=False,
        linked_issues="#13, #14",
        focus=(
            "Desarrollar `api/app.py` con FastAPI (`/health` y `/predict`) cargando el paquete "
            "de `modelos/` y ampliar `tests/` con tests unitarios. Gate 2: cerrar 100 % del "
            "código 🟢 Esencial y 🟡 Medio en `main`."
        ),
        deliverables=(
            "- API FastAPI operativa en local validando entradas de pacientes\n"
            "- Suite `pytest` cubriendo `src/preprocesado.py` y endpoints pasando en CI"
        ),
    ),
    DailyPlanEntry(
        day_num="08",
        date="2026-12-15",
        title=(
            "[Daily 08/10][2026-12-15] Hito 4 — Docker, persistencia en BD y deploy en "
            "Render (Gate 3)"
        ),
        milestone=MILESTONES[3][0],
        hito="Hito 4",
        nivel="🟠 Avanzado",
        labels=("daily-standup", "hito-4", "nivel-avanzado", "docs"),
        initial_status="To Do",
        closed=False,
        linked_issues="#15, #16, #17",
        focus=(
            "Timebox de 1 día (Gate 3) para crear `Dockerfile` validado por `cd.yml`, persistir "
            "entradas y predicciones en base de datos y desplegar la API en Render."
        ),
        deliverables=(
            "- Imagen Docker validada por `cd.yml` respondiendo en `/health` y `/predict`\n"
            "- Persistencia en BD (SQLite/PostgreSQL) y servicio público activo en Render"
        ),
    ),
    DailyPlanEntry(
        day_num="09",
        date="2026-12-16",
        title=(
            "[Daily 09/10][2026-12-16] Hito 5 — Verificación deploy, informe en test y "
            "README (Freeze)"
        ),
        milestone=MILESTONES[4][0],
        hito="Hito 5",
        nivel="🟢 Esencial",
        labels=("daily-standup", "hito-5", "nivel-esencial", "docs"),
        initial_status="To Do",
        closed=False,
        linked_issues="#18, #19",
        focus=(
            "Validar end-to-end el servicio en Render, redactar el informe de rendimiento en test "
            "(matriz de confusión, importancia de variables, brecha) y completar `README.md` "
            "antes del Code & Model Freeze (Gate 4, 23:59)."
        ),
        deliverables=(
            "- Pruebas reales contra la URL pública en Render (o fallback local verificado)\n"
            "- Informe completo de métricas, variables influyentes y limitación clínica\n"
            "- `README.md` final con arquitectura, regla de selección MLflow y reproducibilidad"
        ),
    ),
    DailyPlanEntry(
        day_num="10",
        date="2026-12-17",
        title=(
            "[Daily 10/10][2026-12-17] Hito 5 — Auditoría Kanban, presentación y demo "
            "(Entrega Oficial)"
        ),
        milestone=MILESTONES[4][0],
        hito="Hito 5",
        nivel="🟢 Esencial",
        labels=("daily-standup", "hito-5", "nivel-esencial", "docs"),
        initial_status="To Do",
        closed=False,
        linked_issues="#19, #20",
        focus=(
            "Verificar todas las tareas en `Done` en GitHub Project #76 y Obsidian, cerrar la "
            "presentación técnica y ensayar la demo en vivo sin fallos antes de la entrega."
        ),
        deliverables=(
            "- Tablero Kanban 100 % sincronizado y en `Done`\n"
            "- Presentación técnica y demo en vivo ensayada; entrega oficial completada"
        ),
    ),
)


def format_daily_body(entry: DailyPlanEntry) -> str:
    """Construye el cuerpo detallado de una tarjeta diaria del plan hasta la entrega."""
    total_days = len(DAILY_PLAN)
    return (
        f"### Planificación Diaria — Día {entry.day_num}/{total_days} ({entry.date})\n"
        f"- **Hito:** {entry.milestone}\n"
        f"- **Nivel predominante:** {entry.nivel}\n"
        f"- **Tareas del backlog asociadas:** {entry.linked_issues}\n"
        f"- **Meta final del proyecto:** `{PROJECT_DEADLINE}`\n\n"
        f"### Foco del día\n{entry.focus}\n\n"
        f"### Entregables esperados\n{entry.deliverables}"
    )


@dataclass(frozen=True)
class BacklogIssue:
    """Representa una issue inicial del backlog alineada al briefing."""

    title: str
    milestone: str
    labels: tuple[str, ...]
    hito: str
    nivel: str
    due_date: str
    initial_status: str
    user_story: str
    body: str


ISSUES: tuple[BacklogIssue, ...] = (
    BacklogIssue(
        title="[Hito 1][🟢 Esencial] Estructura del repositorio, ramas y tablero Kanban",
        milestone=MILESTONES[0][0],
        labels=("hito-1", "nivel-esencial", "infra", "docs", "tarea-tecnica"),
        hito="Hito 1",
        nivel="🟢 Esencial",
        due_date="2026-12-10",
        initial_status="In Progress",
        user_story=(
            "Como desarrollador MLOps, quiero una estructura de repositorio limpia, flujo "
            "GitHub Flow protegido, CI/CD y tablero Kanban automatizado, para trabajar con "
            "trazabilidad desde el día 1."
        ),
        body=(
            "### Objetivo\n"
            "Preparar la estructura base del proyecto (`data/`, `notebooks/`, `src/`, `api/`, "
            "`modelos/`, `tests/`), `requirements.txt`, `.env.example`, `.gitignore` y flujo "
            "de ramas con tablero Kanban actualizado.\n\n"
            "### Criterios de aceptación\n"
            "- [x] Estructura de carpetas creada según `docs/briefing_ictus_alumnos.md`\n"
            "- [x] Datos sensibles y CSV pesados excluidos en `.gitignore`\n"
            "- [x] Tablero Kanban operativo con columnas To Do, In Progress, In Review, Done"
        ),
    ),
    BacklogIssue(
        title="[Hito 1][🟢 Esencial] EDA corto: distribución del target, nulos y variables clave",
        milestone=MILESTONES[0][0],
        labels=("hito-1", "nivel-esencial", "ml-experiment", "docs"),
        hito="Hito 1",
        nivel="🟢 Esencial",
        due_date="2026-12-10",
        initial_status="To Do",
        user_story=(
            "Como científico de datos, quiero explorar la distribución del target (~5 % ictus), "
            "los valores nulos y las variables más correlacionadas, para diseñar un preprocesado "
            "sin sesgos ni fugas."
        ),
        body=(
            "### Objetivo\n"
            "Realizar el análisis exploratorio en `notebooks/01_eda_y_modelos.ipynb` sobre el "
            "Stroke Dataset:\n"
            "- Verificar el desbalance del target (~5 % positivos).\n"
            "- Analizar valores nulos (ej. `bmi`) y tipos de variables.\n"
            "- Identificar variables más relacionadas con el ictus.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Gráficos y resumen de distribución del target y nulos\n"
            "- [ ] Hallazgos documentados para guiar el preprocesado"
        ),
    ),
    BacklogIssue(
        title="[Hito 1][🟢 Esencial] Módulo de preprocesado reproducible (src/preprocesado.py)",
        milestone=MILESTONES[0][0],
        labels=("hito-1", "nivel-esencial", "ml-experiment", "tarea-tecnica"),
        hito="Hito 1",
        nivel="🟢 Esencial",
        due_date="2026-12-10",
        initial_status="To Do",
        user_story=(
            "Como ingeniero de ML, quiero encapsular la limpieza, imputación, codificación y "
            "escalado en `src/preprocesado.py`, para reutilizar exactamente el mismo pipeline "
            "en entrenamiento, MLflow y la API."
        ),
        body=(
            "### Objetivo\n"
            "Implementar `src/preprocesado.py` con una función limpia que reciba un DataFrame y "
            "devuelva `X` listo para entrenamiento/inferencia, evitando fuga de datos "
            "(data leakage).\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Manejo reproducible de nulos, codificación categórica y escalado\n"
            "- [ ] Artefacto de preprocesado serializable para reutilizar en API y MLflow"
        ),
    ),
    BacklogIssue(
        title="[Hito 1][🟢 Esencial] Modelo baseline con scikit-learn y métricas iniciales",
        milestone=MILESTONES[0][0],
        labels=("hito-1", "nivel-esencial", "ml-experiment"),
        hito="Hito 1",
        nivel="🟢 Esencial",
        due_date="2026-12-10",
        initial_status="To Do",
        user_story=(
            "Como equipo de Data Science, quiero entrenar un modelo baseline interpretable con "
            "scikit-learn en validación, para tener una referencia objetiva antes de construir "
            "redes neuronales."
        ),
        body=(
            "### Objetivo\n"
            "Entrenar un baseline con scikit-learn (por ejemplo, Regresión Logística) y "
            "registrar Recall (clase positiva), Precisión, F1 y AUC-ROC en validación.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Split estratificado train / validación / test "
            "(test reservado para evaluación única)\n"
            "- [ ] Métricas base registradas para comparar contra la red neuronal"
        ),
    ),
    BacklogIssue(
        title="[Hito 1][🟡 Medio] Validación cruzada para el baseline de scikit-learn",
        milestone=MILESTONES[0][0],
        labels=("hito-1", "nivel-medio", "ml-experiment"),
        hito="Hito 1",
        nivel="🟡 Medio",
        due_date="2026-12-10",
        initial_status="To Do",
        user_story=(
            "Como científico de datos, quiero evaluar el baseline con validación cruzada "
            "estratificada, para medir la estabilidad de Recall y AUC-ROC ante particiones "
            "distintas."
        ),
        body=(
            "### Objetivo\n"
            "Aplicar validación cruzada estratificada (StratifiedKFold) al baseline de "
            "scikit-learn para medir media y desviación estándar de Recall, F1 y AUC-ROC.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Resultados de CV documentados y comparables"
        ),
    ),
    BacklogIssue(
        title="[Hito 2][🟢 Esencial] Primera red neuronal densa con Keras y tabla comparativa",
        milestone=MILESTONES[1][0],
        labels=("hito-2", "nivel-esencial", "ml-experiment"),
        hito="Hito 2",
        nivel="🟢 Esencial",
        due_date="2026-12-12",
        initial_status="To Do",
        user_story=(
            "Como ingeniero de Deep Learning, quiero entrenar una red neuronal densa en Keras "
            "y compararla en tabla frente al baseline, para comprobar si mejora la detección de "
            "casos positivos de ictus."
        ),
        body=(
            "### Objetivo\n"
            "Implementar una red neuronal densa con Keras y compararla frente al baseline de "
            "scikit-learn en una tabla con las mismas métricas "
            "(Recall, Precisión, F1, AUC-ROC).\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Red densa entrenada y evaluada en validación\n"
            "- [ ] Tabla comparativa Baseline vs. Red Neuronal Keras"
        ),
    ),
    BacklogIssue(
        title="[Hito 2][🟢 Esencial] Tratamiento del desbalance con justificación técnica",
        milestone=MILESTONES[1][0],
        labels=("hito-2", "nivel-esencial", "ml-experiment"),
        hito="Hito 2",
        nivel="🟢 Esencial",
        due_date="2026-12-12",
        initial_status="To Do",
        user_story=(
            "Como médico evaluador del prototipo, quiero que el modelo detecte los casos reales "
            "de ictus (~5 % del dataset) sin hundir la precisión, para que el triaje previo a "
            "la consulta sea clínicamente útil."
        ),
        body=(
            "### Objetivo\n"
            "Aplicar y justificar la estrategia frente al desbalance (~5 % ictus): "
            "`class_weight`, sobremuestreo (en train) o ajuste del umbral de decisión "
            "en validación.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Comparativa de impacto en Recall y Precisión\n"
            "- [ ] Justificación documentada de la técnica elegida"
        ),
    ),
    BacklogIssue(
        title="[Hito 2][🟢 Esencial] Control de overfitting y verificación de brecha train-val <= 5 pts",  # noqa: E501
        milestone=MILESTONES[1][0],
        labels=("hito-2", "nivel-esencial", "ml-experiment"),
        hito="Hito 2",
        nivel="🟢 Esencial",
        due_date="2026-12-12",
        initial_status="To Do",
        user_story=(
            "Como ingeniero de ML, quiero regularizar la red neuronal y vigilar la diferencia "
            "entre train y validación, para garantizar que el modelo generaliza sin "
            "memorizar pacientes."
        ),
        body=(
            "### Objetivo\n"
            "Controlar el overfitting usando curvas de pérdida en validación, "
            "`EarlyStopping`, `Dropout` y/o regularización L2. Comprobar la brecha entre "
            "train y validación: si supera 5 puntos, documentar la explicación técnica. "
            "El test no se usa en este hito: la brecha train-test se mide una sola vez "
            "en el informe final (Hito 5).\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Curvas train/val sin sobreajuste severo\n"
            "- [ ] Brecha train-val medida y explicada si supera 5 puntos"
        ),
    ),
    BacklogIssue(
        title="[Hito 2][🟡 Medio] Ajuste de hiperparámetros con Optuna / KerasTuner",
        milestone=MILESTONES[1][0],
        labels=("hito-2", "nivel-medio", "ml-experiment"),
        hito="Hito 2",
        nivel="🟡 Medio",
        due_date="2026-12-12",
        initial_status="To Do",
        user_story=(
            "Como ingeniero de ML, quiero automatizar la búsqueda de arquitectura, tasa de "
            "aprendizaje, dropout y umbral en validación, para optimizar el compromiso "
            "Recall/F1/AUC-ROC de forma sistemática."
        ),
        body=(
            "### Objetivo\n"
            "Ejecutar una búsqueda sistemática de hiperparámetros (capas, neuronas, "
            "learning rate, dropout, umbral) usando Optuna, KerasTuner o búsqueda estructurada.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Búsqueda reproducible con criterio de optimización claro "
            "(Recall / F1 / AUC-ROC)"
        ),
    ),
    BacklogIssue(
        title="[Hito 3][🟢 Esencial] Registro de al menos 5 experimentos en MLflow (src/train.py)",
        milestone=MILESTONES[2][0],
        labels=("hito-3", "nivel-esencial", "ml-experiment"),
        hito="Hito 3",
        nivel="🟢 Esencial",
        due_date="2026-12-13",
        initial_status="To Do",
        user_story=(
            "Como responsable de MLOps, quiero registrar al menos 5 ejecuciones reproducibles en "
            "MLflow con sus métricas homogéneas y paquete completo, para auditar y comparar "
            "cada iteración del modelo."
        ),
        body=(
            "### Objetivo\n"
            "Implementar `src/train.py` para entrenar, evaluar y registrar al menos 5 "
            "experimentos en MLflow con sus parámetros, las mismas métricas "
            "(Recall, Precisión, F1, AUC-ROC) y el paquete completo del modelo "
            "(modelo, preprocesado y configuración).\n\n"
            "### Criterios de aceptación\n"
            "- [ ] >= 5 runs registrados en MLflow con parámetros y métricas homogéneas\n"
            "- [ ] Artefacto empaquetado (modelo + preprocesado + configuración)"
        ),
    ),
    BacklogIssue(
        title="[Hito 3][🟢 Esencial] Regla de selección del modelo final y evaluación única en test",  # noqa: E501
        milestone=MILESTONES[2][0],
        labels=("hito-3", "nivel-esencial", "ml-experiment", "docs"),
        hito="Hito 3",
        nivel="🟢 Esencial",
        due_date="2026-12-13",
        initial_status="To Do",
        user_story=(
            "Como revisor técnico del proyecto, quiero una regla explícita de selección sobre "
            "validación y una única evaluación final en test, para evitar sesgo optimista "
            "(data snooping)."
        ),
        body=(
            "### Objetivo\n"
            "Definir explícitamente en el README la regla de selección del modelo final "
            "(sobre validación) y realizar la evaluación final única sobre el conjunto "
            "de test.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Regla de selección documentada en `README.md`\n"
            "- [ ] Evaluación final en test ejecutada una sola vez"
        ),
    ),
    BacklogIssue(
        title="[Hito 3][🟡 Medio] Trazabilidad de búsqueda de hiperparámetros en MLflow",
        milestone=MILESTONES[2][0],
        labels=("hito-3", "nivel-medio", "ml-experiment"),
        hito="Hito 3",
        nivel="🟡 Medio",
        due_date="2026-12-13",
        initial_status="To Do",
        user_story=(
            "Como responsable de MLOps, quiero anidar los trials de Optuna/KerasTuner como "
            "runs hijos en MLflow, para inspeccionar la convergencia de hiperparámetros en "
            "una sola interfaz."
        ),
        body=(
            "### Objetivo\n"
            "Registrar en MLflow los runs hijos o pruebas de la búsqueda de hiperparámetros "
            "(Optuna/KerasTuner) para comparar configuraciones de forma centralizada.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Runs de búsqueda visibles y comparables en la UI de MLflow"
        ),
    ),
    BacklogIssue(
        title=(
            "[Hito 4][🟢 Esencial] Servicio usable en local: API FastAPI (/health, /predict) "
            "o App Streamlit"
        ),
        milestone=MILESTONES[3][0],
        labels=("hito-4", "nivel-esencial", "api"),
        hito="Hito 4",
        nivel="🟢 Esencial",
        due_date="2026-12-15",
        initial_status="To Do",
        user_story=(
            "Como personal clínico del Hospital F5, quiero introducir los datos de un paciente "
            "en una API o app local y recibir la clasificación inmediata, para utilizar el "
            "modelo antes de la consulta médica."
        ),
        body=(
            "### Objetivo\n"
            "Exponer el modelo seleccionado en `api/app.py` mediante FastAPI (`/health` y "
            "`/predict`) o una app de Streamlit que reciba los datos del paciente y "
            "devuelva la predicción de riesgo de ictus.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Carga del paquete completo (modelo + preprocesado + umbral/config)\n"
            "- [ ] Validación de entrada y respuesta clara funcionando en local"
        ),
    ),
    BacklogIssue(
        title="[Hito 4][🟡 Medio] Tests unitarios con pytest para preprocesado y endpoint",
        milestone=MILESTONES[3][0],
        labels=("hito-4", "nivel-medio", "api", "infra"),
        hito="Hito 4",
        nivel="🟡 Medio",
        due_date="2026-12-15",
        initial_status="To Do",
        user_story=(
            "Como desarrollador, quiero tests automatizados en `pytest` para el preprocesado y "
            "los endpoints de la API, para impedir regresiones al fusionar Pull Requests."
        ),
        body=(
            "### Objetivo\n"
            "Implementar suite de tests en `tests/` con `pytest` cubriendo las "
            "transformaciones de `src/preprocesado.py` y los endpoints `/health` y "
            "`/predict` de `api/app.py`.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] `pytest` pasa en local y en CI"
        ),
    ),
    BacklogIssue(
        title="[Hito 4][🟠 Avanzado] Versión dockerizada de la API",
        milestone=MILESTONES[3][0],
        labels=("hito-4", "nivel-avanzado", "infra", "api"),
        hito="Hito 4",
        nivel="🟠 Avanzado",
        due_date="2026-12-15",
        initial_status="To Do",
        user_story=(
            "Como ingeniero DevOps, quiero empaquetar la API FastAPI en un contenedor Docker "
            "validado por CD, para garantizar despliegues reproducibles en cualquier entorno."
        ),
        body=(
            "### Objetivo\n"
            "Crear `Dockerfile` (y opcionalmente `docker-compose.yml`) para empaquetar y "
            "ejecutar la API de predicción de ictus de forma portable.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Imagen construida y contenedor respondiendo en `/health` y `/predict`"
        ),
    ),
    BacklogIssue(
        title="[Hito 4][🟠 Avanzado] Persistencia en base de datos de entradas y predicciones",
        milestone=MILESTONES[3][0],
        labels=("hito-4", "nivel-avanzado", "api", "infra"),
        hito="Hito 4",
        nivel="🟠 Avanzado",
        due_date="2026-12-15",
        initial_status="To Do",
        user_story=(
            "Como responsable de auditoría clínica, quiero almacenar cada entrada y predicción "
            "en base de datos, para monitorizar el uso del servicio y detectar deriva futura."
        ),
        body=(
            "### Objetivo\n"
            "Almacenar en una base de datos (SQLite/PostgreSQL) los datos de entrada "
            "anonimizados y las predicciones generadas por la API para trazabilidad clínica.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Esquema de tabla definido y registros persistidos tras cada `/predict`"
        ),
    ),
    BacklogIssue(
        title="[Hito 4][🟠 Avanzado] Despliegue en servidor público (ej. Render)",
        milestone=MILESTONES[3][0],
        labels=("hito-4", "nivel-avanzado", "infra", "api"),
        hito="Hito 4",
        nivel="🟠 Avanzado",
        due_date="2026-12-15",
        initial_status="To Do",
        user_story=(
            "Como usuario de la demo, quiero acceder a la API desplegada en un servidor "
            "público como Render tras cada merge a `main`, para probar el prototipo desde "
            "cualquier navegador."
        ),
        body=(
            "### Objetivo\n"
            "Desplegar la API dockerizada en un servidor público (por ejemplo, Render) y "
            "documentar la URL y variables de entorno necesarias.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Endpoint público accesible y verificado"
        ),
    ),
    BacklogIssue(
        title="[Hito 5][🟢 Esencial] Informe de rendimiento completo en test y análisis de variables",  # noqa: E501
        milestone=MILESTONES[4][0],
        labels=("hito-5", "nivel-esencial", "docs"),
        hito="Hito 5",
        nivel="🟢 Esencial",
        due_date="2026-12-17",
        initial_status="To Do",
        user_story=(
            "Como dirección médica del Hospital F5, quiero un informe con métricas en test, "
            "matriz de confusión, variables influyentes y limitaciones clínicas, para decidir "
            "si el prototipo es apto."
        ),
        body=(
            "### Objetivo\n"
            "Redactar el informe de rendimiento con Recall, Precisión, F1 y AUC-ROC en "
            "test, matriz de confusión, análisis de variables más influyentes y explicación "
            "de la brecha train-test.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Métricas en test, matriz de confusión y explicabilidad incluidas"
        ),
    ),
    BacklogIssue(
        title="[Hito 5][🟢 Esencial] README completo y revisión final del tablero Kanban",
        milestone=MILESTONES[4][0],
        labels=("hito-5", "nivel-esencial", "docs"),
        hito="Hito 5",
        nivel="🟢 Esencial",
        due_date="2026-12-17",
        initial_status="To Do",
        user_story=(
            "Como evaluador externo, quiero un `README.md` claro y reproducible junto con el "
            "tablero Kanban al día antes del 17 de diciembre de 2026, para replicar todo el "
            "proyecto sin fricción."
        ),
        body=(
            "### Objetivo\n"
            "Completar `README.md` con descripción del problema, arquitectura, "
            "instrucciones de ejecución, regla de selección del modelo e informe de "
            "resultados; verificar que el tablero Kanban refleja el estado real.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] README claro y reproducible por terceros\n"
            "- [ ] Todas las tareas esenciales en Done"
        ),
    ),
    BacklogIssue(
        title="[Hito 5][🟢 Esencial] Presentación técnica y ensayo de demo en vivo",
        milestone=MILESTONES[4][0],
        labels=("hito-5", "nivel-esencial", "docs"),
        hito="Hito 5",
        nivel="🟢 Esencial",
        due_date="2026-12-17",
        initial_status="To Do",
        user_story=(
            "Como ponente del proyecto, quiero ensayar la presentación técnica y la demo de "
            "extremo a extremo antes del 17 de diciembre de 2026, para defender las decisiones "
            "de modelado y MLOps con seguridad."
        ),
        body=(
            "### Objetivo\n"
            "Preparar la presentación técnica y ensayar la demo en vivo "
            "(flujo MLflow -> API/Streamlit -> predicción de paciente), asegurando dominio "
            "completo de las decisiones de modelado.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Demo ensayada sin fallos de última hora"
        ),
    ),
)


def format_issue_body(spec: BacklogIssue) -> str:
    """Construye el cuerpo estándar con Historia de Usuario, fecha límite y criterios."""
    return (
        f"### Historia de Usuario\n{spec.user_story}\n\n"
        f"### Fecha límite del Hito\n"
        f"- **Hito:** {spec.milestone}\n"
        f"- **Vencimiento del hito:** `{spec.due_date}` · "
        f"**Meta final del proyecto:** `{PROJECT_DEADLINE}`\n\n"
        f"{spec.body}"
    )


def run_gh(
    args: list[str],
    *,
    stdin_text: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Ejecuta un comando `gh` de forma segura con codificación UTF-8."""
    return subprocess.run(
        ["gh", *args],
        input=stdin_text,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=check,
    )


def run_gh_json(args: list[str], *, stdin_text: str | None = None) -> dict | list:
    """Ejecuta un comando `gh` y deserializa su salida JSON."""
    res = run_gh(args, stdin_text=stdin_text)
    data: dict | list = json.loads(res.stdout)
    return data


def _como_dict(valor: dict | list) -> dict:
    """Valida que la respuesta JSON de `gh` sea un objeto (no se elimina con `python -O`)."""
    if not isinstance(valor, dict):
        raise TypeError(f"Se esperaba un objeto JSON de `gh` y llegó {type(valor).__name__}")
    return valor


def _como_lista(valor: dict | list) -> list:
    """Valida que la respuesta JSON de `gh` sea una lista (no se elimina con `python -O`)."""
    if not isinstance(valor, list):
        raise TypeError(f"Se esperaba una lista JSON de `gh` y llegó {type(valor).__name__}")
    return valor


def graphql(query: str, variables: dict | None = None) -> dict:
    """Ejecuta una consulta o mutación GraphQL mediante stdin."""
    payload = {"query": query, "variables": variables or {}}
    res = _como_dict(
        run_gh_json(["api", "graphql", "--input", "-"], stdin_text=json.dumps(payload))
    )
    if "errors" in res:
        raise RuntimeError(f"Error GraphQL: {res['errors']}")
    return _como_dict(res["data"])


def find_or_create_project() -> tuple[str, int, str, str]:
    """Busca o crea el Project V2 propio por título exacto (sin tocar proyectos ajenos)."""
    me = run_gh(["api", "user", "--jq", ".login"]).stdout.strip()
    candidates = [ORG_OWNER, me]

    for owner in candidates:
        listed = run_gh_json(
            ["project", "list", "--owner", owner, "--limit", "100", "--format", "json"]
        )
        listed = _como_dict(listed)
        for proj in listed.get("projects", []):
            if proj.get("title") == PROJECT_TITLE:
                return owner, int(proj["number"]), proj["id"], proj["url"]

    for owner in candidates:
        res = run_gh(
            [
                "project",
                "create",
                "--owner",
                owner,
                "--title",
                PROJECT_TITLE,
                "--format",
                "json",
            ],
            check=False,
        )
        if res.returncode == 0:
            created = json.loads(res.stdout)
            return owner, int(created["number"]), created["id"], created["url"]
        print(f"[WARN] No se pudo crear proyecto en '{owner}': {res.stderr.strip()}")

    raise RuntimeError("No fue posible crear el GitHub Project V2 en la organización ni en @me.")


def link_project_to_repo(project_number: int, owner: str) -> None:
    """Vincula el Project V2 con el repositorio del proyecto."""
    for repo_arg in (REPO, REPO_NAME):
        res = run_gh(
            ["project", "link", str(project_number), "--owner", owner, "--repo", repo_arg],
            check=False,
        )
        combined = f"{res.stdout}\n{res.stderr}".lower()
        if res.returncode == 0 or "already linked" in combined:
            print(f"[OK] Proyecto #{project_number} vinculado a {REPO}")
            return
    print(f"[WARN] No se pudo confirmar el vínculo del proyecto #{project_number}: {res.stderr}")


def ensure_fields(project_number: int, owner: str) -> dict[str, dict]:
    """Configura Status (4 columnas) y crea los campos Hito, Nivel y Fecha límite."""
    fields_data = run_gh_json(
        ["project", "field-list", str(project_number), "--owner", owner, "--format", "json"]
    )
    fields_data = _como_dict(fields_data)
    fields = {f["name"]: f for f in fields_data.get("fields", [])}

    status_field = fields["Status"]
    existing_names = [opt["name"] for opt in status_field.get("options", [])]
    desired_names = [opt["name"] for opt in STATUS_OPTIONS]
    if existing_names != desired_names:
        mutation = """
        mutation($fieldId: ID!, $options: [ProjectV2SingleSelectFieldOptionInput!]!) {
          updateProjectV2Field(
            input: {
              fieldId: $fieldId
              name: "Status"
              singleSelectOptions: $options
            }
          ) {
            projectV2Field {
              ... on ProjectV2SingleSelectField {
                id
                options { id name }
              }
            }
          }
        }
        """
        graphql(mutation, {"fieldId": status_field["id"], "options": STATUS_OPTIONS})
        print("[OK] Campo Status actualizado: To Do | In Progress | In Review | Done")

    custom_fields = {
        "Hito": "Hito 1,Hito 2,Hito 3,Hito 4,Hito 5",
        "Nivel": "🟢 Esencial,🟡 Medio,🟠 Avanzado",
    }
    for field_name, options_csv in custom_fields.items():
        if field_name not in fields:
            run_gh(
                [
                    "project",
                    "field-create",
                    str(project_number),
                    "--owner",
                    owner,
                    "--name",
                    field_name,
                    "--data-type",
                    "SINGLE_SELECT",
                    "--single-select-options",
                    options_csv,
                ]
            )
            print(f"[OK] Campo creado: {field_name}")

    if "Fecha límite" not in fields:
        run_gh(
            [
                "project",
                "field-create",
                str(project_number),
                "--owner",
                owner,
                "--name",
                "Fecha límite",
                "--data-type",
                "DATE",
            ]
        )
        print("[OK] Campo creado: Fecha límite (DATE)")

    refreshed = run_gh_json(
        ["project", "field-list", str(project_number), "--owner", owner, "--format", "json"]
    )
    refreshed = _como_dict(refreshed)
    return {f["name"]: f for f in refreshed.get("fields", [])}


def ensure_labels_and_milestones() -> None:
    """Crea o actualiza las etiquetas y los 5 milestones con sus fechas límite."""
    for name, color, description in LABELS:
        run_gh(
            [
                "label",
                "create",
                name,
                "--repo",
                REPO,
                "--color",
                color,
                "--description",
                description,
                "--force",
            ]
        )
    print(f"[OK] {len(LABELS)} etiquetas sincronizadas.")

    existing_ms = run_gh_json(["api", f"repos/{REPO}/milestones?state=all"])
    existing_ms = _como_lista(existing_ms)
    ms_by_title = {ms["title"]: ms for ms in existing_ms}
    for title, description, due_on in MILESTONES:
        if title not in ms_by_title:
            run_gh(
                [
                    "api",
                    f"repos/{REPO}/milestones",
                    "--method",
                    "POST",
                    "-f",
                    f"title={title}",
                    "-f",
                    f"description={description}",
                    "-f",
                    f"due_on={due_on}",
                ]
            )
            print(f"[OK] Milestone creado ({due_on[:10]}): {title}")
        else:
            existing = ms_by_title[title]
            due_actual = (existing.get("due_on") or "")[:10]
            if due_actual != due_on[:10] or existing.get("description") != description:
                run_gh(
                    [
                        "api",
                        f"repos/{REPO}/milestones/{existing['number']}",
                        "--method",
                        "PATCH",
                        "-f",
                        f"description={description}",
                        "-f",
                        f"due_on={due_on}",
                    ]
                )
                print(f"[OK] Milestone #{existing['number']} actualizado ({due_on[:10]}): {title}")


def option_id(field: dict, target_name: str) -> str:
    """Obtiene el ID de opción en un campo SINGLE_SELECT."""
    for opt in field.get("options", []):
        if opt["name"].lower() == target_name.lower():
            return str(opt["id"])
    raise KeyError(f"Opción '{target_name}' no encontrada en campo '{field['name']}'")


def set_single_select(
    item_id: str,
    project_id: str,
    field: dict,
    value_name: str,
) -> None:
    """Asigna un valor SINGLE_SELECT a un ítem del Project V2."""
    run_gh(
        [
            "project",
            "item-edit",
            "--id",
            item_id,
            "--project-id",
            project_id,
            "--field-id",
            field["id"],
            "--single-select-option-id",
            option_id(field, value_name),
        ]
    )


def set_date_field(item_id: str, project_id: str, field: dict, date_str: str) -> None:
    """Asigna un valor DATE (YYYY-MM-DD) a un ítem del Project V2."""
    run_gh(
        [
            "project",
            "item-edit",
            "--id",
            item_id,
            "--project-id",
            project_id,
            "--field-id",
            field["id"],
            "--date",
            date_str,
        ]
    )


def ensure_backlog_items(
    project_number: int,
    owner: str,
    project_id: str,
    fields: dict[str, dict],
    *,
    sync_stories: bool = False,
) -> dict[str, int]:
    """Crea las 20 issues del backlog, las añade al Project y configura sus campos."""
    existing_issues = run_gh_json(
        [
            "issue",
            "list",
            "--repo",
            REPO,
            "--state",
            "all",
            "--limit",
            "500",
            "--json",
            "number,title,url,body",
        ]
    )
    existing_issues = _como_lista(existing_issues)
    by_title = {item["title"]: item for item in existing_issues}

    existing_items_data = run_gh_json(
        [
            "project",
            "item-list",
            str(project_number),
            "--owner",
            owner,
            "--limit",
            "500",
            "--format",
            "json",
        ]
    )
    existing_items_data = _como_dict(existing_items_data)
    items_by_url: dict[str, dict] = {}
    for item in existing_items_data.get("items", []):
        url = item.get("content", {}).get("url")
        if url:
            items_by_url[url] = item

    issue_numbers: dict[str, int] = {}
    for spec in ISSUES:
        formatted_body = format_issue_body(spec)
        if spec.title in by_title:
            issue_url = by_title[spec.title]["url"]
            issue_num = int(by_title[spec.title]["number"])
            if sync_stories and by_title[spec.title].get("body", "").strip() != formatted_body:
                run_gh(
                    [
                        "issue",
                        "edit",
                        str(issue_num),
                        "--repo",
                        REPO,
                        "--body",
                        formatted_body,
                    ]
                )
                print(f"[OK] Issue #{issue_num} actualizada con Historia de Usuario y fecha.")
        else:
            issue_url = run_gh(
                [
                    "issue",
                    "create",
                    "--repo",
                    REPO,
                    "--title",
                    spec.title,
                    "--milestone",
                    spec.milestone,
                    "--label",
                    ",".join(spec.labels),
                    "--body",
                    formatted_body,
                ]
            ).stdout.strip()
            issue_num = int(issue_url.rstrip("/").split("/")[-1])
            print(f"[OK] Issue #{issue_num} creada: {spec.title}")

        issue_numbers[spec.title] = issue_num

        if issue_url in items_by_url:
            item_entry = items_by_url[issue_url]
            item_id = item_entry["id"]
        else:
            added = run_gh_json(
                [
                    "project",
                    "item-add",
                    str(project_number),
                    "--owner",
                    owner,
                    "--url",
                    issue_url,
                    "--format",
                    "json",
                ]
            )
            added = _como_dict(added)
            item_id = added["id"]
            item_entry = {}

        if not item_entry.get("status"):
            set_single_select(item_id, project_id, fields["Status"], spec.initial_status)
        if not item_entry.get("hito"):
            set_single_select(item_id, project_id, fields["Hito"], spec.hito)
        if not item_entry.get("nivel"):
            set_single_select(item_id, project_id, fields["Nivel"], spec.nivel)
        if sync_stories or not item_entry.get("fecha límite"):
            set_date_field(item_id, project_id, fields["Fecha límite"], spec.due_date)

    return issue_numbers


def move_issue_status(issue_number: int, target_status: str) -> None:
    """Mueve una issue concreta del repositorio a la columna Status indicada."""
    owner, project_number, project_id, _ = find_or_create_project()
    fields = ensure_fields(project_number, owner)
    issue_url = f"https://github.com/{REPO}/issues/{issue_number}"
    added = run_gh_json(
        [
            "project",
            "item-add",
            str(project_number),
            "--owner",
            owner,
            "--url",
            issue_url,
            "--format",
            "json",
        ]
    )
    added = _como_dict(added)
    set_single_select(added["id"], project_id, fields["Status"], target_status)
    print(f"[OK] Issue #{issue_number} movida a '{target_status}'.")


def fetch_project_views(project_number: int, owner: str) -> list[dict]:
    """Obtiene las vistas actuales de un GitHub Project V2."""
    scope_field = "organization" if owner == ORG_OWNER else "user"
    query = f"""
    query($owner: String!, $number: Int!) {{
      {scope_field}(login: $owner) {{
        projectV2(number: $number) {{
          views(first: 20) {{
            nodes {{
              id
              name
              layout
              number
              filter
            }}
          }}
        }}
      }}
    }}
    """
    data = graphql(query, {"owner": owner, "number": project_number})
    return _como_lista(data[scope_field]["projectV2"]["views"]["nodes"])


def ensure_views(
    project_number: int,
    owner: str,
    project_id: str,
    fields: dict[str, dict],
) -> list[dict]:
    """Crea o actualiza las 4 vistas (Backlog y Dailys en Lista y Tablero)."""
    current_views = fetch_project_views(project_number, owner)
    by_name = {view["name"]: view for view in current_views}

    create_mutation = """
    mutation(
      $projectId: ID!
      $name: String!
      $layout: ProjectV2ViewLayout!
      $configuration: ProjectV2ViewConfigurationInput
    ) {
      createProjectV2View(
        input: {
          projectId: $projectId
          name: $name
          layout: $layout
          configuration: $configuration
        }
      ) {
        projectV2View {
          id
          name
          layout
          number
          filter
        }
      }
    }
    """
    update_mutation = """
    mutation(
      $viewId: ID!
      $name: String!
      $layout: ProjectV2ViewLayout!
      $filter: String
      $configuration: ProjectV2ViewConfigurationInput
    ) {
      updateProjectV2View(
        input: {
          viewId: $viewId
          name: $name
          layout: $layout
          filter: $filter
          configuration: $configuration
        }
      ) {
        projectV2View {
          id
          name
          layout
          number
          filter
        }
      }
    }
    """

    for index, spec in enumerate(PROJECT_VIEWS):
        visible_ids = [fields[name]["id"] for name in spec.visible_fields if name in fields]
        config = {"visibleFieldIds": visible_ids}
        existing = by_name.get(spec.name)
        if existing is None and index == 0 and "View 1" in by_name:
            existing = by_name["View 1"]

        if existing is None:
            created = graphql(
                create_mutation,
                {
                    "projectId": project_id,
                    "name": spec.name,
                    "layout": spec.layout,
                    "configuration": config,
                },
            )
            view_id = created["createProjectV2View"]["projectV2View"]["id"]
            print(f"[OK] Vista creada: {spec.name} ({spec.layout})")
        else:
            view_id = existing["id"]

        graphql(
            update_mutation,
            {
                "viewId": view_id,
                "name": spec.name,
                "layout": spec.layout,
                "filter": spec.filter_expr,
                "configuration": config,
            },
        )
        print(f"[OK] Vista sincronizada: {spec.name} ({spec.layout}, filter='{spec.filter_expr}')")

    return fetch_project_views(project_number, owner)


def ensure_daily_standup_items(
    project_number: int,
    owner: str,
    project_id: str,
    fields: dict[str, dict],
) -> None:
    """Crea o actualiza las 10 tarjetas de Daily Stand-up (2026-12-08 a 2026-12-17)."""
    existing_dailys = run_gh_json(
        [
            "issue",
            "list",
            "--repo",
            REPO,
            "--label",
            "daily-standup",
            "--state",
            "all",
            "--limit",
            "200",
            "--json",
            "number,title,url,body,state,labels",
        ]
    )
    existing_dailys = _como_lista(existing_dailys)

    existing_items_data = run_gh_json(
        [
            "project",
            "item-list",
            str(project_number),
            "--owner",
            owner,
            "--limit",
            "500",
            "--format",
            "json",
        ]
    )
    existing_items_data = _como_dict(existing_items_data)
    items_by_url: dict[str, dict] = {}
    for item in existing_items_data.get("items", []):
        url = item.get("content", {}).get("url")
        if url:
            items_by_url[url] = item

    total_days = len(DAILY_PLAN)
    planned_dates = {entry.date for entry in DAILY_PLAN}

    for entry in DAILY_PLAN:
        formatted_body = format_daily_body(entry)
        matched = next(
            (
                item
                for item in existing_dailys
                if item["title"] == entry.title or f"[{entry.date}]" in item["title"]
            ),
            None,
        )

        if matched is None:
            issue_url = run_gh(
                [
                    "issue",
                    "create",
                    "--repo",
                    REPO,
                    "--title",
                    entry.title,
                    "--milestone",
                    entry.milestone,
                    "--label",
                    ",".join(entry.labels),
                    "--body",
                    formatted_body,
                ]
            ).stdout.strip()
            issue_num = int(issue_url.rstrip("/").split("/")[-1])
            if entry.closed:
                run_gh(["issue", "close", str(issue_num), "--repo", REPO])
            print(f"[OK] Daily #{issue_num} creada ({entry.date}): {entry.title}")
        else:
            issue_url = matched["url"]
            issue_num = int(matched["number"])
            current_labels = {lbl["name"] for lbl in matched.get("labels", [])}
            desired_labels = set(entry.labels)
            obsolete_labels = sorted(
                lbl
                for lbl in current_labels - desired_labels
                if lbl.startswith(("hito-", "nivel-"))
            )
            missing_labels = sorted(desired_labels - current_labels)
            needs_edit = (
                matched["title"] != entry.title
                or matched.get("body", "").strip() != formatted_body
                or bool(obsolete_labels)
                or bool(missing_labels)
            )
            if needs_edit:
                edit_cmd = [
                    "issue",
                    "edit",
                    str(issue_num),
                    "--repo",
                    REPO,
                    "--title",
                    entry.title,
                    "--milestone",
                    entry.milestone,
                    "--body",
                    formatted_body,
                ]
                if missing_labels:
                    edit_cmd.extend(["--add-label", ",".join(missing_labels)])
                if obsolete_labels:
                    edit_cmd.extend(["--remove-label", ",".join(obsolete_labels)])
                run_gh(edit_cmd)
                print(f"[OK] Daily #{issue_num} actualizada ({entry.date}).")
            if entry.closed and matched.get("state") != "CLOSED":
                run_gh(["issue", "close", str(issue_num), "--repo", REPO])

        if issue_url in items_by_url:
            item_entry = items_by_url[issue_url]
            item_id = item_entry["id"]
        else:
            added = run_gh_json(
                [
                    "project",
                    "item-add",
                    str(project_number),
                    "--owner",
                    owner,
                    "--url",
                    issue_url,
                    "--format",
                    "json",
                ]
            )
            added = _como_dict(added)
            item_id = added["id"]
            item_entry = {}

        if entry.closed and item_entry.get("status") != "Done":
            set_single_select(item_id, project_id, fields["Status"], "Done")
        elif not item_entry.get("status"):
            set_single_select(item_id, project_id, fields["Status"], entry.initial_status)

        if item_entry.get("hito") != entry.hito:
            set_single_select(item_id, project_id, fields["Hito"], entry.hito)
        if item_entry.get("nivel") != entry.nivel:
            set_single_select(item_id, project_id, fields["Nivel"], entry.nivel)
        if item_entry.get("fecha límite") != entry.date:
            set_date_field(item_id, project_id, fields["Fecha límite"], entry.date)
        print(
            f"[OK] Daily {entry.day_num}/{total_days} ({entry.date}) sincronizada en "
            f"Project #{project_number}."
        )

    for item in existing_dailys:
        date_match = re.search(r"\[(20\d{2}-\d{2}-\d{2})\]", item["title"])
        if not date_match:
            continue
        item_date = date_match.group(1)
        if item_date > PROJECT_DEADLINE and item_date not in planned_dates:
            issue_num = int(item["number"])
            if item.get("state") != "CLOSED":
                run_gh(
                    [
                        "issue",
                        "comment",
                        str(issue_num),
                        "--repo",
                        REPO,
                        "--body",
                        (
                            f"Tarjeta fuera de ventana tras adelantar la entrega final a "
                            f"`{PROJECT_DEADLINE}` (ADR-006)."
                        ),
                    ]
                )
                run_gh(
                    [
                        "issue",
                        "close",
                        str(issue_num),
                        "--repo",
                        REPO,
                        "--reason",
                        "not planned",
                    ]
                )
                print(f"[OK] Daily obsoleta #{issue_num} ({item_date}) cerrada.")
            board_item = items_by_url.get(item["url"])
            if board_item:
                run_gh(
                    [
                        "project",
                        "item-delete",
                        str(project_number),
                        "--owner",
                        owner,
                        "--id",
                        board_item["id"],
                    ]
                )
                print(
                    f"[OK] Daily obsoleta #{issue_num} ({item_date}) retirada de "
                    f"Project #{project_number}."
                )


def sync_views_only() -> int:
    """Sincroniza únicamente las 4 vistas y las issues de Daily Stand-up."""
    owner, project_number, project_id, project_url = find_or_create_project()
    fields = ensure_fields(project_number, owner)
    views = ensure_views(project_number, owner, project_id, fields)
    ensure_daily_standup_items(project_number, owner, project_id, fields)
    print(
        json.dumps(
            {
                "project_url": project_url,
                "views": [
                    {
                        "number": v["number"],
                        "name": v["name"],
                        "layout": v["layout"],
                        "filter": v["filter"],
                    }
                    for v in views
                ],
            },
            ensure_ascii=False,
        )
    )
    return 0


def bootstrap(*, sync_stories: bool = False) -> int:
    """Ejecuta el bootstrap completo del Project V2 y el backlog."""
    owner, project_number, project_id, project_url = find_or_create_project()
    print(f"[OK] Project V2 activo: #{project_number} ({owner}) -> {project_url}")

    run_gh(
        [
            "project",
            "edit",
            str(project_number),
            "--owner",
            owner,
            "--description",
            PROJECT_DESCRIPTION,
            "--readme",
            PROJECT_README,
        ]
    )
    link_project_to_repo(project_number, owner)
    fields = ensure_fields(project_number, owner)
    run_gh(["variable", "set", "PROJECT_URL", "--repo", REPO, "--body", project_url])
    print(f"[OK] Variable de repositorio PROJECT_URL configurada: {project_url}")

    ensure_labels_and_milestones()
    issue_numbers = ensure_backlog_items(
        project_number,
        owner,
        project_id,
        fields,
        sync_stories=sync_stories,
    )
    ensure_daily_standup_items(project_number, owner, project_id, fields)
    ensure_views(project_number, owner, project_id, fields)

    first_title = ISSUES[0].title
    first_num = issue_numbers[first_title]
    print(
        json.dumps(
            {
                "owner": owner,
                "project_number": project_number,
                "project_url": project_url,
                "first_issue_number": first_num,
                "total_issues": len(issue_numbers),
                "deadline": PROJECT_DEADLINE,
            },
            ensure_ascii=False,
        )
    )
    return 0


def main() -> int:
    """Punto de entrada CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--move-issue",
        nargs=2,
        metavar=("ISSUE_NUMBER", "STATUS"),
        help="Mueve una issue existente a la columna Status indicada y termina.",
    )
    parser.add_argument(
        "--sync-stories",
        action="store_true",
        help="Sincroniza Historias de Usuario y Fecha límite en issues y Project V2 existentes.",
    )
    parser.add_argument(
        "--sync-views",
        action="store_true",
        help="Crea/actualiza las 4 vistas del Project V2 y añade issues de Daily Stand-up.",
    )
    args = parser.parse_args()
    if args.move_issue:
        move_issue_status(int(args.move_issue[0]), args.move_issue[1])
        return 0
    if args.sync_views:
        return sync_views_only()
    return bootstrap(sync_stories=args.sync_stories)


if __name__ == "__main__":
    sys.exit(main())
