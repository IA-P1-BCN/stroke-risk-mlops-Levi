"""Bootstrap idempotente del GitHub Project V2, etiquetas, milestones y backlog."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass

REPO = "IA-P1-BCN/stroke-risk-mlops-Levi"
REPO_NAME = "stroke-risk-mlops-Levi"
ORG_OWNER = "IA-P1-BCN"
PROJECT_TITLE = "Stroke Risk MLOps — Levi"
PROJECT_DESCRIPTION = (
    "Tablero Kanban MLOps — Clasificación de Riesgo de Ictus (5 Hitos · Niveles 🟢/🟡/🟠)"
)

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
)

MILESTONES: tuple[tuple[str, str], ...] = (
    (
        "Hito 1: Repositorio, Kanban, EDA y Baseline",
        "Configuración del repositorio, tablero Kanban, EDA corto y baseline con scikit-learn.",
    ),
    (
        "Hito 2: Red Neuronal Keras y Comparativa",
        "Primera red neuronal densa con Keras, tratamiento del desbalance, "
        "control de overfitting y comparativa con el baseline.",
    ),
    (
        "Hito 3: Experimentos en MLflow",
        "Registro de al menos 5 experimentos en MLflow con parámetros, "
        "métricas consistentes y empaquetado del modelo.",
    ),
    (
        "Hito 4: API FastAPI o App Streamlit",
        "Exposición del modelo en API FastAPI o app Streamlit, "
        "tests unitarios y despliegue avanzado.",
    ),
    (
        "Hito 5: README, Informe y Demo",
        "Informe de rendimiento completo, README final, tablero actualizado y ensayo de demo.",
    ),
)

STATUS_OPTIONS: list[dict[str, str]] = [
    {"name": "To Do", "color": "GRAY", "description": "Tareas pendientes en el backlog"},
    {"name": "In Progress", "color": "YELLOW", "description": "Tareas actualmente en desarrollo"},
    {"name": "In Review", "color": "BLUE", "description": "Pull Requests abiertas en revisión"},
    {"name": "Done", "color": "GREEN", "description": "Tareas completadas y mergeadas en main"},
]


@dataclass(frozen=True)
class BacklogIssue:
    """Representa una issue inicial del backlog alineada al briefing."""

    title: str
    milestone: str
    labels: tuple[str, ...]
    hito: str
    nivel: str
    initial_status: str
    body: str


ISSUES: tuple[BacklogIssue, ...] = (
    BacklogIssue(
        title="[Hito 1][🟢 Esencial] Estructura del repositorio, ramas y tablero Kanban",
        milestone=MILESTONES[0][0],
        labels=("hito-1", "nivel-esencial", "infra", "docs", "tarea-tecnica"),
        hito="Hito 1",
        nivel="🟢 Esencial",
        initial_status="In Progress",
        body=(
            "### Objetivo\n"
            "Preparar la estructura base del proyecto (`data/`, `notebooks/`, `src/`, `api/`, "
            "`modelos/`, `tests/`), `requirements.txt`, `.env.example`, `.gitignore` y flujo "
            "de ramas con tablero Kanban actualizado.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Estructura de carpetas creada según `docs/briefing_ictus_alumnos.md`\n"
            "- [ ] Datos sensibles y CSV pesados excluidos en `.gitignore`\n"
            "- [ ] Tablero Kanban operativo con columnas To Do, In Progress, In Review, Done"
        ),
    ),
    BacklogIssue(
        title="[Hito 1][🟢 Esencial] EDA corto: distribución del target, nulos y variables clave",
        milestone=MILESTONES[0][0],
        labels=("hito-1", "nivel-esencial", "ml-experiment", "docs"),
        hito="Hito 1",
        nivel="🟢 Esencial",
        initial_status="To Do",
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
        initial_status="To Do",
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
        initial_status="To Do",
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
        initial_status="To Do",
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
        initial_status="To Do",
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
        initial_status="To Do",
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
        title=(
            "[Hito 2][🟢 Esencial] Control de overfitting y verificación de brecha "
            "train-test <= 5 pts"
        ),
        milestone=MILESTONES[1][0],
        labels=("hito-2", "nivel-esencial", "ml-experiment"),
        hito="Hito 2",
        nivel="🟢 Esencial",
        initial_status="To Do",
        body=(
            "### Objetivo\n"
            "Controlar el overfitting usando curvas de pérdida en validación, "
            "`EarlyStopping`, `Dropout` y/o regularización L2. Comprobar la brecha entre "
            "train y validación/test: si supera 5 puntos, documentar la explicación técnica "
            "sin ajustar mirando test.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Curvas train/val sin sobreajuste severo\n"
            "- [ ] Brecha train-test medida y explicada si supera 5 puntos"
        ),
    ),
    BacklogIssue(
        title="[Hito 2][🟡 Medio] Ajuste de hiperparámetros con Optuna / KerasTuner",
        milestone=MILESTONES[1][0],
        labels=("hito-2", "nivel-medio", "ml-experiment"),
        hito="Hito 2",
        nivel="🟡 Medio",
        initial_status="To Do",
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
        initial_status="To Do",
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
        title=(
            "[Hito 3][🟢 Esencial] Regla de selección del modelo final y evaluación única en test"
        ),
        milestone=MILESTONES[2][0],
        labels=("hito-3", "nivel-esencial", "ml-experiment", "docs"),
        hito="Hito 3",
        nivel="🟢 Esencial",
        initial_status="To Do",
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
        initial_status="To Do",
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
        initial_status="To Do",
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
        initial_status="To Do",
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
        initial_status="To Do",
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
        initial_status="To Do",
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
        initial_status="To Do",
        body=(
            "### Objetivo\n"
            "Desplegar la API dockerizada en un servidor público (por ejemplo, Render) y "
            "documentar la URL y variables de entorno necesarias.\n\n"
            "### Criterios de aceptación\n"
            "- [ ] Endpoint público accesible y verificado"
        ),
    ),
    BacklogIssue(
        title=(
            "[Hito 5][🟢 Esencial] Informe de rendimiento completo en test y análisis de variables"
        ),
        milestone=MILESTONES[4][0],
        labels=("hito-5", "nivel-esencial", "docs"),
        hito="Hito 5",
        nivel="🟢 Esencial",
        initial_status="To Do",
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
        initial_status="To Do",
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
        initial_status="To Do",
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
    return json.loads(res.stdout)


def graphql(query: str, variables: dict | None = None) -> dict:
    """Ejecuta una consulta o mutación GraphQL mediante stdin."""
    payload = {"query": query, "variables": variables or {}}
    res = run_gh_json(["api", "graphql", "--input", "-"], stdin_text=json.dumps(payload))
    assert isinstance(res, dict)
    if "errors" in res:
        raise RuntimeError(f"Error GraphQL: {res['errors']}")
    return res["data"]


def find_or_create_project() -> tuple[str, int, str, str]:
    """Busca o crea el Project V2 propio por título exacto (sin tocar proyectos ajenos)."""
    me = run_gh(["api", "user", "--jq", ".login"]).stdout.strip()
    candidates = [ORG_OWNER, me]

    for owner in candidates:
        listed = run_gh_json(
            ["project", "list", "--owner", owner, "--limit", "100", "--format", "json"]
        )
        assert isinstance(listed, dict)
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
    """Configura el campo Status (4 columnas) y crea los campos Hito y Nivel."""
    fields_data = run_gh_json(
        ["project", "field-list", str(project_number), "--owner", owner, "--format", "json"]
    )
    assert isinstance(fields_data, dict)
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

    refreshed = run_gh_json(
        ["project", "field-list", str(project_number), "--owner", owner, "--format", "json"]
    )
    assert isinstance(refreshed, dict)
    return {f["name"]: f for f in refreshed.get("fields", [])}


def ensure_labels_and_milestones() -> None:
    """Crea de forma idempotente las 13 etiquetas y los 5 milestones."""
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
    assert isinstance(existing_ms, list)
    existing_titles = {ms["title"] for ms in existing_ms}
    for title, description in MILESTONES:
        if title not in existing_titles:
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
                ]
            )
            print(f"[OK] Milestone creado: {title}")


def option_id(field: dict, target_name: str) -> str:
    """Obtiene el ID de opción en un campo SINGLE_SELECT."""
    for opt in field.get("options", []):
        if opt["name"].lower() == target_name.lower():
            return opt["id"]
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


def ensure_backlog_items(
    project_number: int,
    owner: str,
    project_id: str,
    fields: dict[str, dict],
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
            "number,title,url",
        ]
    )
    assert isinstance(existing_issues, list)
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
    assert isinstance(existing_items_data, dict)
    items_by_url: dict[str, dict] = {}
    for item in existing_items_data.get("items", []):
        url = item.get("content", {}).get("url")
        if url:
            items_by_url[url] = item

    issue_numbers: dict[str, int] = {}
    for spec in ISSUES:
        if spec.title in by_title:
            issue_url = by_title[spec.title]["url"]
            issue_num = int(by_title[spec.title]["number"])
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
                    spec.body,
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
            assert isinstance(added, dict)
            item_id = added["id"]
            item_entry = {}

        if not item_entry.get("status"):
            set_single_select(item_id, project_id, fields["Status"], spec.initial_status)
        if not item_entry.get("hito"):
            set_single_select(item_id, project_id, fields["Hito"], spec.hito)
        if not item_entry.get("nivel"):
            set_single_select(item_id, project_id, fields["Nivel"], spec.nivel)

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
    assert isinstance(added, dict)
    set_single_select(added["id"], project_id, fields["Status"], target_status)
    print(f"[OK] Issue #{issue_number} movida a '{target_status}'.")


def bootstrap() -> int:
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
        ]
    )
    link_project_to_repo(project_number, owner)
    fields = ensure_fields(project_number, owner)
    run_gh(["variable", "set", "PROJECT_URL", "--repo", REPO, "--body", project_url])
    print(f"[OK] Variable de repositorio PROJECT_URL configurada: {project_url}")

    ensure_labels_and_milestones()
    issue_numbers = ensure_backlog_items(project_number, owner, project_id, fields)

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
    args = parser.parse_args()
    if args.move_issue:
        move_issue_status(int(args.move_issue[0]), args.move_issue[1])
        return 0
    return bootstrap()


if __name__ == "__main__":
    sys.exit(main())
