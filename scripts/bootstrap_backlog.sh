#!/usr/bin/env bash
# ==============================================================================
# bootstrap_backlog.sh
# Inicializa etiquetas, los 5 Milestones y el backlog completo del proyecto
# "Riesgo de Ictus con Redes Neuronales y MLOps" usando GitHub CLI (`gh`).
#
# Uso:
#   ./scripts/bootstrap_backlog.sh
#   GITHUB_OWNER="IA-P1-BCN" PROJECT_NUMBER="1" ./scripts/bootstrap_backlog.sh
#
# Requisitos:
#   - gh CLI autenticado (`gh auth status`)
#   - Permisos de escritura en el repositorio (y en el Project V2 si se vincula)
# ==============================================================================

set -euo pipefail

REPO="${GITHUB_REPOSITORY:-$(gh repo view --json nameWithOwner -q '.nameWithOwner')}"
GITHUB_OWNER="${GITHUB_OWNER:-}"
PROJECT_NUMBER="${PROJECT_NUMBER:-}"

echo "==> Repositorio destino: ${REPO}"

# ------------------------------------------------------------------------------
# 1. Crear etiquetas (Hitos, Niveles y Tipos)
# ------------------------------------------------------------------------------
echo "==> Creando etiquetas..."

create_label() {
  local name="$1"
  local color="$2"
  local description="$3"
  gh label create "$name" \
    --repo "$REPO" \
    --color "$color" \
    --description "$description" \
    --force >/dev/null
  echo "  [OK] Label: $name"
}

# Hitos
create_label "hito-1" "1D76DB" "Hito 1: Repositorio, Kanban, EDA y Baseline"
create_label "hito-2" "0E8A16" "Hito 2: Red Neuronal Keras y Comparativa"
create_label "hito-3" "5319E7" "Hito 3: Experimentos en MLflow"
create_label "hito-4" "FBCA04" "Hito 4: API FastAPI o App Streamlit"
create_label "hito-5" "D93F0B" "Hito 5: README, Informe y Demo"

# Niveles de entrega
create_label "nivel-esencial" "2EA44F" "🟢 Nivel Esencial (obligatorio)"
create_label "nivel-medio"    "DBAB09" "🟡 Nivel Medio"
create_label "nivel-avanzado" "E16F24" "🟠 Nivel Avanzado"

# Tipos / Áreas
create_label "ml-experiment" "7057FF" "Modelado, preprocesado, Keras y MLflow"
create_label "infra"         "0075CA" "Infraestructura, Docker, CI/CD y BD"
create_label "api"           "008672" "API FastAPI o aplicación Streamlit"
create_label "docs"          "BFDADC" "Documentación, README, informe y demo"
create_label "tarea-tecnica" "C2E0C6" "Tarea técnica de desarrollo"

# ------------------------------------------------------------------------------
# 2. Crear los 5 Milestones del briefing
# ------------------------------------------------------------------------------
echo "==> Creando Milestones..."

# GitHub guarda due_on solo como fecha (YYYY-MM-DDT00:00:00Z): se envía ya así.
# El hito se considera cumplido hasta el final de ese día.
ensure_milestone() {
  local title="$1"
  local description="$2"
  local due_on="$3"
  local existing
  existing="$(gh api "repos/${REPO}/milestones?state=all" --jq ".[] | select(.title == \"${title}\") | .number" || true)"
  if [[ -z "$existing" ]]; then
    gh api "repos/${REPO}/milestones" \
      --method POST \
      -f title="$title" \
      -f description="$description" \
      -f due_on="$due_on" >/dev/null
    echo "  [OK] Milestone creado (${due_on:0:10}): $title"
  else
    gh api "repos/${REPO}/milestones/${existing}" \
      --method PATCH \
      -f description="$description" \
      -f due_on="$due_on" >/dev/null
    echo "  [OK] Milestone actualizado (#${existing}, ${due_on:0:10}): $title"
  fi
}

ensure_milestone "Hito 1: Repositorio, Kanban, EDA y Baseline" "Configuración del repositorio, tablero Kanban, EDA corto y baseline con scikit-learn." "2026-12-10T00:00:00Z"
ensure_milestone "Hito 2: Red Neuronal Keras y Comparativa" "Primera red neuronal densa con Keras, tratamiento del desbalance, control de overfitting y comparativa con el baseline." "2026-12-12T00:00:00Z"
ensure_milestone "Hito 3: Experimentos en MLflow" "Registro de al menos 5 experimentos en MLflow con parámetros, métricas consistentes y empaquetado del modelo." "2026-12-13T00:00:00Z"
ensure_milestone "Hito 4: API FastAPI o App Streamlit" "Exposición del modelo en API FastAPI o app Streamlit, tests unitarios y despliegue avanzado." "2026-12-15T00:00:00Z"
ensure_milestone "Hito 5: README, Informe y Demo" "Informe de rendimiento completo, README final, tablero actualizado y ensayo de demo." "2026-12-17T00:00:00Z"

# ------------------------------------------------------------------------------
# 3. Poblar Issues del backlog (5 Hitos x 3 Niveles)
# ------------------------------------------------------------------------------
echo "==> Poblando backlog de issues..."

EXISTING_TITLES="$(gh issue list --repo "$REPO" --state all --limit 500 --json title -q '.[].title')"

create_issue() {
  local title="$1"
  local milestone="$2"
  local labels="$3"
  local body="$4"

  if grep -Fxq "$title" <<< "$EXISTING_TITLES"; then
    echo "  [SKIP] Issue ya existe: $title"
    return 0
  fi

  local issue_url
  issue_url="$(gh issue create \
    --repo "$REPO" \
    --title "$title" \
    --milestone "$milestone" \
    --label "$labels" \
    --body "$body")"

  echo "  [OK] Issue creada: $title -> $issue_url"

  if [[ -n "$GITHUB_OWNER" && -n "$PROJECT_NUMBER" ]]; then
    gh project item-add "$PROJECT_NUMBER" --owner "$GITHUB_OWNER" --url "$issue_url" >/dev/null
    echo "       -> Vinculada a Project #${PROJECT_NUMBER} (${GITHUB_OWNER})"
  fi
}

# --- HITO 1 ---
create_issue \
  "[Hito 1][🟢 Esencial] Estructura del repositorio, ramas y tablero Kanban" \
  "Hito 1: Repositorio, Kanban, EDA y Baseline" \
  "hito-1,nivel-esencial,infra,docs,tarea-tecnica" \
  "### Objetivo
Preparar la estructura base del proyecto (\`data/\`, \`notebooks/\`, \`src/\`, \`api/\`, \`modelos/\`, \`tests/\`), \`requirements.txt\`, \`.env.example\`, \`.gitignore\` y flujo de ramas con tablero Kanban actualizado.

### Criterios de aceptación
- [ ] Estructura de carpetas creada según \`docs/briefing_ictus_alumnos.md\`
- [ ] Datos sensibles y CSV pesados excluidos en \`.gitignore\`
- [ ] Tablero Kanban operativo con columnas To Do, In Progress, In Review, Done"

create_issue \
  "[Hito 1][🟢 Esencial] EDA corto: distribución del target, nulos y variables clave" \
  "Hito 1: Repositorio, Kanban, EDA y Baseline" \
  "hito-1,nivel-esencial,ml-experiment,docs" \
  "### Objetivo
Realizar el análisis exploratorio en \`notebooks/01_eda_y_modelos.ipynb\` sobre el Stroke Dataset:
- Verificar el desbalance del target (~5 % positivos).
- Analizar valores nulos (ej. \`bmi\`) y tipos de variables.
- Identificar variables más relacionadas con el ictus.

### Criterios de aceptación
- [ ] Gráficos y resumen de distribución del target y nulos
- [ ] Hallazgos documentados para guiar el preprocesado"

create_issue \
  "[Hito 1][🟢 Esencial] Módulo de preprocesado reproducible (src/preprocesado.py)" \
  "Hito 1: Repositorio, Kanban, EDA y Baseline" \
  "hito-1,nivel-esencial,ml-experiment,tarea-tecnica" \
  "### Objetivo
Implementar \`src/preprocesado.py\` con una función limpia que reciba un DataFrame y devuelva \`X\` listo para entrenamiento/inferencia, evitando fuga de datos (data leakage).

### Criterios de aceptación
- [ ] Manejo reproducible de nulos, codificación categórica y escalado
- [ ] Artefacto de preprocesado serializable para reutilizar en API y MLflow"

create_issue \
  "[Hito 1][🟢 Esencial] Modelo baseline con scikit-learn y métricas iniciales" \
  "Hito 1: Repositorio, Kanban, EDA y Baseline" \
  "hito-1,nivel-esencial,ml-experiment" \
  "### Objetivo
Entrenar un baseline con scikit-learn (por ejemplo, Regresión Logística) y registrar Recall (clase positiva), Precisión, F1 y AUC-ROC en validación.

### Criterios de aceptación
- [ ] Split estratificado train / validación / test (test reservado para evaluación única)
- [ ] Métricas base registradas para comparar contra la red neuronal"

create_issue \
  "[Hito 1][🟡 Medio] Validación cruzada para el baseline de scikit-learn" \
  "Hito 1: Repositorio, Kanban, EDA y Baseline" \
  "hito-1,nivel-medio,ml-experiment" \
  "### Objetivo
Aplicar validación cruzada estratificada (StratifiedKFold) al baseline de scikit-learn para medir media y desviación estándar de Recall, F1 y AUC-ROC.

### Criterios de aceptación
- [ ] Resultados de CV documentados y comparables"

# --- HITO 2 ---
create_issue \
  "[Hito 2][🟢 Esencial] Primera red neuronal densa con Keras y tabla comparativa" \
  "Hito 2: Red Neuronal Keras y Comparativa" \
  "hito-2,nivel-esencial,ml-experiment" \
  "### Objetivo
Implementar una red neuronal densa con Keras y compararla frente al baseline de scikit-learn en una tabla con las mismas métricas (Recall, Precisión, F1, AUC-ROC).

### Criterios de aceptación
- [ ] Red densa entrenada y evaluada en validación
- [ ] Tabla comparativa Baseline vs. Red Neuronal Keras"

create_issue \
  "[Hito 2][🟢 Esencial] Tratamiento del desbalance con justificación técnica" \
  "Hito 2: Red Neuronal Keras y Comparativa" \
  "hito-2,nivel-esencial,ml-experiment" \
  "### Objetivo
Aplicar y justificar la estrategia frente al desbalance (~5 % ictus): \`class_weight\`, sobremuestreo (en train) o ajuste del umbral de decisión en validación.

### Criterios de aceptación
- [ ] Comparativa de impacto en Recall y Precisión
- [ ] Justificación documentada de la técnica elegida"

create_issue \
  "[Hito 2][🟢 Esencial] Control de overfitting y verificación de brecha train-val <= 5 pts" \
  "Hito 2: Red Neuronal Keras y Comparativa" \
  "hito-2,nivel-esencial,ml-experiment" \
  "### Objetivo
Controlar el overfitting usando curvas de pérdida en validación, \`EarlyStopping\`, \`Dropout\` y/o regularización L2. Comprobar la brecha entre train y validación: si supera 5 puntos, documentar la explicación técnica. El test no se usa en este hito: la brecha train-test se mide una sola vez en el informe final (Hito 5).

### Criterios de aceptación
- [ ] Curvas train/val sin sobreajuste severo
- [ ] Brecha train-val medida y explicada si supera 5 puntos"

create_issue \
  "[Hito 2][🟡 Medio] Ajuste de hiperparámetros con Optuna / KerasTuner" \
  "Hito 2: Red Neuronal Keras y Comparativa" \
  "hito-2,nivel-medio,ml-experiment" \
  "### Objetivo
Ejecutar una búsqueda sistemática de hiperparámetros (capas, neuronas, learning rate, dropout, umbral) usando Optuna, KerasTuner o búsqueda estructurada.

### Criterios de aceptación
- [ ] Búsqueda reproducible con criterio de optimización claro (Recall / F1 / AUC-ROC)"

# --- HITO 3 ---
create_issue \
  "[Hito 3][🟢 Esencial] Registro de al menos 5 experimentos en MLflow (src/train.py)" \
  "Hito 3: Experimentos en MLflow" \
  "hito-3,nivel-esencial,ml-experiment" \
  "### Objetivo
Implementar \`src/train.py\` para entrenar, evaluar y registrar al menos 5 experimentos en MLflow con sus parámetros, las mismas métricas (Recall, Precisión, F1, AUC-ROC) y el paquete completo del modelo (modelo, preprocesado y configuración).

### Criterios de aceptación
- [ ] >= 5 runs registrados en MLflow con parámetros y métricas homogéneas
- [ ] Artefacto empaquetado (modelo + preprocesado + configuración)"

create_issue \
  "[Hito 3][🟢 Esencial] Regla de selección del modelo final y evaluación única en test" \
  "Hito 3: Experimentos en MLflow" \
  "hito-3,nivel-esencial,ml-experiment,docs" \
  "### Objetivo
Definir explícitamente en el README la regla de selección del modelo final (sobre validación) y realizar la evaluación final única sobre el conjunto de test.

### Criterios de aceptación
- [ ] Regla de selección documentada en \`README.md\`
- [ ] Evaluación final en test ejecutada una sola vez"

create_issue \
  "[Hito 3][🟡 Medio] Trazabilidad de búsqueda de hiperparámetros en MLflow" \
  "Hito 3: Experimentos en MLflow" \
  "hito-3,nivel-medio,ml-experiment" \
  "### Objetivo
Registrar en MLflow los runs hijos o pruebas de la búsqueda de hiperparámetros (Optuna/KerasTuner) para comparar configuraciones de forma centralizada.

### Criterios de aceptación
- [ ] Runs de búsqueda visibles y comparables en la UI de MLflow"

# --- HITO 4 ---
create_issue \
  "[Hito 4][🟢 Esencial] Servicio usable en local: API FastAPI (/health, /predict) o App Streamlit" \
  "Hito 4: API FastAPI o App Streamlit" \
  "hito-4,nivel-esencial,api" \
  "### Objetivo
Exponer el modelo seleccionado en \`api/app.py\` mediante FastAPI (\`/health\` y \`/predict\`) o una app de Streamlit que reciba los datos del paciente y devuelva la predicción de riesgo de ictus.

### Criterios de aceptación
- [ ] Carga del paquete completo (modelo + preprocesado + umbral/config)
- [ ] Validación de entrada y respuesta clara funcionando en local"

create_issue \
  "[Hito 4][🟡 Medio] Tests unitarios con pytest para preprocesado y endpoint" \
  "Hito 4: API FastAPI o App Streamlit" \
  "hito-4,nivel-medio,api,infra" \
  "### Objetivo
Implementar suite de tests en \`tests/\` con \`pytest\` cubriendo las transformaciones de \`src/preprocesado.py\` y los endpoints \`/health\` y \`/predict\` de \`api/app.py\`.

### Criterios de aceptación
- [ ] \`pytest\` pasa en local y en CI"

create_issue \
  "[Hito 4][🟠 Avanzado] Versión dockerizada de la API" \
  "Hito 4: API FastAPI o App Streamlit" \
  "hito-4,nivel-avanzado,infra,api" \
  "### Objetivo
Crear \`Dockerfile\` (y opcionalmente \`docker-compose.yml\`) para empaquetar y ejecutar la API de predicción de ictus de forma portable.

### Criterios de aceptación
- [ ] Imagen construida y contenedor respondiendo en \`/health\` y \`/predict\`"

create_issue \
  "[Hito 4][🟠 Avanzado] Persistencia en base de datos de entradas y predicciones" \
  "Hito 4: API FastAPI o App Streamlit" \
  "hito-4,nivel-avanzado,api,infra" \
  "### Objetivo
Almacenar en una base de datos (SQLite/PostgreSQL) los datos de entrada anonimizados y las predicciones generadas por la API para trazabilidad clínica.

### Criterios de aceptación
- [ ] Esquema de tabla definido y registros persistidos tras cada \`/predict\`"

create_issue \
  "[Hito 4][🟠 Avanzado] Despliegue en servidor público (ej. Render)" \
  "Hito 4: API FastAPI o App Streamlit" \
  "hito-4,nivel-avanzado,infra,api" \
  "### Objetivo
Desplegar la API dockerizada en un servidor público (por ejemplo, Render) y documentar la URL y variables de entorno necesarias.

### Criterios de aceptación
- [ ] Endpoint público accesible y verificado"

# --- HITO 5 ---
create_issue \
  "[Hito 5][🟢 Esencial] Informe de rendimiento completo en test y análisis de variables" \
  "Hito 5: README, Informe y Demo" \
  "hito-5,nivel-esencial,docs" \
  "### Objetivo
Redactar el informe de rendimiento con Recall, Precisión, F1 y AUC-ROC en test, matriz de confusión, análisis de variables más influyentes y explicación de la brecha train-test.

### Criterios de aceptación
- [ ] Métricas en test, matriz de confusión y explicabilidad incluidas"

create_issue \
  "[Hito 5][🟢 Esencial] README completo y revisión final del tablero Kanban" \
  "Hito 5: README, Informe y Demo" \
  "hito-5,nivel-esencial,docs" \
  "### Objetivo
Completar \`README.md\` con descripción del problema, arquitectura, instrucciones de ejecución, regla de selección del modelo e informe de resultados; verificar que el tablero Kanban refleja el estado real.

### Criterios de aceptación
- [ ] README claro y reproducible por terceros
- [ ] Todas las tareas esenciales en Done"

create_issue \
  "[Hito 5][🟢 Esencial] Presentación técnica y ensayo de demo en vivo" \
  "Hito 5: README, Informe y Demo" \
  "hito-5,nivel-esencial,docs" \
  "### Objetivo
Preparar la presentación técnica del equipo y ensayar la demo en vivo (flujo MLflow -> API/Streamlit -> predicción de paciente), asegurando que todo el equipo domina las decisiones de modelado.

### Criterios de aceptación
- [ ] Demo ensayada sin fallos de última hora"

echo "==> Bootstrap del backlog completado."
