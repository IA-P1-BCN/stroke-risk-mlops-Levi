---
tipo: moc
titulo: "MOC — Proyecto Ictus (Hospital F5)"
fecha: 2026-12-08
tags: [moc, ictus, mlops, indice]
---

# 🧠 Proyecto Data Science: Riesgo de Ictus con Redes Neuronales y MLOps

> [!NOTE]
> **Fuente de verdad del proyecto:** [Briefing oficial para alumnos](../docs/briefing_ictus_alumnos.md).  
> **Fecha límite global:** **17 de diciembre de 2026 (`2026-12-17`)** *(replanificada según [[01_ADR/ADR-006_Ajuste_Calendario_y_Rutinas_Entrega_2026-12-17|ADR-006]])*.  
> **Regla de entrega:** El **🟢 Nivel esencial es obligatorio** y tiene prioridad absoluta; los niveles **🟡 Medio** y **🟠 Avanzado** solo suman una vez completado el esencial.

---

## 🗺️ Navegación rápida de la bóveda

- 📋 **Tablero de trabajo:** [[03_Kanban_Obsidian|Tablero Kanban (Hitos 1–5 y Niveles 🟢/🟡/🟠)]] · [GitHub Project V2 (#76)](https://github.com/orgs/IA-P1-BCN/projects/76)
- ☀️ **Daily Stand-ups:** [[04_Daily_Standups/00_Planificacion_Diaria_2026-12-08_a_2026-12-17|Planificación diaria y rutinas (10 días hasta 2026-12-17)]] · [[04_Daily_Standups/2026-12-09_Daily_Standup|2026-12-09]] · [[04_Daily_Standups/2026-12-10_Daily_Standup|2026-12-10]] · [[04_Daily_Standups/2026-12-11_Daily_Standup|2026-12-11]] · [[04_Daily_Standups/2026-12-12_Daily_Standup|2026-12-12]] · [[04_Daily_Standups/2026-12-13_Daily_Standup|2026-12-13]] · [[04_Daily_Standups/2026-12-14_Daily_Standup|2026-12-14]] · [[04_Daily_Standups/2026-12-15_Daily_Standup|2026-12-15]] · [[04_Daily_Standups/2026-12-16_Daily_Standup|2026-12-16]] · [[04_Daily_Standups/2026-12-17_Daily_Standup|2026-12-17]] · [[99_Templates/Tpl_Daily_Standup|Plantilla Daily Stand-up]]
- 🧪 **Bitácora de experimentos:** [[02_Bitacora_Experimentos/_Plantilla_Experimento_MLflow|Plantilla de Experimento MLflow]] · [[02_Bitacora_Experimentos/EXP-01_Hito2_Keras_y_Desbalance|EXP-01: Red Keras y tratamiento del desbalance (Hito 2)]] · [[02_Bitacora_Experimentos/EXP-02_Hito3_MLflow_y_Seleccion|EXP-02: MLflow, Optuna y selección final (Hito 3)]]
- 🏛️ **Registros de Decisión (ADR):**
  - [[01_ADR/_Plantilla_ADR|Plantilla ADR]]
  - [[01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento|ADR-001: Estrategia frente al desbalance (~5% positivos)]]
  - [[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC|ADR-002: Elección de métricas (Recall positivo, F1 y AUC-ROC)]]
  - [[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003: Regla objetiva de selección del modelo final en MLflow]]
  - [[01_ADR/ADR-004_Limitacion_Clinica_Clasificacion_vs_Riesgo|ADR-004: Limitación clínica (clasificación retrospectiva vs. riesgo futuro)]]
  - [[01_ADR/ADR-005_Flujo_Trabajo_GitHub_Flow|ADR-005: Adopción de GitHub Flow para desarrollo individual]]
  - [[01_ADR/ADR-006_Ajuste_Calendario_y_Rutinas_Entrega_2026-12-17|ADR-006: Ajuste de calendario y rutinas de trabajo (entrega 2026-12-17)]]
- 📋 **Flujo de trabajo Git:** [CONTRIBUTING.md (GitHub Flow)](../CONTRIBUTING.md) · [Plantilla de PR](../.github/pull_request_template.md)
- 🧩 **Plantillas operativas:**
  - [[99_Templates/Tpl_Nota_Tecnica|Plantilla de Nota Técnica]]
  - [[99_Templates/Tpl_Reunion_Equipo|Plantilla de Reunión de Equipo]]
  - [[99_Templates/Tpl_Post_Mortem|Plantilla de Post-Mortem]]

---

## 🏁 Los 5 Hitos del Proyecto (Meta final: 2026-12-17)

| Hito | Fecha límite | Foco principal |
|---|---|---|
| **Hito 1** | `2026-12-10` | Repositorio, Kanban, EDA corto y Baseline `scikit-learn` |
| **Hito 2** | `2026-12-12` | Red neuronal densa Keras, desbalance y control overfitting |
| **Hito 3** | `2026-12-13` | Experimentos en MLflow (≥ 5 runs), regla de selección y test único |
| **Hito 4** | `2026-12-15` | API FastAPI (`/health`, `/predict`) + tests `pytest` + Docker/BD/Render |
| **Hito 5** | `2026-12-17` | `README.md`, informe de rendimiento en test, Kanban y demo en vivo |

> [!IMPORTANT]
> **Puertas de control operativo ([[01_ADR/ADR-006_Ajuste_Calendario_y_Rutinas_Entrega_2026-12-17|ADR-006]]):** **Gate 1 (`12-12`)** modelo Keras regularizado · **Gate 2 (`12-14`)** 100 % del código 🟢 Esencial y 🟡 Medio cerrado en `main` · **Gate 3 (`12-15`)** timebox de 1 día para 🟠 Avanzado · **Gate 4 (`12-16 23:59`)** *Code & Model Freeze* para dejar el `2026-12-17` dedicado a auditoría Kanban, presentación y demo.

### Hito 1 — Repositorio, Kanban, EDA corto y Baseline scikit-learn
- **🟢 Esencial:** EDA corto (target ~5%, nulos, variables relacionadas), baseline con scikit-learn (p. ej. Regresión Logística) y métricas homogéneas.
- **🟡 Medio:** Validación cruzada para el baseline.
- **Referencias:** [[03_Kanban_Obsidian|Tareas del Hito 1 en Kanban]] · [[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC|ADR-002]] · [[01_ADR/ADR-004_Limitacion_Clinica_Clasificacion_vs_Riesgo|ADR-004]]

### Hito 2 — Primera red neuronal con Keras y comparación con Baseline
- **🟢 Esencial:** Red neuronal densa en Keras comparada en tabla con el baseline; tratamiento del desbalance (`class_weight`, sobremuestreo o umbral en validación) y control de overfitting (curvas de pérdida, `EarlyStopping`, `Dropout`). Brecha `train - val` > 5 puntos activa alerta explicada (la brecha `train - test` se mide una sola vez, en la evaluación única del Hito 3).
- **🟡 Medio:** Ajuste de hiperparámetros con Optuna / KerasTuner (`#9`).
- **Referencias:** [[03_Kanban_Obsidian|Tareas del Hito 2 en Kanban]] · [[01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento|ADR-001]] · [[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC|ADR-002]]

### Hito 3 — Experimentos registrados en MLflow (≥ 5 runs)
- **🟢 Esencial:** Al menos 5 experimentos registrados con parámetros, métricas homogéneas y paquete completo (modelo, preprocesado y configuración); regla de selección y **evaluación única en test** del modelo elegido (`#10`, `#11`).
- **🟡 Medio:** Trazabilidad en MLflow de la búsqueda de hiperparámetros (`#12`).
- **Referencias:** [[03_Kanban_Obsidian|Tareas del Hito 3 en Kanban]] · [[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003]] · [[02_Bitacora_Experimentos/_Plantilla_Experimento_MLflow|Plantilla Experimento MLflow]]

### Hito 4 — Modelo utilizable en local (FastAPI o Streamlit)
- **🟢 Esencial:** API con FastAPI (`/health`, `/predict`) o app Streamlit en local que recibe datos del paciente y devuelve la clasificación.
- **🟡 Medio:** Tests unitarios con `pytest` (preprocesado y endpoint).
- **🟠 Avanzado:** API dockerizada, persistencia en base de datos de entradas y predicciones y despliegue en servidor público, p. ej. Render (`#15`–`#17`).
- **Referencias:** [[03_Kanban_Obsidian|Tareas del Hito 4 en Kanban]] · [[01_ADR/ADR-004_Limitacion_Clinica_Clasificacion_vs_Riesgo|ADR-004]]

### Hito 5 — README, Informe de rendimiento y Demo ensayada
- **🟢 Esencial:** Informe de rendimiento con los resultados de la evaluación única en test del Hito 3 (Recall, Precision, F1, AUC-ROC, matriz de confusión, importancia de variables, brecha train-test), verificación end-to-end del despliegue, regla de selección MLflow en README y presentación con demo en vivo (`#18`–`#20`).
- **Referencias:** [[03_Kanban_Obsidian|Tareas del Hito 5 en Kanban]] · [[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003]] · [[01_ADR/ADR-004_Limitacion_Clinica_Clasificacion_vs_Riesgo|ADR-004]]

---

## 💻 Arquitectura del Código (enlaces relativos)

| Carpeta / Archivo | Propósito según briefing | Enlace |
|---|---|---|
| `src/` | Preprocesado (`preprocesado.py`), métricas (`metricas.py`), baseline (`baseline.py`), CV (`validacion_cruzada.py`), Keras (`red_neuronal.py`), desbalance (`desbalance.py`), tuning Optuna (`tuning.py`) y entrenamiento + MLflow (`train.py`) | [../src/](../src/) |
| `api/` | Servicio FastAPI (`app.py`: `GET /health`, `POST /predict`) consumiendo `modelos/` | [../api/](../api/) |
| `notebooks/` | Exploración y prototipado inicial (`01_eda_y_modelos.ipynb`) | [../notebooks/](../notebooks/) |
| `modelos/` | Paquete guardado del modelo final, preprocesado y configuración | [../modelos/](../modelos/) |
| `tests/` | Tests de humo y tests unitarios (`pytest`) | [../tests/](../tests/) |
| `docs/briefing_ictus_alumnos.md` | Documento de requisitos, hitos, niveles y rúbrica | [../docs/briefing_ictus_alumnos.md](../docs/briefing_ictus_alumnos.md) |
