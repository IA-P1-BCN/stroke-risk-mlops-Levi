---
id: ADR-002
titulo: Elección de métricas prioritarias (Recall positivo, F1 y AUC-ROC frente a Accuracy)
estado: Aceptada
fecha: 2026-12-08
autores: [Equipo Ictus]
hito: "Hito 1 - Hito 5"
tags: [adr, metricas, recall, auc-roc, nivel-esencial]
---

# ADR-002: Elección de métricas prioritarias (Recall positivo, F1 y AUC-ROC frente a Accuracy)

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]]

## 1. Contexto
Dado el desbalance del ~5 % de casos positivos en el dataset, un clasificador trivial que prediga siempre `0` («no tuvo ictus») alcanza un **95 % de accuracy** siendo clínicamente inútil.
El [briefing](../../docs/briefing_ictus_alumnos.md) establece que la métrica clave es el **recall de la clase positiva** (proporción de pacientes que sí tuvieron ictus correctamente detectados), evitando al mismo tiempo que la precisión se hunda.

## 2. Opciones consideradas
1. **Optimizar por Accuracy:**
   - *Pros:* intuitiva en datasets balanceados.
   - *Contras:* completamente engañosa con un 5 % de positivos; premia ignorar la clase minoritaria.
2. **Optimizar por Recall de clase positiva + AUC-ROC + F1-score:**
   - *Pros:* el Recall mide la sensibilidad clínica ante casos reales; el AUC-ROC evalúa la capacidad discriminativa global independiente del umbral; el F1 equilibra precisión y recall para evitar alertas indiscriminadas.
   - *Contras:* requiere reportar varias métricas de forma homogénea en todos los experimentos y acompañarlas de la matriz de confusión.

## 3. Decisión
1. Se descarta la **accuracy** como criterio de selección o evaluación principal (solo puede mostrarse como dato informativo secundario).
2. Se establecen como métricas obligatorias y homogéneas en todos los experimentos (train, validación y test):
   - **Recall (clase positiva `1`)** — métrica principal de sensibilidad.
   - **AUC-ROC** — métrica principal de capacidad de separación de probabilidades.
   - **F1-score (clase positiva `1`)** y **Precision (clase positiva `1`)** — control para evitar que la precisión se hunda.
   - **Matriz de confusión** en el informe final sobre test.
3. **Brecha de generalización (umbral de 5 puntos, 0.05 en escala 0-1):**
   - **Durante el desarrollo (Hitos 2–3):** se vigila la **brecha train-val**. Si supera 5 puntos, es una señal de alarma de *overfitting* que se documenta en [[02_Bitacora_Experimentos/_Plantilla_Experimento_MLflow|la bitácora de experimentos]] y se corrige con regularización elegida **en validación**.
   - **En la evaluación final (Hito 3, tras aplicar la regla de selección; se reporta en el informe del Hito 5):** la **brecha train-test** se calcula **una sola vez** sobre el modelo ya elegido. Si supera 5 puntos se explica en el informe final, **sin reajustar** el modelo ni el umbral mirando el test (briefing).

## 4. Consecuencias
- **Positivas:** alinea la evaluación técnica con el objetivo del Hospital F5 y permite comparar de forma homogénea el baseline de scikit-learn y las redes neuronales de Keras en MLflow.
- **Riesgos / Trade-offs:** maximizar solo recall sin vigilar precisión/F1 dispararía los falsos positivos; por ello F1 y precisión actúan como restricción de equilibrio.

## 5. Referencias
- [[00_MOC_Proyecto_Ictus]]
- [[01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento]]
- [[01_ADR/ADR-003_Regla_Seleccion_MLflow]]
- [Briefing del proyecto](../../docs/briefing_ictus_alumnos.md)
