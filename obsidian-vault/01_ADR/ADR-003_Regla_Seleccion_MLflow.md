---
id: ADR-003
titulo: Regla objetiva de selección del modelo final en MLflow
estado: Aceptada
fecha: 2026-12-08
autores: [Equipo Ictus]
hito: "Hito 3 - Hito 5"
tags: [adr, mlflow, seleccion-modelo, nivel-esencial]
---

# ADR-003: Regla objetiva de selección del modelo final en MLflow

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]]

## 1. Contexto
El Hito 3 exige registrar en **MLflow al menos cinco experimentos** comparables (incluyendo baseline scikit-learn y variantes de red neuronal densa en Keras) con sus parámetros, las mismas métricas y el paquete completo del modelo (modelo, preprocesado y configuración). Además, el README debe documentar explícitamente la regla con la que el equipo elige el modelo final.

## 2. Opciones consideradas
1. **Selección ad-hoc mirando métricas de test:**
   - *Pros:* rápida.
   - *Contras:* invalida la evaluación final por *data leakage* sobre el conjunto de test.
2. **Selección determinista basada en validación + control de overfitting + paquete completo:**
   - *Pros:* objetiva, auditable en MLflow, respeta que test se evalúa una sola vez y garantiza que el modelo ganador es desplegable en API/Streamlit.
   - *Contras:* exige disciplina para registrar exactamente las mismas métricas y artefactos en todas las ejecuciones.

## 3. Decisión
Para ser candidato a modelo final, un run de MLflow debe cumplir obligatoriamente:
1. **Mínimo de experimentación:** existir al menos **5 runs registrados** en MLflow comparando baseline y arquitecturas/hiperparámetros de Keras bajo el mismo split de datos.
2. **Métricas homogéneas:** registrar siempre `val_recall`, `val_precision`, `val_f1`, `val_auc_roc` (y sus equivalentes en `train`).
3. **Control de overfitting:** descartar o penalizar modelos cuya brecha `train - val` supere los **5 puntos** (0.05) sin mitigación efectiva (Dropout, EarlyStopping, L2).
4. **Regla de ranking sobre validación:**
   - Filtrar candidatos con `val_precision >= 0.15` (o umbral mínimo acordado para evitar que la precisión se hunda por predicción indiscriminada).
   - Entre los candidatos válidos, seleccionar el que maximice **`val_recall`** y, en caso de empate técnico (< 0.01 de diferencia), desempatar por mayor **`val_auc_roc`** y menor brecha `train - val`.
5. **Paquete completo reproducible:** el run ganador debe guardar como artefactos el modelo entrenado, el pipeline/objeto de preprocesado y la configuración (incluyendo el umbral de decisión).
6. **Evaluación única en test:** una vez elegido el modelo final con la regla anterior, se evalúa **una sola vez** en el conjunto de test y se reportan recall, precisión, F1, AUC-ROC, matriz de confusión y brecha train-test.

## 4. Consecuencias
- **Positivas:** transparencia total en la defensa técnica, trazabilidad mediante `run_id` en [[02_Bitacora_Experimentos/_Plantilla_Experimento_MLflow|la bitácora]] y compatibilidad directa con `../modelos/` y `../api/`.
- **Riesgos / Trade-offs:** requiere que `src/train.py` implemente un esquema fijo de logging en MLflow desde el primer experimento.

## 5. Referencias
- [[00_MOC_Proyecto_Ictus]]
- [[01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento]]
- [[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC]]
- [[02_Bitacora_Experimentos/_Plantilla_Experimento_MLflow]]
- [Briefing del proyecto](../../docs/briefing_ictus_alumnos.md)
