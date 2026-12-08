---
id: ADR-001
titulo: Estrategia frente al desbalance de clases (~5% positivos)
estado: Aceptada
fecha: 2026-12-08
autores: [Equipo Ictus]
hito: "Hito 1 - Hito 2"
tags: [adr, desbalance, modelado, nivel-esencial]
---

# ADR-001: Estrategia frente al desbalance de clases (~5% positivos)

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]]

## 1. Contexto
En el dataset de ictus del Hospital F5, únicamente alrededor del **5 %** de los pacientes pertenece a la clase positiva (`stroke = 1`), frente a un ~95 % de casos negativos (`stroke = 0`).
Sin una estrategia explícita de tratamiento del desbalance, tanto el baseline de scikit-learn como la red neuronal densa en Keras tienden a minimizar la pérdida global prediciendo mayoritariamente la clase negativa, obteniendo una accuracy cercana al 95 % pero un recall inaceptablemente bajo para detectar pacientes que sí tuvieron ictus.

## 2. Opciones consideradas
1. **Pesos de clase (`class_weight`):**
   - *Pros:* no altera la distribución real del dataset, no genera ejemplos sintéticos potencialmente ruidosos, funciona de forma nativa en scikit-learn (`class_weight="balanced"`) y Keras (`class_weight` en `model.fit()`).
   - *Contras:* puede reducir ligeramente la precisión si no se ajusta el umbral de decisión.
2. **Sobremuestreo de la clase minoritaria (SMOTE / RandomOverSampler) solo en train:**
   - *Pros:* equilibra los batches de entrenamiento.
   - *Contras:* riesgo de fuga de datos (*data leakage*) si se aplica antes del split train/val/test, y mayor complejidad en el pipeline de preprocesado.
3. **Ajuste de umbral de decisión (*threshold tuning*) sobre el conjunto de validación:**
   - *Pros:* permite calibrar directamente el compromiso entre recall y precisión según el objetivo clínico sin reentrenar.
   - *Contras:* depende de que las probabilidades estimadas estén razonablemente ordenadas (buen AUC-ROC).

## 3. Decisión
Se adopta una **estrategia combinada y reproducible**:
1. Aplicar **`class_weight`** (en baseline scikit-learn y en la red neuronal Keras) o sobremuestreo estrictamente **dentro del conjunto de entrenamiento** tras el split estratificado (`train` / `val` / `test`), documentando la variante probada en cada experimento de [[02_Bitacora_Experimentos/_Plantilla_Experimento_MLflow|la bitácora MLflow]].
2. Realizar el **ajuste del umbral de decisión exclusivamente sobre el conjunto de validación** para maximizar el recall de la clase positiva sin hundir la precisión (ver [[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC|ADR-002]]).
3. Mantener el conjunto de **test intacto para una única evaluación final**, prohibiendo cualquier ajuste de hiperparámetros o de umbral mirando los resultados de test.

## 4. Consecuencias
- **Positivas:** cumple el requisito del 🟢 Nivel esencial del [briefing](../../docs/briefing_ictus_alumnos.md), evita *data leakage* y permite comparar de forma justa el baseline y la red neuronal.
- **Riesgos / Trade-offs:** un umbral bajo aumenta los falsos positivos; debe justificarse en el informe final mediante la matriz de confusión y las métricas definidas en [[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC|ADR-002]].
- **Criterio de verificación:** cada run en MLflow registra `class_weight` / técnica de muestreo y `decision_threshold` como parámetros explícitos.

## 5. Referencias
- [[00_MOC_Proyecto_Ictus]]
- [[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC]]
- [[01_ADR/ADR-003_Regla_Seleccion_MLflow]]
- [Briefing del proyecto](../../docs/briefing_ictus_alumnos.md)
