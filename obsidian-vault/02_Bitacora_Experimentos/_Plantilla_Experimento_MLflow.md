---
tipo: experimento-mlflow
mlflow_run_id: "<pegar_run_id_aqui>"
mlflow_experiment_name: "ictus-clasificacion"
fecha: YYYY-MM-DD
autor: ""
hito: "Hito 3"
modelo_tipo: "baseline_sklearn | keras_mlp"
estado: "En evaluación | Candidato | Descartado | Seleccionado"
tags: [experimento, mlflow, ictus]
---

# Experimento MLflow: [Nombre descriptivo del run]

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]] | Regla de selección: [[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003]]

## 1. Hipótesis y objetivo
- **Qué se prueba:** (ej. impacto de `class_weight`, ajuste de umbral, Dropout, L2, EarlyStopping o número de capas).
- **Run ID en MLflow:** `<mlflow_run_id>`
- **Estrategia frente al desbalance ([[01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento|ADR-001]]):** `class_weight="balanced"` / sobremuestreo en train / umbral en validación.

## 2. Parámetros registrados en MLflow
| Parámetro | Valor |
|---|---|
| `model_type` | |
| `imbalance_strategy` | |
| `decision_threshold` | |
| `hidden_layers` | |
| `dropout_rate` | |
| `l2_reg` | |
| `learning_rate` | |
| `early_stopping_patience` | |
| `epochs_trained` | |
| `batch_size` | |

## 3. Métricas homogéneas ([[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC|ADR-002]])
> [!IMPORTANT]
> El modelo y el umbral se eligen **exclusivamente con validación**. El conjunto de **test se evalúa una sola vez** en el modelo candidato final, nunca para iterar ni ajustar hiperparámetros.

| Métrica | Train | Validación | Test *(solo evaluación única)* | Brecha `Train - Val` | Brecha `Train - Test` |
|---|---|---|---|---|---|
| **Recall (clase 1)** | | | | | |
| **Precision (clase 1)** | | | | | |
| **F1-score (clase 1)** | | | | | |
| **AUC-ROC** | | | | | |

## 4. Alerta obligatoria de Overfitting (> 5 puntos)
> [!WARNING]
> **Regla del proyecto:** Si la diferencia entre Train y Test (o Train y Validación) supera **5 puntos** (`> 0.05` en escala 0-1 o `> 5 %`), se activa la alerta de overfitting. **No es un número para ajustar mirando el test**, sino una señal de alarma que debe explicarse aquí y en el informe final.

- **¿Supera la brecha los 5 puntos?** `[ ] Sí (ACTIVAR ALERTA)  [ ] No`
- **Explicación / Diagnóstico:** (ej. revisión de curvas de pérdida, regularización Dropout/L2, EarlyStopping, tamaño reducido de clase positiva en el split).

## 5. Artefactos del paquete en MLflow
- [ ] Modelo guardado (`model`)
- [ ] Objeto/pipeline de preprocesado (`preprocessor`)
- [ ] Configuración y umbral de decisión (`config.json`)
- [ ] Curvas de pérdida (`loss` / `val_loss`) y matriz de confusión (si aplica)

## 6. Conclusión y siguiente paso
- ¿Cumple criterios de [[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003]]?
- Decisión para la siguiente iteración.
