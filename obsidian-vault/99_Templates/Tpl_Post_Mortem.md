---
tipo: post-mortem
fecha: YYYY-MM-DD
incidente: "[Descripción breve del problema]"
severidad: "Alta | Media | Baja"
hito: "Hito X"
tags: [post-mortem, incidente, mlops]
---

# Post-Mortem: [Título del incidente]

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]]

## 1. Resumen del incidente
Qué ocurrió, cuándo se detectó y qué parte del proyecto afectó (datos, preprocesado, entrenamiento, MLflow, API o CI/CD).

## 2. Impacto
- ¿Afectó a métricas, reproducibilidad o disponibilidad de la API?
- ¿Hubo riesgo de *data leakage* o contaminación del conjunto de test?

## 3. Línea temporal
- `HH:MM` — Detección del problema.
- `HH:MM` — Diagnóstico.
- `HH:MM` — Resolución aplicada.

## 4. Causa raíz
Explicación técnica de por qué ocurrió el fallo.

## 5. Acciones preventivas
- [ ] Test o validación añadida (p. ej. en `tests/` o en CI).
- [ ] Actualización de documentación o ADR correspondiente.
