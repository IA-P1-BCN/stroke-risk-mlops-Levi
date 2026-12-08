---
id: ADR-004
titulo: Limitación clínica — Clasificación retrospectiva vs. predicción de riesgo futuro
estado: Aceptada
fecha: 2026-12-08
autores: [Equipo Ictus]
hito: "Hito 1 - Hito 5"
tags: [adr, clinica, etica, limitaciones, nivel-esencial]
---

# ADR-004: Limitación clínica — Clasificación retrospectiva vs. predicción de riesgo futuro

← Volver al [[00_MOC_Proyecto_Ictus|MOC Proyecto Ictus]]

## 1. Contexto
El [briefing del proyecto](../../docs/briefing_ictus_alumnos.md) advierte explícitamente:
> «El dataset dice si cada paciente **tuvo** un ictus, no lo que le pasó después. Es un ejercicio de clasificación; demostrar un riesgo futuro necesitaría otros datos y otra validación.»

Existe el riesgo de comunicar erróneamente el prototipo del Hospital F5 como una herramienta de pronóstico temporal o diagnóstico médico definitivo.

## 2. Opciones consideradas
1. **Presentar la salida del modelo como "probabilidad de sufrir un ictus en el futuro":**
   - *Pros:* ninguno; es científicamente incorrecto respecto a los datos disponibles.
   - *Contras:* induce a error clínico y contradice el planteamiento del dataset.
2. **Enmarcar explícitamente el sistema como clasificación retrospectiva de apoyo previo a consulta:**
   - *Pros:* rigor científico, alineación exacta con los datos transversales/retrospectivos disponibles y transparencia en API, README y presentación.
   - *Contras:* exige redactar mensajes claros en la interfaz de usuario, documentación y demo.

## 3. Decisión
1. El sistema se define y comunica estrictamente como un **prototipo de clasificación binaria** basado en un registro histórico (`stroke = 1` indica si el paciente tuvo un ictus en el dataset), pensado como apoyo informativo previo a la consulta médica.
2. **No** se afirmará que el modelo predice riesgo futuro ni sustituye el criterio diagnóstico del personal sanitario.
3. Esta limitación debe figurar explícitamente en:
   - La documentación del proyecto (`README.md` e informe de resultados).
   - La respuesta/documentación de la API o app de Streamlit (Hito 4).
   - La presentación técnica final (Hito 5).

## 4. Consecuencias
- **Positivas:** evita afirmaciones no respaldadas por los datos y demuestra madurez metodológica en la evaluación del conjunto de datos.
- **Riesgos / Trade-offs:** requiere especificar qué datos longitudinales y qué validación prospectiva harían falta en una futura versión si se quisiera estimar riesgo futuro.

## 5. Referencias
- [[00_MOC_Proyecto_Ictus]]
- [[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC]]
- [Briefing del proyecto](../../docs/briefing_ictus_alumnos.md)
