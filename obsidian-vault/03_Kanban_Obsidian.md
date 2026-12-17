---

kanban-plugin: basic

---

## Por Hacer





## En Progreso



## En Revisión



## Hecho

- [x] **Hito 1 · 🟢 Esencial · 📅 2026-12-10:** Inicializar bóveda Obsidian, CI/CD, protección de `main` (GitHub Flow) y GitHub Project V2 (#76) con Daily Stand-ups #hito-1 #esencial
- [x] **Hito 1 · 🟢 Esencial · 📅 2026-12-10:** EDA corto (distribución del target ~5%, nulos y variables más relacionadas con el ictus) #hito-1 #esencial
- [x] **Hito 1 · 🟢 Esencial · 📅 2026-12-10:** Implementar `src/preprocesado.py` reutilizable (sin data leakage) #hito-1 #esencial
- [x] **Hito 1 · 🟢 Esencial · 📅 2026-12-10:** Entrenar baseline con scikit-learn (p. ej. Regresión Logística) con métricas homogéneas ([[01_ADR/ADR-002_Eleccion_Metricas_Recall_AUC|ADR-002]]) #hito-1 #esencial
- [x] **Hito 1 · 🟡 Medio · 📅 2026-12-10:** Validación cruzada para el baseline de scikit-learn #hito-1 #medio
- [x] **Hito 2 · 🟢 Esencial · 📅 2026-12-12:** Construir primera red neuronal densa con Keras y compararla en tabla contra el baseline #hito-2 #esencial
- [x] **Hito 2 · 🟢 Esencial · 📅 2026-12-12:** Aplicar y justificar tratamiento del desbalance (`class_weight`, sobremuestreo en train o ajuste de umbral en validación) ([[01_ADR/ADR-001_Estrategia_Desbalance_5_Porciento|ADR-001]]) #hito-2 #esencial
- [x] **Hito 2 · 🟢 Esencial · 📅 2026-12-12:** Controlar overfitting en validación (curvas de pérdida, EarlyStopping, Dropout) y vigilar brecha >5 puntos #hito-2 #esencial
- [x] **Hito 2 · 🟡 Medio · 📅 2026-12-12:** Ajuste de hiperparámetros con Optuna / KerasTuner #hito-2 #medio
- [x] **Hito 3 · 🟢 Esencial · 📅 2026-12-13:** Registrar >= 5 experimentos en MLflow con parámetros, métricas homogéneas y paquete completo (modelo, preprocesado, config) ([[01_ADR/ADR-003_Regla_Seleccion_MLflow|ADR-003]]) #hito-3 #esencial
- [x] **Hito 3 · 🟢 Esencial · 📅 2026-12-13:** Aplicar y documentar la regla de selección (bitácora MLflow con [[02_Bitacora_Experimentos/_Plantilla_Experimento_MLflow|la plantilla]]) y evaluar el modelo elegido en test UNA sola vez #hito-3 #esencial
- [x] **Hito 3 · 🟡 Medio · 📅 2026-12-13:** Trazabilidad de búsqueda de hiperparámetros en MLflow #hito-3 #medio
- [x] **Hito 4 · 🟢 Esencial · 📅 2026-12-14:** Implementar API FastAPI (`/health`, `/predict`) o app Streamlit en local consumiendo el paquete de `modelos/` #hito-4 #esencial
- [x] **Hito 4 · 🟡 Medio · 📅 2026-12-14:** Tests unitarios con `pytest` para preprocesado y endpoint `/predict` #hito-4 #medio
- [x] **Hito 4 · 🟠 Avanzado · 📅 2026-12-15:** Dockerizar la API FastAPI #hito-4 #avanzado
- [x] **Hito 4 · 🟠 Avanzado · 📅 2026-12-15:** Guardar en base de datos los datos introducidos y las predicciones #hito-4 #avanzado
- [x] **Hito 4 · 🟠 Avanzado · 📅 2026-12-15:** Desplegar el servicio en un servidor público (p. ej. Render) #hito-4 #avanzado
- [x] **Hito 5 · 🟢 Esencial · 📅 2026-12-17:** Redactar el informe de rendimiento con la evaluación única en test del Hito 3 (Recall, Precision, F1, AUC-ROC, matriz de confusión, importancia de variables y [[01_ADR/ADR-004_Limitacion_Clinica_Clasificacion_vs_Riesgo|limitación clínica]]) #hito-5 #esencial
- [x] **Hito 5 · 🟢 Esencial · 📅 2026-12-17:** Completar `README.md` con regla de selección MLflow y revisión final del tablero Kanban #hito-5 #esencial
- [x] **Hito 5 · 🟢 Esencial · 📅 2026-12-17:** Presentación técnica y ensayo de demo en vivo (Meta final: 2026-12-17) #hito-5 #esencial
- [x] **Hito 5 · 🟢 Esencial · 📅 2026-12-16:** Revisión final contra el briefing: validación de categorías en `/predict`, SQLite en memoria y visualizaciones finales del notebook (PR #57) #hito-5 #esencial
- [x] **Hito 5 · 🟠 Avanzado · 📅 2026-12-16:** Completar dependencias y configuración: driver PostgreSQL `psycopg`, carga de `.env` (`python-dotenv`), kernel Jupyter y `.env.example` alineado con el código #hito-5 #avanzado
- [x] **Hito 5 · 🟢 Esencial · 📅 2026-12-17:** Revisión final contra el briefing: gráficas de resultados incrustadas en el informe (`docs/figuras/`) y nota sobre Optuna vs. run `05` #hito-5 #esencial




%% kanban:settings
```
{"kanban-plugin":"basic","list-collapse":[false,false,false,false]}
```
%%
