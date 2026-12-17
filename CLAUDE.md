# CLAUDE.md — Proyecto Ictus (Hospital F5)

Clasificación retrospectiva de ictus con Keras + MLflow, servida con FastAPI (Docker, Render).

## 🧠 Segundo cerebro: `obsidian-vault/`

La bóveda Obsidian es la memoria del proyecto. **Consúltala antes de decidir y actualízala después.**

- **Punto de entrada:** [obsidian-vault/00_MOC_Proyecto_Ictus.md](obsidian-vault/00_MOC_Proyecto_Ictus.md) (mapa de contenidos).
- **Decisiones (ADR):** `obsidian-vault/01_ADR/`. Antes de cambiar métricas, umbral, estrategia de desbalance,
  regla de selección o flujo Git, lee el ADR correspondiente (ADR-001…006). Una decisión nueva o que
  contradice a otra → nuevo ADR con `01_ADR/_Plantilla_ADR.md` y enlace desde el MOC.
- **Experimentos:** `obsidian-vault/02_Bitacora_Experimentos/` (plantilla `_Plantilla_Experimento_MLflow.md`).
  Cada experimento MLflow relevante se registra como `EXP-NN_<resumen>.md`.
- **Kanban:** `obsidian-vault/03_Kanban_Obsidian.md` (formato del plugin `obsidian-kanban`: columnas `## ...`
  y tarjetas `- [ ]`). Mantenerlo coherente con GitHub Project #76.
- **Daily stand-ups:** `obsidian-vault/04_Daily_Standups/YYYY-MM-DD_Daily_Standup.md`
  (plantilla `99_Templates/Tpl_Daily_Standup.md`).

Convenciones de la bóveda:
- Wikilinks `[[ruta/sin/extension|Alias]]` entre notas; enlaces Markdown relativos (`../src/`, `../docs/...`) hacia el código.
  CI (job *repositorio*) falla si hay wikilinks o enlaces relativos rotos.
- Frontmatter YAML con `tipo`, `fecha` y `tags`. Toda nota nueva debe enlazarse desde el MOC (sin huérfanas).
- No editar `obsidian-vault/.obsidian/workspace*.json` (estado volátil, ignorado por Git).

## Comandos (entorno virtual `mlops/`, Python 3.12)

```powershell
mlops\Scripts\python.exe -m ruff check . ; mlops\Scripts\python.exe -m ruff format --check .
mlops\Scripts\python.exe -m mypy
mlops\Scripts\python.exe -m pytest --cov        # cobertura mínima 85 %
mlops\Scripts\python.exe -m src.train           # reentrena y regenera modelos/
mlops\Scripts\python.exe -m uvicorn api.app:app --env-file .env
```

## Cómo encaja todo

- `src/preprocesado.py` → `limpiar_dataframe` compartido por entrenamiento y API (sin data leakage).
- `src/train.py` → runs en MLflow (`mlflow.db`) y paquete en `modelos/` (`config.json`,
  `preprocesador.joblib`, `modelo_final.keras`). `api/app.py` carga ese paquete desde `MODELOS_DIR`.
- `api/database.py` → registro de predicciones (SQLite local / `/tmp` en Render, o PostgreSQL vía `DATABASE_URL`).
- `api/static/index.html` → frontend; desde `file://` usa la API de Render como fallback.
- CI (`.github/workflows/ci.yml`) → lint, tipos, tests, seguridad y enlaces de la bóveda.
  CD (`cd.yml`) → imagen Docker + Trivy + deploy hook de Render tras CI verde en `main`.
- Si cambian dependencias: mantener `requirements.txt` y `requirements-api.txt` con las mismas versiones `==`.

## Reglas

- GitHub Flow (ADR-005): ramas `feat/`, `fix/`, `docs/`… y PR a `main`; nunca push directo a `main`.
- Commits en español con prefijo convencional y hito: `feat(hito4): ...`.
- ADR-004: el modelo clasifica historial retrospectivo; no presentarlo como predicción de riesgo futuro.
- No versionar `.env`, `*.db`, `data/*.csv`, `mlruns/`.
