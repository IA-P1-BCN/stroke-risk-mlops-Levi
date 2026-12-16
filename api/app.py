"""API FastAPI para servir el modelo de clasificación de riesgo de ictus."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field
from tensorflow import keras

from api.database import DEFAULT_DATABASE_URL, RepositorioPredicciones
from src.preprocesado import limpiar_dataframe

DEFAULT_MODELOS_DIR = Path(os.getenv("MODELOS_DIR", "modelos"))
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"
_AVISO_CLINICO = (
    "Prototipo de clasificación retrospectiva (ADR-004). "
    "No sustituye el criterio médico ni predice riesgo futuro."
)

_LOGGER = logging.getLogger(__name__)


class PacienteInput(BaseModel):
    """Esquema de entrada con las variables clínicas del paciente."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "gender": "Male",
                "age": 67.0,
                "hypertension": 0,
                "heart_disease": 1,
                "ever_married": "Yes",
                "work_type": "Private",
                "Residence_type": "Urban",
                "avg_glucose_level": 228.69,
                "bmi": 36.6,
                "smoking_status": "formerly smoked",
            }
        }
    )

    # Las categorías se restringen a los valores vistos en entrenamiento: un valor desconocido
    # (p. ej. "hombre") se ignoraría en silencio en el one-hot y daría una predicción sin sentido.
    gender: Literal["Male", "Female"] = Field(..., description="Género del paciente")
    age: float = Field(..., ge=0.0, le=120.0, description="Edad en años")
    hypertension: int = Field(..., ge=0, le=1, description="1 si tiene hipertensión, 0 si no")
    heart_disease: int = Field(..., ge=0, le=1, description="1 si tiene cardiopatía, 0 si no")
    ever_married: Literal["Yes", "No"] = Field(..., description="Estado civil (Yes/No)")
    work_type: Literal["Private", "Self-employed", "Govt_job", "children"] = Field(
        ..., description="Tipo de ocupación"
    )
    Residence_type: Literal["Urban", "Rural"] = Field(
        ..., description="Tipo de residencia (Urban/Rural)"
    )
    avg_glucose_level: float = Field(..., gt=0.0, description="Nivel medio de glucosa")
    bmi: float | None = Field(default=None, gt=0.0, description="Índice de masa corporal")
    smoking_status: Literal["never smoked", "formerly smoked", "smokes", "Unknown"] = Field(
        ..., description="Hábito tabáquico"
    )


class RootResponse(BaseModel):
    """Respuesta informativa de bienvenida en la raíz del servicio."""

    service: str
    version: str
    status: str
    model_loaded: bool
    database_connected: bool
    endpoints: dict[str, str]
    clinical_disclaimer: str


class HealthResponse(BaseModel):
    """Respuesta del endpoint de salud del servicio."""

    status: str
    model_loaded: bool
    database_connected: bool = False
    model_type: str | None = None
    run_id: str | None = None
    decision_threshold: float | None = None


class PrediccionResponse(BaseModel):
    """Respuesta del endpoint de predicción clínica."""

    prediction_id: int | None = None
    stroke_prediction: int
    stroke_probability: float
    decision_threshold: float
    risk_level: str
    model_run_id: str
    clinical_disclaimer: str


class RegistroPrediccionResponse(BaseModel):
    """Registro persistido de entrada clínica anonimizada y predicción."""

    id: int
    created_at: str
    gender: str
    age: float
    hypertension: int
    heart_disease: int
    ever_married: str
    work_type: str
    Residence_type: str
    avg_glucose_level: float
    bmi: float | None = None
    smoking_status: str
    stroke_prediction: int
    stroke_probability: float
    decision_threshold: float
    risk_level: str
    model_run_id: str


@dataclass(frozen=True)
class PaqueteModelo:
    """Artefactos cargados en memoria para inferencia."""

    modelo: Any
    preprocesador: Any
    config: dict[str, Any]

    @property
    def model_type(self) -> str:
        """Devuelve el tipo de modelo configurado."""
        return str(self.config.get("model_type", "keras_mlp"))

    @property
    def decision_threshold(self) -> float:
        """Devuelve el umbral de decisión fijado en validación."""
        return float(self.config["decision_threshold"])

    @property
    def run_id(self) -> str:
        """Devuelve el identificador del run de MLflow."""
        return str(self.config.get("run_id", "desconocido"))


def _resolver_modelos_dir(modelos_dir: str | Path | None) -> Path:
    """Resuelve el directorio de modelos usando ``MODELOS_DIR`` si no se pasa explícitamente."""
    if modelos_dir is not None:
        return Path(modelos_dir)
    return Path(os.getenv("MODELOS_DIR", str(DEFAULT_MODELOS_DIR)))


def _resolver_database_url(
    modelos_dir: str | Path | None,
    database_url: str | None,
) -> str:
    """Resuelve la cadena de conexión a BD priorizando argumento, entorno y ruta local."""
    if database_url is not None and database_url.strip():
        return database_url.strip()
    env_url = os.getenv("DATABASE_URL", "").strip()
    if env_url:
        return env_url
    if modelos_dir is not None:
        base_dir = Path(modelos_dir)
        if base_dir.exists():
            return f"sqlite:///{(base_dir / 'predictions.db').resolve().as_posix()}"
        return "sqlite:///:memory:"
    return DEFAULT_DATABASE_URL


def cargar_paquete_modelo(modelos_dir: str | Path | None = None) -> PaqueteModelo:
    """Carga ``config.json``, ``preprocesador.joblib`` y el modelo entrenado."""
    base = _resolver_modelos_dir(modelos_dir)
    config_path = base / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"No se encontró la configuración del modelo en '{config_path}'.")

    config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    prep_filename = str(config.get("preprocessor_filename", "preprocesador.joblib"))
    prep_path = base / prep_filename
    if not prep_path.is_file():
        raise FileNotFoundError(f"No se encontró el preprocesador en '{prep_path}'.")
    preprocesador = joblib.load(prep_path)

    model_type = str(config.get("model_type", "keras_mlp"))
    default_model_file = (
        "modelo_final.joblib" if model_type == "baseline_sklearn" else "modelo_final.keras"
    )
    model_filename = str(config.get("model_filename", default_model_file))
    model_path = base / model_filename
    if not model_path.is_file():
        raise FileNotFoundError(f"No se encontró el modelo en '{model_path}'.")

    modelo: Any = (
        joblib.load(model_path)
        if model_type == "baseline_sklearn"
        else keras.models.load_model(model_path)
    )
    return PaqueteModelo(modelo=modelo, preprocesador=preprocesador, config=config)


def predecir_paciente(paquete: PaqueteModelo, paciente: PacienteInput) -> PrediccionResponse:
    """Preprocesa los datos del paciente y devuelve la predicción con umbral calibrado."""
    df_raw = pd.DataFrame([paciente.model_dump()])
    df_limpio = limpiar_dataframe(df_raw)
    X_proc = np.asarray(paquete.preprocesador.transform(df_limpio), dtype=np.float64)

    if paquete.model_type == "baseline_sklearn":
        proba = float(paquete.modelo.predict_proba(X_proc)[0, 1])
    else:
        proba = float(np.asarray(paquete.modelo.predict(X_proc, verbose=0)).ravel()[0])

    umbral = paquete.decision_threshold
    pred = int(proba >= umbral)
    return PrediccionResponse(
        stroke_prediction=pred,
        stroke_probability=round(proba, 6),
        decision_threshold=round(umbral, 6),
        risk_level="alto" if pred == 1 else "bajo",
        model_run_id=paquete.run_id,
        clinical_disclaimer=_AVISO_CLINICO,
    )


def crear_app(
    modelos_dir: str | Path | None = None,
    database_url: str | None = None,
) -> FastAPI:
    """Construye la aplicación FastAPI cargando el paquete del modelo y la BD en el arranque."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        db_url = _resolver_database_url(modelos_dir, database_url)
        repositorio = RepositorioPredicciones(db_url)
        repositorio.inicializar()
        fastapi_app.state.repositorio = repositorio
        try:
            try:
                fastapi_app.state.paquete = cargar_paquete_modelo(modelos_dir)
                _LOGGER.info(
                    "Modelo cargado correctamente (run_id=%s).",
                    fastapi_app.state.paquete.run_id,
                )
            except FileNotFoundError as exc:
                fastapi_app.state.paquete = None
                _LOGGER.warning("API iniciada sin paquete de modelo cargado: %s", exc)
            yield
        finally:
            repositorio.cerrar()

    application = FastAPI(
        title="API de Clasificación de Riesgo de Ictus — Hospital F5",
        description=(
            "Servicio de inferencia para clasificar pacientes según historial clínico "
            "con persistencia de auditoría. Prototipo educativo (ADR-004)."
        ),
        version="0.2.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    application.state.paquete = None
    application.state.repositorio = None

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    def frontend() -> HTMLResponse:
        """Sirve la interfaz web clínica interactiva del Hospital F5."""
        return HTMLResponse(content=STATIC_INDEX_PATH.read_text(encoding="utf-8"))

    @application.get("/api/info", response_model=RootResponse, tags=["sistema"])
    def api_info() -> RootResponse:
        """Devuelve un resumen del servicio y los endpoints disponibles para la demo."""
        paquete: PaqueteModelo | None = getattr(application.state, "paquete", None)
        repositorio: RepositorioPredicciones | None = getattr(
            application.state, "repositorio", None
        )
        db_ok = repositorio.verificar_conexion() if repositorio is not None else False
        return RootResponse(
            service="API de Clasificación de Riesgo de Ictus — Hospital F5",
            version="0.2.0",
            status="ok" if paquete is not None else "degraded",
            model_loaded=paquete is not None,
            database_connected=db_ok,
            endpoints={
                "frontend": "/",
                "info": "/api/info",
                "docs": "/docs",
                "health": "/health",
                "predict": "/predict",
                "predictions": "/predictions",
            },
            clinical_disclaimer=_AVISO_CLINICO,
        )

    @application.get("/health", response_model=HealthResponse, tags=["sistema"])
    def health() -> HealthResponse:
        """Comprueba el estado del servicio, la base de datos y el paquete del modelo."""
        paquete: PaqueteModelo | None = getattr(application.state, "paquete", None)
        repositorio: RepositorioPredicciones | None = getattr(
            application.state, "repositorio", None
        )
        db_ok = repositorio.verificar_conexion() if repositorio is not None else False
        if paquete is None:
            return HealthResponse(
                status="degraded",
                model_loaded=False,
                database_connected=db_ok,
            )
        return HealthResponse(
            status="ok",
            model_loaded=True,
            database_connected=db_ok,
            model_type=paquete.model_type,
            run_id=paquete.run_id,
            decision_threshold=paquete.decision_threshold,
        )

    @application.post("/predict", response_model=PrediccionResponse, tags=["inferencia"])
    def predict(paciente: PacienteInput) -> PrediccionResponse:
        """Clasifica a un paciente a partir de sus variables clínicas y registra la predicción."""
        paquete: PaqueteModelo | None = getattr(application.state, "paquete", None)
        if paquete is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "El paquete del modelo no está cargado. "
                    "Ejecuta 'python -m src.train' para generarlo en modelos/."
                ),
            )
        respuesta = predecir_paciente(paquete, paciente)
        repositorio: RepositorioPredicciones | None = getattr(
            application.state, "repositorio", None
        )
        if repositorio is not None:
            registro_id = repositorio.guardar_prediccion(
                paciente.model_dump(),
                respuesta.model_dump(),
            )
            return respuesta.model_copy(update={"prediction_id": registro_id})
        return respuesta

    @application.get(
        "/predictions",
        response_model=list[RegistroPrediccionResponse],
        tags=["auditoria"],
    )
    def listar_predictions(
        limit: int = Query(default=20, ge=1, le=100, description="Máximo de registros a devolver"),
    ) -> list[RegistroPrediccionResponse]:
        """Devuelve el historial reciente de entradas anonimizadas y predicciones guardadas."""
        repositorio: RepositorioPredicciones | None = getattr(
            application.state, "repositorio", None
        )
        if repositorio is None:
            raise HTTPException(
                status_code=503,
                detail="La base de datos de predicciones no está inicializada.",
            )
        filas = repositorio.listar_predicciones(limit=limit)
        return [RegistroPrediccionResponse(**fila) for fila in filas]

    return application


app = crear_app()
