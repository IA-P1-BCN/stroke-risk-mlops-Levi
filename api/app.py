"""API FastAPI para servir el modelo de clasificación de riesgo de ictus."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from tensorflow import keras

from src.preprocesado import limpiar_dataframe

DEFAULT_MODELOS_DIR = Path(os.getenv("MODELOS_DIR", "modelos"))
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

    gender: str = Field(..., min_length=1, description="Género del paciente")
    age: float = Field(..., ge=0.0, le=120.0, description="Edad en años")
    hypertension: int = Field(..., ge=0, le=1, description="1 si tiene hipertensión, 0 si no")
    heart_disease: int = Field(..., ge=0, le=1, description="1 si tiene cardiopatía, 0 si no")
    ever_married: str = Field(..., min_length=1, description="Estado civil (Yes/No)")
    work_type: str = Field(..., min_length=1, description="Tipo de ocupación")
    Residence_type: str = Field(..., min_length=1, description="Tipo de residencia (Urban/Rural)")
    avg_glucose_level: float = Field(..., gt=0.0, description="Nivel medio de glucosa")
    bmi: float | None = Field(default=None, gt=0.0, description="Índice de masa corporal")
    smoking_status: str = Field(..., min_length=1, description="Hábito tabáquico")


class HealthResponse(BaseModel):
    """Respuesta del endpoint de salud del servicio."""

    status: str
    model_loaded: bool
    model_type: str | None = None
    run_id: str | None = None
    decision_threshold: float | None = None


class PrediccionResponse(BaseModel):
    """Respuesta del endpoint de predicción clínica."""

    stroke_prediction: int
    stroke_probability: float
    decision_threshold: float
    risk_level: str
    model_run_id: str
    clinical_disclaimer: str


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


def crear_app(modelos_dir: str | Path | None = None) -> FastAPI:
    """Construye la aplicación FastAPI cargando el paquete del modelo en el arranque."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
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

    application = FastAPI(
        title="API de Clasificación de Riesgo de Ictus — Hospital F5",
        description=(
            "Servicio local de inferencia para clasificar pacientes según historial clínico. "
            "Prototipo educativo (ADR-004)."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.paquete = None

    @application.get("/health", response_model=HealthResponse, tags=["sistema"])
    def health() -> HealthResponse:
        """Comprueba el estado del servicio y si el paquete del modelo está cargado."""
        paquete: PaqueteModelo | None = getattr(application.state, "paquete", None)
        if paquete is None:
            return HealthResponse(status="degraded", model_loaded=False)
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_type=paquete.model_type,
            run_id=paquete.run_id,
            decision_threshold=paquete.decision_threshold,
        )

    @application.post("/predict", response_model=PrediccionResponse, tags=["inferencia"])
    def predict(paciente: PacienteInput) -> PrediccionResponse:
        """Clasifica a un paciente a partir de sus variables clínicas."""
        paquete: PaqueteModelo | None = getattr(application.state, "paquete", None)
        if paquete is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "El paquete del modelo no está cargado. "
                    "Ejecuta 'python -m src.train' para generarlo en modelos/."
                ),
            )
        return predecir_paciente(paquete, paciente)

    return application


app = crear_app()
