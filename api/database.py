"""Módulo de persistencia en base de datos para auditoría clínica de predicciones."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String, create_engine, desc, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool

DEFAULT_DATABASE_URL = "sqlite:///./predictions.db"


def normalizar_database_url(url: str) -> str:
    """Normaliza URLs PostgreSQL de Render y asegura directorios locales para SQLite.

    Render entrega ``postgres://`` o ``postgresql://``; SQLAlchemy usaría por defecto el
    driver ``psycopg2``, que no se instala. Se fuerza el driver ``psycopg`` (v3) incluido
    en ``requirements*.txt``. Una URL con driver explícito (``postgresql+...``) se respeta.
    """
    limpia = url.strip()
    for prefijo in ("postgres://", "postgresql://"):
        if limpia.startswith(prefijo):
            return "postgresql+psycopg://" + limpia.removeprefix(prefijo)

    if limpia.startswith("sqlite:///") and not limpia.startswith("sqlite:///:memory:"):
        ruta_texto = limpia.removeprefix("sqlite:///")
        ruta = Path(ruta_texto)
        if str(ruta.parent) not in ("", "."):
            ruta.parent.mkdir(parents=True, exist_ok=True)
    return limpia


def es_sqlite_en_memoria(url: str) -> bool:
    """Indica si la URL apunta a una base de datos SQLite en memoria."""
    limpia = url.strip()
    return limpia in ("sqlite://", "sqlite:///:memory:") or limpia.startswith("sqlite:///:memory:?")


class Base(DeclarativeBase):
    """Clase base declarativa de SQLAlchemy para los modelos de la API."""


class RegistroPrediccion(Base):
    """Registro anonimizado de cada petición de inferencia y su predicción."""

    __tablename__ = "predicciones"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )
    gender: Mapped[str] = mapped_column(String(32), nullable=False)
    age: Mapped[float] = mapped_column(Float, nullable=False)
    hypertension: Mapped[int] = mapped_column(Integer, nullable=False)
    heart_disease: Mapped[int] = mapped_column(Integer, nullable=False)
    ever_married: Mapped[str] = mapped_column(String(16), nullable=False)
    work_type: Mapped[str] = mapped_column(String(64), nullable=False)
    residence_type: Mapped[str] = mapped_column(String(32), nullable=False)
    avg_glucose_level: Mapped[float] = mapped_column(Float, nullable=False)
    bmi: Mapped[float | None] = mapped_column(Float, nullable=True)
    smoking_status: Mapped[str] = mapped_column(String(64), nullable=False)
    stroke_prediction: Mapped[int] = mapped_column(Integer, nullable=False)
    stroke_probability: Mapped[float] = mapped_column(Float, nullable=False)
    decision_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(16), nullable=False)
    model_run_id: Mapped[str] = mapped_column(String(64), nullable=False)

    def to_dict(self) -> dict[str, Any]:
        """Serializa el registro ORM a un diccionario listo para la respuesta JSON."""
        return {
            "id": int(self.id),
            "created_at": self.created_at.isoformat(),
            "gender": str(self.gender),
            "age": float(self.age),
            "hypertension": int(self.hypertension),
            "heart_disease": int(self.heart_disease),
            "ever_married": str(self.ever_married),
            "work_type": str(self.work_type),
            "Residence_type": str(self.residence_type),
            "avg_glucose_level": float(self.avg_glucose_level),
            "bmi": float(self.bmi) if self.bmi is not None else None,
            "smoking_status": str(self.smoking_status),
            "stroke_prediction": int(self.stroke_prediction),
            "stroke_probability": float(self.stroke_probability),
            "decision_threshold": float(self.decision_threshold),
            "risk_level": str(self.risk_level),
            "model_run_id": str(self.model_run_id),
        }


class RepositorioPredicciones:
    """Repositorio SQLAlchemy (SQLite o PostgreSQL) para guardar y consultar predicciones."""

    def __init__(self, database_url: str = DEFAULT_DATABASE_URL) -> None:
        self.database_url = normalizar_database_url(database_url)
        connect_args: dict[str, Any] = (
            {"check_same_thread": False} if self.database_url.startswith("sqlite") else {}
        )
        engine_kwargs: dict[str, Any] = {}
        if es_sqlite_en_memoria(self.database_url):
            # Una BD SQLite en memoria vive solo mientras dura su conexión: se comparte una
            # única conexión entre hilos para que las tablas creadas en el arranque persistan.
            engine_kwargs["poolclass"] = StaticPool
        self.engine: Engine = create_engine(
            self.database_url,
            connect_args=connect_args,
            future=True,
            **engine_kwargs,
        )

    def inicializar(self) -> None:
        """Crea las tablas definidas si aún no existen."""
        Base.metadata.create_all(self.engine)

    def verificar_conexion(self) -> bool:
        """Comprueba conectividad básica ejecutando ``SELECT 1``."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception:
            return False
        else:
            return True

    def guardar_prediccion(
        self,
        paciente_data: dict[str, Any],
        resultado: dict[str, Any],
    ) -> int:
        """Inserta una entrada clínica anonimizada junto con su predicción y devuelve su ``id``."""
        registro = RegistroPrediccion(
            gender=str(paciente_data["gender"]),
            age=float(paciente_data["age"]),
            hypertension=int(paciente_data["hypertension"]),
            heart_disease=int(paciente_data["heart_disease"]),
            ever_married=str(paciente_data["ever_married"]),
            work_type=str(paciente_data["work_type"]),
            residence_type=str(paciente_data["Residence_type"]),
            avg_glucose_level=float(paciente_data["avg_glucose_level"]),
            bmi=float(paciente_data["bmi"]) if paciente_data.get("bmi") is not None else None,
            smoking_status=str(paciente_data["smoking_status"]),
            stroke_prediction=int(resultado["stroke_prediction"]),
            stroke_probability=float(resultado["stroke_probability"]),
            decision_threshold=float(resultado["decision_threshold"]),
            risk_level=str(resultado["risk_level"]),
            model_run_id=str(resultado["model_run_id"]),
        )
        with Session(self.engine) as session:
            session.add(registro)
            session.commit()
            session.refresh(registro)
            return int(registro.id)

    def listar_predicciones(self, limit: int = 20) -> list[dict[str, Any]]:
        """Devuelve los últimos ``limit`` registros ordenados del más reciente al más antiguo."""
        stmt = select(RegistroPrediccion).order_by(desc(RegistroPrediccion.id)).limit(limit)
        with Session(self.engine) as session:
            filas = session.scalars(stmt).all()
            return [fila.to_dict() for fila in filas]

    def cerrar(self) -> None:
        """Libera el pool de conexiones del motor SQLAlchemy."""
        self.engine.dispose()
