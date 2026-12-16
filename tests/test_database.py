"""Tests unitarios y de integración para la persistencia en base de datos."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api.app import crear_app
from api.database import RepositorioPredicciones, normalizar_database_url
from tests.test_api import _crear_paquete_sklearn_temporal, _payload_valido


def test_normalizar_database_url_postgres_y_sqlite(tmp_path: Path) -> None:
    """Fuerza el driver psycopg en URLs PostgreSQL y crea directorios para rutas SQLite."""
    esperado = "postgresql+psycopg://user:pass@host:5432/db"
    assert normalizar_database_url("postgres://user:pass@host:5432/db") == esperado
    assert normalizar_database_url("postgresql://user:pass@host:5432/db") == esperado
    assert normalizar_database_url(esperado) == esperado
    sub_db = tmp_path / "anidado" / "auditoria.db"
    url_sqlite = f"sqlite:///{sub_db.as_posix()}"
    assert normalizar_database_url(url_sqlite) == url_sqlite
    assert sub_db.parent.is_dir()


def test_repositorio_persiste_entre_instancias(tmp_path: Path) -> None:
    """Los registros guardados permanecen en disco al reabrir el repositorio."""
    db_path = tmp_path / "persistencia.db"
    db_url = f"sqlite:///{db_path.as_posix()}"

    repo_1 = RepositorioPredicciones(db_url)
    repo_1.inicializar()
    assert repo_1.verificar_conexion() is True

    paciente = _payload_valido()
    resultado = {
        "stroke_prediction": 1,
        "stroke_probability": 0.72,
        "decision_threshold": 0.45,
        "risk_level": "alto",
        "model_run_id": "run-db-1",
    }
    registro_id = repo_1.guardar_prediccion(paciente, resultado)
    assert registro_id == 1
    repo_1.cerrar()

    repo_2 = RepositorioPredicciones(db_url)
    filas = repo_2.listar_predicciones(limit=10)
    repo_2.cerrar()

    assert len(filas) == 1
    assert filas[0]["id"] == 1
    assert filas[0]["age"] == 67.0
    assert filas[0]["Residence_type"] == "Urban"
    assert filas[0]["stroke_prediction"] == 1
    assert filas[0]["model_run_id"] == "run-db-1"


def test_api_persiste_y_lista_predicciones_en_orden_descendente(tmp_path: Path) -> None:
    """Verifica /health (database_connected), POST /predict y GET /predictions."""
    modelos_dir = tmp_path / "modelos"
    _crear_paquete_sklearn_temporal(modelos_dir)
    db_url = f"sqlite:///{(tmp_path / 'api_preds.db').as_posix()}"

    app = crear_app(modelos_dir=modelos_dir, database_url=db_url)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["database_connected"] is True

        p1 = _payload_valido()
        p2 = _payload_valido()
        p2["age"] = 33.0
        p2["bmi"] = None

        r1 = client.post("/predict", json=p1)
        r2 = client.post("/predict", json=p2)
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r1.json()["prediction_id"] == 1
        assert r2.json()["prediction_id"] == 2

        listado = client.get("/predictions?limit=5")
        assert listado.status_code == 200
        datos = listado.json()
        assert len(datos) == 2
        assert datos[0]["id"] == 2
        assert datos[0]["age"] == 33.0
        assert datos[0]["bmi"] is None
        assert datos[1]["id"] == 1
        assert datos[1]["age"] == 67.0

        assert client.get("/predictions?limit=0").status_code == 422
        assert client.get("/predictions?limit=101").status_code == 422


def test_api_con_sqlite_en_memoria_persiste_y_lista(tmp_path: Path) -> None:
    """Con ``sqlite:///:memory:`` las tablas creadas en el arranque siguen disponibles."""
    modelos_dir = tmp_path / "modelos"
    _crear_paquete_sklearn_temporal(modelos_dir)
    app = crear_app(modelos_dir, database_url="sqlite:///:memory:")

    with TestClient(app) as client:
        resp = client.post("/predict", json=_payload_valido())
        assert resp.status_code == 200
        assert resp.json()["prediction_id"] == 1

        listado = client.get("/predictions")
        assert listado.status_code == 200
        assert len(listado.json()) == 1
        assert client.get("/health").json()["database_connected"] is True


def test_repositorio_postgresql_usa_driver_psycopg_instalado() -> None:
    """Con una URL de Render se crea el motor con psycopg (v3), sin llegar a conectar."""
    repo = RepositorioPredicciones("postgres://user:pass@localhost:5432/db")
    try:
        assert repo.engine.dialect.driver == "psycopg"
    finally:
        repo.cerrar()
