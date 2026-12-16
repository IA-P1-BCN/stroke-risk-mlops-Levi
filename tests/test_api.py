"""Tests unitarios para los endpoints FastAPI (/health y /predict)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from api.app import cargar_paquete_modelo, crear_app
from src.preprocesado import crear_preprocesador, guardar_preprocesador, limpiar_dataframe


def _payload_valido() -> dict[str, object]:
    """Devuelve un payload clínico válido para /predict."""
    return {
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


def _crear_paquete_sklearn_temporal(modelos_dir: Path) -> None:
    """Genera un paquete sklearn válido en ``modelos_dir`` para testear la API."""
    modelos_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        [
            _payload_valido(),
            {
                "gender": "Female",
                "age": 25.0,
                "hypertension": 0,
                "heart_disease": 0,
                "ever_married": "No",
                "work_type": "Private",
                "Residence_type": "Rural",
                "avg_glucose_level": 85.0,
                "bmi": 22.0,
                "smoking_status": "never smoked",
            },
            {
                "gender": "Male",
                "age": 75.0,
                "hypertension": 1,
                "heart_disease": 1,
                "ever_married": "Yes",
                "work_type": "Self-employed",
                "Residence_type": "Urban",
                "avg_glucose_level": 210.0,
                "bmi": 32.0,
                "smoking_status": "smokes",
            },
            {
                "gender": "Female",
                "age": 31.0,
                "hypertension": 0,
                "heart_disease": 0,
                "ever_married": "No",
                "work_type": "Govt_job",
                "Residence_type": "Rural",
                "avg_glucose_level": 92.0,
                "bmi": 24.5,
                "smoking_status": "Unknown",
            },
        ]
    )
    y = np.array([1, 0, 1, 0])
    prep = crear_preprocesador()
    X_proc = prep.fit_transform(limpiar_dataframe(df))
    clf = LogisticRegression(random_state=42)
    clf.fit(X_proc, y)

    joblib.dump(clf, modelos_dir / "modelo_final.joblib")
    guardar_preprocesador(prep, modelos_dir / "preprocesador.joblib")
    config = {
        "run_id": "run-test-123",
        "model_type": "baseline_sklearn",
        "model_filename": "modelo_final.joblib",
        "preprocessor_filename": "preprocesador.joblib",
        "decision_threshold": 0.45,
    }
    (modelos_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")


def test_api_sin_modelo_devuelve_degraded_y_503(tmp_path: Path) -> None:
    """Si falta el paquete en modelos/, /health informa degraded y /predict devuelve 503."""
    app = crear_app(tmp_path / "inexistente")
    with TestClient(app) as client:
        resp_root = client.get("/")
        assert resp_root.status_code == 200
        assert "text/html" in resp_root.headers["content-type"]
        assert "Hospital F5" in resp_root.text
        assert "ADR-004" in resp_root.text
        assert "stroke-risk-mlops-levi.onrender.com" in resp_root.text

        resp_cors = client.get("/health", headers={"Origin": "null"})
        assert resp_cors.status_code == 200
        assert resp_cors.headers.get("access-control-allow-origin") == "*"

        resp_info = client.get("/api/info")
        assert resp_info.status_code == 200
        info = resp_info.json()
        assert info["status"] == "degraded"
        assert info["model_loaded"] is False
        assert info["endpoints"]["docs"] == "/docs"

        resp_health = client.get("/health")
        assert resp_health.status_code == 200
        body = resp_health.json()
        assert body["status"] == "degraded"
        assert body["model_loaded"] is False

        resp_predict = client.post("/predict", json=_payload_valido())
        assert resp_predict.status_code == 503


def test_api_health_y_predict_con_paquete_valido(tmp_path: Path) -> None:
    """Verifica /health ok y /predict válido (incluyendo bmi nulo)."""
    modelos_dir = tmp_path / "modelos"
    _crear_paquete_sklearn_temporal(modelos_dir)
    app = crear_app(modelos_dir)

    with TestClient(app) as client:
        resp_root = client.get("/")
        assert resp_root.status_code == 200
        assert "text/html" in resp_root.headers["content-type"]
        assert "Hospital F5" in resp_root.text

        resp_info = client.get("/api/info")
        assert resp_info.status_code == 200
        info = resp_info.json()
        assert info["status"] == "ok"
        assert info["model_loaded"] is True
        assert info["endpoints"]["frontend"] == "/"
        assert info["endpoints"]["docs"] == "/docs"

        resp_health = client.get("/health")
        assert resp_health.status_code == 200
        health = resp_health.json()
        assert health["status"] == "ok"
        assert health["model_loaded"] is True
        assert health["run_id"] == "run-test-123"
        assert health["decision_threshold"] == 0.45

        resp_predict = client.post("/predict", json=_payload_valido())
        assert resp_predict.status_code == 200
        pred = resp_predict.json()
        assert pred["stroke_prediction"] in (0, 1)
        assert 0.0 <= pred["stroke_probability"] <= 1.0
        assert pred["decision_threshold"] == 0.45
        assert pred["risk_level"] in ("alto", "bajo")
        assert pred["model_run_id"] == "run-test-123"
        assert "ADR-004" in pred["clinical_disclaimer"]

        payload_sin_bmi = _payload_valido()
        payload_sin_bmi["bmi"] = None
        resp_sin_bmi = client.post("/predict", json=payload_sin_bmi)
        assert resp_sin_bmi.status_code == 200


def test_api_predict_rechaza_entrada_invalida(tmp_path: Path) -> None:
    """Valida que Pydantic rechace valores fuera de rango con HTTP 422."""
    modelos_dir = tmp_path / "modelos"
    _crear_paquete_sklearn_temporal(modelos_dir)
    app = crear_app(modelos_dir)

    with TestClient(app) as client:
        invalido = _payload_valido()
        invalido["age"] = -5.0
        resp = client.post("/predict", json=invalido)
        assert resp.status_code == 422


@pytest.mark.parametrize(
    ("campo", "valor"),
    [
        ("gender", "hombre"),
        ("ever_married", "si"),
        ("work_type", "Never_worked"),
        ("Residence_type", "urban"),
        ("smoking_status", "fuma"),
    ],
)
def test_api_predict_rechaza_categoria_desconocida(tmp_path: Path, campo: str, valor: str) -> None:
    """Una categoría no vista en entrenamiento se rechaza con 422 en lugar de ignorarse."""
    modelos_dir = tmp_path / "modelos"
    _crear_paquete_sklearn_temporal(modelos_dir)
    app = crear_app(modelos_dir)

    with TestClient(app) as client:
        invalido = _payload_valido()
        invalido[campo] = valor
        resp = client.post("/predict", json=invalido)
        assert resp.status_code == 422


def test_cargar_paquete_modelo_falla_si_falta_preprocesador_o_modelo(tmp_path: Path) -> None:
    """Valida FileNotFoundError cuando falta el preprocesador o el fichero del modelo."""
    modelos_dir = tmp_path / "modelos"
    modelos_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "run_id": "run-test-err",
        "model_type": "keras_mlp",
        "model_filename": "modelo_final.keras",
        "preprocessor_filename": "preprocesador.joblib",
        "decision_threshold": 0.11,
    }
    (modelos_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="preprocesador"):
        cargar_paquete_modelo(modelos_dir)

    prep = crear_preprocesador()
    df_min = pd.DataFrame([_payload_valido()])
    prep.fit(limpiar_dataframe(df_min))
    guardar_preprocesador(prep, modelos_dir / "preprocesador.joblib")

    with pytest.raises(FileNotFoundError, match="modelo"):
        cargar_paquete_modelo(modelos_dir)


def test_api_integracion_con_paquete_keras_real(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verifica /health, /predict y persistencia en /predictions con el paquete Keras real."""
    modelos_reales = Path(__file__).resolve().parent.parent / "modelos"
    monkeypatch.setenv("MODELOS_DIR", str(modelos_reales))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'test_real.db').as_posix()}")
    app = crear_app()

    with TestClient(app) as client:
        resp_root = client.get("/")
        assert resp_root.status_code == 200
        assert "text/html" in resp_root.headers["content-type"]
        assert "Hospital F5" in resp_root.text

        resp_info = client.get("/api/info")
        assert resp_info.status_code == 200
        info = resp_info.json()
        assert info["status"] == "ok"
        assert info["model_loaded"] is True
        assert info["endpoints"]["frontend"] == "/"
        assert info["endpoints"]["docs"] == "/docs"

        resp_health = client.get("/health")
        assert resp_health.status_code == 200
        health = resp_health.json()
        assert health["status"] == "ok"
        assert health["model_loaded"] is True
        assert health["database_connected"] is True
        assert health["model_type"] == "keras_mlp"
        assert health["run_id"] == "d554c96403374125ab84c1ab0c27331e"

        resp_predict = client.post("/predict", json=_payload_valido())
        assert resp_predict.status_code == 200
        pred = resp_predict.json()
        assert isinstance(pred["prediction_id"], int)
        assert pred["stroke_prediction"] in (0, 1)
        assert 0.0 <= pred["stroke_probability"] <= 1.0
        assert pred["model_run_id"] == "d554c96403374125ab84c1ab0c27331e"

        payload_sin_bmi = _payload_valido()
        payload_sin_bmi["bmi"] = None
        resp_sin_bmi = client.post("/predict", json=payload_sin_bmi)
        assert resp_sin_bmi.status_code == 200
        assert isinstance(resp_sin_bmi.json()["prediction_id"], int)

        resp_hist = client.get("/predictions")
        assert resp_hist.status_code == 200
        historial = resp_hist.json()
        assert len(historial) == 2
        assert historial[0]["bmi"] is None
        assert historial[1]["bmi"] == 36.6
