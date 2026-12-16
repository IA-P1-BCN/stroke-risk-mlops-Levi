"""Tests unitarios para el pipeline MLflow, regla ADR-003 y evaluación única en test."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from src.metricas import MetricasClasificacion
from src.train import (
    CandidatoMLflow,
    ejecutar_pipeline_mlflow,
    seleccionar_mejor_candidato,
)
from src.tuning import ConfigTuning


def _crear_dataset_sintetico(n_muestras: int = 140, semilla: int = 42) -> pd.DataFrame:
    """Genera un DataFrame sintético compatible con el pipeline completo."""
    rng = np.random.default_rng(semilla)
    target = np.zeros(n_muestras, dtype=int)
    target[: max(18, n_muestras // 8)] = 1
    rng.shuffle(target)

    return pd.DataFrame(
        {
            "id": np.arange(1, n_muestras + 1),
            "gender": rng.choice(["Male", "Female"], size=n_muestras),
            "age": np.where(
                target == 1, rng.uniform(58, 84, n_muestras), rng.uniform(20, 62, n_muestras)
            ),
            "hypertension": rng.choice([0, 1], size=n_muestras, p=[0.85, 0.15]),
            "heart_disease": rng.choice([0, 1], size=n_muestras, p=[0.9, 0.1]),
            "ever_married": rng.choice(["Yes", "No"], size=n_muestras),
            "work_type": rng.choice(["Private", "Self-employed", "Govt_job"], size=n_muestras),
            "Residence_type": rng.choice(["Urban", "Rural"], size=n_muestras),
            "avg_glucose_level": rng.uniform(70, 220, size=n_muestras),
            "bmi": rng.uniform(19, 38, size=n_muestras),
            "smoking_status": rng.choice(
                ["never smoked", "formerly smoked", "smokes"], size=n_muestras
            ),
            "stroke": target,
        }
    )


def _candidato_dummy(
    name: str,
    *,
    val_recall: float,
    val_precision: float,
    val_auc: float,
    brecha_recall: float,
) -> CandidatoMLflow:
    """Construye un CandidatoMLflow sintético para probar la regla ADR-003."""
    alerta = abs(brecha_recall) > 0.05
    m_train = MetricasClasificacion(
        recall=min(1.0, val_recall + brecha_recall),
        precision=val_precision,
        f1=0.3,
        auc_roc=val_auc,
        umbral=0.5,
        tn=80,
        fp=10,
        fn=2,
        tp=8,
    )
    m_val = MetricasClasificacion(
        recall=val_recall,
        precision=val_precision,
        f1=0.3,
        auc_roc=val_auc,
        umbral=0.5,
        tn=80,
        fp=10,
        fn=2,
        tp=8,
    )
    return CandidatoMLflow(
        run_id=f"id-{name}",
        run_name=name,
        model_type="keras_mlp",
        imbalance_strategy="class_weight_y_umbral",
        decision_threshold=0.5,
        params={},
        metricas_train=m_train,
        metricas_val=m_val,
        brecha_val={
            "brecha_recall": brecha_recall,
            "brecha_auc_roc": 0.01,
            "alerta_overfitting": alerta,
        },
        modelo=None,
    )


def test_seleccionar_mejor_candidato_vacio_lanza_error() -> None:
    """La selección falla si no hay candidatos."""
    with pytest.raises(ValueError, match="vacía"):
        seleccionar_mejor_candidato([])


def test_seleccionar_mejor_candidato_aplica_adr003() -> None:
    """Verifica filtro de precisión, filtro de overfitting y desempate por AUC-ROC."""
    c_baja_prec = _candidato_dummy(
        "baja_prec", val_recall=0.95, val_precision=0.05, val_auc=0.80, brecha_recall=0.01
    )
    c_overfit = _candidato_dummy(
        "overfit", val_recall=0.90, val_precision=0.20, val_auc=0.85, brecha_recall=0.12
    )
    c_empate_bajo_auc = _candidato_dummy(
        "empate_low", val_recall=0.80, val_precision=0.20, val_auc=0.79, brecha_recall=0.02
    )
    c_ganador = _candidato_dummy(
        "ganador", val_recall=0.795, val_precision=0.22, val_auc=0.84, brecha_recall=0.02
    )
    c_extra = _candidato_dummy(
        "extra", val_recall=0.70, val_precision=0.25, val_auc=0.82, brecha_recall=0.01
    )

    elegido = seleccionar_mejor_candidato(
        [c_baja_prec, c_overfit, c_empate_bajo_auc, c_ganador, c_extra],
        precision_minima=0.15,
    )
    assert elegido.run_name == "ganador"


def test_ejecutar_pipeline_mlflow_end_to_end(tmp_path: Path) -> None:
    """Ejecuta los 5 runs en MLflow con Optuna anidado y verifica artefactos exportados."""
    df = _crear_dataset_sintetico()
    db_path = tmp_path / "mlflow_test.db"
    modelos_dir = tmp_path / "modelos"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"

    resultado = ejecutar_pipeline_mlflow(
        df,
        experiment_name="test-ictus",
        tracking_uri=tracking_uri,
        modelos_dir=modelos_dir,
        config_tuning=ConfigTuning(n_trials=2, epochs=2, patience=1, random_state=42),
        random_state=42,
    )

    assert len(resultado.candidatos) == 5
    assert (modelos_dir / "config.json").is_file()
    assert (modelos_dir / "preprocesador.joblib").is_file()
    assert (modelos_dir / "test_metricas.json").is_file()
    assert (modelos_dir / "mlflow_resumen.json").is_file()
    assert (modelos_dir / "tuning_optuna.json").is_file()

    cfg = json.loads((modelos_dir / "config.json").read_text(encoding="utf-8"))
    assert (modelos_dir / cfg["model_filename"]).is_file()
    assert cfg["run_id"] == resultado.ganador.run_id

    test_json = json.loads((modelos_dir / "test_metricas.json").read_text(encoding="utf-8"))
    assert len(test_json["importancia_variables"]) > 0

    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(experiment_names=["test-ictus"])
    # 5 runs principales + 2 runs anidados de Optuna = 7 runs
    assert len(runs) == 7


def test_leer_configuracion_entorno_usa_env_y_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``.env`` alimenta la configuración y el entorno real tiene prioridad sobre él."""
    from src.train import DEFAULT_EXPERIMENT_NAME, DEFAULT_MODELOS_DIR, leer_configuracion_entorno

    for var in ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_NAME", "MODELOS_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)

    # Sin .env ni variables: valores por defecto del proyecto.
    assert leer_configuracion_entorno() == {
        "tracking_uri": None,
        "experiment_name": DEFAULT_EXPERIMENT_NAME,
        "modelos_dir": DEFAULT_MODELOS_DIR,
    }

    (tmp_path / ".env").write_text(
        "MLFLOW_TRACKING_URI=sqlite:///otro.db\nMLFLOW_EXPERIMENT_NAME=desde-dotenv\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MODELOS_DIR", "artefactos")
    config = leer_configuracion_entorno()
    assert config["tracking_uri"] == "sqlite:///otro.db"
    assert config["experiment_name"] == "desde-dotenv"
    assert config["modelos_dir"] == Path("artefactos")
