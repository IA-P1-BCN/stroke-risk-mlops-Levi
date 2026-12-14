"""Tests unitarios para el módulo de ajuste de hiperparámetros con Optuna."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest

from src.preprocesado import preparar_splits
from src.tuning import (
    ConfigTuning,
    ResultadoTuning,
    _calcular_score_objetivo,
    _construir_config_desde_trial,
    ejecutar_tuning_optuna,
    guardar_resultado_tuning,
)


def _crear_dataset_sintetico(n_muestras: int = 120, semilla: int = 42) -> pd.DataFrame:
    """Genera un DataFrame sintético compatible con el esquema de Stroke Dataset."""
    rng = np.random.default_rng(semilla)
    target = np.zeros(n_muestras, dtype=int)
    target[: max(12, n_muestras // 10)] = 1
    rng.shuffle(target)

    return pd.DataFrame(
        {
            "id": np.arange(1, n_muestras + 1),
            "gender": rng.choice(["Male", "Female"], size=n_muestras),
            "age": np.where(
                target == 1, rng.uniform(55, 82, n_muestras), rng.uniform(18, 65, n_muestras)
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


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_trials": 0},
        {"epochs": 0},
        {"patience": 0},
    ],
)
def test_config_tuning_invalida_lanza_error(kwargs: dict[str, int]) -> None:
    """Valida que parámetros inválidos en ConfigTuning lancen ValueError."""
    datos = preparar_splits(_crear_dataset_sintetico(), test_size=0.2, val_size=0.2, random_state=7)
    cfg = ConfigTuning(**kwargs)
    with pytest.raises(ValueError, match="debe ser al menos"):
        ejecutar_tuning_optuna(datos, cfg)


def test_ejecutar_tuning_optuna_y_guardar_json(tmp_path: Path) -> None:
    """Ejecuta 2 trials de Optuna y verifica estructura, métricas y serialización."""
    datos = preparar_splits(
        _crear_dataset_sintetico(), test_size=0.2, val_size=0.2, random_state=42
    )
    cfg = ConfigTuning(n_trials=2, epochs=3, patience=2, random_state=42)
    res = ejecutar_tuning_optuna(datos, cfg, study_name="test-study")

    assert isinstance(res, ResultadoTuning)
    assert res.study_name == "test-study"
    assert len(res.trials) == 2
    assert res.mejor_trial in res.trials
    assert res.mejor_config.capas_ocultas == res.mejor_trial.capas_ocultas
    assert 0.0 < res.mejor_trial.umbral_optimo < 1.0

    destino = guardar_resultado_tuning(res, tmp_path / "tuning.json")
    assert destino.is_file()
    cargado = json.loads(destino.read_text(encoding="utf-8"))
    assert cargado["n_trials"] == 2
    assert cargado["mejor_trial"]["trial_number"] == res.mejor_trial.trial_number


def test_construir_config_tres_capas_y_penalizacion_precision() -> None:
    """Cubre la construcción de 3 capas con FixedTrial y la penalización de precisión."""
    cfg_tuning = ConfigTuning(n_trials=1, epochs=5, patience=2, precision_minima=0.15)
    fixed_trial = optuna.trial.FixedTrial(
        {
            "n_capas": 3,
            "unidades_l1": 64,
            "unidades_l2": 16,
            "unidades_l3": 8,
            "dropout_rate": 0.4,
            "l2_reg": 1e-3,
            "learning_rate": 1e-3,
            "batch_size": 32,
            "usar_class_weight": False,
        }
    )
    cfg_red, params = _construir_config_desde_trial(fixed_trial, cfg_tuning)
    assert cfg_red.capas_ocultas == (64, 16, 8)
    assert params["n_capas"] == 3

    score_sin_penalizacion = _calcular_score_objetivo(0.70, 0.20, 0.03, cfg_tuning)
    score_baja_prec = _calcular_score_objetivo(0.70, 0.10, 0.09, cfg_tuning)
    assert score_sin_penalizacion == pytest.approx(0.70)
    assert score_baja_prec < 0.35
