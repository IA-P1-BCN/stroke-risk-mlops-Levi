"""Búsqueda de hiperparámetros con Optuna y control de overfitting para la red Keras."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import optuna
from tensorflow import keras

from src.metricas import (
    DEFAULT_PRECISION_MINIMA,
    UMBRAL_ALERTA_BRECHA,
    calcular_brecha_generalizacion,
    calcular_metricas,
    optimizar_umbral,
)
from src.preprocesado import DatosPreparados
from src.red_neuronal import (
    ConfigRedNeuronal,
    calcular_class_weights,
    construir_red_densa,
)

DEFAULT_TUNING_PATH = Path("modelos/tuning_optuna.json")

_LOGGER = logging.getLogger(__name__)

_MIN_TRIALS = 1
_MIN_EPOCHS = 1
_MIN_PATIENCE = 1
_FACTOR_PENALIZACION_PRECISION = 0.5
_DOS_CAPAS = 2
_TRES_CAPAS = 3


@dataclass(frozen=True)
class ConfigTuning:
    """Configuración inmutable de la búsqueda de hiperparámetros con Optuna."""

    n_trials: int = 10
    epochs: int = 40
    patience: int = 8
    random_state: int = 42
    precision_minima: float = DEFAULT_PRECISION_MINIMA
    penalizacion_overfitting: float = 0.25


@dataclass(frozen=True)
class TrialTuning:
    """Resumen inmutable de un trial evaluado durante el tuning con Optuna."""

    trial_number: int
    params: dict[str, Any]
    capas_ocultas: tuple[int, ...]
    val_recall: float
    val_precision: float
    val_f1: float
    val_auc_roc: float
    train_recall: float
    train_auc_roc: float
    brecha_recall: float
    brecha_auc_roc: float
    alerta_overfitting: bool
    umbral_optimo: float
    epocas_entrenadas: int
    score_objetivo: float

    def to_dict(self) -> dict[str, Any]:
        """Serializa el trial a un diccionario compatible con JSON."""
        return {
            "trial_number": int(self.trial_number),
            "params": dict(self.params),
            "capas_ocultas": [int(u) for u in self.capas_ocultas],
            "val_recall": float(self.val_recall),
            "val_precision": float(self.val_precision),
            "val_f1": float(self.val_f1),
            "val_auc_roc": float(self.val_auc_roc),
            "train_recall": float(self.train_recall),
            "train_auc_roc": float(self.train_auc_roc),
            "brecha_recall": float(self.brecha_recall),
            "brecha_auc_roc": float(self.brecha_auc_roc),
            "alerta_overfitting": bool(self.alerta_overfitting),
            "umbral_optimo": float(self.umbral_optimo),
            "epocas_entrenadas": int(self.epocas_entrenadas),
            "score_objetivo": float(self.score_objetivo),
        }


@dataclass(frozen=True)
class ResultadoTuning:
    """Resultado completo de la optimización de hiperparámetros con Optuna."""

    study_name: str
    mejor_config: ConfigRedNeuronal
    mejor_trial: TrialTuning
    trials: list[TrialTuning]

    def to_dict(self) -> dict[str, Any]:
        """Serializa el estudio de Optuna a formato JSON."""
        return {
            "study_name": self.study_name,
            "n_trials": len(self.trials),
            "mejor_trial": self.mejor_trial.to_dict(),
            "trials": [trial.to_dict() for trial in self.trials],
        }


def _validar_config_tuning(cfg: ConfigTuning) -> None:
    """Valida los parámetros de configuración de Optuna."""
    if cfg.n_trials < _MIN_TRIALS:
        raise ValueError(f"n_trials debe ser al menos {_MIN_TRIALS}; recibido {cfg.n_trials}.")
    if cfg.epochs < _MIN_EPOCHS:
        raise ValueError(f"epochs debe ser al menos {_MIN_EPOCHS}; recibido {cfg.epochs}.")
    if cfg.patience < _MIN_PATIENCE:
        raise ValueError(f"patience debe ser al menos {_MIN_PATIENCE}; recibido {cfg.patience}.")


def _construir_config_desde_trial(
    trial: optuna.Trial,
    cfg_tuning: ConfigTuning,
) -> tuple[ConfigRedNeuronal, dict[str, Any]]:
    """Muestrea hiperparámetros de un trial de Optuna y construye ``ConfigRedNeuronal``."""
    n_capas = int(trial.suggest_int("n_capas", 1, _TRES_CAPAS))
    unidades_l1 = int(trial.suggest_categorical("unidades_l1", [16, 32, 64]))
    capas: list[int] = [unidades_l1]
    if n_capas >= _DOS_CAPAS:
        capas.append(int(trial.suggest_categorical("unidades_l2", [8, 16, 32])))
    if n_capas == _TRES_CAPAS:
        capas.append(int(trial.suggest_categorical("unidades_l3", [8, 16])))

    dropout_rate = float(trial.suggest_float("dropout_rate", 0.1, 0.5, step=0.1))
    l2_reg = float(trial.suggest_float("l2_reg", 1e-4, 1e-2, log=True))
    learning_rate = float(trial.suggest_float("learning_rate", 3e-4, 3e-3, log=True))
    batch_size = int(trial.suggest_categorical("batch_size", [16, 32, 64]))
    usar_class_weight = bool(trial.suggest_categorical("usar_class_weight", [True, False]))

    cfg = ConfigRedNeuronal(
        capas_ocultas=tuple(capas),
        dropout_rate=dropout_rate,
        l2_reg=l2_reg,
        learning_rate=learning_rate,
        epochs=cfg_tuning.epochs,
        batch_size=batch_size,
        patience=cfg_tuning.patience,
        usar_class_weight=usar_class_weight,
        random_state=cfg_tuning.random_state,
        precision_minima=cfg_tuning.precision_minima,
    )
    return cfg, dict(trial.params)


def _calcular_score_objetivo(
    val_recall: float,
    val_precision: float,
    brecha_recall: float,
    cfg_tuning: ConfigTuning,
) -> float:
    """Calcula el score a maximizar: prioriza recall sujeto a precisión mínima y baja brecha."""
    base = (
        val_recall
        if val_precision >= cfg_tuning.precision_minima
        else val_recall * _FACTOR_PENALIZACION_PRECISION
    )
    exceso_brecha = max(0.0, abs(brecha_recall) - UMBRAL_ALERTA_BRECHA)
    return float(base - cfg_tuning.penalizacion_overfitting * exceso_brecha)


def ejecutar_tuning_optuna(
    datos: DatosPreparados,
    config_tuning: ConfigTuning | None = None,
    *,
    study_name: str = "ictus-keras-optuna",
) -> ResultadoTuning:
    """Ejecuta una búsqueda de hiperparámetros con Optuna sobre ``train`` y ``val``."""
    cfg_tuning = config_tuning if config_tuning is not None else ConfigTuning()
    _validar_config_tuning(cfg_tuning)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=cfg_tuning.random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler, study_name=study_name)

    trials_registrados: list[TrialTuning] = []
    configs_por_trial: dict[int, ConfigRedNeuronal] = {}
    class_weight_cache = calcular_class_weights(datos.y_train)

    def objective(trial: optuna.Trial) -> float:
        keras.utils.set_random_seed(cfg_tuning.random_state + trial.number)
        cfg_red, params = _construir_config_desde_trial(trial, cfg_tuning)
        modelo = construir_red_densa(int(datos.X_train.shape[1]), cfg_red)

        early_stopping = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=cfg_red.patience,
            restore_best_weights=True,
        )
        cw = class_weight_cache if cfg_red.usar_class_weight else None
        history = modelo.fit(
            datos.X_train,
            datos.y_train,
            validation_data=(datos.X_val, datos.y_val),
            epochs=cfg_red.epochs,
            batch_size=cfg_red.batch_size,
            class_weight=cw,
            callbacks=[early_stopping],
            verbose=0,
        )

        epocas_entrenadas = len(history.history.get("loss", []))
        y_proba_train = np.asarray(
            modelo.predict(datos.X_train, verbose=0), dtype=np.float64
        ).ravel()
        y_proba_val = np.asarray(modelo.predict(datos.X_val, verbose=0), dtype=np.float64).ravel()

        umbral_opt, metricas_val = optimizar_umbral(
            datos.y_val,
            y_proba_val,
            precision_minima=cfg_tuning.precision_minima,
        )
        metricas_train = calcular_metricas(
            datos.y_train,
            y_proba_train,
            umbral=umbral_opt,
        )
        brecha = calcular_brecha_generalizacion(metricas_train, metricas_val)
        brecha_recall = float(brecha["brecha_recall"])
        brecha_auc_roc = float(brecha["brecha_auc_roc"])
        score = _calcular_score_objetivo(
            metricas_val.recall,
            metricas_val.precision,
            brecha_recall,
            cfg_tuning,
        )

        resumen = TrialTuning(
            trial_number=trial.number,
            params=params,
            capas_ocultas=cfg_red.capas_ocultas,
            val_recall=metricas_val.recall,
            val_precision=metricas_val.precision,
            val_f1=metricas_val.f1,
            val_auc_roc=metricas_val.auc_roc,
            train_recall=metricas_train.recall,
            train_auc_roc=metricas_train.auc_roc,
            brecha_recall=brecha_recall,
            brecha_auc_roc=brecha_auc_roc,
            alerta_overfitting=bool(brecha["alerta_overfitting"]),
            umbral_optimo=float(umbral_opt),
            epocas_entrenadas=epocas_entrenadas,
            score_objetivo=score,
        )
        trials_registrados.append(resumen)
        configs_por_trial[trial.number] = cfg_red
        keras.backend.clear_session()
        return score

    study.optimize(objective, n_trials=cfg_tuning.n_trials)

    best_num = int(study.best_trial.number)
    mejor_trial = next(t for t in trials_registrados if t.trial_number == best_num)
    mejor_config = configs_por_trial[best_num]
    _LOGGER.info(
        "Optuna completado (%d trials). Mejor trial #%d: val_recall=%.4f, "
        "val_precision=%.4f, val_auc_roc=%.4f, brecha_recall=%.4f",
        len(trials_registrados),
        mejor_trial.trial_number,
        mejor_trial.val_recall,
        mejor_trial.val_precision,
        mejor_trial.val_auc_roc,
        mejor_trial.brecha_recall,
    )
    return ResultadoTuning(
        study_name=study_name,
        mejor_config=mejor_config,
        mejor_trial=mejor_trial,
        trials=trials_registrados,
    )


def guardar_resultado_tuning(
    resultado: ResultadoTuning,
    ruta: str | Path = DEFAULT_TUNING_PATH,
) -> Path:
    """Guarda el resumen de todos los trials de Optuna en formato JSON."""
    destino = Path(ruta)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(
        json.dumps(resultado.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return destino
