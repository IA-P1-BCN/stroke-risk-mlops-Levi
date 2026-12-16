"""Pipeline reproducible de entrenamiento, registro en MLflow, selección y test único."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from tensorflow import keras

from src.metricas import (
    DEFAULT_PRECISION_MINIMA,
    MetricasClasificacion,
    calcular_brecha_generalizacion,
    calcular_metricas,
    optimizar_umbral,
)
from src.preprocesado import (
    DEFAULT_DATA_PATH,
    DatosPreparados,
    cargar_dataset,
    guardar_preprocesador,
    preparar_splits,
)
from src.red_neuronal import (
    ConfigRedNeuronal,
    calcular_class_weights,
    construir_red_densa,
)
from src.tuning import (
    ConfigTuning,
    ResultadoTuning,
    ejecutar_tuning_optuna,
    guardar_resultado_tuning,
)

DEFAULT_EXPERIMENT_NAME = "ictus-clasificacion"
DEFAULT_MODELOS_DIR = Path("modelos")
DEFAULT_TRACKING_DB = Path("mlflow.db")

_TOLERANCIA_EMPATE_RECALL = 0.01
_MIN_RUNS_ADR003 = 5

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CandidatoMLflow:
    """Resumen inmutable de un run candidato registrado en MLflow."""

    run_id: str
    run_name: str
    model_type: str
    imbalance_strategy: str
    decision_threshold: float
    params: dict[str, Any]
    metricas_train: MetricasClasificacion
    metricas_val: MetricasClasificacion
    brecha_val: dict[str, float | bool]
    modelo: Any

    @property
    def alerta_overfitting(self) -> bool:
        """Indica si la brecha train-val supera el umbral de 5 puntos."""
        return bool(self.brecha_val["alerta_overfitting"])

    def to_summary_dict(self) -> dict[str, Any]:
        """Serializa el candidato (sin el objeto modelo) para reportes JSON."""
        return {
            "run_id": self.run_id,
            "run_name": self.run_name,
            "model_type": self.model_type,
            "imbalance_strategy": self.imbalance_strategy,
            "decision_threshold": float(self.decision_threshold),
            "params": dict(self.params),
            "metricas_train": self.metricas_train.to_dict(),
            "metricas_val": self.metricas_val.to_dict(),
            "brecha_val": dict(self.brecha_val),
        }


@dataclass(frozen=True)
class ResultadoEntrenamiento:
    """Resultado completo del pipeline de entrenamiento Hito 3."""

    experiment_name: str
    candidatos: list[CandidatoMLflow]
    ganador: CandidatoMLflow
    metricas_test: MetricasClasificacion
    brecha_test: dict[str, float | bool]
    importancia_variables: list[dict[str, float | str]]
    modelos_dir: Path
    tuning: ResultadoTuning


def _predecir_probabilidades(modelo: Any, model_type: str, X: np.ndarray) -> np.ndarray:
    """Obtiene probabilidades de clase positiva de forma uniforme para sklearn o Keras."""
    if model_type == "baseline_sklearn":
        return np.asarray(modelo.predict_proba(X)[:, 1], dtype=np.float64)
    return np.asarray(modelo.predict(X, verbose=0), dtype=np.float64).ravel()


def _registrar_run_mlflow(  # noqa: PLR0913
    *,
    run_name: str,
    model_type: str,
    imbalance_strategy: str,
    params: dict[str, Any],
    modelo: Any,
    datos: DatosPreparados,
    precision_minima: float,
    tuning_res: ResultadoTuning | None = None,
) -> CandidatoMLflow:
    """Evalúa en train/val, registra métricas, parámetros y paquete completo en MLflow."""
    y_proba_train = _predecir_probabilidades(modelo, model_type, datos.X_train)
    y_proba_val = _predecir_probabilidades(modelo, model_type, datos.X_val)

    umbral_opt, metricas_val = optimizar_umbral(
        datos.y_val,
        y_proba_val,
        precision_minima=precision_minima,
    )
    metricas_train = calcular_metricas(datos.y_train, y_proba_train, umbral=umbral_opt)
    brecha_val = calcular_brecha_generalizacion(metricas_train, metricas_val)

    with mlflow.start_run(run_name=run_name) as run:
        run_id = str(run.info.run_id)
        mlflow.set_tag("model_type", model_type)
        mlflow.set_tag("imbalance_strategy", imbalance_strategy)
        mlflow.set_tag("alerta_overfitting", str(bool(brecha_val["alerta_overfitting"])))

        params_completos: dict[str, Any] = {
            "model_type": model_type,
            "imbalance_strategy": imbalance_strategy,
            "decision_threshold": round(float(umbral_opt), 4),
            "precision_minima": float(precision_minima),
            **params,
        }
        mlflow.log_params(params_completos)

        mlflow.log_metrics(
            {
                "train_recall": metricas_train.recall,
                "train_precision": metricas_train.precision,
                "train_f1": metricas_train.f1,
                "train_auc_roc": metricas_train.auc_roc,
                "val_recall": metricas_val.recall,
                "val_precision": metricas_val.precision,
                "val_f1": metricas_val.f1,
                "val_auc_roc": metricas_val.auc_roc,
                "brecha_recall": float(brecha_val["brecha_recall"]),
                "brecha_auc_roc": float(brecha_val["brecha_auc_roc"]),
                "alerta_overfitting": float(bool(brecha_val["alerta_overfitting"])),
            }
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            model_dir = tmp_path / "model"
            model_dir.mkdir(parents=True, exist_ok=True)
            if model_type == "baseline_sklearn":
                joblib.dump(modelo, model_dir / "modelo.joblib")
                model_filename = "modelo.joblib"
            else:
                modelo.save(model_dir / "modelo.keras")
                model_filename = "modelo.keras"

            prep_dir = tmp_path / "preprocessor"
            prep_dir.mkdir(parents=True, exist_ok=True)
            guardar_preprocesador(datos.preprocesador, prep_dir / "preprocesador.joblib")

            config_paquete = {
                "run_id": run_id,
                "run_name": run_name,
                "model_type": model_type,
                "model_filename": model_filename,
                "imbalance_strategy": imbalance_strategy,
                "decision_threshold": float(umbral_opt),
                "feature_names": list(datos.feature_names),
                "params": params_completos,
            }
            config_path = tmp_path / "config.json"
            config_path.write_text(
                json.dumps(config_paquete, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            mlflow.log_artifacts(str(model_dir), artifact_path="model")
            mlflow.log_artifacts(str(prep_dir), artifact_path="preprocessor")
            mlflow.log_artifact(str(config_path))

        if tuning_res is not None:
            for trial in tuning_res.trials:
                with mlflow.start_run(
                    run_name=f"optuna_trial_{trial.trial_number:02d}",
                    nested=True,
                ):
                    mlflow.log_params(
                        {
                            "capas_ocultas": str(list(trial.capas_ocultas)),
                            **trial.params,
                        }
                    )
                    mlflow.log_metrics(
                        {
                            "val_recall": trial.val_recall,
                            "val_precision": trial.val_precision,
                            "val_f1": trial.val_f1,
                            "val_auc_roc": trial.val_auc_roc,
                            "train_recall": trial.train_recall,
                            "brecha_recall": trial.brecha_recall,
                            "brecha_auc_roc": trial.brecha_auc_roc,
                            "score_objetivo": trial.score_objetivo,
                            "epocas_entrenadas": float(trial.epocas_entrenadas),
                        }
                    )

    return CandidatoMLflow(
        run_id=run_id,
        run_name=run_name,
        model_type=model_type,
        imbalance_strategy=imbalance_strategy,
        decision_threshold=float(umbral_opt),
        params=params,
        metricas_train=metricas_train,
        metricas_val=metricas_val,
        brecha_val=brecha_val,
        modelo=modelo,
    )


def _entrenar_keras_config(
    datos: DatosPreparados,
    cfg: ConfigRedNeuronal,
) -> tuple[keras.Model, int]:
    """Entrena un modelo Keras con ``EarlyStopping`` y devuelve ``(modelo, epocas)``."""
    keras.utils.set_random_seed(cfg.random_state)
    modelo = construir_red_densa(int(datos.X_train.shape[1]), cfg)
    cw = calcular_class_weights(datos.y_train) if cfg.usar_class_weight else None
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=cfg.patience,
        restore_best_weights=True,
    )
    history = modelo.fit(
        datos.X_train,
        datos.y_train,
        validation_data=(datos.X_val, datos.y_val),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        class_weight=cw,
        callbacks=[early_stopping],
        verbose=0,
    )
    return modelo, len(history.history.get("loss", []))


def seleccionar_mejor_candidato(
    candidatos: list[CandidatoMLflow],
    *,
    precision_minima: float = DEFAULT_PRECISION_MINIMA,
) -> CandidatoMLflow:
    """Aplica la regla determinista de ADR-003 sobre métricas de validación."""
    if len(candidatos) < _MIN_RUNS_ADR003:
        _LOGGER.warning(
            "Se esperaban al menos %d candidatos según ADR-003; recibidos %d.",
            _MIN_RUNS_ADR003,
            len(candidatos),
        )
    if not candidatos:
        raise ValueError("La lista de candidatos no puede estar vacía.")

    validos_precision = [c for c in candidatos if c.metricas_val.precision >= precision_minima]
    pool = validos_precision if validos_precision else list(candidatos)

    sin_overfitting = [c for c in pool if not c.alerta_overfitting]
    if sin_overfitting:
        pool = sin_overfitting

    mejor_recall = max(c.metricas_val.recall for c in pool)
    finalistas = [
        c for c in pool if (mejor_recall - c.metricas_val.recall) < _TOLERANCIA_EMPATE_RECALL
    ]
    return max(
        finalistas,
        key=lambda c: (
            c.metricas_val.auc_roc,
            -abs(float(c.brecha_val["brecha_recall"])),
            c.metricas_val.recall,
        ),
    )


def _calcular_importancia_variables(
    modelo: Any,
    model_type: str,
    datos: DatosPreparados,
    *,
    random_state: int,
) -> list[dict[str, float | str]]:
    """Calcula importancia de variables por permutación sobre el conjunto de test."""

    class _ScorerWrapper(ClassifierMixin, BaseEstimator):
        classes_ = np.array([0, 1])

        def fit(self, X: np.ndarray, y: np.ndarray) -> _ScorerWrapper:  # noqa: ARG002
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            pos = _predecir_probabilidades(modelo, model_type, X)
            return np.column_stack([1.0 - pos, pos])

    wrapper = _ScorerWrapper()
    perm = permutation_importance(
        wrapper,
        datos.X_test,
        datos.y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=random_state,
    )
    filas: list[dict[str, float | str]] = [
        {
            "feature": str(nombre),
            "importance_mean": float(media),
            "importance_std": float(std),
        }
        for nombre, media, std in zip(
            datos.feature_names,
            perm.importances_mean,
            perm.importances_std,
            strict=True,
        )
    ]
    filas.sort(key=lambda item: float(item["importance_mean"]), reverse=True)
    return filas


def _exportar_paquete_ganador(
    ganador: CandidatoMLflow,
    datos: DatosPreparados,
    modelos_dir: Path,
    experiment_name: str,
) -> None:
    """Exporta modelo, preprocesador y configuración del ganador en ``modelos/``."""
    modelos_dir.mkdir(parents=True, exist_ok=True)
    if ganador.model_type == "baseline_sklearn":
        model_filename = "modelo_final.joblib"
        joblib.dump(ganador.modelo, modelos_dir / model_filename)
    else:
        model_filename = "modelo_final.keras"
        ganador.modelo.save(modelos_dir / model_filename)

    prep_filename = "preprocesador.joblib"
    guardar_preprocesador(datos.preprocesador, modelos_dir / prep_filename)

    config_data = {
        "experiment_name": experiment_name,
        "run_id": ganador.run_id,
        "run_name": ganador.run_name,
        "model_type": ganador.model_type,
        "model_filename": model_filename,
        "preprocessor_filename": prep_filename,
        "imbalance_strategy": ganador.imbalance_strategy,
        "decision_threshold": float(ganador.decision_threshold),
        "feature_names": list(datos.feature_names),
        "params": dict(ganador.params),
        "val_metrics": ganador.metricas_val.to_dict(),
        "train_metrics": ganador.metricas_train.to_dict(),
        "brecha_val": dict(ganador.brecha_val),
        "selection_rule": (
            "ADR-003: val_precision >= 0.15, control overfitting (brecha <= 0.05), "
            "maximizar val_recall y desempatar por val_auc_roc."
        ),
        "aviso_clinico": (
            "ADR-004: Clasificación retrospectiva sobre historial clínico, "
            "no predice probabilidad temporal de riesgo futuro."
        ),
    }
    (modelos_dir / "config.json").write_text(
        json.dumps(config_data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def ejecutar_pipeline_mlflow(  # noqa: PLR0913
    df: pd.DataFrame,
    *,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_uri: str | None = None,
    modelos_dir: str | Path = DEFAULT_MODELOS_DIR,
    config_tuning: ConfigTuning | None = None,
    random_state: int = 42,
    precision_minima: float = DEFAULT_PRECISION_MINIMA,
) -> ResultadoEntrenamiento:
    """Ejecuta los 5+ runs en MLflow, aplica ADR-003 y evalúa UNA sola vez en test."""
    uri = (
        tracking_uri
        if tracking_uri is not None
        else f"sqlite:///{DEFAULT_TRACKING_DB.resolve().as_posix()}"
    )
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)

    datos = preparar_splits(df, test_size=0.15, val_size=0.15, random_state=random_state)
    candidatos: list[CandidatoMLflow] = []

    # 1. Baseline scikit-learn (Regresión Logística balanceada)
    baseline_model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
    )
    baseline_model.fit(datos.X_train, datos.y_train)
    candidatos.append(
        _registrar_run_mlflow(
            run_name="01_baseline_logreg_balanced",
            model_type="baseline_sklearn",
            imbalance_strategy="class_weight_balanced_y_umbral",
            params={"C": 1.0, "max_iter": 1000, "class_weight": "balanced"},
            modelo=baseline_model,
            datos=datos,
            precision_minima=precision_minima,
        )
    )

    # 2. Keras MLP sin class_weight (solo ajuste de umbral en validación)
    cfg_sin_cw = ConfigRedNeuronal(
        capas_ocultas=(32, 16),
        dropout_rate=0.3,
        l2_reg=1e-3,
        learning_rate=1e-3,
        epochs=50,
        batch_size=32,
        patience=10,
        usar_class_weight=False,
        random_state=random_state,
        precision_minima=precision_minima,
    )
    m_sin_cw, ep_sin_cw = _entrenar_keras_config(datos, cfg_sin_cw)
    candidatos.append(
        _registrar_run_mlflow(
            run_name="02_keras_mlp_sin_class_weight",
            model_type="keras_mlp",
            imbalance_strategy="ajuste_umbral_val",
            params={
                "hidden_layers": str(list(cfg_sin_cw.capas_ocultas)),
                "dropout_rate": cfg_sin_cw.dropout_rate,
                "l2_reg": cfg_sin_cw.l2_reg,
                "learning_rate": cfg_sin_cw.learning_rate,
                "batch_size": cfg_sin_cw.batch_size,
                "early_stopping_patience": cfg_sin_cw.patience,
                "epochs_trained": ep_sin_cw,
                "usar_class_weight": False,
            },
            modelo=m_sin_cw,
            datos=datos,
            precision_minima=precision_minima,
        )
    )

    # 3. Keras MLP base con class_weight + Dropout + L2 + EarlyStopping
    cfg_cw = ConfigRedNeuronal(
        capas_ocultas=(32, 16),
        dropout_rate=0.3,
        l2_reg=1e-3,
        learning_rate=1e-3,
        epochs=50,
        batch_size=32,
        patience=10,
        usar_class_weight=True,
        random_state=random_state,
        precision_minima=precision_minima,
    )
    m_cw, ep_cw = _entrenar_keras_config(datos, cfg_cw)
    candidatos.append(
        _registrar_run_mlflow(
            run_name="03_keras_mlp_class_weight",
            model_type="keras_mlp",
            imbalance_strategy="class_weight_y_umbral",
            params={
                "hidden_layers": str(list(cfg_cw.capas_ocultas)),
                "dropout_rate": cfg_cw.dropout_rate,
                "l2_reg": cfg_cw.l2_reg,
                "learning_rate": cfg_cw.learning_rate,
                "batch_size": cfg_cw.batch_size,
                "early_stopping_patience": cfg_cw.patience,
                "epochs_trained": ep_cw,
                "usar_class_weight": True,
            },
            modelo=m_cw,
            datos=datos,
            precision_minima=precision_minima,
        )
    )

    # 4. Keras MLP profunda con regularización reforzada
    cfg_prof = ConfigRedNeuronal(
        capas_ocultas=(64, 32, 16),
        dropout_rate=0.4,
        l2_reg=2e-3,
        learning_rate=8e-4,
        epochs=50,
        batch_size=32,
        patience=10,
        usar_class_weight=True,
        random_state=random_state,
        precision_minima=precision_minima,
    )
    m_prof, ep_prof = _entrenar_keras_config(datos, cfg_prof)
    candidatos.append(
        _registrar_run_mlflow(
            run_name="04_keras_mlp_profunda_reg",
            model_type="keras_mlp",
            imbalance_strategy="class_weight_y_umbral",
            params={
                "hidden_layers": str(list(cfg_prof.capas_ocultas)),
                "dropout_rate": cfg_prof.dropout_rate,
                "l2_reg": cfg_prof.l2_reg,
                "learning_rate": cfg_prof.learning_rate,
                "batch_size": cfg_prof.batch_size,
                "early_stopping_patience": cfg_prof.patience,
                "epochs_trained": ep_prof,
                "usar_class_weight": True,
            },
            modelo=m_prof,
            datos=datos,
            precision_minima=precision_minima,
        )
    )

    # 5. Búsqueda de hiperparámetros con Optuna + trazabilidad en runs anidados
    cfg_tun = (
        config_tuning if config_tuning is not None else ConfigTuning(random_state=random_state)
    )
    tuning_res = ejecutar_tuning_optuna(datos, cfg_tun)
    m_opt, ep_opt = _entrenar_keras_config(datos, tuning_res.mejor_config)
    estrategia_opt = (
        "class_weight_y_umbral"
        if tuning_res.mejor_config.usar_class_weight
        else "ajuste_umbral_val"
    )
    candidatos.append(
        _registrar_run_mlflow(
            run_name="05_keras_mlp_optuna_best",
            model_type="keras_mlp",
            imbalance_strategy=estrategia_opt,
            params={
                "hidden_layers": str(list(tuning_res.mejor_config.capas_ocultas)),
                "dropout_rate": tuning_res.mejor_config.dropout_rate,
                "l2_reg": tuning_res.mejor_config.l2_reg,
                "learning_rate": tuning_res.mejor_config.learning_rate,
                "batch_size": tuning_res.mejor_config.batch_size,
                "early_stopping_patience": tuning_res.mejor_config.patience,
                "epochs_trained": ep_opt,
                "usar_class_weight": tuning_res.mejor_config.usar_class_weight,
                "optuna_n_trials": len(tuning_res.trials),
                "optuna_best_trial": tuning_res.mejor_trial.trial_number,
            },
            modelo=m_opt,
            datos=datos,
            precision_minima=precision_minima,
            tuning_res=tuning_res,
        )
    )

    ganador = seleccionar_mejor_candidato(candidatos, precision_minima=precision_minima)
    destino_modelos = Path(modelos_dir)
    _exportar_paquete_ganador(ganador, datos, destino_modelos, experiment_name)
    guardar_resultado_tuning(tuning_res, destino_modelos / "tuning_optuna.json")

    # Evaluación ÚNICA en test del modelo seleccionado
    y_proba_test = _predecir_probabilidades(ganador.modelo, ganador.model_type, datos.X_test)
    metricas_test = calcular_metricas(
        datos.y_test,
        y_proba_test,
        umbral=ganador.decision_threshold,
    )
    brecha_test = calcular_brecha_generalizacion(ganador.metricas_train, metricas_test)
    importancia = _calcular_importancia_variables(
        ganador.modelo,
        ganador.model_type,
        datos,
        random_state=random_state,
    )

    resumen_test = {
        "ganador_run_id": ganador.run_id,
        "ganador_run_name": ganador.run_name,
        "model_type": ganador.model_type,
        "decision_threshold": float(ganador.decision_threshold),
        "n_test": int(datos.y_test.shape[0]),
        "positivos_test": int(np.sum(datos.y_test == 1)),
        "metricas_test": metricas_test.to_dict(),
        "brecha_train_test": dict(brecha_test),
        "importancia_variables": importancia,
    }
    (destino_modelos / "test_metricas.json").write_text(
        json.dumps(resumen_test, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    resumen_mlflow = {
        "experiment_name": experiment_name,
        "total_runs": len(candidatos),
        "ganador_run_id": ganador.run_id,
        "ganador_run_name": ganador.run_name,
        "candidatos": [c.to_summary_dict() for c in candidatos],
    }
    (destino_modelos / "mlflow_resumen.json").write_text(
        json.dumps(resumen_mlflow, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return ResultadoEntrenamiento(
        experiment_name=experiment_name,
        candidatos=candidatos,
        ganador=ganador,
        metricas_test=metricas_test,
        brecha_test=brecha_test,
        importancia_variables=importancia,
        modelos_dir=destino_modelos,
        tuning=tuning_res,
    )


def leer_configuracion_entorno() -> dict[str, Any]:
    """Lee la configuración del pipeline desde el entorno (y ``.env`` si existe).

    Variables admitidas (ver ``.env.example``): ``MLFLOW_TRACKING_URI``,
    ``MLFLOW_EXPERIMENT_NAME`` y ``MODELOS_DIR``. Las variables ya definidas en el entorno
    tienen prioridad sobre ``.env``; si faltan se usan los valores por defecto del proyecto.
    """
    load_dotenv(override=False)
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip() or None
    return {
        "tracking_uri": tracking_uri,
        "experiment_name": os.getenv("MLFLOW_EXPERIMENT_NAME", "").strip()
        or DEFAULT_EXPERIMENT_NAME,
        "modelos_dir": Path(os.getenv("MODELOS_DIR", "").strip() or DEFAULT_MODELOS_DIR),
    }


def main() -> None:
    """Punto de entrada CLI para ejecutar los experimentos MLflow y la evaluación en test."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df = cargar_dataset(DEFAULT_DATA_PATH)
    resultado = ejecutar_pipeline_mlflow(df, **leer_configuracion_entorno())
    _LOGGER.info(
        "Pipeline completado. Ganador: %s (run_id=%s) | Test recall=%.4f, "
        "precision=%.4f, f1=%.4f, auc_roc=%.4f",
        resultado.ganador.run_name,
        resultado.ganador.run_id,
        resultado.metricas_test.recall,
        resultado.metricas_test.precision,
        resultado.metricas_test.f1,
        resultado.metricas_test.auc_roc,
    )


if __name__ == "__main__":
    main()
