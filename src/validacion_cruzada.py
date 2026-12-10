"""Módulo de validación cruzada estratificada para el modelo baseline de scikit-learn."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.preprocesado import (
    DEFAULT_DATA_PATH,
    TARGET_COL,
    cargar_dataset,
    crear_preprocesador,
    dividir_train_val_test,
    limpiar_dataframe,
)

DEFAULT_N_SPLITS = 5
MIN_N_SPLITS = 2
DEFAULT_UMBRAL = 0.5
_MIN_UMBRAL = 0.0
_MAX_UMBRAL = 1.0
DEFAULT_CV_METRICS_PATH = Path("modelos/baseline_cv_metricas.json")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConfigValidacionCruzada:
    """Configuración inmutable de la validación cruzada del baseline."""

    n_splits: int = DEFAULT_N_SPLITS
    test_size: float = 0.15
    val_size: float = 0.15
    random_state: int = 42
    c_reg: float = 1.0
    max_iter: int = 1000
    umbral: float = DEFAULT_UMBRAL
    class_weight: str | dict[int, float] | None = "balanced"


@dataclass(frozen=True)
class MetricaResumenCV:
    """Resumen agregado de una métrica a través de los folds de CV.

    La desviación estándar (``desviacion``) se calcula sobre los valores de los
    folds como desviación poblacional (``ddof=0``).
    """

    media: float
    desviacion: float
    valores_folds: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        """Convierte el resumen de la métrica a un diccionario serializable en JSON."""
        return {
            "media": float(self.media),
            "desviacion": float(self.desviacion),
            "valores_folds": [float(valor) for valor in self.valores_folds],
        }


@dataclass(frozen=True)
class ResultadoValidacionCruzada:
    """Resultado completo de la validación cruzada estratificada sobre desarrollo."""

    n_splits: int
    umbral: float
    n_muestras_cv: int
    n_test_reservado: int
    recall: MetricaResumenCV
    precision: MetricaResumenCV
    f1: MetricaResumenCV
    auc_roc: MetricaResumenCV
    recall_train: MetricaResumenCV
    auc_roc_train: MetricaResumenCV
    brecha_media_recall: float
    brecha_media_auc_roc: float

    def to_dict(self) -> dict[str, Any]:
        """Serializa todas las métricas y metadatos a un diccionario compatible con JSON."""
        return {
            "n_splits": int(self.n_splits),
            "umbral": float(self.umbral),
            "n_muestras_cv": int(self.n_muestras_cv),
            "n_test_reservado": int(self.n_test_reservado),
            "recall": self.recall.to_dict(),
            "precision": self.precision.to_dict(),
            "f1": self.f1.to_dict(),
            "auc_roc": self.auc_roc.to_dict(),
            "recall_train": self.recall_train.to_dict(),
            "auc_roc_train": self.auc_roc_train.to_dict(),
            "brecha_media_recall": float(self.brecha_media_recall),
            "brecha_media_auc_roc": float(self.brecha_media_auc_roc),
        }


def _resumir_metrica(valores: list[float]) -> MetricaResumenCV:
    """Calcula media y desviación estándar poblacional (``ddof=0``) de una métrica."""
    arr = np.asarray(valores, dtype=np.float64)
    return MetricaResumenCV(
        media=float(np.mean(arr)),
        desviacion=float(np.std(arr, ddof=0)),
        valores_folds=tuple(float(valor) for valor in valores),
    )


def _validar_config(config: ConfigValidacionCruzada) -> None:
    """Valida los parámetros críticos de la validación cruzada."""
    if config.n_splits < MIN_N_SPLITS:
        raise ValueError(f"n_splits debe ser al menos {MIN_N_SPLITS}, recibido: {config.n_splits}.")
    if not (_MIN_UMBRAL < config.umbral < _MAX_UMBRAL):
        raise ValueError(f"umbral debe estar estrictamente en (0, 1), recibido: {config.umbral}.")


def construir_pipeline_baseline(
    config: ConfigValidacionCruzada | None = None,
) -> Pipeline:
    """Construye un ``Pipeline`` limpio de preprocesado y regresión logística."""
    cfg = config if config is not None else ConfigValidacionCruzada()
    return Pipeline(
        steps=[
            ("preprocesador", crear_preprocesador()),
            (
                "modelo",
                LogisticRegression(
                    C=cfg.c_reg,
                    class_weight=cfg.class_weight,
                    max_iter=cfg.max_iter,
                    random_state=cfg.random_state,
                ),
            ),
        ]
    )


def evaluar_baseline_cv(
    df: pd.DataFrame,
    config: ConfigValidacionCruzada | None = None,
) -> ResultadoValidacionCruzada:
    """Ejecuta validación cruzada estratificada sobre ``df_train + df_val`` sin tocar test."""
    cfg = config if config is not None else ConfigValidacionCruzada()
    _validar_config(cfg)

    df_train, df_val, df_test = dividir_train_val_test(
        df,
        target_col=TARGET_COL,
        test_size=cfg.test_size,
        val_size=cfg.val_size,
        random_state=cfg.random_state,
    )
    df_dev = pd.concat([df_train, df_val], axis=0)
    x_dev = limpiar_dataframe(df_dev)
    y_dev = df_dev[TARGET_COL].to_numpy(dtype=np.int64)

    cv = StratifiedKFold(
        n_splits=cfg.n_splits,
        shuffle=True,
        random_state=cfg.random_state,
    )

    recalls_val: list[float] = []
    precisions_val: list[float] = []
    f1s_val: list[float] = []
    aucs_val: list[float] = []
    recalls_train: list[float] = []
    aucs_train: list[float] = []

    for idx_tr, idx_va in cv.split(x_dev, y_dev):
        x_tr = x_dev.iloc[idx_tr]
        y_tr = y_dev[idx_tr]
        x_va = x_dev.iloc[idx_va]
        y_va = y_dev[idx_va]

        pipeline = construir_pipeline_baseline(cfg)
        pipeline.fit(x_tr, y_tr)

        prob_tr = np.asarray(pipeline.predict_proba(x_tr), dtype=np.float64)[:, 1]
        prob_va = np.asarray(pipeline.predict_proba(x_va), dtype=np.float64)[:, 1]
        pred_tr = (prob_tr >= cfg.umbral).astype(np.int64)
        pred_va = (prob_va >= cfg.umbral).astype(np.int64)

        recalls_val.append(float(recall_score(y_va, pred_va, pos_label=1, zero_division=0)))
        precisions_val.append(float(precision_score(y_va, pred_va, pos_label=1, zero_division=0)))
        f1s_val.append(float(f1_score(y_va, pred_va, pos_label=1, zero_division=0)))
        aucs_val.append(float(roc_auc_score(y_va, prob_va)))

        recalls_train.append(float(recall_score(y_tr, pred_tr, pos_label=1, zero_division=0)))
        aucs_train.append(float(roc_auc_score(y_tr, prob_tr)))

    resumen_recall = _resumir_metrica(recalls_val)
    resumen_precision = _resumir_metrica(precisions_val)
    resumen_f1 = _resumir_metrica(f1s_val)
    resumen_auc = _resumir_metrica(aucs_val)
    resumen_recall_train = _resumir_metrica(recalls_train)
    resumen_auc_train = _resumir_metrica(aucs_train)

    return ResultadoValidacionCruzada(
        n_splits=cfg.n_splits,
        umbral=cfg.umbral,
        n_muestras_cv=len(df_dev),
        n_test_reservado=len(df_test),
        recall=resumen_recall,
        precision=resumen_precision,
        f1=resumen_f1,
        auc_roc=resumen_auc,
        recall_train=resumen_recall_train,
        auc_roc_train=resumen_auc_train,
        brecha_media_recall=resumen_recall_train.media - resumen_recall.media,
        brecha_media_auc_roc=resumen_auc_train.media - resumen_auc.media,
    )


def guardar_resumen_cv(
    resultado: ResultadoValidacionCruzada,
    ruta: str | Path = DEFAULT_CV_METRICS_PATH,
) -> Path:
    """Guarda en formato JSON el resumen de validación cruzada."""
    path = Path(ruta)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(resultado.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if DEFAULT_DATA_PATH.is_file():
        df_datos = cargar_dataset(DEFAULT_DATA_PATH)
        resultado_cv = evaluar_baseline_cv(df_datos)
        ruta_salida = guardar_resumen_cv(resultado_cv)
        logger.info(
            "CV (%d folds) completada: recall=%.4f (±%.4f), auc_roc=%.4f (±%.4f). Guardado en %s",
            resultado_cv.n_splits,
            resultado_cv.recall.media,
            resultado_cv.recall.desviacion,
            resultado_cv.auc_roc.media,
            resultado_cv.auc_roc.desviacion,
            ruta_salida,
        )
    else:
        logger.warning("Dataset no encontrado en %s; omitiendo ejecución.", DEFAULT_DATA_PATH)
