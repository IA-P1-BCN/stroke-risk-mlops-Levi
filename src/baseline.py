"""Modelo baseline con Regresión Logística de scikit-learn y métricas iniciales."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

from src.metricas import (
    DEFAULT_PRECISION_MINIMA,
    DEFAULT_UMBRAL,
    MetricasClasificacion,
    calcular_brecha_generalizacion,
    calcular_metricas,
    optimizar_umbral,
)
from src.preprocesado import DEFAULT_DATA_PATH, cargar_dataset, preparar_splits

DEFAULT_BASELINE_METRICS_PATH = Path("modelos/baseline_metricas.json")

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConfigBaseline:
    """Configuración inmutable de partición e hiperparámetros del baseline."""

    test_size: float = 0.15
    val_size: float = 0.15
    random_state: int = 42
    c_reg: float = 1.0
    max_iter: int = 1000
    precision_minima: float = DEFAULT_PRECISION_MINIMA
    class_weight: str | dict[int, float] | None = "balanced"


@dataclass(frozen=True)
class ResultadoBaseline:
    """Contenedor inmutable con el baseline entrenado y su evaluación en train/val."""

    modelo: LogisticRegression
    preprocesador: ColumnTransformer
    feature_names: list[str]
    umbral_default: float
    umbral_optimo: float
    metricas_train_default: MetricasClasificacion
    metricas_val_default: MetricasClasificacion
    metricas_train_optimo: MetricasClasificacion
    metricas_val_optimo: MetricasClasificacion
    brecha_default: dict[str, float | bool]
    brecha_optimo: dict[str, float | bool]
    n_train: int
    n_val: int
    n_test_reservado: int
    coeficientes_top: list[tuple[str, float]]

    def to_dict(self) -> dict[str, Any]:
        """Serializa el resultado del baseline (sin objetos sklearn) para JSON."""
        return {
            "modelo": type(self.modelo).__name__,
            "hiperparametros": {
                "C": float(self.modelo.C),
                "max_iter": int(self.modelo.max_iter),
                "class_weight": self.modelo.class_weight,
                "random_state": self.modelo.random_state,
            },
            "umbral_default": float(self.umbral_default),
            "umbral_optimo": float(self.umbral_optimo),
            "n_train": int(self.n_train),
            "n_val": int(self.n_val),
            "n_test_reservado": int(self.n_test_reservado),
            "feature_names": list(self.feature_names),
            "metricas_train_default": self.metricas_train_default.to_dict(),
            "metricas_val_default": self.metricas_val_default.to_dict(),
            "metricas_train_optimo": self.metricas_train_optimo.to_dict(),
            "metricas_val_optimo": self.metricas_val_optimo.to_dict(),
            "brecha_default": dict(self.brecha_default),
            "brecha_optimo": dict(self.brecha_optimo),
            "coeficientes_top": [
                {"feature": nombre, "coeficiente": float(coef)}
                for nombre, coef in self.coeficientes_top
            ],
        }


def crear_modelo_baseline(config: ConfigBaseline | None = None) -> LogisticRegression:
    """Instancia la Regresión Logística baseline con la configuración indicada."""
    cfg = config or ConfigBaseline()
    return LogisticRegression(
        C=cfg.c_reg,
        class_weight=cfg.class_weight,
        max_iter=cfg.max_iter,
        random_state=cfg.random_state,
    )


def entrenar_baseline(
    df: pd.DataFrame,
    config: ConfigBaseline | None = None,
) -> ResultadoBaseline:
    """Entrena el baseline sobre ``train``, optimiza umbral en ``val`` y reserva ``test``."""
    cfg = config or ConfigBaseline()
    datos = preparar_splits(
        df,
        test_size=cfg.test_size,
        val_size=cfg.val_size,
        random_state=cfg.random_state,
    )

    modelo = crear_modelo_baseline(cfg)
    modelo.fit(datos.X_train, datos.y_train)

    y_proba_train = np.asarray(modelo.predict_proba(datos.X_train)[:, 1], dtype=np.float64)
    y_proba_val = np.asarray(modelo.predict_proba(datos.X_val)[:, 1], dtype=np.float64)

    metricas_train_default = calcular_metricas(
        datos.y_train,
        y_proba_train,
        umbral=DEFAULT_UMBRAL,
    )
    metricas_val_default = calcular_metricas(
        datos.y_val,
        y_proba_val,
        umbral=DEFAULT_UMBRAL,
    )
    brecha_default = calcular_brecha_generalizacion(
        metricas_train_default,
        metricas_val_default,
    )

    umbral_optimo, metricas_val_optimo = optimizar_umbral(
        datos.y_val,
        y_proba_val,
        precision_minima=cfg.precision_minima,
    )
    metricas_train_optimo = calcular_metricas(
        datos.y_train,
        y_proba_train,
        umbral=umbral_optimo,
    )
    brecha_optimo = calcular_brecha_generalizacion(
        metricas_train_optimo,
        metricas_val_optimo,
    )

    coefs = np.asarray(modelo.coef_[0], dtype=np.float64)
    coeficientes_top = sorted(
        ((nombre, float(valor)) for nombre, valor in zip(datos.feature_names, coefs, strict=True)),
        key=lambda par: abs(par[1]),
        reverse=True,
    )

    return ResultadoBaseline(
        modelo=modelo,
        preprocesador=datos.preprocesador,
        feature_names=datos.feature_names,
        umbral_default=DEFAULT_UMBRAL,
        umbral_optimo=umbral_optimo,
        metricas_train_default=metricas_train_default,
        metricas_val_default=metricas_val_default,
        metricas_train_optimo=metricas_train_optimo,
        metricas_val_optimo=metricas_val_optimo,
        brecha_default=brecha_default,
        brecha_optimo=brecha_optimo,
        n_train=len(datos.y_train),
        n_val=len(datos.y_val),
        n_test_reservado=len(datos.y_test),
        coeficientes_top=coeficientes_top,
    )


def guardar_resumen_baseline(
    resultado: ResultadoBaseline,
    ruta: str | Path = DEFAULT_BASELINE_METRICS_PATH,
) -> Path:
    """Guarda el resumen serializado del baseline en formato JSON."""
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
        df_stroke = cargar_dataset(DEFAULT_DATA_PATH)
        resultado_local = entrenar_baseline(df_stroke)
        ruta_salida = guardar_resumen_baseline(resultado_local)
        _LOGGER.info(
            "Baseline entrenado (val recall=%.4f, AUC=%.4f, umbral óptimo=%.2f). Resumen en %s",
            resultado_local.metricas_val_optimo.recall,
            resultado_local.metricas_val_optimo.auc_roc,
            resultado_local.umbral_optimo,
            ruta_salida,
        )
    else:
        _LOGGER.warning("Dataset no encontrado en %s; omitiendo ejecución.", DEFAULT_DATA_PATH)
