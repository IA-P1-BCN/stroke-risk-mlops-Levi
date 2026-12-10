"""Métricas homogéneas de clasificación, optimización de umbral y control de brecha."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_UMBRAL = 0.5
DEFAULT_PRECISION_MINIMA = 0.15
UMBRAL_ALERTA_BRECHA = 0.05

_UMBRAL_MIN_EXCLUSIVO = 0.0
_UMBRAL_MAX_EXCLUSIVO = 1.0
_GRID_UMBRAL_INICIO = 0.05
_GRID_UMBRAL_FIN = 0.95
_GRID_UMBRAL_PASOS = 181


@dataclass(frozen=True)
class MetricasClasificacion:
    """Resumen inmutable de métricas binarias y matriz de confusión a un umbral fijo."""

    recall: float
    precision: float
    f1: float
    auc_roc: float
    umbral: float
    tn: int
    fp: int
    fn: int
    tp: int

    def to_dict(self) -> dict[str, float | int]:
        """Serializa las métricas a un diccionario plano compatible con JSON."""
        return {
            "recall": float(self.recall),
            "precision": float(self.precision),
            "f1": float(self.f1),
            "auc_roc": float(self.auc_roc),
            "umbral": float(self.umbral),
            "tn": int(self.tn),
            "fp": int(self.fp),
            "fn": int(self.fn),
            "tp": int(self.tp),
        }


def _validar_umbral(umbral: float) -> None:
    """Valida que el umbral de decisión esté estrictamente dentro de ``(0, 1)``."""
    if not (_UMBRAL_MIN_EXCLUSIVO < umbral < _UMBRAL_MAX_EXCLUSIVO):
        raise ValueError(f"El umbral debe estar estrictamente entre 0.0 y 1.0; recibido {umbral}.")


def calcular_metricas(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    umbral: float = DEFAULT_UMBRAL,
) -> MetricasClasificacion:
    """Calcula métricas clínicas de clasificación binaria dado un umbral de probabilidad."""
    _validar_umbral(umbral)

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_proba_arr = np.asarray(y_proba, dtype=np.float64)
    if y_true_arr.shape != y_proba_arr.shape:
        raise ValueError(
            "Las dimensiones de y_true e y_proba deben coincidir: "
            f"{y_true_arr.shape} != {y_proba_arr.shape}."
        )
    if y_true_arr.size == 0:
        raise ValueError("Los vectores y_true e y_proba no pueden estar vacíos.")

    y_pred = (y_proba_arr >= umbral).astype(np.int64)
    tn_raw, fp_raw, fn_raw, tp_raw = confusion_matrix(
        y_true_arr,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return MetricasClasificacion(
        recall=float(recall_score(y_true_arr, y_pred, zero_division=0)),
        precision=float(precision_score(y_true_arr, y_pred, zero_division=0)),
        f1=float(f1_score(y_true_arr, y_pred, zero_division=0)),
        auc_roc=float(roc_auc_score(y_true_arr, y_proba_arr)),
        umbral=float(umbral),
        tn=int(tn_raw),
        fp=int(fp_raw),
        fn=int(fn_raw),
        tp=int(tp_raw),
    )


def optimizar_umbral(
    y_val: np.ndarray,
    y_proba_val: np.ndarray,
    *,
    precision_minima: float = DEFAULT_PRECISION_MINIMA,
    umbrales: np.ndarray | None = None,
) -> tuple[float, MetricasClasificacion]:
    """Busca el umbral óptimo exclusivamente sobre el conjunto de validación.

    Prioriza maximizar ``recall`` sujeto a ``precision >= precision_minima``
    (desempate por ``f1`` y luego ``precision``). Si ningún umbral alcanza la
    precisión mínima, recurre a maximizar ``f1`` (desempate por ``recall``).
    """
    if not (_UMBRAL_MIN_EXCLUSIVO <= precision_minima <= _UMBRAL_MAX_EXCLUSIVO):
        raise ValueError(f"precision_minima debe estar en [0.0, 1.0]; recibido {precision_minima}.")

    grid = (
        np.linspace(_GRID_UMBRAL_INICIO, _GRID_UMBRAL_FIN, _GRID_UMBRAL_PASOS)
        if umbrales is None
        else np.asarray(umbrales, dtype=np.float64)
    )
    if grid.size == 0:
        raise ValueError("La rejilla de umbrales no puede estar vacía.")

    evaluaciones = [calcular_metricas(y_val, y_proba_val, umbral=float(umbral)) for umbral in grid]
    candidatos_validos = [m for m in evaluaciones if m.precision >= precision_minima]

    if candidatos_validos:
        mejor = max(
            candidatos_validos,
            key=lambda m: (m.recall, m.f1, m.precision),
        )
    else:
        mejor = max(
            evaluaciones,
            key=lambda m: (m.f1, m.recall),
        )

    return mejor.umbral, mejor


def calcular_brecha_generalizacion(
    metricas_train: MetricasClasificacion,
    metricas_eval: MetricasClasificacion,
    *,
    umbral_alerta: float = UMBRAL_ALERTA_BRECHA,
) -> dict[str, float | bool]:
    """Calcula la brecha ``train - eval`` y activa alerta si supera ``umbral_alerta``."""
    brecha_recall = float(metricas_train.recall - metricas_eval.recall)
    brecha_precision = float(metricas_train.precision - metricas_eval.precision)
    brecha_f1 = float(metricas_train.f1 - metricas_eval.f1)
    brecha_auc_roc = float(metricas_train.auc_roc - metricas_eval.auc_roc)
    alerta_overfitting = bool(max(brecha_recall, brecha_auc_roc) > umbral_alerta)

    return {
        "brecha_recall": brecha_recall,
        "brecha_precision": brecha_precision,
        "brecha_f1": brecha_f1,
        "brecha_auc_roc": brecha_auc_roc,
        "alerta_overfitting": alerta_overfitting,
    }
