"""Comparativa reproducible de estrategias frente al desbalance de clases en Keras."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tensorflow import keras

from src.metricas import (
    DEFAULT_PRECISION_MINIMA,
    DEFAULT_UMBRAL,
    MetricasClasificacion,
    calcular_brecha_generalizacion,
    calcular_metricas,
    optimizar_umbral,
)
from src.preprocesado import DEFAULT_DATA_PATH, cargar_dataset, preparar_splits

ESTRATEGIAS_DESBALANCE = (
    "sin_tratamiento",
    "class_weight",
    "sobremuestreo_train",
    "ajuste_umbral_val",
)
DEFAULT_DESBALANCE_PATH = Path("modelos/desbalance_comparativa.json")

_COLUMNAS_COMPARATIVA = (
    "estrategia",
    "n_train_efectivo",
    "positivos_train_efectivo",
    "umbral_evaluado",
    "val_recall",
    "val_precision",
    "val_f1",
    "val_auc_roc",
    "brecha_recall",
    "brecha_auc_roc",
    "alerta_overfitting",
    "epocas_entrenadas",
)

_RATIO_MIN_EXCLUSIVO = 0.0
_RATIO_MAX_INCLUSIVO = 1.0
_DIM_MATRIZ_FEATURES = 2
_DIM_VECTOR_TARGET = 1
_CLASE_NEGATIVA = 0
_CLASE_POSITIVA = 1
_UNIDADES_SALIDA = 1
_FACTOR_BALANCEO_BINARIO = 2.0
_MIN_EJEMPLOS = 1

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConfigExperimentoDesbalance:
    """Configuración inmutable de la arquitectura y del experimento frente al desbalance."""

    capas_ocultas: tuple[int, ...] = (32, 16)
    dropout_rate: float = 0.3
    l2_reg: float = 1e-3
    learning_rate: float = 1e-3
    epochs: int = 50
    batch_size: int = 32
    patience: int = 10
    ratio_sobremuestreo: float = 1.0
    test_size: float = 0.15
    val_size: float = 0.15
    random_state: int = 42
    precision_minima: float = DEFAULT_PRECISION_MINIMA


@dataclass(frozen=True)
class ResultadoEstrategiaDesbalance:
    """Resultados en train/val y brecha de generalización para una estrategia concreta."""

    estrategia: str
    n_train_efectivo: int
    positivos_train_efectivo: int
    umbral_evaluado: float
    metricas_train: MetricasClasificacion
    metricas_val: MetricasClasificacion
    brecha: dict[str, float | bool]
    epocas_entrenadas: int

    def to_dict(self) -> dict[str, Any]:
        """Serializa los resultados de la estrategia a un diccionario compatible con JSON."""
        return {
            "estrategia": str(self.estrategia),
            "n_train_efectivo": int(self.n_train_efectivo),
            "positivos_train_efectivo": int(self.positivos_train_efectivo),
            "umbral_evaluado": float(self.umbral_evaluado),
            "metricas_train": self.metricas_train.to_dict(),
            "metricas_val": self.metricas_val.to_dict(),
            "brecha": dict(self.brecha),
            "epocas_entrenadas": int(self.epocas_entrenadas),
        }


@dataclass(frozen=True)
class ComparativaDesbalance:
    """Resumen comparativo completo de las 4 estrategias evaluadas en validación."""

    resultados: tuple[ResultadoEstrategiaDesbalance, ...]
    estrategia_recomendada: str
    justificacion: str
    n_train_original: int
    n_val: int
    n_test_reservado: int

    def to_dict(self) -> dict[str, Any]:
        """Serializa la comparativa completa a un diccionario compatible con JSON."""
        return {
            "estrategia_recomendada": str(self.estrategia_recomendada),
            "justificacion": str(self.justificacion),
            "n_train_original": int(self.n_train_original),
            "n_val": int(self.n_val),
            "n_test_reservado": int(self.n_test_reservado),
            "resultados": [resultado.to_dict() for resultado in self.resultados],
        }

    def a_dataframe(self) -> pd.DataFrame:
        """Convierte los resultados por estrategia en un DataFrame tabular homogéneo."""
        filas = [
            {
                "estrategia": res.estrategia,
                "n_train_efectivo": int(res.n_train_efectivo),
                "positivos_train_efectivo": int(res.positivos_train_efectivo),
                "umbral_evaluado": float(res.umbral_evaluado),
                "val_recall": float(res.metricas_val.recall),
                "val_precision": float(res.metricas_val.precision),
                "val_f1": float(res.metricas_val.f1),
                "val_auc_roc": float(res.metricas_val.auc_roc),
                "brecha_recall": float(res.brecha["brecha_recall"]),
                "brecha_auc_roc": float(res.brecha["brecha_auc_roc"]),
                "alerta_overfitting": bool(res.brecha["alerta_overfitting"]),
                "epocas_entrenadas": int(res.epocas_entrenadas),
            }
            for res in self.resultados
        ]
        return pd.DataFrame(filas, columns=list(_COLUMNAS_COMPARATIVA))


@dataclass(frozen=True)
class _DatosSplit:
    """Contenedor interno con splits de train/val para aislar por completo test."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray


def _validar_entradas_sobremuestreo(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    ratio: float,
) -> tuple[int, int]:
    """Valida dimensiones, rango de ratio y presencia de clase positiva minoritaria."""
    if not (_RATIO_MIN_EXCLUSIVO < ratio <= _RATIO_MAX_INCLUSIVO):
        raise ValueError(f"ratio debe estar en (0.0, 1.0]; recibido {ratio}.")
    if X_arr.ndim != _DIM_MATRIZ_FEATURES or y_arr.ndim != _DIM_VECTOR_TARGET:
        raise ValueError(
            "X_train debe ser 2D e y_train debe ser 1D; "
            f"recibidas formas {X_arr.shape} y {y_arr.shape}."
        )
    if X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] < _MIN_EJEMPLOS:
        raise ValueError(
            "X_train e y_train deben tener la misma cantidad no nula de filas: "
            f"{X_arr.shape[0]} != {y_arr.shape[0]}."
        )

    n_pos = int(np.sum(y_arr == _CLASE_POSITIVA))
    n_neg = int(np.sum(y_arr == _CLASE_NEGATIVA))
    if (n_pos + n_neg) != y_arr.shape[0]:
        raise ValueError("y_train solo puede contener etiquetas binarias 0 y 1.")
    if n_pos < _MIN_EJEMPLOS or n_neg < _MIN_EJEMPLOS:
        raise ValueError("Se requieren ejemplos de ambas clases (0 y 1) en y_train.")
    if n_pos >= n_neg:
        raise ValueError(f"La clase positiva debe ser minoritaria (n_pos={n_pos} < n_neg={n_neg}).")
    return n_pos, n_neg


def sobremuestrear_train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    ratio: float = 1.0,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Sobremuestrea con reemplazo la clase positiva exclusivamente en ``train``."""
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.int64)
    n_pos, n_neg = _validar_entradas_sobremuestreo(X_arr, y_arr, ratio)

    objetivo_positivos = max(n_pos, round(n_neg * ratio))
    n_extra = objetivo_positivos - n_pos
    rng = np.random.default_rng(random_state)

    if n_extra > 0:
        indices_pos = np.flatnonzero(y_arr == _CLASE_POSITIVA)
        indices_extra = rng.choice(indices_pos, size=n_extra, replace=True)
        X_combinado = np.vstack([X_arr, X_arr[indices_extra]])
        y_combinado = np.concatenate([y_arr, y_arr[indices_extra]])
    else:
        X_combinado = X_arr.copy()
        y_combinado = y_arr.copy()

    orden = rng.permutation(len(y_combinado))
    return np.array(X_combinado[orden], copy=True), np.array(y_combinado[orden], copy=True)


def _construir_red_densa(
    n_features: int,
    config: ConfigExperimentoDesbalance,
) -> keras.Model:
    """Construye la red densa homogénea con L2, Dropout y salida sigmoide."""
    capas: list[keras.layers.Layer] = [keras.Input(shape=(n_features,))]
    for unidades in config.capas_ocultas:
        capas.append(
            keras.layers.Dense(
                unidades,
                activation="relu",
                kernel_regularizer=keras.regularizers.l2(config.l2_reg),
            )
        )
        capas.append(keras.layers.Dropout(config.dropout_rate))
    capas.append(keras.layers.Dense(_UNIDADES_SALIDA, activation="sigmoid"))

    modelo = keras.Sequential(capas)
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss="binary_crossentropy",
    )
    return modelo


def _calcular_pesos_balanceados(y_train: np.ndarray) -> dict[int, float]:
    """Calcula pesos inversamente proporcionales a la frecuencia de cada clase en ``train``."""
    n_total = len(y_train)
    n_neg = int(np.sum(y_train == _CLASE_NEGATIVA))
    n_pos = int(np.sum(y_train == _CLASE_POSITIVA))
    if n_neg < _MIN_EJEMPLOS or n_pos < _MIN_EJEMPLOS:
        raise ValueError("Se requieren ejemplos positivos y negativos en train para class_weight.")
    return {
        _CLASE_NEGATIVA: float(n_total / (_FACTOR_BALANCEO_BINARIO * n_neg)),
        _CLASE_POSITIVA: float(n_total / (_FACTOR_BALANCEO_BINARIO * n_pos)),
    }


def _preparar_datos_estrategia(
    estrategia: str,
    datos: _DatosSplit,
    config: ConfigExperimentoDesbalance,
) -> tuple[np.ndarray, np.ndarray, dict[int, float] | None]:
    """Prepara ``(X_fit, y_fit, class_weight)`` para una estrategia sin tocar ``val``/``test``."""
    if estrategia == "class_weight":
        return datos.X_train, datos.y_train, _calcular_pesos_balanceados(datos.y_train)
    if estrategia == "sobremuestreo_train":
        X_res, y_res = sobremuestrear_train(
            datos.X_train,
            datos.y_train,
            ratio=config.ratio_sobremuestreo,
            random_state=config.random_state,
        )
        return X_res, y_res, None
    return datos.X_train, datos.y_train, None


def _entrenar_y_evaluar_estrategia(
    estrategia: str,
    datos: _DatosSplit,
    config: ConfigExperimentoDesbalance,
) -> ResultadoEstrategiaDesbalance:
    """Entrena una instancia fresca de la red densa y evalúa ``train`` original vs ``val``."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(config.random_state)

    X_fit, y_fit, class_weight = _preparar_datos_estrategia(estrategia, datos, config)
    modelo = _construir_red_densa(datos.X_train.shape[1], config)
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.patience,
        restore_best_weights=True,
    )
    historial = modelo.fit(
        X_fit,
        y_fit,
        validation_data=(datos.X_val, datos.y_val),
        epochs=config.epochs,
        batch_size=config.batch_size,
        class_weight=class_weight,
        callbacks=[early_stopping],
        verbose=0,
    )

    y_proba_train = np.asarray(modelo.predict(datos.X_train, verbose=0), dtype=np.float64).reshape(
        -1
    )
    y_proba_val = np.asarray(modelo.predict(datos.X_val, verbose=0), dtype=np.float64).reshape(-1)

    if estrategia == "sin_tratamiento":
        umbral_evaluado = float(DEFAULT_UMBRAL)
        metricas_val = calcular_metricas(datos.y_val, y_proba_val, umbral=umbral_evaluado)
    else:
        umbral_evaluado, metricas_val = optimizar_umbral(
            datos.y_val,
            y_proba_val,
            precision_minima=config.precision_minima,
        )

    metricas_train = calcular_metricas(datos.y_train, y_proba_train, umbral=umbral_evaluado)
    brecha = calcular_brecha_generalizacion(metricas_train, metricas_val)
    epocas_entrenadas = len(historial.history.get("loss", []))

    return ResultadoEstrategiaDesbalance(
        estrategia=estrategia,
        n_train_efectivo=len(y_fit),
        positivos_train_efectivo=int(np.sum(y_fit == _CLASE_POSITIVA)),
        umbral_evaluado=float(umbral_evaluado),
        metricas_train=metricas_train,
        metricas_val=metricas_val,
        brecha=brecha,
        epocas_entrenadas=epocas_entrenadas,
    )


def _clave_ranking(resultado: ResultadoEstrategiaDesbalance) -> tuple[float, float, float]:
    """Ordena candidatos priorizando val_recall, luego val_auc_roc y menor brecha_recall."""
    return (
        float(resultado.metricas_val.recall),
        float(resultado.metricas_val.auc_roc),
        -float(resultado.brecha["brecha_recall"]),
    )


def _seleccionar_estrategia_recomendada(
    resultados: tuple[ResultadoEstrategiaDesbalance, ...],
    precision_minima: float,
) -> tuple[str, str]:
    """Aplica la regla objetiva ADR-001/ADR-003 sobre validación y redacta justificación."""
    validos_completos = [
        res
        for res in resultados
        if not bool(res.brecha["alerta_overfitting"])
        and res.metricas_val.precision >= precision_minima
    ]
    solo_precision = [res for res in resultados if res.metricas_val.precision >= precision_minima]
    solo_sin_overfitting = [res for res in resultados if not bool(res.brecha["alerta_overfitting"])]

    if validos_completos:
        elegido = max(validos_completos, key=_clave_ranking)
        criterio = (
            f"cumple simultáneamente control de overfitting (alerta_overfitting=False) "
            f"y precisión mínima en validación (>= {precision_minima:.2f})"
        )
    elif solo_precision:
        elegido = max(solo_precision, key=_clave_ranking)
        criterio = (
            f"ninguna estrategia evitó la alerta de overfitting, por lo que se aplica fallback "
            f"priorizando precisión mínima en validación (>= {precision_minima:.2f})"
        )
    elif solo_sin_overfitting:
        elegido = max(
            solo_sin_overfitting,
            key=lambda res: (float(res.metricas_val.f1), *_clave_ranking(res)),
        )
        criterio = (
            f"ninguna estrategia alcanzó precisión >= {precision_minima:.2f}, por lo que se "
            f"aplica fallback sin alerta de overfitting maximizando val_f1 y val_recall"
        )
    else:
        elegido = max(
            resultados,
            key=lambda res: (float(res.metricas_val.f1), *_clave_ranking(res)),
        )
        criterio = (
            "ninguna estrategia cumplió ambas restricciones; se selecciona la de mejor "
            "equilibrio val_f1/val_recall en validación"
        )

    referencia = next(
        (res for res in resultados if res.estrategia == "sin_tratamiento"),
        elegido,
    )
    justificacion = (
        f"Se recomienda '{elegido.estrategia}' en validación porque {criterio}. "
        f"Alcanzó val_recall={elegido.metricas_val.recall:.4f}, "
        f"val_precision={elegido.metricas_val.precision:.4f}, "
        f"val_f1={elegido.metricas_val.f1:.4f} y val_auc_roc={elegido.metricas_val.auc_roc:.4f} "
        f"con umbral={elegido.umbral_evaluado:.2f} "
        f"(brecha_recall={float(elegido.brecha['brecha_recall']):.4f}, "
        f"brecha_auc_roc={float(elegido.brecha['brecha_auc_roc']):.4f}). "
        f"Frente a 'sin_tratamiento' (val_recall={referencia.metricas_val.recall:.4f}, "
        f"val_precision={referencia.metricas_val.precision:.4f}, "
        f"val_auc_roc={referencia.metricas_val.auc_roc:.4f}), el tratamiento del desbalance "
        f"se evalúa exclusivamente sobre validación manteniendo intacto el conjunto de test."
    )
    return elegido.estrategia, justificacion


def comparar_estrategias_desbalance(
    df: pd.DataFrame,
    config: ConfigExperimentoDesbalance | None = None,
) -> ComparativaDesbalance:
    """Compara las 4 estrategias frente al desbalance sobre el mismo split sin tocar ``test``.

    En todas las estrategias, incluidas ``sobremuestreo_train`` (cuyo ajuste de pesos se
    entrena sobre el ``train`` sobremuestreado), ``metricas_train`` y la brecha
    ``train - val`` se evalúan sobre ``(X_train, y_train)`` originales para mantener la
    comparabilidad frente a la distribución real del conjunto de validación.
    """
    cfg = config or ConfigExperimentoDesbalance()
    datos_completos = preparar_splits(
        df,
        test_size=cfg.test_size,
        val_size=cfg.val_size,
        random_state=cfg.random_state,
    )
    datos_train_val = _DatosSplit(
        X_train=datos_completos.X_train,
        y_train=datos_completos.y_train,
        X_val=datos_completos.X_val,
        y_val=datos_completos.y_val,
    )

    resultados = tuple(
        _entrenar_y_evaluar_estrategia(estrategia, datos_train_val, cfg)
        for estrategia in ESTRATEGIAS_DESBALANCE
    )
    estrategia_recomendada, justificacion = _seleccionar_estrategia_recomendada(
        resultados,
        cfg.precision_minima,
    )

    return ComparativaDesbalance(
        resultados=resultados,
        estrategia_recomendada=estrategia_recomendada,
        justificacion=justificacion,
        n_train_original=len(datos_completos.y_train),
        n_val=len(datos_completos.y_val),
        n_test_reservado=len(datos_completos.y_test),
    )


def guardar_comparativa_desbalance(
    comparativa: ComparativaDesbalance,
    ruta: str | Path = DEFAULT_DESBALANCE_PATH,
) -> Path:
    """Serializa la comparativa de estrategias frente al desbalance en formato JSON."""
    path = Path(ruta)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(comparativa.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if DEFAULT_DATA_PATH.is_file():
        df_stroke = cargar_dataset(DEFAULT_DATA_PATH)
        comparativa_local = comparar_estrategias_desbalance(df_stroke)
        ruta_salida = guardar_comparativa_desbalance(comparativa_local)
        _LOGGER.info(
            "Comparativa completada. Recomendada: %s. Guardada en %s",
            comparativa_local.estrategia_recomendada,
            ruta_salida,
        )
    else:
        _LOGGER.warning("Dataset no encontrado en %s; omitiendo ejecución.", DEFAULT_DATA_PATH)
