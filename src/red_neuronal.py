"""Primera red neuronal densa en Keras y tabla comparativa frente al baseline."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tensorflow import keras

from src.baseline import ResultadoBaseline
from src.metricas import (
    DEFAULT_PRECISION_MINIMA,
    DEFAULT_UMBRAL,
    MetricasClasificacion,
    calcular_brecha_generalizacion,
    calcular_metricas,
    optimizar_umbral,
)
from src.preprocesado import DEFAULT_DATA_PATH, cargar_dataset, preparar_splits

DEFAULT_CAPAS_OCULTAS = (32, 16)
DEFAULT_DROPOUT = 0.3
DEFAULT_L2 = 1e-3
DEFAULT_LR = 1e-3
DEFAULT_EPOCHS = 60
DEFAULT_BATCH_SIZE = 32
DEFAULT_PATIENCE = 10
DEFAULT_KERAS_METRICS_PATH = Path("modelos/keras_baseline_metricas.json")

_CLASE_NEGATIVA = 0
_CLASE_POSITIVA = 1
_NUM_CLASES = 2
_MIN_FEATURES = 1
_MIN_DROPOUT = 0.0
_MAX_DROPOUT = 1.0

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConfigRedNeuronal:
    """Configuración inmutable de arquitectura, entrenamiento y partición de la red Keras."""

    capas_ocultas: tuple[int, ...] = DEFAULT_CAPAS_OCULTAS
    dropout_rate: float = DEFAULT_DROPOUT
    l2_reg: float = DEFAULT_L2
    learning_rate: float = DEFAULT_LR
    epochs: int = DEFAULT_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE
    patience: int = DEFAULT_PATIENCE
    usar_class_weight: bool = True
    test_size: float = 0.15
    val_size: float = 0.15
    random_state: int = 42
    precision_minima: float = DEFAULT_PRECISION_MINIMA


@dataclass(frozen=True)
class ResultadoRedNeuronal:
    """Contenedor inmutable con el modelo Keras entrenado y su evaluación en train/val."""

    modelo: Any
    config: ConfigRedNeuronal
    class_weight: dict[int, float] | None
    epocas_entrenadas: int
    historia: dict[str, list[float]]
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

    def to_dict(self) -> dict[str, Any]:
        """Serializa el resultado de la red (sin el objeto Keras) a formato JSON."""
        return {
            "modelo": type(self.modelo).__name__,
            "config": {
                "capas_ocultas": [int(unidades) for unidades in self.config.capas_ocultas],
                "dropout_rate": float(self.config.dropout_rate),
                "l2_reg": float(self.config.l2_reg),
                "learning_rate": float(self.config.learning_rate),
                "epochs": int(self.config.epochs),
                "batch_size": int(self.config.batch_size),
                "patience": int(self.config.patience),
                "usar_class_weight": bool(self.config.usar_class_weight),
                "test_size": float(self.config.test_size),
                "val_size": float(self.config.val_size),
                "random_state": int(self.config.random_state),
                "precision_minima": float(self.config.precision_minima),
            },
            "class_weight": (
                {int(clase): float(peso) for clase, peso in self.class_weight.items()}
                if self.class_weight is not None
                else None
            ),
            "epocas_entrenadas": int(self.epocas_entrenadas),
            "historia": {
                clave: [float(valor) for valor in valores]
                for clave, valores in self.historia.items()
            },
            "umbral_default": float(self.umbral_default),
            "umbral_optimo": float(self.umbral_optimo),
            "n_train": int(self.n_train),
            "n_val": int(self.n_val),
            "n_test_reservado": int(self.n_test_reservado),
            "metricas_train_default": self.metricas_train_default.to_dict(),
            "metricas_val_default": self.metricas_val_default.to_dict(),
            "metricas_train_optimo": self.metricas_train_optimo.to_dict(),
            "metricas_val_optimo": self.metricas_val_optimo.to_dict(),
            "brecha_default": dict(self.brecha_default),
            "brecha_optimo": dict(self.brecha_optimo),
        }


def calcular_class_weights(y_train: np.ndarray) -> dict[int, float]:
    """Calcula pesos balanceados ``{0: n / (2 * n_0), 1: n / (2 * n_1)}`` para ``y_train``."""
    y_arr = np.asarray(y_train, dtype=np.int64).ravel()
    if y_arr.size == 0:
        raise ValueError("y_train no puede estar vacío.")

    n_0 = int(np.sum(y_arr == _CLASE_NEGATIVA))
    n_1 = int(np.sum(y_arr == _CLASE_POSITIVA))
    if n_0 == 0 or n_1 == 0 or (n_0 + n_1) != int(y_arr.size):
        raise ValueError("y_train debe contener exclusivamente ejemplos de ambas clases (0 y 1).")

    n_total = int(y_arr.size)
    return {
        _CLASE_NEGATIVA: float(n_total / (_NUM_CLASES * n_0)),
        _CLASE_POSITIVA: float(n_total / (_NUM_CLASES * n_1)),
    }


def construir_red_densa(
    n_features: int,
    config: ConfigRedNeuronal | None = None,
) -> keras.Model:
    """Construye y compila un MLP binario en Keras con regularización L2 y Dropout."""
    if n_features < _MIN_FEATURES:
        raise ValueError(f"n_features debe ser al menos {_MIN_FEATURES}; recibido {n_features}.")

    cfg = config if config is not None else ConfigRedNeuronal()
    if not (_MIN_DROPOUT <= cfg.dropout_rate < _MAX_DROPOUT):
        raise ValueError(f"dropout_rate debe estar en [0.0, 1.0); recibido {cfg.dropout_rate}.")
    if not cfg.capas_ocultas or any(unidades < _MIN_FEATURES for unidades in cfg.capas_ocultas):
        raise ValueError("capas_ocultas debe contener al menos una capa con unidades positivas.")

    capas: list[Any] = [keras.Input(shape=(n_features,))]
    for unidades in cfg.capas_ocultas:
        capas.append(
            keras.layers.Dense(
                unidades,
                activation="relu",
                kernel_regularizer=keras.regularizers.l2(cfg.l2_reg),
            )
        )
        if cfg.dropout_rate > _MIN_DROPOUT:
            capas.append(keras.layers.Dropout(cfg.dropout_rate))

    capas.append(keras.layers.Dense(1, activation="sigmoid"))

    modelo = keras.Sequential(capas)
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc")],
    )
    return modelo


def entrenar_red_neuronal(
    df: pd.DataFrame,
    config: ConfigRedNeuronal | None = None,
) -> ResultadoRedNeuronal:
    """Entrena la red Keras en ``train``, ajusta umbral en ``val`` y reserva ``test``."""
    cfg = config if config is not None else ConfigRedNeuronal()
    keras.utils.set_random_seed(cfg.random_state)

    datos = preparar_splits(
        df,
        test_size=cfg.test_size,
        val_size=cfg.val_size,
        random_state=cfg.random_state,
    )

    class_weight = calcular_class_weights(datos.y_train) if cfg.usar_class_weight else None
    modelo = construir_red_densa(int(datos.X_train.shape[1]), cfg)

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=cfg.patience,
        restore_best_weights=True,
    )
    history_callback = modelo.fit(
        datos.X_train,
        datos.y_train,
        validation_data=(datos.X_val, datos.y_val),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        class_weight=class_weight,
        callbacks=[early_stopping],
        verbose=0,
    )

    raw_history: dict[str, Any] = dict(history_callback.history)
    historia: dict[str, list[float]] = {
        str(clave): [float(valor) for valor in valores] for clave, valores in raw_history.items()
    }
    epocas_entrenadas = len(historia.get("loss", []))

    y_proba_train = np.asarray(modelo.predict(datos.X_train, verbose=0), dtype=np.float64).ravel()
    y_proba_val = np.asarray(modelo.predict(datos.X_val, verbose=0), dtype=np.float64).ravel()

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

    return ResultadoRedNeuronal(
        modelo=modelo,
        config=cfg,
        class_weight=class_weight,
        epocas_entrenadas=epocas_entrenadas,
        historia=historia,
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
    )


def _fila_comparativa(
    nombre_modelo: str,
    metricas_val: MetricasClasificacion,
    brecha: dict[str, float | bool],
) -> dict[str, Any]:
    """Construye una fila normalizada para la tabla comparativa en validación."""
    return {
        "modelo": nombre_modelo,
        "umbral": float(metricas_val.umbral),
        "val_recall": float(metricas_val.recall),
        "val_precision": float(metricas_val.precision),
        "val_f1": float(metricas_val.f1),
        "val_auc_roc": float(metricas_val.auc_roc),
        "brecha_recall": float(brecha["brecha_recall"]),
        "brecha_auc_roc": float(brecha["brecha_auc_roc"]),
        "alerta_overfitting": bool(brecha["alerta_overfitting"]),
    }


def generar_tabla_comparativa(
    baseline: ResultadoBaseline,
    red: ResultadoRedNeuronal,
) -> pd.DataFrame:
    """Compara Baseline y Red Neuronal Keras con umbral ``0.50`` y umbral óptimo en ``val``."""
    filas = [
        _fila_comparativa(
            "Baseline (umbral 0.50)",
            baseline.metricas_val_default,
            baseline.brecha_default,
        ),
        _fila_comparativa(
            "Baseline (umbral óptimo)",
            baseline.metricas_val_optimo,
            baseline.brecha_optimo,
        ),
        _fila_comparativa(
            "Red Neuronal Keras (umbral 0.50)",
            red.metricas_val_default,
            red.brecha_default,
        ),
        _fila_comparativa(
            "Red Neuronal Keras (umbral óptimo)",
            red.metricas_val_optimo,
            red.brecha_optimo,
        ),
    ]
    return pd.DataFrame(filas)


def guardar_resumen_red(
    resultado: ResultadoRedNeuronal,
    ruta: str | Path = DEFAULT_KERAS_METRICS_PATH,
) -> Path:
    """Guarda el resumen serializado de la red neuronal en formato JSON."""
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
        resultado_red = entrenar_red_neuronal(df_stroke)
        ruta_salida = guardar_resumen_red(resultado_red)
        _LOGGER.info(
            "Red neuronal entrenada (%d épocas, val recall=%.4f, AUC=%.4f, umbral óptimo=%.2f). "
            "Resumen en %s",
            resultado_red.epocas_entrenadas,
            resultado_red.metricas_val_optimo.recall,
            resultado_red.metricas_val_optimo.auc_roc,
            resultado_red.umbral_optimo,
            ruta_salida,
        )
    else:
        _LOGGER.warning("Dataset no encontrado en %s; omitiendo ejecución.", DEFAULT_DATA_PATH)
