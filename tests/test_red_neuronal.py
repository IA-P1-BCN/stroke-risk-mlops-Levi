"""Tests unitarios para ``src/red_neuronal.py``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tensorflow import keras

from src.baseline import ConfigBaseline, entrenar_baseline
from src.metricas import DEFAULT_UMBRAL
from src.preprocesado import DEFAULT_DATA_PATH, cargar_dataset, dividir_train_val_test
from src.red_neuronal import (
    DEFAULT_CAPAS_OCULTAS,
    ConfigRedNeuronal,
    ResultadoRedNeuronal,
    calcular_class_weights,
    construir_red_densa,
    entrenar_red_neuronal,
    generar_tabla_comparativa,
    guardar_resumen_red,
)

COLUMNAS_COMPARATIVA_ESPERADAS = [
    "modelo",
    "umbral",
    "val_recall",
    "val_precision",
    "val_f1",
    "val_auc_roc",
    "brecha_recall",
    "brecha_auc_roc",
    "alerta_overfitting",
]


def _crear_dataset_sintetico(n_total: int = 90, n_positivos: int = 18) -> pd.DataFrame:
    """Genera un DataFrame tabular sintético con señal separable para tests de Keras."""
    rng = np.random.default_rng(42)
    y = np.array([1] * n_positivos + [0] * (n_total - n_positivos), dtype=int)
    rng.shuffle(y)

    edades = np.where(
        y == 1,
        rng.uniform(55.0, 82.0, size=n_total),
        rng.uniform(18.0, 65.0, size=n_total),
    ).round(1)
    glucosa = np.where(
        y == 1,
        rng.uniform(140.0, 250.0, size=n_total),
        rng.uniform(60.0, 150.0, size=n_total),
    ).round(2)

    return pd.DataFrame(
        {
            "gender": rng.choice(["Female", "Male"], size=n_total),
            "age": edades,
            "hypertension": rng.choice([0, 1], size=n_total, p=[0.85, 0.15]),
            "heart_disease": rng.choice([0, 1], size=n_total, p=[0.9, 0.1]),
            "ever_married": rng.choice(["Yes", "No"], size=n_total),
            "work_type": rng.choice(
                ["Private", "Self-employed", "children", "Govt_job"],
                size=n_total,
            ),
            "Residence_type": rng.choice(["Urban", "Rural"], size=n_total),
            "avg_glucose_level": glucosa,
            "bmi": rng.uniform(18.0, 40.0, size=n_total).round(1),
            "smoking_status": rng.choice(
                ["never smoked", "Unknown", "formerly smoked", "smokes"],
                size=n_total,
            ),
            "stroke": y,
        }
    )


def _config_rapida(*, usar_class_weight: bool = True) -> ConfigRedNeuronal:
    """Devuelve una configuración ligera de red neuronal para tests unitarios rápidos."""
    return ConfigRedNeuronal(
        capas_ocultas=(8,),
        dropout_rate=0.2,
        l2_reg=1e-3,
        learning_rate=1e-3,
        epochs=2,
        batch_size=16,
        patience=2,
        usar_class_weight=usar_class_weight,
    )


def test_calcular_class_weights_valores_balanceados() -> None:
    """Calcula ``n / (2 * n_c)`` para ambas clases binarias."""
    y_train = np.array([0, 0, 0, 0, 1, 1], dtype=np.int64)
    pesos = calcular_class_weights(y_train)

    assert set(pesos.keys()) == {0, 1}
    assert pesos[0] == pytest.approx(6.0 / (2.0 * 4.0))
    assert pesos[1] == pytest.approx(6.0 / (2.0 * 2.0))


@pytest.mark.parametrize(
    "y_invalido",
    [
        np.array([], dtype=np.int64),
        np.array([0, 0, 0], dtype=np.int64),
        np.array([1, 1, 1], dtype=np.int64),
        np.array([0, 1, 2], dtype=np.int64),
    ],
)
def test_calcular_class_weights_rechaza_entrada_invalida(y_invalido: np.ndarray) -> None:
    """Lanza ``ValueError`` si falta alguna clase, está vacío o tiene etiquetas inválidas."""
    with pytest.raises(ValueError, match="y_train"):
        calcular_class_weights(y_invalido)


def test_construir_red_densa_arquitectura_por_defecto_y_sin_dropout() -> None:
    """Verifica capas Dense + Dropout + salida sigmoide y omisión de Dropout si rate=0."""
    modelo = construir_red_densa(14)
    assert isinstance(modelo, keras.Model)
    assert tuple(modelo.input_shape) == (None, 14)
    assert tuple(modelo.output_shape) == (None, 1)

    capas_dense = [capa for capa in modelo.layers if isinstance(capa, keras.layers.Dense)]
    capas_dropout = [capa for capa in modelo.layers if isinstance(capa, keras.layers.Dropout)]
    assert [capa.units for capa in capas_dense] == [*DEFAULT_CAPAS_OCULTAS, 1]
    assert len(capas_dropout) == len(DEFAULT_CAPAS_OCULTAS)
    assert capas_dense[0].kernel_regularizer is not None

    cfg_sin_dropout = ConfigRedNeuronal(capas_ocultas=(8,), dropout_rate=0.0)
    modelo_sin_dropout = construir_red_densa(10, cfg_sin_dropout)
    assert not any(isinstance(capa, keras.layers.Dropout) for capa in modelo_sin_dropout.layers)


def test_construir_red_densa_valida_parametros() -> None:
    """Rechaza ``n_features <= 0``, ``dropout_rate`` fuera de rango o capas vacías."""
    with pytest.raises(ValueError, match="n_features"):
        construir_red_densa(0)
    with pytest.raises(ValueError, match="n_features"):
        construir_red_densa(-3)
    with pytest.raises(ValueError, match="dropout_rate"):
        construir_red_densa(10, ConfigRedNeuronal(dropout_rate=1.0))
    with pytest.raises(ValueError, match="capas_ocultas"):
        construir_red_densa(10, ConfigRedNeuronal(capas_ocultas=()))


@pytest.mark.parametrize("usar_class_weight", [True, False])
def test_entrenar_red_neuronal_con_y_sin_class_weight(usar_class_weight: bool) -> None:
    """Entrena con y sin ``class_weight`` y valida historia, métricas y ``to_dict``."""
    df = _crear_dataset_sintetico(n_total=90, n_positivos=18)
    cfg = _config_rapida(usar_class_weight=usar_class_weight)

    resultado = entrenar_red_neuronal(df, cfg)

    assert isinstance(resultado, ResultadoRedNeuronal)
    if usar_class_weight:
        assert resultado.class_weight is not None
        assert set(resultado.class_weight.keys()) == {0, 1}
    else:
        assert resultado.class_weight is None

    assert 1 <= resultado.epocas_entrenadas <= cfg.epochs
    assert "loss" in resultado.historia
    assert "val_loss" in resultado.historia
    assert len(resultado.historia["loss"]) == resultado.epocas_entrenadas
    assert len(resultado.historia["val_loss"]) == resultado.epocas_entrenadas
    assert resultado.umbral_default == pytest.approx(DEFAULT_UMBRAL)
    assert 0.05 <= resultado.umbral_optimo <= 0.95
    assert resultado.n_train + resultado.n_val + resultado.n_test_reservado == len(df)

    resumen = resultado.to_dict()
    assert resumen["epocas_entrenadas"] == resultado.epocas_entrenadas
    assert resumen["n_test_reservado"] == resultado.n_test_reservado
    assert "historia" in resumen
    assert "metricas_val_optimo" in resumen


def test_contaminar_test_no_altera_pesos_ni_metricas_keras() -> None:
    """Garantiza que ``df_test`` nunca se evalúa ni contamina pesos, umbral ni métricas."""
    df_base = _crear_dataset_sintetico(n_total=90, n_positivos=18)
    _, _, df_test_ref = dividir_train_val_test(
        df_base,
        test_size=0.15,
        val_size=0.15,
        random_state=42,
    )

    df_contaminado = df_base.copy()
    df_contaminado.loc[df_test_ref.index, "age"] = 9999.0
    df_contaminado.loc[df_test_ref.index, "avg_glucose_level"] = 9999.0
    df_contaminado.loc[df_test_ref.index, "bmi"] = 500.0
    df_contaminado.loc[df_test_ref.index, "smoking_status"] = "smokes"

    cfg = _config_rapida(usar_class_weight=True)
    res_base = entrenar_red_neuronal(df_base, cfg)
    res_contam = entrenar_red_neuronal(df_contaminado, cfg)

    pesos_base = res_base.modelo.get_weights()
    pesos_contam = res_contam.modelo.get_weights()
    assert len(pesos_base) == len(pesos_contam)
    for w_base, w_contam in zip(pesos_base, pesos_contam, strict=True):
        np.testing.assert_allclose(w_base, w_contam)

    assert res_base.umbral_optimo == res_contam.umbral_optimo
    assert res_base.metricas_train_default == res_contam.metricas_train_default
    assert res_base.metricas_val_default == res_contam.metricas_val_default
    assert res_base.metricas_train_optimo == res_contam.metricas_train_optimo
    assert res_base.metricas_val_optimo == res_contam.metricas_val_optimo
    assert res_base.brecha_default == res_contam.brecha_default
    assert res_base.brecha_optimo == res_contam.brecha_optimo
    assert res_base.n_test_reservado == res_contam.n_test_reservado


def test_generar_tabla_comparativa_y_guardar_resumen(tmp_path: Path) -> None:
    """Valida la tabla comparativa (4 filas, 9 columnas) y el guardado JSON en ``tmp_path``."""
    df = _crear_dataset_sintetico(n_total=90, n_positivos=18)
    resultado_baseline = entrenar_baseline(df, ConfigBaseline())
    resultado_red = entrenar_red_neuronal(df, _config_rapida())

    tabla = generar_tabla_comparativa(resultado_baseline, resultado_red)
    assert isinstance(tabla, pd.DataFrame)
    assert len(tabla) == 4
    assert list(tabla.columns) == COLUMNAS_COMPARATIVA_ESPERADAS
    assert tabla["umbral"].iloc[0] == pytest.approx(resultado_baseline.umbral_default)
    assert tabla["umbral"].iloc[1] == pytest.approx(resultado_baseline.umbral_optimo)
    assert tabla["umbral"].iloc[2] == pytest.approx(resultado_red.umbral_default)
    assert tabla["umbral"].iloc[3] == pytest.approx(resultado_red.umbral_optimo)

    ruta_destino = tmp_path / "modelos" / "keras_baseline_metricas.json"
    ruta_guardada = guardar_resumen_red(resultado_red, ruta_destino)
    assert ruta_guardada == ruta_destino
    assert ruta_guardada.is_file()

    contenido = json.loads(ruta_guardada.read_text(encoding="utf-8"))
    assert contenido["umbral_default"] == pytest.approx(resultado_red.umbral_default)
    assert contenido["umbral_optimo"] == pytest.approx(resultado_red.umbral_optimo)
    assert contenido["n_test_reservado"] == resultado_red.n_test_reservado
    assert contenido["epocas_entrenadas"] == resultado_red.epocas_entrenadas


@pytest.mark.skipif(
    not DEFAULT_DATA_PATH.is_file(),
    reason="El CSV local data/stroke_dataset.csv no está presente en CI.",
)
def test_red_neuronal_en_dataset_real_si_existe() -> None:
    """Valida el entrenamiento de la red neuronal sobre ``data/stroke_dataset.csv``."""
    df_real = cargar_dataset(DEFAULT_DATA_PATH)
    cfg = ConfigRedNeuronal(epochs=5, patience=3)
    resultado = entrenar_red_neuronal(df_real, cfg)

    assert resultado.n_train + resultado.n_val + resultado.n_test_reservado == len(df_real)
    assert 1 <= resultado.epocas_entrenadas <= cfg.epochs
    assert 0.5 < resultado.metricas_val_default.auc_roc <= 1.0
    assert 0.0 <= resultado.metricas_val_optimo.recall <= 1.0
