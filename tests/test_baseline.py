"""Tests unitarios para ``src/metricas.py`` y ``src/baseline.py``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.baseline import (
    ConfigBaseline,
    ResultadoBaseline,
    crear_modelo_baseline,
    entrenar_baseline,
    guardar_resumen_baseline,
)
from src.metricas import (
    DEFAULT_UMBRAL,
    MetricasClasificacion,
    calcular_brecha_generalizacion,
    calcular_metricas,
    optimizar_umbral,
)
from src.preprocesado import DEFAULT_DATA_PATH, cargar_dataset, dividir_train_val_test


def _crear_dataset_sintetico(n_total: int = 200, n_positivos: int = 24) -> pd.DataFrame:
    """Genera un DataFrame tabular sintético con señal separable para tests del baseline."""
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


@pytest.mark.parametrize("umbral_invalido", [0.0, 1.0, -0.1, 1.5])
def test_calcular_metricas_rechaza_umbral_fuera_de_rango(umbral_invalido: float) -> None:
    """Lanza ``ValueError`` si el umbral no está estrictamente entre 0 y 1."""
    y_true = np.array([0, 1, 0, 1])
    y_proba = np.array([0.1, 0.9, 0.2, 0.8])
    with pytest.raises(ValueError, match="umbral"):
        calcular_metricas(y_true, y_proba, umbral=umbral_invalido)


def test_calcular_metricas_valida_dimensiones_y_vacios() -> None:
    """Rechaza vectores de distinta longitud o vacíos."""
    with pytest.raises(ValueError, match="dimensiones"):
        calcular_metricas(np.array([0, 1]), np.array([0.2, 0.5, 0.8]))
    with pytest.raises(ValueError, match="vacíos"):
        calcular_metricas(np.array([]), np.array([]))


def test_calcular_metricas_valores_exactos_y_to_dict() -> None:
    """Comprueba matriz de confusión, métricas exactas y serialización ``to_dict``."""
    y_true = np.array([1, 1, 0, 0, 0, 0])
    y_proba = np.array([0.9, 0.4, 0.7, 0.3, 0.2, 0.1])

    metricas = calcular_metricas(y_true, y_proba, umbral=0.5)

    assert metricas.tp == 1
    assert metricas.fn == 1
    assert metricas.fp == 1
    assert metricas.tn == 3
    assert metricas.recall == pytest.approx(0.5)
    assert metricas.precision == pytest.approx(0.5)
    assert metricas.f1 == pytest.approx(0.5)
    assert metricas.auc_roc == pytest.approx(7.0 / 8.0)
    assert metricas.umbral == pytest.approx(0.5)

    diccionario = metricas.to_dict()
    assert diccionario == {
        "recall": pytest.approx(0.5),
        "precision": pytest.approx(0.5),
        "f1": pytest.approx(0.5),
        "auc_roc": pytest.approx(7.0 / 8.0),
        "umbral": 0.5,
        "tn": 3,
        "fp": 1,
        "fn": 1,
        "tp": 1,
    }


def test_calcular_metricas_sin_positivos_predichos_devuelve_cero() -> None:
    """Si ningún ejemplo supera el umbral, recall/precision/f1 valen 0.0."""
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.3, 0.4])

    metricas = calcular_metricas(y_true, y_proba, umbral=0.9)
    assert metricas.tp == 0
    assert metricas.fp == 0
    assert metricas.recall == 0.0
    assert metricas.precision == 0.0
    assert metricas.f1 == 0.0


def test_optimizar_umbral_con_candidatos_validos() -> None:
    """Elige el umbral que maximiza recall respetando ``precision_minima``."""
    y_val = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    # A umbral 0.3: tp=3, fp=3 -> recall=1.0, precision=0.5
    # A umbral 0.6: tp=2, fp=0 -> recall=2/3, precision=1.0
    y_proba = np.array([0.8, 0.7, 0.35, 0.45, 0.40, 0.35, 0.1, 0.1, 0.05, 0.05])
    grid = np.array([0.3, 0.6, 0.85])

    umbral_opt, metricas = optimizar_umbral(
        y_val,
        y_proba,
        precision_minima=0.4,
        umbrales=grid,
    )

    assert umbral_opt == pytest.approx(0.3)
    assert metricas.recall == pytest.approx(1.0)
    assert metricas.precision == pytest.approx(0.5)


def test_optimizar_umbral_desempata_por_f1_y_precision() -> None:
    """Ante mismo recall válido, selecciona el umbral con mejor F1/precisión."""
    y_val = np.array([1, 1, 0, 0, 0])
    # A umbral 0.2: tp=2, fp=2 -> recall=1.0, precision=0.5, f1=2/3
    # A umbral 0.5: tp=2, fp=1 -> recall=1.0, precision=2/3, f1=0.8
    y_proba = np.array([0.9, 0.6, 0.55, 0.3, 0.1])

    umbral_opt, metricas = optimizar_umbral(
        y_val,
        y_proba,
        precision_minima=0.4,
        umbrales=np.array([0.2, 0.5]),
    )

    assert umbral_opt == pytest.approx(0.5)
    assert metricas.precision == pytest.approx(2.0 / 3.0)


def test_optimizar_umbral_fallback_cuando_ninguno_alcanza_precision_minima() -> None:
    """Si ningún umbral logra ``precision_minima``, maximiza ``f1`` (desempate ``recall``)."""
    y_val = np.array([1, 0, 0, 0, 0, 0])
    # A umbral 0.4: tp=1, fp=2 -> precision=1/3, recall=1.0, f1=0.5
    # A umbral 0.7: tp=1, fp=1 -> precision=0.5, recall=1.0, f1=2/3
    # A umbral 0.9: tp=0, fp=0 -> precision=0.0, recall=0.0, f1=0.0
    y_proba = np.array([0.8, 0.75, 0.45, 0.2, 0.1, 0.05])

    umbral_opt, metricas = optimizar_umbral(
        y_val,
        y_proba,
        precision_minima=0.9,
        umbrales=np.array([0.4, 0.7, 0.9]),
    )

    assert umbral_opt == pytest.approx(0.7)
    assert metricas.f1 == pytest.approx(2.0 / 3.0)


def test_optimizar_umbral_valida_parametros() -> None:
    """Rechaza ``precision_minima`` fuera de [0, 1] o rejilla vacía."""
    y_val = np.array([0, 1])
    y_proba = np.array([0.2, 0.8])

    with pytest.raises(ValueError, match="precision_minima"):
        optimizar_umbral(y_val, y_proba, precision_minima=1.2)
    with pytest.raises(ValueError, match="rejilla"):
        optimizar_umbral(y_val, y_proba, umbrales=np.array([]))


def test_calcular_brecha_generalizacion_con_y_sin_alerta() -> None:
    """Calcula diferencias train - eval y activa ``alerta_overfitting`` solo si > 0.05."""
    m_train = MetricasClasificacion(
        recall=0.80,
        precision=0.30,
        f1=0.44,
        auc_roc=0.85,
        umbral=0.5,
        tn=80,
        fp=10,
        fn=2,
        tp=8,
    )
    m_val_sin_alerta = MetricasClasificacion(
        recall=0.77,  # brecha 0.03 <= 0.05 -> NO supera > 0.05
        precision=0.28,
        f1=0.41,
        auc_roc=0.82,  # brecha 0.03
        umbral=0.5,
        tn=18,
        fp=3,
        fn=1,
        tp=3,
    )
    m_val_con_alerta = MetricasClasificacion(
        recall=0.72,  # brecha 0.08 > 0.05 -> SÍ alerta
        precision=0.25,
        f1=0.37,
        auc_roc=0.83,
        umbral=0.5,
        tn=17,
        fp=4,
        fn=1,
        tp=3,
    )

    sin_alerta = calcular_brecha_generalizacion(m_train, m_val_sin_alerta)
    assert sin_alerta["brecha_recall"] == pytest.approx(0.03)
    assert sin_alerta["brecha_precision"] == pytest.approx(0.02)
    assert sin_alerta["brecha_f1"] == pytest.approx(0.03)
    assert sin_alerta["brecha_auc_roc"] == pytest.approx(0.03)
    assert sin_alerta["alerta_overfitting"] is False

    con_alerta = calcular_brecha_generalizacion(m_train, m_val_con_alerta)
    assert con_alerta["brecha_recall"] == pytest.approx(0.08)
    assert con_alerta["alerta_overfitting"] is True

    # Límite exacto en binario (0.75 - 0.50 == 0.25): igualdad estricta no dispara alerta.
    m_train_borde = MetricasClasificacion(0.75, 0.5, 0.6, 0.75, 0.5, 10, 1, 1, 3)
    m_eval_borde = MetricasClasificacion(0.50, 0.5, 0.5, 0.50, 0.5, 10, 1, 2, 2)
    en_borde = calcular_brecha_generalizacion(m_train_borde, m_eval_borde, umbral_alerta=0.25)
    assert en_borde["alerta_overfitting"] is False


def test_crear_modelo_baseline_respeta_config() -> None:
    """Instancia ``LogisticRegression`` con los hiperparámetros configurados."""
    cfg = ConfigBaseline(c_reg=0.25, max_iter=500, random_state=7, class_weight=None)
    modelo = crear_modelo_baseline(cfg)

    assert isinstance(modelo, LogisticRegression)
    c_modelo = float(modelo.C)
    assert c_modelo == pytest.approx(0.25)
    assert modelo.max_iter == 500
    assert modelo.random_state == 7
    assert modelo.class_weight is None


def test_entrenar_baseline_con_dataset_sintetico() -> None:
    """Entrena el baseline, optimiza umbral en val y ordena coeficientes por magnitud."""
    df = _crear_dataset_sintetico(n_total=200, n_positivos=24)
    resultado = entrenar_baseline(df)

    assert isinstance(resultado, ResultadoBaseline)
    assert resultado.umbral_default == pytest.approx(DEFAULT_UMBRAL)
    assert 0.05 <= resultado.umbral_optimo <= 0.95
    assert resultado.n_train + resultado.n_val + resultado.n_test_reservado == len(df)
    assert resultado.n_test_reservado == 30
    assert len(resultado.coeficientes_top) == len(resultado.feature_names)

    magnitudes = [abs(coef) for _, coef in resultado.coeficientes_top]
    assert magnitudes == sorted(magnitudes, reverse=True)

    resumen = resultado.to_dict()
    assert resumen["modelo"] == "LogisticRegression"
    assert resumen["n_test_reservado"] == 30
    assert len(resumen["coeficientes_top"]) == len(resultado.feature_names)


def test_contaminar_test_no_altera_pesos_ni_metricas() -> None:
    """Garantiza que ``df_test`` nunca se usa ni contamina pesos, umbral ni métricas."""
    df_base = _crear_dataset_sintetico(n_total=200, n_positivos=24)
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

    res_base = entrenar_baseline(df_base)
    res_contam = entrenar_baseline(df_contaminado)

    np.testing.assert_allclose(res_base.modelo.coef_, res_contam.modelo.coef_)
    np.testing.assert_allclose(res_base.modelo.intercept_, res_contam.modelo.intercept_)
    assert res_base.umbral_optimo == res_contam.umbral_optimo
    assert res_base.metricas_train_default == res_contam.metricas_train_default
    assert res_base.metricas_val_default == res_contam.metricas_val_default
    assert res_base.metricas_train_optimo == res_contam.metricas_train_optimo
    assert res_base.metricas_val_optimo == res_contam.metricas_val_optimo
    assert res_base.brecha_default == res_contam.brecha_default
    assert res_base.brecha_optimo == res_contam.brecha_optimo
    assert res_base.n_test_reservado == res_contam.n_test_reservado


def test_guardar_resumen_baseline_serializa_json_en_tmp_path(tmp_path: Path) -> None:
    """Guarda el resumen JSON creando carpetas intermedias y preservando los valores."""
    df = _crear_dataset_sintetico(n_total=160, n_positivos=20)
    resultado = entrenar_baseline(df)
    ruta_destino = tmp_path / "modelos" / "baseline_metricas.json"

    ruta_guardada = guardar_resumen_baseline(resultado, ruta_destino)

    assert ruta_guardada == ruta_destino
    assert ruta_guardada.is_file()
    contenido = json.loads(ruta_guardada.read_text(encoding="utf-8"))
    assert contenido["umbral_default"] == pytest.approx(resultado.umbral_default)
    assert contenido["umbral_optimo"] == pytest.approx(resultado.umbral_optimo)
    assert contenido["n_train"] == resultado.n_train
    assert contenido["n_val"] == resultado.n_val
    assert contenido["n_test_reservado"] == resultado.n_test_reservado
    assert contenido["metricas_val_optimo"]["recall"] == pytest.approx(
        resultado.metricas_val_optimo.recall
    )


@pytest.mark.skipif(
    not DEFAULT_DATA_PATH.is_file(),
    reason="El CSV local data/stroke_dataset.csv no está presente en CI.",
)
def test_baseline_en_dataset_real_si_existe() -> None:
    """Valida el entrenamiento baseline completo sobre ``data/stroke_dataset.csv``."""
    df_real = cargar_dataset(DEFAULT_DATA_PATH)
    resultado = entrenar_baseline(df_real)

    assert resultado.n_train + resultado.n_val + resultado.n_test_reservado == len(df_real)
    assert 0.5 < resultado.metricas_val_default.auc_roc <= 1.0
    assert 0.0 <= resultado.metricas_val_optimo.recall <= 1.0
    assert len(resultado.coeficientes_top) == len(resultado.feature_names)
