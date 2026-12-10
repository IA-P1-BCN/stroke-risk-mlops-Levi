"""Tests unitarios para ``src/desbalance.py``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.desbalance import (
    ESTRATEGIAS_DESBALANCE,
    ComparativaDesbalance,
    ConfigExperimentoDesbalance,
    ResultadoEstrategiaDesbalance,
    _calcular_pesos_balanceados,
    _seleccionar_estrategia_recomendada,
    comparar_estrategias_desbalance,
    guardar_comparativa_desbalance,
    sobremuestrear_train,
)
from src.metricas import MetricasClasificacion
from src.preprocesado import DEFAULT_DATA_PATH, cargar_dataset, dividir_train_val_test

_COLUMNAS_ESPERADAS_DF = [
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
]


def _crear_dataset_sintetico(n_total: int = 100, n_positivos: int = 15) -> pd.DataFrame:
    """Genera un DataFrame tabular sintético con señal separable para tests rápidos."""
    rng = np.random.default_rng(42)
    y = np.array([1] * n_positivos + [0] * (n_total - n_positivos), dtype=int)
    rng.shuffle(y)

    edades = np.where(
        y == 1,
        rng.uniform(55.0, 82.0, size=n_total),
        rng.uniform(18.0, 62.0, size=n_total),
    ).round(1)
    glucosa = np.where(
        y == 1,
        rng.uniform(140.0, 250.0, size=n_total),
        rng.uniform(65.0, 145.0, size=n_total),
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


def _config_rapida() -> ConfigExperimentoDesbalance:
    """Configuración ligera para ejecutar el pipeline Keras en segundos en CI."""
    return ConfigExperimentoDesbalance(
        capas_ocultas=(8,),
        dropout_rate=0.1,
        l2_reg=1e-4,
        learning_rate=1e-2,
        epochs=2,
        batch_size=16,
        patience=2,
        ratio_sobremuestreo=1.0,
        random_state=42,
    )


def _metrica_ejemplo(
    recall: float,
    precision: float,
    f1: float,
    auc_roc: float,
) -> MetricasClasificacion:
    """Construye una instancia sintética de ``MetricasClasificacion`` para tests de selección."""
    return MetricasClasificacion(
        recall=recall,
        precision=precision,
        f1=f1,
        auc_roc=auc_roc,
        umbral=0.5,
        tn=15,
        fp=3,
        fn=1,
        tp=3,
    )


def _resultado_ejemplo(
    estrategia: str,
    metricas_val: MetricasClasificacion,
    *,
    brecha_recall: float,
    alerta_overfitting: bool,
) -> ResultadoEstrategiaDesbalance:
    """Construye un ``ResultadoEstrategiaDesbalance`` sintético para pruebas de ranking."""
    m_train = _metrica_ejemplo(
        min(1.0, metricas_val.recall + brecha_recall),
        metricas_val.precision,
        metricas_val.f1,
        metricas_val.auc_roc,
    )
    return ResultadoEstrategiaDesbalance(
        estrategia=estrategia,
        n_train_efectivo=70,
        positivos_train_efectivo=10,
        umbral_evaluado=0.5,
        metricas_train=m_train,
        metricas_val=metricas_val,
        brecha={
            "brecha_recall": brecha_recall,
            "brecha_precision": 0.0,
            "brecha_f1": 0.0,
            "brecha_auc_roc": 0.0,
            "alerta_overfitting": alerta_overfitting,
        },
        epocas_entrenadas=2,
    )


def test_sobremuestrear_train_proporcion_determinismo_y_no_muta() -> None:
    """Ajusta la proporción de positivos, es reproducible y no modifica los arrays originales."""
    rng = np.random.default_rng(7)
    X_orig = rng.normal(size=(50, 4))
    y_orig = np.array([1] * 5 + [0] * 45, dtype=np.int64)
    X_copia = X_orig.copy()
    y_copia = y_orig.copy()

    X_res_a, y_res_a = sobremuestrear_train(X_orig, y_orig, ratio=0.5, random_state=123)
    X_res_b, y_res_b = sobremuestrear_train(X_orig, y_orig, ratio=0.5, random_state=123)

    np.testing.assert_array_equal(X_orig, X_copia)
    np.testing.assert_array_equal(y_orig, y_copia)
    assert X_res_a is not X_orig
    assert y_res_a is not y_orig
    np.testing.assert_array_equal(X_res_a, X_res_b)
    np.testing.assert_array_equal(y_res_a, y_res_b)

    assert int(np.sum(y_res_a == 0)) == 45
    assert int(np.sum(y_res_a == 1)) == 22  # round(45 * 0.5) = 22
    assert len(y_res_a) == 67

    # Ratio muy bajo nunca reduce el número original de positivos.
    X_min, y_min = sobremuestrear_train(X_orig, y_orig, ratio=0.05, random_state=123)
    assert int(np.sum(y_min == 1)) == 5
    assert len(y_min) == 50
    assert X_min.shape == (50, 4)


@pytest.mark.parametrize("ratio_invalido", [0.0, -0.1, 1.05])
def test_sobremuestrear_train_rechaza_ratio_invalido(ratio_invalido: float) -> None:
    """Lanza ``ValueError`` si ``ratio`` está fuera de ``(0.0, 1.0]``."""
    X = np.zeros((10, 2))
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="ratio"):
        sobremuestrear_train(X, y, ratio=ratio_invalido)


def test_sobremuestrear_train_rechaza_formas_y_clases_invalidas() -> None:
    """Valida dimensiones, una sola clase, etiquetas no binarias y clase no minoritaria."""
    with pytest.raises(ValueError, match="2D"):
        sobremuestrear_train(np.zeros((10,)), np.array([0] * 8 + [1, 1]))
    with pytest.raises(ValueError, match="misma cantidad"):
        sobremuestrear_train(np.zeros((4, 2)), np.array([0, 1, 0]))
    with pytest.raises(ValueError, match="binarias"):
        sobremuestrear_train(np.zeros((4, 2)), np.array([0, 1, 2, 0]))
    with pytest.raises(ValueError, match="ambas clases"):
        sobremuestrear_train(np.zeros((5, 2)), np.zeros(5, dtype=np.int64))
    with pytest.raises(ValueError, match="minoritaria"):
        sobremuestrear_train(np.zeros((4, 2)), np.array([1, 1, 0, 0]))


def test_calcular_pesos_balanceados_falla_con_una_clase() -> None:
    """Lanza ``ValueError`` si falta alguna clase en ``train``."""
    with pytest.raises(ValueError, match="positivos y negativos"):
        _calcular_pesos_balanceados(np.zeros(6, dtype=np.int64))


def test_comparar_estrategias_desbalance_pipeline_completo() -> None:
    """Evalúa las 4 estrategias en orden, genera DataFrame y justifica recomendación."""
    df = _crear_dataset_sintetico(n_total=100, n_positivos=15)
    comparativa = comparar_estrategias_desbalance(df, _config_rapida())

    assert isinstance(comparativa, ComparativaDesbalance)
    assert tuple(res.estrategia for res in comparativa.resultados) == ESTRATEGIAS_DESBALANCE
    assert comparativa.n_train_original + comparativa.n_val + comparativa.n_test_reservado == 100
    assert comparativa.n_test_reservado == 15
    assert comparativa.estrategia_recomendada in ESTRATEGIAS_DESBALANCE
    assert len(comparativa.justificacion.strip()) > 0
    assert comparativa.estrategia_recomendada in comparativa.justificacion

    por_nombre = {res.estrategia: res for res in comparativa.resultados}
    res_over = por_nombre["sobremuestreo_train"]
    assert res_over.n_train_efectivo > comparativa.n_train_original
    assert res_over.positivos_train_efectivo > int(
        por_nombre["sin_tratamiento"].positivos_train_efectivo
    )
    assert por_nombre["sin_tratamiento"].umbral_evaluado == pytest.approx(0.5)

    df_res = comparativa.a_dataframe()
    assert list(df_res.columns) == _COLUMNAS_ESPERADAS_DF
    assert len(df_res) == 4
    assert tuple(df_res["estrategia"]) == ESTRATEGIAS_DESBALANCE

    res_dict = comparativa.to_dict()
    assert res_dict["estrategia_recomendada"] == comparativa.estrategia_recomendada
    assert len(res_dict["resultados"]) == 4


def test_invariancia_al_contaminar_df_test() -> None:
    """Contaminar ``df_test`` no altera pesos, umbrales, métricas ni recomendación."""
    df_base = _crear_dataset_sintetico(n_total=100, n_positivos=15)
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

    cfg = _config_rapida()
    comp_base = comparar_estrategias_desbalance(df_base, cfg)
    comp_contam = comparar_estrategias_desbalance(df_contaminado, cfg)

    assert comp_base.estrategia_recomendada == comp_contam.estrategia_recomendada
    assert comp_base.justificacion == comp_contam.justificacion
    assert comp_base.n_test_reservado == comp_contam.n_test_reservado
    assert comp_base.to_dict() == comp_contam.to_dict()


def test_seleccionar_estrategia_cubre_regla_y_fallbacks() -> None:
    """Verifica el ranking ADR-001/ADR-003 y todos los fallbacks seguros."""
    # Caso 1: desempate por val_auc_roc cuando dos válidas empatan en recall.
    r_sin = _resultado_ejemplo(
        "sin_tratamiento",
        _metrica_ejemplo(0.2, 0.5, 0.28, 0.70),
        brecha_recall=0.01,
        alerta_overfitting=False,
    )
    r_cw = _resultado_ejemplo(
        "class_weight",
        _metrica_ejemplo(0.8, 0.25, 0.38, 0.80),
        brecha_recall=0.02,
        alerta_overfitting=False,
    )
    r_over = _resultado_ejemplo(
        "sobremuestreo_train",
        _metrica_ejemplo(0.8, 0.22, 0.34, 0.85),
        brecha_recall=0.04,
        alerta_overfitting=False,
    )
    elegida, justif = _seleccionar_estrategia_recomendada((r_sin, r_cw, r_over), 0.15)
    assert elegida == "sobremuestreo_train"
    assert "0.8500" in justif

    # Caso 2: fallback cuando todas tienen alerta de overfitting pero alguna cumple precisión.
    r_over_alert = _resultado_ejemplo(
        "class_weight",
        _metrica_ejemplo(0.75, 0.20, 0.32, 0.78),
        brecha_recall=0.10,
        alerta_overfitting=True,
    )
    r_low_prec = _resultado_ejemplo(
        "sin_tratamiento",
        _metrica_ejemplo(0.90, 0.05, 0.09, 0.60),
        brecha_recall=0.10,
        alerta_overfitting=True,
    )
    elegida_fb1, justif_fb1 = _seleccionar_estrategia_recomendada(
        (r_low_prec, r_over_alert),
        0.15,
    )
    assert elegida_fb1 == "class_weight"
    assert "fallback" in justif_fb1

    # Caso 3: fallback cuando ninguna cumple precision_minima pero sí sin overfitting.
    r_sin_of = _resultado_ejemplo(
        "ajuste_umbral_val",
        _metrica_ejemplo(0.50, 0.10, 0.17, 0.72),
        brecha_recall=0.01,
        alerta_overfitting=False,
    )
    elegida_fb2, _ = _seleccionar_estrategia_recomendada((r_low_prec, r_sin_of), 0.15)
    assert elegida_fb2 == "ajuste_umbral_val"

    # Caso 4: fallback final cuando ninguna cumple precisión ni control de overfitting.
    r_mejor_f1 = _resultado_ejemplo(
        "class_weight",
        _metrica_ejemplo(0.70, 0.12, 0.20, 0.74),
        brecha_recall=0.08,
        alerta_overfitting=True,
    )
    elegida_fb3, _ = _seleccionar_estrategia_recomendada((r_low_prec, r_mejor_f1), 0.15)
    assert elegida_fb3 == "class_weight"


def test_guardar_comparativa_desbalance_en_tmp_path(tmp_path: Path) -> None:
    """Serializa la comparativa JSON creando carpetas intermedias."""
    df = _crear_dataset_sintetico(n_total=100, n_positivos=15)
    comparativa = comparar_estrategias_desbalance(df, _config_rapida())
    destino = tmp_path / "modelos" / "desbalance_comparativa.json"

    ruta_guardada = guardar_comparativa_desbalance(comparativa, destino)

    assert ruta_guardada == destino
    assert ruta_guardada.is_file()
    contenido = json.loads(ruta_guardada.read_text(encoding="utf-8"))
    assert contenido["estrategia_recomendada"] == comparativa.estrategia_recomendada
    assert contenido["n_test_reservado"] == comparativa.n_test_reservado
    assert len(contenido["resultados"]) == 4


@pytest.mark.skipif(
    not DEFAULT_DATA_PATH.is_file(),
    reason="El CSV local data/stroke_dataset.csv no está presente en CI.",
)
def test_desbalance_en_dataset_real_si_existe() -> None:
    """Valida la comparativa sobre ``data/stroke_dataset.csv`` cuando está disponible."""
    df_real = cargar_dataset(DEFAULT_DATA_PATH)
    cfg = ConfigExperimentoDesbalance(capas_ocultas=(16, 8), epochs=5, patience=2)
    comparativa = comparar_estrategias_desbalance(df_real, cfg)

    assert comparativa.n_train_original + comparativa.n_val + comparativa.n_test_reservado == len(
        df_real
    )
    assert comparativa.estrategia_recomendada in ESTRATEGIAS_DESBALANCE
    assert len(comparativa.resultados) == 4
