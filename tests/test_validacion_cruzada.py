"""Tests unitarios para el módulo de validación cruzada ``src/validacion_cruzada.py``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

import src.validacion_cruzada as vc
from src.preprocesado import (
    DEFAULT_DATA_PATH,
    NUMERIC_CONTINUOUS_COLS,
    TARGET_COL,
    cargar_dataset,
    dividir_train_val_test,
    limpiar_dataframe,
)
from src.validacion_cruzada import (
    DEFAULT_N_SPLITS,
    DEFAULT_UMBRAL,
    MIN_N_SPLITS,
    ConfigValidacionCruzada,
    MetricaResumenCV,
    ResultadoValidacionCruzada,
    construir_pipeline_baseline,
    evaluar_baseline_cv,
    guardar_resumen_cv,
)


def _crear_dataset_sintetico(
    n_total: int = 160,
    n_positivos: int = 32,
    seed: int = 42,
) -> pd.DataFrame:
    """Genera un DataFrame tabular sintético con señal separable y esquema del dataset."""
    rng = np.random.default_rng(seed)
    y = np.array([1] * n_positivos + [0] * (n_total - n_positivos), dtype=int)
    rng.shuffle(y)

    age = np.where(
        y == 1,
        rng.uniform(55.0, 82.0, size=n_total),
        rng.uniform(18.0, 60.0, size=n_total),
    ).round(1)
    glucose = np.where(
        y == 1,
        rng.uniform(140.0, 260.0, size=n_total),
        rng.uniform(60.0, 145.0, size=n_total),
    ).round(2)

    return pd.DataFrame(
        {
            "id": np.arange(1, n_total + 1),
            "gender": rng.choice(["Female", "Male"], size=n_total),
            "age": age,
            "hypertension": np.where(y == 1, rng.choice([0, 1], size=n_total, p=[0.5, 0.5]), 0),
            "heart_disease": rng.choice([0, 1], size=n_total, p=[0.9, 0.1]),
            "ever_married": rng.choice(["Yes", "No"], size=n_total),
            "work_type": rng.choice(
                ["Private", "Self-employed", "children", "Govt_job"],
                size=n_total,
            ),
            "Residence_type": rng.choice(["Urban", "Rural"], size=n_total),
            "avg_glucose_level": glucose,
            "bmi": rng.uniform(18.0, 40.0, size=n_total).round(1),
            "smoking_status": rng.choice(
                ["never smoked", "Unknown", "formerly smoked", "smokes"],
                size=n_total,
            ),
            "stroke": y,
        }
    )


def test_construir_pipeline_baseline_por_defecto_y_personalizado() -> None:
    """Construye un Pipeline con preprocesador y LogisticRegression configurables."""
    pipeline_default = construir_pipeline_baseline()
    assert isinstance(pipeline_default, Pipeline)
    assert list(pipeline_default.named_steps.keys()) == ["preprocesador", "modelo"]
    modelo_default = pipeline_default.named_steps["modelo"]
    assert isinstance(modelo_default, LogisticRegression)
    assert modelo_default.C == 1.0
    assert modelo_default.class_weight == "balanced"
    assert modelo_default.max_iter == 1000

    cfg = ConfigValidacionCruzada(
        n_splits=3,
        c_reg=0.25,
        max_iter=500,
        random_state=7,
        class_weight=None,
    )
    pipeline_custom = construir_pipeline_baseline(cfg)
    modelo_custom = pipeline_custom.named_steps["modelo"]
    assert modelo_custom.C == 0.25
    assert modelo_custom.max_iter == 500
    assert modelo_custom.random_state == 7
    assert modelo_custom.class_weight is None


@pytest.mark.parametrize("n_splits_invalido", [1, 0, -3])
def test_evaluar_baseline_cv_rechaza_n_splits_menor_que_minimo(
    n_splits_invalido: int,
) -> None:
    """Lanza ``ValueError`` cuando ``n_splits < MIN_N_SPLITS``."""
    df = _crear_dataset_sintetico()
    cfg = ConfigValidacionCruzada(n_splits=n_splits_invalido)
    with pytest.raises(ValueError, match=str(MIN_N_SPLITS)):
        evaluar_baseline_cv(df, cfg)


@pytest.mark.parametrize("umbral_invalido", [0.0, 1.0, -0.1, 1.5])
def test_evaluar_baseline_cv_rechaza_umbral_fuera_de_rango(
    umbral_invalido: float,
) -> None:
    """Lanza ``ValueError`` cuando ``umbral`` no está estrictamente en ``(0, 1)``."""
    df = _crear_dataset_sintetico()
    cfg = ConfigValidacionCruzada(umbral=umbral_invalido)
    with pytest.raises(ValueError, match="umbral"):
        evaluar_baseline_cv(df, cfg)


def test_evaluar_baseline_cv_integridad_folds_y_coherencia_estadistica() -> None:
    """Verifica número de folds, tamaño de desarrollo/test, media/desviación ddof=0 y brechas."""
    df = _crear_dataset_sintetico(n_total=160, n_positivos=32)
    cfg = ConfigValidacionCruzada(n_splits=4, umbral=DEFAULT_UMBRAL, random_state=42)

    resultado = evaluar_baseline_cv(df, cfg)
    df_train, df_val, df_test = dividir_train_val_test(
        df,
        target_col=TARGET_COL,
        test_size=cfg.test_size,
        val_size=cfg.val_size,
        random_state=cfg.random_state,
    )

    assert isinstance(resultado, ResultadoValidacionCruzada)
    assert resultado.n_splits == 4
    assert resultado.umbral == DEFAULT_UMBRAL
    assert resultado.n_muestras_cv == len(df_train) + len(df_val)
    assert resultado.n_test_reservado == len(df_test)
    assert resultado.n_muestras_cv + resultado.n_test_reservado == len(df)

    metricas: list[MetricaResumenCV] = [
        resultado.recall,
        resultado.precision,
        resultado.f1,
        resultado.auc_roc,
        resultado.recall_train,
        resultado.auc_roc_train,
    ]
    for metrica in metricas:
        assert len(metrica.valores_folds) == cfg.n_splits
        arr = np.asarray(metrica.valores_folds, dtype=np.float64)
        assert metrica.media == pytest.approx(float(np.mean(arr)))
        assert metrica.desviacion == pytest.approx(float(np.std(arr, ddof=0)))
        assert 0.0 <= metrica.media <= 1.0
        assert metrica.desviacion >= 0.0

    assert resultado.brecha_media_recall == pytest.approx(
        resultado.recall_train.media - resultado.recall.media
    )
    assert resultado.brecha_media_auc_roc == pytest.approx(
        resultado.auc_roc_train.media - resultado.auc_roc.media
    )


def test_evaluar_baseline_cv_es_determinista_y_reacciona_al_umbral() -> None:
    """Misma semilla produce resultado idéntico y un umbral menor no reduce el recall."""
    df = _crear_dataset_sintetico(n_total=160, n_positivos=32)

    res_a = evaluar_baseline_cv(df)
    res_b = evaluar_baseline_cv(df)
    assert res_a == res_b
    assert res_a.n_splits == DEFAULT_N_SPLITS

    res_umbral_bajo = evaluar_baseline_cv(df, ConfigValidacionCruzada(umbral=0.2))
    res_umbral_alto = evaluar_baseline_cv(df, ConfigValidacionCruzada(umbral=0.8))
    assert res_umbral_bajo.recall.media >= res_umbral_alto.recall.media


def test_contaminar_df_test_no_altera_ningun_valor_de_cv() -> None:
    """Contaminar todas las variables predictoras de ``df_test`` no cambia ninguna métrica de CV."""
    df_base = _crear_dataset_sintetico(n_total=160, n_positivos=32)
    cfg = ConfigValidacionCruzada(n_splits=5, random_state=42)
    _, _, df_test = dividir_train_val_test(
        df_base,
        target_col=TARGET_COL,
        test_size=cfg.test_size,
        val_size=cfg.val_size,
        random_state=cfg.random_state,
    )

    df_contaminado = df_base.copy(deep=True)
    df_contaminado.loc[df_test.index, "age"] = 9999.0
    df_contaminado.loc[df_test.index, "avg_glucose_level"] = -5000.0
    df_contaminado.loc[df_test.index, "bmi"] = np.nan
    df_contaminado.loc[df_test.index, "gender"] = "CategoriaInexistenteTest"

    res_base = evaluar_baseline_cv(df_base, cfg)
    res_contaminado = evaluar_baseline_cv(df_contaminado, cfg)

    assert res_base == res_contaminado


def test_preprocesador_se_reajusta_dentro_de_cada_fold_sin_data_leakage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifica que cada fold ajusta un Pipeline propio solo con ``idx_tr`` (cero fuga)."""
    df = _crear_dataset_sintetico(n_total=150, n_positivos=30)
    # Inyectamos valores extremos distintos en dos registros que caerán en folds distintos
    # para asegurar que la mediana de cada fold difiera de la mediana global de desarrollo.
    cfg = ConfigValidacionCruzada(n_splits=3, random_state=42)

    df_train, df_val, _ = dividir_train_val_test(
        df,
        target_col=TARGET_COL,
        test_size=cfg.test_size,
        val_size=cfg.val_size,
        random_state=cfg.random_state,
    )
    df_dev = pd.concat([df_train, df_val], axis=0)
    df.loc[df_dev.index[0], "age"] = 1000.0
    df.loc[df_dev.index[1], "bmi"] = 500.0

    # Recalculamos df_dev con las modificaciones sobre df_dev (mismo target -> mismo split)
    df_train, df_val, _ = dividir_train_val_test(
        df,
        target_col=TARGET_COL,
        test_size=cfg.test_size,
        val_size=cfg.val_size,
        random_state=cfg.random_state,
    )
    df_dev = pd.concat([df_train, df_val], axis=0)
    x_dev = limpiar_dataframe(df_dev)
    y_dev = df_dev[TARGET_COL].to_numpy(dtype=np.int64)

    pipelines_creados: list[Pipeline] = []
    construir_original = vc.construir_pipeline_baseline

    def _construir_y_registrar(config_arg: ConfigValidacionCruzada | None = None) -> Pipeline:
        pipe = construir_original(config_arg)
        pipelines_creados.append(pipe)
        return pipe

    monkeypatch.setattr(vc, "construir_pipeline_baseline", _construir_y_registrar)

    evaluar_baseline_cv(df, cfg)

    assert len(pipelines_creados) == cfg.n_splits
    assert len({id(pipe) for pipe in pipelines_creados}) == cfg.n_splits

    cv = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.random_state)
    for pipe, (idx_tr, _idx_va) in zip(pipelines_creados, cv.split(x_dev, y_dev), strict=True):
        imputer = (
            pipe.named_steps["preprocesador"]
            .named_transformers_["num_continuas"]
            .named_steps["imputer"]
        )
        scaler = (
            pipe.named_steps["preprocesador"]
            .named_transformers_["num_continuas"]
            .named_steps["scaler"]
        )
        medianas_esperadas = x_dev.iloc[idx_tr][list(NUMERIC_CONTINUOUS_COLS)].median().to_numpy()
        medias_esperadas = x_dev.iloc[idx_tr][list(NUMERIC_CONTINUOUS_COLS)].mean().to_numpy()
        np.testing.assert_allclose(imputer.statistics_, medianas_esperadas)
        np.testing.assert_allclose(scaler.mean_, medias_esperadas)


def test_guardar_resumen_cv_serializa_json_en_tmp_path(tmp_path: Path) -> None:
    """Serializa el resultado en JSON creando subdirectorios padre si no existen."""
    df = _crear_dataset_sintetico(n_total=160, n_positivos=32)
    resultado = evaluar_baseline_cv(df, ConfigValidacionCruzada(n_splits=3))
    ruta_destino = tmp_path / "modelos" / "baseline_cv_metricas.json"

    ruta_guardada = guardar_resumen_cv(resultado, ruta_destino)

    assert ruta_guardada == ruta_destino
    assert ruta_guardada.is_file()

    contenido = json.loads(ruta_guardada.read_text(encoding="utf-8"))
    assert contenido == resultado.to_dict()
    assert contenido["n_splits"] == 3
    assert set(contenido.keys()) == {
        "n_splits",
        "umbral",
        "n_muestras_cv",
        "n_test_reservado",
        "recall",
        "precision",
        "f1",
        "auc_roc",
        "recall_train",
        "auc_roc_train",
        "brecha_media_recall",
        "brecha_media_auc_roc",
    }
    assert len(contenido["recall"]["valores_folds"]) == 3


@pytest.mark.skipif(
    not DEFAULT_DATA_PATH.is_file(),
    reason="El CSV local data/stroke_dataset.csv no está presente en CI.",
)
def test_evaluar_baseline_cv_en_dataset_real_si_existe() -> None:
    """Valida la CV estratificada sobre ``data/stroke_dataset.csv`` cuando existe en local."""
    df_real = cargar_dataset(DEFAULT_DATA_PATH)
    resultado = evaluar_baseline_cv(df_real)

    assert resultado.n_splits == DEFAULT_N_SPLITS
    assert resultado.n_muestras_cv + resultado.n_test_reservado == len(df_real)
    assert len(resultado.recall.valores_folds) == DEFAULT_N_SPLITS
    assert 0.0 < resultado.auc_roc.media <= 1.0
    assert 0.0 <= resultado.recall.media <= 1.0
