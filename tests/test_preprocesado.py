"""Tests unitarios para el módulo reproducible ``src/preprocesado.py``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocesado import (
    DEFAULT_DATA_PATH,
    FEATURE_COLS,
    NUMERIC_CONTINUOUS_COLS,
    ajustar_preprocesador,
    ajustar_y_transformar,
    cargar_dataset,
    cargar_preprocesador,
    dividir_train_val_test,
    guardar_preprocesador,
    limpiar_dataframe,
    obtener_nombres_features,
    preparar_splits,
    preprocesar_dataframe,
)


def _crear_dataset_sintetico(n_total: int = 100, n_positivos: int = 10) -> pd.DataFrame:
    """Genera un DataFrame tabular sintético con el esquema del Stroke Dataset."""
    rng = np.random.default_rng(42)
    y = np.array([1] * n_positivos + [0] * (n_total - n_positivos), dtype=int)
    rng.shuffle(y)

    return pd.DataFrame(
        {
            "gender": rng.choice(["Female", "Male"], size=n_total),
            "age": rng.uniform(5.0, 82.0, size=n_total).round(1),
            "hypertension": rng.choice([0, 1], size=n_total, p=[0.9, 0.1]),
            "heart_disease": rng.choice([0, 1], size=n_total, p=[0.94, 0.06]),
            "ever_married": rng.choice(["Yes", "No"], size=n_total),
            "work_type": rng.choice(
                ["Private", "Self-employed", "children", "Govt_job"],
                size=n_total,
            ),
            "Residence_type": rng.choice(["Urban", "Rural"], size=n_total),
            "avg_glucose_level": rng.uniform(55.0, 260.0, size=n_total).round(2),
            "bmi": rng.uniform(16.0, 45.0, size=n_total).round(1),
            "smoking_status": rng.choice(
                ["never smoked", "Unknown", "formerly smoked", "smokes"],
                size=n_total,
            ),
            "stroke": y,
        }
    )


def test_limpiar_dataframe_no_muta_entrada_y_descarta_id_y_target() -> None:
    """Verifica copia defensiva y descarte de columnas ``id`` y ``stroke``."""
    df_orig = _crear_dataset_sintetico(n_total=20, n_positivos=2)
    df_orig["id"] = np.arange(100, 120)
    df_orig["gender"] = "  Male  "
    copia_antes = df_orig.copy(deep=True)

    limpio = limpiar_dataframe(df_orig)

    pd.testing.assert_frame_equal(df_orig, copia_antes)
    assert list(limpio.columns) == list(FEATURE_COLS)
    assert "id" not in limpio.columns
    assert "stroke" not in limpio.columns
    assert (limpio["gender"] == "Male").all()


def test_limpiar_dataframe_lanza_error_si_faltan_columnas() -> None:
    """Lanza ``ValueError`` indicando qué columnas obligatorias faltan."""
    df_incompleto = _crear_dataset_sintetico(n_total=10, n_positivos=1).drop(
        columns=["bmi", "smoking_status"]
    )
    with pytest.raises(ValueError, match="bmi"):
        limpiar_dataframe(df_incompleto)


def test_imputacion_nulos_bmi_y_string_na_sin_nan_en_salida() -> None:
    """Imputa nulos numéricos (``bmi``/``N/A``) y categóricos sin dejar NaNs."""
    df_train = _crear_dataset_sintetico(n_total=40, n_positivos=4)
    preprocesador = ajustar_preprocesador(df_train)

    df_infer = df_train.iloc[:4].drop(columns=["stroke"]).copy()
    df_infer["bmi"] = df_infer["bmi"].astype("object")
    df_infer.loc[df_infer.index[0], "bmi"] = np.nan
    df_infer.loc[df_infer.index[1], "bmi"] = "N/A"
    df_infer.loc[df_infer.index[2], "smoking_status"] = "  "
    df_infer.loc[df_infer.index[3], "work_type"] = "null"

    X_out = preprocesar_dataframe(df_infer, preprocesador)
    assert isinstance(X_out, np.ndarray)
    assert X_out.shape == (4, len(obtener_nombres_features(preprocesador)))
    assert not np.isnan(X_out).any()


def test_preserva_categoria_unknown_en_smoking_status() -> None:
    """Preserva ``Unknown`` como categoría propia en ``smoking_status``."""
    df = _crear_dataset_sintetico(n_total=30, n_positivos=3)
    df.loc[:9, "smoking_status"] = "Unknown"

    X_df, preprocesador = ajustar_y_transformar(df, devolver_dataframe=True)
    assert isinstance(X_df, pd.DataFrame)
    assert "smoking_status_Unknown" in X_df.columns
    assert int(X_df["smoking_status_Unknown"].iloc[:10].sum()) == 10
    assert "smoking_status_Unknown" in obtener_nombres_features(preprocesador)


def test_maneja_categorias_desconocidas_en_inferencia() -> None:
    """Las categorías no vistas en train (p. ej. ``Other``) no fallan en inferencia."""
    df_train = _crear_dataset_sintetico(n_total=40, n_positivos=4)
    preprocesador = ajustar_preprocesador(df_train)

    df_nuevo = df_train.iloc[:2].drop(columns=["stroke"]).copy()
    df_nuevo.loc[df_nuevo.index[0], "gender"] = "Other"
    df_nuevo.loc[df_nuevo.index[1], "work_type"] = "Never_worked"

    X_nuevo = preprocesar_dataframe(df_nuevo, preprocesador)
    assert not np.isnan(X_nuevo).any()
    assert X_nuevo.shape[1] == len(obtener_nombres_features(preprocesador))


def test_sin_data_leakage_en_preparar_splits() -> None:
    """Verifica que validación/test no contaminan los estadísticos de imputación ni escalado."""
    df_base = _crear_dataset_sintetico(n_total=100, n_positivos=10)
    datos_base = preparar_splits(df_base, test_size=0.15, val_size=0.15, random_state=42)

    df_train_ref, df_val_ref, df_test_ref = dividir_train_val_test(
        df_base, test_size=0.15, val_size=0.15, random_state=42
    )

    df_contaminado = df_base.copy()
    df_contaminado.loc[df_val_ref.index, "age"] = 999.0
    df_contaminado.loc[df_test_ref.index, "bmi"] = 500.0
    datos_contam = preparar_splits(df_contaminado, test_size=0.15, val_size=0.15, random_state=42)

    prep_base = datos_base.preprocesador.named_transformers_["num_continuas"]
    prep_contam = datos_contam.preprocesador.named_transformers_["num_continuas"]

    np.testing.assert_allclose(
        prep_base.named_steps["imputer"].statistics_,
        df_train_ref[list(NUMERIC_CONTINUOUS_COLS)].median().to_numpy(),
    )
    np.testing.assert_allclose(
        prep_base.named_steps["imputer"].statistics_,
        prep_contam.named_steps["imputer"].statistics_,
    )
    np.testing.assert_allclose(
        prep_base.named_steps["scaler"].mean_,
        prep_contam.named_steps["scaler"].mean_,
    )
    np.testing.assert_allclose(
        prep_base.named_steps["scaler"].scale_,
        prep_contam.named_steps["scaler"].scale_,
    )


def test_split_estratificado_proporciones_y_sin_solapamiento() -> None:
    """Comprueba partición ~70/15/15 sin solapamientos y estratificación preservada."""
    df = _crear_dataset_sintetico(n_total=200, n_positivos=10)
    df_train, df_val, df_test = dividir_train_val_test(df)

    assert len(df_train) + len(df_val) + len(df_test) == len(df)
    assert 139 <= len(df_train) <= 141
    assert 29 <= len(df_val) <= 31
    assert len(df_test) == 30

    idx_train = set(df_train.index)
    idx_val = set(df_val.index)
    idx_test = set(df_test.index)
    assert idx_train.isdisjoint(idx_val)
    assert idx_train.isdisjoint(idx_test)
    assert idx_val.isdisjoint(idx_test)

    tasa_global = df["stroke"].mean()
    assert abs(df_train["stroke"].mean() - tasa_global) < 0.02
    assert abs(df_val["stroke"].mean() - tasa_global) < 0.03
    assert abs(df_test["stroke"].mean() - tasa_global) < 0.03


def test_preprocesar_dataframe_devuelve_dataframe_con_nombres() -> None:
    """Valida salida en formato DataFrame preservando índices y nombres de columnas."""
    df = _crear_dataset_sintetico(n_total=30, n_positivos=3)
    df.index = pd.Index([f"pac_{i}" for i in range(30)])
    X_df, preprocesador = ajustar_y_transformar(df, devolver_dataframe=True)

    assert isinstance(X_df, pd.DataFrame)
    assert list(X_df.index) == list(df.index)
    assert list(X_df.columns) == obtener_nombres_features(preprocesador)


def test_serializacion_joblib_produce_salida_identica(tmp_path: Path) -> None:
    """Guardar y recargar con joblib debe producir exactamente la misma matriz."""
    df = _crear_dataset_sintetico(n_total=50, n_positivos=5)
    preprocesador = ajustar_preprocesador(df)
    ruta_artefacto = tmp_path / "preprocesador.joblib"

    ruta_guardada = guardar_preprocesador(preprocesador, ruta_artefacto)
    assert ruta_guardada.is_file()

    cargado = cargar_preprocesador(ruta_guardada)
    X_orig = preprocesar_dataframe(df, preprocesador)
    X_cargado = preprocesar_dataframe(df, cargado)
    np.testing.assert_allclose(X_orig, X_cargado)


@pytest.mark.skipif(
    not DEFAULT_DATA_PATH.is_file(),
    reason="El CSV local data/stroke_dataset.csv no está presente en CI.",
)
def test_pipeline_completo_en_dataset_real_si_existe() -> None:
    """Valida el flujo completo sobre ``data/stroke_dataset.csv`` cuando existe en local."""
    df_real = cargar_dataset(DEFAULT_DATA_PATH)
    datos = preparar_splits(df_real, test_size=0.15, val_size=0.15, random_state=42)

    total = len(datos.y_train) + len(datos.y_val) + len(datos.y_test)
    assert total == len(df_real)
    assert not np.isnan(datos.X_train).any()
    assert not np.isnan(datos.X_val).any()
    assert not np.isnan(datos.X_test).any()
    assert datos.X_train.shape[1] == len(datos.feature_names)
    assert 0.04 <= datos.y_train.mean() <= 0.06
    assert 0.04 <= datos.y_val.mean() <= 0.06
    assert 0.04 <= datos.y_test.mean() <= 0.06
