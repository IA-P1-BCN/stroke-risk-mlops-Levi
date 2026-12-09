"""Módulo reproducible de limpieza, división estratificada y preprocesado tabular."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "stroke"
OPTIONAL_ID_COLS = ("id",)
NUMERIC_CONTINUOUS_COLS = ("age", "avg_glucose_level", "bmi")
NUMERIC_BINARY_COLS = ("hypertension", "heart_disease")
CATEGORICAL_COLS = (
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
)
FEATURE_COLS = (*NUMERIC_CONTINUOUS_COLS, *NUMERIC_BINARY_COLS, *CATEGORICAL_COLS)

DEFAULT_DATA_PATH = Path("data/stroke_dataset.csv")
DEFAULT_PREPROCESSOR_PATH = Path("modelos/preprocesador.joblib")

_NULL_STR_MARKERS = frozenset({"", "n/a", "na", "null", "none", "nan"})


@dataclass(frozen=True)
class DatosPreparados:
    """Contenedor inmutable con los splits ya transformados y el preprocesador."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    preprocesador: ColumnTransformer
    feature_names: list[str]


def cargar_dataset(ruta: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Carga el CSV del Stroke Dataset o informa cómo descargarlo si falta."""
    path = Path(ruta)
    if not path.is_file():
        raise FileNotFoundError(
            f"No se encontró el dataset en '{path}'. "
            "Ejecuta 'python scripts/download_data.py' para descargarlo en data/."
        )
    return pd.read_csv(path)


def _normalizar_valor_categorico(valor: Any) -> Any:
    """Limpia espacios laterales y convierte marcadores vacíos a ``np.nan``."""
    if pd.isna(valor):
        return np.nan
    texto = str(valor).strip()
    if texto.lower() in _NULL_STR_MARKERS:
        return np.nan
    return texto


def limpiar_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Valida, limpia y ordena las columnas predictoras sin mutar ``df``."""
    faltantes = [col for col in FEATURE_COLS if col not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas obligatorias en el DataFrame de entrada: {faltantes}")

    columnas_a_descartar = [col for col in OPTIONAL_ID_COLS if col in df.columns]
    limpio = df.drop(columns=columnas_a_descartar).loc[:, list(FEATURE_COLS)].copy()

    for col in (*NUMERIC_CONTINUOUS_COLS, *NUMERIC_BINARY_COLS):
        limpio[col] = pd.to_numeric(limpio[col], errors="coerce").astype("float64")

    for col in CATEGORICAL_COLS:
        limpio[col] = limpio[col].map(_normalizar_valor_categorico).astype("object")

    return limpio


def crear_preprocesador() -> ColumnTransformer:
    """Construye el ``ColumnTransformer`` para variables numéricas y categóricas."""
    pipeline_continuas = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    pipeline_binarias = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    pipeline_categoricas = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num_continuas", pipeline_continuas, list(NUMERIC_CONTINUOUS_COLS)),
            ("num_binarias", pipeline_binarias, list(NUMERIC_BINARY_COLS)),
            ("categoricas", pipeline_categoricas, list(CATEGORICAL_COLS)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def ajustar_preprocesador(df_train: pd.DataFrame) -> ColumnTransformer:
    """Limpia y ajusta el preprocesador exclusivamente sobre datos de entrenamiento."""
    df_limpio = limpiar_dataframe(df_train)
    preprocesador = crear_preprocesador()
    preprocesador.fit(df_limpio)
    return preprocesador


def obtener_nombres_features(preprocesador: ColumnTransformer) -> list[str]:
    """Devuelve los nombres ordenados de las variables generadas tras ajustar."""
    return [str(nombre) for nombre in preprocesador.get_feature_names_out()]


def preprocesar_dataframe(
    df: pd.DataFrame,
    preprocesador: ColumnTransformer,
    *,
    devolver_dataframe: bool = False,
) -> np.ndarray | pd.DataFrame:
    """Limpia ``df`` y lo transforma usando un ``preprocesador`` ya ajustado."""
    df_limpio = limpiar_dataframe(df)
    matriz = np.asarray(preprocesador.transform(df_limpio), dtype=np.float64)

    if devolver_dataframe:
        columnas = obtener_nombres_features(preprocesador)
        return pd.DataFrame(matriz, columns=columnas, index=df.index)
    return matriz


def ajustar_y_transformar(
    df_train: pd.DataFrame,
    *,
    devolver_dataframe: bool = False,
) -> tuple[np.ndarray | pd.DataFrame, ColumnTransformer]:
    """Ajusta un nuevo preprocesador con ``df_train`` y devuelve ``(X_train, preprocesador)``."""
    preprocesador = ajustar_preprocesador(df_train)
    X_train = preprocesar_dataframe(
        df_train,
        preprocesador,
        devolver_dataframe=devolver_dataframe,
    )
    return X_train, preprocesador


def dividir_train_val_test(
    df: pd.DataFrame,
    *,
    target_col: str = TARGET_COL,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide ``df`` de forma estratificada en train, validación y test."""
    if target_col not in df.columns:
        raise ValueError(f"La columna objetivo '{target_col}' no existe en el DataFrame.")
    if test_size <= 0 or val_size <= 0 or (test_size + val_size) >= 1:
        raise ValueError("Los tamaños test_size y val_size deben ser positivos y sumar menos de 1.")

    df_train_val, df_test = train_test_split(
        df,
        test_size=test_size,
        stratify=df[target_col],
        random_state=random_state,
    )
    val_relativo = val_size / (1.0 - test_size)
    df_train, df_val = train_test_split(
        df_train_val,
        test_size=val_relativo,
        stratify=df_train_val[target_col],
        random_state=random_state,
    )
    return df_train, df_val, df_test


def preparar_splits(
    df: pd.DataFrame,
    *,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> DatosPreparados:
    """Ejecuta split estratificado y ajusta el preprocesador solo sobre train."""
    df_train, df_val, df_test = dividir_train_val_test(
        df,
        target_col=TARGET_COL,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )

    preprocesador = ajustar_preprocesador(df_train)
    X_train = np.asarray(preprocesar_dataframe(df_train, preprocesador), dtype=np.float64)
    X_val = np.asarray(preprocesar_dataframe(df_val, preprocesador), dtype=np.float64)
    X_test = np.asarray(preprocesar_dataframe(df_test, preprocesador), dtype=np.float64)

    return DatosPreparados(
        X_train=X_train,
        y_train=df_train[TARGET_COL].to_numpy(dtype=np.int64),
        X_val=X_val,
        y_val=df_val[TARGET_COL].to_numpy(dtype=np.int64),
        X_test=X_test,
        y_test=df_test[TARGET_COL].to_numpy(dtype=np.int64),
        preprocesador=preprocesador,
        feature_names=obtener_nombres_features(preprocesador),
    )


def guardar_preprocesador(
    preprocesador: ColumnTransformer,
    ruta: str | Path = DEFAULT_PREPROCESSOR_PATH,
) -> Path:
    """Serializa el ``ColumnTransformer`` ajustado con ``joblib``."""
    path = Path(ruta)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocesador, path)
    return path


def cargar_preprocesador(
    ruta: str | Path = DEFAULT_PREPROCESSOR_PATH,
) -> ColumnTransformer:
    """Carga un ``ColumnTransformer`` previamente serializado con ``joblib``."""
    path = Path(ruta)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el artefacto de preprocesado en '{path}'.")
    return joblib.load(path)
