"""Script reproducible de ensayo end-to-end de la demo en vivo (Hito 5)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.app import crear_app  # noqa: E402

_MIN_RUNS_MLFLOW = 5
_HTTP_OK = 200
_HTTP_UNPROCESSABLE = 422
_ESPERA_ARRANQUE_S = 180.0
_INTERVALO_REINTENTO_S = 5.0

# Entrada con categorías no vistas en entrenamiento: la API debe rechazarla con 422.
CASO_INVALIDO: dict[str, Any] = {
    "gender": "hombre",
    "age": 67.0,
    "hypertension": 0,
    "heart_disease": 1,
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "avg_glucose_level": 228.69,
    "bmi": 36.6,
    "smoking_status": "formerly smoked",
}

CASOS_DEMO: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "Perfil riesgo alto (67 años, cardiopatía, glucosa 228.69)",
        {
            "gender": "Male",
            "age": 67.0,
            "hypertension": 0,
            "heart_disease": 1,
            "ever_married": "Yes",
            "work_type": "Private",
            "Residence_type": "Urban",
            "avg_glucose_level": 228.69,
            "bmi": 36.6,
            "smoking_status": "formerly smoked",
        },
    ),
    (
        "Perfil riesgo bajo (28 años, sin comorbilidades, glucosa 84.5)",
        {
            "gender": "Female",
            "age": 28.0,
            "hypertension": 0,
            "heart_disease": 0,
            "ever_married": "No",
            "work_type": "Private",
            "Residence_type": "Rural",
            "avg_glucose_level": 84.5,
            "bmi": 22.1,
            "smoking_status": "never smoked",
        },
    ),
    (
        "Paciente con BMI nulo (72 años, hipertensión, bmi=None)",
        {
            "gender": "Male",
            "age": 72.0,
            "hypertension": 1,
            "heart_disease": 0,
            "ever_married": "Yes",
            "work_type": "Self-employed",
            "Residence_type": "Urban",
            "avg_glucose_level": 175.4,
            "bmi": None,
            "smoking_status": "Unknown",
        },
    ),
)


def verificar_artefactos_locales(modelos_dir: Path) -> dict[str, Any]:
    """Comprueba la integridad del paquete ganador en ``modelos/`` y resúmenes MLflow/test."""
    archivos = (
        "config.json",
        "preprocesador.joblib",
        "modelo_final.keras",
        "mlflow_resumen.json",
        "test_metricas.json",
    )
    for nombre in archivos:
        ruta = modelos_dir / nombre
        if not ruta.is_file():
            raise FileNotFoundError(f"Falta el artefacto obligatorio de demo: {ruta}")

    config: dict[str, Any] = json.loads((modelos_dir / "config.json").read_text(encoding="utf-8"))
    mlflow_res: dict[str, Any] = json.loads(
        (modelos_dir / "mlflow_resumen.json").read_text(encoding="utf-8")
    )
    test_res: dict[str, Any] = json.loads(
        (modelos_dir / "test_metricas.json").read_text(encoding="utf-8")
    )

    total_runs = int(mlflow_res.get("total_runs", 0))
    if total_runs < _MIN_RUNS_MLFLOW:
        raise RuntimeError(
            f"Se esperaban >= {_MIN_RUNS_MLFLOW} runs en MLflow; encontrados {total_runs}."
        )
    if config.get("run_id") != test_res.get("ganador_run_id"):
        raise RuntimeError("El run_id de config.json no coincide con test_metricas.json.")

    return {
        "run_name": str(config["run_name"]),
        "run_id": str(config["run_id"]),
        "decision_threshold": float(config["decision_threshold"]),
        "total_runs": total_runs,
        "test_metrics": test_res["metricas_test"],
    }


def esperar_servicio(
    cliente: httpx.Client,
    *,
    espera_max_s: float = _ESPERA_ARRANQUE_S,
    intervalo_s: float = _INTERVALO_REINTENTO_S,
) -> float:
    """Reintenta ``GET /health`` hasta que responde 200 y devuelve los segundos esperados.

    El plan gratuito de Render suspende el servicio inactivo: la primera petición
    despierta el contenedor y puede tardar más de un minuto (arranque en frío).
    """
    inicio = time.monotonic()
    ultimo_error = "sin respuesta"
    while True:
        try:
            resp = cliente.get("/health")
            if resp.status_code == _HTTP_OK:
                return time.monotonic() - inicio
            ultimo_error = f"HTTP {resp.status_code}"
        except httpx.HTTPError as exc:
            ultimo_error = f"{type(exc).__name__}: {exc}"
        if time.monotonic() - inicio >= espera_max_s:
            raise RuntimeError(
                f"El servicio no respondió en {espera_max_s:.0f} s ({ultimo_error})."
            )
        time.sleep(intervalo_s)


def _ejecutar_flujo_http(cliente: TestClient | httpx.Client) -> dict[str, Any]:
    """Ejecuta /, /health, /predict (3 perfiles + 1 inválido) y /predictions."""
    resp_root = cliente.get("/")
    if resp_root.status_code != _HTTP_OK or "Hospital F5" not in resp_root.text:
        raise RuntimeError(f"GET / no sirvió el frontend esperado (status={resp_root.status_code})")

    resp_info = cliente.get("/api/info")
    if resp_info.status_code != _HTTP_OK:
        raise RuntimeError(f"GET /api/info devolvió {resp_info.status_code}")

    resp_health = cliente.get("/health")
    if resp_health.status_code != _HTTP_OK:
        raise RuntimeError(f"GET /health devolvió {resp_health.status_code}")
    health = resp_health.json()
    if health.get("status") != "ok" or not health.get("model_loaded"):
        raise RuntimeError(f"Estado de salud inesperado: {health}")
    if not health.get("database_connected"):
        raise RuntimeError(f"La base de datos no está conectada: {health}")

    predicciones: list[dict[str, Any]] = []
    for etiqueta, payload in CASOS_DEMO:
        resp_pred = cliente.post("/predict", json=payload)
        if resp_pred.status_code != _HTTP_OK:
            raise RuntimeError(f"POST /predict ({etiqueta}) devolvió {resp_pred.status_code}")
        datos_pred = resp_pred.json()
        if not isinstance(datos_pred.get("prediction_id"), int):
            raise RuntimeError(f"Falta prediction_id persistido en respuesta: {datos_pred}")
        predicciones.append({"caso": etiqueta, **datos_pred})

    resp_invalido = cliente.post("/predict", json=CASO_INVALIDO)
    if resp_invalido.status_code != _HTTP_UNPROCESSABLE:
        raise RuntimeError(
            "POST /predict con categoría desconocida debía devolver 422; "
            f"devolvió {resp_invalido.status_code}"
        )

    resp_hist = cliente.get("/predictions?limit=10")
    if resp_hist.status_code != _HTTP_OK:
        raise RuntimeError(f"GET /predictions devolvió {resp_hist.status_code}")
    historial = resp_hist.json()
    if len(historial) < len(CASOS_DEMO):
        raise RuntimeError(
            f"Se esperaban al menos {len(CASOS_DEMO)} registros en BD; encontrados {len(historial)}"
        )

    return {
        "health": health,
        "predicciones": predicciones,
        "validacion_422": True,
        "total_historial_consultado": len(historial),
    }


def ejecutar_ensayo_demo(
    *,
    base_url: str | None = None,
    modelos_dir: Path | None = None,
    espera_max_s: float = _ESPERA_ARRANQUE_S,
) -> dict[str, Any]:
    """Ejecuta el ensayo completo en local (TestClient) o contra una URL pública (Render)."""
    ruta_modelos = modelos_dir if modelos_dir is not None else ROOT_DIR / "modelos"
    resumen_modelo = verificar_artefactos_locales(ruta_modelos)

    if base_url:
        url_limpia = base_url.strip().rstrip("/")
        with httpx.Client(base_url=url_limpia, timeout=60.0) as cliente:
            segundos_arranque = esperar_servicio(cliente, espera_max_s=espera_max_s)
            resultado_api = _ejecutar_flujo_http(cliente)
        modo = f"remoto ({url_limpia}, disponible en {segundos_arranque:.1f} s)"
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_url = f"sqlite:///{(Path(tmp_dir) / 'demo_rehearsal.db').as_posix()}"
            app = crear_app(modelos_dir=ruta_modelos, database_url=db_url)
            with TestClient(app) as cliente:
                resultado_api = _ejecutar_flujo_http(cliente)
        modo = "local (FastAPI TestClient + SQLite temporal)"

    return {
        "modo": modo,
        "modelo": resumen_modelo,
        **resultado_api,
    }


def _imprimir_resumen(resumen: dict[str, Any]) -> None:
    """Muestra por consola un informe legible del ensayo de demo."""
    modelo = resumen["modelo"]
    test_m = modelo["test_metrics"]
    print("=" * 72)
    print(f"ENSAYO DE DEMO EN VIVO — Hospital F5 | Modo: {resumen['modo']}")
    print("=" * 72)
    print(
        f"Modelo ganador: {modelo['run_name']} (run_id={modelo['run_id']}, "
        f"runs MLflow={modelo['total_runs']}, umbral={modelo['decision_threshold']:.2f})"
    )
    print(
        f"Métricas Test (n=748): Recall={test_m['recall']:.4f} | "
        f"Precision={test_m['precision']:.4f} | F1={test_m['f1']:.4f} | "
        f"AUC-ROC={test_m['auc_roc']:.4f}"
    )
    print(
        f"/health -> status={resumen['health']['status']}, "
        f"model_loaded={resumen['health']['model_loaded']}, "
        f"database_connected={resumen['health']['database_connected']}"
    )
    print("-" * 72)
    for item in resumen["predicciones"]:
        print(
            f"  [id={item['prediction_id']}] {item['caso']} -> "
            f"pred={item['stroke_prediction']} ({item['risk_level']}), "
            f"proba={item['stroke_probability']:.4f}"
        )
    print("  [422] Categoría desconocida (gender='hombre') -> rechazada por validación")
    print("-" * 72)
    print(f"/predictions -> {resumen['total_historial_consultado']} registro(s) verificados en BD.")
    print("RESULTADO DEL ENSAYO: OK")


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI para ensayar la demo en local o contra Render."""
    parser = argparse.ArgumentParser(
        description="Ensaya de extremo a extremo la demo del proyecto Stroke Risk MLOps."
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="URL base de la API desplegada (p. ej. https://stroke-risk-mlops-levi.onrender.com).",
    )
    parser.add_argument(
        "--espera-max",
        type=float,
        default=_ESPERA_ARRANQUE_S,
        help="Segundos máximos esperando a que despierte el servicio remoto (por defecto 180).",
    )
    args = parser.parse_args(argv)
    resumen = ejecutar_ensayo_demo(base_url=args.base_url, espera_max_s=args.espera_max)
    _imprimir_resumen(resumen)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
