"""Tests para el script reproducible de ensayo de la demo en vivo."""

from __future__ import annotations

import httpx
import pytest

from scripts.rehearse_demo import ejecutar_ensayo_demo, esperar_servicio, main


def test_ensayo_demo_local_completo() -> None:
    """Ejecuta el ensayo de demo en local y valida modelo, API y persistencia en BD."""
    resumen = ejecutar_ensayo_demo()
    assert resumen["health"]["status"] == "ok"
    assert resumen["health"]["model_loaded"] is True
    assert resumen["health"]["database_connected"] is True
    assert len(resumen["predicciones"]) == 3
    assert resumen["total_historial_consultado"] == 3
    assert main([]) == 0


def test_ensayo_demo_local_valida_422() -> None:
    """El ensayo comprueba que una categoría desconocida se rechaza con 422."""
    resumen = ejecutar_ensayo_demo()
    assert resumen["validacion_422"] is True


def _cliente_simulado(respuestas: list[int | Exception]) -> httpx.Client:
    """Cliente httpx cuyo ``/health`` devuelve en orden los códigos o errores indicados."""
    pendientes = iter(respuestas)

    def manejador(request: httpx.Request) -> httpx.Response:
        siguiente = next(pendientes)
        if isinstance(siguiente, Exception):
            raise siguiente
        return httpx.Response(siguiente, json={"status": "ok"}, request=request)

    return httpx.Client(base_url="https://demo.test", transport=httpx.MockTransport(manejador))


def test_esperar_servicio_reintenta_hasta_que_despierta() -> None:
    """Simula un arranque en frío: error de conexión y 502 antes de responder 200."""
    errores: list[int | Exception] = [httpx.ConnectError("dormido"), 502, 200]
    with _cliente_simulado(errores) as cliente:
        segundos = esperar_servicio(cliente, espera_max_s=5.0, intervalo_s=0.0)
    assert segundos >= 0.0


def test_esperar_servicio_falla_si_no_despierta() -> None:
    """Si el servicio no responde 200 dentro del plazo, se informa con RuntimeError."""
    with (
        _cliente_simulado([503] * 50) as cliente,
        pytest.raises(RuntimeError, match="no respondió"),
    ):
        esperar_servicio(cliente, espera_max_s=0.0, intervalo_s=0.0)
