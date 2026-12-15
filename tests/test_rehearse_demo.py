"""Tests para el script reproducible de ensayo de la demo en vivo."""

from __future__ import annotations

from scripts.rehearse_demo import ejecutar_ensayo_demo, main


def test_ensayo_demo_local_completo() -> None:
    """Ejecuta el ensayo de demo en local y valida modelo, API y persistencia en BD."""
    resumen = ejecutar_ensayo_demo()
    assert resumen["health"]["status"] == "ok"
    assert resumen["health"]["model_loaded"] is True
    assert resumen["health"]["database_connected"] is True
    assert len(resumen["predicciones"]) == 3
    assert resumen["total_historial_consultado"] == 3
    assert main([]) == 0
