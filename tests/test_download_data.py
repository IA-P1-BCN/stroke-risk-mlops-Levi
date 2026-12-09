"""Tests de ``scripts/download_data.py`` sin acceso a red (se simula ``urlopen``)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from scripts import download_data
from scripts.download_data import download_stroke_dataset

CSV_VALIDO = b"gender,age,stroke\nMale,67,1\nFemale,45,0\n"


def _simular_descarga(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> list[str]:
    """Sustituye ``urlopen`` por una respuesta en memoria y registra las URLs pedidas."""
    llamadas: list[str] = []

    def falso_urlopen(request, timeout):  # noqa: ARG001 - firma de urllib
        llamadas.append(request.full_url)
        return io.BytesIO(payload)

    monkeypatch.setattr(download_data.urllib.request, "urlopen", falso_urlopen)
    return llamadas


def test_descarga_valida_guarda_el_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    llamadas = _simular_descarga(monkeypatch, CSV_VALIDO)
    destino = tmp_path / "data" / "stroke.csv"

    ruta = download_stroke_dataset(destino)

    assert ruta == destino
    assert destino.read_bytes() == CSV_VALIDO
    assert llamadas == [download_data.DRIVE_DOWNLOAD_URL]


def test_no_descarga_si_ya_existe_salvo_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llamadas = _simular_descarga(monkeypatch, CSV_VALIDO)
    destino = tmp_path / "stroke.csv"
    destino.write_bytes(b"contenido previo")

    download_stroke_dataset(destino)
    assert destino.read_bytes() == b"contenido previo"
    assert llamadas == []

    download_stroke_dataset(destino, force=True)
    assert destino.read_bytes() == CSV_VALIDO
    assert len(llamadas) == 1


def test_rechaza_respuesta_html(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _simular_descarga(monkeypatch, b"<!DOCTYPE html><html>Acceso denegado</html>")
    destino = tmp_path / "stroke.csv"

    with pytest.raises(ValueError, match="HTML"):
        download_stroke_dataset(destino)
    assert not destino.exists()


def test_rechaza_csv_sin_columna_stroke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _simular_descarga(monkeypatch, b"gender,age\nMale,67\n")

    with pytest.raises(ValueError, match="stroke"):
        download_stroke_dataset(tmp_path / "stroke.csv")


@pytest.mark.parametrize("url", ["http://example.com/x.csv", "file:///etc/passwd"])
def test_rechaza_urls_que_no_son_https(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    llamadas = _simular_descarga(monkeypatch, CSV_VALIDO)

    with pytest.raises(ValueError, match="https"):
        download_stroke_dataset(tmp_path / "stroke.csv", url=url)
    assert llamadas == []
