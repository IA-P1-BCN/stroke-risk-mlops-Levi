"""Descarga reproducible del Stroke Dataset oficial hacia ``data/stroke_dataset.csv``."""

from __future__ import annotations

import argparse
import pathlib
import urllib.request

DRIVE_FILE_ID = "1rGjfDHCvVpQbHK2mGW48nnVwulKAZVOF"
DRIVE_DOWNLOAD_URL = f"https://drive.google.com/uc?export=download&id={DRIVE_FILE_ID}"
DEFAULT_OUTPUT_PATH = pathlib.Path("data/stroke_dataset.csv")


def download_stroke_dataset(
    output_path: pathlib.Path = DEFAULT_OUTPUT_PATH,
    *,
    force: bool = False,
    url: str = DRIVE_DOWNLOAD_URL,
) -> pathlib.Path:
    """Descarga ``stroke_dataset.csv`` desde Google Drive de forma idempotente.

    Valida que el contenido descargado no sea una página HTML y que incluya la
    columna objetivo ``stroke`` en la cabecera.
    """
    output_path = pathlib.Path(output_path)
    if output_path.exists() and not force:
        return output_path

    # Solo HTTPS: evita que una URL file:// u otro esquema lea ficheros locales.
    if not url.startswith("https://"):
        raise ValueError(f"Solo se admiten URLs https:// para descargar el dataset: {url}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(  # noqa: S310 - esquema validado arriba
        url,
        headers={"User-Agent": "stroke-risk-mlops-downloader/1.0"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310  # nosec B310
        payload = response.read()

    preview = payload[:512].decode("utf-8", errors="ignore").lstrip().lower()
    if preview.startswith(("<!doctype", "<html")):
        raise ValueError(
            "La descarga devolvió HTML en lugar de CSV. "
            "Verifica el enlace de Google Drive o descarga el archivo manualmente."
        )

    header_line = payload.splitlines()[0].decode("utf-8", errors="ignore") if payload else ""
    columns = [col.strip().strip('"') for col in header_line.split(",")]
    if "stroke" not in columns:
        raise ValueError(
            f"El archivo descargado no contiene la columna esperada 'stroke'. Cabecera: {columns}"
        )

    output_path.write_bytes(payload)
    return output_path


def main() -> None:
    """Punto de entrada CLI para descargar el dataset de ictus."""
    parser = argparse.ArgumentParser(
        description="Descarga stroke_dataset.csv en data/ (ignorado en Git)."
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Ruta destino del CSV (por defecto: data/stroke_dataset.csv).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Sobrescribe el archivo aunque ya exista en disco.",
    )
    args = parser.parse_args()

    saved_path = download_stroke_dataset(args.output, force=args.force)
    size_kb = saved_path.stat().st_size / 1024
    print(f"Dataset listo en {saved_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
