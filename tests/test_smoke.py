"""Tests de humo iniciales para validar el esqueleto del repositorio."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

REQUIRED_DIRS = (
    "data",
    "notebooks",
    "src",
    "api",
    "modelos",
    "tests",
)

REQUIRED_FILES = (
    ".gitignore",
    ".env.example",
    "requirements.txt",
)


def test_required_directories_exist() -> None:
    """Verifica que las carpetas base del proyecto existen."""
    for directory in REQUIRED_DIRS:
        assert (ROOT_DIR / directory).is_dir(), f"Falta la carpeta: {directory}"


def test_required_files_exist() -> None:
    """Verifica que los archivos de configuración base existen."""
    for filename in REQUIRED_FILES:
        assert (ROOT_DIR / filename).is_file(), f"Falta el archivo: {filename}"


def test_packages_are_importable() -> None:
    """Verifica que los paquetes Python principales se pueden importar."""
    import api
    import src
    import tests

    assert src is not None
    assert api is not None
    assert tests is not None
