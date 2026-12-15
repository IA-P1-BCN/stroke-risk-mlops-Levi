"""Tests de humo iniciales para validar el esqueleto del repositorio y los workflows."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

REQUIRED_DIRS = (
    "data",
    "notebooks",
    "src",
    "api",
    "modelos",
    "tests",
    "obsidian-vault",
)

REQUIRED_FILES = (
    ".gitignore",
    ".env.example",
    "requirements.txt",
    "pyproject.toml",
    "CONTRIBUTING.md",
    "README.md",
)

REQUIRED_WORKFLOWS = (
    "ci.yml",
    "cd.yml",
    "project-automation.yml",
    "daily-standup.yml",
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


def test_github_workflows_do_not_use_job_level_hashfiles() -> None:
    """Verifica que existen los workflows clave y no usan hashFiles() a nivel de job."""
    workflows_dir = ROOT_DIR / ".github" / "workflows"
    assert workflows_dir.is_dir(), "Falta la carpeta .github/workflows"

    for wf_name in REQUIRED_WORKFLOWS:
        wf_path = workflows_dir / wf_name
        assert wf_path.is_file(), f"Falta el workflow: {wf_name}"

    for wf_path in workflows_dir.glob("*.yml"):
        lines = wf_path.read_text(encoding="utf-8").splitlines()
        for lineno, line in enumerate(lines, start=1):
            if line.startswith("    if:") and "hashFiles(" in line:
                raise AssertionError(
                    f"{wf_path.name}:{lineno} usa hashFiles() en condición a nivel de job"
                )


def _leer_versiones_fijadas(ruta: Path) -> dict[str, str]:
    """Extrae un mapa paquete->versión exacta desde un fichero requirements."""
    versiones: dict[str, str] = {}
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        limpia = linea.strip()
        if not limpia or limpia.startswith("#"):
            continue
        assert "==" in limpia, f"Dependencia sin versión fijada en {ruta.name}: {limpia}"
        paquete, version = limpia.split("==", maxsplit=1)
        versiones[paquete.strip().lower()] = version.strip()
    return versiones


def test_archivos_despliegue_y_dependencias_api_sincronizadas() -> None:
    """Verifica Dockerfile, compose, render.yaml y paridad de requirements-api.txt."""
    for nombre in (
        "Dockerfile",
        ".dockerignore",
        "docker-compose.yml",
        "render.yaml",
        "requirements-api.txt",
    ):
        assert (ROOT_DIR / nombre).is_file(), f"Falta el archivo de despliegue: {nombre}"

    req_base = _leer_versiones_fijadas(ROOT_DIR / "requirements.txt")
    req_api = _leer_versiones_fijadas(ROOT_DIR / "requirements-api.txt")
    assert req_api, "requirements-api.txt no puede estar vacío"
    for paquete, version in req_api.items():
        assert req_base.get(paquete) == version, (
            f"Versión desincronizada para {paquete}: {version} vs {req_base.get(paquete)}"
        )
