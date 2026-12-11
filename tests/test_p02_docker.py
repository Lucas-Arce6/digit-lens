"""Tests de la imagen de Docker. No necesitan Docker: revisan los archivos que la arman."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_PACKAGES = {"torch", "numpy", "fastapi", "uvicorn", "pillow"}
PROJECT = {"digits", "app"}  # los paquetes del proyecto: se siguen sus imports


def pins(path: Path) -> dict[str, str]:
    """Las versiones fijas de un requirements: {"torch": "2.15.0+cpu", ...}."""
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, version = (part.strip() for part in line.split("=="))
            found[name.lower()] = version
    return found


def base(version: str) -> str:
    """2.15.0+cpu → 2.15.0: la misma versión, armada para CPU o para CUDA."""
    return version.split("+")[0]


def test_docker_uses_the_same_versions():
    docker = pins(ROOT / "requirements-docker.txt")
    local = pins(ROOT / "requirements.txt")
    assert docker.keys() == APP_PACKAGES  # solo lo que usa la app
    for name, version in docker.items():
        assert base(version) == base(local[name]), f"{name}: {version} contra {local[name]}"


def test_ci_uses_the_same_versions():
    # Los tests en GitHub (etapa 6): todo lo de requirements.txt, con PyTorch solo CPU.
    ci = pins(ROOT / "requirements-ci.txt")
    local = pins(ROOT / "requirements.txt")
    assert ci.keys() == local.keys()
    for name, version in ci.items():
        assert base(version) == base(local[name]), f"{name}: {version} contra {local[name]}"
    assert ci["torch"].endswith("+cpu") and ci["torchvision"].endswith("+cpu")


def test_docker_torch_is_cpu_only():
    text = (ROOT / "requirements-docker.txt").read_text(encoding="utf-8")
    assert pins(ROOT / "requirements-docker.txt")["torch"].endswith("+cpu")
    assert "download.pytorch.org/whl/cpu" in text


def module_file(module: str) -> Path | None:
    """El archivo de un módulo del proyecto ("digits.lens" → digits/lens.py), o None."""
    base = ROOT.joinpath(*module.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def loaded_at_start(path: Path, seen: set[str]) -> set[str]:
    """Las librerías que se cargan al importar un archivo: sus imports de arriba de todo, y los
    de los módulos del proyecto que importa (y así siguiendo).

    Solo los de arriba de todo: un import adentro de una función (torchvision en `data.py`, para
    bajar MNIST) se carga recién si alguien llama a esa función, y la app nunca la llama.
    """
    found = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            # "from digits import report" también carga digits/report.py
            modules = [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
        else:
            continue
        for module in modules:
            top = module.split(".")[0]
            found.add(top)
            if top in PROJECT and module not in seen and (file := module_file(module)):
                seen.add(module)
                found |= loaded_at_start(file, seen)
    return found


def test_the_import_walk_sees_through_the_project():
    # torch y PIL no los importa serve.py: llegan por digits/lens.py y digits/preprocess.py.
    assert {"fastapi", "uvicorn", "torch", "PIL"} <= loaded_at_start(ROOT / "serve.py", set())
    # Y train.py sí carga matplotlib (por digits/report.py): el test lo detectaría.
    assert "matplotlib" in loaded_at_start(ROOT / "train.py", set())


def test_the_app_does_not_need_training_libraries():
    # La imagen no trae matplotlib ni torchvision: si la app los importara, no arrancaría.
    for program in ("serve.py", "rescore.py", "query.py"):
        loaded = loaded_at_start(ROOT / program, set())
        assert not loaded & {"matplotlib", "torchvision"}, program


def test_the_page_builder_needs_nothing_installed():
    # GitHub arma la página de la demo con Python pelado, sin pip install.
    loaded = loaded_at_start(ROOT / "build_page.py", set())
    assert not loaded & (APP_PACKAGES | {"PIL", "matplotlib", "torchvision"})


def test_the_image_runs_as_a_normal_user_and_keeps_drawings_in_a_volume():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "\nUSER lens\n" in dockerfile
    assert "\nVOLUME /data\n" in dockerfile
    assert '"--db", "/data/drawings.db"' in dockerfile
