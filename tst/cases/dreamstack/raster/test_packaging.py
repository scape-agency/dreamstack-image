# -*- coding: utf-8 -*-

"""
Packaging regression tests: version, namespace layout, scripts, dependencies.
"""

from __future__ import annotations

import ast
import importlib
import re
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
SRC = REPO / "src"
PYPROJECT = tomllib.loads((REPO / "pyproject.toml").read_text())
POETRY = PYPROJECT["tool"]["poetry"]

# Distribution name -> top-level import name.
IMPORT_NAMES = {
    "numpy": "numpy",
    "pillow": "PIL",
    "scikit-image": "skimage",
    "opencv-python": "cv2",
    "scipy": "scipy",
    "cairosvg": "cairosvg",
    "piexif": "piexif",
    "rawpy": "rawpy",
    "psd-tools": "psd_tools",
    "imageio": "imageio",
    "OpenEXR": "OpenEXR",
    "Pillow-heif": "pillow_heif",
    "ultralytics": "ultralytics",
    "transformers": "transformers",
    "groundingdino-py": "groundingdino",
    "segment-anything": "segment_anything",
    "chimp-openai": "chimp.openai",
    "chimp-mistral": "chimp.mistral",
    "mediapipe": "mediapipe",
    "scikit-learn": "sklearn",
    "torch": "torch",
    "matplotlib": "matplotlib",
    "rembg": "rembg",
}


def _declared() -> dict[str, dict | str]:
    return {k: v for k, v in POETRY["dependencies"].items() if k != "python"}


def test_version_matches_pyproject() -> None:
    from dreamstack.raster import __version__

    assert __version__ == PYPROJECT["project"]["version"]


def test_ships_only_the_video_portion() -> None:
    assert not (SRC / "dreamstack" / "__init__.py").exists()
    assert POETRY["packages"] == [{"include": "dreamstack/raster", "from": "src"}]


def test_console_scripts_resolve() -> None:
    scripts = {
        **PYPROJECT.get("project", {}).get("scripts", {}),
        **POETRY.get("scripts", {}),
    }
    assert "test" not in scripts
    for target in scripts.values():
        module, _, func = target.partition(":")
        assert callable(getattr(importlib.import_module(module), func))


def test_every_declared_dependency_is_imported() -> None:
    code = "\n".join(p.read_text() for p in (SRC / "dreamstack").rglob("*.py"))
    for dist in _declared():
        name = re.escape(IMPORT_NAMES[dist])
        pattern = (
            rf"^\s*(import|from) {name}\b"
            rf"|(require|import_module)\(\s*\"{name}[\".]"
        )
        assert re.search(pattern, code, re.M), dist


def test_extras_list_optional_dependencies() -> None:
    optional = {
        k for k, v in _declared().items() if isinstance(v, dict) and v.get("optional")
    }
    in_extras = {d for deps in POETRY["extras"].values() for d in deps}
    assert optional == in_extras


def _import_time_modules() -> set[str]:
    """Top-level names imported outside any function body in src/."""
    names: set[str] = set()

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Import):
                names.update(a.name.split(".")[0] for a in child.names)
            elif isinstance(child, ast.ImportFrom) and child.level == 0:
                names.add((child.module or "").split(".")[0])
            visit(child)

    for path in (SRC / "dreamstack").rglob("*.py"):
        visit(ast.parse(path.read_text()))
    return names


def test_import_time_modules_are_required_dependencies() -> None:
    """Every third-party module imported at module load is a required dependency."""
    third_party = _import_time_modules() - set(sys.stdlib_module_names) - {"dreamstack"}
    required = {
        IMPORT_NAMES[d].split(".")[0]
        for d, v in _declared().items()
        if not (isinstance(v, dict) and v.get("optional"))
    }
    assert third_party <= required
    assert {"numpy", "cv2", "scipy"} <= third_party
