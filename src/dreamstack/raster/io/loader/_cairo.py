# -*- coding: utf-8 -*-

"""
Dreamstack Raster - import cairosvg, or explain how to get Cairo
================================================================

cairosvg is a regular dependency, but it binds the Cairo C library at import
time, which pip cannot install. Without it ``import cairosvg`` raises a bare
``OSError`` from cffi. :func:`import_cairosvg` turns that into
:class:`CairoNotFoundError`, which names the system package to install.

On macOS a Homebrew Cairo lives in ``/opt/homebrew/lib`` (or
``/usr/local/lib``), which the dynamic loader does not search for Python
builds outside Homebrew. If Cairo is there, the import is retried with that
directory on ``DYLD_FALLBACK_LIBRARY_PATH`` for the duration of the import.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType

INSTALL_HINT = (
    "Install Cairo with your system package manager: "
    "'brew install cairo' (macOS), "
    "'apt install libcairo2' (Debian/Ubuntu), "
    "'dnf install cairo' (Fedora), "
    "or the GTK runtime on Windows."
)

_HOMEBREW_LIB_DIRS = ("/opt/homebrew/lib", "/usr/local/lib")


class CairoNotFoundError(OSError):
    """The Cairo C library that cairosvg needs could not be loaded."""


def _homebrew_cairo_dir() -> str | None:
    prefix = os.environ.get("HOMEBREW_PREFIX")
    candidates = ([f"{prefix}/lib"] if prefix else []) + list(_HOMEBREW_LIB_DIRS)
    for directory in candidates:
        if (Path(directory) / "libcairo.2.dylib").exists():
            return directory
    return None


def _forget_partial_imports() -> None:
    for name in list(sys.modules):
        if name.split(".")[0] in ("cairosvg", "cairocffi"):
            del sys.modules[name]


def _import_with_fallback_path(directory: str) -> ModuleType:
    key = "DYLD_FALLBACK_LIBRARY_PATH"
    previous = os.environ.get(key)
    os.environ[key] = directory if not previous else f"{previous}:{directory}"
    try:
        _forget_partial_imports()
        return importlib.import_module("cairosvg")
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def import_cairosvg(feature: str = "SVG loading") -> ModuleType:
    """Import cairosvg, raising :class:`CairoNotFoundError` without Cairo."""
    try:
        return importlib.import_module("cairosvg")
    except ImportError as exc:
        raise ImportError(
            f"{feature} requires the 'cairosvg' package, a dependency of "
            "dreamstack-raster. Reinstall it with: pip install dreamstack-raster"
        ) from exc
    except OSError as exc:
        first_error = exc

    if sys.platform == "darwin":
        directory = _homebrew_cairo_dir()
        if directory is not None:
            try:
                return _import_with_fallback_path(directory)
            except OSError as exc:
                first_error = exc

    _forget_partial_imports()
    raise CairoNotFoundError(
        f"{feature} uses cairosvg, which needs the Cairo C library, and Cairo "
        f"could not be loaded. {INSTALL_HINT} "
        f"(Original error: {str(first_error).splitlines()[0]})"
    ) from first_error
