# -*- coding: utf-8 -*-

"""
SVG loading needs the Cairo C library; without it the error says how to get it.
"""

from __future__ import annotations

import sys

import pytest

from dreamstack.raster.io import CairoNotFoundError
from dreamstack.raster.io.loader import _cairo, load_svg

SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="8" height="6">'
    '<rect width="8" height="6" fill="#ff0000"/></svg>'
)


class _CairoMissing:
    """A meta-path finder that makes ``import cairosvg`` fail like cffi does."""

    def find_spec(self, name, path=None, target=None):  # noqa: ARG002
        if name.split(".")[0] in ("cairosvg", "cairocffi"):
            raise OSError("cannot load library 'libcairo.2.dylib': no such file")
        return None


@pytest.fixture
def no_cairo(monkeypatch):
    for name in list(sys.modules):
        if name.split(".")[0] in ("cairosvg", "cairocffi"):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_CairoMissing(), *sys.meta_path])
    monkeypatch.setattr(_cairo, "_homebrew_cairo_dir", lambda: None)


def test_missing_cairo_names_the_system_package(no_cairo, tmp_path) -> None:
    svg = tmp_path / "red.svg"
    svg.write_text(SVG)
    with pytest.raises(CairoNotFoundError) as info:
        load_svg(svg)
    message = str(info.value)
    assert "brew install cairo" in message
    assert "apt install libcairo2" in message
    assert "libcairo.2.dylib" in message
    assert isinstance(info.value, OSError)


def test_missing_cairosvg_package_is_an_import_error(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "cairosvg", None)
    with pytest.raises(ImportError, match="pip install dreamstack-raster"):
        _cairo.import_cairosvg()


def test_homebrew_dir_is_retried_and_env_restored(monkeypatch, tmp_path) -> None:
    calls: list[str | None] = []

    def fake_import(name: str):
        calls.append(_cairo.os.environ.get("DYLD_FALLBACK_LIBRARY_PATH"))
        if len(calls) == 1:
            raise OSError("cannot load library 'libcairo.2.dylib'")
        return "cairosvg-module"

    monkeypatch.setattr(_cairo.sys, "platform", "darwin")
    monkeypatch.delenv("DYLD_FALLBACK_LIBRARY_PATH", raising=False)
    monkeypatch.setattr(_cairo.importlib, "import_module", fake_import)
    monkeypatch.setattr(_cairo, "_homebrew_cairo_dir", lambda: str(tmp_path))
    assert _cairo.import_cairosvg() == "cairosvg-module"
    assert calls == [None, str(tmp_path)]
    assert "DYLD_FALLBACK_LIBRARY_PATH" not in _cairo.os.environ


def test_renders_red_when_cairo_is_available(tmp_path) -> None:
    try:
        _cairo.import_cairosvg()
    except CairoNotFoundError as exc:
        pytest.skip(str(exc))
    svg = tmp_path / "red.svg"
    svg.write_text(SVG)
    data = load_svg(svg).to_numpy()
    assert data.shape == (6, 8, 4)
    assert data[3, 4].tolist() == [255, 0, 0, 255]
