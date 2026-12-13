# -*- coding: utf-8 -*-

"""
The examples in the package docstring, README.md and doc/*.md must run.
"""

from __future__ import annotations

import doctest
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

import dreamstack.raster

REPO = Path(__file__).resolve().parents[4]
DOCS = [REPO / "README.md", *sorted((REPO / "doc").glob("*.md"))]
BLOCK = re.compile(r"^```python\n(.*?)^```", re.S | re.M)


def test_package_docstring_example() -> None:
    finder = doctest.DocTestFinder(recurse=False)
    (test,) = finder.find(dreamstack.raster, "dreamstack.raster")
    assert test.examples, "the package docstring should carry an example"
    result = doctest.DocTestRunner(verbose=False).run(test)
    assert result.failed == 0


def _blocks() -> list:
    params = []
    for doc in DOCS:
        text = doc.read_text()
        for match in BLOCK.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            params.append(pytest.param(match.group(1), id=f"{doc.name}:{line}"))
    return params


@pytest.mark.parametrize("code", _blocks())
def test_doc_block_runs(code: str, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    # A stand-in for the "photo.jpg" the examples open.
    rng = np.random.default_rng(0)
    photo = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
    PILImage.fromarray(photo).save(tmp_path / "photo.jpg")
    exec(compile(code, "<doc>", "exec"), {"__name__": "__doc_example__"})


def test_doc_links_stay_inside_doc() -> None:
    doc_dir = REPO / "doc"
    for page in doc_dir.rglob("*.md"):
        for target in re.findall(r"\]\(([^)#\s]+)", page.read_text()):
            if re.match(r"[a-z]+:", target):
                continue
            resolved = (page.parent / target).resolve()
            assert resolved.is_file(), f"{page.name}: {target}"
            assert doc_dir in resolved.parents, f"{page.name}: {target}"
