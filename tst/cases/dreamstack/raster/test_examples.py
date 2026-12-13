# -*- coding: utf-8 -*-

"""
Every script in exa/ runs with no arguments.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image as PILImage

REPO = Path(__file__).resolve().parents[4]
SCRIPTS = sorted((REPO / "exa").glob("*.py"))


def test_there_is_an_example() -> None:
    assert SCRIPTS


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_example_runs(script: Path, tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_poster_colours(tmp_path: Path) -> None:
    """The star is yellow and the ellipse light blue (not BGR-swapped)."""
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    subprocess.run(
        [sys.executable, str(REPO / "exa" / "poster.py"), "p.png"],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
    )
    with PILImage.open(tmp_path / "p.png") as img:
        rgb = img.convert("RGB")
        star_r, star_g, star_b = rgb.getpixel((110, 95))
        ell_r, ell_g, ell_b = rgb.getpixel((225, 100))
    assert star_r > star_b and star_g > star_b
    assert ell_b > ell_r
