# -*- coding: utf-8 -*-

"""
Drawing functions keep RGB(A) channel order and alpha (doc/conventions.md).

They used to reverse colours to BGR and write alpha 0 into RGBA arrays.
"""

from __future__ import annotations

import numpy as np
import pytest

from dreamstack.raster.drawing import (
    arrow,
    draw_text,
    ellipse,
    fill_color,
    line,
    polygon,
    rectangle,
    rounded_rect,
    star,
)
from dreamstack.raster.drawing._cv_color import cv_color

RGBA = (255, 100, 10, 200)


def _rgba() -> np.ndarray:
    return np.zeros((80, 80, 4), dtype=np.uint8)


def _rgb() -> np.ndarray:
    return np.zeros((80, 80, 3), dtype=np.uint8)


SHAPES = {
    "star": lambda img, c: star(img, (40, 40), 30, 15, color=c, filled=True),
    "ellipse": lambda img, c: ellipse(img, (40, 40), (20, 20), c, filled=True),
    "rectangle": lambda img, c: rectangle(img, 10, 10, 60, 60, c, filled=True),
    "rounded_rect": lambda img, c: rounded_rect(img, 10, 10, 60, 60, 8, c, filled=True),
    "polygon": lambda img, c: polygon(
        img, [(10, 10), (70, 10), (70, 70), (10, 70)], c, filled=True
    ),
    "line": lambda img, c: line(img, (0, 40), (79, 40), c, thickness=5),
    "arrow": lambda img, c: arrow(img, (0, 40), (79, 40), c, thickness=5),
}


@pytest.mark.parametrize("name", SHAPES)
def test_shape_keeps_rgba_order_and_alpha(name: str) -> None:
    out = SHAPES[name](_rgba(), RGBA)
    np.testing.assert_array_equal(out[40, 40], RGBA)


@pytest.mark.parametrize("name", SHAPES)
def test_shape_on_rgb_with_rgb_color(name: str) -> None:
    out = SHAPES[name](_rgb(), (255, 100, 10))
    np.testing.assert_array_equal(out[40, 40], (255, 100, 10))


def test_rgb_color_on_rgba_image_is_opaque() -> None:
    out = SHAPES["rectangle"](_rgba(), (255, 100, 10))
    np.testing.assert_array_equal(out[40, 40], (255, 100, 10, 255))


def test_text_is_drawn_in_rgb_order() -> None:
    out = draw_text(_rgb(), "Hi", (10, 50), color=(255, 100, 10, 255), font_scale=1.0)
    red, green, blue = out.reshape(-1, 3).max(axis=0)
    assert red > green > blue


@pytest.mark.parametrize("contiguous", [True, False])
def test_fill_color_rgba(contiguous: bool) -> None:
    img = _rgba()
    img[:, 40:, :3] = 200
    out = fill_color(img, 5, 5, RGBA, contiguous=contiguous)
    np.testing.assert_array_equal(out[40, 10], RGBA)
    np.testing.assert_array_equal(out[40, 60], (200, 200, 200, 0))


def test_fill_color_rgb() -> None:
    out = fill_color(_rgb(), 5, 5, (255, 100, 10))
    np.testing.assert_array_equal(out[40, 40], (255, 100, 10))


@pytest.mark.parametrize(
    ("shape", "expected"),
    [((4, 4), (136,)), ((4, 4, 1), (136,)), ((4, 4, 2), (136, 200))],  # Rec. 601 luma,
)
def test_cv_color_grayscale(shape: tuple, expected: tuple) -> None:
    assert cv_color(RGBA, np.zeros(shape, np.uint8)) == expected
