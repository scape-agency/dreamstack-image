# -*- coding: utf-8 -*-

"""
Layer effects take RGB colours and write them in RGB(A) order.

They used to reverse the colour to BGR, so red shadows, glows, overlays
and strokes came out blue.
"""

from __future__ import annotations

import numpy as np
import pytest

from dreamstack.raster.effects import (
    bevel_emboss,
    color_overlay,
    drop_shadow,
    gradient_overlay,
    inner_glow,
    inner_shadow,
    outer_glow,
    stroke_effect,
)
from dreamstack.raster.effects.bevel.bevel_emboss import BevelStyle

RED = (255, 0, 0)


def _square(fill: tuple[int, int, int, int] = (128, 128, 128, 255)) -> np.ndarray:
    img = np.zeros((60, 60, 4), dtype=np.uint8)
    img[15:45, 15:45] = fill
    return img


def _redder_than_blue(pixels: np.ndarray) -> bool:
    pixels = pixels.reshape(-1, 4).astype(np.int64)
    visible = pixels[pixels[:, 3] > 0]
    return visible[:, 0].sum() > visible[:, 2].sum()


def test_color_overlay() -> None:
    out = color_overlay(_square(), RED)
    np.testing.assert_array_equal(out[30, 30, :3], RED)


def test_drop_shadow() -> None:
    sq = _square()
    out = drop_shadow(sq, offset=(8, 8), color=RED, opacity=1.0, blur=1.0)
    pad = (out.shape[0] - 60) // 2
    shadow_only = out[pad + 46 : pad + 52, pad + 30]  # below the square
    assert _redder_than_blue(shadow_only)


def test_outer_glow() -> None:
    out = outer_glow(_square(), color=RED, opacity=1.0, blur=2.0)
    pad = (out.shape[0] - 60) // 2
    assert _redder_than_blue(out[pad + 30, pad + 8 : pad + 14])


@pytest.mark.parametrize(
    "effect",
    [
        lambda img: inner_glow(img, color=RED, opacity=1.0),
        lambda img: inner_shadow(img, color=RED, opacity=1.0, offset=(4, 4)),
        lambda img: stroke_effect(img, RED, size=3, position="inside"),
        lambda img: gradient_overlay(img, RED, RED),
    ],
    ids=["inner_glow", "inner_shadow", "stroke_inside", "gradient_overlay"],
)
def test_inner_effects(effect) -> None:
    out = effect(_square())
    assert _redder_than_blue(out[15:45, 15:45])


def test_bevel_highlight_and_shadow_colours() -> None:
    style = BevelStyle(
        highlight_color=RED, shadow_color=RED, highlight_opacity=1, shadow_opacity=1
    )
    out = bevel_emboss(_square(), style)
    assert _redder_than_blue(out[15:45, 15:45])
