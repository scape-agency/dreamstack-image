#!/usr/bin/env python3
"""
Poster Example
==============

Build a small poster with dreamstack.raster, using only the required
dependencies and no input files.

1. Draw: a radial gradient background, a checker overlay blended in multiply
   mode, a star and an ellipse with a drop shadow, and a line of text.
2. Run the Image pipeline: unsharp mask, brightness, vignette.
3. Measure: histogram statistics and mean OKLab lightness.
4. Save the result as PNG and load it back.

Usage:
    python poster.py [output.png]
"""

from __future__ import annotations

import argparse

import numpy as np

from dreamstack.raster import Image, adjust_brightness, load_image, save_image
from dreamstack.raster.analysis import histogram_stats
from dreamstack.raster.color import rgb_to_oklab
from dreamstack.raster.compositing import BlendMode, alpha_composite, blend
from dreamstack.raster.drawing import (
    checker,
    draw_text,
    ellipse,
    radial_gradient,
    star,
)
from dreamstack.raster.effects import drop_shadow
from dreamstack.raster.filters import unsharp_mask, vignette

W, H = 320, 200


def build() -> Image:
    """Draw, composite and filter the poster."""
    # Background: radial gradient, multiplied with a soft checker.
    background = radial_gradient(
        W,
        H,
        (W // 2, H // 2),
        radius=W * 0.7,
        center_color=(255, 196, 120, 255),
        edge_color=(60, 20, 110, 255),
    )
    tiles = checker(W, H, (255, 255, 255), (215, 215, 230), cell_size=20)
    tiles = np.dstack([tiles, np.full((H, W), 255, np.uint8)])
    canvas = blend(background, tiles, BlendMode.MULTIPLY, opacity=0.6)

    # Shapes on a transparent layer, given a drop shadow, then composited.
    shapes = np.zeros((H, W, 4), dtype=np.uint8)
    shapes = star(shapes, (110, 95), 55, 24, color=(255, 230, 90, 255), filled=True)
    shapes = ellipse(shapes, (225, 100), (45, 30), (90, 200, 255, 255), filled=True)
    shapes = drop_shadow(shapes, offset=(6, 6), blur=6.0, opacity=0.6)
    # drop_shadow pads the layer so the blur fits; crop it back to the canvas.
    pad_y, pad_x = (shapes.shape[0] - H) // 2, (shapes.shape[1] - W) // 2
    shapes = shapes[pad_y : pad_y + H, pad_x : pad_x + W]
    canvas = alpha_composite(shapes, canvas)  # foreground over background

    canvas = draw_text(
        canvas,
        "dreamstack.raster",
        (20, 180),
        color=(255, 255, 255, 255),
        font_scale=0.7,
    )

    # The Image-based pipeline.
    img = Image.from_numpy(canvas)
    img = unsharp_mask(img, amount=80, radius=1.5)
    img = adjust_brightness(img, amount=8)
    img = vignette(img, amount=35)
    return img


def main(output: str) -> None:
    """Build, measure, save and reload the poster."""
    img = build()
    rgba = img.to_numpy()
    print(f"poster: {img.width}x{img.height}, {img.channels} channels, {rgba.dtype}")

    stats = histogram_stats(rgba[..., :3])
    print("histogram:", {k: round(float(v), 1) for k, v in stats.items()})

    lab = rgb_to_oklab(rgba[..., :3] / 255.0)
    print(f"mean OKLab lightness: {lab[..., 0].mean():.3f}")

    save_image(img, output)
    back = load_image(output)
    assert (back.width, back.height) == (img.width, img.height)
    print(f"saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("output", nargs="?", default="poster.png")
    main(parser.parse_args().output)
