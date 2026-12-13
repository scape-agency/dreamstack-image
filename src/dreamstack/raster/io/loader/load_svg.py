# -*- coding: utf-8 -*-


# =============================================================================
# Docstring
# =============================================================================

"""
Dreamstack Raster - Load SVG
============================

Load and rasterize SVG.

"""


# =============================================================================
# Imports
# =============================================================================

# Import | Future
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

# =============================================================================
# Type Checking Imports
# =============================================================================

if TYPE_CHECKING:
    # pylint: disable=import-outside-toplevel
    from dreamstack.raster.core.image import Image


def load_svg(
    path: Path,
    width: int | None = None,
    height: int | None = None,
    dpi: float = 96,
    **_options,  # noqa: ARG001
) -> Image:
    """Load and rasterize SVG.

    Needs the Cairo C library (``brew install cairo`` / ``apt install
    libcairo2``); without it this raises
    :class:`~dreamstack.raster.io.loader._cairo.CairoNotFoundError`.
    """
    # pylint: disable=import-outside-toplevel
    from io import BytesIO

    from PIL import Image as PILImage

    from dreamstack.raster.io.loader._cairo import import_cairosvg

    cairosvg = import_cairosvg()

    from dreamstack.raster.core.image import Image, ImageMetadata
    from dreamstack.raster.core.pixel import BitDepth, PixelData, PixelFormat

    # Rasterize SVG
    png_data = cairosvg.svg2png(
        url=str(path), output_width=width, output_height=height, dpi=int(dpi)
    )

    # Load PNG data
    # Cairo writes RGB PNGs for opaque drawings; always hand back RGBA.
    pil_image = PILImage.open(BytesIO(png_data)).convert("RGBA")  # type: ignore[arg-type]
    array = np.array(pil_image)

    pixel_data = PixelData(
        data=array, pixel_format=PixelFormat.RGBA, bit_depth=BitDepth.UINT8
    )

    metadata = ImageMetadata(dpi=(dpi, dpi))

    return Image(pixel_data, metadata, name=path.stem)
