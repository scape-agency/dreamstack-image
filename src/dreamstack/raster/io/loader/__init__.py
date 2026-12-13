# -*- coding: utf-8 -*-


# =============================================================================
# Docstring
# =============================================================================

"""
Dreamstack Raster - Loader Module
=================================

Image loading functions.

"""

from dreamstack.raster.io.loader._cairo import CairoNotFoundError
from dreamstack.raster.io.loader.load_hdr import load_hdr
from dreamstack.raster.io.loader.load_heif import load_heif
from dreamstack.raster.io.loader.load_image import load_image
from dreamstack.raster.io.loader.load_image_info import load_image_info
from dreamstack.raster.io.loader.load_images import load_images
from dreamstack.raster.io.loader.load_svg import load_svg
from dreamstack.raster.io.loader.load_with_pil import load_with_pil

__all__: list[str] = [
    "CairoNotFoundError",
    "load_image",
    "load_with_pil",
    "load_hdr",
    "load_svg",
    "load_heif",
    "load_images",
    "load_image_info",
]
