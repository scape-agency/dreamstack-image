# -*- coding: utf-8 -*-


# =============================================================================
# Docstring
# =============================================================================

"""
Dreamstack Raster - Line
====

Draw lines on images.

"""


# =============================================================================
# Imports
# =============================================================================

# Import | Future
from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from dreamstack.raster.drawing._cv_color import cv_color

# =============================================================================
# Type Checking Imports
# =============================================================================

if TYPE_CHECKING:
    # pylint: disable=import-outside-toplevel
    from numpy.typing import NDArray


def line(
    image: NDArray[np.uint8],
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int] | tuple[int, int, int, int] = (0, 0, 0, 255),
    *,
    thickness: int = 1,
    anti_alias: bool = True,
) -> NDArray[np.uint8]:
    """Draw a line on an image.

    Args:
        image: Image to draw on.
        start: Starting point (x, y).
        end: Ending point (x, y).
        color: Line color (RGB or RGBA).
        thickness: Line thickness in pixels.
        anti_alias: If True, use anti-aliased drawing.

    Returns:
        Image with line drawn.

    Example:
        >>> result = line(image, (10, 10), (100, 100), (255, 0, 0))
    """
    result = image.copy()

    # Arrays are RGB(A) (doc/conventions.md); keep that channel order.
    draw_color = cv_color(color, result)

    line_type = cv2.LINE_AA if anti_alias else cv2.LINE_8

    cv2.line(result, start, end, draw_color, thickness, line_type)

    return result
