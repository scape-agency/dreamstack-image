# -*- coding: utf-8 -*-


# =============================================================================
# Docstring
# =============================================================================

"""
Dreamstack Raster - Polygon
=======

Draw polygons on images.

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


def polygon(
    image: NDArray[np.uint8],
    points: list[tuple[int, int]],
    color: tuple[int, int, int] | tuple[int, int, int, int] = (0, 0, 0, 255),
    *,
    thickness: int = 1,
    filled: bool = False,
    anti_alias: bool = True,
) -> NDArray[np.uint8]:
    """Draw a polygon on an image.

    Args:
        image: Image to draw on.
        points: List of (x, y) vertices.
        color: Polygon color (RGB or RGBA).
        thickness: Border thickness (ignored if filled).
        filled: If True, fill the polygon.
        anti_alias: If True, use anti-aliased drawing.

    Returns:
        Image with polygon drawn.

    Example:
        >>> # Draw triangle
        >>> pts = [(100, 10), (50, 100), (150, 100)]
        >>> result = polygon(image, pts, (255, 0, 0), filled=True)
    """
    if len(points) < 3:
        return image.copy()

    result = image.copy()

    # Arrays are RGB(A) (doc/conventions.md); keep that channel order.
    draw_color = cv_color(color, result)

    # Convert points to numpy array
    pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))

    line_type = cv2.LINE_AA if anti_alias else cv2.LINE_8

    if filled:
        cv2.fillPoly(result, [pts], draw_color, line_type)
    else:
        cv2.polylines(result, [pts], True, draw_color, thickness, line_type)

    return result
