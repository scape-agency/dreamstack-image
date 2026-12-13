# -*- coding: utf-8 -*-

"""
Dreamstack Raster - Drawing colour helper
=========================================

OpenCV draws whatever tuple it is given straight into the array's channels.
dreamstack.raster arrays are RGB(A) (see doc/conventions.md), so drawing
colours pass through in RGB(A) order, sized to the image's channel count.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def cv_color(color: Sequence[int], image: np.ndarray) -> tuple[int, ...]:
    """
    Return ``color`` laid out for drawing into ``image`` with OpenCV.

    Args:
        color: ``(r, g, b)`` or ``(r, g, b, a)``; a single value means gray.
        image: The target array, ``(H, W)`` or ``(H, W, C)`` with C in 1-4.

    Returns:
        RGBA (alpha 255 when ``color`` has none) for 4-channel images, RGB
        for 3-channel images, and Rec. 601 luma (plus alpha for 2-channel
        images) for grayscale.
    """
    values = [int(v) for v in color]
    if len(values) == 1:
        values = values * 3
    r, g, b = values[:3]
    alpha = values[3] if len(values) > 3 else 255

    channels = 1 if image.ndim == 2 else image.shape[2]
    if channels == 4:
        return (r, g, b, alpha)
    if channels == 3:
        return (r, g, b)
    luma = int(round(0.299 * r + 0.587 * g + 0.114 * b))
    return (luma, alpha) if channels == 2 else (luma,)
