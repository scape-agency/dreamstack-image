# -*- coding: utf-8 -*-

"""
OpenCV file I/O in the package's RGB(A) channel order.

``cv2.imread`` returns BGR(A) and ``cv2.imwrite`` expects BGR(A). Per
``doc/conventions.md`` BGR may only appear at the I/O boundary, so every
module that reads or writes files through OpenCV goes through these two
functions instead of calling ``cv2`` directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _swap_red_blue(image: NDArray[Any]) -> NDArray[Any]:
    """Swap channels 0 and 2 of a 3/4-channel image (RGB(A) <-> BGR(A))."""
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        return image
    out = image.copy()
    out[:, :, 0], out[:, :, 2] = image[:, :, 2], image[:, :, 0]
    return out


def read_image(path: str | Path, flags: int | None = None) -> NDArray[Any] | None:
    """Read an image file as RGB(A) or grayscale, or ``None`` if unreadable.

    ``flags`` are ``cv2.IMREAD_*`` flags (default ``IMREAD_UNCHANGED``).
    """
    import cv2  # pylint: disable=import-outside-toplevel

    if flags is None:
        flags = cv2.IMREAD_UNCHANGED
    image = cv2.imread(str(path), flags)
    if image is None:
        return None
    return _swap_red_blue(np.asarray(image))


def write_image(path: str | Path, image: NDArray[Any]) -> bool:
    """Write an RGB(A) or grayscale image with OpenCV; return success."""
    import cv2  # pylint: disable=import-outside-toplevel

    return bool(cv2.imwrite(str(path), _swap_red_blue(np.asarray(image))))
