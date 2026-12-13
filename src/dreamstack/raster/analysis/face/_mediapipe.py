# -*- coding: utf-8 -*-

"""
Dreamstack Raster - MediaPipe loader for the face module
========================================================

Face detection and alignment use MediaPipe's ``mp.solutions`` API, which
MediaPipe removed in 0.10.30. The ``face`` extra pins a version that still has
it; this loader turns a missing or too-new MediaPipe into one clear error.
"""

from __future__ import annotations

from types import ModuleType

from dreamstack.raster._optional import require


def load_mediapipe(feature: str) -> ModuleType:
    """Import MediaPipe with its ``solutions`` API, or raise ``ImportError``."""
    mp = require("mediapipe", extra="face", feature=feature)
    if not hasattr(mp, "solutions"):
        version = getattr(mp, "__version__", "unknown")
        raise ImportError(
            f"{feature} needs MediaPipe's mp.solutions API, which mediapipe "
            f"{version} no longer has (it was removed in 0.10.30). Install the "
            "supported version with: pip install 'dreamstack-raster[face]'"
        )
    return mp
