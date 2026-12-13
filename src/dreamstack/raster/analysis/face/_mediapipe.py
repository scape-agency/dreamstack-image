# -*- coding: utf-8 -*-

"""
Dreamstack Raster - MediaPipe Tasks backend for the face module
===============================================================

Face detection and landmarks run on MediaPipe's Tasks API
(``FaceDetector`` / ``FaceLandmarker``), which replaced the ``mp.solutions``
API removed in mediapipe 0.10.30. The model files these tasks need are
fetched by :mod:`dreamstack.raster.analysis.face._models`.

Images follow the package convention: RGB(A) or grayscale ``uint8``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

import numpy as np

from dreamstack.raster._optional import require
from dreamstack.raster.analysis.face._models import (
    FACE_DETECTOR,
    FACE_LANDMARKER,
    ensure_model,
)

if TYPE_CHECKING:
    from types import ModuleType

    from numpy.typing import NDArray


def load_mediapipe(feature: str) -> tuple[ModuleType, ModuleType]:
    """Import MediaPipe and its Tasks vision API, or raise ``ImportError``."""
    mp = require("mediapipe", extra="face", feature=feature)
    try:
        vision = importlib.import_module("mediapipe.tasks.python.vision")
    except ImportError as exc:
        version = getattr(mp, "__version__", "unknown")
        raise ImportError(
            f"{feature} needs MediaPipe's Tasks API (FaceDetector / "
            f"FaceLandmarker), which mediapipe {version} does not provide. "
            "Install a supported version with: "
            "pip install 'dreamstack-raster[face]'"
        ) from exc
    return mp, vision


def to_rgb(image: NDArray[Any]) -> NDArray[np.uint8]:
    """Return a contiguous ``(H, W, 3)`` uint8 RGB copy of an RGB(A)/gray image."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise TypeError(f"face analysis expects uint8 images, got {arr.dtype}")
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 2:
        arr = np.repeat(arr[:, :, :1], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        arr = arr[:, :, :3]
    else:
        raise ValueError(f"unsupported image shape {arr.shape}")
    return np.ascontiguousarray(arr)


def _mp_image(mp: ModuleType, image: NDArray[Any]) -> Any:
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=to_rgb(image))


def run_face_detector(
    image: NDArray[Any], min_confidence: float, feature: str
) -> list[tuple[int, int, int, int, float]]:
    """Detect faces; return ``(x, y, width, height, score)`` in pixels."""
    mp, vision = load_mediapipe(feature)
    from mediapipe.tasks.python.core.base_options import (  # noqa: PLC0415
        BaseOptions,
    )

    options = vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model(FACE_DETECTOR))),
        min_detection_confidence=float(min_confidence),
    )
    with vision.FaceDetector.create_from_options(options) as detector:
        result = detector.detect(_mp_image(mp, image))

    boxes = []
    for detection in result.detections:
        box = detection.bounding_box
        score = detection.categories[0].score if detection.categories else 1.0
        boxes.append(
            (
                int(box.origin_x),
                int(box.origin_y),
                int(box.width),
                int(box.height),
                float(score if score is not None else 1.0),
            )
        )
    return boxes


def run_face_landmarker(
    image: NDArray[Any], min_confidence: float, feature: str
) -> list[tuple[float, float]] | None:
    """Return the first face's normalised ``(x, y)`` landmarks, or ``None``."""
    mp, vision = load_mediapipe(feature)
    from mediapipe.tasks.python.core.base_options import (  # noqa: PLC0415
        BaseOptions,
    )

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(ensure_model(FACE_LANDMARKER))
        ),
        num_faces=1,
        min_face_detection_confidence=float(min_confidence),
        min_face_presence_confidence=float(min_confidence),
    )
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(_mp_image(mp, image))

    if not result.face_landmarks:
        return None
    return [(float(lm.x), float(lm.y)) for lm in result.face_landmarks[0]]
