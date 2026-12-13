# -*- coding: utf-8 -*-

"""
Dreamstack Raster - MediaPipe face model files
==============================================

MediaPipe's Tasks API does not ship its models inside the wheel: every task
is created from a model file. The face module uses two of Google's published
models, pinned by version and SHA-256:

* ``blaze_face_short_range.tflite`` (FaceDetector, ~230 KB)
* ``face_landmarker.task`` (FaceLandmarker, 478 landmarks incl. irises, ~3.7 MB)

Both come from ``https://storage.googleapis.com/mediapipe-models/`` (see
https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector and
.../face_landmarker). On first use a missing model is downloaded into the
model directory and verified; later calls use the cached file.

The model directory is ``$DREAMSTACK_RASTER_MODEL_DIR`` if set, otherwise
``$XDG_CACHE_HOME/dreamstack/raster/models`` (``~/.cache/...`` by default).
For offline machines, copy the files there yourself.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MODEL_DIR_ENV = "DREAMSTACK_RASTER_MODEL_DIR"
_BASE_URL = "https://storage.googleapis.com/mediapipe-models"


@dataclass(frozen=True)
class FaceModel:
    """A pinned MediaPipe model file."""

    filename: str
    url: str
    sha256: str


FACE_DETECTOR = FaceModel(
    filename="blaze_face_short_range.tflite",
    url=f"{_BASE_URL}/face_detector/blaze_face_short_range/float16/1/"
    "blaze_face_short_range.tflite",
    sha256="b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
)

FACE_LANDMARKER = FaceModel(
    filename="face_landmarker.task",
    url=f"{_BASE_URL}/face_landmarker/face_landmarker/float16/1/"
    "face_landmarker.task",
    sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
)


class ModelDownloadError(RuntimeError):
    """A face model is not cached and could not be downloaded."""


def model_dir() -> Path:
    """Return the directory face models are cached in."""
    override = os.environ.get(MODEL_DIR_ENV)
    if override:
        return Path(override).expanduser()
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache) / "dreamstack" / "raster" / "models"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
        dest.write_bytes(response.read())


def ensure_model(model: FaceModel) -> Path:
    """Return the path of ``model``, downloading and verifying it if needed.

    Raises:
        ModelDownloadError: The file is missing and could not be fetched, or
            the downloaded bytes do not match the pinned SHA-256.
    """
    directory = model_dir()
    path = directory / model.filename
    if path.is_file():
        return path

    hint = (
        f"Download {model.url} and save it as {path} "
        f"(or point {MODEL_DIR_ENV} at a directory that holds it)."
    )
    tmp = path.with_name(path.name + ".part")
    try:
        directory.mkdir(parents=True, exist_ok=True)
        _download(model.url, tmp)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"MediaPipe model {model.filename} is not cached and downloading "
            f"it failed ({exc}). {hint}"
        ) from exc

    actual = _sha256(tmp)
    if actual != model.sha256:
        tmp.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"Downloaded {model.filename} has SHA-256 {actual}, expected "
            f"{model.sha256}. {hint}"
        )
    os.replace(tmp, path)
    return path
