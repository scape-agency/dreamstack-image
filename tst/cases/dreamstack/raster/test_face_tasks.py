# -*- coding: utf-8 -*-

"""
The face module runs on MediaPipe's Tasks API with pinned, cached models.

``mp.solutions`` was removed in mediapipe 0.10.30, and the versions that still
had it require NumPy 1.x; the Tasks port lets the package use NumPy 2.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

from dreamstack.raster.analysis.face import _models
from dreamstack.raster.analysis.face._mediapipe import to_rgb
from dreamstack.raster.analysis.face._models import (
    FACE_DETECTOR,
    FACE_LANDMARKER,
    MODEL_DIR_ENV,
    FaceModel,
    ModelDownloadError,
    ensure_model,
    model_dir,
)

BLANK = np.zeros((96, 96, 3), dtype=np.uint8)


class TestToRgb:
    def test_pure_red_stays_red(self) -> None:
        red = np.zeros((4, 4, 3), dtype=np.uint8)
        red[..., 0] = 255
        out = to_rgb(red)
        assert out[0, 0].tolist() == [255, 0, 0]

    def test_rgba_drops_alpha_without_swapping(self) -> None:
        rgba = np.zeros((4, 4, 4), dtype=np.uint8)
        rgba[...] = (255, 0, 0, 7)
        out = to_rgb(rgba)
        assert out.shape == (4, 4, 3)
        assert out[0, 0].tolist() == [255, 0, 0]
        assert out.flags.c_contiguous

    def test_gray_and_gray_alpha_expand(self) -> None:
        assert to_rgb(np.full((2, 2), 9, np.uint8))[0, 0].tolist() == [9, 9, 9]
        ga = np.zeros((2, 2, 2), np.uint8)
        ga[..., 0] = 9
        assert to_rgb(ga)[0, 0].tolist() == [9, 9, 9]

    def test_rejects_float_images(self) -> None:
        with pytest.raises(TypeError):
            to_rgb(np.zeros((2, 2, 3), np.float32))


class TestModelCache:
    def _fake(self, payload: bytes) -> FaceModel:
        return FaceModel(
            filename="fake.tflite",
            url="https://example.invalid/fake.tflite",
            sha256=hashlib.sha256(payload).hexdigest(),
        )

    def test_model_dir_env_and_xdg(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setenv(MODEL_DIR_ENV, str(tmp_path / "m"))
        assert model_dir() == tmp_path / "m"
        monkeypatch.delenv(MODEL_DIR_ENV)
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        assert model_dir() == tmp_path / "dreamstack" / "raster" / "models"

    def test_download_once_then_cached(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setenv(MODEL_DIR_ENV, str(tmp_path))
        calls = []

        def fake_download(url: str, dest: Path) -> None:
            calls.append(url)
            dest.write_bytes(b"model")

        monkeypatch.setattr(_models, "_download", fake_download)
        model = self._fake(b"model")
        assert ensure_model(model) == tmp_path / "fake.tflite"
        assert ensure_model(model).read_bytes() == b"model"
        assert calls == [model.url]

    def test_checksum_mismatch_is_rejected(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setenv(MODEL_DIR_ENV, str(tmp_path))
        monkeypatch.setattr(
            _models, "_download", lambda url, dest: dest.write_bytes(b"tampered")
        )
        with pytest.raises(ModelDownloadError, match="SHA-256"):
            ensure_model(self._fake(b"model"))
        assert list(tmp_path.iterdir()) == []

    def test_offline_error_says_where_to_put_the_file(
        self, monkeypatch, tmp_path
    ) -> None:
        monkeypatch.setenv(MODEL_DIR_ENV, str(tmp_path))

        def offline(url: str, dest: Path) -> None:
            raise OSError("network is unreachable")

        monkeypatch.setattr(_models, "_download", offline)
        with pytest.raises(ModelDownloadError) as info:
            ensure_model(FACE_DETECTOR)
        message = str(info.value)
        assert FACE_DETECTOR.url in message
        assert str(tmp_path / FACE_DETECTOR.filename) in message
        assert MODEL_DIR_ENV in message

    def test_models_are_pinned_to_a_version(self) -> None:
        for model in (FACE_DETECTOR, FACE_LANDMARKER):
            assert "/latest/" not in model.url
            assert len(model.sha256) == 64


def _models_or_skip() -> None:
    pytest.importorskip("mediapipe.tasks.python.vision")
    try:
        ensure_model(FACE_DETECTOR)
        ensure_model(FACE_LANDMARKER)
    except ModelDownloadError as exc:
        pytest.skip(f"face models unavailable offline: {exc}")


class TestWithMediaPipe:
    def test_blank_image_has_no_faces(self) -> None:
        _models_or_skip()
        from dreamstack.raster.analysis.face import detect_faces, detect_landmarks

        assert detect_faces(BLANK) == []
        assert detect_landmarks(BLANK) is None
        assert detect_faces(np.zeros((96, 96, 4), np.uint8)) == []

    def test_runs_on_numpy_2(self) -> None:
        _models_or_skip()
        if int(np.__version__.split(".")[0]) < 2:
            pytest.skip("NumPy 1.x installed")
        from dreamstack.raster.analysis.face import detect_faces

        assert detect_faces(BLANK) == []
        assert "mediapipe" in sys.modules
