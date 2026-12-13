# -*- coding: utf-8 -*-

"""
Optional backends import lazily and fail with an error naming their extra.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from dreamstack.raster import Image

IMG = np.full((64, 64, 3), 128, dtype=np.uint8)


def _block(monkeypatch: pytest.MonkeyPatch, *modules: str) -> None:
    """Make ``import <module>`` raise ImportError, even if already imported."""
    for name in modules:
        monkeypatch.setitem(sys.modules, name, None)


def _raises_for_extra(extra: str):
    return pytest.raises(ImportError, match=rf"dreamstack-raster\[{extra}\]")


class TestFace:
    def test_detect_faces_names_face_extra(self, monkeypatch) -> None:
        from dreamstack.raster.analysis.face import detect_faces

        _block(monkeypatch, "mediapipe")
        with _raises_for_extra("face"):
            detect_faces(IMG)

    def test_detect_landmarks_names_face_extra(self, monkeypatch) -> None:
        from dreamstack.raster.analysis.face import detect_landmarks

        _block(monkeypatch, "mediapipe")
        with _raises_for_extra("face"):
            detect_landmarks(IMG)

    def test_align_eyes_auto_detection_is_not_silently_skipped(
        self, monkeypatch
    ) -> None:
        from dreamstack.raster.analysis.face import align_eyes

        _block(monkeypatch, "mediapipe")
        with _raises_for_extra("face"):
            align_eyes(IMG)

    def test_align_eyes_with_landmarks_needs_no_mediapipe(self, monkeypatch) -> None:
        from dreamstack.raster.analysis.face import align_eyes

        _block(monkeypatch, "mediapipe")
        result = align_eyes(IMG, landmarks=[(20, 30), (44, 34)])
        assert result.eye_positions is not None
        assert result.rotation_angle == pytest.approx(np.degrees(np.arctan2(4, 24)))

    def test_normalize_face_scale_names_face_extra(self, monkeypatch) -> None:
        from dreamstack.raster.analysis.face import normalize_face_scale

        _block(monkeypatch, "mediapipe")
        with _raises_for_extra("face"):
            normalize_face_scale(IMG)
        out = normalize_face_scale(IMG, (32, 32), face_bbox=(10, 10, 40, 40))
        assert out.image.shape[:2] == (32, 32)

    def test_mediapipe_without_solutions_api(self, monkeypatch) -> None:
        from dreamstack.raster.analysis.face import detect_faces

        monkeypatch.setitem(
            sys.modules, "mediapipe", types.SimpleNamespace(__version__="0.10.35")
        )
        with pytest.raises(ImportError, match=r"0\.10\.35.*dreamstack-raster\[face\]"):
            detect_faces(IMG)

    def test_blank_image_has_no_faces_with_mediapipe(self) -> None:
        mp = pytest.importorskip("mediapipe")
        if not hasattr(mp, "solutions"):
            pytest.skip("installed mediapipe lacks the solutions API")
        from dreamstack.raster.analysis.face import detect_faces, detect_landmarks

        assert detect_faces(IMG) == []
        assert detect_landmarks(IMG) is None


class TestPalette:
    def _image(self) -> Image:
        data = np.zeros((32, 32, 3), dtype=np.uint8)
        data[:16] = (255, 0, 0)
        data[16:] = (0, 0, 255)
        return Image.from_numpy(data)

    def test_kmeans_names_palette_extra(self, monkeypatch) -> None:
        from dreamstack.raster.color import extract_palette

        _block(monkeypatch, "sklearn", "sklearn.cluster")
        with _raises_for_extra("palette"):
            extract_palette(self._image(), num_colors=2)

    def test_median_cut_needs_no_sklearn(self, monkeypatch) -> None:
        from dreamstack.raster.color import extract_palette

        _block(monkeypatch, "sklearn", "sklearn.cluster")
        palette = extract_palette(self._image(), num_colors=2, method="median_cut")
        assert len(palette) == 2

    def test_kmeans_with_sklearn(self) -> None:
        pytest.importorskip("sklearn")
        from dreamstack.raster.color import extract_palette

        palette = extract_palette(self._image(), num_colors=2)
        assert len(palette) == 2


def test_upscaler_names_upscale_extra(monkeypatch, tmp_path: Path) -> None:
    from dreamstack.raster.transform.upscale.upscaler import ImageUpscaler

    _block(monkeypatch, "torch")
    upscaler = ImageUpscaler()
    with _raises_for_extra("upscale"):
        upscaler.load_model(tmp_path / "model.pth")


def test_depth_estimator_names_depth_extra(monkeypatch) -> None:
    from dreamstack.raster.analysis.depth.estimator import DepthEstimator

    _block(monkeypatch, "transformers")
    with _raises_for_extra("depth"):
        DepthEstimator()._load_model()


def test_colorize_depth_names_depth_extra(monkeypatch) -> None:
    from dreamstack.raster.analysis.depth import colorize_depth

    _block(monkeypatch, "matplotlib")
    with _raises_for_extra("depth"):
        colorize_depth(np.zeros((4, 4), dtype=np.float32))


def test_remove_background_names_background_extra(monkeypatch) -> None:
    from dreamstack.raster.effects.background import remove_background

    _block(monkeypatch, "rembg")
    with _raises_for_extra("background"):
        remove_background(IMG)


@pytest.mark.parametrize("func", ["get_exr_info", "get_exr_channels"])
def test_exr_helpers_name_exr_extra(monkeypatch, tmp_path: Path, func: str) -> None:
    import dreamstack.raster.io.exr as exr

    _block(monkeypatch, "OpenEXR")
    with _raises_for_extra("exr"):
        getattr(exr, func)(tmp_path / "x.exr")
