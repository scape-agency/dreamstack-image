# -*- coding: utf-8 -*-

"""
Arrays are RGB(A) everywhere (doc/conventions.md: "No BGR in public API").

Each test feeds pure red, an asymmetric colour, and checks it comes back as
red (or is treated as red). Under a red/blue swap these all fail.
"""

from __future__ import annotations

import base64
import io
import sys
import types

import numpy as np
import pytest
from PIL import Image as PILImage

RED = (255, 0, 0)
BLUE = (0, 0, 255)


def _solid(color: tuple[int, ...], size: int = 16) -> np.ndarray:
    return np.full((size, size, len(color)), color, dtype=np.uint8)


def _half_red_half_blue() -> np.ndarray:
    img = _solid(BLUE, 32)
    img[:, :16] = RED
    return img


# ----------------------------------------------------------------- I/O edges


class TestOpenCVFiles:
    def test_write_image_stores_rgb(self, tmp_path) -> None:
        from dreamstack.raster._cv_files import write_image

        path = tmp_path / "red.png"
        assert write_image(path, _solid((255, 0, 0, 128)))
        px = PILImage.open(path).convert("RGBA").getpixel((0, 0))
        assert px == (255, 0, 0, 128)

    def test_read_image_returns_rgb(self, tmp_path) -> None:
        from dreamstack.raster._cv_files import read_image

        path = tmp_path / "red.png"
        PILImage.new("RGB", (4, 4), RED).save(path)
        assert read_image(path)[0, 0].tolist() == list(RED)
        assert read_image(tmp_path / "missing.png") is None

    def test_read_and_write_grayscale_untouched(self, tmp_path) -> None:
        from dreamstack.raster._cv_files import read_image, write_image

        path = tmp_path / "gray.png"
        write_image(path, np.full((4, 4), 77, np.uint8))
        assert read_image(path)[0, 0] == 77

    def test_batch_process_keeps_red(self, tmp_path) -> None:
        from dreamstack.raster.io import batch_process

        src, dst = tmp_path / "in", tmp_path / "out"
        src.mkdir()
        PILImage.new("RGB", (4, 4), RED).save(src / "a.png")
        seen = []

        def processor(image: np.ndarray) -> np.ndarray:
            seen.append(image[0, 0].tolist())
            return image

        batch_process(src, dst, processor)
        assert seen == [list(RED)]
        out = next(dst.rglob("*.png"))
        assert PILImage.open(out).convert("RGB").getpixel((0, 0)) == RED


class TestEncoders:
    def test_compress_image(self) -> None:
        from dreamstack.raster.io import compress_image

        data = compress_image(_solid(RED), output_format="png")
        assert PILImage.open(io.BytesIO(data)).convert("RGB").getpixel((0, 0)) == RED

    def test_compress_to_size(self) -> None:
        from dreamstack.raster.io import compress_to_size

        result = compress_to_size(_solid(RED), output_format="png")
        img = PILImage.open(io.BytesIO(result.data)).convert("RGB")
        assert img.getpixel((0, 0)) == RED

    def test_image_to_base64(self) -> None:
        from dreamstack.raster.io import image_to_base64

        raw = base64.b64decode(image_to_base64(_solid((255, 0, 0, 255))))
        px = PILImage.open(io.BytesIO(raw)).convert("RGBA").getpixel((0, 0))
        assert px == (255, 0, 0, 255)


# ---------------------------------------------------------------- compositing


class TestCompositing:
    def test_channel_mask_red_and_blue(self) -> None:
        from dreamstack.raster.compositing.mask.channel_mask import channel_mask

        img = _solid(RED)
        assert channel_mask(img, "red")[0, 0] == 255
        assert channel_mask(img, "blue")[0, 0] == 0

    def test_channel_mask_luminosity_uses_rec601_on_rgb(self) -> None:
        from dreamstack.raster.compositing.mask.channel_mask import channel_mask

        assert channel_mask(_solid(RED), "luminosity")[0, 0] == 76  # 0.299 * 255

    def test_luminosity_mask_red_brighter_than_blue(self) -> None:
        from dreamstack.raster.compositing.mask.luminosity_mask import (
            luminosity_mask,
        )

        # Normalised to the brightest pixel: red 0.299, blue 0.114 -> 97.
        mask = luminosity_mask(_half_red_half_blue())
        assert int(mask[0, 4]) == 255
        assert int(mask[0, 28]) == pytest.approx(97, abs=1)


# ------------------------------------------------------- filters / analysis


class TestFiltersAndAnalysis:
    @pytest.mark.parametrize("space", ["rgb", "lab"])
    def test_match_to_palette_keeps_red(self, space: str) -> None:
        from dreamstack.raster.filters.stylize.pixelate import match_to_palette

        # Orange is the nearest entry to red if the palette is read as BGR.
        out = match_to_palette(_solid(RED), [RED, (0, 128, 255)], color_space=space)
        assert out[0, 0].tolist() == list(RED)

    def test_histogram_luminosity_of_red(self) -> None:
        from dreamstack.raster.analysis.histogram.histogram_luminosity import (
            histogram_luminosity,
        )

        hist = np.asarray(histogram_luminosity(_solid(RED)))
        assert int(np.argmax(hist)) == 76

    def test_pixel_info_reports_rgb_and_red_hue(self) -> None:
        from dreamstack.raster.analysis.measure.pixel_info import pixel_info

        info = pixel_info(_solid(RED), 0, 0)
        assert info.rgb == RED
        assert info.hsv[0] == 0

    def test_color_analyzer_hex_round_trip(self) -> None:
        from dreamstack.raster.analysis.analysis.analyzer import ColorAnalyzer

        assert ColorAnalyzer.to_hex(np.array(RED)) == "#FF0000"
        assert ColorAnalyzer.from_hex("#FF0000").tolist() == list(RED)

    def test_to_grayscale_luminance_and_cv2_agree_on_red(self) -> None:
        from dreamstack.raster.ml import to_grayscale

        assert to_grayscale(_solid(RED), "luminance")[0, 0] == 76
        assert to_grayscale(_solid(RED), "cv2")[0, 0] == 76

    def test_preprocess_rgb_and_bgr_modes(self) -> None:
        from dreamstack.raster.ml import preprocess

        rgb = preprocess(_solid(RED), color_mode="rgb")
        bgr = preprocess(_solid(RED), color_mode="bgr")
        assert rgb[0, 0].tolist() == [1.0, 0.0, 0.0]
        assert bgr[0, 0].tolist() == [0.0, 0.0, 1.0]


class TestSelection:
    @pytest.mark.parametrize("space", ["hsv", "lab", "rgb"])
    def test_color_range_selects_red_not_blue(self, space: str) -> None:
        from dreamstack.raster.selection.color.color_range import color_range

        sel = color_range(_half_red_half_blue(), RED, color_space=space)
        assert sel.mask[16, 4] > 200
        assert sel.mask[16, 28] < 50


class TestDrawingStroke:
    def test_stroke_paints_red(self) -> None:
        from dreamstack.raster.drawing.brush.brush import Brush
        from dreamstack.raster.drawing.brush.stroke import stroke

        img = np.zeros((32, 32, 4), np.uint8)
        out = stroke(img, [(4, 16), (28, 16)], Brush(size=8), color=(255, 0, 0, 255))
        r, g, b, _ = out[16, 16].tolist()
        assert r > 200 and g == 0 and b == 0


# --------------------------------------------- background / detection backends


def _fake_rembg(seen: list) -> types.SimpleNamespace:
    def remove(pil_image, **_kwargs):
        seen.append(pil_image.getpixel((0, 0)))
        return pil_image.convert("RGBA")

    return types.SimpleNamespace(remove=remove, new_session=lambda name: name)


class TestBackground:
    def test_remove_background_sends_rgb(self, monkeypatch) -> None:
        from dreamstack.raster.effects.background import remove_background

        seen: list = []
        monkeypatch.setitem(sys.modules, "rembg", _fake_rembg(seen))
        out = remove_background(_solid(RED))
        assert seen == [RED]
        assert out[0, 0].tolist() == [255, 0, 0, 255]

    def test_remove_background_accepts_rgba(self, monkeypatch) -> None:
        from dreamstack.raster.effects.background import remove_background

        seen: list = []
        monkeypatch.setitem(sys.modules, "rembg", _fake_rembg(seen))
        remove_background(_solid((255, 0, 0, 255)))
        assert seen == [RED]

    def test_replace_background_with_blur_keeps_red(self) -> None:
        from dreamstack.raster.effects.background import (
            replace_background_with_blur,
        )

        mask = np.full((16, 16), 255, np.uint8)
        out = replace_background_with_blur(_solid(RED), mask)
        assert out[8, 8].tolist() == list(RED)


class TestDetectionBackends:
    def test_ultralytics_is_given_bgr(self) -> None:
        from dreamstack.raster.detection.backends.ultralytics import (
            UltralyticsDetector,
        )

        seen = []

        class FakeYOLO:
            def predict(self, image, **_kwargs):
                seen.append(image[0, 0].tolist())
                return []

        det = UltralyticsDetector()
        det._model = FakeYOLO()
        det._model_loaded = True
        det.detect(_solid(RED))
        assert seen == [[0, 0, 255]]  # Ultralytics reads arrays as BGR

    def test_grounding_dino_is_given_rgb(self) -> None:
        from dreamstack.raster.detection.backends.grounding_dino_sam import (
            GroundingDinoSamDetector,
        )

        seen = []
        det = GroundingDinoSamDetector.__new__(GroundingDinoSamDetector)
        det._model_loaded = True
        det.set_prompts = lambda prompts: None
        det._run_grounding_dino = lambda img: seen.append(img[0, 0].tolist()) or (
            [],
            [],
            [],
        )
        try:
            det.detect(_solid((255, 0, 0, 255)))
        except Exception:  # noqa: BLE001 - result assembly needs real config
            pass
        assert seen == [list(RED)]
