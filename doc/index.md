# Dreamstack Raster

`dreamstack.raster` is a raster image processing library built on NumPy,
OpenCV, SciPy and Pillow: an object model (`Image`, `Layer`, `Document`,
`Canvas`, `History`) plus functions for filters, adjustments, transforms,
selection, drawing, layer effects, compositing, colour conversion, analysis
and file I/O. Arrays are `(H, W, C)` in RGB(A) order; see
[Conventions](conventions.md) for pixel layout, colour management and
compositing rules.

## Install

```bash
pip install "dreamstack-raster @ git+https://github.com/scape-agency/dreamstack-raster.git"

# optional backends, e.g. PSD/EXR files and k-means palettes
pip install "dreamstack-raster[psd,exr,palette] @ git+https://github.com/scape-agency/dreamstack-raster.git"
```

Extras: `raw`, `psd`, `exr`, `heif`, `detection`, `vision`, `face`,
`palette`, `depth`, `upscale`, `background` and `all`. Calling a feature
whose extra is missing raises an `ImportError` that names the extra.

## Example

```python
import numpy as np

from dreamstack.raster import Image, adjust_brightness
from dreamstack.raster.drawing import ellipse
from dreamstack.raster.filters import gaussian_blur, vignette

canvas = np.zeros((120, 160, 4), dtype=np.uint8)
canvas[..., 3] = 255
canvas = ellipse(canvas, (80, 60), (50, 30), (255, 120, 40), filled=True)

img = Image.from_numpy(canvas)
img = gaussian_blur(img, radius=2.0)
img = adjust_brightness(img, amount=10)
img = vignette(img, amount=30)

r, g, b, a = img.to_numpy()[60, 80]
assert r > g > b and a == 255
img.save("ellipse.png")
```

The repository's `exa/` directory has a longer runnable example
(`poster.py`).
