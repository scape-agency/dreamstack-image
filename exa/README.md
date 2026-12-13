# Dreamstack Raster Examples

Runnable scripts for `dreamstack.raster`. They need only the required
dependencies and no input files.

| Script | What it shows |
| ------ | ------------- |
| [`poster.py`](poster.py) | Gradients, patterns and multiply blending; filled shapes with a drop shadow; text; the `Image` pipeline (`unsharp_mask`, `adjust_brightness`, `vignette`); histogram statistics and OKLab; saving and reloading a PNG |

```bash
python exa/poster.py              # writes poster.png in the current directory
python exa/poster.py out.png
```

`tst/cases/dreamstack/raster/test_examples.py` runs every script here.
