# RedShift Lab

The image processing of RedShift Lab, a desktop app for astrophotography: everything that is calculated on your images, in Python. The app itself, with its windows and its project files, is not part of this repository.

## What is here

| Folder in `src/redshift_lab` | What it does |
|---|---|
| `integration`, `registration`, `correction`, `stacking`, `frames` | From raw frames to a stack: calibration, alignment, correction of gradients, stacking |
| `comet`, `rotational`, `panels`, `hdr` | Comet stacks, the jets of comets, mosaics, and HDR from long and short exposures |
| `background`, `neutralize`, `starcolour`, `astrometry`, `enhance` | Gradients, neutral sky, colour calibration with Gaia, plate solving, automatic stretch |
| `denoise`, `banding`, `sharpen`, `convolution`, `morphology`, `equalize`, `finishing` | Noise reduction, bands of the camera, deconvolution, wavelets, local contrast, glow, dark structures, detail in bright cores |
| `combine`, `emission` | LRGB, narrowband, blend modes, pixel math, continuum subtraction |
| `adjust`, `masking`, `stars` | Curves and other adjustments, masks, star repair |
| `measure`, `inspection` | Star shapes, noise, and what the stars say about the optics |
| `imaging`, `gpu` | Reading and writing files, and the graphics card |
| `graxpert`, `rcastro`, `starnet` | Runs tools of others, if you have them installed |

## Install

You need Python 3.12.

```bash
git clone https://github.com/astroradu/RedShift-Lab.git
cd RedShift-Lab
pip install .
```

## Example

Noise reduction of a stack:

```python
from pathlib import Path

from astropy.io import fits

from redshift_lab.denoise import run
from redshift_lab.denoise.settings import Denoise
from redshift_lab.imaging.image import Image
from redshift_lab.imaging.readers import read_image
from redshift_lab.jobs import Job

job = Job(print)
image = Image(read_image(Path("stack.fits")))
noise = run.measure(image, job)
removed = run.removed(image, noise, Denoise(amount=0.8, detail=0.5, protect_stars=True), job)
fits.writeto("clean.fits", image.levels[0] - 0.8 * removed)
```

`removed` is always the full amount, so the last line decides how much of it goes.

## Tests

```bash
pip install pytest
pytest
```

## Contributing

Pull requests are not accepted for now. Issues are welcome.

## License

Copyright (C) 2026 astroradu. The code is under the [GNU General Public License v3.0](LICENSE). Data and programs of others have their own licenses, see [CREDITS.md](CREDITS.md). The methods come from many papers, listed in [SOURCES.md](SOURCES.md). What is new in each version is in [CHANGELOG.md](CHANGELOG.md).
