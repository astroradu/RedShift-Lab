# Credits

[SOURCES.md](SOURCES.md) lists the papers and programs that the methods build on. This page is about data and other people's software.

## Data in this repository
- `src/redshift_lab/astrometry/star_names.csv.gz`: names, positions and magnitudes of stars, shortened from the [HYG database](https://www.astronexus.com/hyg) by David Nash (astronexus). It is under [CC BY-SA 2.5](https://creativecommons.org/licenses/by-sa/2.5/), not under the GPL.

## Data that is downloaded when it is needed
- Gaia: this work uses data from the European Space Agency (ESA) mission [Gaia](https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC). The stars and spectra for the colour calibration come from the data centre in Heidelberg (GAVO), under CC BY-NC 3.0 IGO.
- OpenNGC: names of nebulae and galaxies, under CC BY-SA 4.0. It comes with Asterion.
- SkyBoT, by IMCCE: known comets in a field.

## Curves for the colour calibration
- Sensors: the charts in ZWO's ASI294 manual.
- Filters: the passbands published by Baader, Antlia, ZWO, Optolong, Astronomik, ToupTek and Chroma.
- White references: Polletta and others 2007, with the data of LePhare, and the Sun from CALSPEC of STScI.

## Programs of others
None of these are included. The code only runs them if you have installed them yourself, under their own licenses.
- [GraXpert](https://graxpert.com): its AI models for background extraction and noise reduction. They are under CC BY-NC-SA 4.0 and must not be used commercially. See `licenses/`.
- [StarNet](https://www.starnetastro.com) by Mikita Misiura.
- NoiseXTerminator, BlurXTerminator and StarXTerminator by [RC-Astro](https://www.rc-astro.com).

## Ideas and formats of others
These programs are neither included nor run, and none of their code is used.
- [Siril](https://siril.org): its Dynamic PSF tool gave the idea for the table of star profiles, and its [Rotational Gradient](https://siril.readthedocs.io/en/latest/processing/rgradient.html) for the process of that name, whose formula follows its documentation.
- [PixInsight](https://pixinsight.com): its published XISF 1.0 specification is what the reading and writing of XISF files follows.
