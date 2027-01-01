# Sources

Many tools of RedShift Lab build on the published work of astronomers, mathematicians and other people who write software. This page names them. A click on a title opens the paper or its page in your browser.

The list was put together afterwards, from the notes of the research for each tool and from the code. Something may be missing. The authors have nothing to do with RedShift Lab, and any mistake in how their ideas are used here is ours.

## Star count, noise and Star PSF

- Olsen 1993, [Estimation of Noise in Images: An Evaluation](https://doi.org/10.1006/cgip.1993.1022). Finding the calm parts of an image first, and measuring its noise there.
- King 1983, [Accuracy of measurement of star images on a pixel array](https://doi.org/10.1086/131139). How clearly a star can stand out from the noise.
- Siril, [Dynamic PSF](https://siril.org/tutorials/dynamic-psf/). The idea for the table of star profiles came from this tool.

## Plate solving

- [Asterion](https://github.com/asterion-solver/asterion). The solver that the app uses.
- Lang, Hogg, Mierle, Blanton and Roweis 2010, [Astrometry.net: Blind astrometric calibration of arbitrary astronomical images](https://arxiv.org/abs/0910.2233). Solving without knowing where the telescope pointed.
- ASTAP, [its star pattern method](https://www.hnsky.org/astap_astrometric_solving.htm).

## Registration

- Beroiz, Cabral and Sanchez 2020, [Astroalign: A Python module for astronomical image registration](https://arxiv.org/abs/1909.02946). Matching stars by the triangles they form.
- University of Cambridge, VISTA Data Flow System, [Interpolation tests](https://research.ast.cam.ac.uk/vdfs/docs/reports/interpol/). What moving pixels does to stars and noise.
- Fortino, Bernstein and others 2021, [Reducing ground-based astrometric errors with Gaia and Gaussian processes](https://arxiv.org/abs/2010.13742). How far the air itself shifts the stars.
- Vakili and Hogg 2016, [Do fast stellar centroiding methods saturate the Cramér-Rao lower bound?](https://arxiv.org/abs/1610.05873). How exactly the place of a star can be known.

## Stacking

- Gruen, Seitz and Bernstein 2014, [Implementation of robust image artifact removal in SWarp through clipped mean stacking](https://arxiv.org/abs/1401.4169). Rejecting pixels without cutting off the stars of the sharpest lights.
- Zackay and Ofek 2017, [How to coadd images? I. Optimal source detection and photometry using ensembles of images](https://arxiv.org/abs/1512.06872). What each light should weigh.

## Gradients and normalization of the lights

- Jacob and others 2009, [Montage: a grid portal and software toolkit for science-grade astronomical image mosaicking](https://arxiv.org/abs/1005.4454)
- Masci and Fowler 2008, [AWAIC: A WISE Astronomical Image Co-adder](https://arxiv.org/abs/0812.4310)
- Fixsen, Moseley and Arendt 2000, [Calibrating Array Detectors](https://arxiv.org/abs/astro-ph/0002260)
- Arendt, Fixsen and Moseley 2000, [Dithering Strategies for Efficient Self-Calibration of Imaging Arrays](https://arxiv.org/abs/astro-ph/0002258)
- Bernstein and others 2017, [Instrumental response model and detrending for the Dark Energy Camera](https://arxiv.org/abs/1706.09928)
- Watkins and others 2024, [Strategies for optimal sky subtraction in the low surface brightness regime](https://arxiv.org/abs/2401.12297)
- Bramich and others 2013, [Difference Image Analysis: Extension to a Spatially Varying Photometric Scale Factor and Other Considerations](https://arxiv.org/abs/1210.2926)
- Burke and others 2014, [All Weather Calibration of Wide Field Optical and NIR Surveys](https://arxiv.org/abs/1312.1916)

The first two match the backgrounds of overlapping images. The next two tell the sky from the sensor. The others are about backgrounds that many images share, and about brightness that changes over the frame.

## Background extraction

- Wood 2011, [Fast Stable Restricted Maximum Likelihood and Marginal Likelihood Estimation of Semiparametric Generalized Linear Models](https://doi.org/10.1111/j.1467-9868.2010.00749.x). How smooth the surface should be, measured from the image.
- Wood 2003, [Thin Plate Regression Splines](https://doi.org/10.1111/1467-9868.00374). Smooth surfaces that are quick to fit.
- Guglielmetti, Fischer and Dose 2009, [Background-Source Separation in astronomical images with Bayesian probability theory (I): the method](https://arxiv.org/abs/0903.2342)
- Popowicz and Smolka 2015, [A method of complex background estimation in astronomical images](https://arxiv.org/abs/1608.02700)
- Baek, Park, Ahn and Choo 2015, [Baseline correction using asymmetrically reweighted penalized least squares smoothing](https://doi.org/10.1039/C4AN01061B)
- [GraXpert](https://github.com/Steffenhir/GraXpert). Its RBF method was what ours had to beat, and its AI models do the work in GraXpert background and GraXpert denoise.

## Noise reduction

- Dabov, Foi, Katkovnik and Egiazarian 2007, [Image Denoising by Sparse 3-D Transform-Domain Collaborative Filtering](https://webpages.tuni.fi/foi/GCF-BM3D/). Filtering similar patches together.
- Mäkinen, Azzari and Foi 2020, [Collaborative Filtering of Correlated Noise: Exact Transform-Domain Variance for Improved Shrinkage and Patch Matching](https://webpages.tuni.fi/foi/papers/Ymir-Collaborative_Filtering_of_Correlated_Noise-TIP.pdf). Noise that isn't the same at all sizes, as in a stack.
- Pierazzo, Morel and Facciolo 2017, [Multi-Scale DCT Denoising](https://www.ipol.im/pub/art/2017/201/). Working on several scales and putting them together.
- Pierazzo and Facciolo 2017, [Data Adaptive Dual Domain Denoising](https://www.ipol.im/pub/art/2017/203/). Filtering every pixel again in a large window that follows a draft, which is the last step of Clean. It builds on the dual domain filter of Knaus and Zwicker.
- Kong, Zhang and Yang 2025, [Efficient Image Denoising Using Global and Local Circulant Representation](https://arxiv.org/abs/2508.10307)
- Zackay and Ofek 2017, [How to coadd images? II. A coaddition image that is optimal for any purpose in the background dominated noise limit](https://arxiv.org/abs/1512.06879). Finding faint stars by their shape.
- Zhang, Fadili, Starck and Olivo-Marin 2007, [Multiscale Variance-stabilizing Transform for Mixed-Poisson-Gaussian Processes and its Applications in Bioimaging](https://hal.archives-ouvertes.fr/hal-00196131). Noise that grows with brightness.
- Makhoul 1980, [A fast cosine transform in one and two dimensions](https://doi.org/10.1109/TASSP.1980.1163351)
- Roscani and others 2020, [A comparative analysis of denoising algorithms for extragalactic imaging surveys](https://arxiv.org/abs/2009.01846)
- DeForest 2017, [Noise-gating to clean astrophysical image data](https://arxiv.org/abs/1703.06228)
- Wang and others 2026, [FiDeR: Denoising Astronomical Images at the Observational Resolution](https://arxiv.org/abs/2611.01657)
- Starck, Murtagh and Bijaoui, [Restoration with Denoising](https://www.stsci.edu/stsci/meetings/irw/proceedings/starckj.html)
- Ramlaul, Palmer and Aylett 2019, [A Local Agreement Filtering Algorithm for Transmission EM Reconstructions](https://doi.org/10.1016/j.jsb.2018.11.011). Judging a result with two independent halves of the data.

## Deconvolution

- Magain, Courbin and Sohy 1998, [Deconvolution with correct sampling](https://arxiv.org/abs/astro-ph/9704059). Aiming for a small star instead of a perfect point.
- Millon, Michalewicz, Dux, Courbin and Marshall 2024, [Image deconvolution and PSF reconstruction with STARRED](https://arxiv.org/abs/2402.08725). Stars apart from everything else.
- Hendrix and others 2024, [Re-thinking Richardson-Lucy without Iteration Cutoffs: Physically Motivated Bayesian Deconvolution](https://arxiv.org/abs/2411.00991)
- Yuan, Sun, Quan and Shum 2007, [Image Deblurring with Blurred/Noisy Image Pairs](https://cse.hkust.edu.hk/~quan/publications/yuan-deblur-siggraph07.pdf). For Motion Correction, as the four below.
- Alard and Lupton 1998, [A Method for Optimal Image Subtraction](https://arxiv.org/abs/astro-ph/9712287)
- Price and Magnier 2019, [Pan-STARRS PSF-Matching for Subtraction and Stacking](https://arxiv.org/abs/1901.09999)
- Anderson and King 2000, [Toward High-Precision Astrometry with WFPC2. I. Deriving an Accurate PSF](https://arxiv.org/abs/astro-ph/0006325)
- Whyte, Sivic and Zisserman 2014, [Deblurring Shaken and Partially Saturated Images](https://www.di.ens.fr/willow/research/saturation/whyte14.pdf)

## Wavelet sharpening

- Hanika, Dammertz and Lensch 2011, [Edge-Optimized À-Trous Wavelets for Local Contrast Enhancement with Robust Denoising](https://www.darktable.org/2011/11/darktable-and-research/hdl11_paper.pdf). Sharpening without halos at edges.
- Auchère, Soubrié, Pelouze and Buchlin 2023, [Image enhancement with wavelet-optimized whitening](https://arxiv.org/abs/2212.10134). Even strength over all sizes.

## Stretching, tone and HDR

- Payne and Cranfield, [Generalized Hyperbolic Stretch](https://ghsastro.co.uk/). The formulas of the GHS stretch.
- Paris, Hasinoff and Kautz 2011, [Local Laplacian Filters](https://people.csail.mit.edu/hasinoff/pubs/ParisEtAl11-lapfilters.pdf). HDR combine without halos.
- Aubry, Paris, Hasinoff, Kautz and Durand 2014, [Fast Local Laplacian Filters](https://doi.org/10.1145/2629645). The quick version, which HDR combine uses.
- He, Sun and Tang 2013, [Guided Image Filtering](https://people.csail.mit.edu/kaiming/publications/pami12guidedfilter.pdf). Shadows and Highlights in Light & color.

## Star colours and colour calibration

- Gaia Collaboration, Montegriffo and others 2023, [Gaia Data Release 3: The Galaxy in your preferred colours](https://arxiv.org/abs/2206.06215). From the spectrum of a star to what a filter records.
- Gaia Collaboration, Vallenari and others 2023, [Gaia Data Release 3: Summary of the content and survey properties](https://arxiv.org/abs/2208.00211)
- De Angeli and others 2026, [Gaia Data Release 4: BP/RP spectra calibration and catalogue](https://arxiv.org/abs/2612.18888)
- Montegriffo and others 2026, [Gaia Data Release 4: External calibration of BP/RP low-resolution spectroscopic data](https://arxiv.org/abs/2612.03817)
- Bellazzini and others 2026, [Gaia Data Release 4: Synthetic photometry from Gaia BP/RP spectra and the Gaia-DR4 Synthetic Photometry Catalogue](https://arxiv.org/abs/2612.05304). This and the two above helped to choose which data to use.
- Polletta and others 2007, [Spectral Energy Distributions of Hard X-ray selected AGNs in the XMDS Survey](https://arxiv.org/abs/astro-ph/0703255). Its spiral galaxies, averaged, count as white.
- Lupton and others 2004, [Preparing Red-Green-Blue Images from CCD Data](https://arxiv.org/abs/astro-ph/0312483). Stretching stars without losing their colour, and burned-out cores. Also the stretch of Automatic stretch and enhance.

## Narrowband combine

- Ken Faubel, [ProcessMono](https://github.com/kfaubel/ProcessMono). Soft SHO.
- Bill Blanshan and Mike Cranfield, the documentation of their narrowband normalization.

## Continuum subtraction

- Hong, Calzetti and Dickinson 2014, [Quantitative Method for the Optimal Subtraction of Continuum Emission from Narrow-band Images: Skewness Transition Analysis](https://arxiv.org/abs/1311.3665)
- Yeh, Seaquist, Matzner and Pellegrini 2015, [Molecular and Ionized Hydrogen in 30 Doradus. I. Imaging Observations](https://arxiv.org/abs/1504.04951). Giving the stars of both images the same shape.
- Alard and Lupton 1998, [A Method for Optimal Image Subtraction](https://arxiv.org/abs/astro-ph/9712287). The same.
- Koopmann, Kenney and Young 2001, [An Atlas of Halpha and R Images and Radial Profiles of 63 Bright Virgo Cluster Spiral Galaxies](https://arxiv.org/abs/astro-ph/0106335)
- Kennicutt and others 2008, [An H-alpha Imaging Survey of Galaxies in the Local 11 Mpc Volume](https://arxiv.org/abs/0807.2035)
- Razza and others 2026, [The PHANGS-Hα survey. Ground-based narrow-band imaging of nearby star-forming galaxies](https://arxiv.org/abs/2604.25627)
- Charles Hagen, [Photometric Continuum Subtraction](https://www.nightphotons.com/software/photometric-continuum-subtraction/). The scale from the light of stars.

## Mosaic

- Jacob and others 2009, [Montage](https://arxiv.org/abs/1005.4454). One background for all panels at once.
- John Murphy, [Photometric Mosaic](https://sites.google.com/site/johnmurphyastrophotography/software-by-john-murphy/photometricmosaic). Brightness from the stars, and a smooth surface for the gradient.

## Image Explorer and comets

- Planck Collaboration 2020, [Planck 2018 results. VI. Cosmological parameters](https://arxiv.org/abs/1807.06209). From a redshift to light years.
- IMCCE, [SkyBoT](https://ssp.imcce.fr/webservices/skybot/). Which comets were in the field.

The catalogues are listed in [CREDITS.md](CREDITS.md).

## Comet rotational gradient

- Larson and Sekanina 1984, [Coma morphology and dust-emission pattern of periodic Comet Halley. I. High-resolution images taken at Mount Wilson in 1910](https://articles.adsabs.harvard.edu/pdf/1984AJ.....89..571L). The method itself.
- Samarasinha and Larson 2014, [Image Enhancement Techniques for Quantitative Investigations of Morphological Features in Cometary Comae: A Comparative Study](https://arxiv.org/abs/1406.0033). What the method is good for, and what it can make up.
- Siril, [Rotational Gradient](https://siril.readthedocs.io/en/latest/processing/rgradient.html). The idea for this process came from this tool, and the formula follows its documentation.

## XISF files

- PixInsight, [XISF Version 1.0 Specification](https://pixinsight.com/doc/docs/XISF-1.0-spec/XISF-1.0-spec.html). The file format, so that XISF files can be opened and saved.

## Well known methods

These are part of the common knowledge of the field. The app uses the method, and this is the paper that is usually named for it. Most of these papers weren't read while the tool was made.

- Moffat 1969, [A Theoretical Investigation of Focal Stellar Images in the Photographic Emulsion and Application to Photographic Photometry](https://ui.adsabs.harvard.edu/abs/1969A%26A.....3..455M). The shape of a star.
- Groth 1986, [A pattern-matching algorithm for two-dimensional coordinate lists](https://doi.org/10.1086/114099). Triangles of stars.
- Valdes, Campusano, Velasquez and Stetson 1995, [FOCAS Automatic Catalog Matching Algorithms](https://doi.org/10.1086/133667). The same.
- Duchon 1979, [Lanczos Filtering in One and Two Dimensions](https://doi.org/10.1175/1520-0450%281979%29018%3C1016:LFIOAT%3E2.0.CO;2). Moving pixels without blur.
- Fruchter and Hook 2002, [Drizzle: A Method for the Linear Reconstruction of Undersampled Images](https://arxiv.org/abs/astro-ph/9808087)
- Anscombe 1948, [The Transformation of Poisson, Binomial and Negative-Binomial Data](https://doi.org/10.1093/biomet/35.3-4.246). Noise that grows with brightness.
- Cook 1986, [Stochastic Sampling in Computer Graphics](https://doi.org/10.1145/7529.8927). Spreading the samples of the background.
- Fritsch and Butland 1984, [A Method for Constructing Local Monotone Piecewise Cubic Interpolants](https://doi.org/10.1137/0905021). Curves that don't overshoot.
- Zuiderveld 1994, [Contrast Limited Adaptive Histogram Equalization](https://doi.org/10.1016/B978-0-12-336156-1.50061-6). Local histogram equalization.
- Van Herk 1992, [A fast algorithm for local minimum and maximum filters on rectangular and octagonal kernels](https://doi.org/10.1016/0167-8655%2892%2990069-C). Morphology and Dark structures.
- He, Sun and Tang 2013, [Guided Image Filtering](https://doi.org/10.1109/TPAMI.2012.213). HDR detail.

## Tested or read, and not used

- Rosner 1983, [Percentage Points for a Generalized ESD Many-Outlier Procedure](https://doi.org/10.1080/00401706.1983.10487848). Rejection, compared with ours.
- Maples and others 2018, [Robust Chauvenet Outlier Rejection](https://arxiv.org/abs/1807.05276). Rejection.
- AlSayyad, [Coaddition Artifact Rejection and CompareWarp](https://dmtn-080.lsst.io/). Trails of satellites.
- Peng and others 2023, [Astrometric Calibration of the Beijing-Arizona Sky Survey](https://arxiv.org/abs/2305.17460). Distortion.
- Lebrun, Buades and Morel 2013, [Implementation of the "Non-Local Bayes" (NL-Bayes) Image Denoising Algorithm](https://doi.org/10.5201/ipol.2013.16). Noise.
- Romano and Elad 2015, [Boosting of Image Denoising Algorithms](https://arxiv.org/abs/1502.06220). Noise.
- Kong, Yang and He 2020, [A Comprehensive Comparison of Multi-Dimensional Image Denoising Methods](https://arxiv.org/abs/2011.03462). Noise.
