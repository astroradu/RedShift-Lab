# Release notes

## RedShift Lab v1.0.1

### ✨ New
- **Preview box:** draw a box on an image, and processes are previewed only in it, next to the unchanged rest of the image. Apply still changes the whole image
- **Larger previews:** LRGB combine, Narrowband combine, Continuum subtraction, Mosaic, HDR combine, Blend, Weighted Blend and Pixel math can be maximised, with a large preview beside their settings
- **Zoom in previews:** zoom and move the preview in those windows, down to single pixels in full detail
- **Blend modes by keyboard:** the up and down arrow keys go through the modes while the Blend window is in front
- **Pixel math:** Add integer adds a number to type in, with any value. Add number is now Add float, and the formula box is taller
- **Star repair** is now in the Processing menu and in the top bar

## RedShift Lab v1.0.0, Andromeda

**RedShift Lab** is a desktop app for astrophotography. It takes you from the raw frames of your camera to a finished image: calibrate, align and stack your lights, then stretch, clean up, sharpen and combine the results, all in one place. You work on an open board with as many images and tools side by side as you like, and see most changes live before you apply them. Your original files are never modified: every edit is kept as a step that you can undo, even after you close the file and open it again.

This is the first release. 🎉

### ✨ Features

**📚 Integration**
- **Advanced Frame Integration** guides you from a folder of frames to a finished stack, one step at a time: sorting, calibration, registration, measuring, correction, framing and stacking
- **Quick Frame Integration** runs the same steps with one click
- Works with mono and colour cameras, with or without darks, flats and bias
- Every step is also available on its own: master frames, calibration, registration, normalization and stacking

**🎨 Stretch and colour**
- Auto stretch, Histogram, Curves and GHS (Generalized Hyperbolic Stretch)
- Light & Color, with the sliders you know from photo editors
- Green and magenta removal, and Colorize for mono images

**🧹 Clean up and sharpen**
- Background extraction for gradients, and a one-click neutral sky
- Noise reduction, deconvolution, wavelet sharpening, local contrast, convolution and morphology
- Masks, to decide where a process works
- Uses NoiseXTerminator, BlurXTerminator and StarXTerminator, if you have them installed with your own license from RC-Astro
- Uses the AI models of GraXpert, if you have downloaded them there

**🧩 Combine**
- LRGB and narrowband combine, continuum subtraction and channel extraction
- Mosaics from overlapping panels, and HDR from short and long exposures
- Blend modes, weighted blend, matching of linear brightness, and pixel math with your own formulas

**🔭 Analyse**
- Plate solving that works offline, after one download of the star catalogue (1.45 GB)
- Star measurements, and Image Analysis for tilt, field curvature, collimation and vignetting
- **Blink**, to compare many frames and find the bad ones
- **Flow Visualizer**, a map of everything that happened to an image
- FITS Header Editor, also for many files at once

**⚡ Workflow**
- Projects keep your whole workspace in one file: images, history, windows and settings
- Recipes and Image Bundle apply the same steps to many images
- Five boards, three styles and eight colour themes, each in light and dark
- Uses the graphics card for stacking and noise reduction, if it is fast enough
- Documentation for every tool, built into the app

**📁 Files**
- Opens FITS, XISF, TIFF, PNG, JPG and the raw files of many cameras (CR2, CR3, NEF, ARW, DNG, ORF, RW2, PEF, RAF)
- Saves FITS, XISF, TIFF, PNG and JPG, and its own RedShift format, which keeps every edit

### 💾 Install

**Windows:** download the `setup.exe` file below and run it. It isn't signed, so Windows may show a warning. Click **More info**, then **Run anyway**.

**Mac:** needs macOS 26 or newer, and a Mac with Apple silicon (M1 or newer). Download the `.dmg` file below, open it, and drag RedShift Lab onto the Applications folder.

The app isn't notarized by Apple, so macOS blocks it the first time, as it does with such apps from the internet. You only have to allow it once:

1. Open RedShift Lab from your Applications folder. macOS says that it was not opened, because Apple could not verify it. Click **Done**, not **Move to Trash**.
2. Open **System Settings**, go to **Privacy & Security**, and scroll down to **Security**.
3. Next to the message about RedShift Lab, click **Open Anyway**. The button only shows for about an hour after step 1. If it is gone, try to open the app again.
4. Click **Open Anyway** once more, and confirm with your password or Touch ID.

After that it opens like any other app. A new version may have to be allowed again.

### ⚠️ Good to know

- Tools with a small red dot are experimental. They work, but are still being tested and may change.
- Star colour calibration with Gaia doesn't work properly in this version. Use Neutral sky for now.
- There is no autosave, so save your project now and then.
- Your images never leave your computer. The internet is only used to download star data.

### 🔐 Checksum (SHA-256)

```
21bbec91a9bdf51a591fa1c37671737c1a4950f033382cc2daf26b5c31bc00b9  RedShift.Lab_1.0.0_x64-setup.exe
74ab3d96de926411495103a5ca7bad557865c36d2dd06cdaa9a7bda2ea2581ca  RedShift.Lab_1.0.0_aarch64.dmg
```
