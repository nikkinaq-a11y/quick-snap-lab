# QuickSnap Lab · v0.5

An experimental, local-only workbench for matching iPhone photographs to the look of Fujifilm QuickSnap Flash 400 scans with an independent virtual flash pass.

## Run on macOS, Linux or Windows

Python 3.11 or 3.12 recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

The local server opens http://127.0.0.1:8765. Press Ctrl+C in the terminal to stop. To enable HEIC files, install the optional decoder: `python -m pip install pillow-heif`. The app does not upload photographs to any third-party service. Imports and previews are held in process memory, and exports are explicit downloads. Close the process to clear memory.

## Test v0.5
1. Import an iPhone photograph and optionally add real reference scans below the comparison.
2. In **Grain**, adjust amount, size, and color variation, plus optional optical softness. In **Color**, adjust temperature, green/magenta tint, and independent shadow/highlight hue and tint amount. All grading amounts default to neutral. Save a roll color recipe to reuse the same color settings without replacing grain, lighting, or selection masks. Example uncalibrated recipes are in `profiles/roll_cool_warm.json` and `profiles/roll_green_rose.json`; load via Load settings.
3. In **Flash**, choose Subject outline or Subject ellipse, estimate distance and mark the subject on the original. Face shadow fill can be marked separately. Compare Flash only and Texture + flash. This manual mode remains available without any depth model.
   - **Add light to shadow (drag + sample).** Click Larger marking view on Original. Drag a tight ellipse over an under-eye shadow (avoid the eyelashes), then click adjacent evenly lit skin on the same face. Repeat for the other eye or other shadowed areas. Set Additive shadow light to control strength independently of broad shadow fill. The new detail-preserving method defaults to 35%; increase gradually while comparing the original at full size. Older saved settings retain their chosen strength, but render with the new algorithm. Region distance controls the additional light in manual mode. A shadow-only selection does not change overall exposure; use a subject region too if desired. The Debug tab shows the estimated *additional* light field separately from broad flash coverage. Return to comparison when finished.
4. In **Depth**, either import an oriented, aligned grayscale relative-depth map or optionally estimate one locally (see below). Adjust estimated near and far distances, map convention, surface-orientation influence and camera diagonal field of view. Depth mode illuminates the full frame by distance and approximate surface direction; subject outlines are inactive while depth mode is enabled, but face regions and reference-sampled shadow regions still add local fill. Disable depth to return to manual flash. The depth preview shows source values, the normal preview shows estimated orientation, and Debug shows approximate incident light, not actual measured depth.
5. Export PNG for grain inspection (no additional JPEG compression) or JPEG. Export Grain only or Color only to isolate either component. Save/load settings for reproducibility. Full settings include normalized region shapes but do **not** include the depth image; reimport that image to reproduce a depth render. Version 1–4 settings import with the current engine.

### Optional local depth estimation

Install the optional dependencies into the existing virtual environment:

```bash
python -m pip install -r requirements-depth.txt
python app.py
```

Import a photo, open Depth and click Estimate depth locally. On the initial run the model downloads public weights from [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf), licensed Apache 2.0. Images are processed on the user's machine, not uploaded to a remote inference API. If downloads are blocked or unavailable, manual flash and grayscale depth-map import continue to work. The downloadable model and optional dependencies are not installed in the current development environment, so actual pretrained inference and installation on macOS remain unverified.

Alternatively generate a reusable 16-bit grayscale PNG (white = near, relative inverse-depth) using:

```bash
python depth_estimator.py source.jpg source-depth.png
```

Import the generated map through the Depth tab. CPU is the default; use `--device mps` for an optional supported Apple Metal device. For manually created maps, the app accepts aligned 8-/16-bit grayscale images with either white-near inverse-depth or white-far linear-depth conventions. The near/far meter values are **user estimates**, not calibrated distances. An actual Apple Photos/LiDAR metric-depth importer has not yet been built.

## Implementation and limits
- NumPy/SciPy/Pillow image pipeline with sRGB decoding and approximate linear-light flash changes.
- The v0.2 grain model uses a stochastic two-scale grain field applied to an approximate positive-scan log-transmittance (density) space. Independent grain amount, size, and color-layer variation controls; size scales with the image dimensions. The random field is reproducible for the same seed and dimensions; a downscaled preview and full-resolution export use the same model but not the exact same particles. This is physically motivated, not a measured or calibrated ISO 400 grain stock. Color and optics are optional and default neutral.
- The manual flash approximation reduces the ambient exposure, then adds a linear-light term based on manually marked distance, using inverse-square falloff relative to 1.5 m, and an estimate of local shadow contrast. Face regions increase the local shadow fill. A highlight shoulder limits new clipped color values. Neither Spektrafilm nor a generative model is a dependency.
- V0.4 introduced a separate linear-light estimate from a nearby user-sampled patch of the same material. The engine compares its already-relit reference luminance with a smooth estimate of the selected shadow’s brightness, then adds inferred missing light using the sampled color, region/incident-light strength, and local detail protection. The same selected region cannot stack over itself; no skin brightness target is shared between people. V0.5 replaces the uniform reference-color contribution with a low-frequency illumination gain derived from the reference brightness and modulated by each pixel’s local reflectance proxy. A limited chromatic adaptation applies only to the added light, preserving local color differences rather than substituting reference RGB. The correction follows the broad highlight shoulder, with a separate gentle rolloff near clipping. This avoids the previous per-pixel ceiling that could flatten fine detail. This remains an empirical reflectance proxy; inaccurate samples or masks can produce local tone discontinuities or alter details. Use moderate strength and compare at full size. It cannot reconstruct true diffuse/specular reflectance from one RGB photo.
- Optional v0.3 geometry accepts relative-depth maps, interpolates approximate camera-space Z using user references, computes normals from a perspective surface, and applies inverse-square illumination with an orientation term. At unreliable discontinuities it falls back to a frontal normal to reduce edge halos. This is approximate 2.5D reconstruction, not measured LiDAR or a true 3D scene. Monocular depth models do not reliably recover detailed facial normals or metric scale.
- A user-drawn outline is preferable to a large ellipse when using manual flash; inaccurate outlines and guessed distances can still create boundaries. No true specular highlights, occlusion-aware cast shadows, hidden reflectance recovery, actual Apple depth extraction, or automatic segmentation are implemented.
- The split-tone color controls adjust channels by tonal range while approximately preserving luminance and compressing out-of-gamut colors. Example roll recipes are subjective starting points, not calibrated film profiles. Grain and flash controls are unchanged by importing a color recipe.
- Real paired photos at matched framing and illumination, full-resolution lab scans with flat patches, and calibrated subject distances are required to choose optical/grain parameters and validate the lighting model. Color changes are not the v0.2 priority.
- EXIF orientation and embedded ICC profiles are handled when possible; metadata and HDR gain maps are not preserved in exports. Exports are sRGB SDR. Source images above 12 MP are reduced to 12 MP for memory; preview is capped at 1,250 px long edge. Source files are untouched. No ProRAW support in this version.
- No personal photographs are stored in the repository.

## Tests
```bash
python -m unittest discover -s tests -v
```

Next: test actual model depth on a Mac, validate orientation against paired flash/no-flash captures; automatic person/face masks; Apple auxiliary depth extraction (Swift/ImageIO); automatic eye/face landmark regions, better face geometry and reflectance estimates; calibrated scan and roll matching. Each stage remains independently testable.
