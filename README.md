# QuickSnap Lab · v0.2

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

## Test v0.2
1. Import an iPhone photograph; add actual reference scans below the comparison.
2. Start in **Grain**: adjust amount, size, and color variation. Optional optics/color controls are collapsed and neutral by default. Compare Original with Texture only. Grain only is also available as an export (independent of optional optics/color).
3. Open **Flash**. Select **Subject outline**, set an estimated distance (1–8 m), click around the subject's silhouette on the original, then Finish outline. For a quick approximation, choose Subject ellipse and drag. For stronger local shadow recovery, choose Face shadow fill and drag around each face. Distances are estimates, not measured or inferred from a depth map.
4. Adjust flash intensity, ambient exposure reduction, shadow fill, and optional flash warmth. Compare Flash only with Texture + flash. Debug shows region coverage, not depth or relative illumination intensity. Overlapping selections merge by maximum, not addition.
5. Export PNG (recommended for examining grain without extra JPEG compression) or JPEG. Save/load settings for reproducibility. Regions are normalized to the image frame; reuse them only on the same image composition. Version 1 settings files import, but run through the new v0.2 algorithm rather than reproducing v0.1 output.

## Implementation and limits
- NumPy/SciPy/Pillow image pipeline with sRGB decoding and approximate linear-light flash changes.
- v0.2 uses a stochastic two-scale grain field applied to an approximate positive-scan log-transmittance (density) space. Independent grain amount, size, and color-layer variation controls; size scales with the image dimensions. The random field is reproducible for the same seed and dimensions; a downscaled preview and full-resolution export use the same model but not the exact same particles. This is physically motivated, not a measured or calibrated ISO 400 grain stock. Color and optics are optional and default neutral.
- The flash approximation reduces the ambient exposure, then adds a linear-light term based on manually marked distance, using inverse-square falloff relative to 1.5 m, and an estimate of local shadow contrast. Face regions increase the local shadow fill. A highlight shoulder limits new clipped color values. Neither Spektrafilm nor a generative model is a dependency.
- A user-drawn outline is preferable to a large ellipse for avoiding wall spill. Imperfect outlines and guessed distances can create visible boundaries. No real specular reflections, cast shadows, missing reflectance recovery, measured/monocular depth, surface normals, or automatic segmentation are implemented.
- Real paired photos at matched framing and illumination, full-resolution lab scans with flat patches, and calibrated subject distances are required to choose optical/grain parameters and validate the lighting model. Color changes are not the v0.2 priority.
- EXIF orientation and embedded ICC profiles are handled when possible; metadata and HDR gain maps are not preserved in exports. Exports are sRGB SDR. Source images above 12 MP are reduced to 12 MP for memory; preview is capped at 1,250 px long edge. Source files are untouched. No ProRAW support in this version.
- No personal photographs are stored in the repository.

## Tests
```bash
python -m unittest discover -s tests -v
```

Next: paired captures to calibrate grain and flash; automatic person/face masks; Apple auxiliary depth extraction (Swift/ImageIO); an explicitly labeled relative-depth fallback; geometry-aware light direction. Each stage remains independently testable.
