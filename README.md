# QuickSnap Lab · v0.1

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

## First test
1. Import an iPhone photograph; add actual reference scans below the comparison.
2. Adjust film controls and compare Original versus Film only.
3. Draw one or more soft ellipses on people in the Original preview; use the Flash tab to adjust intensity, shadow fill, ambient reduction and warmth. Undo or clear regions when necessary. No region means the flash pass is unchanged.
4. Compare Flash only with Film + flash. Debug displays the **manual mask**, not depth.
5. Export a JPEG or PNG copy. Save/load settings for reproducibility; masks are normalized to the frame, so reuse a mask only on the same composition.

## Implementation and limits
- NumPy/SciPy/Pillow image pipeline with sRGB decoding and approximate linear-light flash changes.
- The film pass includes adjustable temperature, midtone contrast, saturation, optical softness, and seeded correlated luma/chroma grain. It is an empirical starting grade **not** a measured Fujicolor emulsion model.
- Manual, feathered elliptical regions guide the flash. Brightness-dependent and local-shadow-dependent gain provides fill without reshaping or synthesizing a face. Background gain is adjustable.
- Neither depth estimation nor LiDAR extraction is implemented. No physical cast shadows, hidden reflectance recovery, or new flash reflections are generated.
- Tone and grading are calibrated by eye for now. Real daylight and flash matched pairs are needed before calling the result camera-specific.
- EXIF orientation and embedded ICC profiles are handled when possible; metadata and HDR gain maps are not preserved in exports. Exports are sRGB SDR. Source images above 12 MP are reduced to 12 MP for memory; preview is capped at 1,250 px long edge. Source files are untouched. No ProRAW support in this version.
- No personal photographs are stored in the repository.

## Tests
```bash
python -m unittest discover -s tests -v
```

Next: compare genuine matched photos; optional calibrated film transform; face/person masks; Apple auxiliary depth extraction (Swift/ImageIO); RGB depth fallback; normal-aware distance attenuation. Each new stage should remain independently testable.
