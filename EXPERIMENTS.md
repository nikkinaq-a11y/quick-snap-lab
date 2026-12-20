# V0.1 experiment
- The algorithm was exercised on two privately supplied indoor photographs, including a single-subject portrait and a multi-person group photo. Both imports, four-pass previews and original-sized SDR exports succeeded.
- Local masks were chosen manually for the test; the source photograph's lighting and material reflectance remain ambiguous. The combined render increased brightness on marked subjects and subdued the surrounding ambient light; the color grade was intentionally modest. Existing directional shadows and warm cast remain visible. This is not yet a QuickSnap match.
- Automated tests cover source preservation, zero-strength identity, region union, brightness change, deterministic grain, sRGB round trip, decoding, and HTTP import/process/export.
- The UI JavaScript syntax was checked. Browser interaction testing could not be completed in the development environment because its Chromium executable was unavailable. Run the UI on a local computer to verify pointer masking, slider interactions, save/load and display.
- Next compare the first test with authentic reference scans, select more/less color correction and lighting based on feedback, and collect matched flash/no-flash photos. Then use real depth or explicitly labeled estimated geometry.
- No images or personal data are committed in this repository.
