# Engineering direction

- Maintain independent film and flash passes. Preserve scene composition, face geometry, and skin texture; no generative image transformation.
- Data is local; never commit private reference/source images. Validate source image decoding and preserve originals.
- Treat the engine as an empirical starting point. Do not label manual masks depth, or estimates as measured LiDAR. Keep provenance, relative-depth convention and distance assumptions explicit. State limitations.
- Keep processing settings normalized, seeded grain reproducible, preview/export order consistent, and all controls wired to behavior.
- Run numerical tests and HTTP smoke tests before committing. Visual review with matched film/digital scenes is essential.
