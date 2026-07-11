# 3D Movie Converter (2D → SBS 3D)

Convert ordinary 2D movies into **Side-by-Side (SBS) 3D** videos you can watch on
stereoscopic glasses such as the **XREAL One S**. It uses AI depth-estimation
models (Depth-Anything V2 and Apple DepthPro) to reconstruct a left/right eye
pair from a flat video.

## How it works

For each frame, the tool estimates a depth map, then shifts pixels left/right
based on their depth to fake the parallax your eyes expect from real 3D. The two
views are packed side-by-side into a single SBS video.

## Usage

1. Make sure the Python virtual environment exists at `~/depth3d-env`
   (this is where the AI models and dependencies live).
2. In Finder, **double-click `Convert to SBS 3D.command`**.
3. Pick a depth model:
   - `1` Small  — fastest (~10 fps), lighter detail
   - `2` Base   — balanced (~5 fps)
   - `3` Large  — best detail (~2 fps) **(default)**
   - `4` DepthPro — sharpest edges, slowest (experimental, non-commercial license)
4. Select the movie file to convert.
5. The SBS 3D output is produced next to the source.

## Files

- `convert_sbs3d.py` — the converter script.
- `Convert to SBS 3D.command` — macOS launcher (double-click to run).

## Notes

- macOS only (the launcher uses Finder file pickers and a local venv).
- The first run downloads the chosen depth model, so an internet connection is
  required initially.
- DepthPro carries a non-commercial license — do not use it in commercial work.

## License

See `LICENSE` for details.
