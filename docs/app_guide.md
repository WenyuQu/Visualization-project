# Start window (`ulm-app`)

One window for the whole workflow: pick track files → reconstruct the vessels (Wenyu's Jerman
method) → read the measured bubbles (the rat-brain viewer's method) → open the 3D viewer with the
vessels around the bubbles.

```powershell
# once: the app's environment
.\.venv\Scripts\python.exe -m pip install -e ".[viewer,video,reconstruction,dev]"
# once: Wenyu's own Python 3.14 environment (his README)
cd reconstruction\jerman_vesselvio
py -3.14 -m venv .venv314
.\.venv314\Scripts\python.exe -m pip install -r requirements.txt
cd ..\..
# run
.\.venv\Scripts\ulm-app.exe                 # workspace = the checkout
.\.venv\Scripts\ulm-app.exe --root D:\ulm   # or any data folder
```

Wenyu's reconstruction and the bubble reader run in `.venv314`, because his code needs numba,
igraph, h5py and PyQt5, which the app's environment does not have. Optional: copy `raw_reader.dll`
from the [rat-brain viewer release](https://github.com/WenyuQu/Visualization-project/releases/tag/rat-brain-viewer-2026.11.26)
into `rendering/rat_brain_viewer/app/` for faster reading of `SL_link` files; without it they are
read with h5py.

## Using it

1. **Track data.** *Add files…* or *Add folder…* adds `.mat` files (`tracks` MAT files or
   `SL_link` files). Tick any number of them. The source files are never changed.
2. **SL_link spacing and frame interval.** Wenyu's reconstruction always uses them for `SL_link`
   files (`--sl-unit-um`, `--sl-frame-ms`). The bubbles follow the rat-brain viewer's rule: a file's
   own calibration wins (a verified `rat_brain_250225` file has its preset: 9 µm, conditional, and
   2.5 ms), and these values are passed only when the selection contains `SL_link` files, for files
   without calibration. Its function takes one interval for the whole selection, so in a mixed
   selection it also applies to `tracks` files without an interval of their own; a `tracks`-only
   selection uses each file's own times.
3. **Reconstruct and render.** Three stages: *Prepare*, *Reconstruction · Wenyu's Jerman
   method* (`reconstruct.py <run>/tracks --out <run>/outputs/jerman`; it reports progress while
   voting, not during the Jerman filter and the graph), and *Measured bubbles*.
   **Render only** skips the reconstruction: *Prepare* and *Measured bubbles*, then the viewer
   shows the bubbles without vessels.
4. The viewer opens when the last stage finishes.

| Part | Whose method | Code |
|---|---|---|
| Vessels | Wenyu's Jerman reconstruction, run unchanged | `reconstruction/jerman_vesselvio/` → `vessel_surface.vtp` |
| Reading, calibration, track speeds, brightness grid, reference axis, playback cache | rat-brain viewer's `selection.prepare_selection` and `visibility.evidence`, run unchanged (in `.venv314`) | `ulmvis.measured.prepare_bubbles` |
| Playback, clock, steps between frames, speed and direction colours | rat-brain viewer's `AcquisitionSequence`, `between_frames`, `TrackSpeeds`, `ramp_channel` | `ulmvis.measured.rat_playback` |
| Style menu (Side lighting, Microbubble close-up, Vessel focus, Crisp, Original soft light), key light, depth slice | rat-brain viewer's `Renderer.draw` | `ulmvis.measured.styles` |
| *Spheres* style (default): spheres, lights, display radii | as before: the release look used by Rongxi's Reference V1, placed and coloured by the rat-brain viewer's code | `ulmvis.rendering.reference_bubbles` |

Its renderer cannot draw vessel surfaces, so its picture is shown behind Wenyu's vessels in the
app's PyVista view.

### Viewer

Laid out like the rat-brain viewer, with its style sheet: a header (title, *Save screenshot*,
*Export film…*, *Timeline*, the renderer in use, *Full screen*), the 3D view, its side panel and
its transport bar (Play/Pause, ‹ ›, timeline, clock, speed).

- **View:** its presets from `Dataset.home`: *Full view (side)*, *Full view (front)*, *Gold/blue
  close-up* (the close-up opens with the depth slice on, as in its viewer). R returns to the
  current view. The view is straight-on (orthographic), as its camera.
- **Style:** *Spheres (as before)* or its five styles drawn by its renderer behind the vessels,
  with its trails. *Key light* for Side lighting. With its four `*_d3d11.dll` files in
  `rendering/rat_brain_viewer/app/`, styles use Direct3D; otherwise its CPU fallback (Side lighting
  then shows its Microbubble close-up). The header shows which.
- **Colour:** *Track speed* (median speed of each track from its source positions and times,
  0–40 mm/s, grey with fewer than two samples) or *Flow direction* (gold along, blue against,
  lilac uncertain, on the selection's own reference axis; hover the legend for the axis).
- **Depth slice:** positions within the selection's `half_depth` of the focus; the vessels are not
  cut.
- **Vessels:** on/off and opacity.
- **Track bubble** (foldable): opens when you click a bubble and shows its file, track, frame,
  position, whether it is measured or a step between frames, speed, direction and length. A white
  ring follows it. Fold it with its arrow.
- **Bubbles in view**, **File** (jump to a file) and the file's name and frame.
- **Timeline:** *File order* plays the files one after another with their own lengths and rates,
  without the unknown gaps between them; *Frame overlay* aligns within-file frame numbers.
- **Playback:** 0.025×–1× of acquired time; up to 0.10× each source interval is shown in
  `max(2, round(60·interval/rate))` steps (its `viewer.tick`). Pausing shows the nearer measured
  frame; ‹ › and the arrow keys step frames; Space plays/pauses; F11 full screen.
- **Export film…:** one 15 s MP4 in the current style, colour and vessel settings. Its window has
  three sliders: resolution (720p, 1080p, 1440p, 4K), frame rate (15–60 fps) and quality (1–10;
  defaults 1080p, 30 fps, 8). Higher settings take longer to export and make larger files. The shot: 0–9 s one full turn around *Full view (side)*'s vertical axis, 9–13 s a zoom into the
  *Gold/blue close-up*, 13–15 s a hold. The bubbles keep playing at the chosen speed from the time
  shown. The depth slice is not applied in the film. Needs the `video` extra.

`tracks` MAT rows are [z, x, y, time ms] → x, y, z (as in Wenyu's reader); the rat-brain viewer
keeps their times and samples off-grid tracks on its display clock. `SL_link` positions are
centroids; Wenyu's reconstruction votes the tracker's `x_upd` states, so the bubbles and vessels
share axes and scale but are not the same points.

## Runs, cancel and continue

```
<workspace>/runs/<name>/
  run.json  ulmvis_config.json  tracks/ (hard links, or copies on another drive)
  outputs/jerman/      Wenyu's outputs (vessel_surface.vtp, vascular_graph.vtp, branches.csv, run.json …)
  outputs/measured/    bubbles.json + selections/<key>/ (the rat-brain viewer's playback cache)
  failed/
```

A stage is done when its marker exists (`outputs/jerman/run.json`, `outputs/measured/bubbles.json`).
*Cancel* stops the current stage and keeps finished ones; *Continue* resumes. Partial output is
moved to `failed/`, never deleted. Runs made with the earlier stages show *Continue* and run the
two new stages.

## Code

- `ulmvis.app.pipeline`: no Qt. Stages, commands, progress, run folders.
- `ulmvis.app.launcher`: the window. Each stage runs as a separate `QProcess`.
- `ulmvis.app.run_viewer`: the viewer, with its own clock.
- `ulmvis.measured`: `prepare_bubbles.py` (runs in `.venv314`), `rat_playback.py`, `styles.py`;
  `read_tracks.py` and `playback.py` are the earlier versions, kept but no longer used.
- Tests: `tests_modular/test_launcher_pipeline.py`, `tests_modular/test_measured_bubbles.py`. The
  stage test runs the rat-brain viewer's code for real and needs numba, OpenCV and h5py on Windows,
  so it skips in the app's environment; it runs with `.venv314` once pytest is installed there.
  `ULM_PIPELINE_TEST=1` runs the real stages on synthetic tracks.

No longer used by the app (code kept): Rongxi's reconstruction stages, Jerry's fit and fitted-flow
bubbles, Rongxi's Reference V1 colours and film, the ULMvis observed loader and playback stages.
