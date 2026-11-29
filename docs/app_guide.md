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
   `SL_link` files). Tick 1–168 of them. The source files are never changed.
2. **SL_link scale and frame interval.** Used only for `SL_link` files, which store native
   positions and frame numbers (Wenyu's `--sl-unit-um` and `--sl-frame-ms`). For
   `rat_brain_250225`: 9 µm (conditional for that dataset) and 2.5 ms.
3. **Reconstruct and render.** Three stages: *Prepare*, *Reconstruction · Wenyu's Jerman
   method* (`reconstruct.py <run>/tracks --out <run>/outputs/jerman`; it reports progress while
   voting, not during the Jerman filter and the graph), and *Measured bubbles*.
4. The viewer opens when the last stage finishes.

| Part | Whose method | Code |
|---|---|---|
| Vessels | Wenyu's Jerman reconstruction, run unchanged | `reconstruction/jerman_vesselvio/` → `vessel_surface.vtp` |
| Reading `SL_link` | rat-brain viewer's `raw_reader.dll` (or the same four fields with h5py) | `ulmvis.measured.read_tracks` |
| Reading `tracks` MAT | Wenyu's `core.inputs.iter_tracks` | `ulmvis.measured.read_tracks` |
| Track speed, flow direction | rat-brain viewer's `speed_colour.fill_medians`, `packing.track_hues`, run unchanged | `rendering/rat_brain_viewer/app/` |
| Playback, steps between frames, colours | rat-brain viewer (`viewer.tick`, `motion.sample_heads`, `speed_colour`) | `ulmvis.measured.playback` (numpy port) |
| Spheres, lights, display radii | as before: the release look used by Rongxi's Reference V1 | `ulmvis.rendering.reference_bubbles` |

The rat-brain viewer draws with its own Direct3D window, which cannot run inside the app's
PyVista view, so its method decides which bubbles are shown, where and in what colour, and the
PyVista spheres draw them.

### Viewer

- **Timeline:** *File order* plays the files one after another, each over its own frames,
  without the unknown gaps between recordings. *Frame overlay* shows the same within-file frame of
  every file. *File* jumps to a file.
- **Playback:** 0.025×–1× of real time. Up to 0.10× each frame interval is shown in
  `max(2, round(60/(Hz·rate)))` steps (six at 0.025× and 400 Hz), above that continuously. Between
  two consecutive frames of the same track the position is a straight line; there is no step at
  missing frames, track ends or file ends. Pausing shows the nearer measured frame; ‹ › and the
  arrow keys step frames; Space plays/pauses.
- **Colour:** *Track speed*: each track's median 3D step speed, 0–40 mm/s, grey when it was seen
  once. *Flow direction*: displacement along the reference axis in `dataset_spec.json`: gold along,
  blue against, lilac uncertain. That axis exists only for `rat_brain_250225` at 9 µm, so the
  option is off for other data; no code in the repo computes the axis.
- **Camera:** *Fit to data*, *Front*, *Side*, *Top*, *Perspective*.
- **Layers:** vessels on/off and their opacity.
- **Click a bubble:** its file, track, frame, position, whether it is measured or a step between
  frames, track speed, direction and length. A white ring follows it.

`tracks` MAT rows are [z, x, y, time ms] → x, y, z as in Wenyu's reader; frame numbers are time
divided by the file's median time step. Tracks with missing frames are counted in pieces (speed
and direction per piece). `SL_link` positions are centroids; Wenyu's reconstruction votes the
tracker's `x_upd` states, so the bubbles and vessels share axes and scale but are not the same
points.

## Runs, cancel and continue

```
<workspace>/runs/<name>/
  run.json  ulmvis_config.json  tracks/ (hard links, or copies on another drive)
  outputs/jerman/      Wenyu's outputs (vessel_surface.vtp, vascular_graph.vtp, branches.csv, run.json …)
  outputs/measured/    measured.npz + measured.json
  failed/
```

A stage is done when its marker exists (`outputs/jerman/run.json`, `outputs/measured/measured.json`).
*Cancel* stops the current stage and keeps finished ones; *Continue* resumes. Partial output is
moved to `failed/`, never deleted. Runs made with the earlier stages show *Continue* and run the
two new stages.

## Code

- `ulmvis.app.pipeline`: no Qt. Stages, commands, progress, run folders.
- `ulmvis.app.launcher`: the window. Each stage runs as a separate `QProcess`.
- `ulmvis.app.run_viewer`: the viewer, with its own clock.
- `ulmvis.measured`: `read_tracks.py` (runs in `.venv314`) and `playback.py`.
- Tests: `tests_modular/test_launcher_pipeline.py`, `tests_modular/test_measured_bubbles.py`. Its
  comparisons with the rat-brain viewer's own code need numba, so they skip in the app's
  environment; they run with `.venv314` once pytest is installed there.
  `ULM_PIPELINE_TEST=1` runs the real stages on synthetic tracks.

No longer used by the app (code kept): Rongxi's reconstruction stages, Jerry's fit and fitted-flow
bubbles, Rongxi's Reference V1 colours and film, the ULMvis observed loader and playback stages.
