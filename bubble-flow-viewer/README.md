# Bubble Flow Viewer

Desktop app for viewing tracked microbubble data in 3D over time: vessels,
flow speed, flow direction and bubble density, with click-to-inspect bubbles.

Runs on built-in demo data, so a fresh clone works without any real data.

## Requirements

- Python 3.14, the same as the rest of the project.
- Libraries and versions: see `requirements.txt`. They match
  `../requirements/windows-py314.lock`, so this viewer can share the project's environment.
- Linux only: Qt needs the system package `libxcb-cursor0`
  (`sudo apt install libxcb-cursor0`).

## Install and run

Windows: put the project in a short path (e.g. `D:\bfv`), or enable long paths;
otherwise installing PySide6 can fail with "No such file or directory".

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m viewer                   # demo data
python -m viewer path/to/data.npz  # your own data (.npz or .mat)
```

Run the tests:

```bash
python -m pytest
```

## Data format

A `.npz` or `.mat` file with these arrays (one row per bubble detection):

| Key          | Shape  | Units |
|--------------|--------|-------|
| `positions`  | (N, 3) | mm    |
| `velocities` | (N, 3) | mm/s  |
| `frames`     | (N,)   | frame index, from 0 |
| `track_ids`  | (N,)   | track each detection belongs to |
| `frame_rate` | scalar | frames per second |

**Benchmark track files** (`tracks_001.mat` from the simulated benchmark) are also
read directly: a MATLAB cell array `tracks`, one cell per track, columns
`[z_mm, x_mm, y_mm, time_ms]`. Velocities are estimated from positions and times,
and detections are placed on a frame grid at the median time step. Example:

```bash
python -m viewer "D:\data\Group1_data01\N050\tracks\tracks_001.mat"
```

A wrong or missing file shows an error message instead of crashing.

Vessels and density are built from the tracks resampled evenly along their length
(not from raw detections), and all sizes scale with the data, so vessels of any
size (millimetres or centimetres) display correctly.

## Code structure

```
viewer/
  __main__.py          entry point (python -m viewer)
  data/                no UI code; fully unit tested
    dataset.py         Dataset class, loading/validation, bubble info, region averages
    track_cells.py     reader for benchmark track files (cell array of [z, x, y, t_ms])
    demo.py            synthetic demo dataset (not real measurements)
  render/
    scene.py           SceneRenderer: draws each view mode with PyVista
    flow_cloud.py      the ULM-style flow cloud view (colours, dot sizes, dashes)
  ui/
    main_window.py     MainWindow: layout, menu, wiring between panels
    control_panel.py   left panel: view mode, detail level, layers, colour range
    inspector_panel.py right panel: clicked bubble details
    timeline.py        bottom bar: play/pause, time slider, playback speed
    theme.py           dark theme: colours, fonts and the Qt stylesheet (all styling lives here)
tests/
  test_dataset.py      tests for the data layer
```

The layers only talk in one direction: `ui` → `render` → `data`.
Panels send Qt signals; `MainWindow` connects them to the renderer.

## Features so far

- View modes: original data, vessels (surface), speed map, direction map
  (arrows coloured by angle), flow cloud, bubble density (volume rendering)
- Flow cloud (ULM style): every detection as a flat dot on black, coloured by flow
  along the probe (depth, z) axis, cyan/blue away, violet across, pink/amber toward;
  dots persist so vessels build up into bands (Persistence slider), with short motion
  dashes. Code in `render/flow_cloud.py`
- Detail levels: Standard / Detailed / Expert change how much the inspector shows
- Click a bubble to see speed, direction angles, position, track length and duration
- Timeline with play/pause, looping and playback speed
- Open data and Save screenshot buttons in the header
- Rendering quality: three-point lighting, shiny materials, ambient occlusion on solid
  vessels, smoothed vessel surfaces, anti-aliasing, gradient background, and fading
  track trails behind each bubble (settings in `render/scene.py`, `_setup_quality`)

## Next steps

1. Region tool: drag a box in the 3D view and show `region_average()` results
   (the calculation and its tests already exist in `data/dataset.py`).
2. "Compare with original": second linked 3D view showing the raw data.
3. Cardiac-phase time axis (once we know if the data has cardiac timing).
4. Export: video of the timeline, CSV of selected bubbles.
5. UI tests with `pytest-qt`.

## Use of AI

- **Tool:** Claude (Anthropic), model Claude Opus 5.5, via claude.ai.
- **Used for:** code, text and debugging. It generated the first version of
  the project structure and code, the tests, and this README; it also ran the
  tests and a headless check of the app.
- **Where:** all files in this first commit: `viewer/` (every module),
  `tests/test_dataset.py`, `requirements.txt` and `README.md`.
  Later changes made without AI should be noted here as they happen.
- The UI mockup this app follows was also made with Claude.
