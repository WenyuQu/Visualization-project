# Start window (`ulm-app`)

One window for the whole workflow: pick track files → reconstruct the vessels
(Rongxi's three stages) → build the bubble animation (preprocess, analyse, flow) → open the 3D
viewer with the reconstructed vessels around the bubbles.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[viewer,video,reconstruction,dev]"
.\.venv\Scripts\ulm-app.exe                 # workspace = the checkout
.\.venv\Scripts\ulm-app.exe --root D:\ulm   # or any data folder
```

`python -m ulmvis app` also works. The reconstruction scripts are in `reconstruction/`, so the
app needs an editable install from the checkout (`-e`).

## Using it

1. **Track data.** Use *Add files…* or *Add folder…* to add `.mat` files. Any `.mat` files in
   `<workspace>/tracks/` are listed automatically. Tick 4–16 of them; Rongxi's default
   segmentation needs at least 4 files. The source files are never changed.
2. **Observed bubbles from.** One of the ticked files (at most 256 MiB, the preset's limit) is
   shown as *Observed bubbles*. The vessels use all ticked files.
3. **Reconstruct and render.** The right side shows an overall progress bar with elapsed time,
   one progress line per stage, and what is happening now (for example *Voting tracks into
   voxels 3/10* or *Tube field 120/310 slices*). The three *Playback* stages load the observed
   detections and build the clock/timeline the viewer plays on; they print no progress, so
   their bars just show that they are busy. *Show details* shows the full output of each stage.
4. When the last stage finishes, the run viewer opens: controls on the left, 3D view in the
   middle, timeline at the bottom.

   **Everything in the viewer is the group's methods.** The ULMvis playback window only
   provides the clock, timeline and window; its own track animation is never shown.

   | Part | Whose method | Code |
   |---|---|---|
   | Vessels | Rongxi's reconstruction, run unchanged | `reconstruction/` → `tubular_vessels.vtp` |
   | Speed fit (`fit_input.npz`) | Jerry's R1 fit, his scripts kept unchanged in `fitting/jerry_fit_r1/` | `ulmvis.fittedflow.fit` (adapter, bit-identical on the same inputs) |
   | Moving bubbles | Jerry's fitted-flow model | `ulmvis.fittedflow` (port of his release, results identical) |
   | Bubble look, speed colours, film | Rongxi's Reference V1, run from his own file | `rendering/refrence_v1/app/reference_style.py`, via `ulmvis.fittedflow.reference_style` |
   | Spheres, material, lights | Jerry's release look (used by Reference V1) | `rendering/fittedflow_look.py` |
   | Direction colours | Jerry's `direction` palette | `ulmvis.fittedflow.coloring` |

   - **Bubbles:**
     - *Fitted flow inside the vessels (Jerry's model)*, the default. Bubbles are generated
       inside each reconstructed tube and move at the Poiseuille speed of their place in the
       cross-section, so they cannot leave the vessels. Runs live at his 30,000 density
       (`ulmvis.fittedflow.live`). The speeds come from the start-window stage *Fitted flow ·
       Jerry's speed fit*, which runs his fit on this run's tracks and Rongxi's centrelines and
       writes `outputs/fittedflow/geometry.npz` + `fit_input.npz`. For the 15 reference files
       (`tracks_001`–`015`) it uses his split (fit on 001–010, 011–015 held out) and reproduces his
       shared `fit_input.npz`; for any other set every ticked file is used for fitting. A vessel
       segment needs at least 12 tracks to get a speed; segments without one get no bubbles (in the
       reference set 5,336 of 11,551). Older runs show *Continue*, which runs only this stage.
     - *Observed bubbles (original data)*: every detection in the bubble MAT file, exactly where
       and when it was detected, until the same track's next detection. Nothing is interpolated,
       smoothed or simulated. It plays 50× slower than real time and loops; *Start point in the
       recording* picks where the timeline starts.
   - **Colour:** *Speed (Rongxi's Reference V1)*: his blue → cyan → gold → orange palette, fixed
     0–60 mm/s. For Jerry's bubbles it colours his cross-section speed exactly as Rongxi's
     `display_arrays`; for observed bubbles, each track's average speed. *Direction (Jerry's)*:
     one colour per vessel from its fitted flow against Jerry's fixed world reference (−Z; the
     probe pose is not registered): red towards, blue away, grey across. Only for Jerry's bubbles.
   - **Camera:** *Fit to data*, *Front*, *Side*, *Top* and *Perspective*. The live view stays
     sharp, as in Rongxi's scene. *Export film (Rongxi's Reference V1)* runs his `make_movie`:
     500,000 of Jerry's bubbles, his `camera_path` (overview → push-in → his close-up with the
     small sideways move) and his focus schedule (close-up blur only), 240 frames at 30 fps,
     model time from 0.04 s at 0.02×. It is written to
     `exports/viewer_<session>/film_reference_v1/FittedFlow_Reference_V1_720p30.mp4` at the
     window's size, needs the video extra (`pip install -e ".[video]"`) and is only offered for the
     15-file reference reconstruction, because his close-up camera belongs to it.
   - **Layers:** reconstructed vessels on/off and their opacity. The note under them says which
     track files the vessel model was built from.
   - **Click a bubble:** for Jerry's bubbles, its own Poiseuille speed, the speed at the centre of
     its cross-section, its place across the tube, the tube radius there and the vessel segment;
     for observed bubbles, the detection, its track, MAT row and time. A white ring follows it.
   - **Timeline:** play/pause (or Space), restart, frame slider and playback speed.

   The vessels and the bubbles are in the same MAT mm coordinates, so they line up without
   registration.

   **Where the vessels come from:** the app runs Rongxi's three scripts in `reconstruction/`
   unchanged, with the same default settings as his `run_reconstruction.py`, and shows his main
   result, `outputs/no_scale_no_cap/assets/tubular_vessels.vtp`. The model only uses the track
   files ticked for that run, so it changes with them. Rongxi's reference model
   (`reconstruction/reference_run/`: 11,551 branches, about 7.9 million triangles) was built from
   the full dataset. A run with only `tracks_001`–`tracks_004` gives a much smaller network
   (78 branches). To match his model, tick all 10 files.

## Runs, cancel and continue

Each run is a folder, `<workspace>/runs/<name>/`, which is also the workspace for that run's
tools:

```
run.json  ulmvis_config.json  tracks/ (hard links, or copies on another drive)
outputs/full_space_20um/  outputs/no_scale_no_cap/assets/tubular_vessels.vtp
outputs/ulmvis/{tracks,analysis,scene,exports}/  failed/
```

A stage counts as done only when its final report or manifest exists. *Cancel* stops the
current stage and keeps the finished ones. Select the run under *Previous runs* and press
*Continue* to carry on from the first unfinished stage. Before a stage is rerun, any partial
output it would refuse to overwrite is moved to `failed/`; nothing is deleted. Stage 2 of the
reconstruction uses its own `--resume-incomplete` instead. A finished run opens straight in
the viewer, and closing the viewer takes you back to the start window.

## Code

- `ulmvis.app.pipeline`: no Qt. Stage list, commands, progress parsing, run folders and
  retries. You can test it without a display.
- `ulmvis.app.launcher`: the window. Each stage runs as a separate `QProcess`.
- `ulmvis.app.run_viewer`: the run viewer (playback window from `DepthViewer`; bubbles from Jerry's model or the observed detections; Rongxi's look).
- `ulmvis.fittedflow.live`: Jerry's model sampled live, and the check that a fit belongs to the run's geometry.
- `ulmvis.fittedflow.fit`: Jerry's speed fit for any run (adapter of `fitting/jerry_fit_r1/`, his
  unchanged scripts). `tests_modular/test_jerry_fit.py` runs his scripts and the adapter on the same
  tracks and requires identical arrays. `fitting/check_jerry_fit.py --tracks <folder>` does the same on
  the real 15 files and compares both with the shared `fit_input.npz`.
- Tests: `tests_modular/test_launcher_pipeline.py`. `ULM_PIPELINE_TEST=1` runs the real stage
  scripts on synthetic tracks.

## Not checked during the merge

The window itself, the viewer with the vessel layer, and reconstruction stages 2–3 were not
run, because Qt and PyVista were not available. Stage 1, the three bubble stages and their
progress reporting were run for real on synthetic tracks.
