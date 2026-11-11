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
2. **Bubbles from.** The animation is built from one of the ticked files (at most 256 MiB, the
   preset's limit). The vessels use all ticked files.
3. **Reconstruct and render.** The right side shows an overall progress bar with elapsed time,
   one progress line per stage, and what is happening now (for example *Voting tracks into
   voxels 3/10* or *Tube field 120/310 slices*). *Bubbles 1/3* and *2/3* print no progress
   while they run, so their bars just show that they are busy. *Show details* shows the full
   output of each stage.
4. When the last stage finishes, the run viewer opens. It uses the same engine as `ulm-viewer`,
   laid out like Lily's viewer: controls on the left, 3D view in the middle, timeline at the
   bottom.
   - **View mode:** Original space, Depth fade, Depth slab, or Focus + context. Only the
     settings for the chosen mode are shown.
   - **Bubbles:** one list for what moves and how many.
     - *Observed bubbles (original data)*: every detection in the bubble MAT file, from the
       preprocessed track dataset. That dataset keeps every row; it only reorders z,x,y to x,y,z
       and converts ms to s. Each bubble is drawn exactly at its detected position, at its detected
       time, and stays there until the same track's next detection, so it moves in jumps as it was
       recorded. Nothing is interpolated, split, smoothed or simulated, and rows with non-finite
       values are skipped, not repaired. Trails are that track's previous real detections. It
       plays 50× slower than real time and loops over the recording. *Start point in the
       recording* picks where the timeline starts, and the live count shows how many bubbles are
       detected at that moment. Depth modes don't change these dots.
     - *Animation ×10 / ×100 / ×1000*: that many times the original number, taken as a fixed
       share of the synthetic particles. Larger levels include all the particles of smaller ones.
     - *Animation, all generated* (default, the original look): every synthetic particle
       (`flow.particle_budget`). Levels above it are greyed out with *needs a rebuild*.
   - **Colour and view** (from Lily's viewer): *Speed* (track-mean speed), *Direction*, and
     *Bubble density map*. Direction colours each bubble and its trail by its flow along the depth
     axis z: amber is towards the probe, blue is away (deeper), violet/pink is across. The value
     is stretched so slanted vessels still look different. The density map is a 3D volume of how
     much recorded track length passes through each spot. Each millimetre of track counts once,
     so slow bubbles don't make false hotspots. Moving bubbles are hidden while it's shown.
   - **Camera:** *Fit to data*, *Front*, *Side*, *Top* and *Perspective*. All of these frame this
     run's data. The Global / Close-up presets in `ulm-viewer` were set up for `tracks_001.mat`
     of the reference dataset, so they point at empty space for other data and are not offered
     here.
   - **Layers:** reconstructed vessels on/off and their opacity, *Crisp bubbles* (solid round dots
     with a thin smooth rim, on by default; untick for the original soft Gaussian glow), *Depth blur* (lens-style blur of
     bubbles behind the focus depth; off by default so bubbles stay sharp when zoomed out),
     *History points (still dots)*,
     and the depth effect on/off. History points are every recorded track position, drawn as a
     static background. They start hidden.
   - **Click a bubble:** the right panel shows the particle's speed, position, distance along
     its guide path and age. It also shows the source track it was built from: file, MATLAB
     cell, rows, time span and speed. A white ring follows the bubble until it reaches the end
     of its path. Dragging still rotates; only a click without movement selects.
   - **Guides:** XYZ axes, data bounds, focus box and camera focus.
   - **Timeline:** play/pause (or Space), restart, frame slider and playback speed.

   The vessels and the bubbles are in the same MAT mm coordinates, so they line up without
   registration.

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
- `ulmvis.app.run_viewer`: the run viewer, which uses the `DepthViewer` engine with a new layout, data-fitted cameras and the vessel surface.
- Tests: `tests_modular/test_launcher_pipeline.py`. `ULM_PIPELINE_TEST=1` runs the real stage
  scripts on synthetic tracks.

## Not checked during the merge

The window itself, the viewer with the vessel layer, and reconstruction stages 2–3 were not
run, because Qt and PyVista were not available. Stage 1, the three bubble stages and their
progress reporting were run for real on synthetic tracks.
