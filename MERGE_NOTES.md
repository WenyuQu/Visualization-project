# Merge notes (8 Nov 2026)

The team's separate parts were combined into one project layout so they can be
installed and tested together. For reconstruction, only Rongxi's version is used.

## New layout

```
src/ulmvis/            the main ulmvis package (unchanged)
reconstruction/        Rongxi's reconstruction scripts (4 Nov version, unchanged)
tests_modular/         main package tests + Rongxi's reconstruction tests
bubble-flow-viewer/    Lily's viewer (latest version, with flow cloud)
src/ulmvis/fittedflow/ fitted-flow microbubble animation (added 8 Nov, see below)
```

Removed:
- `ULMvis_Zifei_version_20261028/` (not used)
- `ULMvis_Reconstruction_NoScale_NoCap_20261104/` (moved to `reconstruction/`)
- `ULMvis_Reconstruction_Rongxi_version_NoCap_20261104.zip` (a copy of that folder)
- `web/` (an older copy of Lily's viewer, without the flow cloud)

## Changes

1. **One `ulmvis` package.** Rongxi's folder had its own `src/ulmvis/data`, which
   clashed with the main package's name. Its code was identical to the main
   package's data modules (only comments differed), so it was dropped. His scripts
   now use the main package.
2. **Reconstruction in `reconstruction/`**, with an English `README.md`. The scripts
   themselves are byte-for-byte Rongxi's.
3. **Dependencies.** New extra `reconstruction` (scikit-image, pyvista, vtk) in
   `pyproject.toml`. scikit-image 0.26 has Python 3.14 wheels, so the whole
   project can use Python 3.14. Lily's `requirements.txt` and README now use the same
   versions and Python as `requirements/windows-py314.lock`.
4. **Tests and CI.** Rongxi's tests moved to `tests_modular/` (paths updated). CI
   also runs Lily's data tests. Result: 160 passed (main package 149 + reconstruction 11),
   plus Lily's 18 data tests.
5. **Checked together:** the `full-space` stage ran end to end on small synthetic
   track files using the main package's MAT reader and produced a vessel surface.
   The `continuous` and `tubular` stages and all Qt windows were not run (no PyVista
   or display in the test environment).
6. `/assets/` added to `.gitignore`.

## Fitted-flow rendering package (added 8 Nov 2026)

`FittedFlow_SectionSpeed_R1_LocalGen_Configurable_Windows_20261108` was a standalone
Windows bundle with its own Python and libraries. Only its code and settings were merged.
The bundled runtime and `dependencies/` folder were left out, because the project's Python
3.14 environment already has the same pinned versions.

- Code is in `src/ulmvis/fittedflow/` (numerical, no VTK), `rendering/fittedflow_look.py`
  and `fittedflow_view.py`, `export/fittedflow_video.py` and `app/fittedflow.py`.
- One command, `ulm-fittedflow`, replaces the `.cmd` launchers. `--count` replaces editing
  `viewer_settings.py`.
- `viewer.py` ran at import time. It is now a `FittedFlowView(plotter, sampler)` class.
- The cache lock used Windows-only `msvcrt`. It now works on macOS and Linux too.
- `geometry.npz` and `fit_input.npz` are data. Like `tracks/`, they stay out of Git and go
  in `assets/fittedflow/` (`ulm-fittedflow install-inputs`). The cache goes in
  `cache/fittedflow/` and outputs in `outputs/fittedflow/`.
- Regenerated from the merged code, all 120 frames match the reference particle counts.
  New and ported tests are in `tests_modular/test_fittedflow.py` (22 headless tests, plus
  real-data and render tests you have to turn on). Details: `docs/fittedflow_guide.md`.

## Start window (`ulm-app`, added 8 Nov 2026)

One window now runs the whole workflow: pick track files → Rongxi's reconstruction (3 stages)
→ preprocess / analyse / flow → the depth viewer with the reconstructed vessel surface drawn
around the bubbles. Progress bars show each stage. New files:
`src/ulmvis/app/pipeline.py` (no Qt), `launcher.py`, `run_viewer.py` (left control panel, centre 3D view, bottom timeline; cameras fit
the run's own data), and
`tests_modular/test_launcher_pipeline.py`. Runs go in `<workspace>/runs/<name>/` and can be
cancelled and continued. Rongxi's scripts and the existing tools are unchanged; the app runs
them as they are. Details: `docs/app_guide.md`.

## Still to do

- Rongxi: rerun `run_reconstruction.py` on Python 3.14 and compare with his
  `reference_run/` numbers (his were verified on Python 3.12).
- Everyone: install with the Windows lock on Python 3.14 and open the apps once.
- The reconstruction output (`vessels.vtp`, `tubular_vessels.vtp`) is not shown in any
  app yet. Lily's viewer could load it as the vessel layer.
- Open `ulm-app` once with real tracks. The window, the vessel layer in the viewer and
  reconstruction stages 2–3 were not run during the merge (no Qt/PyVista there).
- Open `ulm-fittedflow view` once on a machine with a display (window, keys, MP4 export
  were not run during the merge).
- Ask the FittedFlow authors where `geometry.npz` came from. If it is Rongxi's centreline
  output, the fitted flow could be driven straight from `reconstruction/` later.
- There are now three desktop views (`ulm-viewer`, `ulm-fittedflow view`, `python -m viewer`).
  Decide which to keep. `FittedFlowView` can be put into the `ulm-viewer` Qt window if you
  want just one.
