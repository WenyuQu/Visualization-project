# Fitted-flow microbubble animation (`ulm-fittedflow`)

Merged on 8 Nov 2026 from the standalone Windows package
`FittedFlow_SectionSpeed_R1_LocalGen_Configurable_Windows_20261108`. That package also
contained its own copy of Python and every library; those were not added to the repository.
The project's own environment (Python 3.14, the `viewer` and `video` extras) runs it.

## What it shows

About 500,000 synthetic microbubbles move through 11,551 vessel segments. Each segment has
a peak speed that was fitted from real tracks (`tracks_001`–`tracks_010`). In each segment
the bubbles follow a parabolic profile. Every bubble at the same cross-section has the same
colour: the local centre speed Uc(s) = 2|Q| / (πR(s)²). Blue is slow, red is fast, and the
scale is fixed at 0–60 mm/s. Colour does not show flow direction.

These are not measured 4D flow and not a replay of the tracks. Each segment adds and
removes its own bubbles. There is no flow conservation at junctions.

## Use

```powershell
# Once: copy the two input files from the extracted teammates' package into the workspace
.\.venv\Scripts\ulm-fittedflow.exe install-inputs D:\path\to\FittedFlow_SectionSpeed_R1_LocalGen_Configurable_Windows_20261108

# Once: build the 120-frame playback cache (~2.5 GB, about 1-2 minutes)
.\.venv\Scripts\ulm-fittedflow.exe prepare

.\.venv\Scripts\ulm-fittedflow.exe view                      # close-up, 500,000 bubbles
.\.venv\Scripts\ulm-fittedflow.exe view --count 100000 --view global
.\.venv\Scripts\ulm-fittedflow.exe export --count 100000     # 1280x720, 60 fps MP4
.\.venv\Scripts\ulm-fittedflow.exe preview                   # one PNG, no window
.\.venv\Scripts\ulm-fittedflow.exe film                      # Reference V1 8 s camera shot, 720p30
.\.venv\Scripts\ulm-fittedflow.exe compare                   # A/B/C/D release vs Reference V1 stills
```

`python -m ulmvis fittedflow ...` works too. `--count` replaces the old `BUBBLE_COUNT` in
`viewer_settings.py`. It shows a fixed subset of bubble IDs and does not change their
motion. Keys: drag to rotate, scroll to zoom, Space/F9 pause, F10 close-up, F11 global,
F6 depth of field, F7 colour/mono, F5 look, Q close.

## Reference V1 style (Rongxi, 14 Nov 2026)

Runs Rongxi's own `rendering/refrence_v1/app/reference_style.py` (branch `feature/reference-v1-upload`, commit `3877c12`)
unchanged, loaded by `ulmvis.fittedflow.reference_style`. It is the default (`--style reference`); use
`--style release` for Jerry's original look. It changes display only. The fitted model,
particle positions, radii, VTK sphere rendering and lights are unchanged.

- **Colours:** a continuous blue → cyan → gold → orange map of the same quantity, the local
  section centre speed on the fixed 0–60 mm/s scale. The legend follows it. These are not
  artery/vein labels.
- **Focus:** an explicit focal distance. With automatic focus off, VTK otherwise ignores where
  the camera looks. The close-up gets a selective blur (focal disk 0.25), and the overview
  (F11 / `--view global`) has no blur, so small branches are not hidden.
- **`film`:** one continuous 8 s perspective shot (overview → push in → close-up hold with a
  small sideways move). It is 240 frames at 30 fps, with model time advancing at 0.02×.
  This uses the live model, because the 2 s playback cache would loop.
- **`compare`:** close-up and overview stills, A release · B colour only · C explicit focus
  only · D both, plus a 2×2 comparison image. Every still uses the same particles, camera,
  radius and lights.

The colours and camera path are checked against Rongxi's code (identical palette from −5 to
80 mm/s, identical poses at 21 points). His Windows `.cmd` launchers and PIL caption bars are
not used: the commands run in the project environment, and the captions are the viewer's own
on-screen text. The look was inspired by a Physics for Medicine Paris video; it does not claim
to reproduce that video's software or workflow.

## Where files go

| What | Where | In Git |
|---|---|---|
| `geometry.npz`, `fit_input.npz` (inputs) | `<workspace>/assets/fittedflow/` | no (data) |
| Playback cache | `<workspace>/cache/fittedflow/playback_local_*` | no |
| Sessions, PNG, MP4 | `<workspace>/outputs/fittedflow/<command>_<time>/` | no |
| Colours, camera, reference recipe | `src/ulmvis/fittedflow/resources/*.json` | yes |

The SHA-256 of both inputs must match the reference recipe. Every generated frame must
have exactly the recipe's particle count, otherwise the build stops. A cache is reused
only if the generator code, colours and inputs have not changed since it was built.

## Code

| Module | From the package | Role |
|---|---|---|
| `ulmvis.fittedflow.inputs` | (new) | Input install, hash checks, resources |
| `ulmvis.fittedflow.model` | `fitted_model.py` | Fitted model; same arithmetic and RNG order |
| `ulmvis.fittedflow.sampling` | `display_sampling.py` | Unchanged |
| `ulmvis.fittedflow.dense` | `dense_model.py` | The two 30k + 470k cohorts |
| `ulmvis.fittedflow.selection` | `particle_count.py` | Unchanged |
| `ulmvis.fittedflow.coloring` | `houdini_look.py` (colours), `section_coloring.py` | numpy only |
| `ulmvis.fittedflow.cache` | `generate_playback.py`, `playback_cache.py` | Lock works on Windows/macOS/Linux |
| `ulmvis.rendering.fittedflow_look` | `houdini_look.py` (VTK), `speed_legend.py`, `viewer_controls.py` | VTK look |
| `ulmvis.rendering.fittedflow_view` | `viewer.py` | `FittedFlowView(plotter, sampler)` class |
| `ulmvis.export.fittedflow_video` | `viewer_export.py` | MP4 export and decode check |
| `ulmvis.app.fittedflow` | `launch.py`, `*.cmd` | `ulm-fittedflow` command |

`FittedFlowView` takes any PyVista plotter. A pyvistaqt `QtInteractor` works the same way,
with a Qt timer calling `view.tick(seconds)`. That is how the bubbles could go into the
`ulm-viewer` window later.

## Validation

The full 120-frame cache was regenerated from the merged code. Every frame's particle count
matches the reference recipe, and the stored colours match the palette. The numerical tests
are in `tests_modular/test_fittedflow.py`; the teammates' 11 colour and count tests are
included. With `ULM_REAL_DATA=1`, a test rebuilds the first frames from the real inputs.
With `ULM_RENDER_TEST=1`, a test draws the scene off-screen. The window, Qt integration and
MP4 export were not run during the merge, because no display or VTK was available.
