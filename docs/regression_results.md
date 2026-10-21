# D9-P regression evidence

For the separate 2026-10-12 macOS 15.7.3 / Apple M4 / CPython 3.14.6 run, see [macOS validation](macos_validation.md). The Windows evidence below remains the original D9-P record; its retained 1,657-test suite was not rerun on macOS.

Validation uses the retained D8-R3 implementation as an independent reference on the same Windows 11 / CPython 3.14.0 / PyVista 0.49.0 / VTK 9.7.1 environment. The complete local evidence is stored under the unique D9-P run, not bundled as data in the developer package.

| Check | Actual result |
|---|---|
| Fresh core/dev installation | Successful in a new project-local virtual environment with no Qt, PyVista or VTK |
| Existing render environment installation | Core, viewer and dev editable installs successful; pip check passed |
| New CPU suite | 149 passed; one opt-in GPU test explicitly skipped |
| Relocated wheel and source tests | 149 passed / 1 skipped against the non-editable wheel, outside the original source tree; no old package or graphics dependencies |
| Separate native rendering test | 1 passed; real VTK/OpenGL child process; B/C/D exported PNGs match scene pixels and static/dynamic depth coverage |
| Complete retained + modular regression | **1657 passed in 81.05 s**, with REAL/RENDER/GUI enabled; 1507 retained tests plus 150 modular tests |
| Built wheel | 54 Python modules + 6 installed presets; all package payloads byte-equal to source; no old package, experiments or data |
| Portable CLI pipeline | Five installed help commands and preprocess → analyse → flow succeeded from an unrelated cwd against a separate data-only workspace |
| Raw data preparation | Member 001 only: 58,188 accepted Tracks / 5,672,885 stored rows |
| Paths | All 12 PathBank arrays exact against D8-V; 58,243 paths / 5,672,867 vertices |
| Allocation, phases, static LOD | Exact against the original saved schedule |
| Support/static data | Every support and static array exact against R2 / original display cache |
| Complete scientific sequence | All 450 cached Frames actually decoded, all fields and three tail arrays exact |
| Native screenshots | Global/closeup × A/B/C/D, frame 225, 1920×1080: all 8 pixel-exact |
| Qt interaction | Passed: actual controls, render events, pause/late result, end, camera, read-only science, clean worker shutdown |
| Final full MP4 | 450 frames actually decoded at 1920×1080, 30 fps, 15 s; final PNG also read back |

The screenshot acceptance threshold was declared before comparison: maximum channel difference 2/255 and at most 0.01% of channels differing by more than 1. Observed difference was zero in every case. Geometry, raw speeds, colour arrays, Gaussian multipliers, physical scale and full camera state also matched exactly. This is same-environment evidence, not a cross-driver pixel-identical guarantee.

The GUI test forbids MAT loading, path evaluation, support scoring and FlowSchedule frame/tail computation during window use. It verifies all depth modes in both views, actual Qt key input, 34 slider updates, parameter rollback, fixed static geometry, playback and pause. In the final run, a 1.672 s slider/playback interval produced 25 scientific frame commits and 59 render events at viewport 2664×1098. These are CPU-observed events, not measured GPU scanout or a claim of sustained 30 FPS.

Fresh analysis took 26.51 s and full 450-frame scientific cache preparation 47.69 s on the local machine. Core scientific processing, cache reads, rendering and encoded video rate remain separate. Timing is observational and machine-dependent; no VRAM peak was measured.

The normalized storage/CLI/configuration adapters are new engineering code. Analytical tests cover invalid/missing MAT formats, units, source identity, mixed precision, empty/invalid rows, gap/jump splitting, L/T speed, same-position dt, support track counting, deterministic allocation/motion, reinjection-safe tails, depth/ROI mathematics, playback and headless imports. Default CI does not require graphics or real data.

The relocation check imports the installed wheel from site-packages with source-path injection disabled. Its independent mathematical fixture contains 96 tracks / 1,152 rows, yields 4 mm/s representative speed, and prepares three frames / 32 slots. A separate native export loaded Python modules directly from the built wheel and confirmed that no legacy module was imported. This tests package and path independence on the same machine; it is not a claim of testing another physical Windows PC.

Validation found and repaired a modular exporter wiring error: changing only the depth controller left static layers at their initial mode. Export now applies the scene's public mode update to all layers. The earlier draft MP4 is retained locally as a superseded attempt; the accepted output is `movie_verified/animation.mp4` in the D9-P evidence run. Its SHA256 is `f47ed9ba476cc2483cfa0f0bdbd502008b7070909126cd13ddb2a20e96bf9307`. Initial test collection/legacy-fixture/cache-directory portability failures are also retained in development logs. Only the final successful runs support this report. The old scientific and rendering implementations were not edited.

Maintainer-only combined regression command (the developer ZIP intentionally omits the old tests/experiments):

```powershell
$env:ULM_REAL_DATA='1'; $env:ULM_RENDER_TEST='1'; $env:ULM_GUI_TEST='1'
.\.venv\Scripts\python.exe -m pytest tests tests_modular experiments/d7h/tests experiments/d8p/tests experiments/d8v/tests experiments/d8r/tests experiments/d8r_viewer/tests experiments/d8r2/tests experiments/d8r3/tests -p no:cacheprovider --basetemp cache/pytest-d9-release --tb=short
```

Limits: only one real member was processed; physiological synchronization remains unknown. Project software publication rights remain unresolved. Hosted GitHub Actions and another physical Windows machine have not been exercised. Windows EXE packaging is outside this developer handoff.
