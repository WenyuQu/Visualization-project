# ULM App 2.2

The Windows download includes the full app. Version 2.2 adds progress and cancellation while the viewer opens, faster switching between five styles and a two-click projected ruler. Extract into a new folder and use **Change workspace…** to reopen your existing runs.

[**Download the 2.2 Windows x64 ZIP**](https://github.com/WenyuQu/Visualization-project/releases/download/ULM_App2.2/ULM_App2.2.zip) (707 MiB) · [User guide (PDF)](https://github.com/WenyuQu/Visualization-project/releases/download/ULM_App2.2/ULM_App2.2_User_Guide.pdf) · [Release notes](https://github.com/WenyuQu/Visualization-project/releases/tag/ULM_App2.2) · [2.2 source and builder](https://github.com/WenyuQu/Visualization-project/tree/ULM_App2.2)

ULMvis visualises ultrasound localisation microscopy (ULM) recordings. Load microbubble tracks from MATLAB files, follow a bubble through a vessel and compare its path with a reconstructed 3D surface.

[Try the demo](#try-the-demo) · [Run the tests](#run-the-tests) · [Build from source](#build-from-source) · [Troubleshooting](#troubleshooting)

## Start the Windows app

1. Download **ULM_App2.2.zip** above. It includes Python, the rendering libraries, the reconstruction worker and the illustrated guide. GitHub’s automatic **Source code** archives omit these dependencies.
2. Extract the entire ZIP to a short, writable local path. Open the **ULM_App2.2** folder and double-click **ULM App.exe**. You can also run **START_ULM_APP.cmd**.
3. Press **F1** for the quick guide. The workspace starts empty. Try the demo below or use **Add files** to select your own MAT files.

## Try the demo

Open PowerShell in the folder containing **ULM App.exe**. This command creates a small synthetic branching vessel with 96 tracks and 9,120 positions across 95 frames. If you already have `branch-demo.mat`, reuse it or choose a fresh output filename.

```powershell
.\runtime\python.exe -I -B -X utf8 .\reconstruction\jerman_vesselvio\examples\make_demo.py .\branch-demo.mat
```

In the app, choose **Add files** → **branch-demo.mat** → **Reconstruct and render**. When the 3D viewer opens, turn on **Reconstructed vessels** to see the surface around the moving bubbles. Pause with **Space** and right-click a bubble to trace its path through the branch.

For your own recordings, select up to 168 MAT files. **Render only** opens the measured tracks without building a surface. To reopen a completed run, choose **Change workspace…**, select the folder containing `runs`, then double-click the entry under **Previous runs**.

### Explore the 3D view

| Task | Controls |
| --- | --- |
| Rotate, zoom and focus | Drag to rotate and scroll to zoom. Left-click to focus in **Side lighting**, **Clear**, **Vessels** and **Cinematic**. **Flow** keeps all depths in focus. |
| Switch preview quality | Press **F8** to switch between **Standard** (default) and **Lite**. Lite keeps current bubbles, limits trails to eight previous frames and adapts the refresh rate. |
| Inspect one bubble | Right-click outside measurement mode. The white line connects consecutive samples and leaves gaps open. Close **Track Inspector** with **Done**, **×** or **Esc** to clear the line and ring. |
| Check the recorded positions | Hold **V** to hide trails, interpolation and the surface. Release it to restore the view. |
| Measure a distance | Choose **Measure distance** and click A and B anywhere to measure their projected separation. **Flow** switches to orthographic projection while the ruler is active. Press **Esc** to restore perspective. For a spatial distance choose **3D · Bubbles only** and right-click two measured samples. |
| Save a result | Use **Save image…** for a PNG or TIFF, **Export film…** for an MP4, or **Ctrl+S** for a project. Keep the run cache with the project. |

[Detailed controls and input formats](https://github.com/WenyuQu/Visualization-project/blob/ULM_App2.2/apps/ULM_App2.2/README.md) · [Direction maps](https://github.com/WenyuQu/Visualization-project/blob/ULM_App2.2/apps/ULM_App2.2/DIRECTION_MAPS.md) · [Measurements](https://github.com/WenyuQu/Visualization-project/blob/ULM_App2.2/apps/ULM_App2.2/MEASUREMENT.md) · [Reconstruction plug-ins](https://github.com/WenyuQu/Visualization-project/blob/ULM_App2.2/apps/ULM_App2.2/reconstruction/plugins/README.md)

## Run the tests

For the builder and app tests together, follow [Build from source](#build-from-source). For the app tests alone, run this command in PowerShell from the folder containing **ULM App.exe**. The tests generate temporary synthetic data and run offline.

```powershell
.\runtime\python.exe -I -B -X utf8 run_tests.py
```

Expect **379 app tests** across both runtimes. Look for **27 tests** and **OK** for the reconstruction worker, followed by **352 passed** for the desktop suite. A separate set of nine checks covers the Windows builder. The integration test reports the location of an invalid coordinate and then completes a fresh run with valid tracks.

## Build from source

For a fresh Windows build and all **388 tests**, use [ULM_App2.2](https://github.com/WenyuQu/Visualization-project/tree/ULM_App2.2) with the matching Windows ZIP. The ZIP supplies the Python runtimes, native libraries and user guide. The checkout supplies the code, shader sources and tests.

1. On Windows x64, install Git and Python 3.14 with the `py` launcher. Sign in to GitHub with access to this repository.
2. Save [ULM_App2.2.zip](https://github.com/WenyuQu/Visualization-project/releases/download/ULM_App2.2/ULM_App2.2.zip) in a new, writable local folder, for example `D:\ULM`. Keep the folder path short because some Qt filenames are long. Leave the ZIP unopened. Open PowerShell there, even if you already cloned `main`.
3. Paste the whole block. It stops at the first failed command. PowerShell prints **ULM_App2.2** before assembly. A *detached HEAD* message is normal for a tag.

```powershell
& {
    git clone --depth 1 --branch ULM_App2.2 https://github.com/WenyuQu/Visualization-project.git ULM22-src
    if ($LASTEXITCODE -ne 0) { return }
    $sourceTag = git -C .\ULM22-src describe --tags --exact-match HEAD
    if ($sourceTag -ne 'ULM_App2.2') { throw 'Check the source tag and retry in a new folder.' }
    Write-Output $sourceTag
    py -3.14 -B .\ULM22-src\scripts\assemble_desktop.py .\ULM_App2.2.zip .\ULM22-app
    if ($LASTEXITCODE -ne 0) { return }
    .\ULM22-app\runtime\python.exe -I -B -X utf8 -m pytest -q -p no:cacheprovider .\ULM22-src\tests_modular\test_assemble_desktop.py
    if ($LASTEXITCODE -ne 0) { return }
    .\ULM22-app\runtime\python.exe -I -B -X utf8 .\ULM22-app\run_tests.py
}
```

The builder verifies the ZIP checksum and takes the Windows binaries and guide from it. It copies the source, shaders and tests from the checkout. Expect **9 passed** for the builder, **27 tests** and **OK** for reconstruction, then **352 passed** for the desktop app. Open **ULM App.exe** inside **ULM22-app** to run this build.

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| The builder cannot find or verify the ZIP | Check the filename and working folder. Download **ULM_App2.2.zip** from the [2.2 release](https://github.com/WenyuQu/Visualization-project/releases/tag/ULM_App2.2). Retry from a fresh folder. Check the [SHA-256 sums](https://github.com/WenyuQu/Visualization-project/releases/download/ULM_App2.2/SHA256SUMS.txt). |
| The builder reports `Cannot access` with a long Qt path | Use a shorter local folder such as `D:\ULM`. Copy the ZIP there, open PowerShell in that folder and repeat the block. |
| A source or build folder already exists | Keep your previous files. Copy the ZIP into a new folder and run the block there. |
| A MAT file fails to load | Open **Show details** for the file, track and point where available. Correct a copy of the input and start a new run. Keep the original file intact. |
| Processing stops or storage runs out | Restore access or free space, then choose **Continue** under **Previous runs**. Completed stages are kept. |
| The viewer takes time to open | Check the stage and elapsed time in **Opening viewer**. You can cancel during the first three steps. Reopening a run from the same launcher reuses the loaded libraries. The first use of **Reconstructed vessels** loads the surface. |
| Playback is slow | Press **F8** to try **Lite**. It limits the preview to 1080p and shortens trails. Exports keep full quality. |

## Other tools in this repository

The modular Python package supports command-line analysis and representative-flow animation. Its Windows and macOS setup instructions apply to that package. The 2.2 portable application runs on Windows x64.

- **Installation and examples** — [Windows development](docs/developer_guide.md) · [macOS setup](docs/macos_guide.md) · [macOS validation](docs/macos_validation.md) · [Earlier bilingual quick start](https://github.com/WenyuQu/Visualization-project/blob/c86957abb60dd7d75071912f217eb1b69d12a77f/README.md)
- **Other viewers and pipelines** — [Modular launcher](docs/app_guide.md) · [Fitted flow](docs/fittedflow_guide.md) · [Rat-brain viewer](rendering/rat_brain_viewer/README.md) · [Bubble Flow Viewer](https://github.com/WenyuQu/Visualization-project/blob/main/bubble-flow-viewer/README.md)
- **Development** — [Architecture](docs/architecture.md) · [Dataset](docs/dataset_guide.md) · [Rendering](docs/rendering_guide.md) · [Inventory](docs/codebase_inventory.md) · [Regression results](docs/regression_results.md) · [Experiments](docs/legacy_experiments.md) · [Contributing](CONTRIBUTING.md)

## Scientific scope, citation and licence

**Frame overlay** aligns frame numbers across acquisitions. It does not establish that the recordings were synchronised. Source files may already contain interpolated samples. A reconstructed surface estimates vessel geometry from tracks. The modular representative-flow animation uses synthetic motion derived from track length and duration. Support values do not establish anatomy or calibrated confidence. See [scientific scope](docs/scientific_scope.md).

The [rat-brain examples](docs/assets/ATTRIBUTION.md) use the [dataset](https://zenodo.org/records/10204813) by Chavignon, Heiles, Hingot, Orset, Vivien and Couture (2023), *Deep and complex vascular anatomy in the rat brain described with Ultrasound Localization Microscopy in 3D*, [Zenodo v1](https://doi.org/10.5281/zenodo.10204813), CC BY 4.0. The Windows ZIP excludes research recordings and run caches.

**Software licence and publication rights are pending.** Public distribution requires agreement from the contributors and university or supervisor. See [licensing](docs/licensing.md) and the [GitHub handoff](docs/github_handoff.md).
