# Add a 3D reconstruction method to ULMvis

You can replace the track-to-surface step with a Python function. ULMvis still reads and calibrates the MAT files, prepares measured bubbles and displays the mesh. Jerman remains the default. **Render only** and 2D playback skip plug-ins.

## Manage local code

Installation copies a new Python file into this directory without replacing an existing method. Use a different filename for a new revision. The manager checks syntax and the presence of a top-level entry point without importing the method. The SHA-256 digest identifies the code that was inspected. Neither check validates the algorithm or isolates execution. Reconstruction runs with the user's account permissions.

To compare methods, select one set of 3D tracks. Choose **Project → Batch processing…** and select Jerman with all enabled methods. Check the job names and calibration. When complete, open one run and press **Ctrl+Shift+C**. Select the matching reconstruction and use **Tools → Compare surface geometry…**. Save the JSON report alongside your analysis. The distances describe geometric disagreement. A reference dataset is required to assess accuracy.

## Try the example

1. Read [examples/density_surface.py](examples/density_surface.py). In the launcher choose **Project → Reconstruction plug-ins… → Install…**. Check the file name and digest. Confirm only if you trust the source. Select the installed method and choose **Apply**. Clear its check box and apply to hide it for new runs. Jerman stays available.
2. Select a small 3D MAT file, choose the installed **Reconstruction** method, give the run a new name and click **Reconstruct and render**.
3. In the viewer, tick **Reconstructed vessels**. Adjust **Opacity** to inspect the mesh alongside the bubbles. For the synthetic Y below, choose **Full view (front)** to see both arms.
4. Edit `reconstruct(job)` in your copy. Keep the same return format and use a new run for each revision. You can keep several methods side by side.

If you need a small synthetic input, run these PowerShell commands once from the portable app folder. The generator refuses to overwrite an existing file.

```powershell
New-Item -ItemType Directory -Force -Path .\workspace | Out-Null
.\reconstruction\jerman_vesselvio\.venv314\Scripts\python.exe -B .\reconstruction\jerman_vesselvio\examples\make_demo.py .\workspace\demo_y.mat
```

The example smooths a grid of sample counts and extracts an isosurface. It demonstrates the interface only. Its threshold and grid are illustrative and have no validation as vessel wall or diameter measurements.

## Write a method

Use one trusted Python file per method. Its name starts with a letter and contains up to 40 ASCII letters, digits or underscores before `.py`. The name `jerman` is reserved. Move a method into a subfolder or prefix it with `_` to disable it. The launcher lists filenames without importing them. The selector appears only when a plug-in is installed and the input mode is 3D.

The worker uses the bundled reconstruction environment (`reconstruction/jerman_vesselvio/.venv314`, Python 3.14). NumPy, SciPy, scikit-image and PyVista are available. Only install code you trust. A selected plug-in executes with your account's permissions in a separate process. Keep any code for an external program in your own adapter. Use absolute paths and `job.work_dir` for scratch data. Never modify the MAT files or shared caches.

### API version 1

Implement `def reconstruct(job)`. The complete [working example](examples/density_surface.py) uses only these public inputs.

| Field | Meaning |
| --- | --- |
| `job.api_version` | Integer `1`. |
| `job.inputs` | Tuple of source records in sorted filename order. Each includes `file`, `sha256`, `calibration`, `tracks`, `rows` and `finite_rows`. |
| `job.bounds_mm` | A 2 × 3 NumPy array. The first row is the minimum XYZ and the second is the maximum XYZ over observations with finite coordinates and time. |
| `job.batches()` | Repeatable iterator over complete tracks in source order, one file per batch. A large file can yield several batches. |
| `job.work_dir` | A fresh `pathlib.Path` inside this run's disposable cache for each attempt. |
| `job.progress(fraction, message)` | Optional progress update. Use a fraction from 0 to 1 and a short message. |

For each batch, `batch.file_index` indexes `job.inputs` from zero. `batch.xyz_mm` has shape (N, 3) in **x, y, z** order. `batch.time_ms` and `batch.track_id` each have shape (N,). Track identifiers group observations within this run and are unique across batches and files. Treat them as labels, not original MATLAB cell numbers. Empty tracks yield no observations.

Use the same 3D MAT formats as the built-in workflow. For SL_linked files, reconstruction reads the position fields of `x_upd` and playback reads `centroid_x`, `centroid_y` and `centroid_z`. Supply both representations and `frame`. They share the calibration but the recorded states and centroids can differ.

Physical tracks retain their positions and times. For SL_linked inputs the app reads calibration from each MAT file and fills missing fields with the launcher values. Coordinates already include unit conversion and the physical origin. Keep the existing coordinate system. The clocks can be independent even when files have identical timestamps. Nonfinite samples may be present. If you form segments, break at changes of track, invalid samples, nonincreasing time or unsupported gaps.

### Return a mesh

Return `vertices_mm, triangles`. Use real, finite XYZ coordinates in millimetres with shape (N, 3) and a nonempty integer array of zero-based vertex indices with shape (M, 3). For a MATLAB face table, subtract one before returning the indices. For a voxel grid, convert voxel positions back to XYZ millimetres using the original spacing, axis order and origin. The app checks dimensions, finiteness, index bounds and degenerate triangles. Check physical alignment and scientific accuracy independently.

If your method cannot produce a valid surface, raise `ValueError` with a useful message. Open **Show details** in the launcher for the error. A failed method never silently switches to Jerman.

## Outputs and repeatability

- Each new run records the selected file name, API version and SHA-256 digest of the entry file in `run.json`. The worker checks the file again before running it. Keep dependencies, external models and their versions with your project. Only the entry file is pinned.
- ULMvis writes `outputs/custom/vessel_surface.vtp` and a completion report at `outputs/custom/run.json`. The report includes the input identities, calibration and mesh counts. The built-in Jerman outputs remain under `outputs/jerman/`. Only verified inputs and playback caches may be shared between methods.
- Reopening a completed run needs no plug-in. If the reconstruction stage is unfinished, **Continue** requires the original file and digest. Start a new run to use a different revision.
- Version 1 accepts a surface. A volume or centreline method must create its surface inside the adapter. Without a native branch graph, **Branch colours** uses the viewer's local direction estimate.
