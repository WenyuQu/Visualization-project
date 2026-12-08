# ULM_App1.1.1 for Windows x64

[Download ULM_App1.1.1.zip](https://github.com/WenyuQu/Visualization-project/releases/download/ULM_App1.1.1/ULM_App1.1.1.zip) from the private project release. Extract the whole folder to a short, writable local path on Windows 10 or 11. Double-click **ULM App.exe**. The portable download includes both Python environments and the native libraries.

## Open or create a run

To continue with an existing workspace, use **Change workspace**, then select a completed entry in **Previous runs** and click **Open viewer**. No conversion is needed.

For a new run, use **Add files** or **Add folder**. Check the fallback spacing and frame interval for files with missing calibration. Choose **Reconstruct and render** to build a vessel surface and prepare measured bubbles. Choose **Render only** to prepare measured bubbles alone.

The viewer starts with **Frame overlay** and **Flow direction**. Left-click to set focus depth, right-click to select a microbubble. **Export film** defaults to 0.05× playback at 30 fps. Some players cannot decode Quality 10 exports.

## Faster imports and reconstruction

The launcher uses up to eight input readers, subject to available memory and CPU capacity. Each reader prepares vessel tracks and measured bubbles while the acquisition is still available in the operating system's file cache. The two paths keep their own observations and calibration. The Jerman filter processes overlapping slices in parallel and combines the curvature maxima across each full scale. No CUDA installation is required.

Keep completed runs in the same workspace to reuse verified acquisitions across selections. Exact repeats can also reuse verified vessel and playback outputs. Earlier versions may require one fresh pass. **Delete** in **Previous runs** removes that run's reusable caches.

## Measured performance

These measurements are from ULM_App1.1. Version 1.1.1 changes the launcher and guide. The computation is unchanged.


One Windows machine processed the same 168 MAT files (96.3 GB) using the portable launcher. Times end when the run is ready to open. Viewer startup and video export are excluded.

| Run | Elapsed |
| --- | ---: |
| Previous local build, full reconstruction | 15 min 11 s |
| ULM_App1.1, fresh full reconstruction | 4 min 37 s |
| ULM_App1.1, identical selection with verified caches | 1 min 05 s |
| ULM_App1.1, fresh Render only | 1 min 51 s |

On this selection the full run was 3.29 times as fast. All eight vessel files and four playback files matched the previous build byte for byte. A smaller independent set of physical trajectories also matched all twelve outputs. These comparisons test software consistency. They do not measure anatomical accuracy. Timings vary with data, storage, memory and processor.

## Source in this folder

| Path | Contents |
| --- | --- |
| `src/ulmvis/app/` | Launcher, first-use tour, run history, cache cleanup and viewer controls |
| `src/ulmvis/measured/` | Playback, film timing and selection of a vessel segment for the closing shot |
| `rendering/rat_brain_viewer/app/` | CPU and Direct3D renderers, shaders and microbubble picking |
| `rendering/refrence_v1/` | Reference V1 rendering resources, using the original directory name |
| `reconstruction/jerman_vesselvio/` | Vessel reconstruction and per-acquisition calibration |

The source paths match the layout inside the ZIP. The release asset includes the Windows launcher, native libraries and both Python environments. For local development with those exact dependencies, edit the corresponding sources in an extracted copy and start the app from that folder.

To rebuild the 48-frame Direct3D layer renderer, open an x64 Native Tools Command Prompt in `rendering/rat_brain_viewer/app` and run the following command.

```bat
cl /nologo /EHsc /std:c++17 /O2 /MT /LD layer_d3d11.cpp /Fe:layer_d3d11_v2.dll /link d3d11.lib dxgi.lib d3dcompiler.lib
```

The [reconstruction guide](reconstruction/jerman_vesselvio/README.md) covers the optional native reader, cache checks and tests. The Jerman checksum list covers the files in the portable distribution, including the compiled reader. The bundled VesselVio license is included.
