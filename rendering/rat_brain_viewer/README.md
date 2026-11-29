# 3D Microbubble Viewer

An English-language, offline Windows x64 viewer for selected MATLAB microbubble trajectories. The portable package includes Python 3.14.10, Qt and the native renderers.

## Open a selection

1. Extract the complete ZIP to a writable local folder and double-click **START_VIEWER.cmd**.
2. Choose **Add files…** to select individual MATs, or **Add folder…** to list them. Tick the files to play and choose **Open**. Each added batch is sorted by filename. Files can stay on their original drive.
3. Use **MAT files…** at the top of the viewer to change the selection. **Style** offers Side lighting, Microbubble close-up, Vessel focus, Crisp and Original soft light for every supported selection. Vessel focus and Crisp render the optical history, depth layers and microbubbles on Direct3D 11 hardware when available. Vessel focus includes up to 36 frames, and Crisp includes up to 20. Microbubble close-up also runs on Direct3D 11. The header shows the active adapter or CPU fallback.

Double-click **START_CLOSEUP.cmd** to reopen your selected files in **Frame overlay · Microbubble close-up · Flow direction**, with a front view. Each image includes the current heads and up to 27 preceding frames of tracks, including during rotation. The graphics card accumulates the trails and shades and composites the current particles. The CPU orders current heads by depth and supplies the screen tiles for picking and rendering.

The viewer remembers the last selection. Files, order and calibration determine its local cache under `cache\selections`. The portable ZIP contains only the software.

## Track data and calibration

| MAT input | Spatial coordinates | Time |
| --- | --- | --- |
| `SL_linked` trajectories with `centroid_x`, `centroid_y`, `centroid_z` and `frame` | Native XYZ indices. The usual MATLAB index origin is 1. | Integer acquisition frames. The file can declare its recording length, including empty end frames. Otherwise the last observed frame sets its end. |
| `tracks` cell of N × 4 matrices, or a single N × 4 matrix | Columns 1–3 are Z, X, Y in mm. | Column 4 is time in ms. Its origin has the meaning assigned by the exporting software. |

Both classic MAT files and MATLAB v7.3/HDF5 files are supported. The reader recognises numeric metadata at the top level or in `calibration`, `metadata` or `ULM`. Centroid spacing can be supplied as `spacing_um`, `voxel_size_um` or `unit_um` with one value or three XYZ values. Optional `origin_mm`, `frame_base` and `coordinate_base` specify the physical origin and index conventions. Time can be supplied as `frame_ms`, `frame_interval_ms`, `frame_rate_hz`, `source_hz` or `fps`. For physical tracks, the temporal entry in `ULM.scale` is in seconds. `n_frames` and `numberOfFramesProcessed` can supply the length of a centroid recording.

If centroid calibration is missing, enter the spacing and frame interval in the selector. Each file keeps its own available metadata. To replace a supplied value, select **Use these entries even when the file supplies calibration**. Physical tracks keep their millimetre coordinates. A verified original `rat_brain_250225` file has a per-file preset of 400 Hz and the original project's conditional 9 µm spacing. Any subset of those files works.

## View, colour and playback

The brightness grid and reference box are built once per selection. The grid covers every source position in physical XYZ coordinates. Its spacing uses calibration and the extent of the selected tracks. The brightness scale comes from density in occupied voxels. The close-up is centred on a dense region. Its axis follows the dominant unsigned direction of track displacement. Gold and blue indicate opposite signs along that selection's axis. When comparing directions between selections, check the reference axes in `scene.json`.

**File order** plays recordings in the listed order with their individual lengths and rates. Elapsed playback time excludes unknown gaps between files. **Frame overlay** aligns within-file frame numbers. When rates differ, equal numbers can represent different elapsed times. **Track speed** colours each displayed run by the median speed calculated from its source 3D positions and time differences.

Centroid frames preserve measured positions. Slow playback interpolates between consecutive positions of the same track and stops at a gap or file boundary. Timestamped physical tracks keep their time origins in the cache metadata. For off-grid observations, the viewer samples the recorded path on a display clock and splits intervals longer than two display steps. When the file omits a display interval, the median positive within-track sample spacing supplies one. For track-relative times, establishing simultaneity across tracks requires a shared acquisition clock.

Drag to rotate, scroll to zoom, Shift-drag to pan and click a bubble to focus. Space toggles playback, the arrow keys step one frame, and F11 toggles full screen. Defaults are File order, Original soft light and Track speed.

## Rebuild the portable Windows release

Use standard x64 CPython 3.14 with pip and an x64 Native Tools Command Prompt for Visual Studio with the Windows SDK. From this viewer directory, run the following command using two new local output paths.

~~~bat
py -3.14 build_windows.py D:\build\RatBrainViewer --zip D:\build\MicrobubbleViewer_SelectedMAT_Py314.zip
~~~

The script compiles the five native libraries, checks the official CPython 3.14.10 embeddable distribution and installs the pinned Windows wheels after checking their SHA-256 digests. Building requires internet access. The resulting viewer runs offline.

## Run the checked-out source

Copy the extracted release's `runtime` folder beside this README. Copy `raw_reader.dll`, `particle_d3d11.dll`, `soft_d3d11.dll`, `bead_d3d11.dll` and `layer_d3d11.dll` from the release's `app` folder into this checkout's `app` folder. Launch **START_VIEWER.cmd** here to run this checkout's Python code and shaders with the bundled runtime.

To rebuild the five DLLs from their included C++ sources, open an **x64 Native Tools Command Prompt for Visual Studio** with the Windows SDK installed. From this viewer directory run the following commands.

```bat
cl /nologo /EHsc /std:c++17 /O2 /MT /LD app\raw_reader.cpp /Fe:app\raw_reader.dll
cl /nologo /EHsc /std:c++17 /O2 /MT /LD app\particle_d3d11.cpp /Fe:app\particle_d3d11.dll /link d3d11.lib dxgi.lib d3dcompiler.lib
cl /nologo /EHsc /std:c++17 /O2 /MT /LD app\soft_d3d11.cpp /Fe:app\soft_d3d11.dll /link d3d11.lib dxgi.lib d3dcompiler.lib
cl /nologo /EHsc /std:c++17 /O2 /MT /LD app\bead_d3d11.cpp /Fe:app\bead_d3d11.dll /link d3d11.lib dxgi.lib d3dcompiler.lib
cl /nologo /EHsc /std:c++17 /O2 /MT /LD app\layer_d3d11.cpp /Fe:app\layer_d3d11.dll /link d3d11.lib dxgi.lib d3dcompiler.lib
```

With the runtime in place, inspect your MAT metadata or prepare a selection without opening a window.

~~~bat
START_VIEWER.cmd --check-data --files "D:\data\run1.mat" "D:\data\run3.mat"
START_VIEWER.cmd --prepare-only --files "D:\data\run1.mat" "D:\data\run3.mat"
~~~

To verify interpolation after preparation, pass the scene directory printed by the second command. The regression tests cover calibration, multi-file playback, GPU rendering against the CPU reference, and CPU fallback.

~~~bat
runtime\python.exe -B app\motion_check.py "D:\path\to\the\printed\scene"
runtime\python.exe -B -m unittest discover -s tests
~~~
