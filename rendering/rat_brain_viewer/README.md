# Rat Brain Microbubble Viewer

An English-language Windows viewer for the measured 3D microbubble tracks in the `rat_brain_250225` acquisition. Rotate the brain, focus on a vessel and slow playback to follow an individual track.

## Run on Windows

1. Download **RatBrainViewer_Windows_x64_EN_Interpolated_Py314.zip** from the [viewer release](https://github.com/WenyuQu/Visualization-project/releases/tag/rat-brain-viewer-2026.11.28-py314).
2. Extract the whole ZIP to a writable local folder and double-click **START_VIEWER.cmd**. Windows 10 or 11 x64 is supported. CPython 3.14.10 (64-bit), Qt and the native renderers are included. The launcher always uses the bundled Python.
3. Select the existing **rat_brain_250225** folder or its **SL_link_vmax150** subfolder. The latter contains all 168 original `SL_link_*.mat` files. Data can stay on its current local drive. For automatic discovery, put that subfolder at `data\rat_brain_250225\SL_link_vmax150` beside the launcher.

Allow about 3 GB for the extracted software and its playback cache, in addition to the input data. The first run verifies the inputs and builds the cache locally. Subsequent runs reuse it. This version expects the file set identified by `app/dataset_spec.json`.

## Follow a bubble

Choose **File order** and **0.025×** playback speed. Each 2.5 ms interval between consecutive observations of the same track is displayed in six steps. The five intermediate positions are linear estimates in 3D. Interpolation stops at missing frames, track ends and acquisition boundaries. Pause or use the arrow keys to inspect the original measured frames.

Each file contains 400 frames at 400 Hz. **File order** plays the 168 one-second recordings in sequence and excludes the unknown gaps between files. **Frame overlay** superimposes observations with the same within-file frame number across recordings.

The startup settings are **File order**, **Original soft light** and **Track speed**. Track speed colours each track by its median 3D step speed. The spatial conversion assumes 9 µm per native coordinate unit. Select **Flow direction** for gold along the reference axis, blue against it and lilac for uncertain direction.

Drag to rotate, scroll to zoom, Shift-drag to pan and click a bubble to focus. Space toggles playback and F11 toggles full screen. Direct3D 11 accelerates rendering on compatible hardware. Original soft light also supports CPU rendering.

## Rebuild the portable Windows release

Use standard x64 CPython 3.14 with pip and an x64 Native Tools Command Prompt for Visual Studio with the Windows SDK. From this viewer directory, run the following command using two new local output paths.

~~~bat
py -3.14 build_windows.py D:\build\RatBrainViewer --zip D:\build\RatBrainViewer_Windows_x64_EN_Interpolated_Py314.zip
~~~

The script compiles the three native libraries, checks the official CPython 3.14.10 embeddable distribution and installs the pinned Windows wheels after checking their SHA-256 digests. Building requires internet access. The resulting viewer runs offline.

## Run the checked-out source

Copy the extracted release's `runtime` folder beside this README. Copy `raw_reader.dll`, `particle_d3d11.dll` and `soft_d3d11.dll` from the release's `app` folder into this checkout's `app` folder. Launch **START_VIEWER.cmd** here to run this checkout's Python code and shaders with the bundled runtime.

To rebuild the three DLLs from their included C++ sources, open an **x64 Native Tools Command Prompt for Visual Studio** with the Windows SDK installed. From this viewer directory run the following commands.

```bat
cl /nologo /EHsc /std:c++17 /O2 /MT /LD app\raw_reader.cpp /Fe:app\raw_reader.dll
cl /nologo /EHsc /std:c++17 /O2 /MT /LD app\particle_d3d11.cpp /Fe:app\particle_d3d11.dll /link d3d11.lib dxgi.lib d3dcompiler.lib
cl /nologo /EHsc /std:c++17 /O2 /MT /LD app\soft_d3d11.cpp /Fe:app\soft_d3d11.dll /link d3d11.lib dxgi.lib d3dcompiler.lib
```

With the runtime in place, check track boundaries without data, then verify names and sizes against your data folder. After the first full preparation, the third command checks every interpolated midpoint against its measured endpoints.

```bat
runtime\python.exe -B -c "from motion_check import check_boundaries; check_boundaries()"
START_VIEWER.cmd --check-data --data "D:\data\rat_brain_250225\SL_link_vmax150"
runtime\python.exe -B app\motion_check.py cache\rat_brain_250225
```
