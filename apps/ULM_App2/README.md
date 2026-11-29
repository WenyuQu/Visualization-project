# ULM App 2 for Windows

Download `ULM_App2.zip` from the [Windows release](https://github.com/WenyuQu/Visualization-project/releases/tag/ulm-app2-windows-2026.11.29). Extract the entire archive into a short, writable local path and double-click `ULM App.exe`.

## Open a run

Use **Add files** or **Add folder** to choose track files. **Render only** prepares the measured microbubbles. Vessel reconstruction can take hours in this version. Choose **Reconstruct and render** when you need the vessel surface. To revisit an existing run, select it under **Previous runs** and click **Open viewer**.

The viewer opens with **Frame overlay** and **Flow direction**. Left-click a vessel to set the focus depth. Right-click a microbubble to select its track. **Export film** defaults to 0.05× bubble playback and 30 fps. At that speed, one second of video represents 50 ms of bubble motion.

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

The Jerman source package includes its own checksums and the bundled VesselVio license.
