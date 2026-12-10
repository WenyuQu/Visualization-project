# ULM App 1.5 for Windows

[Download the Windows app and guide](https://github.com/WenyuQu/Visualization-project/releases/download/ULM_App1.5/ULM_App1.5.zip) · [Read the English user guide](https://github.com/WenyuQu/Visualization-project/releases/download/ULM_App1.5/ULM_App1.5_User_Guide.pdf) · [Release notes](https://github.com/WenyuQu/Visualization-project/releases/tag/ULM_App1.5)

Extract the entire ZIP to a short, writable local path on Windows 10 or 11 (x64). Open **ULM App.exe**. Both Python environments, the native libraries and the nine-page PDF are included. GitHub's automatic source archives omit these runtime files.

## Start or reopen a run

Choose **Change workspace…** to reuse an existing workspace. Select a completed run under **Previous runs** and click **Open viewer**. For new data, add MAT files and check the fallback spacing and frame interval. **Render only** prepares measured bubbles. **Reconstruct and render** also builds a vessel surface, initially hidden in the viewer.

Press **F1** or click **Quick guide** in the launcher, 3D viewer or film editor. Each tour points to the relevant controls. Its **PDF guide** button opens the manual beside the executable.

## Inspect motion

- Playback starts at **0.025×** in Frame overlay. This combines matching frame numbers across acquisitions. Choose File order for sequential playback.
- Left-drag to rotate, middle-drag to pan and scroll to zoom. Right-click a bubble to inspect its track. In parallel views, left-click to set focus.
- **Spectral flow** uses perspective, fading dots and track speed colours on first selection. Click focus is disabled in this style. The scale bar applies at the camera target depth.
- **View bookmarks** restore the camera and applicable focus while keeping the current style, colour and time. For a fixed image, save a screenshot.

## Export a film

Choose **Fixed view**, **Orbit**, **Move** or **Auto tour**. Set the camera timing independently of bubble motion. Auto tour opens on the ending. Use **Start** for the first frame, **Next target** to inspect alternatives or **To** for a manual choice.

New films start at **source frame 50**, **0.025×**, **60 fps**, **1080p** and **Quality 8**. Shorter acquisitions start on their last frame. The default 15-second tour produces 900 output frames. Some players cannot open Quality 10 lossless H.264.

Auto tour checks the closing frames for a visible branch, then a continuous vessel segment. If neither qualifies, choose a manual view or change the timing. A candidate describes visual structure and cannot confirm anatomical connectivity. A matching camera report accompanies each Auto tour MP4. See [the selection algorithm](AUTO_TOUR.md) and [portable instructions](README.txt).

## Source and tests

This directory mirrors the portable app's code, tests and configuration. This README uses release links so they work on GitHub. The app inside the ZIP links to the bundled local manual. The root of the wider repository contains a separate development tree.

For development, use the matching portable folder as the runtime. To test a checkout on Windows, use Python 3.14 with the viewer and test dependencies, and copy the native DLLs from the release's `rendering/rat_brain_viewer/app` into the same relative directory. The Spectral flow tests exercise Direct3D, including its software adapter. Run the following from this directory in PowerShell.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m pytest tests -o pythonpath=src
```

For offline help in a checkout, save the separate PDF in this directory as `ULM App 1.5 User Guide.pdf`. The PDF, launcher executable, compiled libraries and runtime environments are distributed as release assets. User workspaces and experimental recordings are excluded.

## Verify the Windows download

```powershell
Get-FileHash .\ULM_App1.5.zip -Algorithm SHA256
```

Expected SHA-256 is `abf7b7124eafc89a210441411157f2b2735f1b5652c5beb40e70f351bba5676d`.

[Earlier Windows release](https://github.com/WenyuQu/Visualization-project/releases/tag/ULM_App1.1.1)
