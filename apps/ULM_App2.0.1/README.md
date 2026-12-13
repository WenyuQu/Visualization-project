# ULM App 2.0.1 for Windows

[Windows x64 ZIP](https://github.com/WenyuQu/Visualization-project/releases/download/ULM_App2.0.1/ULM_App2.0.1.zip) · [English user guide](https://github.com/WenyuQu/Visualization-project/releases/download/ULM_App2.0.1/ULM_App2.0.1_User_Guide.pdf) · [Release notes](https://github.com/WenyuQu/Visualization-project/releases/tag/ULM_App2.0.1)

For a ready-to-run copy, download **ULM_App2.0.1.zip**. GitHub's automatic source archives omit the executable, bundled runtimes and native libraries. The English PDF is included in the Windows ZIP and is also available separately.

In **Cinematic macro**, the renderer sorts current positions and dotted trails together by camera depth. Turn the view around to see which branch is closer. With focus cleared, transparent particles still let some of the opposite branch show through. Left-click to focus on a visible point. Right-click a current bubble to inspect its track outside measurement mode.

## Open a recording

Extract the entire Windows x64 archive to a short, writable local folder. Double-click **ULM App.exe** or start **START_ULM_APP.cmd**. The Python runtime, renderer and reconstruction dependencies are included. Keep the files together. Each window offers a guide the first time you use it. Press **F1** or choose **Quick guide** for the detailed walkthrough. For a reference, open the [illustrated guide](https://github.com/WenyuQu/Visualization-project/releases/download/ULM_App2.0.1/ULM_App2.0.1_User_Guide.pdf).

- For an existing result, choose **Change workspace…**, select the folder containing **runs** and open a completed run under **Previous runs**. The launcher also offers **Project → Use previous ULM_App2 workspace** if it finds the neighbouring installation. This opens the existing workspace in place. It does not copy the data.
- For new data, use **Add files** or **Add folder** under **Track data**. Check the track format, file order, spacing and frame interval. The SL_link settings fill missing calibration values. Choose a **Reconstruction** method for 3D surfaces. Use **Render only** for [planar tracks](PLANAR.md) or to explore 3D observations. Use **Reconstruct and render** for an additional 3D vessel surface.
- **Previous runs** is below **Track data** on the left. Double-click a completed run to reopen it. Select an unfinished run and choose **Continue**. Follow **Progress** on the right and use **Show details** to open the log.
- In the 3D viewer, drag to rotate and scroll to zoom. Press **Space** to pause. Turn on **Reconstructed vessels** to reveal **Opacity** when a surface is available. Use **Tools** for track analysis, measurements, comparisons and projects.
- The portable archive includes an empty workspace. Keep the original MAT files and your workspace on local storage. A project depends on its completed caches. Deleting a run's caches can prevent the project from opening.

## Research controls

| Action | Keyboard or menu | What to check |
| --- | --- | --- |
| Revisit a view | Alt+Left / Alt+Right | Navigate through camera changes. The lower-left XYZ arrows follow the camera. Click an arrow or letter for the positive view. Right-click for the opposite view. |
| Inspect a frame | Hold V | Pause to see cached positions without a trail, interpolation or surface. Release V to return. Acquisition preprocessing may already be present in the input. |
| Inspect a track | Right-click a bubble outside measurement mode | The inspector opens beside the selection. Choose **Don't show again on right-click** to keep selection without the pop-up. Press **I** to inspect a selected track manually. Restore automatic opening under **Tools → Open inspector on right-click**. |
| Follow a frame | Ctrl+2 in 3D | Inspect the current recorded frame in three [linked sections](DIRECTION_MAPS.md). Click a dot to locate the sample in 3D. |
| Count tracks | **Direction map…** on the toolbar | Generate an [accumulated map](DIRECTION_MAPS.md) across frames. Click a bin, choose **Locate in viewer** and pick a contributing track. |
| Measure | **Measure distance**, then right-click A and B | Add pairs or use Ctrl+M to manage and export [measurements](MEASUREMENT.md). **Clear all measurements** removes every line and any pending point. Ctrl+Z restores the set. |
| Compare | Ctrl+Shift+C | Link two windows in time and space while keeping their display settings separate. Use compatible runs to compare reconstructions. |
| Save or reopen | Ctrl+S / Ctrl+O | Save a .ulm.json project. Restore from the launcher or a matching viewer. The image opens paused. |
| Save an image | **Save image…** or Ctrl+E | Press Enter for a quick PNG or choose a figure preset. |
| Save a movie | **Export film…** in 3D or **Export clip…** in 2D | Choose a destination and follow the progress dialog. |

The **Tools** menu groups the research and project commands. The status strip reports the current display. Hover over it for the full text. In a parallel 3D view, click a vessel to focus. Esc leaves measurement mode first if active. When back in the viewer, Esc clears the focus and depth slice while keeping the camera fixed.

## Projects, figures and movies

A **View bookmark** stores the 3D camera and focus. A **project** also records the recording and surface identities, timeline position, display settings, recent views, selected track, completed lines, notes, map and film settings, and an active comparison. Restore with the corresponding completed run or both runs in the same workspace. The viewer verifies cache and surface fingerprints. Keep independent backups of your data. Projects do not contain the original measurements or mesh files.

- Click **Save image…** or press **Ctrl+E**. The viewer holds the frame while you choose a file. Keep **Current view** and press Enter to save a PNG with the visible overlays. This preset saves only the image. Select **TIFF** if needed.
- To prepare a figure, choose **Scientific**, **Presentation** or **Clean** in the same window. Choose the size, print density and background. Keep **current aspect** to retain the framing. Clear **Save project beside the image** if you only need the PNG or TIFF. The optional .ulm.json file lets you reopen the scene using the same run cache.
- **Scientific** adds a ruler, legend and visible measurements. **Presentation** retains the ruler. **Clean** omits these labels. **Native** keeps the rendered background. White and transparent colour keys can remove a flat background only. Check blended edges at full resolution. DPI metadata sets print size. Pixel dimensions determine image detail.
- When a slice is active, the publication renderer clips a visible reconstruction to that slab. Use **Save image → Current view** for the live overlay. Perspective lengths apply at the target depth.
- In 3D, choose **Export film…**, review the preview and select **Export MP4**. In 2D, choose **Export clip…** and set the duration. Choose a file, then wait for rendering to finish or use **Cancel**. The viewer is occupied during export.

## Reconstruction and comparison

In the launcher, choose **Project → Reconstruction plug-ins…** to inspect, install and enable a trusted local method. The [plug-in guide](reconstruction/plugins/README.md) includes an example. The syntax and entry-point checks do not establish trust. An installed method executes with your Windows account permissions when selected. The built-in Jerman method remains available.

Select inputs, confirm calibration and enter a new run name. Choose **Project → Batch processing…** to process one run per file, or process the same 3D selection with Jerman and each enabled method. Review the proposed jobs before starting. Jobs run sequentially. A failure or cancellation stops the remaining queue.

Open a result, press Ctrl+Shift+C and select another reconstruction of the same observations. With two compatible surfaces, **Tools → Compare surface geometry…** samples 10,000 points by triangle area in each direction with seed 201. The report gives distances to the nearest triangle of the other surface, in millimetres, with the median and 95th percentile. Save the JSON record with its input hashes. A small difference between methods does not establish accuracy. Two independently acquired datasets require external registration and are outside this comparison.

## Explore the 3D view

**Tools → Coordinate axes** toggles the orientation guide above the scale bar. X is red, Y is green and Z is blue. When an axis points nearly straight at the camera, a dot marks the positive direction coming towards you. A cross marks the direction going away. If two arrows overlap, use the separate letters to choose an axis. These controls rotate the view around the current target without changing the flow reference. They stay out of screenshots, figures and films.

The 3D viewer opens at **0.025×** playback speed with the vessel surface hidden. If the run includes a reconstruction, tick **Reconstructed vessels** to show it and adjust **Opacity**.

### Cinematic macro and branch colours

For a close-up, select Style > Cinematic macro, zoom in and left-click a vessel to bring it into focus. The camera stays in place. Dots show current microbubbles and up to 27 earlier positions. The foreground, focus plane and background all render at the resolution of the view or exported frame. With no focus selected, all depths stay sharp as you rotate or zoom. After a click, dots near the focus plane stay sharp. Dots farther in front or behind spread into softer spots. The effect increases as you zoom in and fades in a wide view. It applies to live playback, saved screenshots and exported films. The blur is a display effect and has no relationship to localization uncertainty. Trail dots are smaller than the current bubble as you zoom in. Zooming alone keeps foreground vessels visible. Depth slice separately limits the depth range. Dot size does not measure vessel diameter. This style uses Direct3D 11 on Windows, with WARP as a software option.

In Cinematic macro, Flow direction uses gold for motion along the reference axis, blue for motion against it and lilac for uncertain directions. Zoom and focus preserve these colours with Branch colours on or off. Select Track speed separately to colour by speed.

In Cinematic macro, a left click also fades bubbles in front of the selected spot. The clear area follows that spot as you rotate, pan or zoom. A nearby centreline guides its shape when a matching reconstruction is available. Render only uses a round area. Click another vessel to refocus. Press Esc to remove the foreground cutaway, blur and depth fading. This also turns off Depth slice, including the slice enabled by Gold/blue close-up. The camera angle, zoom and framing stay in place. If measuring, press Esc once to leave measurement mode first. Bookmarks and Current view in Export film preserve your focus choice. Automatic shots use their own focus targets.

This display effect can hide real foreground tracks. It leaves the recorded positions and the optional vessel surface unchanged. Reset focus and turn off Depth slice to inspect the full volume.

Select Colour > Flow direction and tick Branch colours to give tracks on a supported branch a common gold or blue hue. The box starts unchecked. Clear it to see the original track directions. Track speed hides the box and ignores grouping. Switching back to Flow direction restores the last setting in that window. The first use computes the colours once for the open recording. You can combine this option with any of the seven 3D styles. Save image > Current view captures the current look. Export film starts with your selections and lets you change them independently.

The legend indicates how colours were assigned. Branch consensus uses a matching reconstruction and requires agreement between two groups of acquisitions. Local 3D consensus uses nearby trajectories when reliable branch labels are unavailable, including Render only. Ambiguous tracks retain their individual hues. Original track hues means there was too little agreement to apply a shared colour.

A shared hue can hide opposing flow. It does not identify arteries or veins. To check an individual track, clear Branch colours under Flow direction and right-click the bubble. Track speed, measurements and direction maps use the recorded data.

### Spectral flow

In the run viewer, choose Style > Spectral flow for fine dots on a dark background. Brighter dots mark current positions. The trail fades over up to 27 earlier frames. Spectral flow starts with Track speed unless Branch colours is active under Flow direction. Cyan and blue indicate slower tracks, violet and pink mark intermediate speeds, and orange and gold mark faster tracks. The scale shows median 3D track speed in mm/s and saturates at 40. Grey marks tracks without a speed estimate.

Switch Colour to Flow direction for gold and blue. The viewer remembers the colour choice for Spectral flow separately during the session. Switching styles keeps the playback frame. Dot size and brightness help separate overlapping tracks and do not measure vessel diameter. Save image and Export film use the selected style.

Spectral flow uses a 50° vertical perspective view. Scroll or drag with the right button to move the camera closer or farther away. Nearby dots grow faster than distant ones. Very large foreground dots have a soft size limit. The two Full view presets leave room for the nearest vessels. Gold/blue close-up keeps its original branch centre and opens with Depth slice enabled.

In Spectral flow, drag with the left button to rotate. A left click has no effect. Depth slice stays centred on the rotation point. Turn it off to see the full depth. Outside measurement mode, right-click a bubble to inspect its track. The other six styles retain parallel projection and left-click focus.

Gold/blue close-up returns to the original branch view for the full 168-file rat-brain recording. Other selections keep their own reference view. Auto tour can choose a separate ending or use a selected view.

The portable run viewer keeps the full image and measured trail while you rotate, pan or zoom. Right-click to select a bubble, or to mark A and B when measuring. Left-click focus is available in all styles except Spectral flow. Camera damping and GPU texture sharing need no new controls. The viewer can transfer the same image through system memory on drivers without graphics sharing.

### Save and restore views

Use **View bookmarks** in the right sidebar to compare the same vessel across styles. Frame the vessel, choose **Save current view…** and give it a name. Switch to any **Style**, then double-click the bookmark or choose **Restore view**. Pause first if you want to compare the same instant.

- A bookmark saves the camera target, direction, rotation and zoom. It also saves a manual focus point when available. Restoring leaves the current style, colours, timeline, playback, selected track, lighting, depth slice settings, vessel display and scale bar as you set them.
- **Spectral flow** uses perspective and keeps manual focus disabled. Other styles use parallel projection and restore the saved focus, or the centre plane if none was saved. When you switch projections, the target and the scale at its depth stay aligned. Objects nearer or farther away can look different.
- A different window shape changes the horizontal crop. The vertical field stays fixed. The bookmark shows the original viewport size. Use **Save image → Current view** to keep a copy of the live image.
- **Update** replaces a saved camera and focus. **Rename** changes the label. **Delete** removes only that bookmark. Collapse and reopen the section to see changes made in another window.
- Each run keeps its bookmarks locally in `view_bookmarks.json` in the exports folder. Older bookmarks still work. The viewer reads their camera and focus and ignores their other settings. Opening a bookmark leaves the file unchanged.

### Read the scale bar

**Scale bar** is on by default. The lower-left ruler follows zoom and uses mm or µm. In parallel projection it applies across depths. In Spectral flow it applies to distances parallel to the image at the camera target plane. Objects closer to the camera appear larger and objects farther away appear smaller. The ruler inherits the recording's spatial calibration.

**Save image → Current view** includes the visible ruler. The film editor starts with the same setting. Toggle **Scale bar** there to change it for the movie.

## Processing and cache reuse

For each MAT file, the app prepares vessel tracks and measured bubbles separately while the file is still in the operating system's read cache. Render only skips vessel work. Up to eight readers can run at once, depending on input size, available memory and CPU capacity. Jerman filtering shares the CPU across overlapping slices and uses one global maximum per scale. No CUDA installation is needed.

Keep a completed run in the same workspace to speed up repeat selections. The app checks input contents and calibration. It can reuse individual acquisitions when only part of the selection changes. An exact repeat can also reuse verified Jerman surfaces and playback arrays. A new custom run always executes its selected algorithm. The app still checks the inputs and prepares visibility. Older runs without verification records may need one fresh pass. The extra per-file caches use local disk space. Delete in Previous runs clears the selected run's caches.

Choose **Reconstruct and render** to include a 3D vessel surface. The default is Wenyu's Jerman method.
Progress bars show each stage. When processing finishes, the viewer plays the measured bubbles using the rat-brain viewer's method. Runs are saved in `<workspace>/runs/` and can be reopened or continued from
**Previous runs**. Select a run and click **Delete** to clear its caches. Original MAT files, exports and final vessel reconstruction results are kept.

### Export a film

Open **Export film** in the 3D viewer. Each new film starts at **0.025× speed, source frame 50 and 60 fps**. You can change all three. The default 15 s Auto tour produces 900 frames at 1080p and Quality 8. Each second of film advances the recording by 25 ms. Quality 10 uses lossless H.264, which some players cannot open.

- Auto tour opens on the ending so you can inspect the chosen vessel. Click Start to see the first frame, Play to preview the motion or drag the timeline. The preview can skip frames during playback. Export writes every frame.
- Under To, Auto tour looks for a visible branch in the current recording, then a continuous vessel segment. Try Next target or pick a manual view, including a bookmark. If no target qualifies, change the timing or choose a view yourself. A branch candidate describes the image and cannot confirm an anatomical connection.
- Fixed view lets you rotate, pan and zoom. Orbit turns around the selected view. Move travels between two views. Save view adds a temporary camera to the lists until you close the editor. Use View bookmarks in the main viewer for lasting views.
- The editor starts with the viewer's style, colour, scale bar and visible vessel layer. You can change the film style, colour and ruler independently. Close the editor to resume the viewer.
- Frame overlay loops. File order starts in the current file, continues through later files and holds the last frame at the end. Start frame is one-based within the overlay or chosen file. For fewer than 50 frames, the default is the last available frame. Freeze bubbles keeps the recording still while the camera moves.
- Choose **Export MP4** to save the movie. If the name is taken, the app adds a number. Auto tour also saves a matching .camera.json with settings and the final camera. [AUTO_TOUR.md](AUTO_TOUR.md) describes the selection method and its limits.

## Scientific scope, citation and licence

Source synchronization remains unknown, including within one file. Samples may include upstream interpolation. Synthetic motion uses time-independent path `length/duration` speeds, not a measured time-varying physiological field. Support is not anatomy or calibrated confidence. Native Gaussian transparency retains order sensitivity.

Dataset: Chavignon, Heiles, Hingot, Orset, Vivien and Couture (2023), *Deep and complex vascular anatomy in the rat brain described with Ultrasound Localization Microscopy in 3D*, [DOI 10.5281/zenodo.10204813](https://doi.org/10.5281/zenodo.10204813), v1, CC BY 4.0.

**Software licence and publication rights are pending.** No project-wide open-source licence is asserted. Contributor and university/supervisor permissions must be resolved before public release. Raw data, caches, videos, private configurations and historical workspace records are excluded from candidate GitHub files.

## Working from the source snapshot

The app source, shaders and tests here match the Windows release. This page uses links to the release assets. The README inside the ZIP points to the local PDF.

For development on Windows, extract the matching ZIP and use its bundled Python and native libraries. Keep the DLLs beside the corresponding Python modules when testing changes. The shader sources include the camera-depth sorting pass in [macro_order.hlsl](rendering/rat_brain_viewer/app/macro_order.hlsl). The main repository has a separate development tree.

## Verify the Windows download

```powershell
Get-FileHash .\ULM_App2.0.1.zip -Algorithm SHA256
```

Expected SHA-256 is `31bb32cb865cc08a9d620c48a68397de07cd3573a76b636a6c6549c5686ec93d`.

[ULM App 1.5 release](https://github.com/WenyuQu/Visualization-project/releases/tag/ULM_App1.5)
