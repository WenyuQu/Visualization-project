# ULM App 2.2

Press **F8** to switch between **Standard** and **Lite** in the 3D viewer. Choose Lite if playback or camera movement feels slow. Right-click a bubble to see its full recorded path in white. Close Track Inspector to clear the path and ring.

## Open a recording

Extract the entire Windows x64 archive to a short, writable local folder. Double-click **ULM App.exe** or start **START_ULM_APP.cmd**. The Python runtime, renderer and reconstruction dependencies are included. Keep the files together. Each window offers a guide the first time you use it. Press **F1** or choose **Quick guide** for the detailed walkthrough. Open **ULM App 2.2 User Guide.pdf** beside the launcher or [download the illustrated guide](https://github.com/WenyuQu/Visualization-project/releases/download/ULM_App2.2/ULM_App2.2_User_Guide.pdf).

- For an existing result, choose **Change workspace…**, select the folder containing **runs** and open a completed run under **Previous runs**. The launcher also offers **Project → Use previous ULM_App2 workspace** if it finds the neighbouring installation. This opens the existing workspace in place. It does not copy the data.
- For new data, use **Add files** or **Add folder** under **Track data**. Check the track format, file order, spacing and frame interval. The SL_link settings fill missing calibration values. Choose a **Reconstruction** method for 3D surfaces. Use **Render only** for [planar tracks](PLANAR.md) or to explore 3D observations. Use **Reconstruct and render** for an additional 3D vessel surface.
- **Previous runs** is below **Track data** on the left. Double-click a completed run to reopen it. Select an unfinished run and choose **Continue**. Follow **Progress** on the right and use **Show details** to open the log.
- In the 3D viewer, drag to rotate and scroll to zoom. Press **Space** to pause. Turn on **Reconstructed vessels** to reveal **Opacity** when a surface is available. Use **Tools** for track analysis, measurements, comparisons and projects.
- The portable archive includes an empty workspace. Keep the original MAT files and your workspace on local storage. A project depends on its completed caches. Deleting a run's caches can prevent the project from opening.

### Opening the 3D viewer

The launcher prepares graphics libraries and playback calculations in the background. The **Opening viewer** dialog shows the current step and elapsed time. You can cancel during the first three steps. The launcher checks the saved recording on every open. Leave the launcher running to reuse the loaded libraries.

**Reconstructed vessels** starts hidden. The first time you show the surface or compare its geometry, the viewer reads the mesh and prepares the lighting. The first display can take a moment. Hiding and showing the surface again reuses it in that window.

If opening is slow, select **Show folder** for the run. The latest `viewer_` session in `outputs/ulmvis/exports` contains `startup.json` with local timing information. The milestones are elapsed milliseconds. Library preparation can run before the click and overlap other work.

## Verify the desktop app

Run this command in PowerShell from the extracted app folder. It uses both bundled Python 3.14.10 environments. The offline tests use temporary synthetic recordings and need no clinical files, external services or separate Python installation.

```powershell
.\runtime\python.exe -I -B -X utf8 run_tests.py
```

The local Windows x64 baseline for this revision is 27 worker tests and 352 desktop tests. Check both summaries. The reconstruction tests must report **OK** and the desktop suite must report **passed** with no failures. The command returns a nonzero exit code if either suite fails. The integration test first imports a deliberately invalid MAT file, then reconstructs a small synthetic branch. It checks 96 tracks, 9,120 positions, 95 frames and 2 ms per frame. Each trajectory contributes at most one vote to each voxel it visits. Tests cover repeated observations, independent trajectories and gaps.

To explore the same example, create a new file using the command below. Open the app, choose **Add files**, select **branch-demo.mat**, then choose **Reconstruct and render**. Turn on **Reconstructed vessels** when the viewer opens. The generator refuses to overwrite an existing file.

```powershell
.\runtime\python.exe -I -B .\reconstruction\jerman_vesselvio\examples\make_demo.py .\branch-demo.mat
```

## Recover from an error

- **Import** accepts 1–168 checked MAT files per run. Extra files stay unchecked. For 3D input, supply physical tracks in `[z_mm, x_mm, y_mm, time_ms]` order with increasing times per track, or `SL_linked` centroids with frame indices. Jerman reconstruction of linked data also needs the tracker state `x_upd`. See **Show details** for the file and, when available, the one-based track and point. Correct the source in a separate file and start a new run. The app may use hard links, so never edit the linked files inside a run.
- **Interrupted processing** keeps completed stages. Select **Continue** after restoring disk space or access. If reconstruction fails and you only need the observations, use a new run name and choose **Render only**.
- **Missing or damaged surface** offers **Retry** after you restore the mesh. **Ignore** opens just the measured bubbles. A damaged playback cache needs its original files restored or a new run. Keep the original acquisition files.
- **Graphics** can use Windows software rasterisation when a supported hardware path fails. Cinematic retries a lost device once, keeping the frame dimensions. If neither backend works, select another style and check the graphics driver.
- **Export** requires a writable destination and an unused filename. Close any application locking the target file or choose another folder. For memory limits, try fewer files or a smaller export.

## Research controls

| Action | Keyboard or menu | What to check |
| --- | --- | --- |
| Revisit a view | Alt+Left / Alt+Right | Navigate through camera changes. The lower-left XYZ arrows follow the camera. Click an arrow or letter for the positive view. Right-click for the opposite view. |
| Inspect a frame | Hold V | Pause to see cached positions without a trail, interpolation or surface. Release V to return. Acquisition preprocessing may already be present in the input. |
| Inspect a track | Right-click a bubble outside measurement mode | In 3D, the entire recorded track appears in white. The inspector opens beside the selection. In 3D, closing Track Inspector with **Done**, **×** or **Esc** clears the path and ring. **Locate sample** keeps the selected track visible. Choose **Don't show again on right-click** to keep selection without the pop-up. Press **I** to inspect a selected track manually. Restore automatic opening under **Tools → Open inspector on right-click**. |
| Trace one bubble in 3D | **Track bubble → Clear selection** removes the path | A white ring follows the current position. The white line connects consecutive measurements, including those before and after the current frame. Isolated observations appear as dots. Select another bubble to replace the path. |
| Follow a frame | Ctrl+2 in 3D | Inspect the current recorded frame in three [linked sections](DIRECTION_MAPS.md). Click a dot to locate the sample in 3D. |
| Count tracks | **Direction map…** on the toolbar | Generate an [accumulated map](DIRECTION_MAPS.md) across frames. Click a bin, choose **Locate in viewer** and pick a contributing track. |
| Measure | **Measure distance**, then click A and B anywhere | The 3D viewer measures **2D · Projected distance** by default. **Flow** switches to orthographic for measurement. Esc restores perspective. Ctrl+M manages and exports [measurements](MEASUREMENT.md). Ctrl+Z undoes a change. |
| Compare | Ctrl+Shift+C | Link two windows in time and space while keeping their display settings separate. Use compatible runs to compare reconstructions. |
| Save or reopen | Ctrl+S / Ctrl+O | Save a .ulm.json project. Restore from the launcher or a matching viewer. The image opens paused. |
| Save an image | **Save image…** or Ctrl+E | Press Enter for a quick PNG or choose a figure preset. |
| Save a movie | **Export film…** in 3D or **Export clip…** in 2D | Choose a destination and follow the progress dialog. |

The **Tools** menu groups the research and project commands. The status strip reports the current display. Hover over it for the full text. Outside measurement mode, click a vessel to focus in any style except Flow. Esc leaves measurement mode first if active. When back in the viewer, Esc clears the focus and depth slice while keeping the camera fixed.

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

Use the menu beside **Timeline** or press **F8** to switch between **Standard** and **Lite** in this window. Press **Space** first to compare the same instant. New windows start in Standard.

Lite keeps the current bubbles and uses at most eight earlier frames for the dotted trails. It fits the bubble preview inside 1920 × 1080 and adapts the refresh rate to the active display and recent render times. Faster devices can update at the display refresh rate. When a frame takes longer, the viewer skips intermediate redraws and follows the selected playback clock. The same quality settings apply while dragging and at rest. Unused style resources are released.

The five styles reuse a Direct3D device within each viewer window. Standard keeps recently used renderers while the graphics memory budget allows. Lite releases inactive textures and histories when switching renderers. Clear and Vessels share one set of buffers. Neither mode reduces its resolution or trail settings during a switch.

After the first image, a CPU worker prepares the Cinematic lighting field and the initial Flow framing. The first visit may take longer with an empty compiler cache or limited memory. The lighting field is private to the current recording. When the ruler is active, changing styles preserves the orthographic camera.

The optional Windows library `styles_d3d11.dll` contains precompiled shaders. To rebuild, run `rendering/rat_brain_viewer/app/build_styles.cmd` from an empty local directory in an x64 Native Tools command prompt. Copy the resulting DLL beside the script after closing the viewer. Modified shader sources compile on demand. The original individual DLLs remain available if the shared library cannot load.

Clear and Vessels project visible bubbles in parallel. On software rendering, their background lighting uses a coarser grid while the resolved dots keep their preview resolution. Cinematic computes surface lighting in parallel and skips two transparent layers when focus is cleared. Its software preview can exclude off-screen dots before sorting zoomed or sliced views by depth. The included v4 renderer enables these macro optimisations. The v3 renderer remains a fallback. Trails may look thinner. The time scale, file selection, physical measurements and reconstruction stay the same.

The selected 3D path stays visible during playback, rotation and zoom, including in Lite mode. It uses the same samples as Track Inspector. Gaps stay open. The ring disappears outside the track’s time range. Depth slice clips the line. Holding **V** or switching to a different acquisition in File order hides it temporarily. Turn off Depth slice and choose Frame overlay to see the whole path.

**Current view** captures the displayed preview, including the selected path. Figures and films use the original style settings and the requested output size. Switch back to Standard to inspect the full trail history.

**Tools → Coordinate axes** toggles the orientation guide above the scale bar. X is red, Y is green and Z is blue. When an axis points nearly straight at the camera, a dot marks the positive direction coming towards you. A cross marks the direction going away. If two arrows overlap, use the separate letters to choose an axis. These controls rotate the view around the current target without changing the flow reference. They stay out of screenshots, figures and films.

The 3D viewer opens at **0.025×** playback speed with the vessel surface hidden. If the run includes a reconstruction, tick **Reconstructed vessels** to show it and adjust **Opacity**.

### Cinematic and branch colours

For a close-up, select Style > Cinematic, zoom in and left-click a vessel to bring it into focus. The camera stays in place. Dots show current microbubbles and up to 27 earlier positions. The foreground, focus plane and background all render at the resolution of the view or exported frame. With no focus selected, all depths stay sharp as you rotate or zoom. After a click, dots near the focus plane stay sharp. Dots farther in front or behind spread into softer spots. The effect increases as you zoom in and fades in a wide view. It applies to live playback, saved screenshots and exported films. The blur is a display effect and has no relationship to localization uncertainty. Trail dots are smaller than the current bubble as you zoom in. Zooming alone keeps foreground vessels visible. Depth slice separately limits the depth range. Dot size does not measure vessel diameter. This style uses Direct3D 11 on Windows, with WARP as a software option.

In Cinematic, Flow direction uses gold for motion along the reference axis, blue for motion against it and lilac for uncertain directions. Zoom and focus preserve these colours with Branch colours on or off. Select Track speed separately to colour by speed.

In Cinematic, a left click also fades bubbles in front of the selected spot. The clear area follows that spot as you rotate, pan or zoom. A nearby centreline guides its shape when a matching reconstruction is available. Render only uses a round area. Click another vessel to refocus. Press Esc to remove the foreground cutaway, blur and depth fading. This also turns off Depth slice, including the slice enabled by Gold/blue close-up. The camera angle, zoom and framing stay in place. If measuring, press Esc once to leave measurement mode first. Bookmarks and Current view in Export film preserve your focus choice. Automatic shots use their own focus targets.

This display effect can hide real foreground tracks. It leaves the recorded positions and the optional vessel surface unchanged. Reset focus and turn off Depth slice to inspect the full volume.

Select Colour > Flow direction and tick Branch colours to give tracks on a supported branch a common gold or blue hue. The box starts unchecked. Clear it to see the original track directions. Track speed hides the box and ignores grouping. Switching back to Flow direction restores the last setting in that window. The first use computes the colours once for the open recording. You can combine this option with any of the five 3D styles. Save image > Current view captures the current look. Export film starts with your selections and lets you change them independently.

The legend indicates how colours were assigned. Branch consensus uses a matching reconstruction and requires agreement between two groups of acquisitions. Local 3D consensus uses nearby trajectories when reliable branch labels are unavailable, including Render only. Ambiguous tracks retain their individual hues. Original track hues means there was too little agreement to apply a shared colour.

A shared hue can hide opposing flow. It does not identify arteries or veins. To check an individual track, clear Branch colours under Flow direction and right-click the bubble. Track speed, measurements and direction maps use the recorded data.

### Flow

In the run viewer, choose Style > Flow for fine dots on a dark background. Brighter dots mark current positions. The trail fades over up to 27 earlier frames. Flow starts with Track speed unless Branch colours is active under Flow direction. Cyan and blue indicate slower tracks, violet and pink mark intermediate speeds, and orange and gold mark faster tracks. The scale shows median 3D track speed in mm/s and saturates at 40. Grey marks tracks without a speed estimate.

Switch Colour to Flow direction for gold and blue. The viewer remembers the colour choice for Flow separately during the session. Switching styles keeps the playback frame. Dot size and brightness help separate overlapping tracks and do not measure vessel diameter. Save image and Export film use the selected style.

Flow uses a 50° vertical perspective view. Scroll or drag with the right button to move the camera closer or farther away. Nearby dots grow faster than distant ones. Very large foreground dots have a soft size limit. The two Full view presets leave room for the nearest vessels. Gold/blue close-up keeps its original branch centre and opens with Depth slice enabled.

In **Flow**, drag with the left button to rotate. A left click places a point when the projected ruler is active. Outside the ruler it has no effect. Depth slice stays centred on the rotation point. Turn it off to see the full depth. Outside measurement mode, right-click a bubble to inspect its track. The other four styles retain parallel projection and left-click focus outside the ruler.

Gold/blue close-up returns to the original branch view for the full 168-file rat-brain recording. Other selections keep their own reference view. Auto tour can choose a separate ending or use a selected view.

The portable run viewer keeps the full image and measured trail while you rotate, pan or zoom. Right-click to select a bubble outside measurement mode. With the projected ruler active, click A and B with either mouse button. Camera damping and GPU texture sharing need no new controls. The viewer can transfer the same image through system memory on drivers without graphics sharing.

### Save and restore views

Use **View bookmarks** in the right sidebar to compare the same vessel across styles. Frame the vessel, choose **Save current view…** and give it a name. Switch to any **Style**, then double-click the bookmark or choose **Restore view**. Pause first if you want to compare the same instant.

- A bookmark saves the camera target, direction, rotation and zoom. It also saves a manual focus point when available. Restoring leaves the current style, colours, timeline, playback, selected track, lighting, depth slice settings, vessel display and scale bar as you set them.
- **Flow** uses perspective and keeps manual focus disabled. Other styles use parallel projection and restore the saved focus, or the centre plane if none was saved. When you switch projections, the target and the scale at its depth stay aligned. Objects nearer or farther away can look different.
- A different window shape changes the horizontal crop. The vertical field stays fixed. The bookmark shows the original viewport size. Use **Save image → Current view** to keep a copy of the live image.
- **Update** replaces a saved camera and focus. **Rename** changes the label. **Delete** removes only that bookmark. Collapse and reopen the section to see changes made in another window.
- Each run keeps its bookmarks locally in `view_bookmarks.json` in the exports folder. Older bookmarks still work. The viewer reads their camera and focus and ignores their other settings. Opening a bookmark leaves the file unchanged.

### Read the scale bar

**Scale bar** is on by default. The lower-left ruler follows zoom and uses mm or µm. In parallel projection it applies across depths. In **Flow**, the ruler temporarily switches to parallel projection. Outside measurement mode, the scale bar in Flow applies only at the camera target plane. Objects closer to the camera appear larger and objects farther away appear smaller. The ruler inherits the recording's spatial calibration.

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
