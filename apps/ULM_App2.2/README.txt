ULM App 2.2 (portable, Windows 10/11 x64)

The viewer shows progress as it opens. Switch between five styles or use the
projected ruler to measure two points at any depth on the viewing plane.
To check it offline, open PowerShell here and run
.\runtime\python.exe -I -B -X utf8 run_tests.py
Expect 27 worker tests and 352 desktop tests. See README.md to generate
a small example and recover from import, display or export errors.

Press F8 in the 3D viewer to switch between Standard and Lite.
Lite reduces rendering work and adapts to your display and the time each frame takes.
The preview uses up to 1080p and eight previous frames. Current bubbles,
playback rate and measurement units stay the same. Figures and movies
use full-quality rendering.

Choose Direction map on the top toolbar of either viewer for cumulative track counts, 3D slabs and PNG or NPZ export. See DIRECTION_MAPS.md.

In the 3D viewer, choose Measure distance and click A and B anywhere. The ruler reports projected distance without depth. Flow switches to orthographic during measurement. Esc restores perspective. In the separate 2D viewer, right-click A and B. See MEASUREMENT.md.

The app supports 2D track playback. See PLANAR.md for supported MAT formats.
Check the coordinate unit and acquisition rate, then choose Render only.

The full illustrated manual is "ULM App 2.2 User Guide.pdf", beside the executable.
Keep it there so the PDF guide button can open it offline. The launcher, planar viewer, 3D viewer
and film editor each offer a first-use tour. Click Quick guide or press F1 for the full walkthrough. Select Skip tour to close the guide. In the 3D viewer, Esc closes an open guide before leaving measurement mode or full screen.

1. Extract the entire ZIP to a short, writable folder outside Program Files, such as E:\Apps.
   If your Windows extraction tool has a 260-character path limit, keep the folder path you select to 70 characters or fewer.
2. Double-click "ULM App.exe".
   (No exe? Double-click START_ULM_APP.cmd.)

Start a new run
Use Add files or Add folder under Track data. Check the track format, spacing and frame interval. The SL_link settings fill missing calibration values. Choose a method under Reconstruction. Follow Progress on the right.
Choose Render only for bubbles. To build a 3D vessel surface as well, click Reconstruct and render. In the viewer, tick Reconstructed vessels to show the surface and adjust Opacity.

Open a completed run
Choose Change workspace and select the local folder that contains runs. Double-click the result under Previous runs on the lower left, or select it and choose Open viewer. If the earlier installation is beside this one, Project > Use previous ULM_App2 workspace opens its workspace directly. This installation starts with an empty workspace.

Right-click a bubble outside measurement mode to open Track inspector.
In 3D, the white line shows its entire measured path. A ring follows its current position.
Gaps stay open and isolated observations appear as dots. Turn off Depth slice to see the whole path.
Close Track Inspector with Done, the window close button or Esc to clear the 3D path and ring.
Locate sample keeps the track visible. With the pop-up off, use Track bubble > Clear selection.
Save image > Current view includes the white line.
Choose "Don't show again on right-click" to keep selecting bubbles without the pop-up.
Press I for manual inspection. Tools > Open inspector on right-click turns the pop-up back on.
In measurement mode, Clear all measurements removes every line and any unfinished point.
Press Ctrl+Z to restore them or Ctrl+M to remove a single line.

Click Save image or press Ctrl+E. Keep Current view and press Enter to save a PNG with the visible overlays. No project file is created. TIFF is also available.
Choose Scientific, Presentation or Clean to see size, print density and background options. Scientific includes the legend, scale bar and visible lines. Presentation keeps the scale bar. Clean omits all three. Clear Save project beside the image to save the figure alone.

Research and viewer shortcuts
Alt+Left / Alt+Right   Previous / next view
Coordinate axes        Click an XYZ arrow or letter for its positive view. Right-click for the opposite view.
Hold V                 Show recorded points at this frame
I                      Inspect a selected track and export its samples
Ctrl+2                 Follow the current 3D frame in three linked 2D sections
Ctrl+M / Ctrl+Z        Manage measurements and export CSV / undo a measurement edit
Ctrl+Shift+C           Compare two views or compatible reconstructions
Ctrl+S / Ctrl+O        Save / reopen a project with its matching run caches
Ctrl+E                 Save an image or prepare a figure

A .ulm.json file stores display state and analysis settings. Keep the completed runs. Deleting their caches can prevent reopening a saved project.
For a movie, use Export film > Export MP4 in 3D or Export clip in 2D. Choose a file, then wait for the progress dialog to finish or click Cancel.
Use Project > Batch processing to run files individually or compare enabled methods on the same 3D selection. The queue stops on a failed or cancelled run.

Runs are saved in the "workspace" folder beside the exe.
"Reconstruct and render" builds a 3D vessel surface and prepares measured bubbles. Jerman is the default.
"Render only": measured bubbles without the reconstruction.

Use Project > Reconstruction plug-ins to inspect, install or disable a trusted local Python method. Click Apply. Read reconstruction\plugins\README.md before using the example.

The 3D viewer opens at 0.025× playback speed with the vessel surface hidden. If the run includes a reconstruction, tick Reconstructed vessels to show it and adjust Opacity.

For each MAT file, the app prepares vessel tracks and measured bubbles separately while the file is still in the operating system's read cache. Render only skips vessel work. Up to eight readers can run at once, depending on input size, available memory and CPU capacity. Jerman filtering shares the CPU across overlapping slices and uses one global maximum per scale. No CUDA installation is needed.

Keep a completed run in the same workspace to speed up repeat selections. The app checks input contents and calibration. It can reuse individual acquisitions when only part of the selection changes. An exact repeat can also reuse verified Jerman surfaces and playback arrays. A new custom run always executes its selected algorithm. The app still checks the inputs and prepares visibility. Older runs without verification records may need one fresh pass. The extra per-file caches use local disk space. Delete in Previous runs clears the selected run's caches.

In Previous runs, select a run and click Delete to clear its caches. Original MAT files, exports and final vessel reconstruction results are kept.
In the 3D viewer, drag with the left button to rotate, the middle button to pan, or the right button to zoom. The wheel also zooms. Outside the ruler, a left click sets the focus depth in all styles except Flow. A right click selects a measured bubble outside measurement mode.
The camera eases to a stop. All seven styles keep the same resolution, lighting and measured trail during movement. Supported Windows drivers share the rendered image directly with the viewer. Other drivers can transfer the same pixels through system memory. Frame rate depends on the graphics adapter, view size, style and data.

For a close-up, select Style > Cinematic macro, zoom in and left-click a vessel to bring it into focus. The camera stays in place. Dots show current microbubbles and up to 27 earlier positions. The foreground, focus plane and background all render at the resolution of the view or exported frame. With no focus selected, all depths stay sharp as you rotate or zoom. After a click, dots near the focus plane stay sharp. Dots farther in front or behind spread into softer spots. The effect increases as you zoom in and fades in a wide view. It applies to live playback, saved screenshots and exported films. The blur is a display effect and has no relationship to localization uncertainty. Trail dots are smaller than the current bubble as you zoom in. Zooming alone keeps foreground vessels visible. Depth slice separately limits the depth range. Dot size does not measure vessel diameter. This style uses Direct3D 11 on Windows, with WARP as a software option.

In Cinematic macro, Flow direction uses gold for motion along the reference axis, blue for motion against it and lilac for uncertain directions. Zoom and focus preserve these colours with Branch colours on or off. Select Track speed separately to colour by speed.

In Cinematic macro, a left click also fades bubbles in front of the selected spot. The clear area follows that spot as you rotate, pan or zoom. A nearby centreline guides its shape when a matching reconstruction is available. Render only uses a round area. Click another vessel to refocus. Press Esc to remove the foreground cutaway, blur and depth fading. This also turns off Depth slice, including the slice enabled by Gold/blue close-up. The camera angle, zoom and framing stay in place. If measuring, press Esc once to leave measurement mode first. Bookmarks and Current view in Export film preserve your focus choice. Automatic shots use their own focus targets.

This display effect can hide real foreground tracks. It leaves the recorded positions and the optional vessel surface unchanged. Reset focus and turn off Depth slice to inspect the full volume.

Select Colour > Flow direction and tick Branch colours to give tracks on a supported branch a common gold or blue hue. The box starts unchecked. Clear it to see the original track directions. Track speed hides the box and ignores grouping. Switching back to Flow direction restores the last setting in that window. The first use computes the colours once for the open recording. You can combine this option with any of the five 3D styles. Save image > Current view captures the current look. Export film starts with your selections and lets you change them independently.

The legend indicates how colours were assigned. Branch consensus uses a matching reconstruction and requires agreement between two groups of acquisitions. Local 3D consensus uses nearby trajectories when reliable branch labels are unavailable, including Render only. Ambiguous tracks retain their individual hues. Original track hues means there was too little agreement to apply a shared colour.

A shared hue can hide opposing flow. It does not identify arteries or veins. To check an individual track, clear Branch colours under Flow direction and right-click the bubble. Track speed, measurements and direction maps use the recorded data.

In the run viewer, choose Style > Spectral flow for fine dots on a dark background. Brighter dots mark current positions. The trail fades over up to 27 earlier frames. Spectral flow starts with Track speed unless Branch colours is active under Flow direction. Cyan and blue indicate slower tracks, violet and pink mark intermediate speeds, and orange and gold mark faster tracks. The scale shows median 3D track speed in mm/s and saturates at 40. Grey marks tracks without a speed estimate.

Switch Colour to Flow direction for gold and blue. The viewer remembers the colour choice for Spectral flow separately during the session. Switching styles keeps the playback frame. Dot size and brightness help separate overlapping tracks and do not measure vessel diameter. Save image and Export film use the selected style.

Spectral flow uses a 50° vertical perspective view. Scroll or drag with the right button to move the camera closer or farther away. Nearby dots grow faster than distant ones. Very large foreground dots have a soft size limit. The two Full view presets leave room for the nearest vessels. Gold/blue close-up keeps its original branch centre and opens with Depth slice enabled.

In Spectral flow, drag with the left button to rotate. A left click places a point when the projected ruler is active. Outside the ruler it has no effect. Depth slice stays centred on the rotation point. Turn it off to see the full depth. Outside measurement mode, right-click a bubble to inspect its track. The other four styles retain parallel projection and left-click focus outside the ruler.

Gold/blue close-up returns to the original branch view for the full 168-file rat-brain recording. Other selections keep their own reference view. Auto tour can choose a separate ending or use a selected view.

Export a film

Open Export film in the 3D viewer. Each new film starts at 0.025× speed, source frame 50 and 60 fps. You can change all three. The default 15 s Auto tour produces 900 frames at 1080p and Quality 8. Each second of film advances the recording by 25 ms. Quality 10 uses lossless H.264, which some players cannot open.

- Auto tour opens on the ending so you can inspect the chosen vessel. Click Start to see the first frame, Play to preview the motion or drag the timeline. The preview can skip frames during playback. Export writes every frame.
- Under To, Auto tour looks for a visible branch in the current recording, then a continuous vessel segment. Try Next target or pick a manual view, including a bookmark. If no target qualifies, change the timing or choose a view yourself. A branch candidate describes the image and cannot confirm an anatomical connection.
- Fixed view lets you rotate, pan and zoom. Orbit turns around the selected view. Move travels between two views. Save view adds a temporary camera to the lists until you close the editor. Use View bookmarks in the main viewer for lasting views.
- The editor starts with the viewer's style, colour, scale bar and visible vessel layer. You can change the film style, colour and ruler independently. Close the editor to resume the viewer.
- Frame overlay loops. File order starts in the current file, continues through later files and holds the last frame at the end. Start frame is one-based within the overlay or chosen file. For fewer than 50 frames, the default is the last available frame. Freeze bubbles keeps the recording still while the camera moves.
- Choose Export MP4 to save. If the name is taken, the app adds a number. Auto tour also saves a matching .camera.json with settings and the final camera. AUTO_TOUR.md describes the selection method and its limits.

Save and restore views

Use View bookmarks in the right sidebar to compare the same vessel across styles. Frame the vessel, choose Save current view… and give it a name. Switch to any Style, then double-click the bookmark or choose Restore view. Pause first if you want to compare the same instant.

- A bookmark saves the camera target, direction, rotation and zoom. It also saves a manual focus point when available. Restoring leaves the current style, colours, timeline, playback, selected track, lighting, depth slice settings, vessel display and scale bar as you set them.
- Spectral flow uses perspective and keeps manual focus disabled. Other styles use parallel projection and restore the saved focus, or the centre plane if none was saved. When you switch projections, the target and the scale at its depth stay aligned. Objects nearer or farther away can look different.
- A different window shape changes the horizontal crop. The vertical field stays fixed. The bookmark shows the original viewport size. Use Save image > Current view to keep an exact image for publication.
- Update replaces a saved camera and focus. Rename changes the label. Delete removes only that bookmark. Collapse and reopen the section to see changes made in another window.
- Each run keeps its bookmarks locally in view_bookmarks.json in the exports folder. Older bookmarks still work. The viewer reads their camera and focus and ignores their other settings. Opening a bookmark leaves the file unchanged.

Read the scale bar

Scale bar is on by default. The lower-left ruler follows zoom and uses mm or µm. In parallel projection it applies across depths. In Flow, the ruler temporarily switches to parallel projection. Outside measurement mode, the scale bar applies only at the camera target plane. Objects closer to the camera appear larger and objects farther away appear smaller. The ruler inherits the recording's spatial calibration.

Save image > Current view includes the visible ruler. The film editor starts with the same setting. Toggle Scale bar there to change it for the movie.

If the app closes with an error, see workspace\ulm-app.log.
