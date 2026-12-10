ULM App 1.5 (portable, Windows 10/11 x64)

The full illustrated manual is "ULM App 1.5 User Guide.pdf", beside the executable.
Keep it there so the PDF guide button can open it offline. The launcher, 3D viewer
and film editor each have a short tour. Click Quick guide or press F1 to replay it.

1. Extract the entire ZIP to a short, writable folder outside Program Files, such as E:\Apps.
   If your Windows extraction tool has a 260-character path limit, keep the folder path you select to 70 characters or fewer.
2. Double-click "ULM App.exe".
   (No exe? Double-click START_ULM_APP.cmd.)

Runs are saved in the "workspace" folder beside the exe.
"Reconstruct and render": Wenyu's vessels + measured bubbles.
"Render only": measured bubbles without the reconstruction.

The 3D viewer opens at 0.025× playback speed with the vessel surface hidden. If the run includes a reconstruction, tick Reconstructed vessels to show it and adjust Opacity.

For each MAT file, the app prepares vessel tracks and measured bubbles separately while the file is still in the operating system's read cache. Render only skips vessel work. Up to eight readers can run at once, depending on input size, available memory and CPU capacity. Jerman filtering shares the CPU across overlapping slices and uses one global maximum per scale. No CUDA installation is needed.

Keep a completed run in the same workspace to speed up repeat selections. The app checks input contents and calibration. It can reuse individual acquisitions when only part of the selection changes. An exact repeat can also reuse verified vessel outputs and playback arrays. The app still checks the inputs and prepares visibility. Older runs without verification records may need one fresh pass. The extra per-file caches use local disk space. Delete in Previous runs clears the selected run's caches.

In Previous runs, select a run and click Delete to clear its caches. Original MAT files, exports and final vessel reconstruction results are kept.
In the 3D viewer, drag with the left button to rotate, the middle button to pan, or the right button to zoom. The wheel also zooms. A left click sets the focus depth in all styles except Spectral flow. A right click selects a measured bubble.
The camera eases to a stop. All six styles keep the same resolution, lighting and measured trail during movement. Supported Windows drivers share the rendered image directly with the viewer. Other drivers can transfer the same pixels through system memory. Frame rate depends on the graphics adapter, view size, style and data.

In the run viewer, choose Style > Spectral flow for fine dots on a dark background. Brighter dots mark current positions. The trail fades over up to 27 earlier frames. The first time you select this style, Colour switches to Track speed. Cyan and blue indicate slower tracks, violet and pink mark intermediate speeds, and orange and gold mark faster tracks. The scale shows median 3D track speed in mm/s and saturates at 40. Grey marks tracks without a speed estimate.

Switch Colour to Flow direction for gold and blue. The viewer remembers the colour choice for Spectral flow separately during the session. Switching styles keeps the playback frame. Dot size and brightness help separate overlapping tracks and do not measure vessel diameter. Save screenshot and Export film use the selected style.

Spectral flow uses a 50° vertical perspective view. Scroll or drag with the right button to move the camera closer or farther away. Nearby dots grow faster than distant ones. Very large foreground dots have a soft size limit. The two Full view presets leave room for the nearest vessels. Gold/blue close-up keeps its original branch centre and opens with Depth slice enabled.

In Spectral flow, drag with the left button to rotate. A left click has no effect. Depth slice stays centred on the rotation point. Turn it off to see the full depth. Right-click a bubble to inspect its track. The other five styles retain parallel projection and left-click focus.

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
- A different window shape changes the horizontal crop. The vertical field stays fixed. The bookmark shows the original viewport size. Use Save screenshot to keep an exact image for publication.
- Update replaces a saved camera and focus. Rename changes the label. Delete removes only that bookmark. Collapse and reopen the section to see changes made in another window.
- Each run keeps its bookmarks locally in view_bookmarks.json in the exports folder. Older bookmarks still work. The viewer reads their camera and focus and ignores their other settings. Opening a bookmark leaves the file unchanged.

Read the scale bar

Scale bar is on by default. The lower-left ruler follows zoom and uses mm or µm. In parallel projection it applies across depths. In Spectral flow it applies to distances parallel to the image at the camera target plane. Objects closer to the camera appear larger and objects farther away appear smaller. The ruler inherits the recording's spatial calibration.

Save screenshot includes the visible ruler. The film editor starts with the same setting. Toggle Scale bar there to change it for the movie.

If the app closes with an error, see workspace\ulm-app.log.
