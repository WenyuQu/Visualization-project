Rat Brain Microbubble Viewer for Windows x64

First run

1. Extract the entire ZIP to a writable local folder, for example D:\RatBrainViewer_Windows_x64. The folder contains START_VIEWER.cmd, app, runtime and data. The launcher uses the bundled 64-bit CPython 3.14.10. Qt and the rendering libraries are included.
2. Double-click START_VIEWER.cmd. When prompted, choose the existing rat_brain_250225 folder or its SL_link_vmax150 subfolder. The latter contains the 168 original SL_link_*.mat acquisitions. The viewer remembers your choice.
3. To skip the folder prompt, use the following layout inside the extracted folder.

   RatBrainViewer_Windows_x64\
     START_VIEWER.cmd
     data\
       rat_brain_250225\
         SL_link_vmax150\
           SL_link_164546_224.mat
           SL_link_164547_222.mat
           ... the remaining MAT files from this acquisition

4. Allow about 3 GB for extraction and the first cache, in addition to the 89.7 GiB of source data. The startup console shows preparation progress. Keep the data drive connected until playback starts. If preparation stops early, reopen the viewer to resume from verified files.

Cache and logs

A local installation keeps its playback cache in cache\rat_brain_250225 next to START_VIEWER.cmd. Later launches reuse this cache. If the installation is inside OneDrive, the viewer stores its cache and logs in %LOCALAPPDATA%\RatBrainViewer\cache and can import a verified cache from the installation folder. If startup fails, the console prints the full path to startup_error.txt.

Playback

The viewer opens in File order with Original soft light and Track speed. Drag to rotate, scroll to zoom, Shift+drag to pan, and click a bubble to focus. Space toggles playback, the left and right arrow keys step through frames, and F11 toggles full screen.

Each of the 168 acquisitions contains 400 frames at 400 Hz. File order plays each one-second recording in sequence. Acquired time sums the recorded intervals and excludes the unknown gaps between files. Frame overlay aligns matching within-file frame numbers across all acquisitions.

During playback, a bubble moves along the straight 3D segment between consecutive observations of the same track in the same file. At 0.025×, each 2.5 ms interval is shown in six steps. The five intermediate positions are estimates. An unlinked head holds its last measured position for the remainder of its frame. A new track starts at its first observation. Trails and track speeds use the original measurements.

Pause to snap to the nearest measured frame. Use the left and right arrows to step between measurements. At slow rates the viewer waits for each intermediate image to finish rendering, so playback can take longer on a slower computer.

Track speed colours a whole measured track by the median of its 3D step speeds. Blue indicates slower tracks, teal the middle of the scale, and gold speeds of 40 mm/s or above. Grey marks tracks with no speed estimate. The spatial scale assumes 9 µm per native coordinate unit.

Select Flow direction to use gold for motion along the fixed reference axis, blue for motion against it, and lilac for uncertain direction. Pause on any frame to compare colour modes or rendering styles.

The viewer runs offline on Windows 10 or 11 x64. It uses Direct3D 11 when available. Original soft light also supports CPU rendering.
