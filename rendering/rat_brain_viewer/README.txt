3D Microbubble Viewer for Windows x64 · Python 3.14.10

1. Extract the entire ZIP to a writable local folder. Double-click START_VIEWER.cmd.
2. In Select MAT files, use Add files… or Add folder…, tick the recordings you want and click Open.
3. Use MAT files… to change your selection. All five looks are under Style. Vessel focus and Crisp use the active GPU for exposure, depth shading and particles. The header shows CPU if hardware rendering is unavailable.

SL_linked MATs contain centroid_x, centroid_y, centroid_z and frame. Enter spacing in µm (one value or XYZ) and interval in ms when these are missing. Verified individual files from rat_brain_250225 use the original 9 µm / 400 Hz preset. For tracks MATs, each trajectory is [z_mm, x_mm, y_mm, time_ms]. Files may stay on their original local drive.

Double-click START_CLOSEUP.cmd to play the selected files together in Frame overlay with Microbubble close-up and gold/blue flow direction. The header shows the active GPU or CPU. Dragging keeps all current heads and up to 27 frames of trails.

Each selection gets its own physical density grid, reference box and local playback cache. File order respects each recording's frame rate. Frame overlay aligns frame numbers. Off-grid timestamped tracks are sampled for display and may have track-relative times. README.md describes the data fields and time conventions.

Drag to rotate, scroll to zoom, click a bubble to focus and press Space to pause.
