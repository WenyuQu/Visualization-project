# Measuring distance in ULMvis

Select **Measure distance** in the top toolbar to pause playback. Right-click A and B. The line shows the straight-line distance in µm below 1 mm and in mm otherwise. Right-click again to start another line. The completed pair is retained. **Clear all measurements** removes the entire measurement set in the viewer, including hidden lines, lines from other files in the same session and an unfinished point. You can start a new pair immediately. Press **Ctrl+Z** to restore the set in one step. To delete one line, use **Ctrl+M**. **Esc** or switching the tool off retains completed lines and restores right-click track inspection. Press **Play** to resume.

## Edit and export

- Right-drag an active endpoint to refine it. **Ctrl+Z** undoes the last measurement change. Finish the pair before saving a project.
- Use **Ctrl+M** or **Tools → Measurements and CSV…** to rename, hide, edit or delete lines. Editing returns to the recorded view and frame. Measurements in a planar run are drawn only on their source file.
- Choose **Export CSV** for the line name, method, distance in millimetres, frame, file, endpoints, point sources, viewing context and run. **Ctrl+S** keeps the lines editable in a project.
- **Save image → Scientific** (Ctrl+E) includes visible lines. **Clean** and **Presentation** omit them.

## Measuring what you see

The 3D viewer opens the tool in **2D · View plane**. Place each point exactly where you want it, including a gap between bubbles or the apparent edge of a vessel. Neither point snaps to a bubble or a surface. Both lie on the same plane perpendicular to the viewing direction.

- Zoom and pan for precision, including between A and B. You can also change focus with a left click in the parallel styles. These actions preserve the measurement.
- You can rotate after marking A. When you mark B, the viewer measures from the current position of A on the screen. Both points use the same plane and scale.
- After B, the line stays in the scene as you rotate, pan or zoom. Its length stays fixed. The label **2D (original view)** means the number refers to the view where you placed B. The line can look shorter from another angle. Start a new line to measure in that view.
- The markers lie on the measurement plane. They can move relative to vessels at other depths as you rotate. If a marker leaves the field of view, navigate back to see it again.
- The distance uses the same calibration as the scale bar, even when the bar is hidden. Parallel views have the same scale at every depth. In **Spectral flow**, both endpoints use the scale at the camera target plane. Objects nearer or farther from the camera can have a different physical separation. This style keeps all depths sharp.
- A projected length excludes depth separation. For example, two positions directly behind one another have zero projected separation. A projected width alone does not establish vessel diameter.

In the **2D viewer**, right-click anywhere to measure in the recorded image plane. Left-drag to pan and use the wheel to zoom. Opening another planar file clears the line. A projected file has no recoverable out-of-plane separation.

## Optional 3D distances

Use the measurement menu in the 3D viewer when depth matters. Switching targets retains completed pairs and starts a fresh measurement.

- **3D · Bubbles only** picks a visible bubble or a sample on its dotted trail. The side panel identifies the picked frame.
- **3D · Vessel surface only** picks the first intersection with the visible reconstructed surface.
- **3D · Auto (surface first)** tries the visible surface and then a bubble. Surface options appear only for runs with a reconstruction.

These points stay at their picked spatial coordinates as you rotate or resume playback. They do not follow moving bubbles. Hover over the 3D readout for coordinates in mm. If vessels overlap, rotate the view or use **Depth slice** to check the chosen depths.

**Save image → Current view** includes visible measurement marks. The 3D viewer labels projected measurements as 2D and identifies the target plane in perspective. Film exports omit the marks. Accuracy depends on calibration, projection and endpoint placement. Displayed digits do not determine spatial resolution.
