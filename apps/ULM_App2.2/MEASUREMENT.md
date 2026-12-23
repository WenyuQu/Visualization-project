# Measuring distance in ULMvis

Select **Measure distance** to pause playback. In the 3D viewer, click A and B anywhere in the image. The default **2D · Projected distance** ruler measures the straight line across your view, excluding depth. The result uses µm below 1 mm and mm otherwise. Drag an endpoint to adjust it or click elsewhere to start another line.

## Measuring what you see

All five styles use parallel projection while the tool is active, with one scale across the image at every depth. In **Flow**, wait for the view to switch to orthographic before you place A. **Esc** or switching the tool off restores perspective in Flow. Press **Play** to resume.

- Click with either mouse button, including in a gap. The ruler does not snap to a bubble or surface. Drag away from the endpoints to rotate. Use the wheel to zoom.
- Measure from a fixed angle for the clearest result. If you rotate after A, the ruler uses the projection of A in the view where you place B. After B, the value stays fixed. The line can appear shorter from another angle. **2D (original view)** refers to the original projection.
- Flow hides projected lines when you return to perspective. Reopen the ruler or switch to another style to see them again. The perspective scale bar only applies at the camera target plane.
- Two points directly behind each other have zero projected separation. Projected width alone does not establish vessel diameter. The physical scale depends on the recording's spatial calibration.
- In the separate **2D viewer**, right-click twice to measure in the recorded image plane. Left-drag to pan and use the wheel to zoom. Each file shows its own measurements.

## Edit and export

- **Clear all measurements** removes every line in this session, including hidden lines, lines from other files and an unfinished point. **Ctrl+Z** undoes the last measurement change.
- Use **Ctrl+M** or **Tools → Measurements and CSV…** to rename, hide, edit or delete a line. Editing restores its view and frame.
- **Export CSV** records the method, distance in millimetres, endpoints, sources, frame, file, view and run. Finish the pair before pressing **Ctrl+S** to save a project.
- **Save image → Scientific** (Ctrl+E) includes visible lines. **Clean** and **Presentation** omit them.

## Measuring in 3D

Choose **3D · Bubbles only** and right-click two visible bubbles or samples on their dotted trails. Right-drag to adjust an endpoint. The side panel identifies each picked frame. Reconstructed vessels remain available for display and focus. The ruler only accepts bubble positions in 3D.

Older projects keep their original measurement coordinates and sources. Lines created with a retired method can still be shown, hidden, renamed, exported or deleted. Their endpoints are read-only.

These points stay at their picked spatial coordinates as you rotate or resume playback. They do not follow moving bubbles. Hover over the 3D readout for coordinates in mm. If vessels overlap, rotate the view or use **Depth slice** to check the chosen depths.

**Save image → Current view** includes visible measurement marks. In parallel views, the viewer labels projected measurements as 2D. Film exports omit the marks. Accuracy depends on calibration, projection and endpoint placement. Displayed digits do not determine spatial resolution.
