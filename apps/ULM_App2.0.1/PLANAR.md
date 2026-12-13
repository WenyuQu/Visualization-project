# Exploring 2D tracks in ULMvis

Select [Direction map…](DIRECTION_MAPS.md) to accumulate distinct track counts in both directions along the selected axis across every frame of the current file. To change slab positions or thickness, open the original 3D run.

Use [Measure distance](MEASUREMENT.md) to mark two positions and read the calibrated in-plane distance. For an oblique or projected view, out-of-plane separation is unavailable.

ULM App 2.0.1 reads tracked microbubble positions. Hold **V** to see the current samples alone. Right-click a moving bubble outside measurement mode to inspect its track and export a CSV. Choose **Don't show again on right-click** to disable automatic opening in both viewers. Use **I** for the selected track or re-enable the pop-up under **Tools → Open inspector on right-click**. Keep the original acquisition files on a local drive.

## Open a recording

1. Choose **Add files…** and select the MAT file. Check **Track format**. If the header is inconclusive, select **2D tracks** manually.
2. Enter the coordinate unit and the original acquisition rate in Hz. This rate determines elapsed time and net speed. It is independent of movie fps and playback speed.
3. Choose **Render only**. The 2D viewer opens after preparation. Use **Previous runs → Open viewer** to return to the cached result.
4. For the [Demené et al. human tULM example](https://zenodo.org/records/4048550), use **mm** and **800 Hz**. The 1 s and 45 s examples overlap. Open them separately.

## Read the image

- **Reference map** uses all frames. Choose the supplied dense paths when available, the localisations alone, or **Off**. Brightness shows relative sample concentration after display smoothing and nonlinear contrast adjustment. A path may contain interpolated points. Its brightness depends on sampling.
- Bright moving dots use the original frame numbers. Fainter dots show prior positions. Set **Trail** to zero for the current frame alone. Gaps stay empty. Time starts at the first recorded frame in each file.
- Gold indicates a positive net displacement along the selected axis, initially Z (or Y), blue a negative displacement and lavender zero or unknown. These colours do not identify arteries or veins. **Flip vertical axis** changes the display orientation while retaining the coordinate signs.
- **Net speed** is the straight-line endpoint distance in the imaging plane divided by elapsed track time. It can underestimate curved motion. Single-frame tracks have unknown speed. The upper colour limit is the 98th percentile of finite track speeds.
- Zoom with the wheel, drag to pan, and right-click a moving point to read its original track ID, frame and position. While **Measure distance** is active, right-click instead marks A and B. The scale bar follows zoom. **Centre tracks** frames the central distribution. **Fit all** includes outliers.
- **Save image…** (Ctrl+E) opens on **Current view**. Press Enter for a PNG, or choose TIFF. Selecting a figure preset reveals size, DPI, background and project options. **Export clip** records the current framing and playback rate as H.264 at 60 fps. Recording stops at the last acquisition frame. Files in a run have separate timelines and track IDs.

## Projects and exports

Use **Ctrl+S** to store the view and completed lines with their source-file identity. **Ctrl+O** restores the project with the corresponding cache. **Ctrl+Shift+C** opens a linked view of the same recording. To save a video, choose **Export clip…**, set the duration and select a file. Wait for export to finish or use **Cancel**.

## Input contract

Use a MATLAB Level 5 file (save with `-v7`). Supply equal-length real numeric vectors named `X`, `Z` (or `Y`), `frame` and `track_id` (or `track_index`). Coordinates must be physical lengths in a common unit. Frame and track IDs must be integers. Optional scalar `frame_rate_hz` is checked against the entered rate. One scalar structure with these fields also works in manual 2D mode.

Alternatively, save one numeric matrix named `tracks_2d` with four columns in this order.

```matlab
tracks_2d = [x_mm(:), z_mm(:), frame(:), track_id(:)];
save('planar_tracks.mat', 'tracks_2d', 'frame_rate_hz', '-v7')
```

If you have no `frame_rate_hz` variable, omit it from the save command and enter the verified rate in the launcher.

The single MATLAB table layout used in the human tULM example loads directly. Where X_raw, Z_raw (or Y_raw) and frame_raw are present together, playback uses those columns. Repeated identical observations within a track and frame collapse to one point. Conflicting coordinates stop the import. The supplied X and Z (or Y) samples remain available only as a reference layer. Without raw columns, the app treats each input position as a localisation. Check the provenance of your input.

Export other table layouts or v7.3 data as the numeric vectors above. Process files with different calibration in separate runs. Raw ultrasound images require upstream localisation and tracking. A single plane supplies no out-of-plane coordinates. The 3D surface pipeline and camera tour remain available for volume data.

## Projecting existing 3D tracks

A planar MAT file can include optional projection metadata. The two rows of `projection_axes` are orthonormal XYZ vectors. The X and Z input columns already hold their projected coordinates. For an oblique basis, the viewer labels these coordinates U and V. It does not rotate them again. The optional pair `slab_y_mm` records the inclusive lower and exclusive upper Y limits of an X–Z section.

Set `overlay_files` to the number of acquisitions represented at each local frame index. When combining recordings this way, give every track a unique ID across files and keep a lookup table back to the source. Check that the frame clocks are compatible. Frame 50 then shows observations at local frame 50 across the recordings. It does not imply simultaneous acquisition or cardiac synchronisation. For a single acquisition, omit this field or use 1.

Projection can superimpose unrelated vessels and reduces apparent speed when motion leaves the plane. A slab can truncate tracks, so direction and net speed there use only the retained endpoints. Projected 3D data cannot establish performance on a physical 2D acquisition.

For dense recordings the viewer starts with two prior frames and a dimmer reference map. The renderer batches points of equal colour without dropping localisations. Disable moving bubbles for a brighter accumulated map.
