# Direction maps

Open a completed run and choose **Direction map…** on the top toolbar, next to **Measure distance**. The map uses cached positions across all frames. Playback speed, current frame, camera, depth slice, rendering style and visible trails have no effect. A vessel reconstruction is unnecessary.

## Choose a plane

- **3D** gives X–Z views at Y centres, Y–Z views at X centres and X–Y views at Z centres. Enter up to eight comma-separated centres per list. Leave unwanted lists empty. Include at least one centre. For example, a centre of 2.5 mm and a thickness of 2.9 mm include positions from 1.05 mm up to, but excluding, 3.95 mm. Slabs may overlap. A track can contribute to several views.
- **2D** uses all frames of the selected file. The vertical axis can be Z, Y or a projected coordinate such as V. A projection loses the third coordinate. Open the original 3D run to choose other slabs.
- **Add offsets** shifts coordinates in millimetres for this figure only. Enter centres in the shifted coordinates. Use **Reset to data coordinates** to restore zero offsets and data-dependent suggestions. Check the acquisition calibration and origin independently before interpreting anatomical positions.

## Count and inspect

1. Select **Positive direction**. The 3D **Dataset reference** uses the recorded track labels and excludes uncertain tracks. A coordinate axis or custom vector uses the sign of the endpoint displacement projected onto that vector. In 2D the initial positive direction is the vertical data axis. A display flip leaves signs unchanged.
2. Choose **Pixel size** in micrometres and **Minimum positions per track**. The pixel size controls the bin spacing. It does not determine localisation accuracy. The length filter uses the entire available track before slicing. Short tracks and tracks with no assigned sign are excluded. A cropped file has only the retained samples.
3. Set the count metric, saturation and display orientation. Choose **Generate map**. Click a bin to read its positive, negative, net and total counts. Use **Fit**, **100%** or zoom to inspect smaller structures.

Each eligible track contributes once per occupied bin. Its sign stays fixed even when the path reverses. Only recorded positions vote. There is no gap filling. **Branch colours** changes the appearance of the viewer and has no effect on these counts.

- **Net** is positive minus negative. Gold indicates a positive net count and blue a negative one. **Legacy colours (blue positive)** reverses the palette only. Black may indicate either no votes or cancellation.
- **Total** adds the directional counts. **Positive** and **Negative** display the respective counts. **Balanced** shows the total only where the two counts are equal. These views use brightness for counts.
- Directional counts cannot establish speed, vessel class or a continuous anatomical connection.

## Link the map to recorded samples

Open **Direction map…** on the toolbar. Generate the map. Click a populated bin, choose **Locate in viewer** and select a contributing track. The viewer uses its first recorded sample in that bin, with the original frame and depth. Press **I** to inspect the samples and step speeds. Planar files support the same bin-to-track lookup in their own plane.

## View a single recorded frame in three sections

In the 3D viewer, press **Ctrl+2** or select **Tools → Linked 2D sections…**. Playback pauses and the XZ, YZ and XY panels show the current recorded positions in three slabs. Press **Play** or drag the timeline in either window. Frame overlay combines acquisitions by frame number. File order restricts the positions to the current file.

- Set **Thickness** in mm. **Follow 3D focus** uses the focus point when available and the camera target otherwise. Click a gap to reposition the cuts. Use **Selected bubble** to centre the cuts on the current sample when available. Select **Follow 3D focus** to resume following the viewer.
- Click a dot to locate that observation in 3D. Scroll to zoom and choose **Fit** to return to the original scale.
- The colours show each track's direction relative to the chosen axis. The panels omit trails, interpolation and branch colour smoothing. Counts refer to recorded positions in each slab at the displayed frame. The slabs can overlap, so the same sample can appear in more than one panel.
- Use **Direction map…** on the main toolbar when you need track counts accumulated across frames.

## Export and repeat

- **Save PNG…** writes the full figure, including axes and a shared colour scale. Plot bounds and colour saturation affect the figure only.
- **Save counts…** writes an NPZ with separate unsigned count arrays for both directions, including values above the colour limit. The JSON metadata identifies the source, parameters, input counts, slab intervals and physical bounds. Rows run from low to high vertical coordinates regardless of the display flip. Bounds give outer pixel edges in millimetres.
- The viewer remembers the last successful settings for the run, separately for each planar file, under `outputs/ulmvis/exports/direction_maps`. It regenerates the map when reopened. **Load settings…** accepts a saved settings JSON with matching dimensions. Check axis names, offsets and slab positions when changing datasets.

To inspect the first panel in Python, convert to a signed type before subtracting.

```python
import json
import numpy as np

with np.load("direction_map.npz", allow_pickle=False) as data:
    meta = json.loads(str(data["metadata_json"]))
    key = meta["panels"][0]["key"]
    negative = data[key + "_negative"].astype(np.int64)
    positive = data[key + "_positive"].astype(np.int64)
    signed = positive - negative
    total = negative + positive
```
