# Automatic close-ups for ULM films

The selector looks for a readable three-arm pattern in measured 3D positions. It can also return a continuous vessel segment. These are visual candidates. A connection in a smoothed point cloud cannot establish anatomical connectivity, flow direction, vessel diameter or a true bifurcation.

## Try the independent geometry code

Use Python 3.10 or newer with NumPy, SciPy and a scikit-image release that supports `skeletonize(..., method="lee")`. The portable app includes these dependencies. When using its interpreter from the app directory, add the local src directory to the Python import path. No reconstruction mesh, learned model, GPU or dataset coordinates are required for geometry selection.

```python
import sys
sys.path.insert(0, "src")
import numpy as np
from ulmvis.measured.tour_targets import find_targets

# Each array holds x, y, z in a common physical coordinate system.
# Supply samples in time order and include the last displayed instant.
with np.load("samples.npz", allow_pickle=False) as data:
    samples = [data[k] for k in sorted(data.files) if k.startswith("frame_")]
targets, diagnostics = find_targets(samples, aspect=16/9)
if targets:
    camera = targets[0].record()
    print(camera["kind"], camera["center"], camera["height"])
else:
    print("Choose a view manually")
```

Store one numeric N × 3 array per instant in the NPZ file. Use zero-padded keys such as `frame_000`. Empty arrays count as missing support. Pass `perspective=True` to `find_targets` for the 50° vertical camera used by Spectral flow. The interactive viewer applies an additional image check using its renderer and current style.

In a development environment with pytest and the viewer dependencies, run `python -m pytest tests/test_tour_geometry.py` for generated Y, straight vessel, crossing, separated crossing, clutter, missing-frame and invalid-input checks. The Y checks include rotation, translation and changes of scale. The tests use synthetic coordinates generated in memory.

## How the viewer chooses the final shot

1. Sample up to 18 evenly spaced output frames across the final hold, including the actual last encoded frame. A zero-length hold samples the last frame. Merge identical acquisition instants, including frozen playback. Use the same frame interpolation and timeline as the film, including overlay wrapping and the final hold in File order. Each instant contributes at most 32,000 finite positions, sampled deterministically in stored order. This bounds work but may miss a sparse vessel.
2. Set the spatial scale from the pooled 0.1% to 99.9% coordinate bounds. Use isotropic grids with 120 and 180 cells along the longest robust extent. Smooth counts with a Gaussian of 1.05 cells. Threshold at 12% and 32% of the occupied-cell 98th percentile, with a floor of 0.075. Thin each mask in 3D. A dense region alone never defines a camera.
3. Follow connected skeleton paths around candidate locations at radii of 11 and 18 cells. Count long arms beyond two inner cuts. A branch needs three arms and a segment needs two. Reject short spurs, sharp folds and four-way crossings. Check support along six bins per arm and around the centre. All three longitudinal zones of every arm must have measured support in at least 80% of sampled instants and at the final instant. Repeated points or frames can be correlated.
4. Try side views of the segment or views near the local branch plane. Derive the camera centre, roll, vertical span and slice depth from the paths. Reject views with weak contrast, excessive surrounding clutter, poor projected separation or too little retained support. Branches must show three distinct lobes in two projected rings. A second grid or density threshold must recover a nearby junction and match all three arm directions. The two configurations are a stability check on the same data.
5. Rank within each kind using continuity, support, background separation, balance, framing and projected separation. Suppress nearby repeats. Keep up to four distinct candidates per kind. The scores are relative composition scores, with no probability interpretation. A segment score and a branch score are on different scales.
6. In the viewer, render each shortlisted branch at the first, middle and final sampled hold instants, using the chosen style, colours, depth and visible trails at 960 × 540 without the ruler. At five radii check whether a darker gap separates each pair of arms. Require at least three passing radii at the earlier checks and all five at the end. A geometry candidate can fail here. Changing the style or timing can therefore change the automatic selection. A manual bookmark stays fixed.
7. Offer the highest ranked surviving branch, then a supported segment if no branch passes. If neither passes, request a manual view or a different time window. Never substitute a stored coordinate. The independent geometry API cannot perform the final renderer check without images. Use `ulmvis.measured.tour_visibility.visible_fork(rgb, target, perspective)` on rendered candidates to reproduce it. See `src/ulmvis/app/tour_search.py` for the preview integration.

## Reproduce a choice

Open a completed run in the 3D viewer and choose **Export film**. The automatic path samples the open recording from its playback cache. It does not process MAT files. The named close-up preset and bookmarks are explicit manual options, separate from automatic scoring.

An Auto tour export writes a matching `.camera.json` next to the MP4. It records the recording key, timeline and display settings, selected camera and whether selection was manual. For an automatic choice it includes sampled times, candidate paths, visibility counts, camera geometry, grid support and the image checks. The camera axes are rows ordered right, up and toward the eye. Height is the vertical field at the target. Slab is the half-depth, with zero showing the full volume. The viewer uses millimetres. In the standalone code, output lengths have the input unit.

## Limits

The thresholds are engineering choices developed by inspecting the available examples. They have no independent anatomical validation. Closely apposed vessels can appear joined. Sparse, curved, very asymmetric, unusually short or out-of-plane branches may be rejected. A plain vessel can be a better visual endpoint. The image check tests branch legibility at preview resolution. It cannot guarantee identical visibility at all export resolutions. Full depth can add clutter. Check the final view and use **Next target** or an explicit manual view if needed.
