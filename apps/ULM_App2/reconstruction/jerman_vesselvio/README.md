# Jerman (Wenyu) | 3D vascular reconstruction from microbubble tracks

Give the program a set of 3D trajectories to reconstruct a native lumen surface, centerlines, a vascular graph, and apparent vessel diameters. This is the reconstruction shown in the Jerman (Wenyu) column of the three-method comparison. This release covers the native reconstruction stage. Artery/vein classification and experimental gap completion are separate downstream algorithms.

完整解压后，安装下列依赖，将命令中的输入路径换成自己的轨迹文件或采集文件夹。结果文件夹中，`vessel_surface.vtp` 是三维管壁，`vascular_graph.vtp` 是中心线，`branches.csv` 含每段的长度和表观直径。两个 VTP 都可用 ParaView 打开。

## Install and run

Tested on 64-bit Windows with standard CPython 3.14.0 and a CPU. Open PowerShell in the folder containing `reconstruct.py`. In a Git checkout this is `reconstruction/jerman_vesselvio`. Create a fresh environment for 3.14 and run the reconstruction on your trajectories.

```powershell
py -3.14 -m venv .venv314
.\.venv314\Scripts\python.exe -m pip install -r requirements.txt
.\.venv314\Scripts\python.exe reconstruct.py "D:\data\tracks.zip" --out "reconstructed"
```

For the included small example, run these commands from the same directory.

```powershell
.\.venv314\Scripts\python.exe examples\make_demo.py demo_tracks.mat
.\.venv314\Scripts\python.exe reconstruct.py demo_tracks.mat --out demo_result
```

The output name must be new. A new run is published after all stages finish. Data and computation stay on the local machine. Installing Python dependencies normally needs an internet connection. A whole-brain run writes several grid-sized arrays and temporary Hessian fields, so use a drive with enough free space. The installed Python environment can be reused.

## Trajectory inputs

* MATLAB `tracks` is a cell array with one trajectory per cell. Every row is `[z_mm, x_mm, y_mm, time_ms]`, with rows in acquisition order. Classic MAT and v7.3 reference-cell MAT are supported. A numeric N-by-4 `tracks` array represents one trajectory. Every file is an independent acquisition. A ZIP may contain the acquisitions in subfolders. A directory input uses MAT and NPZ files directly inside it. Use an acquisition-only directory.
* A NumPy NPZ supports the same four columns in a real `values` array of shape (N, 4). A one-dimensional integer `offsets` array starts at 0, ends at N, and marks the start/end of each track. Adjacent files or cells keep separate identities even if their times or numeric IDs coincide.
* For `SL_linked`, reconstruction takes native XYZ from tracker-state components 1, 3 and 5 of `x_upd` (MATLAB indexing). Reconstruction and measured-bubble playback read each MAT's spacing and frame interval independently. A missing field uses the corresponding launcher entry or CLI fallback (`--sl-unit-um`, `--sl-frame-ms`). XYZ spacing in µm can be scalar or per-axis, and frame rate in Hz can supply the interval. Coordinates in mm are `origin_mm + (XYZ - coordinate_base) * spacing_um / 1000`. Time in ms is `(frame - frame_base) * frame_ms`. Both bases default to 1 and the origin defaults to zero. Physical `tracks` keep their recorded mm and ms. The reconstruction report records the calibration used for each input. For the historic `rat_brain_250225` comparison the following command reproduces its grid convention. The 9 µm/native-unit scale was conditional for that dataset.

```powershell
.\.venv314\Scripts\python.exe reconstruct.py "D:\data\rat_brain_250225\SL_link_vmax150" --sl-unit-um 9 --sl-frame-ms 2.5 --origin-mm 0 -0.1 -0.08 --shape 535 567 696 --out rat_reconstruction
```

For other data the default grid uses finite trajectory bounds with padding. `--origin-mm` gives the lower voxel edge in physical XYZ space, half a voxel below the center of voxel zero. `--shape` and `--origin-mm` work together. All acquisitions should already be aligned to the same physical frame.

## Reconstruction settings

1. Accumulate each distinct trajectory once per visited 20 µm voxel. Join consecutive rows of the same trajectory by half-voxel sampling only when both rows are finite, 0 < Δt ≤ 10 ms, and spatial displacement is at most 150 µm. A valid observed point still votes when its neighboring step is rejected.
2. Clip at the 90th percentile among voxel counts above half the maximum count. Divide by this cap and take the square root. Compute the multiscale 3D Jerman response at 20, 40, 60 and 80 µm with τ = 0.75. Each scale uses a volume-wide curvature reference.
3. Threshold the normalized response at 0.10 and retain 26-connected components containing at least 27 voxels. Extract the 0.5 isosurface of the binary mask.
4. Apply VesselVio Lee thinning, clique filtering, and smoothed segment graph extraction. Estimate 16 radii in the plane perpendicular to each centerline sample. Pair opposite rays to estimate the local diameter. The branch median excludes samples close to bifurcations. A branch with no usable cross section uses its VesselVio radius estimate.

The source distribution generates VesselVio’s 150 × 150 × 150 isotropic radius lookup table in memory. Its 3,375,000 entries match the table used by the original workflow exactly.

## Outputs

| File | Contents |
| --- | --- |
| `vessel_surface.vtp` | Native triangulated boundary of the segmented lumen, in millimetres. |
| `vascular_graph.vtp` | Centerline polylines, branch and node IDs, lengths and apparent diameters. Node ordering follows the geometry. |
| `branches.csv` | One row per branch with endpoint IDs, length (mm), median apparent diameter (µm), and lumen component. |
| `native_graph.npz` | Node positions, connectivity, zero-based path offsets, centerline points (mm), tangents, cross sections and diameters. Individual unsupported section radii use NaN. |
| `track_votes.npy`, `file_support.npy` | Independent track and acquisition counts per voxel, in XYZ array order. |
| `vesselness.npy`, `vessel_mask.npy` | Float32 Jerman response and the final 0/1 segmented volume. |
| `run.json` | Python version, input hashes, grid, algorithm settings, track count, mask, mesh and graph totals. |

The diameters describe the segmented lumen. A directional trajectory does not by itself establish whether a vessel is an artery or vein.

## Verification

On Windows, the CPython 3.14 run reproduced the archived 3.12 reconstruction for the bundled 96-track example and two observed-track benchmark files. The benchmark masks contained 6,129 voxels for 63 tracks and 6,456 voxels for 239 tracks. In all three cases, the vote counts, Jerman response, mask, mesh vertices and faces, and all native graph arrays matched exactly, including branch diameters. Each graph contained three branches and four nodes.

See [SOURCES.md](SOURCES.md) for algorithm references, upstream authors, revision and license.
