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

## Faster reconstruction

The launcher checks each input's SHA-256 and effective calibration, then uses up to eight reader processes when file sizes and available memory permit. It computes the grid bounds during decoding. Voting reads the resulting coordinates, times and track boundaries in acquisition order. The Windows x64 package includes a bulk HDF5 reader for compatible MATLAB v7.3 `SL_linked` cells. Other layouts use the standard reader. Each dataset supplies its own dimensions and calibration.

A run keeps decoded tracks under `cache/decoded_tracks`. Another run in the same workspace can reuse a matching file even if the selection changes. The launcher checks the cache version and archive integrity before reuse. A changed file or a change in effective calibration triggers fresh decoding. Deleting a run removes its cache links. Other runs retain their copies. The measured-bubble stage reads its own observations. For linked tracks, vessel votes use the tracker state and playback uses the measured centroids. For physical tracks, both stages preserve the recorded coordinates and timestamps.

The launcher requests a separate playback block while each acquisition is still in the operating system's read cache. These blocks live under `cache/playback_blocks`. Each contains the measured positions, track boundaries, acquisition clock and speeds before selection-wide packing. The key includes the input digest, calibration arguments, decoder version and reference preset status. Each new selection recomputes its own density, direction and track numbering unless the whole verified scene matches.

On local NTFS storage, the measured stage can consume the exact block captured during reconstruction. It checks the block digest and the file identity, size, modification time, creation time and NTFS change time. Recently modified inputs and missing or changed blocks trigger a fresh input hash. A digest mismatch with the vessel input stops the run. Render only checks its own inputs. A timestamp alone never authorizes decoding a MAT with a known-file preset.

Filtering splits the volume into slices with an overlap covering the Gaussian radius and both derivatives. Each worker writes a separate interior. The response uses the maximum curvature across the full scale. Empty areas outside the finite filter support can be skipped. The thread and memory budgets limit concurrency. The grid, scales, segmentation and geometry rules are unchanged.

The launcher looks for a complete matching reconstruction in earlier runs. The verification record covers the ordered inputs and calibration, grid, implementation, runtime versions, result metadata and eight output files. The app verifies the copied bytes before using them. Missing or damaged results trigger fresh computation. Playback reuse separately checks its selection key, scene metadata and three array files. Visibility is calculated for the new run.

For command-line runs, `--readers 1` selects serial input and `--threads` sets the filter thread budget (up to eight by default). Pass `--track-cache PATH` to keep decoded tracks between commands. Otherwise the command uses temporary storage. `--reuse-cache PATH` can also search an earlier cache. The portable launcher supplies `--playback-cache PATH` for the paired viewer import. Standalone reconstruction omits it by default. Pass `--reuse-output PATH` to check an earlier reconstruction directory for a full match. The output `run.json` records reader counts and timings for input preparation, voting, filtering with segmentation, and geometry.

To rebuild the optional DLL, use an x64 Visual Studio developer prompt in this directory. The DLL uses the HDF5 library loaded by h5py.

```bat
cl /nologo /EHsc /std:c++17 /O2 /MT /LD core\read_tracks.cpp /Fe:core\read_tracks.dll
python -m unittest discover -s tests
```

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
