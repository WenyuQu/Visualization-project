Fitting source handoff — 21 November 2026

PURPOSE
These are the unchanged original scripts for the R1 (radius scale 1.0, no
maximum-radius cap) fit used by the shared 500,000-particle viewer. They are
not a new general-purpose fitting implementation. Original files are copied
byte for byte; SHA256.json records their checksums.

FILES
scripts/prepare_flow.py: fit_model() begins at line 31; writes fit_input.npz
at line 55. This is the R1 fitting orchestration that actually produced the
shared parameters.
source/flow/fit_pipeline.py: extract() begins at line 13; exact track-window,
matching, filtering and aggregation implementation.
source/flow/settings.json: the original training split and configurable limits.
validation.json: checks made for this handoff and their scope.

INPUTS AND DEPENDENCIES
Fitting requires MAT tracks, matching geometry, settings.json, Python, NumPy
and SciPy. Python >=3.11 is needed by the original hashlib.file_digest call.
The environment used for the handoff parameter check is recorded in
validation.json; it is not a claim that every Python/library version gives
bitwise-identical results.
No Houdini, rendering engine, fitted_model.py or baseline_network.npz is
needed by prepare_flow.fit_model(). It calls extract(), not fit_pipeline.fit().
In contrast, running fit_pipeline.py directly enters its legacy comparison
workflow and DOES require baseline_network.npz. Do not use that entrypoint
to reproduce the R1 fit.
Running prepare_flow.py directly also runs simulate(), which needs
fitted_model.py and produces bubble frames. For fitting only, import the module
and call fit_model() explicitly, after arranging its paths.
The original DEPS constant points to Jerry's E: drive. Replace/remove that
machine-specific sys.path entry when integrating; install NumPy/SciPy in the
recipient's Python environment. Do not treat the E: path as an input dataset.

ORIGINAL LAYOUT REQUIRED BY fit_model()
<root>/scripts/prepare_flow.py
<root>/source/flow/fit_pipeline.py
<root>/source/flow/settings.json
<root>/work/tracks/tracks_001.mat ... tracks_015.mat
<root>/work/outputs/no_scale_no_cap/assets/regularized_centerlines.npz
<root>/data/       (create first)
<root>/reports/    (create first)
The regularized_centerlines.npz is copied to data/geometry.npz. A matching
geometry.npz can be staged at that input filename; do not apply another scale.
Use a fresh working root: fit_model() overwrites its data and report outputs.
These data files and raw tracks are NOT included in this source-only handoff.

DATA CONTRACT
MAT variable: tracks, a MATLAB cell array, flattened in Fortran order.
Each cell: numeric N x 4, [z_mm, x_mm, y_mm, time_ms]. The code converts to
[x,y,z] and seconds. Nonfinite tracks, wrong shapes and N<3 are skipped.
The reader uses scipy.io.loadmat; MATLAB v7.3/HDF5 needs a separate reader.
Geometry keys: xyz_mm (N,3) in [x,y,z] millimetres; radius_mm (N,) positive
local radii in mm; offsets (E+1,) integer segment boundaries. Each segment
needs at least two usable samples and nondegenerate centre-line edges.
Both inputs must use the same coordinate frame, units and reconstruction.
Segment order is significant. Output index e corresponds to offsets[e:e+2].

EXACT EXTRACTION RULES
1. Reject missing/extra filenames: the original extractor requires precisely
   tracks_001.mat through tracks_015.mat. It uses numeric file IDs 1..15.
2. Split a track between consecutive samples if dt<=0, dt>0.01 s, or
   Euclidean displacement>0.15 mm. Never reorder times or bridge those splits.
3. For each piece, require >=3 points and duration>=0.01 s. Construct bounds
   with np.arange(t_start, t_last+1e-10, 0.01). Use np.searchsorted (left side)
   to select the first recorded sample at/after each bound; deduplicate indices
   and keep indices inside the piece. There is no resampling/interpolation of
   track coordinates to an exact 10-ms clock. Consecutive selected indices
   define windows, with actual span>=0.008 s required. Use endpoint displacement
   divided by actual span; spatial position is the endpoint midpoint. Windows
   share boundary samples. Actual spans can exceed 10 ms; do not substitute an
   exact 10-ms denominator or add an unimplemented upper-span rejection.
4. Build cKDTree over all centre-line samples; query 8 neighbours (workers=4).
   The nearest sample assigns the segment. Within that segment, project the
   midpoint onto the two adjacent line edges around the nearest sample, clamp
   interpolation fraction to [0,1], and select the closer projection. This is
   not a global search over every line segment. Interpolate local radius on
   that chosen edge and use its oriented tangent for signed axial velocity.
5. rho = distance_to_projection / interpolated_local_radius; require rho<0.85.
6. Require speed>0 and abs(axial_velocity)>0.7*speed. BOTH motion directions
   are accepted. 'Wrong way' is misleading: this rejects poorly aligned motion,
   not motion opposite to an assumed blood-flow direction.
7. along=(edge_start_index-segment_start+fraction)/(segment_last-segment_start).
   Require 0.1<along<0.9. This is a centre-line SAMPLE-INDEX fraction, not exact
   arc length. Values at the boundaries are excluded.
8. Among the same 8 KD-tree samples, take the smallest distance to a sample
   from any other segment (infinity if none). Require other_distance > chosen
   projection_distance + 0.01 mm. This is a local sampled-neighbour ambiguity
   test, not a global distance to all neighbouring vessel surfaces.
9. R_ref is median(radius_mm) for the segment, with radii cast to float64 first.
   Each accepted window gives v_ref=v_axial*(R_local/R_ref)^2.
10. Within each FILE/TRACK/SEGMENT, take component-wise medians of rho, v_ref,
    R_local and v_axial. Each resulting row has ONE fitting weight, regardless
    of its window_count. Crucially, compute the ratio below AFTER these medians;
    median(window-wise ratios) is a different algorithm.

FIT AND OUTPUT
Use aggregated rows from files 001..010 only. For each segment with >=12 rows:
Umax = median(aggregated_v_ref / (1 - aggregated_rho**2)).
Leave all other segments NaN. Files 011..015 are held out for speed evaluation;
min_test_tracks=5 controls reported evaluation coverage, not fitting eligibility.
Saved arrays: fitted_peak (E,), signed centre speed at reference radius in mm/s;
reference_radius_mm (E,), fixed geometry-derived radius, not a fitted radius.
Direction sign follows the centre-line sample ordering.
The reference output has 11,551 segments: 5,336 fitted and 6,215 NaN.

INTEGRATING NEW RECONSTRUCTIONS
Keep these originals as a regression baseline. A separate app adapter must
accept explicit input paths/file IDs and an explicit train/held-out split,
remove the 15-file guards, handle no usable windows/observations gracefully,
validate geometry and units, and avoid the simulation/comparison entrypoints.
Using only 001..010 is sufficient for the fitted values, but the original
extractor still requires all 15 files; an adapter is required for train-only.
Changing sampling, matching, thresholds, aggregation or geometry changes the
result. No universal-data adapter is supplied or validated in this handoff.
Compare arrays and their NaN masks, not just compressed NPZ byte hashes.
Exact original reproduction requires the SAME geometry and MAT inputs.
Float tolerance and library versions should be reported on another platform.

EVIDENCE LIMITS
validation.json recomputes the fit from the ORIGINAL saved observations and
checks reference radii against geometry. It does not rerun extraction from
all raw MAT files. A full raw-MAT extraction comparison is the recipient's
next regression test. Merely counting 6,215 NaNs cannot prove the >=12 rule;
this handoff checks each segment's stored training-observation count.
Matching a reconstruction does not validate it against anatomical truth.
The animation is a segmented steady tracer model, without cross-junction
particle routing or network-node flow conservation. Generalising file input
does not establish that the method works accurately on every new dataset.
