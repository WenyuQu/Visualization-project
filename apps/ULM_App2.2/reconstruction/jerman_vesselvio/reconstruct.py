"""Run Wenyu's Jerman + VesselVio native-lumen reconstruction from new trajectories."""
import argparse
import math
import shutil
from contextlib import contextmanager
from collections import Counter
from time import perf_counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from numba import config, set_num_threads
from scipy import ndimage

from core import enhance, reuse
from core.acquisitions import default_readers, observations, prepare
from core.inputs import source_names
from core.votes import STEP, votes


def grid_for(acquisitions):
    bounds = [item.bounds for item in acquisitions if item.bounds is not None]
    if not bounds:
        raise ValueError("The input contains no finite positions with timestamps.")
    lower = np.min([box[0] for box in bounds], axis=0)
    upper = np.max([box[1] for box in bounds], axis=0)
    if not np.isfinite([lower, upper]).all() or np.max(np.abs([lower, upper])) > (2**52 - 36) * STEP:
        raise ValueError("Coordinates exceed grid precision. Check XYZ units and origin in mm.")
    origin = (np.floor(lower / STEP).astype(np.int64) - 17) * STEP
    shape = np.ceil((upper - origin)/STEP).astype(np.int64) + 18
    return origin, shape


def check_grid(shape, folder, inputs):
    """Check the four mandatory volumes before reserving any disk-backed arrays."""
    if len(shape) != 3 or any(n <= 0 for n in shape):
        raise ValueError("The reconstruction grid must have three positive dimensions.")
    voxels = math.prod(map(int, shape))
    # Mask (uint8), votes (uint32), vesselness (float32) and file support.
    required = voxels * (9 + np.dtype(np.min_scalar_type(inputs)).itemsize)
    free = shutil.disk_usage(folder).free
    if required > free:
        raise ValueError(f"The reconstruction grid needs at least {required / 2**30:.1f} GiB "
                         f"({free / 2**30:.1f} GiB free). Check XYZ units and spacing, "
                         "choose another drive or use Render only.")


@contextmanager
def output_grid(path, dtype, shape):
    # The NPY header needs a literal tuple of Python integers.
    volume = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=tuple(int(n) for n in shape))
    try:
        yield volume
        volume.flush()
    finally:
        # Windows requires the mapping to close before the result directory can be renamed.
        volume._mmap.close()


def write_votes(acquisitions, total, supports, origin, shape):
    last = np.zeros(total.size, dtype=supports.dtype)
    summed, support = total.ravel(), supports.ravel()
    for block, item in enumerate(acquisitions, 1):
        for xyz, times, ids in observations(item):
            good = np.isfinite(times) & np.isfinite(xyz).all(axis=1)
            if not np.any(good):
                continue
            where = xyz[good]
            if np.any(where.min(0) < origin) or np.any(where.max(0) >= origin + shape * STEP):
                raise ValueError(f"Coordinates in {item.record['file']} extend outside the requested grid.")
            # Keep gaps in the original trajectory. Filtering rows before rasterisation
            # would connect observations across non-finite samples.
            vox, counts = votes(xyz, times/2.5, ids, origin, shape)
            current = summed[vox]
            if np.any(counts > np.iinfo(np.uint32).max - current):
                raise OverflowError("More than 2^32-1 independent votes in a voxel.")
            summed[vox] = current + counts.astype(np.uint32)
            new = vox[last[vox] != block]
            support[new] += 1
            last[new] = block
        print(f"Acquisition {block}/{len(acquisitions)}: {item.record['tracks']} tracks", flush=True)


def segment(votes_volume, out, score, mask):
    _, clip = enhance.input_histogram(votes_volume)
    maxima, peak = enhance.enhance(votes_volume, score, out, clip, sqrt_density=True)
    print("Segmenting vessels", flush=True)
    labels, n = ndimage.label(score >= 0.10, structure=np.ones((3, 3, 3), dtype=np.uint8))
    counts = np.zeros(n + 1, dtype=np.int64)
    for slab in np.array_split(labels, max(1, len(labels)//12)):
        counts += np.bincount(slab.ravel(), minlength=n+1)
    keep = counts >= 27
    keep[0] = False
    lookup = np.cumsum(keep, dtype=np.int32)
    lookup[~keep] = 0
    for start in range(0, len(labels), 12):
        slab = labels[start:start+12]
        slab[:] = lookup[slab]
        mask[start:start+12] = slab > 0
    return labels, dict(vote_cap=clip, global_curvatures=maxima, score_peak=peak,
                        mask_voxels=int(counts[keep].sum()), mask_components=int(keep.sum()))


def run(args, out):
    # Use the VesselVio calculation modules supplied with this release.
    sys.path.insert(0, str(Path(__file__).resolve().parent/"third_party"/"VesselVio"))
    from core.geometry import write_geometry

    source = args.input.resolve()
    names = source_names(source)
    started = perf_counter()
    workers = min(len(names), args.readers or default_readers(source, names))
    cache = args.track_cache or out.parent / "decoded"
    acquisitions = prepare(source, names, args.sl_unit_um, args.sl_frame_ms,
                           cache, args.reuse_cache, workers, getattr(args, "playback_cache", None))
    records = [item.record for item in acquisitions]
    if not any(record["finite_rows"] for record in records):
        raise ValueError("The input contains no finite positions with timestamps.")
    if args.origin_mm is None:
        origin, shape = grid_for(acquisitions)
    else:
        origin, shape = np.asarray(args.origin_mm, dtype=float), np.asarray(args.shape, dtype=np.int64)
    key = reuse.signature(records, origin, shape, args.sl_unit_um, args.sl_frame_ms)
    restored = reuse.restore(getattr(args, "reuse_output", ()), out, key)
    if restored:
        report, source_dir, hashes = restored
        print("Reused verified vessel reconstruction", flush=True)
        report.update(input_files=records, readers=workers, filter_threads=args.threads,
                      decoded_by=dict(Counter(item.reader for item in acquisitions)),
                      timings_s=dict(prepare_and_restore=perf_counter()-started),
                      reused_from=str(source_dir))
        report["verification"] = dict(key=key, files=hashes, checksum=reuse.fingerprint([key, hashes, report]))
        (out/"run.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        return
    check_grid(shape, out, len(names))
    print(f"20 um grid, XYZ dimensions {shape.tolist()}", flush=True)
    prepared = perf_counter()
    with output_grid(out/"vessel_mask.npy", np.uint8, shape) as mask:
        with output_grid(out/"track_votes.npy", np.uint32, shape) as votes_volume:
            with output_grid(out/"file_support.npy", np.min_scalar_type(len(names)), shape) as supports:
                write_votes(acquisitions, votes_volume, supports, origin, shape)
            track_voxel_votes = int(votes_volume.sum(dtype=np.uint64))
            voted = perf_counter()
            with output_grid(out/"vesselness.npy", np.float32, shape) as score:
                labels, segmentation = segment(votes_volume, out, score, mask)
        segmented = perf_counter()
        print("Building surface and vascular graph", flush=True)
        geometry = write_geometry(out, mask, labels, origin + STEP / 2)
    timings = dict(prepare_tracks=prepared-started, vote=voted-prepared,
                   filter_and_segment=segmented-voted, geometry=perf_counter()-segmented)
    print(f"Stage times in seconds: {timings}", flush=True)
    report = dict(timings_s=timings, readers=workers, filter_threads=args.threads,
                  decoded_by=dict(Counter(item.reader for item in acquisitions)),
                  method="Jerman (Wenyu), native lumen and VesselVio graph",
                  python_version=sys.version.split()[0], input_files=records,
                  tracks=sum(item["tracks"] for item in records), rows=sum(item["rows"] for item in records),
                  grid=dict(origin_edge_mm=origin.tolist(), spacing_mm=STEP, shape_xyz=shape.tolist()),
                  parameters=dict(scales_um=[20,40,60,80], tau=enhance.TAU, threshold=0.10,
                                  min_component_voxels=27, connectivity=26, sqrt_normalized_votes=True,
                                  max_interpolation_ms=10, max_interpolation_mm=.15,
                                  sl_unit_um=args.sl_unit_um, sl_frame_ms=args.sl_frame_ms,
                                  sl_calibration_policy="MAT metadata, then per-field fallback"),
                  track_voxel_votes=track_voxel_votes, **segmentation, **geometry)
    reuse.seal(out, report, key)
    (out/"run.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="MAT, NPZ, ZIP, or folder of acquisitions.")
    parser.add_argument("--out", type=Path, required=True, help="A new output directory.")
    parser.add_argument("--sl-unit-um", type=float, help="Fallback micrometres per SL_linked position unit when missing from that MAT.")
    parser.add_argument("--sl-frame-ms", type=float, help="Fallback milliseconds per SL_linked frame when missing from that MAT.")
    parser.add_argument("--origin-mm", type=float, nargs=3, metavar=("X","Y","Z"),
                        help="Exact lower voxel edges, for reproducing a known grid. Requires --shape.")
    parser.add_argument("--shape", type=int, nargs=3, metavar=("NX","NY","NZ"))
    parser.add_argument("--threads", type=int, default=min(8, config.NUMBA_NUM_THREADS),
                        help="Numba threads for the reconstruction kernels.")
    parser.add_argument("--readers", type=int, help="Concurrent input files (default: automatic, up to eight).")
    parser.add_argument("--track-cache", type=Path, help="Keep verified decoded tracks here for later runs.")
    parser.add_argument("--reuse-cache", type=Path, action="append", default=[],
                        help="Also look for matching tracks in this earlier cache. May be repeated.")
    parser.add_argument("--playback-cache", type=Path,
                        help="Also prepare independent viewer observations while each MAT is in memory.")
    parser.add_argument("--reuse-output", type=Path, action="append", default=[],
                        help="Check an earlier output directory for an exact verified match.")
    args = parser.parse_args()
    if (args.origin_mm is None) != (args.shape is None):
        parser.error("Use --origin-mm and --shape together.")
    if args.shape and (min(args.shape) < 3 or not np.isfinite(args.origin_mm).all()):
        parser.error("Grid dimensions must be at least 3 and its origin must be finite.")
    if any(v is not None and (not np.isfinite(v) or v <= 0) for v in (args.sl_unit_um, args.sl_frame_ms)):
        parser.error("SL_linked scale and frame interval must be finite and positive.")
    if not 1 <= args.threads <= config.NUMBA_NUM_THREADS:
        parser.error(f"--threads must be 1 to {config.NUMBA_NUM_THREADS}.")
    if args.readers is not None and args.readers < 1:
        parser.error("--readers must be positive.")
    set_num_threads(args.threads)
    target = args.out.resolve()
    if target.exists():
        parser.error(f"Output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    # A finished run is nonempty. Concurrent runs stage independently and only
    # the first rename can publish to the requested destination.
    with TemporaryDirectory(dir=target.parent, prefix=".jerman-", ignore_cleanup_errors=True) as temp:
        work = Path(temp)/"output"
        work.mkdir()
        run(args, work)
        if target.exists():
            raise FileExistsError(target)
        work.rename(target)
    print(f"Reconstruction saved to {target}", flush=True)


if __name__ == "__main__":
    main()
