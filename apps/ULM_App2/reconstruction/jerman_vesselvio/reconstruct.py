"""Run Wenyu's Jerman + VesselVio native-lumen reconstruction from new trajectories."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from numba import config, set_num_threads
from scipy import ndimage

from core import enhance
from core.inputs import batch_arrays, batches, iter_tracks, open_source, source_names
from core.votes import STEP, votes


def scan_bounds(source, names, args):
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    for name in names:
        with open_source(source, name) as file:
            for batch in batches(iter_tracks(file, name, args.sl_unit_um, args.sl_frame_ms)):
                xyz, time, _ = batch_arrays(batch)
                good = np.isfinite(time) & np.isfinite(xyz).all(axis=1)
                if np.any(good):
                    lower = np.minimum(lower, xyz[good].min(axis=0))
                    upper = np.maximum(upper, xyz[good].max(axis=0))
    if not np.isfinite(lower).all():
        raise ValueError("The input contains no finite positions with timestamps.")
    origin = (np.floor(lower / STEP).astype(np.int64) - 17) * STEP
    shape = np.ceil((upper - origin)/STEP).astype(np.int64) + 18
    return origin, shape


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


def write_votes(source, names, total, supports, origin, shape, args):
    last = np.zeros(total.size, dtype=supports.dtype)
    summed, support = total.ravel(), supports.ravel()
    records = []
    for block, name in enumerate(names, 1):
        number = rows = finite = 0
        with open_source(source, name) as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
            file.seek(0)
            calibration = {}
            tracks = iter_tracks(file, name, args.sl_unit_um, args.sl_frame_ms, calibration_info=calibration)
            for group in batches(tracks):
                xyz, times, ids = batch_arrays(group)
                good = np.isfinite(times) & np.isfinite(xyz).all(axis=1)
                number += len(group)
                rows += len(xyz)
                finite += int(good.sum())
                if not np.any(good):
                    continue
                where = xyz[good]
                if np.any(where.min(0) < origin) or np.any(where.max(0) >= origin + shape * STEP):
                    raise ValueError(f"Coordinates in {name} extend outside the requested grid.")
                # Four reference-frame units of 2.5 ms give a 10 ms continuity gate.
                vox, counts = votes(xyz, times/2.5, ids, origin, shape)
                current = summed[vox]
                if np.any(counts > np.iinfo(np.uint32).max - current):
                    raise OverflowError("More than 2^32-1 independent votes in a voxel.")
                summed[vox] = current + counts.astype(np.uint32)
                new = vox[last[vox] != block]
                support[new] += 1
                last[new] = block
        records.append(dict(file=name, sha256=digest, tracks=number, rows=rows, finite_rows=finite,
                            calibration=calibration))
        print(f"Acquisition {block}/{len(names)}: {number} tracks", flush=True)
    if not any(r["finite_rows"] for r in records):
        raise ValueError("The input contains no finite positions with timestamps.")
    return records


def segment(votes_volume, out, score, mask):
    _, clip = enhance.input_histogram(votes_volume)
    maxima, peak = enhance.enhance(votes_volume, score, out, clip, sqrt_density=True)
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
    if args.origin_mm is None:
        origin, shape = scan_bounds(source, names, args)
    else:
        origin, shape = np.asarray(args.origin_mm, dtype=float), np.asarray(args.shape, dtype=np.int64)
    print(f"20 um grid, XYZ dimensions {shape.tolist()}", flush=True)
    with output_grid(out/"vessel_mask.npy", np.uint8, shape) as mask:
        with output_grid(out/"track_votes.npy", np.uint32, shape) as votes_volume:
            with output_grid(out/"file_support.npy", np.min_scalar_type(len(names)), shape) as supports:
                records = write_votes(source, names, votes_volume, supports, origin, shape, args)
            track_voxel_votes = int(votes_volume.sum(dtype=np.uint64))
            with output_grid(out/"vesselness.npy", np.float32, shape) as score:
                labels, segmentation = segment(votes_volume, out, score, mask)
        geometry = write_geometry(out, mask, labels, origin + STEP / 2)
    report = dict(method="Jerman (Wenyu), native lumen and VesselVio graph",
                  python_version=sys.version.split()[0], input_files=records,
                  tracks=sum(item["tracks"] for item in records), rows=sum(item["rows"] for item in records),
                  grid=dict(origin_edge_mm=origin.tolist(), spacing_mm=STEP, shape_xyz=shape.tolist()),
                  parameters=dict(scales_um=[20,40,60,80], tau=enhance.TAU, threshold=0.10,
                                  min_component_voxels=27, connectivity=26, sqrt_normalized_votes=True,
                                  max_interpolation_ms=10, max_interpolation_mm=.15,
                                  sl_unit_um=args.sl_unit_um, sl_frame_ms=args.sl_frame_ms,
                                  sl_calibration_policy="MAT metadata, then per-field fallback"),
                  track_voxel_votes=track_voxel_votes, **segmentation, **geometry)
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
    parser.add_argument("--threads", type=int, default=min(2, config.NUMBA_NUM_THREADS))
    args = parser.parse_args()
    if (args.origin_mm is None) != (args.shape is None):
        parser.error("Use --origin-mm and --shape together.")
    if args.shape and (min(args.shape) < 3 or not np.isfinite(args.origin_mm).all()):
        parser.error("Grid dimensions must be at least 3 and its origin must be finite.")
    if any(v is not None and (not np.isfinite(v) or v <= 0) for v in (args.sl_unit_um, args.sl_frame_ms)):
        parser.error("SL_linked scale and frame interval must be finite and positive.")
    if not 1 <= args.threads <= config.NUMBA_NUM_THREADS:
        parser.error(f"--threads must be 1 to {config.NUMBA_NUM_THREADS}.")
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
