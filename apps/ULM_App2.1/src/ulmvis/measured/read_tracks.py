"""Start-window stage *Measured bubbles*: read the run's track files for the rat-brain viewer's method.

No longer used by the app (kept on request): superseded by the rat-brain viewer's own selection support
(``prepare_bubbles.py``, ``rat_playback.py``). Written for its earlier version; its packing
functions have since changed, so this reader no longer runs against the current rat-brain viewer.

Runs in Wenyu's Python 3.14 environment (``reconstruction/jerman_vesselvio/.venv314``), which has
h5py, scipy and numba; it does not import ``ulmvis``. Writes ``outputs/measured/measured.npz`` and,
last, ``measured.json`` (the stage's completion marker).

Readers (in this order of preference):

* ``SL_link`` (MATLAB v7.3 ``SL_linked``): the rat-brain viewer's own reader, ``raw_reader.dll``
  (``rendering/rat_brain_viewer/app``; it ships only in that viewer's release), reading the same four
  fields ``centroid_x``, ``centroid_y``, ``centroid_z`` and ``frame``. Without the DLL, or if it refuses
  a file, the same four fields are read with h5py. Positions become (centroid - 1) x unit, as in its
  ``prepare_local.read_raw`` (which fixes the unit at 9 µm).
* ``tracks`` MAT files: Wenyu's reader (``core.inputs.iter_tracks``), rows [z, x, y, time ms] -> x, y, z
  as in his ``batch_arrays``. Frame numbers are time / the file's frame interval (the median time step).

Per track the rat-brain viewer's code is used unchanged: ``speed_colour.fill_medians`` (median 3D step
speed) and, for its own dataset only, ``packing.track_hues`` (along / against / uncertain).
"""
from __future__ import annotations
import argparse
import ctypes as C
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
NO_HUE = 255


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sl_linked(mat: Path) -> bool:
    """MATLAB v7.3 (HDF5, after a 512-byte user block or none) with an SL_linked cell."""
    with mat.open("rb") as stream:
        heads = []
        for offset in (0, 512, 1024, 2048, 4096):
            stream.seek(offset)
            heads.append(stream.read(8))
    if HDF5_SIGNATURE not in heads:
        return False
    import h5py
    with h5py.File(mat, "r") as h:
        return "SL_linked" in h


# --- SL_link: the rat-brain viewer's reader -----------------------------------------------
def hdf5_library():
    """The hdf5 DLL that h5py itself loaded (the DLL calls HDF5 through h5py's open file)."""
    import h5py
    folder = Path(h5py.__file__).parent
    candidates = [folder/"hdf5.dll", *sorted((folder.parent/"h5py.libs").glob("hdf5-*.dll")),
                  *sorted((folder.parent/"h5py.libs").glob("hdf5.dll"))]
    for path in candidates:
        if path.is_file() and "hl" not in path.name.lower():
            return C.CDLL(str(path))
    raise FileNotFoundError("h5py's hdf5.dll not found")


def read_sl_dll(mat: Path, dll):
    """``prepare_local.read_raw`` for any SL_link file: cells and rows are counted first, since only
    its own 168 files have them listed in ``dataset_spec.json``."""
    import h5py
    ptr = C.c_void_p
    fn = dll.read_tracks
    fn.argtypes = [ptr, C.c_int64, ptr, C.c_size_t, C.c_size_t, C.c_int, C.c_int, ptr, ptr, ptr, C.c_size_t]
    fn.restype = C.c_int
    hdf = hdf5_library()
    raw = np.memmap(mat, mode="r", dtype="u1")
    with h5py.File(mat, "r") as h:
        linked = h["SL_linked"]
        cells = int(linked.size)
        rows = sum(int(h[ref]["frame"].size) for ref in linked[()].ravel(order="C"))
        offset = np.empty(cells+1, "<i8")
        values = np.empty((rows, 4), "<f8")
        error = C.create_string_buffer(256)
        code = fn(hdf._handle, h.id.id, raw.ctypes.data, raw.nbytes, h.userblock_size, cells, rows,
                  offset.ctypes.data, values.ctypes.data, error, len(error))
    del raw
    if code:
        raise ValueError(error.value.decode("ascii", errors="replace"))
    return values, offset


def read_sl_h5py(mat: Path):
    """The same four fields, read with h5py (slower)."""
    import h5py

    def field(h5, group, name):
        data = group[name]
        if h5py.check_dtype(ref=data.dtype) is not None:
            return np.array([np.asarray(h5[ref][()], float).item() for ref in data[()].ravel(order="C")], float)
        return np.asarray(data[()], float).ravel(order="C")

    parts, lengths = [], []
    with h5py.File(mat, "r") as h:
        for ref in h["SL_linked"][()].ravel(order="C"):
            group = h[ref]
            if np.any(group.attrs.get("MATLAB_empty", False)):
                lengths.append(0)
                continue
            columns = [field(h, group, name) for name in ("centroid_x", "centroid_y", "centroid_z", "frame")]
            if len({len(c) for c in columns}) != 1:
                raise ValueError(f"{mat.name}: mismatched field lengths")
            parts.append(np.column_stack(columns))
            lengths.append(len(columns[0]))
    values = np.concatenate(parts) if parts else np.empty((0, 4))
    return values, np.r_[0, np.cumsum(lengths)].astype("<i8")


def read_sl(mat: Path, unit_um: float, dll):
    reader = "h5py"
    values = None
    if dll is not None:
        try:
            values, offset = read_sl_dll(mat, dll)
            reader = "raw_reader.dll"
        except (OSError, ValueError, KeyError) as error:
            print(f"raw_reader.dll could not read {mat.name} ({error}); reading it with h5py", flush=True)
    if values is None:
        values, offset = read_sl_h5py(mat)
    t = values[:, 3]
    if len(t) and (not np.isfinite(values).all() or t.min() < 1 or np.any(t != np.floor(t))):
        raise ValueError(f"A position or frame number in {mat.name} is not finite or not a whole frame.")
    xyz = ((values[:, :3]-1)*(unit_um/1000.)).astype("f4")
    return xyz, offset, t.astype("i4"), reader


# --- tracks MAT: Wenyu's reader ------------------------------------------------------------
def read_tracks_mat(mat: Path, jerman: Path):
    sys.path.insert(0, str(jerman))
    from core.inputs import iter_tracks  # Wenyu's reader
    with mat.open("rb") as file:
        cells = [np.asarray(c, float) for c in iter_tracks(file, mat.name, None, None)]
    lengths, keep = [], []
    for c in cells:
        good = c[np.isfinite(c).all(axis=1)] if len(c) else c.reshape(0, 4)
        keep.append(good)
        lengths.append(len(good))
    rows = np.concatenate(keep) if keep else np.empty((0, 4))
    offset = np.r_[0, np.cumsum(lengths)].astype("<i8")
    xyz = rows[:, [1, 2, 0]].astype("f4")  # his batch_arrays: z, x, y -> x, y, z
    time = rows[:, 3]
    inside = np.ones(len(time), bool)
    inside[offset[:-1][np.asarray(lengths) > 0]] = False
    steps = np.diff(time, prepend=np.nan)[inside]
    steps = steps[np.isfinite(steps) & (steps > 0)]
    dt = float(np.median(steps)) if len(steps) else None
    if dt is None:
        return xyz, offset, np.ones(len(time), "i4"), None
    frames = np.rint((time-time.min())/dt).astype(np.int64)+1 if len(time) else np.zeros(0, np.int64)
    return xyz, offset, frames.astype("i4"), dt


# --- packing -------------------------------------------------------------------------------
def split_gaps(offset, frames):
    """Pieces of consecutive frames: the viewer interpolates only between consecutive frames of a track
    (as the rat-brain viewer: interpolation stops at missing frames)."""
    n = len(frames)
    start = np.zeros(n, bool)
    start[offset[:-1][np.diff(offset) > 0]] = True
    start[1:] |= np.diff(frames) != 1
    cell = np.repeat(np.arange(len(offset)-1), np.diff(offset))
    piece_start = np.flatnonzero(start)
    return np.r_[piece_start, n].astype("<i8"), cell[piece_start]


def pack(xyz, frames, pieces, first_uid, point_dtype):
    """Rows in the rat-brain viewer's POINT layout (``packing.store_block``), ordered by frame, with
    ``prev`` links; ``uid`` numbers tracks across all files of the run instead of block*100000+cell+1."""
    n, count = len(frames), int(frames.max()) if len(frames) else 0
    order = np.argsort(frames, kind="stable")  # within a frame: cell order, as store_block
    where = np.empty(n, np.int64)
    where[order] = np.arange(n)
    piece = np.repeat(np.arange(len(pieces)-1), np.diff(pieces))
    first = np.zeros(n, bool)
    first[pieces[:-1]] = True
    prev = np.full(n, -1, np.int64)
    prev[~first] = where[np.flatnonzero(~first)-1]
    rows = np.zeros(n, point_dtype)
    rows["p"] = xyz[order]
    rows["uid"] = (first_uid+piece)[order]
    rows["prev"] = prev[order]
    rows["span"] = np.diff(pieces)[piece][order]
    frame_offsets = np.r_[0, np.cumsum(np.bincount(frames-1, minlength=count))].astype(np.int64)
    return rows, order, frame_offsets


def rat_cache(spec, blocks, names, cache: Path) -> dict:
    """The rat-brain viewer's playback cache for this run's files: ``prepare_local.assemble`` step by step,
    with its functions unchanged, minus its check against the checksums of all 168 files (a run can use
    fewer). Used by its renderer for the Style menu."""
    import hashlib
    from scipy.ndimage import gaussian_filter, map_coordinates
    from packing import POINT, store_block, tile_points, track_hues
    grid = spec["grid"]
    shape, edge, spacing = tuple(grid["shape_xyz"]), np.array(grid["voxel_edge_origin_mm"]), grid["spacing_mm"]
    density = np.zeros(shape, np.uint32)
    nframes = spec["frames"]
    counts = np.zeros(nframes, np.int64)
    for xyz, offsets, f in blocks:
        lengths = np.diff(offsets)
        counted = np.repeat(lengths >= spec["density_min_frames"], lengths)
        ijk = np.floor((xyz[counted].astype("f8")-edge)/spacing).astype(np.int64)
        np.add.at(density.reshape(-1), np.ravel_multi_index(ijk.T, shape), 1)
        counts += np.bincount(f-1, minlength=nframes)
    field = gaussian_filter(density.astype(np.float32), .86, mode="constant")
    del density
    frames = np.r_[0, np.cumsum(counts)]
    out = np.empty(int(frames[-1]), dtype=POINT)
    cursors = frames[:-1].copy()
    log_limit = np.float32(np.log1p(40.0))
    for number, (xyz, offsets, f) in enumerate(blocks, 1):
        if len(offsets)-1 >= 100000:
            raise ValueError("The rat-brain viewer numbers tracks as file*100000+track: at most 99,999 tracks per file.")
        hue, _, _ = track_hues(xyz, offsets, np.diff(offsets), spec["reference"])
        support = map_coordinates(field, ((xyz-edge)/spacing-.5).T, order=1, mode="nearest")
        level = np.minimum(np.float32(1), np.log1p(support)/log_limit)
        support = np.rint(np.float32(255)*level).astype("u1")
        store_block(out, cursors, xyz, offsets, f, hue, support, number)
    np.testing.assert_array_equal(cursors, frames[1:])
    del field
    pending = cache/"points.building.npy"
    dest, tiles, bounds, origin, dims, links = tile_points(out, frames, pending)
    dest.flush()
    del dest, out

    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    sha = digest(pending)
    points = dict(file=f"measured_{sha[:12]}.npy", sha256=sha, bytes=pending.stat().st_size)
    pending.replace(cache/points["file"])
    pending = cache/"index.building.npz"
    np.savez_compressed(pending, frames=frames, tiles=tiles)
    index = dict(file="index.npz", sha256=digest(pending), bytes=pending.stat().st_size)
    pending.replace(cache/index["file"])
    meta = dict(format=1, points=points, index=index, blocks=len(blocks), heads=int(frames[-1]),
                tracks=sum(len(o)-1 for _, o, _ in blocks), edges=links,
                counts_per_block=[len(x) for x, _, _ in blocks], acquisition_files=names, source_frames=nframes,
                source_hz=spec["hz"], world_bounds=bounds.tolist(), origin=origin.tolist(), tile_shape=dims.tolist(),
                tile_size=1.0, scale=spec["scale"], time=spec["time"], reference=spec["reference"])
    (cache/"scene.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args(argv)
    run, repo = args.run.resolve(), args.repo.resolve()
    viewer, jerman = repo/"rendering/rat_brain_viewer/app", repo/"reconstruction/jerman_vesselvio"
    sys.path.insert(0, str(viewer))
    from packing import POINT, track_hues  # rat-brain viewer, unchanged
    from speed_colour import fill_medians
    value = json.loads((run/"run.json").read_text(encoding="utf-8"))
    unit_um = float(value.get("sl_unit_um") or 9.)
    frame_ms = float(value.get("sl_frame_ms") or 2.5)
    spec = json.loads((viewer/"dataset_spec.json").read_text(encoding="utf-8-sig"))
    known = {(f["name"].lower(), f["bytes"]) for f in spec["files"]}
    dll = None
    if sys.platform == "win32" and (viewer/"raw_reader.dll").is_file():
        try:
            dll = C.CDLL(str(viewer/"raw_reader.dll"))
        except OSError as error:
            print(f"raw_reader.dll could not be loaded ({error}); reading with h5py", flush=True)
    out = run/"outputs/measured"
    out.mkdir(parents=True, exist_ok=True)
    (out/"measured.json").unlink(missing_ok=True)
    files = value["tracks"]
    xyz_all, frame_all, track_all, prev_all = [], [], [], []
    speed_all, hue_all, file_all, cell_all, length_all = [], [], [], [], []
    names, per_file, intervals, readers, splits = [], [], [], [], 0
    rat = all((Path(t["source"]).name.lower(), t["bytes"]) in known for t in files) and unit_um == 9.
    rat_blocks = []
    base = uid = 0
    for number, track in enumerate(files, 1):
        mat = run/"tracks"/track["name"]
        if sl_linked(mat):
            xyz, offset, frames, reader = read_sl(mat, unit_um, dll)
            dt, sl = frame_ms, True
        else:
            xyz, offset, frames, dt = read_tracks_mat(mat, jerman)
            reader = "Wenyu's tracks reader"
            dt, sl = dt or frame_ms, False
        pieces, cells = split_gaps(offset, frames)
        if rat and sl:
            rat_blocks.append((xyz, pieces, frames))
        splits += len(pieces)-1-int(np.count_nonzero(np.diff(offset)))
        rows, order, frame_offsets = pack(xyz, frames, pieces, uid, POINT)
        speeds = np.full(uid+len(pieces)-1, np.nan, np.float32)
        if len(rows):
            fill_medians(rows, frame_offsets, 1000./dt, speeds)
        hue = np.full(len(pieces)-1, NO_HUE, np.uint8)
        if rat and sl:
            hue = track_hues(xyz, pieces, np.diff(pieces), spec["reference"])[0].astype(np.uint8)
        xyz_all.append(xyz[order])
        frame_all.append(frames[order])
        track_all.append(rows["uid"].astype(np.int32))
        prev_all.append(np.where(rows["prev"] >= 0, rows["prev"]+base, -1))
        speed_all.append(speeds[uid:])
        hue_all.append(hue)
        file_all.append(np.full(len(pieces)-1, number-1, np.int32))
        cell_all.append(cells.astype(np.int32))
        length_all.append(np.diff(pieces).astype(np.int32))
        names.append(Path(track["source"]).name)
        # The rat-brain set: every file is 400 frames at 400 Hz (its timeline), even if the last are empty.
        per_file.append(int(spec["frames"]) if rat and sl else int(frames.max()) if len(frames) else 0)
        intervals.append(float(dt))
        readers.append(reader)
        base += len(rows)
        uid += len(pieces)-1
        print(f"Read {number}/{len(files)}: {names[-1]} ({len(pieces)-1:,} tracks, {len(rows):,} detections, {reader})",
              flush=True)
    prev = np.concatenate(prev_all) if prev_all else np.zeros(0, np.int64)
    following = np.full(len(prev), -1, np.int32)
    linked = prev >= 0
    following[prev[linked]] = np.flatnonzero(linked)
    temp = out/"measured.npz.partial"
    with temp.open("wb") as stream:
        np.savez(stream, xyz=np.concatenate(xyz_all), frame=np.concatenate(frame_all).astype(np.int32),
                 track=np.concatenate(track_all), next=following,
                 speed=np.concatenate(speed_all), hue=np.concatenate(hue_all), track_file=np.concatenate(file_all),
                 track_cell=np.concatenate(cell_all), track_length=np.concatenate(length_all),
                 names=np.array(names), frames_per_file=np.array(per_file, np.int32),
                 frame_ms=np.array(intervals, float))
    temp.replace(out/"measured.npz")
    styles, styles_note = None, ("The rat-brain viewer's styles are drawn by its renderer, which is written for "
                                 "rat_brain_250225 (400 frames per file, its reference box).")
    if rat and len(rat_blocks) == len(files) and splits == 0:
        print("Writing the rat-brain viewer's playback cache for its styles…", flush=True)
        cache = out/"rat_cache"
        cache.mkdir(exist_ok=True)
        rat_cache(spec, rat_blocks, names, cache)
        from renderer import Dataset  # its own loader, and its track-visibility table (written next to the cache)
        from visibility import evidence
        evidence(Dataset(cache))
        styles, styles_note = "rat_cache", "rat_brain_250225"
    report = {"method": "rat-brain viewer (feature/rat-brain-interpolated-viewer): measured centroids, "
                        "file order, linear steps between consecutive frames, median 3D step speed",
              "created": now(), "files": names, "readers": readers, "frame_ms": intervals,
              "sl_unit_um": unit_um, "detections": int(base), "tracks": int(uid), "split_at_missing_frames": int(splits),
              "direction": bool(rat), "styles": styles, "styles_note": styles_note,
              "direction_note": ("rat_brain_250225 reference axis from dataset_spec.json" if rat else
                                 "the reference axis exists only for rat_brain_250225 at 9 µm (dataset_spec.json)")}
    (out/"measured.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Measured bubbles saved: {base:,} detections in {uid:,} tracks", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
