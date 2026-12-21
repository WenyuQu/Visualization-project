"""Read independent trajectory cells. Each returned cell has columns z, x, y, time (mm, ms)."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryFile
import shutil
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

from ulm_mat_calibration import describe, has_hdf5_header


SUPPORTED = {".mat", ".npz"}
NPZ_INFO = dict(kind="npz", unit_um=None, frame_ms=None,
                space_source="physical mm", time_source="NPZ timestamps")


def source_names(path):
    if path.is_dir():
        names = sorted(p.name for p in path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
    elif path.is_file() and path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            names = sorted(info.filename for info in archive.infolist()
                           if not info.is_dir() and "__MACOSX" not in Path(info.filename).parts
                           and not Path(info.filename).name.startswith("._")
                           and Path(info.filename).suffix.lower() in SUPPORTED)
        if len(set(names)) != len(names):
            raise ValueError("Duplicate input member names in ZIP.")
    elif path.is_file() and path.suffix.lower() in SUPPORTED:
        names = [path.name]
    else:
        raise ValueError(f"Expected a MAT, NPZ, ZIP or acquisition folder: {path}")
    if not names:
        raise ValueError(f"No MAT or NPZ acquisitions at {path}. For SL_linked, select its MAT folder.")
    return names


@contextmanager
def open_source(path, name):
    if path.is_file() and path.suffix.lower() == ".zip":
        with ZipFile(path) as archive, archive.open(name) as member, TemporaryFile() as file:
            shutil.copyfileobj(member, file, length=4*1024*1024)
            file.seek(0)
            yield file
    else:
        with (path / name if path.is_dir() else path).open("rb") as file:
            yield file


def track_array(values):
    values = np.asarray(values)
    if not values.size:
        return np.empty((0, 4), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4 or values.dtype.kind not in "iuf":
        raise ValueError(f"Expected a real N-by-4 trajectory in z, x, y, time order, got {values.shape}.")
    return values


def hdf_field(h5, field, name, width):
    import h5py
    if h5py.check_dtype(ref=field.dtype) is not None:
        rows = []
        for ref in field[()].ravel(order="C"):
            value = np.asarray(h5[ref][()], dtype=float).ravel()
            if value.size != width:
                raise ValueError(f"Unexpected {name} width {value.size}.")
            rows.append(value)
        return np.asarray(rows).reshape(-1, width)
    data = np.asarray(field[()], dtype=float)
    if data.size == width or width == 1:
        return data.reshape(-1, width)
    if data.ndim == 2 and data.shape[0] == width:
        return data.T
    raise ValueError(f"Unsupported {name} layout {data.shape}.")


def state_track(state, frames, calibration):
    if len(state) != len(frames):
        raise ValueError("SL_linked state and frame lengths differ.")
    track = np.empty((len(frames), 4), dtype=np.float64)
    xyz = calibration.xyz_mm(state[:, [0, 2, 4]])
    track[:, :3] = xyz[:, [2, 0, 1]]
    track[:, 3] = calibration.time_ms(frames)
    return track


def hdf_tracks(file, calibration):
    try:
        import h5py
    except ImportError as error:
        raise ImportError("Reading MATLAB v7.3 input requires h5py (see requirements.txt).") from error
    with h5py.File(file, "r") as h5:
        if calibration.kind == "tracks":
            cells = h5["tracks"]
            if h5py.check_dtype(ref=cells.dtype) is None:
                yield track_array(cells[()].T)
                return
            for ref in cells[()].ravel(order="C"):
                cell = h5[ref]
                if np.any(cell.attrs.get("MATLAB_empty", False)):
                    yield track_array([])
                else:
                    yield track_array(cell[()].T)
            return
        linked = h5["SL_linked"]

        def read_fields(state, frame):
            return state_track(hdf_field(h5, state, "x_upd", 6),
                               hdf_field(h5, frame, "frame", 1).ravel(), calibration)

        if isinstance(linked, h5py.Group):
            # MATLAB struct arrays store one reference per track in each field.
            states, frames = linked["x_upd"], linked["frame"]
            if h5py.check_dtype(ref=states.dtype) and h5py.check_dtype(ref=frames.dtype):
                for state, frame in zip(states[()].ravel(), frames[()].ravel(), strict=True):
                    yield read_fields(h5[state], h5[frame])
            else:
                yield read_fields(states, frames)
            return
        for ref in linked[()].ravel():
            if not ref:
                continue
            group = h5[ref]
            if np.any(group.attrs.get("MATLAB_empty", False)):
                yield track_array([])
            else:
                yield read_fields(group["x_upd"], group["frame"])


def classic_state(values):
    if values.dtype == object:
        rows = [np.asarray(row, dtype=float).ravel() for row in values.ravel(order="F")]
        if not all(row.size == 6 for row in rows):
            raise ValueError("Expected six tracker-state components per frame.")
        return np.asarray(rows).reshape(-1, 6)
    state = np.asarray(values, dtype=float)
    if state.ndim == 2 and state.shape[1] == 6:
        return state
    if state.ndim == 2 and state.shape[0] == 6:
        return state.T
    raise ValueError(f"Unsupported x_upd layout {state.shape}.")


def iter_tracks(file, name, unit_um, frame_ms, *, calibration_info=None, calibration=None):
    if Path(name).suffix.lower() == ".npz":
        if calibration_info is not None:
            calibration_info.update(NPZ_INFO)
        with np.load(file, allow_pickle=False) as archive:
            values = track_array(archive["values"])
            offsets = archive["offsets"]
            if (offsets.ndim != 1 or offsets.dtype.kind not in "ui" or len(offsets) == 0
                    or offsets[0] != 0 or offsets[-1] != len(values)
                    or np.any(offsets[1:] < offsets[:-1])):
                raise ValueError("offsets must span all rows in nondecreasing order.")
            for start, stop in zip(offsets[:-1], offsets[1:]):
                yield values[start:stop]
        return
    if calibration is None:
        calibration = describe(file).resolve(unit_um, frame_ms)
    if calibration_info is not None:
        calibration_info.update(calibration.report())
    if has_hdf5_header(file):
        yield from hdf_tracks(file, calibration)
        return
    cells = loadmat(file, variable_names=[calibration.kind], struct_as_record=False)[calibration.kind]
    if calibration.kind == "SL_linked":
        for item in cells.ravel(order="F"):
            while isinstance(item, np.ndarray) and item.dtype == object and item.size == 1:
                item = item.item()
            if isinstance(item, np.ndarray) and not item.size:
                yield track_array([])
            else:
                yield state_track(classic_state(item.x_upd), np.asarray(item.frame).ravel(), calibration)
        return
    if cells.dtype != object:
        yield track_array(cells)
        return
    for cell in cells.ravel(order="F"):
        yield track_array(cell)


def batches(tracks, max_rows=180_000):
    """Batch whole cells so a trajectory's per-voxel votes cannot be counted twice."""
    batch = []
    size = 0
    for track in tracks:
        if batch and (size + len(track) > max_rows or len(batch) >= max_rows):
            yield batch
            batch = []
            size = 0
        batch.append(track)
        size += len(track)
    if batch:
        yield batch


def batch_arrays(batch):
    lengths = np.fromiter((len(cell) for cell in batch), dtype=np.int64, count=len(batch))
    track_ids = np.repeat(np.arange(len(batch), dtype=np.int64), lengths)
    rows = np.concatenate(batch)
    xyz = np.ascontiguousarray(rows[:, [1, 2, 0]], dtype=np.float64)
    return xyz, np.asarray(rows[:, 3], dtype=np.float64), track_ids
