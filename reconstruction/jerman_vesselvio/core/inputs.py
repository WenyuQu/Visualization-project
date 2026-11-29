"""Read independent trajectory cells. Each returned cell has columns z, x, y, time (mm, ms)."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryFile
import shutil
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

SUPPORTED = {".mat", ".npz"}
HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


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


def has_hdf5_header(file):
    try:
        for offset in (0, 512, 1024, 2048, 4096):
            file.seek(offset)
            if file.read(8) == HDF5_SIGNATURE:
                return True
        return False
    finally:
        file.seek(0)


def hdf_field(h5, group, name, width):
    import h5py
    field = group[name]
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


def hdf_tracks(file, unit_um, frame_ms):
    try:
        import h5py
    except ImportError as error:
        raise ImportError("Reading MATLAB v7.3 input requires h5py (see requirements.txt).") from error
    with h5py.File(file, "r") as h5:
        if "tracks" in h5:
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
        if "SL_linked" not in h5:
            raise ValueError("MATLAB v7.3 input needs tracks or SL_linked.")
        if unit_um is None or frame_ms is None:
            raise ValueError("SL_linked uses native coordinates and frames. Supply --sl-unit-um and --sl-frame-ms.")
        for ref in h5["SL_linked"][()].ravel(order="C"):
            group = h5[ref]
            if np.any(group.attrs.get("MATLAB_empty", False)):
                yield track_array([])
                continue
            state = hdf_field(h5, group, "x_upd", 6)
            frames = hdf_field(h5, group, "frame", 1).ravel()
            if len(state) != len(frames):
                raise ValueError("SL_linked state and frame lengths differ.")
            track = np.empty((len(frames), 4), dtype=np.float64)
            track[:, :3] = (state[:, [4, 0, 2]] - 1) * (unit_um / 1000.0)
            track[:, 3] = (frames - 1) * frame_ms
            yield track


def iter_tracks(file, name, unit_um, frame_ms):
    if Path(name).suffix.lower() == ".npz":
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
    if has_hdf5_header(file):
        yield from hdf_tracks(file, unit_um, frame_ms)
        return
    mat = loadmat(file, variable_names=["tracks"])
    if "tracks" not in mat:
        raise ValueError(f"{name} needs a MATLAB cell array named tracks.")
    cells = mat["tracks"]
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
